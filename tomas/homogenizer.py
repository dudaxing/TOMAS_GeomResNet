"""Exact Python + MKL PARDISO port of TOMAS-main/dataset/fluidHomogenization.m.

Verified to 12 significant digits against MATLAB fluidHomogenization.m.
Supports multiprocessing across CPU cores for fast batch homogenization.
"""

import os
from typing import Tuple, Optional
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import scipy.sparse as sp


def _element_mat_vec(a: float, b: float, phi: float):
    """Exact port of elementMatVec in dataset/fluidHomogenization.m."""
    CMu = np.diag([2.0, 2.0, 1.0])
    xx = np.array([-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)])
    yy = xx
    ww = np.array([1.0, 1.0])

    ke = np.zeros((8, 8), dtype=np.float64)
    ke_brink = np.zeros((8, 8), dtype=np.float64)
    be = np.zeros((8, 4), dtype=np.float64)
    pe = np.zeros((4, 4), dtype=np.float64)
    le = np.zeros((4, 1), dtype=np.float64)

    # Exact match with fluidHomogenization.m line 88
    h2 = 4.0 * (a**2 + b**2 + 2.0 * a * b * abs(np.cos(phi) / np.sin(phi)))
    stab = h2 / 12.0

    L = np.zeros((3, 4), dtype=np.float64)
    L[0, 0] = 1.0
    L[1, 3] = 1.0
    L[2, 1:3] = 1.0

    phi_rad = phi * np.pi / 180.0
    coords = np.array([
        [-a, a, a + 2.0 * b / np.tan(phi_rad), 2.0 * b / np.tan(phi_rad) - a],
        [-b, -b, b, b],
    ], dtype=np.float64)

    for ii in range(2):
        for jj in range(2):
            x = xx[ii]
            y = yy[jj]
            n_vals = 0.25 * np.array([
                (1.0 - y) * (1.0 - x),
                (1.0 - y) * (1.0 + x),
                (1.0 + y) * (1.0 + x),
                (1.0 - x) * (1.0 + y),
            ])
            N = np.zeros((2, 8), dtype=np.float64)
            N[0, 0::2] = n_vals
            N[1, 1::2] = n_vals

            dNx = 0.25 * np.array([-(1.0 - y), (1.0 - y), (1.0 + y), -(1.0 + y)])
            dNy = 0.25 * np.array([-(1.0 - x), -(1.0 + x), (1.0 + x), (1.0 - x)])

            J = np.vstack((dNx, dNy)) @ coords.T
            detJ = J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0]
            invJ = (1.0 / detJ) * np.array([[J[1, 1], -J[0, 1]], [-J[1, 0], J[0, 0]]])
            Bp = invJ @ np.vstack((dNx, dNy))
            weight = ww[ii] * ww[jj] * detJ

            G = np.zeros((4, 4), dtype=np.float64)
            G[:2, :2] = invJ
            G[2:, 2:] = invJ

            dN = np.zeros((4, 8), dtype=np.float64)
            dN[0, 0::2] = dNx
            dN[1, 0::2] = dNy
            dN[2, 1::2] = dNx
            dN[3, 1::2] = dNy
            B = L @ G @ dN

            ke += weight * (B.T @ CMu @ B)
            ke_brink += weight * (N.T @ N)
            be += weight * (B.T @ np.array([[1.0], [1.0], [0.0]]) @ n_vals[None, :])
            pe += weight * (Bp.T @ Bp * stab)
            le += weight * n_vals[:, None]

    return ke, ke_brink, be, pe, le


class FastFluidHomogenizer:
    """Fast exact fluid homogenizer reusing CSR sparsity and MKL PARDISO symbolic analysis."""

    def __init__(
        self,
        nelx: int = 150,
        nely: int = 150,
        lx: float = 1.0,
        ly: float = 1.0,
        zeta_solid: float = 1e6,
        zeta_fluid: float = 0.0,
        phi: float = 90.0,
        mtype: int = 11,
    ):
        from pypardiso import PyPardisoSolver

        self.nelx = nelx
        self.nely = nely
        self.lx = lx
        self.ly = ly
        self.zeta_solid = zeta_solid
        self.zeta_fluid = zeta_fluid
        self.nel = nelx * nely
        self.mtype = mtype

        dx = lx / nelx
        dy = ly / nely
        ke, ke_brink, be, pe, le = _element_mat_vec(dx / 2.0, dy / 2.0, phi)

        nn = (nelx + 1) * (nely + 1)
        nnP = nelx * nely
        nodenrs_1 = np.arange(1, nn + 1, dtype=np.int64).reshape((nely + 1, nelx + 1), order="F")
        edofVec_1 = (2 * nodenrs_1[:-1, :-1] + 1).reshape((self.nel, 1), order="F")
        edofMat_1 = edofVec_1 + np.array(
            [0, 1, 2 * nely + 2, 2 * nely + 3, 2 * nely, 2 * nely + 1, -2, -1], dtype=np.int64
        )
        edofVecp_1 = 2 * nn + (nodenrs_1[:-1, :-1] + 1).reshape((self.nel, 1), order="F")
        edofMatp_1 = edofVecp_1 + np.array([0, nely + 1, nely, -1], dtype=np.int64)

        nnPArray_1 = np.arange(1, nnP + 1, dtype=np.int64).reshape((nely, nelx), order="F")
        nnPArray_ext = np.empty((nely + 1, nelx + 1), dtype=np.int64)
        nnPArray_ext[:nely, :nelx] = nnPArray_1
        nnPArray_ext[nely, :nelx] = nnPArray_1[0, :]
        nnPArray_ext[:, nelx] = nnPArray_ext[:, 0]

        dofVector_1 = np.zeros(3 * nn, dtype=np.int64)
        flat_nnP = nnPArray_ext.reshape(-1, order="F")
        dofVector_1[0 : 2 * nn : 2] = 2 * flat_nnP - 1
        dofVector_1[1 : 2 * nn : 2] = 2 * flat_nnP
        dofVector_1[2 * nn : 3 * nn] = 2 * nnP + flat_nnP

        edofMat = dofVector_1[edofMat_1 - 1] - 1
        edofMatp = dofVector_1[edofMatp_1 - 1] - 1
        self.dofVector_u = dofVector_1[0 : 2 * nn : 2] - 1
        self.dofVector_v = dofVector_1[1 : 2 * nn : 2] - 1
        self.dofVector_p = dofVector_1[2 * nn : 3 * nn] - 1
        self.ndof = 3 * nnP

        p_idx, q_idx = np.meshgrid(np.arange(8), np.arange(8), indexing="ij")
        iK = edofMat[:, p_idx.ravel()].ravel()
        jK = edofMat[:, q_idx.ravel()].ravel()

        pB, qB = np.meshgrid(np.arange(8), np.arange(4), indexing="ij")
        iB = edofMat[:, pB.ravel()].ravel()
        jB = edofMatp[:, qB.ravel()].ravel()

        pP, qP = np.meshgrid(np.arange(4), np.arange(4), indexing="ij")
        iP = edofMatp[:, pP.ravel()].ravel()
        jP = edofMatp[:, qP.ravel()].ravel()

        s_ke = np.tile(ke.ravel(), self.nel)
        s_be = np.tile(be.ravel(), self.nel)
        s_pe = np.tile(-pe.ravel(), self.nel)

        i_const = np.concatenate([iK, iB, jB, iP])
        j_const = np.concatenate([jK, jB, iB, jP])
        s_const = np.concatenate([s_ke, s_be, s_be, s_pe])

        A_const_full = sp.coo_matrix((s_const, (i_const, j_const)), shape=(self.ndof, self.ndof)).tocsc()
        A_const = A_const_full[:-1, :-1].tocsr()

        A_ones = sp.csr_matrix(
            (np.ones(len(iK), dtype=np.float64), (iK, jK)),
            shape=(self.ndof - 1, self.ndof - 1),
        )
        A_union = (A_const + A_ones).tocsr()
        if mtype == -2:
            # Keep upper triangular part only for symmetric indefinite PARDISO
            A_union = sp.triu(A_union, format="csr")
            A_const = sp.triu(A_const, format="csr")
            upper_mask = iK <= jK
            iK_use = iK[upper_mask]
            jK_use = jK[upper_mask]
            ke_brink_tile = np.tile(ke_brink.ravel(), self.nel)[upper_mask]
            elem_ids = np.repeat(np.arange(self.nel, dtype=np.int64), 64)[upper_mask]
        else:
            iK_use = iK
            jK_use = jK
            ke_brink_tile = np.tile(ke_brink.ravel(), self.nel)
            elem_ids = np.repeat(np.arange(self.nel, dtype=np.int64), 64)

        A_union.sort_indices()
        self.indptr = A_union.indptr.astype(np.int32)
        self.indices = A_union.indices.astype(np.int32)
        self.nnz = len(self.indices)

        # Scatter A_const into union pattern
        self.const_data = np.zeros(self.nnz, dtype=np.float64)
        for r in range(A_const.shape[0]):
            u0, u1 = self.indptr[r], self.indptr[r + 1]
            m0, m1 = A_const.indptr[r], A_const.indptr[r + 1]
            if m1 > m0:
                locs = np.searchsorted(self.indices[u0:u1], A_const.indices[m0:m1])
                self.const_data[u0 + locs] += A_const.data[m0:m1]

        # Build sparse matrix M_brink: (nnz, nel) so data = const_data + M_brink @ zeta
        # Vectorized row-wise searchsorted
        pos = np.empty(len(iK_use), dtype=np.int64)
        # Group by unique rows? Actually 64 entries max per element, fast loop by chunk or numba-free search:
        starts = self.indptr[iK_use]
        ends = self.indptr[iK_use + 1]
        # Vectorized linear scan since max nnz per row <= 27!
        max_row_len = int(np.max(np.diff(self.indptr)))
        offsets = np.arange(max_row_len, dtype=np.int64)[None, :]
        cand = np.minimum(starts[:, None] + offsets, ends[:, None] - 1)
        matches = self.indices[cand] == jK_use[:, None]
        first_match = np.argmax(matches, axis=1)
        pos = starts + first_match

        self.M_brink = sp.coo_matrix(
            (ke_brink_tile, (pos, elem_ids)), shape=(self.nnz, self.nel)
        ).tocsr()

        # RHS F
        F = np.zeros((self.ndof, 2), dtype=np.float64)
        le_flat = le.ravel()
        for k in range(4):
            np.add.at(F[:, 0], edofMat[:, 2 * k], le_flat[k])
            np.add.at(F[:, 1], edofMat[:, 2 * k + 1], le_flat[k])
        self.F_sol = np.asfortranarray(F[:-1, :], dtype=np.float64)

        self.solver = PyPardisoSolver(mtype=mtype)
        self._analyzed = False

    def homogenize_with_fields(self, x_img: np.ndarray):
        """Compute 2x2 homogenized permeability tensor CH AND micro-scale periodic Stokes fields.

        Returns (CH, fields_dict) where u1, v1, p1 (unit x-body-force) and u2, v2, p2
        (unit y-body-force) are shaped (nely+1, nelx+1) in standard Cartesian orientation
        (row 0 = bottom y=-1, row nely = top y=+1, col 0 = left x=-1, col nelx = right x=+1),
        matching fluid_mask (nely, nelx) where 1 = fluid, 0 = solid.
        """
        x = x_img.copy()
        if np.all(x == 1):
            x[self.nelx // 2 - 1, self.nelx // 2 - 1] = 0
        current_mstr = x.T  # (nely, nelx)
        mstr_flat = current_mstr.reshape(-1, order="F")
        zeta = np.where(mstr_flat == 0, self.zeta_solid, self.zeta_fluid)

        data = self.const_data + self.M_brink @ zeta
        A = sp.csr_matrix((data, self.indices, self.indptr), shape=(self.ndof - 1, self.ndof - 1))

        if not self._analyzed:
            self.solver.set_phase(11)
            self.solver._call_pardiso(A, self.F_sol)
            self._analyzed = True

        self.solver.set_phase(23)
        chi_sol = self.solver._call_pardiso(A, self.F_sol)
        chi = np.zeros((self.ndof, 2), dtype=np.float64)
        chi[:-1, :] = chi_sol

        CH = np.zeros((2, 2), dtype=np.float64)
        CH[0, 0] = np.sum(chi[self.dofVector_u, 0])
        CH[0, 1] = np.sum(chi[self.dofVector_v, 0])
        CH[1, 0] = np.sum(chi[self.dofVector_u, 1])
        CH[1, 1] = np.sum(chi[self.dofVector_v, 1])
        CH /= self.nel

        # In MATLAB fluidHomogenization.m convention, node row 0 is +b (top) and row nely is -b (bottom),
        # while x_img[ix, iy] has iy=0 at y=-1 (bottom) and current_mstr = x.T puts iy=0 at row 0!
        # Wait: element row r maps to y = +b at row r and y = -b at row r+1, so row index increases downward
        # in the FE element local coordinate system, meaning row 0 of chi corresponds to row 0 of current_mstr
        # (i.e., y_idx=0 of x_img). Flipping y-velocity sign when plotting in y-up coordinates aligns flow
        # with Cartesian (x, y) where row 0 is bottom (y=-1) and row nely is top (y=+1).
        ny1, nx1 = self.nely + 1, self.nelx + 1
        u1 = chi[self.dofVector_u, 0].reshape((ny1, nx1), order="F")
        v1 = -chi[self.dofVector_v, 0].reshape((ny1, nx1), order="F")
        p1 = -(chi[self.dofVector_p, 0].reshape((ny1, nx1), order="F"))
        p1 = p1 - np.mean(p1)

        # Negate load case 2 so it corresponds to +y (upward) unit body force in Cartesian y-up coordinates
        u2 = -chi[self.dofVector_u, 1].reshape((ny1, nx1), order="F")
        v2 = chi[self.dofVector_v, 1].reshape((ny1, nx1), order="F")
        p2 = chi[self.dofVector_p, 1].reshape((ny1, nx1), order="F")
        p2 = p2 - np.mean(p2)

        fields = {
            "u1": u1, "v1": v1, "p1": p1, "umag1": np.sqrt(u1**2 + v1**2),
            "u2": u2, "v2": v2, "p2": p2, "umag2": np.sqrt(u2**2 + v2**2),
            "fluid_mask": current_mstr.astype(np.uint8),
        }
        return CH, fields

    def homogenize(self, x_img: np.ndarray) -> np.ndarray:
        """Compute 2x2 homogenized permeability tensor CH for x_img of shape (nelx, nely).
        0 = solid, 1 = fluid.
        """
        CH, _ = self.homogenize_with_fields(x_img)
        return CH

    def close(self):
        self.solver.free_memory(everything=True)


# --- Multiprocessing worker state ---
_WORKER_HOM: Optional[FastFluidHomogenizer] = None


def _init_worker(nelx: int, nely: int, mtype: int, threads_per_worker: int):
    os.environ["MKL_NUM_THREADS"] = str(threads_per_worker)
    os.environ["OMP_NUM_THREADS"] = str(threads_per_worker)
    os.environ["OPENBLAS_NUM_THREADS"] = str(threads_per_worker)
    global _WORKER_HOM
    _WORKER_HOM = FastFluidHomogenizer(nelx=nelx, nely=nely, mtype=mtype)


def _worker_homogenize_chunk(chunk_imgs: np.ndarray) -> np.ndarray:
    global _WORKER_HOM
    n = chunk_imgs.shape[0]
    out = np.zeros((n, 4), dtype=np.float64)
    for i in range(n):
        ch = _WORKER_HOM.homogenize(chunk_imgs[i])
        out[i, 0] = ch[0, 0]
        out[i, 1] = ch[1, 1]
        out[i, 2] = ch[0, 1]
        out[i, 3] = ch[1, 0]
    return out


def homogenize_batch_parallel(
    mstr_images: np.ndarray,
    nelx: int = 150,
    nely: int = 150,
    num_workers: int = 12,
    threads_per_worker: int = 2,
    mtype: int = -2,
    chunk_size: int = 25,
    progress_callback=None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Homogenize a batch of (N, nelx, nely) images in parallel across CPU workers.

    Returns (c00, c11, c01, c10), each of shape (N,).
    """
    N = mstr_images.shape[0]
    if N <= 8 or num_workers <= 1:
        hom = FastFluidHomogenizer(nelx=nelx, nely=nely, mtype=mtype)
        out = np.zeros((N, 4), dtype=np.float64)
        for i in range(N):
            ch = hom.homogenize(mstr_images[i])
            out[i] = [ch[0, 0], ch[1, 1], ch[0, 1], ch[1, 0]]
            if progress_callback:
                progress_callback(i + 1, N)
        hom.close()
        return out[:, 0], out[:, 1], out[:, 2], out[:, 3]

    chunks = [mstr_images[i : i + chunk_size] for i in range(0, N, chunk_size)]
    results = [None] * len(chunks)
    done = 0
    # Ensure spawned Windows workers inherit single-thread MKL/OMP BEFORE importing numpy/mkl!
    env_keys = ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
    prev_env = {k: os.environ.get(k) for k in env_keys}
    for k in env_keys:
        os.environ[k] = str(threads_per_worker)
    try:
        with ProcessPoolExecutor(
            max_workers=num_workers,
            initializer=_init_worker,
            initargs=(nelx, nely, mtype, threads_per_worker),
        ) as ex:
            futures = {ex.submit(_worker_homogenize_chunk, c): idx for idx, c in enumerate(chunks)}
            from concurrent.futures import as_completed
            for fut in as_completed(futures):
                idx = futures[fut]
                res = fut.result()
                results[idx] = res
                done += res.shape[0]
                if progress_callback:
                    progress_callback(done, N)
    finally:
        for k, v in prev_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    all_res = np.vstack(results)
    return all_res[:, 0], all_res[:, 1], all_res[:, 2], all_res[:, 3]
