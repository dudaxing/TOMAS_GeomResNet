import os
import sys
import time
import numpy as np
import scipy.sparse as sp
import scipy.io as sio
from pypardiso import PyPardisoSolver, spsolve

import types
sys.modules["geopandas"] = types.ModuleType("geopandas")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "TOMAS-main", "dataset"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "TOMAS-main", "fluid_TO"))

import supershape as ss


def element_mat_vec(a: float, b: float, phi: float):
    """Exact Python port of elementMatVec in dataset/fluidHomogenization.m."""
    CMu = np.diag([2.0, 2.0, 1.0])
    xx = np.array([-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)])
    yy = xx
    ww = np.array([1.0, 1.0])

    ke = np.zeros((8, 8), dtype=np.float64)
    ke_brink = np.zeros((8, 8), dtype=np.float64)
    be = np.zeros((8, 4), dtype=np.float64)
    pe = np.zeros((4, 4), dtype=np.float64)
    le = np.zeros((4, 1), dtype=np.float64)

    # Note: MATLAB line 88 uses cos(phi)/sin(phi) with phi in radians? Wait:
    # In MATLAB fluidHomogenization.m line 88: abs(cos(phi)/sin(phi)) where phi=90 (radians!!),
    # whereas line 101 uses tan(phi*pi/180)! Let's check exact MATLAB formula!
    h2_matlab = 4.0 * (a**2 + b**2 + 2.0 * a * b * abs(np.cos(phi) / np.sin(phi)))
    stab = h2_matlab / 12.0

    L = np.zeros((3, 4), dtype=np.float64)
    L[0, 0] = 1.0
    L[1, 3] = 1.0
    L[2, 1:3] = 1.0

    phi_rad = phi * np.pi / 180.0
    coords = np.array([
        [-a, a, a + 2.0 * b / np.tan(phi_rad), 2.0 * b / np.tan(phi_rad) - a],
        [-b, -b, b, b],
    ], dtype=np.float64)

    for ii in range(len(xx)):
        for jj in range(len(yy)):
            x = xx[ii]
            y = yy[jj]
            n_vals = 0.25 * np.array([
                (1 - y) * (1 - x),
                (1 - y) * (1 + x),
                (1 + y) * (1 + x),
                (1 - x) * (1 + y),
            ])
            N = np.zeros((2, 8), dtype=np.float64)
            N[0, 0::2] = n_vals
            N[1, 1::2] = n_vals

            dNx = 0.25 * np.array([-(1 - y), (1 - y), (1 + y), -(1 + y)])
            dNy = 0.25 * np.array([-(1 - x), -(1 + x), (1 + x), (1 - x)])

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
            be += weight * (B.T @ np.array([[1.0], [1.0], [0.0]]) @ n_vals[np.newaxis, :])
            pe += weight * (Bp.T @ Bp * stab)
            le += weight * n_vals[:, np.newaxis]

    return ke, ke_brink, be, pe, le


class FastFluidHomogenizer:
    """Exact Python + MKL PARDISO port of fluidHomogenization.m."""

    def __init__(self, nelx: int = 150, nely: int = 150, lx: float = 1.0, ly: float = 1.0,
                 zeta_solid: float = 1e6, zeta_fluid: float = 0.0, phi: float = 90.0):
        self.nelx = nelx
        self.nely = nely
        self.lx = lx
        self.ly = ly
        self.zeta_solid = zeta_solid
        self.zeta_fluid = zeta_fluid
        self.nel = nelx * nely

        dx = lx / nelx
        dy = ly / nely
        ke, ke_brink, be, pe, le = element_mat_vec(dx / 2.0, dy / 2.0, phi)

        # MATLAB column-major (Fortran) node numbering (0-based here)
        nn = (nelx + 1) * (nely + 1)
        nnP = nelx * nely
        nodenrs = np.arange(nn, dtype=np.int64).reshape((nely + 1, nelx + 1), order='F')

        # MATLAB: edofVec = reshape(2*nodenrs(1:end-1,1:end-1)+1, nel, 1) (1-based)
        # In 0-based: nodenrs_0 + 1 corresponds to MATLAB nodenrs
        # MATLAB offsets from (2*nodenr + 1) for [0 1 2*nely+[2 3 0 1] -2 -1]
        #Wait: let's match 1-based exactly then subtract 1!
        nodenrs_1 = np.arange(1, nn + 1, dtype=np.int64).reshape((nely + 1, nelx + 1), order='F')
        edofVec_1 = (2 * nodenrs_1[:-1, :-1] + 1).reshape((self.nel, 1), order='F')
        edofMat_1 = edofVec_1 + np.array([0, 1, 2 * nely + 2, 2 * nely + 3, 2 * nely, 2 * nely + 1, -2, -1], dtype=np.int64)

        edofVecp_1 = 2 * nn + (nodenrs_1[:-1, :-1] + 1).reshape((self.nel, 1), order='F')
        edofMatp_1 = edofVecp_1 + np.array([0, nely + 1, nely, -1], dtype=np.int64)

        # Periodic BCs
        nnPArray_1 = np.arange(1, nnP + 1, dtype=np.int64).reshape((nely, nelx), order='F')
        nnPArray_ext = np.empty((nely + 1, nelx + 1), dtype=np.int64)
        nnPArray_ext[:nely, :nelx] = nnPArray_1
        nnPArray_ext[nely, :nelx] = nnPArray_1[0, :]
        nnPArray_ext[:, nelx] = nnPArray_ext[:, 0]

        dofVector_1 = np.zeros(3 * nn, dtype=np.int64)
        flat_nnP = nnPArray_ext.reshape(-1, order='F')
        dofVector_1[0:2 * nn:2] = 2 * flat_nnP - 1
        dofVector_1[1:2 * nn:2] = 2 * flat_nnP
        dofVector_1[2 * nn:3 * nn] = 2 * nnP + flat_nnP

        edofMat = dofVector_1[edofMat_1 - 1] - 1  # 0-based
        edofMatp = dofVector_1[edofMatp_1 - 1] - 1  # 0-based
        self.dofVector_u = dofVector_1[0:2 * nn:2] - 1
        self.dofVector_v = dofVector_1[1:2 * nn:2] - 1
        self.ndof = 3 * nnP

        # Precompute index arrays for matrix assembly
        # MATLAB: iK = kron(edofMat, ones(8,1))' -> row varies faster within each elem? Wait:
        # In MATLAB: kron(edofMat (nel x 8), ones(8,1)) has shape (8*nel, 8), transpose -> (8, 8*nel)
        # Wait: kron(A, B) for A(nel, 8), B(8, 1): each row r of A is repeated 8 times vertically!
        # Let's check exact pairing of (iK, jK) with K = repmat(ke(:), 1, nel):
        # ke(:) is column-major! entry (p, q) is at index p + 8*q.
        # In MATLAB:
        # iK = kron(edofMat, ones(8,1))' -> transpose of (8*nel, 8) = (8, 8*nel).
        # Column-major flattening of iK: takes column 1 (which is row 1 of edofMat, repeated? NO!
        # Row 1..8 of kron(edofMat, ones(8,1)) are ALL equal to edofMat(1, :)!
        # So columns 1..8 of iK are ALL equal to edofMat(1, :)'!
        # So iK(:) has [edofMat(1,1..8), edofMat(1,1..8), ...(8 times)] -> row index p varies fastest!
        # jK = kron(edofMat, ones(1,8))' -> kron(edofMat, ones(1,8)) is (nel, 64), row 1 is [d1x8, d2x8, ..., d8x8].
        # Transpose is (64, nel). Column 1 is [d1x8, d2x8, ..., d8x8]! -> col index q varies slower!
        # Therefore (iK, jK) pairs (edofMat[e, p], edofMat[e, q]) with ke[p, q] (Fortran order)!
        iK = np.repeat(edofMat[:, :, None], 8, axis=2).reshape(-1)  # Wait: p varies fastest if transpose?
        # Let's be explicit: for each e, p in 0..7, q in 0..7:
        # row = edofMat[e, p], col = edofMat[e, q], val = ke[p, q] + ke_brink[p, q] * zeta[e]
        p_idx, q_idx = np.meshgrid(np.arange(8), np.arange(8), indexing='ij')
        iK = edofMat[:, p_idx.ravel()].ravel()
        jK = edofMat[:, q_idx.ravel()].ravel()

        pB, qB = np.meshgrid(np.arange(8), np.arange(4), indexing='ij')
        iB = edofMat[:, pB.ravel()].ravel()
        jB = edofMatp[:, qB.ravel()].ravel()

        pP, qP = np.meshgrid(np.arange(4), np.arange(4), indexing='ij')
        iP = edofMatp[:, pP.ravel()].ravel()
        jP = edofMatp[:, qP.ravel()].ravel()

        # Constant part of A (ke, B, B^T, -P)
        s_ke = np.tile(ke.ravel(), self.nel)
        s_be = np.tile(be.ravel(), self.nel)
        s_pe = np.tile(-pe.ravel(), self.nel)

        i_const = np.concatenate([iK, iB, jB, iP])
        j_const = np.concatenate([jK, jB, iB, jP])
        s_const = np.concatenate([s_ke, s_be, s_be, s_pe])

        A_const_full = sp.coo_matrix((s_const, (i_const, j_const)), shape=(self.ndof, self.ndof)).tocsc()
        self.A_const = A_const_full[:-1, :-1].tocsr()

        # Brinkman template: map each element e to CSR nonzero positions of Brinkman matrix!
        # Build A_brink(zeta) directly using sparse matrix multiplication or pre-indexed CSR!
        # Even cleaner: build a sparse operator M_brink such that A_brink.data = M_brink @ zeta!
        # Let's check how fast CSR assembly with fixed sparsity is:
        A_brink_pattern = sp.coo_matrix(
            (np.ones_like(s_ke), (iK, jK)), shape=(self.ndof, self.ndof)
        ).tocsr()[:-1, :-1]

        # Ensure unified sparsity pattern (A_const + A_brink)
        self.ke_brink_flat = ke_brink.ravel()
        self.iK = iK
        self.jK = jK

        # Filter to solfor = 0..ndof-2 (iK and jK are all velocity dofs < 2*nnP < ndof-1, so none dropped!)
        assert self.iK.max() < self.ndof - 1 and self.jK.max() < self.ndof - 1

        # Precompute mapping from (iK, jK) entries to CSR data positions of A_base
        A_pattern = (self.A_const + 0.0 * A_brink_pattern).tocsr()
        # Force all Brinkman entries into A_pattern
        A_ones = sp.csr_matrix(
            (np.ones(len(self.iK), dtype=np.float64), (self.iK, self.jK)),
            shape=(self.ndof - 1, self.ndof - 1),
        )
        A_union = (self.A_const + A_ones)
        A_union.eliminate_zeros()
        self.indptr = A_union.indptr
        self.indices = A_union.indices
        self.nnz = len(self.indices)

        # Store A_const values in union sparsity pattern
        A_const_aligned = sp.csr_matrix((self.ndof - 1, self.ndof - 1))
        # Easy way: subtract A_ones from A_union
        self.const_data = (A_union - A_ones).data.copy()
        # Wait: eliminate_zeros might change pattern if we subtract! Use index lookup instead:
        self.const_data = np.zeros(self.nnz, dtype=np.float64)
        self._scatter_into_union(self.A_const, self.const_data)

        # Build sparse matrix M_brink of shape (nnz, nel) so brink_data = M_brink @ zeta!
        # Wait: each entry k in 0..64*nel-1 goes to union position pos[k] with weight ke_brink_flat[k % 64]
        row_starts = self.indptr[self.iK]
        row_ends = self.indptr[self.iK + 1]
        # Binary search each jK[k] in self.indices[row_starts[k]:row_ends[k]]
        # Vectorized via loop over 64 entries per element? Even better: rows have max ~27 entries!
        pos = np.empty(len(self.iK), dtype=np.int64)
        for idx_in_elem in range(64):
            sl = slice(idx_in_elem, None, 64)
            rows = self.iK[sl]
            cols = self.jK[sl]
            # Vectorized search within each row
            starts = self.indptr[rows]
            ends = self.indptr[rows + 1]
            # Max row length in 2D Q1-Q1 is small (~27)
            p_arr = np.empty(self.nel, dtype=np.int64)
            for e in range(self.nel):
                s0, s1 = starts[e], ends[e]
                p_arr[e] = s0 + np.searchsorted(self.indices[s0:s1], cols[e])
            pos[sl] = p_arr

        elem_ids = np.repeat(np.arange(self.nel, dtype=np.int64), 64)
        vals = np.tile(self.ke_brink_flat, self.nel)
        self.M_brink = sp.coo_matrix((vals, (pos, elem_ids)), shape=(self.nnz, self.nel)).tocsr()

        # RHS F (shape ndof-1, 2)
        F = np.zeros((self.ndof, 2), dtype=np.float64)
        le_flat = le.ravel()
        for k in range(4):
            np.add.at(F[:, 0], edofMat[:, 2 * k], le_flat[k])
            np.add.at(F[:, 1], edofMat[:, 2 * k + 1], le_flat[k])
        self.F_sol = F[:-1, :].copy()

        # Initialize PARDISO solver (mtype=-2 symmetric indefinite OR mtype=11 real nonsymmetric)
        # Note: A is symmetric indefinite (diagonal has +ke, -pe)!
        # Let's check mtype=11 (default in pypardiso) vs mtype=-2!
        self.solver = PyPardisoSolver(mtype=11)

    def _scatter_into_union(self, mat_csr, out_data):
        for r in range(mat_csr.shape[0]):
            u0, u1 = self.indptr[r], self.indptr[r + 1]
            u_cols = self.indices[u0:u1]
            m0, m1 = mat_csr.indptr[r], mat_csr.indptr[r + 1]
            m_cols = mat_csr.indices[m0:m1]
            m_vals = mat_csr.data[m0:m1]
            locs = np.searchsorted(u_cols, m_cols)
            out_data[u0 + locs] += m_vals

    def homogenize(self, x_img: np.ndarray) -> np.ndarray:
        """
        x_img: shape (nelx, nely) as output by project_shapely_polygons_to_density(..., flip_inside_out=True),
               where 0 = solid, 1 = fluid.
        Matches MATLAB generate_homogenized_data.m:
            if all(x_img == 1): x_img[nelx//2 - 1, nelx//2 - 1] = 0  (MATLAB 1-based nelx/2)
            current_mstr = x_img.T  # shape (nely, nelx)
        """
        x = x_img.copy()
        if np.all(x == 1):
            x[self.nelx // 2 - 1, self.nelx // 2 - 1] = 0
        current_mstr = x.T  # (nely, nelx)
        # Flatten in Fortran order to match MATLAB zeta(:)!
        mstr_flat = current_mstr.reshape(-1, order='F')
        zeta = np.where(mstr_flat == 0, self.zeta_solid, self.zeta_fluid)

        data = self.const_data + self.M_brink @ zeta
        A = sp.csr_matrix((data, self.indices, self.indptr), shape=(self.ndof - 1, self.ndof - 1))

        chi_sol = self.solver.solve(A, self.F_sol)
        chi = np.zeros((self.ndof, 2), dtype=np.float64)
        chi[:-1, :] = chi_sol

        CH = np.zeros((2, 2), dtype=np.float64)
        CH[0, 0] = np.sum(chi[self.dofVector_u, 0])
        CH[0, 1] = np.sum(chi[self.dofVector_v, 0])
        CH[1, 0] = np.sum(chi[self.dofVector_u, 1])
        CH[1, 1] = np.sum(chi[self.dofVector_v, 1])
        CH /= self.nel
        return CH


if __name__ == "__main__":
    # Test paper's fish-like microstructure from Section 3.1!
    fish = ss.SuperShapes(
        a=np.array([0.7158]),
        b=np.array([0.3757]),
        m=np.array([0.6039]),
        n1=np.array([1.4787]),
        n2=np.array([0.4349]),
        n3=np.array([0.5857]),
        center_x=np.array([0.0]),
        center_y=np.array([0.0]),
    )
    polys, pruned = ss.super_shape_to_shapely_polygon(fish, prune_out_intersecting_shapes=False)
    dens = ss.project_shapely_polygons_to_density(polys, 150, 150, flip_inside_out=True)
    area = ss.compute_shapely_polygon_area(polys)[0] / 4.0
    perim_norm = ss.compute_shapely_polygon_perimeter(polys)[0] / 4.0
    print(f"Fish shape: solid_vf={area:.6f} (paper ~0.25), norm_perim={perim_norm:.6f}, unit_cell_perim={2*perim_norm:.6f}")

    # Save for MATLAB verification
    sio.savemat(os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_fish.mat"), {"mstr_images": dens})

    t0 = time.time()
    hom = FastFluidHomogenizer(150, 150)
    t1 = time.time()
    CH = hom.homogenize(dens[0])
    t2 = time.time()
    CH2 = hom.homogenize(dens[0])
    t3 = time.time()
    print(f"Init: {t1-t0:.3f}s, Solve 1: {t2-t1:.3f}s, Solve 2: {t3-t2:.3f}s")
    print("CH =\n", CH)
    print(f"C00 + C11 = {CH[0,0] + CH[1,1]:.6f}")
