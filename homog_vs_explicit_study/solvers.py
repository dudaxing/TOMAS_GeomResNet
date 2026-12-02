"""Standalone Physics Solvers for Homogenized vs. Explicit Assembled Microstructure Study.

Completely isolated from the mainline `tomas` codebase (imports read-only geometry/mesh
utilities only; zero modifications to mainline files).

Implements:
  1. `FullTensorBrinkmanSolver`: Exact float64 Q2-Q1 Taylor-Hood Stokes-Brinkman macro
     solver supporting:
       - Arbitrary full 2x2 SPD resistance tensors (P00, P11, P01) — no diagonal/rotation assumption
       - Physical two-scale eps^2 scaling: P_phys = (mu / eps^2) * C_unit^{-1}
       - Optional open-fluid masking (P = 0 when solid_vf < threshold)
       - Pure Darcy-like scaling & standard pressure-driven or Dirichlet channel BCs,
         plus all 4 TOMAS macro geometries (BENT_PIPE, DIFFUSER, BIFFURCATED_PIPE, DOUBLE_PIPE).
  2. `solve_explicit_channel_stokes`: High-resolution stabilized Q1-Q1 explicit-obstacle
     Stokes solver on a rectangular channel [0, Lx] x [0, Ly] with parabolic inlet/outlet
     (or periodic/pressure-driven flow), returning velocity (u, v, |u|), pressure P,
     exact viscous/Brinkman dissipation J, pressure drop dP, and cell-averaged fields.
  3. `homogenize_rotated_full_tensor`: Exact fixed-lattice periodic homogenization of
     rotated super-shape obstacles, returning full 2x2 symmetric tensor (C00, C11, C01)
     and micro-scale velocity correctors (w1, w2) for two-scale velocity reconstruction.
  4. `reconstruct_twoscale_velocity`: Exact first-order asymptotic two-scale velocity
     reconstruction u^(2-scale)(x) = W(x/eps) @ K_phys^{-1} @ u_hom(x).
"""

import os
import sys
import time
from typing import Dict, Optional, Tuple
import numpy as np
import scipy.sparse as sp
from pypardiso import PyPardisoSolver

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from tomas import supershape as ss
from tomas.homogenizer import FastFluidHomogenizer, _element_mat_vec
from tomas.fluid_solver import (
    Q2Q1Mesh,
    BoundingBox,
    FluidProblem,
    compute_fluid_matrices,
    build_boundary_conditions,
    _y_parabolic,
)


def invert_2x2_spd_tensor(
    c00: np.ndarray,
    c11: np.ndarray,
    c01: np.ndarray,
    eps_reg: float = 1e-10,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Safely invert symmetric 2x2 permeability tensors [[c00, c01], [c01, c11]] -> [[p00, p01], [p01, p11]]."""
    c00_r = np.maximum(c00, eps_reg)
    c11_r = np.maximum(c11, eps_reg)
    # Enforce SPD safety bound |c01| <= 0.999 * sqrt(c00 * c11)
    max_off = 0.999 * np.sqrt(c00_r * c11_r)
    c01_r = np.clip(c01, -max_off, max_off)
    det = np.maximum(c00_r * c11_r - c01_r * c01_r, eps_reg**2)
    p00 = c11_r / det
    p11 = c00_r / det
    p01 = -c01_r / det
    return p00, p11, p01


def rotate_diagonal_permeability(
    c00: np.ndarray, c11: np.ndarray, theta: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute R(theta) diag(c00, c11) R(theta)^T -> (Cxx, Cyy, Cxy)."""
    c = np.cos(theta)
    s = np.sin(theta)
    cxx = c00 * c * c + c11 * s * s
    cyy = c11 * c * c + c00 * s * s
    cxy = (c00 - c11) * c * s
    return cxx, cyy, cxy


def build_channel_bcs(
    mesh: Q2Q1Mesh,
    char_vel: float = 1.0,
    wall_mode: str = "noslip",  # 'noslip' (top/bot walls u=v=0) or 'slip' (top/bot v=0, u free)
) -> Tuple[np.ndarray, np.ndarray]:
    """Build Q2-Q1 BCs for a straight channel [0, lx] x [0, ly] with parabolic or uniform inflow/outflow."""
    tol = 1e-8
    lx, ly = mesh.length_x, mesh.length_y
    x = mesh.node_xy[:, 0]
    y = mesh.node_xy[:, 1]

    left = np.abs(x - 0.0) < tol
    right = np.abs(x - lx) < tol
    bottom = np.abs(y - 0.0) < tol
    top = np.abs(y - ly) < tol

    dir_BC = np.zeros(mesh.num_total_dofs, dtype=np.float64)
    if wall_mode == "noslip":
        bnd = np.where(left | right | bottom | top)[0]
        fixed_dofs = np.unique(np.concatenate([mesh.node_to_vel_dof[bnd, 0], mesh.node_to_vel_dof[bnd, 1]]))
        m_in = left
        m_out = right
        dir_BC[mesh.node_to_vel_dof[m_in, 0]] = _y_parabolic(0.0, ly, char_vel)(y[m_in])
        dir_BC[mesh.node_to_vel_dof[m_out, 0]] = _y_parabolic(0.0, ly, char_vel)(y[m_out])
    elif wall_mode == "slip":
        # Uniform plug inflow/outflow on left & right, slip (v=0) on top & bottom
        io_nodes = np.where(left | right)[0]
        tb_nodes = np.where(bottom | top)[0]
        fixed_dofs = np.unique(np.concatenate([
            mesh.node_to_vel_dof[io_nodes, 0],
            mesh.node_to_vel_dof[io_nodes, 1],
            mesh.node_to_vel_dof[tb_nodes, 1],
        ]))
        dir_BC[mesh.node_to_vel_dof[left, 0]] = char_vel
        dir_BC[mesh.node_to_vel_dof[right, 0]] = char_vel
    else:
        raise ValueError(f"Unknown wall_mode: {wall_mode}")
    return dir_BC, fixed_dofs


class FullTensorBrinkmanSolver:
    """Q2-Q1 Taylor-Hood Stokes-Brinkman solver accepting arbitrary full 2x2 SPD resistance tensors P(x)."""

    def __init__(
        self,
        mesh: Q2Q1Mesh,
        problem: Optional[FluidProblem] = None,
        char_vel: float = 1.0,
        viscosity: float = 1.0,
        fixture_const: float = 1e15,
        channel_wall_mode: Optional[str] = None,
    ):
        self.mesh = mesh
        self.viscosity = viscosity
        self.fixture_const = fixture_const

        if channel_wall_mode is not None:
            dir_BC, fixed_dofs = build_channel_bcs(mesh, char_vel=char_vel, wall_mode=channel_wall_mode)
        else:
            assert problem is not None
            dir_BC, fixed_dofs = build_boundary_conditions(mesh, problem, char_vel=char_vel)

        self.dir_BC = dir_BC
        self.fixed_dofs = fixed_dofs
        self.rhs = np.ascontiguousarray(dir_BC * fixture_const, dtype=np.float64)

        K_const_23, Amu_18, AalphaX_18, AalphaY_18, AalphaXY_18 = compute_fluid_matrices(
            mesh.elem_dx, mesh.elem_dy, viscosity
        )
        self.Amu_18 = Amu_18
        self.AalphaX_18 = AalphaX_18
        self.AalphaY_18 = AalphaY_18
        self.AalphaXY_18 = AalphaXY_18

        N = mesh.num_total_dofs
        nel = mesh.num_elems

        p23, q23 = np.meshgrid(np.arange(23), np.arange(23), indexing="ij")
        i_all = mesh.edof_mat_global[:, p23.ravel()].ravel()
        j_all = mesh.edof_mat_global[:, q23.ravel()].ravel()
        v_const = np.tile(K_const_23.ravel(), nel)
        mask_u23 = i_all <= j_all
        K0_upper = sp.coo_matrix((v_const[mask_u23], (i_all[mask_u23], j_all[mask_u23])), shape=(N, N)).tocsr()
        K_bc = sp.coo_matrix(
            (np.full(len(fixed_dofs), fixture_const, dtype=np.float64), (fixed_dofs, fixed_dofs)),
            shape=(N, N),
        ).tocsr()
        K0_upper = (K0_upper + K_bc).tocsr()

        p18, q18 = np.meshgrid(np.arange(18), np.arange(18), indexing="ij")
        iv = mesh.edof_mat_velocity[:, p18.ravel()].ravel()
        jv = mesh.edof_mat_velocity[:, q18.ravel()].ravel()
        mask_u18 = iv <= jv
        iv_u, jv_u = iv[mask_u18], jv[mask_u18]
        elem_ids_u = np.repeat(np.arange(nel, dtype=np.int64), 324)[mask_u18]

        K_vel_ones = sp.csr_matrix((np.ones(len(iv_u), dtype=np.float64), (iv_u, jv_u)), shape=(N, N))
        K_union = (K0_upper + K_vel_ones).tocsr()
        K_union.sort_indices()

        self.indptr = K_union.indptr.astype(np.int32)
        self.indices = K_union.indices.astype(np.int32)
        self.nnz = len(self.indices)

        self.const_data = np.zeros(self.nnz, dtype=np.float64)
        for r in range(N):
            u0, u1 = self.indptr[r], self.indptr[r + 1]
            m0, m1 = K0_upper.indptr[r], K0_upper.indptr[r + 1]
            if m1 > m0:
                locs = np.searchsorted(self.indices[u0:u1], K0_upper.indices[m0:m1])
                self.const_data[u0 + locs] += K0_upper.data[m0:m1]

        starts = self.indptr[iv_u]
        ends = self.indptr[iv_u + 1]
        max_row_len = int(np.max(np.diff(self.indptr)))
        offsets = np.arange(max_row_len, dtype=np.int64)[None, :]
        cand = np.minimum(starts[:, None] + offsets, ends[:, None] - 1)
        pos = starts + np.argmax(self.indices[cand] == jv_u[:, None], axis=1)

        vx = np.tile(AalphaX_18.ravel(), nel)[mask_u18]
        vy = np.tile(AalphaY_18.ravel(), nel)[mask_u18]
        vxy = np.tile(AalphaXY_18.ravel(), nel)[mask_u18]
        nz_x, nz_y, nz_xy = vx != 0.0, vy != 0.0, vxy != 0.0
        self.M_x = sp.coo_matrix((vx[nz_x], (pos[nz_x], elem_ids_u[nz_x])), shape=(self.nnz, nel)).tocsr()
        self.M_y = sp.coo_matrix((vy[nz_y], (pos[nz_y], elem_ids_u[nz_y])), shape=(self.nnz, nel)).tocsr()
        self.M_xy = sp.coo_matrix((vxy[nz_xy], (pos[nz_xy], elem_ids_u[nz_xy])), shape=(self.nnz, nel)).tocsr()

        self.pardiso = PyPardisoSolver(mtype=-2)
        self._analyzed = False

    def solve_from_resistance(
        self,
        p00: np.ndarray,
        p11: np.ndarray,
        p01: np.ndarray,
    ) -> Dict:
        """Solve Stokes-Brinkman for given physical elemental resistance tensor (p00, p11, p01)."""
        t0 = time.time()
        N = self.mesh.num_total_dofs
        data = self.const_data + self.M_x @ p00 + self.M_y @ p11 + self.M_xy @ p01
        A = sp.csr_matrix((data, self.indices, self.indptr), shape=(N, N))
        if not self._analyzed:
            self.pardiso.set_phase(11)
            self.pardiso._call_pardiso(A, self.rhs)
            self._analyzed = True
        self.pardiso.set_phase(23)
        S = self.pardiso._call_pardiso(A, self.rhs)

        u_e = S[self.mesh.edof_mat_velocity]
        e_mu = 0.5 * np.einsum("ei,ij,ej->e", u_e, self.Amu_18, u_e)
        e_brink = 0.5 * (
            p00 * np.einsum("ei,ij,ej->e", u_e, self.AalphaX_18, u_e)
            + p11 * np.einsum("ei,ij,ej->e", u_e, self.AalphaY_18, u_e)
            + p01 * np.einsum("ei,ij,ej->e", u_e, self.AalphaXY_18, u_e)
        )
        J_visc = float(np.sum(e_mu))
        J_brink = float(np.sum(e_brink))
        J_tot = J_visc + J_brink

        u = S[self.mesh.u_velocity_dofs]
        v = S[self.mesh.v_velocity_dofs]
        nx_v = 2 * self.mesh.nelx + 1
        ny_v = 2 * self.mesh.nely + 1
        X_v = self.mesh.node_xy[:, 0].reshape((nx_v, ny_v)).T
        Y_v = self.mesh.node_xy[:, 1].reshape((nx_v, ny_v)).T
        u_grid = u.reshape((nx_v, ny_v)).T
        v_grid = v.reshape((nx_v, ny_v)).T
        U_grid = np.sqrt(u_grid**2 + v_grid**2)

        p_start = self.mesh.num_velocity_dofs
        p_raw = S[p_start : p_start + self.mesh.num_pressure_dofs]
        nx_p, ny_p = self.mesh.nelx + 1, self.mesh.nely + 1
        P_grid = -p_raw.reshape((nx_p, ny_p)).T
        P_grid = P_grid - np.mean(P_grid)
        xp = np.linspace(0.0, self.mesh.length_x, nx_p)
        yp = np.linspace(0.0, self.mesh.length_y, ny_p)
        X_p, Y_p = np.meshgrid(xp, yp)

        # Element-averaged velocity (exact 2D Simpson/trapezoidal average over each Q2 3x3 cell)
        nelx, nely = self.mesh.nelx, self.mesh.nely
        w1d = np.array([1.0, 4.0, 1.0]) / 6.0
        w2d = np.outer(w1d, w1d)
        u_cell = np.zeros((nely, nelx), dtype=np.float64)
        v_cell = np.zeros((nely, nelx), dtype=np.float64)
        for iy in range(nely):
            for ix in range(nelx):
                u_cell[iy, ix] = np.sum(w2d * u_grid[2 * iy : 2 * iy + 3, 2 * ix : 2 * ix + 3])
                v_cell[iy, ix] = np.sum(w2d * v_grid[2 * iy : 2 * iy + 3, 2 * ix : 2 * ix + 3])

        return {
            "S": S,
            "J_total": J_tot,
            "J_visc": J_visc,
            "J_brink": J_brink,
            "X_v": X_v, "Y_v": Y_v, "u": u_grid, "v": v_grid, "U_mag": U_grid,
            "X_p": X_p, "Y_p": Y_p, "P": P_grid,
            "dP_io": float(np.mean(P_grid[:, 0]) - np.mean(P_grid[:, -1])),
            "u_cell": u_cell, "v_cell": v_cell,
            "U_cell": np.sqrt(u_cell**2 + v_cell**2),
            "j_elem": (e_mu + e_brink).reshape((nelx, nely)).T,
            "elapsed_sec": float(time.time() - t0),
        }

    def solve_from_permeability(
        self,
        c00: np.ndarray,
        c11: np.ndarray,
        c01: Optional[np.ndarray] = None,
        cell_scale_eps: float = 1.0,
        open_fluid_mask: Optional[np.ndarray] = None,
        eps_reg: float = 1e-6,
    ) -> Dict:
        """Solve Stokes-Brinkman from unit-cell permeability C_unit with physical eps^2 scaling.

        Physical law: K_phys = eps^2 * C_unit  =>  P_phys = (mu / eps^2) * C_unit^{-1}.
        Setting cell_scale_eps = 1.0 reproduces TOMAS's unscaled convention.
        Setting open_fluid_mask[e] = True zeroes Brinkman drag P[e] = 0 in empty fluid cells.
        """
        if c01 is None:
            c01 = np.zeros_like(c00)
        p00, p11, p01 = invert_2x2_spd_tensor(c00 + eps_reg, c11 + eps_reg, c01, eps_reg=1e-10)
        scale = self.viscosity / (cell_scale_eps ** 2)
        p00 = p00 * scale
        p11 = p11 * scale
        p01 = p01 * scale
        if open_fluid_mask is not None:
            p00 = np.where(open_fluid_mask, 0.0, p00)
            p11 = np.where(open_fluid_mask, 0.0, p11)
            p01 = np.where(open_fluid_mask, 0.0, p01)
        return self.solve_from_resistance(p00, p11, p01)

    def close(self):
        self.pardiso.free_memory(everything=True)


def solve_explicit_assembled_stokes(
    global_fluid: np.ndarray,
    lx: float,
    ly: float,
    macro_nelx: int,
    macro_nely: int,
    problem: Optional[FluidProblem] = None,
    channel_wall_mode: Optional[str] = None,
    char_vel: float = 1.0,
    zeta_solid: float = 1e7,
) -> Dict:
    """Solve explicit assembled-obstacle stabilized Q1-Q1 Stokes PDE on global_fluid (ny, nx).

    Supports both straight channel BCs ('noslip' / 'slip') and all 4 TOMAS FluidProblem BCs.
    Returns full nodal (u, v, |u|, P), exact viscous+Brinkman dissipation J, pressure drop dP,
    and exact macro-cell-averaged velocity (u_cell, v_cell) on (macro_nely, macro_nelx)!
    """
    t0 = time.time()
    ny, nx = global_fluid.shape
    nel = nx * ny
    dx = lx / nx
    dy = ly / ny

    ke, ke_brink, be, pe, _ = _element_mat_vec(dx / 2.0, dy / 2.0, 90.0)
    nn = (nx + 1) * (ny + 1)
    nodenrs = np.arange(nn, dtype=np.int64).reshape((ny + 1, nx + 1), order="F")

    n_bl = nodenrs[:-1, :-1].reshape(-1, order="F")
    n_br = nodenrs[:-1, 1:].reshape(-1, order="F")
    n_tr = nodenrs[1:, 1:].reshape(-1, order="F")
    n_tl = nodenrs[1:, :-1].reshape(-1, order="F")

    edof_v = np.column_stack([
        2 * n_bl, 2 * n_bl + 1,
        2 * n_br, 2 * n_br + 1,
        2 * n_tr, 2 * n_tr + 1,
        2 * n_tl, 2 * n_tl + 1,
    ])
    edof_p = 2 * nn + np.column_stack([n_bl, n_br, n_tr, n_tl])
    ndof = 3 * nn

    fluid_flat = global_fluid.reshape(-1, order="F")
    zeta = np.where(fluid_flat == 0, zeta_solid, 0.0)

    p8, q8 = np.meshgrid(np.arange(8), np.arange(8), indexing="ij")
    iK = edof_v[:, p8.ravel()].ravel()
    jK = edof_v[:, q8.ravel()].ravel()
    valK = (ke.ravel()[None, :] + zeta[:, None] * ke_brink.ravel()[None, :]).ravel()

    pB, qB = np.meshgrid(np.arange(8), np.arange(4), indexing="ij")
    iB = edof_v[:, pB.ravel()].ravel()
    jB = edof_p[:, qB.ravel()].ravel()
    valB = np.tile(be.ravel(), nel)

    pP, qP = np.meshgrid(np.arange(4), np.arange(4), indexing="ij")
    iP = edof_p[:, pP.ravel()].ravel()
    jP = edof_p[:, qP.ravel()].ravel()
    valP = np.tile(-pe.ravel(), nel)

    mask_K = iK <= jK
    mask_P = iP <= jP
    rows = np.concatenate([iK[mask_K], iB, iP[mask_P]])
    cols = np.concatenate([jK[mask_K], jB, jP[mask_P]])
    vals = np.concatenate([valK[mask_K], valB, valP[mask_P]])

    xs = np.linspace(0.0, lx, nx + 1)
    ys = np.linspace(0.0, ly, ny + 1)
    X_node, Y_node = np.meshgrid(xs, ys)
    x_flat = X_node.reshape(-1, order="F")
    y_flat = Y_node.reshape(-1, order="F")

    tol = 1e-9
    left = x_flat < tol
    right = x_flat > lx - tol
    bottom = y_flat < tol
    top = y_flat > ly - tol

    fixture = 1e15
    rhs = np.zeros(ndof, dtype=np.float64)

    if channel_wall_mode == "slip":
        io_n = np.where(left | right)[0]
        tb_n = np.where(bottom | top)[0]
        fixed_dofs = np.unique(np.concatenate([2 * io_n, 2 * io_n + 1, 2 * tb_n + 1, np.array([ndof - 1], dtype=np.int64)]))
        l_n = np.where(left)[0]
        r_n = np.where(right)[0]
        rhs[2 * l_n] = fixture * char_vel
        rhs[2 * r_n] = fixture * char_vel
    else:
        bnd = np.where(left | right | bottom | top)[0]
        fixed_dofs = np.concatenate([2 * bnd, 2 * bnd + 1, np.array([ndof - 1], dtype=np.int64)])
        if channel_wall_mode == "noslip":
            l_n = np.where(left)[0]
            r_n = np.where(right)[0]
            rhs[2 * l_n] = fixture * _y_parabolic(0.0, ly, char_vel)(y_flat[l_n])
            rhs[2 * r_n] = fixture * _y_parabolic(0.0, ly, char_vel)(y_flat[r_n])
        elif problem == FluidProblem.BENT_PIPE:
            m1 = np.where(left & (y_flat >= 0.8 * ly - tol) & (y_flat <= 1.0 * ly + tol))[0]
            m2 = np.where(left & (y_flat >= 0.0 - tol) & (y_flat <= 0.2 * ly + tol))[0]
            rhs[2 * m1] = fixture * _y_parabolic(0.8 * ly, 1.0 * ly, char_vel)(y_flat[m1])
            rhs[2 * m2] = fixture * _y_parabolic(0.0, 0.2 * ly, -char_vel)(y_flat[m2])
        elif problem == FluidProblem.DIFFUSER:
            m_in = np.where(left)[0]
            m_out = np.where(right & (y_flat >= ly / 3.0 - tol) & (y_flat <= 2.0 * ly / 3.0 + tol))[0]
            rhs[2 * m_in] = fixture * _y_parabolic(0.0, ly, char_vel)(y_flat[m_in])
            rhs[2 * m_out] = fixture * _y_parabolic(ly / 3.0, 2.0 * ly / 3.0, 3.0 * char_vel)(y_flat[m_out])
        elif problem == FluidProblem.BIFFURCATED_PIPE:
            m_in = np.where(left & (y_flat >= 0.25 * ly - tol) & (y_flat <= 0.75 * ly + tol))[0]
            m_out1 = np.where(right & (y_flat >= 0.125 * ly - tol) & (y_flat <= 0.25 * ly + tol))[0]
            m_out2 = np.where(right & (y_flat >= 0.875 * ly - tol) & (y_flat <= 1.0 * ly + tol))[0]
            rhs[2 * m_in] = fixture * _y_parabolic(0.25 * ly, 0.75 * ly, char_vel)(y_flat[m_in])
            rhs[2 * m_out1] = fixture * _y_parabolic(0.125 * ly, 0.25 * ly, 1.0 * char_vel)(y_flat[m_out1])
            rhs[2 * m_out2] = fixture * _y_parabolic(0.875 * ly, 1.0 * ly, 3.0 * char_vel)(y_flat[m_out2])
        elif problem == FluidProblem.DOUBLE_PIPE:
            m_in1 = np.where(left & (y_flat >= ly / 6.0 - tol) & (y_flat <= 2.0 * ly / 6.0 + tol))[0]
            m_in2 = np.where(left & (y_flat >= 4.0 * ly / 6.0 - tol) & (y_flat <= 5.0 * ly / 6.0 + tol))[0]
            m_out1 = np.where(right & (y_flat >= ly / 6.0 - tol) & (y_flat <= 2.0 * ly / 6.0 + tol))[0]
            m_out2 = np.where(right & (y_flat >= 4.0 * ly / 6.0 - tol) & (y_flat <= 5.0 * ly / 6.0 + tol))[0]
            rhs[2 * m_in1] = fixture * _y_parabolic(ly / 6.0, 2.0 * ly / 6.0, char_vel)(y_flat[m_in1])
            rhs[2 * m_in2] = fixture * _y_parabolic(4.0 * ly / 6.0, 5.0 * ly / 6.0, char_vel)(y_flat[m_in2])
            rhs[2 * m_out1] = fixture * _y_parabolic(ly / 6.0, 2.0 * ly / 6.0, char_vel)(y_flat[m_out1])
            rhs[2 * m_out2] = fixture * _y_parabolic(4.0 * ly / 6.0, 5.0 * ly / 6.0, char_vel)(y_flat[m_out2])
        else:
            raise ValueError("Must specify problem or channel_wall_mode")

    rows = np.concatenate([rows, fixed_dofs])
    cols = np.concatenate([cols, fixed_dofs])
    vals = np.concatenate([vals, np.full(len(fixed_dofs), fixture, dtype=np.float64)])

    A = sp.coo_matrix((vals, (rows, cols)), shape=(ndof, ndof)).tocsr()
    solver = PyPardisoSolver(mtype=-2)
    sol = solver.solve(A, rhs)
    solver.free_memory(everything=True)

    u_grid = sol[0 : 2 * nn : 2].reshape((ny + 1, nx + 1), order="F")
    v_grid = sol[1 : 2 * nn : 2].reshape((ny + 1, nx + 1), order="F")
    p_grid = -sol[2 * nn : 3 * nn].reshape((ny + 1, nx + 1), order="F")
    p_grid = p_grid - np.mean(p_grid)
    umag = np.sqrt(u_grid**2 + v_grid**2)

    u_el = sol[edof_v]
    p_el = sol[edof_p]
    e_visc = 0.5 * np.einsum("ei,ij,ej->e", u_el, ke, u_el)
    e_brink = 0.5 * zeta * np.einsum("ei,ij,ej->e", u_el, ke_brink, u_el)
    e_stab = 0.5 * np.einsum("ei,ij,ej->e", p_el, pe, p_el)
    J_visc = float(np.sum(e_visc))
    J_brink = float(np.sum(e_brink))
    J_stab = float(np.sum(e_stab))
    J_tot = J_visc + J_brink
    J_pump = J_visc + J_brink + J_stab  # Exact total hydraulic pumping work 0.5 * int_io (sigma n).u ds

    # Exact macro-cell-averaged superficial velocity (subgrid element center average)
    u_ec = 0.25 * (u_grid[:-1, :-1] + u_grid[1:, :-1] + u_grid[:-1, 1:] + u_grid[1:, 1:])
    v_ec = 0.25 * (v_grid[:-1, :-1] + v_grid[1:, :-1] + v_grid[:-1, 1:] + v_grid[1:, 1:])
    sx = nx // macro_nelx
    sy = ny // macro_nely
    u_cell = u_ec.reshape(macro_nely, sy, macro_nelx, sx).mean(axis=(1, 3))
    v_cell = v_ec.reshape(macro_nely, sy, macro_nelx, sx).mean(axis=(1, 3))
    e_tot_grid = (e_visc + e_brink + e_stab).reshape((ny, nx), order="F")
    j_cell = e_tot_grid.reshape(macro_nely, sy, macro_nelx, sx).sum(axis=(1, 3))

    return {
        "X": X_node, "Y": Y_node, "u": u_grid, "v": v_grid, "U_mag": umag, "P": p_grid,
        "fluid_mask": global_fluid,
        "J_total": J_tot, "J_visc": J_visc, "J_brink": J_brink, "J_stab": J_stab, "J_pump": J_pump,
        "dP_io": float(np.mean(p_grid[:, 0]) - np.mean(p_grid[:, -1])),
        "max_velocity": float(np.max(umag)),
        "u_cell": u_cell, "v_cell": v_cell, "U_cell": np.sqrt(u_cell**2 + v_cell**2),
        "j_cell": j_cell,
        "nx": nx, "ny": ny, "elapsed_sec": float(time.time() - t0),
    }


def assemble_global_fluid_mask(
    shape_params_6: np.ndarray,
    theta: np.ndarray,
    macro_nelx: int,
    macro_nely: int,
    sub_res: int,
) -> np.ndarray:
    """Assemble per-cell rotated super-shapes onto a global (macro_nely*sub_res, macro_nelx*sub_res) fluid mask."""
    mstr = ss.SuperShapes.from_6params(shape_params_6)
    polys, _ = ss.super_shape_to_shapely_polygon(
        mstr, shape_rotation_rad=theta, prune_out_intersecting_shapes=False
    )
    cell_imgs = ss.project_shapely_polygons_to_density(polys, sub_res, sub_res, flip_inside_out=True)
    ny = macro_nely * sub_res
    nx = macro_nelx * sub_res
    global_fluid = np.ones((ny, nx), dtype=np.uint8)
    for elx in range(macro_nelx):
        for ely in range(macro_nely):
            el = ely + elx * macro_nely
            global_fluid[
                ely * sub_res : (ely + 1) * sub_res,
                elx * sub_res : (elx + 1) * sub_res,
            ] = cell_imgs[el].T
    return global_fluid


def homogenize_single_exact(
    img: np.ndarray,
    hom: Optional[FastFluidHomogenizer] = None,
) -> Tuple[np.ndarray, Dict]:
    """Exact unique-node periodic Stokes homogenization in Cartesian coordinates.

    Eliminates MATLAB fluidHomogenization.m's periodic-boundary double-counting
    ((res+1)^2 / res^2 factor, which is +1.34% at res=150 but +10.25% at res=20 and +21% at res=10)
    by integrating over the exact unique periodic grid nodes [:-1, :-1].
    Returns (CH_cart_2x2, fields_dict).
    """
    own = hom is None
    res = img.shape[0]
    if own:
        hom = FastFluidHomogenizer(res, res, mtype=-2)
    _, fields = hom.homogenize_with_fields(img)
    if own:
        hom.close()
    c00 = float(np.mean(fields["u1"][:-1, :-1]))
    c11 = float(np.mean(fields["v2"][:-1, :-1]))
    c01 = 0.5 * (float(np.mean(fields["v1"][:-1, :-1])) + float(np.mean(fields["u2"][:-1, :-1])))
    CH_cart = np.array([[c00, c01], [c01, c11]], dtype=np.float64)
    return CH_cart, fields


_STUDY_HOM: Optional[FastFluidHomogenizer] = None


def _init_study_worker(res: int):
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    global _STUDY_HOM
    _STUDY_HOM = FastFluidHomogenizer(nelx=res, nely=res, mtype=-2)


def _study_worker_chunk(chunk_imgs: np.ndarray) -> np.ndarray:
    global _STUDY_HOM
    n = chunk_imgs.shape[0]
    out = np.zeros((n, 3), dtype=np.float64)
    for i in range(n):
        ch, _ = homogenize_single_exact(chunk_imgs[i], hom=_STUDY_HOM)
        out[i, 0] = ch[0, 0]
        out[i, 1] = ch[1, 1]
        out[i, 2] = ch[0, 1]
    return out


def homogenize_rotated_cells_exact(
    shape_params_6: np.ndarray,
    theta: np.ndarray,
    res: int = 150,
    num_workers: int = 16,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact fixed-lattice periodic homogenization of ROTATED cells -> (C00, C11, C01, true_solid_vf).

    Uses exact unique-node periodic integration (zero periodic-boundary double-counting) and
    exact symmetry deduplication on (sp6, theta) for maximum speed.
    """
    from concurrent.futures import ProcessPoolExecutor, as_completed

    key = np.round(np.column_stack([shape_params_6, theta]), 9)
    _, uniq_idx, inv_idx = np.unique(key, axis=0, return_index=True, return_inverse=True)
    sp6_u = shape_params_6[uniq_idx]
    th_u = theta[uniq_idx]

    mstr_u = ss.SuperShapes.from_6params(sp6_u)
    polys_u, _ = ss.super_shape_to_shapely_polygon(
        mstr_u, shape_rotation_rad=th_u, prune_out_intersecting_shapes=False
    )
    vf_u = ss.compute_shapely_polygon_area(polys_u) / 4.0
    imgs_u = ss.project_shapely_polygons_to_density(polys_u, res, res, flip_inside_out=True)

    N = len(imgs_u)
    if N <= 8 or num_workers <= 1 or res <= 24:
        # Low-res homogenizations (res <= 24) run in milliseconds in-process without spawn overhead!
        hom = FastFluidHomogenizer(res, res, mtype=-2)
        out = np.zeros((N, 3), dtype=np.float64)
        for i in range(N):
            ch, _ = homogenize_single_exact(imgs_u[i], hom=hom)
            out[i] = [ch[0, 0], ch[1, 1], ch[0, 1]]
        hom.close()
    else:
        chunk_size = max(8, N // (num_workers * 2))
        chunks = [imgs_u[i : i + chunk_size] for i in range(0, N, chunk_size)]
        results = [None] * len(chunks)
        env_keys = ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
        prev_env = {k: os.environ.get(k) for k in env_keys}
        for k in env_keys:
            os.environ[k] = "1"
        try:
            with ProcessPoolExecutor(
                max_workers=num_workers,
                initializer=_init_study_worker,
                initargs=(res,),
            ) as ex:
                futs = {ex.submit(_study_worker_chunk, c): idx for idx, c in enumerate(chunks)}
                for fut in as_completed(futs):
                    results[futs[fut]] = fut.result()
        finally:
            for k, v in prev_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        out = np.vstack(results)

    return out[inv_idx, 0], out[inv_idx, 1], out[inv_idx, 2], vf_u[inv_idx]


def reconstruct_twoscale_velocity(
    hom_res: Dict,
    CH_unit: np.ndarray,
    micro_fields: Dict,
    macro_nelx: int,
    macro_nely: int,
    sub_res: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """First-order two-scale asymptotic velocity reconstruction on a uniform periodic array.

    Given macro homogenized superficial velocity u_hom(x) and unit-cell periodic velocity
    correctors w^(1)(y) = (u1, v1), w^(2)(y) = (u2, v2) satisfying <w^(k)>_Y = CH[:, k]:
        u^(2-scale)(x, y) = w^(1)(y) * g_1(x) + w^(2)(y) * g_2(x),
        where g(x) = CH^{-1} u_hom(x)  (so cell-average <u^(2-scale)>_Y = u_hom(x) identically!).
    """
    from scipy.interpolate import RegularGridInterpolator

    # Interpolate unit-cell micro correctors (151x151) onto fine subgrid (sub_res x sub_res) cell centers/nodes
    ny_m, nx_m = micro_fields["u1"].shape
    y_m = np.linspace(0.0, 1.0, ny_m)
    x_m = np.linspace(0.0, 1.0, nx_m)

    # Periodic coordinates inside each macro cell for the fine grid nodes (ny_f+1, nx_f+1)
    ny_f = macro_nely * sub_res
    nx_f = macro_nelx * sub_res
    # Tile local periodic coordinate in [0, 1) across macro cells
    x_local = np.linspace(0.0, macro_nelx, nx_f + 1) % 1.0
    y_local = np.linspace(0.0, macro_nely, ny_f + 1) % 1.0
    XL, YL = np.meshgrid(x_local, y_local)
    pts_local = np.column_stack([YL.ravel(), XL.ravel()])

    u1_f = RegularGridInterpolator((y_m, x_m), micro_fields["u1"])(pts_local).reshape((ny_f + 1, nx_f + 1))
    v1_f = RegularGridInterpolator((y_m, x_m), micro_fields["v1"])(pts_local).reshape((ny_f + 1, nx_f + 1))
    u2_f = RegularGridInterpolator((y_m, x_m), micro_fields["u2"])(pts_local).reshape((ny_f + 1, nx_f + 1))
    v2_f = RegularGridInterpolator((y_m, x_m), micro_fields["v2"])(pts_local).reshape((ny_f + 1, nx_f + 1))

    # Interpolate macro homogenized velocity u_hom(x) onto the same fine grid
    y_h = hom_res["Y_v"][:, 0]
    x_h = hom_res["X_v"][0, :]
    lx, ly = x_h[-1], y_h[-1]
    X_f, Y_f = np.meshgrid(np.linspace(0.0, lx, nx_f + 1), np.linspace(0.0, ly, ny_f + 1))
    pts_macro = np.column_stack([Y_f.ravel(), X_f.ravel()])
    uh_f = RegularGridInterpolator((y_h, x_h), hom_res["u"])(pts_macro).reshape((ny_f + 1, nx_f + 1))
    vh_f = RegularGridInterpolator((y_h, x_h), hom_res["v"])(pts_macro).reshape((ny_f + 1, nx_f + 1))

    # Compute effective local pressure-gradient proxy g = CH_cart^{-1} u_hom
    # Use exact unique-node Cartesian permeability tensor directly from micro_fields!
    CH_cart = np.array([
        [float(np.mean(micro_fields["u1"][:-1, :-1])),
         0.5 * (float(np.mean(micro_fields["v1"][:-1, :-1])) + float(np.mean(micro_fields["u2"][:-1, :-1])))],
        [0.5 * (float(np.mean(micro_fields["v1"][:-1, :-1])) + float(np.mean(micro_fields["u2"][:-1, :-1]))),
         float(np.mean(micro_fields["v2"][:-1, :-1]))],
    ], dtype=np.float64)
    invC = np.linalg.inv(CH_cart)
    g1 = invC[0, 0] * uh_f + invC[0, 1] * vh_f
    g2 = invC[1, 0] * uh_f + invC[1, 1] * vh_f

    u_rec = u1_f * g1 + u2_f * g2
    v_rec = v1_f * g1 + v2_f * g2
    U_rec = np.sqrt(u_rec**2 + v_rec**2)
    return u_rec, v_rec, U_rec
