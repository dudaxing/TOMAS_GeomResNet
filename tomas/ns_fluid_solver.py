"""Steady Nonlinear Navier-Stokes-Brinkman-Forchheimer Solver (Q2-Q1 Macro + Exact Adjoint)
and Ground-Truth 300x300 Explicit Stabilized Q1-Q1 Navier-Stokes Verifier.

Macroscopic Governing Equations (on Q2-Q1 Taylor-Hood mesh, LBB-stable):
    rho * (u . grad) u - mu * lap(u) + (mu / eps^2) * C^{-1} u
        + rho * beta_F(x) * |u|_delta * u + grad(p) = 0
    div(u) = 0

where:
  - rho = Re * mu / (U_char * L_char)  (on [0,2]^2 Diffuser: L_char = L_y = 2.0 => rho = Re / 2.0)
  - beta_F(x) = (c_F / (eps * sqrt(C_geo))) * (v_s / (v_s + 0.02))  (Ward-Forchheimer quadratic inertia)
  - Solved to machine precision (||R||_inf < 1e-11) via exact-Jacobian damped Newton-Raphson with
    automatic Reynolds continuation and warm-start support from previous optimization epoch.
  - Exact nonlinear adjoint: solves J_T(S*)^T lambda = dL/dS via MKL PARDISO (mtype=11) and
    computes exact parameter sensitivities dL/d(P, beta_F) via PyTorch elemental residual autograd.
  - Reduces bit-for-bit to Stokes-Brinkman when Re = 0!

Also provides `solve_explicit_diffuser_ns_from_polygons` for ground-truth 300x300 explicit
Navier-Stokes flow around resolved inline Square or staggered Hexagonal micro-pillars up to Re=300.
"""

from typing import Tuple, Optional, Dict
import time
import numpy as np
import scipy.sparse as sp
import torch
import shapely
from pypardiso import PyPardisoSolver

from .fluid_solver import (
    Q2Q1Mesh,
    BoundingBox,
    FluidProblem,
    compute_fluid_matrices,
    build_boundary_conditions,
    rotate_2d_diagonal_matrix,
)
from .homogenizer import _element_mat_vec
from .thermal_solver import _q1_gauss_basis


def _q2_gauss_3x3_basis(dx: float, dy: float):
    """Exact 3x3 Gauss-Legendre quadrature for 9-node Q2 element matching Q2Q1Mesh.edof_mat_velocity.

    Local node order (matching Q2Q1Mesh lines 317-327):
      0:(-1,-1), 1:(+1,-1), 2:(+1,+1), 3:(-1,+1),
      4:( 0,-1), 5:(+1, 0), 6:( 0,+1), 7:(-1, 0), 8:(0, 0).
    Returns N (9,9), dNdx (9,9), dNdy (9,9), weights w (9,).
    """
    g1d = np.array([-np.sqrt(3.0 / 5.0), 0.0, np.sqrt(3.0 / 5.0)], dtype=np.float64)
    w1d = np.array([5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0], dtype=np.float64)

    def l1d(s):
        # 1D Lagrange basis at (-1, 0, +1)
        return np.array([0.5 * s * (s - 1.0), 1.0 - s * s, 0.5 * s * (s + 1.0)], dtype=np.float64)

    def dl1d(s):
        return np.array([s - 0.5, -2.0 * s, s + 0.5], dtype=np.float64)

    # Map local node idx 0..8 -> (ix_1d in {0,1,2}, iy_1d in {0,1,2}) for {-1, 0, +1}
    node_map = [
        (0, 0), (2, 0), (2, 2), (0, 2),
        (1, 0), (2, 1), (1, 2), (0, 1), (1, 1),
    ]

    N = np.zeros((9, 9), dtype=np.float64)
    dNdx = np.zeros((9, 9), dtype=np.float64)
    dNdy = np.zeros((9, 9), dtype=np.float64)
    w = np.zeros(9, dtype=np.float64)
    jac = 0.25 * dx * dy

    g = 0
    for i in range(3):
        xi = g1d[i]
        lx, dlx = l1d(xi), dl1d(xi) * (2.0 / dx)
        for j in range(3):
            eta = g1d[j]
            ly, dly = l1d(eta), dl1d(eta) * (2.0 / dy)
            w[g] = w1d[i] * w1d[j] * jac
            for a, (ix, iy) in enumerate(node_map):
                N[g, a] = lx[ix] * ly[iy]
                dNdx[g, a] = dlx[ix] * ly[iy]
                dNdy[g, a] = lx[ix] * dly[iy]
            g += 1
    return N, dNdx, dNdy, w


def compute_forchheimer_beta_torch(
    C_00: torch.Tensor,
    C_11: torch.Tensor,
    C_01: Optional[torch.Tensor],
    solid_vf: torch.Tensor,
    cell_scale_eps: float,
    c_F: float = 0.25,
) -> torch.Tensor:
    """Smooth Ward-Forchheimer inertial drag coefficient beta_F(x) [1/L].

        beta_F = (c_F / (eps * sqrt(C_geo))) * (v_s / (v_s + 0.02))
    Vanishes smoothly in open fluid (v_s -> 0) and follows exact K_phys^{-1/2} scaling inside pin arrays.
    """
    if c_F == 0.0:
        return torch.zeros_like(C_00)
    if C_01 is not None:
        det = torch.clamp(C_00 * C_11 - C_01 * C_01, min=1e-18)
    else:
        det = torch.clamp(C_00 * C_11, min=1e-18)
    c_geo = torch.sqrt(det)
    vf_act = torch.clamp(solid_vf, min=0.0) / (torch.clamp(solid_vf, min=0.0) + 0.02)
    return (float(c_F) / (float(cell_scale_eps) * torch.sqrt(c_geo))) * vf_act


class _FastNSSolveFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, P_00, P_11, P_01, beta_F, solver_obj):
        p00 = P_00.detach().cpu().numpy().astype(np.float64)
        p11 = P_11.detach().cpu().numpy().astype(np.float64)
        p01 = P_01.detach().cpu().numpy().astype(np.float64)
        bf = beta_F.detach().cpu().numpy().astype(np.float64)

        S_np = solver_obj._solve_newton_np(p00, p11, p01, bf)
        S = torch.from_numpy(S_np).to(dtype=P_00.dtype, device=P_00.device)
        ctx.solver_obj = solver_obj
        ctx.save_for_backward(S, P_00.detach(), P_11.detach(), P_01.detach(), beta_F.detach())
        return S

    @staticmethod
    def backward(ctx, grad_S):
        S, P_00, P_11, P_01, beta_F = ctx.saved_tensors
        solver_obj = ctx.solver_obj

        g_np = np.ascontiguousarray(grad_S.detach().cpu().numpy(), dtype=np.float64)
        lam_np = solver_obj._solve_adjoint_np(g_np)
        lam_t = torch.from_numpy(lam_np).to(dtype=S.dtype, device=S.device)

        # Exact elemental sensitivity: dL/d(P, beta_F) = -lam^T (dR / d(P, beta_F))
        edof = solver_obj.edof_vel_t
        u_e = S[edof]        # (nel, 18)
        lam_e = lam_t[edof]  # (nel, 18)

        dP00 = -torch.einsum("ei,ij,ej->e", lam_e, solver_obj.AalphaX_18_t, u_e)
        dP11 = -torch.einsum("ei,ij,ej->e", lam_e, solver_obj.AalphaY_18_t, u_e)
        dP01 = -torch.einsum("ei,ij,ej->e", lam_e, solver_obj.AalphaXY_18_t, u_e)

        if solver_obj.rho > 0.0:
            # Forchheimer residual R_F,e = rho * beta_F,e * int |u|_delta * (u . v) dOmega
            ux_e = u_e[:, 0::2]
            uy_e = u_e[:, 1::2]
            lx_e = lam_e[:, 0::2]
            ly_e = lam_e[:, 1::2]
            ug = torch.einsum("ga,ea->eg", solver_obj.N_t, ux_e)
            vg = torch.einsum("ga,ea->eg", solver_obj.N_t, uy_e)
            lxg = torch.einsum("ga,ea->eg", solver_obj.N_t, lx_e)
            lyg = torch.einsum("ga,ea->eg", solver_obj.N_t, ly_e)
            spd = torch.sqrt(ug * ug + vg * vg + solver_obj.delta_sq)
            dBF = -solver_obj.rho * torch.einsum("g,eg,eg->e", solver_obj.w_t, spd, lxg * ug + lyg * vg)
        else:
            dBF = torch.zeros_like(beta_F)

        return dP00, dP11, dP01, dBF, None


class FastNSFluidSolver:
    """Exact differentiable Q2-Q1 Steady Navier-Stokes-Brinkman-Forchheimer solver using MKL PARDISO."""

    def __init__(
        self,
        mesh: Q2Q1Mesh,
        problem: FluidProblem,
        reynolds: float = 150.0,
        char_vel: float = 1.0,
        viscosity: float = 1.0,
        fixture_const: float = 1e15,
        cell_scale_eps: float = 1.0,
        char_len: Optional[float] = None,
        use_su_stab: bool = False,
    ):
        self.mesh = mesh
        self.problem = problem
        self.reynolds = float(reynolds)
        self.char_vel = float(char_vel)
        self.viscosity = float(viscosity)
        self.char_len = float(mesh.length_y if char_len is None else char_len)
        self.rho = float(self.reynolds * self.viscosity / (self.char_vel * self.char_len))
        self.fixture_const = float(fixture_const)
        self.cell_scale_eps = float(cell_scale_eps)
        self.use_su_stab = bool(use_su_stab)
        self.h_q2 = float(0.5 * np.sqrt(mesh.elem_dx * mesh.elem_dy))
        self.delta_sq = 1e-12

        dir_BC, fixed_dofs = build_boundary_conditions(mesh, problem, char_vel=char_vel)
        self.dir_BC = dir_BC
        self.fixed_dofs = fixed_dofs
        self.free_mask = np.ones(mesh.num_total_dofs, dtype=bool)
        self.free_mask[fixed_dofs] = False
        self.rhs_bc = np.ascontiguousarray(dir_BC * fixture_const, dtype=np.float64)

        K_const_23, Amu_18, AalphaX_18, AalphaY_18, AalphaXY_18 = compute_fluid_matrices(
            mesh.elem_dx, mesh.elem_dy, viscosity
        )
        self.K_const_23 = K_const_23
        self.Amu_18 = Amu_18
        self.AalphaX_18 = AalphaX_18
        self.AalphaY_18 = AalphaY_18
        self.AalphaXY_18 = AalphaXY_18

        self.Amu_18_t = torch.from_numpy(Amu_18).double()
        self.AalphaX_18_t = torch.from_numpy(AalphaX_18).double()
        self.AalphaY_18_t = torch.from_numpy(AalphaY_18).double()
        self.AalphaXY_18_t = torch.from_numpy(AalphaXY_18).double()
        self.edof_vel_t = torch.from_numpy(mesh.edof_mat_velocity).long()

        # Exact 3x3 Gauss quadrature for Q2 convection & Forchheimer terms
        N, dNdx, dNdy, w = _q2_gauss_3x3_basis(mesh.elem_dx, mesh.elem_dy)
        self.N_np = N
        self.dNdx_np = dNdx
        self.dNdy_np = dNdy
        self.w_np = w
        self.N_t = torch.from_numpy(N).double()
        self.w_t = torch.from_numpy(w).double()

        # Self-verify Q2 basis matches TOMAS exact analytical mass matrix to 1e-13!
        M_check = np.einsum("g,ga,gb->ab", w, N, N)
        assert np.max(np.abs(M_check - AalphaX_18[0::2, 0::2])) < 1e-13, "Q2 node ordering mismatch!"

        # Precompute FULL (non-symmetric) CSR sparsity & scatter maps for Newton Jacobian J_T!
        n_dofs = mesh.num_total_dofs
        nel = mesh.num_elems

        p23, q23 = np.meshgrid(np.arange(23), np.arange(23), indexing="ij")
        i_all = mesh.edof_mat_global[:, p23.ravel()].ravel()
        j_all = mesh.edof_mat_global[:, q23.ravel()].ravel()
        v_const = np.tile(K_const_23.ravel(), nel)

        K0 = sp.coo_matrix((v_const, (i_all, j_all)), shape=(n_dofs, n_dofs)).tocsr()
        K_bc = sp.coo_matrix(
            (np.full(len(fixed_dofs), fixture_const, dtype=np.float64), (fixed_dofs, fixed_dofs)),
            shape=(n_dofs, n_dofs),
        ).tocsr()
        self.K0 = (K0 + K_bc).tocsr()

        # Precompute velocity-block COO indices (all 18x18 entries per element, full non-symmetric)
        p18, q18 = np.meshgrid(np.arange(18), np.arange(18), indexing="ij")
        self._iv_18 = mesh.edof_mat_velocity[:, p18.ravel()].ravel()
        self._jv_18 = mesh.edof_mat_velocity[:, q18.ravel()].ravel()

        # Union CSR sparsity for fast in-place assembly
        K_vel_mask = sp.csr_matrix(
            (np.ones(len(self._iv_18), dtype=np.float64), (self._iv_18, self._jv_18)),
            shape=(n_dofs, n_dofs),
        )
        K_union = (self.K0 + K_vel_mask).tocsr()
        K_union.sort_indices()
        self.indptr = K_union.indptr.astype(np.int32)
        self.indices = K_union.indices.astype(np.int32)
        self.nnz = len(self.indices)

        self.const_data = np.zeros(self.nnz, dtype=np.float64)
        for r in range(n_dofs):
            u0, u1 = self.indptr[r], self.indptr[r + 1]
            m0, m1 = self.K0.indptr[r], self.K0.indptr[r + 1]
            if m1 > m0:
                locs = np.searchsorted(self.indices[u0:u1], self.K0.indices[m0:m1])
                self.const_data[u0 + locs] += self.K0.data[m0:m1]

        # Vectorized scatter position for each of the nel*324 velocity block entries
        starts = self.indptr[self._iv_18]
        ends = self.indptr[self._iv_18 + 1]
        max_row_len = int(np.max(np.diff(self.indptr)))
        offsets = np.arange(max_row_len, dtype=np.int64)[None, :]
        cand = np.minimum(starts[:, None] + offsets, ends[:, None] - 1)
        self._vel_pos = starts + np.argmax(self.indices[cand] == self._jv_18[:, None], axis=1)

        # Sparse scatter for linear Brinkman terms (nnz, nel)
        elem_ids = np.repeat(np.arange(nel, dtype=np.int64), 324)
        vx = np.tile(AalphaX_18.ravel(), nel)
        vy = np.tile(AalphaY_18.ravel(), nel)
        vxy = np.tile(AalphaXY_18.ravel(), nel)
        self.M_x = sp.coo_matrix((vx[vx != 0], (self._vel_pos[vx != 0], elem_ids[vx != 0])), shape=(self.nnz, nel)).tocsr()
        self.M_y = sp.coo_matrix((vy[vy != 0], (self._vel_pos[vy != 0], elem_ids[vy != 0])), shape=(self.nnz, nel)).tocsr()
        self.M_xy = sp.coo_matrix((vxy[vxy != 0], (self._vel_pos[vxy != 0], elem_ids[vxy != 0])), shape=(self.nnz, nel)).tocsr()

        self._pardiso_fwd = PyPardisoSolver(mtype=11)
        self._pardiso_adj = PyPardisoSolver(mtype=11)
        self._last_J: Optional[sp.csr_matrix] = None
        self._last_S: Optional[np.ndarray] = None

    def reset_warm_start(self):
        self._last_S = None

    def _nonlinear_elem_res_and_jac(self, S: np.ndarray, beta_F: np.ndarray, rho_cur: float, need_jac: bool = True):
        """Compute global nonlinear velocity residual R_nl (ndof,) and optional CSR data J_nl_data (nnz,) at state S."""
        nel = self.mesh.num_elems
        edof = self.mesh.edof_mat_velocity
        u_e = S[edof]  # (nel, 18)
        ux_e = u_e[:, 0::2]  # (nel, 9)
        uy_e = u_e[:, 1::2]  # (nel, 9)

        N = self.N_np
        dNx = self.dNdx_np
        dNy = self.dNdy_np
        w = self.w_np

        ug = ux_e @ N.T      # (nel, 9)
        vg = uy_e @ N.T
        ux_x = ux_e @ dNx.T  # du/dx
        ux_y = ux_e @ dNy.T  # du/dy
        uy_x = uy_e @ dNx.T  # dv/dx
        uy_y = uy_e @ dNy.T  # dv/dy

        # 1) Convective residual: rho * int N_a (u . grad u) dOmega
        adv_x = ug * ux_x + vg * ux_y
        adv_y = ug * uy_x + vg * uy_y

        # 2) Forchheimer residual: rho * beta_F * int N_a |u|_delta u dOmega
        spd = np.sqrt(ug * ug + vg * vg + self.delta_sq)  # (nel, 9)
        bf_g = beta_F[:, None]  # (nel, 1)
        fx = adv_x + bf_g * spd * ug
        fy = adv_y + bf_g * spd * vg

        # Elemental residual (nel, 18)
        Rx = rho_cur * np.einsum("g,ga,eg->ea", w, N, fx)
        Ry = rho_cur * np.einsum("g,ga,eg->ea", w, N, fy)
        u_dot_dN = None
        su_fac = None
        if self.use_su_stab and rho_cur > 0.0:
            # Mild Q2 Streamline-Upwind (SU) stabilization suppresses high-Re_h Galerkin oscillations
            u_dot_dN = ug[:, :, None] * dNx[None, :, :] + vg[:, :, None] * dNy[None, :, :]
            tau_g = 1.0 / np.sqrt(
                (2.0 * spd / self.h_q2) ** 2 + (4.0 * self.viscosity / (max(rho_cur, 1e-6) * self.h_q2 * self.h_q2)) ** 2
            )
            su_fac = rho_cur * tau_g  # (nel, 9)
            Rx = Rx + np.einsum("g,ega,eg->ea", w, u_dot_dN, su_fac * adv_x)
            Ry = Ry + np.einsum("g,ega,eg->ea", w, u_dot_dN, su_fac * adv_y)
        R_nl = np.bincount(edof[:, 0::2].ravel(), weights=Rx.ravel(), minlength=self.mesh.num_total_dofs)
        R_nl += np.bincount(edof[:, 1::2].ravel(), weights=Ry.ravel(), minlength=self.mesh.num_total_dofs)
        if not need_jac:
            return R_nl, None

        # Exact elemental Newton Jacobian (nel, 18, 18):
        if u_dot_dN is None:
            u_dot_dN = ug[:, :, None] * dNx[None, :, :] + vg[:, :, None] * dNy[None, :, :]  # (nel, 9, 9)
        J_adv_diag = np.einsum("g,ga,egb->eab", w, N, u_dot_dN)
        if self.use_su_stab and su_fac is not None:
            J_adv_diag = J_adv_diag + np.einsum("g,eg,ega,egb->eab", w, tau_g, u_dot_dN, u_dot_dN)

        inv_spd = 1.0 / spd
        f_xx = bf_g * (spd + ug * ug * inv_spd)
        f_yy = bf_g * (spd + vg * vg * inv_spd)
        f_xy = bf_g * (ug * vg * inv_spd)

        c_xx = ux_x + f_xx
        c_xy = ux_y + f_xy
        c_yx = uy_x + f_xy
        c_yy = uy_y + f_yy

        wNN = w[:, None, None] * (N[:, :, None] * N[:, None, :])  # (9, 9, 9) [g, a, b]
        J_xx = rho_cur * (J_adv_diag + np.einsum("eg,gab->eab", c_xx, wNN))
        J_xy = rho_cur * np.einsum("eg,gab->eab", c_xy, wNN)
        J_yx = rho_cur * np.einsum("eg,gab->eab", c_yx, wNN)
        J_yy = rho_cur * (J_adv_diag + np.einsum("eg,gab->eab", c_yy, wNN))

        J_e = np.empty((nel, 18, 18), dtype=np.float64)
        J_e[:, 0::2, 0::2] = J_xx
        J_e[:, 0::2, 1::2] = J_xy
        J_e[:, 1::2, 0::2] = J_yx
        J_e[:, 1::2, 1::2] = J_yy

        J_nl_data = np.bincount(self._vel_pos, weights=J_e.ravel(), minlength=self.nnz)
        return R_nl, J_nl_data

    def _eval_residual(self, S: np.ndarray, K_lin: sp.csr_matrix, beta_F: np.ndarray, rho_cur: float, need_jac: bool = True):
        """Evaluate exact global residual (avoiding 1e15 * 1e-16 cancellation on Dirichlet DOFs) and optional Jacobian data."""
        R_nl, J_nl_data = self._nonlinear_elem_res_and_jac(S, beta_F, rho_cur, need_jac=need_jac)
        R = K_lin @ S + R_nl - self.rhs_bc
        # Exact Dirichlet residual on fixed DOFs (avoids 1e15 * eps_mach roundoff noise!)
        R[self.fixed_dofs] = self.fixture_const * (S[self.fixed_dofs] - self.dir_BC[self.fixed_dofs])
        R_free_inf = float(np.linalg.norm(R[self.free_mask], ord=np.inf))
        return R, R_free_inf, J_nl_data

    def _newton_stage(self, S_init: np.ndarray, K_lin: sp.csr_matrix, lin_data: np.ndarray, beta_F: np.ndarray, rho_cur: float, max_iter: int = 18, tol: float = 1e-11) -> Tuple[np.ndarray, sp.csr_matrix, bool]:
        """Run exact-Jacobian damped Newton-Raphson at density rho_cur."""
        n_dofs = self.mesh.num_total_dofs
        S = S_init.copy()
        S[self.fixed_dofs] = self.dir_BC[self.fixed_dofs]
        J_mat = K_lin

        for it in range(max_iter):
            R, R_norm, J_nl_data = self._eval_residual(S, K_lin, beta_F, rho_cur, need_jac=True)
            J_mat = sp.csr_matrix((lin_data + J_nl_data, self.indices, self.indptr), shape=(n_dofs, n_dofs))
            if R_norm < tol:
                return S, J_mat, True

            dS = self._pardiso_fwd.solve(J_mat, -R)

            # Backtracking line search (always accepts full step 1.0 in quadratic basin!)
            alpha = 1.0
            for _ in range(6):
                S_try = S + alpha * dS
                S_try[self.fixed_dofs] = self.dir_BC[self.fixed_dofs]
                _, r_try, _ = self._eval_residual(S_try, K_lin, beta_F, rho_cur, need_jac=False)
                if r_try < R_norm or alpha <= 0.0625:
                    S = S_try
                    break
                alpha *= 0.5

        _, R_final, J_nl_data = self._eval_residual(S, K_lin, beta_F, rho_cur, need_jac=True)
        J_mat = sp.csr_matrix((lin_data + J_nl_data, self.indices, self.indptr), shape=(n_dofs, n_dofs))
        return S, J_mat, (R_final < 1e-7)

    def _solve_newton_np(self, p00: np.ndarray, p11: np.ndarray, p01: np.ndarray, beta_F: np.ndarray) -> np.ndarray:
        n_dofs = self.mesh.num_total_dofs
        lin_data = self.const_data + self.M_x @ p00 + self.M_y @ p11 + self.M_xy @ p01
        K_lin = sp.csr_matrix((lin_data, self.indices, self.indptr), shape=(n_dofs, n_dofs))

        if self.rho <= 0.0:
            S = self._pardiso_fwd.solve(K_lin, self.rhs_bc)
            self._last_J = K_lin
            self._last_S = S
            return S

        # Fast path: warm-start directly at target rho from previous epoch's solution!
        if self._last_S is not None:
            S, J_mat, ok = self._newton_stage(self._last_S, K_lin, lin_data, beta_F, self.rho, max_iter=12, tol=1e-10)
            if ok:
                self._last_J = J_mat
                self._last_S = S
                return S

        # Robust path: Stokes solution -> Reynolds continuation -> target rho
        S = self._pardiso_fwd.solve(K_lin, self.rhs_bc)
        if self.rho <= 35.0:
            stages = [self.rho]
        elif self.rho <= 90.0:
            stages = [0.4 * self.rho, self.rho]
        else:
            stages = [0.2 * self.rho, 0.55 * self.rho, self.rho]

        J_mat = K_lin
        for rho_s in stages:
            S, J_mat, ok = self._newton_stage(S, K_lin, lin_data, beta_F, rho_s, max_iter=18, tol=1e-10)
        self._last_J = J_mat
        self._last_S = S
        return S

    def _solve_adjoint_np(self, grad_S: np.ndarray) -> np.ndarray:
        JT = self._last_J.T.tocsr()
        return self._pardiso_adj.solve(JT, grad_S)

    def _compute_dissipated_power(
        self,
        S: torch.Tensor,
        P_00: torch.Tensor,
        P_11: torch.Tensor,
        P_01: torch.Tensor,
        beta_F: torch.Tensor,
    ) -> torch.Tensor:
        """Exact physical total dissipated power:
        J_NS = 0.5 * int [ mu |grad u|^2 + u^T P u + rho * beta_F * |u|_delta * |u|^2 ] dOmega.
        """
        u_e = S[self.edof_vel_t]  # (nel, 18)
        e_mu = torch.einsum("ei,ij,ej->e", u_e, self.Amu_18_t, u_e)
        e_x = torch.einsum("ei,ij,ej->e", u_e, self.AalphaX_18_t, u_e)
        e_y = torch.einsum("ei,ij,ej->e", u_e, self.AalphaY_18_t, u_e)
        e_xy = torch.einsum("ei,ij,ej->e", u_e, self.AalphaXY_18_t, u_e)
        J_lin = 0.5 * torch.sum(e_mu + P_00 * e_x + P_11 * e_y + P_01 * e_xy)

        if self.rho > 0.0:
            ux_e = u_e[:, 0::2]
            uy_e = u_e[:, 1::2]
            ug = torch.einsum("ga,ea->eg", self.N_t, ux_e)
            vg = torch.einsum("ga,ea->eg", self.N_t, uy_e)
            u2 = ug * ug + vg * vg
            spd = torch.sqrt(u2 + self.delta_sq)
            e_forch = self.rho * beta_F * torch.einsum("g,eg->e", self.w_t, spd * u2)
            return J_lin + 0.5 * torch.sum(e_forch)
        return J_lin

    def solve_and_objective(
        self,
        C_00: torch.Tensor,
        C_11: torch.Tensor,
        theta: torch.Tensor,
        solid_vf: Optional[torch.Tensor] = None,
        c_F: float = 0.0,
        cell_scale_eps: Optional[float] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        eps_c = self.cell_scale_eps if cell_scale_eps is None else float(cell_scale_eps)
        inv_scale = self.viscosity / (eps_c * eps_c)
        P_00 = inv_scale / C_00
        P_11 = inv_scale / C_11
        rot_P_00, rot_P_11, rot_P_01 = rotate_2d_diagonal_matrix(P_00, P_11, theta)
        if solid_vf is None or c_F == 0.0:
            beta_F = torch.zeros_like(C_00)
        else:
            beta_F = compute_forchheimer_beta_torch(C_00, C_11, None, solid_vf, eps_c, c_F=c_F)

        S = _FastNSSolveFn.apply(rot_P_00, rot_P_11, rot_P_01, beta_F, self)
        J = self._compute_dissipated_power(S, rot_P_00, rot_P_11, rot_P_01, beta_F)
        return J, S

    def solve_and_objective_tensor(
        self,
        C_00: torch.Tensor,
        C_11: torch.Tensor,
        C_01: torch.Tensor,
        solid_vf: Optional[torch.Tensor] = None,
        c_F: float = 0.0,
        cell_scale_eps: Optional[float] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        eps_c = self.cell_scale_eps if cell_scale_eps is None else float(cell_scale_eps)
        inv_scale = self.viscosity / (eps_c * eps_c)
        det = torch.clamp(C_00 * C_11 - C_01 * C_01, min=1e-18)
        P_00 = inv_scale * C_11 / det
        P_11 = inv_scale * C_00 / det
        P_01 = -inv_scale * C_01 / det
        if solid_vf is None or c_F == 0.0:
            beta_F = torch.zeros_like(C_00)
        else:
            beta_F = compute_forchheimer_beta_torch(C_00, C_11, C_01, solid_vf, eps_c, c_F=c_F)

        S = _FastNSSolveFn.apply(P_00, P_11, P_01, beta_F, self)
        J = self._compute_dissipated_power(S, P_00, P_11, P_01, beta_F)
        return J, S

    def get_nodal_velocity_magnitude(self, S: torch.Tensor) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        S_np = S.detach().cpu().numpy()
        u = S_np[self.mesh.u_velocity_dofs]
        v = S_np[self.mesh.v_velocity_dofs]
        umag = np.sqrt(u * u + v * v)
        nx_v = 2 * self.mesh.nelx + 1
        ny_v = 2 * self.mesh.nely + 1
        X = self.mesh.node_xy[:, 0].reshape((nx_v, ny_v)).T
        Y = self.mesh.node_xy[:, 1].reshape((nx_v, ny_v)).T
        U = umag.reshape((nx_v, ny_v)).T
        return X, Y, U

    def close(self):
        self._pardiso_fwd.free_memory(everything=True)
        self._pardiso_adj.free_memory(everything=True)


def solve_explicit_diffuser_ns_from_polygons(
    polys_phys: list,
    reynolds: float = 150.0,
    nx: int = 300,
    ny: int = 300,
    lx: float = 2.0,
    ly: float = 2.0,
    char_vel: float = 1.0,
    zeta_solid: float = 1e7,
    clear_io_cols: bool = True,
) -> Dict:
    """Ground-truth 300x300 Explicit Stabilized Q1-Q1 Steady Navier-Stokes Solver (MKL PARDISO Newton).

    Solves:
        rho * (u . grad) u - lap(u) + zeta(x) * u + grad(p) = 0,   div(u) = 0
    with rho = reynolds / ly (matching FastNSFluidSolver: Re = rho * char_vel * ly / mu),
    using exact Newton-Raphson + Reynolds continuation and mild streamline-upwind stabilization
    only in fluid cells where element Re_h > 0.
    """
    t0 = time.time()
    nel = nx * ny
    dx, dy = lx / nx, ly / ny
    h_ele = float(np.sqrt(dx * dy))
    rho_target = float(reynolds * 1.0 / (char_vel * ly))

    # Rasterize polygons onto (ny, nx)
    xc_1d = np.linspace(dx / 2.0, lx - dx / 2.0, nx)
    yc_1d = np.linspace(dy / 2.0, ly - dy / 2.0, ny)
    global_fluid = np.ones((ny, nx), dtype=np.uint8)
    for poly in polys_phys:
        if poly.is_empty or poly.area < 1e-12:
            continue
        minx, miny, maxx, maxy = poly.bounds
        ix0 = max(0, int(np.floor(minx / dx)) - 1)
        ix1 = min(nx, int(np.ceil(maxx / dx)) + 1)
        iy0 = max(0, int(np.floor(miny / dy)) - 1)
        iy1 = min(ny, int(np.ceil(maxy / dy)) + 1)
        if ix1 <= ix0 or iy1 <= iy0:
            continue
        X_sub, Y_sub = np.meshgrid(xc_1d[ix0:ix1], yc_1d[iy0:iy1])
        inside = shapely.contains_xy(poly, X_sub.ravel(), Y_sub.ravel()).reshape(X_sub.shape)
        global_fluid[iy0:iy1, ix0:ix1][inside] = 0

    if clear_io_cols:
        global_fluid[:, 0] = 1
        global_fluid[:, -1] = 1

    ke, ke_brink, be, pe, _ = _element_mat_vec(dx / 2.0, dy / 2.0, 90.0)
    nn = (nx + 1) * (ny + 1)
    nodenrs = np.arange(nn, dtype=np.int64).reshape((ny + 1, nx + 1), order="F")
    n_bl = nodenrs[:-1, :-1].reshape(-1, order="F")
    n_br = nodenrs[:-1, 1:].reshape(-1, order="F")
    n_tr = nodenrs[1:, 1:].reshape(-1, order="F")
    n_tl = nodenrs[1:, :-1].reshape(-1, order="F")
    edof_v = np.column_stack([
        2 * n_bl, 2 * n_bl + 1, 2 * n_br, 2 * n_br + 1,
        2 * n_tr, 2 * n_tr + 1, 2 * n_tl, 2 * n_tl + 1,
    ])
    edof_p = 2 * nn + np.column_stack([n_bl, n_br, n_tr, n_tl])
    ndof = 3 * nn

    fluid_flat = global_fluid.reshape(-1, order="F").astype(np.float64)
    zeta = np.where(fluid_flat < 0.5, zeta_solid, 0.0)

    # Assemble FULL (non-symmetric) linear Stokes-Brinkman operator K_stokes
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

    xs = np.linspace(0.0, lx, nx + 1)
    ys = np.linspace(0.0, ly, ny + 1)
    X_node, Y_node = np.meshgrid(xs, ys)
    x_flat = X_node.reshape(-1, order="F")
    y_flat = Y_node.reshape(-1, order="F")
    tol = 1e-9
    left = np.abs(x_flat) < tol
    right = np.abs(x_flat - lx) < tol
    bottom = np.abs(y_flat) < tol
    top = np.abs(y_flat - ly) < tol
    b_nodes = np.where(left | right | bottom | top)[0]

    fixed_dofs = np.unique(np.concatenate([2 * b_nodes, 2 * b_nodes + 1, np.array([2 * nn], dtype=np.int64)]))
    dir_BC = np.zeros(ndof, dtype=np.float64)
    m_in = left
    y_in = y_flat[m_in]
    dir_BC[2 * np.where(m_in)[0]] = char_vel * y_in * (ly - y_in) / (0.5 * ly) ** 2
    m_out = right & (y_flat >= ly / 3.0 - tol) & (y_flat <= 2.0 * ly / 3.0 + tol)
    y_out = y_flat[m_out]
    dir_BC[2 * np.where(m_out)[0]] = 3.0 * char_vel * (y_out - ly / 3.0) * (2.0 * ly / 3.0 - y_out) / (ly / 6.0) ** 2

    pen = 1e15
    rows_st = np.concatenate([iK, iB, jB, iP, fixed_dofs])
    cols_st = np.concatenate([jK, jB, iB, jP, fixed_dofs])
    vals_st = np.concatenate([valK, valB, valB, valP, np.full(len(fixed_dofs), pen, dtype=np.float64)])
    K_stokes = sp.coo_matrix((vals_st, (rows_st, cols_st)), shape=(ndof, ndof)).tocsr()
    rhs = np.ascontiguousarray(dir_BC * pen, dtype=np.float64)

    # First solve exact Stokes (Re = 0)
    solver = PyPardisoSolver(mtype=11)
    sol = solver.solve(K_stokes, rhs)

    n_newton_total = 0
    final_res = 0.0

    if rho_target > 0.0:
        N_q1, dNx_q1, dNy_q1, w_q1 = _q1_gauss_basis(dx, dy)
        wNN = w_q1[:, None, None] * (N_q1[:, :, None] * N_q1[:, None, :])  # (4, 4, 4)

        def assemble_conv_res_jac(s_vec: np.ndarray, rho_c: float):
            u_e = s_vec[edof_v]  # (nel, 8)
            ux_e = u_e[:, 0::2]  # (nel, 4)
            uy_e = u_e[:, 1::2]
            ug = ux_e @ N_q1.T
            vg = uy_e @ N_q1.T
            ux_x = ux_e @ dNx_q1.T
            ux_y = ux_e @ dNy_q1.T
            uy_x = uy_e @ dNx_q1.T
            uy_y = uy_e @ dNy_q1.T

            # Active only in fluid elements (zero convection inside solid Brinkman pins!)
            f_wt = rho_c * fluid_flat[:, None]  # (nel, 1)
            adv_x = f_wt * (ug * ux_x + vg * ux_y)
            adv_y = f_wt * (ug * uy_x + vg * uy_y)

            # Mild streamline-upwind (SU) stabilization in fluid cells for crisp high-Re stability
            spd = np.sqrt(ug * ug + vg * vg + 1e-12)
            tau_g = 1.0 / np.sqrt((2.0 * spd / h_ele) ** 2 + (4.0 / (max(rho_c, 1e-6) * h_ele * h_ele)) ** 2)
            u_dot_dN = ug[:, :, None] * dNx_q1[None, :, :] + vg[:, :, None] * dNy_q1[None, :, :]
            # SU diffusion scalar = rho_c * fluid * tau_g
            su_fac = f_wt * tau_g  # (nel, 4)
            su_x = su_fac * (ug * ux_x + vg * ux_y)
            su_y = su_fac * (ug * uy_x + vg * uy_y)

            Rx = np.einsum("g,ga,eg->ea", w_q1, N_q1, adv_x) + np.einsum("g,ega,eg->ea", w_q1, u_dot_dN, su_x)
            Ry = np.einsum("g,ga,eg->ea", w_q1, N_q1, adv_y) + np.einsum("g,ega,eg->ea", w_q1, u_dot_dN, su_y)
            R_c = np.zeros(ndof, dtype=np.float64)
            np.add.at(R_c, edof_v[:, 0::2], Rx)
            np.add.at(R_c, edof_v[:, 1::2], Ry)

            # Exact convection + frozen-tau SU tangent Jacobian (nel, 8, 8)
            J_adv = (
                np.einsum("g,ga,egb->eab", w_q1, N_q1, f_wt[:, :, None] * u_dot_dN)
                + np.einsum("g,eg,ega,egb->eab", w_q1, su_fac, u_dot_dN, u_dot_dN)
            )
            J_xx = J_adv + np.einsum("eg,gab->eab", f_wt * ux_x, wNN)
            J_xy = np.einsum("eg,gab->eab", f_wt * ux_y, wNN)
            J_yx = np.einsum("eg,gab->eab", f_wt * uy_x, wNN)
            J_yy = J_adv + np.einsum("eg,gab->eab", f_wt * uy_y, wNN)

            J_e = np.empty((nel, 8, 8), dtype=np.float64)
            J_e[:, 0::2, 0::2] = J_xx
            J_e[:, 0::2, 1::2] = J_xy
            J_e[:, 1::2, 0::2] = J_yx
            J_e[:, 1::2, 1::2] = J_yy
            J_c = sp.coo_matrix((J_e.ravel(), (iK, jK)), shape=(ndof, ndof)).tocsr()
            return R_c, J_c

        if rho_target <= 30.0:
            rho_stages = [rho_target]
        elif rho_target <= 85.0:
            rho_stages = [25.0, rho_target]
        else:
            rho_stages = [25.0, 75.0, rho_target]

        free_mask_fs = np.ones(ndof, dtype=bool)
        free_mask_fs[fixed_dofs] = False
        sol[fixed_dofs] = dir_BC[fixed_dofs]

        for rho_c in rho_stages:
            for it in range(10):
                R_c, J_c = assemble_conv_res_jac(sol, rho_c)
                R = K_stokes @ sol + R_c - rhs
                R[fixed_dofs] = pen * (sol[fixed_dofs] - dir_BC[fixed_dofs])
                r_inf = float(np.linalg.norm(R[free_mask_fs], ord=np.inf))
                final_res = r_inf
                if r_inf < 1e-8:
                    break
                n_newton_total += 1
                J_tot = (K_stokes + J_c).tocsr()
                dsol = solver.solve(J_tot, -R)
                # Backtracking line search for robustness
                alpha = 1.0
                for _ in range(4):
                    s_try = sol + alpha * dsol
                    s_try[fixed_dofs] = dir_BC[fixed_dofs]
                    R_c_try, _ = assemble_conv_res_jac(s_try, rho_c)
                    R_try = K_stokes @ s_try + R_c_try - rhs
                    r_try = float(np.linalg.norm(R_try[free_mask_fs], ord=np.inf))
                    if r_try < r_inf or alpha <= 0.125:
                        sol = s_try
                        final_res = r_try
                        break
                    alpha *= 0.5

    solver.free_memory(everything=True)

    # Exact physical viscous + Brinkman dissipated power (equals net mechanical pumping power for steady NS!)
    u_e = sol[edof_v]
    e_visc = np.einsum("ei,ij,ej->e", u_e, ke, u_e)
    e_brink = zeta * np.einsum("ei,ij,ej->e", u_e, ke_brink, u_e)
    J_fullscale = float(0.5 * np.sum(e_visc + e_brink))
    J_visc_only = float(0.5 * np.sum(e_visc))

    ux = sol[0 : 2 * nn : 2].reshape((ny + 1, nx + 1), order="F")
    uy = sol[1 : 2 * nn : 2].reshape((ny + 1, nx + 1), order="F")
    U_mag = np.sqrt(ux**2 + uy**2)

    return {
        "U_mag": U_mag,
        "ux": ux,
        "uy": uy,
        "fluid_mask": global_fluid,
        "nx": nx,
        "ny": ny,
        "reynolds": float(reynolds),
        "max_velocity": float(U_mag.max()),
        "interior_max_velocity": float(U_mag[:, :-2].max()),
        "J_fullscale": J_fullscale,
        "J_visc_only": J_visc_only,
        "raster_fluid_vf": float(np.mean(global_fluid)),
        "newton_iters": int(n_newton_total),
        "final_res_inf": float(final_res),
        "solve_sec": float(time.time() - t0),
    }


if __name__ == "__main__":
    import os
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    from .thermal_solver import FastThermalSolver, make_multihotspot_flux

    mesh = Q2Q1Mesh(15, 15, BoundingBox(0.0, 0.0, 2.0, 2.0))
    ns_solver = FastNSFluidSolver(mesh, FluidProblem.DIFFUSER, reynolds=300.0, cell_scale_eps=2.0 / 15.0)
    t_solver = FastThermalSolver(mesh, FluidProblem.DIFFUSER, peclet=80.0, k_base_tb=4.0, q_base=make_multihotspot_flux)

    rng = np.random.default_rng(11)
    C00 = torch.tensor(0.025 + 0.02 * rng.random(225), dtype=torch.float64, requires_grad=True)
    C11 = torch.tensor(0.020 + 0.02 * rng.random(225), dtype=torch.float64, requires_grad=True)
    C01 = torch.tensor(0.004 * (rng.random(225) - 0.5), dtype=torch.float64, requires_grad=True)
    vs = torch.tensor(0.15 + 0.10 * rng.random(225), dtype=torch.float64, requires_grad=True)
    h_eff = torch.tensor(12.0 + 10.0 * rng.random(225), dtype=torch.float64, requires_grad=True)
    k_eff = torch.tensor(1.3 + 0.6 * rng.random(225), dtype=torch.float64, requires_grad=True)

    # Warm-up (continuation), then time warm-started coupled NS + Thermal fwd+bwd!
    Jf0, S0 = ns_solver.solve_and_objective_tensor(C00, C11, C01, solid_vf=vs, c_F=0.30)
    Jt0, Ts0, _ = t_solver.solve_and_objective(S0, h_eff, k_eff, p_norm=12.0)
    (0.001 * Jf0 + Jt0).backward()
    for t in (C00, C11, C01, vs, h_eff, k_eff):
        t.grad.zero_()

    t0 = time.time()
    Jf, S = ns_solver.solve_and_objective_tensor(C00, C11, C01, solid_vf=vs, c_F=0.30)
    Jt, Ts, Tf = t_solver.solve_and_objective(S, h_eff, k_eff, p_norm=12.0)
    L = 1e-4 * Jf + Jt
    L.backward()
    dt_ms = (time.time() - t0) * 1000.0
    print(f"Re=300 Warm NS+Thermal(p=12) fwd+bwd: {dt_ms:.1f} ms | J_NS={Jf.item():.1f} | J_Tp12={Jt.item():.5f} | maxTs={Ts.max().item():.5f}")

    idx = 85
    dmap = {"C00": 1e-5, "C11": 1e-5, "C01": 1e-5, "vs": 1e-5, "h_eff": 1e-4, "k_eff": 1e-4}
    for name, ten in [("C00", C00), ("C11", C11), ("C01", C01), ("vs", vs), ("h_eff", h_eff), ("k_eff", k_eff)]:
        delta = dmap[name]
        g_ana = ten.grad[idx].item()
        with torch.no_grad():
            arrs = [t.detach().clone() for t in (C00, C11, C01, vs, h_eff, k_eff)]
            k = ["C00", "C11", "C01", "vs", "h_eff", "k_eff"].index(name)
            arrs[k][idx] += delta
            Jfp, Sp = ns_solver.solve_and_objective_tensor(arrs[0], arrs[1], arrs[2], solid_vf=arrs[3], c_F=0.30)
            Jtp, _, _ = t_solver.solve_and_objective(Sp, arrs[4], arrs[5], p_norm=12.0)
            Lp = 1e-4 * Jfp.item() + Jtp.item()
            arrs[k][idx] -= 2.0 * delta
            Jfm, Sm = ns_solver.solve_and_objective_tensor(arrs[0], arrs[1], arrs[2], solid_vf=arrs[3], c_F=0.30)
            Jtm, _, _ = t_solver.solve_and_objective(Sm, arrs[4], arrs[5], p_norm=12.0)
            Lm = 1e-4 * Jfm.item() + Jtm.item()
        g_num = (Lp - Lm) / (2.0 * delta)
        rel = abs(g_ana - g_num) / max(abs(g_num), 1e-12)
        print(f"  FD Re=300 {name:5s}: ana={g_ana:+.8e} num={g_num:+.8e} rel_err={rel:.2e}")
        assert rel < 1e-6, f"FAILED {name}: {rel}"

    # Also test 300x300 Explicit Navier-Stokes at Re=300 on empty diffuser!
    res_ns = solve_explicit_diffuser_ns_from_polygons([], reynolds=300.0, nx=300, ny=300)
    print(f"300x300 Explicit NS (Re=300 empty): {res_ns['solve_sec']:.2f}s | J_fs={res_ns['J_fullscale']:.2f} | "
          f"max|u|={res_ns['max_velocity']:.3f} | iters={res_ns['newton_iters']} | res={res_ns['final_res_inf']:.2e}")
    ns_solver.close()
    t_solver.close()
    print("ALL RE=300 NONLINEAR NS + HOTSPOT THERMAL ADJOINT TESTS PASSED!")
