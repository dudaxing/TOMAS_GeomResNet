"""Differentiable Coupled 2-Layer Micro-Pin-Fin Cold Plate Thermal Solver & Explicit 300x300 CHT Verifier.

Physical Model (Pseudo-3D 2-Layer Micro-Pin-Fin Heat Sink on Omega = [0, Lx] x [0, Ly]):
  Layer 1 (Heated Chip Baseplate, temperature T_s):
      -div(k_b_tb * grad T_s) + h_eff(x) * (T_s - T_f) = q_0,   dT_s/dn = 0 on dOmega
  Layer 2 (Micro-Pin-Fin Coolant Channel, temperature T_f):
      Pe * (u . grad T_f) - div(k_eff(x) * grad T_f) + h_eff(x) * (T_f - T_s) = 0,
      T_f = 0 on Gamma_in,   dT_f/dn = 0 on Gamma_wall U Gamma_out

Discretization & Exact Two-Way Thermal-Fluid Adjoint:
  - Uses a structured (2*nelx) x (2*nely) Q1 bilinear mesh whose nodes coincide 1-to-1 with
    the Q2 velocity nodes of Q2Q1Mesh (zero velocity interpolation error!).
  - Uses 2x2 Gauss quadrature with smooth Streamline-Upwind (SU) stabilization for oscillation-free
    high-Peclet transport.
  - Forward solve: MKL PARDISO real nonsymmetric direct solver (mtype=11).
  - Exact Adjoint: Solves A_T^T lambda = dJ/dT and computes exact machine-precision sensitivities
    w.r.t. (u_nodes, v_nodes, h_eff_elem, k_eff_elem) via PyTorch autograd through the local
    elemental contraction -sum_e lambda_e^T A_e T_e, seamlessly propagating dJ_T/dS back into
    FastFluidSolver._FastStokesSolveFn.backward!

Also provides `solve_explicit_2layer_cht` for ground-truth 300x300 explicit conjugate heat
transfer verification on arbitrary inline Cartesian or staggered hexagonal pin-fin geometries.
"""

from typing import Tuple, Optional, Dict, Union, Callable
import time
import numpy as np
import scipy.sparse as sp
import torch
from pypardiso import PyPardisoSolver

from .fluid_solver import Q2Q1Mesh, FluidProblem


def make_multihotspot_flux(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Realistic asymmetric 3-core multi-hotspot chip heat flux q(x, y) on [0, 2] x [0, 2].

    - Background logic power: q_bg = 0.25 everywhere
    - H1 (Upper-Upstream Off-Axis Core):     (0.65, 1.58), sigma=0.14, peak=+4.5
    - H2 (Lower-Downstream High-Power GPU):  (1.42, 0.42), sigma=0.15, peak=+5.5  (hardest dead-zone hotspot!)
    - H3 (Upper-Downstream Core):            (1.35, 1.38), sigma=0.13, peak=+4.0
    """
    q = np.full_like(x, 0.25, dtype=np.float64)
    hotspots = [
        (0.65, 1.58, 0.14, 4.5),
        (1.42, 0.42, 0.15, 5.5),
        (1.35, 1.38, 0.13, 4.0),
    ]
    for cx, cy, sig, amp in hotspots:
        q = q + amp * np.exp(-0.5 * (((x - cx) ** 2 + (y - cy) ** 2) / (sig * sig)))
    return q


def _q1_gauss_basis(hx: float, hy: float):
    """Return 2x2 Gauss quadrature shape functions N (4,4), dNdx (4,4), dNdy (4,4), area weights w (4,)."""
    gp = 1.0 / np.sqrt(3.0)
    pts = [(-gp, -gp), (gp, -gp), (gp, gp), (-gp, gp)]
    N = np.zeros((4, 4), dtype=np.float64)
    dNdx = np.zeros((4, 4), dtype=np.float64)
    dNdy = np.zeros((4, 4), dtype=np.float64)
    # Local Q1 node ordering: 0=(0,0) BL, 1=(1,0) BR, 2=(1,1) TR, 3=(0,1) TL
    for g, (xi, eta) in enumerate(pts):
        N[g, 0] = 0.25 * (1.0 - xi) * (1.0 - eta)
        N[g, 1] = 0.25 * (1.0 + xi) * (1.0 - eta)
        N[g, 2] = 0.25 * (1.0 + xi) * (1.0 + eta)
        N[g, 3] = 0.25 * (1.0 - xi) * (1.0 + eta)
        dNdx[g, 0] = -0.25 * (1.0 - eta) * (2.0 / hx)
        dNdx[g, 1] = +0.25 * (1.0 - eta) * (2.0 / hx)
        dNdx[g, 2] = +0.25 * (1.0 + eta) * (2.0 / hx)
        dNdx[g, 3] = -0.25 * (1.0 + eta) * (2.0 / hx)
        dNdy[g, 0] = -0.25 * (1.0 - xi) * (2.0 / hy)
        dNdy[g, 1] = -0.25 * (1.0 + xi) * (2.0 / hy)
        dNdy[g, 2] = +0.25 * (1.0 + xi) * (2.0 / hy)
        dNdy[g, 3] = +0.25 * (1.0 - xi) * (2.0 / hy)
    w = np.full(4, 0.25 * hx * hy, dtype=np.float64)
    return N, dNdx, dNdy, w


def _build_inlet_node_mask(node_xy: np.ndarray, lx: float, ly: float, problem: FluidProblem) -> np.ndarray:
    """Boolean mask of inlet Dirichlet nodes (T_f = 0) matching FluidProblem inflow boundaries."""
    tol = 1e-8
    x = node_xy[:, 0]
    y = node_xy[:, 1]
    left = np.abs(x - 0.0) < tol
    if problem == FluidProblem.DIFFUSER:
        return left & (y >= -tol) & (y <= ly + tol)
    elif problem == FluidProblem.BENT_PIPE:
        return left & (y >= 0.8 * ly - tol) & (y <= ly + tol)
    elif problem == FluidProblem.BIFFURCATED_PIPE:
        return left & (y >= 0.25 * ly - tol) & (y <= 0.75 * ly + tol)
    elif problem == FluidProblem.DOUBLE_PIPE:
        m1 = left & (y >= ly / 6.0 - tol) & (y <= 2.0 * ly / 6.0 + tol)
        m2 = left & (y >= 4.0 * ly / 6.0 - tol) & (y <= 5.0 * ly / 6.0 + tol)
        return m1 | m2
    else:
        raise ValueError(f"Unsupported thermal problem: {problem}")


class _CoupledThermalSolveFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, S_fluid, h_eff_macro, k_eff_macro, solver_obj):
        u_nod = S_fluid[solver_obj.u_vel_dofs_t].detach()
        v_nod = S_fluid[solver_obj.v_vel_dofs_t].detach()
        h_mac = h_eff_macro.detach()
        k_mac = k_eff_macro.detach()

        T_np = solver_obj._solve_forward_np(
            u_nod.cpu().numpy(), v_nod.cpu().numpy(), h_mac.cpu().numpy(), k_mac.cpu().numpy()
        )
        T_all = torch.from_numpy(T_np).to(dtype=S_fluid.dtype, device=S_fluid.device)
        ctx.solver_obj = solver_obj
        ctx.save_for_backward(S_fluid.detach(), h_mac, k_mac, T_all)
        return T_all

    @staticmethod
    def backward(ctx, grad_T):
        S_fluid, h_mac, k_mac, T_all = ctx.saved_tensors
        solver_obj = ctx.solver_obj

        g_np = np.ascontiguousarray(grad_T.detach().cpu().numpy(), dtype=np.float64)
        lam_np = solver_obj._solve_adjoint_np(g_np)
        lam_t = torch.from_numpy(lam_np).to(dtype=S_fluid.dtype, device=S_fluid.device)

        # Machine-precision elemental adjoint via PyTorch autograd on local (N_sub, 4, 4) contraction:
        #   dL / d(params) = -lam^T (dA / d(params)) T
        with torch.enable_grad():
            u_req = S_fluid[solver_obj.u_vel_dofs_t].detach().clone().requires_grad_(True)
            v_req = S_fluid[solver_obj.v_vel_dofs_t].detach().clone().requires_grad_(True)
            h_req = h_mac.detach().clone().requires_grad_(True)
            k_req = k_mac.detach().clone().requires_grad_(True)

            Ke_ss, Ke_sf, Ke_ff = solver_obj._element_matrices_torch(u_req, v_req, h_req, k_req)

            edof = solver_obj.edof_t  # (N_sub, 4)
            N_n = solver_obj.n_nodes
            Ts_e = T_all[edof]
            Tf_e = T_all[N_n + edof]
            ls_e = lam_t[edof]
            lf_e = lam_t[N_n + edof]

            res_ss = torch.einsum("ei,eij,ej->", ls_e, Ke_ss, Ts_e)
            res_sf = torch.einsum("ei,eij,ej->", ls_e, Ke_sf, Tf_e)
            res_fs = torch.einsum("ei,eij,ej->", lf_e, Ke_sf, Ts_e)
            res_ff = torch.einsum("ei,eij,ej->", lf_e, Ke_ff, Tf_e)
            neg_contraction = -(res_ss + res_sf + res_fs + res_ff)

            du, dv, dh, dk = torch.autograd.grad(neg_contraction, (u_req, v_req, h_req, k_req))

        grad_S = torch.zeros_like(S_fluid)
        grad_S[solver_obj.u_vel_dofs_t] = du
        grad_S[solver_obj.v_vel_dofs_t] = dv
        return grad_S, dh, dk, None


class FastThermalSolver:
    """Exact differentiable 2-layer micro-pin-fin cold-plate thermal solver coupled to Q2Q1Mesh."""

    def __init__(
        self,
        mesh: Q2Q1Mesh,
        problem: FluidProblem,
        peclet: float = 40.0,
        k_base_tb: float = 5.0,
        q_base: Union[float, Callable[[np.ndarray, np.ndarray], np.ndarray]] = 1.0,
        fixture_const: float = 1e12,
    ):
        self.mesh = mesh
        self.problem = problem
        self.peclet = float(peclet)
        self.k_base_tb = float(k_base_tb)
        self.q_base = q_base
        self.fixture_const = float(fixture_const)

        self.nx_t = 2 * mesh.nelx
        self.ny_t = 2 * mesh.nely
        self.hx = mesh.length_x / self.nx_t
        self.hy = mesh.length_y / self.ny_t
        self.h_ele = float(np.sqrt(self.hx * self.hy))
        self.n_sub = self.nx_t * self.ny_t
        self.n_nodes = mesh.num_velocity_nodes
        self.n_dofs = 2 * self.n_nodes

        # Build Q1 sub-element connectivity matching Q2Q1Mesh.node_xy ordering:
        # In Q2Q1Mesh: Y, X = meshgrid(y, x); node(ix, iy) = ix * (2*nely + 1) + iy
        ny_v = 2 * mesh.nely + 1
        edof = np.zeros((self.n_sub, 4), dtype=np.int64)
        sub_to_macro = np.zeros(self.n_sub, dtype=np.int64)
        idx = 0
        for ix in range(self.nx_t):
            elx = ix // 2
            for iy in range(self.ny_t):
                ely = iy // 2
                n_bl = ix * ny_v + iy
                n_br = (ix + 1) * ny_v + iy
                n_tr = (ix + 1) * ny_v + (iy + 1)
                n_tl = ix * ny_v + (iy + 1)
                edof[idx, :] = [n_bl, n_br, n_tr, n_tl]
                sub_to_macro[idx] = ely + elx * mesh.nely
                idx += 1
        self.edof = edof
        self.sub_to_macro = sub_to_macro

        N, dNdx, dNdy, w = _q1_gauss_basis(self.hx, self.hy)
        self.N_np = N
        self.dNdx_np = dNdx
        self.dNdy_np = dNdy
        self.w_np = w

        # Constant elemental Laplacian K_lap and mass matrix M_e
        self.K_lap_np = np.einsum("g,ga,gb->ab", w, dNdx, dNdx) + np.einsum("g,ga,gb->ab", w, dNdy, dNdy)
        self.M_e_np = np.einsum("g,ga,gb->ab", w, N, N)

        # Evaluate spatially uniform or spatially varying q(x, y) at exact 2x2 Gauss points
        if callable(q_base):
            xe_nodes = mesh.node_xy[edof, 0]  # (n_sub, 4)
            ye_nodes = mesh.node_xy[edof, 1]
            xg = xe_nodes @ N.T  # (n_sub, 4)
            yg = ye_nodes @ N.T
            qg = np.asarray(q_base(xg, yg), dtype=np.float64)
            f_all_e = np.einsum("g,ga,eg->ea", w, N, qg)  # (n_sub, 4)
            self.total_heat_input = float(np.sum(qg * w[None, :]))
        else:
            q_val = float(q_base)
            f_all_e = np.tile(np.einsum("g,ga->a", w, N) * q_val, (self.n_sub, 1))
            self.total_heat_input = float(q_val * mesh.length_x * mesh.length_y)
        self.mean_q_flux = self.total_heat_input / (mesh.length_x * mesh.length_y)

        # Torch buffers (float64)
        self.edof_t = torch.from_numpy(edof).long()
        self.sub_to_macro_t = torch.from_numpy(sub_to_macro).long()
        self.u_vel_dofs_t = torch.from_numpy(mesh.u_velocity_dofs).long()
        self.v_vel_dofs_t = torch.from_numpy(mesh.v_velocity_dofs).long()
        self.N_t = torch.from_numpy(N).double()
        self.dNdx_t = torch.from_numpy(dNdx).double()
        self.dNdy_t = torch.from_numpy(dNdy).double()
        self.w_t = torch.from_numpy(w).double()
        self.K_lap_t = torch.from_numpy(self.K_lap_np).double()
        self.M_e_t = torch.from_numpy(self.M_e_np).double()

        # Global RHS vector (heat flux q(x, y) on Layer 1 baseplate, 0 on Layer 2 fluid)
        rhs = np.zeros(self.n_dofs, dtype=np.float64)
        for a in range(4):
            np.add.at(rhs, edof[:, a], f_all_e[:, a])
        # Inlet Dirichlet nodes on Layer 2 (T_f = 0)
        inlet_mask = _build_inlet_node_mask(mesh.node_xy, mesh.length_x, mesh.length_y, problem)
        self.inlet_nodes = np.where(inlet_mask)[0]
        self.fixed_dofs = self.n_nodes + self.inlet_nodes
        rhs[self.fixed_dofs] = 0.0
        self.rhs = np.ascontiguousarray(rhs, dtype=np.float64)

        # Area weights for exact nodal integral mean(T_s) = (1/|Omega|) * int T_s dOmega
        area_w = np.zeros(self.n_nodes, dtype=np.float64)
        for a in range(4):
            np.add.at(area_w, edof[:, a], np.sum(w * N[:, a]))
        self.area_weights_norm_t = torch.from_numpy(area_w / (mesh.length_x * mesh.length_y)).double()

        # Precompute global COO index patterns for fast CSR assembly
        p4, q4 = np.meshgrid(np.arange(4), np.arange(4), indexing="ij")
        p4r, q4r = p4.ravel(), q4.ravel()
        i_s = edof[:, p4r].ravel()
        j_s = edof[:, q4r].ravel()
        i_f = self.n_nodes + i_s
        j_f = self.n_nodes + j_s

        self._rows_all = np.concatenate([i_s, i_s, i_f, i_f, self.fixed_dofs])
        self._cols_all = np.concatenate([j_s, j_f, j_s, j_f, self.fixed_dofs])
        self._pen_vals = np.full(len(self.fixed_dofs), self.fixture_const, dtype=np.float64)

        # Keep last CSR matrix and transpose for fast direct PARDISO solves
        self._pardiso_fwd = PyPardisoSolver(mtype=11)
        self._pardiso_adj = PyPardisoSolver(mtype=11)
        self._last_A: Optional[sp.csr_matrix] = None

    def _element_matrices_torch(
        self,
        u_nod: torch.Tensor,
        v_nod: torch.Tensor,
        h_eff_macro: torch.Tensor,
        k_eff_macro: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute (Ke_ss, Ke_sf, Ke_ff) each of shape (n_sub, 4, 4) in differentiable float64 PyTorch."""
        h_e = h_eff_macro[self.sub_to_macro_t]  # (n_sub,)
        k_e = k_eff_macro[self.sub_to_macro_t]  # (n_sub,)

        # Layer 1 baseplate conduction + coupling
        Ke_ss = self.k_base_tb * self.K_lap_t[None, :, :] + h_e[:, None, None] * self.M_e_t[None, :, :]
        Ke_sf = -h_e[:, None, None] * self.M_e_t[None, :, :]

        # Layer 2 coolant advection + smooth SU streamline stabilization + diffusion + coupling
        u_e = u_nod[self.edof_t]  # (n_sub, 4)
        v_e = v_nod[self.edof_t]  # (n_sub, 4)
        ug = torch.einsum("ga,ea->eg", self.N_t, u_e)  # (n_sub, 4)
        vg = torch.einsum("ga,ea->eg", self.N_t, v_e)  # (n_sub, 4)

        # (u . grad N_b) at Gauss point g: shape (n_sub, 4, 4) -> [e, g, b]
        u_dot_dN = ug[:, :, None] * self.dNdx_t[None, :, :] + vg[:, :, None] * self.dNdy_t[None, :, :]

        # Galerkin advection: Pe * sum_g w_g N_a (u . grad N_b)
        C_gal = self.peclet * torch.einsum("g,ga,egb->eab", self.w_t, self.N_t, u_dot_dN)

        # Smooth SU stabilization parameter tau_g
        speed_sq = ug * ug + vg * vg + 1e-16
        inv_tau_sq = (4.0 * speed_sq) / (self.h_ele * self.h_ele) + (
            4.0 * k_e[:, None] / (self.peclet * self.h_ele * self.h_ele)
        ) ** 2
        tau_g = torch.rsqrt(inv_tau_sq)  # (n_sub, 4)

        # Streamline diffusion: Pe * sum_g w_g tau_g (u . grad N_a)(u . grad N_b)
        C_su = self.peclet * torch.einsum("g,eg,ega,egb->eab", self.w_t, tau_g, u_dot_dN, u_dot_dN)

        Ke_ff = (
            C_gal
            + C_su
            + k_e[:, None, None] * self.K_lap_t[None, :, :]
            + h_e[:, None, None] * self.M_e_t[None, :, :]
        )
        return Ke_ss, Ke_sf, Ke_ff

    def _assemble_csr(self, u_np: np.ndarray, v_np: np.ndarray, h_np: np.ndarray, k_np: np.ndarray) -> sp.csr_matrix:
        with torch.no_grad():
            Ke_ss, Ke_sf, Ke_ff = self._element_matrices_torch(
                torch.from_numpy(u_np).double(),
                torch.from_numpy(v_np).double(),
                torch.from_numpy(h_np).double(),
                torch.from_numpy(k_np).double(),
            )
            v_ss = Ke_ss.numpy().ravel()
            v_sf = Ke_sf.numpy().ravel()
            v_ff = Ke_ff.numpy().ravel()
        vals = np.concatenate([v_ss, v_sf, v_sf, v_ff, self._pen_vals])
        return sp.coo_matrix((vals, (self._rows_all, self._cols_all)), shape=(self.n_dofs, self.n_dofs)).tocsr()

    def _solve_forward_np(self, u_np: np.ndarray, v_np: np.ndarray, h_np: np.ndarray, k_np: np.ndarray) -> np.ndarray:
        A = self._assemble_csr(u_np, v_np, h_np, k_np)
        self._last_A = A
        return self._pardiso_fwd.solve(A, self.rhs)

    def _solve_adjoint_np(self, grad_T_np: np.ndarray) -> np.ndarray:
        AT = self._last_A.T.tocsr()
        return self._pardiso_adj.solve(AT, grad_T_np)

    def solve_and_objective(
        self,
        S_fluid: torch.Tensor,
        h_eff_macro: torch.Tensor,
        k_eff_macro: torch.Tensor,
        p_norm: Optional[float] = None,
        p_norm_weight: float = 0.70,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Solve coupled 2-layer thermal PDE and return (thermal_obj, T_s_nodes, T_f_nodes).

        - When p_norm is None (default): returns exact area-weighted mean baseplate temperature mean(T_s).
        - When p_norm is set (e.g., p=12.0): returns smooth hot-spot composite objective
              J_T = p_norm_weight * (int T_s^p dOmega / |Omega|)^(1/p) + (1 - p_norm_weight) * mean(T_s).
        Fully differentiable w.r.t. S_fluid (through FastFluidSolver / FastNSFluidSolver!), h_eff_macro, k_eff_macro.
        """
        T_all = _CoupledThermalSolveFn.apply(S_fluid, h_eff_macro, k_eff_macro, self)
        T_s = T_all[: self.n_nodes]
        T_f = T_all[self.n_nodes :]
        mean_T_s = torch.sum(self.area_weights_norm_t * T_s)
        if p_norm is not None:
            p = float(p_norm)
            t_pos = torch.clamp(T_s, min=1e-12)
            t_pnorm = torch.pow(torch.sum(self.area_weights_norm_t * torch.pow(t_pos, p)), 1.0 / p)
            return float(p_norm_weight) * t_pnorm + (1.0 - float(p_norm_weight)) * mean_T_s, T_s, T_f
        return mean_T_s, T_s, T_f

    def reshape_nodal_fields(self, T_s: torch.Tensor, T_f: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
        """Return (T_s_grid, T_f_grid) of shape (2*nely+1, 2*nelx+1) matching imshow(origin='lower')."""
        nx_v = 2 * self.mesh.nelx + 1
        ny_v = 2 * self.mesh.nely + 1
        ts = T_s.detach().cpu().numpy().reshape((nx_v, ny_v)).T
        tf = T_f.detach().cpu().numpy().reshape((nx_v, ny_v)).T
        return ts, tf

    def close(self):
        self._pardiso_fwd.free_memory(everything=True)
        self._pardiso_adj.free_memory(everything=True)


def maxwell_garnett_2d_conductivity(solid_vf: torch.Tensor, k_f: float = 1.0, k_s: float = 25.0) -> torch.Tensor:
    """Exact 2D Maxwell-Garnett effective conductivity for solid pins (k_s) dispersed in fluid (k_f)."""
    num = k_s + k_f + solid_vf * (k_s - k_f)
    den = k_s + k_f - solid_vf * (k_s - k_f)
    return k_f * (num / torch.clamp(den, min=1e-12))


def solve_explicit_2layer_cht(
    ux: np.ndarray,
    uy: np.ndarray,
    fluid_mask: np.ndarray,
    lx: float = 2.0,
    ly: float = 2.0,
    peclet: float = 40.0,
    k_base_tb: float = 5.0,
    k_f: float = 1.0,
    k_s: float = 25.0,
    h_pin: float = 0.25,
    q_base: Union[float, Callable[[np.ndarray, np.ndarray], np.ndarray]] = 1.0,
    problem: FluidProblem = FluidProblem.DIFFUSER,
) -> Dict:
    """Ground-truth 300x300 Explicit 2-Layer Conjugate Heat Transfer (CHT) solver on resolved pin geometry.

    Layer 1 (Solid Baseplate T_s):
        -div(k_base_tb * grad T_s) + G_vert(x) * (T_s - T_c) = q_base
    Layer 2 (Resolved Pin-Fin Channel T_c, with explicit solid pins k_s & flowing coolant k_f, u_fs):
        Pe * mask_f(x) * (u_fs . grad T_c) - div(k_ch(x) * grad T_c) + G_vert(x) * (T_c - T_s) = 0

    where:
      - In solid pin pixels (fluid_mask == 0): k_ch = k_s, G_vert = 2 * k_s / h_pin, advection = 0
      - In fluid pixels (fluid_mask == 1):     k_ch = k_f, G_vert = 2 * k_f / h_pin, advection = Pe * u_fs

    Heat conducts vertically from the heated baseplate into metal pins, then laterally out across the
    EXACT super-shape pin perimeter into the flowing coolant — zero empirical Nusselt correlation!
    """
    t0 = time.time()
    ny, nx = fluid_mask.shape
    nel = nx * ny
    hx, hy = lx / nx, ly / ny
    h_ele = float(np.sqrt(hx * hy))
    nn = (nx + 1) * (ny + 1)
    ndof = 2 * nn

    # Node numbering matches solve_explicit_diffuser_stokes_from_polygons (Fortran order: (ny+1, nx+1))
    nodenrs = np.arange(nn, dtype=np.int64).reshape((ny + 1, nx + 1), order="F")
    n_bl = nodenrs[:-1, :-1].reshape(-1, order="F")
    n_br = nodenrs[:-1, 1:].reshape(-1, order="F")
    n_tr = nodenrs[1:, 1:].reshape(-1, order="F")
    n_tl = nodenrs[1:, :-1].reshape(-1, order="F")
    edof = np.column_stack([n_bl, n_br, n_tr, n_tl])  # (nel, 4)

    N, dNdx, dNdy, w = _q1_gauss_basis(hx, hy)
    K_lap = np.einsum("g,ga,gb->ab", w, dNdx, dNdx) + np.einsum("g,ga,gb->ab", w, dNdy, dNdy)
    M_e = np.einsum("g,ga,gb->ab", w, N, N)

    fluid_flat = fluid_mask.reshape(-1, order="F").astype(np.float64)  # 1=fluid, 0=solid
    k_ch = np.where(fluid_flat > 0.5, k_f, k_s)
    G_vert = np.where(fluid_flat > 0.5, 2.0 * k_f / h_pin, 2.0 * k_s / h_pin)

    # Elemental velocity from resolved Stokes/NS nodal solution (ny+1, nx+1)
    ux_flat = ux.reshape(-1, order="F")
    uy_flat = uy.reshape(-1, order="F")
    u_e = ux_flat[edof] * fluid_flat[:, None]  # zero advection inside solid pins
    v_e = uy_flat[edof] * fluid_flat[:, None]

    # Vectorized 2x2 Gauss advection + SU stabilization on all nel=90,000 elements
    ug = u_e @ N.T  # (nel, 4)
    vg = v_e @ N.T  # (nel, 4)
    u_dot_dN = ug[:, :, None] * dNdx[None, :, :] + vg[:, :, None] * dNdy[None, :, :]  # (nel, 4, 4)

    C_gal = peclet * np.einsum("g,ga,egb->eab", w, N, u_dot_dN)
    speed_sq = ug * ug + vg * vg + 1e-16
    inv_tau_sq = (4.0 * speed_sq) / (h_ele * h_ele) + (4.0 * k_ch[:, None] / (peclet * h_ele * h_ele)) ** 2
    tau_g = 1.0 / np.sqrt(inv_tau_sq)
    C_su = peclet * np.einsum("g,eg,ega,egb->eab", w, tau_g, u_dot_dN, u_dot_dN)

    Ke_ss = k_base_tb * K_lap[None, :, :] + G_vert[:, None, None] * M_e[None, :, :]
    Ke_sf = -G_vert[:, None, None] * M_e[None, :, :]
    Ke_ff = C_gal + C_su + k_ch[:, None, None] * K_lap[None, :, :] + G_vert[:, None, None] * M_e[None, :, :]

    p4, q4 = np.meshgrid(np.arange(4), np.arange(4), indexing="ij")
    p4r, q4r = p4.ravel(), q4.ravel()
    i_s = edof[:, p4r].ravel()
    j_s = edof[:, q4r].ravel()
    i_f = nn + i_s
    j_f = nn + j_s

    # Inlet Dirichlet nodes on Layer 2 (T_c = 0)
    xs = np.linspace(0.0, lx, nx + 1)
    ys = np.linspace(0.0, ly, ny + 1)
    X_n, Y_n = np.meshgrid(xs, ys)
    x_node_flat = X_n.reshape(-1, order="F")
    y_node_flat = Y_n.reshape(-1, order="F")
    xy_flat = np.column_stack([x_node_flat, y_node_flat])
    inlet_nodes = np.where(_build_inlet_node_mask(xy_flat, lx, ly, problem))[0]
    fixed_dofs = nn + inlet_nodes
    pen = 1e12

    rows = np.concatenate([i_s, i_s, i_f, i_f, fixed_dofs])
    cols = np.concatenate([j_s, j_f, j_s, j_f, fixed_dofs])
    vals = np.concatenate([
        Ke_ss.ravel(), Ke_sf.ravel(), Ke_sf.ravel(), Ke_ff.ravel(),
        np.full(len(fixed_dofs), pen, dtype=np.float64),
    ])
    A = sp.coo_matrix((vals, (rows, cols)), shape=(ndof, ndof)).tocsr()

    rhs = np.zeros(ndof, dtype=np.float64)
    if callable(q_base):
        xe_n = x_node_flat[edof]
        ye_n = y_node_flat[edof]
        xg = xe_n @ N.T
        yg = ye_n @ N.T
        qg = np.asarray(q_base(xg, yg), dtype=np.float64)
        f_all_e = np.einsum("g,ga,eg->ea", w, N, qg)
        mean_q = float(np.sum(qg * w[None, :]) / (lx * ly))
        for a in range(4):
            np.add.at(rhs, edof[:, a], f_all_e[:, a])
    else:
        q_val = float(q_base)
        mean_q = q_val
        f_e = np.einsum("g,ga->a", w, N) * q_val
        for a in range(4):
            np.add.at(rhs, edof[:, a], f_e[a])
    rhs[fixed_dofs] = 0.0
    rhs = np.ascontiguousarray(rhs, dtype=np.float64)

    solver = PyPardisoSolver(mtype=11)
    sol = solver.solve(A, rhs)
    solver.free_memory(everything=True)

    T_s = sol[:nn].reshape((ny + 1, nx + 1), order="F")
    T_c = sol[nn:].reshape((ny + 1, nx + 1), order="F")

    # Exact area-weighted mean & p-norm temperatures via element center average
    Ts_elem = 0.25 * (T_s[:-1, :-1] + T_s[:-1, 1:] + T_s[1:, :-1] + T_s[1:, 1:])
    Tc_elem = 0.25 * (T_c[:-1, :-1] + T_c[:-1, 1:] + T_c[1:, :-1] + T_c[1:, 1:])
    mean_Ts = float(np.mean(Ts_elem))
    p12_Ts = float(np.mean(np.maximum(Ts_elem, 1e-12) ** 12.0) ** (1.0 / 12.0))
    max_Ts = float(np.max(T_s))
    mean_Tc = float(np.mean(Tc_elem))
    nu_eff = float(mean_q * lx / max(k_f * mean_Ts, 1e-12))

    return {
        "T_s": T_s,
        "T_c": T_c,
        "mean_T_s": mean_Ts,
        "p12_T_s": p12_Ts,
        "max_T_s": max_Ts,
        "mean_T_c": mean_Tc,
        "mean_q": mean_q,
        "Nu_eff": nu_eff,
        "solve_sec": float(time.time() - t0),
    }


if __name__ == "__main__":
    import os
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    from .fluid_solver import BoundingBox, FastFluidSolver

    mesh = Q2Q1Mesh(15, 15, BoundingBox(0.0, 0.0, 2.0, 2.0))
    fsolver = FastFluidSolver(mesh, FluidProblem.DIFFUSER, cell_scale_eps=2.0 / 15.0)
    tsolver = FastThermalSolver(mesh, FluidProblem.DIFFUSER, peclet=40.0, k_base_tb=5.0)

    rng = np.random.default_rng(7)
    C00 = torch.tensor(0.02 + 0.01 * rng.random(225), dtype=torch.float64, requires_grad=True)
    C11 = torch.tensor(0.015 + 0.01 * rng.random(225), dtype=torch.float64, requires_grad=True)
    C01 = torch.tensor(0.002 * (rng.random(225) - 0.5), dtype=torch.float64, requires_grad=True)
    h_eff = torch.tensor(8.0 + 10.0 * rng.random(225), dtype=torch.float64, requires_grad=True)
    k_eff = torch.tensor(1.2 + 0.8 * rng.random(225), dtype=torch.float64, requires_grad=True)

    # Warm-up pass (symbolic PARDISO analysis), then time steady-state coupled fwd+bwd
    Jf0, S0 = fsolver.solve_and_objective_tensor(C00, C11, C01)
    Jt0, _, _ = tsolver.solve_and_objective(S0, h_eff, k_eff)
    Jt0.backward()
    for t in (C00, C11, C01, h_eff, k_eff):
        t.grad.zero_()

    t0 = time.time()
    Jf, S = fsolver.solve_and_objective_tensor(C00, C11, C01)
    Jt, Ts, Tf = tsolver.solve_and_objective(S, h_eff, k_eff)
    Jt.backward()
    dt = (time.time() - t0) * 1000.0
    print(f"Steady coupled fwd+bwd: {dt:.1f} ms | Jf={Jf.item():.2f} | Jt={Jt.item():.5f} | maxTs={Ts.max().item():.5f}")

    idx = 85
    delta_map = {"C00": 1e-5, "C11": 1e-5, "C01": 1e-5, "h_eff": 1e-4, "k_eff": 1e-4}
    for name, ten in [("C00", C00), ("C11", C11), ("C01", C01), ("h_eff", h_eff), ("k_eff", k_eff)]:
        delta = delta_map[name]
        g_ana = ten.grad[idx].item()
        with torch.no_grad():
            arrs = [t.detach().clone() for t in (C00, C11, C01, h_eff, k_eff)]
            k = ["C00", "C11", "C01", "h_eff", "k_eff"].index(name)
            arrs[k][idx] += delta
            _, Sp = fsolver.solve_and_objective_tensor(arrs[0], arrs[1], arrs[2])
            Jtp, _, _ = tsolver.solve_and_objective(Sp, arrs[3], arrs[4])
            arrs[k][idx] -= 2.0 * delta
            _, Sm = fsolver.solve_and_objective_tensor(arrs[0], arrs[1], arrs[2])
            Jtm, _, _ = tsolver.solve_and_objective(Sm, arrs[3], arrs[4])
        g_num = (Jtp.item() - Jtm.item()) / (2.0 * delta)
        rel = abs(g_ana - g_num) / max(abs(g_num), 1e-12)
        print(f"  FD {name:5s}: ana={g_ana:+.8e} num={g_num:+.8e} rel_err={rel:.2e}")
        assert rel < 1e-6, f"FAILED {name}: {rel}"

    ux = np.ones((301, 301), dtype=np.float64)
    uy = np.zeros((301, 301), dtype=np.float64)
    mask = np.ones((300, 300), dtype=np.uint8)
    mask[100:200, 100:200] = 0
    res = solve_explicit_2layer_cht(ux, uy, mask)
    print(f"300x300 Explicit 2-Layer CHT: {res['solve_sec']:.2f}s | mean_Ts={res['mean_T_s']:.5f} | max_Ts={res['max_T_s']:.5f} | Nu={res['Nu_eff']:.2f}")
    fsolver.close()
    tsolver.close()
    print("ALL COUPLED THERMAL-FLUID TESTS PASSED!")
