"""3D Monolithic Conjugate Heat Transfer (Non-Uniform Stretched Mesh + Exact Adjoint)
& 2D Unsteady Implicit Navier-Stokes Vortex-Shedding Verifier.

Addresses the physical-dimensionality boundary of 2D/pseudo-3D steady models:
  1. NonUniformRectMesh3D: Arbitrary stretched 3D hexahedral mesh (e.g. boundary-layer clustered z,
     hotspot-refined x/y) partitioned into a solid heated chip baseplate (z in [0, t_base]) and
     a 3D micro-pin-fin coolant channel (z in [t_base, t_base + H_ch]).
  2. Fast3DStokesBrinkmanSolver: Stabilized Q1-Q1 3D Stokes-Brinkman solver (PSPG stabilization,
     MKL PARDISO mtype=-2) with exact analytical adjoint (`torch.autograd.Function`), resolving
     true 3D parabolic top/bottom wall boundary layers u(x, y, z) and anisotropic Darcy drag.
  3. Fast3DCHTSolver: Monolithic 3D Conjugate Heat Transfer solver (3D SU stabilization, MKL PARDISO
     mtype=11) with exact bottom-wall multi-hotspot heat flux, anisotropic 3D pin-fin conductivity
     (Maxwell-Garnett in-plane k_xy + parallel vertical pin stem k_z = (1-v_s)k_f + v_s k_s),
     and exact two-way coupled adjoint propagating dJ_T/du_3D back into Fast3DStokesBrinkmanSolver!
  4. UnsteadyNSVortexSolver: 2D Implicit Backward-Euler/BDF2 Stabilized Q1-Q1 Unsteady Navier-Stokes
     solver (reusing PARDISO symbolic analysis) for transient wake stability, vortex shedding
     (Strouhal frequency St, velocity RMS fluctuation), and time-averaged pumping power verification.
"""

from typing import Callable, Dict, Optional, Tuple, Union
import time
import numpy as np
import scipy.sparse as sp
import torch
from pypardiso import PyPardisoSolver

from .fluid_solver import FluidProblem, rotate_2d_diagonal_matrix, sparse_fluid_brinkman_gate
from .homogenizer import _element_mat_vec
from .thermal_solver import _q1_gauss_basis, make_multihotspot_flux, maxwell_garnett_2d_conductivity


def make_stretched_coords(
    x0: float,
    x1: float,
    n_elem: int,
    beta: float = 0.0,
    cluster: str = "both",  # 'both' (wall boundary layers), 'center', 'left', 'right'
) -> np.ndarray:
    """Generate 1D non-uniform node coordinates of length n_elem+1 via smooth tanh stretching."""
    s = np.linspace(0.0, 1.0, n_elem + 1, dtype=np.float64)
    if beta <= 1e-6:
        return x0 + (x1 - x0) * s
    if cluster == "both":
        xi = 0.5 * (1.0 + np.tanh(beta * (2.0 * s - 1.0)) / np.tanh(beta))
    elif cluster == "left":
        xi = 1.0 - np.tanh(beta * (1.0 - s)) / np.tanh(beta)
    elif cluster == "right":
        xi = np.tanh(beta * s) / np.tanh(beta)
    elif cluster == "center":
        xi = 0.5 * (1.0 + np.sinh(beta * (2.0 * s - 1.0)) / np.sinh(beta))
    else:
        raise ValueError(f"Unknown cluster mode: {cluster}")
    return x0 + (x1 - x0) * xi


def _q1_3d_gauss_basis(hx: float, hy: float, hz: float):
    """Exact 2x2x2 Gauss quadrature for 8-node 3D brick Q1 element of dimensions (hx, hy, hz).

    Local node order:
      0:(0,0,0), 1:(1,0,0), 2:(1,1,0), 3:(0,1,0),
      4:(0,0,1), 5:(1,0,1), 6:(1,1,1), 7:(0,1,1)
    Returns N (8,8), dNdx (8,8), dNdy (8,8), dNdz (8,8), w (8,).
    """
    gp = 1.0 / np.sqrt(3.0)
    gpts = [(sx * gp, sy * gp, sz * gp) for sz in (-1, 1) for sy in (-1, 1) for sx in (-1, 1)]
    ncoords = [
        (-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
        (-1, -1,  1), (1, -1,  1), (1, 1,  1), (-1, 1,  1),
    ]
    N = np.zeros((8, 8), dtype=np.float64)
    dNdx = np.zeros((8, 8), dtype=np.float64)
    dNdy = np.zeros((8, 8), dtype=np.float64)
    dNdz = np.zeros((8, 8), dtype=np.float64)
    for g, (xi, eta, zeta) in enumerate(gpts):
        for a, (sx, sy, sz) in enumerate(ncoords):
            tx = 0.5 * (1.0 + sx * xi)
            ty = 0.5 * (1.0 + sy * eta)
            tz = 0.5 * (1.0 + sz * zeta)
            N[g, a] = tx * ty * tz
            dNdx[g, a] = (0.5 * sx * 2.0 / hx) * ty * tz
            dNdy[g, a] = tx * (0.5 * sy * 2.0 / hy) * tz
            dNdz[g, a] = tx * ty * (0.5 * sz * 2.0 / hz)
    w = np.full(8, (hx * hy * hz) / 8.0, dtype=np.float64)
    return N, dNdx, dNdy, dNdz, w


class NonUniformRectMesh3D:
    """Structured non-uniform 3D hexahedral mesh: solid baseplate [0, t_base] + fluid channel [t_base, t_base + h_ch]."""

    def __init__(
        self,
        x_nodes: np.ndarray,
        y_nodes: np.ndarray,
        z_base_nodes: np.ndarray,
        z_ch_nodes: np.ndarray,
    ):
        self.x_nodes = np.asarray(x_nodes, dtype=np.float64)
        self.y_nodes = np.asarray(y_nodes, dtype=np.float64)
        self.z_base_nodes = np.asarray(z_base_nodes, dtype=np.float64)
        self.z_ch_nodes = np.asarray(z_ch_nodes, dtype=np.float64)
        assert abs(self.z_base_nodes[-1] - self.z_ch_nodes[0]) < 1e-12
        self.z_nodes = np.concatenate([self.z_base_nodes[:-1], self.z_ch_nodes])

        self.nelx = len(self.x_nodes) - 1
        self.nely = len(self.y_nodes) - 1
        self.nz_base = len(self.z_base_nodes) - 1
        self.nz_ch = len(self.z_ch_nodes) - 1
        self.nelz = len(self.z_nodes) - 1

        self.nx_n = len(self.x_nodes)
        self.ny_n = len(self.y_nodes)
        self.nz_n = len(self.z_nodes)
        self.nz_ch_n = len(self.z_ch_nodes)

        self.lx = float(self.x_nodes[-1] - self.x_nodes[0])
        self.ly = float(self.y_nodes[-1] - self.y_nodes[0])
        self.t_base = float(self.z_base_nodes[-1] - self.z_base_nodes[0])
        self.h_ch = float(self.z_ch_nodes[-1] - self.z_ch_nodes[0])
        self.lz = self.t_base + self.h_ch

        self.dx_arr = np.diff(self.x_nodes)
        self.dy_arr = np.diff(self.y_nodes)
        self.dz_arr = np.diff(self.z_nodes)
        self.dz_ch_arr = np.diff(self.z_ch_nodes)

        self.n_xy = self.nelx * self.nely
        self.n_elems_all = self.nelx * self.nely * self.nelz
        self.n_elems_ch = self.nelx * self.nely * self.nz_ch
        self.n_nodes_all = self.nx_n * self.ny_n * self.nz_n
        self.n_nodes_ch = self.nx_n * self.ny_n * self.nz_ch_n

        # 2D XY cell centers in column-major order (el_xy = ely + elx * nely) matching Q2Q1Mesh!
        xc = 0.5 * (self.x_nodes[:-1] + self.x_nodes[1:])
        yc = 0.5 * (self.y_nodes[:-1] + self.y_nodes[1:])
        X2, Y2 = np.meshgrid(xc, yc)
        self.xy_elem_centers = np.stack((X2, Y2)).T.reshape(-1, 2)

        # Full 3D node coords: node(ix, iy, iz) = ix * (ny_n * nz_n) + iy * nz_n + iz
        X3, Y3, Z3 = np.meshgrid(self.x_nodes, self.y_nodes, self.z_nodes, indexing="ij")
        self.node_xyz = np.column_stack([X3.ravel(), Y3.ravel(), Z3.ravel()])

        # Channel-only 3D node coords: ch_node(ix, iy, iz_c) = ix*(ny_n*nz_ch_n) + iy*nz_ch_n + iz_c
        Xc, Yc, Zc = np.meshgrid(self.x_nodes, self.y_nodes, self.z_ch_nodes, indexing="ij")
        self.ch_node_xyz = np.column_stack([Xc.ravel(), Yc.ravel(), Zc.ravel()])

        # Map channel node idx -> full 3D thermal node idx (exact 1-to-1 coincidence!)
        ix_g, iy_g, izc_g = np.meshgrid(
            np.arange(self.nx_n), np.arange(self.ny_n), np.arange(self.nz_ch_n), indexing="ij"
        )
        self.ch_to_all_node = (
            ix_g.ravel() * (self.ny_n * self.nz_n) + iy_g.ravel() * self.nz_n + (self.nz_base + izc_g.ravel())
        ).astype(np.int64)

        # Build connectivity for all 3D elements and channel-only 3D elements
        self.edof_all, self.all_to_xy, self.all_is_ch, self.all_hxyz = self._build_hex_conn(
            self.nelz, self.nz_n, z_offset_ch=self.nz_base
        )
        self.edof_ch, self.ch_to_xy, _, self.ch_hxyz = self._build_hex_conn(
            self.nz_ch, self.nz_ch_n, z_offset_ch=0, is_ch_only=True
        )

    def _build_hex_conn(self, nz_e: int, nz_n: int, z_offset_ch: int = 0, is_ch_only: bool = False):
        n_el = self.nelx * self.nely * nz_e
        edof = np.empty((n_el, 8), dtype=np.int64)
        el_to_xy = np.empty(n_el, dtype=np.int64)
        is_ch = np.empty(n_el, dtype=bool)
        hxyz = np.empty((n_el, 3), dtype=np.float64)
        dz_src = self.dz_ch_arr if is_ch_only else self.dz_arr

        def nid(ix, iy, iz):
            return ix * (self.ny_n * nz_n) + iy * nz_n + iz

        k = 0
        for ix in range(self.nelx):
            for iy in range(self.nely):
                xy_id = iy + ix * self.nely
                for iz in range(nz_e):
                    edof[k, :] = [
                        nid(ix, iy, iz),
                        nid(ix + 1, iy, iz),
                        nid(ix + 1, iy + 1, iz),
                        nid(ix, iy + 1, iz),
                        nid(ix, iy, iz + 1),
                        nid(ix + 1, iy, iz + 1),
                        nid(ix + 1, iy + 1, iz + 1),
                        nid(ix, iy + 1, iz + 1),
                    ]
                    el_to_xy[k] = xy_id
                    is_ch[k] = True if is_ch_only else (iz >= z_offset_ch)
                    hxyz[k, :] = (self.dx_arr[ix], self.dy_arr[iy], dz_src[iz])
                    k += 1
        return edof, el_to_xy, is_ch, hxyz


class _Fast3DStokesSolveFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, P00_xy, P11_xy, P01_xy, Pzz_xy, solver_obj):
        S_np = solver_obj._solve_forward_np(
            P00_xy.detach().cpu().numpy().astype(np.float64),
            P11_xy.detach().cpu().numpy().astype(np.float64),
            P01_xy.detach().cpu().numpy().astype(np.float64),
            Pzz_xy.detach().cpu().numpy().astype(np.float64),
        )
        S = torch.from_numpy(S_np).to(dtype=P00_xy.dtype, device=P00_xy.device)
        ctx.solver_obj = solver_obj
        ctx.save_for_backward(S)
        return S

    @staticmethod
    def backward(ctx, grad_S):
        (S,) = ctx.saved_tensors
        sol = ctx.solver_obj
        g_np = np.ascontiguousarray(grad_S.detach().cpu().numpy(), dtype=np.float64)
        lam_np = sol._solve_adjoint_np(g_np)
        S_np = S.detach().cpu().numpy()

        # Vectorized exact elemental sensitivity on all 3D channel bricks -> summed onto 2D XY columns!
        ed = sol.mesh.edof_ch  # (n_ch, 8)
        ux = S_np[3 * ed]; uy = S_np[3 * ed + 1]; uz = S_np[3 * ed + 2]
        lx = lam_np[3 * ed]; ly = lam_np[3 * ed + 1]; lz = lam_np[3 * ed + 2]
        Me = sol.Me_ch_np  # (n_ch, 8, 8)

        dP00_e = -np.einsum("ei,eij,ej->e", lx, Me, ux)
        dP11_e = -np.einsum("ei,eij,ej->e", ly, Me, uy)
        dP01_e = -(np.einsum("ei,eij,ej->e", lx, Me, uy) + np.einsum("ei,eij,ej->e", ly, Me, ux))
        dPzz_e = -np.einsum("ei,eij,ej->e", lz, Me, uz)

        n_xy = sol.mesh.n_xy
        xy_id = sol.mesh.ch_to_xy
        dP00 = np.bincount(xy_id, weights=dP00_e, minlength=n_xy)
        dP11 = np.bincount(xy_id, weights=dP11_e, minlength=n_xy)
        dP01 = np.bincount(xy_id, weights=dP01_e, minlength=n_xy)
        dPzz = np.bincount(xy_id, weights=dPzz_e, minlength=n_xy)

        return (
            torch.from_numpy(dP00).to(dtype=grad_S.dtype, device=grad_S.device),
            torch.from_numpy(dP11).to(dtype=grad_S.dtype, device=grad_S.device),
            torch.from_numpy(dP01).to(dtype=grad_S.dtype, device=grad_S.device),
            torch.from_numpy(dPzz).to(dtype=grad_S.dtype, device=grad_S.device),
            None,
        )


class Fast3DStokesBrinkmanSolver:
    """Exact Differentiable 3D Q1-Q1 PSPG-Stabilized Stokes-Brinkman Solver on NonUniformRectMesh3D."""

    def __init__(
        self,
        mesh: NonUniformRectMesh3D,
        problem: FluidProblem = FluidProblem.DIFFUSER,
        char_vel: float = 1.0,
        viscosity: float = 1.0,
        fixture_const: float = 1e10,
        cell_scale_eps: Optional[float] = None,
        sparse_gate_vs: Optional[float] = 0.005,
    ):
        self.mesh = mesh
        self.problem = problem
        self.char_vel = float(char_vel)
        self.viscosity = float(viscosity)
        self.fixture_const = float(fixture_const)
        self.cell_scale_eps = float((mesh.lx / mesh.nelx) if cell_scale_eps is None else cell_scale_eps)
        self.sparse_gate_vs = None if sparse_gate_vs is None else float(sparse_gate_vs)

        n_ch = mesh.n_elems_ch
        nn = mesh.n_nodes_ch
        self.nn = nn
        self.n_vel_dofs = 3 * nn
        self.n_total_dofs = 4 * nn

        # Assemble per-element 3D viscous stiffness K_mu (24x24), mass M_e (8x8), div B_e (24x8), PSPG P_e (8x8)
        Me_ch = np.empty((n_ch, 8, 8), dtype=np.float64)
        Ke_mu_ch = np.empty((n_ch, 24, 24), dtype=np.float64)
        Be_ch = np.empty((n_ch, 24, 8), dtype=np.float64)
        Pe_ch = np.empty((n_ch, 8, 8), dtype=np.float64)

        edof_v = np.empty((n_ch, 24), dtype=np.int64)
        edof_v[:, 0::3] = 3 * mesh.edof_ch
        edof_v[:, 1::3] = 3 * mesh.edof_ch + 1
        edof_v[:, 2::3] = 3 * mesh.edof_ch + 2
        edof_p = 3 * nn + mesh.edof_ch
        self.edof_v = edof_v
        self.edof_p = edof_p

        # Cache unique (hx, hy, hz) element templates for fast construction
        cache = {}
        for e in range(n_ch):
            key = (round(mesh.ch_hxyz[e, 0], 12), round(mesh.ch_hxyz[e, 1], 12), round(mesh.ch_hxyz[e, 2], 12))
            if key not in cache:
                hx, hy, hz = mesh.ch_hxyz[e]
                N, dNx, dNy, dNz, w = _q1_3d_gauss_basis(hx, hy, hz)
                Me = np.einsum("g,ga,gb->ab", w, N, N)
                Klap = (
                    np.einsum("g,ga,gb->ab", w, dNx, dNx)
                    + np.einsum("g,ga,gb->ab", w, dNy, dNy)
                    + np.einsum("g,ga,gb->ab", w, dNz, dNz)
                )
                # Vector Laplacian mu * int grad(u):grad(v) dV (exact for incompressible constant-mu Stokes!)
                Kmu = np.zeros((24, 24), dtype=np.float64)
                for c in range(3):
                    Kmu[c::3, c::3] = self.viscosity * Klap
                # Pressure-velocity coupling B_e = -int div(v) q dV (symmetric saddle point [[A, B],[B^T, -P]])
                Be = np.zeros((24, 8), dtype=np.float64)
                Be[0::3, :] = -np.einsum("g,ga,gb->ab", w, dNx, N)
                Be[1::3, :] = -np.einsum("g,ga,gb->ab", w, dNy, N)
                Be[2::3, :] = -np.einsum("g,ga,gb->ab", w, dNz, N)
                # PSPG stabilization (h_e^2 / (12*mu)) * int grad(p).grad(q) dV
                h2 = (hx * hx + hy * hy + hz * hz) / 3.0
                Pe = (h2 / (12.0 * self.viscosity)) * Klap
                cache[key] = (Me, Kmu, Be, Pe)
            Me_ch[e], Ke_mu_ch[e], Be_ch[e], Pe_ch[e] = cache[key]

        self.Me_ch_np = Me_ch
        self.Ke_mu_ch_np = Ke_mu_ch
        self.Me_ch_t = torch.from_numpy(Me_ch).double()
        self.Ke_mu_ch_t = torch.from_numpy(Ke_mu_ch).double()
        self.edof_v_t = torch.from_numpy(edof_v).long()
        self.edof_ch_t = torch.from_numpy(mesh.edof_ch).long()
        self.ch_to_xy_t = torch.from_numpy(mesh.ch_to_xy).long()

        # 3D Dirichlet BCs on all 6 faces of channel box (no-slip top/bottom/side walls + 3D Poiseuille inlet/outlet)
        xyz = mesh.ch_node_xyz
        x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
        tol = 1e-9
        left = np.abs(x - mesh.x_nodes[0]) < tol
        right = np.abs(x - mesh.x_nodes[-1]) < tol
        y_wall = (np.abs(y - mesh.y_nodes[0]) < tol) | (np.abs(y - mesh.y_nodes[-1]) < tol)
        z_wall = (np.abs(z - mesh.z_ch_nodes[0]) < tol) | (np.abs(z - mesh.z_ch_nodes[-1]) < tol)
        bnd_nodes = np.where(left | right | y_wall | z_wall)[0]

        fixed_dofs = np.unique(np.concatenate([
            3 * bnd_nodes, 3 * bnd_nodes + 1, 3 * bnd_nodes + 2,
            np.array([self.n_total_dofs - 1], dtype=np.int64),  # pin 1 pressure DOF
        ]))
        dir_BC = np.zeros(self.n_total_dofs, dtype=np.float64)

        # Normalized vertical Poiseuille profile with z-mean = 1.0: f_z(z) = 6 * s * (1 - s), s in [0, 1]
        s_z = np.clip((z - mesh.z_ch_nodes[0]) / max(mesh.h_ch, 1e-12), 0.0, 1.0)
        fz = 6.0 * s_z * (1.0 - s_z)

        def _parab(val, a, b, vmax):
            return vmax * (val - a) * (b - val) / (0.5 * (b - a)) ** 2

        if problem == FluidProblem.DIFFUSER:
            m_in = left
            dir_BC[3 * np.where(m_in)[0]] = _parab(y[m_in], 0.0, mesh.ly, self.char_vel) * fz[m_in]
            m_out = right & (y >= mesh.ly / 3.0 - tol) & (y <= 2.0 * mesh.ly / 3.0 + tol)
            dir_BC[3 * np.where(m_out)[0]] = _parab(y[m_out], mesh.ly / 3.0, 2.0 * mesh.ly / 3.0, 3.0 * self.char_vel) * fz[m_out]
        else:
            raise ValueError(f"Unsupported 3D problem: {problem}")

        self.dir_BC = dir_BC
        self.fixed_dofs = fixed_dofs
        self.rhs = np.ascontiguousarray(dir_BC * self.fixture_const, dtype=np.float64)

        # Build upper-triangular CSR pattern (mtype=-2 symmetric indefinite!) & sparse linear scatter maps for Brinkman!
        p24, q24 = np.meshgrid(np.arange(24), np.arange(24), indexing="ij")
        iK = edof_v[:, p24.ravel()].ravel()
        jK = edof_v[:, q24.ravel()].ravel()
        mK = iK <= jK
        vK = Ke_mu_ch.ravel()[mK]

        pB, qB = np.meshgrid(np.arange(24), np.arange(8), indexing="ij")
        iB = edof_v[:, pB.ravel()].ravel()
        jB = edof_p[:, qB.ravel()].ravel()
        vB = Be_ch.ravel()

        pP, qP = np.meshgrid(np.arange(8), np.arange(8), indexing="ij")
        iP = edof_p[:, pP.ravel()].ravel()
        jP = edof_p[:, qP.ravel()].ravel()
        mP = iP <= jP
        vP = -Pe_ch.ravel()[mP]

        rows_c = np.concatenate([iK[mK], iB, iP[mP], fixed_dofs])
        cols_c = np.concatenate([jK[mK], jB, jP[mP], fixed_dofs])
        vals_c = np.concatenate([vK, vB, vP, np.full(len(fixed_dofs), self.fixture_const, dtype=np.float64)])
        K0 = sp.coo_matrix((vals_c, (rows_c, cols_c)), shape=(self.n_total_dofs, self.n_total_dofs)).tocsr()

        # Brinkman sparsity includes xx, yy, xy, zz couplings on channel velocity DOFs
        p8, q8 = np.meshgrid(np.arange(8), np.arange(8), indexing="ij")
        p8r, q8r = p8.ravel(), q8.ravel()
        ix_e = 3 * mesh.edof_ch[:, p8r].ravel()
        jx_e = 3 * mesh.edof_ch[:, q8r].ravel()
        iy_e = ix_e + 1; jy_e = jx_e + 1
        iz_e = ix_e + 2; jz_e = jx_e + 2
        me_flat = Me_ch.ravel()
        xy_rep = np.repeat(mesh.ch_to_xy, 64)

        def _upper_entries(r, c, v, cols_xy):
            m = r <= c
            return r[m], c[m], v[m], cols_xy[m]

        r_xx, c_xx, v_xx, xy_xx = _upper_entries(ix_e, jx_e, me_flat, xy_rep)
        r_yy, c_yy, v_yy, xy_yy = _upper_entries(iy_e, jy_e, me_flat, xy_rep)
        r_zz, c_zz, v_zz, xy_zz = _upper_entries(iz_e, jz_e, me_flat, xy_rep)
        # Off-diagonal xy: both (ux_i, uy_j) and (uy_i, ux_j) -> keep upper triangular
        r_xy_all = np.concatenate([ix_e, iy_e])
        c_xy_all = np.concatenate([jy_e, jx_e])
        v_xy_all = np.concatenate([me_flat, me_flat])
        xy_xy_all = np.concatenate([xy_rep, xy_rep])
        r_xy, c_xy, v_xy, xy_xy = _upper_entries(r_xy_all, c_xy_all, v_xy_all, xy_xy_all)

        br_r = np.concatenate([r_xx, r_yy, r_xy, r_zz])
        br_c = np.concatenate([c_xx, c_yy, c_xy, c_zz])
        K_br_ones = sp.csr_matrix((np.ones(len(br_r), dtype=np.float64), (br_r, br_c)), shape=(self.n_total_dofs, self.n_total_dofs))
        K_union = (K0 + K_br_ones).tocsr()
        K_union.sort_indices()
        self.indptr = K_union.indptr.astype(np.int32)
        self.indices = K_union.indices.astype(np.int32)
        self.nnz = len(self.indices)

        self.const_data = np.zeros(self.nnz, dtype=np.float64)
        for r in range(self.n_total_dofs):
            u0, u1 = self.indptr[r], self.indptr[r + 1]
            m0, m1 = K0.indptr[r], K0.indptr[r + 1]
            if m1 > m0:
                locs = np.searchsorted(self.indices[u0:u1], K0.indices[m0:m1])
                self.const_data[u0 + locs] += K0.data[m0:m1]

        def _make_scatter(rr, cc, vv, xyc):
            st = self.indptr[rr]
            en = self.indptr[rr + 1]
            mrl = int(np.max(en - st))
            offs = np.arange(mrl, dtype=np.int64)[None, :]
            cand = np.minimum(st[:, None] + offs, en[:, None] - 1)
            pos = st + np.argmax(self.indices[cand] == cc[:, None], axis=1)
            return sp.coo_matrix((vv, (pos, xyc)), shape=(self.nnz, mesh.n_xy)).tocsr()

        self.M_xx = _make_scatter(r_xx, c_xx, v_xx, xy_xx)
        self.M_yy = _make_scatter(r_yy, c_yy, v_yy, xy_yy)
        self.M_xy = _make_scatter(r_xy, c_xy, v_xy, xy_xy)
        self.M_zz = _make_scatter(r_zz, c_zz, v_zz, xy_zz)

        self.pardiso = PyPardisoSolver(mtype=-2)
        self._analyzed = False
        self._last_A: Optional[sp.csr_matrix] = None

    def _solve_forward_np(self, p00: np.ndarray, p11: np.ndarray, p01: np.ndarray, pzz: np.ndarray) -> np.ndarray:
        N = self.n_total_dofs
        data = self.const_data + self.M_xx @ p00 + self.M_yy @ p11 + self.M_xy @ p01 + self.M_zz @ pzz
        A = sp.csr_matrix((data, self.indices, self.indptr), shape=(N, N))
        self._last_A = A
        if not self._analyzed:
            self.pardiso.set_phase(11)
            self.pardiso._call_pardiso(A, self.rhs)
            self._analyzed = True
        self.pardiso.set_phase(23)
        return self.pardiso._call_pardiso(A, self.rhs)

    def _solve_adjoint_np(self, grad_S: np.ndarray) -> np.ndarray:
        self.pardiso.set_phase(33)
        return self.pardiso._call_pardiso(self._last_A, grad_S)

    def _compute_power(
        self, S: torch.Tensor, P00_xy: torch.Tensor, P11_xy: torch.Tensor, P01_xy: torch.Tensor, Pzz_xy: torch.Tensor
    ) -> torch.Tensor:
        u_e = S[self.edof_v_t]  # (n_ch, 24)
        e_mu = torch.einsum("ei,eij,ej->e", u_e, self.Ke_mu_ch_t, u_e)
        ux = u_e[:, 0::3]; uy = u_e[:, 1::3]; uz = u_e[:, 2::3]
        exx = torch.einsum("ei,eij,ej->e", ux, self.Me_ch_t, ux)
        eyy = torch.einsum("ei,eij,ej->e", uy, self.Me_ch_t, uy)
        exy = 2.0 * torch.einsum("ei,eij,ej->e", ux, self.Me_ch_t, uy)
        ezz = torch.einsum("ei,eij,ej->e", uz, self.Me_ch_t, uz)
        p00_e = P00_xy[self.ch_to_xy_t]
        p11_e = P11_xy[self.ch_to_xy_t]
        p01_e = P01_xy[self.ch_to_xy_t]
        pzz_e = Pzz_xy[self.ch_to_xy_t]
        # Normalize by channel height h_ch so 3D pumping power per unit height is directly comparable to 2D!
        return 0.5 * torch.sum(e_mu + p00_e * exx + p11_e * eyy + p01_e * exy + pzz_e * ezz) / self.mesh.h_ch

    def solve_and_objective_tensor(
        self,
        C00_xy: torch.Tensor,
        C11_xy: torch.Tensor,
        C01_xy: torch.Tensor,
        solid_vf_xy: Optional[torch.Tensor] = None,
        cell_scale_eps: Optional[float] = None,
        sparse_gate_vs: Optional[float] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        eps_c = self.cell_scale_eps if cell_scale_eps is None else float(cell_scale_eps)
        inv_scale = self.viscosity / (eps_c * eps_c)
        vs_cut = self.sparse_gate_vs if sparse_gate_vs is None else float(sparse_gate_vs)
        gate = sparse_fluid_brinkman_gate(solid_vf_xy, vs_cut=vs_cut) if (solid_vf_xy is not None and vs_cut is not None and vs_cut > 0.0) else 1.0
        det = torch.clamp(C00_xy * C11_xy - C01_xy * C01_xy, min=1e-18)
        P00 = (inv_scale * C11_xy / det) * gate
        P11 = (inv_scale * C00_xy / det) * gate
        P01 = (-inv_scale * C01_xy / det) * gate
        Pzz = 0.5 * (P00 + P11)  # Vertical flow resistance inside vertical micro-pin array
        S = _Fast3DStokesSolveFn.apply(P00, P11, P01, Pzz, self)
        J = self._compute_power(S, P00, P11, P01, Pzz)
        return J, S

    def close(self):
        self.pardiso.free_memory(everything=True)


class _Fast3DCHTSolveFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, S_3d, k_xy_col, k_z_col, solver_obj):
        u_ch = S_3d[0 : 3 * solver_obj.mesh.n_nodes_ch : 3].detach()
        v_ch = S_3d[1 : 3 * solver_obj.mesh.n_nodes_ch : 3].detach()
        w_ch = S_3d[2 : 3 * solver_obj.mesh.n_nodes_ch : 3].detach()
        T_np = solver_obj._solve_forward_np(
            u_ch.cpu().numpy(), v_ch.cpu().numpy(), w_ch.cpu().numpy(),
            k_xy_col.detach().cpu().numpy(), k_z_col.detach().cpu().numpy(),
        )
        T = torch.from_numpy(T_np).to(dtype=S_3d.dtype, device=S_3d.device)
        ctx.solver_obj = solver_obj
        ctx.save_for_backward(S_3d.detach(), k_xy_col.detach(), k_z_col.detach(), T)
        return T

    @staticmethod
    def backward(ctx, grad_T):
        S_3d, k_xy_col, k_z_col, T = ctx.saved_tensors
        sol = ctx.solver_obj
        g_np = np.ascontiguousarray(grad_T.detach().cpu().numpy(), dtype=np.float64)
        lam_np = sol._solve_adjoint_np(g_np)
        lam_t = torch.from_numpy(lam_np).to(dtype=S_3d.dtype, device=S_3d.device)

        n_c = sol.mesh.n_nodes_ch
        with torch.enable_grad():
            u_r = S_3d[0 : 3 * n_c : 3].detach().clone().requires_grad_(True)
            v_r = S_3d[1 : 3 * n_c : 3].detach().clone().requires_grad_(True)
            w_r = S_3d[2 : 3 * n_c : 3].detach().clone().requires_grad_(True)
            kxy_r = k_xy_col.detach().clone().requires_grad_(True)
            kz_r = k_z_col.detach().clone().requires_grad_(True)

            Ke_ch = sol._channel_element_matrices_torch(u_r, v_r, w_r, kxy_r, kz_r)
            ed_ch_all = sol.edof_ch_in_all_t  # (n_ch, 8)
            Te = T[ed_ch_all]
            le = lam_t[ed_ch_all]
            neg_c = -torch.einsum("ei,eij,ej->", le, Ke_ch, Te)
            du, dv, dw, dkxy, dkz = torch.autograd.grad(neg_c, (u_r, v_r, w_r, kxy_r, kz_r))

        grad_S = torch.zeros_like(S_3d)
        grad_S[0 : 3 * n_c : 3] = du
        grad_S[1 : 3 * n_c : 3] = dv
        grad_S[2 : 3 * n_c : 3] = dw
        return grad_S, dkxy, dkz, None


class Fast3DCHTSolver:
    """Monolithic 3D Conjugate Heat Transfer Solver (Heated Solid Baseplate + 3D Pin-Fin Channel + Exact Adjoint)."""

    def __init__(
        self,
        mesh: NonUniformRectMesh3D,
        problem: FluidProblem = FluidProblem.DIFFUSER,
        peclet: float = 80.0,
        k_base: float = 20.0,
        q_base: Union[float, Callable[[np.ndarray, np.ndarray], np.ndarray]] = make_multihotspot_flux,
        fixture_const: float = 1e12,
    ):
        self.mesh = mesh
        self.problem = problem
        self.peclet = float(peclet)
        self.k_base = float(k_base)
        self.fixture_const = float(fixture_const)
        self.n_dofs = mesh.n_nodes_all

        # Split baseplate vs channel elements
        base_idx = np.where(~mesh.all_is_ch)[0]
        ch_idx = np.where(mesh.all_is_ch)[0]
        self.edof_base = mesh.edof_all[base_idx]
        self.edof_ch_in_all = mesh.edof_all[ch_idx]
        self.ch_elem_to_xy = mesh.all_to_xy[ch_idx]
        self.edof_ch_local = mesh.edof_ch  # exact matching order!

        # Precompute 3D Gauss bases for all channel bricks (vectorized in PyTorch for fast exact adjoint!)
        n_ch = len(ch_idx)
        N_arr = np.empty((n_ch, 8, 8), dtype=np.float64)
        dNx_arr = np.empty((n_ch, 8, 8), dtype=np.float64)
        dNy_arr = np.empty((n_ch, 8, 8), dtype=np.float64)
        dNz_arr = np.empty((n_ch, 8, 8), dtype=np.float64)
        w_arr = np.empty((n_ch, 8), dtype=np.float64)
        Kxy_arr = np.empty((n_ch, 8, 8), dtype=np.float64)
        Kz_arr = np.empty((n_ch, 8, 8), dtype=np.float64)
        h_arr = np.empty(n_ch, dtype=np.float64)

        cache = {}
        for k, e in enumerate(ch_idx):
            hx, hy, hz = mesh.all_hxyz[e]
            key = (round(hx, 12), round(hy, 12), round(hz, 12))
            if key not in cache:
                N, dNx, dNy, dNz, w = _q1_3d_gauss_basis(hx, hy, hz)
                Kxy = np.einsum("g,ga,gb->ab", w, dNx, dNx) + np.einsum("g,ga,gb->ab", w, dNy, dNy)
                Kz = np.einsum("g,ga,gb->ab", w, dNz, dNz)
                cache[key] = (N, dNx, dNy, dNz, w, Kxy, Kz, float((hx * hy * hz) ** (1.0 / 3.0)))
            N_arr[k], dNx_arr[k], dNy_arr[k], dNz_arr[k], w_arr[k], Kxy_arr[k], Kz_arr[k], h_arr[k] = cache[key]

        self.N_ch_t = torch.from_numpy(N_arr).double()
        self.dNx_ch_t = torch.from_numpy(dNx_arr).double()
        self.dNy_ch_t = torch.from_numpy(dNy_arr).double()
        self.dNz_ch_t = torch.from_numpy(dNz_arr).double()
        self.w_ch_t = torch.from_numpy(w_arr).double()
        self.Kxy_ch_t = torch.from_numpy(Kxy_arr).double()
        self.Kz_ch_t = torch.from_numpy(Kz_arr).double()
        self.h_ch_t = torch.from_numpy(h_arr).double()
        self.edof_ch_in_all_t = torch.from_numpy(self.edof_ch_in_all).long()
        self.edof_ch_local_t = torch.from_numpy(self.edof_ch_local).long()
        self.ch_elem_to_xy_t = torch.from_numpy(self.ch_elem_to_xy).long()

        # Constant solid baseplate conduction matrix + inlet Dirichlet penalty (T = 0 on channel inlet x=0, z>=t_base)
        p8, q8 = np.meshgrid(np.arange(8), np.arange(8), indexing="ij")
        p8r, q8r = p8.ravel(), q8.ravel()

        b_rows, b_cols, b_vals = [], [], []
        for k, e in enumerate(base_idx):
            hx, hy, hz = mesh.all_hxyz[e]
            key = (round(hx, 12), round(hy, 12), round(hz, 12))
            if key not in cache:
                N, dNx, dNy, dNz, w = _q1_3d_gauss_basis(hx, hy, hz)
                Kxy = np.einsum("g,ga,gb->ab", w, dNx, dNx) + np.einsum("g,ga,gb->ab", w, dNy, dNy)
                Kz = np.einsum("g,ga,gb->ab", w, dNz, dNz)
                cache[key] = (N, dNx, dNy, dNz, w, Kxy, Kz, float((hx * hy * hz) ** (1.0 / 3.0)))
            _, _, _, _, _, Kxy, Kz, _ = cache[key]
            Kb = self.k_base * (Kxy + Kz)
            ed = self.edof_base[k]
            b_rows.append(ed[p8r])
            b_cols.append(ed[q8r])
            b_vals.append(Kb.ravel())

        # Channel inlet Dirichlet nodes (x = 0, z > t_base so coolant enters at T=0 without clamping baseplate edge!)
        xyz = mesh.node_xyz
        tol = 1e-9
        inlet_mask = (np.abs(xyz[:, 0] - mesh.x_nodes[0]) < tol) & (xyz[:, 2] >= mesh.t_base + tol)
        self.fixed_dofs = np.where(inlet_mask)[0].astype(np.int64)

        b_rows.append(self.fixed_dofs)
        b_cols.append(self.fixed_dofs)
        b_vals.append(np.full(len(self.fixed_dofs), self.fixture_const, dtype=np.float64))
        self.K_base_csr = sp.coo_matrix(
            (np.concatenate(b_vals), (np.concatenate(b_rows), np.concatenate(b_cols))),
            shape=(self.n_dofs, self.n_dofs),
        ).tocsr()

        self._ch_rows = self.edof_ch_in_all[:, p8r].ravel()
        self._ch_cols = self.edof_ch_in_all[:, q8r].ravel()

        # Bottom heated chip surface (z = 0): exact 2D Gauss heat flux RHS & area weights!
        rhs = np.zeros(self.n_dofs, dtype=np.float64)
        bot_area_w = np.zeros(self.n_dofs, dtype=np.float64)
        bot_nodes_set = []
        for ix in range(mesh.nelx):
            hx = mesh.dx_arr[ix]
            for iy in range(mesh.nely):
                hy = mesh.dy_arr[iy]
                N2, _, _, w2 = _q1_gauss_basis(hx, hy)
                n_bl = ix * (mesh.ny_n * mesh.nz_n) + iy * mesh.nz_n + 0
                n_br = (ix + 1) * (mesh.ny_n * mesh.nz_n) + iy * mesh.nz_n + 0
                n_tr = (ix + 1) * (mesh.ny_n * mesh.nz_n) + (iy + 1) * mesh.nz_n + 0
                n_tl = ix * (mesh.ny_n * mesh.nz_n) + (iy + 1) * mesh.nz_n + 0
                fnodes = np.array([n_bl, n_br, n_tr, n_tl], dtype=np.int64)
                bot_nodes_set.extend(fnodes.tolist())
                if callable(q_base):
                    xg = xyz[fnodes, 0] @ N2.T
                    yg = xyz[fnodes, 1] @ N2.T
                    qg = np.asarray(q_base(xg, yg), dtype=np.float64)
                    fe = np.einsum("g,ga,g->a", w2, N2, qg)
                else:
                    fe = np.einsum("g,ga->a", w2, N2) * float(q_base)
                rhs[fnodes] += fe
                bot_area_w[fnodes] += np.einsum("g,ga->a", w2, N2)

        rhs[self.fixed_dofs] = 0.0
        self.rhs = np.ascontiguousarray(rhs, dtype=np.float64)
        self.bot_nodes = np.unique(np.array(bot_nodes_set, dtype=np.int64))
        self.bot_area_weights_norm_t = torch.from_numpy(bot_area_w[self.bot_nodes] / (mesh.lx * mesh.ly)).double()
        self.bot_nodes_t = torch.from_numpy(self.bot_nodes).long()

        self._pardiso_fwd = PyPardisoSolver(mtype=11)
        self._pardiso_adj = PyPardisoSolver(mtype=11)
        self._last_A: Optional[sp.csr_matrix] = None

    def _channel_element_matrices_torch(
        self,
        u_ch: torch.Tensor,
        v_ch: torch.Tensor,
        w_ch: torch.Tensor,
        k_xy_col: torch.Tensor,
        k_z_col: torch.Tensor,
    ) -> torch.Tensor:
        """Vectorized (n_ch, 8, 8) 3D advective-diffusive + SU stabilized element matrices."""
        u_e = u_ch[self.edof_ch_local_t]
        v_e = v_ch[self.edof_ch_local_t]
        w_e = w_ch[self.edof_ch_local_t]
        ug = torch.einsum("ega,ea->eg", self.N_ch_t, u_e)
        vg = torch.einsum("ega,ea->eg", self.N_ch_t, v_e)
        wg = torch.einsum("ega,ea->eg", self.N_ch_t, w_e)

        u_dot_dN = (
            ug[:, :, None] * self.dNx_ch_t
            + vg[:, :, None] * self.dNy_ch_t
            + wg[:, :, None] * self.dNz_ch_t
        )
        C_gal = self.peclet * torch.einsum("eg,ega,egb->eab", self.w_ch_t, self.N_ch_t, u_dot_dN)

        kxy_e = k_xy_col[self.ch_elem_to_xy_t]
        kz_e = k_z_col[self.ch_elem_to_xy_t]
        k_iso = (2.0 * kxy_e + kz_e) / 3.0
        h2 = self.h_ch_t * self.h_ch_t
        spd2 = ug * ug + vg * vg + wg * wg + 1e-16
        inv_tau2 = (4.0 * spd2) / h2[:, None] + (4.0 * k_iso[:, None] / (self.peclet * h2[:, None])) ** 2
        tau_g = torch.rsqrt(inv_tau2)
        C_su = self.peclet * torch.einsum("eg,eg,ega,egb->eab", self.w_ch_t, tau_g, u_dot_dN, u_dot_dN)

        return C_gal + C_su + kxy_e[:, None, None] * self.Kxy_ch_t + kz_e[:, None, None] * self.Kz_ch_t

    def _solve_forward_np(self, u_np, v_np, w_np, kxy_np, kz_np) -> np.ndarray:
        with torch.no_grad():
            Ke_ch = self._channel_element_matrices_torch(
                torch.from_numpy(u_np).double(),
                torch.from_numpy(v_np).double(),
                torch.from_numpy(w_np).double(),
                torch.from_numpy(kxy_np).double(),
                torch.from_numpy(kz_np).double(),
            ).numpy()
        K_ch = sp.coo_matrix((Ke_ch.ravel(), (self._ch_rows, self._ch_cols)), shape=(self.n_dofs, self.n_dofs)).tocsr()
        A = (self.K_base_csr + K_ch).tocsr()
        self._last_A = A
        return self._pardiso_fwd.solve(A, self.rhs)

    def _solve_adjoint_np(self, grad_T_np: np.ndarray) -> np.ndarray:
        return self._pardiso_adj.solve(self._last_A.T.tocsr(), grad_T_np)

    def solve_and_objective(
        self,
        S_3d: torch.Tensor,
        solid_vf_xy: torch.Tensor,
        k_f: float = 1.0,
        k_s: float = 25.0,
        p_norm: Optional[float] = 12.0,
        p_norm_weight: float = 0.70,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Solve monolithic 3D CHT and return (thermal_obj, T_bottom_chip, T_all_3d)."""
        k_xy = maxwell_garnett_2d_conductivity(solid_vf_xy, k_f=k_f, k_s=k_s)
        k_z = (1.0 - solid_vf_xy) * k_f + solid_vf_xy * k_s  # Exact vertical parallel pin-fin stem conduction!
        T_all = _Fast3DCHTSolveFn.apply(S_3d, k_xy, k_z, self)
        T_bot = T_all[self.bot_nodes_t]
        mean_T = torch.sum(self.bot_area_weights_norm_t * T_bot)
        if p_norm is not None:
            p = float(p_norm)
            t_p = torch.pow(torch.sum(self.bot_area_weights_norm_t * torch.pow(torch.clamp(T_bot, min=1e-12), p)), 1.0 / p)
            return float(p_norm_weight) * t_p + (1.0 - float(p_norm_weight)) * mean_T, T_bot, T_all
        return mean_T, T_bot, T_all

    def close(self):
        self._pardiso_fwd.free_memory(everything=True)
        self._pardiso_adj.free_memory(everything=True)


def run_unsteady_ns_vortex_check(
    fluid_mask: np.ndarray,
    reynolds: float = 300.0,
    lx: float = 2.0,
    ly: float = 2.0,
    char_vel: float = 1.0,
    dt: float = 0.04,
    n_steps: int = 40,
    problem: str = "diffuser",   # 'diffuser' | 'channel_cylinder'
    zeta_solid: float = 1e7,
    perturb_amp: float = 0.03,
) -> Dict:
    """2D Implicit Unsteady Stabilized Q1-Q1 Navier-Stokes Solver (Backward-Euler -> BDF2) via MKL PARDISO.

    Directly measures transient wake stability, vortex shedding (v-velocity oscillation RMS, dominant
    Strouhal frequency St = f * D / U), and time-averaged vs steady pumping power J(t)!
    """
    t0 = time.time()
    ny, nx = fluid_mask.shape
    nel = nx * ny
    dx, dy = lx / nx, ly / ny
    h_ele = float(np.sqrt(dx * dy))
    rho = float(reynolds / ly)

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

    fluid_flat = fluid_mask.reshape(-1, order="F").astype(np.float64)
    zeta = np.where(fluid_flat < 0.5, zeta_solid, 0.0)

    p8, q8 = np.meshgrid(np.arange(8), np.arange(8), indexing="ij")
    iK = edof_v[:, p8.ravel()].ravel()
    jK = edof_v[:, q8.ravel()].ravel()
    pB, qB = np.meshgrid(np.arange(8), np.arange(4), indexing="ij")
    iB = edof_v[:, pB.ravel()].ravel()
    jB = edof_p[:, qB.ravel()].ravel()
    pP, qP = np.meshgrid(np.arange(4), np.arange(4), indexing="ij")
    iP = edof_p[:, pP.ravel()].ravel()
    jP = edof_p[:, qP.ravel()].ravel()

    xs = np.linspace(0.0, lx, nx + 1)
    ys = np.linspace(0.0, ly, ny + 1)
    X_n, Y_n = np.meshgrid(xs, ys)
    xf = X_n.reshape(-1, order="F")
    yf = Y_n.reshape(-1, order="F")
    tol = 1e-9
    left, right, bottom, top = (np.abs(xf) < tol), (np.abs(xf - lx) < tol), (np.abs(yf) < tol), (np.abs(yf - ly) < tol)

    dir_BC = np.zeros(ndof, dtype=np.float64)
    if problem == "diffuser":
        bnd = np.where(left | right | bottom | top)[0]
        fixed_dofs = np.unique(np.concatenate([2 * bnd, 2 * bnd + 1, np.array([2 * nn], dtype=np.int64)]))
        y_in = yf[left]
        dir_BC[2 * np.where(left)[0]] = char_vel * y_in * (ly - y_in) / (0.5 * ly) ** 2
        m_out = right & (yf >= ly / 3.0 - tol) & (yf <= 2.0 * ly / 3.0 + tol)
        y_out = yf[m_out]
        dir_BC[2 * np.where(m_out)[0]] = 3.0 * char_vel * (y_out - ly / 3.0) * (2.0 * ly / 3.0 - y_out) / (ly / 6.0) ** 2
    else:  # channel_cylinder: parabolic inlet left, traction-free outlet right, no-slip top/bottom
        bnd_no_out = np.where(left | bottom | top)[0]
        out_nodes = np.where(right)[0]
        fixed_dofs = np.unique(np.concatenate([2 * bnd_no_out, 2 * bnd_no_out + 1, 2 * nn + out_nodes]))
        y_in = yf[left]
        dir_BC[2 * np.where(left)[0]] = char_vel * y_in * (ly - y_in) / (0.5 * ly) ** 2

    pen = 1e15
    rows_all = np.concatenate([iK, iB, jB, iP, fixed_dofs])
    cols_all = np.concatenate([jK, jB, iB, jP, fixed_dofs])
    valK_st = (ke.ravel()[None, :] + zeta[:, None] * ke_brink.ravel()[None, :]).ravel()
    vals_st = np.concatenate([valK_st, np.tile(be.ravel(), nel), np.tile(be.ravel(), nel), np.tile(-pe.ravel(), nel), np.full(len(fixed_dofs), pen)])
    K_stokes = sp.coo_matrix((vals_st, (rows_all, cols_all)), shape=(ndof, ndof)).tocsr()
    rhs_bc = np.ascontiguousarray(dir_BC * pen, dtype=np.float64)

    # Mass matrix M_v = rho * fluid * int N_a N_b dOmega on velocity DOFs
    valM = (rho * fluid_flat[:, None] * ke_brink.ravel()[None, :]).ravel()
    M_vel = sp.coo_matrix((valM, (iK, jK)), shape=(ndof, ndof)).tocsr()

    # Fixed CSR pattern for ultra-fast PARDISO symbolic reuse (phase=11 ONCE!)
    A_pat = sp.coo_matrix((np.ones(len(rows_all)), (rows_all, cols_all)), shape=(ndof, ndof)).tocsr()
    indptr, indices = A_pat.indptr, A_pat.indices
    nnz = len(indices)

    st_data = np.zeros(nnz, dtype=np.float64)
    for r in range(ndof):
        u0, u1 = indptr[r], indptr[r + 1]
        m0, m1 = K_stokes.indptr[r], K_stokes.indptr[r + 1]
        if m1 > m0:
            st_data[u0 + np.searchsorted(indices[u0:u1], K_stokes.indices[m0:m1])] += K_stokes.data[m0:m1]

    m_data = np.zeros(nnz, dtype=np.float64)
    for r in range(ndof):
        u0, u1 = indptr[r], indptr[r + 1]
        m0, m1 = M_vel.indptr[r], M_vel.indptr[r + 1]
        if m1 > m0:
            m_data[u0 + np.searchsorted(indices[u0:u1], M_vel.indices[m0:m1])] += M_vel.data[m0:m1]

    st_i = indptr[iK]; en_i = indptr[iK + 1]
    mrl = int(np.max(en_i - st_i))
    pos_K = st_i + np.argmax(indices[np.minimum(st_i[:, None] + np.arange(mrl)[None, :], en_i[:, None] - 1)] == jK[:, None], axis=1)

    N_q1, dNx_q1, dNy_q1, w_q1 = _q1_gauss_basis(dx, dy)
    wNN = w_q1[:, None, None] * (N_q1[:, :, None] * N_q1[:, None, :])
    free_mask = np.ones(ndof, dtype=bool)
    free_mask[fixed_dofs] = False

    solver = PyPardisoSolver(mtype=11)
    analyzed = False

    def solve_lin(data_vec, b_vec):
        nonlocal analyzed
        A = sp.csr_matrix((data_vec, indices, indptr), shape=(ndof, ndof))
        if not analyzed:
            solver.set_phase(11)
            solver._call_pardiso(A, b_vec)
            analyzed = True
        solver.set_phase(23)
        return solver._call_pardiso(A, b_vec)

    def conv_rj(s_vec):
        u_e = s_vec[edof_v]
        ux_e, uy_e = u_e[:, 0::2], u_e[:, 1::2]
        ug, vg = ux_e @ N_q1.T, uy_e @ N_q1.T
        ux_x, ux_y = ux_e @ dNx_q1.T, ux_e @ dNy_q1.T
        uy_x, uy_y = uy_e @ dNx_q1.T, uy_e @ dNy_q1.T
        f_wt = rho * fluid_flat[:, None]
        spd = np.sqrt(ug * ug + vg * vg + 1e-12)
        tau_g = 1.0 / np.sqrt((2.0 * spd / h_ele) ** 2 + (4.0 / (max(rho, 1e-6) * h_ele * h_ele)) ** 2)
        u_dot_dN = ug[:, :, None] * dNx_q1[None, :, :] + vg[:, :, None] * dNy_q1[None, :, :]
        su_fac = f_wt * tau_g
        Rx = np.einsum("g,ga,eg->ea", w_q1, N_q1, f_wt * (ug * ux_x + vg * ux_y)) + np.einsum("g,ega,eg->ea", w_q1, u_dot_dN, su_fac * (ug * ux_x + vg * ux_y))
        Ry = np.einsum("g,ga,eg->ea", w_q1, N_q1, f_wt * (ug * uy_x + vg * uy_y)) + np.einsum("g,ega,eg->ea", w_q1, u_dot_dN, su_fac * (ug * uy_x + vg * uy_y))
        R_c = np.zeros(ndof, dtype=np.float64)
        np.add.at(R_c, edof_v[:, 0::2], Rx)
        np.add.at(R_c, edof_v[:, 1::2], Ry)
        J_adv = np.einsum("g,ga,egb->eab", w_q1, N_q1, f_wt[:, :, None] * u_dot_dN) + np.einsum("g,eg,ega,egb->eab", w_q1, su_fac, u_dot_dN, u_dot_dN)
        J_e = np.empty((nel, 8, 8), dtype=np.float64)
        J_e[:, 0::2, 0::2] = J_adv + np.einsum("eg,gab->eab", f_wt * ux_x, wNN)
        J_e[:, 0::2, 1::2] = np.einsum("eg,gab->eab", f_wt * ux_y, wNN)
        J_e[:, 1::2, 0::2] = np.einsum("eg,gab->eab", f_wt * uy_x, wNN)
        J_e[:, 1::2, 1::2] = J_adv + np.einsum("eg,gab->eab", f_wt * uy_y, wNN)
        return R_c, np.bincount(pos_K, weights=J_e.ravel(), minlength=nnz)

    # Initial condition: Stokes + small asymmetric wake perturbation to trigger any vortex instability!
    sol = solve_lin(st_data, rhs_bc)
    sol[fixed_dofs] = dir_BC[fixed_dofs]
    if perturb_amp > 0.0:
        # Smooth interior transverse v-kick
        kick = perturb_amp * np.sin(2.0 * np.pi * xf / lx) * np.sin(np.pi * yf / ly)
        sol[1 : 2 * nn : 2] += kick
        sol[fixed_dofs] = dir_BC[fixed_dofs]

    # Probe node downstream in the wake (x ~ 0.72*lx, y ~ 0.5*ly)
    p_ix = int(round(0.72 * nx))
    p_iy = int(round(0.50 * ny))
    probe_node = int(nodenrs[p_iy, p_ix])

    times, J_hist, v_probe, u_max_hist = [], [], [], []
    sol_prev = sol.copy()

    for step in range(1, n_steps + 1):
        # Step 1: Backward Euler; Steps >= 2: 2nd-order BDF2 (3/2 u^n - 2 u^{n-1} + 1/2 u^{n-2}) / dt
        if step == 1:
            c0 = 1.0 / dt
            rhs_t = M_vel @ (sol / dt)
        else:
            c0 = 1.5 / dt
            rhs_t = M_vel @ ((2.0 * sol - 0.5 * sol_prev) / dt)

        s_cur = sol.copy()
        for _ in range(5):
            R_c, J_c_data = conv_rj(s_cur)
            R = c0 * (M_vel @ s_cur) - rhs_t + K_stokes @ s_cur + R_c - rhs_bc
            R[fixed_dofs] = pen * (s_cur[fixed_dofs] - dir_BC[fixed_dofs])
            if float(np.linalg.norm(R[free_mask], ord=np.inf)) < 1e-6:
                break
            dS = solve_lin(st_data + c0 * m_data + J_c_data, -R)
            s_cur = s_cur + dS
            s_cur[fixed_dofs] = dir_BC[fixed_dofs]

        sol_prev = sol
        sol = s_cur
        u_e = sol[edof_v]
        J_t = float(0.5 * np.sum(np.einsum("ei,ij,ej->e", u_e, ke, u_e) + zeta * np.einsum("ei,ij,ej->e", u_e, ke_brink, u_e)))
        ux = sol[0 : 2 * nn : 2]
        uy = sol[1 : 2 * nn : 2]
        times.append(float(step * dt))
        J_hist.append(J_t)
        v_probe.append(float(uy[probe_node]))
        u_max_hist.append(float(np.max(np.sqrt(ux**2 + uy**2))))

    solver.free_memory(everything=True)

    # Spectral & steady-state stability analysis over second half of time window
    half = max(len(times) // 2, 1)
    J_tail = np.array(J_hist[half:])
    v_tail = np.array(v_probe[half:])
    v_rms = float(np.std(v_tail))
    J_rel_osc_pct = float(100.0 * np.std(J_tail) / max(np.mean(J_tail), 1e-12))

    # Dominant frequency via FFT of demeaned v_probe tail
    dom_freq = 0.0
    if len(v_tail) >= 8 and v_rms > 1e-6:
        spec = np.abs(np.fft.rfft(v_tail - np.mean(v_tail)))
        freqs = np.fft.rfftfreq(len(v_tail), d=dt)
        if len(spec) > 1:
            dom_freq = float(freqs[1 + int(np.argmax(spec[1:]))])

    ux_2d = sol[0 : 2 * nn : 2].reshape((ny + 1, nx + 1), order="F")
    uy_2d = sol[1 : 2 * nn : 2].reshape((ny + 1, nx + 1), order="F")
    # Compute final vorticity field omega_z = dv/dx - du/dy
    dv_dx = np.gradient(uy_2d, dx, axis=1)
    du_dy = np.gradient(ux_2d, dy, axis=0)
    vorticity = dv_dx - du_dy

    return {
        "reynolds": float(reynolds),
        "dt": float(dt),
        "n_steps": int(n_steps),
        "times": times,
        "J_hist": J_hist,
        "v_probe_hist": v_probe,
        "J_time_avg_tail": float(np.mean(J_tail)),
        "J_rel_osc_pct": J_rel_osc_pct,
        "v_probe_rms_tail": v_rms,
        "dominant_freq": dom_freq,
        "final_U_mag": np.sqrt(ux_2d**2 + uy_2d**2),
        "final_vorticity": vorticity,
        "solve_sec": float(time.time() - t0),
    }


if __name__ == "__main__":
    import os
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    # Self-test: Non-uniform stretched 3D mesh + coupled 3D Stokes-Brinkman + 3D Monolithic CHT exact FD gradient!
    x_n = make_stretched_coords(0.0, 2.0, 8, beta=0.8, cluster="both")
    y_n = make_stretched_coords(0.0, 2.0, 8, beta=0.8, cluster="both")
    zb = make_stretched_coords(0.0, 0.15, 2, beta=0.0)
    zc = make_stretched_coords(0.15, 0.40, 4, beta=1.2, cluster="both")
    mesh3d = NonUniformRectMesh3D(x_n, y_n, zb, zc)
    f3 = Fast3DStokesBrinkmanSolver(mesh3d, FluidProblem.DIFFUSER, cell_scale_eps=2.0 / 8.0, sparse_gate_vs=0.005)
    t3 = Fast3DCHTSolver(mesh3d, FluidProblem.DIFFUSER, peclet=60.0, k_base=20.0, q_base=make_multihotspot_flux)

    rng = np.random.default_rng(7)
    nxy = mesh3d.n_xy
    C00 = torch.tensor(0.025 + 0.015 * rng.random(nxy), dtype=torch.float64, requires_grad=True)
    C11 = torch.tensor(0.020 + 0.015 * rng.random(nxy), dtype=torch.float64, requires_grad=True)
    C01 = torch.tensor(0.004 * (rng.random(nxy) - 0.5), dtype=torch.float64, requires_grad=True)
    vs = torch.tensor(0.12 + 0.15 * rng.random(nxy), dtype=torch.float64, requires_grad=True)

    J3, S3 = f3.solve_and_objective_tensor(C00, C11, C01, solid_vf_xy=vs)
    JT3, Tbot, _ = t3.solve_and_objective(S3, vs, p_norm=12.0, p_norm_weight=0.70)
    (0.01 * J3 + 10.0 * JT3).backward()

    idx = 49
    delta = 5e-6
    for name, ten in [("C00", C00), ("C11", C11), ("C01", C01), ("vs", vs)]:
        g_ana = ten.grad[idx].item()
        with torch.no_grad():
            arrs = [t.detach().clone() for t in (C00, C11, C01, vs)]
            k = ["C00", "C11", "C01", "vs"].index(name)
            arrs[k][idx] += delta
            Jp, Sp = f3.solve_and_objective_tensor(arrs[0], arrs[1], arrs[2], solid_vf_xy=arrs[3])
            JTp, _, _ = t3.solve_and_objective(Sp, arrs[3], p_norm=12.0, p_norm_weight=0.70)
            arrs[k][idx] -= 2.0 * delta
            Jm, Sm = f3.solve_and_objective_tensor(arrs[0], arrs[1], arrs[2], solid_vf_xy=arrs[3])
            JTm, _, _ = t3.solve_and_objective(Sm, arrs[3], p_norm=12.0, p_norm_weight=0.70)
        g_num = ((0.01 * Jp + 10.0 * JTp) - (0.01 * Jm + 10.0 * JTm)).item() / (2.0 * delta)
        rel = abs(g_ana - g_num) / max(abs(g_num), 1e-12)
        print(f"  3D Coupled FD {name:3s}: ana={g_ana:+.8e} num={g_num:+.8e} rel_err={rel:.2e}")
        assert rel < 1e-6, f"3D FD FAILED {name}: {rel}"
    f3.close()
    t3.close()
    print("ALL 3D NON-UNIFORM COUPLED CHT ADJOINT SELF-TESTS PASSED!")
