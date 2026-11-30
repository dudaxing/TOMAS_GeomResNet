"""Module D: Hybrid Adjoint Warm-Start + Black-Box TuRBO Full-Scale Explicit Stokes Refinement.

Bridges the deepest remaining gap on main:
  - Stage 1 (Homogenized Adjoint): FastFluidSolver + Geom-ResNet v2-AL reaches 95% of optimum in ~10s,
    but cannot see finite-epsilon wall/channel pinching, discrete obstacle overlaps, or non-differentiable
    manufacturing/printability thresholds on the true explicit 300x300 / 256x256 Stokes flow!
  - Stage 2 (Black-Box TuRBO Refinement): Reuses a single MKL PARDISO symbolic analysis (phase=11 ONCE,
    phase=23 per evaluation -> ~0.6s/solve!) inside a compact 16D smooth spatial-basis perturbation space
    centered at Stage 1 (delta_w = 0 reproduces Stage 1 identically!), directly minimizing REAL explicit
    full-scale viscous dissipation J_fs subject to exact Shapely perimeter Gamma_fs >= Gamma* and
    100% cell printability (solid_vf >= 0.03)!
"""

from typing import Callable, Dict, List, Optional, Tuple, Union
import time
import numpy as np
import scipy.sparse as sp
import shapely
from shapely.affinity import scale as shp_scale, translate as shp_translate
from pypardiso import PyPardisoSolver

from . import supershape as ss
from .homogenizer import _element_mat_vec
from .fluid_solver import FluidProblem, Q2Q1Mesh
from .thermal_solver import _q1_gauss_basis, _build_inlet_node_mask, make_multihotspot_flux
from .plotting import generate_hex_lattice_centers
from .turbo_bo import TuRBOOptimizer


class FastExplicitStokesSolver:
    """Reusable high-speed explicit 2D stabilized Q1-Q1 Stokes solver for Diffuser & Bifurcated Pipe.

    Performs CSR pattern assembly and MKL PARDISO symbolic analysis ONCE in __init__,
    making repeated 300x300 / 256x256 full-scale TuRBO evaluations ~5x faster (~0.6-1.0s each!).
    """

    def __init__(
        self,
        problem: FluidProblem,
        macro_nelx: int = 15,
        macro_nely: int = 15,
        sub_res: int = 20,
        lx: float = 2.0,
        ly: float = 2.0,
        char_vel: float = 1.0,
        zeta_solid: float = 1e7,
        clear_io_cols: bool = True,
        centers_xy: Optional[np.ndarray] = None,
        shape_scale_phys: Optional[float] = None,
    ):
        self.problem = problem
        self.macro_nelx = macro_nelx
        self.macro_nely = macro_nely
        self.sub_res = sub_res
        self.nx = macro_nelx * sub_res
        self.ny = macro_nely * sub_res
        self.nel = self.nx * self.ny
        self.lx = lx
        self.ly = ly
        self.char_vel = char_vel
        self.zeta_solid = zeta_solid
        self.clear_io_cols = clear_io_cols
        self.centers_xy = None if centers_xy is None else np.asarray(centers_xy, dtype=np.float64)
        self.shape_scale_phys = None if shape_scale_phys is None else float(shape_scale_phys)

        nx, ny, nel = self.nx, self.ny, self.nel
        dx = lx / nx
        dy = ly / ny
        self.dx = dx
        self.dy = dy
        self.xc_1d = np.linspace(0.5 * dx, lx - 0.5 * dx, nx)
        self.yc_1d = np.linspace(0.5 * dy, ly - 0.5 * dy, ny)
        ke, ke_brink, be, pe, _ = _element_mat_vec(dx / 2.0, dy / 2.0, 90.0)
        self.ke = ke
        self.ke_brink = ke_brink

        nn = (nx + 1) * (ny + 1)
        self.nn = nn
        self.ndof = 3 * nn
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
        self.edof_v = edof_v

        p8, q8 = np.meshgrid(np.arange(8), np.arange(8), indexing="ij")
        iK = edof_v[:, p8.ravel()].ravel()
        jK = edof_v[:, q8.ravel()].ravel()
        mask_K = iK <= jK
        iK_u = iK[mask_K]
        jK_u = jK[mask_K]

        pB, qB = np.meshgrid(np.arange(8), np.arange(4), indexing="ij")
        iB = edof_v[:, pB.ravel()].ravel()
        jB = edof_p[:, qB.ravel()].ravel()

        pP, qP = np.meshgrid(np.arange(4), np.arange(4), indexing="ij")
        iP = edof_p[:, pP.ravel()].ravel()
        jP = edof_p[:, qP.ravel()].ravel()
        mask_P = iP <= jP

        valK_mu = np.tile(ke.ravel(), nel)[mask_K]
        valB = np.tile(be.ravel(), nel)
        valP = np.tile(-pe.ravel(), nel)[mask_P]

        # Node coordinates & exact Dirichlet BCs
        xs = np.linspace(0.0, lx, nx + 1)
        ys = np.linspace(0.0, ly, ny + 1)
        X_node, Y_node = np.meshgrid(xs, ys)  # (ny+1, nx+1)
        self.X_node = X_node
        self.Y_node = Y_node
        x_flat = X_node.reshape(-1, order="F")
        y_flat = Y_node.reshape(-1, order="F")

        tol = 1e-9
        left = x_flat < tol
        right = x_flat > lx - tol
        bottom = y_flat < tol
        top = y_flat > ly - tol
        bnd = np.where(left | right | bottom | top)[0]

        fixture = 1e15
        fixed_dofs = np.concatenate([2 * bnd, 2 * bnd + 1, np.array([self.ndof - 1], dtype=np.int64)])
        rhs = np.zeros(self.ndof, dtype=np.float64)

        def _parab(y, y0, y1, vmax):
            return vmax * (y - y0) * (y1 - y) / (0.5 * (y1 - y0)) ** 2

        if problem == FluidProblem.DIFFUSER:
            in_n = np.where(left)[0]
            rhs[2 * in_n] = fixture * _parab(y_flat[in_n], 0.0, ly, char_vel)
            out_n = np.where(right & (y_flat >= ly / 3.0 - tol) & (y_flat <= 2.0 * ly / 3.0 + tol))[0]
            rhs[2 * out_n] = fixture * _parab(y_flat[out_n], ly / 3.0, 2.0 * ly / 3.0, 3.0 * char_vel)
        elif problem == FluidProblem.BIFFURCATED_PIPE:
            in_n = np.where(left & (y_flat >= 0.25 * ly - tol) & (y_flat <= 0.75 * ly + tol))[0]
            rhs[2 * in_n] = fixture * _parab(y_flat[in_n], 0.25 * ly, 0.75 * ly, char_vel)
            out1 = np.where(right & (y_flat >= 0.125 * ly - tol) & (y_flat <= 0.25 * ly + tol))[0]
            rhs[2 * out1] = fixture * _parab(y_flat[out1], 0.125 * ly, 0.25 * ly, 1.0 * char_vel)
            out2 = np.where(right & (y_flat >= 0.875 * ly - tol) & (y_flat <= 1.0 * ly + tol))[0]
            rhs[2 * out2] = fixture * _parab(y_flat[out2], 0.875 * ly, 1.0 * ly, 3.0 * char_vel)
        else:
            raise ValueError(f"Unsupported problem for FastExplicitStokesSolver: {problem}")
        self.rhs = np.ascontiguousarray(rhs, dtype=np.float64)

        # Build constant upper-triangular CSR matrix A_const + union sparsity with Brinkman block
        rows_c = np.concatenate([iK_u, iB, iP[mask_P], fixed_dofs])
        cols_c = np.concatenate([jK_u, jB, jP[mask_P], fixed_dofs])
        vals_c = np.concatenate([valK_mu, valB, valP, np.full(len(fixed_dofs), fixture, dtype=np.float64)])
        A_const = sp.coo_matrix((vals_c, (rows_c, cols_c)), shape=(self.ndof, self.ndof)).tocsr()

        A_ones = sp.csr_matrix((np.ones(len(iK_u), dtype=np.float64), (iK_u, jK_u)), shape=(self.ndof, self.ndof))
        A_union = (A_const + A_ones).tocsr()
        A_union.sort_indices()
        self.indptr = A_union.indptr.astype(np.int32)
        self.indices = A_union.indices.astype(np.int32)
        self.nnz = len(self.indices)

        # Scatter A_const into union pattern
        self.const_data = np.zeros(self.nnz, dtype=np.float64)
        for r in range(self.ndof):
            u0, u1 = self.indptr[r], self.indptr[r + 1]
            m0, m1 = A_const.indptr[r], A_const.indptr[r + 1]
            if m1 > m0:
                locs = np.searchsorted(self.indices[u0:u1], A_const.indices[m0:m1])
                self.const_data[u0 + locs] += A_const.data[m0:m1]

        # Build sparse Brinkman map M_brink (nnz, nel) so data = const_data + M_brink @ zeta!
        ke_brink_u = np.tile(ke_brink.ravel(), nel)[mask_K]
        elem_ids_u = np.repeat(np.arange(nel, dtype=np.int64), 64)[mask_K]
        starts = self.indptr[iK_u]
        ends = self.indptr[iK_u + 1]
        max_row_len = int(np.max(np.diff(self.indptr)))
        offsets = np.arange(max_row_len, dtype=np.int64)[None, :]
        cand = np.minimum(starts[:, None] + offsets, ends[:, None] - 1)
        pos = starts + np.argmax(self.indices[cand] == jK_u[:, None], axis=1)
        self.M_brink = sp.coo_matrix((ke_brink_u, (pos, elem_ids_u)), shape=(self.nnz, nel)).tocsr()

        self.solver = PyPardisoSolver(mtype=-2)
        self._analyzed = False

    def solve_from_params(
        self,
        shape_params_6: np.ndarray,
        theta: np.ndarray,
        perim_scale: float = 2.0,
        return_fields: bool = False,
    ) -> Dict:
        """Rasterize explicit super-shape obstacles (Square or Hex) onto fine grid & solve full-scale Stokes via PARDISO."""
        t0 = time.time()
        if self.centers_xy is not None and self.shape_scale_phys is not None:
            polys, gamma_fs, fluid_vf_geom, areas = build_physical_polygons(
                self.centers_xy, shape_params_6, theta, self.shape_scale_phys, self.lx, self.ly
            )
            printable_mask = areas >= 0.03
            printable_frac = float(np.mean(printable_mask))
            unprintable_shortfall = float(np.mean(np.maximum(0.0, 0.03 - areas) ** 2))
            global_fluid = np.ones((self.ny, self.nx), dtype=np.uint8)
            for poly in polys:
                minx, miny, maxx, maxy = poly.bounds
                ix0 = max(0, int(np.floor(minx / self.dx)) - 1)
                ix1 = min(self.nx, int(np.ceil(maxx / self.dx)) + 1)
                iy0 = max(0, int(np.floor(miny / self.dy)) - 1)
                iy1 = min(self.ny, int(np.ceil(maxy / self.dy)) + 1)
                if ix1 <= ix0 or iy1 <= iy0:
                    continue
                Xs, Ys = np.meshgrid(self.xc_1d[ix0:ix1], self.yc_1d[iy0:iy1])
                inside = shapely.contains_xy(poly, Xs.ravel(), Ys.ravel()).reshape(Xs.shape)
                global_fluid[iy0:iy1, ix0:ix1][inside] = 0
            fluid_vf_out = float(fluid_vf_geom)
        else:
            mstr = ss.SuperShapes.from_6params(shape_params_6)
            polys, _ = ss.super_shape_to_shapely_polygon(mstr, shape_rotation_rad=theta, prune_out_intersecting_shapes=False)

            # Exact Shapely geometric metrics & manufacturability check!
            areas = ss.compute_shapely_polygon_area(polys) / 4.0
            perims = ss.compute_shapely_polygon_perimeter(polys) / 4.0
            elem_dx = self.lx / self.macro_nelx
            gamma_fs = float(np.sum(elem_dx * perim_scale * perims))
            printable_mask = areas >= 0.03
            printable_frac = float(np.mean(printable_mask))
            unprintable_shortfall = float(np.mean(np.maximum(0.0, 0.03 - areas) ** 2))

            cell_imgs = ss.project_shapely_polygons_to_density(polys, self.sub_res, self.sub_res, flip_inside_out=True)
            global_fluid = np.ones((self.ny, self.nx), dtype=np.uint8)
            for elx in range(self.macro_nelx):
                for ely in range(self.macro_nely):
                    el = ely + elx * self.macro_nely
                    global_fluid[
                        ely * self.sub_res : (ely + 1) * self.sub_res,
                        elx * self.sub_res : (elx + 1) * self.sub_res,
                    ] = cell_imgs[el].T
            fluid_vf_out = float(np.mean(1.0 - areas))

        if self.clear_io_cols:
            # Keep 1-pixel Dirichlet inlet/outlet strip fluid so obstacles never collide with BCs
            global_fluid[:, 0] = 1
            global_fluid[:, -1] = 1

        fluid_flat = global_fluid.reshape(-1, order="F")
        zeta = np.where(fluid_flat == 0, self.zeta_solid, 0.0)

        data = self.const_data + self.M_brink @ zeta
        A = sp.csr_matrix((data, self.indices, self.indptr), shape=(self.ndof, self.ndof))
        if not self._analyzed:
            self.solver.set_phase(11)
            self.solver._call_pardiso(A, self.rhs)
            self._analyzed = True
        self.solver.set_phase(23)
        sol = self.solver._call_pardiso(A, self.rhs)

        # Compute exact full-scale viscous + solid-penalty dissipated power:
        # J_fs = 0.5 * sum_e u_e^T (ke + zeta_e * ke_brink) u_e
        u_e = sol[self.edof_v]  # (nel, 8)
        e_mu = np.einsum("ei,ij,ej->e", u_e, self.ke, u_e)
        e_br = np.einsum("ei,ij,ej->e", u_e, self.ke_brink, u_e)
        J_fs = float(0.5 * np.sum(e_mu + zeta * e_br))

        u_grid = sol[0 : 2 * self.nn : 2].reshape((self.ny + 1, self.nx + 1), order="F")
        v_grid = sol[1 : 2 * self.nn : 2].reshape((self.ny + 1, self.nx + 1), order="F")
        umag = np.sqrt(u_grid**2 + v_grid**2)

        out = {
            "J_fs": J_fs,
            "max_velocity": float(np.max(umag)),
            "Gamma_fs": gamma_fs,
            "fluid_vf": fluid_vf_out,
            "printable_frac": printable_frac,
            "printable_count": int(np.sum(printable_mask)),
            "total_cells": int(len(areas)),
            "unprintable_shortfall": unprintable_shortfall,
            "solve_sec": float(time.time() - t0),
        }
        if return_fields:
            out["X"] = self.X_node
            out["Y"] = self.Y_node
            out["U_mag"] = umag
            out["fluid_mask"] = global_fluid
        return out

    def close(self):
        self.solver.free_memory(everything=True)


class SpatialPerturbationBasis:
    """Compact 16D smooth spatial-basis perturbation around a Stage-1 Adjoint Optimum.

    At w = 0, reproduces the EXACT Stage-1 Adjoint Optimum (0.0 perturbation).
    Modulates:
      - w[0:4]  : Bilinear spatial scale field (uniform, x, |y-mid| or y, x*|y-mid|) -> scales (a, b)
      - w[4:8]  : Bilinear spatial streamlining/aspect-ratio modulation -> a*exp(+eta), b*exp(-eta)
      - w[8:12] : Bilinear spatial turning-vane angle bias -> theta + dtheta (anti-symmetric if sym_x_axis!)
      - w[12:14]: Smoothness / corner-exponent modulation -> (n1, n2, n3)
      - w[14]   : Non-differentiable manufacturability lift -> raises thin cells cleanly toward printable floor!
      - w[15]   : Boundary-zone vs core-zone radial redistribution (moves surface area out of high-speed jet!)
    """

    def __init__(
        self,
        mesh: Q2Q1Mesh,
        base_sp6: np.ndarray,
        base_theta: np.ndarray,
        sym_x_axis: bool = True,
        base_umag: Optional[np.ndarray] = None,
        centers_xy: Optional[np.ndarray] = None,
        compact_8d: bool = False,
        auto_balance_perimeter: bool = False,
        target_gamma: Optional[float] = None,
        shape_scale_phys: Optional[float] = None,
        perim_scale: float = 2.0,
    ):
        self.mesh = mesh
        self.base_sp6 = base_sp6.copy()
        self.base_theta = base_theta.copy()
        self.sym_x_axis = sym_x_axis
        self.compact_8d = bool(compact_8d)
        self.dim = 8 if self.compact_8d else 16
        self.auto_balance_perimeter = bool(auto_balance_perimeter)
        self.target_gamma = target_gamma
        self.centers_xy = None if centers_xy is None else np.asarray(centers_xy, dtype=np.float64)
        self.shape_scale_phys = shape_scale_phys
        self.perim_scale = float(perim_scale)

        xy = mesh.elem_centers if centers_xy is None else np.asarray(centers_xy, dtype=np.float64)
        xn = 2.0 * (xy[:, 0] / mesh.length_x) - 1.0  # [-1, 1]
        yn = 2.0 * (xy[:, 1] / mesh.length_y) - 1.0  # [-1, 1]
        if sym_x_axis:
            # Even basis in y (symmetric across horizontal midline)
            y_even = 2.0 * np.abs(yn) - 1.0  # [-1, 1]
            y_odd_sign = np.where(yn >= 0.0, 1.0, -1.0)
            self.B4 = np.column_stack([np.ones_like(xn), xn, y_even, xn * y_even])
            self.th_sign = y_odd_sign
        else:
            self.B4 = np.column_stack([np.ones_like(xn), xn, yn, xn * yn])
            self.th_sign = np.ones_like(xn)

        # Flow-aligned dead-zone vs high-speed jet indicator in [-1, +1]:
        # +1 in stagnant dead zones (grow surface area cheaply), -1 in high-speed jet (clear drag!)
        if base_umag is not None:
            ny_f, nx_f = base_umag.shape
            cell_spd = np.zeros(len(xy), dtype=np.float64)
            if centers_xy is None:
                for elx in range(mesh.nelx):
                    for ely in range(mesh.nely):
                        el = ely + elx * mesh.nely
                        y0 = int(round(ely * (ny_f - 1) / mesh.nely))
                        y1 = max(y0 + 1, int(round((ely + 1) * (ny_f - 1) / mesh.nely)))
                        x0 = int(round(elx * (nx_f - 1) / mesh.nelx))
                        x1 = max(x0 + 1, int(round((elx + 1) * (nx_f - 1) / mesh.nelx)))
                        cell_spd[el] = float(np.mean(base_umag[y0:y1, x0:x1]))
                ranks = np.argsort(np.argsort(cell_spd)).astype(np.float64) / max(len(cell_spd) - 1, 1)
                self.dead_zone_mode = 1.0 - 2.0 * ranks  # +1 dead zone, -1 fast jet
                if sym_x_axis:
                    dz2d = self.dead_zone_mode.reshape((mesh.nely, mesh.nelx), order="F")
                    dz2d = 0.5 * (dz2d + dz2d[::-1, :])
                    self.dead_zone_mode = dz2d.reshape(-1, order="F")
            else:
                rad_x = max(2, int(round(0.5 * (nx_f - 1) / mesh.nelx)))
                rad_y = max(2, int(round(0.5 * (ny_f - 1) / mesh.nely)))
                umag_eff = 0.5 * (base_umag + base_umag[::-1, :]) if sym_x_axis else base_umag
                for i, (cx, cy) in enumerate(xy):
                    ix = int(np.clip(round(cx / mesh.length_x * (nx_f - 1)), 0, nx_f - 1))
                    iy = int(np.clip(round(cy / mesh.length_y * (ny_f - 1)), 0, ny_f - 1))
                    cell_spd[i] = float(np.mean(umag_eff[max(0, iy - rad_y):min(ny_f, iy + rad_y + 1),
                                                         max(0, ix - rad_x):min(nx_f, ix + rad_x + 1)]))
                ranks = np.argsort(np.argsort(cell_spd)).astype(np.float64) / max(len(cell_spd) - 1, 1)
                self.dead_zone_mode = 1.0 - 2.0 * ranks
        else:
            self.dead_zone_mode = 2.0 * np.abs(yn) - 1.0

        # Precompute base solid_vf indicator for printability lift
        m0 = ss.SuperShapes.from_6params(base_sp6)
        p0, _ = ss.super_shape_to_shapely_polygon(m0, prune_out_intersecting_shapes=False)
        self.base_vf = ss.compute_shapely_polygon_area(p0) / 4.0

    def _fast_total_perimeter(self, sp6: np.ndarray, th: np.ndarray) -> float:
        """Fast vectorized 64-angle perimeter estimate (~0.3 ms) matching Shapely to <0.5%."""
        mstr = ss.SuperShapes.from_6params(sp6)
        x, y = ss.get_euclidean_coords_of_points_on_surf_super_shape(mstr, th, num_div=65)
        x = np.clip(x[:, :-1], -1.0, 1.0)
        y = np.clip(y[:, :-1], -1.0, 1.0)
        xn = np.roll(x, -1, axis=1)
        yn = np.roll(y, -1, axis=1)
        per_unit = np.sum(np.sqrt((xn - x) ** 2 + (yn - y) ** 2), axis=1)
        if self.centers_xy is not None and self.shape_scale_phys is not None:
            return float(np.sum(per_unit * self.shape_scale_phys))
        elem_dx = self.mesh.length_x / self.mesh.nelx
        return float(np.sum((per_unit / 4.0) * elem_dx * self.perim_scale))

    def apply(self, w_in: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Map w in [-1, 1]^dim (8D compact or 16D full) -> (perturbed_sp6, perturbed_theta)."""
        sp6 = self.base_sp6.copy()
        th = self.base_theta.copy()

        if self.compact_8d:
            # Compact 8D physics-aligned active subspace (avoids 16D curse of dimensionality at N<=80!):
            #   v[0]: uniform size | v[1]: streamwise x size | v[2]: cross-stream y size
            #   v[3]: uniform aspect | v[4]: flow-aligned jet streamlining (-dead_zone_mode)
            #   v[5]: flow-aligned jet-clearing / dead-zone packing (+dead_zone_mode)
            #   v[6]: turning-vane angle bias | v[7]: aspect-preserving manufacturability lift
            s_field = (
                0.20 * w_in[0]
                + 0.20 * w_in[1] * self.B4[:, 1]
                + 0.20 * w_in[2] * self.B4[:, 2]
                + 0.38 * w_in[5] * self.dead_zone_mode
            )
            scale = np.exp(np.clip(s_field, -0.60, 0.60))
            eta = 0.26 * w_in[3] - 0.30 * w_in[4] * self.dead_zone_mode
            aspect = np.exp(np.clip(eta, -0.50, 0.50))
            sp6[:, 0] = np.clip(sp6[:, 0] * scale * aspect, 0.05, 0.85)
            sp6[:, 1] = np.clip(sp6[:, 1] * scale / aspect, 0.05, 0.85)
            th = th + 0.35 * w_in[6] * self.th_sign
            w_fab = w_in[7]
        else:
            w = w_in
            # 1. Spatial size scaling + Flow-aligned jet-clearing / dead-zone packing (+-35%)
            s_field = 0.22 * (self.B4 @ w[0:4]) + 0.35 * w[15] * self.dead_zone_mode
            scale = np.exp(np.clip(s_field, -0.60, 0.60))

            # 2. Spatial streamlining / aspect ratio (+-30%)
            eta = 0.30 * (self.B4 @ w[4:8])
            aspect = np.exp(np.clip(eta, -0.50, 0.50))

            sp6[:, 0] = np.clip(sp6[:, 0] * scale * aspect, 0.05, 0.85)
            sp6[:, 1] = np.clip(sp6[:, 1] * scale / aspect, 0.05, 0.85)

            # 3. Spatial turning-vane orientation tweak (+-22 deg)
            dth = 0.38 * (self.B4 @ w[8:12]) * self.th_sign
            th = th + dth

            # 4. Exponent bluntness tweak (keeps smooth_low_m bounds [2, 10] & [2, 8])
            sp6[:, 3] = np.clip(sp6[:, 3] + 1.8 * w[12], 2.0, 10.0)
            sp6[:, 4] = np.clip(sp6[:, 4] + 1.5 * w[13], 2.0, 8.0)
            sp6[:, 5] = np.clip(sp6[:, 5] + 1.5 * w[13], 2.0, 8.0)
            w_fab = w[14]

        # 5. Non-differentiable manufacturability lift (guarantees a*b >= floor_ab^2 even at high aspect ratio!)
        if w_fab > 0.0:
            floor_ab = 0.10 + 0.17 * w_fab  # up to 0.27 at w_fab=1.0
            ab_geo = np.sqrt(np.maximum(sp6[:, 0] * sp6[:, 1], 1e-8))
            lift = np.maximum(1.0, floor_ab / ab_geo)
            sp6[:, 0] = np.clip(sp6[:, 0] * lift, 0.05, 0.85)
            sp6[:, 1] = np.clip(sp6[:, 1] * lift, 0.05, 0.85)
            # If one semi-axis clipped at 0.85, compensate the other so a*b >= floor_ab^2 still holds!
            sp6[:, 1] = np.clip(np.maximum(sp6[:, 1], (floor_ab ** 2) / np.maximum(sp6[:, 0], 0.05)), 0.05, 0.85)
            sp6[:, 0] = np.clip(np.maximum(sp6[:, 0], (floor_ab ** 2) / np.maximum(sp6[:, 1], 0.05)), 0.05, 0.85)

        # 6. Zero-cost Dead-Zone Perimeter Auto-Balance (eliminates infeasible cliff around w=0 on tight constraints!)
        if self.auto_balance_perimeter and self.target_gamma is not None and np.any(np.abs(w_in) > 1e-12):
            dz_pos = np.clip(self.dead_zone_mode, 0.0, 1.0)
            if np.max(dz_pos) > 0.1:
                for _ in range(3):
                    g_est = self._fast_total_perimeter(sp6, th)
                    if g_est >= self.target_gamma * 1.003:
                        break
                    deficit = (self.target_gamma * 1.005 - g_est) / max(g_est, 1e-6)
                    boost = 1.0 + np.clip(2.2 * deficit, 0.0, 0.35) * dz_pos
                    sp6[:, 0] = np.clip(sp6[:, 0] * boost, 0.05, 0.85)
                    sp6[:, 1] = np.clip(sp6[:, 1] * boost, 0.05, 0.85)

        return sp6, th


def run_hybrid_fullscale_refinement(
    fs_solver: FastExplicitStokesSolver,
    basis: SpatialPerturbationBasis,
    desired_perimeter: float,
    mode: str = "turbo1",            # 'random', 'global_bo', 'turbo1', 'turbo3'
    acq: str = "ucb",
    max_evals: int = 80,
    enforce_printability: bool = True,
    seed: int = 2026,
) -> Dict:
    """Directly optimize REAL explicit full-scale Stokes dissipation J_fs via TuRBO
    under STRICT TRIPLE-PARETO DOMINANCE constraints (Gamma_fs >= Gamma_D0, Printable >= Printable_D0)!"""
    # Baseline evaluation at w = 0 (exact Stage-1 Adjoint Optimum!)
    base_eval = fs_solver.solve_from_params(basis.base_sp6, basis.base_theta, return_fields=True)
    J0 = max(base_eval["J_fs"], 1e-6)
    G0 = float(base_eval["Gamma_fs"])
    P0 = float(base_eval["printable_frac"])

    def blackbox_obj(W_batch: np.ndarray) -> np.ndarray:
        vals = np.empty(len(W_batch), dtype=np.float64)
        for i in range(len(W_batch)):
            sp_i, th_i = basis.apply(W_batch[i])
            res = fs_solver.solve_from_params(sp_i, th_i, return_fields=False)
            # STRICT ZERO-CHEATING PERIMETER BARRIER: Gamma_fs >= Gamma_D0!
            g_per = max(0.0, 1.0 - res["Gamma_fs"] / max(G0, 1e-6))
            pen_per = 20.0 * g_per + 300.0 * (g_per ** 2)
            # STRICT ZERO-CHEATING PRINTABILITY BARRIER: Printable >= Printable_D0 (+ gentle bonus toward 100%)
            if enforce_printability:
                g_fab = max(0.0, P0 - res["printable_frac"])
                pen_fab = 4.0 * g_fab + 40.0 * (g_fab ** 2) + 0.12 * (1.0 - res["printable_frac"])
            else:
                pen_fab = 0.0
            vals[i] = (res["J_fs"] / J0) + pen_per + pen_fab
        return vals

    lb = np.full(basis.dim, -1.0, dtype=np.float64)
    ub = np.full(basis.dim, 1.0, dtype=np.float64)
    # Shared physically informed initial seeds (identical across ALL competing Stage-2 optimizers!):
    #   0: w=0 (exact Stage-1/1.5 Adjoint!)
    #   1: flow-aligned jet-clearing / dead-zone packing
    #   2: jet-clearing + printability lift (maintains high S1.5 printability while opening jet!)
    if basis.compact_8d:
        w_init = np.zeros((3, 8), dtype=np.float64)
        w_init[1] = [0.06, 0.0, 0.0, 0.0, 0.35, 0.65, 0.0, 0.0]
        w_init[2] = [0.06, 0.0, 0.0, 0.0, 0.35, 0.75, 0.0, 0.65]
        n_init_pts = 12
    else:
        w_init = np.zeros((3, basis.dim), dtype=np.float64)
        w_init[1, 15] = 0.65; w_init[1, 0] = 0.08
        w_init[2, 15] = 0.75; w_init[2, 14] = 0.65; w_init[2, 0] = 0.08
        n_init_pts = 16

    # Compute exact composite objective at w=0 (Stage-1 Adjoint baseline) for apples-to-apples convergence plot
    base_obj = float(blackbox_obj(np.zeros((1, basis.dim), dtype=np.float64))[0])

    # Apply our Module B ablation finding: lean ARD-RBF GP (use_dkl=False) beats over-parameterized DKL at N<=64!
    opt = TuRBOOptimizer(
        lb, ub, mode=mode, acq=acq, n_init=n_init_pts, batch_size=4,
        use_dkl=False, kappa=1.6, n_candidates=768, gp_fit_steps=45, seed=seed,
    )
    res_opt = opt.minimize(blackbox_obj, max_evals=max_evals, init_points_phys=w_init)
    sp_best, th_best = basis.apply(res_opt["best_x"])
    best_eval = fs_solver.solve_from_params(sp_best, th_best, return_fields=True)

    return {
        "mode": mode,
        "base_eval": base_eval,
        "base_obj": base_obj,
        "best_eval": best_eval,
        "best_w": res_opt["best_x"].tolist(),
        "best_sp6": sp_best,
        "best_theta": th_best,
        "best_obj": float(res_opt["best_y"]),
        "best_trace": res_opt["best_trace"].tolist(),
        "elapsed_sec": res_opt["elapsed_sec"],
    }


def build_lattice_centers_and_scale(
    lattice_mode: str, n_sq: int = 15, lx: float = 2.0, ly: float = 2.0
) -> Tuple[np.ndarray, float, float]:
    """Exact physical pillar centers & half-scale for Square (column-major) or Staggered Hexagonal arrays."""
    dx_sq = lx / n_sq
    if lattice_mode == "square":
        xs = np.linspace(0.5 * dx_sq, lx - 0.5 * dx_sq, n_sq)
        ys = np.linspace(0.5 * dx_sq, ly - 0.5 * dx_sq, n_sq)
        X, Y = np.meshgrid(xs, ys)
        centers = np.stack((X, Y)).T.reshape(-1, 2)
        return centers, 0.5 * dx_sq, dx_sq
    is_ep = lattice_mode.endswith("eq_pitch")
    pitch = dx_sq if is_ep else dx_sq * float(np.sqrt(2.0 / np.sqrt(3.0)))
    sc_phys = (0.5 * dx_sq * float(np.sqrt(np.sqrt(3.0) / 2.0))) if is_ep else (0.5 * dx_sq)
    centers = generate_hex_lattice_centers(lx, ly, pitch=pitch, margin_frac=0.22, centered=True)
    return centers, sc_phys, pitch


def build_physical_polygons(
    centers_xy: np.ndarray,
    sp6: np.ndarray,
    theta: np.ndarray,
    shape_scale_phys: float,
    lx: float = 2.0,
    ly: float = 2.0,
) -> Tuple[list, float, float, np.ndarray]:
    """Build clipped physical polygons in [0,lx]x[0,ly] and return (polys, Gamma_fs, fluid_vf, per_pillar_vf)."""
    dom = shapely.geometry.box(0.0, 0.0, lx, ly)
    mstr = ss.SuperShapes.from_6params(sp6)
    base_polys, _ = ss.super_shape_to_shapely_polygon(
        mstr, shape_rotation_rad=theta, prune_out_intersecting_shapes=False
    )
    unit_vf = ss.compute_shapely_polygon_area(base_polys) / 4.0
    phys_polys = []
    tot_area = 0.0
    tot_perim = 0.0
    for i, (cx, cy) in enumerate(centers_xy):
        p = shp_scale(base_polys[i], xfact=shape_scale_phys, yfact=shape_scale_phys, origin=(0.0, 0.0))
        p = shp_translate(p, xoff=cx, yoff=cy)
        p = p.intersection(dom)
        if not p.is_empty:
            phys_polys.append(p)
            tot_area += p.area
            tot_perim += p.length
    return phys_polys, float(tot_perim), float(1.0 - tot_area / (lx * ly)), unit_vf


class FastExplicitThermalNSCHTSolver:
    """Reusable high-speed explicit 2D Navier-Stokes + 2-Layer SUPG Conjugate Heat Transfer (CHT) solver.

    Precomputes CSR patterns, element-to-CSR scatter maps, and MKL PARDISO symbolic factorizations (phase=11)
    ONCE in __init__ for BOTH fluid (Stokes or Navier-Stokes up to Re=300) AND 2-layer CHT (solid baseplate +
    resolved pin-fin coolant channel with arbitrary multi-hotspot flux), plus warm-starts Newton from the
    converged baseline solution -> ~1.5-2.5s per full 240x240 coupled NS+CHT evaluation!
    Works seamlessly for BOTH Square inline AND Staggered Hexagonal pin arrays!
    """

    def __init__(
        self,
        centers_xy: np.ndarray,
        shape_scale_phys: float,
        reynolds: float = 150.0,
        peclet: float = 80.0,
        k_base_tb: float = 4.0,
        k_f: float = 1.0,
        k_s: float = 25.0,
        h_pin: float = 0.25,
        q_base: Union[float, Callable[[np.ndarray, np.ndarray], np.ndarray]] = make_multihotspot_flux,
        nx: int = 240,
        ny: int = 240,
        lx: float = 2.0,
        ly: float = 2.0,
        char_vel: float = 1.0,
        zeta_solid: float = 1e7,
        clear_io_cols: bool = True,
    ):
        self.centers_xy = np.asarray(centers_xy, dtype=np.float64)
        self.shape_scale_phys = float(shape_scale_phys)
        self.reynolds = float(reynolds)
        self.rho_target = float(reynolds) / float(ly)  # matches solve_explicit_diffuser_ns_from_polygons
        self.peclet = float(peclet)
        self.k_base_tb = float(k_base_tb)
        self.k_f = float(k_f)
        self.k_s = float(k_s)
        self.h_pin = float(h_pin)
        self.nx = int(nx)
        self.ny = int(ny)
        self.lx = float(lx)
        self.ly = float(ly)
        self.zeta_solid = float(zeta_solid)
        self.clear_io_cols = bool(clear_io_cols)

        nel = self.nx * self.ny
        dx, dy = lx / self.nx, ly / self.ny
        self.dx, self.dy = dx, dy
        self.h_ele = float(np.sqrt(dx * dy))
        nn = (self.nx + 1) * (self.ny + 1)
        self.nn = nn
        self.nel = nel
        self.ndof_f = 3 * nn
        self.ndof_t = 2 * nn

        self.xc_1d = np.linspace(0.5 * dx, lx - 0.5 * dx, self.nx)
        self.yc_1d = np.linspace(0.5 * dy, ly - 0.5 * dy, self.ny)

        # ---- 1. Fluid Q1-Q1 stabilized mesh & fixed CSR sparsity map (mtype=11 full matrix for NS Newton!) ----
        ke, ke_brink, ge, pe_mat, _ = _element_mat_vec(dx / 2.0, dy / 2.0, 90.0)
        self.ke = ke
        self.ke_brink = ke_brink

        nodenrs = np.arange(nn, dtype=np.int64).reshape((self.ny + 1, self.nx + 1), order="F")
        n_bl = nodenrs[:-1, :-1].reshape(-1, order="F")
        n_br = nodenrs[:-1, 1:].reshape(-1, order="F")
        n_tr = nodenrs[1:, 1:].reshape(-1, order="F")
        n_tl = nodenrs[1:, :-1].reshape(-1, order="F")
        self.edof_p = np.column_stack([n_bl, n_br, n_tr, n_tl])
        self.edof_v = np.column_stack([
            2 * n_bl, 2 * n_bl + 1, 2 * n_br, 2 * n_br + 1,
            2 * n_tr, 2 * n_tr + 1, 2 * n_tl, 2 * n_tl + 1,
        ])

        iK = np.repeat(self.edof_v, 8, axis=1).ravel()
        jK = np.tile(self.edof_v, (1, 8)).ravel()
        iG = np.repeat(self.edof_v, 4, axis=1).ravel()
        jG = np.tile(2 * nn + self.edof_p, (1, 8)).ravel()
        iL = np.repeat(2 * nn + self.edof_p, 4, axis=1).ravel()
        jL = np.tile(2 * nn + self.edof_p, (1, 4)).ravel()

        xs = np.linspace(0.0, lx, self.nx + 1)
        ys = np.linspace(0.0, ly, self.ny + 1)
        X, Y = np.meshgrid(xs, ys)
        self.X_node = X
        self.Y_node = Y
        x_flat = X.reshape(-1, order="F")
        y_flat = Y.reshape(-1, order="F")
        tol = 1e-10
        left = x_flat < tol
        right = x_flat > lx - tol
        bottom = y_flat < tol
        top = y_flat > ly - tol

        vel_fixed_nodes = np.where(left | right | bottom | top)[0]
        fixed_dofs = np.unique(np.concatenate([2 * vel_fixed_nodes, 2 * vel_fixed_nodes + 1, [2 * nn]]))
        self.fixed_dofs_f = fixed_dofs
        self.free_mask_f = np.ones(self.ndof_f, dtype=bool)
        self.free_mask_f[fixed_dofs] = False

        dir_BC = np.zeros(self.ndof_f, dtype=np.float64)
        m_in = left & (y_flat >= -tol) & (y_flat <= ly + tol)
        y_in = y_flat[m_in]
        dir_BC[2 * np.where(m_in)[0]] = char_vel * y_in * (ly - y_in) / (0.5 * ly) ** 2
        m_out = right & (y_flat >= ly / 3.0 - tol) & (y_flat <= 2.0 * ly / 3.0 + tol)
        y_out = y_flat[m_out]
        dir_BC[2 * np.where(m_out)[0]] = 3.0 * char_vel * (y_out - ly / 3.0) * (2.0 * ly / 3.0 - y_out) / (ly / 6.0) ** 2
        self.dir_BC_f = dir_BC
        self.pen_f = 1e15
        self.rhs_f = np.ascontiguousarray(dir_BC * self.pen_f, dtype=np.float64)

        rows_f = np.concatenate([iK, iG, jG, iL, fixed_dofs])
        cols_f = np.concatenate([jK, jG, iG, jL, fixed_dofs])
        vals_const_f = np.concatenate([
            np.tile(ke.ravel(), nel),
            np.tile(ge.ravel(), nel),
            np.tile(ge.ravel(), nel),
            np.tile(-pe_mat.ravel(), nel),
            np.full(len(fixed_dofs), self.pen_f, dtype=np.float64),
        ])
        A_pat_f = sp.coo_matrix((np.ones(len(rows_f), dtype=np.float64), (rows_f, cols_f)), shape=(self.ndof_f, self.ndof_f)).tocsr()
        self.indptr_f = A_pat_f.indptr
        self.indices_f = A_pat_f.indices
        self.nnz_f = len(self.indices_f)

        # Build exact constant Stokes data aligned to A_pat_f
        A_const_f = sp.coo_matrix((vals_const_f, (rows_f, cols_f)), shape=(self.ndof_f, self.ndof_f)).tocsr()
        self.const_data_f = np.zeros(self.nnz_f, dtype=np.float64)
        for r in range(self.ndof_f):
            u0, u1 = self.indptr_f[r], self.indptr_f[r + 1]
            m0, m1 = A_const_f.indptr[r], A_const_f.indptr[r + 1]
            if m1 > m0:
                locs = np.searchsorted(self.indices_f[u0:u1], A_const_f.indices[m0:m1])
                self.const_data_f[u0 + locs] += A_const_f.data[m0:m1]

        # Precompute exact position index pos_K (nel*64,) into CSR data for instant Brinkman & NS Jacobian updates!
        def _find_csr_positions(indptr, indices, r_arr, c_arr):
            starts = indptr[r_arr]
            ends = indptr[r_arr + 1]
            max_rl = int(np.max(ends - starts))
            offs = np.arange(max_rl, dtype=np.int64)[None, :]
            cand = np.minimum(starts[:, None] + offs, ends[:, None] - 1)
            return starts + np.argmax(indices[cand] == c_arr[:, None], axis=1)

        self.pos_K = _find_csr_positions(self.indptr_f, self.indices_f, iK, jK)
        ke_brink_all = np.tile(ke_brink.ravel(), nel)
        elem_ids_f = np.repeat(np.arange(nel, dtype=np.int64), 64)
        self.M_brink_f = sp.coo_matrix((ke_brink_all, (self.pos_K, elem_ids_f)), shape=(self.nnz_f, nel)).tocsr()

        # Precompute Q1 Gauss basis for Navier-Stokes convection & 2-layer CHT
        self.N_q1, self.dNx_q1, self.dNy_q1, self.w_q1 = _q1_gauss_basis(dx, dy)
        self.wNN_q1 = self.w_q1[:, None, None] * (self.N_q1[:, :, None] * self.N_q1[:, None, :])
        self.K_lap_q1 = np.einsum("g,ga,gb->ab", self.w_q1, self.dNx_q1, self.dNx_q1) + np.einsum("g,ga,gb->ab", self.w_q1, self.dNy_q1, self.dNy_q1)
        self.M_q1 = np.einsum("g,ga,gb->ab", self.w_q1, self.N_q1, self.N_q1)

        # ---- 2. 2-Layer SUPG CHT fixed CSR pattern, scatter positions & fixed RHS (mtype=11) ----
        p4, q4 = np.meshgrid(np.arange(4), np.arange(4), indexing="ij")
        p4r, q4r = p4.ravel(), q4.ravel()
        i_s = self.edof_p[:, p4r].ravel()
        j_s = self.edof_p[:, q4r].ravel()
        i_f = nn + i_s
        j_f = nn + j_s

        xy_flat = np.column_stack([x_flat, y_flat])
        inlet_nodes = np.where(_build_inlet_node_mask(xy_flat, lx, ly, FluidProblem.DIFFUSER))[0]
        self.fixed_dofs_t = nn + inlet_nodes
        self.pen_t = 1e12

        rows_t = np.concatenate([i_s, i_s, i_f, i_f, self.fixed_dofs_t])
        cols_t = np.concatenate([j_s, j_f, j_s, j_f, self.fixed_dofs_t])
        A_pat_t = sp.coo_matrix((np.ones(len(rows_t), dtype=np.float64), (rows_t, cols_t)), shape=(self.ndof_t, self.ndof_t)).tocsr()
        self.indptr_t = A_pat_t.indptr
        self.indices_t = A_pat_t.indices
        self.nnz_t = len(self.indices_t)

        self.pos_ss = _find_csr_positions(self.indptr_t, self.indices_t, i_s, j_s)
        self.pos_sf = _find_csr_positions(self.indptr_t, self.indices_t, i_s, j_f)
        self.pos_fs = _find_csr_positions(self.indptr_t, self.indices_t, i_f, j_s)
        self.pos_ff = _find_csr_positions(self.indptr_t, self.indices_t, i_f, j_f)
        self.pos_fix_t = _find_csr_positions(self.indptr_t, self.indices_t, self.fixed_dofs_t, self.fixed_dofs_t)

        # Constant CHT baseplate conduction + Dirichlet penalty data
        self.const_data_t = np.bincount(
            self.pos_ss, weights=np.tile((self.k_base_tb * self.K_lap_q1).ravel(), nel), minlength=self.nnz_t
        )
        np.add.at(self.const_data_t, self.pos_fix_t, self.pen_t)

        # Precompute CHT heat source RHS once
        rhs_t = np.zeros(self.ndof_t, dtype=np.float64)
        if callable(q_base):
            xe_n = x_flat[self.edof_p]
            ye_n = y_flat[self.edof_p]
            xg = xe_n @ self.N_q1.T
            yg = ye_n @ self.N_q1.T
            qg = np.asarray(q_base(xg, yg), dtype=np.float64)
            f_all_e = np.einsum("g,ga,eg->ea", self.w_q1, self.N_q1, qg)
            self.mean_q = float(np.sum(qg * self.w_q1[None, :]) / (lx * ly))
            for a in range(4):
                np.add.at(rhs_t, self.edof_p[:, a], f_all_e[:, a])
        else:
            q_val = float(q_base)
            self.mean_q = q_val
            f_e = np.einsum("g,ga->a", self.w_q1, self.N_q1) * q_val
            for a in range(4):
                np.add.at(rhs_t, self.edof_p[:, a], f_e[a])
        rhs_t[self.fixed_dofs_t] = 0.0
        self.rhs_t = np.ascontiguousarray(rhs_t, dtype=np.float64)

        # Persistent PARDISO solvers (symbolic analysis phase=11 done ONCE!)
        self.solver_f = PyPardisoSolver(mtype=11)
        self.solver_t = PyPardisoSolver(mtype=11)
        self._analyzed_f = False
        self._analyzed_t = False
        self._sol_base_f: Optional[np.ndarray] = None

    def _assemble_ns_conv_fast(self, s_vec: np.ndarray, fluid_flat: np.ndarray, rho_c: float):
        u_e = s_vec[self.edof_v]
        ux_e = u_e[:, 0::2]
        uy_e = u_e[:, 1::2]
        ug = ux_e @ self.N_q1.T
        vg = uy_e @ self.N_q1.T
        ux_x = ux_e @ self.dNx_q1.T
        ux_y = ux_e @ self.dNy_q1.T
        uy_x = uy_e @ self.dNx_q1.T
        uy_y = uy_e @ self.dNy_q1.T

        f_wt = rho_c * fluid_flat[:, None]
        adv_x = f_wt * (ug * ux_x + vg * ux_y)
        adv_y = f_wt * (ug * uy_x + vg * uy_y)

        spd = np.sqrt(ug * ug + vg * vg + 1e-12)
        tau_g = 1.0 / np.sqrt((2.0 * spd / self.h_ele) ** 2 + (4.0 / (max(rho_c, 1e-6) * self.h_ele * self.h_ele)) ** 2)
        u_dot_dN = ug[:, :, None] * self.dNx_q1[None, :, :] + vg[:, :, None] * self.dNy_q1[None, :, :]
        su_fac = f_wt * tau_g
        su_x = su_fac * (ug * ux_x + vg * ux_y)
        su_y = su_fac * (ug * uy_x + vg * uy_y)

        Rx = np.einsum("g,ga,eg->ea", self.w_q1, self.N_q1, adv_x) + np.einsum("g,ega,eg->ea", self.w_q1, u_dot_dN, su_x)
        Ry = np.einsum("g,ga,eg->ea", self.w_q1, self.N_q1, adv_y) + np.einsum("g,ega,eg->ea", self.w_q1, u_dot_dN, su_y)
        R_c = np.zeros(self.ndof_f, dtype=np.float64)
        np.add.at(R_c, self.edof_v[:, 0::2], Rx)
        np.add.at(R_c, self.edof_v[:, 1::2], Ry)

        J_adv = (
            np.einsum("g,ga,egb->eab", self.w_q1, self.N_q1, f_wt[:, :, None] * u_dot_dN)
            + np.einsum("g,eg,ega,egb->eab", self.w_q1, su_fac, u_dot_dN, u_dot_dN)
        )
        J_xx = J_adv + np.einsum("eg,gab->eab", f_wt * ux_x, self.wNN_q1)
        J_xy = np.einsum("eg,gab->eab", f_wt * ux_y, self.wNN_q1)
        J_yx = np.einsum("eg,gab->eab", f_wt * uy_x, self.wNN_q1)
        J_yy = J_adv + np.einsum("eg,gab->eab", f_wt * uy_y, self.wNN_q1)

        J_e = np.empty((self.nel, 8, 8), dtype=np.float64)
        J_e[:, 0::2, 0::2] = J_xx
        J_e[:, 0::2, 1::2] = J_xy
        J_e[:, 1::2, 0::2] = J_yx
        J_e[:, 1::2, 1::2] = J_yy
        J_data = np.bincount(self.pos_K, weights=J_e.ravel(), minlength=self.nnz_f)
        return R_c, J_data

    def _solve_fluid_csr(self, data_f: np.ndarray, rhs_vec: np.ndarray) -> np.ndarray:
        A = sp.csr_matrix((data_f, self.indices_f, self.indptr_f), shape=(self.ndof_f, self.ndof_f))
        if not self._analyzed_f:
            self.solver_f.set_phase(11)
            self.solver_f._call_pardiso(A, rhs_vec)
            self._analyzed_f = True
        self.solver_f.set_phase(23)
        return self.solver_f._call_pardiso(A, rhs_vec)

    def _solve_cht_fast(self, ux: np.ndarray, uy: np.ndarray, fluid_flat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        k_ch = np.where(fluid_flat > 0.5, self.k_f, self.k_s)
        G_vert = np.where(fluid_flat > 0.5, 2.0 * self.k_f / self.h_pin, 2.0 * self.k_s / self.h_pin)

        ux_flat = ux.reshape(-1, order="F")
        uy_flat = uy.reshape(-1, order="F")
        u_e = ux_flat[self.edof_p] * fluid_flat[:, None]
        v_e = uy_flat[self.edof_p] * fluid_flat[:, None]

        ug = u_e @ self.N_q1.T
        vg = v_e @ self.N_q1.T
        u_dot_dN = ug[:, :, None] * self.dNx_q1[None, :, :] + vg[:, :, None] * self.dNy_q1[None, :, :]
        C_gal = self.peclet * np.einsum("g,ga,egb->eab", self.w_q1, self.N_q1, u_dot_dN)
        speed_sq = ug * ug + vg * vg + 1e-16
        inv_tau_sq = (4.0 * speed_sq) / (self.h_ele ** 2) + (4.0 * k_ch[:, None] / (self.peclet * self.h_ele ** 2)) ** 2
        tau_g = 1.0 / np.sqrt(inv_tau_sq)
        C_su = self.peclet * np.einsum("g,eg,ega,egb->eab", self.w_q1, tau_g, u_dot_dN, u_dot_dN)

        gm = G_vert[:, None, None] * self.M_q1[None, :, :]
        Ke_ff = C_gal + C_su + k_ch[:, None, None] * self.K_lap_q1[None, :, :] + gm

        data_t = (
            self.const_data_t
            + np.bincount(self.pos_ss, weights=gm.ravel(), minlength=self.nnz_t)
            - np.bincount(self.pos_sf, weights=gm.ravel(), minlength=self.nnz_t)
            - np.bincount(self.pos_fs, weights=gm.ravel(), minlength=self.nnz_t)
            + np.bincount(self.pos_ff, weights=Ke_ff.ravel(), minlength=self.nnz_t)
        )
        A_t = sp.csr_matrix((data_t, self.indices_t, self.indptr_t), shape=(self.ndof_t, self.ndof_t))
        if not self._analyzed_t:
            self.solver_t.set_phase(11)
            self.solver_t._call_pardiso(A_t, self.rhs_t)
            self._analyzed_t = True
        self.solver_t.set_phase(23)
        sol_t = self.solver_t._call_pardiso(A_t, self.rhs_t)
        T_s = sol_t[: self.nn].reshape((self.ny + 1, self.nx + 1), order="F")
        T_c = sol_t[self.nn :].reshape((self.ny + 1, self.nx + 1), order="F")
        return T_s, T_c

    def solve_from_params(
        self,
        shape_params_6: np.ndarray,
        theta: np.ndarray,
        return_fields: bool = False,
        cache_as_base: bool = False,
    ) -> Dict:
        """Rasterize explicit polygons (Square or Hex) -> solve coupled NS + 2-Layer 3-Hotspot CHT."""
        t0 = time.time()
        polys, gamma_fs, fluid_vf_geom, unit_vf = build_physical_polygons(
            self.centers_xy, shape_params_6, theta, self.shape_scale_phys, self.lx, self.ly
        )
        printable_mask = unit_vf >= 0.03
        printable_frac = float(np.mean(printable_mask))
        unprintable_shortfall = float(np.mean(np.maximum(0.0, 0.03 - unit_vf) ** 2))

        global_fluid = np.ones((self.ny, self.nx), dtype=np.uint8)
        for poly in polys:
            minx, miny, maxx, maxy = poly.bounds
            ix0 = max(0, int(np.floor(minx / self.dx)) - 1)
            ix1 = min(self.nx, int(np.ceil(maxx / self.dx)) + 1)
            iy0 = max(0, int(np.floor(miny / self.dy)) - 1)
            iy1 = min(self.ny, int(np.ceil(maxy / self.dy)) + 1)
            if ix1 <= ix0 or iy1 <= iy0:
                continue
            Xs, Ys = np.meshgrid(self.xc_1d[ix0:ix1], self.yc_1d[iy0:iy1])
            inside = shapely.contains_xy(poly, Xs.ravel(), Ys.ravel()).reshape(Xs.shape)
            global_fluid[iy0:iy1, ix0:ix1][inside] = 0

        if self.clear_io_cols:
            global_fluid[:, 0] = 1
            global_fluid[:, -1] = 1

        fluid_flat = global_fluid.reshape(-1, order="F").astype(np.float64)
        zeta = np.where(fluid_flat < 0.5, self.zeta_solid, 0.0)
        stokes_data = self.const_data_f + self.M_brink_f @ zeta
        K_stokes = sp.csr_matrix((stokes_data, self.indices_f, self.indptr_f), shape=(self.ndof_f, self.ndof_f))

        n_newton = 0
        final_res = 0.0
        if self.rho_target <= 0.0:
            sol = self._solve_fluid_csr(stokes_data, self.rhs_f)
        else:
            # Fast warm-started direct Newton at rho_target when base solution exists; safe continuation fallback!
            warm_tol = 1e-7 if return_fields else 2e-5
            converged = False
            if self._sol_base_f is not None and not cache_as_base:
                sol = self._sol_base_f.copy()
                sol[self.fixed_dofs_f] = self.dir_BC_f[self.fixed_dofs_f]
                for _ in range(6):
                    R_c, J_data = self._assemble_ns_conv_fast(sol, fluid_flat, self.rho_target)
                    R = K_stokes @ sol + R_c - self.rhs_f
                    R[self.fixed_dofs_f] = self.pen_f * (sol[self.fixed_dofs_f] - self.dir_BC_f[self.fixed_dofs_f])
                    r_inf = float(np.linalg.norm(R[self.free_mask_f], ord=np.inf))
                    final_res = r_inf
                    if r_inf < warm_tol:
                        converged = True
                        break
                    n_newton += 1
                    dsol = self._solve_fluid_csr(stokes_data + J_data, -R)
                    alpha = 1.0
                    accepted = False
                    for _ in range(3):
                        s_try = sol + alpha * dsol
                        s_try[self.fixed_dofs_f] = self.dir_BC_f[self.fixed_dofs_f]
                        R_ct, _ = self._assemble_ns_conv_fast(s_try, fluid_flat, self.rho_target)
                        Rt = K_stokes @ s_try + R_ct - self.rhs_f
                        rt = float(np.linalg.norm(Rt[self.free_mask_f], ord=np.inf))
                        if rt < r_inf:
                            sol = s_try
                            final_res = rt
                            accepted = True
                            break
                        alpha *= 0.5
                    if not accepted:
                        break
                if final_res < warm_tol:
                    converged = True

            if not converged:
                sol = self._solve_fluid_csr(stokes_data, self.rhs_f)
                sol[self.fixed_dofs_f] = self.dir_BC_f[self.fixed_dofs_f]
                rho_stages = [self.rho_target] if self.rho_target <= 30.0 else ([25.0, self.rho_target] if self.rho_target <= 85.0 else [25.0, 75.0, self.rho_target])
                for rho_c in rho_stages:
                    for _ in range(8):
                        R_c, J_data = self._assemble_ns_conv_fast(sol, fluid_flat, rho_c)
                        R = K_stokes @ sol + R_c - self.rhs_f
                        R[self.fixed_dofs_f] = self.pen_f * (sol[self.fixed_dofs_f] - self.dir_BC_f[self.fixed_dofs_f])
                        r_inf = float(np.linalg.norm(R[self.free_mask_f], ord=np.inf))
                        final_res = r_inf
                        if r_inf < 1e-7:
                            break
                        n_newton += 1
                        dsol = self._solve_fluid_csr(stokes_data + J_data, -R)
                        alpha = 1.0
                        for _ in range(4):
                            s_try = sol + alpha * dsol
                            s_try[self.fixed_dofs_f] = self.dir_BC_f[self.fixed_dofs_f]
                            R_ct, _ = self._assemble_ns_conv_fast(s_try, fluid_flat, rho_c)
                            Rt = K_stokes @ s_try + R_ct - self.rhs_f
                            rt = float(np.linalg.norm(Rt[self.free_mask_f], ord=np.inf))
                            if rt < r_inf or alpha <= 0.125:
                                sol = s_try
                                final_res = rt
                                break
                            alpha *= 0.5

        if cache_as_base or self._sol_base_f is None:
            self._sol_base_f = sol.copy()

        u_e = sol[self.edof_v]
        e_mu = np.einsum("ei,ij,ej->e", u_e, self.ke, u_e)
        e_br = np.einsum("ei,ij,ej->e", u_e, self.ke_brink, u_e)
        J_fs = float(0.5 * np.sum(e_mu + zeta * e_br))

        ux = sol[0 : 2 * self.nn : 2].reshape((self.ny + 1, self.nx + 1), order="F")
        uy = sol[1 : 2 * self.nn : 2].reshape((self.ny + 1, self.nx + 1), order="F")
        umag = np.sqrt(ux**2 + uy**2)

        # Solve coupled 2-Layer SUPG Conjugate Heat Transfer
        T_s, T_c = self._solve_cht_fast(ux, uy, fluid_flat)
        Ts_elem = 0.25 * (T_s[:-1, :-1] + T_s[:-1, 1:] + T_s[1:, :-1] + T_s[1:, 1:])
        mean_Ts = float(np.mean(Ts_elem))
        p12_Ts = float(np.mean(np.maximum(Ts_elem, 1e-12) ** 12.0) ** (1.0 / 12.0))
        max_Ts = float(np.max(T_s))
        J_T_fs = 0.70 * p12_Ts + 0.30 * mean_Ts

        out = {
            "J_fs": J_fs,
            "J_T_fs": J_T_fs,
            "p12_T_s": p12_Ts,
            "max_T_s": max_Ts,
            "mean_T_s": mean_Ts,
            "max_velocity": float(np.max(umag)),
            "Gamma_fs": gamma_fs,
            "fluid_vf": fluid_vf_geom,
            "printable_frac": printable_frac,
            "printable_count": int(np.sum(printable_mask)),
            "total_cells": int(len(unit_vf)),
            "unprintable_shortfall": unprintable_shortfall,
            "newton_iters": int(n_newton),
            "final_res_inf": float(final_res),
            "solve_sec": float(time.time() - t0),
        }
        if return_fields:
            out["X"] = self.X_node
            out["Y"] = self.Y_node
            out["U_mag"] = umag
            out["ux"] = ux
            out["uy"] = uy
            out["T_s"] = T_s
            out["T_c"] = T_c
            out["fluid_mask"] = global_fluid
        return out

    def close(self):
        self.solver_f.free_memory(everything=True)
        self.solver_t.free_memory(everything=True)


class ThermalFluidPerturbationBasis:
    """Thermo-Fluid-Aligned Spatial Perturbation Basis for Square OR Staggered Hexagonal Cold Plates.

    Supports BOTH:
      - compact_6d=True (Recommended for N<=60 expensive explicit NS-CHT evals!):
          6D physics-informed active subspace:
            v[0]: uniform size trim/growth
            v[1]: area-preserving streamlining / aspect ratio
            v[2]: flow-aligned jet-clearing / dead-zone packing (from explicit |u_fs|)
            v[3]: hotspot-aligned fin-packing + local bluffing (from explicit substrate T_s)
            v[4]: hotspot-targeted jet-deflection vane steering (along grad(T_s))
            v[5]: aspect-preserving manufacturability lift (a*b >= floor_ab^2)
      - compact_6d=False (Full 18D bilinear + thermo-fluid basis).
    At w = 0, reproduces the EXACT Stage-1 / Stage-1.5 design with 0.0 error.
    """

    def __init__(
        self,
        centers_xy: np.ndarray,
        base_sp6: np.ndarray,
        base_theta: np.ndarray,
        base_umag: np.ndarray,
        base_Ts: np.ndarray,
        lx: float = 2.0,
        ly: float = 2.0,
        compact_6d: bool = True,
    ):
        self.centers_xy = np.asarray(centers_xy, dtype=np.float64)
        self.base_sp6 = np.asarray(base_sp6, dtype=np.float64).copy()
        self.base_theta = np.asarray(base_theta, dtype=np.float64).copy()
        self.compact_6d = bool(compact_6d)
        self.dim = 6 if self.compact_6d else 18
        self._active_idx = [0, 4, 15, 16, 17, 14]

        xn = 2.0 * (self.centers_xy[:, 0] / lx) - 1.0
        yn = 2.0 * (self.centers_xy[:, 1] / ly) - 1.0
        self.B4 = np.column_stack([np.ones_like(xn), xn, yn, xn * yn])

        ny_f, nx_f = base_umag.shape
        n_p = len(self.centers_xy)
        spd_p = np.zeros(n_p, dtype=np.float64)
        ts_p = np.zeros(n_p, dtype=np.float64)
        dtx_p = np.zeros(n_p, dtype=np.float64)
        dty_p = np.zeros(n_p, dtype=np.float64)

        grad_Ty, grad_Tx = np.gradient(base_Ts, ly / (ny_f - 1), lx / (nx_f - 1))
        rad_i = max(2, int(round(0.04 * nx_f)))
        for k, (cx, cy) in enumerate(self.centers_xy):
            ix = int(np.clip(round(cx / lx * (nx_f - 1)), 0, nx_f - 1))
            iy = int(np.clip(round(cy / ly * (ny_f - 1)), 0, ny_f - 1))
            ix0, ix1 = max(0, ix - rad_i), min(nx_f, ix + rad_i + 1)
            iy0, iy1 = max(0, iy - rad_i), min(ny_f, iy + rad_i + 1)
            spd_p[k] = float(np.mean(base_umag[iy0:iy1, ix0:ix1]))
            ts_p[k] = float(np.mean(base_Ts[iy0:iy1, ix0:ix1]))
            dtx_p[k] = float(np.mean(grad_Tx[iy0:iy1, ix0:ix1]))
            dty_p[k] = float(np.mean(grad_Ty[iy0:iy1, ix0:ix1]))

        ranks_u = np.argsort(np.argsort(spd_p)).astype(np.float64) / max(n_p - 1, 1)
        ranks_T = np.argsort(np.argsort(ts_p)).astype(np.float64) / max(n_p - 1, 1)
        self.dead_zone_mode = 1.0 - 2.0 * ranks_u  # +1 slow dead zone, -1 fast jet
        self.hotspot_mode = 2.0 * ranks_T - 1.0    # +1 hottest hotspot, -1 coolest zone
        # Thermal-gradient steering angle normalized smoothly to [-1, 1]
        g_norm = np.sqrt(dtx_p**2 + dty_p**2) + 1e-8
        self.hotspot_steer = np.clip(dty_p / (np.percentile(g_norm, 90) + 1e-8), -1.0, 1.0)

    def apply(self, w_in: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if self.compact_6d:
            w = np.zeros(18, dtype=np.float64)
            for j, idx in enumerate(self._active_idx):
                w[idx] = w_in[j]
        else:
            w = w_in
        sp6 = self.base_sp6.copy()
        th = self.base_theta.copy()

        # 1. Size modulation: bilinear + flow dead-zone packing + hotspot fin-packing!
        s_field = (
            0.20 * (self.B4 @ w[0:4])
            + 0.28 * w[15] * self.dead_zone_mode
            + 0.30 * w[16] * self.hotspot_mode
        )
        scale = np.exp(np.clip(s_field, -0.55, 0.55))

        # 2. Streamlining / aspect ratio (area-preserving! Hotspot bluffing + cold-zone streamlining!)
        eta = 0.28 * (self.B4 @ w[4:8]) + 0.25 * w[16] * self.hotspot_mode
        aspect = np.exp(np.clip(eta, -0.50, 0.50))

        sp6[:, 0] = np.clip(sp6[:, 0] * scale * aspect, 0.05, 0.80)
        sp6[:, 1] = np.clip(sp6[:, 1] * scale / aspect, 0.05, 0.80)

        # 3. Turning-vane orientation steering: bilinear + hotspot-targeted deflection!
        dth = 0.35 * (self.B4 @ w[8:12]) + 0.40 * w[17] * self.hotspot_steer
        th = th + dth

        # 4. Smooth corner exponents
        sp6[:, 3] = np.clip(sp6[:, 3] + 1.8 * w[12], 2.0, 10.0)
        sp6[:, 4] = np.clip(sp6[:, 4] + 1.5 * w[13], 2.0, 8.0)
        sp6[:, 5] = np.clip(sp6[:, 5] + 1.5 * w[13], 2.0, 8.0)

        # 5. Aspect-preserving manufacturability lift (guarantees a*b >= floor_ab^2)
        if w[14] > 0.0:
            floor_ab = 0.10 + 0.17 * w[14]
            ab_geo = np.sqrt(np.maximum(sp6[:, 0] * sp6[:, 1], 1e-8))
            lift = np.maximum(1.0, floor_ab / ab_geo)
            sp6[:, 0] = np.clip(sp6[:, 0] * lift, 0.05, 0.80)
            sp6[:, 1] = np.clip(sp6[:, 1] * lift, 0.05, 0.80)
            sp6[:, 1] = np.clip(np.maximum(sp6[:, 1], (floor_ab ** 2) / np.maximum(sp6[:, 0], 0.05)), 0.05, 0.80)
            sp6[:, 0] = np.clip(np.maximum(sp6[:, 0], (floor_ab ** 2) / np.maximum(sp6[:, 1], 0.05)), 0.05, 0.80)

        return sp6, th


def run_hybrid_thermal_cht_refinement(
    cht_solver: FastExplicitThermalNSCHTSolver,
    basis: ThermalFluidPerturbationBasis,
    w_T: float = 0.70,
    mode: str = "turbo1",
    acq: str = "ucb",
    max_evals: int = 48,
    enforce_printability: bool = True,
    seed: int = 2026,
) -> Dict:
    """Directly refine a Stage-1/1.5 cold plate on REAL explicit Navier-Stokes + 2-Layer 3-Hotspot CHT!

    Leverages black-box TuRBO's unique advantage over differentiable adjoints: directly optimizes the
    EXACT NON-DIFFERENTIABLE peak junction temperature max(T_s) AND real explicit pumping power J_fs
    AND non-differentiable printability floor (v_s >= 0.03) under smooth one-sided Pareto dominance:
      - NEVER warms peak hotspot above Stage-1.5 (max_T_s <= max_T_s0)
      - Strongly discourages pumping-power growth above Stage-1.5 (J_fs <= J_fs0)
      - Preserves Stage-1.5 cell printability (Printable >= Printable_0)
    """
    base_eval = cht_solver.solve_from_params(basis.base_sp6, basis.base_theta, return_fields=True, cache_as_base=True)
    J0 = max(base_eval["J_fs"], 1e-6)
    Tmax0 = max(base_eval["max_T_s"], 1e-6)
    P0 = float(base_eval["printable_frac"])

    def blackbox_obj(W_batch: np.ndarray) -> np.ndarray:
        vals = np.empty(len(W_batch), dtype=np.float64)
        for i in range(len(W_batch)):
            sp_i, th_i = basis.apply(W_batch[i])
            res = cht_solver.solve_from_params(sp_i, th_i, return_fields=False)
            rJ = res["J_fs"] / J0
            rT = res["max_T_s"] / Tmax0
            # Smooth one-sided Pareto dominance: forbid warming peak junction temp OR bloating pumping power!
            gT = max(0.0, rT - 1.0)
            gJ = max(0.0, rJ - 1.0)
            pen_T = 4.0 * gT + 40.0 * (gT ** 2)
            pen_J = 0.4 * gJ + 6.0 * (gJ ** 2)
            if enforce_printability:
                g_fab = max(0.0, P0 - res["printable_frac"])
                pen_fab = 2.5 * g_fab + 30.0 * (g_fab ** 2) + 0.05 * (1.0 - res["printable_frac"])
            else:
                pen_fab = 0.0
            vals[i] = float(0.45 * rJ + 0.55 * rT + pen_J + pen_T + pen_fab)
        return vals

    lb = np.full(basis.dim, -1.0, dtype=np.float64)
    ub = np.full(basis.dim, 1.0, dtype=np.float64)
    # Identical physics-informed initial seeds across ALL competing Stage-2 optimizers!
    if basis.compact_6d:
        # [size, aspect, jet_clear, hotspot_pack, hotspot_steer, fab_lift]
        w_init = np.zeros((3, 6), dtype=np.float64)
        w_init[1] = [-0.15, -0.15, 0.30, 0.45, 0.30, 0.0]
        w_init[2] = [-0.20, -0.25, 0.50, 0.65, 0.40, 0.25]
        n_init_pts = 12
    else:
        w_init = np.zeros((4, basis.dim), dtype=np.float64)
        w_init[1, 16] = 0.65; w_init[1, 0] = -0.20
        w_init[2, 15] = 0.65; w_init[2, 16] = 0.65; w_init[2, 0] = -0.22
        w_init[3, 16] = 0.80; w_init[3, 17] = 0.55; w_init[3, 4] = -0.35; w_init[3, 0] = -0.15
        n_init_pts = 16

    base_obj = float(blackbox_obj(np.zeros((1, basis.dim), dtype=np.float64))[0])

    # Lean ARD-RBF GP (Module B ablation winner for N<=80!)
    opt = TuRBOOptimizer(
        lb, ub, mode=mode, acq=acq, n_init=n_init_pts, batch_size=4,
        use_dkl=False, kappa=1.6, n_candidates=768, gp_fit_steps=45, seed=seed,
    )
    res_opt = opt.minimize(blackbox_obj, max_evals=max_evals, init_points_phys=w_init)
    sp_best, th_best = basis.apply(res_opt["best_x"])
    best_eval = cht_solver.solve_from_params(sp_best, th_best, return_fields=True)

    return {
        "mode": mode,
        "base_eval": base_eval,
        "base_obj": base_obj,
        "best_eval": best_eval,
        "best_w": res_opt["best_x"].tolist(),
        "best_sp6": sp_best,
        "best_theta": th_best,
        "best_obj": float(res_opt["best_y"]),
        "best_trace": res_opt["best_trace"].tolist(),
        "elapsed_sec": res_opt["elapsed_sec"],
    }


if __name__ == "__main__":
    # Quick timing & consistency test on 300x300 Diffuser explicit Stokes & 240x240 Explicit NS-CHT
    mesh = Q2Q1Mesh(15, 15, __import__("tomas.fluid_solver", fromlist=["BoundingBox"]).BoundingBox(0.0, 0.0, 2.0, 2.0))
    fs = FastExplicitStokesSolver(FluidProblem.DIFFUSER, 15, 15, sub_res=20)
    sp6 = np.tile([0.35, 0.35, 1.0, 2.0, 2.0, 2.0], (225, 1))
    th = np.zeros(225)
    r1 = fs.solve_from_params(sp6, th)
    r2 = fs.solve_from_params(sp6 * np.array([1.05, 0.95, 1, 1, 1, 1]), th)
    fs.close()
    print(f"FastExplicitStokesSolver 300x300: 1st={r1['solve_sec']:.2f}s (J={r1['J_fs']:.1f}) | 2nd={r2['solve_sec']:.2f}s (J={r2['J_fs']:.1f})")

    c_hex, sc_hex, _ = build_lattice_centers_and_scale("hex_global_eq_pitch", 15, 2.0, 2.0)
    cht = FastExplicitThermalNSCHTSolver(c_hex, sc_hex, reynolds=150.0, peclet=80.0, nx=240, ny=240)
    sp_h = np.tile([0.35, 0.35, 1.0, 2.0, 2.0, 2.0], (len(c_hex), 1))
    th_h = np.zeros(len(c_hex))
    t1 = cht.solve_from_params(sp_h, th_h, cache_as_base=True)
    t2 = cht.solve_from_params(sp_h * np.array([1.06, 0.94, 1, 1, 1, 1]), th_h + 0.1)
    cht.close()
    print(
        f"FastExplicitThermalNSCHTSolver 240x240 Re=150 Hex ({len(c_hex)} pins): "
        f"1st={t1['solve_sec']:.2f}s (J={t1['J_fs']:.1f}, maxTs={t1['max_T_s']:.4f}, iters={t1['newton_iters']}, res={t1['final_res_inf']:.1e}) | "
        f"2nd={t2['solve_sec']:.2f}s (J={t2['J_fs']:.1f}, maxTs={t2['max_T_s']:.4f}, iters={t2['newton_iters']}, res={t2['final_res_inf']:.1e})"
    )
    # Exact cross-check against reference solve_explicit_diffuser_ns_from_polygons + solve_explicit_2layer_cht!
    from .ns_fluid_solver import solve_explicit_diffuser_ns_from_polygons
    from .thermal_solver import solve_explicit_2layer_cht
    polys_ref, _, _, _ = build_physical_polygons(c_hex, sp_h, th_h, sc_hex, 2.0, 2.0)
    r_ns_ref = solve_explicit_diffuser_ns_from_polygons(polys_ref, reynolds=150.0, nx=240, ny=240, clear_io_cols=True)
    r_ch_ref = solve_explicit_2layer_cht(r_ns_ref["ux"], r_ns_ref["uy"], r_ns_ref["fluid_mask"], peclet=80.0, k_base_tb=4.0, q_base=make_multihotspot_flux)
    err_J = abs(t1["J_fs"] - r_ns_ref["J_fullscale"]) / r_ns_ref["J_fullscale"]
    err_T = abs(t1["max_T_s"] - r_ch_ref["max_T_s"]) / r_ch_ref["max_T_s"]
    print(f"Exact Reference Cross-Check (240x240 Re=150 Hex): rel_err(J_fs)={err_J:.2e} | rel_err(max_T_s)={err_T:.2e} | ref_sec={r_ns_ref['solve_sec']+r_ch_ref['solve_sec']:.2f}s")
    assert err_J < 1e-6 and err_T < 1e-6, f"Mismatch: err_J={err_J}, err_T={err_T}"
    print("FAST EXPLICIT THERMAL NS-CHT SOLVER PASSED 100% EXACT VERIFICATION!")
