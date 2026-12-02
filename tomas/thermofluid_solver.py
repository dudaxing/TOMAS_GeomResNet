"""Physically Self-Consistent 2.5D Coupled Thermo-Fluid Heat Sink Solvers & Optimizer (Gen 5).

Implements:
  1. First-principles full-scale explicit micro-resolved 2.5D Conjugate Heat Transfer (CHT)
     solver (`solve_explicit_2p5d_cht`): resolves every super-shape solid fin pixel-by-pixel
     with exact Q1-Q1 Stokes-Brinkman flow + coupled 2-layer Q1-SUPG energy equations
     (solid heated baseplate T_s + microchannel layer T_c with explicit solid fins k_s and
     flowing coolant k_f). Zero empirical fin-Nusselt closures in the explicit verifier!
  2. Differentiable Macro Homogenized 2-Layer Thermo-Fluid Solver (`MacroThermoFluid2LayerSolver`)
     built directly on `FastFluidSolver`'s Q2 velocity nodes with Q1-ADR/SUPG stabilization,
     persistent MKL PARDISO (`mtype=11`), and EXACT coupled Fluid->Thermal analytical adjoints
     propagating seamlessly through PyTorch autograd into `_FastStokesSolveFn`,
     `SquareGlobalSPDEnsemble`, and `DirectShapeNet`.
  3. Direct multiscale thermo-fluid optimizer (`run_thermofluid_optimization`) with physical
     two-scale eps^2 permeability scaling, unrestricted `smooth_low_m` microstructures, and
     true multi-objective (Chip Thermal Resistance vs. Pumping Power) Pareto optimization.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import time
import numpy as np
import scipy.sparse as sp
import torch
import torch.optim as optim
from pypardiso import PyPardisoSolver

from . import supershape as ss
from .fluid_solver import FastFluidSolver, FluidProblem, _y_parabolic
from .homogenizer import _element_mat_vec
from .geom_optimizer import DirectShapeNet, apply_reflection, FourierProjection
from .square_global_surrogate import SquareGlobalSPDEnsemble, homogenize_rotated_square_batch


# =============================================================================
# 1. PHYSICAL THERMAL PARAMETERS & HEAT FLUX PROFILES
# =============================================================================

@dataclass
class ThermalParams:
    """Nondimensionalized physical properties of a 2.5D Silicon-Water micro-pin-fin cold plate.

    Defaults correspond directly to a real laminar water-cooled Silicon micro-pin-fin chip:
      - Water coolant: k_f = 1.0 (~0.6 W/mK), Pr ~ 6.7, Re_cell ~ 4 => Pe = rho_cp = 400
      - Silicon fins:  k_s = 150.0 (k_Si / k_water ~ 150-230)
      - Thin Si die:   K_b = k_b * t_b = 0.8
      - Fin height:    H = 0.25 (H/eps = 3.75 on 15x15 Diffuser)
      - Bare floor:    exact Shah & London one-sided parallel-plate Nu_Dh = 5.385 (D_h = 2H)
                       => h_base = 5.385 * k_f / (2 * H) = 10.77
    """
    k_f: float = 1.0              # Coolant thermal conductivity
    k_s: float = 150.0            # Solid Silicon pin-fin thermal conductivity
    K_b: float = 0.8              # Heated chip baseplate in-plane conductance (k_b * t_b)
    H: float = 0.25               # Microchannel / pin-fin height
    rho_cp: float = 400.0         # Volumetric heat capacity (macro Pe when U=L=k_f=1)
    nu_floor_dh: float = 5.385    # Exact Shah-London Nu_{Dh} (D_h = 2H) for one-sided heated channel
    # First-principles lateral fin-to-fluid Nusselt closure for macro homogenized model:
    #   Nu_lat(vf, Pe_cell) = nu_c0 * (1 - vs)^(-nu_gap_exp) + nu_c1 * Pe_cell^nu_pe_exp
    nu_c0: float = 2.20
    nu_c1: float = 0.55
    nu_pe_exp: float = 0.50
    nu_gap_exp: float = 0.65
    k_eff_max_mult: float = 3.0   # Upper cap on Maxwell-Garnett fluid-layer k_eff / k_f

    @property
    def h_base(self) -> float:
        return self.nu_floor_dh * self.k_f / (2.0 * self.H)

    @property
    def g_fin_z(self) -> float:
        """Vertical baseplate-to-fin-midheight conductance per unit fin footprint area."""
        return 2.0 * self.k_s / self.H


def eval_heat_flux(
    x: np.ndarray,
    y: np.ndarray,
    lx: float,
    ly: float,
    profile: str = "uniform",
) -> np.ndarray:
    """Evaluate normalized chip heat flux q''(x, y) with domain mean = 1.0."""
    xn = x / lx
    yn = y / ly
    if profile == "uniform":
        q = np.ones_like(x, dtype=np.float64)
    elif profile == "dual_offcenter_hotspot":
        # Background 0.20 + two intense off-center wing hotspots at (x=0.50, y=0.18 & 0.82)
        # where an unobstructed central jet would bypass and cause severe overheating!
        sig_x = 0.14
        sig_y = 0.11
        g1 = np.exp(-0.5 * (((xn - 0.50) / sig_x) ** 2 + ((yn - 0.18) / sig_y) ** 2))
        g2 = np.exp(-0.5 * (((xn - 0.50) / sig_x) ** 2 + ((yn - 0.82) / sig_y) ** 2))
        q = 0.20 + 2.50 * (g1 + g2)
    elif profile == "center_rear_hotspot":
        sig_x = 0.16
        sig_y = 0.16
        g = np.exp(-0.5 * (((xn - 0.62) / sig_x) ** 2 + ((yn - 0.50) / sig_y) ** 2))
        q = 0.25 + 3.00 * g
    else:
        raise ValueError(f"Unknown heat flux profile: {profile}")
    return q / float(np.mean(q))


def get_inlet_mask_xy(
    x: np.ndarray,
    y: np.ndarray,
    lx: float,
    ly: float,
    problem: FluidProblem,
    tol: float = 1e-8,
) -> np.ndarray:
    """Boolean mask selecting fluid inlet boundary nodes (where T_f = 0)."""
    left = np.abs(x - 0.0) < tol
    if problem == FluidProblem.DIFFUSER:
        return left & (y >= -tol) & (y <= ly + tol)
    elif problem == FluidProblem.BENT_PIPE:
        return left & (y >= 0.8 * ly - tol) & (y <= 1.0 * ly + tol)
    elif problem == FluidProblem.BIFFURCATED_PIPE:
        return left & (y >= 0.25 * ly - tol) & (y <= 0.75 * ly + tol)
    elif problem == FluidProblem.DOUBLE_PIPE:
        m1 = left & (y >= ly / 6.0 - tol) & (y <= 2.0 * ly / 6.0 + tol)
        m2 = left & (y >= 4.0 * ly / 6.0 - tol) & (y <= 5.0 * ly / 6.0 + tol)
        return m1 | m2
    raise ValueError(f"Unsupported problem: {problem}")


def get_outlet_edges_info(
    xs: np.ndarray,
    ys: np.ndarray,
    lx: float,
    ly: float,
    problem: FluidProblem,
) -> List[Tuple[str, float, float]]:
    """Return list of (side, y0, y1) for outlet boundaries to integrate advective energy out."""
    if problem == FluidProblem.DIFFUSER:
        return [("right", ly / 3.0, 2.0 * ly / 3.0)]
    elif problem == FluidProblem.BENT_PIPE:
        return [("left", 0.0, 0.2 * ly)]
    elif problem == FluidProblem.BIFFURCATED_PIPE:
        return [("right", 0.125 * ly, 0.25 * ly), ("right", 0.875 * ly, 1.0 * ly)]
    elif problem == FluidProblem.DOUBLE_PIPE:
        return [("right", ly / 6.0, 2.0 * ly / 6.0), ("right", 4.0 * ly / 6.0, 5.0 * ly / 6.0)]
    raise ValueError(f"Unsupported problem: {problem}")


# =============================================================================
# 2. EXACT Q1 BILINEAR ELEMENT MATRICES (2x2 GAUSS QUADRATURE)
# =============================================================================

def _q1_thermal_element_matrices(dx: float, dy: float) -> Dict[str, np.ndarray]:
    """Compute exact 4x4 Q1 element matrices for nodes [bl, br, tr, tl]."""
    gp = np.array([-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)], dtype=np.float64)
    xi_n = np.array([-1.0, 1.0, 1.0, -1.0], dtype=np.float64)
    eta_n = np.array([-1.0, -1.0, 1.0, 1.0], dtype=np.float64)
    detJ = 0.25 * dx * dy

    M = np.zeros((4, 4), dtype=np.float64)
    K_diff = np.zeros((4, 4), dtype=np.float64)
    Cx = np.zeros((4, 4), dtype=np.float64)
    Cy = np.zeros((4, 4), dtype=np.float64)
    Gxx = np.zeros((4, 4), dtype=np.float64)
    Gxy = np.zeros((4, 4), dtype=np.float64)
    Gyy = np.zeros((4, 4), dtype=np.float64)
    f_vec = np.zeros(4, dtype=np.float64)

    for xi in gp:
        for eta in gp:
            N = 0.25 * (1.0 + xi_n * xi) * (1.0 + eta_n * eta)
            dNx = (0.5 / dx) * xi_n * (1.0 + eta_n * eta)
            dNy = (0.5 / dy) * (1.0 + xi_n * xi) * eta_n
            M += np.outer(N, N) * detJ
            K_diff += (np.outer(dNx, dNx) + np.outer(dNy, dNy)) * detJ
            Cx += np.outer(N, dNx) * detJ
            Cy += np.outer(N, dNy) * detJ
            Gxx += np.outer(dNx, dNx) * detJ
            Gxy += np.outer(dNx, dNy) * detJ
            Gyy += np.outer(dNy, dNy) * detJ
            f_vec += N * detJ

    return {
        "M": M,
        "K_diff": K_diff,
        "Cx": Cx,
        "Cy": Cy,
        "Gxx": Gxx,
        "Gxy": Gxy,
        "Gyx": Gxy.T.copy(),
        "Gyy": Gyy,
        "f_vec": f_vec,
    }


# =============================================================================
# 3. FULL-SCALE EXPLICIT MICRO-RESOLVED 2.5D CONJUGATE HEAT TRANSFER SOLVER
# =============================================================================

def solve_explicit_2p5d_cht(
    problem: FluidProblem,
    shape_params_6: np.ndarray,
    theta: np.ndarray,
    macro_nelx: int,
    macro_nely: int,
    sub_res: int,
    lx: float,
    ly: float,
    thermal: ThermalParams,
    heat_flux_profile: str = "uniform",
    char_vel: float = 1.0,
    zeta_solid: float = 1e7,
    solid_vf_per_elem: Optional[np.ndarray] = None,
    min_vf_threshold: float = 0.0,
    exist_mask: Optional[np.ndarray] = None,
    p_norm_q: float = 8.0,
) -> Dict:
    """First-principles full-scale explicit Stokes + 2-layer Conjugate Heat Transfer (CHT).

    Resolves every reconstructed super-shape solid fin pixel-by-pixel on a fine
    (macro_nelx * sub_res) x (macro_nely * sub_res) mesh.
      - Momentum: exact stabilized Q1-Q1 Stokes-Brinkman (with full J_pump = J_visc + J_brink + J_stab)
      - Energy (2-layer coupled Q1-ADR/SUPG, solved via MKL PARDISO mtype=11):
          Baseplate: -K_b lap(T_s) + g_z(x) * (T_s - T_c) = q''(x)
          Channel:   H * phi_f * rho_cp * (u . grad T_c) - div(H * k(x) grad T_c)
                     + g_z(x) * (T_c - T_s) = 0,  T_c = 0 on inlet
        with k(x) = phi_f * k_f + phi_s * k_s and g_z(x) = phi_f * h_base + phi_s * (2*k_s/H).
    ZERO empirical fin-Nusselt closures are used in this explicit solver!
    """
    t0 = time.time()
    nx = macro_nelx * sub_res
    ny = macro_nely * sub_res
    nel = nx * ny
    dx = lx / nx
    dy = ly / ny
    h_e = float(np.sqrt(dx * dy))

    # 1. Rasterize super-shapes onto global (ny, nx) binary fluid mask (1=fluid, 0=solid)
    global_fluid = np.ones((ny, nx), dtype=np.uint8)
    if shape_params_6 is not None and len(shape_params_6) > 0:
        mstr = ss.SuperShapes.from_6params(shape_params_6)
        polys, _ = ss.super_shape_to_shapely_polygon(
            mstr, shape_rotation_rad=theta, prune_out_intersecting_shapes=False
        )
        cell_imgs = ss.project_shapely_polygons_to_density(polys, sub_res, sub_res, flip_inside_out=True)
        for elx in range(macro_nelx):
            for ely in range(macro_nely):
                el = ely + elx * macro_nely
                if exist_mask is not None and exist_mask[el] < 0.5:
                    continue
                if solid_vf_per_elem is not None and solid_vf_per_elem[el] < min_vf_threshold:
                    continue
                global_fluid[
                    ely * sub_res : (ely + 1) * sub_res,
                    elx * sub_res : (elx + 1) * sub_res,
                ] = cell_imgs[el].T

    # 2. Exact explicit Q1-Q1 Stokes-Brinkman solve
    ke, ke_brink, be, pe, _ = _element_mat_vec(dx / 2.0, dy / 2.0, 90.0)
    nn = (nx + 1) * (ny + 1)
    nodenrs = np.arange(nn, dtype=np.int64).reshape((ny + 1, nx + 1), order="F")
    n_bl = nodenrs[:-1, :-1].reshape(-1, order="F")
    n_br = nodenrs[:-1, 1:].reshape(-1, order="F")
    n_tr = nodenrs[1:, 1:].reshape(-1, order="F")
    n_tl = nodenrs[1:, :-1].reshape(-1, order="F")
    edof_n = np.column_stack([n_bl, n_br, n_tr, n_tl])

    edof_v = np.column_stack([
        2 * n_bl, 2 * n_bl + 1,
        2 * n_br, 2 * n_br + 1,
        2 * n_tr, 2 * n_tr + 1,
        2 * n_tl, 2 * n_tl + 1,
    ])
    edof_p = 2 * nn + edof_n
    ndof_fl = 3 * nn

    fluid_flat = global_fluid.reshape(-1, order="F").astype(np.float64)
    solid_flat = 1.0 - fluid_flat
    zeta = np.where(fluid_flat < 0.5, zeta_solid, 0.0)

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
    rows_fl = np.concatenate([iK[mask_K], iB, iP[mask_P]])
    cols_fl = np.concatenate([jK[mask_K], jB, jP[mask_P]])
    vals_fl = np.concatenate([valK[mask_K], valB, valP[mask_P]])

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
    bnd = np.where(left | right | bottom | top)[0]

    fixture = 1e15
    fixed_dofs = np.concatenate([2 * bnd, 2 * bnd + 1, np.array([ndof_fl - 1], dtype=np.int64)])
    rhs_fl = np.zeros(ndof_fl, dtype=np.float64)

    if problem == FluidProblem.BENT_PIPE:
        m1 = np.where(left & (y_flat >= 0.8 * ly - tol) & (y_flat <= 1.0 * ly + tol))[0]
        m2 = np.where(left & (y_flat >= 0.0 - tol) & (y_flat <= 0.2 * ly + tol))[0]
        rhs_fl[2 * m1] = fixture * _y_parabolic(0.8 * ly, 1.0 * ly, char_vel)(y_flat[m1])
        rhs_fl[2 * m2] = fixture * _y_parabolic(0.0, 0.2 * ly, -char_vel)(y_flat[m2])
    elif problem == FluidProblem.DIFFUSER:
        m_in = np.where(left & (y_flat >= -tol) & (y_flat <= ly + tol))[0]
        m_out = np.where(right & (y_flat >= ly / 3.0 - tol) & (y_flat <= 2.0 * ly / 3.0 + tol))[0]
        rhs_fl[2 * m_in] = fixture * _y_parabolic(0.0, ly, char_vel)(y_flat[m_in])
        rhs_fl[2 * m_out] = fixture * _y_parabolic(ly / 3.0, 2.0 * ly / 3.0, 3.0 * char_vel)(y_flat[m_out])
    elif problem == FluidProblem.BIFFURCATED_PIPE:
        m_in = np.where(left & (y_flat >= 0.25 * ly - tol) & (y_flat <= 0.75 * ly + tol))[0]
        m_out1 = np.where(right & (y_flat >= 0.125 * ly - tol) & (y_flat <= 0.25 * ly + tol))[0]
        m_out2 = np.where(right & (y_flat >= 0.875 * ly - tol) & (y_flat <= 1.0 * ly + tol))[0]
        rhs_fl[2 * m_in] = fixture * _y_parabolic(0.25 * ly, 0.75 * ly, char_vel)(y_flat[m_in])
        rhs_fl[2 * m_out1] = fixture * _y_parabolic(0.125 * ly, 0.25 * ly, 1.0 * char_vel)(y_flat[m_out1])
        rhs_fl[2 * m_out2] = fixture * _y_parabolic(0.875 * ly, 1.0 * ly, 3.0 * char_vel)(y_flat[m_out2])
    elif problem == FluidProblem.DOUBLE_PIPE:
        m_in1 = np.where(left & (y_flat >= ly / 6.0 - tol) & (y_flat <= 2.0 * ly / 6.0 + tol))[0]
        m_in2 = np.where(left & (y_flat >= 4.0 * ly / 6.0 - tol) & (y_flat <= 5.0 * ly / 6.0 + tol))[0]
        m_out1 = np.where(right & (y_flat >= ly / 6.0 - tol) & (y_flat <= 2.0 * ly / 6.0 + tol))[0]
        m_out2 = np.where(right & (y_flat >= 4.0 * ly / 6.0 - tol) & (y_flat <= 5.0 * ly / 6.0 + tol))[0]
        rhs_fl[2 * m_in1] = fixture * _y_parabolic(ly / 6.0, 2.0 * ly / 6.0, char_vel)(y_flat[m_in1])
        rhs_fl[2 * m_in2] = fixture * _y_parabolic(4.0 * ly / 6.0, 5.0 * ly / 6.0, char_vel)(y_flat[m_in2])
        rhs_fl[2 * m_out1] = fixture * _y_parabolic(ly / 6.0, 2.0 * ly / 6.0, char_vel)(y_flat[m_out1])
        rhs_fl[2 * m_out2] = fixture * _y_parabolic(4.0 * ly / 6.0, 5.0 * ly / 6.0, char_vel)(y_flat[m_out2])
    else:
        raise ValueError(f"Unsupported problem: {problem}")

    rows_fl = np.concatenate([rows_fl, fixed_dofs])
    cols_fl = np.concatenate([cols_fl, fixed_dofs])
    vals_fl = np.concatenate([vals_fl, np.full(len(fixed_dofs), fixture, dtype=np.float64)])

    A_fl = sp.coo_matrix((vals_fl, (rows_fl, cols_fl)), shape=(ndof_fl, ndof_fl)).tocsr()
    fl_solver = PyPardisoSolver(mtype=-2)
    sol_fl = fl_solver.solve(A_fl, rhs_fl)
    fl_solver.free_memory(everything=True)
    del A_fl

    u_flat = sol_fl[0 : 2 * nn : 2]
    v_flat = sol_fl[1 : 2 * nn : 2]
    p_raw = sol_fl[2 * nn : 3 * nn]

    u_grid = u_flat.reshape((ny + 1, nx + 1), order="F")
    v_grid = v_flat.reshape((ny + 1, nx + 1), order="F")
    p_grid = (-p_raw).reshape((ny + 1, nx + 1), order="F")
    p_grid = p_grid - np.mean(p_grid)
    umag = np.sqrt(u_grid**2 + v_grid**2)

    u_el = sol_fl[edof_v]
    p_el = sol_fl[edof_p]
    e_visc = 0.5 * np.einsum("ei,ij,ej->e", u_el, ke, u_el)
    e_brink = 0.5 * zeta * np.einsum("ei,ij,ej->e", u_el, ke_brink, u_el)
    e_stab = 0.5 * np.einsum("ei,ij,ej->e", p_el, pe, p_el)
    J_vb = float(np.sum(e_visc + e_brink))
    J_stab = float(np.sum(e_stab))
    J_pump = J_vb + J_stab
    t_fl = time.time() - t0

    # 3. Exact Explicit 2-Layer Conjugate Heat Transfer (CHT) Solve on the same (nx, ny) mesh!
    t1 = time.time()
    em = _q1_thermal_element_matrices(dx, dy)
    M4 = em["M"].ravel()
    Kd4 = em["K_diff"].ravel()
    Cx4 = em["Cx"].ravel()
    Cy4 = em["Cy"].ravel()
    CxT4 = em["Cx"].T.ravel()
    CyT4 = em["Cy"].T.ravel()
    Gxx4 = em["Gxx"].ravel()
    Gxy_sym4 = (em["Gxy"] + em["Gyx"]).ravel()
    Gyy4 = em["Gyy"].ravel()

    # Element-centroid velocity & physical material masks
    xc_e = 0.25 * np.sum(x_flat[edof_n], axis=1)
    yc_e = 0.25 * np.sum(y_flat[edof_n], axis=1)
    q_elem = eval_heat_flux(xc_e, yc_e, lx, ly, profile=heat_flux_profile)

    u_e = 0.25 * np.sum(u_flat[edof_n], axis=1) * fluid_flat
    v_e = 0.25 * np.sum(v_flat[edof_n], axis=1) * fluid_flat
    U_e = np.sqrt(u_e * u_e + v_e * v_e + 1e-20)

    k_e = fluid_flat * thermal.k_f + solid_flat * thermal.k_s
    gz_e = fluid_flat * thermal.h_base + solid_flat * thermal.g_fin_z
    H_rcp = thermal.H * thermal.rho_cp

    # Codina/Shakib ADR-SUPG tau_e (active ONLY in fluid elements; 0 inside solid fins!)
    alpha_e = k_e / thermal.rho_cp
    tau_e = fluid_flat / np.sqrt(
        (2.0 * U_e / h_e) ** 2
        + (12.0 * alpha_e / (h_e * h_e)) ** 2
        + (gz_e / H_rcp) ** 2
        + 1e-30
    )

    # Assemble 4 blocks of (2*nn x 2*nn) sparse thermal matrix
    p4, q4 = np.meshgrid(np.arange(4), np.arange(4), indexing="ij")
    i4 = edof_n[:, p4.ravel()].ravel()
    j4 = edof_n[:, q4.ravel()].ravel()

    val_ss = (thermal.K_b * Kd4[None, :] + gz_e[:, None] * M4[None, :]).ravel()
    val_sf = (-gz_e[:, None] * M4[None, :]).ravel()

    supg_react = (gz_e * tau_e)[:, None] * (u_e[:, None] * CxT4[None, :] + v_e[:, None] * CyT4[None, :])
    val_fs = (-gz_e[:, None] * M4[None, :] - supg_react).ravel()

    adv_gal = H_rcp * (u_e[:, None] * Cx4[None, :] + v_e[:, None] * Cy4[None, :])
    adv_supg = (H_rcp * tau_e)[:, None] * (
        (u_e * u_e)[:, None] * Gxx4[None, :]
        + (u_e * v_e)[:, None] * Gxy_sym4[None, :]
        + (v_e * v_e)[:, None] * Gyy4[None, :]
    )
    val_ff = (
        (thermal.H * k_e)[:, None] * Kd4[None, :]
        + adv_gal
        + gz_e[:, None] * M4[None, :]
        + adv_supg
        + supg_react
    ).ravel()

    rows_th = np.concatenate([i4, i4, i4 + nn, i4 + nn])
    cols_th = np.concatenate([j4, j4 + nn, j4, j4 + nn])
    vals_th = np.concatenate([val_ss, val_sf, val_fs, val_ff])

    # Apply exact inlet Dirichlet BC T_c = 0 via exact row replacement
    inlet_nodes = np.where(get_inlet_mask_xy(x_flat, y_flat, lx, ly, problem, tol=1e-8))[0]
    inlet_dofs = nn + inlet_nodes
    is_inlet_row = np.zeros(2 * nn, dtype=bool)
    is_inlet_row[inlet_dofs] = True
    keep = ~is_inlet_row[rows_th]

    rows_th = np.concatenate([rows_th[keep], inlet_dofs])
    cols_th = np.concatenate([cols_th[keep], inlet_dofs])
    vals_th = np.concatenate([vals_th[keep], np.ones(len(inlet_dofs), dtype=np.float64)])

    A_th = sp.coo_matrix((vals_th, (rows_th, cols_th)), shape=(2 * nn, 2 * nn)).tocsr()

    rhs_th = np.zeros(2 * nn, dtype=np.float64)
    np.add.at(rhs_th, edof_n.ravel(), (q_elem[:, None] * em["f_vec"][None, :]).ravel())
    rhs_th[inlet_dofs] = 0.0

    th_solver = PyPardisoSolver(mtype=11)
    sol_th = th_solver.solve(A_th, rhs_th)
    th_solver.free_memory(everything=True)
    del A_th

    Ts_flat = sol_th[:nn]
    Tc_flat = sol_th[nn:]
    Ts_grid = Ts_flat.reshape((ny + 1, nx + 1), order="F")
    Tc_grid = Tc_flat.reshape((ny + 1, nx + 1), order="F")

    # Element-averaged thermal metrics (exact area-weighted integrals!)
    Ts_elem = 0.25 * np.sum(Ts_flat[edof_n], axis=1)
    Tc_elem = 0.25 * np.sum(Tc_flat[edof_n], axis=1)
    area_tot = lx * ly
    elem_area = dx * dy

    Q_in = float(np.sum(q_elem) * elem_area)
    Ts_mean = float(np.sum(Ts_elem) * elem_area / area_tot)
    Ts_weighted = float(np.sum(q_elem * Ts_elem) * elem_area / max(Q_in, 1e-12))
    Ts_max = float(np.max(Ts_flat))
    Ts_pnorm = float((np.mean(np.maximum(Ts_elem, 0.0) ** p_norm_q)) ** (1.0 / p_norm_q))

    # Fluid-only mean temperature
    f_sum = float(np.sum(fluid_flat))
    Tf_mean = float(np.sum(Tc_elem * fluid_flat) / max(f_sum, 1.0))

    # Exact energy conservation check: advective heat out of outlet(s) + inlet conductive flux vs Q_in
    Q_out_adv = 0.0
    for side, y0, y1 in get_outlet_edges_info(xs, ys, lx, ly, problem):
        mask_y = (ys >= y0 - 1e-9) & (ys <= y1 + 1e-9)
        if side == "right":
            u_b = u_grid[mask_y, -1]
            T_b = Tc_grid[mask_y, -1]
            Q_out_adv += float(H_rcp * np.trapz(u_b * T_b, ys[mask_y]))
        elif side == "left":
            # Outward normal on left wall is -x, so u . n = -u
            u_b = -u_grid[mask_y, 0]
            T_b = Tc_grid[mask_y, 0]
            Q_out_adv += float(H_rcp * np.trapz(u_b * T_b, ys[mask_y]))
    # Inlet conductive back-flux (approximate 1st-order derivative on fine grid, exact O(dx))
    in_y_mask = get_inlet_mask_xy(np.zeros_like(ys), ys, lx, ly, problem, tol=1e-8)
    dTdx_in = (Tc_grid[in_y_mask, 1] - Tc_grid[in_y_mask, 0]) / dx
    k_in = np.where(global_fluid[np.minimum(np.where(in_y_mask)[0], ny - 1), 0] > 0, thermal.k_f, thermal.k_s)
    Q_in_diff = float(thermal.H * np.trapz(k_in * dTdx_in, ys[in_y_mask]))
    Q_out_total = Q_out_adv + Q_in_diff
    energy_err_pct = 100.0 * abs(Q_out_total - Q_in) / max(abs(Q_in), 1e-12)
    t_th = time.time() - t1

    return {
        "X": X_node,
        "Y": Y_node,
        "u": u_grid,
        "v": v_grid,
        "U_mag": umag,
        "P": p_grid,
        "T_s": Ts_grid,
        "T_c": Tc_grid,
        "fluid_mask": global_fluid,
        "q_flux_grid": eval_heat_flux(X_node, Y_node, lx, ly, profile=heat_flux_profile),
        "J_pump": J_pump,
        "J_vb": J_vb,
        "J_stab": J_stab,
        "T_s_mean": Ts_mean,
        "T_s_weighted": Ts_weighted,
        "T_s_max": Ts_max,
        "T_s_pnorm": Ts_pnorm,
        "T_f_mean": Tf_mean,
        "Q_in": Q_in,
        "Q_out_adv": Q_out_adv,
        "Q_out_total": Q_out_total,
        "energy_err_pct": energy_err_pct,
        "fluid_vf_raster": float(np.mean(global_fluid)),
        "nx": nx,
        "ny": ny,
        "fluid_sec": float(t_fl),
        "thermal_sec": float(t_th),
        "elapsed_sec": float(time.time() - t0),
    }


# =============================================================================
# 4. DIFFERENTIABLE MACRO 2-LAYER THERMO-FLUID SOLVER + EXACT COUPLED ADJOINT
# =============================================================================

class _MacroThermal2LayerSolveFn(torch.autograd.Function):
    """Exact differentiable 2-layer Q1-ADR/SUPG thermal solver via MKL PARDISO mtype=11.

    Forward: solves K_th(u, v, h_eff, k_f_eff) * T = rhs_th
    Backward: solves exact transpose adjoint K_th^T * lam = grad_T, then computes exact
              partial derivatives wrt (u_nodes, v_nodes, h_eff_elem, k_f_eff_elem) via
              vectorized local bilinear contraction + PyTorch autograd (exact to ~1e-12!).
    """

    @staticmethod
    def forward(ctx, u_nodes, v_nodes, h_eff_elem, k_f_eff_elem, solver_obj):
        u_np = u_nodes.detach().cpu().numpy().astype(np.float64)
        v_np = v_nodes.detach().cpu().numpy().astype(np.float64)
        h_np = h_eff_elem.detach().cpu().numpy().astype(np.float64)
        k_np = k_f_eff_elem.detach().cpu().numpy().astype(np.float64)

        T_np = solver_obj._solve_forward_np(u_np, v_np, h_np, k_np)
        T = torch.from_numpy(T_np).to(dtype=u_nodes.dtype, device=u_nodes.device)
        ctx.solver_obj = solver_obj
        ctx.save_for_backward(u_nodes, v_nodes, h_eff_elem, k_f_eff_elem, T)
        return T

    @staticmethod
    def backward(ctx, grad_T):
        u_nodes, v_nodes, h_eff_elem, k_f_eff_elem, T = ctx.saved_tensors
        solver_obj = ctx.solver_obj

        gT_np = grad_T.detach().cpu().numpy().astype(np.float64)
        lam_np = solver_obj._solve_adjoint_np(gT_np)
        # Rows corresponding to inlet Dirichlet BCs are constant (e_r^T), so dK/dtheta = 0 there!
        lam_np[solver_obj.inlet_dofs] = 0.0

        lam_t = torch.from_numpy(lam_np).to(dtype=u_nodes.dtype, device=u_nodes.device)
        T_det = T.detach()

        with torch.enable_grad():
            u_req = u_nodes.detach().requires_grad_(True)
            v_req = v_nodes.detach().requires_grad_(True)
            h_req = h_eff_elem.detach().requires_grad_(True)
            k_req = k_f_eff_elem.detach().requires_grad_(True)

            phi = solver_obj._local_adjoint_contraction_torch(
                u_req, v_req, h_req, k_req, T_det, lam_t
            )
            g_u, g_v, g_h, g_k = torch.autograd.grad(
                phi, (u_req, v_req, h_req, k_req), allow_unused=False
            )

        return g_u, g_v, g_h, g_k, None


class MacroThermoFluid2LayerSolver:
    """Fast, exact, differentiable macro 2-layer thermo-fluid solver on FastFluidSolver's Q2 nodes.

    Uses Q1-ADR/SUPG on the (2*nelx x 2*nely) subgrid whose nodes are 1-to-1 identical to
    `FastFluidSolver`'s Q2 velocity nodes, so velocity -> thermal coupling and coupled adjoint
    backpropagation into Stokes-Brinkman are exact and zero-interpolation.
    """

    def __init__(
        self,
        fluid_solver: FastFluidSolver,
        thermal: ThermalParams,
        heat_flux_profile: str = "uniform",
    ):
        self.fluid_solver = fluid_solver
        self.mesh = fluid_solver.mesh
        self.thermal = thermal
        self.heat_flux_profile = heat_flux_profile

        self.nx = 2 * self.mesh.nelx
        self.ny = 2 * self.mesh.nely
        self.n_sub = self.nx * self.ny
        self.nn = (self.nx + 1) * (self.ny + 1)
        self.ndof = 2 * self.nn
        assert self.nn == self.mesh.num_velocity_nodes

        self.dx = self.mesh.length_x / self.nx
        self.dy = self.mesh.length_y / self.ny
        self.h_e = float(np.sqrt(self.dx * self.dy))
        self.elem_area = self.dx * self.dy
        self.total_area = self.mesh.length_x * self.mesh.length_y

        # Node indexing matches Q2Q1Mesh.node_xy exactly: n = ix * (ny + 1) + iy
        nodenrs = np.arange(self.nn, dtype=np.int64).reshape((self.ny + 1, self.nx + 1), order="F")
        n_bl = nodenrs[:-1, :-1].reshape(-1, order="F")
        n_br = nodenrs[:-1, 1:].reshape(-1, order="F")
        n_tr = nodenrs[1:, 1:].reshape(-1, order="F")
        n_tl = nodenrs[1:, :-1].reshape(-1, order="F")
        self.edof_n = np.column_stack([n_bl, n_br, n_tr, n_tl])
        self.edof_n_t = torch.tensor(self.edof_n, dtype=torch.long)

        # Parent macro element index for each sub-element (el = ely + elx * nely)
        sx_grid, sy_grid = np.meshgrid(np.arange(self.nx), np.arange(self.ny))
        sx_flat = sx_grid.reshape(-1, order="F")
        sy_flat = sy_grid.reshape(-1, order="F")
        self.parent_elem = (sy_flat // 2) + (sx_flat // 2) * self.mesh.nely
        self.parent_elem_t = torch.tensor(self.parent_elem, dtype=torch.long)

        # Precompute exact 4x4 Q1 element matrices
        em = _q1_thermal_element_matrices(self.dx, self.dy)
        self.M4 = em["M"]
        self.Kd4 = em["K_diff"]
        self.Cx4 = em["Cx"]
        self.Cy4 = em["Cy"]
        self.CxT4 = em["Cx"].T.copy()
        self.CyT4 = em["Cy"].T.copy()
        self.Gxx4 = em["Gxx"]
        self.Gxy_sym4 = em["Gxy"] + em["Gyx"]
        self.Gyy4 = em["Gyy"]
        self.f_vec4 = em["f_vec"]

        self.M4_t = torch.tensor(self.M4, dtype=torch.float64)
        self.Kd4_t = torch.tensor(self.Kd4, dtype=torch.float64)
        self.Cx4_t = torch.tensor(self.Cx4, dtype=torch.float64)
        self.Cy4_t = torch.tensor(self.Cy4, dtype=torch.float64)
        self.CxT4_t = torch.tensor(self.CxT4, dtype=torch.float64)
        self.CyT4_t = torch.tensor(self.CyT4, dtype=torch.float64)
        self.Gxx4_t = torch.tensor(self.Gxx4, dtype=torch.float64)
        self.Gxy_sym4_t = torch.tensor(self.Gxy_sym4, dtype=torch.float64)
        self.Gyy4_t = torch.tensor(self.Gyy4, dtype=torch.float64)

        # Heat flux q'' at sub-element centroids & fixed RHS vector
        x_node = self.mesh.node_xy[:, 0]
        y_node = self.mesh.node_xy[:, 1]
        xc_e = 0.25 * np.sum(x_node[self.edof_n], axis=1)
        yc_e = 0.25 * np.sum(y_node[self.edof_n], axis=1)
        self.q_sub = eval_heat_flux(
            xc_e, yc_e, self.mesh.length_x, self.mesh.length_y, profile=heat_flux_profile
        )
        self.q_sub_t = torch.tensor(self.q_sub, dtype=torch.float64)
        self.Q_in = float(np.sum(self.q_sub) * self.elem_area)

        # Inlet Dirichlet nodes (T_f = 0)
        inlet_mask = get_inlet_mask_xy(
            x_node, y_node, self.mesh.length_x, self.mesh.length_y, fluid_solver.problem, tol=1e-8
        )
        self.inlet_nodes = np.where(inlet_mask)[0]
        self.inlet_dofs = self.nn + self.inlet_nodes
        self.is_inlet_row = np.zeros(self.ndof, dtype=bool)
        self.is_inlet_row[self.inlet_dofs] = True

        self.rhs = np.zeros(self.ndof, dtype=np.float64)
        np.add.at(self.rhs, self.edof_n.ravel(), (self.q_sub[:, None] * self.f_vec4[None, :]).ravel())
        self.rhs[self.inlet_dofs] = 0.0

        # Precompute fixed sparsity indices for ultra-fast assembly
        p4, q4 = np.meshgrid(np.arange(4), np.arange(4), indexing="ij")
        i4 = self.edof_n[:, p4.ravel()].ravel()
        j4 = self.edof_n[:, q4.ravel()].ravel()
        rows_all = np.concatenate([i4, i4, i4 + self.nn, i4 + self.nn])
        cols_all = np.concatenate([j4, j4 + self.nn, j4, j4 + self.nn])
        self._keep_mask = ~self.is_inlet_row[rows_all]
        self._rows_k = np.concatenate([rows_all[self._keep_mask], self.inlet_dofs])
        self._cols_k = np.concatenate([cols_all[self._keep_mask], self.inlet_dofs])
        self._ones_inlet = np.ones(len(self.inlet_dofs), dtype=np.float64)

        # Precompute macro-cell velocity averaging indices (9 Q2 nodes per macro cell -> 4 sub-elem centroids)
        # Element-level speed comes smoothly from the 4 sub-elements belonging to each macro cell
        self.u_dofs_t = torch.tensor(self.mesh.u_velocity_dofs, dtype=torch.long)
        self.v_dofs_t = torch.tensor(self.mesh.v_velocity_dofs, dtype=torch.long)
        # Map each macro element to its 4 sub-element indices
        sub_per_macro = np.zeros((self.mesh.num_elems, 4), dtype=np.int64)
        counts = np.zeros(self.mesh.num_elems, dtype=np.int64)
        for se, pe in enumerate(self.parent_elem):
            sub_per_macro[pe, counts[pe]] = se
            counts[pe] += 1
        self.sub_per_macro_t = torch.tensor(sub_per_macro, dtype=torch.long)

        # Persistent PARDISO non-symmetric solvers (forward & transpose)
        self.pardiso_fwd = PyPardisoSolver(mtype=11)
        self.pardiso_adj = PyPardisoSolver(mtype=11)
        self._analyzed_fwd = False
        self._analyzed_adj = False
        self._last_A: Optional[sp.csr_matrix] = None

    def _assemble_np(
        self, u_nodes: np.ndarray, v_nodes: np.ndarray, h_eff_elem: np.ndarray, k_f_eff_elem: np.ndarray
    ) -> sp.csr_matrix:
        th = self.thermal
        H_rcp = th.H * th.rho_cp

        h_sub = h_eff_elem[self.parent_elem]
        k_sub = k_f_eff_elem[self.parent_elem]
        u_e = 0.25 * np.sum(u_nodes[self.edof_n], axis=1)
        v_e = 0.25 * np.sum(v_nodes[self.edof_n], axis=1)
        U_e = np.sqrt(u_e * u_e + v_e * v_e + 1e-18)

        alpha_e = k_sub / th.rho_cp
        tau_e = 1.0 / np.sqrt(
            (2.0 * U_e / self.h_e) ** 2
            + (12.0 * alpha_e / (self.h_e * self.h_e)) ** 2
            + (h_sub / H_rcp) ** 2
            + 1e-30
        )

        M_r = self.M4.ravel()
        Kd_r = self.Kd4.ravel()
        Cx_r = self.Cx4.ravel()
        Cy_r = self.Cy4.ravel()
        CxT_r = self.CxT4.ravel()
        CyT_r = self.CyT4.ravel()
        Gxx_r = self.Gxx4.ravel()
        Gxy_r = self.Gxy_sym4.ravel()
        Gyy_r = self.Gyy4.ravel()

        val_ss = (th.K_b * Kd_r[None, :] + h_sub[:, None] * M_r[None, :]).ravel()
        val_sf = (-h_sub[:, None] * M_r[None, :]).ravel()

        supg_react = (h_sub * tau_e)[:, None] * (u_e[:, None] * CxT_r[None, :] + v_e[:, None] * CyT_r[None, :])
        val_fs = (-h_sub[:, None] * M_r[None, :] - supg_react).ravel()

        adv_gal = H_rcp * (u_e[:, None] * Cx_r[None, :] + v_e[:, None] * Cy_r[None, :])
        adv_supg = (H_rcp * tau_e)[:, None] * (
            (u_e * u_e)[:, None] * Gxx_r[None, :]
            + (u_e * v_e)[:, None] * Gxy_r[None, :]
            + (v_e * v_e)[:, None] * Gyy_r[None, :]
        )
        val_ff = (
            (th.H * k_sub)[:, None] * Kd_r[None, :]
            + adv_gal
            + h_sub[:, None] * M_r[None, :]
            + adv_supg
            + supg_react
        ).ravel()

        vals_all = np.concatenate([val_ss, val_sf, val_fs, val_ff])
        vals = np.concatenate([vals_all[self._keep_mask], self._ones_inlet])
        return sp.coo_matrix((vals, (self._rows_k, self._cols_k)), shape=(self.ndof, self.ndof)).tocsr()

    def _solve_forward_np(
        self, u_nodes: np.ndarray, v_nodes: np.ndarray, h_eff_elem: np.ndarray, k_f_eff_elem: np.ndarray
    ) -> np.ndarray:
        A = self._assemble_np(u_nodes, v_nodes, h_eff_elem, k_f_eff_elem)
        self._last_A = A
        if not self._analyzed_fwd:
            self.pardiso_fwd.set_phase(11)
            self.pardiso_fwd._call_pardiso(A, self.rhs)
            self._analyzed_fwd = True
        self.pardiso_fwd.set_phase(23)
        return self.pardiso_fwd._call_pardiso(A, self.rhs)

    def _solve_adjoint_np(self, grad_T: np.ndarray) -> np.ndarray:
        AT = self._last_A.T.tocsr()
        if not self._analyzed_adj:
            self.pardiso_adj.set_phase(11)
            self.pardiso_adj._call_pardiso(AT, grad_T)
            self._analyzed_adj = True
        self.pardiso_adj.set_phase(23)
        return self.pardiso_adj._call_pardiso(AT, grad_T)

    def _local_adjoint_contraction_torch(
        self,
        u_nodes: torch.Tensor,
        v_nodes: torch.Tensor,
        h_eff_elem: torch.Tensor,
        k_f_eff_elem: torch.Tensor,
        T: torch.Tensor,
        lam: torch.Tensor,
    ) -> torch.Tensor:
        """Compute -lam^T * K_th(u, v, h, k) * T cleanly in vectorized PyTorch for exact adjoints."""
        th = self.thermal
        H_rcp = th.H * th.rho_cp

        h_sub = h_eff_elem[self.parent_elem_t]
        k_sub = k_f_eff_elem[self.parent_elem_t]
        u_e = 0.25 * torch.sum(u_nodes[self.edof_n_t], dim=1)
        v_e = 0.25 * torch.sum(v_nodes[self.edof_n_t], dim=1)
        U_e = torch.sqrt(u_e * u_e + v_e * v_e + 1e-18)

        alpha_e = k_sub / th.rho_cp
        tau_e = torch.rsqrt(
            (2.0 * U_e / self.h_e) ** 2
            + (12.0 * alpha_e / (self.h_e * self.h_e)) ** 2
            + (h_sub / H_rcp) ** 2
            + 1e-30
        )

        Ts_e = T[: self.nn][self.edof_n_t]      # (n_sub, 4)
        Tf_e = T[self.nn :][self.edof_n_t]
        ls_e = lam[: self.nn][self.edof_n_t]
        lf_e = lam[self.nn :][self.edof_n_t]

        # Pre-contract constant 4x4 matrices with (lam, T) -> (n_sub,) scalars!
        def bform(lvec, Mat, tvec):
            return torch.einsum("ei,ij,ej->e", lvec, Mat, tvec)

        ls_M_dT = bform(ls_e, self.M4_t, Ts_e - Tf_e)
        lf_M_dT = bform(lf_e, self.M4_t, Tf_e - Ts_e)
        lf_Kd_Tf = bform(lf_e, self.Kd4_t, Tf_e)
        lf_Cx_Tf = bform(lf_e, self.Cx4_t, Tf_e)
        lf_Cy_Tf = bform(lf_e, self.Cy4_t, Tf_e)
        lf_CxT_dT = bform(lf_e, self.CxT4_t, Tf_e - Ts_e)
        lf_CyT_dT = bform(lf_e, self.CyT4_t, Tf_e - Ts_e)
        lf_Gxx_Tf = bform(lf_e, self.Gxx4_t, Tf_e)
        lf_Gxy_Tf = bform(lf_e, self.Gxy_sym4_t, Tf_e)
        lf_Gyy_Tf = bform(lf_e, self.Gyy4_t, Tf_e)

        # Notice constant K_b * ls^T Kd Ts has zero gradient wrt (u, v, h, k) so omitted
        quad = (
            h_sub * (ls_M_dT + lf_M_dT)
            + (th.H * k_sub) * lf_Kd_Tf
            + H_rcp * (u_e * lf_Cx_Tf + v_e * lf_Cy_Tf)
            + (H_rcp * tau_e) * (u_e * u_e * lf_Gxx_Tf + u_e * v_e * lf_Gxy_Tf + v_e * v_e * lf_Gyy_Tf)
            + (h_sub * tau_e) * (u_e * lf_CxT_dT + v_e * lf_CyT_dT)
        )
        return -torch.sum(quad)

    def compute_cell_thermal_props(
        self,
        S: torch.Tensor,
        solid_vf_raw: torch.Tensor,
        norm_perim_raw: torch.Tensor,
        cell_scale_eps: float,
        perim_scale: float = 2.0,
        exist_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute physically coupled (h_eff_elem, k_f_eff_elem, cell_speed) per macro cell.

        Uses exact series fin-conduction + lateral convective resistance network:
            G_vert = chi * v_s * (2*k_s / H)
            G_lat  = (H * Gamma_eff / A_cell) * (k_f / eps) * Nu_lat(v_s, Pe_cell)
            h_eff  = (1 - chi * v_s) * h_base + (G_vert * G_lat) / (G_vert + G_lat)
        """
        th = self.thermal
        u_nodes = S[self.u_dofs_t]
        v_nodes = S[self.v_dofs_t]

        # Smooth sub-element centroid velocity averaged to macro cell
        u_sub = 0.25 * torch.sum(u_nodes[self.edof_n_t], dim=1)
        v_sub = 0.25 * torch.sum(v_nodes[self.edof_n_t], dim=1)
        u_cell = torch.mean(u_sub[self.sub_per_macro_t], dim=1)
        v_cell = torch.mean(v_sub[self.sub_per_macro_t], dim=1)
        speed_cell = torch.sqrt(u_cell * u_cell + v_cell * v_cell + 1e-8)

        chi = exist_mask if exist_mask is not None else torch.ones_like(solid_vf_raw)
        vs_eff = torch.clamp(chi * solid_vf_raw, 0.0, 0.95)
        per_eff = chi * norm_perim_raw
        gamma_eff = self.mesh.elem_dx * perim_scale * per_eff  # physical perimeter in cell

        eps_phys = float(cell_scale_eps)
        cell_area = float(self.mesh.elem_area)
        pe_cell = (th.rho_cp * eps_phys / th.k_f) * speed_cell

        # Local lateral Nusselt number: gap-enhanced conduction + laminar forced convection
        nu_lat = (
            th.nu_c0 * torch.pow(torch.clamp(1.0 - solid_vf_raw, min=0.12), -th.nu_gap_exp)
            + th.nu_c1 * torch.pow(pe_cell + 1e-4, th.nu_pe_exp)
        )
        h_lat = (th.k_f / eps_phys) * nu_lat
        G_lat = (th.H * gamma_eff / cell_area) * h_lat
        G_vert = vs_eff * th.g_fin_z

        # Series thermal resistance: naturally kills zero-volume thin spiders (G_vert -> 0)!
        h_fin = (G_vert * G_lat) / (G_vert + G_lat + 1e-12)
        h_eff = (1.0 - vs_eff) * th.h_base + h_fin

        # Maxwell-Garnett effective in-plane conductivity of fluid+isolated-fin channel layer
        k_mg = th.k_f * (1.0 + vs_eff) / torch.clamp(1.0 - vs_eff, min=0.25)
        k_f_eff = torch.clamp(k_mg, min=th.k_f, max=th.k_eff_max_mult * th.k_f)

        return h_eff, k_f_eff, speed_cell

    def solve_and_objectives(
        self,
        S: torch.Tensor,
        solid_vf_raw: torch.Tensor,
        norm_perim_raw: torch.Tensor,
        cell_scale_eps: float,
        perim_scale: float = 2.0,
        exist_mask: Optional[torch.Tensor] = None,
        p_norm_q: float = 8.0,
    ) -> Dict[str, torch.Tensor]:
        """Solve coupled 2-layer macro thermal PDE and return differentiable thermal objectives."""
        u_nodes = S[self.u_dofs_t]
        v_nodes = S[self.v_dofs_t]
        h_eff, k_f_eff, speed_cell = self.compute_cell_thermal_props(
            S, solid_vf_raw, norm_perim_raw, cell_scale_eps, perim_scale=perim_scale, exist_mask=exist_mask
        )
        T = _MacroThermal2LayerSolveFn.apply(u_nodes, v_nodes, h_eff, k_f_eff, self)

        Ts = T[: self.nn]
        Tf = T[self.nn :]
        Ts_sub = 0.25 * torch.sum(Ts[self.edof_n_t], dim=1)
        Tf_sub = 0.25 * torch.sum(Tf[self.edof_n_t], dim=1)

        T_s_mean = torch.mean(Ts_sub)
        # Heat-flux-weighted chip temperature (= thermal compliance / Q_in)
        T_s_weighted = torch.sum(self.q_sub_t * Ts_sub) * (self.elem_area / max(self.Q_in, 1e-12))
        T_s_pnorm = torch.pow(torch.mean(torch.pow(torch.clamp(Ts_sub, min=1e-12), p_norm_q)), 1.0 / p_norm_q)
        T_f_mean = torch.mean(Tf_sub)

        return {
            "T": T,
            "T_s": Ts,
            "T_f": Tf,
            "T_s_mean": T_s_mean,
            "T_s_weighted": T_s_weighted,
            "T_s_pnorm": T_s_pnorm,
            "T_f_mean": T_f_mean,
            "h_eff": h_eff,
            "k_f_eff": k_f_eff,
            "speed_cell": speed_cell,
        }

    def get_nodal_temperature_grids(self, T: np.ndarray) -> Dict[str, np.ndarray]:
        """Reshape macro T = [T_s, T_f] onto (2*nely+1, 2*nelx+1) spatial grids."""
        T_np = T.detach().cpu().numpy() if isinstance(T, torch.Tensor) else np.asarray(T, dtype=np.float64)
        nx_v = self.nx + 1
        ny_v = self.ny + 1
        X = self.mesh.node_xy[:, 0].reshape((nx_v, ny_v)).T
        Y = self.mesh.node_xy[:, 1].reshape((nx_v, ny_v)).T
        Ts = T_np[: self.nn].reshape((nx_v, ny_v)).T
        Tf = T_np[self.nn :].reshape((nx_v, ny_v)).T
        return {"X": X, "Y": Y, "T_s": Ts, "T_f": Tf}

    def close(self):
        self.pardiso_fwd.free_memory(everything=True)
        self.pardiso_adj.free_memory(everything=True)


# =============================================================================
# 5. DIRECT MULTISCALE THERMO-FLUID OPTIMIZER (GEN 5: THERMOFLUID-SPD)
# =============================================================================

@dataclass
class ThermoFluidOptConfig:
    mode: str = "smooth_low_m"         # Unrestricted smooth multi-lobe family (m_eff in {2,4,6})!
    num_epochs: int = 321
    lr: float = 4e-3
    grad_clip_norm: float = 0.5
    # Multi-objective Pareto weight: L = (1 - w_pump) * (J_th / J_th0) + w_pump * (J_pump / J_pump0)
    w_pump: float = 0.25
    # Thermal objective type: "weighted" (int q'' T_s / Q), "mean" (mean T_s), "hotspot" (0.5*weighted + 0.5*pnorm)
    thermal_obj: str = "weighted"
    p_norm_q: float = 8.0
    perim_scale: float = 2.0
    sym_x_axis: bool = True
    sym_y_axis: bool = False
    fourier_enabled: bool = True
    num_fourier_terms: int = 100
    max_radius: float = 750.0
    min_radius: float = 15.0
    num_layers: int = 2
    num_neurons: int = 32
    nn_seed: int = 2026
    snapshot_epochs: List[int] = field(default_factory=lambda: [0, 160, 320])
    re_init_ref_epochs: List[int] = field(default_factory=lambda: [20])
    print_every: int = 80
    # Physical two-scale permeability & manufacturable fin options
    cell_scale_eps: Optional[float] = None  # Defaults to mesh.elem_dx (exact physical eps^2!)
    min_ab: float = 0.10                    # Manufacturable solid fin thickness lower bound (>=2px at sub_res=20)
    use_existence_field: bool = False       # Optional binary chi_e in {0,1} (allows pure open channels!)
    exist_init_bias: float = 0.8            # Initial positive bias so all cells start active and only turn off if optimal
    exist_beta_start: float = 1.5
    exist_beta_end: float = 18.0
    exist_ste_frac: float = 0.75
    exist_ramp_q: float = 3.0
    lobe_tau_start: float = 1.2
    lr_min_ratio: float = 0.08              # Cosine LR annealing floor (eliminates post-STE oscillation!)
    # Fixed reference scales (optional: override auto J0/T0 for clean Pareto sweeps!)
    fixed_J_ref: Optional[float] = None
    fixed_T_ref: Optional[float] = None


def run_thermofluid_optimization(
    fluid_solver: FastFluidSolver,
    thermal_solver: MacroThermoFluid2LayerSolver,
    surrogate: SquareGlobalSPDEnsemble,
    cfg: ThermoFluidOptConfig,
) -> Dict:
    """Run fully coupled multiscale thermo-fluid optimization (Gen 5: ThermoFluid-SPD)."""
    t0 = time.time()
    mesh = fluid_solver.mesh
    eps_phys = float(mesh.elem_dx if cfg.cell_scale_eps is None else cfg.cell_scale_eps)

    for p in surrogate.parameters():
        p.requires_grad_(False)
    surrogate.eval()

    xy_raw = torch.tensor(mesh.elem_centers, dtype=torch.float64)
    xy_ref, theta_signs = apply_reflection(
        xy_raw,
        sym_x_axis=cfg.sym_x_axis,
        sym_y_axis=cfg.sym_y_axis,
        mid_x=0.5 * mesh.length_x,
        mid_y=0.5 * mesh.length_y,
    )
    fmap = FourierProjection(
        mesh,
        enabled=cfg.fourier_enabled,
        num_terms=cfg.num_fourier_terms,
        max_radius=cfg.max_radius,
        min_radius=cfg.min_radius,
    )
    xy_feat = fmap.apply(xy_ref).detach()

    net = DirectShapeNet(
        input_dim=xy_feat.shape[1],
        mode=cfg.mode,
        num_layers=cfg.num_layers,
        num_neurons=cfg.num_neurons,
        seed=cfg.nn_seed,
        use_existence_field=cfg.use_existence_field,
        min_ab=cfg.min_ab,
    )
    if cfg.use_existence_field and hasattr(net, "out_layer") and cfg.exist_init_bias != 0.0:
        with torch.no_grad():
            net.out_layer.bias[-1] = float(cfg.exist_init_bias)
    optimizer = optim.Adam(net.parameters(), amsgrad=True, lr=cfg.lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(cfg.num_epochs - 1, 1), eta_min=cfg.lr * cfg.lr_min_ratio
    )
    use_ste = cfg.mode not in ("smooth_m2", "ellipse", "fish_school")

    history = {
        "epoch": [],
        "J_pump": [],
        "J_th": [],
        "T_s_mean": [],
        "T_s_pnorm": [],
        "contact_area": [],
        "fluid_vol_frac": [],
        "loss": [],
    }
    snapshots = {}
    J_ref = float(cfg.fixed_J_ref) if cfg.fixed_J_ref is not None else 1.0
    T_ref = float(cfg.fixed_T_ref) if cfg.fixed_T_ref is not None else 1.0
    last_state = {}
    best_discrete_loss = float("inf")
    best_discrete_state = None
    best_discrete_sd = None

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(4)
    try:
        for epoch in range(cfg.num_epochs):
            optimizer.zero_grad()
            a, b, m, n1, n2, n3, theta_raw, aux = net(xy_feat)
            theta = theta_raw * theta_signs
            frac = epoch / max(cfg.num_epochs - 1, 1)

            if cfg.mode == "smooth_low_m":
                B = a.shape[0]
                tau_0 = cfg.lobe_tau_start
                tau = max(0.05, tau_0 * (0.05 / tau_0) ** min(frac / 0.70, 1.0))
                lobe_logits = aux["lobe_logits"]
                w_soft = torch.softmax(lobe_logits / tau, dim=1)
                if frac >= 0.70:
                    idx_hard = torch.argmax(lobe_logits, dim=1)
                    w_hard = torch.nn.functional.one_hot(idx_hard, num_classes=3).to(dtype=torch.float64)
                    w = (w_hard - w_soft).detach() + w_soft
                    row = torch.arange(B, device=a.device)
                    a = aux["a_k"][row, idx_hard]
                    b = aux["b_k"][row, idx_hard]
                    m = (idx_hard + 1).to(dtype=torch.float64)
                    n1 = aux["n1_k"][row, idx_hard]
                    n2 = aux["n2_k"][row, idx_hard]
                    n3 = aux["n3_k"][row, idx_hard]
                else:
                    w = w_soft

                a3 = aux["a_k"].T.reshape(-1)
                b3 = aux["b_k"].T.reshape(-1)
                m3 = torch.cat([
                    torch.ones(B, dtype=torch.float64),
                    2.0 * torch.ones(B, dtype=torch.float64),
                    3.0 * torch.ones(B, dtype=torch.float64),
                ], dim=0)
                n13 = aux["n1_k"].T.reshape(-1)
                n23 = aux["n2_k"].T.reshape(-1)
                n33 = aux["n3_k"].T.reshape(-1)
                th3 = theta.repeat(3)

                feats3, vf3, per3 = surrogate.geom(a3, b3, m3, n13, n23, n33, th3, use_ste_round_m=False)
                logC00_3, logC11_3, rho_3, unc_3 = surrogate.predict_params_from_feats(feats3)

                logC00 = torch.sum(w * logC00_3.view(3, B).T, dim=1)
                logC11 = torch.sum(w * logC11_3.view(3, B).T, dim=1)
                rho = torch.sum(w * rho_3.view(3, B).T, dim=1)
                C00 = torch.pow(10.0, logC00)
                C11 = torch.pow(10.0, logC11)
                C01 = rho * torch.sqrt(C00 * C11 + 1e-24)
                solid_vf = torch.sum(w * vf3.view(3, B).T, dim=1)
                norm_perim = torch.sum(w * per3.view(3, B).T, dim=1)
                unc = torch.sum(w * unc_3.view(3, B).T, dim=1)
            else:
                C00, C11, C01, solid_vf, norm_perim, unc = surrogate(
                    a, b, m, n1, n2, n3, theta, use_ste_round_m=use_ste
                )

            exist_mask_t = None
            if cfg.use_existence_field:
                rho_raw = torch.sigmoid(aux["exist_logit"])
                beta = cfg.exist_beta_start * (
                    cfg.exist_beta_end / max(cfg.exist_beta_start, 1e-6)
                ) ** min(frac / max(cfg.exist_ste_frac, 1e-6), 1.0)
                eta = 0.5
                t_eta = torch.tanh(torch.tensor(beta * eta, dtype=torch.float64))
                chi_soft = (t_eta + torch.tanh(beta * (rho_raw - eta))) / (2.0 * t_eta)
                if frac >= cfg.exist_ste_frac:
                    chi_hard = (rho_raw >= eta).to(dtype=torch.float64)
                    chi = (chi_hard - chi_soft).detach() + chi_soft
                else:
                    chi = chi_soft
                exist_mask_t = chi
                q_r = cfg.exist_ramp_q
                solid_gate = ((1.0 + q_r) * chi) / (1.0 + q_r * chi)
            else:
                solid_gate = None

            # Forward 1: Exact physical eps^2 full-tensor Stokes-Brinkman solve
            J_pump, S = fluid_solver.solve_and_objective_full_tensor(
                C00, C11, C01, cell_scale_eps=eps_phys, solid_gate=solid_gate
            )

            # Forward 2: Exact coupled 2-layer thermo-fluid solve (depends directly on S!)
            th_out = thermal_solver.solve_and_objectives(
                S, solid_vf, norm_perim,
                cell_scale_eps=eps_phys,
                perim_scale=cfg.perim_scale,
                exist_mask=exist_mask_t,
                p_norm_q=cfg.p_norm_q,
            )

            if cfg.thermal_obj == "weighted":
                J_th = th_out["T_s_weighted"]
            elif cfg.thermal_obj == "mean":
                J_th = th_out["T_s_mean"]
            elif cfg.thermal_obj == "hotspot":
                J_th = 0.50 * th_out["T_s_weighted"] + 0.50 * th_out["T_s_pnorm"]
            else:
                raise ValueError(f"Unknown thermal_obj: {cfg.thermal_obj}")

            if cfg.fixed_J_ref is None and (epoch == 0 or epoch in cfg.re_init_ref_epochs):
                J_ref = max(J_pump.item(), 1e-6)
            if cfg.fixed_T_ref is None and (epoch == 0 or epoch in cfg.re_init_ref_epochs):
                T_ref = max(J_th.item(), 1e-6)

            total_loss = (1.0 - cfg.w_pump) * (J_th / T_ref) + cfg.w_pump * (J_pump / J_ref)
            if cfg.use_existence_field and frac < cfg.exist_ste_frac:
                total_loss = total_loss + 1e-4 * torch.mean(aux["exist_logit"] ** 2)

            eff_vs = exist_mask_t * solid_vf if exist_mask_t is not None else solid_vf
            eff_per = exist_mask_t * norm_perim if exist_mask_t is not None else norm_perim
            elem_perim = mesh.elem_dx * cfg.perim_scale * eff_per

            sp6_np = torch.stack([a, b, m, n1, n2, n3], dim=1).detach().cpu().numpy()
            th_np = theta.detach().cpu().numpy()
            ex_np = exist_mask_t.detach().cpu().numpy().copy() if exist_mask_t is not None else None
            Jp_val = float(J_pump.item())
            Jt_val = float(J_th.item())
            Tm_val = float(th_out["T_s_mean"].item())
            Tp_val = float(th_out["T_s_pnorm"].item())
            G_val = float(torch.sum(elem_perim).item())
            vf_val = float(torch.mean(1.0 - eff_vs).item())
            loss_val = float(total_loss.item())

            history["epoch"].append(epoch)
            history["J_pump"].append(Jp_val)
            history["J_th"].append(Jt_val)
            history["T_s_mean"].append(Tm_val)
            history["T_s_pnorm"].append(Tp_val)
            history["contact_area"].append(G_val)
            history["fluid_vol_frac"].append(vf_val)
            history["loss"].append(loss_val)

            if epoch in cfg.snapshot_epochs:
                snap = {
                    "shape_params_6": sp6_np.copy(),
                    "theta": th_np.copy(),
                    "J_pump": Jp_val,
                    "J_th": Jt_val,
                    "T_s_mean": Tm_val,
                    "contact_area": G_val,
                    "fluid_vol_frac": vf_val,
                }
                if ex_np is not None:
                    snap["exist_mask"] = ex_np.copy()
                snapshots[epoch] = snap

            last_state = {
                "epoch": epoch,
                "shape_params_6": sp6_np.copy(),
                "theta": th_np.copy(),
                "C00": C00.detach().cpu().numpy().copy(),
                "C11": C11.detach().cpu().numpy().copy(),
                "C01": C01.detach().cpu().numpy().copy(),
                "S": S.detach().cpu().numpy().copy(),
                "T": th_out["T"].detach().cpu().numpy().copy(),
                "h_eff": th_out["h_eff"].detach().cpu().numpy().copy(),
                "J_pump": Jp_val,
                "J_th": Jt_val,
                "T_s_mean": Tm_val,
                "T_s_weighted": float(th_out["T_s_weighted"].item()),
                "T_s_pnorm": Tp_val,
                "T_f_mean": float(th_out["T_f_mean"].item()),
                "contact_area": G_val,
                "fluid_vol_frac": vf_val,
                "solid_vf_per_elem": eff_vs.detach().cpu().numpy().copy(),
                "raw_solid_vf_per_elem": solid_vf.detach().cpu().numpy().copy(),
                "perim_per_elem": elem_perim.detach().cpu().numpy().copy(),
                "unc_mean": float(unc.mean().item()),
                "J_ref": J_ref,
                "T_ref": T_ref,
            }
            if ex_np is not None:
                last_state["exist_mask"] = ex_np

            is_discrete = (cfg.mode != "smooth_low_m" or frac >= 0.70) and (
                (not cfg.use_existence_field) or frac >= cfg.exist_ste_frac
            )
            if is_discrete and loss_val < best_discrete_loss:
                best_discrete_loss = loss_val
                best_discrete_state = dict(last_state)
                best_discrete_sd = {k: v.clone() for k, v in net.state_dict().items()}

            if epoch % cfg.print_every == 0 or epoch == cfg.num_epochs - 1:
                ex_str = f" | solid={int(np.sum(ex_np > 0.5))}/{len(ex_np)}" if ex_np is not None else ""
                print(
                    f"  [Gen5-CHT wP={cfg.w_pump:.2f} {cfg.mode}] Ep {epoch:3d}/{cfg.num_epochs-1} | "
                    f"J_pump={Jp_val:8.2f} | T_s_w={last_state['T_s_weighted']:.5f} | "
                    f"T_s_p={Tp_val:.5f} | Gamma={G_val:5.1f} | vf_f={vf_val:.3f}{ex_str}",
                    flush=True,
                )

            if epoch < cfg.num_epochs - 1:
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), cfg.grad_clip_norm)
                optimizer.step()
                scheduler.step()
    finally:
        torch.set_num_threads(prev_threads)

    final_out = best_discrete_state if best_discrete_state is not None else last_state
    final_sd = best_discrete_sd if best_discrete_sd is not None else {k: v.clone() for k, v in net.state_dict().items()}
    return {
        "history": history,
        "snapshots": snapshots,
        "final": final_out,
        "state_dict": final_sd,
        "elapsed_sec": float(time.time() - t0),
    }


# =============================================================================
# 6. FULL DUAL AUDIT: 150x150 FIXED-LATTICE FEA + EXPLICIT FULL-SCALE 2.5D CHT
# =============================================================================

def audit_thermofluid_design(
    fluid_solver: FastFluidSolver,
    thermal_solver: MacroThermoFluid2LayerSolver,
    final_state: Dict,
    sub_res: int = 20,
    perim_scale: float = 2.0,
    num_workers: int = 16,
    p_norm_q: float = 8.0,
) -> Dict:
    """Audit any thermo-fluid design against exact 150x150 fixed-lattice FEA AND full-scale explicit 2.5D CHT."""
    t0 = time.time()
    mesh = fluid_solver.mesh
    eps_phys = float(mesh.elem_dx)
    sp6 = np.asarray(final_state["shape_params_6"], dtype=np.float64)
    theta = np.asarray(final_state["theta"], dtype=np.float64)
    exist_mask = final_state.get("exist_mask", None)
    if exist_mask is not None:
        exist_mask = (np.asarray(exist_mask, dtype=np.float64) >= 0.5).astype(np.float64)
    else:
        exist_mask = np.ones(len(theta), dtype=np.float64)

    solid_idx = np.where(exist_mask > 0.5)[0]
    n_tot = len(theta)

    # 1. Exact D4-folded fixed-lattice 150x150 homogenization audit on present solid cells
    true_areas = np.zeros(n_tot, dtype=np.float64)
    true_perims = np.zeros(n_tot, dtype=np.float64)
    c00_true = np.full(n_tot, 1.0, dtype=np.float64)
    c11_true = np.full(n_tot, 1.0, dtype=np.float64)
    c01_true = np.zeros(n_tot, dtype=np.float64)

    if len(solid_idx) > 0:
        sp6_s = sp6[solid_idx]
        th_s = theta[solid_idx]
        # Exact unique-node fixed-lattice 150x150 rotated homogenization (automatically deduplicated)
        hom_res = homogenize_rotated_square_batch(
            sp6_s, th_s, res=150, num_workers=num_workers, deduplicate=True
        )
        true_areas[solid_idx] = hom_res["norm_area"]
        true_perims[solid_idx] = hom_res["norm_perim"]
        c00_true[solid_idx] = hom_res["c00"]
        c11_true[solid_idx] = hom_res["c11"]
        c01_true[solid_idx] = hom_res["c01"]

    # Cell Frobenius error (when surrogate predictions exist in final_state)
    cell_frob_med = np.nan
    cell_frob_p90 = np.nan
    if "C00" in final_state and len(solid_idx) > 0:
        c00_p = np.asarray(final_state["C00"], dtype=np.float64)[solid_idx]
        c11_p = np.asarray(final_state["C11"], dtype=np.float64)[solid_idx]
        c01_p = np.asarray(final_state.get("C01", np.zeros(n_tot)), dtype=np.float64)[solid_idx]
        num = np.sqrt((c00_p - c00_true[solid_idx]) ** 2 + (c11_p - c11_true[solid_idx]) ** 2 + 2.0 * (c01_p - c01_true[solid_idx]) ** 2)
        den = np.sqrt(c00_true[solid_idx] ** 2 + c11_true[solid_idx] ** 2 + 2.0 * c01_true[solid_idx] ** 2) + 1e-12
        frob = 100.0 * num / den
        cell_frob_med = float(np.median(frob))
        cell_frob_p90 = float(np.percentile(frob, 90))

    # 2. True fixed-lattice homogenized Fluid + 2-Layer Thermal solve
    ex_t = torch.tensor(exist_mask, dtype=torch.float64)
    with torch.no_grad():
        J_hom_t, S_hom_t = fluid_solver.solve_and_objective_full_tensor(
            torch.tensor(c00_true, dtype=torch.float64),
            torch.tensor(c11_true, dtype=torch.float64),
            torch.tensor(c01_true, dtype=torch.float64),
            cell_scale_eps=eps_phys,
            solid_gate=ex_t,
        )
        th_hom = thermal_solver.solve_and_objectives(
            S_hom_t,
            torch.tensor(true_areas, dtype=torch.float64),
            torch.tensor(true_perims, dtype=torch.float64),
            cell_scale_eps=eps_phys,
            perim_scale=perim_scale,
            exist_mask=ex_t,
            p_norm_q=p_norm_q,
        )

    J_hom = float(J_hom_t.item())
    Ts_hom_mean = float(th_hom["T_s_mean"].item())
    Ts_hom_weighted = float(th_hom["T_s_weighted"].item())
    Ts_hom_pnorm = float(th_hom["T_s_pnorm"].item())
    Tf_hom_mean = float(th_hom["T_f_mean"].item())

    pred_J = float(final_state.get("J_pump", J_hom))
    pred_Ts_w = float(final_state.get("T_s_weighted", Ts_hom_weighted))
    surr_J_err_pct = 100.0 * abs(pred_J - J_hom) / max(abs(J_hom), 1e-12)
    surr_T_err_pct = 100.0 * abs(pred_Ts_w - Ts_hom_weighted) / max(abs(Ts_hom_weighted), 1e-12)

    # 3. Full-Scale Explicit Micro-Resolved 2.5D Conjugate Heat Transfer (CHT) Verification!
    exp = solve_explicit_2p5d_cht(
        problem=fluid_solver.problem,
        shape_params_6=sp6,
        theta=theta,
        macro_nelx=mesh.nelx,
        macro_nely=mesh.nely,
        sub_res=sub_res,
        lx=mesh.length_x,
        ly=mesh.length_y,
        thermal=thermal_solver.thermal,
        heat_flux_profile=thermal_solver.heat_flux_profile,
        char_vel=fluid_solver.char_vel,
        exist_mask=exist_mask,
        p_norm_q=p_norm_q,
    )

    # Homogenized vs Explicit field L2 comparisons:
    #   - Velocity: mathematically exact cell-averaged superficial Darcy velocity <u_exp>_cell vs <u_hom>_cell
    #     (avoids sampling u_exp=0 inside every solid fin center!)
    #   - Chip baseplate temperature T_s: continuous across solid+fluid, evaluated on macro Q2 grid
    stride = sub_res // 2
    hom_fl = fluid_solver.get_nodal_fields(S_hom_t)
    hom_th = thermal_solver.get_nodal_temperature_grids(th_hom["T"])

    # Exact macro-cell-averaged superficial velocity (nely, nelx) for both homogenized and explicit
    def _cell_avg(grid, n_y, n_x):
        # grid has shape (n_y*k + 1, n_x*k + 1); element-centered values average the 4 corners first
        ec = 0.25 * (grid[:-1, :-1] + grid[:-1, 1:] + grid[1:, :-1] + grid[1:, 1:])
        ky = ec.shape[0] // n_y
        kx = ec.shape[1] // n_x
        return ec.reshape(n_y, ky, n_x, kx).mean(axis=(1, 3))

    u_hom_cell = _cell_avg(hom_fl["u"], mesh.nely, mesh.nelx)
    v_hom_cell = _cell_avg(hom_fl["v"], mesh.nely, mesh.nelx)
    u_exp_cell = _cell_avg(exp["u"], mesh.nely, mesh.nelx)
    v_exp_cell = _cell_avg(exp["v"], mesh.nely, mesh.nelx)

    vel_l2_pct = 100.0 * float(
        np.sqrt(np.sum((u_hom_cell - u_exp_cell) ** 2 + (v_hom_cell - v_exp_cell) ** 2))
        / (np.sqrt(np.sum(u_exp_cell**2 + v_exp_cell**2)) + 1e-12)
    )
    Ts_exp_c = exp["T_s"][::stride, ::stride]
    Ts_l2_pct = 100.0 * float(
        np.sqrt(np.sum((hom_th["T_s"] - Ts_exp_c) ** 2))
        / (np.sqrt(np.sum(Ts_exp_c**2)) + 1e-12)
    )
    Ts_mean_err_pct = 100.0 * abs(Ts_hom_mean - exp["T_s_mean"]) / max(abs(exp["T_s_mean"]), 1e-12)
    Ts_w_err_pct = 100.0 * abs(Ts_hom_weighted - exp["T_s_weighted"]) / max(abs(exp["T_s_weighted"]), 1e-12)
    J_hom_vs_exp_pct = 100.0 * abs(J_hom - exp["J_pump"]) / max(abs(exp["J_pump"]), 1e-12)

    # Lobe counts on present solid cells
    m_solid = np.round(sp6[solid_idx, 2]).astype(int) if len(solid_idx) > 0 else np.array([], dtype=int)
    min_ab_solid = float(np.min(sp6[solid_idx, :2])) if len(solid_idx) > 0 else 0.0
    true_gamma = float(np.sum(mesh.elem_dx * perim_scale * true_perims))
    true_fluid_vf = float(np.mean(1.0 - true_areas))

    return {
        "pred_J_pump": pred_J,
        "hom_J_pump": J_hom,
        "exp_J_pump": exp["J_pump"],
        "exp_J_vb": exp["J_vb"],
        "exp_J_stab": exp["J_stab"],
        "surr_J_err_pct": surr_J_err_pct,
        "hom_vs_exp_J_pct": J_hom_vs_exp_pct,
        "pred_T_s_weighted": pred_Ts_w,
        "hom_T_s_mean": Ts_hom_mean,
        "hom_T_s_weighted": Ts_hom_weighted,
        "hom_T_s_pnorm": Ts_hom_pnorm,
        "hom_T_f_mean": Tf_hom_mean,
        "exp_T_s_mean": exp["T_s_mean"],
        "exp_T_s_weighted": exp["T_s_weighted"],
        "exp_T_s_max": exp["T_s_max"],
        "exp_T_s_pnorm": exp["T_s_pnorm"],
        "exp_T_f_mean": exp["T_f_mean"],
        "surr_T_err_pct": surr_T_err_pct,
        "hom_vs_exp_Ts_mean_pct": Ts_mean_err_pct,
        "hom_vs_exp_Ts_weighted_pct": Ts_w_err_pct,
        "hom_vs_exp_Ts_l2_pct": Ts_l2_pct,
        "hom_vs_exp_vel_l2_pct": vel_l2_pct,
        "exp_energy_err_pct": exp["energy_err_pct"],
        "cell_frob_med_pct": cell_frob_med,
        "cell_frob_p90_pct": cell_frob_p90,
        "true_Gamma": true_gamma,
        "true_fluid_vf": true_fluid_vf,
        "n_solid_cells": int(len(solid_idx)),
        "total_cells": int(n_tot),
        "min_ab_solid": min_ab_solid,
        "lobe_counts_solid": {
            "m2": int(np.sum(m_solid == 1)),
            "m4": int(np.sum(m_solid == 2)),
            "m6": int(np.sum(m_solid == 3)),
        },
        "audit_sec": float(time.time() - t0),
        "exp_fields": exp,
        "hom_fields": {"fluid": hom_fl, "thermal": hom_th},
    }
