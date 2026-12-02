"""Step 15: Multi-Generation Benchmarks, Exact Fixed-Lattice & Explicit-Stokes Audits,
and 4 Publication-Quality Comparative Figures for Square-Global SPD Geom-ResNet.

Compares 5 generations on the EXACT SAME physical ground truths:
  - Gen 1: Baseline 2D VAE (TOMAS paper, local-frame R C(0) R^T, eps=1)
  - Gen 2: Calibrated 2D VAE (on-manifold property head, local-frame R C(0) R^T, eps=1)
  - Gen 3: Geom-ResNet v2-AL [Local-Frame] (zero-bottleneck 6D, R C(0) R^T, eps=1, loaded from cache)
  - Gen 4a: Square-Global SPD-AL (eps=1) — pure single-variable A/B test vs Gen 3!
  - Gen 4b: Square-Global SPD-AL + Physical eps^2 + Smooth Open-Fluid Gate — full physical consistency!

Ground-Truth Audits on EVERY design:
  1. Exact fixed-lattice rotated 150x150 unique-node periodic Stokes FEA (using exact D4 folding
     into [0, pi/4] for 0.0000% exactness + 2x-4x symmetry deduplication speedup).
  2. Exact full-scale explicit assembled Q1-Q1 Stokes PDE reporting true hydraulic pumping power
     J_pump = J_visc + J_brink + J_stab, viscous+Brinkman J_vb, and cell-averaged velocity L2 error
     against physically scaled fixed-lattice homogenized Stokes-Brinkman.

Usage:
  python scripts/15_square_global_spd_benchmarks.py              # Full compute + audit + render 4 figs
  python scripts/15_square_global_spd_benchmarks.py --plot-only  # Re-render all 4 figs from cache
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys
import json
import time
import argparse
import numpy as np
import scipy.sparse as sp
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.colors import ListedColormap
from mpl_toolkits.axes_grid1 import make_axes_locatable
from pypardiso import PyPardisoSolver

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from tomas import supershape as ss
from tomas.homogenizer import _element_mat_vec
from tomas.fluid_solver import Q2Q1Mesh, BoundingBox, FluidProblem, FastFluidSolver, _y_parabolic
from tomas.optimizer import OptConfig, ConstraintType, run_multiscale_optimization
from tomas.vae_model import load_vae_bundle
from tomas.enhanced_surrogate import load_calibrated_vae_bundle
from tomas.geom_resnet_surrogate import load_geom_resnet
from tomas.square_global_surrogate import (
    homogenize_rotated_square_batch,
    load_square_global_spd,
    SquareGlobalOptConfig,
    run_square_global_optimization,
)
from tomas.plotting import draw_multiscale_design_on_ax
from tomas.visualization import draw_io_ports

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.8,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.8,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})


# =============================================================================
# 1. EXACT D4-FOLDED FIXED-LATTICE 150x150 HOMOGENIZATION & EXPLICIT STOKES
# =============================================================================

def homogenize_rotated_square_d4_exact(
    shape_params_6: np.ndarray,
    theta: np.ndarray,
    res: int = 150,
    num_workers: int = 16,
) -> dict:
    """Exact fixed-lattice 150x150 homogenization with exact D4 fundamental-domain folding.

    Maps every angle theta into [0, pi/4] before deduplicating, giving exact 2x speedup on
    x-symmetric designs (Bent Pipe, Diffuser) and 4x speedup on xy-symmetric designs (Double Pipe)
    with 0.0000% numerical difference (verified in Step 2).
    """
    sp6 = np.atleast_2d(np.asarray(shape_params_6, dtype=np.float64))
    th = np.asarray(theta, dtype=np.float64).reshape(-1)
    two_pi = 2.0 * np.pi
    q_pi = 0.25 * np.pi
    a = np.mod(th, two_pi)
    octant = np.minimum((a // q_pi).astype(np.int64), 7)

    th0 = np.empty_like(a)
    swap_diag = np.zeros(len(a), dtype=bool)
    flip_off = np.zeros(len(a), dtype=bool)

    for k in range(8):
        m = octant == k
        if not np.any(m):
            continue
        if k == 0:
            th0[m] = a[m]
        elif k == 1:
            th0[m] = 0.5 * np.pi - a[m]
            swap_diag[m] = True
        elif k == 2:
            th0[m] = a[m] - 0.5 * np.pi
            swap_diag[m] = True
            flip_off[m] = True
        elif k == 3:
            th0[m] = np.pi - a[m]
            flip_off[m] = True
        elif k == 4:
            th0[m] = a[m] - np.pi
        elif k == 5:
            th0[m] = 1.5 * np.pi - a[m]
            swap_diag[m] = True
        elif k == 6:
            th0[m] = a[m] - 1.5 * np.pi
            swap_diag[m] = True
            flip_off[m] = True
        elif k == 7:
            th0[m] = two_pi - a[m]
            flip_off[m] = True

    raw = homogenize_rotated_square_batch(sp6, th0, res=res, num_workers=num_workers, deduplicate=True)
    c00 = np.where(swap_diag, raw["c11"], raw["c00"])
    c11 = np.where(swap_diag, raw["c00"], raw["c11"])
    c01 = np.where(flip_off, -raw["c01"], raw["c01"])
    return {
        "c00": c00,
        "c11": c11,
        "c01": c01,
        "norm_area": raw["norm_area"],
        "norm_perim": raw["norm_perim"],
    }


def solve_explicit_stokes_with_pump(
    problem: FluidProblem,
    shape_params_6: np.ndarray,
    theta: np.ndarray,
    macro_nelx: int,
    macro_nely: int,
    sub_res: int,
    lx: float,
    ly: float,
    char_vel: float = 1.0,
    zeta_solid: float = 1e7,
) -> dict:
    """Full-scale explicit assembled Q1-Q1 Stokes returning exact J_pump = J_visc + J_brink + J_stab
    AND macro-cell-averaged velocities for direct comparison against homogenized Stokes-Brinkman."""
    t0 = time.time()
    nx = macro_nelx * sub_res
    ny = macro_nely * sub_res
    nel = nx * ny
    dx = lx / nx
    dy = ly / ny

    mstr = ss.SuperShapes.from_6params(shape_params_6)
    polys, _ = ss.super_shape_to_shapely_polygon(
        mstr, shape_rotation_rad=theta, prune_out_intersecting_shapes=False
    )
    cell_imgs = ss.project_shapely_polygons_to_density(polys, sub_res, sub_res, flip_inside_out=True)

    global_fluid = np.ones((ny, nx), dtype=np.uint8)
    for elx in range(macro_nelx):
        for ely in range(macro_nely):
            el = ely + elx * macro_nely
            global_fluid[
                ely * sub_res : (ely + 1) * sub_res,
                elx * sub_res : (elx + 1) * sub_res,
            ] = cell_imgs[el].T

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
    bnd = np.where(left | right | bottom | top)[0]

    fixture = 1e15
    fixed_dofs = np.concatenate([2 * bnd, 2 * bnd + 1, np.array([ndof - 1], dtype=np.int64)])
    rhs = np.zeros(ndof, dtype=np.float64)

    if problem == FluidProblem.BENT_PIPE:
        m1 = np.where(left & (y_flat >= 0.8 * ly - tol) & (y_flat <= 1.0 * ly + tol))[0]
        m2 = np.where(left & (y_flat >= 0.0 - tol) & (y_flat <= 0.2 * ly + tol))[0]
        rhs[2 * m1] = fixture * _y_parabolic(0.8 * ly, 1.0 * ly, char_vel)(y_flat[m1])
        rhs[2 * m2] = fixture * _y_parabolic(0.0, 0.2 * ly, -char_vel)(y_flat[m2])
    elif problem == FluidProblem.DIFFUSER:
        m_in = np.where(left & (y_flat >= -tol) & (y_flat <= ly + tol))[0]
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
        raise ValueError(f"Unsupported problem: {problem}")

    rows = np.concatenate([rows, fixed_dofs])
    cols = np.concatenate([cols, fixed_dofs])
    vals = np.concatenate([vals, np.full(len(fixed_dofs), fixture, dtype=np.float64)])

    A = sp.coo_matrix((vals, (rows, cols)), shape=(ndof, ndof)).tocsr()
    ps = PyPardisoSolver(mtype=-2)
    sol = ps.solve(A, rhs)
    ps.free_memory(everything=True)

    u_grid = sol[0 : 2 * nn : 2].reshape((ny + 1, nx + 1), order="F")
    v_grid = sol[1 : 2 * nn : 2].reshape((ny + 1, nx + 1), order="F")
    p_grid = -sol[2 * nn : 3 * nn].reshape((ny + 1, nx + 1), order="F")
    p_grid = p_grid - np.mean(p_grid)
    umag = np.sqrt(u_grid**2 + v_grid**2)

    # Exact energy terms: J_visc, J_brink, J_stab, J_pump = J_visc + J_brink + J_stab
    u_el = sol[edof_v]
    p_el = sol[edof_p]
    e_visc = 0.5 * np.einsum("ei,ij,ej->e", u_el, ke, u_el)
    e_brink = 0.5 * zeta * np.einsum("ei,ij,ej->e", u_el, ke_brink, u_el)
    e_stab = 0.5 * np.einsum("ei,ij,ej->e", p_el, pe, p_el)
    J_visc = float(np.sum(e_visc))
    J_brink = float(np.sum(e_brink))
    J_stab = float(np.sum(e_stab))
    J_vb = J_visc + J_brink
    J_pump = J_vb + J_stab

    # Cell-averaged explicit velocities on (macro_nely, macro_nelx) grid for L2 comparison vs Q2-Q1
    u_el_c = 0.25 * (u_grid[:-1, :-1] + u_grid[:-1, 1:] + u_grid[1:, :-1] + u_grid[1:, 1:])
    v_el_c = 0.25 * (v_grid[:-1, :-1] + v_grid[:-1, 1:] + v_grid[1:, :-1] + v_grid[1:, 1:])
    u_macro = u_el_c.reshape(macro_nely, sub_res, macro_nelx, sub_res).mean(axis=(1, 3))
    v_macro = v_el_c.reshape(macro_nely, sub_res, macro_nelx, sub_res).mean(axis=(1, 3))

    return {
        "u": u_grid.astype(np.float32),
        "v": v_grid.astype(np.float32),
        "U_mag": umag.astype(np.float32),
        "fluid_mask": global_fluid,
        "u_macro": u_macro,
        "v_macro": v_macro,
        "nx": nx,
        "ny": ny,
        "lx": lx,
        "ly": ly,
        "J_visc": J_visc,
        "J_brink": J_brink,
        "J_stab": J_stab,
        "J_vb": J_vb,
        "J_pump": J_pump,
        "max_vel": float(np.max(umag)),
        "elapsed_sec": float(time.time() - t0),
    }


def _macro_cell_avg_q2q1(solver: FastFluidSolver, S_np: np.ndarray):
    """Compute cell-averaged (u_macro, v_macro) of shape (nely, nelx) from Q2-Q1 nodal solution."""
    nodal = solver.get_nodal_fields(S_np)
    u_n, v_n = nodal["u"], nodal["v"]  # (2*nely+1, 2*nelx+1)
    # 2D Simpson average on each Q2 element (exact for biquadratic polynomials!)
    w1d = np.array([1.0, 4.0, 1.0]) / 6.0
    nely, nelx = solver.mesh.nely, solver.mesh.nelx
    u_m = np.zeros((nely, nelx), dtype=np.float64)
    v_m = np.zeros((nely, nelx), dtype=np.float64)
    for ey in range(nely):
        for ex in range(nelx):
            u_m[ey, ex] = w1d @ u_n[2 * ey : 2 * ey + 3, 2 * ex : 2 * ex + 3] @ w1d
            v_m[ey, ex] = w1d @ v_n[2 * ey : 2 * ey + 3, 2 * ex : 2 * ex + 3] @ w1d
    return u_m, v_m


def audit_design_unified(
    solver: FastFluidSolver,
    problem: FluidProblem,
    final_state: dict,
    is_full_tensor_pred: bool,
    is_phys_eps_opt: bool,
    sub_res: int,
    perim_scale: float = 2.0,
    open_vcut_lo: float = 0.0026,
    open_vcut_hi: float = 0.0055,
    store_fields: bool = True,
) -> dict:
    """Unified, 100% fair ground-truth audit against BOTH:
      (1) Exact fixed-lattice rotated 150x150 full-tensor FEA (unscaled eps=1 AND physical eps^2 + open mask),
      (2) Full-scale explicit assembled Q1-Q1 Stokes PDE (J_pump, J_vb, velocity L2 agreement).
    """
    t0 = time.time()
    mesh = solver.mesh
    sp6 = np.asarray(final_state["shape_params_6"], dtype=np.float64)
    th = np.asarray(final_state["theta"], dtype=np.float64)

    # 1. Exact fixed-lattice rotated 150x150 full-tensor FEA
    hom = homogenize_rotated_square_d4_exact(sp6, th, res=150, num_workers=16)
    c00_t, c11_t, c01_t = hom["c00"], hom["c11"], hom["c01"]
    vf_t, per_t = hom["norm_area"], hom["norm_perim"]
    true_gamma = float(np.sum(mesh.elem_dx * perim_scale * per_t))
    true_fluid_vf = float(np.mean(1.0 - vf_t))

    # 2. Compare method's OWN lab-frame 2x2 tensor prediction vs true fixed-lattice 150x150 tensor
    if is_full_tensor_pred:
        c00_p = np.asarray(final_state["C00"], dtype=np.float64)
        c11_p = np.asarray(final_state["C11"], dtype=np.float64)
        c01_p = np.asarray(final_state["C01"], dtype=np.float64)
    else:
        c00_0 = np.asarray(final_state["C00"], dtype=np.float64)
        c11_0 = np.asarray(final_state["C11"], dtype=np.float64)
        cs, sn = np.cos(th), np.sin(th)
        c00_p = c00_0 * cs * cs + c11_0 * sn * sn
        c11_p = c11_0 * cs * cs + c00_0 * sn * sn
        c01_p = (c00_0 - c11_0) * cs * sn

    frob_num = np.sqrt((c00_p - c00_t) ** 2 + (c11_p - c11_t) ** 2 + 2.0 * (c01_p - c01_t) ** 2)
    frob_den = np.sqrt(c00_t**2 + c11_t**2 + 2.0 * c01_t**2 + 1e-24)
    frob_pct = 100.0 * frob_num / frob_den

    # 3. Macro Q2-Q1 FEA under BOTH unscaled eps=1 and physical eps^2 + open-cell mask
    with torch.no_grad():
        t00 = torch.tensor(c00_t, dtype=torch.float64)
        t11 = torch.tensor(c11_t, dtype=torch.float64)
        t01 = torch.tensor(c01_t, dtype=torch.float64)
        J_fix_eps1, S_fix_eps1 = solver.solve_and_objective_full_tensor(
            t00, t11, t01, cell_scale_eps=1.0, solid_gate=None
        )
        t_g = np.clip((vf_t - open_vcut_lo) / max(open_vcut_hi - open_vcut_lo, 1e-8), 0.0, 1.0)
        open_gate_phys = torch.tensor(t_g * t_g * (3.0 - 2.0 * t_g), dtype=torch.float64)
        J_fix_phys, S_fix_phys = solver.solve_and_objective_full_tensor(
            t00, t11, t01, cell_scale_eps=mesh.elem_dx, solid_gate=open_gate_phys
        )

    J_pred = float(final_state["dissipated_power"])
    G_pred = float(final_state["contact_area"])
    J_e1 = float(J_fix_eps1.item())
    J_ph = float(J_fix_phys.item())
    J_ref_own = J_ph if is_phys_eps_opt else J_e1
    rel_err_J_fixed = float(100.0 * abs(J_pred - J_ref_own) / max(J_ref_own, 1e-12))

    # 4. Full-scale explicit assembled Stokes PDE
    fs = solve_explicit_stokes_with_pump(
        problem, sp6, th, mesh.nelx, mesh.nely, sub_res=sub_res, lx=mesh.length_x, ly=mesh.length_y
    )
    u_hom_ph, v_hom_ph = _macro_cell_avg_q2q1(solver, S_fix_phys.detach().cpu().numpy())
    u_hom_e1, v_hom_e1 = _macro_cell_avg_q2q1(solver, S_fix_eps1.detach().cpu().numpy())

    denom_v = float(np.sqrt(np.sum(fs["u_macro"] ** 2 + fs["v_macro"] ** 2) + 1e-24))
    vel_l2_phys = float(
        100.0 * np.sqrt(np.sum((u_hom_ph - fs["u_macro"]) ** 2 + (v_hom_ph - fs["v_macro"]) ** 2)) / denom_v
    )
    vel_l2_eps1 = float(
        100.0 * np.sqrt(np.sum((u_hom_e1 - fs["u_macro"]) ** 2 + (v_hom_e1 - fs["v_macro"]) ** 2)) / denom_v
    )
    hom_vs_exp_J_phys = float(100.0 * abs(J_ph - fs["J_pump"]) / max(fs["J_pump"], 1e-12))

    metrics = {
        "pred_J": J_pred,
        "true_J_fixed_eps1": J_e1,
        "true_J_fixed_phys": J_ph,
        "rel_err_J_fixed_pct": rel_err_J_fixed,
        "pred_Gamma": G_pred,
        "true_Gamma": true_gamma,
        "rel_err_Gamma_pct": float(100.0 * abs(G_pred - true_gamma) / max(true_gamma, 1e-12)),
        "pred_fluid_vf": float(final_state["fluid_vol_frac"]),
        "true_fluid_vf": true_fluid_vf,
        "cell_frob_med_pct": float(np.median(frob_pct)),
        "cell_frob_p90_pct": float(np.percentile(frob_pct, 90)),
        "explicit_J_pump": fs["J_pump"],
        "explicit_J_vb": fs["J_vb"],
        "explicit_J_stab": fs["J_stab"],
        "explicit_max_vel": fs["max_vel"],
        "hom_phys_vs_exp_J_pct": hom_vs_exp_J_phys,
        "hom_phys_vs_exp_vel_l2_pct": vel_l2_phys,
        "hom_eps1_vs_exp_vel_l2_pct": vel_l2_eps1,
        "open_cells_lt_vcut": int(np.sum(vf_t <= open_vcut_lo)),
        "total_cells": int(len(vf_t)),
        "audit_sec": float(time.time() - t0),
    }

    out = {"metrics": metrics, "shape_params_6": sp6, "theta": th}
    if store_fields:
        out["explicit"] = {
            "u": fs["u"],
            "v": fs["v"],
            "U_mag": fs["U_mag"],
            "fluid_mask": fs["fluid_mask"],
            "nx": fs["nx"],
            "ny": fs["ny"],
            "lx": fs["lx"],
            "ly": fs["ly"],
        }
        out["cell_frob_grid"] = frob_pct.reshape((mesh.nelx, mesh.nely)).T
    return out


# =============================================================================
# 2. PHASE A: RUN ALL MULTI-GENERATION BENCHMARKS & CACHE
# =============================================================================

def compute_all_benchmarks(data_dir: str, res_dir: str, cache_path: str) -> dict:
    t_all = time.time()
    FRESH_SEED = 2026

    base_vae, base_max, base_min = load_vae_bundle(os.path.join(data_dir, "vae_bundle.pt"))
    cal_vae, cal_max, cal_min = load_calibrated_vae_bundle(os.path.join(data_dir, "vae_bundle_calibrated.pt"))
    v2al_ens = load_geom_resnet(os.path.join(data_dir, "geom_resnet_v2_al_final.pt"))
    sq_ens = load_square_global_spd(os.path.join(data_dir, "square_global_spd_al_final.pt"))

    # Load Gen 3 (v2-AL) fresh-seed=2026 cached designs from Step 13 so there's zero wasted compute
    viz_cache = torch.load(os.path.join(data_dir, "comprehensive_viz_cache.pt"), map_location="cpu", weights_only=False)

    cache = {}
    summary = {}

    # -------------------------------------------------------------------------
    # BENCHMARK 0: Continuous theta in [0, 90 deg] Sweep on Slender Blades
    # -------------------------------------------------------------------------
    print("\n=== BENCHMARK 0: Continuous theta in [0, 90 deg] Fixed-Lattice Sweeps ===", flush=True)
    angles_deg = np.linspace(0.0, 90.0, 19)
    angles_rad = np.deg2rad(angles_deg)
    sweep_shapes = {
        "m2_blade": {
            "label": r"Slender Blade ($m_{\mathrm{eff}}=2$, $a=0.15, b=0.68$)",
            "sp6": np.array([0.15, 0.68, 1.0, 4.0, 4.0, 4.0], dtype=np.float64),
        },
        "m4_blade": {
            "label": r"Streamlined Vane ($m_{\mathrm{eff}}=4$, $a=0.18, b=0.65$)",
            "sp6": np.array([0.18, 0.65, 2.0, 4.0, 4.0, 4.0], dtype=np.float64),
        },
    }
    bench0 = {"angles_deg": angles_deg, "shapes": {}}
    summary["bench0_theta_sweep"] = {}
    for skey, info in sweep_shapes.items():
        sp_arr = np.tile(info["sp6"][None, :], (len(angles_rad), 1))
        hom_s = homogenize_rotated_square_d4_exact(sp_arr, angles_rad, res=150, num_workers=16)

        with torch.no_grad():
            t_sp = torch.tensor(sp_arr, dtype=torch.float64)
            t_th = torch.tensor(angles_rad, dtype=torch.float64)
            v00, v11, _, _, _ = v2al_ens(t_sp[:, 0], t_sp[:, 1], t_sp[:, 2], t_sp[:, 3], t_sp[:, 4], t_sp[:, 5])
            c, s = np.cos(angles_rad), np.sin(angles_rad)
            v00_r = v00.numpy() * c * c + v11.numpy() * s * s
            v11_r = v11.numpy() * c * c + v00.numpy() * s * s
            v01_r = (v00.numpy() - v11.numpy()) * c * s

            q00, q11, q01, _, _, _ = sq_ens(t_sp[:, 0], t_sp[:, 1], t_sp[:, 2], t_sp[:, 3], t_sp[:, 4], t_sp[:, 5], t_th)
            q00, q11, q01 = q00.numpy(), q11.numpy(), q01.numpy()

        den = np.sqrt(hom_s["c00"] ** 2 + hom_s["c11"] ** 2 + 2.0 * hom_s["c01"] ** 2 + 1e-24)
        frob_v2 = 100.0 * np.sqrt((v00_r - hom_s["c00"]) ** 2 + (v11_r - hom_s["c11"]) ** 2 + 2.0 * (v01_r - hom_s["c01"]) ** 2) / den
        frob_sq = 100.0 * np.sqrt((q00 - hom_s["c00"]) ** 2 + (q11 - hom_s["c11"]) ** 2 + 2.0 * (q01 - hom_s["c01"]) ** 2) / den

        bench0["shapes"][skey] = {
            "label": info["label"],
            "sp6": info["sp6"],
            "true": {"c00": hom_s["c00"], "c11": hom_s["c11"], "c01": hom_s["c01"]},
            "v2al": {"c00": v00_r, "c11": v11_r, "c01": v01_r, "frob_pct": frob_v2},
            "sqglobal": {"c00": q00, "c11": q11, "c01": q01, "frob_pct": frob_sq},
        }
        summary["bench0_theta_sweep"][skey] = {
            "v2al_frob_max_pct": float(np.max(frob_v2)),
            "v2al_frob_at_45_pct": float(frob_v2[9]),
            "v2al_frob_mean_pct": float(np.mean(frob_v2)),
            "sqglobal_frob_max_pct": float(np.max(frob_sq)),
            "sqglobal_frob_at_45_pct": float(frob_sq[9]),
            "sqglobal_frob_mean_pct": float(np.mean(frob_sq)),
        }
        print(
            f"  [{skey}] v2-AL Rot-Approx: max={np.max(frob_v2):.2f}% (45deg={frob_v2[9]:.2f}%) | "
            f"Square-Global SPD: max={np.max(frob_sq):.2f}% (45deg={frob_sq[9]:.2f}%)",
            flush=True,
        )
    cache["bench0"] = bench0

    # -------------------------------------------------------------------------
    # BENCHMARK 1: Diffuser Pareto (15x15, [0,2]x[0,2], eps=2/15, Gamma in {50,60,70,80})
    # -------------------------------------------------------------------------
    print("\n=== BENCHMARK 1: Diffuser Pareto (15x15, Gamma in {50, 60, 70, 80}) ===", flush=True)
    df_mesh = Q2Q1Mesh(15, 15, BoundingBox(0.0, 0.0, 2.0, 2.0))
    df_solver = FastFluidSolver(df_mesh, FluidProblem.DIFFUSER)
    df_targets = [50.0, 60.0, 70.0, 80.0]
    bench1 = {g: {} for g in ["gen1_base_vae", "gen2_cal_vae", "gen3_v2al", "gen4a_sq_eps1", "gen4b_sq_phys"]}
    summary["bench1_diffuser"] = {g: {} for g in bench1.keys()}

    # Gen 1 (Baseline 2D VAE) & Gen 2 (Calibrated 2D VAE)
    for gkey, vae_obj, vmax, vmin in [
        ("gen1_base_vae", base_vae, base_max, base_min),
        ("gen2_cal_vae", cal_vae, cal_max, cal_min),
    ]:
        for tgt in df_targets:
            r = run_multiscale_optimization(df_solver, vae_obj, vmax, vmin, OptConfig(
                num_epochs=301, lr=4e-3, alpha0=1.0, del_alpha=0.20, grad_clip_norm=0.2,
                constraint_type=ConstraintType.PERIMETER, desired_perimeter=tgt,
                sym_x_axis=True, sym_y_axis=False, snapshot_epochs=[300],
                print_every=300, nn_seed=FRESH_SEED,
            ))
            aud = audit_design_unified(
                df_solver, FluidProblem.DIFFUSER, r["final"],
                is_full_tensor_pred=False, is_phys_eps_opt=False, sub_res=20,
                store_fields=(tgt == 60.0),
            )
            bench1[gkey][tgt] = aud
            summary["bench1_diffuser"][gkey][f"g{int(tgt)}"] = aud["metrics"]
            m = aud["metrics"]
            print(
                f"  [Diffuser {gkey} G={int(tgt)}] G_true={m['true_Gamma']:.1f} | "
                f"J_e1={m['true_J_fixed_eps1']:.2f} (err {m['rel_err_J_fixed_pct']:.2f}%) | "
                f"Frob={m['cell_frob_med_pct']:.2f}% | Explicit J_pump={m['explicit_J_pump']:.1f}",
                flush=True,
            )

    # Gen 3 (Geom-ResNet v2-AL, loaded from Step 13 cache, fresh seed 2026!)
    for tgt in df_targets:
        fin_v2 = viz_cache["case2"]["pareto_low_m"][tgt]["final"]
        aud = audit_design_unified(
            df_solver, FluidProblem.DIFFUSER, fin_v2,
            is_full_tensor_pred=False, is_phys_eps_opt=False, sub_res=20,
            store_fields=(tgt in [60.0, 80.0]),
        )
        bench1["gen3_v2al"][tgt] = aud
        summary["bench1_diffuser"]["gen3_v2al"][f"g{int(tgt)}"] = aud["metrics"]
        m = aud["metrics"]
        print(
            f"  [Diffuser gen3_v2al G={int(tgt)}] G_true={m['true_Gamma']:.1f} | "
            f"J_e1={m['true_J_fixed_eps1']:.2f} (err {m['rel_err_J_fixed_pct']:.2f}%) | "
            f"Frob={m['cell_frob_med_pct']:.2f}% | Explicit J_pump={m['explicit_J_pump']:.1f}",
            flush=True,
        )

    # Gen 4a (Square-Global SPD, eps=1, exact same reverse warm-start as Gen 3!)
    prev_sd = None
    for idx_r, tgt in enumerate(df_targets[::-1]):
        r = run_square_global_optimization(df_solver, sq_ens, SquareGlobalOptConfig(
            mode="smooth_low_m", num_epochs=261,
            lr=5e-3 if idx_r == 0 else 2.5e-3,
            alpha0=2.0 if idx_r == 0 else 3.0,
            del_alpha=0.80 if idx_r == 0 else 0.45,
            constraint_type=ConstraintType.PERIMETER, desired_perimeter=tgt,
            sym_x_axis=True, sym_y_axis=False, snapshot_epochs=[260],
            re_init_j0_epoch=20 if idx_r == 0 else None,
            print_every=260, nn_seed=FRESH_SEED, init_state_dict=prev_sd,
            cell_scale_eps=1.0, use_open_fluid_gate=False,
        ))
        prev_sd = r["state_dict"]
        aud = audit_design_unified(
            df_solver, FluidProblem.DIFFUSER, r["final"],
            is_full_tensor_pred=True, is_phys_eps_opt=False, sub_res=20,
            store_fields=(tgt in [60.0, 80.0]),
        )
        bench1["gen4a_sq_eps1"][tgt] = aud
        summary["bench1_diffuser"]["gen4a_sq_eps1"][f"g{int(tgt)}"] = aud["metrics"]
        m = aud["metrics"]
        print(
            f"  [Diffuser gen4a_sq_eps1 G={int(tgt)}] G_true={m['true_Gamma']:.1f} | "
            f"J_e1={m['true_J_fixed_eps1']:.2f} (err {m['rel_err_J_fixed_pct']:.2f}%) | "
            f"Frob={m['cell_frob_med_pct']:.2f}% | Explicit J_pump={m['explicit_J_pump']:.1f}",
            flush=True,
        )

    # Gen 4b (Square-Global SPD + Physical eps^2 + C1 Smoothstep Open Gate, FORWARD continuation 50->60->70->80!)
    prev_sd = None
    for idx_f, tgt in enumerate(df_targets):
        r = run_square_global_optimization(df_solver, sq_ens, SquareGlobalOptConfig(
            mode="smooth_low_m", num_epochs=301,
            lr=5e-3 if idx_f == 0 else 2.5e-3,
            alpha0=1.5 if idx_f == 0 else (2.5 if tgt <= 60.0 else 4.0),
            del_alpha=0.45 if tgt <= 60.0 else 1.80,
            constraint_type=ConstraintType.PERIMETER, desired_perimeter=tgt,
            sym_x_axis=True, sym_y_axis=False, snapshot_epochs=[300],
            re_init_j0_epoch=20 if idx_f == 0 else None,
            print_every=300, nn_seed=FRESH_SEED, init_state_dict=prev_sd,
            cell_scale_eps=df_mesh.elem_dx, use_open_fluid_gate=True,
        ))
        prev_sd = r["state_dict"]
        aud = audit_design_unified(
            df_solver, FluidProblem.DIFFUSER, r["final"],
            is_full_tensor_pred=True, is_phys_eps_opt=True, sub_res=20,
            store_fields=(tgt in [60.0, 80.0]),
        )
        bench1["gen4b_sq_phys"][tgt] = aud
        summary["bench1_diffuser"]["gen4b_sq_phys"][f"g{int(tgt)}"] = aud["metrics"]
        m = aud["metrics"]
        print(
            f"  [Diffuser gen4b_sq_phys G={int(tgt)}] G_true={m['true_Gamma']:.1f} | "
            f"J_phys={m['true_J_fixed_phys']:.2f} (err {m['rel_err_J_fixed_pct']:.2f}%) | "
            f"Frob={m['cell_frob_med_pct']:.2f}% | Explicit J_pump={m['explicit_J_pump']:.1f} "
            f"(vel L2={m['hom_phys_vs_exp_vel_l2_pct']:.1f}%)",
            flush=True,
        )
    df_solver.close()
    cache["bench1"] = bench1

    # -------------------------------------------------------------------------
    # BENCHMARK 2: Bent Pipe (20x60, [0,1]x[0,3], eps=1/20, Vol=0.75 & Area=75.69)
    # -------------------------------------------------------------------------
    print("\n=== BENCHMARK 2: Bent Pipe (20x60, Vol<=0.75 & Area>=75.69) ===", flush=True)
    bp_mesh = Q2Q1Mesh(20, 60, BoundingBox(0.0, 0.0, 1.0, 3.0))
    bp_solver = FastFluidSolver(bp_mesh, FluidProblem.BENT_PIPE)
    bench2 = {"vol": {}, "per": {}}
    summary["bench2_bent_pipe"] = {"vol": {}, "per": {}}

    # Gen 1 & Gen 2 on Bent Pipe
    for gkey, vae_obj, vmax, vmin in [
        ("gen1_base_vae", base_vae, base_max, base_min),
        ("gen2_cal_vae", cal_vae, cal_max, cal_min),
    ]:
        rv = run_multiscale_optimization(bp_solver, vae_obj, vmax, vmin, OptConfig(
            num_epochs=301, lr=4e-3, alpha0=2.0, del_alpha=1.0, grad_clip_norm=0.2,
            constraint_type=ConstraintType.VOLUME, desired_vol_frac=0.75,
            sym_x_axis=True, sym_y_axis=False, max_radius=960.0, min_radius=8.0,
            snapshot_epochs=[300], print_every=300, nn_seed=FRESH_SEED,
        ))
        rp = run_multiscale_optimization(bp_solver, vae_obj, vmax, vmin, OptConfig(
            num_epochs=301, lr=4e-3, alpha0=1.0, del_alpha=0.15, grad_clip_norm=0.2,
            constraint_type=ConstraintType.PERIMETER, desired_perimeter=75.69,
            sym_x_axis=True, sym_y_axis=False, max_radius=960.0, min_radius=8.0,
            snapshot_epochs=[300], print_every=300, nn_seed=FRESH_SEED,
        ))
        for tag, r_obj in [("vol", rv), ("per", rp)]:
            aud = audit_design_unified(
                bp_solver, FluidProblem.BENT_PIPE, r_obj["final"],
                is_full_tensor_pred=False, is_phys_eps_opt=False, sub_res=10,
                store_fields=False,
            )
            bench2[tag][gkey] = aud
            summary["bench2_bent_pipe"][tag][gkey] = aud["metrics"]
            m = aud["metrics"]
            print(
                f"  [Bent {tag} {gkey}] vf={m['true_fluid_vf']:.3f}, G={m['true_Gamma']:.1f} | "
                f"J_e1={m['true_J_fixed_eps1']:.2f} (err {m['rel_err_J_fixed_pct']:.2f}%) | "
                f"Frob={m['cell_frob_med_pct']:.2f}% | Explicit J_pump={m['explicit_J_pump']:.1f}",
                flush=True,
            )

    # Gen 3 (loaded from Step 13 cache)
    for tag, ck in [("vol", "smooth_low_m_vol"), ("per", "smooth_low_m_per")]:
        fin_v2 = viz_cache["case1"][ck]["run"]["final"]
        aud = audit_design_unified(
            bp_solver, FluidProblem.BENT_PIPE, fin_v2,
            is_full_tensor_pred=False, is_phys_eps_opt=False, sub_res=10,
            store_fields=(tag == "per"),
        )
        bench2[tag]["gen3_v2al"] = aud
        summary["bench2_bent_pipe"][tag]["gen3_v2al"] = aud["metrics"]
        m = aud["metrics"]
        print(
            f"  [Bent {tag} gen3_v2al] vf={m['true_fluid_vf']:.3f}, G={m['true_Gamma']:.1f} | "
            f"J_e1={m['true_J_fixed_eps1']:.2f} (err {m['rel_err_J_fixed_pct']:.2f}%) | "
            f"Frob={m['cell_frob_med_pct']:.2f}% | Explicit J_pump={m['explicit_J_pump']:.1f}",
            flush=True,
        )

    # Gen 4a (eps=1) & Gen 4b (Phys eps^2 + Gate)
    for gkey, use_phys in [("gen4a_sq_eps1", False), ("gen4b_sq_phys", True)]:
        eps_v = bp_mesh.elem_dx if use_phys else 1.0
        rv = run_square_global_optimization(bp_solver, sq_ens, SquareGlobalOptConfig(
            mode="smooth_low_m", num_epochs=301, lr=4e-3, alpha0=2.0, del_alpha=1.0,
            constraint_type=ConstraintType.VOLUME, desired_vol_frac=0.75,
            sym_x_axis=True, sym_y_axis=False, max_radius=960.0, min_radius=8.0,
            snapshot_epochs=[300], re_init_j0_epoch=20, print_every=300, nn_seed=FRESH_SEED,
            cell_scale_eps=eps_v, use_open_fluid_gate=use_phys,
        ))
        rp = run_square_global_optimization(bp_solver, sq_ens, SquareGlobalOptConfig(
            mode="smooth_low_m", num_epochs=301, lr=4e-3, alpha0=1.0, del_alpha=0.15 if use_phys else 0.10,
            constraint_type=ConstraintType.PERIMETER, desired_perimeter=75.69,
            sym_x_axis=True, sym_y_axis=False, max_radius=960.0, min_radius=8.0,
            snapshot_epochs=[300], re_init_j0_epoch=20, print_every=300, nn_seed=FRESH_SEED,
            cell_scale_eps=eps_v, use_open_fluid_gate=use_phys,
        ))
        for tag, r_obj in [("vol", rv), ("per", rp)]:
            aud = audit_design_unified(
                bp_solver, FluidProblem.BENT_PIPE, r_obj["final"],
                is_full_tensor_pred=True, is_phys_eps_opt=use_phys, sub_res=10,
                store_fields=(tag == "per"),
            )
            bench2[tag][gkey] = aud
            summary["bench2_bent_pipe"][tag][gkey] = aud["metrics"]
            m = aud["metrics"]
            j_disp = m["true_J_fixed_phys"] if use_phys else m["true_J_fixed_eps1"]
            print(
                f"  [Bent {tag} {gkey}] vf={m['true_fluid_vf']:.3f}, G={m['true_Gamma']:.1f} | "
                f"J={j_disp:.2f} (err {m['rel_err_J_fixed_pct']:.2f}%) | "
                f"Frob={m['cell_frob_med_pct']:.2f}% | Explicit J_pump={m['explicit_J_pump']:.1f}",
                flush=True,
            )
    bp_solver.close()
    cache["bench2"] = bench2

    # -------------------------------------------------------------------------
    # BENCHMARK 3: Asymmetric Bifurcated Pipe (16x16, [0,2]x[0,2], eps=2/16, Gamma>=70)
    # -------------------------------------------------------------------------
    print("\n=== BENCHMARK 3: Asymmetric Bifurcated Pipe (16x16, Gamma>=70) ===", flush=True)
    bf_mesh = Q2Q1Mesh(16, 16, BoundingBox(0.0, 0.0, 2.0, 2.0))
    bf_solver = FastFluidSolver(bf_mesh, FluidProblem.BIFFURCATED_PIPE)
    bench3 = {}
    summary["bench3_bifurcated"] = {}

    for gkey, vae_obj, vmax, vmin in [
        ("gen1_base_vae", base_vae, base_max, base_min),
        ("gen2_cal_vae", cal_vae, cal_max, cal_min),
    ]:
        r = run_multiscale_optimization(bf_solver, vae_obj, vmax, vmin, OptConfig(
            num_epochs=301, lr=4e-3, alpha0=1.0, del_alpha=0.25, grad_clip_norm=0.2,
            constraint_type=ConstraintType.PERIMETER, desired_perimeter=70.0,
            sym_x_axis=False, sym_y_axis=False, snapshot_epochs=[300],
            print_every=300, nn_seed=FRESH_SEED,
        ))
        aud = audit_design_unified(
            bf_solver, FluidProblem.BIFFURCATED_PIPE, r["final"],
            is_full_tensor_pred=False, is_phys_eps_opt=False, sub_res=16,
            store_fields=False,
        )
        bench3[gkey] = aud
        summary["bench3_bifurcated"][gkey] = aud["metrics"]
        m = aud["metrics"]
        print(
            f"  [Bifurcated {gkey}] G={m['true_Gamma']:.1f} | J_e1={m['true_J_fixed_eps1']:.2f} "
            f"(err {m['rel_err_J_fixed_pct']:.2f}%) | Frob={m['cell_frob_med_pct']:.2f}% | Explicit J_pump={m['explicit_J_pump']:.1f}",
            flush=True,
        )

    # Gen 3 (from cache)
    fin_bf3 = viz_cache["case3"]["smooth_low_m"]["run"]["final"]
    aud_bf3 = audit_design_unified(
        bf_solver, FluidProblem.BIFFURCATED_PIPE, fin_bf3,
        is_full_tensor_pred=False, is_phys_eps_opt=False, sub_res=16,
        store_fields=True,
    )
    bench3["gen3_v2al"] = aud_bf3
    summary["bench3_bifurcated"]["gen3_v2al"] = aud_bf3["metrics"]
    m = aud_bf3["metrics"]
    print(
        f"  [Bifurcated gen3_v2al] G={m['true_Gamma']:.1f} | J_e1={m['true_J_fixed_eps1']:.2f} "
        f"(err {m['rel_err_J_fixed_pct']:.2f}%) | Frob={m['cell_frob_med_pct']:.2f}% | Explicit J_pump={m['explicit_J_pump']:.1f}",
        flush=True,
    )

    for gkey, use_phys in [("gen4a_sq_eps1", False), ("gen4b_sq_phys", True)]:
        eps_v = bf_mesh.elem_dx if use_phys else 1.0
        r = run_square_global_optimization(bf_solver, sq_ens, SquareGlobalOptConfig(
            mode="smooth_low_m", num_epochs=301, lr=4e-3, alpha0=1.0, del_alpha=0.35,
            constraint_type=ConstraintType.PERIMETER, desired_perimeter=70.0,
            sym_x_axis=False, sym_y_axis=False, snapshot_epochs=[300],
            re_init_j0_epoch=20, print_every=300, nn_seed=FRESH_SEED,
            cell_scale_eps=eps_v, use_open_fluid_gate=use_phys,
        ))
        aud = audit_design_unified(
            bf_solver, FluidProblem.BIFFURCATED_PIPE, r["final"],
            is_full_tensor_pred=True, is_phys_eps_opt=use_phys, sub_res=16,
            store_fields=True,
        )
        bench3[gkey] = aud
        summary["bench3_bifurcated"][gkey] = aud["metrics"]
        m = aud["metrics"]
        j_disp = m["true_J_fixed_phys"] if use_phys else m["true_J_fixed_eps1"]
        print(
            f"  [Bifurcated {gkey}] G={m['true_Gamma']:.1f} | J={j_disp:.2f} "
            f"(err {m['rel_err_J_fixed_pct']:.2f}%) | Frob={m['cell_frob_med_pct']:.2f}% | Explicit J_pump={m['explicit_J_pump']:.1f}",
            flush=True,
        )
    bf_solver.close()
    cache["bench3"] = bench3

    # -------------------------------------------------------------------------
    # BENCHMARK 4: Double Pipe (27x18, [0,3]x[0,2], eps=1/9, Vol=0.50 & Area=80)
    # -------------------------------------------------------------------------
    print("\n=== BENCHMARK 4: Double Pipe (27x18, Vol<=0.50 & Area>=80.0) ===", flush=True)
    dp_mesh = Q2Q1Mesh(27, 18, BoundingBox(0.0, 0.0, 3.0, 2.0))
    dp_solver = FastFluidSolver(dp_mesh, FluidProblem.DOUBLE_PIPE)
    bench4 = {"vol": {}, "per": {}}
    summary["bench4_double_pipe"] = {"vol": {}, "per": {}}

    # Gen 1 & Gen 2
    for gkey, vae_obj, vmax, vmin in [
        ("gen1_base_vae", base_vae, base_max, base_min),
        ("gen2_cal_vae", cal_vae, cal_max, cal_min),
    ]:
        rv = run_multiscale_optimization(dp_solver, vae_obj, vmax, vmin, OptConfig(
            num_epochs=301, lr=4e-3, alpha0=2.0, del_alpha=0.8, grad_clip_norm=0.2,
            constraint_type=ConstraintType.VOLUME, desired_vol_frac=0.50,
            sym_x_axis=True, sym_y_axis=True, snapshot_epochs=[300],
            print_every=300, nn_seed=FRESH_SEED,
        ))
        rp = run_multiscale_optimization(dp_solver, vae_obj, vmax, vmin, OptConfig(
            num_epochs=301, lr=4e-3, alpha0=1.5, del_alpha=0.25, grad_clip_norm=0.2,
            constraint_type=ConstraintType.PERIMETER, desired_perimeter=80.0,
            sym_x_axis=True, sym_y_axis=True, snapshot_epochs=[300],
            print_every=300, nn_seed=FRESH_SEED,
        ))
        for tag, r_obj in [("vol", rv), ("per", rp)]:
            aud = audit_design_unified(
                dp_solver, FluidProblem.DOUBLE_PIPE, r_obj["final"],
                is_full_tensor_pred=False, is_phys_eps_opt=False, sub_res=12,
                store_fields=False,
            )
            bench4[tag][gkey] = aud
            summary["bench4_double_pipe"][tag][gkey] = aud["metrics"]
            m = aud["metrics"]
            print(
                f"  [DoublePipe {tag} {gkey}] vf={m['true_fluid_vf']:.3f}, G={m['true_Gamma']:.1f} | "
                f"J_e1={m['true_J_fixed_eps1']:.2f} (err {m['rel_err_J_fixed_pct']:.2f}%) | "
                f"Frob={m['cell_frob_med_pct']:.2f}% | Explicit J_pump={m['explicit_J_pump']:.1f}",
                flush=True,
            )

    # Gen 3 (from cache)
    for tag, ck in [("vol", "smooth_low_m_vol"), ("per", "smooth_low_m_per")]:
        fin_dp3 = viz_cache["case4"][ck]["run"]["final"]
        aud = audit_design_unified(
            dp_solver, FluidProblem.DOUBLE_PIPE, fin_dp3,
            is_full_tensor_pred=False, is_phys_eps_opt=False, sub_res=12,
            store_fields=(tag == "per"),
        )
        bench4[tag]["gen3_v2al"] = aud
        summary["bench4_double_pipe"][tag]["gen3_v2al"] = aud["metrics"]
        m = aud["metrics"]
        print(
            f"  [DoublePipe {tag} gen3_v2al] vf={m['true_fluid_vf']:.3f}, G={m['true_Gamma']:.1f} | "
            f"J_e1={m['true_J_fixed_eps1']:.2f} (err {m['rel_err_J_fixed_pct']:.2f}%) | "
            f"Frob={m['cell_frob_med_pct']:.2f}% | Explicit J_pump={m['explicit_J_pump']:.1f}",
            flush=True,
        )

    # Gen 4a & Gen 4b
    for gkey, use_phys in [("gen4a_sq_eps1", False), ("gen4b_sq_phys", True)]:
        eps_v = dp_mesh.elem_dx if use_phys else 1.0
        rv = run_square_global_optimization(dp_solver, sq_ens, SquareGlobalOptConfig(
            mode="smooth_low_m", num_epochs=301, lr=4e-3, alpha0=2.0, del_alpha=0.8,
            constraint_type=ConstraintType.VOLUME, desired_vol_frac=0.50,
            sym_x_axis=True, sym_y_axis=True, snapshot_epochs=[300],
            re_init_j0_epoch=20, print_every=300, nn_seed=FRESH_SEED,
            cell_scale_eps=eps_v, use_open_fluid_gate=use_phys,
        ))
        rp = run_square_global_optimization(dp_solver, sq_ens, SquareGlobalOptConfig(
            mode="smooth_low_m", num_epochs=301, lr=4e-3, alpha0=1.5, del_alpha=0.35,
            constraint_type=ConstraintType.PERIMETER, desired_perimeter=80.0,
            sym_x_axis=True, sym_y_axis=True, snapshot_epochs=[300],
            re_init_j0_epoch=20, print_every=300, nn_seed=FRESH_SEED,
            cell_scale_eps=eps_v, use_open_fluid_gate=use_phys,
        ))
        for tag, r_obj in [("vol", rv), ("per", rp)]:
            aud = audit_design_unified(
                dp_solver, FluidProblem.DOUBLE_PIPE, r_obj["final"],
                is_full_tensor_pred=True, is_phys_eps_opt=use_phys, sub_res=12,
                store_fields=(tag == "per"),
            )
            bench4[tag][gkey] = aud
            summary["bench4_double_pipe"][tag][gkey] = aud["metrics"]
            m = aud["metrics"]
            j_disp = m["true_J_fixed_phys"] if use_phys else m["true_J_fixed_eps1"]
            print(
                f"  [DoublePipe {tag} {gkey}] vf={m['true_fluid_vf']:.3f}, G={m['true_Gamma']:.1f} | "
                f"J={j_disp:.2f} (err {m['rel_err_J_fixed_pct']:.2f}%) | "
                f"Frob={m['cell_frob_med_pct']:.2f}% | Explicit J_pump={m['explicit_J_pump']:.1f}",
                flush=True,
            )
    dp_solver.close()
    cache["bench4"] = bench4

    summary["total_compute_sec"] = float(time.time() - t_all)
    cache["summary"] = summary

    torch.save(cache, cache_path)
    out_json = os.path.join(res_dir, "square_global_spd_benchmarks_summary.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved full benchmark cache & summary ({out_json}) in {summary['total_compute_sec']:.1f}s!", flush=True)
    return cache


def rerun_gen4b_only(cache: dict, data_dir: str, res_dir: str, cache_path: str) -> dict:
    """Re-run ONLY Gen 4b (Physical eps^2 + exact C1 smoothstep open-fluid gate) across all 4 devices,
    preserving all cached Gen 0, Gen 1, Gen 2, Gen 3, and Gen 4a benchmark results."""
    t0 = time.time()
    FRESH_SEED = 2026
    sq_ens = load_square_global_spd(os.path.join(data_dir, "square_global_spd_al_final.pt"))
    summary = cache["summary"]

    print("\n=== TARGETED RE-RUN: Gen 4b (Physical eps^2 + Exact C1 Smoothstep Open Gate) ===", flush=True)

    # 1. Diffuser Pareto (15x15, eps=2/15, Gamma in {50, 60, 70, 80})
    df_mesh = Q2Q1Mesh(15, 15, BoundingBox(0.0, 0.0, 2.0, 2.0))
    df_solver = FastFluidSolver(df_mesh, FluidProblem.DIFFUSER)
    prev_sd = None
    for idx_f, tgt in enumerate([50.0, 60.0, 70.0, 80.0]):
        r = run_square_global_optimization(df_solver, sq_ens, SquareGlobalOptConfig(
            mode="smooth_low_m", num_epochs=301,
            lr=5e-3 if idx_f == 0 else 2.5e-3,
            alpha0=1.5 if idx_f == 0 else (2.5 if tgt <= 60.0 else 4.0),
            del_alpha=0.45 if tgt <= 60.0 else 1.80,
            constraint_type=ConstraintType.PERIMETER, desired_perimeter=tgt,
            sym_x_axis=True, sym_y_axis=False, snapshot_epochs=[300],
            re_init_j0_epoch=20 if idx_f == 0 else None,
            print_every=300, nn_seed=FRESH_SEED, init_state_dict=prev_sd,
            cell_scale_eps=df_mesh.elem_dx, use_open_fluid_gate=True,
        ))
        prev_sd = r["state_dict"]
        aud = audit_design_unified(
            df_solver, FluidProblem.DIFFUSER, r["final"],
            is_full_tensor_pred=True, is_phys_eps_opt=True, sub_res=20,
            store_fields=(tgt in [60.0, 80.0]),
        )
        cache["bench1"]["gen4b_sq_phys"][tgt] = aud
        summary["bench1_diffuser"]["gen4b_sq_phys"][f"g{int(tgt)}"] = aud["metrics"]
        m = aud["metrics"]
        print(
            f"  [Diffuser gen4b G={int(tgt)}] G_true={m['true_Gamma']:.1f} | "
            f"J_phys={m['true_J_fixed_phys']:.2f} (err {m['rel_err_J_fixed_pct']:.2f}%) | "
            f"Frob={m['cell_frob_med_pct']:.2f}% | Explicit J_pump={m['explicit_J_pump']:.1f} "
            f"(vel L2={m['hom_phys_vs_exp_vel_l2_pct']:.1f}%)",
            flush=True,
        )
    df_solver.close()

    # 2. Bent Pipe (20x60, eps=1/20, Vol=0.75 & Area=75.69)
    bp_mesh = Q2Q1Mesh(20, 60, BoundingBox(0.0, 0.0, 1.0, 3.0))
    bp_solver = FastFluidSolver(bp_mesh, FluidProblem.BENT_PIPE)
    rv = run_square_global_optimization(bp_solver, sq_ens, SquareGlobalOptConfig(
        mode="smooth_low_m", num_epochs=301, lr=4e-3, alpha0=2.0, del_alpha=1.0,
        constraint_type=ConstraintType.VOLUME, desired_vol_frac=0.75,
        sym_x_axis=True, sym_y_axis=False, max_radius=960.0, min_radius=8.0,
        snapshot_epochs=[300], re_init_j0_epoch=20, print_every=300, nn_seed=FRESH_SEED,
        cell_scale_eps=bp_mesh.elem_dx, use_open_fluid_gate=True,
    ))
    rp = run_square_global_optimization(bp_solver, sq_ens, SquareGlobalOptConfig(
        mode="smooth_low_m", num_epochs=301, lr=4e-3, alpha0=1.0, del_alpha=0.15,
        constraint_type=ConstraintType.PERIMETER, desired_perimeter=75.69,
        sym_x_axis=True, sym_y_axis=False, max_radius=960.0, min_radius=8.0,
        snapshot_epochs=[300], re_init_j0_epoch=20, print_every=300, nn_seed=FRESH_SEED,
        cell_scale_eps=bp_mesh.elem_dx, use_open_fluid_gate=True,
    ))
    for tag, r_obj in [("vol", rv), ("per", rp)]:
        aud = audit_design_unified(
            bp_solver, FluidProblem.BENT_PIPE, r_obj["final"],
            is_full_tensor_pred=True, is_phys_eps_opt=True, sub_res=10,
            store_fields=(tag == "per"),
        )
        cache["bench2"][tag]["gen4b_sq_phys"] = aud
        summary["bench2_bent_pipe"][tag]["gen4b_sq_phys"] = aud["metrics"]
        m = aud["metrics"]
        print(
            f"  [Bent {tag} gen4b] vf={m['true_fluid_vf']:.3f}, G={m['true_Gamma']:.1f} | "
            f"J_phys={m['true_J_fixed_phys']:.2f} (err {m['rel_err_J_fixed_pct']:.2f}%) | "
            f"Frob={m['cell_frob_med_pct']:.2f}% | Explicit J_pump={m['explicit_J_pump']:.1f}",
            flush=True,
        )
    bp_solver.close()

    # 3. Bifurcated Pipe (16x16, eps=2/16, Gamma=70)
    bf_mesh = Q2Q1Mesh(16, 16, BoundingBox(0.0, 0.0, 2.0, 2.0))
    bf_solver = FastFluidSolver(bf_mesh, FluidProblem.BIFFURCATED_PIPE)
    r_bf = run_square_global_optimization(bf_solver, sq_ens, SquareGlobalOptConfig(
        mode="smooth_low_m", num_epochs=301, lr=4e-3, alpha0=1.0, del_alpha=0.35,
        constraint_type=ConstraintType.PERIMETER, desired_perimeter=70.0,
        sym_x_axis=False, sym_y_axis=False, snapshot_epochs=[300],
        re_init_j0_epoch=20, print_every=300, nn_seed=FRESH_SEED,
        cell_scale_eps=bf_mesh.elem_dx, use_open_fluid_gate=True,
    ))
    aud_bf = audit_design_unified(
        bf_solver, FluidProblem.BIFFURCATED_PIPE, r_bf["final"],
        is_full_tensor_pred=True, is_phys_eps_opt=True, sub_res=16,
        store_fields=True,
    )
    cache["bench3"]["gen4b_sq_phys"] = aud_bf
    summary["bench3_bifurcated"]["gen4b_sq_phys"] = aud_bf["metrics"]
    m = aud_bf["metrics"]
    print(
        f"  [Bifurcated gen4b] G={m['true_Gamma']:.1f} | J_phys={m['true_J_fixed_phys']:.2f} "
        f"(err {m['rel_err_J_fixed_pct']:.2f}%) | Frob={m['cell_frob_med_pct']:.2f}% | Explicit J_pump={m['explicit_J_pump']:.1f}",
        flush=True,
    )
    bf_solver.close()

    # 4. Double Pipe (27x18, eps=1/9, Vol=0.50 & Area=80)
    dp_mesh = Q2Q1Mesh(27, 18, BoundingBox(0.0, 0.0, 3.0, 2.0))
    dp_solver = FastFluidSolver(dp_mesh, FluidProblem.DOUBLE_PIPE)
    r_dv = run_square_global_optimization(dp_solver, sq_ens, SquareGlobalOptConfig(
        mode="smooth_low_m", num_epochs=301, lr=4e-3, alpha0=2.0, del_alpha=0.8,
        constraint_type=ConstraintType.VOLUME, desired_vol_frac=0.50,
        sym_x_axis=True, sym_y_axis=True, snapshot_epochs=[300],
        re_init_j0_epoch=20, print_every=300, nn_seed=FRESH_SEED,
        cell_scale_eps=dp_mesh.elem_dx, use_open_fluid_gate=True,
    ))
    r_dp = run_square_global_optimization(dp_solver, sq_ens, SquareGlobalOptConfig(
        mode="smooth_low_m", num_epochs=301, lr=4e-3, alpha0=1.5, del_alpha=0.35,
        constraint_type=ConstraintType.PERIMETER, desired_perimeter=80.0,
        sym_x_axis=True, sym_y_axis=True, snapshot_epochs=[300],
        re_init_j0_epoch=20, print_every=300, nn_seed=FRESH_SEED,
        cell_scale_eps=dp_mesh.elem_dx, use_open_fluid_gate=True,
    ))
    for tag, r_obj in [("vol", r_dv), ("per", r_dp)]:
        aud = audit_design_unified(
            dp_solver, FluidProblem.DOUBLE_PIPE, r_obj["final"],
            is_full_tensor_pred=True, is_phys_eps_opt=True, sub_res=12,
            store_fields=(tag == "per"),
        )
        cache["bench4"][tag]["gen4b_sq_phys"] = aud
        summary["bench4_double_pipe"][tag]["gen4b_sq_phys"] = aud["metrics"]
        m = aud["metrics"]
        print(
            f"  [DoublePipe {tag} gen4b] vf={m['true_fluid_vf']:.3f}, G={m['true_Gamma']:.1f} | "
            f"J_phys={m['true_J_fixed_phys']:.2f} (err {m['rel_err_J_fixed_pct']:.2f}%) | "
            f"Frob={m['cell_frob_med_pct']:.2f}% | Explicit J_pump={m['explicit_J_pump']:.1f}",
            flush=True,
        )
    dp_solver.close()

    cache["summary"] = summary
    torch.save(cache, cache_path)
    out_json = os.path.join(res_dir, "square_global_spd_benchmarks_summary.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nUpdated Gen 4b cache & summary in {time.time() - t0:.1f}s!", flush=True)
    return cache


# =============================================================================
# 3. PHASE B: RENDER 4 PUBLICATION-QUALITY COMPARISON FIGURES
# =============================================================================

GEN_COLORS = {
    "gen1_base_vae": "#7F8C8D",
    "gen2_cal_vae": "#E67E22",
    "gen3_v2al": "#2980B9",
    "oracle_rot": "#8E44AD",
    "gen4a_sq_eps1": "#16A085",
    "gen4b_sq_phys": "#C0392B",
}

GEN_SHORT = {
    "gen1_base_vae": "Gen 1: Base 2D VAE",
    "gen2_cal_vae": "Gen 2: Cal. 2D VAE",
    "gen3_v2al": "Gen 3: v2-AL (Local)",
    "gen4a_sq_eps1": "Gen 4a: Sq-SPD (eps=1)",
    "gen4b_sq_phys": "Gen 4b: Sq-SPD (Phys)",
}


def _plot_explicit_panel(ax, exp_dict, problem, title, add_cbar=True, vmax=None):
    """Render clean explicit Stokes speed + streamlines + solid mask."""
    u = exp_dict["u"].astype(np.float64)
    v = exp_dict["v"].astype(np.float64)
    umag = exp_dict["U_mag"].astype(np.float64)
    fmask = exp_dict["fluid_mask"]
    lx, ly = exp_dict["lx"], exp_dict["ly"]
    ny, nx = fmask.shape

    # Mask solid interior so streamlines stay crisp inside pores
    node_fluid = np.zeros((ny + 1, nx + 1), dtype=bool)
    node_fluid[:-1, :-1] |= (fmask == 1)
    node_fluid[:-1, 1:] |= (fmask == 1)
    node_fluid[1:, :-1] |= (fmask == 1)
    node_fluid[1:, 1:] |= (fmask == 1)
    u_plot = np.where(node_fluid, u, np.nan)
    v_plot = np.where(node_fluid, v, np.nan)
    umag_plot = np.where(node_fluid, umag, np.nan)

    if vmax is None:
        vmax = max(float(np.nanpercentile(umag_plot, 99.5)), 0.5)
    im = ax.imshow(
        umag_plot, origin="lower", extent=[0, lx, 0, ly], cmap="turbo",
        vmin=0.0, vmax=vmax, aspect="equal", interpolation="bilinear",
    )
    # Overlay solid obstacles cleanly in dark slate
    solid_rgba = np.zeros((ny, nx, 4), dtype=np.float32)
    solid_rgba[fmask == 0] = [0.16, 0.19, 0.24, 1.0]
    ax.imshow(solid_rgba, origin="lower", extent=[0, lx, 0, ly], aspect="equal", interpolation="nearest", zorder=3)

    xs = np.linspace(0, lx, nx + 1)
    ys = np.linspace(0, ly, ny + 1)
    u_s = np.nan_to_num(u_plot, nan=0.0)
    v_s = np.nan_to_num(v_plot, nan=0.0)
    ax.streamplot(xs, ys, u_s, v_s, color="white", linewidth=0.55, density=1.15, arrowsize=0.65, zorder=4)
    draw_io_ports(ax, problem, lx, ly)

    ax.set_xlim(0, lx)
    ax.set_ylim(0, ly)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=8.4, pad=4)

    if add_cbar:
        div = make_axes_locatable(ax)
        cax = div.append_axes("right", size="4.5%", pad=0.05)
        cb = plt.colorbar(im, cax=cax)
        cb.ax.tick_params(labelsize=6.8)
        cb.set_label("|u|", fontsize=7.5)
    return im


def render_fig1_surrogate_audit(cache: dict, train_sum: dict, data_dir: str, fig_dir: str):
    """Fig 1: Unit-Cell Rotated Full-Tensor Surrogate & D4 Audit across All 4 Generations."""
    dtst = dict(np.load(os.path.join(data_dir, "dataset_square_global_test_500.npz"), allow_pickle=True))
    sq_ens = load_square_global_spd(os.path.join(data_dir, "square_global_spd_al_final.pt"))
    with torch.no_grad():
        t_sp = torch.tensor(dtst["shape_params"], dtype=torch.float64)
        t_th = torch.tensor(dtst["theta"], dtype=torch.float64)
        p00, p11, p01, _, _, _ = sq_ens(t_sp[:, 0], t_sp[:, 1], t_sp[:, 2], t_sp[:, 3], t_sp[:, 4], t_sp[:, 5], t_th)
        p00, p11, p01 = p00.numpy(), p11.numpy(), p01.numpy()

    fig = plt.figure(figsize=(15.5, 9.6), dpi=220)
    gs = GridSpec(2, 3, height_ratios=[1.0, 1.05], width_ratios=[1.15, 1.05, 1.05], wspace=0.32, hspace=0.36)

    # Panel (a): 4-Generation Rotated Unit-Cell Error Progression (Med & P90, log y)
    ax_a = fig.add_subplot(gs[0, 0])
    gen_labels = [
        "Gen 1\nBase VAE\n(Manifold)",
        "Gen 2\nCal. VAE\n(Manifold)",
        "Gen 3\nv2-AL\n(Local)",
        "Oracle\nExact th=0\n(Ceiling)",
        "Gen 4\nSq-SPD\n(AL Final)",
    ]
    u500 = train_sum["unseen_500_rotated_audit"]
    vman = train_sum["vae_on_manifold_rotated_audit"]
    meds = [
        vman["gen1_baseline_2d_vae"]["frob_med_pct"],
        vman["gen2_calibrated_2d_vae"]["frob_med_pct"],
        u500["gen3_geom_resnet_v2al_rot_approx"]["frob_med_pct"],
        u500["oracle_exact_theta0_fea_rot_approx"]["frob_med_pct"],
        u500["gen4_square_global_spd_al_final"]["frob_med_pct"],
    ]
    p90s = [
        vman["gen1_baseline_2d_vae"]["frob_p90_pct"],
        vman["gen2_calibrated_2d_vae"]["frob_p90_pct"],
        u500["gen3_geom_resnet_v2al_rot_approx"]["frob_p90_pct"],
        u500["oracle_exact_theta0_fea_rot_approx"]["frob_p90_pct"],
        u500["gen4_square_global_spd_al_final"]["frob_p90_pct"],
    ]
    cols = [GEN_COLORS["gen1_base_vae"], GEN_COLORS["gen2_cal_vae"], GEN_COLORS["gen3_v2al"],
            GEN_COLORS["oracle_rot"], GEN_COLORS["gen4a_sq_eps1"]]
    x = np.arange(len(gen_labels))
    w = 0.36
    b1 = ax_a.bar(x - w / 2, meds, w, color=cols, edgecolor="black", linewidth=0.7, label="Median Frob Err (%)")
    b2 = ax_a.bar(x + w / 2, p90s, w, color=cols, alpha=0.42, edgecolor="black", linewidth=0.7, hatch="//", label="P90 Frob Err (%)")
    ax_a.set_yscale("log")
    ax_a.set_ylim(0.2, 110.0)
    ax_a.axhline(u500["oracle_exact_theta0_fea_rot_approx"]["frob_med_pct"], color=GEN_COLORS["oracle_rot"],
                 linestyle="--", linewidth=1.0, alpha=0.75)
    for bar, val in zip(b1, meds):
        ax_a.text(bar.get_x() + bar.get_width() / 2, val * 1.15, f"{val:.2f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    for bar, val in zip(b2, p90s):
        ax_a.text(bar.get_x() + bar.get_width() / 2, val * 1.12, f"{val:.1f}%", ha="center", va="bottom", fontsize=6.6)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(gen_labels, fontsize=7.4)
    ax_a.set_ylabel("2x2 Full-Tensor Frobenius Error (%)")
    ax_a.set_title("(a) Rotated Unit-Cell Error Across 4 Generations", fontweight="bold")
    ax_a.legend(loc="upper right", frameon=True, fontsize=7.2)
    ax_a.grid(True, axis="y", alpha=0.25)

    # Panel (b): Unseen 500 Rotated Breakdown by Shape Family (v2-AL vs Oracle vs Sq-SPD)
    ax_b = fig.add_subplot(gs[0, 1])
    sub_keys = ["m2_blade", "m2_general", "m4_smooth", "m6_smooth", "general_6d"]
    sub_lbls = ["m=2\nBlades", "m=2\nGeneral", "m=4\nSmooth", "m=6\nSmooth", "General\n6D"]
    x2 = np.arange(len(sub_keys))
    w2 = 0.25
    v2_m = [u500["gen3_geom_resnet_v2al_rot_approx"]["by_subset"][k]["frob_med_pct"] for k in sub_keys]
    or_m = [u500["oracle_exact_theta0_fea_rot_approx"]["by_subset"][k]["frob_med_pct"] for k in sub_keys]
    sq_m = [u500["gen4_square_global_spd_al_final"]["by_subset"][k]["frob_med_pct"] for k in sub_keys]
    ax_b.bar(x2 - w2, v2_m, w2, color=GEN_COLORS["gen3_v2al"], edgecolor="black", lw=0.6, label="Gen 3: v2-AL (Local)")
    ax_b.bar(x2, or_m, w2, color=GEN_COLORS["oracle_rot"], edgecolor="black", lw=0.6, label="Oracle Exact th=0 + Rot")
    ax_b.bar(x2 + w2, sq_m, w2, color=GEN_COLORS["gen4a_sq_eps1"], edgecolor="black", lw=0.6, label="Gen 4: Square-Global SPD")
    for i, val in enumerate(sq_m):
        ax_b.text(x2[i] + w2 + 0.03, val + 0.16, f"{val:.2f}%", ha="left", va="bottom", fontsize=6.4, fontweight="bold", color="#0E6251")
    ax_b.set_xticks(x2)
    ax_b.set_xticklabels(sub_lbls, fontsize=7.6)
    ax_b.set_xlim(-0.5, len(sub_keys) - 0.15)
    ax_b.set_ylabel("Median 2x2 Tensor Frob Error (%)")
    ax_b.set_ylim(0, max(v2_m) * 1.28)
    ax_b.set_title("(b) Unseen 500 Rotated Subset Breakdown", fontweight="bold")
    ax_b.legend(loc="upper right", frameon=True, fontsize=7.0)
    ax_b.grid(True, axis="y", alpha=0.25)

    # Panel (c): Parity Plot of Off-Diagonal Correlation rho & Log-Diagonals
    ax_c = fig.add_subplot(gs[0, 2])
    t00, t11, t01 = dtst["c00"], dtst["c11"], dtst["c01"]
    rho_t = t01 / np.sqrt(t00 * t11)
    rho_p = p01 / np.sqrt(p00 * p11)
    ax_c.scatter(rho_t, rho_p, s=11, alpha=0.65, color=GEN_COLORS["gen4a_sq_eps1"], edgecolors="none", label="Square-Global SPD-AL")
    # Also show v2-AL rho predictions in background!
    v2_ens = load_geom_resnet(os.path.join(data_dir, "geom_resnet_v2_al_final.pt"))
    with torch.no_grad():
        v00_u, v11_u, _, _, _ = v2_ens(t_sp[:, 0], t_sp[:, 1], t_sp[:, 2], t_sp[:, 3], t_sp[:, 4], t_sp[:, 5])
    cs, sn = np.cos(dtst["theta"]), np.sin(dtst["theta"])
    vr00 = v00_u.numpy() * cs**2 + v11_u.numpy() * sn**2
    vr11 = v11_u.numpy() * cs**2 + v00_u.numpy() * sn**2
    vr01 = (v00_u.numpy() - v11_u.numpy()) * cs * sn
    rho_v2 = vr01 / np.sqrt(vr00 * vr11)
    ax_c.scatter(rho_t, rho_v2, s=8, alpha=0.30, color=GEN_COLORS["gen3_v2al"], marker="x", label="Gen 3: v2-AL (Rot-Approx)")
    lim = max(np.max(np.abs(rho_t)), 0.5) * 1.08
    ax_c.plot([-lim, lim], [-lim, lim], "k--", lw=1.0)
    ax_c.set_xlim(-lim, lim)
    ax_c.set_ylim(-lim, lim)
    ax_c.set_xlabel(r"True $150\times 150$ FEA $\rho = C_{01}/\sqrt{C_{00}C_{11}}$")
    ax_c.set_ylabel(r"Predicted $\hat{\rho}$")
    m4 = u500["gen4_square_global_spd_al_final"]
    ax_c.set_title(
        f"(c) Off-Diagonal Coupling Parity (R2={m4['r2_rho']:.4f})\n"
        f"SPD Viol=0 | D4 Equiv={m4['d4_equivariance_med_pct']:.3f}% | Log-R2={m4['log_r2_c00']:.4f}",
        fontweight="bold", fontsize=8.4,
    )
    ax_c.legend(loc="upper left", frameon=True, fontsize=7.0)
    ax_c.grid(True, alpha=0.25)

    # Panels (d) & (e): Continuous theta in [0, 90 deg] sweeps for m2_blade and m4_blade
    ang = cache["bench0"]["angles_deg"]
    for idx, skey in enumerate(["m2_blade", "m4_blade"]):
        sd = cache["bench0"]["shapes"][skey]
        ax_t = fig.add_subplot(gs[1, idx])
        ax_t.plot(ang, sd["true"]["c00"], "ko", ms=4.2, label="150x150 FEA C00")
        ax_t.plot(ang, sd["true"]["c11"], "ks", ms=4.0, mfc="white", label="150x150 FEA C11")
        ax_t.plot(ang, sd["true"]["c01"], "k^", ms=4.2, mfc="#CCCCCC", label="150x150 FEA C01")

        ax_t.plot(ang, sd["v2al"]["c00"], "--", color=GEN_COLORS["gen3_v2al"], lw=1.5, label="v2-AL Rot C00/C11/C01")
        ax_t.plot(ang, sd["v2al"]["c11"], "--", color=GEN_COLORS["gen3_v2al"], lw=1.5)
        ax_t.plot(ang, sd["v2al"]["c01"], "--", color=GEN_COLORS["gen3_v2al"], lw=1.5)

        ax_t.plot(ang, sd["sqglobal"]["c00"], "-", color=GEN_COLORS["gen4a_sq_eps1"], lw=2.0, label="Sq-Global SPD C00/C11/C01")
        ax_t.plot(ang, sd["sqglobal"]["c11"], "-", color=GEN_COLORS["gen4a_sq_eps1"], lw=2.0)
        ax_t.plot(ang, sd["sqglobal"]["c01"], "-", color=GEN_COLORS["gen4a_sq_eps1"], lw=2.0)

        ax_t.axhline(0.0, color="gray", lw=0.6, alpha=0.6)
        ax_t.set_xlim(0, 90)
        ax_t.set_xticks([0, 15, 30, 45, 60, 75, 90])
        ax_t.set_xlabel(r"Obstacle Rotation Angle $\theta$ (deg)")
        ax_t.set_ylabel("Fixed-Lattice Permeability Component")
        p_lbl = "(d)" if idx == 0 else "(e)"
        ax_t.set_title(f"{p_lbl} {sd['label']}", fontweight="bold", fontsize=8.8)
        ax_t.legend(loc="best", frameon=True, fontsize=6.6, ncol=2)
        ax_t.grid(True, alpha=0.25)

    # Panel (f): Tensor Frobenius Error vs theta for BOTH blades
    ax_f = fig.add_subplot(gs[1, 2])
    s1 = cache["bench0"]["shapes"]["m2_blade"]
    s2 = cache["bench0"]["shapes"]["m4_blade"]
    ax_f.plot(ang, s1["v2al"]["frob_pct"], "--o", color=GEN_COLORS["gen3_v2al"], ms=3.8, lw=1.7,
              label=f"v2-AL m=2 Blade (max {np.max(s1['v2al']['frob_pct']):.1f}%)")
    ax_f.plot(ang, s2["v2al"]["frob_pct"], "--s", color="#5DADE2", ms=3.8, lw=1.7,
              label=f"v2-AL m=4 Vane (max {np.max(s2['v2al']['frob_pct']):.1f}%)")
    ax_f.plot(ang, s1["sqglobal"]["frob_pct"], "-o", color=GEN_COLORS["gen4a_sq_eps1"], ms=3.8, lw=2.1,
              label=f"Sq-SPD m=2 Blade (max {np.max(s1['sqglobal']['frob_pct']):.2f}%)")
    ax_f.plot(ang, s2["sqglobal"]["frob_pct"], "-s", color=GEN_COLORS["gen4b_sq_phys"], ms=3.8, lw=2.1,
              label=f"Sq-SPD m=4 Vane (max {np.max(s2['sqglobal']['frob_pct']):.2f}%)")
    ax_f.axvline(45.0, color="gray", linestyle=":", lw=1.0)
    ax_f.set_xlim(0, 90)
    ax_f.set_ylim(-2.0, 64.0)
    ax_f.set_xticks([0, 15, 30, 45, 60, 75, 90])
    ax_f.set_xlabel(r"Obstacle Rotation Angle $\theta$ (deg)")
    ax_f.set_ylabel("2x2 Full-Tensor Frobenius Error (%)")
    ax_f.set_title("(f) Fixed-Lattice Rotation Error vs Angle", fontweight="bold")
    ax_f.legend(loc="upper right", frameon=True, fontsize=6.9)
    ax_f.grid(True, alpha=0.25)

    fig.suptitle(
        "Fixed-Lattice Full-SPD-Tensor Geom-ResNet (Square-Global SPD): Rotated Unit-Cell & D4 Symmetry Audit",
        fontsize=12.5, fontweight="bold", y=0.985,
    )
    out = os.path.join(fig_dir, "fig_sqglobal_01_surrogate_and_d4_audit.png")
    fig.savefig(out, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    print(f"  Rendered {out}", flush=True)


def render_fig2_diffuser_pareto(cache: dict, fig_dir: str):
    """Fig 2: Diffuser Pareto Frontier (Fixed-Lattice FEA + 300x300 Explicit Stokes) & Gamma=60 Flow Comparison."""
    b1 = cache["bench1"]
    tgts = [50.0, 60.0, 70.0, 80.0]

    fig = plt.figure(figsize=(15.6, 11.2), dpi=220)
    gs_top = fig.add_gridspec(1, 3, top=0.92, bottom=0.61, left=0.06, right=0.97, wspace=0.28)
    gs_bot = fig.add_gridspec(2, 4, top=0.52, bottom=0.04, left=0.04, right=0.96, wspace=0.26, hspace=0.20)

    # (a) Unscaled Fixed-Lattice FEA Pareto (J_true_fixed_eps1 vs Gamma_true)
    ax_a = fig.add_subplot(gs_top[0, 0])
    for gkey, mk in [("gen1_base_vae", "s"), ("gen2_cal_vae", "^"), ("gen3_v2al", "D"), ("gen4a_sq_eps1", "o")]:
        xs = [b1[gkey][t]["metrics"]["true_Gamma"] for t in tgts]
        ys = [b1[gkey][t]["metrics"]["true_J_fixed_eps1"] for t in tgts]
        ax_a.plot(xs, ys, f"-{mk}", color=GEN_COLORS[gkey], lw=2.0, ms=5.5, label=GEN_SHORT[gkey])
    ax_a.set_xlabel(r"True Audited Contact Area $\Gamma$")
    ax_a.set_ylabel(r"True Fixed-Lattice $J_{\mathrm{hom}}(\varepsilon=1)$")
    ax_a.set_title("(a) Unscaled Fixed-Lattice Pareto (eps=1)", fontweight="bold")
    ax_a.legend(loc="upper left", frameon=True, fontsize=7.2)
    ax_a.grid(True, alpha=0.25)

    # (b) TRUE Full-Scale 300x300 Explicit Stokes Pumping Power Pareto (ALL 5 METHODS!)
    ax_b = fig.add_subplot(gs_top[0, 1])
    for gkey, mk in [("gen1_base_vae", "s"), ("gen2_cal_vae", "^"), ("gen3_v2al", "D"),
                     ("gen4a_sq_eps1", "o"), ("gen4b_sq_phys", "*")]:
        xs = [b1[gkey][t]["metrics"]["true_Gamma"] for t in tgts]
        ys = [b1[gkey][t]["metrics"]["explicit_J_pump"] for t in tgts]
        msz = 8.0 if gkey == "gen4b_sq_phys" else 5.2
        ax_b.plot(xs, ys, f"-{mk}", color=GEN_COLORS[gkey], lw=2.2 if gkey == "gen4b_sq_phys" else 1.7,
                  ms=msz, label=GEN_SHORT[gkey])
    ax_b.set_yscale("log")
    ax_b.set_xlabel(r"True Audited Contact Area $\Gamma$")
    ax_b.set_ylabel(r"300x300 Explicit Stokes $J_{\mathrm{pump}}$ (log)")
    ax_b.set_title("(b) True 300x300 Explicit Stokes Pareto", fontweight="bold")
    ax_b.legend(loc="best", frameon=True, fontsize=7.0)
    ax_b.grid(True, which="both", alpha=0.22)

    # (c) Fixed-Lattice Cell Tensor Error & Macro J Error across Diffuser Pareto (mean over 4 targets)
    ax_c = fig.add_subplot(gs_top[0, 2])
    gkeys = ["gen1_base_vae", "gen2_cal_vae", "gen3_v2al", "gen4a_sq_eps1", "gen4b_sq_phys"]
    short_x = ["Gen 1\nBase VAE", "Gen 2\nCal. VAE", "Gen 3\nv2-AL", "Gen 4a\nSq (e=1)", "Gen 4b\nSq (Phys)"]
    frob_avg = [np.mean([b1[g][t]["metrics"]["cell_frob_med_pct"] for t in tgts]) for g in gkeys]
    jerr_avg = [np.mean([b1[g][t]["metrics"]["rel_err_J_fixed_pct"] for t in tgts]) for g in gkeys]
    x = np.arange(len(gkeys))
    w = 0.36
    c_list = [GEN_COLORS[g] for g in gkeys]
    b_f = ax_c.bar(x - w / 2, frob_avg, w, color=c_list, edgecolor="black", lw=0.6, label="Cell Frob Med (%)")
    b_j = ax_c.bar(x + w / 2, jerr_avg, w, color=c_list, alpha=0.45, edgecolor="black", lw=0.6, hatch="//", label="Macro J Err (%)")
    ax_c.set_yscale("log")
    ax_c.set_ylim(0.1, max(max(frob_avg), max(jerr_avg)) * 5.0)
    for bar, v in zip(b_f, frob_avg):
        ax_c.text(bar.get_x() + bar.get_width() / 2, v * 1.15, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.6, fontweight="bold")
    for bar, v in zip(b_j, jerr_avg):
        lbl_j = f"{v:.2f}%" if v < 1.0 else f"{v:.1f}%"
        ax_c.text(bar.get_x() + bar.get_width() / 2, v * 1.15, lbl_j, ha="center", va="bottom", fontsize=6.3)
    ax_c.set_xticks(x)
    ax_c.set_xticklabels(short_x, fontsize=7.3)
    ax_c.set_ylabel("Error vs Fixed-Lattice 150x150 FEA (%)")
    ax_c.set_title("(c) Diffuser Surrogate Fidelity (4-Target Avg)", fontweight="bold")
    ax_c.legend(loc="upper right", frameon=True, fontsize=7.0)
    ax_c.grid(True, axis="y", alpha=0.25)

    # Bottom 2x4 Grid: Visual comparison at Gamma = 60 across 4 generations
    show_gens = ["gen2_cal_vae", "gen3_v2al", "gen4a_sq_eps1", "gen4b_sq_phys"]
    vmax_shared = max(float(np.percentile(b1[g][60.0]["explicit"]["U_mag"], 99.5)) for g in show_gens)
    for col_i, gkey in enumerate(show_gens):
        aud = b1[gkey][60.0]
        m = aud["metrics"]
        ax_geo = fig.add_subplot(gs_bot[0, col_i])
        draw_multiscale_design_on_ax(ax_geo, aud["shape_params_6"], aud["theta"], 15, 15, linewidth=0.22)
        ax_geo.set_title(
            f"{GEN_SHORT[gkey]}\n"
            f"G={m['true_Gamma']:.1f} | Frob={m['cell_frob_med_pct']:.2f}% | J err={m['rel_err_J_fixed_pct']:.2f}%",
            fontsize=8.2, fontweight="bold", color=GEN_COLORS[gkey] if gkey.startswith("gen4") else "black",
        )

        ax_st = fig.add_subplot(gs_bot[1, col_i])
        _plot_explicit_panel(
            ax_st, aud["explicit"], FluidProblem.DIFFUSER,
            f"300x300 Explicit: J_pump={m['explicit_J_pump']:.1f}\n(Hom-vs-Exp vel L2={m['hom_phys_vs_exp_vel_l2_pct']:.1f}%)",
            add_cbar=(col_i == 3), vmax=vmax_shared,
        )

    fig.suptitle(
        "Diffuser Benchmark (15x15): Multi-Generation Pareto Frontiers & 300x300 Explicit Stokes Verification (Gamma=60)\n"
        "Note: Gen 1/2 use unconstrained high-lobe spiny stars (m_eff<=22); Gen 3, 4a, 4b share smooth manufacturable low-m shapes (m_eff in {2,4,6}).",
        fontsize=11.0, fontweight="bold", y=0.985,
    )
    out = os.path.join(fig_dir, "fig_sqglobal_02_diffuser_pareto_and_explicit.png")
    fig.savefig(out, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    print(f"  Rendered {out}", flush=True)


def render_fig3_macro_devices(cache: dict, fig_dir: str):
    """Fig 3: Multi-Device Comparison (Bent Pipe Area, Bifurcated Pipe, Double Pipe Area) — Gen 3 vs Gen 4a vs Gen 4b."""
    fig = plt.figure(figsize=(16.4, 12.2), dpi=220)
    gs_left = fig.add_gridspec(3, 3, left=0.04, right=0.50, top=0.92, bottom=0.05, wspace=0.22, hspace=0.36)
    gs_right = fig.add_gridspec(3, 2, left=0.58, right=0.98, top=0.92, bottom=0.05, wspace=0.38, hspace=0.36)

    devices = [
        ("Bent Pipe (20x60, Gamma>=75.69)", cache["bench2"]["per"], FluidProblem.BENT_PIPE, 20, 60),
        ("Bifurcated Pipe (16x16, Gamma>=70)", cache["bench3"], FluidProblem.BIFFURCATED_PIPE, 16, 16),
        ("Double Pipe (27x18, Gamma>=80)", cache["bench4"]["per"], FluidProblem.DOUBLE_PIPE, 27, 18),
    ]
    show_3 = ["gen3_v2al", "gen4a_sq_eps1", "gen4b_sq_phys"]
    all_5 = ["gen1_base_vae", "gen2_cal_vae", "gen3_v2al", "gen4a_sq_eps1", "gen4b_sq_phys"]
    x5 = np.arange(5)
    lbl5 = ["G1\nBase", "G2\nCal.", "G3\nv2-AL", "G4a\ne=1", "G4b\nPhys"]

    for r_idx, (dev_title, dev_dict, prob, nx_m, ny_m) in enumerate(devices):
        vmax_d = max(float(np.percentile(dev_dict[g]["explicit"]["U_mag"], 99.5)) for g in show_3)
        for c_idx, gkey in enumerate(show_3):
            ax_e = fig.add_subplot(gs_left[r_idx, c_idx])
            aud = dev_dict[gkey]
            m = aud["metrics"]
            _plot_explicit_panel(
                ax_e, aud["explicit"], prob,
                f"{GEN_SHORT[gkey]}\nJ_pump={m['explicit_J_pump']:.1f} | G={m['true_Gamma']:.1f}",
                add_cbar=(c_idx == 2), vmax=vmax_d,
            )
            if c_idx == 0:
                ax_e.set_ylabel(dev_title, fontsize=8.4, fontweight="bold", labelpad=6)

        # Col 0 of gs_right: Explicit Stokes J_pump across all 5 generations
        ax_jp = fig.add_subplot(gs_right[r_idx, 0])
        jps = [dev_dict[g]["metrics"]["explicit_J_pump"] for g in all_5]
        cs = [GEN_COLORS[g] for g in all_5]
        bars = ax_jp.bar(x5, jps, 0.62, color=cs, edgecolor="black", lw=0.65)
        ax_jp.set_yscale("log")
        ax_jp.set_ylim(min(jps) * 0.45, max(jps) * 3.2)
        for b, v in zip(bars, jps):
            ax_jp.text(b.get_x() + b.get_width() / 2, v * 1.15, f"{v:.1f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
        ax_jp.set_xticks(x5)
        ax_jp.set_xticklabels(lbl5, fontsize=7.3)
        ax_jp.set_ylabel("Explicit J_pump (log)")
        if r_idx == 0:
            ax_jp.set_title("Full-Scale Explicit Pumping Power", fontweight="bold")
        ax_jp.grid(True, axis="y", alpha=0.25)

        # Col 1 of gs_right: Fixed-Lattice Surrogate Error (Cell Frob Med % & Macro J Error %)
        ax_er = fig.add_subplot(gs_right[r_idx, 1])
        f_errs = [dev_dict[g]["metrics"]["cell_frob_med_pct"] for g in all_5]
        j_errs = [dev_dict[g]["metrics"]["rel_err_J_fixed_pct"] for g in all_5]
        # Floor tiny near-zero bar heights at 0.02% for clean log rendering while annotating exact values!
        f_plot = [max(v, 0.02) for v in f_errs]
        j_plot = [max(v, 0.02) for v in j_errs]
        w = 0.36
        bf = ax_er.bar(x5 - w / 2, f_plot, w, color=cs, edgecolor="black", lw=0.6, label="Cell Frob Med (%)")
        bj = ax_er.bar(x5 + w / 2, j_plot, w, color=cs, alpha=0.42, edgecolor="black", lw=0.6, hatch="//", label="Macro J Err (%)")
        ax_er.set_yscale("log")
        ax_er.set_ylim(0.01, max(max(f_plot), max(j_plot)) * 6.5)
        for b, vp, vr in zip(bf, f_plot, f_errs):
            txt = f"{vr:.2f}" if vr < 0.1 else f"{vr:.1f}"
            ax_er.text(b.get_x() + b.get_width() / 2, vp * 1.18, txt, ha="center", va="bottom", fontsize=6.4, fontweight="bold")
        for b, vp, vr in zip(bj, j_plot, j_errs):
            txt = f"{vr:.2f}" if vr < 0.1 else f"{vr:.1f}"
            ax_er.text(b.get_x() + b.get_width() / 2, vp * 1.18, txt, ha="center", va="bottom", fontsize=6.2)
        ax_er.set_xticks(x5)
        ax_er.set_xticklabels(lbl5, fontsize=7.3)
        ax_er.set_ylabel("Fixed-Lattice Audit Error (%)")
        if r_idx == 0:
            ax_er.set_title("Fixed-Lattice 150x150 Audit Error", fontweight="bold")
            ax_er.legend(loc="upper right", frameon=True, fontsize=6.8)
        ax_er.grid(True, axis="y", alpha=0.25)

    fig.suptitle(
        "Macro-Device Benchmarks: Explicit-Stokes Flow Fields & Fixed-Lattice Fidelity Across Bent, Bifurcated, and Double Pipes",
        fontsize=12.5, fontweight="bold", y=0.98,
    )
    out = os.path.join(fig_dir, "fig_sqglobal_03_bent_bifurc_dblpipe_comparison.png")
    fig.savefig(out, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    print(f"  Rendered {out}", flush=True)


def render_fig4_scorecard(cache: dict, train_sum: dict, fig_dir: str):
    """Fig 4: Executive 4-Generation Evolutionary Scorecard across ALL 7 Macro Tasks."""
    tasks = [
        ("Diffuser\nG=60", cache["bench1"], lambda d, g: d[g][60.0]["metrics"]),
        ("Diffuser\nG=80", cache["bench1"], lambda d, g: d[g][80.0]["metrics"]),
        ("Bent Pipe\nVol=0.75", cache["bench2"]["vol"], lambda d, g: d[g]["metrics"]),
        ("Bent Pipe\nG=75.69", cache["bench2"]["per"], lambda d, g: d[g]["metrics"]),
        ("Bifurc.\nG=70", cache["bench3"], lambda d, g: d[g]["metrics"]),
        ("Dbl Pipe\nVol=0.50", cache["bench4"]["vol"], lambda d, g: d[g]["metrics"]),
        ("Dbl Pipe\nG=80", cache["bench4"]["per"], lambda d, g: d[g]["metrics"]),
    ]
    gkeys = ["gen1_base_vae", "gen2_cal_vae", "gen3_v2al", "gen4a_sq_eps1", "gen4b_sq_phys"]
    t_names = [t[0] for t in tasks]

    fig = plt.figure(figsize=(16.4, 9.8), dpi=220)
    gs = GridSpec(2, 2, height_ratios=[1.05, 1.0], width_ratios=[1.0, 1.12], wspace=0.24, hspace=0.38)

    # Panel (a): Explicit Stokes J_pump normalized to Gen 3 (v2-AL = 100%) across all 7 tasks!
    ax_a = fig.add_subplot(gs[0, 0])
    x = np.arange(len(tasks))
    w = 0.155
    all_a = []
    for i, g in enumerate(gkeys):
        vals = []
        for _, dct, getter in tasks:
            ref = getter(dct, "gen3_v2al")["explicit_J_pump"]
            vals.append(100.0 * getter(dct, g)["explicit_J_pump"] / max(ref, 1e-12))
        all_a.extend(vals)
        ax_a.bar(x + (i - 2) * w, vals, w, color=GEN_COLORS[g], edgecolor="black", lw=0.5, label=GEN_SHORT[g])
    ax_a.axhline(100.0, color="black", linestyle="--", lw=1.0, alpha=0.7)
    ax_a.set_yscale("log")
    ax_a.set_ylim(min(all_a) * 0.5, max(all_a) * 8.0)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(t_names, fontsize=7.4)
    ax_a.set_ylabel("Explicit J_pump (% of Gen 3 v2-AL, lower=better)")
    ax_a.set_title("(a) True Explicit Stokes Pumping Power Across All 7 Macro Tasks", fontweight="bold")
    ax_a.legend(loc="upper right", frameon=True, fontsize=6.7, ncol=2)
    ax_a.grid(True, axis="y", alpha=0.25)

    # Panel (b): Cell-by-Cell Fixed-Lattice 150x150 Tensor Frob Error (%) across all 7 tasks
    ax_b = fig.add_subplot(gs[0, 1])
    all_b = []
    for i, g in enumerate(gkeys):
        vals = [getter(dct, g)["cell_frob_med_pct"] for _, dct, getter in tasks]
        all_b.extend(vals)
        ax_b.bar(x + (i - 2) * w, vals, w, color=GEN_COLORS[g], edgecolor="black", lw=0.5, label=GEN_SHORT[g])
    ax_b.axhline(1.0, color="#0E6251", linestyle="--", lw=1.0, alpha=0.8, label="1.0% Target")
    ax_b.set_yscale("log")
    ax_b.set_ylim(0.06, max(all_b) * 5.0)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(t_names, fontsize=7.4)
    ax_b.set_ylabel("Median Cell 2x2 Tensor Frob Error (%)")
    ax_b.set_title("(b) Fixed-Lattice 150x150 Microstructure Fidelity", fontweight="bold")
    ax_b.legend(loc="upper right", frameon=True, fontsize=6.7, ncol=2)
    ax_b.grid(True, axis="y", alpha=0.25)

    # Panel (c): Macro Objective Prediction Error vs True Fixed-Lattice 150x150 FEA (%)
    ax_c = fig.add_subplot(gs[1, 0])
    all_c = []
    for i, g in enumerate(gkeys):
        vals = [max(getter(dct, g)["rel_err_J_fixed_pct"], 0.005) for _, dct, getter in tasks]
        all_c.extend(vals)
        ax_c.bar(x + (i - 2) * w, vals, w, color=GEN_COLORS[g], edgecolor="black", lw=0.5, label=GEN_SHORT[g])
    ax_c.axhline(2.0, color="#0E6251", linestyle="--", lw=1.0, alpha=0.8, label="2.0% Target")
    ax_c.set_yscale("log")
    ax_c.set_ylim(0.003, max(all_c) * 14.0)
    ax_c.set_xticks(x)
    ax_c.set_xticklabels(t_names, fontsize=7.4)
    ax_c.set_ylabel("Macro J Error vs Fixed-Lattice FEA (%)")
    ax_c.set_title("(c) Surrogate-to-Fixed-Lattice Macro J Accuracy", fontweight="bold")
    ax_c.legend(loc="upper right", frameon=True, fontsize=6.7, ncol=2)
    ax_c.grid(True, axis="y", alpha=0.25)

    # Panel (d): Clean Quantitative Summary Table Across All 5 Generations (Explicit Col Widths, Zero Clipping!)
    ax_d = fig.add_subplot(gs[1, 1])
    ax_d.axis("off")

    u500 = train_sum["unseen_500_rotated_audit"]
    vman = train_sum["vae_on_manifold_rotated_audit"]
    uc_err = {
        "gen1_base_vae": f"{vman['gen1_baseline_2d_vae']['frob_med_pct']:.2f}%*",
        "gen2_cal_vae": f"{vman['gen2_calibrated_2d_vae']['frob_med_pct']:.2f}%*",
        "gen3_v2al": f"{u500['gen3_geom_resnet_v2al_rot_approx']['frob_med_pct']:.2f}%",
        "gen4a_sq_eps1": f"{u500['gen4_square_global_spd_al_final']['frob_med_pct']:.2f}%",
        "gen4b_sq_phys": f"{u500['gen4_square_global_spd_al_final']['frob_med_pct']:.2f}%",
    }
    tbl_names = {
        "gen1_base_vae": "G1: Base 2D VAE",
        "gen2_cal_vae": "G2: Cal. 2D VAE",
        "gen3_v2al": "G3: v2-AL (Local)",
        "gen4a_sq_eps1": "G4a: Sq-SPD (e=1)",
        "gen4b_sq_phys": "G4b: Sq-SPD (Phys)",
    }

    rows_tbl = []
    for g in gkeys:
        c_frob = np.mean([getter(dct, g)["cell_frob_med_pct"] for _, dct, getter in tasks])
        j_err = np.mean([getter(dct, g)["rel_err_J_fixed_pct"] for _, dct, getter in tasks])
        j_e1_rel = np.mean([
            100.0 * getter(dct, g)["true_J_fixed_eps1"] / getter(dct, "gen3_v2al")["true_J_fixed_eps1"]
            for _, dct, getter in tasks
        ])
        jp_rel = np.mean([
            100.0 * getter(dct, g)["explicit_J_pump"] / getter(dct, "gen3_v2al")["explicit_J_pump"]
            for _, dct, getter in tasks
        ])
        vel_l2 = np.mean([getter(dct, g)["hom_phys_vs_exp_vel_l2_pct"] for _, dct, getter in tasks])
        rows_tbl.append([
            tbl_names[g],
            uc_err[g],
            f"{c_frob:.2f}%",
            f"{j_err:.2f}%",
            f"{j_e1_rel:.1f}%",
            f"{jp_rel:.1f}%",
            f"{vel_l2:.1f}%",
        ])

    col_labels = [
        "Generation", "Rot. Unit\nCell Frob", "7-Task Avg\nCell Frob",
        "7-Task Avg\nJ Err (Fix)", "Unscaled\nJ (vs G3)", "Explicit\nJ_pump (vs G3)", "Hom-Exp\nVel L2",
    ]
    col_widths = [0.22, 0.125, 0.125, 0.125, 0.125, 0.155, 0.125]
    tbl = ax_d.table(
        cellText=rows_tbl, colLabels=col_labels, colWidths=col_widths,
        loc="center", cellLoc="center", bbox=[0.0, 0.08, 1.0, 0.84],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(7.6)
    for (r, c), cell in tbl.get_celld().items():
        if r == 0:
            cell.set_facecolor("#2C3E50")
            cell.set_text_props(color="white", fontweight="bold")
        elif r == 4:
            cell.set_facecolor("#E8F8F5")
            if c in (0, 2, 3, 4):
                cell.set_text_props(fontweight="bold")
        elif r == 5:
            cell.set_facecolor("#FDEDEC")
            if c in (0, 3, 5, 6):
                cell.set_text_props(fontweight="bold")
        cell.set_edgecolor("#BDC3C7")
    ax_d.set_title("(d) 7-Task Evolutionary Summary (*on-manifold rotated)", fontweight="bold", pad=8)

    fig.suptitle(
        "TOMAS_GeomResNet Evolutionary Scorecard: From 2D VAE to Fixed-Lattice Full-SPD-Tensor Optimization",
        fontsize=12.8, fontweight="bold", y=0.985,
    )
    out = os.path.join(fig_dir, "fig_sqglobal_04_generational_scorecard.png")
    fig.savefig(out, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    print(f"  Rendered {out}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot-only", action="store_true", help="Re-render all 4 figures from cache")
    parser.add_argument("--rerun-gen4b", action="store_true", help="Re-run ONLY Gen 4b with C1 smoothstep gate")
    parser.add_argument("--recompute", action="store_true", help="Force full recomputation")
    args = parser.parse_args()

    data_dir = os.path.join(REPO_ROOT, "data")
    res_dir = os.path.join(REPO_ROOT, "results")
    fig_dir = os.path.join(REPO_ROOT, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    cache_path = os.path.join(data_dir, "square_global_benchmarks_cache.pt")
    with open(os.path.join(res_dir, "square_global_spd_training_summary.json"), "r") as f:
        train_sum = json.load(f)

    if args.plot_only:
        assert os.path.exists(cache_path), f"Cache not found: {cache_path}"
        print(f"Loading cached benchmarks from {cache_path}...", flush=True)
        cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    elif args.rerun_gen4b:
        assert os.path.exists(cache_path), f"Cache not found: {cache_path}"
        print(f"Loading cached Gen 0-4a from {cache_path} and updating Gen 4b...", flush=True)
        cache = torch.load(cache_path, map_location="cpu", weights_only=False)
        cache = rerun_gen4b_only(cache, data_dir, res_dir, cache_path)
    elif os.path.exists(cache_path) and not args.recompute:
        print(f"Loading existing cache {cache_path} (pass --recompute to overwrite)...", flush=True)
        cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    else:
        cache = compute_all_benchmarks(data_dir, res_dir, cache_path)

    print("\n=== PHASE B: Rendering 4 Publication-Quality Comparison Figures ===", flush=True)
    render_fig1_surrogate_audit(cache, train_sum, data_dir, fig_dir)
    render_fig2_diffuser_pareto(cache, fig_dir)
    render_fig3_macro_devices(cache, fig_dir)
    render_fig4_scorecard(cache, train_sum, fig_dir)
    print("All 4 Square-Global SPD comparison figures generated successfully!", flush=True)


if __name__ == "__main__":
    main()
