"""Comprehensive Multiscale Fluid-Structure Visualization & Full-Scale Verification Utilities.

Provides:
  1. Universal full-scale explicit-obstacle stabilized Q1-Q1 Stokes solver
     (`solve_fullscale_explicit_stokes`) supporting all four built-in problems:
     BENT_PIPE, DIFFUSER, BIFFURCATED_PIPE, and DOUBLE_PIPE.
  2. Complete 150x150 cell-by-cell homogenization audit (`audit_design_full`) returning
     both scalar accuracy metrics and 2D (nely, nelx) spatial diagnostic grids.
  3. Publication-quality multi-field matplotlib helpers with clean colorbars, streamlines,
     boundary inlet/outlet port markers, pressure/dissipation/anisotropy/error maps, and zooms.
"""

from typing import Dict, Optional, Tuple
import time
import numpy as np
import scipy.sparse as sp
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, LogNorm, TwoSlopeNorm
from matplotlib.patches import FancyArrowPatch, Rectangle
from mpl_toolkits.axes_grid1 import make_axes_locatable
from pypardiso import PyPardisoSolver

from . import supershape as ss
from .fluid_solver import FastFluidSolver, FluidProblem, _y_parabolic
from .homogenizer import _element_mat_vec, homogenize_batch_parallel
from .plotting import draw_multiscale_design_on_ax, draw_zoom_inset


def solve_fullscale_explicit_stokes(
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
    solid_vf_per_elem: Optional[np.ndarray] = None,
    min_vf_threshold: float = 0.0,
) -> Dict:
    """Full-scale 2D explicit-geometry stabilized Q1-Q1 Stokes simulation via MKL PARDISO.

    Resolves every reconstructed super-shape solid obstacle directly on a fine
    (macro_nelx * sub_res) x (macro_nely * sub_res) mesh with Brinkman solid penalty
    zeta_solid and exact Dirichlet velocity BCs matching FastFluidSolver.
    """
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

    # Assemble global (ny, nx) binary fluid mask (1 = fluid, 0 = solid), row 0 = y=0 (bottom)
    global_fluid = np.ones((ny, nx), dtype=np.uint8)
    for elx in range(macro_nelx):
        for ely in range(macro_nely):
            el = ely + elx * macro_nely
            if solid_vf_per_elem is not None and solid_vf_per_elem[el] < min_vf_threshold:
                continue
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
        raise ValueError(f"Unsupported problem for full-scale explicit Stokes: {problem}")

    rows = np.concatenate([rows, fixed_dofs])
    cols = np.concatenate([cols, fixed_dofs])
    vals = np.concatenate([vals, np.full(len(fixed_dofs), fixture, dtype=np.float64)])

    A = sp.coo_matrix((vals, (rows, cols)), shape=(ndof, ndof)).tocsr()
    solver = PyPardisoSolver(mtype=-2)
    sol = solver.solve(A, rhs)
    solver.free_memory(everything=True)

    u_grid = sol[0 : 2 * nn : 2].reshape((ny + 1, nx + 1), order="F")
    v_grid = sol[1 : 2 * nn : 2].reshape((ny + 1, nx + 1), order="F")
    # be = +int (div v) q => physical pressure p_phys = -p_raw
    p_grid = -sol[2 * nn : 3 * nn].reshape((ny + 1, nx + 1), order="F")
    p_grid = p_grid - np.mean(p_grid)
    umag = np.sqrt(u_grid**2 + v_grid**2)

    # Exact explicit viscous + Brinkman dissipation power matching Q2-Q1 J = 0.5 * u^T (K_mu + K_brink) u
    # Verified on empty diffuser: Q2-Q1 J = 12.365 vs Q1-Q1 0.5 * u^T ke u = 12.228!
    u_el = sol[edof_v]
    e_visc = 0.5 * np.einsum("ei,ij,ej->e", u_el, ke, u_el)
    e_brink = 0.5 * zeta * np.einsum("ei,ij,ej->e", u_el, ke_brink, u_el)
    J_explicit = float(np.sum(e_visc + e_brink))
    J_explicit_visc = float(np.sum(e_visc))

    return {
        "X": X_node,
        "Y": Y_node,
        "u": u_grid,
        "v": v_grid,
        "U_mag": umag,
        "P": p_grid,
        "fluid_mask": global_fluid,
        "max_velocity": float(np.max(umag)),
        "interior_max_velocity": float(np.max(umag[1:-1, 1:-1])),
        "J_explicit": J_explicit,
        "J_explicit_visc": J_explicit_visc,
        "fluid_vf_raster": float(np.mean(global_fluid)),
        "nx": nx,
        "ny": ny,
        "elapsed_sec": float(time.time() - t0),
    }


def audit_design_full(
    solver: FastFluidSolver,
    final_state: Dict,
    perim_scale: float = 2.0,
    num_workers: int = 16,
    min_vf_threshold: float = 0.03,
) -> Dict:
    """Exact 150x150 cell-by-cell FEA audit returning both scalar metrics and 2D spatial grids."""
    t0 = time.time()
    mesh = solver.mesh
    nelx, nely = mesh.nelx, mesh.nely
    sp6 = final_state["shape_params_6"]
    theta = final_state["theta"]
    c00_pred = final_state["C00"]
    c11_pred = final_state["C11"]

    # Exact deduplication of symmetric/identical cells (up to 1e-10) gives 2x-4x speedup with zero error!
    sp6_key = np.round(sp6, 10)
    _, uniq_idx, inv_idx = np.unique(sp6_key, axis=0, return_index=True, return_inverse=True)
    sp6_uniq = sp6[uniq_idx]

    mstr_u = ss.SuperShapes.from_6params(sp6_uniq)
    polys_u, _ = ss.super_shape_to_shapely_polygon(mstr_u, prune_out_intersecting_shapes=False)
    true_areas_u = ss.compute_shapely_polygon_area(polys_u) / 4.0
    true_perims_u = ss.compute_shapely_polygon_perimeter(polys_u) / 4.0
    imgs_u = ss.project_shapely_polygons_to_density(polys_u, 150, 150, flip_inside_out=True)

    c00_u, c11_u, _, _ = homogenize_batch_parallel(
        imgs_u, nelx=150, nely=150, num_workers=num_workers, threads_per_worker=1, mtype=-2, chunk_size=16
    )

    true_areas = true_areas_u[inv_idx]
    true_perims = true_perims_u[inv_idx]
    c00_true = c00_u[inv_idx]
    c11_true = c11_u[inv_idx]
    elem_perim_true = mesh.elem_dx * perim_scale * true_perims
    true_gamma = float(np.sum(elem_perim_true))
    true_fluid_vf = float(np.mean(1.0 - true_areas))

    eps = 1e-6
    with torch.no_grad():
        J_true_t, S_true_t = solver.solve_and_objective(
            torch.tensor(c00_true + eps, dtype=torch.float64),
            torch.tensor(c11_true + eps, dtype=torch.float64),
            torch.tensor(theta, dtype=torch.float64),
        )
    J_true = float(J_true_t.item())
    S_true = S_true_t.detach().cpu().numpy()

    # Also evaluate post-processed manufacturable design (removing tiny islands solid_vf < min_vf_threshold)
    kept_mask = true_areas >= min_vf_threshold
    post_gamma = float(np.sum(elem_perim_true[kept_mask]))
    c00_post = np.where(kept_mask, c00_true, np.max(c00_true))
    c11_post = np.where(kept_mask, c11_true, np.max(c11_true))
    with torch.no_grad():
        J_post_t, _ = solver.solve_and_objective(
            torch.tensor(c00_post + eps, dtype=torch.float64),
            torch.tensor(c11_post + eps, dtype=torch.float64),
            torch.tensor(theta, dtype=torch.float64),
        )
    J_post = float(J_post_t.item())

    err_c00 = 100.0 * np.abs(c00_pred - (c00_true + eps)) / np.maximum(c00_true + eps, 1e-8)
    err_c11 = 100.0 * np.abs(c11_pred - (c11_true + eps)) / np.maximum(c11_true + eps, 1e-8)
    frob_true = np.sqrt((c00_true + eps) ** 2 + (c11_true + eps) ** 2)
    frob_err = 100.0 * np.sqrt((c00_pred - (c00_true + eps)) ** 2 + (c11_pred - (c11_true + eps)) ** 2) / np.maximum(frob_true, 1e-8)

    m_eff = (2 * np.round(sp6[:, 2])).astype(np.int32)
    c_max = np.maximum(c00_true, c11_true)
    c_min = np.minimum(c00_true, c11_true)
    aniso = c_max / np.maximum(c_min, 1e-8)
    # High-permeability principal axis angle in global frame:
    # If C00 >= C11, local x-axis (angle = theta) is high-perm; if C11 > C00, local y-axis (theta + pi/2) is high-perm!
    principal_angle = np.where(c00_true >= c11_true, theta, theta + 0.5 * np.pi)

    def to_grid(arr):
        return np.asarray(arr).reshape((nelx, nely)).T

    lobe_vals, lobe_cnts = np.unique(m_eff, return_counts=True)
    lobe_pct = {int(v): round(100.0 * int(c) / len(m_eff), 1) for v, c in zip(lobe_vals, lobe_cnts)}

    pred_J = float(final_state["dissipated_power"])
    pred_G = float(final_state["contact_area"])

    metrics = {
        "pred_J": pred_J,
        "true_J": J_true,
        "rel_err_J_pct": float(100.0 * abs(pred_J - J_true) / max(J_true, 1e-12)),
        "pred_Gamma": pred_G,
        "true_Gamma": true_gamma,
        "rel_err_Gamma_pct": float(100.0 * abs(pred_G - true_gamma) / max(true_gamma, 1e-12)),
        "true_fluid_vf": true_fluid_vf,
        "cell_c00_med_err_pct": float(np.median(err_c00)),
        "cell_c00_p90_err_pct": float(np.percentile(err_c00, 90)),
        "cell_c11_med_err_pct": float(np.median(err_c11)),
        "cell_c11_p90_err_pct": float(np.percentile(err_c11, 90)),
        "cell_frob_med_err_pct": float(np.median(frob_err)),
        "cell_frob_p90_err_pct": float(np.percentile(frob_err, 90)),
        "printable_cells_ge_0p03": int(np.sum(kept_mask)),
        "num_cells": int(len(m_eff)),
        "printable_pct": float(100.0 * np.mean(kept_mask)),
        "post_J": J_post,
        "post_Gamma": post_gamma,
        "lobe_pct": lobe_pct,
        "aniso_max": float(np.max(aniso)),
        "aniso_med": float(np.median(aniso)),
        "audit_sec": float(time.time() - t0),
    }

    nodal = solver.get_nodal_fields(S_true)
    dissip = solver.get_elemental_dissipation(c00_true + eps, c11_true + eps, theta, S_true)

    grids = {
        "solid_vf": to_grid(true_areas),
        "elem_perim": to_grid(elem_perim_true),
        "m_eff": to_grid(m_eff),
        "theta": to_grid(theta),
        "principal_angle": to_grid(principal_angle),
        "c00_true": to_grid(c00_true),
        "c11_true": to_grid(c11_true),
        "c_max": to_grid(c_max),
        "aniso": to_grid(aniso),
        "err_c00": to_grid(err_c00),
        "err_c11": to_grid(err_c11),
        "err_frob": to_grid(frob_err),
        "printable": to_grid(kept_mask.astype(np.uint8)),
    }

    return {
        "metrics": metrics,
        "S_true": S_true,
        "c00_true": c00_true,
        "c11_true": c11_true,
        "true_areas": true_areas,
        "nodal": nodal,
        "dissip": dissip,
        "grids": grids,
    }


# =============================================================================
# Publication-Quality Plotting Helpers
# =============================================================================

def add_colorbar(ax: plt.Axes, mappable, label: str = "", size: str = "4.8%", pad: float = 0.06, fontsize: float = 8.5):
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size=size, pad=pad)
    cb = plt.colorbar(mappable, cax=cax)
    if label:
        cb.set_label(label, fontsize=fontsize)
    cb.ax.tick_params(labelsize=max(fontsize - 1.0, 6.5))
    return cb


def draw_io_ports(ax: plt.Axes, problem: FluidProblem, lx: float, ly: float, lw: float = 3.2):
    """Draw bold green inlet and crimson outlet port markers along the domain boundary."""
    in_col = "#16a34a"
    out_col = "#dc2626"
    if problem == FluidProblem.BENT_PIPE:
        ax.plot([0, 0], [0.8 * ly, 1.0 * ly], color=in_col, lw=lw, solid_capstyle="butt", zorder=12, clip_on=False)
        ax.plot([0, 0], [0.0, 0.2 * ly], color=out_col, lw=lw, solid_capstyle="butt", zorder=12, clip_on=False)
    elif problem == FluidProblem.DIFFUSER:
        ax.plot([0, 0], [0.0, ly], color=in_col, lw=lw, solid_capstyle="butt", zorder=12, clip_on=False)
        ax.plot([lx, lx], [ly / 3.0, 2.0 * ly / 3.0], color=out_col, lw=lw, solid_capstyle="butt", zorder=12, clip_on=False)
    elif problem == FluidProblem.BIFFURCATED_PIPE:
        ax.plot([0, 0], [0.25 * ly, 0.75 * ly], color=in_col, lw=lw, solid_capstyle="butt", zorder=12, clip_on=False)
        ax.plot([lx, lx], [0.125 * ly, 0.25 * ly], color=out_col, lw=lw, solid_capstyle="butt", zorder=12, clip_on=False)
        ax.plot([lx, lx], [0.875 * ly, 1.0 * ly], color=out_col, lw=lw, solid_capstyle="butt", zorder=12, clip_on=False)
    elif problem == FluidProblem.DOUBLE_PIPE:
        ax.plot([0, 0], [ly / 6.0, 2.0 * ly / 6.0], color=in_col, lw=lw, solid_capstyle="butt", zorder=12, clip_on=False)
        ax.plot([0, 0], [4.0 * ly / 6.0, 5.0 * ly / 6.0], color=in_col, lw=lw, solid_capstyle="butt", zorder=12, clip_on=False)
        ax.plot([lx, lx], [ly / 6.0, 2.0 * ly / 6.0], color=out_col, lw=lw, solid_capstyle="butt", zorder=12, clip_on=False)
        ax.plot([lx, lx], [4.0 * ly / 6.0, 5.0 * ly / 6.0], color=out_col, lw=lw, solid_capstyle="butt", zorder=12, clip_on=False)


def plot_velocity_streamlines(
    ax: plt.Axes,
    nodal: Dict,
    lx: float,
    ly: float,
    problem: Optional[FluidProblem] = None,
    vmax: Optional[float] = None,
    stream_density: float = 1.15,
    cbar_label: str = r"$|\mathbf{u}|$",
    cmap: str = "turbo",
):
    U = nodal["U_mag"]
    if vmax is None:
        vmax = float(np.max(U))
    im = ax.imshow(
        U, origin="lower", extent=[0, lx, 0, ly], cmap=cmap, vmin=0.0, vmax=vmax,
        interpolation="bilinear", aspect="equal",
    )
    X_v, Y_v, u, v = nodal["X_v"], nodal["Y_v"], nodal["u"], nodal["v"]
    ax.streamplot(
        X_v[0, :], Y_v[:, 0], u, v,
        color=(1.0, 1.0, 1.0, 0.78),
        density=stream_density,
        linewidth=0.75,
        arrowsize=0.72,
    )
    if problem is not None:
        draw_io_ports(ax, problem, lx, ly)
    ax.set_xlim(0, lx)
    ax.set_ylim(0, ly)
    ax.set_xticks([])
    ax.set_yticks([])
    add_colorbar(ax, im, label=cbar_label)
    return im


def plot_pressure_contours(
    ax: plt.Axes,
    nodal: Dict,
    lx: float,
    ly: float,
    problem: Optional[FluidProblem] = None,
    cbar_label: str = r"$p - \bar{p}$",
):
    P = nodal["P"]
    pabs = max(float(np.percentile(np.abs(P), 99.5)), 1e-6)
    norm = TwoSlopeNorm(vmin=-pabs, vcenter=0.0, vmax=pabs)
    im = ax.imshow(
        P, origin="lower", extent=[0, lx, 0, ly], cmap="RdBu_r", norm=norm,
        interpolation="bilinear", aspect="equal",
    )
    ax.contour(
        nodal["X_p"], nodal["Y_p"], P, levels=12, colors="k", linewidths=0.45, alpha=0.45
    )
    if problem is not None:
        draw_io_ports(ax, problem, lx, ly)
    ax.set_xlim(0, lx)
    ax.set_ylim(0, ly)
    ax.set_xticks([])
    ax.set_yticks([])
    add_colorbar(ax, im, label=cbar_label)
    return im


def plot_dissipation_map(
    ax: plt.Axes,
    j_density: np.ndarray,
    lx: float,
    ly: float,
    problem: Optional[FluidProblem] = None,
    cbar_label: str = r"$\log_{10}(j_e)$",
):
    j_pos = np.maximum(j_density, 1e-6)
    log_j = np.log10(j_pos)
    vmin = float(np.percentile(log_j, 5))
    vmax = float(np.percentile(log_j, 99.5))
    if vmax <= vmin + 1e-4:
        vmax = vmin + 1.0
    im = ax.imshow(
        log_j, origin="lower", extent=[0, lx, 0, ly], cmap="inferno",
        vmin=vmin, vmax=vmax, interpolation="nearest", aspect="equal",
    )
    if problem is not None:
        draw_io_ports(ax, problem, lx, ly)
    ax.set_xlim(0, lx)
    ax.set_ylim(0, ly)
    ax.set_xticks([])
    ax.set_yticks([])
    add_colorbar(ax, im, label=cbar_label)
    return im


def plot_explicit_stokes(
    ax: plt.Axes,
    fs: Dict,
    lx: float,
    ly: float,
    problem: Optional[FluidProblem] = None,
    vmax: Optional[float] = None,
    show_streamlines: bool = True,
    stream_density: float = 1.0,
    cbar_label: str = r"$|\mathbf{u}|_{\mathrm{fs}}$",
    cmap: str = "turbo",
):
    U = fs["U_mag"]
    if vmax is None:
        vmax = float(np.max(U))
    im = ax.imshow(
        U, origin="lower", extent=[0, lx, 0, ly], cmap=cmap, vmin=0.0, vmax=vmax,
        interpolation="bilinear", aspect="equal",
    )
    # Crisp white obstacle boundaries
    xc = np.linspace(0.5 * lx / fs["nx"], lx - 0.5 * lx / fs["nx"], fs["nx"])
    yc = np.linspace(0.5 * ly / fs["ny"], ly - 0.5 * ly / fs["ny"], fs["ny"])
    ax.contour(xc, yc, fs["fluid_mask"], levels=[0.5], colors="white", linewidths=0.42, alpha=0.88)
    if show_streamlines:
        # Subsample velocity grid slightly for smooth fast streamplot
        step = max(1, min(fs["nx"], fs["ny"]) // 120)
        xs = fs["X"][0, ::step]
        ys = fs["Y"][::step, 0]
        ax.streamplot(
            xs, ys, fs["u"][::step, ::step], fs["v"][::step, ::step],
            color=(1.0, 1.0, 1.0, 0.55), density=stream_density, linewidth=0.55, arrowsize=0.58,
        )
    if problem is not None:
        draw_io_ports(ax, problem, lx, ly)
    ax.set_xlim(0, lx)
    ax.set_ylim(0, ly)
    ax.set_xticks([])
    ax.set_yticks([])
    add_colorbar(ax, im, label=cbar_label)
    return im


def plot_lobe_orientation_map(
    ax: plt.Axes,
    m_eff_grid: np.ndarray,
    principal_angle_grid: np.ndarray,
    solid_vf_grid: np.ndarray,
    lx: float,
    ly: float,
    stride: int = 1,
):
    """Plot discrete lobe family m_eff in {2, 4, 6} overlaid with high-perm orientation directors."""
    nely, nelx = m_eff_grid.shape
    # Map m_eff=2->0, 4->1, 6->2
    idx_map = np.zeros_like(m_eff_grid, dtype=np.int32)
    idx_map[m_eff_grid == 4] = 1
    idx_map[m_eff_grid >= 6] = 2
    cmap = ListedColormap(["#3b82f6", "#10b981", "#f59e0b"])
    im = ax.imshow(
        idx_map, origin="lower", extent=[0, lx, 0, ly], cmap=cmap,
        vmin=-0.5, vmax=2.5, interpolation="nearest", aspect="equal", alpha=0.82,
    )

    dx = lx / nelx
    dy = ly / nely
    xs = (np.arange(nelx) + 0.5) * dx
    ys = (np.arange(nely) + 0.5) * dy
    Xc, Yc = np.meshgrid(xs, ys)
    mask = solid_vf_grid >= 0.015
    U_dir = np.where(mask, np.cos(principal_angle_grid), np.nan)
    V_dir = np.where(mask, np.sin(principal_angle_grid), np.nan)
    ax.quiver(
        Xc[::stride, ::stride], Yc[::stride, ::stride],
        U_dir[::stride, ::stride], V_dir[::stride, ::stride],
        pivot="mid", headlength=0, headwidth=0, headaxislength=0,
        color="#111827", scale=nelx / (0.72 * stride), width=0.0055,
    )
    ax.set_xlim(0, lx)
    ax.set_ylim(0, ly)
    ax.set_xticks([])
    ax.set_yticks([])
    cb = add_colorbar(ax, im, label=r"$m_{\mathrm{eff}}$")
    cb.set_ticks([0, 1, 2])
    cb.set_ticklabels(["2", "4", "6"])
    return im
