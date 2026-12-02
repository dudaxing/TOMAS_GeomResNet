"""Standalone Verification Study: Homogenized Effective Permeability vs. Real Assembled Microstructures.

Completely self-contained inside `homog_vs_explicit_study/` (zero edits to mainline code/files).
Quantitatively isolates and decomposes EVERY physical & numerical source of discrepancy between
macro homogenized Stokes-Brinkman modeling and real full-scale explicit-obstacle Stokes flow:

  Exp 1: Missing physical scale factor eps^2 (TOMAS eps=1 vs physical P = eps^{-2} C^{-1})
         & asymptotic O(eps) boundary-layer convergence as N = 4 -> 20 (eps = 2/N).
  Exp 2: Macro superficial (Darcy) velocity vs pore-scale explicit jets, plus exact first-order
         two-scale micro-velocity reconstruction u^(2-scale) = W(x/eps) C^{-1} u_hom.
  Exp 3: Local-frame diagonal rotation approximation R(theta) C(0) R(theta)^T vs exact fixed-lattice
         full SPD tensor C_true(theta) across theta = 0..90 deg.
  Exp 4: Spatial heterogeneity / non-periodicity (Uniform vs Graded vs Step-Interface vs Curved Vanes),
         explicit rasterization mesh convergence (sub_res = 8..26), & open-fluid phantom drag.
  Exp 5: Complete M0 -> M1 -> M2 -> M3 -> M4 -> Explicit Waterfall Error Attribution on 6 REAL
         optimized TOMAS devices loaded read-only from `data/comprehensive_viz_cache.pt`.

Usage:
  python homog_vs_explicit_study/run_verification_study.py
  python homog_vs_explicit_study/run_verification_study.py --plot-only
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys
import json
import time
import argparse
import numpy as np
import torch
from scipy.interpolate import RegularGridInterpolator
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.colors import TwoSlopeNorm
from mpl_toolkits.axes_grid1 import make_axes_locatable

STUDY_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(STUDY_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from tomas import supershape as ss
from tomas.homogenizer import FastFluidHomogenizer
from tomas.fluid_solver import Q2Q1Mesh, BoundingBox, FluidProblem
from homog_vs_explicit_study.solvers import (
    FullTensorBrinkmanSolver,
    solve_explicit_assembled_stokes,
    assemble_global_fluid_mask,
    homogenize_single_exact,
    homogenize_rotated_cells_exact,
    rotate_diagonal_permeability,
    reconstruct_twoscale_velocity,
)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.8,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.8,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})


def _add_cbar(ax, im, label="", size="5%", pad=0.05, fontsize=8.0):
    div = make_axes_locatable(ax)
    cax = div.append_axes("right", size=size, pad=pad)
    cb = plt.colorbar(im, cax=cax)
    if label:
        cb.set_label(label, fontsize=fontsize)
    cb.ax.tick_params(labelsize=max(fontsize - 1.0, 6.5))
    return cb


def _rel_l2_vec(u_a, v_a, u_b, v_b):
    num = np.sqrt(np.mean((u_a - u_b) ** 2 + (v_a - v_b) ** 2))
    den = np.sqrt(np.mean(u_b ** 2 + v_b ** 2))
    return float(100.0 * num / max(den, 1e-12))


def _interp_hom_to_fine(hom_res, fs_res):
    y_h, x_h = hom_res["Y_v"][:, 0], hom_res["X_v"][0, :]
    pts = np.column_stack([fs_res["Y"].ravel(), fs_res["X"].ravel()])
    uh = RegularGridInterpolator((y_h, x_h), hom_res["u"])(pts).reshape(fs_res["u"].shape)
    vh = RegularGridInterpolator((y_h, x_h), hom_res["v"])(pts).reshape(fs_res["v"].shape)
    return uh, vh


# =============================================================================
# PHASE A: RUN ALL 5 CONTROLLED SCIENTIFIC EXPERIMENTS
# =============================================================================

def run_all_experiments(cache_path: str, res_dir: str):
    t_start = time.time()
    os.makedirs(res_dir, exist_ok=True)
    cache = {}
    summary = {}

    # -------------------------------------------------------------------------
    # EXP 1: Scale Factor eps^2 & Asymptotic Scale-Separation Convergence
    # -------------------------------------------------------------------------
    print("\n=== EXP 1: Physical eps^2 Scaling & Asymptotic Convergence (N = 4..20) ===", flush=True)
    sp_circ = np.array([[0.50, 0.50, 2.0, 2.0, 2.0, 2.0]], dtype=np.float64)
    mstr_c = ss.SuperShapes.from_6params(sp_circ)
    polys_c, _ = ss.super_shape_to_shapely_polygon(mstr_c, prune_out_intersecting_shapes=False)
    vf_circ = float(ss.compute_shapely_polygon_area(polys_c)[0] / 4.0)

    hom150 = FastFluidHomogenizer(150, 150, mtype=-2)
    img150_c = ss.project_shapely_polygons_to_density(polys_c, 150, 150, flip_inside_out=True)[0]
    CH150_c, mf150_c = homogenize_single_exact(img150_c, hom=hom150)
    hom150.close()
    c_circ_150 = float(CH150_c[0, 0])

    # Exact unique-node matched-resolution unit-cell permeability at sub_res=16 & 20
    c_circ_by_res = {}
    for r_sub in [16, 20]:
        img_r = ss.project_shapely_polygons_to_density(polys_c, r_sub, r_sub, flip_inside_out=True)[0]
        CH_r, _ = homogenize_single_exact(img_r)
        c_circ_by_res[r_sub] = float(CH_r[0, 0])
    print(f"  Circle vf={vf_circ:.4f} | C_exact(150)={c_circ_150:.6f}, C_exact(20)={c_circ_by_res[20]:.6f}, C_exact(16)={c_circ_by_res[16]:.6f}", flush=True)

    N_list = [4, 6, 8, 12, 16, 20]
    exp1_rows = []
    lx, ly = 2.0, 2.0
    for N in N_list:
        eps = lx / N
        sub_res = 20 if N <= 16 else 16
        nel = N * N
        sp_arr = np.tile(sp_circ, (nel, 1))
        th_arr = np.zeros(nel, dtype=np.float64)
        gfluid = assemble_global_fluid_mask(sp_arr, th_arr, N, N, sub_res=sub_res)
        fs = solve_explicit_assembled_stokes(gfluid, lx, ly, N, N, channel_wall_mode="noslip")

        mesh = Q2Q1Mesh(N, N, BoundingBox(0.0, 0.0, lx, ly))
        sol = FullTensorBrinkmanSolver(mesh, channel_wall_mode="noslip")
        h_unsc = sol.solve_from_permeability(np.full(nel, c_circ_150), np.full(nel, c_circ_150), cell_scale_eps=1.0)
        h_eps150 = sol.solve_from_permeability(np.full(nel, c_circ_150), np.full(nel, c_circ_150), cell_scale_eps=eps)
        h_epssub = sol.solve_from_permeability(np.full(nel, c_circ_by_res[sub_res]), np.full(nel, c_circ_by_res[sub_res]), cell_scale_eps=eps)
        sol.close()

        # Interior pressure gradient dP/dx across central [x in (eps, lx-eps)] excluding 1-cell entry/exit boundary layers!
        ix_l_fs, ix_r_fs = sub_res, (N - 1) * sub_res
        dp_int_fs = float(np.mean(fs["P"][sub_res:-sub_res, ix_l_fs]) - np.mean(fs["P"][sub_res:-sub_res, ix_r_fs]))
        dp_int_hom150 = float(np.mean(h_eps150["P"][1:-1, 1]) - np.mean(h_eps150["P"][1:-1, -2]))
        dp_int_homsub = float(np.mean(h_epssub["P"][1:-1, 1]) - np.mean(h_epssub["P"][1:-1, -2]))

        # Cell-averaged velocity error (global and interior)
        u_cell_err_all = _rel_l2_vec(h_eps150["u_cell"], h_eps150["v_cell"], fs["u_cell"], fs["v_cell"])
        u_cell_err_int = _rel_l2_vec(h_eps150["u_cell"][1:-1, 1:-1], h_eps150["v_cell"][1:-1, 1:-1],
                                     fs["u_cell"][1:-1, 1:-1], fs["v_cell"][1:-1, 1:-1])

        # Pointwise raw homogenized velocity error
        uh_f, vh_f = _interp_hom_to_fine(h_eps150, fs)
        sl = slice(sub_res, -sub_res)
        u_pt_err_hom = _rel_l2_vec(uh_f[sl, sl], vh_f[sl, sl], fs["u"][sl, sl], fs["v"][sl, sl])

        # Two-scale reconstructed pointwise velocity error
        u_rec, v_rec, _ = reconstruct_twoscale_velocity(h_eps150, CH150_c, mf150_c, N, N, sub_res=sub_res)
        u_pt_err_rec = _rel_l2_vec(u_rec[sl, sl], v_rec[sl, sl], fs["u"][sl, sl], fs["v"][sl, sl])

        row = {
            "N": N, "eps": eps, "sub_res": sub_res, "explicit_grid": f"{fs['nx']}x{fs['ny']}",
            "J_fs_pump": fs["J_pump"], "J_fs_visc_brink": fs["J_total"], "J_fs_stab": fs["J_stab"],
            "J_unscaled_tomas": h_unsc["J_total"],
            "J_eps_150": h_eps150["J_total"],
            "J_eps_matched_res": h_epssub["J_total"],
            "err_J_unscaled_pct": float(100.0 * (h_unsc["J_total"] - fs["J_pump"]) / fs["J_pump"]),
            "err_J_eps150_pct": float(100.0 * (h_eps150["J_total"] - fs["J_pump"]) / fs["J_pump"]),
            "err_J_epssub_pct": float(100.0 * (h_epssub["J_total"] - fs["J_pump"]) / fs["J_pump"]),
            "dP_io_fs": fs["dP_io"], "dP_io_hom150": h_eps150["dP_io"], "dP_io_unsc": h_unsc["dP_io"],
            "err_dP_io_pct": float(100.0 * (h_eps150["dP_io"] - fs["dP_io"]) / fs["dP_io"]),
            "err_dP_int_150_pct": float(100.0 * (dp_int_hom150 - dp_int_fs) / dp_int_fs),
            "err_dP_int_sub_pct": float(100.0 * (dp_int_homsub - dp_int_fs) / dp_int_fs),
            "u_cell_err_all_pct": u_cell_err_all,
            "u_cell_err_int_pct": u_cell_err_int,
            "u_pt_err_hom_pct": u_pt_err_hom,
            "u_pt_err_rec_pct": u_pt_err_rec,
        }
        exp1_rows.append(row)
        print(f"  N={N:2d} (eps={eps:.3f}, {fs['nx']}x{fs['ny']}) | J_fs={fs['J_pump']:7.1f} | "
              f"TOMAS(eps=1)={h_unsc['J_total']:6.1f} ({row['err_J_unscaled_pct']:+6.1f}%) | "
              f"eps^2(150)={h_eps150['J_total']:7.1f} ({row['err_J_eps150_pct']:+5.1f}%) | "
              f"dP_int(sub) err={row['err_dP_int_sub_pct']:+5.2f}% | "
              f"u_cell={u_cell_err_int:.2f}%, u_pt_hom={u_pt_err_hom:.1f}%, u_pt_2scale={u_pt_err_rec:.1f}%", flush=True)

    summary["exp1_eps_scaling"] = exp1_rows
    cache["exp1"] = {"rows": exp1_rows, "vf_circ": vf_circ, "c_circ_150": c_circ_150}

    # -------------------------------------------------------------------------
    # EXP 2: Two-Scale Velocity Reconstruction Visual Case (10x10 Circle & 10x10 Tilted Blade)
    # -------------------------------------------------------------------------
    print("\n=== EXP 2: Macro Darcy vs Pore-Scale Explicit vs Two-Scale Reconstruction ===", flush=True)
    N2 = 10
    sub2 = 24
    eps2 = lx / N2
    mesh2 = Q2Q1Mesh(N2, N2, BoundingBox(0.0, 0.0, lx, ly))
    sol2 = FullTensorBrinkmanSolver(mesh2, channel_wall_mode="noslip")

    exp2_cases = {}
    summary["exp2_twoscale"] = {}
    for key2, sp_uc, th_deg, desc in [
        ("circle", sp_circ, 0.0, "Circular Pillars (Isotropic, $v_s=0.196$)"),
        ("blade30", np.array([[0.18, 0.62, 2.0, 4.0, 4.0, 4.0]]), 30.0, "30° Tilted Blades (Anisotropic, $v_s=0.103$)"),
    ]:
        th_rad = np.deg2rad(th_deg)
        m_uc = ss.SuperShapes.from_6params(sp_uc)
        p_uc, _ = ss.super_shape_to_shapely_polygon(m_uc, shape_rotation_rad=np.array([th_rad]), prune_out_intersecting_shapes=False)
        img_uc = ss.project_shapely_polygons_to_density(p_uc, 150, 150, flip_inside_out=True)[0]
        h_uc = FastFluidHomogenizer(150, 150, mtype=-2)
        CH_uc, mf_uc = homogenize_single_exact(img_uc, hom=h_uc)
        h_uc.close()

        c00_v = float(CH_uc[0, 0])
        c11_v = float(CH_uc[1, 1])
        c01_v = float(CH_uc[0, 1])
        nel2 = N2 * N2
        gfl = assemble_global_fluid_mask(np.tile(sp_uc, (nel2, 1)), np.full(nel2, th_rad), N2, N2, sub_res=sub2)
        fs2 = solve_explicit_assembled_stokes(gfl, lx, ly, N2, N2, channel_wall_mode="noslip")
        h2 = sol2.solve_from_permeability(np.full(nel2, c00_v), np.full(nel2, c11_v), np.full(nel2, c01_v), cell_scale_eps=eps2)

        uh_f, vh_f = _interp_hom_to_fine(h2, fs2)
        u_rec, v_rec, U_rec = reconstruct_twoscale_velocity(h2, CH_uc, mf_uc, N2, N2, sub_res=sub2)
        sl = slice(sub2, -sub2)
        err_cell_int = _rel_l2_vec(h2["u_cell"][1:-1, 1:-1], h2["v_cell"][1:-1, 1:-1], fs2["u_cell"][1:-1, 1:-1], fs2["v_cell"][1:-1, 1:-1])
        err_hom_pt = _rel_l2_vec(uh_f[sl, sl], vh_f[sl, sl], fs2["u"][sl, sl], fs2["v"][sl, sl])
        err_rec_pt = _rel_l2_vec(u_rec[sl, sl], v_rec[sl, sl], fs2["u"][sl, sl], fs2["v"][sl, sl])
        err_rec_all = _rel_l2_vec(u_rec, v_rec, fs2["u"], fs2["v"])

        exp2_cases[key2] = {
            "desc": desc, "fs": fs2, "hom": h2,
            "uh_f": uh_f, "vh_f": vh_f, "Uh_f": np.sqrt(uh_f**2 + vh_f**2),
            "u_rec": u_rec, "v_rec": v_rec, "U_rec": U_rec,
            "err_cell_int": err_cell_int, "err_hom_pt": err_hom_pt,
            "err_rec_pt": err_rec_pt, "err_rec_all": err_rec_all,
        }
        summary["exp2_twoscale"][key2] = {
            "J_fs_pump": fs2["J_pump"], "J_hom": h2["J_total"],
            "u_cell_int_err_pct": err_cell_int,
            "u_hom_pointwise_int_err_pct": err_hom_pt,
            "u_twoscale_pointwise_int_err_pct": err_rec_pt,
            "u_twoscale_pointwise_all_err_pct": err_rec_all,
            "peak_u_hom": float(np.max(h2["U_mag"])),
            "peak_u_fs": float(np.max(fs2["U_mag"])),
            "peak_u_rec": float(np.max(U_rec)),
        }
        print(f"  [{key2}] Cell-Avg={err_cell_int:.2f}% | Raw Homog Pt={err_hom_pt:.1f}% | "
              f"2-Scale Rec Pt(int)={err_rec_pt:.2f}% (all={err_rec_all:.2f}%) | "
              f"peak|u| hom={np.max(h2['U_mag']):.2f}, fs={np.max(fs2['U_mag']):.2f}, rec={np.max(U_rec):.2f}", flush=True)
    sol2.close()
    cache["exp2"] = exp2_cases

    # -------------------------------------------------------------------------
    # EXP 3: Local-Frame Rotation Approximation vs Fixed-Lattice Exact Tensor (theta = 0..90 deg)
    # -------------------------------------------------------------------------
    print("\n=== EXP 3: Obstacle Rotation in Fixed Square Lattice (theta = 0..90 deg) ===", flush=True)
    sp_blade = np.array([[0.15, 0.68, 2.0, 4.0, 4.0, 4.0]], dtype=np.float64)
    angles_deg = [0, 15, 30, 45, 60, 75, 90]
    N3 = 10
    sub3 = 20
    eps3 = lx / N3
    nel3 = N3 * N3
    mesh3 = Q2Q1Mesh(N3, N3, BoundingBox(0.0, 0.0, lx, ly))
    sol3 = FullTensorBrinkmanSolver(mesh3, channel_wall_mode="noslip")

    hom_uc3 = FastFluidHomogenizer(150, 150, mtype=-2)
    m_b0 = ss.SuperShapes.from_6params(sp_blade)
    p_b0, _ = ss.super_shape_to_shapely_polygon(m_b0, prune_out_intersecting_shapes=False)
    img_b0 = ss.project_shapely_polygons_to_density(p_b0, 150, 150, flip_inside_out=True)[0]
    CH_b0, _ = homogenize_single_exact(img_b0, hom=hom_uc3)
    c00_0, c11_0 = float(CH_b0[0, 0]), float(CH_b0[1, 1])

    exp3_rows = []
    exp3_micro = {}
    for deg in angles_deg:
        rad = np.deg2rad(deg)
        p_bt, _ = ss.super_shape_to_shapely_polygon(m_b0, shape_rotation_rad=np.array([rad]), prune_out_intersecting_shapes=False)
        img_bt = ss.project_shapely_polygons_to_density(p_bt, 150, 150, flip_inside_out=True)[0]
        CH_bt, mf_bt = homogenize_single_exact(img_bt, hom=hom_uc3)
        c00_ex = float(CH_bt[0, 0])
        c11_ex = float(CH_bt[1, 1])
        c01_ex = float(CH_bt[0, 1])

        # Local-frame rotation approximation R(theta) diag(C00_0, C11_0) R(theta)^T
        cxx_r, cyy_r, cxy_r = rotate_diagonal_permeability(np.array([c00_0]), np.array([c11_0]), np.array([rad]))
        cxx_r, cyy_r, cxy_r = float(cxx_r[0]), float(cyy_r[0]), float(cxy_r[0])

        # Frobenius mismatch between R*C(0)*R^T and exact fixed-lattice C_true(theta)
        C_ex = np.array([[c00_ex, c01_ex], [c01_ex, c11_ex]])
        C_ap = np.array([[cxx_r, cxy_r], [cxy_r, cyy_r]])
        tensor_frob_err = float(100.0 * np.linalg.norm(C_ap - C_ex, "fro") / np.linalg.norm(C_ex, "fro"))

        # Solve 10x10 explicit & both homogenized models
        gfl3 = assemble_global_fluid_mask(np.tile(sp_blade, (nel3, 1)), np.full(nel3, rad), N3, N3, sub_res=sub3)
        fs3 = solve_explicit_assembled_stokes(gfl3, lx, ly, N3, N3, channel_wall_mode="noslip")
        h_ex = sol3.solve_from_permeability(np.full(nel3, c00_ex), np.full(nel3, c11_ex), np.full(nel3, c01_ex), cell_scale_eps=eps3)
        h_ap = sol3.solve_from_permeability(np.full(nel3, cxx_r), np.full(nel3, cyy_r), np.full(nel3, cxy_r), cell_scale_eps=eps3)

        row3 = {
            "theta_deg": deg,
            "c00_exact": c00_ex, "c11_exact": c11_ex, "c01_exact": c01_ex,
            "cxx_rot_approx": cxx_r, "cyy_rot_approx": cyy_r, "cxy_rot_approx": cxy_r,
            "tensor_frob_mismatch_pct": tensor_frob_err,
            "J_fs_pump": fs3["J_pump"], "J_hom_exact": h_ex["J_total"], "J_hom_rot_approx": h_ap["J_total"],
            "err_J_exact_pct": float(100.0 * (h_ex["J_total"] - fs3["J_pump"]) / fs3["J_pump"]),
            "err_J_rot_approx_pct": float(100.0 * (h_ap["J_total"] - fs3["J_pump"]) / fs3["J_pump"]),
            "dP_fs": fs3["dP_io"], "dP_exact": h_ex["dP_io"], "dP_rot_approx": h_ap["dP_io"],
            "v_center_fs": float(fs3["v_cell"][N3 // 2, N3 // 2]),
            "v_center_exact": float(h_ex["v_cell"][N3 // 2, N3 // 2]),
            "v_center_rot_approx": float(h_ap["v_cell"][N3 // 2, N3 // 2]),
        }
        exp3_rows.append(row3)
        if deg in (0, 30, 45):
            exp3_micro[deg] = {"CH": CH_bt, "fields": mf_bt, "sp6": sp_blade[0], "rad": rad}
        print(f"  theta={deg:2d} deg | Tensor Frob Mismatch={tensor_frob_err:5.1f}% | "
              f"J_fs={fs3['J_pump']:7.1f} | Exact={h_ex['J_total']:7.1f} ({row3['err_J_exact_pct']:+5.1f}%) | "
              f"RotApprox={h_ap['J_total']:7.1f} ({row3['err_J_rot_approx_pct']:+6.1f}%)", flush=True)
    hom_uc3.close()
    sol3.close()
    summary["exp3_rotation_mismatch"] = exp3_rows
    cache["exp3"] = {"rows": exp3_rows, "micro": exp3_micro}

    # -------------------------------------------------------------------------
    # EXP 4: Spatial Heterogeneity (Grading/Step Interface), Rasterization & Open-Fluid Singularity
    # -------------------------------------------------------------------------
    print("\n=== EXP 4: Heterogeneity (Non-Periodicity), Rasterization & Open-Fluid Phantom Drag ===", flush=True)
    N4 = 12
    sub4 = 20
    eps4 = lx / N4
    nel4 = N4 * N4
    mesh4 = Q2Q1Mesh(N4, N4, BoundingBox(0.0, 0.0, lx, ly))
    sol4 = FullTensorBrinkmanSolver(mesh4, channel_wall_mode="noslip")

    # Build 4 controlled spatial fields on 12x12 (el = ely + elx * N4):
    het_specs = []
    # 4a: Uniform circles r=0.50 (vf=0.196)
    sp_unif = np.tile(np.array([[0.50, 0.50, 2.0, 2.0, 2.0, 2.0]]), (nel4, 1))
    het_specs.append(("uniform", "Uniform Array\n(Zero Gradient)", sp_unif, np.zeros(nel4)))

    # 4b: Smoothly graded vertically r(y) from 0.25 (bottom) to 0.72 (top)
    sp_grad = np.zeros((nel4, 6), dtype=np.float64)
    for elx in range(N4):
        for ely in range(N4):
            el = ely + elx * N4
            r_y = 0.24 + (0.72 - 0.24) * (ely / (N4 - 1))
            sp_grad[el] = [r_y, r_y, 2.0, 2.0, 2.0, 2.0]
    het_specs.append(("smooth_graded", "Smoothly Graded\n($r: 0.24 \\to 0.72$)", sp_grad, np.zeros(nel4)))

    # 4c: Abrupt step interface (lower half open/tiny r=0.12 vs upper half dense r=0.72)
    sp_step = np.zeros((nel4, 6), dtype=np.float64)
    for elx in range(N4):
        for ely in range(N4):
            el = ely + elx * N4
            r_y = 0.14 if ely < N4 // 2 else 0.72
            sp_step[el] = [r_y, r_y, 2.0, 2.0, 2.0, 2.0]
    het_specs.append(("step_interface", "Sharp Step Interface\n(Sparse / Dense Jump)", sp_step, np.zeros(nel4)))

    # 4d: Spatially varying blade orientation (curved louver theta(x) = -45 deg -> +45 deg)
    sp_louver = np.tile(np.array([[0.18, 0.60, 2.0, 4.0, 4.0, 4.0]]), (nel4, 1))
    th_louver = np.zeros(nel4, dtype=np.float64)
    for elx in range(N4):
        for ely in range(N4):
            el = ely + elx * N4
            th_louver[el] = np.deg2rad(-45.0 + 90.0 * (elx / (N4 - 1)))
    het_specs.append(("curved_louver", "Curved Louver Gradient\n($\\theta: -45^\\circ \\to +45^\\circ$)", sp_louver, th_louver))

    exp4_het = {}
    summary["exp4_heterogeneity"] = {}
    for k4, lab4, sp4, th4 in het_specs:
        c00_4, c11_4, c01_4, vf_4 = homogenize_rotated_cells_exact(sp4, th4, res=sub4, num_workers=16)
        gfl4 = assemble_global_fluid_mask(sp4, th4, N4, N4, sub_res=sub4)
        fs4 = solve_explicit_assembled_stokes(gfl4, lx, ly, N4, N4, channel_wall_mode="noslip")
        h4 = sol4.solve_from_permeability(c00_4, c11_4, c01_4, cell_scale_eps=eps4)

        err_J = float(100.0 * (h4["J_total"] - fs4["J_pump"]) / fs4["J_pump"])
        err_dP = float(100.0 * (h4["dP_io"] - fs4["dP_io"]) / fs4["dP_io"])
        err_u_all = _rel_l2_vec(h4["u_cell"], h4["v_cell"], fs4["u_cell"], fs4["v_cell"])
        err_u_int = _rel_l2_vec(h4["u_cell"][1:-1, 1:-1], h4["v_cell"][1:-1, 1:-1], fs4["u_cell"][1:-1, 1:-1], fs4["v_cell"][1:-1, 1:-1])
        u_diff_map = np.sqrt((h4["u_cell"] - fs4["u_cell"]) ** 2 + (h4["v_cell"] - fs4["v_cell"]) ** 2)

        exp4_het[k4] = {
            "label": lab4, "fs": fs4, "hom": h4, "u_diff_map": u_diff_map,
            "err_J": err_J, "err_dP": err_dP, "err_u_all": err_u_all, "err_u_int": err_u_int,
        }
        summary["exp4_heterogeneity"][k4] = {
            "J_fs_pump": fs4["J_pump"], "J_hom": h4["J_total"],
            "err_J_pct": err_J, "err_dP_pct": err_dP,
            "u_cell_err_all_pct": err_u_all, "u_cell_err_int_pct": err_u_int,
        }
        print(f"  [Het {k4:15s}] J_fs={fs4['J_pump']:7.1f} vs J_hom={h4['J_total']:7.1f} ({err_J:+5.1f}%) | "
              f"dP err={err_dP:+5.1f}% | u_cell_int err={err_u_int:.2f}%", flush=True)

    # 4B: Open-Fluid Phantom Drag Experiment (Pure empty channel, single-pixel homogenizer artifact!)
    empty_img = np.ones((150, 150), dtype=np.uint8)
    h_emp = FastFluidHomogenizer(150, 150, mtype=-2)
    CH_emp = h_emp.homogenize(empty_img)
    h_emp.close()
    c_open_1px = float(CH_emp[0, 0])
    fs_empty = solve_explicit_assembled_stokes(np.ones((N4 * 12, N4 * 12), dtype=np.uint8), lx, ly, N4, N4, channel_wall_mode="noslip")
    h_emp_masked = sol4.solve_from_permeability(np.full(nel4, c_open_1px), np.full(nel4, c_open_1px), cell_scale_eps=eps4, open_fluid_mask=np.ones(nel4, dtype=bool))
    h_emp_unmasked_tomas = sol4.solve_from_permeability(np.full(nel4, c_open_1px), np.full(nel4, c_open_1px), cell_scale_eps=1.0)
    h_emp_unmasked_eps = sol4.solve_from_permeability(np.full(nel4, c_open_1px), np.full(nel4, c_open_1px), cell_scale_eps=eps4)
    sol4.close()

    exp4_open = {
        "c_open_1px": c_open_1px,
        "J_true_empty": fs_empty["J_pump"],
        "J_masked_P0": h_emp_masked["J_total"],
        "J_unmasked_tomas_eps1": h_emp_unmasked_tomas["J_total"],
        "J_unmasked_eps2": h_emp_unmasked_eps["J_total"],
        "phantom_ratio_eps2": float(h_emp_unmasked_eps["J_total"] / fs_empty["J_pump"]),
    }
    summary["exp4_open_fluid_phantom_drag"] = exp4_open
    print(f"  [Open-Fluid Phantom Drag] C_open(1px)={c_open_1px:.4f} | True Empty J={fs_empty['J_pump']:.2f}, "
          f"Masked(P=0)={h_emp_masked['J_total']:.2f}, Unmasked(eps=1)={h_emp_unmasked_tomas['J_total']:.2f}, "
          f"Unmasked(eps=2/12)={h_emp_unmasked_eps['J_total']:.2f} ({exp4_open['phantom_ratio_eps2']:.1f}x phantom drag!!)", flush=True)

    # 4C: Explicit Rasterization Mesh-Convergence Sweep on Real Diffuser Gamma=60
    viz_cache_path = os.path.join(REPO_ROOT, "data", "comprehensive_viz_cache.pt")
    viz_cache = torch.load(viz_cache_path, weights_only=False)
    df60_fin = viz_cache["case2"]["pareto_low_m"][60.0]["final"]
    exp4_mesh = []
    for sr in [8, 12, 16, 20, 26]:
        gfl_m = assemble_global_fluid_mask(df60_fin["shape_params_6"], df60_fin["theta"], 15, 15, sub_res=sr)
        fs_m = solve_explicit_assembled_stokes(gfl_m, 2.0, 2.0, 15, 15, problem=FluidProblem.DIFFUSER)
        exp4_mesh.append({
            "sub_res": sr, "grid": f"{15*sr}x{15*sr}",
            "J_visc_brink": fs_m["J_total"], "J_stab": fs_m["J_stab"], "J_pump": fs_m["J_pump"],
            "dP_io": fs_m["dP_io"], "max_vel": fs_m["max_velocity"],
            "fluid_vf_raster": float(np.mean(gfl_m)),
            "stab_share_pct": float(100.0 * fs_m["J_stab"] / fs_m["J_pump"]),
        })
        print(f"  [Diffuser G=60 Mesh sub_res={sr:2d} ({15*sr:3d}x{15*sr:3d})] J_vb={fs_m['J_total']:6.1f}, "
              f"J_stab={fs_m['J_stab']:5.1f} ({100*fs_m['J_stab']/fs_m['J_pump']:4.1f}%), "
              f"J_pump={fs_m['J_pump']:6.1f}, vf_raster={np.mean(gfl_m):.4f}", flush=True)
    summary["exp4_mesh_convergence"] = exp4_mesh
    cache["exp4"] = {"het": exp4_het, "open": exp4_open, "mesh": exp4_mesh}

    # -------------------------------------------------------------------------
    # EXP 5: Complete Waterfall Error Decomposition (M0 -> M1 -> M2 -> M3 -> M4 -> Explicit)
    #        on 6 REAL Optimized TOMAS Devices!
    # -------------------------------------------------------------------------
    print("\n=== EXP 5: Step-by-Step Waterfall Decomposition on 6 Real Optimized TOMAS Devices ===", flush=True)
    real_cases = [
        ("bent_vol", "Bent Pipe\nVol (low_m)", FluidProblem.BENT_PIPE, 20, 60, 1.0, 3.0, 10,
         viz_cache["case1"]["smooth_low_m_vol"]["run"]["final"], viz_cache["case1"]["smooth_low_m_vol"]["audit"]),
        ("bent_area", "Bent Pipe\nArea (m2)", FluidProblem.BENT_PIPE, 20, 60, 1.0, 3.0, 10,
         viz_cache["case1"]["smooth_m2_per"]["run"]["final"], viz_cache["case1"]["smooth_m2_per"]["audit"]),
        ("diff_g60", "Diffuser\nΓ=60 (low_m)", FluidProblem.DIFFUSER, 15, 15, 2.0, 2.0, 20,
         viz_cache["case2"]["pareto_low_m"][60.0]["final"], viz_cache["case2"]["audits_low_m"][60.0]),
        ("diff_g80", "Diffuser\nΓ=80 (low_m)", FluidProblem.DIFFUSER, 15, 15, 2.0, 2.0, 20,
         viz_cache["case2"]["pareto_low_m"][80.0]["final"], viz_cache["case2"]["audits_low_m"][80.0]),
        ("bifurc_m2", "Bifurcated\nΓ=70 (m2)", FluidProblem.BIFFURCATED_PIPE, 16, 16, 2.0, 2.0, 16,
         viz_cache["case3"]["smooth_m2"]["run"]["final"], viz_cache["case3"]["smooth_m2"]["audit"]),
        ("dbl_vol", "Double Pipe\nVol (low_m)", FluidProblem.DOUBLE_PIPE, 27, 18, 3.0, 2.0, 12,
         viz_cache["case4"]["smooth_low_m_vol"]["run"]["final"], viz_cache["case4"]["smooth_low_m_vol"]["audit"]),
    ]

    exp5_res = {}
    summary["exp5_real_waterfall"] = {}
    for key5, label5, prob, nx_m, ny_m, lx_m, ly_m, sr_m, fin, aud in real_cases:
        eps_m = lx_m / nx_m  # square macro elements -> elem_dx == elem_dy == eps_m
        sp6 = fin["shape_params_6"]
        th = fin["theta"]
        c00_0 = aud["c00_true"]
        c11_0 = aud["c11_true"]
        cxx_rot, cyy_rot, cxy_rot = rotate_diagonal_permeability(c00_0, c11_0, th)

        # Ground-truth explicit assembled Stokes
        gfl_m = assemble_global_fluid_mask(sp6, th, nx_m, ny_m, sub_res=sr_m)
        fs_m = solve_explicit_assembled_stokes(gfl_m, lx_m, ly_m, nx_m, ny_m, problem=prob)

        # Determine which cells have ZERO solid pixels on the explicit raster (true open fluid!)
        open_mask_raster = np.zeros(nx_m * ny_m, dtype=bool)
        for elx in range(nx_m):
            for ely in range(ny_m):
                el = ely + elx * ny_m
                sub_blk = gfl_m[ely * sr_m : (ely + 1) * sr_m, elx * sr_m : (elx + 1) * sr_m]
                if np.all(sub_blk == 1):
                    open_mask_raster[el] = True
        open_mask_geom = aud["true_areas"] < 0.005  # Geometric empty/sub-pixel cells

        # Exact fixed-lattice rotated homogenization at 150x150 AND matched sub_res
        c00_rot150, c11_rot150, c01_rot150, _ = homogenize_rotated_cells_exact(sp6, th, res=150, num_workers=16)
        c00_rotsub, c11_rotsub, c01_rotsub, _ = homogenize_rotated_cells_exact(sp6, th, res=sr_m, num_workers=16)

        mesh_m = Q2Q1Mesh(nx_m, ny_m, BoundingBox(0.0, 0.0, lx_m, ly_m))
        sol_m = FullTensorBrinkmanSolver(mesh_m, problem=prob)

        # M0: Raw TOMAS (eps=1, rotated-diagonal C(0), unmasked)
        m0 = sol_m.solve_from_permeability(cxx_rot, cyy_rot, cxy_rot, cell_scale_eps=1.0)
        # M1: + Physical eps^2 scaling (unmasked)
        m1 = sol_m.solve_from_permeability(cxx_rot, cyy_rot, cxy_rot, cell_scale_eps=eps_m)
        # M2: + Open-fluid masking (P=0 on open cells)
        m2 = sol_m.solve_from_permeability(cxx_rot, cyy_rot, cxy_rot, cell_scale_eps=eps_m, open_fluid_mask=open_mask_geom)
        # M3: + Exact fixed-lattice rotated full tensor C_150(theta) + open mask
        m3 = sol_m.solve_from_permeability(c00_rot150, c11_rot150, c01_rot150, cell_scale_eps=eps_m, open_fluid_mask=open_mask_geom)
        # M4: + Matched raster resolution C_sub(theta) + raster open mask (isolates pure non-periodicity & finite-eps!)
        m4 = sol_m.solve_from_permeability(c00_rotsub, c11_rotsub, c01_rotsub, cell_scale_eps=eps_m, open_fluid_mask=open_mask_raster)
        sol_m.close()

        J_ref = fs_m["J_pump"]
        d_out = {
            "eps": eps_m, "grid_fs": f"{fs_m['nx']}x{fs_m['ny']}",
            "open_cells_geom": int(np.sum(open_mask_geom)),
            "open_cells_raster": int(np.sum(open_mask_raster)),
            "num_cells": int(nx_m * ny_m),
            "J_M0_tomas_raw": m0["J_total"],
            "J_M1_eps2": m1["J_total"],
            "J_M2_open_mask": m2["J_total"],
            "J_M3_fixed_lattice_150": m3["J_total"],
            "J_M4_matched_subres": m4["J_total"],
            "J_explicit_pump": J_ref,
            "J_explicit_visc_brink": fs_m["J_total"],
            "err_J_M0_pct": float(100.0 * (m0["J_total"] - J_ref) / J_ref),
            "err_J_M1_pct": float(100.0 * (m1["J_total"] - J_ref) / J_ref),
            "err_J_M2_pct": float(100.0 * (m2["J_total"] - J_ref) / J_ref),
            "err_J_M3_pct": float(100.0 * (m3["J_total"] - J_ref) / J_ref),
            "err_J_M4_pct": float(100.0 * (m4["J_total"] - J_ref) / J_ref),
            "u_cell_err_M0_pct": _rel_l2_vec(m0["u_cell"], m0["v_cell"], fs_m["u_cell"], fs_m["v_cell"]),
            "u_cell_err_M1_pct": _rel_l2_vec(m1["u_cell"], m1["v_cell"], fs_m["u_cell"], fs_m["v_cell"]),
            "u_cell_err_M2_pct": _rel_l2_vec(m2["u_cell"], m2["v_cell"], fs_m["u_cell"], fs_m["v_cell"]),
            "u_cell_err_M3_pct": _rel_l2_vec(m3["u_cell"], m3["v_cell"], fs_m["u_cell"], fs_m["v_cell"]),
            "u_cell_err_M4_pct": _rel_l2_vec(m4["u_cell"], m4["v_cell"], fs_m["u_cell"], fs_m["v_cell"]),
        }
        summary["exp5_real_waterfall"][key5] = d_out
        exp5_res[key5] = {
            "label": label5, "problem": prob, "lx": lx_m, "ly": ly_m, "metrics": d_out,
            "fs": fs_m if key5 in ("diff_g80", "dbl_vol") else None,
            "m0": m0 if key5 in ("diff_g80", "dbl_vol") else None,
            "m4": m4 if key5 in ("diff_g80", "dbl_vol") else None,
        }
        print(
            f"  [{key5:10s}] J: M0={m0['J_total']:6.1f} -> M1(eps2)={m1['J_total']:7.1f} -> M2(mask)={m2['J_total']:7.1f} "
            f"-> M3(lat150)={m3['J_total']:7.1f} -> M4(sub)={m4['J_total']:7.1f} | Explicit={J_ref:7.1f} "
            f"| u_cell L2: M0={d_out['u_cell_err_M0_pct']:4.1f}% -> M4={d_out['u_cell_err_M4_pct']:4.1f}%",
            flush=True,
        )

    summary["total_sec"] = float(time.time() - t_start)
    cache["exp5"] = exp5_res
    cache["summary"] = summary

    torch.save(cache, cache_path)
    with open(os.path.join(res_dir, "study_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved verification study cache & JSON in {summary['total_sec']:.1f}s!", flush=True)
    return cache


# =============================================================================
# PHASE B: RENDER 5 PUBLICATION-QUALITY DIAGNOSTIC FIGURES
# =============================================================================

def plot_all_study_figures(cache: dict, fig_dir: str):
    os.makedirs(fig_dir, exist_ok=True)
    summary = cache["summary"]

    # -------------------------------------------------------------------------
    # FIG 1: Exp 1 — Physical eps^2 Scaling & Asymptotic Convergence (N = 4..20)
    # -------------------------------------------------------------------------
    print("Rendering fig01_eps_scaling_and_asymptotic_convergence.png ...", flush=True)
    rows1 = summary["exp1_eps_scaling"]
    Ns = np.array([r["N"] for r in rows1])
    epss = np.array([r["eps"] for r in rows1])

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.6), dpi=200)
    plt.subplots_adjust(hspace=0.34, wspace=0.28)

    # (a) Log-log Power J vs N: Explicit vs TOMAS Unscaled (eps=1) vs Physical eps^2
    ax = axes[0, 0]
    ax.plot(Ns, [r["J_fs_pump"] for r in rows1], "ko-", lw=2.2, ms=6.5, label="Explicit Assembled Stokes $J_{\\mathrm{pump}}$")
    ax.plot(Ns, [r["J_eps_matched_res"] for r in rows1], "s--", color="#059669", lw=2.0, ms=6.0, label=r"Homogenized $\varepsilon^2$-Scaled (Matched $C_{\mathrm{sub}}$)")
    ax.plot(Ns, [r["J_eps_150"] for r in rows1], "^:", color="#2563eb", lw=1.8, ms=6.0, label=r"Homogenized $\varepsilon^2$-Scaled ($C_{150\times 150}$)")
    ax.plot(Ns, [r["J_unscaled_tomas"] for r in rows1], "d-", color="#dc2626", lw=2.0, ms=6.0, label=r"TOMAS Unscaled ($\varepsilon=1$: $P = C^{-1}$)")
    ax.set_yscale("log")
    ax.set_xlabel("Array Size $N \\times N$ ($\\varepsilon = 2/N$)")
    ax.set_ylabel("Total Pumping Power $J$ (log scale)")
    ax.set_title("(a) Source 1: Missing $\\varepsilon^2$ Factor Causes $O(N^2)$ Divergence", fontweight="bold")
    ax.grid(True, alpha=0.3, which="both")
    ax.legend(loc="upper left", fontsize=7.6, framealpha=0.92)
    # Annotate gap at N=20
    j_fs20 = rows1[-1]["J_fs_pump"]
    j_un20 = rows1[-1]["J_unscaled_tomas"]
    ax.annotate(
        f"{j_fs20/j_un20:.0f}× gap\nat N=20!",
        xy=(20, j_un20), xytext=(14.5, j_un20 * 4.5),
        fontsize=8.2, fontweight="bold", color="#b91c1c",
        arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=1.3),
    )

    # (b) Relative error of J & Interior dP vs eps = 2/N (demonstrating O(eps) boundary-layer convergence!)
    ax = axes[0, 1]
    ax.plot(epss, [abs(r["err_J_epssub_pct"]) for r in rows1], "s-", color="#059669", lw=2.0, ms=6.0, label="Total Power $|\\Delta J/J|$ (Matched $C_{\\mathrm{sub}}$)")
    ax.plot(epss, [abs(r["err_dP_int_sub_pct"]) for r in rows1], "o-", color="#7c3aed", lw=2.2, ms=6.0, label="Interior Pressure Drop $|\\Delta p_{\\mathrm{int}}|$ (Excl. 1-cell BL)")
    ax.plot(epss, [abs(r["err_dP_int_150_pct"]) for r in rows1], "^--", color="#2563eb", lw=1.6, ms=5.5, label="Interior $\\Delta p_{\\mathrm{int}}$ ($C_{150}$ vs Coarse Explicit)")
    ax.set_xlabel(r"Micro-to-Macro Scale Ratio $\varepsilon = L/N$")
    ax.set_ylabel("Absolute Relative Error (%)")
    ax.set_title("(b) Source 3: Asymptotic $O(\\varepsilon)$ Convergence as $\\varepsilon \\to 0$", fontweight="bold")
    ax.invert_xaxis()
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=7.6, framealpha=0.92)

    # (c) Velocity Error Decomposition: Cell-Averaged vs Pointwise Homogenized vs Two-Scale Reconstructed
    ax = axes[1, 0]
    ax.plot(Ns, [r["u_pt_err_hom_pct"] for r in rows1], "d-", color="#dc2626", lw=2.0, ms=6.0, label=r"Raw Homogenized Pointwise $\|\mathbf{u}_{\mathrm{hom}}-\mathbf{u}_{\mathrm{fs}}\|_{L_2}$")
    ax.plot(Ns, [r["u_pt_err_rec_pct"] for r in rows1], "s-", color="#2563eb", lw=2.0, ms=6.0, label=r"Two-Scale Reconstructed $\|\mathbf{u}^{(2\mathrm{-scale})}-\mathbf{u}_{\mathrm{fs}}\|_{L_2}$")
    ax.plot(Ns, [r["u_cell_err_all_pct"] for r in rows1], "^--", color="#d97706", lw=1.8, ms=5.5, label=r"Cell-Averaged (Whole Domain incl. Walls)")
    ax.plot(Ns, [r["u_cell_err_int_pct"] for r in rows1], "o-", color="#059669", lw=2.2, ms=6.0, label=r"Cell-Averaged (Interior Excl. 1-Cell BL)")
    ax.set_xlabel("Array Size $N \\times N$")
    ax.set_ylabel("Relative Velocity $L_2$ Error (%)")
    ax.set_ylim(0, 82)
    ax.set_title("(c) Why Pointwise Velocity Differs Even When $\\varepsilon \\to 0$", fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="center right", fontsize=7.4, framealpha=0.92)

    # (d) Boundary-Layer Residual Ratio (Whole-domain vs Interior error vs eps)
    ax = axes[1, 1]
    ax.plot(epss, [r["u_cell_err_all_pct"] for r in rows1], "^-", color="#d97706", lw=2.0, ms=6.5, label="Cell-Avg $L_2$ Error (Whole Domain)")
    ax.plot(epss, [r["u_cell_err_int_pct"] for r in rows1], "o-", color="#059669", lw=2.2, ms=6.5, label="Cell-Avg $L_2$ Error (Interior Only)")
    ax.fill_between(epss, [r["u_cell_err_int_pct"] for r in rows1], [r["u_cell_err_all_pct"] for r in rows1],
                    color="#fbbf24", alpha=0.25, label="Wall & Entry/Exit Boundary-Layer Contribution")
    ax.set_xlabel(r"Micro-to-Macro Scale Ratio $\varepsilon = L/N$")
    ax.set_ylabel("Cell-Averaged Velocity $L_2$ Error (%)")
    ax.invert_xaxis()
    ax.grid(True, alpha=0.3)
    ax.set_title("(d) Isolating the 1-Cell Wall & Inlet/Outlet Boundary Layer", fontweight="bold")
    ax.legend(loc="upper right", fontsize=7.6, framealpha=0.92)

    fig.suptitle("Experiment 1: Physical $\\varepsilon^2$ Scaling Law, Asymptotic Convergence & Boundary-Layer Error Decomposition", fontsize=12.5, fontweight="bold", y=0.96)
    fig.savefig(os.path.join(fig_dir, "fig01_eps_scaling_and_asymptotic_convergence.png"), bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # FIG 2: Exp 2 — Macro Darcy vs Explicit Pore-Scale vs Two-Scale Reconstruction
    # -------------------------------------------------------------------------
    print("Rendering fig02_twoscale_velocity_reconstruction.png ...", flush=True)
    c2 = cache["exp2"]
    fig = plt.figure(figsize=(17.2, 8.6), dpi=190)
    gs = GridSpec(2, 6, width_ratios=[1.05, 1.05, 1.05, 1.05, 0.20, 1.35], hspace=0.34, wspace=0.28)
    headers2 = [
        "Homogenized Darcy $|\\mathbf{u}_{\\mathrm{hom}}|$\n(Smooth Macro Superficial)",
        "True Explicit Stokes $|\\mathbf{u}_{\\mathrm{fs}}|$\n(240×240 Pore-Scale Jets)",
        "Two-Scale Reconstructed\n$|\\mathbf{u}^{(2\\mathrm{-scale})}| = |\\mathbf{W}\\mathbf{C}^{-1}\\mathbf{u}_{\\mathrm{hom}}|$",
        "Pointwise Residual\n$|\\mathbf{u}^{(2\\mathrm{-scale})} - \\mathbf{u}_{\\mathrm{fs}}|$",
        "Midline Profile $u_x(x=1, y)$\nDarcy vs Explicit vs 2-Scale",
    ]
    for r_i, key2 in enumerate(["circle", "blade30"]):
        d = c2[key2]
        fs, hom = d["fs"], d["hom"]
        vmax = float(np.max(fs["U_mag"]))

        ax0 = fig.add_subplot(gs[r_i, 0])
        im0 = ax0.imshow(d["Uh_f"], origin="lower", extent=[0, 2, 0, 2], cmap="turbo", vmin=0, vmax=vmax, interpolation="bilinear")
        ax0.set_xticks([]); ax0.set_yticks([])
        ax0.set_ylabel(f"{d['desc']}\nCell-Avg L2={d['err_cell_int']:.2f}%", fontsize=8.4, fontweight="bold", labelpad=8)
        _add_cbar(ax0, im0, size="6%", pad=0.04)
        ax0.set_xlabel(f"max|u|={np.max(d['Uh_f']):.2f} (Pt L2={d['err_hom_pt']:.1f}%)", fontsize=7.6)
        if r_i == 0: ax0.set_title(headers2[0], fontweight="bold")

        ax1 = fig.add_subplot(gs[r_i, 1])
        im1 = ax1.imshow(fs["U_mag"], origin="lower", extent=[0, 2, 0, 2], cmap="turbo", vmin=0, vmax=vmax, interpolation="bilinear")
        xc = np.linspace(1.0 / fs["nx"], 2.0 - 1.0 / fs["nx"], fs["nx"])
        ax1.contour(xc, xc, fs["fluid_mask"], levels=[0.5], colors="white", linewidths=0.4)
        ax1.set_xticks([]); ax1.set_yticks([])
        _add_cbar(ax1, im1, size="6%", pad=0.04)
        ax1.set_xlabel(f"max|u|={vmax:.2f} (True Jets)", fontsize=7.6)
        if r_i == 0: ax1.set_title(headers2[1], fontweight="bold")

        ax2 = fig.add_subplot(gs[r_i, 2])
        im2 = ax2.imshow(d["U_rec"], origin="lower", extent=[0, 2, 0, 2], cmap="turbo", vmin=0, vmax=vmax, interpolation="bilinear")
        ax2.contour(xc, xc, fs["fluid_mask"], levels=[0.5], colors="white", linewidths=0.4)
        ax2.set_xticks([]); ax2.set_yticks([])
        _add_cbar(ax2, im2, size="6%", pad=0.04)
        ax2.set_xlabel(f"max|u|={np.max(d['U_rec']):.2f} (Int L2={d['err_rec_pt']:.1f}%!)", fontsize=7.6, fontweight="bold", color="#065f46")
        if r_i == 0: ax2.set_title(headers2[2], fontweight="bold")

        ax3 = fig.add_subplot(gs[r_i, 3])
        res_mag = np.sqrt((d["u_rec"] - fs["u"]) ** 2 + (d["v_rec"] - fs["v"]) ** 2)
        im3 = ax3.imshow(res_mag, origin="lower", extent=[0, 2, 0, 2], cmap="inferno", vmin=0, vmax=0.45 * vmax, interpolation="bilinear")
        ax3.set_xticks([]); ax3.set_yticks([])
        _add_cbar(ax3, im3, size="6%", pad=0.04)
        ax3.set_xlabel("Error concentrates ONLY at wall/IO BL!", fontsize=7.4)
        if r_i == 0: ax3.set_title(headers2[3], fontweight="bold")

        ax4 = fig.add_subplot(gs[r_i, 5])
        ix = fs["u"].shape[1] // 2
        y_f = fs["Y"][:, 0]
        ax4.plot(fs["u"][:, ix], y_f, color="#111827", lw=2.0, label="True Explicit $u_x$")
        ax4.plot(d["u_rec"][:, ix], y_f, color="#dc2626", lw=1.5, ls="--", label="Two-Scale Reconstructed")
        ax4.plot(d["uh_f"][:, ix], y_f, color="#059669", lw=2.2, ls=":", label="Homogenized Darcy $u_{\\mathrm{hom}}$")
        ax4.set_xlabel(r"$u_x(x=1.0, y)$")
        ax4.set_ylabel(r"$y$")
        ax4.set_ylim(0, 2.0)
        ax4.grid(True, alpha=0.3)
        if r_i == 0:
            ax4.set_title(headers2[4], fontweight="bold")
            ax4.legend(fontsize=7.3, loc="upper right", framealpha=0.92)

    fig.suptitle("Experiment 2: Superficial Darcy Flow vs. Pore-Scale Explicit Jets — Exact First-Order Two-Scale Reconstruction Collapses Pointwise Error ~10×", fontsize=12.4, fontweight="bold", y=0.97)
    fig.savefig(os.path.join(fig_dir, "fig02_twoscale_velocity_reconstruction.png"), bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # FIG 3: Exp 3 — Rotation in Fixed Square Lattice (theta = 0..90 deg)
    # -------------------------------------------------------------------------
    print("Rendering fig03_rotation_and_lattice_mismatch.png ...", flush=True)
    rows3 = summary["exp3_rotation_mismatch"]
    mic3 = cache["exp3"]["micro"]
    angs = [r["theta_deg"] for r in rows3]

    fig = plt.figure(figsize=(15.6, 9.6), dpi=190)
    outer3 = GridSpec(2, 1, height_ratios=[1.1, 0.95], hspace=0.38)
    gs3_top = outer3[0].subgridspec(1, 3, wspace=0.32)

    # (a) Permeability tensor components vs theta
    ax = fig.add_subplot(gs3_top[0, 0])
    ax.plot(angs, [r["c00_exact"] for r in rows3], "o-", color="#2563eb", lw=2.0, label="Exact Fixed-Lattice $C_{xx}(\\theta)$")
    ax.plot(angs, [r["cxx_rot_approx"] for r in rows3], "o--", color="#93c5fd", lw=1.7, label="Rot-Approx $[R C(0) R^T]_{xx}$")
    ax.plot(angs, [r["c01_exact"] for r in rows3], "s-", color="#dc2626", lw=2.0, label="Exact Fixed-Lattice $C_{xy}(\\theta)$")
    ax.plot(angs, [r["cxy_rot_approx"] for r in rows3], "s--", color="#fca5a5", lw=1.7, label="Rot-Approx $[R C(0) R^T]_{xy}$")
    ax.set_xlabel(r"Obstacle Rotation Angle $\theta$ (deg)")
    ax.set_ylabel("Dimensionless Unit-Cell Permeability")
    ax.set_title("(a) Tensor Distortion Inside Fixed Square Lattice", fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.3, loc="best", framealpha=0.92)

    # (b) Macro Pumping Power J vs theta: Explicit vs Exact Fixed-Lattice vs Rot-Approx
    ax = fig.add_subplot(gs3_top[0, 1])
    ax.plot(angs, [r["J_fs_pump"] for r in rows3], "ko-", lw=2.2, ms=6.0, label="Explicit Assembled 200×200 $J_{\\mathrm{pump}}$")
    ax.plot(angs, [r["J_hom_exact"] for r in rows3], "s-", color="#059669", lw=2.0, ms=6.0, label="Exact Fixed-Lattice Tensor $C(\\theta)$")
    ax.plot(angs, [r["J_hom_rot_approx"] for r in rows3], "^--", color="#dc2626", lw=2.0, ms=6.0, label="TOMAS Rot-Approx $R(\\theta) C(0) R(\\theta)^T$")
    ax.set_xlabel(r"Obstacle Rotation Angle $\theta$ (deg)")
    ax.set_ylabel("Macro Pumping Power $J$")
    ax.set_title("(b) Power Prediction Error Peaks at $\\theta = 30^\\circ\\text{--}60^\\circ$", fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.3, loc="upper right", framealpha=0.92)

    # (c) Relative Power Error & Tensor Frob Mismatch (%)
    ax = fig.add_subplot(gs3_top[0, 2])
    ax.plot(angs, [r["tensor_frob_mismatch_pct"] for r in rows3], "d-", color="#7c3aed", lw=2.0, label="Unit-Cell Tensor Frob Mismatch (%)")
    ax.plot(angs, [abs(r["err_J_rot_approx_pct"]) for r in rows3], "^--", color="#dc2626", lw=2.0, label="Rot-Approx Macro $|\\Delta J/J|$ (%)")
    ax.plot(angs, [abs(r["err_J_exact_pct"]) for r in rows3], "s-", color="#059669", lw=2.2, label="Fixed-Lattice Exact Macro $|\\Delta J/J|$ (%)")
    ax.set_xlabel(r"Obstacle Rotation Angle $\theta$ (deg)")
    ax.set_ylabel("Relative Error (%)")
    ax.set_ylim(-2, max(max(abs(r["err_J_rot_approx_pct"]) for r in rows3), 65) * 1.32)
    ax.set_title("(c) Eliminating Rotation Error via $C_{\\mathrm{true}}(\\theta)$", fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.3, loc="upper right", framealpha=0.92)

    # Bottom row: Micro-scale pore-throat flow at 0 deg, 30 deg, 45 deg
    gs3_bot = outer3[1].subgridspec(1, 3, wspace=0.28)
    xs_u = np.linspace(-1.0, 1.0, 151)
    xc_u = np.linspace(-1.0 + 1.0 / 150, 1.0 - 1.0 / 150, 150)
    for idx_m, deg in enumerate([0, 30, 45]):
        md = mic3[deg]
        f = md["fields"]
        ax = fig.add_subplot(gs3_bot[0, idx_m])
        im = ax.imshow(f["umag1"], origin="lower", extent=[-1, 1, -1, 1], cmap="turbo", interpolation="bilinear")
        ax.contour(xc_u, xc_u, f["fluid_mask"], levels=[0.5], colors="white", linewidths=1.0)
        # Mask solid interior for clean streamlines
        fm = f["fluid_mask"] > 0
        nf = np.zeros((151, 151), dtype=bool)
        nf[:-1, :-1] |= fm; nf[1:, :-1] |= fm; nf[:-1, 1:] |= fm; nf[1:, 1:] |= fm
        u1m = np.where(nf, f["u1"], np.nan)
        v1m = np.where(nf, f["v1"], np.nan)
        ax.streamplot(xs_u[::3], xs_u[::3], u1m[::3, ::3], v1m[::3, ::3], color=(1, 1, 1, 0.8), density=0.9, linewidth=0.65, arrowsize=0.65)
        ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        _add_cbar(ax, im, label=r"$|\mathbf{u}^{(1)}|$", size="5.5%", pad=0.04)
        row_d = [r for r in rows3 if r["theta_deg"] == deg][0]
        ax.set_title(
            f"$\\theta = {deg}^\\circ$ in Fixed Square Cell\n"
            f"Exact $C_{{xx}}={row_d['c00_exact']:.4f}, C_{{xy}}={row_d['c01_exact']:+.4f}$ | "
            f"RotApprox $C_{{xy}}={row_d['cxy_rot_approx']:+.4f}$",
            fontsize=8.4, fontweight="bold",
        )

    fig.suptitle("Experiment 3 (Source 2): Local-Frame Tensor Rotation $R(\\theta)C(0)R(\\theta)^T$ vs. Real Fixed-Lattice Periodicity", fontsize=12.6, fontweight="bold", y=0.96)
    fig.savefig(os.path.join(fig_dir, "fig03_rotation_and_lattice_mismatch.png"), bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # FIG 4: Exp 4 — Spatial Heterogeneity, Open-Fluid Phantom Drag & Rasterization
    # -------------------------------------------------------------------------
    print("Rendering fig04_heterogeneity_grading_and_rasterization.png ...", flush=True)
    c4 = cache["exp4"]
    het = c4["het"]
    op = c4["open"]
    ms = c4["mesh"]

    fig = plt.figure(figsize=(16.8, 10.6), dpi=190)
    outer4 = GridSpec(2, 1, height_ratios=[1.1, 0.95], hspace=0.40)

    # Top row: 4 heterogeneous cases showing Explicit Flow + Cell-Avg Error Map overlay (2x4? Better: 4 cols of error heatmaps!)
    gs4_top = outer4[0].subgridspec(1, 4, wspace=0.30)
    het_keys = ["uniform", "smooth_graded", "step_interface", "curved_louver"]
    for col, k4 in enumerate(het_keys):
        d = het[k4]
        ax = fig.add_subplot(gs4_top[0, col])
        u_rel_map = 100.0 * d["u_diff_map"] / max(float(np.mean(d["fs"]["U_cell"])), 1e-8)
        im = ax.imshow(u_rel_map, origin="lower", extent=[0, 2, 0, 2], cmap="inferno", vmin=0, vmax=28.0, aspect="equal")
        xc = np.linspace(1.0 / d["fs"]["nx"], 2.0 - 1.0 / d["fs"]["nx"], d["fs"]["nx"])
        ax.contour(xc, xc, d["fs"]["fluid_mask"], levels=[0.5], colors="cyan", linewidths=0.45, alpha=0.85)
        ax.set_xticks([]); ax.set_yticks([])
        _add_cbar(ax, im, label="Cell Vel Err (%)" if col == 3 else "", size="5.5%", pad=0.04)
        ax.set_title(
            f"{d['label']}\n$|\\Delta J/J|={abs(d['err_J']):.1f}\\%$, Int Vel $L_2={d['err_u_int']:.1f}\\%$",
            fontsize=8.6, fontweight="bold",
        )

    # Bottom row: 3 quantitative bar/line charts (Heterogeneity summary, Open-Fluid Phantom Drag, Mesh Convergence)
    gs4_bot = outer4[1].subgridspec(1, 3, wspace=0.34)

    # (e) Heterogeneity error comparison bar chart
    ax = fig.add_subplot(gs4_bot[0, 0])
    x4 = np.arange(4)
    j_errs4 = [abs(het[k]["err_J"]) for k in het_keys]
    u_errs4 = [het[k]["err_u_int"] for k in het_keys]
    ax.bar(x4 - 0.19, j_errs4, 0.38, color="#2563eb", alpha=0.9, label="Macro Power $|\\Delta J/J|$ (%)")
    ax.bar(x4 + 0.19, u_errs4, 0.38, color="#d97706", alpha=0.9, label="Interior Cell Vel $L_2$ (%)")
    for i, (je, ue) in enumerate(zip(j_errs4, u_errs4)):
        ax.text(x4[i] - 0.19, je + 0.3, f"{je:.1f}%", ha="center", va="bottom", fontsize=7.2, color="#1d4ed8")
        ax.text(x4[i] + 0.19, ue + 0.3, f"{ue:.1f}%", ha="center", va="bottom", fontsize=7.2, color="#92400e", fontweight="bold")
    ax.set_xticks(x4); ax.set_xticklabels(["Uniform", "Smooth\nGraded", "Sharp\nStep Jump", "Curved\nLouvers"], fontsize=8.0)
    ax.set_ylabel("Discrepancy vs. Explicit (%)")
    ax.set_ylim(0, max(max(j_errs4), max(u_errs4)) * 1.32)
    ax.set_title("(e) Source 4: Periodicity Violation Error", fontweight="bold")
    ax.legend(fontsize=7.4, loc="upper left", framealpha=0.92)
    ax.grid(axis="y", alpha=0.3)

    # (f) Open-Fluid Single-Pixel Singularity (Phantom Drag)
    ax = fig.add_subplot(gs4_bot[0, 1])
    op_labs = ["True Empty\nChannel", "Homog Masked\n($P=0$)", "Unmasked\nTOMAS ($\\varepsilon=1$)", "Unmasked\n$\\varepsilon^2$ ($2/12$)"]
    op_vals = [op["J_true_empty"], op["J_masked_P0"], op["J_unmasked_tomas_eps1"], op["J_unmasked_eps2"]]
    bars = ax.bar(np.arange(4), op_vals, 0.55, color=["#111827", "#059669", "#f59e0b", "#dc2626"], alpha=0.9)
    ax.set_yscale("log")
    for i, v in enumerate(op_vals):
        ax.text(i, v * 1.18, f"{v:.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_xticks(np.arange(4)); ax.set_xticklabels(op_labs, fontsize=7.8)
    ax.set_ylabel("Empty-Channel Power $J$ (log)")
    ax.set_ylim(1.0, max(op_vals) * 3.5)
    ax.set_title(f"(f) Source 5a: Open-Cell 1-Pixel Phantom Drag ({op['phantom_ratio_eps2']:.0f}×!)", fontweight="bold")
    ax.grid(axis="y", alpha=0.3, which="both")

    # (g) Explicit Rasterization Mesh Convergence (Diffuser Gamma=60)
    ax = fig.add_subplot(gs4_bot[0, 2])
    srs = [m["sub_res"] for m in ms]
    ax.plot(srs, [m["J_pump"] for m in ms], "ko-", lw=2.1, label="Total Pumping Power $J_{\\mathrm{pump}}$")
    ax.plot(srs, [m["J_visc_brink"] for m in ms], "s--", color="#2563eb", lw=1.9, label="Viscous + Brinkman $J_{\\mathrm{vb}}$")
    ax_r = ax.twinx()
    ax_r.plot(srs, [m["stab_share_pct"] for m in ms], "^:", color="#dc2626", lw=1.8, label="PSPG Stab Share (%)")
    ax.set_xlabel("Sub-Cell Raster Resolution (sub_res per Macro Cell)")
    ax.set_ylabel("Explicit Stokes Power $J$")
    ax_r.set_ylabel("PSPG Stabilization Share (%)", color="#dc2626")
    ax.set_title("(g) Source 5b: Rasterization & PSPG Convergence (Diffuser $\\Gamma=60$)", fontweight="bold")
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax_r.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="center right", fontsize=7.2, framealpha=0.92)
    ax.grid(True, alpha=0.3)

    fig.suptitle("Experiment 4 (Sources 4 & 5): Spatial Non-Periodicity, Open-Fluid Phantom Drag & Sub-Pixel Rasterization", fontsize=12.6, fontweight="bold", y=0.96)
    fig.savefig(os.path.join(fig_dir, "fig04_heterogeneity_grading_and_rasterization.png"), bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # FIG 5: Exp 5 — Complete M0 -> M1 -> M2 -> M3 -> M4 -> Explicit Waterfall on 6 Real TOMAS Designs!
    # -------------------------------------------------------------------------
    print("Rendering fig05_real_designs_waterfall_decomposition.png ...", flush=True)
    wf = summary["exp5_real_waterfall"]
    c5 = cache["exp5"]
    keys5 = ["bent_vol", "bent_area", "diff_g60", "diff_g80", "bifurc_m2", "dbl_vol"]
    labs5 = [c5[k]["label"] for k in keys5]

    fig = plt.figure(figsize=(17.2, 12.2), dpi=190)
    outer5 = GridSpec(3, 1, height_ratios=[1.12, 1.0, 1.0], hspace=0.40)

    # Row 0: 2 wide quantitative charts (Waterfall Power Progression & Cell-Avg Velocity Error Progression)
    gs5_r0 = outer5[0].subgridspec(1, 2, wspace=0.26)

    ax_j = fig.add_subplot(gs5_r0[0, 0])
    x5 = np.arange(len(keys5))
    bw = 0.135
    model_defs = [
        ("J_M0_tomas_raw", "M0: Raw TOMAS ($\\varepsilon=1$)", "#94a3b8"),
        ("J_M1_eps2", "M1: + $\\varepsilon^2$ Scaling", "#ef4444"),
        ("J_M2_open_mask", "M2: + Open-Cell Mask", "#f59e0b"),
        ("J_M3_fixed_lattice_150", "M3: + Exact $C_{150}(\\theta)$", "#3b82f6"),
        ("J_M4_matched_subres", "M4: + Matched $C_{\\mathrm{sub}}(\\theta)$", "#10b981"),
        ("J_explicit_pump", "Truth: Explicit Assembled $J_{\\mathrm{pump}}$", "#111827"),
    ]
    for idx_m, (fld, mlab, mcol) in enumerate(model_defs):
        vals = [wf[k][fld] for k in keys5]
        ax_j.bar(x5 + (idx_m - 2.5) * bw, vals, bw, color=mcol, alpha=0.92, label=mlab)
    ax_j.set_yscale("log")
    ax_j.set_xticks(x5); ax_j.set_xticklabels(labs5, fontsize=8.0)
    ax_j.set_ylabel("Total Pumping Power $J$ (log scale)")
    ax_j.set_ylim(2.0, max(wf[k]["J_M1_eps2"] for k in keys5) * 4.2)
    ax_j.set_title("(a) Power Attribution Waterfall (M0 → M1 → M2 → M3 → M4 → Explicit Truth)", fontweight="bold")
    ax_j.legend(loc="upper left", ncol=2, fontsize=7.2, framealpha=0.92)
    ax_j.grid(axis="y", alpha=0.3, which="both")

    ax_u = fig.add_subplot(gs5_r0[0, 1])
    u_defs = [
        ("u_cell_err_M0_pct", "M0: Raw TOMAS ($\\varepsilon=1$)", "#94a3b8"),
        ("u_cell_err_M1_pct", "M1: + $\\varepsilon^2$ (Unmasked)", "#ef4444"),
        ("u_cell_err_M2_pct", "M2: + Open-Cell Mask", "#f59e0b"),
        ("u_cell_err_M3_pct", "M3: + Exact $C_{150}(\\theta)$", "#3b82f6"),
        ("u_cell_err_M4_pct", "M4: + Matched $C_{\\mathrm{sub}}(\\theta)$", "#10b981"),
    ]
    bw2 = 0.16
    for idx_m, (fld, mlab, mcol) in enumerate(u_defs):
        vals = [wf[k][fld] for k in keys5]
        ax_u.bar(x5 + (idx_m - 2.0) * bw2, vals, bw2, color=mcol, alpha=0.92, label=mlab)
        if idx_m in (0, 4):
            for i_k, v in enumerate(vals):
                ax_u.text(x5[i_k] + (idx_m - 2.0) * bw2, v + 0.8, f"{v:.0f}%", ha="center", va="bottom",
                          fontsize=6.5, fontweight="bold" if idx_m == 4 else "normal", color="#065f46" if idx_m == 4 else "#475569")
    ax_u.set_xticks(x5); ax_u.set_xticklabels(labs5, fontsize=8.0)
    ax_u.set_ylabel("Cell-Averaged Velocity $L_2$ Error vs. Explicit (%)")
    ax_u.set_ylim(0, max(max(wf[k]["u_cell_err_M0_pct"], wf[k]["u_cell_err_M3_pct"]) for k in keys5) * 1.32)
    ax_u.set_title("(b) Macro Cell-Averaged Velocity Error Collapse Across 6 Real Devices", fontweight="bold")
    ax_u.legend(loc="upper right", ncol=2, fontsize=7.2, framealpha=0.92)
    ax_u.grid(axis="y", alpha=0.3)

    # Row 1 & Row 2: Visual Field Comparison on Diffuser Gamma=80 & Double Pipe Vol=0.50
    # Columns: M0 (Raw TOMAS) | M4 (Calibrated Physical Homog) | Explicit Cell-Avg | Explicit Full-Scale | Residual |u_M4 - u_fs_cell|
    vis_headers = [
        "M0: Raw TOMAS ($\\varepsilon=1$)\nCell-Avg $|\\mathbf{u}|$",
        "M4: Full Physical Homog\nCell-Avg $|\\mathbf{u}|$",
        "Explicit Assembled Truth\nCell-Avg $|\\bar{\\mathbf{u}}_{\\mathrm{fs}}|$",
        "Explicit Assembled Truth\nPore-Scale $|\\mathbf{u}_{\\mathrm{fs}}|$",
        "Irreducible Multiscale Residual\n$|\\mathbf{u}_{\\mathrm{M4}} - \\bar{\\mathbf{u}}_{\\mathrm{fs}}|$",
    ]
    for row_i, (k_vis, title_v) in enumerate([("diff_g80", "Diffuser $\\Gamma=80$ (15×15)"), ("dbl_vol", "Double Pipe $v_f\\leq 0.50$ (27×18)")]):
        gs_v = outer5[row_i + 1].subgridspec(1, 5, wspace=0.28)
        rec = c5[k_vis]
        m0, m4, fs = rec["m0"], rec["m4"], rec["fs"]
        lx_v, ly_v = rec["lx"], rec["ly"]
        vmax_c = max(float(np.max(fs["U_cell"])), float(np.max(m4["U_cell"])))
        mt = rec["metrics"]

        ax0 = fig.add_subplot(gs_v[0, 0])
        im0 = ax0.imshow(m0["U_cell"], origin="lower", extent=[0, lx_v, 0, ly_v], cmap="turbo", vmin=0, vmax=vmax_c, aspect="equal")
        ax0.set_xticks([]); ax0.set_yticks([])
        ax0.set_ylabel(f"{title_v}\nJ: {mt['J_M0_tomas_raw']:.1f} → {mt['J_M4_matched_subres']:.0f} vs {mt['J_explicit_pump']:.0f}", fontsize=8.4, fontweight="bold", labelpad=8)
        ax0.set_xlabel(f"Vel L2={mt['u_cell_err_M0_pct']:.1f}%, J err={mt['err_J_M0_pct']:+.0f}%", fontsize=7.5)
        _add_cbar(ax0, im0, size="5.5%", pad=0.04)
        if row_i == 0: ax0.set_title(vis_headers[0], fontweight="bold")

        ax1 = fig.add_subplot(gs_v[0, 1])
        im1 = ax1.imshow(m4["U_cell"], origin="lower", extent=[0, lx_v, 0, ly_v], cmap="turbo", vmin=0, vmax=vmax_c, aspect="equal")
        ax1.set_xticks([]); ax1.set_yticks([])
        ax1.set_xlabel(f"Vel L2={mt['u_cell_err_M4_pct']:.1f}%, J err={mt['err_J_M4_pct']:+.1f}%", fontsize=7.5, fontweight="bold", color="#065f46")
        _add_cbar(ax1, im1, size="5.5%", pad=0.04)
        if row_i == 0: ax1.set_title(vis_headers[1], fontweight="bold")

        ax2 = fig.add_subplot(gs_v[0, 2])
        im2 = ax2.imshow(fs["U_cell"], origin="lower", extent=[0, lx_v, 0, ly_v], cmap="turbo", vmin=0, vmax=vmax_c, aspect="equal")
        ax2.set_xticks([]); ax2.set_yticks([])
        ax2.set_xlabel(f"Truth Cell-Avg max={np.max(fs['U_cell']):.2f}", fontsize=7.5)
        _add_cbar(ax2, im2, size="5.5%", pad=0.04)
        if row_i == 0: ax2.set_title(vis_headers[2], fontweight="bold")

        ax3 = fig.add_subplot(gs_v[0, 3])
        im3 = ax3.imshow(fs["U_mag"], origin="lower", extent=[0, lx_v, 0, ly_v], cmap="turbo", vmin=0, vmax=float(np.max(fs["U_mag"])), aspect="equal")
        xc = np.linspace(0.5 * lx_v / fs["nx"], lx_v - 0.5 * lx_v / fs["nx"], fs["nx"])
        yc = np.linspace(0.5 * ly_v / fs["ny"], ly_v - 0.5 * ly_v / fs["ny"], fs["ny"])
        ax3.contour(xc, yc, fs["fluid_mask"], levels=[0.5], colors="white", linewidths=0.35, alpha=0.8)
        ax3.set_xticks([]); ax3.set_yticks([])
        ax3.set_xlabel(f"Pore-Jet max|u|={fs['max_velocity']:.2f} ({fs['nx']}×{fs['ny']})", fontsize=7.5)
        _add_cbar(ax3, im3, size="5.5%", pad=0.04)
        if row_i == 0: ax3.set_title(vis_headers[3], fontweight="bold")

        ax4 = fig.add_subplot(gs_v[0, 4])
        res_c = np.sqrt((m4["u_cell"] - fs["u_cell"]) ** 2 + (m4["v_cell"] - fs["v_cell"]) ** 2)
        im4 = ax4.imshow(res_c, origin="lower", extent=[0, lx_v, 0, ly_v], cmap="inferno", vmin=0, vmax=0.40 * vmax_c, aspect="equal")
        ax4.set_xticks([]); ax4.set_yticks([])
        ax4.set_xlabel("Finite-$\\varepsilon$ BL & Non-Periodic Grading", fontsize=7.4)
        _add_cbar(ax4, im4, size="5.5%", pad=0.04)
        if row_i == 0: ax4.set_title(vis_headers[4], fontweight="bold")

    fig.suptitle("Experiment 5: Complete Quantitative Waterfall Attribution on 6 Real Optimized TOMAS Devices (M0 → M4 vs. Explicit Stokes)", fontsize=12.8, fontweight="bold", y=0.96)
    fig.savefig(os.path.join(fig_dir, "fig05_real_designs_waterfall_decomposition.png"), bbox_inches="tight")
    plt.close(fig)

    print("All 5 verification study figures rendered successfully!", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot-only", action="store_true", help="Re-render figures from saved cache")
    args = parser.parse_args()

    res_dir = os.path.join(STUDY_DIR, "results")
    fig_dir = os.path.join(STUDY_DIR, "figures")
    cache_path = os.path.join(STUDY_DIR, "cache_study.pt")

    if args.plot_only and os.path.exists(cache_path):
        print(f"Loading cached verification study from {cache_path} ...", flush=True)
        cache = torch.load(cache_path, weights_only=False)
    else:
        cache = run_all_experiments(cache_path, res_dir)

    plot_all_study_figures(cache, fig_dir)


if __name__ == "__main__":
    main()
