"""Controlled Apples-to-Apples Fresh Recomputation & Side-by-Side Visual Comparison (Square Lattice Only).

Re-runs ALL 5 Square-lattice methods from scratch under strictly identical settings (nn_seed=2026,
same meshes, same targets, same 150x150 exact FEA audit, and same 300x300 / 256x256 explicit Stokes):
  M1. Calibrated 2D VAE                (vae_bundle_calibrated.pt)
  M2. Geom-ResNet V1 (smooth_m2)       (geom_resnet_ensemble.pt, Star-Free m_eff=2)
  M3. Geom-ResNet V2+AL (smooth_m2)    (geom_resnet_v2_al_final.pt, Star-Free m_eff=2)
  M4. Geom-ResNet V2+AL (smooth_low_m) (geom_resnet_v2_al_final.pt, 3-Head m_eff in {2,4,6})
  M5. Current Flagship Engine (Square) (Stage-1 -> Stage-1.5 DKL+TR+Bimodal Fab -> Stage-2 8D AutoBal TuRBO-1)

Benchmarks (100% freshly computed, zero cached old numbers):
  1. Bent Pipe Sec 3.3b (20x60 = 1,200 cells, Gamma >= 75.69) + full 1,200-cell 150x150 audit
  2. Diffuser Sec 3.4/3.5 (15x15 = 225 cells, Gamma = 60 & 80) + 150x150 audit + 300x300 Explicit Stokes
  3. Bifurcated Pipe Sec 3.7 (16x16 = 256 cells, Gamma >= 70) + 150x150 audit + 256x256 Explicit Stokes

Outputs:
  - results/fresh_recompute_square_comparison.json
  - figures/fig_fresh_recompute_bent_pipe.png
  - figures/fig_fresh_recompute_diffuser.png
  - figures/fig_fresh_recompute_bifurcated.png
  - figures/fig_fresh_recompute_master_summary.png
"""

import json
import os
import sys
import time
import numpy as np
import torch

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from tomas import supershape as ss
from tomas.homogenizer import homogenize_batch_parallel
from tomas.fluid_solver import Q2Q1Mesh, BoundingBox, FluidProblem, FastFluidSolver
from tomas.enhanced_surrogate import load_calibrated_vae_bundle
from tomas.geom_resnet_surrogate import load_geom_resnet
from tomas.optimizer import OptConfig, ConstraintType, run_multiscale_optimization
from tomas.geom_optimizer import DirectOptConfig, run_direct_geom_optimization
from tomas.hybrid_fullscale_turbo import FastExplicitStokesSolver
from tomas.flagship_engine import FlagshipConfig, FlagshipThermalFluidEngine
from tomas.plotting import draw_multiscale_design_on_ax, draw_zoom_inset


SEED = 2026
NUM_WORKERS = 16

METHOD_ORDER = [
    "M1_Calib_2DVAE",
    "M2_V1_smooth_m2",
    "M3_V2AL_smooth_m2",
    "M4_V2AL_smooth_low_m",
    "M5_Flagship_Square",
]
METHOD_LABELS = {
    "M1_Calib_2DVAE": "(1) Calibrated 2D VAE",
    "M2_V1_smooth_m2": "(2a) Geom-ResNet V1\n(Star-Free m=2)",
    "M3_V2AL_smooth_m2": "(2b) V2+AL\n(Star-Free m=2)",
    "M4_V2AL_smooth_low_m": "(2c) V2+AL\n(smooth_low_m)",
    "M5_Flagship_Square": "(3) Flagship Square\n(S1.5 Bimodal + S2 8D)",
}
METHOD_SHORT = {
    "M1_Calib_2DVAE": "Calib\n2D VAE",
    "M2_V1_smooth_m2": "V1\nm=2",
    "M3_V2AL_smooth_m2": "V2+AL\nm=2",
    "M4_V2AL_smooth_low_m": "V2+AL\nlow_m",
    "M5_Flagship_Square": "Flagship\nSquare",
}
METHOD_COLORS = {
    "M1_Calib_2DVAE": "#ef4444",
    "M2_V1_smooth_m2": "#f59e0b",
    "M3_V2AL_smooth_m2": "#d97706",
    "M4_V2AL_smooth_low_m": "#2563eb",
    "M5_Flagship_Square": "#059669",
}


def audit_square_design_150(
    solver: FastFluidSolver,
    sp6: np.ndarray,
    theta: np.ndarray,
    pred_J: float,
    pred_C00: np.ndarray,
    pred_C11: np.ndarray,
    perim_scale: float = 2.0,
) -> dict:
    """Exact 150x150 FEA + Shapely audit for ANY Square-lattice multiscale design."""
    N = len(sp6)
    mstr = ss.SuperShapes.from_6params(sp6)
    polys, _ = ss.super_shape_to_shapely_polygon(mstr, shape_rotation_rad=np.zeros(N), prune_out_intersecting_shapes=False)
    true_vf = ss.compute_shapely_polygon_area(polys) / 4.0
    true_per = ss.compute_shapely_polygon_perimeter(polys) / 4.0
    imgs = ss.project_shapely_polygons_to_density(polys, nelx=150, nely=150, flip_inside_out=True)
    c00_t, c11_t, _, _ = homogenize_batch_parallel(
        imgs, nelx=150, nely=150, lx=1.0, ly=1.0, phi=90.0, exact_integral=False,
        num_workers=NUM_WORKERS, threads_per_worker=1, mtype=-2, chunk_size=max(12, N // 32),
    )
    c00_e = c00_t + 1e-6
    c11_e = c11_t + 1e-6
    with torch.no_grad():
        J_t, _ = solver.solve_and_objective(
            torch.tensor(c00_e, dtype=torch.float64),
            torch.tensor(c11_e, dtype=torch.float64),
            torch.tensor(theta, dtype=torch.float64),
        )
        true_J = float(J_t.item())

    e0 = 100.0 * np.abs(pred_C00 - c00_e) / np.maximum(c00_e, 1e-12)
    e1 = 100.0 * np.abs(pred_C11 - c11_e) / np.maximum(c11_e, 1e-12)
    frob = 100.0 * np.sqrt((pred_C00 - c00_e) ** 2 + (pred_C11 - c11_e) ** 2) / np.sqrt(c00_e**2 + c11_e**2 + 1e-24)

    solid_ok = int(np.sum(true_vf >= 0.03))
    void_ok = int(np.sum(true_vf <= 0.005))
    true_G = float(np.sum(solver.mesh.elem_dx * perim_scale * true_per))
    return {
        "pred_J": float(pred_J),
        "true_J": true_J,
        "rel_err_J_pct": float(100.0 * abs(pred_J - true_J) / max(true_J, 1e-12)),
        "true_Gamma": true_G,
        "true_fluid_vf": float(np.mean(1.0 - true_vf)),
        "c00_med_err_pct": float(np.median(e0)),
        "c00_p90_err_pct": float(np.percentile(e0, 90)),
        "c11_med_err_pct": float(np.median(e1)),
        "c11_p90_err_pct": float(np.percentile(e1, 90)),
        "frob_med_err_pct": float(np.median(frob)),
        "frob_p90_err_pct": float(np.percentile(frob, 90)),
        "solid_printable_pct": float(100.0 * solid_ok / N),
        "clean_void_pct": float(100.0 * void_ok / N),
        "mfg_yield_pct": float(100.0 * (solid_ok + void_ok) / N),
    }


def eval_explicit_stokes(problem: FluidProblem, nelx: int, nely: int, sub_res: int, sp6: np.ndarray, theta: np.ndarray) -> dict:
    fs = FastExplicitStokesSolver(problem, nelx, nely, sub_res=sub_res, lx=2.0, ly=2.0, clear_io_cols=True)
    res = fs.solve_from_params(sp6, theta, return_fields=True)
    fs.close()
    # Also compute bimodal manufacturable yield (solid >= 0.03 OR clean void <= 0.005)
    mstr = ss.SuperShapes.from_6params(sp6)
    polys, _ = ss.super_shape_to_shapely_polygon(mstr, prune_out_intersecting_shapes=False)
    vf = ss.compute_shapely_polygon_area(polys) / 4.0
    res["solid_printable_pct"] = float(100.0 * np.mean(vf >= 0.03))
    res["clean_void_pct"] = float(100.0 * np.mean(vf <= 0.005))
    res["mfg_yield_pct"] = float(100.0 * np.mean((vf >= 0.03) | (vf <= 0.005)))
    return res


def plot_velocity_with_pins(ax, res_fs: dict, title: str, vmax: float = 3.6):
    umag = res_fs["U_mag"]
    fmask = res_fs["fluid_mask"]
    ny, nx = fmask.shape
    X, Y = res_fs["X"], res_fs["Y"]
    lx, ly = float(X.max()), float(Y.max())
    im = ax.imshow(umag, origin="lower", extent=[0, lx, 0, ly], cmap="turbo", vmin=0.0, vmax=vmax, interpolation="bilinear")
    solid_rgba = np.zeros((ny, nx, 4), dtype=np.float32)
    solid_rgba[fmask == 0] = [0.10, 0.12, 0.16, 0.92]
    ax.imshow(solid_rgba, origin="lower", extent=[0, lx, 0, ly], interpolation="nearest")
    ax.set_title(title, fontsize=8.4, fontweight="bold", pad=4)
    ax.set_xticks([]); ax.set_yticks([])
    return im


def strip_for_json(d: dict) -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, np.ndarray):
            continue
        if isinstance(v, dict):
            out[k] = strip_for_json(v)
        elif isinstance(v, (np.floating, float)):
            out[k] = float(v)
        elif isinstance(v, (np.integer, int)):
            out[k] = int(v)
        elif isinstance(v, (np.bool_, bool)):
            out[k] = bool(v)
        else:
            out[k] = v
    return out


def run_all_5_methods_on_problem(
    problem: FluidProblem,
    nelx: int,
    nely: int,
    lx: float,
    ly: float,
    sym_x_axis: bool,
    desired_perimeter: float,
    alpha0: float,
    del_alpha: float,
    cal_vae, max_f, min_f,
    surr_v1, surr_v2,
    engine: FlagshipThermalFluidEngine,
    run_explicit_sub_res: int = 0,
    max_radius: float = 750.0,
    min_radius: float = 15.0,
    stage2_evals: int = 64,
) -> dict:
    """Freshly run all 5 Square-lattice methods on the exact same problem with nn_seed=SEED."""
    mesh = Q2Q1Mesh(nelx, nely, BoundingBox(0.0, 0.0, lx, ly))
    solver = FastFluidSolver(mesh, problem, cell_scale_eps=1.0)
    results = {}

    # --- M1: Calibrated 2D VAE ---
    print(f"  [M1 Calibrated 2D VAE] {problem.name} Gamma={desired_perimeter}...", flush=True)
    cfg1 = OptConfig(
        num_epochs=301, lr=4e-3, alpha0=alpha0, del_alpha=del_alpha,
        constraint_type=ConstraintType.PERIMETER, desired_perimeter=desired_perimeter,
        sym_x_axis=sym_x_axis, sym_y_axis=False, max_radius=max_radius, min_radius=min_radius,
        nn_seed=SEED, print_every=300,
    )
    r1 = run_multiscale_optimization(solver, cal_vae, max_f, min_f, cfg1)
    f1 = r1["final"]
    a1 = audit_square_design_150(solver, f1["shape_params_6"], f1["theta"], f1["dissipated_power"], f1["C00"], f1["C11"])
    results["M1_Calib_2DVAE"] = {"sp6": f1["shape_params_6"], "theta": f1["theta"], "audit_150": a1, "opt_sec": r1["elapsed_sec"]}

    # --- M2: Geom-ResNet V1 (smooth_m2) ---
    print(f"  [M2 Geom-ResNet V1 smooth_m2] {problem.name} Gamma={desired_perimeter}...", flush=True)
    cfg2 = DirectOptConfig(
        mode="smooth_m2", lattice_mode="square", num_epochs=301, lr=4e-3, alpha0=alpha0, del_alpha=del_alpha,
        constraint_type=ConstraintType.PERIMETER, desired_perimeter=desired_perimeter,
        sym_x_axis=sym_x_axis, sym_y_axis=False, max_radius=max_radius, min_radius=min_radius,
        nn_seed=SEED, print_every=300,
    )
    r2 = run_direct_geom_optimization(solver, surr_v1, cfg2)
    f2 = r2["final"]
    a2 = audit_square_design_150(solver, f2["shape_params_6"], f2["theta"], f2["dissipated_power"], f2["C00"], f2["C11"])
    results["M2_V1_smooth_m2"] = {"sp6": f2["shape_params_6"], "theta": f2["theta"], "audit_150": a2, "opt_sec": r2["elapsed_sec"]}

    # --- M3: Geom-ResNet V2+AL (smooth_m2) ---
    print(f"  [M3 Geom-ResNet V2+AL smooth_m2] {problem.name} Gamma={desired_perimeter}...", flush=True)
    r3 = run_direct_geom_optimization(solver, surr_v2, cfg2)
    f3 = r3["final"]
    a3 = audit_square_design_150(solver, f3["shape_params_6"], f3["theta"], f3["dissipated_power"], f3["C00"], f3["C11"])
    results["M3_V2AL_smooth_m2"] = {"sp6": f3["shape_params_6"], "theta": f3["theta"], "audit_150": a3, "opt_sec": r3["elapsed_sec"]}

    # --- M4: Geom-ResNet V2+AL (smooth_low_m) ---
    print(f"  [M4 Geom-ResNet V2+AL smooth_low_m] {problem.name} Gamma={desired_perimeter}...", flush=True)
    cfg4 = DirectOptConfig(
        mode="smooth_low_m", lattice_mode="square", num_epochs=301, lr=4e-3, alpha0=alpha0, del_alpha=del_alpha,
        constraint_type=ConstraintType.PERIMETER, desired_perimeter=desired_perimeter,
        sym_x_axis=sym_x_axis, sym_y_axis=False, max_radius=max_radius, min_radius=min_radius,
        nn_seed=SEED, print_every=300,
    )
    r4 = run_direct_geom_optimization(solver, surr_v2, cfg4)
    f4 = r4["final"]
    a4 = audit_square_design_150(solver, f4["shape_params_6"], f4["theta"], f4["dissipated_power"], f4["C00"], f4["C11"])
    results["M4_V2AL_smooth_low_m"] = {"sp6": f4["shape_params_6"], "theta": f4["theta"], "audit_150": a4, "opt_sec": r4["elapsed_sec"]}

    # --- M5: Current Flagship Engine (Square: Stage-1 -> Stage-1.5 DKL+TR+Bimodal Fab -> Stage-2 8D AutoBal TuRBO) ---
    print(f"  [M5 Current Flagship Square] {problem.name} Gamma={desired_perimeter}...", flush=True)
    do_s2 = run_explicit_sub_res > 0
    cfg5 = FlagshipConfig(
        physics_mode="isothermal_stokes", problem=problem, lattice_mode="square",
        nelx=nelx, nely=nely, lx=lx, ly=ly, sym_x_axis=sym_x_axis,
        constraint_type=ConstraintType.PERIMETER, desired_perimeter=desired_perimeter,
        alpha0=alpha0, del_alpha=del_alpha, max_radius=max_radius, min_radius=min_radius,
        stage1_epochs=301, stage1_lr=4e-3, nn_seed=SEED,
        enable_stage15=True, tr_outer_rounds=2, cells_per_round=48, use_dkl_calibration=True,
        min_solid_vf=0.034, min_solid_vf_weight=320.0, bimodal_printability=True, void_solid_vf=0.005,
        tr_polish_epochs=81, tr_polish_lr=1.4e-3,
        enable_stage2=do_s2, stage2_mode="turbo1", stage2_max_evals=stage2_evals,
        stage2_sub_res=max(run_explicit_sub_res, 16),
        stage2_compact_8d=True, stage2_auto_balance_perimeter=True, stage2_seed=SEED,
    )
    r5 = engine.run_pipeline(cfg5)
    f15 = r5["stage15"]["final"]
    a15 = audit_square_design_150(solver, f15["shape_params_6"], f15["theta"], f15["dissipated_power"], f15["C00"], f15["C11"])
    if do_s2:
        sp_final = r5["stage2"]["best_sp6"]
        th_final = r5["stage2"]["best_theta"]
    else:
        sp_final = f15["shape_params_6"]
        th_final = f15["theta"]
    results["M5_Flagship_Square"] = {
        "sp6": sp_final,
        "theta": th_final,
        "sp6_s15": f15["shape_params_6"],
        "theta_s15": f15["theta"],
        "audit_150": a15,
        "opt_sec": r5["total_sec"],
    }
    solver.close()

    # Optional unified explicit full-scale Stokes evaluation across ALL 5 methods!
    if run_explicit_sub_res > 0:
        for mk in METHOD_ORDER:
            results[mk]["explicit"] = eval_explicit_stokes(
                problem, nelx, nely, run_explicit_sub_res, results[mk]["sp6"], results[mk]["theta"]
            )
            e = results[mk]["explicit"]
            a = results[mk]["audit_150"]
            print(
                f"    -> {mk:22s} | Macro J={a['true_J']:6.2f} (err {a['rel_err_J_pct']:.2f}%) | "
                f"Explicit J_fs={e['J_fs']:7.1f} | Gamma_fs={e['Gamma_fs']:5.1f} | "
                f"SolidFab={e['solid_printable_pct']:5.1f}% | MfgYield={e['mfg_yield_pct']:5.1f}%",
                flush=True,
            )
    else:
        for mk in METHOD_ORDER:
            a = results[mk]["audit_150"]
            print(
                f"    -> {mk:22s} | Macro J={a['true_J']:6.2f} (err {a['rel_err_J_pct']:.2f}%) | "
                f"Gamma={a['true_Gamma']:5.1f} | Frob P90={a['frob_p90_err_pct']:5.2f}% | "
                f"SolidFab={a['solid_printable_pct']:5.1f}% | MfgYield={a['mfg_yield_pct']:5.1f}%",
                flush=True,
            )
    return results


def plot_bent_pipe_comparison(bp_res: dict, out_path: str):
    """Side-by-side 5-method Bent Pipe (20x60) actual designs + zoom insets + quantitative bar chart."""
    fig = plt.figure(figsize=(19.0, 11.2), dpi=210)
    gs = GridSpec(2, 6, figure=fig, height_ratios=[1.55, 0.78], width_ratios=[1, 1, 1, 1, 1, 1.45],
                  hspace=0.30, wspace=0.22, left=0.03, right=0.96, top=0.90, bottom=0.06)

    for i, mk in enumerate(METHOD_ORDER):
        r = bp_res[mk]
        a = r["audit_150"]
        ax_m = fig.add_subplot(gs[0, i])
        ax_z = fig.add_subplot(gs[1, i])
        draw_multiscale_design_on_ax(ax_m, r["sp6"], r["theta"], nelx=20, nely=60, linewidth=0.18, num_div=72)
        draw_zoom_inset(ax_m, ax_z, r["sp6"], r["theta"], nelx=20, nely=60, x_cell_range=(2, 10), y_cell_range=(42, 50), linewidth=0.55)
        ax_m.set_title(
            f"{METHOD_LABELS[mk]}\nJ={a['true_J']:.2f} (err {a['rel_err_J_pct']:.2f}%) | Γ={a['true_Gamma']:.1f}\n"
            f"P90={a['frob_p90_err_pct']:.2f}% | Mfg={a['mfg_yield_pct']:.1f}%",
            fontsize=8.2, fontweight="bold", pad=4,
        )
        ax_z.set_title("Inlet Turn Zoom (8×8 cells)", fontsize=7.6, fontweight="bold", color="#b91c1c", pad=3)

    # Right column: quantitative comparison (True J + Mfg Yield % + Frob P90 %)
    ax_q1 = fig.add_subplot(gs[0, 5])
    xs = np.arange(5)
    js = [bp_res[m]["audit_150"]["true_J"] for m in METHOD_ORDER]
    cols = [METHOD_COLORS[m] for m in METHOD_ORDER]
    bars = ax_q1.bar(xs, js, color=cols, width=0.58, edgecolor="#1e293b", lw=0.8)
    for b, v in zip(bars, js):
        ax_q1.text(b.get_x() + b.get_width() / 2, v + 0.16, f"{v:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax_q1.axhline(7.87, color="#475569", ls="--", lw=1.2, label="TOMAS Paper (7.87)")
    ax_q1.set_xticks(xs); ax_q1.set_xticklabels([METHOD_SHORT[m] for m in METHOD_ORDER], fontsize=7.3)
    ax_q1.set_ylim(0, max(js) * 1.25)
    ax_q1.set_ylabel("True 150×150 Audited J (↓)", fontsize=8.4, fontweight="bold")
    ax_q1.set_title("True Power J Comparison", fontsize=9.2, fontweight="bold")
    ax_q1.legend(fontsize=7.3, loc="upper right")
    ax_q1.grid(axis="y", alpha=0.3, ls="--")

    ax_q2 = fig.add_subplot(gs[1, 5])
    mfgs = [bp_res[m]["audit_150"]["mfg_yield_pct"] for m in METHOD_ORDER]
    p90s = [bp_res[m]["audit_150"]["frob_p90_err_pct"] for m in METHOD_ORDER]
    b2 = ax_q2.bar(xs, mfgs, color=cols, width=0.58, edgecolor="#1e293b", lw=0.8)
    for b, v in zip(b2, mfgs):
        ax_q2.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax_q2.set_xticks(xs); ax_q2.set_xticklabels([METHOD_SHORT[m] for m in METHOD_ORDER], fontsize=7.3)
    ax_q2.set_ylim(0, 118)
    ax_q2.set_ylabel("Mfg Yield % (↑)", fontsize=8.3, fontweight="bold")
    ax_q2.set_title("Manufacturable Yield\n(Solid≥0.03 or Void≤0.005)", fontsize=8.8, fontweight="bold")
    ax_q2.grid(axis="y", alpha=0.3, ls="--")

    fig.suptitle(
        "Fresh Controlled Recomputation (Square Only, Seed=2026) — Bent Pipe Sec 3.3b (20×60, Γ ≥ 75.69)",
        fontsize=13.8, fontweight="bold", y=0.968,
    )
    fig.savefig(out_path, dpi=210)
    plt.close(fig)


def plot_diffuser_comparison(d60: dict, d80: dict, out_path: str):
    """Side-by-side 5-method Diffuser (Gamma=60 & 80) actual designs + 300x300 Explicit Stokes fields."""
    fig = plt.figure(figsize=(19.2, 13.8), dpi=200)
    gs = GridSpec(4, 5, figure=fig, height_ratios=[1.0, 1.0, 1.0, 1.0],
                  hspace=0.34, wspace=0.14, left=0.03, right=0.935, top=0.925, bottom=0.04)

    im_ref = None
    for i, mk in enumerate(METHOD_ORDER):
        # Row 0: Gamma=60 Microstructures
        r6 = d60[mk]; a6 = r6["audit_150"]; e6 = r6["explicit"]
        ax0 = fig.add_subplot(gs[0, i])
        draw_multiscale_design_on_ax(ax0, r6["sp6"], r6["theta"], nelx=15, nely=15, linewidth=0.28, num_div=96)
        ax0.set_title(
            f"{METHOD_LABELS[mk]}\nΓ=60: J={a6['true_J']:.2f} | Γ_fs={e6['Gamma_fs']:.1f} | Mfg={e6['mfg_yield_pct']:.0f}%",
            fontsize=8.0, fontweight="bold", pad=4,
        )
        # Row 1: Gamma=60 Explicit 300x300 Stokes Velocity
        ax1 = fig.add_subplot(gs[1, i])
        im_ref = plot_velocity_with_pins(
            ax1, e6, f"Γ=60 300×300 Explicit\nJ_fs={e6['J_fs']:.1f}, max|u|={e6['max_velocity']:.2f}", vmax=3.8
        )

        # Row 2: Gamma=80 Microstructures
        r8 = d80[mk]; a8 = r8["audit_150"]; e8 = r8["explicit"]
        ax2 = fig.add_subplot(gs[2, i])
        draw_multiscale_design_on_ax(ax2, r8["sp6"], r8["theta"], nelx=15, nely=15, linewidth=0.28, num_div=96)
        ax2.set_title(
            f"Γ=80: J={a8['true_J']:.2f} (err {a8['rel_err_J_pct']:.2f}%)\nΓ_fs={e8['Gamma_fs']:.1f} | Mfg={e8['mfg_yield_pct']:.0f}%",
            fontsize=8.0, fontweight="bold", pad=4,
        )
        # Row 3: Gamma=80 Explicit 300x300 Stokes Velocity
        ax3 = fig.add_subplot(gs[3, i])
        im_ref = plot_velocity_with_pins(
            ax3, e8, f"Γ=80 300×300 Explicit\nJ_fs={e8['J_fs']:.1f}, max|u|={e8['max_velocity']:.2f}", vmax=3.8
        )

    cax = fig.add_axes([0.948, 0.12, 0.011, 0.72])
    cb = fig.colorbar(im_ref, cax=cax)
    cb.set_label("300×300 Explicit Stokes Velocity |u|", fontsize=9.5, fontweight="bold")

    fig.suptitle(
        "Fresh Controlled Recomputation (Square Only, Seed=2026) — Diffuser Γ=60 & Γ=80 Microstructures + 300×300 Explicit Stokes",
        fontsize=13.8, fontweight="bold", y=0.975,
    )
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_bifurcated_comparison(bf_res: dict, out_path: str):
    """Side-by-side 5-method Bifurcated Pipe (16x16, Gamma>=70) actual designs + 256x256 Explicit Stokes fields."""
    fig = plt.figure(figsize=(19.2, 8.6), dpi=210)
    gs = GridSpec(2, 5, figure=fig, height_ratios=[1.0, 1.0],
                  hspace=0.28, wspace=0.14, left=0.03, right=0.935, top=0.885, bottom=0.05)

    im_ref = None
    for i, mk in enumerate(METHOD_ORDER):
        r = bf_res[mk]; a = r["audit_150"]; e = r["explicit"]
        ax0 = fig.add_subplot(gs[0, i])
        draw_multiscale_design_on_ax(ax0, r["sp6"], r["theta"], nelx=16, nely=16, linewidth=0.28, num_div=96)
        ax0.set_title(
            f"{METHOD_LABELS[mk]}\nJ={a['true_J']:.2f} (err {a['rel_err_J_pct']:.2f}%) | Γ_fs={e['Gamma_fs']:.1f}\n"
            f"SolidFab={e['solid_printable_pct']:.1f}% | MfgYield={e['mfg_yield_pct']:.1f}%",
            fontsize=8.0, fontweight="bold", pad=4,
        )
        ax1 = fig.add_subplot(gs[1, i])
        im_ref = plot_velocity_with_pins(
            ax1, e, f"256×256 Explicit Stokes\nJ_fs={e['J_fs']:.1f}, max|u|={e['max_velocity']:.2f}", vmax=3.5
        )

    cax = fig.add_axes([0.948, 0.10, 0.011, 0.36])
    cb = fig.colorbar(im_ref, cax=cax)
    cb.set_label("Velocity |u|", fontsize=9.0, fontweight="bold")

    fig.suptitle(
        "Fresh Controlled Recomputation (Square Only, Seed=2026) — Bifurcated Pipe Sec 3.7 (16×16, Γ ≥ 70) + 256×256 Explicit Stokes",
        fontsize=13.8, fontweight="bold", y=0.962,
    )
    fig.savefig(out_path, dpi=210)
    plt.close(fig)


def plot_master_summary(summary: dict, out_path: str):
    """4-panel quantitative scorecard strictly from fresh Seed=2026 recomputations."""
    fig, axes = plt.subplots(1, 4, figsize=(19.0, 4.9), dpi=210)
    plt.subplots_adjust(left=0.045, right=0.985, top=0.81, bottom=0.18, wspace=0.28)
    xs = np.arange(5)
    lbls = [METHOD_SHORT[m] for m in METHOD_ORDER]
    cols = [METHOD_COLORS[m] for m in METHOD_ORDER]

    # Panel 1: Macro Surrogate Relative Error (%) across all 4 tasks
    ax = axes[0]
    w = 0.20
    t_names = [("bent_pipe_area", "BentPipe"), ("diffuser_g60", "Diff Γ60"), ("diffuser_g80", "Diff Γ80"), ("bifurcated_g70", "Bif Γ70")]
    t_cols = ["#3b82f6", "#10b981", "#f59e0b", "#8b5cf6"]
    for ti, (tk, tl) in enumerate(t_names):
        vals = [summary[tk][m]["audit_150"]["rel_err_J_pct"] for m in METHOD_ORDER]
        ax.bar(xs + (ti - 1.5) * w, vals, width=w, color=t_cols[ti], edgecolor="#1e293b", lw=0.6, label=tl)
    ax.set_xticks(xs); ax.set_xticklabels(lbls, fontsize=7.6)
    ax.set_ylabel("Macro Power J Rel Error (%)", fontsize=8.4, fontweight="bold")
    ax.set_title("(A) Macro Surrogate J Fidelity (↓)", fontsize=9.6, fontweight="bold")
    ax.legend(fontsize=7.0, loc="upper right")
    ax.grid(axis="y", alpha=0.3, ls="--")

    # Panel 2: Diffuser Explicit 300x300 J_fs (Gamma=60 & Gamma=80)
    ax = axes[1]
    w2 = 0.36
    j60 = [summary["diffuser_g60"][m]["explicit"]["J_fs"] for m in METHOD_ORDER]
    j80 = [summary["diffuser_g80"][m]["explicit"]["J_fs"] for m in METHOD_ORDER]
    b6 = ax.bar(xs - w2 / 2, j60, width=w2, color="#60a5fa", edgecolor="#1e293b", lw=0.7, label="Diffuser Γ=60")
    b8 = ax.bar(xs + w2 / 2, j80, width=w2, color="#1d4ed8", edgecolor="#1e293b", lw=0.7, label="Diffuser Γ=80")
    for b, v in zip(b6, j60):
        ax.text(b.get_x() + b.get_width() / 2, v + 18, f"{v:.0f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color="#1e40af")
    for b, v in zip(b8, j80):
        ax.text(b.get_x() + b.get_width() / 2, v + 18, f"{v:.0f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color="#1e3a8a")
    ax.set_xticks(xs); ax.set_xticklabels(lbls, fontsize=7.6)
    ax.set_ylim(0, max(j80) * 1.22)
    ax.set_ylabel("Real 300×300 Explicit J_fs (↓)", fontsize=8.4, fontweight="bold")
    ax.set_title("(B) Diffuser Explicit 300×300 Power", fontsize=9.6, fontweight="bold")
    ax.legend(fontsize=7.4, loc="upper left")
    ax.grid(axis="y", alpha=0.3, ls="--")

    # Panel 3: Bifurcated Explicit 256x256 J_fs
    ax = axes[2]
    jbf = [summary["bifurcated_g70"][m]["explicit"]["J_fs"] for m in METHOD_ORDER]
    gbf = [summary["bifurcated_g70"][m]["explicit"]["Gamma_fs"] for m in METHOD_ORDER]
    bbf = ax.bar(xs, jbf, width=0.58, color=cols, edgecolor="#1e293b", lw=0.8)
    for b, v, g in zip(bbf, jbf, gbf):
        ax.text(b.get_x() + b.get_width() / 2, v + 8, f"{v:.0f}\n(Γ={g:.1f})", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax.set_xticks(xs); ax.set_xticklabels(lbls, fontsize=7.6)
    ax.set_ylim(0, max(jbf) * 1.26)
    ax.set_ylabel("Real 256×256 Explicit J_fs (↓)", fontsize=8.4, fontweight="bold")
    ax.set_title("(C) Bifurcated Explicit 256×256 Power", fontsize=9.6, fontweight="bold")
    ax.grid(axis="y", alpha=0.3, ls="--")

    # Panel 4: Average Manufacturable Yield (%) across all 4 tasks
    ax = axes[3]
    avg_mfg = [
        float(np.mean([
            summary["bent_pipe_area"][m]["audit_150"]["mfg_yield_pct"],
            summary["diffuser_g60"][m]["explicit"]["mfg_yield_pct"],
            summary["diffuser_g80"][m]["explicit"]["mfg_yield_pct"],
            summary["bifurcated_g70"][m]["explicit"]["mfg_yield_pct"],
        ]))
        for m in METHOD_ORDER
    ]
    avg_sol = [
        float(np.mean([
            summary["bent_pipe_area"][m]["audit_150"]["solid_printable_pct"],
            summary["diffuser_g60"][m]["explicit"]["solid_printable_pct"],
            summary["diffuser_g80"][m]["explicit"]["solid_printable_pct"],
            summary["bifurcated_g70"][m]["explicit"]["solid_printable_pct"],
        ]))
        for m in METHOD_ORDER
    ]
    bm1 = ax.bar(xs - w2 / 2, avg_sol, width=w2, color="#94a3b8", edgecolor="#1e293b", lw=0.7, label="Solid ≥0.03 (%)")
    bm2 = ax.bar(xs + w2 / 2, avg_mfg, width=w2, color="#059669", edgecolor="#1e293b", lw=0.7, label="Total Mfg Yield (%)")
    for b, v in zip(bm2, avg_mfg):
        ax.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#065f46")
    ax.set_xticks(xs); ax.set_xticklabels(lbls, fontsize=7.6)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Mean Yield Across 4 Tasks (%)", fontsize=8.4, fontweight="bold")
    ax.set_title("(D) Mean Manufacturable Yield (↑)", fontsize=9.6, fontweight="bold")
    ax.legend(fontsize=7.3, loc="lower right")
    ax.grid(axis="y", alpha=0.3, ls="--")

    fig.suptitle(
        "Fresh Controlled Recomputation Master Scorecard (Square Only, Identical Seed=2026)",
        fontsize=13.5, fontweight="bold", y=0.96,
    )
    fig.savefig(out_path, dpi=210)
    plt.close(fig)


def main():
    t0 = time.time()
    data_dir = os.path.join(REPO_ROOT, "data")
    res_dir = os.path.join(REPO_ROOT, "results")
    fig_dir = os.path.join(REPO_ROOT, "figures")

    print("=== Loading Square-Lattice Surrogates (Calibrated 2D VAE, V1, V2+AL, Flagship) ===", flush=True)
    cal_vae, max_f, min_f = load_calibrated_vae_bundle(os.path.join(data_dir, "vae_bundle_calibrated.pt"))
    surr_v1 = load_geom_resnet(os.path.join(data_dir, "geom_resnet_ensemble.pt"))
    surr_v2 = load_geom_resnet(os.path.join(data_dir, "geom_resnet_v2_al_final.pt"))
    engine = FlagshipThermalFluidEngine(data_dir=data_dir, num_workers=NUM_WORKERS)

    print("\n=== [1/4] Bent Pipe Sec 3.3b (20x60, Gamma >= 75.69) ===", flush=True)
    bp_res = run_all_5_methods_on_problem(
        FluidProblem.BENT_PIPE, 20, 60, 1.0, 3.0, sym_x_axis=True,
        desired_perimeter=75.69, alpha0=1.0, del_alpha=0.07,
        cal_vae=cal_vae, max_f=max_f, min_f=min_f, surr_v1=surr_v1, surr_v2=surr_v2, engine=engine,
        run_explicit_sub_res=0, max_radius=960.0, min_radius=8.0,
    )

    print("\n=== [2/4] Diffuser Sec 3.4/3.5 (15x15, Gamma = 60, +300x300 Explicit Stokes) ===", flush=True)
    d60_res = run_all_5_methods_on_problem(
        FluidProblem.DIFFUSER, 15, 15, 2.0, 2.0, sym_x_axis=True,
        desired_perimeter=60.0, alpha0=1.0, del_alpha=0.085,
        cal_vae=cal_vae, max_f=max_f, min_f=min_f, surr_v1=surr_v1, surr_v2=surr_v2, engine=engine,
        run_explicit_sub_res=20, stage2_evals=64,
    )

    print("\n=== [3/4] Diffuser Sec 3.4/3.5 (15x15, Gamma = 80, +300x300 Explicit Stokes) ===", flush=True)
    d80_res = run_all_5_methods_on_problem(
        FluidProblem.DIFFUSER, 15, 15, 2.0, 2.0, sym_x_axis=True,
        desired_perimeter=80.0, alpha0=1.0, del_alpha=0.12,
        cal_vae=cal_vae, max_f=max_f, min_f=min_f, surr_v1=surr_v1, surr_v2=surr_v2, engine=engine,
        run_explicit_sub_res=20, stage2_evals=64,
    )

    print("\n=== [4/4] Bifurcated Pipe Sec 3.7 (16x16, Gamma >= 70, +256x256 Explicit Stokes) ===", flush=True)
    bf_res = run_all_5_methods_on_problem(
        FluidProblem.BIFFURCATED_PIPE, 16, 16, 2.0, 2.0, sym_x_axis=False,
        desired_perimeter=70.0, alpha0=1.0, del_alpha=0.15,
        cal_vae=cal_vae, max_f=max_f, min_f=min_f, surr_v1=surr_v1, surr_v2=surr_v2, engine=engine,
        run_explicit_sub_res=16, stage2_evals=80,
    )

    summary = {
        "seed": SEED,
        "bent_pipe_area": {m: strip_for_json({k: v for k, v in bp_res[m].items() if k not in ("sp6", "theta", "sp6_s15", "theta_s15")}) for m in METHOD_ORDER},
        "diffuser_g60": {m: strip_for_json({k: v for k, v in d60_res[m].items() if k not in ("sp6", "theta", "sp6_s15", "theta_s15")}) for m in METHOD_ORDER},
        "diffuser_g80": {m: strip_for_json({k: v for k, v in d80_res[m].items() if k not in ("sp6", "theta", "sp6_s15", "theta_s15")}) for m in METHOD_ORDER},
        "bifurcated_g70": {m: strip_for_json({k: v for k, v in bf_res[m].items() if k not in ("sp6", "theta", "sp6_s15", "theta_s15")}) for m in METHOD_ORDER},
        "total_wall_sec": float(time.time() - t0),
    }

    out_json = os.path.join(res_dir, "fresh_recompute_square_comparison.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    plot_bent_pipe_comparison(bp_res, os.path.join(fig_dir, "fig_fresh_recompute_bent_pipe.png"))
    plot_diffuser_comparison(d60_res, d80_res, os.path.join(fig_dir, "fig_fresh_recompute_diffuser.png"))
    plot_bifurcated_comparison(bf_res, os.path.join(fig_dir, "fig_fresh_recompute_bifurcated.png"))
    plot_master_summary(summary, os.path.join(fig_dir, "fig_fresh_recompute_master_summary.png"))

    print(f"\nALL FRESH 5-METHOD RECOMPUTATIONS & 4 SIDE-BY-SIDE FIGURES COMPLETE ({summary['total_wall_sec']:.1f}s)!", flush=True)


if __name__ == "__main__":
    main()
