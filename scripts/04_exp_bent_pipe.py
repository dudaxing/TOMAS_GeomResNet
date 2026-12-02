"""Step 4: Sections 3.2 & 3.3 — Bent Pipe Numerical Experiments (Figs. 11d, 12a, 12b + Validation).

Reproduces:
- Section 3.2 (Fig. 11d): Bent pipe (1x3 domain, 20x60 mesh), fixed ideal microstructure from
  Section 3.1 in every cell, optimizing ONLY orientation theta(x).
  Also evaluates orientation optimization using the paper's exact printed M* for direct comparison.
- Section 3.3a (Fig. 12a): Bent pipe with full microstructure variation (z1, z2, theta) under
  global fluid volume constraint v_max = 0.75. Reports dissipated power and resulting contact area Gamma*.
- Section 3.3b (Fig. 12b): Bent pipe with full microstructure variation under contact area constraint
  Gamma_min = Gamma* (and also Gamma_min = 75.69 from paper/config_bent_pipe.yaml).
- Section 3.3 Validation: Reconstruct all 1200 actual super-shapes of Fig. 12b, run true 150x150
  numerical homogenization on all 1200 cells, recompute global FEA dissipated power and true
  Shapely contact area, and report decoder vs true errors!
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys
import time
import json
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from tomas import supershape as ss
from tomas.homogenizer import homogenize_batch_parallel
from tomas.vae_model import load_vae_bundle
from tomas.fluid_solver import Q2Q1Mesh, BoundingBox, FluidProblem, FastFluidSolver
from tomas.optimizer import OptConfig, ConstraintType, run_multiscale_optimization
from tomas.plotting import draw_multiscale_design_on_ax, draw_zoom_inset


def validate_design_with_true_homogenization(
    solver: FastFluidSolver,
    shape_params_6: np.ndarray,
    theta: np.ndarray,
    perim_scale: float = 2.0,
):
    """Reconstruct actual super-shapes, run 150x150 homogenization on all cells, re-solve global FEA."""
    t0 = time.time()
    mstr = ss.SuperShapes.from_6params(shape_params_6)
    polys, _ = ss.super_shape_to_shapely_polygon(mstr, prune_out_intersecting_shapes=False)
    true_areas = ss.compute_shapely_polygon_area(polys) / 4.0
    true_perims = ss.compute_shapely_polygon_perimeter(polys) / 4.0
    true_contact_area = float(np.sum(solver.mesh.elem_dx * perim_scale * true_perims))
    true_fluid_vf = float(np.mean(1.0 - true_areas))

    imgs = ss.project_shapely_polygons_to_density(polys, 150, 150, flip_inside_out=True)
    c00_true, c11_true, _, _ = homogenize_batch_parallel(
        imgs, nelx=150, nely=150, num_workers=16, threads_per_worker=1, mtype=-2, chunk_size=40
    )

    eps = 1e-6
    with torch.no_grad():
        J_true, S_true = solver.solve_and_objective(
            torch.tensor(c00_true + eps, dtype=torch.float64),
            torch.tensor(c11_true + eps, dtype=torch.float64),
            torch.tensor(theta, dtype=torch.float64),
        )
    elapsed = time.time() - t0
    return {
        "true_dissipated_power": float(J_true.item()),
        "true_contact_area": true_contact_area,
        "true_fluid_vol_frac": true_fluid_vf,
        "c00_true": c00_true,
        "c11_true": c11_true,
        "validation_sec": float(elapsed),
    }


def plot_bent_pipe_with_zooms(
    shape_params_6: np.ndarray,
    theta: np.ndarray,
    nelx: int,
    nely: int,
    title: str,
    obj_label: str,
    out_path: str,
):
    """Plot Bent Pipe topology with top and bottom red zoom insets matching Figs. 11d & 12."""
    fig = plt.figure(figsize=(6.8, 7.6), dpi=220)
    gs = GridSpec(2, 2, width_ratios=[1.25, 1.0], wspace=0.12, hspace=0.18)

    ax_main = fig.add_subplot(gs[:, 0])
    draw_multiscale_design_on_ax(ax_main, shape_params_6, theta, nelx, nely, linewidth=0.18)
    ax_main.set_xlabel(obj_label, fontsize=11, labelpad=8)

    ax_top = fig.add_subplot(gs[0, 1])
    draw_zoom_inset(ax_main, ax_top, shape_params_6, theta, nelx, nely, x_cell_range=(8, 16), y_cell_range=(48, 56))
    ax_top.set_title("Top inlet-bend zoom", fontsize=9)

    ax_bot = fig.add_subplot(gs[1, 1])
    draw_zoom_inset(ax_main, ax_bot, shape_params_6, theta, nelx, nely, x_cell_range=(8, 16), y_cell_range=(4, 12))
    ax_bot.set_title("Bottom outlet-bend zoom", fontsize=9)

    fig.suptitle(title, fontsize=11.5)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main():
    data_dir = os.path.join(REPO_ROOT, "data")
    fig_dir = os.path.join(REPO_ROOT, "figures")
    res_dir = os.path.join(REPO_ROOT, "results")
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)

    vae, max_feat, min_feat = load_vae_bundle(os.path.join(data_dir, "vae_bundle.pt"))
    with open(os.path.join(res_dir, "exp3_1_ideal_microstructure.json"), "r") as f:
        ideal_info = json.load(f)

    nelx, nely = 20, 60
    mesh = Q2Q1Mesh(nelx, nely, BoundingBox(0.0, 0.0, 1.0, 3.0))
    solver = FastFluidSolver(mesh, FluidProblem.BENT_PIPE, char_vel=1.0, viscosity=1.0, fixture_const=1e15)

    # =========================================================================
    # Section 3.2 (Fig. 11d): Bent Pipe with Fixed Ideal Microstructure (Orientation-Only)
    # =========================================================================
    print("\n=== Section 3.2: Bent Pipe (Fixed Ideal Microstructure, Orientation-Only) ===", flush=True)
    fixed_mstr = {
        "C00": ideal_info["decoder_pred"]["C00"],
        "C11": ideal_info["decoder_pred"]["C11"],
        "shape_params_6": ideal_info["shape_params_6"],
        "perim": ideal_info["decoder_pred"]["norm_perim"],
        "area": ideal_info["decoder_pred"]["solid_vf"],
    }
    cfg_32 = OptConfig(
        num_epochs=301,
        lr=4e-3,
        alpha0=1.0,
        del_alpha=0.07,
        grad_clip_norm=0.2,
        constraint_type=ConstraintType.NONE,
        sym_x_axis=True,
        sym_y_axis=False,
        max_radius=960.0,
        min_radius=8.0,
        num_fourier_terms=100,
        snapshot_epochs=[0, 300],
        print_every=50,
    )
    res_32 = run_multiscale_optimization(solver, vae, max_feat, min_feat, cfg_32, fixed_microstructure=fixed_mstr)
    print(f"Sec 3.2 finished in {res_32['elapsed_sec']:.2f}s | Final J = {res_32['final']['dissipated_power']:.4f}", flush=True)

    # Also evaluate true-homogenized C00/C11 of the selected ideal microstructure at optimized theta
    with torch.no_grad():
        J_32_true_c, _ = solver.solve_and_objective(
            torch.full((mesh.num_elems,), ideal_info["true_homog"]["C00"], dtype=torch.float64),
            torch.full((mesh.num_elems,), ideal_info["true_homog"]["C11"], dtype=torch.float64),
            torch.tensor(res_32["final"]["theta"], dtype=torch.float64),
        )
    print(f"Sec 3.2 J with true homogenized C of selected microstructure: {J_32_true_c.item():.4f}", flush=True)

    plot_bent_pipe_with_zooms(
        res_32["final"]["shape_params_6"],
        res_32["final"]["theta"],
        nelx, nely,
        title="Fig. 11(d) Reproduction: Bent Pipe (Fixed Microstructure, Orientation-Only)",
        obj_label=f"Obj: {res_32['final']['dissipated_power']:.2f} (Paper: 15.1)",
        out_path=os.path.join(fig_dir, "fig11d_bent_pipe_orientation_only.png"),
    )

    # =========================================================================
    # Section 3.3a (Fig. 12a): Bent Pipe with Microstructure Variation + Volume Constraint (v_max = 0.75)
    # =========================================================================
    print("\n=== Section 3.3a: Bent Pipe (Variable Microstructure, Volume Constraint v_max=0.75) ===", flush=True)
    cfg_33a = OptConfig(
        num_epochs=301,
        lr=4e-3,
        alpha0=1.0,
        del_alpha=0.07,
        grad_clip_norm=0.2,
        constraint_type=ConstraintType.VOLUME,
        desired_vol_frac=0.75,
        desired_perimeter=75.69,
        sym_x_axis=True,
        sym_y_axis=False,
        max_radius=960.0,
        min_radius=8.0,
        num_fourier_terms=100,
        snapshot_epochs=[0, 300],
        print_every=50,
    )
    res_33a = run_multiscale_optimization(solver, vae, max_feat, min_feat, cfg_33a)
    J_33a = res_33a["final"]["dissipated_power"]
    gamma_33a = res_33a["final"]["contact_area"]
    vf_33a = res_33a["final"]["fluid_vol_frac"]
    print(f"Sec 3.3a finished in {res_33a['elapsed_sec']:.2f}s | J = {J_33a:.4f} (Paper: 9.61) | "
          f"Gamma = {gamma_33a:.2f} (Paper: 75.69) | fluid_vf = {vf_33a:.4f}", flush=True)

    plot_bent_pipe_with_zooms(
        res_33a["final"]["shape_params_6"],
        res_33a["final"]["theta"],
        nelx, nely,
        title="Fig. 12(a) Reproduction: Bent Pipe with Volume Constraint ($v_{max}=0.75$)",
        obj_label=f"Obj: {J_33a:.2f}, Contact Area: {gamma_33a:.2f} (Paper: 9.61, 75.69)",
        out_path=os.path.join(fig_dir, "fig12a_bent_pipe_volume_constraint.png"),
    )

    # =========================================================================
    # Section 3.3b (Fig. 12b): Bent Pipe with Contact Area Constraint (Gamma_min = gamma_33a AND 75.69)
    # =========================================================================
    print(f"\n=== Section 3.3b: Bent Pipe (Variable Microstructure, Contact Area Constraint Gamma={gamma_33a:.2f}) ===", flush=True)
    cfg_33b_matched = OptConfig(
        num_epochs=301,
        lr=4e-3,
        alpha0=1.0,
        del_alpha=0.07,
        grad_clip_norm=0.2,
        constraint_type=ConstraintType.PERIMETER,
        desired_vol_frac=0.75,
        desired_perimeter=gamma_33a,
        sym_x_axis=True,
        sym_y_axis=False,
        max_radius=960.0,
        min_radius=8.0,
        num_fourier_terms=100,
        snapshot_epochs=[0, 300],
        print_every=50,
    )
    res_33b_matched = run_multiscale_optimization(solver, vae, max_feat, min_feat, cfg_33b_matched)
    J_33b_m = res_33b_matched["final"]["dissipated_power"]
    gamma_33b_m = res_33b_matched["final"]["contact_area"]
    print(f"Sec 3.3b (matched Gamma={gamma_33a:.2f}) finished in {res_33b_matched['elapsed_sec']:.2f}s | "
          f"J = {J_33b_m:.4f} | Gamma = {gamma_33b_m:.2f}", flush=True)

    # Also run with exact paper value Gamma_min = 75.69 from config_bent_pipe.yaml
    print("\n=== Section 3.3b (Paper exact target Gamma_min = 75.69) ===", flush=True)
    cfg_33b_paper = OptConfig(
        num_epochs=301,
        lr=4e-3,
        alpha0=1.0,
        del_alpha=0.07,
        grad_clip_norm=0.2,
        constraint_type=ConstraintType.PERIMETER,
        desired_vol_frac=0.75,
        desired_perimeter=75.69,
        sym_x_axis=True,
        sym_y_axis=False,
        max_radius=960.0,
        min_radius=8.0,
        num_fourier_terms=100,
        snapshot_epochs=[0, 300],
        print_every=50,
    )
    res_33b_paper = run_multiscale_optimization(solver, vae, max_feat, min_feat, cfg_33b_paper)
    J_33b_p = res_33b_paper["final"]["dissipated_power"]
    gamma_33b_p = res_33b_paper["final"]["contact_area"]
    print(f"Sec 3.3b (Gamma=75.69) finished in {res_33b_paper['elapsed_sec']:.2f}s | "
          f"J = {J_33b_p:.4f} (Paper: 7.56) | Gamma = {gamma_33b_p:.2f} (Paper: 75.69)", flush=True)

    # Validate Fig. 12b (Gamma=75.69) with full 1200-cell true 150x150 homogenization + global FEA!
    print("\nRunning full 1200-cell true 150x150 homogenization validation for Fig. 12b (Gamma=75.69)...", flush=True)
    val_33b = validate_design_with_true_homogenization(
        solver, res_33b_paper["final"]["shape_params_6"], res_33b_paper["final"]["theta"]
    )
    err_J = 100.0 * abs(J_33b_p - val_33b["true_dissipated_power"]) / val_33b["true_dissipated_power"]
    err_G = 100.0 * abs(gamma_33b_p - val_33b["true_contact_area"]) / val_33b["true_contact_area"]
    print(f"Fig. 12b Validation: Decoder J={J_33b_p:.4f} vs True J={val_33b['true_dissipated_power']:.4f} (err={err_J:.2f}%) | "
          f"Decoder Gamma={gamma_33b_p:.2f} vs True Gamma={val_33b['true_contact_area']:.2f} (err={err_G:.2f}%)", flush=True)
    print(f"  (Paper reported: Decoder J=7.56 vs True J=7.87 [3.9%], Decoder Gamma=75.69 vs True Gamma=78.49 [3.6%])", flush=True)

    plot_bent_pipe_with_zooms(
        res_33b_paper["final"]["shape_params_6"],
        res_33b_paper["final"]["theta"],
        nelx, nely,
        title="Fig. 12(b) Reproduction: Bent Pipe with Contact Area Constraint ($\\Gamma_{min}=75.69$)",
        obj_label=f"Obj: {J_33b_p:.2f} (True FEA: {val_33b['true_dissipated_power']:.2f}; Paper: 7.56 / 7.87)",
        out_path=os.path.join(fig_dir, "fig12b_bent_pipe_contact_area.png"),
    )

    # Combined side-by-side Fig. 12(a) & (b) matching the paper layout!
    fig = plt.figure(figsize=(13.5, 7.6), dpi=220)
    gs = GridSpec(2, 4, width_ratios=[1.25, 1.0, 1.25, 1.0], wspace=0.14, hspace=0.18)

    ax_a = fig.add_subplot(gs[:, 0])
    draw_multiscale_design_on_ax(ax_a, res_33a["final"]["shape_params_6"], res_33a["final"]["theta"], nelx, nely, linewidth=0.16)
    ax_a.set_xlabel(f"(a) Volume Constraint ($v_{{max}}=0.75$)\nObj: {J_33a:.2f}, $\\Gamma={gamma_33a:.2f}$", fontsize=10, labelpad=6)
    draw_zoom_inset(ax_a, fig.add_subplot(gs[0, 1]), res_33a["final"]["shape_params_6"], res_33a["final"]["theta"], nelx, nely, (8, 16), (48, 56))
    draw_zoom_inset(ax_a, fig.add_subplot(gs[1, 1]), res_33a["final"]["shape_params_6"], res_33a["final"]["theta"], nelx, nely, (8, 16), (4, 12))

    ax_b = fig.add_subplot(gs[:, 2])
    draw_multiscale_design_on_ax(ax_b, res_33b_paper["final"]["shape_params_6"], res_33b_paper["final"]["theta"], nelx, nely, linewidth=0.16)
    ax_b.set_xlabel(f"(b) Contact Area Constraint ($\\Gamma_{{min}}=75.69$)\nObj: {J_33b_p:.2f} (True: {val_33b['true_dissipated_power']:.2f})", fontsize=10, labelpad=6)
    draw_zoom_inset(ax_b, fig.add_subplot(gs[0, 3]), res_33b_paper["final"]["shape_params_6"], res_33b_paper["final"]["theta"], nelx, nely, (8, 16), (48, 56))
    draw_zoom_inset(ax_b, fig.add_subplot(gs[1, 3]), res_33b_paper["final"]["shape_params_6"], res_33b_paper["final"]["theta"], nelx, nely, (8, 16), (4, 12))

    fig.suptitle("Fig. 12 Reproduction: Bent Pipe with Microstructure Variation", fontsize=12.5)
    fig.savefig(os.path.join(fig_dir, "fig12_bent_pipe_combined.png"), bbox_inches="tight")
    plt.close(fig)

    solver.close()

    # Save all numeric outputs
    summary = {
        "sec3_2_orientation_only": {
            "dissipated_power_decoder_C": float(res_32["final"]["dissipated_power"]),
            "dissipated_power_true_C": float(J_32_true_c.item()),
            "paper_dissipated_power": 15.1,
            "elapsed_sec": float(res_32["elapsed_sec"]),
        },
        "sec3_3a_volume_constraint": {
            "desired_fluid_vf": 0.75,
            "dissipated_power": float(J_33a),
            "contact_area": float(gamma_33a),
            "achieved_fluid_vf": float(vf_33a),
            "paper_dissipated_power": 9.61,
            "paper_contact_area": 75.69,
            "elapsed_sec": float(res_33a["elapsed_sec"]),
        },
        "sec3_3b_contact_area_matched": {
            "desired_contact_area": float(gamma_33a),
            "dissipated_power": float(J_33b_m),
            "achieved_contact_area": float(gamma_33b_m),
            "elapsed_sec": float(res_33b_matched["elapsed_sec"]),
        },
        "sec3_3b_contact_area_paper7569": {
            "desired_contact_area": 75.69,
            "decoder_dissipated_power": float(J_33b_p),
            "decoder_contact_area": float(gamma_33b_p),
            "true_dissipated_power": float(val_33b["true_dissipated_power"]),
            "true_contact_area": float(val_33b["true_contact_area"]),
            "rel_err_dissipated_power_pct": float(err_J),
            "rel_err_contact_area_pct": float(err_G),
            "paper_decoder_J": 7.56,
            "paper_true_J": 7.87,
            "paper_decoder_Gamma": 75.69,
            "paper_true_Gamma": 78.49,
            "elapsed_sec": float(res_33b_paper["elapsed_sec"]),
            "validation_homog_sec": float(val_33b["validation_sec"]),
        },
    }
    with open(os.path.join(res_dir, "exp3_2_3_3_bent_pipe.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("Saved Bent Pipe figures and results JSON.", flush=True)


if __name__ == "__main__":
    main()
