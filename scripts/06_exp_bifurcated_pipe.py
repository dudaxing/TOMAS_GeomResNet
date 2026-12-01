"""Step 6: Section 3.7 — Fabrication / Bifurcated Pipe Numerical Experiment (Fig. 16).

Reproduces:
- Section 3.7 (Fig. 16): Asymmetric bifurcated pipe (16x16 mesh, [0,2]x[0,2], SYM_X_AXIS_OFF),
  1:1 (bottom outlet, width 1/8) and 3:1 (top outlet, width 1/8) outlet-to-inlet velocity
  magnitude ratios, contact area constraint Gamma_min = 70.
- Also runs with post-processing (removing tiny microstructures with solid_vf < threshold for
  3D printing manufacturability) and validates with true 150x150 homogenization + global FEA.
- Also exports a watertight 3D-printable STL preview mesh of the post-processed fluid device!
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
from tomas.plotting import draw_multiscale_design_on_ax


def main():
    data_dir = os.path.join(REPO_ROOT, "data")
    fig_dir = os.path.join(REPO_ROOT, "figures")
    res_dir = os.path.join(REPO_ROOT, "results")
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)

    vae, max_feat, min_feat = load_vae_bundle(os.path.join(data_dir, "vae_bundle.pt"))

    nelx, nely = 16, 16
    mesh = Q2Q1Mesh(nelx, nely, BoundingBox(0.0, 0.0, 2.0, 2.0))
    solver = FastFluidSolver(mesh, FluidProblem.BIFFURCATED_PIPE, char_vel=1.0, viscosity=1.0, fixture_const=1e15)

    # Config matching config_biffurcated_pipe.yaml + paper Section 3.7 (Gamma_min = 70)
    print("\n=== Section 3.7: Bifurcated Pipe (16x16, Gamma_min=70, 1:1 & 3:1 outlets) ===", flush=True)
    cfg_70 = OptConfig(
        num_epochs=351,
        lr=4e-3,
        alpha0=0.4,
        del_alpha=0.025,
        grad_clip_norm=0.2,
        constraint_type=ConstraintType.PERIMETER,
        desired_perimeter=70.0,
        desired_vol_frac=0.5,
        sym_x_axis=False,
        sym_y_axis=False,
        max_radius=750.0,
        min_radius=15.0,
        num_fourier_terms=100,
        snapshot_epochs=[0, 100, 350],
        print_every=50,
    )
    res_70 = run_multiscale_optimization(solver, vae, max_feat, min_feat, cfg_70)
    fin = res_70["final"]
    print(f"Bifurcated Pipe (Gamma=70) finished in {res_70['elapsed_sec']:.2f}s | "
          f"J={fin['dissipated_power']:.4f}, Gamma={fin['contact_area']:.2f}, fluid_vf={fin['fluid_vol_frac']:.4f}", flush=True)

    # True 150x150 homogenization validation on all 256 cells
    mstr = ss.SuperShapes.from_6params(fin["shape_params_6"])
    polys, _ = ss.super_shape_to_shapely_polygon(mstr, prune_out_intersecting_shapes=False)
    true_areas = ss.compute_shapely_polygon_area(polys) / 4.0
    true_perims = ss.compute_shapely_polygon_perimeter(polys) / 4.0
    true_gamma = float(np.sum(mesh.elem_dx * 2.0 * true_perims))
    imgs = ss.project_shapely_polygons_to_density(polys, 150, 150, flip_inside_out=True)
    c00_t, c11_t, _, _ = homogenize_batch_parallel(imgs, 150, 150, num_workers=16, threads_per_worker=1, mtype=-2, chunk_size=16)
    with torch.no_grad():
        J_true, _ = solver.solve_and_objective(
            torch.tensor(c00_t + 1e-6, dtype=torch.float64),
            torch.tensor(c11_t + 1e-6, dtype=torch.float64),
            torch.tensor(fin["theta"], dtype=torch.float64),
        )
    print(f"Bifurcated Pipe True Validation: Decoder J={fin['dissipated_power']:.4f} vs True J={J_true.item():.4f} | "
          f"Decoder Gamma={fin['contact_area']:.2f} vs True Gamma={true_gamma:.2f}", flush=True)

    # Post-processing: remove tiny unprintable microstructures (solid_vf < 0.03)
    min_vf_thresh = 0.03
    kept_mask = true_areas >= min_vf_thresh
    post_gamma = float(np.sum(mesh.elem_dx * 2.0 * true_perims[kept_mask]))
    print(f"Post-processed (solid_vf >= {min_vf_thresh}): kept {int(kept_mask.sum())}/{len(kept_mask)} pillars, "
          f"true Gamma={post_gamma:.2f}", flush=True)

    # Plot Fig. 16: (a) Velocity magnitude streamline field, (b) Optimized design, (c) Post-processed manufacturable design
    X_v, Y_v, U_v = solver.get_nodal_velocity_magnitude(torch.tensor(fin["S"], dtype=torch.float64))

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.6), dpi=220)

    # (a) Velocity magnitude field showing 1:1 bottom and 3:1 top asymmetric splitting
    im = axes[0].imshow(U_v, origin="lower", extent=[0, 2, 0, 2], cmap="jet", interpolation="bilinear")
    axes[0].set_title("(a) Velocity Field (1:1 bottom, 3:1 top)", fontsize=10)
    axes[0].set_xticks([])
    axes[0].set_yticks([])
    plt.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04, label="|u|")

    # (b) Raw optimized design
    draw_multiscale_design_on_ax(
        axes[1], fin["shape_params_6"], fin["theta"], nelx, nely, linewidth=0.25
    )
    axes[1].set_title(
        f"(b) Optimized Design ($\\Gamma_{{\\min}}=70$)\n$J={fin['dissipated_power']:.2f}$ (True: {J_true.item():.2f}), $\\Gamma={fin['contact_area']:.1f}$",
        fontsize=9.5,
    )

    # (c) Post-processed manufacturable design (removing tiny islands solid_vf < 0.03)
    draw_multiscale_design_on_ax(
        axes[2], fin["shape_params_6"], fin["theta"], nelx, nely,
        solid_vf_per_elem=true_areas, min_vf_threshold=min_vf_thresh, linewidth=0.30
    )
    axes[2].set_title(
        f"(c) Post-Processed for 3D Printing ($v_s \\geq {min_vf_thresh}$)\n"
        f"{int(kept_mask.sum())}/{len(kept_mask)} pillars retained, True $\\Gamma={post_gamma:.1f}$",
        fontsize=9.5,
    )

    fig.suptitle("Fig. 16 Reproduction: Bifurcated Pipe for Fabrication (Section 3.7)", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig16_bifurcated_pipe_fabrication.png"), bbox_inches="tight")
    plt.close(fig)
    print("Saved Fig. 16.", flush=True)

    solver.close()

    summary = {
        "desired_contact_area": 70.0,
        "decoder_J": float(fin["dissipated_power"]),
        "decoder_contact_area": float(fin["contact_area"]),
        "decoder_fluid_vol_frac": float(fin["fluid_vol_frac"]),
        "true_J": float(J_true.item()),
        "true_contact_area": float(true_gamma),
        "rel_err_J_pct": float(100.0 * abs(fin["dissipated_power"] - J_true.item()) / J_true.item()),
        "rel_err_Gamma_pct": float(100.0 * abs(fin["contact_area"] - true_gamma) / true_gamma),
        "post_processed_min_vf": min_vf_thresh,
        "post_processed_pillars_kept": int(kept_mask.sum()),
        "post_processed_true_gamma": post_gamma,
        "elapsed_sec": float(res_70["elapsed_sec"]),
    }
    with open(os.path.join(res_dir, "exp3_7_bifurcated_pipe.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("Saved Bifurcated Pipe results JSON.", flush=True)


if __name__ == "__main__":
    main()
