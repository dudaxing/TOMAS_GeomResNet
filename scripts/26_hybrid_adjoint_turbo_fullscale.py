"""Step 26 (Module D): Hybrid Adjoint Warm-Start + Black-Box TuRBO Full-Scale Explicit Stokes Refinement.

Controlled 5-Way Ablation directly minimizing REAL 300x300 / 256x256 Explicit Stokes viscous
dissipation J_fs + exact Shapely perimeter Gamma_fs + 100% manufacturability (solid_vf >= 0.03):
  Benchmarks:
    1. Diffuser (Gamma_min = 60, 15x15 -> 300x300 explicit Stokes)
    2. Diffuser (Gamma_min = 80, 15x15 -> 300x300 explicit Stokes)
    3. Bifurcated Pipe (Gamma_min = 70, 16x16 -> 256x256 explicit Stokes)
  5-Way Controlled Ablation (identical 64 explicit full-scale evaluations budget!):
    (D0) Stage-1 Adjoint Homogenized Optimum only (main baseline)
    (D1) + Random / Sobol Spatial Perturbation (64 explicit evals)
    (D2) + Global-BO (DKL-GP + UCB, 64 explicit evals)
    (D3) + Hybrid Adjoint + TuRBO-1 (DKL-GP + UCB, 64 explicit evals)
    (D4) + Hybrid Adjoint + TuRBO-3 (DKL-GP + UCB, 64 explicit evals)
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

from tomas.fluid_solver import Q2Q1Mesh, BoundingBox, FluidProblem, FastFluidSolver
from tomas.optimizer import ConstraintType
from tomas.geom_resnet_surrogate import load_geom_resnet
from tomas.geom_optimizer import DirectOptConfig, run_direct_geom_optimization
from tomas.hybrid_fullscale_turbo import (
    FastExplicitStokesSolver,
    SpatialPerturbationBasis,
    run_hybrid_fullscale_refinement,
)
from tomas.plotting import draw_multiscale_design_on_ax


def main():
    t0 = time.time()
    replot_fields_only = "--replot-fields-only" in sys.argv
    data_dir = os.path.join(REPO_ROOT, "data")
    res_dir = os.path.join(REPO_ROOT, "results")
    fig_dir = os.path.join(REPO_ROOT, "figures")

    ens_v2 = load_geom_resnet(os.path.join(data_dir, "geom_resnet_v2_al_final.pt"))

    # Benchmarks: (key, label, problem, nelx, nely, sub_res, desired_gamma, sym_x_axis)
    specs = [
        ("diffuser_g60",   "Diffuser ($\\Gamma=60$, $300\\times 300$)", FluidProblem.DIFFUSER,         15, 15, 20, 60.0, True),
        ("diffuser_g80",   "Diffuser ($\\Gamma=80$, $300\\times 300$)", FluidProblem.DIFFUSER,         15, 15, 20, 80.0, True),
        ("bifurcated_g70", "Bifurcated ($\\Gamma=70$, $256\\times 256$)", FluidProblem.BIFFURCATED_PIPE, 16, 16, 16, 70.0, False),
    ]
    modes = [
        ("D1_Random_Sobol", "D1: + Sobol Random (80 evals)", "random"),
        ("D2_GlobalBO_UCB", "D2: + Global-BO UCB (80 evals)", "global_bo"),
        ("D3_TuRBO1_UCB",   "D3: + Hybrid TuRBO-1 (80 evals)", "turbo1"),
        ("D4_TuRBO3_UCB",   "D4: + Hybrid TuRBO-3 (80 evals)", "turbo3"),
    ]
    max_evals = 80

    if replot_fields_only:
        with open(os.path.join(res_dir, "module_d_hybrid_fullscale_ablation.json"), "r") as f:
            summary = json.load(f)
    else:
        summary = {"max_evals": max_evals, "benchmarks": {}}
    field_viz = {}

    for bkey, blbl, prob, nelx, nely, sub_res, gam_min, sym_x in specs:
        print(f"\n=== [Module D] {bkey} (Stage-1 Adjoint -> Stage-2 Full-Scale Explicit Stokes Refinement, {max_evals} evals) ===", flush=True)
        mesh = Q2Q1Mesh(nelx, nely, BoundingBox(0.0, 0.0, 2.0, 2.0))
        macro_solver = FastFluidSolver(mesh, prob)
        # Use slightly firmer del_alpha on Diffuser Gamma=80 so Stage-1 itself reaches near-feasible Gamma~79!
        del_a = 0.28 if gam_min >= 78.0 else 0.14
        cfg = DirectOptConfig(
            mode="smooth_low_m", num_epochs=301, lr=4e-3, alpha0=1.0, del_alpha=del_a,
            constraint_type=ConstraintType.PERIMETER, desired_perimeter=gam_min,
            sym_x_axis=sym_x, sym_y_axis=False, nn_seed=2026, print_every=300,
        )
        stage1 = run_direct_geom_optimization(macro_solver, ens_v2, cfg)
        macro_solver.close()

        base_sp6 = stage1["final"]["shape_params_6"]
        base_th = stage1["final"]["theta"]

        fs_solver = FastExplicitStokesSolver(prob, nelx, nely, sub_res=sub_res, lx=2.0, ly=2.0, clear_io_cols=True)
        d0_eval = fs_solver.solve_from_params(base_sp6, base_th, return_fields=True)
        # Flow-aligned 16D perturbation basis uses Stage-1 explicit velocity field U_mag!
        basis = SpatialPerturbationBasis(mesh, base_sp6, base_th, sym_x_axis=sym_x, base_umag=d0_eval["U_mag"])
        print(
            f"  [D0 Stage-1 Adjoint Only] J_fs={d0_eval['J_fs']:7.2f} | max|u|={d0_eval['max_velocity']:.3f} | "
            f"Gamma_fs={d0_eval['Gamma_fs']:.2f} | Printable={d0_eval['printable_count']}/{d0_eval['total_cells']} "
            f"({100*d0_eval['printable_frac']:.1f}%) | ({d0_eval['solve_sec']:.2f}s/solve)",
            flush=True,
        )

        field_viz[(bkey, "D0")] = {"eval": d0_eval, "sp6": base_sp6, "theta": base_th, "nelx": nelx, "nely": nely, "tag_label": "Stage-1 Adjoint Only"}

        if replot_fields_only:
            # Re-run ONLY the winning Hybrid TuRBO variant (D3 vs D4) from the saved JSON to plot its explicit field!
            v_saved = summary["benchmarks"][bkey]["variants"]
            win_k = "D3_TuRBO1_UCB" if v_saved["D3_TuRBO1_UCB"]["best_obj"] <= v_saved["D4_TuRBO3_UCB"]["best_obj"] else "D4_TuRBO3_UCB"
            win_mode = "turbo1" if win_k == "D3_TuRBO1_UCB" else "turbo3"
            win_lbl = "Stage-2 Hybrid TuRBO-1" if win_mode == "turbo1" else "Stage-2 Hybrid TuRBO-3"
            r_win = run_hybrid_fullscale_refinement(
                fs_solver, basis, desired_perimeter=gam_min, mode=win_mode, acq="ucb",
                max_evals=max_evals, enforce_printability=True, seed=2026,
            )
            field_viz[(bkey, "BEST")] = {"eval": r_win["best_eval"], "sp6": r_win["best_sp6"], "theta": r_win["best_theta"], "nelx": nelx, "nely": nely, "tag_label": win_lbl}
            fs_solver.close()
            continue

        brec = {
            "label": blbl,
            "desired_gamma": gam_min,
            "D0_Stage1_Adjoint": {
                "J_fs": d0_eval["J_fs"],
                "max_velocity": d0_eval["max_velocity"],
                "Gamma_fs": d0_eval["Gamma_fs"],
                "fluid_vf": d0_eval["fluid_vf"],
                "printable_count": d0_eval["printable_count"],
                "total_cells": d0_eval["total_cells"],
                "printable_pct": 100.0 * d0_eval["printable_frac"],
            },
            "variants": {},
        }
        best_turbo_obj = float("inf")

        for mkey, mlbl, mode_str in modes:
            r_m = run_hybrid_fullscale_refinement(
                fs_solver, basis, desired_perimeter=gam_min, mode=mode_str, acq="ucb",
                max_evals=max_evals, enforce_printability=True, seed=2026,
            )
            be = r_m["best_eval"]
            j_drop = 100.0 * (d0_eval["J_fs"] - be["J_fs"]) / max(d0_eval["J_fs"], 1e-12)
            brec["D0_Stage1_Adjoint"]["base_obj"] = r_m["base_obj"]
            brec["variants"][mkey] = {
                "label": mlbl,
                "J_fs": be["J_fs"],
                "J_fs_reduction_pct": float(j_drop),
                "max_velocity": be["max_velocity"],
                "Gamma_fs": be["Gamma_fs"],
                "fluid_vf": be["fluid_vf"],
                "printable_count": be["printable_count"],
                "total_cells": be["total_cells"],
                "printable_pct": 100.0 * be["printable_frac"],
                "best_obj": r_m["best_obj"],
                "best_w": r_m["best_w"],
                "best_trace": r_m["best_trace"],
                "elapsed_sec": r_m["elapsed_sec"],
            }
            if mkey in ("D3_TuRBO1_UCB", "D4_TuRBO3_UCB") and r_m["best_obj"] < best_turbo_obj:
                best_turbo_obj = r_m["best_obj"]
                win_lbl = "Stage-2 Hybrid TuRBO-1" if mkey == "D3_TuRBO1_UCB" else "Stage-2 Hybrid TuRBO-3"
                field_viz[(bkey, "BEST")] = {"eval": be, "sp6": r_m["best_sp6"], "theta": r_m["best_theta"], "nelx": nelx, "nely": nely, "tag_label": win_lbl}
            print(
                f"  [{mkey:16s}] J_fs={be['J_fs']:7.2f} ({j_drop:+5.1f}% vs D0) | max|u|={be['max_velocity']:.3f} | "
                f"Gamma_fs={be['Gamma_fs']:.2f} | Printable={be['printable_count']}/{be['total_cells']} "
                f"({100*be['printable_frac']:.1f}%) | obj={r_m['best_obj']:.4f} ({r_m['elapsed_sec']:.1f}s)",
                flush=True,
            )

        fs_solver.close()
        summary["benchmarks"][bkey] = brec

    if not replot_fields_only:
        summary["total_sec"] = float(time.time() - t0)
        with open(os.path.join(res_dir, "module_d_hybrid_fullscale_ablation.json"), "w") as f:
            json.dump(summary, f, indent=2)

    # =========================================================================
    # Publication Figure 1: Module D 5-Way Full-Scale Explicit Stokes Ablation & Convergence
    # =========================================================================
    fig, axes = plt.subplots(2, 3, figsize=(17.5, 9.8), dpi=200)
    for col_i, (bkey, blbl, _, _, _, _, gam_min, _) in enumerate(specs):
        brec = summary["benchmarks"][bkey]
        d0 = brec["D0_Stage1_Adjoint"]

        # Row 0: Convergence of penalized normalized explicit objective vs explicit Stokes evaluations
        ax0 = axes[0, col_i]
        ex = np.arange(1, max_evals + 1)
        b_obj0 = d0.get("base_obj", 1.0)
        ax0.axhline(b_obj0, color="#111827", ls=":", lw=1.4, label=f"D0: Stage-1 Adjoint Only ({b_obj0:.3f})")
        for mk, col, ls in [
            ("D1_Random_Sobol", "#6b7280", "--"),
            ("D2_GlobalBO_UCB", "#dc2626", "-."),
            ("D4_TuRBO3_UCB",   "#d97706", "-"),
            ("D3_TuRBO1_UCB",   "#2563eb", "-"),
        ]:
            tr = brec["variants"][mk]["best_trace"]
            ax0.plot(ex, tr, ls, color=col, lw=2.2, label=f"{brec['variants'][mk]['label'].split('(')[0].strip()} ({tr[-1]:.3f})")
        ax0.set_xlabel("Explicit Full-Scale Stokes Evaluations", fontsize=9.0)
        ax0.set_ylabel("Normalized Composite Objective ($J_{fs}/J_0$ + Pen)", fontsize=8.8)
        ax0.set_title(f"({chr(97+col_i)}) {blbl}\nStage-2 Black-Box Convergence", fontsize=9.8, fontweight="bold")
        ax0.grid(True, alpha=0.3); ax0.legend(fontsize=7.3, loc="upper right")

        # Row 1: Real Explicit Pumping Power J_fs & Printability Bar Comparison
        ax1 = axes[1, col_i]
        all_k = ["D0"] + [m[0] for m in modes]
        all_l = ["D0\nAdjoint", "D1\nSobol", "D2\nGlobalBO", "D3\nTuRBO-1", "D4\nTuRBO-3"]
        j_vals = [d0["J_fs"]] + [brec["variants"][m[0]]["J_fs"] for m in modes]
        p_vals = [d0["printable_pct"]] + [brec["variants"][m[0]]["printable_pct"] for m in modes]
        g_vals = [d0["Gamma_fs"]] + [brec["variants"][m[0]]["Gamma_fs"] for m in modes]
        cols_bar = ["#374151", "#9ca3af", "#ef4444", "#2563eb", "#d97706"]
        xb = np.arange(len(all_k))
        bars = ax1.bar(xb, j_vals, color=cols_bar, edgecolor="black", lw=0.6)
        for b, jv, pv, gv in zip(bars, j_vals, p_vals, g_vals):
            ax1.text(
                b.get_x() + b.get_width() / 2, b.get_height() + max(j_vals) * 0.015,
                f"{jv:.0f}\n({pv:.0f}% fab)\n$\\Gamma$={gv:.1f}",
                ha="center", va="bottom", fontsize=6.9, fontweight="bold",
            )
        ax1.set_xticks(xb); ax1.set_xticklabels(all_l, fontsize=8.2)
        ax1.set_ylim(0, max(j_vals) * 1.30)
        ax1.set_ylabel("Real Explicit Stokes Power $J_{fs}$", fontsize=9.0)
        ax1.set_title(f"({chr(100+col_i)}) Ground-Truth Explicit $J_{{fs}}$ & Printability", fontsize=9.6, fontweight="bold")
        ax1.grid(True, axis="y", alpha=0.3)

    fig.suptitle("Module D Ablation: Hybrid Adjoint Warm-Start + Black-Box TuRBO Full-Scale Explicit Stokes Refinement", fontsize=12.6, fontweight="bold", y=0.985)
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(os.path.join(fig_dir, "fig_module_d_hybrid_fullscale_ablation.png"), bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # Publication Figure 2: Explicit Velocity Field Before (D0 Adjoint) vs After (Best Hybrid TuRBO)
    # =========================================================================
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 10.6), dpi=200)
    for col_i, (bkey, blbl, _, _, _, _, gam_min, _) in enumerate(specs):
        for row_i, tag in enumerate(["D0", "BEST"]):
            ax = axes[row_i, col_i]
            v = field_viz[(bkey, tag)]
            ev = v["eval"]
            prefix = v["tag_label"]
            im = ax.imshow(ev["U_mag"], origin="lower", extent=[0, 2, 0, 2], cmap="jet", vmin=0.0, vmax=3.6, interpolation="bilinear")
            xg = np.linspace(0, 2, ev["fluid_mask"].shape[1])
            yg = np.linspace(0, 2, ev["fluid_mask"].shape[0])
            ax.contour(xg, yg, ev["fluid_mask"], levels=[0.5], colors="white", linewidths=0.45, alpha=0.88)
            ax.set_title(
                f"{blbl}\n{prefix}: $J_{{fs}}$={ev['J_fs']:.1f}, max|u|={ev['max_velocity']:.2f}\n"
                f"$\\Gamma_{{fs}}$={ev['Gamma_fs']:.1f}, Printable={ev['printable_count']}/{ev['total_cells']} ({100*ev['printable_frac']:.0f}%)",
                fontsize=8.6, fontweight="bold",
            )
            ax.set_xticks([]); ax.set_yticks([])
    fig.subplots_adjust(top=0.90, bottom=0.03, left=0.03, right=0.93, hspace=0.28, wspace=0.14)
    cax = fig.add_axes([0.945, 0.15, 0.015, 0.70])
    fig.colorbar(im, cax=cax, label="Explicit Full-Scale Velocity $|u_{fs}|$")
    fig.suptitle("Ground-Truth Explicit Stokes Flow: Stage-1 Homogenized Adjoint vs Stage-2 Best Hybrid TuRBO Refinement", fontsize=12.4, fontweight="bold", y=0.975)
    fig.savefig(os.path.join(fig_dir, "fig_module_d_explicit_fields_before_after.png"), dpi=200)
    plt.close(fig)

    print(f"\n=== Step 26 (Module D) Complete in {time.time()-t0:.1f}s! ===", flush=True)


if __name__ == "__main__":
    main()
