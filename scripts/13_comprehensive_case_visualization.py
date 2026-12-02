"""Step 13: Comprehensive All-Cases Computation, Exact Audits & Publication Visualization Suite.

Computes, audits (exact 150x150 Stokes homogenization + full-scale explicit Stokes PDE), caches,
and comprehensively visualizes EVERY computable case in TOMAS_GeomResNet (commit 7814874 baseline):

  - Case 0: Unit-Cell Periodic Micro-Flow & Section 3.1 Ideal Microstructures
            (Baseline 2D VAE, Calibrated 2D VAE, v2-AL m_eff=2, 4 [Best], 6)
  - Case 1: Bent Pipe (20x60 on [0,1]x[0,3], 1,200 cells)
            Sec 3.2 Orientation-Only + Sec 3.3a Vol (vf<=0.75) + Sec 3.3b Area (Gamma>=75.69)
            Both smooth_m2 & smooth_low_m + Full-Scale Explicit Stokes (200x600 / 160x480)
  - Case 2: Diffuser (15x15 on [0,2]x[0,2], 225 cells)
            Sec 3.4 Evolution (epochs 0, 20, 100, 260) + Sec 3.5a Complete 7-Point Pareto (Gamma=50..80)
            + Multi-Field Physics & Full-Scale 300x300 Explicit Stokes across Gamma={50, 60, 70, 80}
  - Case 3: Asymmetric Bifurcated Pipe (16x16 on [0,2]x[0,2], 256 cells, 1:3 outlet split, Gamma>=70)
            Both smooth_m2 & smooth_low_m + Raw vs Manufacturable Post-Processed (v_s>=0.03)
            + Full-Scale 256x256 Explicit Stokes
  - Case 4: Double Pipe (27x18 on [0,3]x[0,2], 486 cells, twin symmetric inlets & outlets)
            Vol (vf<=0.50) & Area (Gamma>=80.0), both smooth_m2 & smooth_low_m
            + Full-Scale 324x216 Explicit Stokes
  - Master Atlas: Executive summary comparing ALL computable cases side-by-side.

Usage:
  python scripts/13_comprehensive_case_visualization.py              # Full run (or use cache if present)
  python scripts/13_comprehensive_case_visualization.py --recompute  # Force full recomputation
  python scripts/13_comprehensive_case_visualization.py --plot-only  # Re-render all 9 figures from cache
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys
import json
import time
import argparse
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.colors import ListedColormap

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from tomas import supershape as ss
from tomas.homogenizer import FastFluidHomogenizer
from tomas.fluid_solver import Q2Q1Mesh, BoundingBox, FluidProblem, FastFluidSolver
from tomas.optimizer import ConstraintType, TopOptNet, FourierProjection, apply_reflection
from tomas.geom_resnet_surrogate import load_geom_resnet
from tomas.geom_optimizer import DirectOptConfig, run_direct_geom_optimization
from tomas.plotting import draw_multiscale_design_on_ax, draw_zoom_inset
from tomas.visualization import (
    solve_fullscale_explicit_stokes,
    audit_design_full,
    add_colorbar,
    draw_io_ports,
    plot_velocity_streamlines,
    plot_pressure_contours,
    plot_dissipation_map,
    plot_explicit_stokes,
    plot_lobe_orientation_map,
)

# Clean global matplotlib typography
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.titlesize": 9.5,
    "axes.labelsize": 9.0,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 8.0,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})


# =============================================================================
# PHASE A: COMPUTE, AUDIT & CACHE ALL COMPUTABLE CASES
# =============================================================================

def compute_all_cases(data_dir: str, res_dir: str, cache_path: str):
    t_all = time.time()
    FRESH_SEED = 2026
    al_ens = load_geom_resnet(os.path.join(data_dir, "geom_resnet_v2_al_final.pt"))
    print(f"Loaded GeomResNet v2-AL ensemble ({len(al_ens.models)} models, {al_ens.feature_version})", flush=True)

    cache = {}
    summary = {}

    # -------------------------------------------------------------------------
    # CASE 0: Unit-Cell Periodic Micro-Flow & Section 3.1 Ideal Microstructures
    # -------------------------------------------------------------------------
    print("\n=== CASE 0: Unit-Cell Periodic Micro-Flow & Section 3.1 Ideal Microstructures ===", flush=True)
    with open(os.path.join(res_dir, "exp3_1_ideal_microstructure.json"), "r") as f:
        r31_base = json.load(f)
    with open(os.path.join(res_dir, "enhanced_benchmarks_summary.json"), "r") as f:
        r31_cal = json.load(f)["sec3_1_ideal"]
    with open(os.path.join(res_dir, "active_learning_low_m_summary.json"), "r") as f:
        r_al_sum = json.load(f)
        r31_al = r_al_sum["sec3_1_smooth_low_m_ideal"]

    uc_specs = [
        ("base_vae", "Baseline 2D VAE\n(Paper Sec 3.1)", np.array(r31_base["shape_params_6"], dtype=np.float64),
         r31_base["decoder_pred"]["C00"], r31_base["decoder_pred"]["C11"], r31_base["decoder_pred"]["solid_vf"]),
        ("cal_vae", "Calibrated 2D VAE\n(On-Manifold)", np.array(r31_cal["shape_params_6"], dtype=np.float64),
         r31_cal["pred"]["C00"], r31_cal["pred"]["C11"], r31_cal["pred"]["vf"]),
        ("v2al_m2", r"v2-AL $m_{\mathrm{eff}}=2$" + "\n(Smooth Airfoil)", np.array(r31_al["per_lobe"]["m_eff_2"]["shape_params_6"], dtype=np.float64),
         r31_al["per_lobe"]["m_eff_2"]["pred"]["C00"], r31_al["per_lobe"]["m_eff_2"]["pred"]["C11"], r31_al["per_lobe"]["m_eff_2"]["pred"]["vf"]),
        ("v2al_m4", r"v2-AL $m_{\mathrm{eff}}=4$ [Best]" + "\n(Streamlined Blade)", np.array(r31_al["per_lobe"]["m_eff_4"]["shape_params_6"], dtype=np.float64),
         r31_al["per_lobe"]["m_eff_4"]["pred"]["C00"], r31_al["per_lobe"]["m_eff_4"]["pred"]["C11"], r31_al["per_lobe"]["m_eff_4"]["pred"]["vf"]),
        ("v2al_m6", r"v2-AL $m_{\mathrm{eff}}=6$" + "\n(Smooth 6-Lobe Fin)", np.array(r31_al["per_lobe"]["m_eff_6"]["shape_params_6"], dtype=np.float64),
         r31_al["per_lobe"]["m_eff_6"]["pred"]["C00"], r31_al["per_lobe"]["m_eff_6"]["pred"]["C11"], r31_al["per_lobe"]["m_eff_6"]["pred"]["vf"]),
    ]

    hom = FastFluidHomogenizer(150, 150, mtype=-2)
    case0 = {}
    summary["case0_unit_cell_sec31"] = {}
    for key, label, sp6, p_c00, p_c11, p_vf in uc_specs:
        mstr = ss.SuperShapes.from_6params(sp6[None, :])
        polys, _ = ss.super_shape_to_shapely_polygon(mstr, prune_out_intersecting_shapes=False)
        true_vf = float(ss.compute_shapely_polygon_area(polys)[0] / 4.0)
        true_per = float(ss.compute_shapely_polygon_perimeter(polys)[0] / 4.0)
        img = ss.project_shapely_polygons_to_density(polys, 150, 150, flip_inside_out=True)[0]
        CH, fields = hom.homogenize_with_fields(img)
        c00_t, c11_t = float(CH[0, 0]), float(CH[1, 1])
        tr_t = c00_t + c11_t
        tr_p = float(p_c00 + p_c11)
        aniso = max(c00_t, c11_t) / max(min(c00_t, c11_t), 1e-8)
        case0[key] = {
            "label": label,
            "shape_params_6": sp6,
            "CH": CH,
            "fields": fields,
            "true_vf": true_vf,
            "true_perim": true_per,
            "pred_c00": float(p_c00),
            "pred_c11": float(p_c11),
            "pred_vf": float(p_vf),
            "aniso": float(aniso),
        }
        summary["case0_unit_cell_sec31"][key] = {
            "m_eff": int(2 * round(sp6[2])),
            "true_C00": c00_t, "true_C11": c11_t, "true_trace": tr_t,
            "pred_C00": float(p_c00), "pred_C11": float(p_c11), "pred_trace": tr_p,
            "trace_err_pct": float(100.0 * abs(tr_p - tr_t) / tr_t),
            "true_vf": true_vf, "pred_vf": float(p_vf),
            "true_norm_perim": true_per, "anisotropy": float(aniso),
        }
        print(f"  [{key}] m_eff={int(2*round(sp6[2]))} | C00={c00_t:.5f}, C11={c11_t:.5f}, tr={tr_t:.5f} "
              f"(pred err={100*abs(tr_p-tr_t)/tr_t:.2f}%), vs={true_vf:.4f}, aniso={aniso:.2f}x", flush=True)
    hom.close()
    cache["case0"] = case0

    # -------------------------------------------------------------------------
    # CASE 1: Bent Pipe (20x60 on [0,1]x[0,3]) — Sec 3.2, Sec 3.3a, Sec 3.3b
    # -------------------------------------------------------------------------
    print("\n=== CASE 1: Bent Pipe (20x60, Sec 3.2 Orient + Sec 3.3a Vol + Sec 3.3b Area) ===", flush=True)
    bp_mesh = Q2Q1Mesh(20, 60, BoundingBox(0.0, 0.0, 1.0, 3.0))
    bp_solver = FastFluidSolver(bp_mesh, FluidProblem.BENT_PIPE)
    case1 = {}
    summary["case1_bent_pipe"] = {}

    # 1a: Sec 3.2 Orientation-Only with v2-AL best ideal shape (m_eff=4)
    best31 = r31_al["best"]
    sp6_star = np.tile(np.array(best31["shape_params_6"], dtype=np.float64)[None, :], (bp_mesh.num_elems, 1))
    xy_ref, theta_signs = apply_reflection(
        torch.tensor(bp_mesh.elem_centers, dtype=torch.float64),
        sym_x_axis=True, sym_y_axis=False, mid_x=0.5, mid_y=1.5,
    )
    fmap = FourierProjection(bp_mesh, enabled=True, num_terms=100, max_radius=960.0, min_radius=8.0)
    xy_feat = fmap.apply(xy_ref).detach()
    c00_star_p = torch.full((bp_mesh.num_elems,), best31["pred"]["C00"] + 1e-6, dtype=torch.float64)
    c11_star_p = torch.full((bp_mesh.num_elems,), best31["pred"]["C11"] + 1e-6, dtype=torch.float64)
    net32 = TopOptNet(xy_feat.shape[1], output_dim=1, num_layers=2, num_neurons=32, seed=FRESH_SEED)
    opt32 = torch.optim.Adam(net32.parameters(), amsgrad=True, lr=5e-3)
    hist32 = {"epoch": [], "dissipated_power": []}
    for ep in range(251):
        opt32.zero_grad()
        _, th_raw = net32(xy_feat)
        th = th_raw * theta_signs
        J, _ = bp_solver.solve_and_objective(c00_star_p, c11_star_p, th)
        hist32["epoch"].append(ep)
        hist32["dissipated_power"].append(float(J.item()))
        if ep < 250:
            J.backward()
            torch.nn.utils.clip_grad_norm_(net32.parameters(), 0.5)
            opt32.step()
    with torch.no_grad():
        _, th_raw_f = net32(xy_feat)
        th32 = (th_raw_f * theta_signs).detach().cpu().numpy()
        c00_star_t = np.full(bp_mesh.num_elems, best31["true"]["C00"], dtype=np.float64)
        c11_star_t = np.full(bp_mesh.num_elems, best31["true"]["C11"], dtype=np.float64)
        J32_true_t, S32_true_t = bp_solver.solve_and_objective(
            torch.tensor(c00_star_t + 1e-6, dtype=torch.float64),
            torch.tensor(c11_star_t + 1e-6, dtype=torch.float64),
            torch.tensor(th32, dtype=torch.float64),
        )
    S32_true = S32_true_t.detach().cpu().numpy()
    fs32 = solve_fullscale_explicit_stokes(
        FluidProblem.BENT_PIPE, sp6_star, th32, macro_nelx=20, macro_nely=60, sub_res=10, lx=1.0, ly=3.0
    )
    case1["sec32_orient"] = {
        "shape_params_6": sp6_star,
        "theta": th32,
        "history": hist32,
        "pred_J": float(hist32["dissipated_power"][-1]),
        "true_J": float(J32_true_t.item()),
        "nodal": bp_solver.get_nodal_fields(S32_true),
        "dissip": bp_solver.get_elemental_dissipation(c00_star_t + 1e-6, c11_star_t + 1e-6, th32, S32_true),
        "fullscale": fs32,
    }
    summary["case1_bent_pipe"]["sec32_orient"] = {
        "pred_J": float(hist32["dissipated_power"][-1]),
        "true_J": float(J32_true_t.item()),
        "rel_err_J_pct": float(100.0 * abs(hist32["dissipated_power"][-1] - J32_true_t.item()) / J32_true_t.item()),
        "fs_nx": fs32["nx"], "fs_ny": fs32["ny"],
        "fs_max_vel": fs32["max_velocity"], "fs_J_explicit": fs32["J_explicit"],
    }
    print(f"  [Sec 3.2 Orient-Only] J={J32_true_t.item():.3f} | Explicit {fs32['nx']}x{fs32['ny']} max|u|={fs32['max_velocity']:.3f}, J_fs={fs32['J_explicit']:.2f} ({fs32['elapsed_sec']:.1f}s)", flush=True)

    # 1b & 1c: Sec 3.3a Vol=0.75 and Sec 3.3b Area=75.69 for smooth_m2 & smooth_low_m
    for mode in ["smooth_m2", "smooth_low_m"]:
        r_vol = run_direct_geom_optimization(bp_solver, al_ens, DirectOptConfig(
            mode=mode, num_epochs=301, lr=4e-3, alpha0=2.0, del_alpha=1.0,
            constraint_type=ConstraintType.VOLUME, desired_vol_frac=0.75,
            sym_x_axis=True, sym_y_axis=False, num_fourier_terms=100,
            max_radius=960.0, min_radius=8.0,
            snapshot_epochs=[0, 150, 300], re_init_j0_epoch=20, print_every=150, nn_seed=FRESH_SEED,
        ))
        aud_vol = audit_design_full(bp_solver, r_vol["final"], num_workers=16)
        fs_vol = solve_fullscale_explicit_stokes(
            FluidProblem.BENT_PIPE, r_vol["final"]["shape_params_6"], r_vol["final"]["theta"],
            macro_nelx=20, macro_nely=60, sub_res=10, lx=1.0, ly=3.0,
        )

        r_per = run_direct_geom_optimization(bp_solver, al_ens, DirectOptConfig(
            mode=mode, num_epochs=301, lr=4e-3, alpha0=1.0, del_alpha=0.1,
            constraint_type=ConstraintType.PERIMETER, desired_perimeter=75.69,
            sym_x_axis=True, sym_y_axis=False, num_fourier_terms=100,
            max_radius=960.0, min_radius=8.0,
            snapshot_epochs=[0, 150, 300], re_init_j0_epoch=20, print_every=150, nn_seed=FRESH_SEED,
        ))
        aud_per = audit_design_full(bp_solver, r_per["final"], num_workers=16)
        fs_per = solve_fullscale_explicit_stokes(
            FluidProblem.BENT_PIPE, r_per["final"]["shape_params_6"], r_per["final"]["theta"],
            macro_nelx=20, macro_nely=60, sub_res=10, lx=1.0, ly=3.0,
        )

        case1[f"{mode}_vol"] = {"run": {"history": r_vol["history"], "final": r_vol["final"]}, "audit": aud_vol, "fullscale": fs_vol}
        case1[f"{mode}_per"] = {"run": {"history": r_per["history"], "final": r_per["final"]}, "audit": aud_per, "fullscale": fs_per}
        summary["case1_bent_pipe"][f"{mode}_vol"] = {
            **aud_vol["metrics"], "fs_nx": fs_vol["nx"], "fs_ny": fs_vol["ny"],
            "fs_max_vel": fs_vol["max_velocity"], "fs_J_explicit": fs_vol["J_explicit"],
        }
        summary["case1_bent_pipe"][f"{mode}_per"] = {
            **aud_per["metrics"], "fs_nx": fs_per["nx"], "fs_ny": fs_per["ny"],
            "fs_max_vel": fs_per["max_velocity"], "fs_J_explicit": fs_per["J_explicit"],
        }
        print(f"  [Bent {mode} Vol] J={aud_vol['metrics']['true_J']:.3f} (err {aud_vol['metrics']['rel_err_J_pct']:.3f}%), "
              f"Frob={aud_vol['metrics']['cell_frob_med_err_pct']:.2f}%, J_fs={fs_vol['J_explicit']:.2f} ({fs_vol['elapsed_sec']:.1f}s)", flush=True)
        print(f"  [Bent {mode} Per] J={aud_per['metrics']['true_J']:.3f} (err {aud_per['metrics']['rel_err_J_pct']:.3f}%), "
              f"G={aud_per['metrics']['true_Gamma']:.2f}, Frob={aud_per['metrics']['cell_frob_med_err_pct']:.2f}%, J_fs={fs_per['J_explicit']:.2f} ({fs_per['elapsed_sec']:.1f}s)", flush=True)
    bp_solver.close()
    cache["case1"] = case1

    # -------------------------------------------------------------------------
    # CASE 2: Diffuser (15x15 on [0,2]x[0,2]) — Sec 3.4 Evolution + Sec 3.5 Pareto & 300x300 Stokes
    # -------------------------------------------------------------------------
    print("\n=== CASE 2: Diffuser (15x15, Sec 3.4 Evolution + Sec 3.5 Pareto + 300x300 Explicit Stokes) ===", flush=True)
    df_mesh = Q2Q1Mesh(15, 15, BoundingBox(0.0, 0.0, 2.0, 2.0))
    df_solver = FastFluidSolver(df_mesh, FluidProblem.DIFFUSER)
    case2 = {"pareto_low_m": {}, "pareto_m2": {}, "audits_low_m": {}, "audits_m2": {}, "fullscale_low_m": {}, "fullscale_m2": {}}
    summary["case2_diffuser"] = {"pareto_low_m": [], "pareto_m2": [], "audits": {}}

    # 2a: Fresh Sec 3.4 Evolution from epoch 0 at Gamma=60 (smooth_low_m) with snapshots [0, 20, 100, 260]
    r_evo60 = run_direct_geom_optimization(df_solver, al_ens, DirectOptConfig(
        mode="smooth_low_m", num_epochs=261, lr=5e-3, alpha0=1.5, del_alpha=0.50,
        constraint_type=ConstraintType.PERIMETER, desired_perimeter=60.0,
        sym_x_axis=True, sym_y_axis=False, num_fourier_terms=100,
        snapshot_epochs=[0, 20, 100, 260], re_init_j0_epoch=20, print_every=130, nn_seed=FRESH_SEED,
    ))
    case2["evo60_low_m"] = {"history": r_evo60["history"], "snapshots": r_evo60["snapshots"], "final": r_evo60["final"]}

    # 2b: Complete 7-point Pareto (50..80) for smooth_low_m (reverse warm-start) & smooth_m2 (forward)
    targets = [50.0, 55.0, 60.0, 65.0, 70.0, 75.0, 80.0]
    prev_sd = None
    for idx_r, tgt in enumerate(targets[::-1]):
        r = run_direct_geom_optimization(df_solver, al_ens, DirectOptConfig(
            mode="smooth_low_m", num_epochs=261,
            lr=5e-3 if idx_r == 0 else 2.5e-3,
            alpha0=2.0 if idx_r == 0 else 3.0,
            del_alpha=0.80 if idx_r == 0 else 0.45,
            constraint_type=ConstraintType.PERIMETER, desired_perimeter=tgt,
            sym_x_axis=True, sym_y_axis=False, num_fourier_terms=100,
            snapshot_epochs=[0, 130, 260], re_init_j0_epoch=20 if idx_r == 0 else None,
            print_every=260, nn_seed=FRESH_SEED, init_state_dict=prev_sd,
        ))
        prev_sd = r["state_dict"]
        case2["pareto_low_m"][tgt] = {"history": r["history"], "final": r["final"]}
    for tgt in targets:
        fin = case2["pareto_low_m"][tgt]["final"]
        summary["case2_diffuser"]["pareto_low_m"].append({
            "target": tgt, "achieved": float(fin["contact_area"]),
            "J": float(fin["dissipated_power"]), "fluid_vf": float(fin["fluid_vol_frac"]),
        })

    prev_sd = None
    for idx_m2, tgt in enumerate(targets):
        r = run_direct_geom_optimization(df_solver, al_ens, DirectOptConfig(
            mode="smooth_m2", num_epochs=301 if idx_m2 == 0 else 251,
            lr=4e-3 if idx_m2 == 0 else 2e-3,
            alpha0=1.0 if idx_m2 == 0 else 3.0, del_alpha=0.12,
            constraint_type=ConstraintType.PERIMETER, desired_perimeter=tgt,
            sym_x_axis=True, sym_y_axis=False, num_fourier_terms=100,
            snapshot_epochs=[0, 130, 250], re_init_j0_epoch=20 if idx_m2 == 0 else None,
            print_every=250, nn_seed=FRESH_SEED, init_state_dict=prev_sd,
        ))
        prev_sd = r["state_dict"]
        case2["pareto_m2"][tgt] = {"history": r["history"], "final": r["final"]}
        fin = r["final"]
        summary["case2_diffuser"]["pareto_m2"].append({
            "target": tgt, "achieved": float(fin["contact_area"]),
            "J": float(fin["dissipated_power"]), "fluid_vf": float(fin["fluid_vol_frac"]),
        })

    # Audits & 300x300 Explicit Stokes across Gamma in {50, 60, 70, 80}
    for tgt in [50.0, 60.0, 70.0, 80.0]:
        aud_lm = audit_design_full(df_solver, case2["pareto_low_m"][tgt]["final"], num_workers=16)
        fs_lm = solve_fullscale_explicit_stokes(
            FluidProblem.DIFFUSER,
            case2["pareto_low_m"][tgt]["final"]["shape_params_6"],
            case2["pareto_low_m"][tgt]["final"]["theta"],
            macro_nelx=15, macro_nely=15, sub_res=20, lx=2.0, ly=2.0,
        )
        case2["audits_low_m"][tgt] = aud_lm
        case2["fullscale_low_m"][tgt] = fs_lm
        summary["case2_diffuser"]["audits"][f"smooth_low_m_g{int(tgt)}"] = {
            **aud_lm["metrics"], "fs_nx": fs_lm["nx"], "fs_ny": fs_lm["ny"],
            "fs_max_vel": fs_lm["max_velocity"], "fs_interior_max_vel": fs_lm["interior_max_velocity"],
            "fs_J_explicit": fs_lm["J_explicit"],
        }

        aud_m2 = audit_design_full(df_solver, case2["pareto_m2"][tgt]["final"], num_workers=16)
        case2["audits_m2"][tgt] = aud_m2
        summary["case2_diffuser"]["audits"][f"smooth_m2_g{int(tgt)}"] = aud_m2["metrics"]
        print(f"  [Diffuser low_m G={int(tgt)}] J={aud_lm['metrics']['true_J']:.2f} (err {aud_lm['metrics']['rel_err_J_pct']:.2f}%), "
              f"G={aud_lm['metrics']['true_Gamma']:.1f}, Frob={aud_lm['metrics']['cell_frob_med_err_pct']:.2f}%, "
              f"300x300 max|u|={fs_lm['max_velocity']:.2f}, J_fs={fs_lm['J_explicit']:.1f} ({fs_lm['elapsed_sec']:.1f}s)", flush=True)

    # Also 300x300 explicit for smooth_m2 at Gamma=60 for direct comparison
    fs_m2_60 = solve_fullscale_explicit_stokes(
        FluidProblem.DIFFUSER,
        case2["pareto_m2"][60.0]["final"]["shape_params_6"],
        case2["pareto_m2"][60.0]["final"]["theta"],
        macro_nelx=15, macro_nely=15, sub_res=20, lx=2.0, ly=2.0,
    )
    case2["fullscale_m2"][60.0] = fs_m2_60
    df_solver.close()
    cache["case2"] = case2

    # -------------------------------------------------------------------------
    # CASE 3: Bifurcated Pipe (16x16 on [0,2]x[0,2], 1:3 asymmetric split, Gamma>=70)
    # -------------------------------------------------------------------------
    print("\n=== CASE 3: Asymmetric Bifurcated Pipe (16x16, Gamma>=70, 256x256 Explicit Stokes) ===", flush=True)
    bf_mesh = Q2Q1Mesh(16, 16, BoundingBox(0.0, 0.0, 2.0, 2.0))
    bf_solver = FastFluidSolver(bf_mesh, FluidProblem.BIFFURCATED_PIPE)
    case3 = {}
    summary["case3_bifurcated"] = {}
    for mode in ["smooth_m2", "smooth_low_m"]:
        r_bf = run_direct_geom_optimization(bf_solver, al_ens, DirectOptConfig(
            mode=mode, num_epochs=301, lr=4e-3, alpha0=1.0,
            del_alpha=0.35 if mode == "smooth_low_m" else 0.15,
            constraint_type=ConstraintType.PERIMETER, desired_perimeter=70.0,
            sym_x_axis=False, sym_y_axis=False, num_fourier_terms=100,
            snapshot_epochs=[0, 150, 300], re_init_j0_epoch=20, print_every=150, nn_seed=FRESH_SEED,
        ))
        aud_bf = audit_design_full(bf_solver, r_bf["final"], num_workers=16, min_vf_threshold=0.03)
        fs_raw = solve_fullscale_explicit_stokes(
            FluidProblem.BIFFURCATED_PIPE, r_bf["final"]["shape_params_6"], r_bf["final"]["theta"],
            macro_nelx=16, macro_nely=16, sub_res=16, lx=2.0, ly=2.0,
        )
        fs_post = solve_fullscale_explicit_stokes(
            FluidProblem.BIFFURCATED_PIPE, r_bf["final"]["shape_params_6"], r_bf["final"]["theta"],
            macro_nelx=16, macro_nely=16, sub_res=16, lx=2.0, ly=2.0,
            solid_vf_per_elem=aud_bf["true_areas"], min_vf_threshold=0.03,
        )
        case3[mode] = {
            "run": {"history": r_bf["history"], "final": r_bf["final"]},
            "audit": aud_bf,
            "fullscale_raw": fs_raw,
            "fullscale_post": fs_post,
        }
        summary["case3_bifurcated"][mode] = {
            **aud_bf["metrics"],
            "fs_nx": fs_raw["nx"], "fs_ny": fs_raw["ny"],
            "fs_raw_max_vel": fs_raw["max_velocity"], "fs_raw_J_explicit": fs_raw["J_explicit"],
            "fs_post_max_vel": fs_post["max_velocity"], "fs_post_J_explicit": fs_post["J_explicit"],
        }
        print(f"  [Bifurcated {mode}] J={aud_bf['metrics']['true_J']:.2f} (err {aud_bf['metrics']['rel_err_J_pct']:.2f}%), "
              f"G={aud_bf['metrics']['true_Gamma']:.1f}, Printable={aud_bf['metrics']['printable_cells_ge_0p03']}/256, "
              f"256x256 J_fs(raw/post)={fs_raw['J_explicit']:.1f}/{fs_post['J_explicit']:.1f}", flush=True)
    bf_solver.close()
    cache["case3"] = case3

    # -------------------------------------------------------------------------
    # CASE 4: Double Pipe (27x18 on [0,3]x[0,2], twin symmetric inlets & outlets)
    # -------------------------------------------------------------------------
    print("\n=== CASE 4: Double Pipe (27x18 on [0,3]x[0,2], Vol<=0.50 & Area>=80.0) ===", flush=True)
    dp_mesh = Q2Q1Mesh(27, 18, BoundingBox(0.0, 0.0, 3.0, 2.0))
    dp_solver = FastFluidSolver(dp_mesh, FluidProblem.DOUBLE_PIPE)
    case4 = {}
    summary["case4_double_pipe"] = {}
    for mode in ["smooth_m2", "smooth_low_m"]:
        # 4a: Classic Borrvall-Petersson Volume Constraint (vf <= 0.50 -> twin channels or merged channel!)
        r_dp_vol = run_direct_geom_optimization(dp_solver, al_ens, DirectOptConfig(
            mode=mode, num_epochs=301, lr=4e-3, alpha0=2.0, del_alpha=0.8,
            constraint_type=ConstraintType.VOLUME, desired_vol_frac=0.50,
            sym_x_axis=True, sym_y_axis=True, num_fourier_terms=100,
            max_radius=750.0, min_radius=15.0,
            snapshot_epochs=[0, 150, 300], re_init_j0_epoch=20, print_every=150, nn_seed=FRESH_SEED,
        ))
        aud_dp_vol = audit_design_full(dp_solver, r_dp_vol["final"], num_workers=16)
        fs_dp_vol = solve_fullscale_explicit_stokes(
            FluidProblem.DOUBLE_PIPE, r_dp_vol["final"]["shape_params_6"], r_dp_vol["final"]["theta"],
            macro_nelx=27, macro_nely=18, sub_res=12, lx=3.0, ly=2.0,
        )

        # 4b: Contact Area Constraint (Gamma >= 80.0)
        r_dp_per = run_direct_geom_optimization(dp_solver, al_ens, DirectOptConfig(
            mode=mode, num_epochs=301, lr=4e-3, alpha0=1.5,
            del_alpha=0.35 if mode == "smooth_low_m" else 0.15,
            constraint_type=ConstraintType.PERIMETER, desired_perimeter=80.0,
            sym_x_axis=True, sym_y_axis=True, num_fourier_terms=100,
            max_radius=750.0, min_radius=15.0,
            snapshot_epochs=[0, 150, 300], re_init_j0_epoch=20, print_every=150, nn_seed=FRESH_SEED,
        ))
        aud_dp_per = audit_design_full(dp_solver, r_dp_per["final"], num_workers=16)
        fs_dp_per = solve_fullscale_explicit_stokes(
            FluidProblem.DOUBLE_PIPE, r_dp_per["final"]["shape_params_6"], r_dp_per["final"]["theta"],
            macro_nelx=27, macro_nely=18, sub_res=12, lx=3.0, ly=2.0,
        )

        case4[f"{mode}_vol"] = {"run": {"history": r_dp_vol["history"], "final": r_dp_vol["final"]}, "audit": aud_dp_vol, "fullscale": fs_dp_vol}
        case4[f"{mode}_per"] = {"run": {"history": r_dp_per["history"], "final": r_dp_per["final"]}, "audit": aud_dp_per, "fullscale": fs_dp_per}
        summary["case4_double_pipe"][f"{mode}_vol"] = {
            **aud_dp_vol["metrics"], "fs_nx": fs_dp_vol["nx"], "fs_ny": fs_dp_vol["ny"],
            "fs_max_vel": fs_dp_vol["max_velocity"], "fs_J_explicit": fs_dp_vol["J_explicit"],
        }
        summary["case4_double_pipe"][f"{mode}_per"] = {
            **aud_dp_per["metrics"], "fs_nx": fs_dp_per["nx"], "fs_ny": fs_dp_per["ny"],
            "fs_max_vel": fs_dp_per["max_velocity"], "fs_J_explicit": fs_dp_per["J_explicit"],
        }
        print(f"  [DoublePipe {mode} Vol=0.50] J={aud_dp_vol['metrics']['true_J']:.3f} (err {aud_dp_vol['metrics']['rel_err_J_pct']:.3f}%), "
              f"vf={aud_dp_vol['metrics']['true_fluid_vf']:.3f}, Frob={aud_dp_vol['metrics']['cell_frob_med_err_pct']:.2f}%, "
              f"324x216 J_fs={fs_dp_vol['J_explicit']:.2f}", flush=True)
        print(f"  [DoublePipe {mode} Per=80.0] J={aud_dp_per['metrics']['true_J']:.3f} (err {aud_dp_per['metrics']['rel_err_J_pct']:.3f}%), "
              f"G={aud_dp_per['metrics']['true_Gamma']:.2f}, Frob={aud_dp_per['metrics']['cell_frob_med_err_pct']:.2f}%, "
              f"324x216 J_fs={fs_dp_per['J_explicit']:.2f}", flush=True)
    dp_solver.close()
    cache["case4"] = case4

    summary["total_compute_sec"] = float(time.time() - t_all)
    cache["summary"] = summary

    torch.save(cache, cache_path)
    with open(os.path.join(res_dir, "comprehensive_case_visualization.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved full cache ({cache_path}) and summary JSON in {summary['total_compute_sec']:.1f}s!", flush=True)
    return cache


# =============================================================================
# PHASE B: GENERATE ALL 9 PUBLICATION-QUALITY FIGURES
# =============================================================================

def _mask_solid_velocity(u: np.ndarray, v: np.ndarray, fluid_mask: np.ndarray):
    """Mask solid-interior velocity to NaN so streamlines only render in the fluid pore space."""
    ny, nx = fluid_mask.shape
    node_fluid = np.zeros((ny + 1, nx + 1), dtype=bool)
    fm = fluid_mask > 0
    node_fluid[:-1, :-1] |= fm
    node_fluid[1:, :-1] |= fm
    node_fluid[:-1, 1:] |= fm
    node_fluid[1:, 1:] |= fm
    return np.where(node_fluid, u, np.nan), np.where(node_fluid, v, np.nan)


def plot_all_figures(cache: dict, fig_dir: str):
    os.makedirs(fig_dir, exist_ok=True)
    summary = cache["summary"]

    # -------------------------------------------------------------------------
    # FIG 1: Case 0 — Unit-Cell Periodic 150x150 Micro-Flow & Sec 3.1 Optima
    # -------------------------------------------------------------------------
    print("Rendering viz01_unit_cell_microflow_and_sec31.png ...", flush=True)
    c0 = cache["case0"]
    keys0 = ["base_vae", "cal_vae", "v2al_m2", "v2al_m4", "v2al_m6"]
    fig = plt.figure(figsize=(16.5, 11.4), dpi=200)
    gs = GridSpec(4, 5, height_ratios=[1.0, 1.0, 1.0, 0.96], hspace=0.36, wspace=0.30)

    xs_u = np.linspace(-1.0, 1.0, 151)
    ys_u = np.linspace(-1.0, 1.0, 151)
    xc_u = np.linspace(-1.0 + 1.0 / 150, 1.0 - 1.0 / 150, 150)

    for col, k in enumerate(keys0):
        d = c0[k]
        f = d["fields"]
        sp6 = d["shape_params_6"]
        m_eff = int(2 * round(sp6[2]))
        u1_m, v1_m = _mask_solid_velocity(f["u1"], f["v1"], f["fluid_mask"])
        u2_m, v2_m = _mask_solid_velocity(f["u2"], f["v2"], f["fluid_mask"])

        # Row 0: Exact super-shape geometry
        ax0 = fig.add_subplot(gs[0, col])
        mstr = ss.SuperShapes.from_6params(sp6[None, :])
        xp, yp = ss.get_euclidean_coords_of_points_on_surf_super_shape(mstr, num_div=300)
        ax0.set_facecolor("#DAE8FC")
        ax0.fill(np.clip(xp[0], -1, 1), np.clip(yp[0], -1, 1), facecolor="#F8CECC", edgecolor="black", lw=1.3)
        ax0.set_xlim(-1, 1); ax0.set_ylim(-1, 1); ax0.set_aspect("equal")
        ax0.set_xticks([]); ax0.set_yticks([])
        ax0.set_title(
            f"{d['label']}\n$m_{{eff}}={m_eff}$, $v_s={d['true_vf']:.3f}$, $\\Gamma_c={2*d['true_perim']:.2f}$",
            fontsize=8.8, fontweight="bold",
        )

        # Row 1: Micro-scale x-flow |u^(1)| + fluid-only streamlines
        ax1 = fig.add_subplot(gs[1, col])
        im1 = ax1.imshow(f["umag1"], origin="lower", extent=[-1, 1, -1, 1], cmap="turbo", interpolation="bilinear")
        ax1.contour(xc_u, xc_u, f["fluid_mask"], levels=[0.5], colors="white", linewidths=1.0)
        ax1.streamplot(xs_u[::3], ys_u[::3], u1_m[::3, ::3], v1_m[::3, ::3],
                       color=(1, 1, 1, 0.80), density=0.95, linewidth=0.70, arrowsize=0.68)
        ax1.set_xlim(-1, 1); ax1.set_ylim(-1, 1); ax1.set_aspect("equal")
        ax1.set_xticks([]); ax1.set_yticks([])
        ax1.set_title(f"x-Flow: $C_{{00}}={d['CH'][0,0]:.5f}$", fontsize=8.6)
        add_colorbar(ax1, im1, label=r"$|\mathbf{u}^{(1)}|$" if col == 4 else "", size="6%", pad=0.04, fontsize=7.5)

        # Row 2: Micro-scale y-flow |u^(2)| + fluid-only streamlines
        ax2 = fig.add_subplot(gs[2, col])
        im2 = ax2.imshow(f["umag2"], origin="lower", extent=[-1, 1, -1, 1], cmap="turbo", interpolation="bilinear")
        ax2.contour(xc_u, xc_u, f["fluid_mask"], levels=[0.5], colors="white", linewidths=1.0)
        ax2.streamplot(xs_u[::3], ys_u[::3], u2_m[::3, ::3], v2_m[::3, ::3],
                       color=(1, 1, 1, 0.80), density=0.95, linewidth=0.70, arrowsize=0.68)
        ax2.set_xlim(-1, 1); ax2.set_ylim(-1, 1); ax2.set_aspect("equal")
        ax2.set_xticks([]); ax2.set_yticks([])
        ax2.set_title(f"y-Flow: $C_{{11}}={d['CH'][1,1]:.5f}$", fontsize=8.6)
        add_colorbar(ax2, im2, label=r"$|\mathbf{u}^{(2)}|$" if col == 4 else "", size="6%", pad=0.04, fontsize=7.5)

    # Row 3 Left (cols 0..2): Predicted vs True trace(C) & components bar chart
    ax_b1 = fig.add_subplot(gs[3, :3])
    short_names = ["Baseline\n2D VAE", "Calibrated\n2D VAE", "v2-AL\n(m=2)", "v2-AL\n(m=4, Best)", "v2-AL\n(m=6)"]
    x_pos = np.arange(len(keys0))
    w = 0.25
    tr_pred = [summary["case0_unit_cell_sec31"][k]["pred_trace"] for k in keys0]
    tr_true = [summary["case0_unit_cell_sec31"][k]["true_trace"] for k in keys0]
    c11_t_arr = [summary["case0_unit_cell_sec31"][k]["true_C11"] for k in keys0]
    ax_b1.bar(x_pos - w, tr_pred, w, color="#94a3b8", label=r"Surrogate Pred $\hat{C}_{00}+\hat{C}_{11}$")
    ax_b1.bar(x_pos, tr_true, w, color="#059669", label=r"True 150×150 FEA $C_{00}+C_{11}$")
    ax_b1.bar(x_pos + w, c11_t_arr, w, color="#2563eb", alpha=0.85, label=r"True Major Axis $C_{11}$")
    for i, k in enumerate(keys0):
        err_p = summary["case0_unit_cell_sec31"][k]["trace_err_pct"]
        ax_b1.text(x_pos[i], max(tr_pred[i], tr_true[i]) + 0.0008, f"err {err_p:.2f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax_b1.set_xticks(x_pos); ax_b1.set_xticklabels(short_names, fontsize=8.5)
    ax_b1.set_ylabel("Permeability Tensor Value")
    ax_b1.set_ylim(0, max(max(tr_pred), max(tr_true)) * 1.38)
    ax_b1.set_title("(d) Surrogate vs. Exact 150×150 Permeability Accuracy (Target $v_s = 0.25$)", fontsize=9.5, fontweight="bold")
    ax_b1.legend(loc="upper right", ncol=3, fontsize=7.5, framealpha=0.92)
    ax_b1.grid(axis="y", alpha=0.3)

    # Row 3 Right (cols 3..4): Anisotropy ratio & volume fraction precision
    ax_b2 = fig.add_subplot(gs[3, 3:])
    aniso_vals = [summary["case0_unit_cell_sec31"][k]["anisotropy"] for k in keys0]
    vf_err = [abs(summary["case0_unit_cell_sec31"][k]["true_vf"] - 0.25) * 100.0 for k in keys0]
    ax_b2.bar(x_pos, aniso_vals, 0.52, color=["#64748b", "#7c3aed", "#3b82f6", "#10b981", "#f59e0b"], alpha=0.9)
    ax_b2.set_yscale("log")
    ax_b2.set_xticks(x_pos); ax_b2.set_xticklabels(short_names, fontsize=8.2)
    ax_b2.set_ylabel(r"Anisotropy Ratio $C_{\max}/C_{\min}$ (log)")
    ax_b2.set_ylim(0.8, max(aniso_vals) * 3.8)
    for i, (av, ve) in enumerate(zip(aniso_vals, vf_err)):
        ax_b2.text(x_pos[i], av * 1.15, f"{av:.1f}×\n(|Δv|={ve:.2f}%)", ha="center", va="bottom", fontsize=7.2)
    ax_b2.set_title("(e) Hydrodynamic Anisotropy & $v_s=0.25$ Fidelity", fontsize=9.5, fontweight="bold")
    ax_b2.grid(axis="y", alpha=0.3, which="both")

    fig.suptitle("Case 0 (Section 3.1): Unit-Cell Optimal Microstructures & Exact 150×150 Periodic Stokes Micro-Flow Fields", fontsize=13, fontweight="bold", y=0.96)
    fig.savefig(os.path.join(fig_dir, "viz01_unit_cell_microflow_and_sec31.png"), bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # FIG 2: Case 1 — Bent Pipe Multi-Field Physics Atlas (Sec 3.2, 3.3a, 3.3b)
    # -------------------------------------------------------------------------
    print("Rendering viz02_bent_pipe_all_modes_physics.png ...", flush=True)
    c1 = cache["case1"]
    bp_rows = [
        ("Sec 3.2 Orientation-Only\n($M^*$ Fixed, $m_{eff}=4$)", c1["sec32_orient"]["shape_params_6"], c1["sec32_orient"]["theta"],
         c1["sec32_orient"]["nodal"], c1["sec32_orient"]["dissip"], c1["sec32_orient"]["fullscale"],
         f"J={c1['sec32_orient']['true_J']:.2f}\n$J_{{fs}}$={c1['sec32_orient']['fullscale']['J_explicit']:.1f}"),
        ("Sec 3.3a Vol $v_f \\leq 0.75$\n(smooth_m2)", c1["smooth_m2_vol"]["run"]["final"]["shape_params_6"], c1["smooth_m2_vol"]["run"]["final"]["theta"],
         c1["smooth_m2_vol"]["audit"]["nodal"], c1["smooth_m2_vol"]["audit"]["dissip"], c1["smooth_m2_vol"]["fullscale"],
         f"J={c1['smooth_m2_vol']['audit']['metrics']['true_J']:.2f} (err {c1['smooth_m2_vol']['audit']['metrics']['rel_err_J_pct']:.2f}%)\n$\\Gamma$={c1['smooth_m2_vol']['audit']['metrics']['true_Gamma']:.1f}, $J_{{fs}}$={c1['smooth_m2_vol']['fullscale']['J_explicit']:.1f}"),
        ("Sec 3.3a Vol $v_f \\leq 0.75$\n(smooth_low_m)", c1["smooth_low_m_vol"]["run"]["final"]["shape_params_6"], c1["smooth_low_m_vol"]["run"]["final"]["theta"],
         c1["smooth_low_m_vol"]["audit"]["nodal"], c1["smooth_low_m_vol"]["audit"]["dissip"], c1["smooth_low_m_vol"]["fullscale"],
         f"J={c1['smooth_low_m_vol']['audit']['metrics']['true_J']:.2f} (err {c1['smooth_low_m_vol']['audit']['metrics']['rel_err_J_pct']:.2f}%)\n$\\Gamma$={c1['smooth_low_m_vol']['audit']['metrics']['true_Gamma']:.1f}, $J_{{fs}}$={c1['smooth_low_m_vol']['fullscale']['J_explicit']:.1f}"),
        ("Sec 3.3b Area $\\Gamma \\geq 75.69$\n(smooth_m2)", c1["smooth_m2_per"]["run"]["final"]["shape_params_6"], c1["smooth_m2_per"]["run"]["final"]["theta"],
         c1["smooth_m2_per"]["audit"]["nodal"], c1["smooth_m2_per"]["audit"]["dissip"], c1["smooth_m2_per"]["fullscale"],
         f"J={c1['smooth_m2_per']['audit']['metrics']['true_J']:.2f} (err {c1['smooth_m2_per']['audit']['metrics']['rel_err_J_pct']:.2f}%)\n$\\Gamma$={c1['smooth_m2_per']['audit']['metrics']['true_Gamma']:.1f}, $J_{{fs}}$={c1['smooth_m2_per']['fullscale']['J_explicit']:.1f}"),
        ("Sec 3.3b Area $\\Gamma \\geq 75.69$\n(smooth_low_m)", c1["smooth_low_m_per"]["run"]["final"]["shape_params_6"], c1["smooth_low_m_per"]["run"]["final"]["theta"],
         c1["smooth_low_m_per"]["audit"]["nodal"], c1["smooth_low_m_per"]["audit"]["dissip"], c1["smooth_low_m_per"]["fullscale"],
         f"J={c1['smooth_low_m_per']['audit']['metrics']['true_J']:.2f} (err {c1['smooth_low_m_per']['audit']['metrics']['rel_err_J_pct']:.2f}%)\n$\\Gamma$={c1['smooth_low_m_per']['audit']['metrics']['true_Gamma']:.1f}, $J_{{fs}}$={c1['smooth_low_m_per']['fullscale']['J_explicit']:.1f}"),
    ]

    fig = plt.figure(figsize=(15.2, 18.8), dpi=180)
    gs = GridSpec(5, 6, width_ratios=[1.0, 1.45, 1.18, 1.18, 1.18, 1.18], hspace=0.26, wspace=0.34)
    col_headers = [
        "Microstructure\n(20×60 on [0,1]×[0,3])",
        "Upper-Bend Zoom\n(10×10 Cells)",
        "Homogenized Q2-Q1\n$|\\mathbf{u}|$ & Streamlines",
        "Explicit Stokes\n$|\\mathbf{u}|_{\\mathrm{fs}}$ (Obstacles)",
        "Physical Pressure\n$p - \\bar{p}$",
        "Dissipation Density\n$\\log_{10}(j_e)$",
    ]
    for r_idx, (r_label, sp6, th, nodal, dissip, fs, subtitle) in enumerate(bp_rows):
        ax0 = fig.add_subplot(gs[r_idx, 0])
        draw_multiscale_design_on_ax(ax0, sp6, th, 20, 60, linewidth=0.18)
        draw_io_ports(ax0, FluidProblem.BENT_PIPE, 40.0, 120.0, lw=3.0)
        ax0.set_ylabel(f"{r_label}\n{subtitle}", fontsize=8.6, fontweight="bold", labelpad=8)
        if r_idx == 0:
            ax0.set_title(col_headers[0], fontsize=9.2, fontweight="bold", pad=8)

        ax1 = fig.add_subplot(gs[r_idx, 1])
        draw_zoom_inset(ax0, ax1, sp6, th, 20, 60, x_cell_range=(8, 18), y_cell_range=(45, 55), linewidth=0.55)
        if r_idx == 0:
            ax1.set_title(col_headers[1], fontsize=9.2, fontweight="bold", pad=8)
        ax1.set_xlabel(f"max|u| hom={np.max(nodal['U_mag']):.2f} / fs={fs['max_velocity']:.2f}", fontsize=7.6)

        ax2 = fig.add_subplot(gs[r_idx, 2])
        vmax_u = max(float(np.max(nodal["U_mag"])), float(fs["max_velocity"]))
        plot_velocity_streamlines(ax2, nodal, 1.0, 3.0, problem=FluidProblem.BENT_PIPE, vmax=vmax_u, stream_density=0.85)
        if r_idx == 0:
            ax2.set_title(col_headers[2], fontsize=9.2, fontweight="bold", pad=8)

        ax3 = fig.add_subplot(gs[r_idx, 3])
        plot_explicit_stokes(ax3, fs, 1.0, 3.0, problem=FluidProblem.BENT_PIPE, vmax=vmax_u, show_streamlines=False)
        if r_idx == 0:
            ax3.set_title(col_headers[3], fontsize=9.2, fontweight="bold", pad=8)
        ax3.set_xlabel(f"{fs['nx']}×{fs['ny']} Q1-Q1", fontsize=7.6)

        ax4 = fig.add_subplot(gs[r_idx, 4])
        plot_pressure_contours(ax4, nodal, 1.0, 3.0, problem=FluidProblem.BENT_PIPE)
        if r_idx == 0:
            ax4.set_title(col_headers[4], fontsize=9.2, fontweight="bold", pad=8)

        ax5 = fig.add_subplot(gs[r_idx, 5])
        plot_dissipation_map(ax5, dissip["j_density"], 1.0, 3.0, problem=FluidProblem.BENT_PIPE)
        if r_idx == 0:
            ax5.set_title(col_headers[5], fontsize=9.2, fontweight="bold", pad=8)

    fig.suptitle(
        "Case 1 (Sections 3.2 & 3.3): Bent Pipe Complete Multi-Field Physics Atlas — Geometry, Homogenized vs. Explicit Stokes, Pressure & Dissipation",
        fontsize=12.5, fontweight="bold", y=0.945,
    )
    fig.savefig(os.path.join(fig_dir, "viz02_bent_pipe_all_modes_physics.png"), bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # FIG 3: Case 1 — Bent Pipe Microstructure Spatial Diagnostics & Convergence
    # -------------------------------------------------------------------------
    print("Rendering viz03_bent_pipe_microstructure_diagnostics.png ...", flush=True)
    fig = plt.figure(figsize=(17.2, 11.8), dpi=180)
    # Use an empty spacer column (col 6) between the 6 spatial maps and the convergence curve!
    gs = GridSpec(2, 8, width_ratios=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.25, 2.05], hspace=0.28, wspace=0.38)
    diag_rows = [
        ("Sec 3.3a Vol $v_f \\leq 0.75$ (smooth_low_m)", c1["smooth_low_m_vol"], c1["smooth_m2_vol"], "vol"),
        ("Sec 3.3b Area $\\Gamma \\geq 75.69$ (smooth_low_m)", c1["smooth_low_m_per"], c1["smooth_m2_per"], "per"),
    ]
    d_headers = [
        "Solid Frac $v_s$",
        "Elem Perim $\\Gamma_e$",
        "Lobe $m_{eff}$ &\nFlow Axis $\\theta$",
        "Permeability\n$\\log_{10} C_{\\max}$",
        "Anisotropy\n$\\log_{10}(C_{\\max}/C_{\\min})$",
        "150×150 FEA\nFrob Err (%)",
        "Optimization Convergence\n(smooth_m2 vs smooth_low_m)",
    ]
    for r_i, (r_title, rec_lm, rec_m2, kind) in enumerate(diag_rows):
        g = rec_lm["audit"]["grids"]
        m = rec_lm["audit"]["metrics"]

        ax0 = fig.add_subplot(gs[r_i, 0])
        im0 = ax0.imshow(g["solid_vf"], origin="lower", extent=[0, 1, 0, 3], cmap="YlOrRd", vmin=0, vmax=0.85, aspect="equal")
        ax0.set_xticks([]); ax0.set_yticks([])
        ax0.set_ylabel(r_title, fontsize=9.0, fontweight="bold", labelpad=8)
        add_colorbar(ax0, im0, size="7%", pad=0.05)
        if r_i == 0: ax0.set_title(d_headers[0], fontweight="bold")

        ax1 = fig.add_subplot(gs[r_i, 1])
        im1 = ax1.imshow(g["elem_perim"], origin="lower", extent=[0, 1, 0, 3], cmap="viridis", aspect="equal")
        ax1.set_xticks([]); ax1.set_yticks([])
        add_colorbar(ax1, im1, size="7%", pad=0.05)
        if r_i == 0: ax1.set_title(d_headers[1], fontweight="bold")

        ax2 = fig.add_subplot(gs[r_i, 2])
        plot_lobe_orientation_map(ax2, g["m_eff"], g["principal_angle"], g["solid_vf"], 1.0, 3.0, stride=2)
        if r_i == 0: ax2.set_title(d_headers[2], fontweight="bold")

        ax3 = fig.add_subplot(gs[r_i, 3])
        im3 = ax3.imshow(np.log10(np.maximum(g["c_max"], 1e-6)), origin="lower", extent=[0, 1, 0, 3], cmap="plasma", aspect="equal")
        ax3.set_xticks([]); ax3.set_yticks([])
        add_colorbar(ax3, im3, size="7%", pad=0.05)
        if r_i == 0: ax3.set_title(d_headers[3], fontweight="bold")

        ax4 = fig.add_subplot(gs[r_i, 4])
        im4 = ax4.imshow(np.log10(np.maximum(g["aniso"], 1.0)), origin="lower", extent=[0, 1, 0, 3], cmap="magma", vmin=0, vmax=2.5, aspect="equal")
        ax4.set_xticks([]); ax4.set_yticks([])
        add_colorbar(ax4, im4, size="7%", pad=0.05)
        if r_i == 0: ax4.set_title(d_headers[4], fontweight="bold")

        ax5 = fig.add_subplot(gs[r_i, 5])
        im5 = ax5.imshow(g["err_frob"], origin="lower", extent=[0, 1, 0, 3], cmap="RdYlGn_r", vmin=0, vmax=5.0, aspect="equal")
        ax5.set_xticks([]); ax5.set_yticks([])
        add_colorbar(ax5, im5, size="7%", pad=0.05)
        ax5.set_xlabel(f"Med {m['cell_frob_med_err_pct']:.2f}%\nP90 {m['cell_frob_p90_err_pct']:.2f}%", fontsize=7.6)
        if r_i == 0: ax5.set_title(d_headers[5], fontweight="bold")

        ax6 = fig.add_subplot(gs[r_i, 7])
        h_lm = rec_lm["run"]["history"]
        h_m2 = rec_m2["run"]["history"]
        ax6.plot(h_m2["epoch"], h_m2["dissipated_power"], color="#2563eb", lw=1.8, label=f"smooth_m2 J (final {rec_m2['audit']['metrics']['true_J']:.2f})")
        ax6.plot(h_lm["epoch"], h_lm["dissipated_power"], color="#059669", lw=2.0, label=f"smooth_low_m J (final {m['true_J']:.2f})")
        ax6.set_xlabel("Epoch")
        ax6.set_ylabel("Dissipated Power $J$", color="#065f46")
        ax6.set_ylim(0, max(np.percentile(h_lm["dissipated_power"], 98), np.percentile(h_m2["dissipated_power"], 98)) * 1.18)
        ax6.grid(True, alpha=0.3)
        ax6_r = ax6.twinx()
        if kind == "vol":
            ax6_r.plot(h_lm["epoch"], h_lm["fluid_vol_frac"], "--", color="#dc2626", lw=1.3, alpha=0.85, label="smooth_low_m $v_f$")
            ax6_r.axhline(0.75, color="#dc2626", ls=":", lw=1.0)
            ax6_r.set_ylabel("Fluid Vol Frac $v_f$", color="#dc2626")
            ax6_r.set_ylim(0.4, 1.02)
        else:
            ax6_r.plot(h_lm["epoch"], h_lm["contact_area"], "--", color="#dc2626", lw=1.3, alpha=0.85, label="smooth_low_m $\\Gamma$")
            ax6_r.axhline(75.69, color="#dc2626", ls=":", lw=1.0)
            ax6_r.set_ylabel("Contact Area $\\Gamma$", color="#dc2626")
        lines1, labs1 = ax6.get_legend_handles_labels()
        lines2, labs2 = ax6_r.get_legend_handles_labels()
        ax6.legend(lines1 + lines2, labs1 + labs2, loc="upper right", fontsize=7.5, framealpha=0.92)
        if r_i == 0: ax6.set_title(d_headers[6], fontweight="bold")

    fig.suptitle("Case 1 (Bent Pipe 20×60): Spatial Microstructure Properties, Exact 150×150 FEA Error Heatmaps & Convergence", fontsize=12.5, fontweight="bold", y=0.955)
    fig.savefig(os.path.join(fig_dir, "viz03_bent_pipe_microstructure_diagnostics.png"), bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # FIG 4: Case 2 — Diffuser Sec 3.4 Evolution & Complete 7-Point Pareto Gallery
    # -------------------------------------------------------------------------
    print("Rendering viz04_diffuser_evolution_and_full_pareto.png ...", flush=True)
    c2 = cache["case2"]
    targets = [50.0, 55.0, 60.0, 65.0, 70.0, 75.0, 80.0]
    fig = plt.figure(figsize=(17.6, 13.4), dpi=180)
    # Use dedicated outer GridSpec rows so top charts have generous wspace while 7-col galleries stay tight!
    outer = GridSpec(4, 1, height_ratios=[1.20, 1.00, 0.96, 0.96], hspace=0.42)

    # Row 0: 3 charts with wide wspace=0.42 (zero twinx/ylabel collisions!)
    gs_r0 = outer[0].subgridspec(1, 3, width_ratios=[1.35, 1.0, 1.0], wspace=0.42)
    ax_conv = fig.add_subplot(gs_r0[0, 0])
    he = c2["evo60_low_m"]["history"]
    ax_conv.plot(he["epoch"], he["dissipated_power"], color="#059669", lw=2.1, label="Dissipated Power $J$")
    ax_conv.set_xlabel("Optimization Epoch")
    ax_conv.set_ylabel("Dissipated Power $J$", color="#059669")
    ax_conv.grid(True, alpha=0.3)
    ax_conv_r = ax_conv.twinx()
    ax_conv_r.plot(he["epoch"], he["contact_area"], "--", color="#dc2626", lw=1.8, label=r"Contact Area $\Gamma$")
    ax_conv_r.axhline(60.0, color="#dc2626", ls=":", lw=1.1, label=r"Target $\Gamma_{\min}=60$")
    ax_conv_r.set_ylabel(r"Contact Area $\Gamma$", color="#dc2626")
    for ep_m in [0, 20, 100, 260]:
        ax_conv.axvline(ep_m, color="#64748b", ls=":", lw=0.9, alpha=0.7)
    l1, lb1 = ax_conv.get_legend_handles_labels()
    l2, lb2 = ax_conv_r.get_legend_handles_labels()
    ax_conv.legend(l1 + l2, lb1 + lb2, loc="center right", fontsize=7.8, framealpha=0.92)
    ax_conv.set_title("(a) Sec 3.4 Diffuser Convergence Trajectory ($\\Gamma_{\\min}=60$, smooth_low_m)", fontsize=9.6, fontweight="bold")

    ax_par = fig.add_subplot(gs_r0[0, 1])
    p_lm = summary["case2_diffuser"]["pareto_low_m"]
    p_m2 = summary["case2_diffuser"]["pareto_m2"]
    ax_par.plot([50, 60, 70, 80], [22.13, 25.5, 32.5, 39.0], "k--o", lw=1.6, ms=5.5, label="Paper Fig. 14 (2D VAE)")
    ax_par.plot([p["achieved"] for p in p_m2], [p["J"] for p in p_m2], "s-", color="#2563eb", lw=2.0, ms=5.5, label="v2-AL smooth_m2")
    ax_par.plot([p["achieved"] for p in p_lm], [p["J"] for p in p_lm], "^-", color="#059669", lw=2.2, ms=6.5, label="v2-AL smooth_low_m")
    ax_par.set_xlabel(r"Achieved Contact Area $\Gamma$")
    ax_par.set_ylabel(r"Dissipated Power $J$")
    ax_par.set_title("(b) Sec 3.5a Pareto Front", fontsize=9.6, fontweight="bold")
    ax_par.legend(fontsize=7.6, loc="upper left", framealpha=0.92)
    ax_par.grid(True, alpha=0.35)

    ax_lb = fig.add_subplot(gs_r0[0, 2])
    s2, s4, s6 = [], [], []
    for t in targets:
        me = (2 * np.round(c2["pareto_low_m"][t]["final"]["shape_params_6"][:, 2])).astype(int)
        s2.append(100.0 * np.mean(me == 2))
        s4.append(100.0 * np.mean(me == 4))
        s6.append(100.0 * np.mean(me == 6))
    tx = np.arange(len(targets))
    ax_lb.bar(tx, s2, color="#3b82f6", label="$m_{eff}=2$")
    ax_lb.bar(tx, s4, bottom=s2, color="#10b981", label="$m_{eff}=4$")
    ax_lb.bar(tx, s6, bottom=np.array(s2) + np.array(s4), color="#f59e0b", label="$m_{eff}=6$")
    ax_lb.set_xticks(tx); ax_lb.set_xticklabels([f"{int(t)}" for t in targets], fontsize=8)
    ax_lb.set_xlabel(r"Target $\Gamma_{\min}$")
    ax_lb.set_ylabel("Cell Share (%)")
    ax_lb.set_ylim(0, 118)
    ax_lb.set_title("(c) Lobe Adaptation (smooth_low_m)", fontsize=9.6, fontweight="bold")
    ax_lb.legend(ncol=3, loc="upper center", fontsize=7.5, framealpha=0.92)
    ax_lb.grid(axis="y", alpha=0.3)

    # Row 1: 4 Evolution snapshots + spacer + Fluid porosity chart
    gs_r1 = outer[1].subgridspec(1, 6, width_ratios=[1.0, 1.0, 1.0, 1.0, 0.30, 2.7], wspace=0.22)
    for i_ep, ep_k in enumerate([0, 20, 100, 260]):
        ax_s = fig.add_subplot(gs_r1[0, i_ep])
        snap = c2["evo60_low_m"]["snapshots"][ep_k]
        draw_multiscale_design_on_ax(ax_s, snap["shape_params_6"], snap["theta"], 15, 15, linewidth=0.22)
        draw_io_ports(ax_s, FluidProblem.DIFFUSER, 30.0, 30.0, lw=2.6)
        ax_s.set_title(f"Epoch {ep_k}\nJ={snap['dissipated_power']:.2f}, $\\Gamma$={snap['contact_area']:.1f}", fontsize=8.3, fontweight="bold")

    ax_vf = fig.add_subplot(gs_r1[0, 5])
    ax_vf.plot(targets, [p["fluid_vf"] for p in p_m2], "s-", color="#2563eb", lw=2.0, label="smooth_m2 Fluid $v_f$")
    ax_vf.plot(targets, [p["fluid_vf"] for p in p_lm], "^-", color="#059669", lw=2.2, label="smooth_low_m Fluid $v_f$")
    ax_vf2 = ax_vf.twinx()
    ax_vf2.plot(targets, [p["achieved"] for p in p_m2], "s--", color="#60a5fa", lw=1.4, label="smooth_m2 Achieved $\\Gamma$")
    ax_vf2.plot(targets, [p["achieved"] for p in p_lm], "^--", color="#34d399", lw=1.4, label="smooth_low_m Achieved $\\Gamma$")
    ax_vf2.plot(targets, targets, "k:", lw=1.0, label="Target $\\Gamma$")
    ax_vf.set_xlabel(r"Target Contact Area $\Gamma_{\min}$")
    ax_vf.set_ylabel("Fluid Volume Fraction $v_f$", color="#1e3a8a")
    ax_vf2.set_ylabel(r"Achieved $\Gamma$", color="#065f46")
    ax_vf.set_ylim(0.58, 1.00)
    ax_vf.set_title("(d) Fluid Porosity & Target Feasibility Across $\\Gamma=50..80$", fontsize=9.3, fontweight="bold")
    l1, lb1 = ax_vf.get_legend_handles_labels()
    l2, lb2 = ax_vf2.get_legend_handles_labels()
    ax_vf.legend(l1 + l2, lb1 + lb2, loc="lower left", ncol=2, fontsize=7.2, framealpha=0.92)
    ax_vf.grid(True, alpha=0.3)

    # Row 2 & Row 3: ALL 7 smooth_low_m & smooth_m2 Diffuser Designs
    gs_r2 = outer[2].subgridspec(1, 7, wspace=0.18)
    for col, tgt in enumerate(targets):
        ax = fig.add_subplot(gs_r2[0, col])
        fin = c2["pareto_low_m"][tgt]["final"]
        draw_multiscale_design_on_ax(ax, fin["shape_params_6"], fin["theta"], 15, 15, linewidth=0.20)
        draw_io_ports(ax, FluidProblem.DIFFUSER, 30.0, 30.0, lw=2.2)
        ax.set_title(f"smooth_low_m $\\Gamma^*$={int(tgt)}\nJ={fin['dissipated_power']:.2f}, $\\Gamma$={fin['contact_area']:.1f}", fontsize=8.0, fontweight="bold")

    gs_r3 = outer[3].subgridspec(1, 7, wspace=0.18)
    for col, tgt in enumerate(targets):
        ax = fig.add_subplot(gs_r3[0, col])
        fin = c2["pareto_m2"][tgt]["final"]
        draw_multiscale_design_on_ax(ax, fin["shape_params_6"], fin["theta"], 15, 15, linewidth=0.20)
        draw_io_ports(ax, FluidProblem.DIFFUSER, 30.0, 30.0, lw=2.2)
        ax.set_title(f"smooth_m2 $\\Gamma^*$={int(tgt)}\nJ={fin['dissipated_power']:.2f}, $\\Gamma$={fin['contact_area']:.1f}", fontsize=8.0)

    fig.suptitle("Case 2 (Sections 3.4 & 3.5a): Diffuser Optimization Evolution & Complete 7-Point Pareto Gallery (smooth_low_m vs smooth_m2)", fontsize=13, fontweight="bold", y=0.955)
    fig.savefig(os.path.join(fig_dir, "viz04_diffuser_evolution_and_full_pareto.png"), bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # FIG 5: Case 2 — Diffuser Multi-Field Physics & 300x300 Explicit Stokes (Gamma=50, 60, 70, 80)
    # -------------------------------------------------------------------------
    print("Rendering viz05_diffuser_multifield_and_explicit_stokes.png ...", flush=True)
    df_tgts = [50.0, 60.0, 70.0, 80.0]
    fig = plt.figure(figsize=(18.0, 13.8), dpi=180)
    # Add explicit spacer column (col 4) before Midline Velocity Profile so Col 3 colorbar never touches Col 5 y-axis!
    gs = GridSpec(4, 6, width_ratios=[1.05, 1.15, 1.15, 1.15, 0.22, 1.38], hspace=0.30, wspace=0.32)
    cols5 = [
        "Homogenized Q2-Q1\n$|\\mathbf{u}|$ & Streamlines",
        "Explicit 300×300 Stokes\n$|\\mathbf{u}|_{\\mathrm{fs}}$ & Obstacles",
        "Physical Pressure\n$p - \\bar{p}$ (Q2-Q1)",
        "Dissipation Density\n$\\log_{10}(j_e)$",
        "Midline Velocity Profile\n$u_x(x=1.0, y)$: Homog vs Explicit",
    ]
    for r_i, tgt in enumerate(df_tgts):
        aud = c2["audits_low_m"][tgt]
        fs = c2["fullscale_low_m"][tgt]
        m = aud["metrics"]
        vmax_u = max(float(np.max(aud["nodal"]["U_mag"])), float(fs["max_velocity"]))

        ax0 = fig.add_subplot(gs[r_i, 0])
        plot_velocity_streamlines(ax0, aud["nodal"], 2.0, 2.0, problem=FluidProblem.DIFFUSER, vmax=vmax_u, stream_density=1.1)
        ax0.set_ylabel(f"$\\Gamma^*={int(tgt)}$ (True {m['true_Gamma']:.1f})\nJ={m['true_J']:.2f}, $J_{{fs}}$={fs['J_explicit']:.1f}", fontsize=8.8, fontweight="bold", labelpad=8)
        if r_i == 0: ax0.set_title(cols5[0], fontweight="bold")

        ax1 = fig.add_subplot(gs[r_i, 1])
        plot_explicit_stokes(ax1, fs, 2.0, 2.0, problem=FluidProblem.DIFFUSER, vmax=vmax_u, show_streamlines=True, stream_density=0.95)
        if r_i == 0: ax1.set_title(cols5[1], fontweight="bold")
        ax1.set_xlabel(f"max|u|={fs['max_velocity']:.2f} (int {fs['interior_max_velocity']:.2f})", fontsize=7.6)

        ax2 = fig.add_subplot(gs[r_i, 2])
        plot_pressure_contours(ax2, aud["nodal"], 2.0, 2.0, problem=FluidProblem.DIFFUSER)
        if r_i == 0: ax2.set_title(cols5[2], fontweight="bold")

        ax3 = fig.add_subplot(gs[r_i, 3])
        plot_dissipation_map(ax3, aud["dissip"]["j_density"], 2.0, 2.0, problem=FluidProblem.DIFFUSER)
        if r_i == 0: ax3.set_title(cols5[3], fontweight="bold")

        ax4 = fig.add_subplot(gs[r_i, 5])
        y_hom = aud["nodal"]["Y_v"][:, 0]
        ix_hom = aud["nodal"]["u"].shape[1] // 2
        u_hom_mid = aud["nodal"]["u"][:, ix_hom]

        y_fs = fs["Y"][:, 0]
        ix_fs = fs["u"].shape[1] // 2
        half_c = 10
        u_fs_cellavg = np.mean(fs["u"][:, ix_fs - half_c : ix_fs + half_c + 1], axis=1)
        u_fs_line = fs["u"][:, ix_fs]

        ax4.plot(u_fs_line, y_fs, color="#94a3b8", lw=0.9, alpha=0.85, label="300×300 slice $x=1$")
        ax4.plot(u_fs_cellavg, y_fs, color="#dc2626", lw=1.7, label="300×300 cell-band avg")
        ax4.plot(u_hom_mid, y_hom, color="#059669", lw=2.2, ls="--", label="Homogenized Q2-Q1")
        ax4.set_xlabel(r"$u_x(x=1.0, y)$")
        ax4.set_ylabel(r"$y$")
        ax4.set_ylim(0, 2.0)
        ax4.grid(True, alpha=0.3)
        if r_i == 0:
            ax4.set_title(cols5[4], fontweight="bold")
            ax4.legend(fontsize=7.3, loc="upper right", framealpha=0.92)

    fig.suptitle("Case 2 (Section 3.5): Diffuser Multi-Field Physics & 300×300 Explicit Stokes Verification Across $\\Gamma = 50, 60, 70, 80$", fontsize=13, fontweight="bold", y=0.955)
    fig.savefig(os.path.join(fig_dir, "viz05_diffuser_multifield_and_explicit_stokes.png"), bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # FIG 6: Case 2 — Diffuser Spatial Microstructure Diagnostics (Gamma=60 & 80)
    # -------------------------------------------------------------------------
    print("Rendering viz06_diffuser_microstructure_diagnostics.png ...", flush=True)
    fig = plt.figure(figsize=(16.5, 7.6), dpi=180)
    gs = GridSpec(2, 6, hspace=0.30, wspace=0.32)
    df_d_headers = [
        "Microstructure\n(15×15 Cells)",
        "Solid Frac $v_s$",
        "Lobe $m_{eff}$ &\nFlow Axis $\\theta$",
        "Permeability\n$\\log_{10} C_{\\max}$",
        "Anisotropy\n$\\log_{10}(C_{\\max}/C_{\\min})$",
        "150×150 FEA\nFrob Err (%)",
    ]
    for r_i, tgt in enumerate([60.0, 80.0]):
        fin = c2["pareto_low_m"][tgt]["final"]
        aud = c2["audits_low_m"][tgt]
        g = aud["grids"]
        m = aud["metrics"]

        ax0 = fig.add_subplot(gs[r_i, 0])
        draw_multiscale_design_on_ax(ax0, fin["shape_params_6"], fin["theta"], 15, 15, linewidth=0.24)
        draw_io_ports(ax0, FluidProblem.DIFFUSER, 30.0, 30.0, lw=2.5)
        ax0.set_ylabel(f"smooth_low_m $\\Gamma^*={int(tgt)}$\nJ={m['true_J']:.2f} (err {m['rel_err_J_pct']:.2f}%)", fontsize=8.8, fontweight="bold", labelpad=8)
        if r_i == 0: ax0.set_title(df_d_headers[0], fontweight="bold")

        ax1 = fig.add_subplot(gs[r_i, 1])
        im1 = ax1.imshow(g["solid_vf"], origin="lower", extent=[0, 2, 0, 2], cmap="YlOrRd", vmin=0, vmax=0.5, aspect="equal")
        ax1.set_xticks([]); ax1.set_yticks([])
        add_colorbar(ax1, im1, size="6%", pad=0.05)
        if r_i == 0: ax1.set_title(df_d_headers[1], fontweight="bold")

        ax2 = fig.add_subplot(gs[r_i, 2])
        plot_lobe_orientation_map(ax2, g["m_eff"], g["principal_angle"], g["solid_vf"], 2.0, 2.0, stride=1)
        if r_i == 0: ax2.set_title(df_d_headers[2], fontweight="bold")

        ax3 = fig.add_subplot(gs[r_i, 3])
        im3 = ax3.imshow(np.log10(np.maximum(g["c_max"], 1e-6)), origin="lower", extent=[0, 2, 0, 2], cmap="plasma", aspect="equal")
        ax3.set_xticks([]); ax3.set_yticks([])
        add_colorbar(ax3, im3, size="6%", pad=0.05)
        if r_i == 0: ax3.set_title(df_d_headers[3], fontweight="bold")

        ax4 = fig.add_subplot(gs[r_i, 4])
        im4 = ax4.imshow(np.log10(np.maximum(g["aniso"], 1.0)), origin="lower", extent=[0, 2, 0, 2], cmap="magma", vmin=0, vmax=2.5, aspect="equal")
        ax4.set_xticks([]); ax4.set_yticks([])
        add_colorbar(ax4, im4, size="6%", pad=0.05)
        if r_i == 0: ax4.set_title(df_d_headers[4], fontweight="bold")

        ax5 = fig.add_subplot(gs[r_i, 5])
        im5 = ax5.imshow(g["err_frob"], origin="lower", extent=[0, 2, 0, 2], cmap="RdYlGn_r", vmin=0, vmax=5.0, aspect="equal")
        ax5.set_xticks([]); ax5.set_yticks([])
        add_colorbar(ax5, im5, size="6%", pad=0.05)
        ax5.set_xlabel(f"Med {m['cell_frob_med_err_pct']:.2f}% | P90 {m['cell_frob_p90_err_pct']:.2f}%", fontsize=7.8)
        if r_i == 0: ax5.set_title(df_d_headers[5], fontweight="bold")

    fig.suptitle("Case 2 (Diffuser 15×15): Spatial Microstructure Diagnostics, Flow Alignment & 150×150 FEA Error Maps", fontsize=12.5, fontweight="bold", y=0.96)
    fig.savefig(os.path.join(fig_dir, "viz06_diffuser_microstructure_diagnostics.png"), bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # FIG 7: Case 3 — Asymmetric Bifurcated Pipe (16x16, 1:3 Split, Gamma>=70)
    # -------------------------------------------------------------------------
    print("Rendering viz07_bifurcated_pipe_comprehensive.png ...", flush=True)
    c3 = cache["case3"]
    fig = plt.figure(figsize=(17.8, 12.8), dpi=180)
    outer7 = GridSpec(3, 1, height_ratios=[1.0, 1.0, 0.96], hspace=0.36)
    bf_headers = [
        "Raw Optimized Design\n(16×16, 1:1 bot / 3:1 top)",
        "Manufacturable ($v_s \\geq 0.03$)\nPost-Processed Design",
        "Homogenized Q2-Q1\n$|\\mathbf{u}|$ & Streamlines",
        "Explicit 256×256 Stokes\n$|\\mathbf{u}|_{\\mathrm{fs}}$ & Obstacles",
        "Physical Pressure $p - \\bar{p}$\n(High Inlet → Split Outlets)",
    ]
    for r_i, (mode, mlabel) in enumerate([("smooth_m2", "smooth_m2 ($m_{eff}=2$)"), ("smooth_low_m", "smooth_low_m ($m_{eff}\\in\\{2,4,6\\}$)") ]):
        gs_row = outer7[r_i].subgridspec(1, 5, wspace=0.30)
        fin = c3[mode]["run"]["final"]
        aud = c3[mode]["audit"]
        m = aud["metrics"]
        fs_r = c3[mode]["fullscale_raw"]
        fs_p = c3[mode]["fullscale_post"]
        vmax_u = max(float(np.max(aud["nodal"]["U_mag"])), float(fs_r["max_velocity"]))

        ax0 = fig.add_subplot(gs_row[0, 0])
        draw_multiscale_design_on_ax(ax0, fin["shape_params_6"], fin["theta"], 16, 16, linewidth=0.24)
        draw_io_ports(ax0, FluidProblem.BIFFURCATED_PIPE, 32.0, 32.0, lw=2.8)
        ax0.set_ylabel(f"{mlabel}\nJ={m['true_J']:.2f} (err {m['rel_err_J_pct']:.2f}%)\n$\\Gamma$={m['true_Gamma']:.1f}", fontsize=8.6, fontweight="bold", labelpad=8)
        if r_i == 0: ax0.set_title(bf_headers[0], fontweight="bold")

        ax1 = fig.add_subplot(gs_row[0, 1])
        draw_multiscale_design_on_ax(
            ax1, fin["shape_params_6"], fin["theta"], 16, 16,
            solid_vf_per_elem=aud["true_areas"], min_vf_threshold=0.03, linewidth=0.26,
        )
        draw_io_ports(ax1, FluidProblem.BIFFURCATED_PIPE, 32.0, 32.0, lw=2.8)
        ax1.set_xlabel(f"Kept {m['printable_cells_ge_0p03']}/256 ({m['printable_pct']:.1f}%)\nPost J={m['post_J']:.2f}, $\\Gamma$={m['post_Gamma']:.1f}", fontsize=7.6)
        if r_i == 0: ax1.set_title(bf_headers[1], fontweight="bold")

        ax2 = fig.add_subplot(gs_row[0, 2])
        plot_velocity_streamlines(ax2, aud["nodal"], 2.0, 2.0, problem=FluidProblem.BIFFURCATED_PIPE, vmax=vmax_u, stream_density=1.15)
        if r_i == 0: ax2.set_title(bf_headers[2], fontweight="bold")

        ax3 = fig.add_subplot(gs_row[0, 3])
        plot_explicit_stokes(ax3, fs_r, 2.0, 2.0, problem=FluidProblem.BIFFURCATED_PIPE, vmax=vmax_u, show_streamlines=True, stream_density=0.95)
        ax3.set_xlabel(f"$J_{{fs}}$ raw={fs_r['J_explicit']:.1f} / post={fs_p['J_explicit']:.1f}", fontsize=7.6)
        if r_i == 0: ax3.set_title(bf_headers[3], fontweight="bold")

        ax4 = fig.add_subplot(gs_row[0, 4])
        plot_pressure_contours(ax4, aud["nodal"], 2.0, 2.0, problem=FluidProblem.BIFFURCATED_PIPE)
        if r_i == 0: ax4.set_title(bf_headers[4], fontweight="bold")

    # Row 2 with explicit spacer before Convergence History so Col 3 colorbar never overlaps Col 5 y-axis!
    gs_r2_7 = outer7[2].subgridspec(1, 6, width_ratios=[1.0, 1.0, 1.0, 1.0, 0.24, 1.25], wspace=0.30)
    aud_lm = c3["smooth_low_m"]["audit"]
    g_lm = aud_lm["grids"]
    ax_d0 = fig.add_subplot(gs_r2_7[0, 0])
    plot_dissipation_map(ax_d0, aud_lm["dissip"]["j_density"], 2.0, 2.0, problem=FluidProblem.BIFFURCATED_PIPE)
    ax_d0.set_title("Dissipation $\\log_{10}(j_e)$\n(smooth_low_m)", fontweight="bold")

    ax_d1 = fig.add_subplot(gs_r2_7[0, 1])
    im_vs = ax_d1.imshow(g_lm["solid_vf"], origin="lower", extent=[0, 2, 0, 2], cmap="YlOrRd", vmin=0, vmax=0.45, aspect="equal")
    ax_d1.set_xticks([]); ax_d1.set_yticks([])
    add_colorbar(ax_d1, im_vs, label="$v_s$", size="6%", pad=0.05)
    ax_d1.set_title("Solid Fraction $v_s$\n(smooth_low_m)", fontweight="bold")

    ax_d2 = fig.add_subplot(gs_r2_7[0, 2])
    plot_lobe_orientation_map(ax_d2, g_lm["m_eff"], g_lm["principal_angle"], g_lm["solid_vf"], 2.0, 2.0, stride=1)
    ax_d2.set_title("Lobe $m_{eff}$ & Flow Axis $\\theta$\n(smooth_low_m)", fontweight="bold")

    ax_d3 = fig.add_subplot(gs_r2_7[0, 3])
    im_er = ax_d3.imshow(g_lm["err_frob"], origin="lower", extent=[0, 2, 0, 2], cmap="RdYlGn_r", vmin=0, vmax=5.0, aspect="equal")
    ax_d3.set_xticks([]); ax_d3.set_yticks([])
    add_colorbar(ax_d3, im_er, label="%", size="6%", pad=0.05)
    ax_d3.set_title(f"150×150 Frob Err (%)\nMed {aud_lm['metrics']['cell_frob_med_err_pct']:.2f}%, P90 {aud_lm['metrics']['cell_frob_p90_err_pct']:.2f}%", fontweight="bold")

    ax_d4 = fig.add_subplot(gs_r2_7[0, 5])
    h_m2 = c3["smooth_m2"]["run"]["history"]
    h_lm = c3["smooth_low_m"]["run"]["history"]
    ax_d4.plot(h_m2["epoch"], h_m2["dissipated_power"], color="#2563eb", lw=1.8, label="smooth_m2 $J$")
    ax_d4.plot(h_lm["epoch"], h_lm["dissipated_power"], color="#059669", lw=2.0, label="smooth_low_m $J$")
    ax_d4.set_xlabel("Epoch"); ax_d4.set_ylabel("Dissipated Power $J$")
    ax_d4.set_ylim(0, max(np.percentile(h_m2["dissipated_power"], 96), np.percentile(h_lm["dissipated_power"], 96)) * 1.15)
    ax_d4.grid(True, alpha=0.3)
    ax_d4r = ax_d4.twinx()
    ax_d4r.plot(h_lm["epoch"], h_lm["contact_area"], "--", color="#dc2626", lw=1.4, label="smooth_low_m $\\Gamma$")
    ax_d4r.axhline(70.0, color="#dc2626", ls=":", lw=1.0)
    ax_d4r.set_ylabel(r"Contact Area $\Gamma$", color="#dc2626")
    l1, lb1 = ax_d4.get_legend_handles_labels()
    l2, lb2 = ax_d4r.get_legend_handles_labels()
    ax_d4.legend(l1 + l2, lb1 + lb2, loc="lower right", fontsize=7.5, framealpha=0.92)
    ax_d4.set_title("Convergence History", fontweight="bold")

    fig.suptitle("Case 3 (Section 3.7): Asymmetric Bifurcated Pipe (16×16, 1:1 Bottom & 3:1 Top Split, $\\Gamma \\geq 70$) — Complete Physics & Fabrication Suite", fontsize=12.6, fontweight="bold", y=0.955)
    fig.savefig(os.path.join(fig_dir, "viz07_bifurcated_pipe_comprehensive.png"), bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # FIG 8: Case 4 — Double Pipe (27x18 on [0,3]x[0,2], Vol<=0.50 & Area>=80.0)
    # -------------------------------------------------------------------------
    print("Rendering viz08_double_pipe_comprehensive.png ...", flush=True)
    c4 = cache["case4"]
    fig = plt.figure(figsize=(17.8, 13.4), dpi=180)
    gs = GridSpec(4, 5, height_ratios=[1.0, 1.0, 1.0, 1.0], hspace=0.34, wspace=0.32)
    dp_rows = [
        ("Vol $v_f \\leq 0.50$\n(smooth_m2)", c4["smooth_m2_vol"]),
        ("Vol $v_f \\leq 0.50$\n(smooth_low_m)", c4["smooth_low_m_vol"]),
        ("Area $\\Gamma \\geq 80.0$\n(smooth_m2)", c4["smooth_m2_per"]),
        ("Area $\\Gamma \\geq 80.0$\n(smooth_low_m)", c4["smooth_low_m_per"]),
    ]
    dp_headers = [
        "Microstructure Design\n(27×18 on [0,3]×[0,2])",
        "Homogenized Q2-Q1\n$|\\mathbf{u}|$ & Streamlines",
        "Explicit 324×216 Stokes\n$|\\mathbf{u}|_{\\mathrm{fs}}$ & Obstacles",
        "Physical Pressure\n$p - \\bar{p}$ (Q2-Q1)",
        "150×150 Frob Error (m2) /\nLobe & Axis (low_m)",
    ]
    for r_i, (r_label, rec) in enumerate(dp_rows):
        fin = rec["run"]["final"]
        aud = rec["audit"]
        m = aud["metrics"]
        fs = rec["fullscale"]
        g = aud["grids"]
        vmax_u = max(float(np.max(aud["nodal"]["U_mag"])), float(fs["max_velocity"]))

        ax0 = fig.add_subplot(gs[r_i, 0])
        draw_multiscale_design_on_ax(ax0, fin["shape_params_6"], fin["theta"], 27, 18, linewidth=0.20)
        draw_io_ports(ax0, FluidProblem.DOUBLE_PIPE, 54.0, 36.0, lw=2.8)
        ax0.set_ylabel(
            f"{r_label}\nJ={m['true_J']:.2f} (err {m['rel_err_J_pct']:.2f}%)\n$v_f$={m['true_fluid_vf']:.3f}, $\\Gamma$={m['true_Gamma']:.1f}",
            fontsize=8.4, fontweight="bold", labelpad=8,
        )
        if r_i == 0: ax0.set_title(dp_headers[0], fontweight="bold")

        ax1 = fig.add_subplot(gs[r_i, 1])
        plot_velocity_streamlines(ax1, aud["nodal"], 3.0, 2.0, problem=FluidProblem.DOUBLE_PIPE, vmax=vmax_u, stream_density=1.1)
        if r_i == 0: ax1.set_title(dp_headers[1], fontweight="bold")

        ax2 = fig.add_subplot(gs[r_i, 2])
        plot_explicit_stokes(ax2, fs, 3.0, 2.0, problem=FluidProblem.DOUBLE_PIPE, vmax=vmax_u, show_streamlines=True, stream_density=0.95)
        ax2.set_xlabel(f"max|u|={fs['max_velocity']:.2f}, $J_{{fs}}$={fs['J_explicit']:.1f}", fontsize=7.6)
        if r_i == 0: ax2.set_title(dp_headers[2], fontweight="bold")

        ax3 = fig.add_subplot(gs[r_i, 3])
        plot_pressure_contours(ax3, aud["nodal"], 3.0, 2.0, problem=FluidProblem.DOUBLE_PIPE)
        if r_i == 0: ax3.set_title(dp_headers[3], fontweight="bold")

        ax4 = fig.add_subplot(gs[r_i, 4])
        if r_i in (1, 3):
            plot_lobe_orientation_map(ax4, g["m_eff"], g["principal_angle"], g["solid_vf"], 3.0, 2.0, stride=1)
            ax4.set_xlabel(f"150×150 Frob Med {m['cell_frob_med_err_pct']:.2f}% (P90 {m['cell_frob_p90_err_pct']:.2f}%)", fontsize=7.5)
        else:
            im_er = ax4.imshow(g["err_frob"], origin="lower", extent=[0, 3, 0, 2], cmap="RdYlGn_r", vmin=0, vmax=5.0, aspect="equal")
            ax4.set_xticks([]); ax4.set_yticks([])
            add_colorbar(ax4, im_er, label="Err %", size="5%", pad=0.05)
            ax4.set_xlabel(f"150×150 Frob Med {m['cell_frob_med_err_pct']:.2f}% (P90 {m['cell_frob_p90_err_pct']:.2f}%)", fontsize=7.5)
        if r_i == 0: ax4.set_title(dp_headers[4], fontweight="bold")

    fig.suptitle("Case 4 (Double Pipe 27×18 on [0,3]×[0,2]): Symmetric Twin-Inlet/Twin-Outlet Multiscale Optimization & Explicit 324×216 Stokes Verification", fontsize=12.6, fontweight="bold", y=0.955)
    fig.savefig(os.path.join(fig_dir, "viz08_double_pipe_comprehensive.png"), bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # FIG 9: Master All-Cases Visual & Quantitative Executive Atlas
    # -------------------------------------------------------------------------
    print("Rendering viz09_master_all_cases_atlas.png ...", flush=True)
    fig = plt.figure(figsize=(17.6, 11.6), dpi=200)
    gs = GridSpec(3, 5, height_ratios=[1.08, 1.08, 0.98], hspace=0.38, wspace=0.28)

    d_uc = c0["v2al_m4"]
    ax_m0 = fig.add_subplot(gs[0, 0])
    mstr = ss.SuperShapes.from_6params(d_uc["shape_params_6"][None, :])
    xp, yp = ss.get_euclidean_coords_of_points_on_surf_super_shape(mstr, num_div=300)
    ax_m0.set_facecolor("#DAE8FC")
    ax_m0.fill(np.clip(xp[0], -1, 1), np.clip(yp[0], -1, 1), facecolor="#F8CECC", edgecolor="black", lw=1.5)
    ax_m0.set_xlim(-1, 1); ax_m0.set_ylim(-1, 1); ax_m0.set_aspect("equal")
    ax_m0.set_xticks([]); ax_m0.set_yticks([])
    ax_m0.set_title(f"Case 0: Ideal Unit Cell (Sec 3.1)\n$m_{{eff}}=4$, $v_s={d_uc['true_vf']:.3f}$, tr(C)={d_uc['CH'][0,0]+d_uc['CH'][1,1]:.4f}", fontsize=8.8, fontweight="bold")

    ax_f0 = fig.add_subplot(gs[1, 0])
    f_uc = d_uc["fields"]
    u2_uc, v2_uc = _mask_solid_velocity(f_uc["u2"], f_uc["v2"], f_uc["fluid_mask"])
    im_u0 = ax_f0.imshow(f_uc["umag2"], origin="lower", extent=[-1, 1, -1, 1], cmap="turbo", interpolation="bilinear")
    ax_f0.contour(xc_u, xc_u, f_uc["fluid_mask"], levels=[0.5], colors="white", linewidths=1.0)
    ax_f0.streamplot(xs_u[::3], ys_u[::3], u2_uc[::3, ::3], v2_uc[::3, ::3],
                     color=(1, 1, 1, 0.80), density=0.95, linewidth=0.68, arrowsize=0.65)
    ax_f0.set_xlim(-1, 1); ax_f0.set_ylim(-1, 1); ax_f0.set_aspect("equal")
    ax_f0.set_xticks([]); ax_f0.set_yticks([])
    add_colorbar(ax_f0, im_u0, label=r"$|\mathbf{u}^{(2)}|$", size="6%", pad=0.04)
    ax_f0.set_title(f"150×150 Periodic Micro-Flow\n$C_{{11}}={d_uc['CH'][1,1]:.4f}$ ({d_uc['aniso']:.1f}× aniso)", fontsize=8.5)

    macro_cards = [
        (1, "Case 1: Bent Pipe (Sec 3.3b)\n20×60, $\\Gamma\\geq 75.69$", FluidProblem.BENT_PIPE, 20, 60, 1.0, 3.0,
         c1["smooth_low_m_per"]["run"]["final"], c1["smooth_low_m_per"]["audit"], c1["smooth_low_m_per"]["fullscale"]),
        (2, "Case 2: Diffuser (Sec 3.5)\n15×15, $\\Gamma\\geq 80.0$", FluidProblem.DIFFUSER, 15, 15, 2.0, 2.0,
         c2["pareto_low_m"][80.0]["final"], c2["audits_low_m"][80.0], c2["fullscale_low_m"][80.0]),
        (3, "Case 3: Bifurcated (Sec 3.7)\n16×16, 1:3 Split, $\\Gamma\\geq 70$", FluidProblem.BIFFURCATED_PIPE, 16, 16, 2.0, 2.0,
         c3["smooth_low_m"]["run"]["final"], c3["smooth_low_m"]["audit"], c3["smooth_low_m"]["fullscale_raw"]),
        (4, "Case 4: Double Pipe (Bonus)\n27×18, $v_f\\leq 0.50$", FluidProblem.DOUBLE_PIPE, 27, 18, 3.0, 2.0,
         c4["smooth_low_m_vol"]["run"]["final"], c4["smooth_low_m_vol"]["audit"], c4["smooth_low_m_vol"]["fullscale"]),
    ]
    for col_i, c_title, prob, nx_m, ny_m, lx, ly, fin, aud, fs in macro_cards:
        m = aud["metrics"]
        ax_g = fig.add_subplot(gs[0, col_i])
        draw_multiscale_design_on_ax(ax_g, fin["shape_params_6"], fin["theta"], nx_m, ny_m, linewidth=0.20)
        draw_io_ports(ax_g, prob, 2.0 * nx_m, 2.0 * ny_m, lw=2.8)
        ax_g.set_title(f"{c_title}\nJ={m['true_J']:.2f} (err {m['rel_err_J_pct']:.2f}%), $\\Gamma$={m['true_Gamma']:.1f}", fontsize=8.6, fontweight="bold")

        ax_f = fig.add_subplot(gs[1, col_i])
        plot_explicit_stokes(ax_f, fs, lx, ly, problem=prob, show_streamlines=(prob != FluidProblem.BENT_PIPE), stream_density=0.85)
        ax_f.set_title(f"Explicit {fs['nx']}×{fs['ny']} Stokes\nmax|u|={fs['max_velocity']:.2f}, $J_{{fs}}$={fs['J_explicit']:.1f}", fontsize=8.5)

    ax_s1 = fig.add_subplot(gs[2, :3])
    bench_items = [
        ("Bent Vol\n(m2)", summary["case1_bent_pipe"]["smooth_m2_vol"]),
        ("Bent Vol\n(low_m)", summary["case1_bent_pipe"]["smooth_low_m_vol"]),
        ("Bent Area\n(m2)", summary["case1_bent_pipe"]["smooth_m2_per"]),
        ("Bent Area\n(low_m)", summary["case1_bent_pipe"]["smooth_low_m_per"]),
        ("Diff G=60\n(low_m)", summary["case2_diffuser"]["audits"]["smooth_low_m_g60"]),
        ("Diff G=80\n(low_m)", summary["case2_diffuser"]["audits"]["smooth_low_m_g80"]),
        ("Bifurc\n(m2)", summary["case3_bifurcated"]["smooth_m2"]),
        ("Bifurc\n(low_m)", summary["case3_bifurcated"]["smooth_low_m"]),
        ("DblPipe Vol\n(low_m)", summary["case4_double_pipe"]["smooth_low_m_vol"]),
        ("DblPipe Area\n(low_m)", summary["case4_double_pipe"]["smooth_low_m_per"]),
    ]
    b_labels = [x[0] for x in bench_items]
    j_errs = [x[1]["rel_err_J_pct"] for x in bench_items]
    frob_errs = [x[1]["cell_frob_med_err_pct"] for x in bench_items]
    xb = np.arange(len(b_labels))
    ax_s1.bar(xb - 0.19, j_errs, 0.38, color="#2563eb", alpha=0.9, label="Macro Power $J$ Rel. Error (%)")
    ax_s1.bar(xb + 0.19, frob_errs, 0.38, color="#059669", alpha=0.9, label="Cell-by-Cell Tensor Frob Med Error (%)")
    ax_s1.axhline(1.0, color="#dc2626", ls="--", lw=1.2, label="1.0% Reference Threshold")
    for i, (je, fe) in enumerate(zip(j_errs, frob_errs)):
        ax_s1.text(xb[i] - 0.19, je + 0.03, f"{je:.2f}", ha="center", va="bottom", fontsize=6.6, color="#1d4ed8")
        ax_s1.text(xb[i] + 0.19, fe + 0.03, f"{fe:.2f}", ha="center", va="bottom", fontsize=6.6, color="#065f46", fontweight="bold")
    ax_s1.set_xticks(xb); ax_s1.set_xticklabels(b_labels, fontsize=7.6)
    ax_s1.set_ylabel("Relative Error vs. Exact 150×150 FEA (%)")
    ax_s1.set_ylim(0, max(max(j_errs), max(frob_errs), 1.1) * 1.32)
    ax_s1.set_title("Exact 150×150 Homogenization Verification Scorecard Across ALL Macro Benchmarks (Geom-ResNet v2-AL)", fontsize=9.6, fontweight="bold")
    ax_s1.legend(loc="upper left", ncol=3, fontsize=7.6, framealpha=0.92)
    ax_s1.grid(axis="y", alpha=0.3)

    ax_s2 = fig.add_subplot(gs[2, 3:])
    cmp_pairs = [
        ("Bent\nVol", summary["case1_bent_pipe"]["smooth_m2_vol"]["true_J"], summary["case1_bent_pipe"]["smooth_low_m_vol"]["true_J"]),
        ("Bent\nArea", summary["case1_bent_pipe"]["smooth_m2_per"]["true_J"], summary["case1_bent_pipe"]["smooth_low_m_per"]["true_J"]),
        ("Diff\nΓ=60", summary["case2_diffuser"]["audits"]["smooth_m2_g60"]["true_J"], summary["case2_diffuser"]["audits"]["smooth_low_m_g60"]["true_J"]),
        ("Diff\nΓ=80", summary["case2_diffuser"]["audits"]["smooth_m2_g80"]["true_J"], summary["case2_diffuser"]["audits"]["smooth_low_m_g80"]["true_J"]),
        ("Bifurc\nΓ=70", summary["case3_bifurcated"]["smooth_m2"]["true_J"], summary["case3_bifurcated"]["smooth_low_m"]["true_J"]),
        ("DblPipe\nVol", summary["case4_double_pipe"]["smooth_m2_vol"]["true_J"], summary["case4_double_pipe"]["smooth_low_m_vol"]["true_J"]),
        ("DblPipe\nΓ=80", summary["case4_double_pipe"]["smooth_m2_per"]["true_J"], summary["case4_double_pipe"]["smooth_low_m_per"]["true_J"]),
    ]
    xc = np.arange(len(cmp_pairs))
    jm2 = [p[1] for p in cmp_pairs]
    jlm = [p[2] for p in cmp_pairs]
    ax_s2.bar(xc - 0.19, jm2, 0.38, color="#3b82f6", alpha=0.88, label="smooth_m2 ($m_{eff}=2$)")
    ax_s2.bar(xc + 0.19, jlm, 0.38, color="#10b981", alpha=0.92, label="smooth_low_m ($m_{eff}\\in\\{2,4,6\\}$)")
    for i, (a_v, b_v) in enumerate(zip(jm2, jlm)):
        ax_s2.text(xc[i] - 0.19, a_v + 0.7, f"{a_v:.1f}", ha="center", va="bottom", fontsize=6.6, color="#1e40af")
        ax_s2.text(xc[i] + 0.19, b_v + 0.7, f"{b_v:.1f}", ha="center", va="bottom", fontsize=6.6, color="#065f46", fontweight="bold")
    ax_s2.set_xticks(xc); ax_s2.set_xticklabels([p[0] for p in cmp_pairs], fontsize=7.6)
    ax_s2.set_ylabel("True Macro Dissipated Power $J$")
    ax_s2.set_ylim(0, max(max(jm2), max(jlm)) * 1.25)
    ax_s2.set_title("True Power $J$: smooth_m2 vs smooth_low_m", fontsize=9.6, fontweight="bold")
    ax_s2.legend(loc="upper left", fontsize=7.6, framealpha=0.92)
    ax_s2.grid(axis="y", alpha=0.3)

    fig.suptitle("TOMAS_GeomResNet (Baseline 7814874): Complete Master Atlas of All Computable Multiscale Fluid Benchmarks", fontsize=13.5, fontweight="bold", y=0.96)
    fig.savefig(os.path.join(fig_dir, "viz09_master_all_cases_atlas.png"), bbox_inches="tight")
    plt.close(fig)

    print("All 9 comprehensive figures rendered successfully!", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--recompute", action="store_true", help="Force recomputation even if cache exists")
    parser.add_argument("--plot-only", action="store_true", help="Only re-render figures from existing cache")
    args = parser.parse_args()

    data_dir = os.path.join(REPO_ROOT, "data")
    res_dir = os.path.join(REPO_ROOT, "results")
    fig_dir = os.path.join(REPO_ROOT, "figures")
    cache_path = os.path.join(data_dir, "comprehensive_viz_cache.pt")

    if args.plot_only or (os.path.exists(cache_path) and not args.recompute):
        print(f"Loading cached computation results from {cache_path} ...", flush=True)
        cache = torch.load(cache_path, weights_only=False)
    else:
        cache = compute_all_cases(data_dir, res_dir, cache_path)

    plot_all_figures(cache, fig_dir)


if __name__ == "__main__":
    main()
