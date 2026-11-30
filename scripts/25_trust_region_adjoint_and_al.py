"""Step 25 (Module C): DKL-GP Uncertainty Calibration, TuRBO Active Learning & Trust-Region Adjoint Ablations.

Directly addresses the remaining OOD surrogate exploitation & worst-case P90 error on main:
  1. 25A — Epistemic Uncertainty Calibration Ablation (on 400 unseen extreme streamlined blades):
       Compares Raw 5-Ensemble std vs Residual DKL-GP posterior std vs Combined DKL+Ens std:
       - Spearman rank correlation between predicted uncertainty & TRUE 150x150 FEA error
       - 90% confidence interval coverage & residual bias reduction!
  2. 25B — Active Learning Acquisition Strategy Ablation (v1 -> AL across FEA budgets 60, 120, 240, 400):
       Compares Random vs Ensemble-Std vs TuRBO-DKL Trust-Region Diversity Acquisition on
       unseen extreme streamlined blades (proving sample-efficiency of TuRBO-style AL!).
  3. 25C — Multiscale Adjoint Optimization 4-Way Controlled Ablation on main's TWO hardest benchmarks
     (Diffuser Gamma=80 & Bifurcated Pipe Gamma=70, fresh nn_seed=2026, 100% audited at exact 150x150 FEA):
       (C0) Baseline main (Geom-ResNet v2-AL, no uncertainty/TR)
       (C1) + DKL-LCB Conservative Uncertainty Protection only (lcb_kappa=0.8, unc_w=1.5)
       (C2) + Online Trust-Region FEA Verification & Local Fine-Tuning only (TR-Adjoint, 2 outer rounds)
       (C3) Full (DKL-LCB + TR-Adjoint + Printability Barrier v_s >= 0.03)
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys
import copy
import time
import json
import numpy as np
import torch
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from tomas import supershape as ss
from tomas.homogenizer import homogenize_batch_parallel
from tomas.fluid_solver import Q2Q1Mesh, BoundingBox, FluidProblem, FastFluidSolver
from tomas.optimizer import ConstraintType
from tomas.geom_resnet_surrogate import (
    load_geom_resnet,
    train_geom_resnet_ensemble,
    DKLCalibratedGeomSurrogate,
)
from tomas.geom_optimizer import DirectOptConfig, run_direct_geom_optimization
from tomas.turbo_bo import select_turbo_al_batch


def audit_design_150x150(solver: FastFluidSolver, final_state: dict, perim_scale: float = 2.0) -> dict:
    """100% exact 150x150 homogenization audit of every macro element."""
    sp6 = final_state["shape_params_6"]
    th = final_state["theta"]
    mstr = ss.SuperShapes.from_6params(sp6)
    polys, _ = ss.super_shape_to_shapely_polygon(mstr, prune_out_intersecting_shapes=False)
    true_areas = ss.compute_shapely_polygon_area(polys) / 4.0
    true_perims = ss.compute_shapely_polygon_perimeter(polys) / 4.0
    true_gamma = float(np.sum(solver.mesh.elem_dx * perim_scale * true_perims))
    imgs = ss.project_shapely_polygons_to_density(polys, 150, 150, flip_inside_out=True)
    c00_t, c11_t, _, _ = homogenize_batch_parallel(
        imgs, nelx=150, nely=150, num_workers=16, threads_per_worker=1, mtype=-2, chunk_size=20
    )
    eps = 1e-6
    with torch.no_grad():
        J_t, _ = solver.solve_and_objective(
            torch.tensor(c00_t + eps, dtype=torch.float64),
            torch.tensor(c11_t + eps, dtype=torch.float64),
            torch.tensor(th, dtype=torch.float64),
        )
    c00_p = final_state["C00"]
    c11_p = final_state["C11"]
    err_c00 = 100.0 * np.abs(c00_p - c00_t) / np.maximum(c00_t, 1e-12)
    err_c11 = 100.0 * np.abs(c11_p - c11_t) / np.maximum(c11_t, 1e-12)
    frob_err = 100.0 * np.sqrt((c00_p - c00_t) ** 2 + (c11_p - c11_t) ** 2) / np.maximum(np.sqrt(c00_t**2 + c11_t**2), 1e-12)
    return {
        "pred_J": float(final_state["dissipated_power"]),
        "true_J": float(J_t.item()),
        "rel_err_J_pct": float(100.0 * abs(final_state["dissipated_power"] - J_t.item()) / max(J_t.item(), 1e-12)),
        "true_Gamma": true_gamma,
        "true_fluid_vf": float(np.mean(1.0 - true_areas)),
        "c00_med_err_pct": float(np.median(err_c00)),
        "c00_p90_err_pct": float(np.percentile(err_c00, 90)),
        "c11_med_err_pct": float(np.median(err_c11)),
        "c11_p90_err_pct": float(np.percentile(err_c11, 90)),
        "frob_med_err_pct": float(np.median(frob_err)),
        "frob_p90_err_pct": float(np.percentile(frob_err, 90)),
        "printable_cells": int(np.sum(true_areas >= 0.03)),
        "total_cells": int(len(true_areas)),
        "printable_pct": float(100.0 * np.mean(true_areas >= 0.03)),
        "c00_true": c00_t,
        "c11_true": c11_t,
    }


def run_tr_adjoint_online(
    solver: FastFluidSolver,
    base_ens,
    cal_sp6: np.ndarray,
    cal_c00: np.ndarray,
    cal_c11: np.ndarray,
    base_cfg: DirectOptConfig,
    use_lcb: bool = True,
    use_print_barrier: bool = True,
    tr_outer_rounds: int = 2,
    cells_per_round: int = 48,
) -> dict:
    """Outer Trust-Region Adjoint Optimization with Online 150x150 FEA Verification & Surrogate Healing!"""
    # Deep-copy ensemble so online fine-tuning doesn't leak between ablation runs
    ens_cur = copy.deepcopy(base_ens)
    dkl_surr = DKLCalibratedGeomSurrogate(ens_cur, use_dkl=True)
    dkl_surr.fit_residual_gp(cal_sp6, cal_c00, cal_c11, max_landmarks=360, gp_steps=60)

    cfg0 = copy.deepcopy(base_cfg)
    if use_lcb:
        cfg0.lcb_kappa = 0.65
        cfg0.uncertainty_penalty_weight = 1.5
    if use_print_barrier:
        cfg0.min_solid_vf = 0.034
        cfg0.min_solid_vf_weight = 250.0
    cfg0.lock_hard_lobes_ce = 0.25

    alpha_terminal = cfg0.alpha0 + (cfg0.num_epochs - 1) * cfg0.del_alpha
    res = run_direct_geom_optimization(solver, dkl_surr, cfg0)
    tr_radius = 0.25
    tr_log = []
    online_sp6_list = [cal_sp6]
    online_c00_list = [cal_c00]
    online_c11_list = [cal_c11]
    total_online_fea = 0

    for r in range(tr_outer_rounds):
        fin = res["final"]
        sp6_cur = fin["shape_params_6"]
        unc_cur = fin["logC_std_per_elem"]
        # Pick top-K uncertain + diverse cells via TuRBO-AL selector!
        sel_idx = select_turbo_al_batch(sp6_cur, unc_cur, sp6_cur, n_select=cells_per_round, tr_radius=0.35, seed=2026 + r)
        sp_sel = sp6_cur[sel_idx]
        mstr = ss.SuperShapes.from_6params(sp_sel)
        polys, _ = ss.super_shape_to_shapely_polygon(mstr, prune_out_intersecting_shapes=False)
        imgs = ss.project_shapely_polygons_to_density(polys, 150, 150, flip_inside_out=True)
        c00_sel, c11_sel, _, _ = homogenize_batch_parallel(
            imgs, nelx=150, nely=150, num_workers=16, threads_per_worker=1, mtype=-2, chunk_size=12
        )
        total_online_fea += len(sel_idx)

        # Measure real surrogate error on queried cells -> TuRBO Trust-Region Expand / Contract!
        err_c00_sel = 100.0 * np.abs(fin["C00"][sel_idx] - c00_sel) / np.maximum(c00_sel, 1e-12)
        err_c11_sel = 100.0 * np.abs(fin["C11"][sel_idx] - c11_sel) / np.maximum(c11_sel, 1e-12)
        p90_sel = float(max(np.percentile(err_c00_sel, 90), np.percentile(err_c11_sel, 90)))

        if p90_sel <= 2.5:
            tr_radius = min(0.60, tr_radius * 1.6)
            action = "EXPAND"
        else:
            tr_radius = max(0.08, tr_radius * 0.55)
            action = "CONTRACT+HEAL"

        tr_log.append({"round": r + 1, "queried": int(len(sel_idx)), "p90_err_pct": p90_sel, "tr_radius": tr_radius, "action": action})
        print(f"    [TR-Adjoint Round {r+1}] Queried {len(sel_idx)} cells | P90 err={p90_sel:.2f}% -> {action} (L={tr_radius:.3f})", flush=True)

        # Online healing: append verified FEA cells onto full anchor pool (prevents forgetting!) & fast warm fine-tune
        online_sp6_list.append(sp_sel)
        online_c00_list.append(c00_sel)
        online_c11_list.append(c11_sel)
        sp_aug = np.vstack(online_sp6_list)
        c00_aug = np.concatenate(online_c00_list)
        c11_aug = np.concatenate(online_c11_list)
        w_aug = np.ones(len(sp_aug), dtype=np.float64)
        w_aug[len(cal_sp6) :] = 20.0  # Strong local weighting on online verified cells!

        ens_cur = train_geom_resnet_ensemble(
            sp_aug, c00_aug, c11_aug,
            epochs=22, batch_size=256, lr=2.5e-4, sample_weights=w_aug,
            huber_beta=0.005, mse_weight=0.5, num_threads=4, warm_start=ens_cur,
        )
        dkl_surr = DKLCalibratedGeomSurrogate(ens_cur, use_dkl=True)
        dkl_surr.fit_residual_gp(sp_aug, c00_aug, c11_aug, max_landmarks=360, gp_steps=50)

        # Re-optimize warm-started inside updated trust region AT THE EXACT SAME TERMINAL ALPHA!
        # (Never reset alpha0 back to 1.0 -> prevents unfair perimeter penalty relaxation!)
        cfg_r = copy.deepcopy(cfg0)
        cfg_r.num_epochs = 81
        cfg_r.lr = 1.4e-3
        cfg_r.alpha0 = alpha_terminal
        cfg_r.del_alpha = 0.0
        cfg_r.init_state_dict = res["state_dict"]
        cfg_r.trust_region_anchor_sp6 = sp6_cur
        cfg_r.trust_region_radius = tr_radius
        cfg_r.trust_region_weight = 2.0
        cfg_r.print_every = 80
        res = run_direct_geom_optimization(solver, dkl_surr, cfg_r)

    res["tr_log"] = tr_log
    res["total_online_fea"] = total_online_fea
    return res


def main():
    t0 = time.time()
    data_dir = os.path.join(REPO_ROOT, "data")
    res_dir = os.path.join(REPO_ROOT, "results")
    fig_dir = os.path.join(REPO_ROOT, "figures")

    # Load main's existing datasets & Geom-ResNet v2-AL + v1 checkpoints!
    d7 = np.load(os.path.join(data_dir, "dataset_7000.npz"))
    d_enr = np.load(os.path.join(data_dir, "dataset_enriched_low_m.npz"))
    d_al1 = np.load(os.path.join(data_dir, "dataset_al_round2.npz"))
    d_al2 = np.load(os.path.join(data_dir, "dataset_al_round2b_lowm.npz"))
    d_te400 = np.load(os.path.join(data_dir, "dataset_test_smooth_400.npz"))

    # Full calibration pool for v2-AL (subsample for fast online fine-tuning)
    sp_pool = np.vstack([d7["shape_params"], d_enr["shape_params"], d_al1["shape_params"], d_al2["shape_params"]])
    c00_pool = np.concatenate([d7["c00"], d_enr["c00"], d_al1["c00"], d_al2["c00"]])
    c11_pool = np.concatenate([d7["c11"], d_enr["c11"], d_al1["c11"], d_al2["c11"]])

    ens_v2 = load_geom_resnet(os.path.join(data_dir, "geom_resnet_v2_al_final.pt"))
    ens_v1 = load_geom_resnet(os.path.join(data_dir, "geom_resnet_ensemble.pt"))

    # =========================================================================
    # 25A. Epistemic Uncertainty Calibration Ablation (on 400 Unseen Extreme Blades!)
    # =========================================================================
    print("=== [25A] Epistemic Uncertainty Calibration Ablation (400 Unseen Extreme Blades) ===", flush=True)
    # Test on v1 (which has larger OOD errors -> sharpest test of uncertainty calibration!) AND v2-AL!
    sp_te = d_te400["shape_params"]
    c00_te = d_te400["c00"]
    c11_te = d_te400["c11"]
    rng_cal = np.random.default_rng(2026)
    cal_idx = rng_cal.choice(len(sp_pool), size=2000, replace=False)

    dkl_v2 = DKLCalibratedGeomSurrogate(copy.deepcopy(ens_v2), use_dkl=True)
    cal_info = dkl_v2.fit_residual_gp(sp_pool[cal_idx], c00_pool[cal_idx], c11_pool[cal_idx], max_landmarks=420, gp_steps=80)

    with torch.no_grad():
        t_te = torch.tensor(sp_te, dtype=torch.float64)
        c00_e, c11_e, _, _, std_e = ens_v2(t_te[:, 0], t_te[:, 1], t_te[:, 2], t_te[:, 3], t_te[:, 4], t_te[:, 5], use_ste_round_m=True)
        c00_d, c11_d, _, _, std_d = dkl_v2(t_te[:, 0], t_te[:, 1], t_te[:, 2], t_te[:, 3], t_te[:, 4], t_te[:, 5], use_ste_round_m=True)
        # Extract pure GP std component too
        feats_te, _, _ = ens_v2.geom(t_te[:, 0], t_te[:, 1], t_te[:, 2], t_te[:, 3], t_te[:, 4], t_te[:, 5], use_ste_round_m=True)
        inv_te = (dkl_v2._extract_invariants(feats_te) - dkl_v2.inv_mean) / dkl_v2.inv_std
        _, s0_gp = dkl_v2.gp_c00.predict(inv_te)
        _, s1_gp = dkl_v2.gp_c11.predict(inv_te)
        std_gp_only = torch.stack([s0_gp, s1_gp], dim=1)

    abs_log_err_ens = np.abs(np.column_stack([np.log10(c00_te) - np.log10(c00_e.numpy()), np.log10(c11_te) - np.log10(c11_e.numpy())]))
    abs_log_err_dkl = np.abs(np.column_stack([np.log10(c00_te) - np.log10(c00_d.numpy()), np.log10(c11_te) - np.log10(c11_d.numpy())]))

    # Compare rank correlation & 90% empirical coverage (|err| <= 1.645 * std)
    unc_ablation = {}
    for name, err_m, std_m in [
        ("Raw_5Ensemble_Std", abs_log_err_ens, std_e.numpy()),
        ("Residual_DKL_GP_Only", abs_log_err_dkl, std_gp_only.numpy()),
        ("Combined_DKL_Plus_Ens", abs_log_err_dkl, std_d.numpy()),
    ]:
        rho0 = float(spearmanr(err_m[:, 0], std_m[:, 0]).statistic)
        rho1 = float(spearmanr(err_m[:, 1], std_m[:, 1]).statistic)
        cov90_0 = float(100.0 * np.mean(err_m[:, 0] <= 1.645 * std_m[:, 0]))
        cov90_1 = float(100.0 * np.mean(err_m[:, 1] <= 1.645 * std_m[:, 1]))
        rel_p90_0 = float(100.0 * np.percentile(np.abs(10**err_m[:, 0] - 1.0), 90))
        rel_p90_1 = float(100.0 * np.percentile(np.abs(10**err_m[:, 1] - 1.0), 90))
        unc_ablation[name] = {
            "spearman_c00": rho0, "spearman_c11": rho1,
            "cov90_c00_pct": cov90_0, "cov90_c11_pct": cov90_1,
            "p90_rel_err_c00_pct": rel_p90_0, "p90_rel_err_c11_pct": rel_p90_1,
        }
        print(
            f"  [{name:22s}] Spearman(C00/C11)={rho0:.3f}/{rho1:.3f} | "
            f"90%CI Coverage={cov90_0:5.1f}%/{cov90_1:5.1f}% (ideal 90%) | P90 err={rel_p90_0:.2f}%/{rel_p90_1:.2f}%",
            flush=True,
        )

    # =========================================================================
    # 25B. Active Learning Acquisition Ablation (Random vs Ensemble-Std vs TuRBO-DKL)
    # =========================================================================
    print("\n=== [25B] Active Learning Sample-Efficiency Ablation (Pool: 3,600 enriched+AL -> Eval: 400 unseen blades) ===", flush=True)
    # Start from GeomResNet-v1 (trained only on dataset_7000!) and select B in {80, 160, 320} samples
    # from the unlabeled candidate pool (d_enr + d_al1 + d_al2) using 3 competing acquisition strategies!
    sp_cand = np.vstack([d_enr["shape_params"], d_al1["shape_params"], d_al2["shape_params"]])
    c00_cand = np.concatenate([d_enr["c00"], d_al1["c00"], d_al2["c00"]])
    c11_cand = np.concatenate([d_enr["c11"], d_al1["c11"], d_al2["c11"]])

    # Compute v1 ensemble std AND residual DKL-GP uncertainty on candidate pool
    dkl_v1 = DKLCalibratedGeomSurrogate(copy.deepcopy(ens_v1), use_dkl=True)
    rng_v1 = np.random.default_rng(101)
    idx7_sub = rng_v1.choice(len(d7["c00"]), size=1500, replace=False)
    dkl_v1.fit_residual_gp(d7["shape_params"][idx7_sub], d7["c00"][idx7_sub], d7["c11"][idx7_sub], max_landmarks=360, gp_steps=60)

    with torch.no_grad():
        tc = torch.tensor(sp_cand, dtype=torch.float64)
        _, _, _, _, std_v1_ens = ens_v1(tc[:, 0], tc[:, 1], tc[:, 2], tc[:, 3], tc[:, 4], tc[:, 5], use_ste_round_m=True)
        _, _, _, _, std_v1_dkl = dkl_v1(tc[:, 0], tc[:, 1], tc[:, 2], tc[:, 3], tc[:, 4], tc[:, 5], use_ste_round_m=True)
        std_ens_score = std_v1_ens.mean(dim=1).numpy()
        std_dkl_score = std_v1_dkl.mean(dim=1).numpy()

    # Anchor centers = smooth low-m streamlined optimization manifold (round2b_lowm)
    anchors = d_al2["shape_params"][:150]

    budgets = [80, 160, 320]
    al_ablation = {"budgets": budgets, "strategies": {}}
    # Base = FULL dataset_7000 (prevents catastrophic forgetting during AL fine-tuning!)
    sp_base_al = d7["shape_params"]
    c00_base_al = d7["c00"]
    c11_base_al = d7["c11"]

    # Measure budget=0 (unrefined v1)
    with torch.no_grad():
        c00_0, c11_0, _, _, _ = ens_v1(t_te[:, 0], t_te[:, 1], t_te[:, 2], t_te[:, 3], t_te[:, 4], t_te[:, 5], use_ste_round_m=True)
    p90_v1_0 = float(0.5 * (
        np.percentile(100.0 * np.abs(c00_0.numpy() - c00_te) / c00_te, 90)
        + np.percentile(100.0 * np.abs(c11_0.numpy() - c11_te) / c11_te, 90)
    ))
    al_ablation["v1_baseline_p90_pct"] = p90_v1_0
    print(f"  [AL Budget=  0 (v1 base)] Unseen Extreme-400 Avg P90 Err = {p90_v1_0:.2f}%", flush=True)

    for strat in ["Random", "Ensemble_TopK", "TuRBO_DKL_TR"]:
        p90_curve = []
        med_curve = []
        for B_al in budgets:
            if strat == "Random":
                sel = np.random.default_rng(777 + B_al).choice(len(sp_cand), size=B_al, replace=False)
            elif strat == "Ensemble_TopK":
                sel = np.argsort(std_ens_score)[-B_al:]
            elif strat == "TuRBO_DKL_TR":
                sel = select_turbo_al_batch(sp_cand, std_dkl_score, anchors, n_select=B_al, tr_radius=0.35, seed=777)
            sp_tr_al = np.vstack([sp_base_al, sp_cand[sel]])
            c00_tr_al = np.concatenate([c00_base_al, c00_cand[sel]])
            c11_tr_al = np.concatenate([c11_base_al, c11_cand[sel]])
            w_tr_al = np.ones(len(sp_tr_al), dtype=np.float64)
            w_tr_al[len(sp_base_al) :] = 1.5

            ens_ft = train_geom_resnet_ensemble(
                sp_tr_al, c00_tr_al, c11_tr_al,
                epochs=18, batch_size=256, lr=2.5e-4, sample_weights=w_tr_al,
                huber_beta=0.01, mse_weight=0.5, num_threads=4, warm_start=copy.deepcopy(ens_v1),
            )
            with torch.no_grad():
                c00_f, c11_f, _, _, _ = ens_ft(t_te[:, 0], t_te[:, 1], t_te[:, 2], t_te[:, 3], t_te[:, 4], t_te[:, 5], use_ste_round_m=True)
            e0 = 100.0 * np.abs(c00_f.numpy() - c00_te) / c00_te
            e1 = 100.0 * np.abs(c11_f.numpy() - c11_te) / c11_te
            p90_avg = float(0.5 * (np.percentile(e0, 90) + np.percentile(e1, 90)))
            med_avg = float(0.5 * (np.median(e0) + np.median(e1)))
            p90_curve.append(p90_avg)
            med_curve.append(med_avg)
            print(f"  [AL {strat:14s} B={B_al:3d}] Extreme-400 Med={med_avg:.2f}% | P90={p90_avg:.2f}%", flush=True)
        al_ablation["strategies"][strat] = {"p90_pct": p90_curve, "med_pct": med_curve}

    # =========================================================================
    # 25C. Multiscale Adjoint 4-Way Ablation: Diffuser Gamma=80 & Bifurcated Gamma=70
    # =========================================================================
    print("\n=== [25C] Multiscale Adjoint 4-Way Controlled Ablation (100% 150x150 Audited, nn_seed=2026) ===", flush=True)
    # Keep a solid 3,500 anchor subset from the full 11k pool so online fine-tuning never forgets!
    cal_small_idx = rng_cal.choice(len(sp_pool), size=3500, replace=False)
    sp_cal_s, c00_cal_s, c11_cal_s = sp_pool[cal_small_idx], c00_pool[cal_small_idx], c11_pool[cal_small_idx]

    benchmarks = [
        ("diffuser_g80", "Diffuser (Gamma=80)", Q2Q1Mesh(15, 15, BoundingBox(0.0, 0.0, 2.0, 2.0)), FluidProblem.DIFFUSER, 80.0, True),
        ("bifurcated_g70", "Bifurcated Pipe (Gamma=70)", Q2Q1Mesh(16, 16, BoundingBox(0.0, 0.0, 2.0, 2.0)), FluidProblem.BIFFURCATED_PIPE, 70.0, False),
    ]
    tr_ablation = {}
    saved_designs_c = {}

    for bkey, blbl, mesh_b, prob_b, gam_b, sym_b in benchmarks:
        print(f"\n--- Benchmark: {blbl} ---", flush=True)
        solver_b = FastFluidSolver(mesh_b, prob_b)
        base_cfg = DirectOptConfig(
            mode="smooth_low_m", num_epochs=301, lr=4e-3, alpha0=1.0, del_alpha=0.12,
            constraint_type=ConstraintType.PERIMETER, desired_perimeter=gam_b,
            sym_x_axis=sym_b, sym_y_axis=False, nn_seed=2026, print_every=300,
        )
        tr_ablation[bkey] = {"label": blbl, "variants": {}}
        saved_designs_c[bkey] = {}

        # (C0) Baseline main (no LCB, no TR, raw Geom-ResNet v2-AL)
        res_c0 = run_direct_geom_optimization(solver_b, ens_v2, copy.deepcopy(base_cfg))
        aud_c0 = audit_design_150x150(solver_b, res_c0["final"])

        # (C1) + DKL-LCB Uncertainty Protection only (no online FEA)
        cfg_c1 = copy.deepcopy(base_cfg)
        cfg_c1.lcb_kappa = 0.65
        cfg_c1.uncertainty_penalty_weight = 1.5
        cfg_c1.lock_hard_lobes_ce = 0.25
        res_c1 = run_direct_geom_optimization(solver_b, dkl_v2, cfg_c1)
        aud_c1 = audit_design_150x150(solver_b, res_c1["final"])

        # (C2) + Online TR-Adjoint only (no LCB, no printability barrier)
        res_c2 = run_tr_adjoint_online(
            solver_b, ens_v2, sp_cal_s, c00_cal_s, c11_cal_s, base_cfg,
            use_lcb=False, use_print_barrier=False, tr_outer_rounds=2, cells_per_round=48,
        )
        aud_c2 = audit_design_150x150(solver_b, res_c2["final"])

        # (C3) Full: DKL-LCB + Online TR-Adjoint + Printability Barrier (v_s >= 0.032)
        res_c3 = run_tr_adjoint_online(
            solver_b, ens_v2, sp_cal_s, c00_cal_s, c11_cal_s, base_cfg,
            use_lcb=True, use_print_barrier=True, tr_outer_rounds=2, cells_per_round=48,
        )
        aud_c3 = audit_design_150x150(solver_b, res_c3["final"])

        for vk, vlbl, r_v, a_v in [
            ("C0_Baseline_v2AL",    "C0: main Baseline (v2-AL)",           res_c0, aud_c0),
            ("C1_DKL_LCB_Only",     "C1: + DKL-LCB Uncertainty Only",      res_c1, aud_c1),
            ("C2_TR_Online_Only",   "C2: + TR-Adjoint Online FEA Only",    res_c2, aud_c2),
            ("C3_Full_LCB_TR_Fab",  "C3: Full (DKL-LCB + TR-Adjoint + Fab)", res_c3, aud_c3),
        ]:
            tr_ablation[bkey]["variants"][vk] = {
                "label": vlbl,
                **{k: v for k, v in a_v.items() if k not in ("c00_true", "c11_true")},
                "tr_log": r_v.get("tr_log", []),
                "total_online_fea": r_v.get("total_online_fea", 0),
            }
            saved_designs_c[bkey][vk] = {
                "shape_params_6": r_v["final"]["shape_params_6"],
                "theta": r_v["final"]["theta"],
                "audit": {k: v for k, v in a_v.items() if k not in ("c00_true", "c11_true")},
            }
            print(
                f"  [{vk:18s}] True J={a_v['true_J']:6.2f} (err {a_v['rel_err_J_pct']:4.2f}%) | "
                f"Gamma={a_v['true_Gamma']:5.2f} | c00 P90={a_v['c00_p90_err_pct']:5.2f}% | "
                f"Frob P90={a_v['frob_p90_err_pct']:5.2f}% | Printable={a_v['printable_cells']}/{a_v['total_cells']} ({a_v['printable_pct']:.1f}%)",
                flush=True,
            )
        solver_b.close()

    torch.save(saved_designs_c, os.path.join(data_dir, "module_c_tr_adjoint_designs.pt"))
    out = {
        "dkl_calibration_info": cal_info,
        "uncertainty_calibration_400": unc_ablation,
        "al_acquisition_ablation": al_ablation,
        "tr_adjoint_ablation": tr_ablation,
        "total_sec": float(time.time() - t0),
    }
    with open(os.path.join(res_dir, "module_c_tr_adjoint_ablation.json"), "w") as f:
        json.dump(out, f, indent=2)

    # =========================================================================
    # Publication Figure: Module C Uncertainty Calibration, TuRBO-AL & TR-Adjoint Ablation
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.2), dpi=200)

    # (a) Uncertainty Calibration: Spearman Correlation & 90% CI Coverage
    ax = axes[0, 0]
    ukeys = ["Raw_5Ensemble_Std", "Residual_DKL_GP_Only", "Combined_DKL_Plus_Ens"]
    ulbls = ["Raw 5-Ensemble\n(main)", "Residual DKL-GP\nOnly", "Combined\nDKL-GP + Ens"]
    xu = np.arange(len(ukeys)); wu = 0.34
    covs = [0.5 * (unc_ablation[k]["cov90_c00_pct"] + unc_ablation[k]["cov90_c11_pct"]) for k in ukeys]
    rhos = [50.0 * (unc_ablation[k]["spearman_c00"] + unc_ablation[k]["spearman_c11"]) for k in ukeys]  # scaled x100
    b1 = ax.bar(xu - wu / 2, rhos, wu, color="#2563eb", label="Spearman Rank Corr ($\\times 100$)")
    b2 = ax.bar(xu + wu / 2, covs, wu, color="#059669", label="Empirical 90% CI Coverage (%)")
    ax.axhline(90.0, color="#dc2626", ls="--", lw=1.3, label="Ideal 90% Calibration")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_xticks(xu); ax.set_xticklabels(ulbls, fontsize=8.8)
    ax.set_ylim(0, 112); ax.set_ylabel("Score / Percentage (%)", fontsize=9.2)
    ax.set_title("(a) OOD Epistemic Uncertainty Calibration\n(400 Unseen Extreme Streamlined Blades)", fontsize=10.2, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3); ax.legend(fontsize=7.8, loc="upper left")

    # (b) Active Learning Learning Curves (Budget 0 -> 80 -> 160 -> 320)
    ax = axes[0, 1]
    bx = [0] + budgets
    for st, col, mk, lbl in [
        ("Random", "#6b7280", "o", "Random Sampling"),
        ("Ensemble_TopK", "#d97706", "s", "Ensemble Std Top-K (main heuristic)"),
        ("TuRBO_DKL_TR", "#2563eb", "D", "TuRBO-DKL Trust-Region + Diversity (Ours)"),
    ]:
        ys = [p90_v1_0] + al_ablation["strategies"][st]["p90_pct"]
        ax.plot(bx, ys, f"-{mk}", color=col, lw=2.3, ms=7.0, label=f"{lbl} (B=320: {ys[-1]:.2f}%)")
    ax.set_xlabel("Added Exact $150\\times 150$ FEA Samples (from v1 Base)", fontsize=9.2)
    ax.set_ylabel("Unseen Extreme-400 Avg P90 Error (%)", fontsize=9.2)
    ax.set_title("(b) Active Learning Sample-Efficiency Ablation\nWorst-Case P90 Error vs Homogenization Budget", fontsize=10.2, fontweight="bold")
    ax.grid(True, alpha=0.3); ax.legend(fontsize=8.0, loc="upper right")

    # (c) & (d) TR-Adjoint 4-Way Controlled Ablation on Diffuser Gamma=80 & Bifurcated Gamma=70
    vkeys = ["C0_Baseline_v2AL", "C1_DKL_LCB_Only", "C2_TR_Online_Only", "C3_Full_LCB_TR_Fab"]
    vlbls = ["C0: main\nBaseline", "C1: +DKL\nLCB Only", "C2: +TR\nOnline Only", "C3: Full\nLCB+TR+Fab"]
    for idx_b, (bkey, blbl, _, _, _, _) in enumerate(benchmarks):
        ax = axes[1, idx_b]
        vdata = tr_ablation[bkey]["variants"]
        xv = np.arange(len(vkeys)); wv = 0.27
        c00_p90 = [vdata[k]["c00_p90_err_pct"] for k in vkeys]
        frob_p90 = [vdata[k]["frob_p90_err_pct"] for k in vkeys]
        unprint = [100.0 - vdata[k]["printable_pct"] for k in vkeys]
        b1 = ax.bar(xv - wv, c00_p90, wv, color="#dc2626", label="Worst-Case $C_{00}$ P90 Err (%)")
        b2 = ax.bar(xv, frob_p90, wv, color="#2563eb", label="Tensor Frob P90 Err (%)")
        b3 = ax.bar(xv + wv, unprint, wv, color="#f59e0b", label="Unprintable Cells ($v_s<0.03$, %)")
        ymax_bar = max(max(c00_p90), max(unprint), 4.0)
        for b in list(b1) + list(b2) + list(b3):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + ymax_bar * 0.015, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
        for i_k, k in enumerate(vkeys):
            ax.text(
                i_k, ymax_bar * 1.15,
                f"$J^*$={vdata[k]['true_J']:.1f}\n$\\Gamma$={vdata[k]['true_Gamma']:.1f}",
                ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#111827",
            )
        ax.set_xticks(xv); ax.set_xticklabels(vlbls, fontsize=8.4)
        ax.set_ylim(0, ymax_bar * 1.56)
        ax.set_ylabel("Error / Unprintable Rate (%)", fontsize=9.0)
        ax.set_title(f"({'c' if idx_b==0 else 'd'}) TR-Adjoint 4-Way Ablation: {blbl}\n(100% Exact $150\\times 150$ Stokes Audited)", fontsize=10.0, fontweight="bold")
        ax.grid(True, axis="y", alpha=0.3); ax.legend(fontsize=7.3, loc="upper center", ncol=3, frameon=True)

    fig.suptitle("Module C Ablation: DKL-GP Uncertainty Calibration, TuRBO-AL & Trust-Region Adjoint Optimization", fontsize=12.4, fontweight="bold", y=0.985)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(os.path.join(fig_dir, "fig_module_c_tr_adjoint_ablation.png"), bbox_inches="tight")
    plt.close(fig)
    print(f"\n=== Step 25 (Module C) Complete in {time.time()-t0:.1f}s! ===", flush=True)


if __name__ == "__main__":
    main()
