"""Step 11: End-to-End Zero-Bottleneck Topology Optimization using Physics-Informed GeomResNetEnsemble.

Benchmarks BOTH:
  - 'smooth_m2' (m_eff = 2): Star-free, C^inf smooth super-shape family (fish/airfoil/ellipse/teardrop/
    rounded-square), zero round(m) jumps, naturally manufacturable!
  - 'full_6d' (m_eff in {2..22} via STE): Full 6D super-shape design space with zero 2D VAE bottleneck!

Includes:
  1. Held-out N_test=1000 accuracy audit of 3-member GeomResNetEnsemble + end-to-end finite-difference
     gradient verification.
  2. Direct 5D gradient search for Section 3.1/3.2 ideal v_s=0.25 microstructure & Bent Pipe orientation.
  3. Full Bent Pipe (Sec 3.3a/b), Diffuser Convergence + Monotonic Pareto + 300x300 Full-Scale Stokes
     (Sec 3.4/3.5), and Bifurcated Pipe (Sec 3.7) benchmarks with FULL cell-by-cell 150x150 homogenization
     audits (reporting BOTH median AND P90 cell-by-cell permeability errors!).
  4. Grand 3-way comparison scorecard: Baseline 2D VAE vs Calibrated 2D VAE vs Zero-Bottleneck Geom-ResNet.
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
from importlib.machinery import SourceFileLoader

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from tomas import supershape as ss
from tomas.homogenizer import homogenize_batch_parallel, FastFluidHomogenizer
from tomas.fluid_solver import Q2Q1Mesh, BoundingBox, FluidProblem, FastFluidSolver
from tomas.optimizer import ConstraintType, TopOptNet, FourierProjection, apply_reflection
from tomas.geom_resnet_surrogate import (
    GeomResNetEnsemble,
    train_geom_resnet_ensemble,
    save_geom_resnet,
    load_geom_resnet,
)
from tomas.geom_optimizer import DirectOptConfig, run_direct_geom_optimization
from tomas.plotting import draw_multiscale_design_on_ax, draw_zoom_inset

_s05 = SourceFileLoader("s05", os.path.join(REPO_ROOT, "scripts", "05_exp_diffuser.py")).load_module()
run_fullscale_diffuser_stokes = _s05.run_fullscale_diffuser_stokes


def full_cell_by_cell_audit(solver: FastFluidSolver, final_state: dict, perim_scale: float = 2.0) -> dict:
    """Exact 150x150 homogenization + Shapely audit of EVERY cell in an optimized design."""
    t0 = time.time()
    sp6 = final_state["shape_params_6"]
    th = final_state["theta"]
    c00_pred = final_state["C00"]
    c11_pred = final_state["C11"]
    vf_pred = final_state["solid_vf_per_elem"]
    per_pred = final_state["perim_per_elem"]

    mstr = ss.SuperShapes.from_6params(sp6)
    polys, _ = ss.super_shape_to_shapely_polygon(mstr, prune_out_intersecting_shapes=False)
    true_vf = ss.compute_shapely_polygon_area(polys) / 4.0
    true_perim_norm = ss.compute_shapely_polygon_perimeter(polys) / 4.0
    true_per_elem = solver.mesh.elem_dx * perim_scale * true_perim_norm
    true_gamma = float(np.sum(true_per_elem))

    imgs = ss.project_shapely_polygons_to_density(polys, 150, 150, flip_inside_out=True)
    c00_true, c11_true, _, _ = homogenize_batch_parallel(
        imgs, 150, 150, num_workers=16, threads_per_worker=1, mtype=-2, chunk_size=30
    )

    eps = 1e-6
    with torch.no_grad():
        J_true, _ = solver.solve_and_objective(
            torch.tensor(c00_true + eps, dtype=torch.float64),
            torch.tensor(c11_true + eps, dtype=torch.float64),
            torch.tensor(th, dtype=torch.float64),
        )

    e_c00 = 100.0 * np.abs(c00_pred - c00_true) / np.maximum(c00_true, 1e-12)
    e_c11 = 100.0 * np.abs(c11_pred - c11_true) / np.maximum(c11_true, 1e-12)
    e_vf = 100.0 * np.abs(vf_pred - true_vf) / np.maximum(true_vf, 1e-4)
    e_per = 100.0 * np.abs(per_pred - true_per_elem) / np.maximum(true_per_elem, 1e-4)

    J_pred = float(final_state["dissipated_power"])
    G_pred = float(final_state["contact_area"])
    J_true_val = float(J_true.item())

    return {
        "pred_J": J_pred,
        "true_J": J_true_val,
        "rel_err_J_pct": float(100.0 * abs(J_pred - J_true_val) / max(J_true_val, 1e-12)),
        "pred_Gamma": G_pred,
        "true_Gamma": true_gamma,
        "rel_err_Gamma_pct": float(100.0 * abs(G_pred - true_gamma) / max(true_gamma, 1e-12)),
        "pred_fluid_vf": float(final_state["fluid_vol_frac"]),
        "true_fluid_vf": float(np.mean(1.0 - true_vf)),
        "cell_c00_med_err_pct": float(np.median(e_c00)),
        "cell_c00_p90_err_pct": float(np.percentile(e_c00, 90)),
        "cell_c11_med_err_pct": float(np.median(e_c11)),
        "cell_c11_p90_err_pct": float(np.percentile(e_c11, 90)),
        "cell_vf_med_err_pct": float(np.median(e_vf)),
        "cell_perim_med_err_pct": float(np.median(e_per)),
        "audit_sec": float(time.time() - t0),
    }


def verify_end_to_end_gradients(surrogate: GeomResNetEnsemble):
    """Finite-difference check of dJ/d(a,b,n1,n2,n3,theta) through GeomResNet + FastFluidSolver."""
    mesh = Q2Q1Mesh(3, 3, BoundingBox(0.0, 0.0, 2.0, 2.0))
    solver = FastFluidSolver(mesh, FluidProblem.DIFFUSER)
    rng = np.random.default_rng(7)
    n = mesh.num_elems
    a = torch.tensor(rng.uniform(0.15, 0.65, n), dtype=torch.float64, requires_grad=True)
    b = torch.tensor(rng.uniform(0.15, 0.65, n), dtype=torch.float64, requires_grad=True)
    m = torch.ones(n, dtype=torch.float64)
    n1 = torch.tensor(rng.uniform(0.8, 6.0, n), dtype=torch.float64, requires_grad=True)
    n2 = torch.tensor(rng.uniform(0.8, 6.0, n), dtype=torch.float64, requires_grad=True)
    n3 = torch.tensor(rng.uniform(0.8, 6.0, n), dtype=torch.float64, requires_grad=True)
    th = torch.tensor(rng.uniform(0.1, 3.0, n), dtype=torch.float64, requires_grad=True)

    C00, C11, area, perim, _ = surrogate(a, b, m, n1, n2, n3, use_ste_round_m=False)
    J, _ = solver.solve_and_objective(C00 + 1e-6, C11 + 1e-6, th)
    loss = J + 10.0 * torch.sum(perim) + 5.0 * torch.sum(area)
    loss.backward()

    eps = 1e-6
    errs = {}
    for name, var in [("a", a), ("b", b), ("n1", n1), ("n2", n2), ("n3", n3), ("theta", th)]:
        gad = var.grad.detach().numpy()
        gfd = np.zeros_like(gad)
        for k in range(n):
            with torch.no_grad():
                o = var[k].item()
                var[k] = o + eps
                c0p, c1p, ap, pp, _ = surrogate(a, b, m, n1, n2, n3, use_ste_round_m=False)
                Jp, _ = solver.solve_and_objective(c0p + 1e-6, c1p + 1e-6, th)
                lp = (Jp + 10.0 * torch.sum(pp) + 5.0 * torch.sum(ap)).item()
                var[k] = o - eps
                c0m, c1m, am, pm, _ = surrogate(a, b, m, n1, n2, n3, use_ste_round_m=False)
                Jm, _ = solver.solve_and_objective(c0m + 1e-6, c1m + 1e-6, th)
                lm = (Jm + 10.0 * torch.sum(pm) + 5.0 * torch.sum(am)).item()
                var[k] = o
                gfd[k] = (lp - lm) / (2.0 * eps)
        rel = float(np.max(np.abs(gad - gfd) / np.maximum(np.abs(gfd), 1e-8)))
        errs[name] = rel
    solver.close()
    print(f"End-to-end FD gradient check (GeomResNet + ExactGeom + FastFluidSolver): { {k: f'{v:.2e}' for k,v in errs.items()} }", flush=True)
    return errs


def find_ideal_microstructure_direct(surrogate: GeomResNetEnsemble, target_vf: float = 0.25):
    """Section 3.1 directly in 5D smooth super-shape space (m_eff=2, ZERO 2D bottleneck!)."""
    print("\n=== Section 3.1 (Direct 5D Smooth Search via GeomResNet, v_s = 0.25) ===", flush=True)
    # Multi-start gradient ascent in (a, b, n1, n2, n3) maximizing C00 + C11 (and anisotropic C00) s.t. exact vf = 0.25
    torch.manual_seed(42)
    B = 40
    # Unconstrained logits for (a, b, n1, n2, n3)
    logits = torch.randn((B, 5), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([logits], lr=0.05)
    m_fixed = torch.ones(B, dtype=torch.float64)

    for step in range(400):
        opt.zero_grad()
        s = torch.sigmoid(logits)
        a = 0.05 + 0.70 * s[:, 0]
        b = 0.05 + 0.70 * s[:, 1]
        n1 = 0.5 + 9.5 * s[:, 2]
        n2 = 0.5 + 9.5 * s[:, 3]
        n3 = 0.5 + 9.5 * s[:, 4]
        C00, C11, vf, perim, _ = surrogate(a, b, m_fixed, n1, n2, n3, use_ste_round_m=False)
        # Maximize permeability trace (C00 + C11) with tight exact volume fraction penalty
        pen = 500.0 * (vf - target_vf) ** 2
        loss = torch.sum(-(C00 + C11) + pen)
        loss.backward()
        opt.step()

    with torch.no_grad():
        s = torch.sigmoid(logits)
        a = 0.05 + 0.70 * s[:, 0]
        b = 0.05 + 0.70 * s[:, 1]
        n1 = 0.5 + 9.5 * s[:, 2]
        n2 = 0.5 + 9.5 * s[:, 3]
        n3 = 0.5 + 9.5 * s[:, 4]
        C00, C11, vf, perim, _ = surrogate(a, b, m_fixed, n1, n2, n3, use_ste_round_m=False)
        valid = torch.abs(vf - target_vf) <= 0.002
        tr = C00 + C11
        cand_idx = torch.where(valid)[0]
        best_i = int(cand_idx[torch.argmax(tr[cand_idx])].item())
        sp6 = np.array([a[best_i].item(), b[best_i].item(), 1.0, n1[best_i].item(), n2[best_i].item(), n3[best_i].item()])
        pred = {
            "C00": float(C00[best_i].item()),
            "C11": float(C11[best_i].item()),
            "trace": float(tr[best_i].item()),
            "vf": float(vf[best_i].item()),
            "perim": float(perim[best_i].item()),
        }

    # Exact 150x150 verification
    hom = FastFluidHomogenizer(150, 150, mtype=-2)
    ms = ss.SuperShapes.from_6params(sp6[None, :])
    ps, _ = ss.super_shape_to_shapely_polygon(ms, prune_out_intersecting_shapes=False)
    tvf = float(ss.compute_shapely_polygon_area(ps)[0] / 4.0)
    tper = float(ss.compute_shapely_polygon_perimeter(ps)[0] / 4.0)
    ch = hom.homogenize(ss.project_shapely_polygons_to_density(ps, 150, 150, True)[0])
    hom.close()
    true_d = {"C00": float(ch[0, 0]), "C11": float(ch[1, 1]), "trace": float(ch[0, 0] + ch[1, 1]), "vf": tvf, "perim": tper}
    print(f"  Direct 5D Optimal Smooth M*: params={np.round(sp6, 4)}")
    print(f"  Pred: C00={pred['C00']:.5f}, C11={pred['C11']:.5f}, trace={pred['trace']:.5f}, vf={pred['vf']:.5f}")
    print(f"  True: C00={true_d['C00']:.5f}, C11={true_d['C11']:.5f}, trace={true_d['trace']:.5f}, vf={true_d['vf']:.5f} "
          f"(trace err={100*abs(pred['trace']-true_d['trace'])/true_d['trace']:.2f}%, vf err={100*abs(pred['vf']-true_d['vf'])/true_d['vf']:.3f}%)", flush=True)
    return {"shape_params_6": sp6.tolist(), "pred": pred, "true": true_d}


def main():
    data_dir = os.path.join(REPO_ROOT, "data")
    res_dir = os.path.join(REPO_ROOT, "results")
    fig_dir = os.path.join(REPO_ROOT, "figures")
    os.makedirs(res_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    ds = np.load(os.path.join(data_dir, "dataset_7000.npz"))
    sp6_all = ds["shape_params"]
    c00_all = ds["c00"]
    c11_all = ds["c11"]
    vf_all = ds["norm_area"]
    per_all = ds["norm_perim"]

    # =========================================================================
    # 1. Held-out 1000-sample verification of 3-member GeomResNetEnsemble
    # =========================================================================
    print("=== Step 1A: Held-out N_test=1000 Verification of 3-Member GeomResNetEnsemble ===", flush=True)
    rng = np.random.default_rng(2024)
    perm = rng.permutation(len(c00_all))
    te_idx, tr_idx = perm[:1000], perm[1000:]

    t0 = time.time()
    val_ens = train_geom_resnet_ensemble(
        sp6_all[tr_idx], c00_all[tr_idx], c11_all[tr_idx],
        hidden=256, num_blocks=4, num_models=3, epochs=450, lr=2e-3, batch_size=256
    )
    with torch.no_grad():
        t_te = torch.tensor(sp6_all[te_idx], dtype=torch.float64)
        p_c00, p_c11, p_vf, p_per, p_std = val_ens(
            t_te[:, 0], t_te[:, 1], t_te[:, 2], t_te[:, 3], t_te[:, 4], t_te[:, 5], use_ste_round_m=True
        )
    e_c00 = 100.0 * np.abs(p_c00.numpy() - c00_all[te_idx]) / np.maximum(c00_all[te_idx], 1e-12)
    e_c11 = 100.0 * np.abs(p_c11.numpy() - c11_all[te_idx]) / np.maximum(c11_all[te_idx], 1e-12)
    e_vf = 100.0 * np.abs(p_vf.numpy() - vf_all[te_idx]) / np.maximum(vf_all[te_idx], 1e-6)
    e_per = 100.0 * np.abs(p_per.numpy() - per_all[te_idx]) / np.maximum(per_all[te_idx], 1e-6)
    r2_c00 = 1.0 - np.sum((np.log10(p_c00.numpy()) - np.log10(c00_all[te_idx])) ** 2) / np.sum(
        (np.log10(c00_all[te_idx]) - np.mean(np.log10(c00_all[te_idx]))) ** 2
    )
    r2_c11 = 1.0 - np.sum((np.log10(p_c11.numpy()) - np.log10(c11_all[te_idx])) ** 2) / np.sum(
        (np.log10(c11_all[te_idx]) - np.mean(np.log10(c11_all[te_idx]))) ** 2
    )
    heldout_stats = {
        "c00_med_pct": float(np.median(e_c00)), "c00_p90_pct": float(np.percentile(e_c00, 90)), "c00_p95_pct": float(np.percentile(e_c00, 95)),
        "c11_med_pct": float(np.median(e_c11)), "c11_p90_pct": float(np.percentile(e_c11, 90)), "c11_p95_pct": float(np.percentile(e_c11, 95)),
        "vf_med_pct": float(np.median(e_vf)), "perim_med_pct": float(np.median(e_per)),
        "r2_log_c00": float(r2_c00), "r2_log_c11": float(r2_c11),
        "train_sec": float(time.time() - t0),
    }
    print(f"  Held-out (N=1000) 3-Ensemble GeomResNet:")
    print(f"    C00: Med={heldout_stats['c00_med_pct']:.2f}%, P90={heldout_stats['c00_p90_pct']:.2f}%, P95={heldout_stats['c00_p95_pct']:.2f}%, R2={heldout_stats['r2_log_c00']:.5f}")
    print(f"    C11: Med={heldout_stats['c11_med_pct']:.2f}%, P90={heldout_stats['c11_p90_pct']:.2f}%, P95={heldout_stats['c11_p95_pct']:.2f}%, R2={heldout_stats['r2_log_c11']:.5f}")
    print(f"    Exact Analytic Geom vs Shapely: vf Med={heldout_stats['vf_med_pct']:.4f}%, perim Med={heldout_stats['perim_med_pct']:.4f}%", flush=True)

    # Train full production ensemble on all 6,899 samples
    ens_path = os.path.join(data_dir, "geom_resnet_ensemble.pt")
    print("\n=== Step 1B: Training Full Production 3-Member GeomResNetEnsemble (all 6,899 samples) ===", flush=True)
    t1 = time.time()
    ens = train_geom_resnet_ensemble(
        sp6_all, c00_all, c11_all,
        hidden=256, num_blocks=4, num_models=3, epochs=450, lr=2e-3, batch_size=256
    )
    prod_train_sec = time.time() - t1
    save_geom_resnet(ens_path, ens, meta={"heldout_stats": heldout_stats, "prod_train_sec": prod_train_sec})
    print(f"Saved production GeomResNetEnsemble in {prod_train_sec:.1f}s.", flush=True)

    # End-to-end FD gradient check
    grad_errs = verify_end_to_end_gradients(ens)

    # =========================================================================
    # 2. Direct Section 3.1 & 3.2 (Ideal Smooth Microstructure + Bent Pipe Orientation)
    # =========================================================================
    ideal_direct = find_ideal_microstructure_direct(ens, target_vf=0.25)

    mesh_bp = Q2Q1Mesh(20, 60, BoundingBox(0.0, 0.0, 1.0, 3.0))
    solver_bp = FastFluidSolver(mesh_bp, FluidProblem.BENT_PIPE, char_vel=1.0, viscosity=1.0)

    # Optimize orientation theta(x) for Section 3.2 with direct optimal smooth microstructure
    print("\n=== Step 2: Section 3.2 Bent Pipe (Fixed Direct 5D Optimal Smooth M*, Orientation-Only) ===", flush=True)
    xy_raw = torch.tensor(mesh_bp.elem_centers, dtype=torch.float64)
    xy_ref, theta_signs = apply_reflection(xy_raw, True, False, 0.5, 1.5)
    fmap_bp = FourierProjection(mesh_bp, True, 100, 960.0, 8.0)
    xy_feat_bp = fmap_bp.apply(xy_ref).detach()
    net_ori = TopOptNet(xy_feat_bp.shape[1], output_dim=1, num_layers=2, num_neurons=20, seed=77)
    opt_ori = torch.optim.Adam(net_ori.parameters(), amsgrad=True, lr=4e-3)
    C00_f = torch.full((mesh_bp.num_elems,), ideal_direct["pred"]["C00"], dtype=torch.float64)
    C11_f = torch.full((mesh_bp.num_elems,), ideal_direct["pred"]["C11"], dtype=torch.float64)
    for ep in range(301):
        opt_ori.zero_grad()
        _, th_r = net_ori(xy_feat_bp)
        th_bp = th_r * theta_signs
        J_ori, _ = solver_bp.solve_and_objective(C00_f, C11_f, th_bp)
        if ep < 300:
            J_ori.backward()
            torch.nn.utils.clip_grad_norm_(net_ori.parameters(), 0.2)
            opt_ori.step()
    with torch.no_grad():
        J_ori_true, _ = solver_bp.solve_and_objective(
            torch.full((mesh_bp.num_elems,), ideal_direct["true"]["C00"], dtype=torch.float64),
            torch.full((mesh_bp.num_elems,), ideal_direct["true"]["C11"], dtype=torch.float64),
            th_bp.detach(),
        )
    sec32_res = {
        "pred_J": float(J_ori.item()),
        "true_J": float(J_ori_true.item()),
        "rel_err_J_pct": float(100.0 * abs(J_ori.item() - J_ori_true.item()) / J_ori_true.item()),
    }
    print(f"  Sec 3.2 Bent Pipe (Direct 5D M*): Pred J={sec32_res['pred_J']:.4f} vs True J={sec32_res['true_J']:.4f} (err={sec32_res['rel_err_J_pct']:.2f}%)", flush=True)

    # =========================================================================
    # 3. Section 3.3 Bent Pipe (smooth_m2 AND full_6d) + 1200-Cell Audits
    # =========================================================================
    print("\n=== Step 3: Section 3.3 Bent Pipe (Zero-Bottleneck GeomResNet: smooth_m2 & full_6d) ===", flush=True)
    bp_results = {}
    for mode in ["smooth_m2", "full_6d"]:
        # 3.3a Volume Constraint v_max = 0.75
        cfg_va = DirectOptConfig(
            mode=mode, num_epochs=301, lr=4e-3, alpha0=2.0, del_alpha=1.0,
            constraint_type=ConstraintType.VOLUME, desired_vol_frac=0.75,
            sym_x_axis=True, sym_y_axis=False, max_radius=960.0, min_radius=8.0,
            snapshot_epochs=[300], print_every=150,
        )
        r_va = run_direct_geom_optimization(solver_bp, ens, cfg_va)
        aud_va = full_cell_by_cell_audit(solver_bp, r_va["final"])
        print(f"  BentPipe Vol=0.75 [{mode:9s}]: J={aud_va['pred_J']:.3f} vs True {aud_va['true_J']:.3f} ({aud_va['rel_err_J_pct']:.2f}%) | "
              f"vf={aud_va['pred_fluid_vf']:.4f} (true {aud_va['true_fluid_vf']:.4f}) | Gamma={aud_va['pred_Gamma']:.2f} | "
              f"1200-cell C00 Med={aud_va['cell_c00_med_err_pct']:.2f}% (P90={aud_va['cell_c00_p90_err_pct']:.1f}%), "
              f"C11 Med={aud_va['cell_c11_med_err_pct']:.2f}% (P90={aud_va['cell_c11_p90_err_pct']:.1f}%)", flush=True)

        # 3.3b Contact Area Constraint Gamma_min = 75.69
        cfg_pa = DirectOptConfig(
            mode=mode, num_epochs=301, lr=4e-3, alpha0=1.0, del_alpha=0.1,
            constraint_type=ConstraintType.PERIMETER, desired_perimeter=75.69,
            sym_x_axis=True, sym_y_axis=False, max_radius=960.0, min_radius=8.0,
            snapshot_epochs=[300], print_every=150,
        )
        r_pa = run_direct_geom_optimization(solver_bp, ens, cfg_pa)
        aud_pa = full_cell_by_cell_audit(solver_bp, r_pa["final"])
        print(f"  BentPipe G=75.69  [{mode:9s}]: J={aud_pa['pred_J']:.3f} vs True {aud_pa['true_J']:.3f} ({aud_pa['rel_err_J_pct']:.2f}%) | "
              f"G={aud_pa['pred_Gamma']:.2f} vs True {aud_pa['true_Gamma']:.2f} ({aud_pa['rel_err_Gamma_pct']:.3f}%) | "
              f"1200-cell C00 Med={aud_pa['cell_c00_med_err_pct']:.2f}% (P90={aud_pa['cell_c00_p90_err_pct']:.1f}%), "
              f"C11 Med={aud_pa['cell_c11_med_err_pct']:.2f}% (P90={aud_pa['cell_c11_p90_err_pct']:.1f}%)", flush=True)
        bp_results[mode] = {"vol": r_va, "vol_audit": aud_va, "perim": r_pa, "perim_audit": aud_pa}

    # Plot Bent Pipe smooth_m2 (a) Volume + (b) Contact Area with clean zooms!
    fig = plt.figure(figsize=(14.5, 8.2), dpi=220)
    gs = GridSpec(2, 4, width_ratios=[1.25, 1.0, 1.25, 1.0], wspace=0.18, hspace=0.18, left=0.06, right=0.98)
    ra = bp_results["smooth_m2"]["vol"]["final"]
    aa = bp_results["smooth_m2"]["vol_audit"]
    rb = bp_results["smooth_m2"]["perim"]["final"]
    ab = bp_results["smooth_m2"]["perim_audit"]

    ax_a = fig.add_subplot(gs[:, 0])
    draw_multiscale_design_on_ax(ax_a, ra["shape_params_6"], ra["theta"], 20, 60, linewidth=0.16)
    ax_a.set_xlabel(
        f"(a) Star-Free Geom-ResNet: Volume ($v_{{max}}=0.75$)\n"
        f"J={aa['pred_J']:.2f} (True {aa['true_J']:.2f}, err {aa['rel_err_J_pct']:.2f}%), $\\Gamma={aa['pred_Gamma']:.1f}$\n"
        f"1200-cell Med Err C00={aa['cell_c00_med_err_pct']:.2f}%, C11={aa['cell_c11_med_err_pct']:.2f}%",
        fontsize=9.0, labelpad=6,
    )
    draw_zoom_inset(ax_a, fig.add_subplot(gs[0, 1]), ra["shape_params_6"], ra["theta"], 20, 60, (8, 16), (48, 56))
    draw_zoom_inset(ax_a, fig.add_subplot(gs[1, 1]), ra["shape_params_6"], ra["theta"], 20, 60, (8, 16), (4, 12))

    ax_b = fig.add_subplot(gs[:, 2])
    draw_multiscale_design_on_ax(ax_b, rb["shape_params_6"], rb["theta"], 20, 60, linewidth=0.16)
    ax_b.set_xlabel(
        f"(b) Star-Free Geom-ResNet: Contact Area ($\\Gamma=75.69$)\n"
        f"J={ab['pred_J']:.2f} (True {ab['true_J']:.2f}, err {ab['rel_err_J_pct']:.2f}%), $\\Gamma$ err={ab['rel_err_Gamma_pct']:.3f}%\n"
        f"1200-cell Med Err C00={ab['cell_c00_med_err_pct']:.2f}%, C11={ab['cell_c11_med_err_pct']:.2f}%",
        fontsize=9.0, labelpad=6,
    )
    draw_zoom_inset(ax_b, fig.add_subplot(gs[0, 3]), rb["shape_params_6"], rb["theta"], 20, 60, (8, 16), (48, 56))
    draw_zoom_inset(ax_b, fig.add_subplot(gs[1, 3]), rb["shape_params_6"], rb["theta"], 20, 60, (8, 16), (4, 12))

    fig.suptitle("Zero-Bottleneck Geom-ResNet Optimization: Bent Pipe (Star-Free Smooth Family $m_{eff}=2$)", fontsize=12.5)
    fig.savefig(os.path.join(fig_dir, "fig_geom_resnet_bent_pipe.png"), bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    solver_bp.close()

    # =========================================================================
    # 4. Section 3.4 & 3.5 Diffuser (Monotonic Star-Free Pareto + full_6d comparison + 300x300 Stokes)
    # =========================================================================
    print("\n=== Step 4: Sections 3.4 & 3.5 Diffuser (Warm-Started Monotonic Star-Free Pareto + full_6d) ===", flush=True)
    mesh_d = Q2Q1Mesh(15, 15, BoundingBox(0.0, 0.0, 2.0, 2.0))
    solver_d = FastFluidSolver(mesh_d, FluidProblem.DIFFUSER, char_vel=1.0, viscosity=1.0)

    gamma_targets = [50.0, 55.0, 60.0, 65.0, 70.0, 75.0, 80.0]
    pareto_smooth = {}
    prev_sd = None
    for idx_g, g_tgt in enumerate(gamma_targets):
        cfg_d = DirectOptConfig(
            mode="smooth_m2",
            num_epochs=301 if idx_g == 0 else 251,
            lr=4e-3 if idx_g == 0 else 2e-3,
            alpha0=1.0 if idx_g == 0 else 3.0,
            del_alpha=0.12,
            constraint_type=ConstraintType.PERIMETER,
            desired_perimeter=g_tgt,
            sym_x_axis=True, sym_y_axis=False, max_radius=750.0, min_radius=15.0,
            nn_seed=77,
            snapshot_epochs=[0, 20, 100, 250] if g_tgt == 60.0 else [250],
            re_init_j0_epoch=20 if idx_g == 0 else None,
            print_every=999,
            init_state_dict=prev_sd,
        )
        r = run_direct_geom_optimization(solver_d, ens, cfg_d)
        prev_sd = r["state_dict"]
        pareto_smooth[g_tgt] = r
        f = r["final"]
        print(f"  Diffuser [smooth_m2] Gamma={g_tgt:2.0f}: J={f['dissipated_power']:7.3f}, ach_G={f['contact_area']:6.2f}, fluid_vf={f['fluid_vol_frac']:.4f}", flush=True)

    # Also run standalone fresh Gamma=60 convergence for smooth_m2 (for Fig. 13 style 0->300 epoch trajectory!)
    cfg_d60_fresh = DirectOptConfig(
        mode="smooth_m2", num_epochs=301, lr=4e-3, alpha0=1.0, del_alpha=0.12,
        constraint_type=ConstraintType.PERIMETER, desired_perimeter=60.0,
        sym_x_axis=True, sym_y_axis=False, max_radius=750.0, min_radius=15.0,
        nn_seed=77, snapshot_epochs=[0, 20, 100, 300], print_every=150,
    )
    res_d60_fresh = run_direct_geom_optimization(solver_d, ens, cfg_d60_fresh)

    # Audit smooth_m2 at Gamma = 50, 60, 80 AND full_6d at Gamma = 50, 60
    aud_d50_sm = full_cell_by_cell_audit(solver_d, pareto_smooth[50.0]["final"])
    aud_d60_sm = full_cell_by_cell_audit(solver_d, pareto_smooth[60.0]["final"])
    aud_d80_sm = full_cell_by_cell_audit(solver_d, pareto_smooth[80.0]["final"])

    print(f"  Audit Diffuser smooth_m2 G=50: J={aud_d50_sm['pred_J']:.3f} vs True {aud_d50_sm['true_J']:.3f} ({aud_d50_sm['rel_err_J_pct']:.2f}%) | "
          f"G err={aud_d50_sm['rel_err_Gamma_pct']:.3f}% | 225-cell C00 Med={aud_d50_sm['cell_c00_med_err_pct']:.2f}% (P90={aud_d50_sm['cell_c00_p90_err_pct']:.1f}%), "
          f"C11 Med={aud_d50_sm['cell_c11_med_err_pct']:.2f}% (P90={aud_d50_sm['cell_c11_p90_err_pct']:.1f}%)", flush=True)
    print(f"  Audit Diffuser smooth_m2 G=60: J={aud_d60_sm['pred_J']:.3f} vs True {aud_d60_sm['true_J']:.3f} ({aud_d60_sm['rel_err_J_pct']:.2f}%) | "
          f"G err={aud_d60_sm['rel_err_Gamma_pct']:.3f}% | 225-cell C00 Med={aud_d60_sm['cell_c00_med_err_pct']:.2f}% (P90={aud_d60_sm['cell_c00_p90_err_pct']:.1f}%), "
          f"C11 Med={aud_d60_sm['cell_c11_med_err_pct']:.2f}% (P90={aud_d60_sm['cell_c11_p90_err_pct']:.1f}%)", flush=True)
    print(f"  Audit Diffuser smooth_m2 G=80: J={aud_d80_sm['pred_J']:.3f} vs True {aud_d80_sm['true_J']:.3f} ({aud_d80_sm['rel_err_J_pct']:.2f}%) | "
          f"G err={aud_d80_sm['rel_err_Gamma_pct']:.3f}% | 225-cell C00 Med={aud_d80_sm['cell_c00_med_err_pct']:.2f}% (P90={aud_d80_sm['cell_c00_p90_err_pct']:.1f}%), "
          f"C11 Med={aud_d80_sm['cell_c11_med_err_pct']:.2f}% (P90={aud_d80_sm['cell_c11_p90_err_pct']:.1f}%)", flush=True)

    # Full-6D diffuser at Gamma=60 for direct comparison
    cfg_d60_6d = DirectOptConfig(
        mode="full_6d", num_epochs=301, lr=4e-3, alpha0=1.0, del_alpha=0.12,
        constraint_type=ConstraintType.PERIMETER, desired_perimeter=60.0,
        sym_x_axis=True, sym_y_axis=False, max_radius=750.0, min_radius=15.0,
        nn_seed=77, snapshot_epochs=[300], print_every=150,
    )
    res_d60_6d = run_direct_geom_optimization(solver_d, ens, cfg_d60_6d)
    aud_d60_6d = full_cell_by_cell_audit(solver_d, res_d60_6d["final"])
    print(f"  Audit Diffuser full_6d   G=60: J={aud_d60_6d['pred_J']:.3f} vs True {aud_d60_6d['true_J']:.3f} ({aud_d60_6d['rel_err_J_pct']:.2f}%) | "
          f"G err={aud_d60_6d['rel_err_Gamma_pct']:.3f}% | 225-cell C00 Med={aud_d60_6d['cell_c00_med_err_pct']:.2f}% (P90={aud_d60_6d['cell_c00_p90_err_pct']:.1f}%), "
          f"C11 Med={aud_d60_6d['cell_c11_med_err_pct']:.2f}% (P90={aud_d60_6d['cell_c11_p90_err_pct']:.1f}%)", flush=True)

    # Plot Diffuser Monotonic Star-Free Pareto Front (Fig. 14 style)
    g_vals = [pareto_smooth[g]["final"]["contact_area"] for g in gamma_targets]
    j_vals = [pareto_smooth[g]["final"]["dissipated_power"] for g in gamma_targets]
    fig = plt.figure(figsize=(11.5, 7.2), dpi=220)
    gs = GridSpec(2, 4, height_ratios=[1.6, 1.0], hspace=0.30, wspace=0.18)
    ax_p = fig.add_subplot(gs[0, :])
    ax_p.plot(g_vals, j_vals, "o-", color="#1a7f37", lw=2.2, markersize=7.5, label="Geom-ResNet Star-Free ($m_{eff}=2$)")
    for ga, pa in zip(g_vals, j_vals):
        ax_p.annotate(f"({ga:.1f}, {pa:.2f})", (ga, pa), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8.5)
    # Reference paper Fig. 14 anchor points (50->22.13, ~60->25.5, ~70->32.5, ~80->39.0)
    ax_p.plot([50, 60, 70, 80], [22.13, 25.5, 32.5, 39.0], "s--", color="#dd6b20", alpha=0.75, lw=1.6, label="Paper Fig. 14 Reference (approx.)")
    ax_p.set_xlabel("Contact Area ($\\Gamma$)", fontsize=11.5)
    ax_p.set_ylabel("Dissipated Power ($J$)", fontsize=11.5)
    ax_p.set_title("Zero-Bottleneck Geom-ResNet Pareto Front (Star-Free Smooth Family $m_{eff}=2$, Diffuser $15\\times 15$)", fontsize=11)
    ax_p.grid(True, alpha=0.3)
    ax_p.legend(fontsize=9.5, loc="upper left")
    for idx, gs_t in enumerate([50.0, 60.0, 70.0, 80.0]):
        ax_i = fig.add_subplot(gs[1, idx])
        fin = pareto_smooth[gs_t]["final"]
        draw_multiscale_design_on_ax(ax_i, fin["shape_params_6"], fin["theta"], 15, 15, linewidth=0.22)
        ax_i.set_title(f"$\\Gamma_{{\\min}}={gs_t:.0f}$\n$J={fin['dissipated_power']:.2f}$, $\\Gamma={fin['contact_area']:.1f}$", fontsize=9)
    fig.savefig(os.path.join(fig_dir, "fig_geom_resnet_diffuser_pareto.png"), bbox_inches="tight")
    plt.close(fig)

    # Full-scale 300x300 explicit Stokes validation for smooth_m2 Gamma=60
    fin_d60 = pareto_smooth[60.0]["final"]
    S_hom = torch.tensor(fin_d60["S"], dtype=torch.float64)
    _, _, U_hom = solver_d.get_nodal_velocity_magnitude(S_hom)
    u_nod = S_hom[: mesh_d.num_velocity_dofs].numpy()
    el_vel = u_nod[mesh_d.edof_mat_velocity]
    max_vel_hom_el = float(np.max(np.sqrt(np.mean(el_vel[:, 0::2], axis=1) ** 2 + np.mean(el_vel[:, 1::2], axis=1) ** 2)))

    fs = run_fullscale_diffuser_stokes(
        fin_d60["shape_params_6"], fin_d60["theta"],
        macro_nelx=15, macro_nely=15, sub_res=20, lx=2.0, ly=2.0, char_vel=1.0, zeta_solid=1e7,
    )
    print(f"  Diffuser smooth_m2 G=60 Full-Scale 300x300: max|u|={fs['max_velocity']:.3f} (interior {float(np.max(fs['U_mag'][:,:-2])):.3f}) | "
          f"Homog elem-avg max|u|={max_vel_hom_el:.3f} (nodal {float(np.max(U_hom)):.3f})", flush=True)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=220)
    vmax_p = max(fs["max_velocity"], float(np.max(U_hom)))
    im0 = axes[0].imshow(fs["U_mag"], origin="lower", extent=[0, 2, 0, 2], cmap="jet", vmin=0, vmax=vmax_p, interpolation="bilinear")
    axes[0].contour(np.linspace(0, 2, fs["nx"]), np.linspace(0, 2, fs["ny"]), fs["fluid_mask"], levels=[0.5], colors="white", linewidths=0.45, alpha=0.8)
    axes[0].set_title(f"(a) Full-Scale Explicit Stokes (300×300, Star-Free)\nMax |u| = {fs['max_velocity']:.2f}", fontsize=10)
    axes[0].set_xticks([]); axes[0].set_yticks([])
    plt.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04, label="Velocity Magnitude")

    im1 = axes[1].imshow(U_hom, origin="lower", extent=[0, 2, 0, 2], cmap="jet", vmin=0, vmax=vmax_p, interpolation="bilinear")
    axes[1].set_title(f"(b) Homogenized Q2-Q1 (Geom-ResNet)\nMax |u| = {float(np.max(U_hom)):.2f} (elem-avg: {max_vel_hom_el:.2f})", fontsize=10)
    axes[1].set_xticks([]); axes[1].set_yticks([])
    plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04, label="Velocity Magnitude")
    fig.suptitle("Zero-Bottleneck Geom-ResNet Diffuser Velocity Comparison ($\\Gamma_{\\min}=60$, Star-Free Smooth Design)", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig_geom_resnet_diffuser_velocity.png"), bbox_inches="tight")
    plt.close(fig)
    solver_d.close()

    # =========================================================================
    # 5. Section 3.7 Bifurcated Pipe (smooth_m2 Star-Free Manufacturable + full_6d)
    # =========================================================================
    print("\n=== Step 5: Section 3.7 Bifurcated Pipe (Zero-Bottleneck GeomResNet) ===", flush=True)
    mesh_bf = Q2Q1Mesh(16, 16, BoundingBox(0.0, 0.0, 2.0, 2.0))
    solver_bf = FastFluidSolver(mesh_bf, FluidProblem.BIFFURCATED_PIPE, char_vel=1.0, viscosity=1.0)
    bf_results = {}
    for mode in ["smooth_m2", "full_6d"]:
        cfg_bf = DirectOptConfig(
            mode=mode, num_epochs=351, lr=4e-3, alpha0=0.5, del_alpha=0.05,
            constraint_type=ConstraintType.PERIMETER, desired_perimeter=70.0,
            sym_x_axis=False, sym_y_axis=False, max_radius=750.0, min_radius=15.0,
            snapshot_epochs=[350], print_every=150,
        )
        r_bf = run_direct_geom_optimization(solver_bf, ens, cfg_bf)
        aud_bf = full_cell_by_cell_audit(solver_bf, r_bf["final"])
        print(f"  Bifurcated [{mode:9s}]: J={aud_bf['pred_J']:.3f} vs True {aud_bf['true_J']:.3f} ({aud_bf['rel_err_J_pct']:.2f}%) | "
              f"G={aud_bf['pred_Gamma']:.2f} vs True {aud_bf['true_Gamma']:.2f} ({aud_bf['rel_err_Gamma_pct']:.3f}%) | "
              f"256-cell C00 Med={aud_bf['cell_c00_med_err_pct']:.2f}% (P90={aud_bf['cell_c00_p90_err_pct']:.1f}%), "
              f"C11 Med={aud_bf['cell_c11_med_err_pct']:.2f}% (P90={aud_bf['cell_c11_p90_err_pct']:.1f}%)", flush=True)
        bf_results[mode] = {"res": r_bf, "audit": aud_bf}

    fin_bf = bf_results["smooth_m2"]["res"]["final"]
    aud_bf_sm = bf_results["smooth_m2"]["audit"]
    _, _, U_bf = solver_bf.get_nodal_velocity_magnitude(torch.tensor(fin_bf["S"], dtype=torch.float64))
    mstr_bf = ss.SuperShapes.from_6params(fin_bf["shape_params_6"])
    polys_bf, _ = ss.super_shape_to_shapely_polygon(mstr_bf, prune_out_intersecting_shapes=False)
    true_a_bf = ss.compute_shapely_polygon_area(polys_bf) / 4.0
    true_p_bf = ss.compute_shapely_polygon_perimeter(polys_bf) / 4.0
    kept_bf = true_a_bf >= 0.03
    post_g_bf = float(np.sum(mesh_bf.elem_dx * 2.0 * true_p_bf[kept_bf]))

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.6), dpi=220)
    im = axes[0].imshow(U_bf, origin="lower", extent=[0, 2, 0, 2], cmap="jet", interpolation="bilinear")
    axes[0].set_title("(a) Velocity Field (1:1 bottom, 3:1 top)", fontsize=10)
    axes[0].set_xticks([]); axes[0].set_yticks([])
    plt.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04, label="|u|")

    draw_multiscale_design_on_ax(axes[1], fin_bf["shape_params_6"], fin_bf["theta"], 16, 16, linewidth=0.25)
    axes[1].set_title(
        f"(b) Star-Free Geom-ResNet ($\\Gamma_{{\\min}}=70$)\n"
        f"J={aud_bf_sm['pred_J']:.2f} (True {aud_bf_sm['true_J']:.2f}, err {aud_bf_sm['rel_err_J_pct']:.2f}%), "
        f"Med C err={aud_bf_sm['cell_c00_med_err_pct']:.2f}%",
        fontsize=9.0,
    )
    draw_multiscale_design_on_ax(axes[2], fin_bf["shape_params_6"], fin_bf["theta"], 16, 16,
                                 solid_vf_per_elem=true_a_bf, min_vf_threshold=0.03, linewidth=0.30)
    axes[2].set_title(f"(c) 3D-Printable ($v_s \\geq 0.03$, Star-Free)\n{int(kept_bf.sum())}/256 smooth pillars, True $\\Gamma={post_g_bf:.1f}$", fontsize=9.0)
    fig.suptitle("Zero-Bottleneck Geom-ResNet Bifurcated Pipe (Star-Free Smooth Family $m_{eff}=2$)", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig_geom_resnet_bifurcated.png"), bbox_inches="tight")
    plt.close(fig)
    solver_bf.close()

    # =========================================================================
    # 6. Grand 3-Way Surrogate Scorecard Figure
    # =========================================================================
    with open(os.path.join(res_dir, "surrogate_enhancement_results.json"), "r") as f:
        s_enh = json.load(f)["unseen_100z_comparison"]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=220)
    # Left: Unseen Surrogate Error (Median & P90) across 3 architectures
    models_lbl = ["Baseline\n2D VAE\n(Paper)", "Calibrated\n2D VAE\n(On-Manifold)", "Zero-Bottleneck\nGeom-ResNet\n(3-Ensemble)"]
    c00_m = [s_enh["baseline_2d_vae"]["c00_med_pct"], s_enh["calibrated_2d_vae"]["c00_med_pct"], heldout_stats["c00_med_pct"]]
    c00_p = [s_enh["baseline_2d_vae"]["c00_p90_pct"], s_enh["calibrated_2d_vae"]["c00_p90_pct"], heldout_stats["c00_p90_pct"]]
    vf_m = [s_enh["baseline_2d_vae"]["vf_med_pct"], s_enh["calibrated_2d_vae"]["vf_med_pct"], heldout_stats["vf_med_pct"]]
    x = np.arange(3)
    w = 0.25
    b1 = axes[0].bar(x - w, c00_m, w, label="$C_{00}$ Median Err (%)", color="#2b6cb0")
    b2 = axes[0].bar(x, c00_p, w, label="$C_{00}$ P90 Tail Err (%)", color="#dd6b20")
    b3 = axes[0].bar(x + w, vf_m, w, label="Area $v_f$ Median Err (%)", color="#1a7f37")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.6, f"{h:.2f}" if h < 1 else f"{h:.1f}", ha="center", fontsize=8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(models_lbl, fontsize=9.5)
    axes[0].set_ylabel("Unseen Relative Error (%)", fontsize=10.5)
    axes[0].set_title("(a) Surrogate Generalization Accuracy (Unseen Shapes / Latent Pts)", fontsize=10.5)
    axes[0].grid(True, axis="y", alpha=0.25)
    axes[0].legend(fontsize=8.8)

    # Right: Cell-by-Cell Audit across Optimized Devices (Geom-ResNet smooth_m2)
    devs = ["BentPipe\nVol=0.75\n(1200 cells)", "BentPipe\n$\\Gamma$=75.69\n(1200 cells)", "Diffuser\n$\\Gamma$=60\n(225 cells)", "Diffuser\n$\\Gamma$=80\n(225 cells)", "Bifurcated\n$\\Gamma$=70\n(256 cells)"]
    auds = [bp_results["smooth_m2"]["vol_audit"], bp_results["smooth_m2"]["perim_audit"], aud_d60_sm, aud_d80_sm, aud_bf_sm]
    x2 = np.arange(len(devs))
    w2 = 0.26
    axes[1].bar(x2 - w2, [a["cell_c00_med_err_pct"] for a in auds], w2, label="Cell $C_{00}$ Med Err (%)", color="#2b6cb0")
    axes[1].bar(x2, [a["cell_c00_p90_err_pct"] for a in auds], w2, label="Cell $C_{00}$ P90 Err (%)", color="#dd6b20")
    axes[1].bar(x2 + w2, [a["rel_err_J_pct"] for a in auds], w2, label="Macro $J$ Err (%)", color="#1a7f37")
    for i, a in enumerate(auds):
        axes[1].text(i - w2, a["cell_c00_med_err_pct"] + 0.15, f"{a['cell_c00_med_err_pct']:.1f}", ha="center", fontsize=7.5)
        axes[1].text(i, a["cell_c00_p90_err_pct"] + 0.15, f"{a['cell_c00_p90_err_pct']:.1f}", ha="center", fontsize=7.5)
        axes[1].text(i + w2, a["rel_err_J_pct"] + 0.15, f"{a['rel_err_J_pct']:.2f}", ha="center", fontsize=7.5)
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(devs, fontsize=8.5)
    axes[1].set_ylabel("Error vs. True $150\\times 150$ Homogenization (%)", fontsize=10.5)
    axes[1].set_title("(b) Geom-ResNet Cell-by-Cell & Macro Audit on Final Designs", fontsize=10.5)
    axes[1].grid(True, axis="y", alpha=0.25)
    axes[1].legend(fontsize=8.5)

    fig.suptitle("Grand 3-Way Surrogate Accuracy Comparison & Zero-Bottleneck Geom-ResNet Audit", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig_surrogate_3way_audit.png"), bbox_inches="tight")
    plt.close(fig)

    out_summary = {
        "heldout_1000_geom_resnet_ensemble": heldout_stats,
        "prod_train_sec": float(prod_train_sec),
        "fd_gradient_check": grad_errs,
        "sec3_1_direct_ideal": ideal_direct,
        "sec3_2_bent_pipe_direct": sec32_res,
        "sec3_3_bent_pipe": {
            m: {"vol_audit": bp_results[m]["vol_audit"], "perim_audit": bp_results[m]["perim_audit"]}
            for m in ["smooth_m2", "full_6d"]
        },
        "sec3_4_3_5_diffuser": {
            "pareto_smooth_m2": [
                {"target": g, "achieved": pareto_smooth[g]["final"]["contact_area"],
                 "J": pareto_smooth[g]["final"]["dissipated_power"],
                 "fluid_vf": pareto_smooth[g]["final"]["fluid_vol_frac"]}
                for g in gamma_targets
            ],
            "audit_smooth_m2_gamma50": aud_d50_sm,
            "audit_smooth_m2_gamma60": aud_d60_sm,
            "audit_smooth_m2_gamma80": aud_d80_sm,
            "audit_full_6d_gamma60": aud_d60_6d,
            "fullscale_300x300_smooth_gamma60": {
                "fullscale_max_vel": fs["max_velocity"],
                "fullscale_interior_max_vel": float(np.max(fs["U_mag"][:, :-2])),
                "homog_elem_avg_max_vel": max_vel_hom_el,
                "homog_nodal_max_vel": float(np.max(U_hom)),
            },
        },
        "sec3_7_bifurcated": {
            m: bf_results[m]["audit"] for m in ["smooth_m2", "full_6d"]
        },
    }
    with open(os.path.join(res_dir, "geom_resnet_benchmarks_summary.json"), "w") as f:
        json.dump(out_summary, f, indent=2)
    print("\nALL ZERO-BOTTLENECK GEOM-RESNET BENCHMARKS COMPLETED & SAVED!", flush=True)


if __name__ == "__main__":
    main()
