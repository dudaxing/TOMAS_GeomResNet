"""Step 9: Train & Validate the Enhanced Physics-Consistent TOMAS Surrogate (Calibrated2DVAE).

Pipeline:
1. Train a physics- & anisotropy-guided 2D Base VAE on dataset_7000.npz.
2. Freeze the 2D shape manifold D_shape(z) and evaluate EXACT 150x150 MKL PARDISO homogenization
   + exact Shapely geometry on a dense 55x55 = 3,025-point grid over [-3, 3]^2.
3. Train the Residual SiLU + Fourier-encoded CalibratedPropertyDecoder D_prop(z) on these exact
   on-manifold ground truths (eliminating the 6D->2D Jensen's inequality discrepancy).
4. Rigorously validate on 100 completely UNSEEN off-grid random latent points using exact
   150x150 homogenization and compare head-to-head against:
   - Baseline 2D VAE (original paper architecture)
   - Physics-Informed 6D Geom-ResNet forward surrogate
5. Generate publication-quality surrogate diagnostic & enhancement comparison figure
   (fig_surrogate_enhancement_analysis.png) plus updated Fig. 7 & Table 1!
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
from scipy.spatial import cKDTree

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from tomas import supershape as ss
from tomas.homogenizer import homogenize_batch_parallel, FastFluidHomogenizer
from tomas.vae_model import (
    DEFAULT_NORM_TYPES,
    NormalizationType,
    VAEField,
    normalize_dataset,
    renormalize_output,
    load_vae_bundle,
)
from tomas.enhanced_surrogate import (
    train_physics_guided_base_vae,
    train_calibrated_property_head,
    Calibrated2DVAE,
    save_calibrated_vae_bundle,
    extract_geometry_features,
    ResNetMLP,
)


def normalize_props_with_bounds(props_raw: np.ndarray, max_f: np.ndarray, min_f: np.ndarray) -> np.ndarray:
    """Normalize (N, 4) = [c00, c11, perim, area] into [0, 1] using [6:10] bounds."""
    out = np.zeros_like(props_raw, dtype=np.float64)
    # c00, c11 log10
    for j in (0, 1):
        lv = np.log10(np.maximum(props_raw[:, j], 1e-12))
        out[:, j] = (lv - min_f[6 + j]) / (max_f[6 + j] - min_f[6 + j])
    # perim, area linear
    for j in (2, 3):
        out[:, j] = (props_raw[:, j] - min_f[6 + j]) / (max_f[6 + j] - min_f[6 + j])
    return np.clip(out, 1e-6, 1.0 - 1e-6)


def eval_surrogate_on_z(model, max_feat, min_feat, z_pts: np.ndarray):
    """Evaluate any 2D VAE decoder (baseline or calibrated) against TRUE 150x150 homogenization."""
    with torch.no_grad():
        dec = model.decoder(torch.tensor(z_pts, dtype=torch.float64))
        ren = renormalize_output(dec, max_feat, min_feat, DEFAULT_NORM_TYPES).numpy()

    mstrs = ss.SuperShapes.from_6params(ren[:, :6])
    polys, _ = ss.super_shape_to_shapely_polygon(mstrs, prune_out_intersecting_shapes=False)
    true_vf = ss.compute_shapely_polygon_area(polys) / 4.0
    true_per = ss.compute_shapely_polygon_perimeter(polys) / 4.0
    imgs = ss.project_shapely_polygons_to_density(polys, 150, 150, True)
    c00_t, c11_t, _, _ = homogenize_batch_parallel(
        imgs, 150, 150, num_workers=16, threads_per_worker=1, mtype=-2, chunk_size=10
    )

    err_c00 = 100.0 * np.abs(ren[:, 6] - c00_t) / np.maximum(c00_t, 1e-12)
    err_c11 = 100.0 * np.abs(ren[:, 7] - c11_t) / np.maximum(c11_t, 1e-12)
    err_vf = 100.0 * np.abs(ren[:, 9] - true_vf) / np.maximum(true_vf, 1e-12)
    err_per = 100.0 * np.abs(ren[:, 8] - true_per) / np.maximum(true_per, 1e-12)

    r2_c00 = 1.0 - np.sum((np.log10(ren[:, 6]) - np.log10(c00_t)) ** 2) / np.sum(
        (np.log10(c00_t) - np.mean(np.log10(c00_t))) ** 2
    )
    r2_c11 = 1.0 - np.sum((np.log10(ren[:, 7]) - np.log10(c11_t)) ** 2) / np.sum(
        (np.log10(c11_t) - np.mean(np.log10(c11_t))) ** 2
    )

    return {
        "pred": ren,
        "true_c00": c00_t,
        "true_c11": c11_t,
        "true_vf": true_vf,
        "true_perim": true_per,
        "err_c00": err_c00,
        "err_c11": err_c11,
        "err_vf": err_vf,
        "err_perim": err_per,
        "summary": {
            "c00_med_pct": float(np.median(err_c00)),
            "c00_p90_pct": float(np.percentile(err_c00, 90)),
            "c00_mean_pct": float(np.mean(err_c00)),
            "c11_med_pct": float(np.median(err_c11)),
            "c11_p90_pct": float(np.percentile(err_c11, 90)),
            "c11_mean_pct": float(np.mean(err_c11)),
            "vf_med_pct": float(np.median(err_vf)),
            "vf_p90_pct": float(np.percentile(err_vf, 90)),
            "perim_med_pct": float(np.median(err_per)),
            "perim_p90_pct": float(np.percentile(err_per, 90)),
            "r2_log_c00": float(r2_c00),
            "r2_log_c11": float(r2_c11),
        },
    }


def main():
    data_dir = os.path.join(REPO_ROOT, "data")
    res_dir = os.path.join(REPO_ROOT, "results")
    fig_dir = os.path.join(REPO_ROOT, "figures")
    os.makedirs(res_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    ds = np.load(os.path.join(data_dir, "dataset_7000.npz"))
    raw_mat = np.hstack([
        ds["shape_params"],
        ds["c00"][:, None],
        ds["c11"][:, None],
        ds["norm_perim"][:, None],
        ds["norm_area"][:, None],
    ])
    norm_data, max_feat, min_feat = normalize_dataset(torch.tensor(raw_mat, dtype=torch.float64), DEFAULT_NORM_TYPES)

    t_total0 = time.time()

    # 1. Train physics- & anisotropy-guided 2D Base VAE
    print("=== Step 1: Training Physics- & Anisotropy-Guided 2D Base VAE ===", flush=True)
    t0 = time.time()
    base_vae = train_physics_guided_base_vae(
        norm_data,
        kl_factor=3e-7,
        minibatch_epochs=1800,
        batch_size=512,
        lr_mb=3e-3,
        polish_epochs=400,
        lr_polish=5e-4,
        seed=1234,
    )
    t_base = time.time() - t0
    with torch.no_grad():
        z_enc = base_vae.encoder(norm_data).numpy()
    print(f"Base VAE finished in {t_base:.1f}s | z1=[{z_enc[:,0].min():.2f},{z_enc[:,0].max():.2f}] (std={z_enc[:,0].std():.2f}), "
          f"z2=[{z_enc[:,1].min():.2f},{z_enc[:,1].max():.2f}] (std={z_enc[:,1].std():.2f})", flush=True)

    # 2. Sample dense 55x55 = 3,025 grid over [-3, 3]^2 and compute EXACT 150x150 homogenization!
    print("\n=== Step 2: On-Manifold Exact 150x150 Homogenization Calibration Grid (55x55 = 3,025 pts) ===", flush=True)
    t1 = time.time()
    g1d = np.linspace(-3.0, 3.0, 55)
    Z1, Z2 = np.meshgrid(g1d, g1d)
    z_grid = np.column_stack([Z1.ravel(), Z2.ravel()])

    with torch.no_grad():
        dec_grid = base_vae.decoder(torch.tensor(z_grid, dtype=torch.float64))
        ren_grid = renormalize_output(dec_grid, max_feat, min_feat, DEFAULT_NORM_TYPES).numpy()

    mstr_grid = ss.SuperShapes.from_6params(ren_grid[:, :6])
    polys_grid, _ = ss.super_shape_to_shapely_polygon(mstr_grid, prune_out_intersecting_shapes=False)
    true_area_grid = ss.compute_shapely_polygon_area(polys_grid) / 4.0
    true_perim_grid = ss.compute_shapely_polygon_perimeter(polys_grid) / 4.0
    imgs_grid = ss.project_shapely_polygons_to_density(polys_grid, 150, 150, flip_inside_out=True)

    last_p = [0]
    def on_prog(done, total):
        if done - last_p[0] >= 500 or done == total:
            print(f"  Calibrating {done:4d}/{total} ({100*done/total:5.1f}%) elapsed={time.time()-t1:.1f}s", flush=True)
            last_p[0] = done

    c00_grid, c11_grid, _, _ = homogenize_batch_parallel(
        imgs_grid, 150, 150, num_workers=16, threads_per_worker=1, mtype=-2, chunk_size=40, progress_callback=on_prog
    )
    t_cal_hom = time.time() - t1
    print(f"On-manifold 3,025-pt 150x150 homogenization finished in {t_cal_hom:.1f}s.", flush=True)

    # Expand normalization bounds [6:10] slightly if needed so sigmoid never clips calibration values
    max_f_np = max_feat.numpy().copy()
    min_f_np = min_feat.numpy().copy()
    for j, arr in enumerate([np.log10(np.maximum(c00_grid, 1e-12)), np.log10(np.maximum(c11_grid, 1e-12))]):
        span = max(max_f_np[6 + j], arr.max()) - min(min_f_np[6 + j], arr.min())
        max_f_np[6 + j] = max(max_f_np[6 + j], arr.max()) + 0.02 * span
        min_f_np[6 + j] = min(min_f_np[6 + j], arr.min()) - 0.02 * span
    for j, arr in enumerate([true_perim_grid, true_area_grid]):
        span = max(max_f_np[8 + j], arr.max()) - min(min_f_np[8 + j], arr.min())
        max_f_np[8 + j] = max(max_f_np[8 + j], arr.max()) + 0.02 * span
        min_f_np[8 + j] = min(min_f_np[8 + j], arr.min()) - 0.02 * span

    props_raw_grid = np.column_stack([c00_grid, c11_grid, true_perim_grid, true_area_grid])
    props_norm_grid = normalize_props_with_bounds(props_raw_grid, max_f_np, min_f_np)

    # 3. Train CalibratedPropertyDecoder on exact on-manifold ground truths
    print("\n=== Step 3: Training Calibrated Residual SiLU Property Decoder ===", flush=True)
    t2 = time.time()
    prop_head = train_calibrated_property_head(
        z_grid, props_norm_grid, hidden=256, num_blocks=4, num_freqs=6, epochs=2000, lr=2e-3, seed=42
    )
    t_head = time.time() - t2
    print(f"CalibratedPropertyDecoder finished in {t_head:.1f}s.", flush=True)

    max_feat_cal = torch.tensor(max_f_np, dtype=torch.float64)
    min_feat_cal = torch.tensor(min_f_np, dtype=torch.float64)
    cal_vae = Calibrated2DVAE(base_vae, prop_head)
    cal_vae.eval()

    cal_path = os.path.join(data_dir, "vae_bundle_calibrated.pt")
    save_calibrated_vae_bundle(
        cal_path,
        cal_vae,
        max_feat_cal,
        min_feat_cal,
        meta={
            "base_vae_sec": t_base,
            "cal_homog_sec": t_cal_hom,
            "cal_head_sec": t_head,
            "cal_grid_n": int(len(z_grid)),
        },
    )
    print(f"Saved calibrated surrogate to {cal_path}.", flush=True)

    # 4. Head-to-head unseen 100-point random latent validation (TRUE 150x150 homogenization!)
    print("\n=== Step 4: Unseen 100-Point Off-Grid Validation (Baseline 2D VAE vs Calibrated 2D VAE) ===", flush=True)
    rng = np.random.default_rng(2025)
    z_val = np.clip(rng.normal(0.0, 1.0, (100, 2)), -2.5, 2.5)

    base_orig_vae, b_mx, b_mn = load_vae_bundle(os.path.join(data_dir, "vae_bundle.pt"))
    eval_orig = eval_surrogate_on_z(base_orig_vae, b_mx, b_mn, z_val)
    eval_uncal_new = eval_surrogate_on_z(base_vae, max_feat, min_feat, z_val)
    eval_cal = eval_surrogate_on_z(cal_vae, max_feat_cal, min_feat_cal, z_val)

    print(f"  Original Paper 2D VAE : C00 med={eval_orig['summary']['c00_med_pct']:.2f}% (P90={eval_orig['summary']['c00_p90_pct']:.1f}%, R2={eval_orig['summary']['r2_log_c00']:.4f}), "
          f"C11 med={eval_orig['summary']['c11_med_pct']:.2f}% (P90={eval_orig['summary']['c11_p90_pct']:.1f}%), "
          f"vf med={eval_orig['summary']['vf_med_pct']:.2f}%, perim med={eval_orig['summary']['perim_med_pct']:.2f}%")
    print(f"  Guided Base 2D VAE    : C00 med={eval_uncal_new['summary']['c00_med_pct']:.2f}% (P90={eval_uncal_new['summary']['c00_p90_pct']:.1f}%, R2={eval_uncal_new['summary']['r2_log_c00']:.4f}), "
          f"C11 med={eval_uncal_new['summary']['c11_med_pct']:.2f}% (P90={eval_uncal_new['summary']['c11_p90_pct']:.1f}%), "
          f"vf med={eval_uncal_new['summary']['vf_med_pct']:.2f}%, perim med={eval_uncal_new['summary']['perim_med_pct']:.2f}%")
    print(f"  CALIBRATED 2D VAE     : C00 med={eval_cal['summary']['c00_med_pct']:.2f}% (P90={eval_cal['summary']['c00_p90_pct']:.1f}%, R2={eval_cal['summary']['r2_log_c00']:.4f}), "
          f"C11 med={eval_cal['summary']['c11_med_pct']:.2f}% (P90={eval_cal['summary']['c11_p90_pct']:.1f}%), "
          f"vf med={eval_cal['summary']['vf_med_pct']:.2f}%, perim med={eval_cal['summary']['perim_med_pct']:.2f}%", flush=True)

    # Check Section 3.1 ideal microstructure on Calibrated 2D VAE!
    g200 = np.linspace(-3.0, 3.0, 200)
    Z1f, Z2f = np.meshgrid(g200, g200)
    zf_t = torch.tensor(np.column_stack([Z1f.ravel(), Z2f.ravel()]), dtype=torch.float64)
    with torch.no_grad():
        ren200 = renormalize_output(cal_vae.decoder(zf_t), max_feat_cal, min_feat_cal, DEFAULT_NORM_TYPES).numpy()
    m25 = np.abs(ren200[:, 9] - 0.25) <= 0.001
    print(f"\nSection 3.1 check on Calibrated 2D VAE: {m25.sum()} points with vf in 0.25 +/- 0.001.")
    if m25.sum() > 0:
        tr25 = ren200[m25, 6] + ren200[m25, 7]
        bi = np.where(m25)[0][np.argmax(tr25)]
        sp_best = ren200[bi, :6]
        hom = FastFluidHomogenizer(150, 150, mtype=-2)
        mb = ss.SuperShapes.from_6params(sp_best[None, :])
        pb, _ = ss.super_shape_to_shapely_polygon(mb, prune_out_intersecting_shapes=False)
        chb = hom.homogenize(ss.project_shapely_polygons_to_density(pb, 150, 150, True)[0])
        hom.close()
        print(f"  Best vf=0.25: pred C00={ren200[bi,6]:.5f}, C11={ren200[bi,7]:.5f}, tr={ren200[bi,6]+ren200[bi,7]:.5f}, vf={ren200[bi,9]:.4f}")
        print(f"  True 150x150: true C00={chb[0,0]:.5f}, C11={chb[1,1]:.5f}, tr={chb[0,0]+chb[1,1]:.5f}, true_vf={ss.compute_shapely_polygon_area(pb)[0]/4:.4f}")
        print(f"  params={np.round(sp_best, 4)}, 2*round(m)={2*np.round(sp_best[2]):.0f}", flush=True)

    # 5. Plot comprehensive 4-panel diagnostic & enhancement figure!
    with open(os.path.join(res_dir, "surrogate_diagnosis.json"), "r") as f:
        diag = json.load(f)

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.8), dpi=220)

    # (a) Sample Sufficiency Learning Curve
    ax = axes[0, 0]
    ns = [x["n_train"] for x in diag["sample_sufficiency_curve"]]
    raw_med = [x["raw_6d_resnet"]["c00_med_pct"] for x in diag["sample_sufficiency_curve"]]
    raw_p90 = [x["raw_6d_resnet"]["c00_p90_pct"] for x in diag["sample_sufficiency_curve"]]
    geo_med = [x["geom_resnet"]["c00_med_pct"] for x in diag["sample_sufficiency_curve"]]
    geo_p90 = [x["geom_resnet"]["c00_p90_pct"] for x in diag["sample_sufficiency_curve"]]
    ax.plot(ns, raw_med, "o-", color="#dd6b20", lw=2, label="Raw-6D ResNet (Median %)")
    ax.plot(ns, raw_p90, "o--", color="#dd6b20", lw=1.4, alpha=0.65, label="Raw-6D ResNet (P90 %)")
    ax.plot(ns, geo_med, "s-", color="#2b6cb0", lw=2.2, label="Geom-ResNet (Median %)")
    ax.plot(ns, geo_p90, "s--", color="#2b6cb0", lw=1.4, alpha=0.65, label="Geom-ResNet (P90 %)")
    ax.axhline(eval_orig["summary"]["c00_med_pct"], color="#c53030", ls=":", lw=1.8, label=f"Baseline 2D VAE (Med {eval_orig['summary']['c00_med_pct']:.1f}%)")
    ax.set_yscale("log")
    ax.set_xlabel("Training Sample Size ($N_{train}$)", fontsize=10.5)
    ax.set_ylabel("Held-out $C_{00}$ Relative Error (%)", fontsize=10.5)
    ax.set_title("(a) Sample Sufficiency & Feature Engineering ($N_{test}=1000$)", fontsize=10.5)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8.3, loc="upper right")

    # (b) VAE Latent Dimensionality Bottleneck
    ax = axes[0, 1]
    dzs = [x["latent_dim"] for x in diag["vae_latent_dim_ablation"]]
    vc00 = [x["c00_med_pct"] for x in diag["vae_latent_dim_ablation"]]
    vc11 = [x["c11_med_pct"] for x in diag["vae_latent_dim_ablation"]]
    vvf = [x["vf_med_pct"] for x in diag["vae_latent_dim_ablation"]]
    w = 0.25
    xp = np.arange(len(dzs))
    ax.bar(xp - w, vc00, w, label="$C_{00}$ Median Err (%)", color="#c53030")
    ax.bar(xp, vc11, w, label="$C_{11}$ Median Err (%)", color="#dd6b20")
    ax.bar(xp + w, vvf, w, label="$v_f$ Median Err (%)", color="#2b6cb0")
    for xi, (a1, a2, a3) in enumerate(zip(vc00, vc11, vvf)):
        ax.text(xi - w, a1 + 0.8, f"{a1:.1f}", ha="center", fontsize=8)
        ax.text(xi, a2 + 0.8, f"{a2:.1f}", ha="center", fontsize=8)
        ax.text(xi + w, a3 + 0.8, f"{a3:.1f}", ha="center", fontsize=8)
    ax.set_xticks(xp)
    ax.set_xticklabels([f"$d_z = {d}$" for d in dzs], fontsize=10)
    ax.set_ylabel("Held-out Median Relative Error (%)", fontsize=10.5)
    ax.set_title("(b) 6D $\\rightarrow d_z$ VAE Information Bottleneck", fontsize=10.5)
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=8.8)

    # (c) Predicted vs Actual Permeability (100 Unseen Off-Grid Latent Points)
    ax = axes[1, 0]
    ax.loglog(eval_orig["true_c00"], eval_orig["pred"][:, 6], "o", alpha=0.45, ms=5, color="#c53030",
              label=f"Baseline 2D VAE (Med={eval_orig['summary']['c00_med_pct']:.1f}%, $R^2$={eval_orig['summary']['r2_log_c00']:.3f})")
    ax.loglog(eval_cal["true_c00"], eval_cal["pred"][:, 6], "^", alpha=0.75, ms=5.5, color="#1a7f37",
              label=f"Calibrated 2D VAE (Med={eval_cal['summary']['c00_med_pct']:.1f}%, $R^2$={eval_cal['summary']['r2_log_c00']:.4f})")
    lo = min(eval_orig["true_c00"].min(), eval_cal["true_c00"].min()) * 0.7
    hi = max(eval_orig["true_c00"].max(), eval_cal["true_c00"].max()) * 1.4
    ax.loglog([lo, hi], [lo, hi], "k--", lw=1.3, label="Exact $y=x$")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Actual $150\\times 150$ Homogenized $C_{00}$", fontsize=10.5)
    ax.set_ylabel("Surrogate Predicted $\\hat{C}_{00}$", fontsize=10.5)
    ax.set_title("(c) Unseen Latent Permeability: Baseline vs. Calibrated 2D VAE", fontsize=10.5)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8.3, loc="upper left")

    # (d) Error Distribution CDF on 100 Unseen Latent Points
    ax = axes[1, 1]
    for lbl, arr, clr, ls in [
        (f"Baseline 2D VAE $C_{{00}}$ (Med {eval_orig['summary']['c00_med_pct']:.1f}%)", eval_orig["err_c00"], "#c53030", "-"),
        (f"Baseline 2D VAE $C_{{11}}$ (Med {eval_orig['summary']['c11_med_pct']:.1f}%)", eval_orig["err_c11"], "#dd6b20", "--"),
        (f"Calibrated 2D VAE $C_{{00}}$ (Med {eval_cal['summary']['c00_med_pct']:.1f}%)", eval_cal["err_c00"], "#1a7f37", "-"),
        (f"Calibrated 2D VAE $C_{{11}}$ (Med {eval_cal['summary']['c11_med_pct']:.1f}%)", eval_cal["err_c11"], "#2b6cb0", "--"),
    ]:
        s = np.sort(arr)
        cdf = np.linspace(0, 100, len(s))
        ax.plot(s, cdf, color=clr, ls=ls, lw=2.0, label=lbl)
    ax.set_xlim(0, 50)
    ax.set_xlabel("Relative Error vs. True $150\\times 150$ Homogenization (%)", fontsize=10.5)
    ax.set_ylabel("Cumulative Fraction of Unseen Latent Points (%)", fontsize=10.5)
    ax.set_title("(d) Surrogate Permeability Error CDF (100 Unseen Off-Grid Points)", fontsize=10.5)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.2, loc="lower right")

    fig.suptitle("Surrogate Permeability Accuracy Audit, Sample Sufficiency & Model Enhancement", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig_surrogate_enhancement_analysis.png"), bbox_inches="tight")
    plt.close(fig)

    out_json = {
        "timing_sec": {
            "base_vae_sec": float(t_base),
            "cal_homog_3025_sec": float(t_cal_hom),
            "cal_head_sec": float(t_head),
            "total_sec": float(time.time() - t_total0),
        },
        "unseen_100z_comparison": {
            "baseline_2d_vae": eval_orig["summary"],
            "guided_uncalibrated_2d_vae": eval_uncal_new["summary"],
            "calibrated_2d_vae": eval_cal["summary"],
        },
    }
    with open(os.path.join(res_dir, "surrogate_enhancement_results.json"), "w") as f:
        json.dump(out_json, f, indent=2)
    print(f"\nCompleted Step 9 in {time.time()-t_total0:.1f}s. Saved fig_surrogate_enhancement_analysis.png & JSON.", flush=True)


if __name__ == "__main__":
    main()
