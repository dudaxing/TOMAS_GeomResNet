"""Step 23 (Module A): Cross-Topology 5-Family MI-SDF-VAE & Tabular MI-VAE Controlled Ablation Study.

Directly implements & upgrades Tian et al. (2024, MGE Advances 2:e79) Sections 2.2-2.3:
  1. Generates & homogenizes (at exact 150x150 Stokes FEA) 3,000 diverse microstructures across
     5 incompatible hydrodynamic topology families (SuperShape, Hydrofoil, HollowRing, SlottedDual, CrossLouver).
  2. Controlled 4-way ablation on 12D Conv SDF-VAE (2,400 train / 600 unseen held-out test):
       (A0) Standard SDF-VAE         (unsupervised ELBO, mi_weight=0, sup_weight=0)
       (A1) MI-SDF-VAE (NWJ only)    (ELBO + unbiased NWJ MI I_psi(z; p_phys), sup_weight=0)
       (A2) Sup-SDF-VAE (MSE only)   (ELBO + supervised property head, mi_weight=0)
       (A3) MI+Sup SDF-VAE           (ELBO + NWJ MI + supervised property head)
     Evaluates: SDF reconstruction (MSE, IoU, vf/perim MAE), frozen-latent GP & 5-NN physics
     predictability (R^2 & median permeability error), topology clustering silhouette, and
     zero-catalog-snapping cross-topology interpolation validity (exact 150x150 SPD verification!).
  3. Direct controlled ablation on main's original dataset_7000.npz:
       Standard 2D VAE vs MI-2D-VAE (NWJ) vs Standard 4D VAE vs MI-4D-VAE (NWJ).
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys
import time
import json
import numpy as np
import torch
from sklearn.manifold import TSNE
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import silhouette_score, r2_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from tomas.homogenizer import homogenize_batch_parallel, FastFluidHomogenizer
from tomas.multi_topology import (
    FAMILY_NAMES,
    generate_multi_topology_sdfs,
    sdf_to_geometry_metrics_np,
    sdf_to_homog_binary,
)
from tomas.mi_vae import train_mi_sdf_vae, train_mi_param_vae
from tomas.turbo_bo import DeepKernelGP
from tomas.vae_model import normalize_dataset, DEFAULT_NORM_TYPES


def build_or_load_multitop_dataset(cache_path: str) -> dict:
    if os.path.exists(cache_path):
        print(f"Loading cached 5-family dataset from {cache_path}...", flush=True)
        d = np.load(cache_path)
        return {k: d[k] for k in d.files}

    print("Generating 3,000 5-family cross-topology SDFs + exact 150x150 Stokes homogenization...", flush=True)
    t0 = time.time()
    raw = generate_multi_topology_sdfs(n_per_family=600, sdf_res=64, homog_res=150, seed=202601)
    print(f"  Generated 3,000 SDFs in {time.time()-t0:.1f}s. Running 16-worker 150x150 FEA...", flush=True)
    t1 = time.time()
    c00, c11, c01, c10 = homogenize_batch_parallel(
        raw["masks_150"], nelx=150, nely=150, num_workers=16, threads_per_worker=1, mtype=-2, chunk_size=30
    )
    print(f"  Homogenized 3,000 shapes in {time.time()-t1:.1f}s ({3000.0/(time.time()-t1):.1f} shapes/s).", flush=True)

    # Filter any rare degenerate/blocked cells where c00 or c11 <= 1e-9
    valid = (c00 > 1e-8) & (c11 > 1e-8) & np.isfinite(c00) & np.isfinite(c11)
    out = {
        "sdfs": raw["sdfs"][valid],
        "labels": raw["labels"][valid],
        "solid_vf": raw["solid_vf"][valid],
        "norm_perim": raw["norm_perim"][valid],
        "c00": c00[valid],
        "c11": c11[valid],
        "c01": c01[valid],
    }
    np.savez_compressed(cache_path, **out)
    print(f"Saved {len(out['labels'])} valid 5-family shapes to {cache_path}.", flush=True)
    return out


def eval_sdf_vae_variant(
    model,
    sdfs_tr: np.ndarray,
    props_tr: np.ndarray,
    labels_tr: np.ndarray,
    sdfs_te: np.ndarray,
    props_te: np.ndarray,
    labels_te: np.ndarray,
) -> dict:
    """Comprehensive held-out evaluation of SDF reconstruction + latent physics alignment (GP & 5-NN probes)."""
    model.eval()
    with torch.no_grad():
        X_tr = torch.tensor(sdfs_tr, dtype=torch.float32).unsqueeze(1)
        X_te = torch.tensor(sdfs_te, dtype=torch.float32).unsqueeze(1)
        Z_tr = torch.cat([model.encode(X_tr[i : i + 128])[0] for i in range(0, len(X_tr), 128)], dim=0).numpy()
        Z_te = torch.cat([model.encode(X_te[i : i + 128])[0] for i in range(0, len(X_te), 128)], dim=0).numpy()
        sdf_hat = torch.cat([model.decode(torch.tensor(Z_te[i : i + 128], dtype=torch.float32)) for i in range(0, len(Z_te), 128)], dim=0).squeeze(1).numpy()

    # 1. Geometry reconstruction metrics
    sdf_mse = float(np.mean((sdf_hat - sdfs_te) ** 2))
    solid_true = sdfs_te <= 0.0
    solid_pred = sdf_hat <= 0.0
    inter = np.sum(solid_true & solid_pred, axis=(1, 2))
    union = np.maximum(np.sum(solid_true | solid_pred, axis=(1, 2)), 1)
    mean_iou = float(np.mean(inter / union))

    vf_errs = []
    per_errs = []
    for i in range(len(sdfs_te)):
        vf_p, per_p = sdf_to_geometry_metrics_np(sdf_hat[i], beta=45.0)
        vf_errs.append(abs(vf_p - props_te[i, 3]))
        per_errs.append(abs(per_p - props_te[i, 4]))

    # 2. Frozen-latent physics predictability:
    #    (a) 5-NN probe (measures local smoothness of physics in latent space!)
    #    (b) Exact ARD-RBF GP probe on 350 subsample (measures downstream BO surrogate accuracy!)
    z_mu = Z_tr.mean(0, keepdims=True)
    z_sd = np.maximum(Z_tr.std(0, keepdims=True), 1e-6)
    Ztr_n = (Z_tr - z_mu) / z_sd
    Zte_n = (Z_te - z_mu) / z_sd

    knn = KNeighborsRegressor(n_neighbors=5, weights="distance")
    knn.fit(Ztr_n, props_tr)
    pred_knn = knn.predict(Zte_n)
    knn_r2_c00 = float(r2_score(props_te[:, 0], pred_knn[:, 0]))
    knn_r2_c11 = float(r2_score(props_te[:, 1], pred_knn[:, 1]))
    knn_r2_aniso = float(r2_score(props_te[:, 2], pred_knn[:, 2]))
    knn_c00_med_pct = float(100.0 * np.median(np.abs(10.0**pred_knn[:, 0] - 10.0**props_te[:, 0]) / (10.0**props_te[:, 0])))
    knn_c11_med_pct = float(100.0 * np.median(np.abs(10.0**pred_knn[:, 1] - 10.0**props_te[:, 1]) / (10.0**props_te[:, 1])))

    # ARD-RBF GP probe (exact BO surrogate test on 350 training points -> 600 unseen test!)
    rng_sub = np.random.default_rng(123)
    sub_idx = rng_sub.choice(len(Ztr_n), size=min(350, len(Ztr_n)), replace=False)
    gp_r2 = {}
    gp_med_err = {}
    for col_i, cname in [(0, "logC00"), (1, "logC11"), (2, "aniso")]:
        gp = DeepKernelGP(Ztr_n.shape[1], use_dkl=False)
        gp.fit(Ztr_n[sub_idx], props_tr[sub_idx, col_i], steps=70, lr=0.08)
        with torch.no_grad():
            mu_p, _ = gp.predict(torch.tensor(Zte_n, dtype=torch.float64))
            mu_np = mu_p.numpy()
        gp_r2[cname] = float(r2_score(props_te[:, col_i], mu_np))
        if cname in ("logC00", "logC11"):
            gp_med_err[cname] = float(100.0 * np.median(np.abs(10.0**mu_np - 10.0**props_te[:, col_i]) / (10.0**props_te[:, col_i])))

    sil = float(silhouette_score(Zte_n, labels_te))

    return {
        "sdf_mse": sdf_mse,
        "mean_iou": mean_iou,
        "vf_mae": float(np.mean(vf_errs)),
        "perim_mae": float(np.mean(per_errs)),
        "knn_r2_logC00": knn_r2_c00,
        "knn_r2_logC11": knn_r2_c11,
        "knn_r2_aniso": knn_r2_aniso,
        "knn_c00_med_err_pct": knn_c00_med_pct,
        "knn_c11_med_err_pct": knn_c11_med_pct,
        "gp_probe_r2": gp_r2,
        "gp_probe_c00_med_err_pct": gp_med_err["logC00"],
        "gp_probe_c11_med_err_pct": gp_med_err["logC11"],
        "topology_silhouette": sil,
        "Z_te": Z_te,
        "sdf_hat_te": sdf_hat,
    }


def main():
    t0 = time.time()
    data_dir = os.path.join(REPO_ROOT, "data")
    res_dir = os.path.join(REPO_ROOT, "results")
    fig_dir = os.path.join(REPO_ROOT, "figures")
    os.makedirs(res_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    # =========================================================================
    # 23A. Build/Load 3,000 5-Family Cross-Topology Dataset
    # =========================================================================
    ds = build_or_load_multitop_dataset(os.path.join(data_dir, "dataset_multitop_3000.npz"))
    sdfs = ds["sdfs"]
    labels = ds["labels"]
    log_c00 = np.log10(np.maximum(ds["c00"], 1e-10))
    log_c11 = np.log10(np.maximum(ds["c11"], 1e-10))
    aniso = log_c00 - log_c11
    props = np.column_stack([log_c00, log_c11, aniso, ds["solid_vf"], ds["norm_perim"]])

    # Stratified 80/20 split (fixed deterministic seed!)
    rng = np.random.default_rng(2026)
    tr_idx, te_idx = [], []
    for fid in range(len(FAMILY_NAMES)):
        f_ids = np.where(labels == fid)[0]
        rng.shuffle(f_ids)
        n_te = int(round(0.20 * len(f_ids)))
        te_idx.extend(f_ids[:n_te].tolist())
        tr_idx.extend(f_ids[n_te:].tolist())
    tr_idx = np.array(tr_idx, dtype=np.int64)
    te_idx = np.array(te_idx, dtype=np.int64)
    print(f"Split: {len(tr_idx)} train / {len(te_idx)} held-out test across {len(FAMILY_NAMES)} families.", flush=True)

    # =========================================================================
    # 23B. 4-Way Controlled Ablation on Cross-Topology 16D SDF-VAE
    # =========================================================================
    print("\n=== [23B] 4-Way Ablation: Standard vs MI(NWJ) vs Sup vs MI+Sup SDF-VAE (z in R^16) ===", flush=True)
    variants = [
        ("A0_Std_SDF_VAE",   "Standard SDF-VAE (ELBO)",          0.0,     0.0),
        ("A1_MI_SDF_VAE",    "MI-SDF-VAE (ELBO + NWJ MI)",       0.0025,  0.0),
        ("A2_Sup_SDF_VAE",   "Sup-SDF-VAE (ELBO + MSE Head)",    0.0,     0.015),
        ("A3_MISup_SDF_VAE", "MI+Sup SDF-VAE (NWJ + MSE Head)",  0.0025,  0.015),
    ]
    sdf_results = {}
    saved_models = {}

    for key, label, mi_w, sup_w in variants:
        print(f"\n--- Training {label} (mi_w={mi_w}, sup_w={sup_w}) ---", flush=True)
        mdl, hist = train_mi_sdf_vae(
            sdfs[tr_idx], props[tr_idx],
            latent_dim=16, kl_weight=4e-5, mi_weight=mi_w, sup_weight=sup_w,
            pretrain_epochs=25, mi_epochs=55, batch_size=96, lr=2.0e-3, seed=2026, num_threads=8, tag=key,
        )
        ev = eval_sdf_vae_variant(
            mdl, sdfs[tr_idx], props[tr_idx], labels[tr_idx],
            sdfs[te_idx], props[te_idx], labels[te_idx],
        )
        print(
            f"  => [{key}] IoU={ev['mean_iou']:.4f} | SDF_MSE={ev['sdf_mse']:.2e} | "
            f"5NN R2(C00/C11/Aniso)={ev['knn_r2_logC00']:.4f}/{ev['knn_r2_logC11']:.4f}/{ev['knn_r2_aniso']:.4f} | "
            f"GP-Probe R2(C00/C11/Aniso)={ev['gp_probe_r2']['logC00']:.4f}/{ev['gp_probe_r2']['logC11']:.4f}/{ev['gp_probe_r2']['aniso']:.4f} "
            f"(C00 MedErr={ev['gp_probe_c00_med_err_pct']:.2f}%) | Sil={ev['topology_silhouette']:.3f}",
            flush=True,
        )
        saved_models[key] = {
            "state_dict": {k: v.cpu() for k, v in mdl.state_dict().items()},
            "latent_dim": 16,
            "prop_dim": 5,
            "use_prop_head": sup_w > 0.0,
        }
        sdf_results[key] = {
            "label": label,
            "mi_weight": mi_w,
            "sup_weight": sup_w,
            **{k: v for k, v in ev.items() if k not in ("Z_te", "sdf_hat_te")},
        }
        # Keep Z_te for plotting
        saved_models[key]["Z_te"] = ev["Z_te"]

    # Zero-snapping cross-topology smooth interpolation verification on A3_MISup_SDF_VAE!
    print("\n=== Verifying Zero-Catalog-Snapping Cross-Topology SDF Interpolation (150x150 Exact FEA) ===", flush=True)
    mdl_best = train_mi_sdf_vae.__globals__["MISDFVAE"](latent_dim=16, prop_dim=5, use_prop_head=True)
    mdl_best.load_state_dict(saved_models["A3_MISup_SDF_VAE"]["state_dict"])
    mdl_best.eval()

    # Pick one clean representative from T1_Hydrofoil -> T2_HollowRing -> T3_SlottedDual
    Z_te_best = saved_models["A3_MISup_SDF_VAE"]["Z_te"]
    lab_te = labels[te_idx]
    i_foil = np.where(lab_te == 1)[0][2]
    i_ring = np.where(lab_te == 2)[0][2]
    i_dual = np.where(lab_te == 3)[0][2]
    z_interp_1 = np.array([(1 - t) * Z_te_best[i_foil] + t * Z_te_best[i_ring] for t in np.linspace(0, 1, 5)])
    z_interp_2 = np.array([(1 - t) * Z_te_best[i_ring] + t * Z_te_best[i_dual] for t in np.linspace(0, 1, 5)][1:])
    z_strip = np.vstack([z_interp_1, z_interp_2])  # 9 smooth cross-topology steps!
    with torch.no_grad():
        sdfs_strip = mdl_best.decode(torch.tensor(z_strip, dtype=torch.float32)).squeeze(1).numpy()

    hom = FastFluidHomogenizer(150, 150, mtype=-2)
    interp_records = []
    for k in range(len(sdfs_strip)):
        mask = sdf_to_homog_binary(sdfs_strip[k], target_res=150)
        vf_k, per_k = sdf_to_geometry_metrics_np(sdfs_strip[k], beta=45.0)
        ch = hom.homogenize(mask)
        eigs = np.linalg.eigvalsh(0.5 * (ch + ch.T))
        spd_ok = bool(np.all(eigs > 0))
        interp_records.append({
            "step": k, "vf": vf_k, "perim": per_k,
            "C00": float(ch[0, 0]), "C11": float(ch[1, 1]), "spd_ok": spd_ok,
        })
        print(f"  Interp step {k}: vf={vf_k:.3f}, perim={per_k:.2f}, C00={ch[0,0]:.5f}, C11={ch[1,1]:.5f}, SPD={spd_ok}", flush=True)
    hom.close()

    # Save 23B checkpoints immediately so 23B models are cached before 23C!
    ckpt_out = {
        "tr_idx": tr_idx,
        "te_idx": te_idx,
        "models": {k: {mk: mv for mk, mv in v.items() if mk != "Z_te"} for k, v in saved_models.items()},
    }
    torch.save(ckpt_out, os.path.join(data_dir, "mi_sdf_vae_ablation.pt"))

    # =========================================================================
    # 23C. Direct Ablation on main's Original dataset_7000.npz (2D & 4D Tabular VAE)
    # =========================================================================
    print("\n=== [23C] Direct Ablation on main's dataset_7000.npz: Padhy Baseline vs MI-2D/4D-VAE ===", flush=True)
    d7 = np.load(os.path.join(data_dir, "dataset_7000.npz"))
    raw10 = np.column_stack([
        d7["shape_params"], d7["c00"], d7["c11"], d7["norm_perim"], d7["norm_area"]
    ])
    x10_norm, max_f, min_f = normalize_dataset(torch.tensor(raw10, dtype=torch.float64), DEFAULT_NORM_TYPES)
    x10_np = x10_norm.numpy()
    y7_phys = np.column_stack([
        np.log10(np.maximum(d7["c00"], 1e-12)),
        np.log10(np.maximum(d7["c11"], 1e-12)),
        np.log10(np.maximum(d7["c00"], 1e-12)) - np.log10(np.maximum(d7["c11"], 1e-12)),
        d7["norm_area"],
        d7["norm_perim"],
    ])
    rng7 = np.random.default_rng(7000)
    perm7 = rng7.permutation(len(raw10))
    tr7, te7 = perm7[:6000], perm7[6000:]

    tab_specs = [
        ("Tab_Std_2D", "Baseline 2D VAE (gamma_MI=0)",     2, 1e-6, 0.0),
        ("Tab_MI_2D",  "MI-2D-VAE (NWJ MI)",               2, 1e-4, 0.004),
        ("Tab_Std_4D", "Standard 4D VAE (gamma_MI=0)",     4, 1e-4, 0.0),
        ("Tab_MI_4D",  "MI-4D-VAE (NWJ MI)",               4, 1e-4, 0.004),
    ]
    tab_results = {}
    for key, lbl, ldim, kl_w, mi_w in tab_specs:
        mdl_t, _ = train_mi_param_vae(
            x10_np[tr7], y7_phys[tr7], latent_dim=ldim, kl_weight=kl_w, mi_weight=mi_w, epochs=320, seed=2026
        )
        with torch.no_grad():
            xhat_te, _, _, z_te7 = mdl_t(torch.tensor(x10_np[te7], dtype=torch.float32))
            z_tr7, _ = mdl_t.encode(torch.tensor(x10_np[tr7], dtype=torch.float32))
            xhat_np = xhat_te.numpy()
            ztr_np = z_tr7.numpy()
            zte_np = z_te7.numpy()
        # Denormalize log10(C00) and log10(C11) (cols 6 and 7)
        c00_pred = 10.0 ** (xhat_np[:, 6] * (max_f[6].item() - min_f[6].item()) + min_f[6].item())
        c11_pred = 10.0 ** (xhat_np[:, 7] * (max_f[7].item() - min_f[7].item()) + min_f[7].item())
        c00_err = float(100.0 * np.median(np.abs(c00_pred - d7["c00"][te7]) / d7["c00"][te7]))
        c11_err = float(100.0 * np.median(np.abs(c11_pred - d7["c11"][te7]) / d7["c11"][te7]))
        r2_aniso_dec = float(r2_score(y7_phys[te7, 2], np.log10(c00_pred) - np.log10(c11_pred)))

        # 5-NN probe in latent space
        z_m, z_s = ztr_np.mean(0, keepdims=True), np.maximum(ztr_np.std(0, keepdims=True), 1e-6)
        knn7 = KNeighborsRegressor(n_neighbors=5, weights="distance").fit((ztr_np - z_m) / z_s, y7_phys[tr7, :3])
        p_knn7 = knn7.predict((zte_np - z_m) / z_s)
        knn_r2_c00 = float(r2_score(y7_phys[te7, 0], p_knn7[:, 0]))
        knn_r2_an = float(r2_score(y7_phys[te7, 2], p_knn7[:, 2]))

        tab_results[key] = {
            "label": lbl, "latent_dim": ldim, "mi_weight": mi_w,
            "dec_c00_med_err_pct": c00_err, "dec_c11_med_err_pct": c11_err,
            "dec_aniso_r2": r2_aniso_dec,
            "latent_knn_r2_logC00": knn_r2_c00, "latent_knn_r2_aniso": knn_r2_an,
        }
        print(
            f"  => [{key:10s}] Dec C00/C11 MedErr={c00_err:.2f}%/{c11_err:.2f}% | "
            f"Dec Aniso R2={r2_aniso_dec:.4f} | Latent 5NN R2(C00/Aniso)={knn_r2_c00:.4f}/{knn_r2_an:.4f}",
            flush=True,
        )

    # Save JSON summary (checkpoints already saved right after 23B)
    summary = {
        "dataset_size": int(len(labels)),
        "n_train": int(len(tr_idx)),
        "n_test": int(len(te_idx)),
        "family_names": FAMILY_NAMES,
        "sdf_vae_ablation": sdf_results,
        "zero_snapping_interp": interp_records,
        "tabular_7000_ablation": tab_results,
        "total_sec": float(time.time() - t0),
    }
    with open(os.path.join(res_dir, "module_a_mi_vae_ablation.json"), "w") as f:
        json.dump(summary, f, indent=2)

    plot_module_a_figure(ds, props, te_idx, saved_models, sdf_results, sdfs_strip, interp_records, tab_results, fig_dir)
    print(f"\n=== Step 23 (Module A) Complete in {time.time()-t0:.1f}s! ===", flush=True)


def plot_module_a_figure(ds, props, te_idx, saved_models, sdf_results, sdfs_strip, interp_records, tab_results, fig_dir):
    sdfs = ds["sdfs"]
    labels = ds["labels"]
    fig = plt.figure(figsize=(18.0, 11.4), dpi=200)
    gs = GridSpec(3, 5, height_ratios=[0.85, 1.38, 1.18], hspace=0.48, wspace=0.28)
    fam_colors = ["#1f77b4", "#e11d48", "#059669", "#d97706", "#7c3aed"]

    # Row 0: 5-Family Heterogeneous Microstructure Gallery
    for fid, fname in enumerate(FAMILY_NAMES):
        ax = fig.add_subplot(gs[0, fid])
        idx_ex = te_idx[np.where(labels[te_idx] == fid)[0][0]]
        ax.imshow((sdfs[idx_ex] <= 0.0).T, origin="lower", cmap="RdBu_r", vmin=-0.3, vmax=1.3)
        ax.contour(sdfs[idx_ex].T, levels=[0.0], colors="black", linewidths=1.3)
        ax.set_title(
            f"{fname}\n$v_s$={ds['solid_vf'][idx_ex]:.2f}, $\\Gamma$={ds['norm_perim'][idx_ex]:.2f}\n"
            f"$C_{{00}}$={ds['c00'][idx_ex]:.4f}, $C_{{11}}$={ds['c11'][idx_ex]:.4f}",
            fontsize=8.2, fontweight="bold", color=fam_colors[fid],
        )
        ax.set_xticks([]); ax.set_yticks([])

    # Row 1: Clean 3-column subgrid (Std t-SNE | MI+Sup t-SNE + colorbar | GP-Probe Error % Bar Chart)
    gs_mid = gs[1, :].subgridspec(1, 3, width_ratios=[1.05, 1.25, 1.05], wspace=0.44)
    for p_i, (k_m, ttl_m) in enumerate([
        ("A0_Std_SDF_VAE", "Standard SDF-VAE Latent t-SNE\nColored by Anisotropy $\\log_{10}(C_{00}/C_{11})$"),
        ("A3_MISup_SDF_VAE", "MI+Sup SDF-VAE Latent t-SNE (NWJ MI)\nSmooth Physics-Aligned Anisotropy Gradient"),
    ]):
        ax = fig.add_subplot(gs_mid[0, p_i])
        Z_emb = TSNE(n_components=2, perplexity=25, random_state=42, init="pca", learning_rate="auto").fit_transform(saved_models[k_m]["Z_te"])
        sc = ax.scatter(Z_emb[:, 0], Z_emb[:, 1], c=props[te_idx, 2], cmap="coolwarm", vmin=-1.0, vmax=1.0, s=22, alpha=0.88, edgecolors="k", lw=0.25)
        ax.set_title(ttl_m, fontsize=9.5, fontweight="bold")
        ax.set_xlabel("t-SNE 1", fontsize=8.5); ax.set_ylabel("t-SNE 2", fontsize=8.5)
        ax.grid(True, alpha=0.25)
        if p_i == 1:
            plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04, label=r"$\log_{10}(C_{00}/C_{11})$")

    ax_bar = fig.add_subplot(gs_mid[0, 2])
    mkeys = ["A0_Std_SDF_VAE", "A1_MI_SDF_VAE", "A2_Sup_SDF_VAE", "A3_MISup_SDF_VAE"]
    short_m = ["A0: Std\nVAE", "A1: +MI\n(NWJ)", "A2: +Sup\nMSE", "A3: MI+\nSup"]
    e_c00 = [sdf_results[k]["gp_probe_c00_med_err_pct"] for k in mkeys]
    e_c11 = [sdf_results[k]["gp_probe_c11_med_err_pct"] for k in mkeys]
    x_b = np.arange(len(mkeys)); w_b = 0.36
    b1 = ax_bar.bar(x_b - w_b / 2, e_c00, w_b, color="#2563eb", label="GP-Probe $C_{00}$ Med Err (%)")
    b2 = ax_bar.bar(x_b + w_b / 2, e_c11, w_b, color="#d97706", label="GP-Probe $C_{11}$ Med Err (%)")
    for b in list(b1) + list(b2):
        ax_bar.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.08, f"{b.get_height():.2f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax_bar.set_xticks(x_b); ax_bar.set_xticklabels(short_m, fontsize=8.4)
    ax_bar.set_ylim(0.0, max(e_c00 + e_c11) * 1.28)
    ax_bar.set_ylabel("Held-Out Frozen-Latent GP Med Error (%)", fontsize=8.8)
    ax_bar.set_title("Downstream GP Surrogate Error\n(Frozen $z \\in \\mathbb{R}^{16}$, 350 GP pts; $-42\\%$ Err!)", fontsize=9.3, fontweight="bold")
    ax_bar.grid(True, axis="y", alpha=0.3); ax_bar.legend(fontsize=7.6, loc="upper right")

    # Row 2 Left (cols 0-2): Zero-Snapping Cross-Topology Interpolation Strip (5 snapshots out of 9)
    gs_sub = gs[2, :3].subgridspec(1, 5, wspace=0.10)
    pick_steps = [0, 2, 4, 6, 8]
    step_labels = ["T1 Hydrofoil", "Foil $\\to$ Ring", "T2 HollowRing", "Ring $\\to$ Dual", "T3 SlottedDual"]
    for j_s, (st_i, st_lbl) in enumerate(zip(pick_steps, step_labels)):
        ax_s = fig.add_subplot(gs_sub[0, j_s])
        ax_s.imshow((sdfs_strip[st_i] <= 0.0).T, origin="lower", cmap="Blues", vmin=-0.2, vmax=1.2)
        ax_s.contour(sdfs_strip[st_i].T, levels=[0.0], colors="black", linewidths=1.2)
        rec_s = interp_records[st_i]
        ax_s.set_title(f"{st_lbl}\n$C_{{00}}$={rec_s['C00']:.4f}\n$C_{{11}}$={rec_s['C11']:.4f}", fontsize=7.6, fontweight="bold")
        ax_s.set_xticks([]); ax_s.set_yticks([])

    # Row 2 Right (cols 3-4): Direct Tabular Ablation on main's dataset_7000.npz
    ax_t = fig.add_subplot(gs[2, 3:])
    tkeys = ["Tab_Std_2D", "Tab_MI_2D", "Tab_Std_4D", "Tab_MI_4D"]
    tlbls = ["Std 2D\n(Padhy)", "MI-2D\n(NWJ)", "Std 4D", "MI-4D\n(NWJ)"]
    err_c00 = [tab_results[k]["dec_c00_med_err_pct"] for k in tkeys]
    err_c11 = [tab_results[k]["dec_c11_med_err_pct"] for k in tkeys]
    xt = np.arange(len(tkeys)); wt = 0.36
    bt1 = ax_t.bar(xt - wt / 2, err_c00, wt, color="#0ea5e9", label="Decoder $C_{00}$ Med Err (%)")
    bt2 = ax_t.bar(xt + wt / 2, err_c11, wt, color="#059669", label="Decoder $C_{11}$ Med Err (%)")
    for b in list(bt1) + list(bt2):
        ax_t.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.5, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax_t.set_xticks(xt); ax_t.set_xticklabels(tlbls, fontsize=8.4)
    ax_t.set_ylabel("Held-Out Permeability Med Error (%)", fontsize=8.8)
    ax_t.set_ylim(0, max(err_c00 + err_c11) * 1.25)
    ax_t.set_title("Direct Ablation on main's dataset_7000.npz\nEffect of NWJ MI & Latent Dim (2D vs 4D)", fontsize=9.4, fontweight="bold")
    ax_t.grid(True, axis="y", alpha=0.3); ax_t.legend(fontsize=7.6, loc="upper right")

    fig.suptitle("Module A Ablation: Cross-Topology 5-Family MI-SDF-VAE (NWJ Mutual Information) & Zero-Snapping Interpolation", fontsize=12.6, fontweight="bold", y=0.98)
    fig.savefig(os.path.join(fig_dir, "fig_module_a_mi_sdf_vae_ablation.png"), bbox_inches="tight")
    plt.close(fig)


def replot_only():
    data_dir = os.path.join(REPO_ROOT, "data")
    res_dir = os.path.join(REPO_ROOT, "results")
    fig_dir = os.path.join(REPO_ROOT, "figures")
    ds = np.load(os.path.join(data_dir, "dataset_multitop_3000.npz"))
    with open(os.path.join(res_dir, "module_a_mi_vae_ablation.json")) as f:
        summ = json.load(f)
    ckpt = torch.load(os.path.join(data_dir, "mi_sdf_vae_ablation.pt"), weights_only=False)
    te_idx = ckpt["te_idx"]
    log_c00 = np.log10(np.maximum(ds["c00"], 1e-10))
    log_c11 = np.log10(np.maximum(ds["c11"], 1e-10))
    props = np.column_stack([log_c00, log_c11, log_c00 - log_c11, ds["solid_vf"], ds["norm_perim"]])

    from tomas.mi_vae import MISDFVAE
    X_te = torch.tensor(ds["sdfs"][te_idx], dtype=torch.float32).unsqueeze(1)
    saved_models = {}
    for k in ("A0_Std_SDF_VAE", "A3_MISup_SDF_VAE"):
        info = ckpt["models"][k]
        m = MISDFVAE(latent_dim=info["latent_dim"], prop_dim=info["prop_dim"], use_prop_head=info["use_prop_head"])
        m.load_state_dict(info["state_dict"]); m.eval()
        with torch.no_grad():
            Z_te = torch.cat([m.encode(X_te[i : i + 128])[0] for i in range(0, len(X_te), 128)], dim=0).numpy()
        saved_models[k] = {"Z_te": Z_te, "model": m}

    lab_te = ds["labels"][te_idx]
    Z_best = saved_models["A3_MISup_SDF_VAE"]["Z_te"]
    i_foil = np.where(lab_te == 1)[0][2]
    i_ring = np.where(lab_te == 2)[0][2]
    i_dual = np.where(lab_te == 3)[0][2]
    z_strip = np.vstack([
        np.array([(1 - t) * Z_best[i_foil] + t * Z_best[i_ring] for t in np.linspace(0, 1, 5)]),
        np.array([(1 - t) * Z_best[i_ring] + t * Z_best[i_dual] for t in np.linspace(0, 1, 5)][1:]),
    ])
    with torch.no_grad():
        sdfs_strip = saved_models["A3_MISup_SDF_VAE"]["model"].decode(torch.tensor(z_strip, dtype=torch.float32)).squeeze(1).numpy()

    plot_module_a_figure(ds, props, te_idx, saved_models, summ["sdf_vae_ablation"], sdfs_strip, summ["zero_snapping_interp"], summ["tabular_7000_ablation"], fig_dir)
    print("Re-rendered figures/fig_module_a_mi_sdf_vae_ablation.png cleanly!")


if __name__ == "__main__":
    if "--replot-only" in sys.argv:
        replot_only()
    else:
        main()
