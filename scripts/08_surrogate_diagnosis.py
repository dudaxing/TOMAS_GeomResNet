"""Step 8: Rigorous Diagnosis of Surrogate vs. Actual Permeability Discrepancy,
Sample Sufficiency Learning Curves, Latent Dimensionality Bottleneck, and
Enhanced Surrogate Architectures.
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys
import time
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from tomas import supershape as ss
from tomas.homogenizer import homogenize_batch_parallel
from tomas.vae_model import (
    VAEParams,
    VariationalAutoencoder,
    DEFAULT_NORM_TYPES,
    normalize_dataset,
    renormalize_output,
    load_vae_bundle,
)


def extract_geometry_features(shape_params_6: np.ndarray, num_angles: int = 64) -> np.ndarray:
    """Extract rich physics-informed geometric features directly from super-shape parameters.

    Computes exact radial profile r(theta_k) on [0, 2*pi), exact bounding extents,
    exact polygon area (solid_vf), exact polygon perimeter, moments of inertia,
    and effective gap widths in x and y (critical physical determinants of Stokes permeability!).
    """
    mstr = ss.SuperShapes.from_6params(shape_params_6)
    N = mstr.num_shapes
    theta = np.tile(np.linspace(0.0, 2.0 * np.pi, num_angles, endpoint=False), (N, 1))
    r = ss.compute_radius_of_super_shape(theta, mstr)
    # Clip radius to unit square [-1, 1]^2 to match polygon.intersection(bb)
    x = np.clip(r * np.cos(theta), -1.0, 1.0)
    y = np.clip(r * np.sin(theta), -1.0, 1.0)
    r_clip = np.sqrt(x**2 + y**2)

    # Exact shoelace area & perimeter on clipped boundary (at high resolution 256)
    theta_hi = np.tile(np.linspace(0.0, 2.0 * np.pi, 256, endpoint=False), (N, 1))
    r_hi = ss.compute_radius_of_super_shape(theta_hi, mstr)
    x_hi = np.clip(r_hi * np.cos(theta_hi), -1.0, 1.0)
    y_hi = np.clip(r_hi * np.sin(theta_hi), -1.0, 1.0)
    x_next = np.roll(x_hi, -1, axis=1)
    y_next = np.roll(y_hi, -1, axis=1)
    area = 0.5 * np.abs(np.sum(x_hi * y_next - x_next * y_hi, axis=1)) / 4.0  # solid_vf in [0,1]
    perim = np.sum(np.sqrt((x_next - x_hi) ** 2 + (y_next - y_hi) ** 2), axis=1) / 4.0

    # Physical blockage & fluid gap features (Stokes permeability scales as gap^3!)
    x_span = (np.max(x_hi, axis=1) - np.min(x_hi, axis=1)) / 2.0  # in [0, 1]
    y_span = (np.max(y_hi, axis=1) - np.min(y_hi, axis=1)) / 2.0  # in [0, 1]
    gap_x = np.maximum(1.0 - y_span, 1e-4)  # channel gap for horizontal x-flow!
    gap_y = np.maximum(1.0 - x_span, 1e-4)  # channel gap for vertical y-flow!

    # Also compute mean fluid cross-section along x and y profiles
    r_mean = np.mean(r_clip, axis=1)
    r_std = np.std(r_clip, axis=1)
    r_max = np.max(r_clip, axis=1)
    r_min = np.min(r_clip, axis=1)
    # Cosine/sine weighted radial projections (anisotropy moments)
    c2 = np.mean(r_clip * np.cos(2 * theta), axis=1)
    c4 = np.mean(r_clip * np.cos(4 * theta), axis=1)
    # Effective lobe count
    m_eff = 2.0 * np.round(shape_params_6[:, 2]) / 22.0

    scalar_feats = np.column_stack([
        area,
        np.log10(np.maximum(area, 1e-6)),
        perim,
        np.log10(np.maximum(perim, 1e-6)),
        x_span,
        y_span,
        gap_x,
        gap_y,
        np.log10(gap_x),
        np.log10(gap_y),
        gap_x**3,
        gap_y**3,
        r_mean,
        r_std,
        r_max,
        r_min,
        c2,
        c4,
        m_eff,
    ])
    return np.hstack([r_clip, scalar_feats])


class ResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = F.silu(self.norm1(self.fc1(x)))
        h = self.drop(h)
        h = self.norm2(self.fc2(h))
        return F.silu(x + h)


class ResNetSurrogate(nn.Module):
    def __init__(self, in_dim: int, out_dim: int = 2, hidden: int = 256, num_blocks: int = 3):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, hidden)
        self.blocks = nn.ModuleList([ResBlock(hidden) for _ in range(num_blocks)])
        self.out_proj = nn.Linear(hidden, out_dim)

    def forward(self, x):
        h = F.silu(self.in_proj(x))
        for blk in self.blocks:
            h = blk(h)
        return self.out_proj(h)


def train_and_eval_forward_model(X_tr, Y_tr, X_te, Y_te, epochs=400, lr=2e-3, hidden=256, blocks=3, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    mu_x = X_tr.mean(axis=0, keepdims=True)
    sd_x = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-6)
    X_tr_n = torch.tensor((X_tr - mu_x) / sd_x, dtype=torch.float32)
    X_te_n = torch.tensor((X_te - mu_x) / sd_x, dtype=torch.float32)

    mu_y = Y_tr.mean(axis=0, keepdims=True)
    sd_y = np.maximum(Y_tr.std(axis=0, keepdims=True), 1e-6)
    Y_tr_n = torch.tensor((Y_tr - mu_y) / sd_y, dtype=torch.float32)

    model = ResNetSurrogate(X_tr.shape[1], Y_tr.shape[1], hidden=hidden, num_blocks=blocks)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    N = X_tr_n.shape[0]
    bs = min(256, N)
    for ep in range(epochs):
        perm = torch.randperm(N)
        for i in range(0, N, bs):
            idx = perm[i : i + bs]
            opt.zero_grad()
            pred = model(X_tr_n[idx])
            loss = F.smooth_l1_loss(pred, Y_tr_n[idx], beta=0.05) + 0.5 * F.mse_loss(pred, Y_tr_n[idx])
            loss.backward()
            opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        pred_te_log = model(X_te_n).numpy() * sd_y + mu_y
    pred_C = 10.0 ** pred_te_log
    true_C = 10.0 ** Y_te
    rel_err = 100.0 * np.abs(pred_C - true_C) / np.maximum(true_C, 1e-12)
    # R2 in log10 space
    ss_res = np.sum((pred_te_log - Y_te) ** 2, axis=0)
    ss_tot = np.sum((Y_te - Y_te.mean(axis=0)) ** 2, axis=0)
    r2 = 1.0 - ss_res / ss_tot
    return {
        "c00_med_pct": float(np.median(rel_err[:, 0])),
        "c11_med_pct": float(np.median(rel_err[:, 1])),
        "c00_p90_pct": float(np.percentile(rel_err[:, 0], 90)),
        "c11_p90_pct": float(np.percentile(rel_err[:, 1], 90)),
        "c00_mean_pct": float(np.mean(rel_err[:, 0])),
        "c11_mean_pct": float(np.mean(rel_err[:, 1])),
        "r2_log_c00": float(r2[0]),
        "r2_log_c11": float(r2[1]),
    }


def eval_vae_latent_dim(norm_tr, norm_te, mx, mn, latent_dim, epochs=400, seed=42):
    """Quickly train a 10D -> latent_dim VAE on norm_tr and evaluate held-out norm_te C00/C11 error."""
    torch.manual_seed(seed)
    params = VAEParams(input_dim=10, encoder_hidden_dim=600, latent_dim=latent_dim, decoder_hidden_dim=600)
    vae = VariationalAutoencoder(params, seed=seed).float()
    tr32 = norm_tr.float()
    te32 = norm_te.float()
    opt = torch.optim.Adam(vae.parameters(), lr=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    vae.encoder.is_training = True
    N = tr32.shape[0]
    bs = 512
    for ep in range(epochs):
        perm = torch.randperm(N)
        for i in range(0, N, bs):
            b = tr32[perm[i : i + bs]]
            opt.zero_grad()
            p = vae(b)
            recon = ((b - p) ** 2).mean()
            kl = vae.encoder.kl * (N / b.shape[0])
            loss = recon + 1e-7 * kl
            loss.backward()
            opt.step()
        sched.step()
    vae.encoder.is_training = False
    vae.eval()
    with torch.no_grad():
        pred_te = renormalize_output(vae(te32).double(), mx, mn, DEFAULT_NORM_TYPES).numpy()
        true_te = renormalize_output(norm_te.double(), mx, mn, DEFAULT_NORM_TYPES).numpy()
    err_c00 = 100.0 * np.abs(pred_te[:, 6] - true_te[:, 6]) / np.maximum(true_te[:, 6], 1e-12)
    err_c11 = 100.0 * np.abs(pred_te[:, 7] - true_te[:, 7]) / np.maximum(true_te[:, 7], 1e-12)
    err_vf = 100.0 * np.abs(pred_te[:, 9] - true_te[:, 9]) / np.maximum(true_te[:, 9], 1e-12)
    err_per = 100.0 * np.abs(pred_te[:, 8] - true_te[:, 8]) / np.maximum(true_te[:, 8], 1e-12)
    return {
        "latent_dim": latent_dim,
        "c00_med_pct": float(np.median(err_c00)),
        "c11_med_pct": float(np.median(err_c11)),
        "vf_med_pct": float(np.median(err_vf)),
        "perim_med_pct": float(np.median(err_per)),
        "recon_mse_te": float(((vae(te32) - te32) ** 2).mean().item()),
    }


def main():
    ds = np.load(os.path.join(REPO_ROOT, "data", "dataset_7000.npz"))
    sp6 = ds["shape_params"]
    c00 = ds["c00"]
    c11 = ds["c11"]
    perim = ds["norm_perim"]
    area = ds["norm_area"]

    # Deterministic 85/15 split: 5899 train, 1000 held-out test
    rng = np.random.default_rng(2024)
    perm = rng.permutation(len(c00))
    te_idx = perm[:1000]
    tr_idx_all = perm[1000:]

    raw_all = np.hstack([sp6, c00[:, None], c11[:, None], perim[:, None], area[:, None]])
    norm_all, mx, mn = normalize_dataset(torch.tensor(raw_all, dtype=torch.float64), DEFAULT_NORM_TYPES)

    # =========================================================================
    # Part 1: Audit current 2D VAE (surrogate vs actual permeability on 100 random latent pts)
    # =========================================================================
    print("=== Part 1: Current 2D VAE Surrogate vs Actual 150x150 Homogenization (100 latent pts) ===", flush=True)
    vae, vmx, vmn = load_vae_bundle(os.path.join(REPO_ROOT, "data", "vae_bundle.pt"))
    z_test = np.clip(rng.normal(0.0, 1.0, (100, 2)), -2.5, 2.5)
    with torch.no_grad():
        ren = renormalize_output(vae.decoder(torch.tensor(z_test, dtype=torch.float64)), vmx, vmn, DEFAULT_NORM_TYPES).numpy()
    mstrs = ss.SuperShapes.from_6params(ren[:, :6])
    polys, _ = ss.super_shape_to_shapely_polygon(mstrs, prune_out_intersecting_shapes=False)
    true_vf = ss.compute_shapely_polygon_area(polys) / 4.0
    true_per = ss.compute_shapely_polygon_perimeter(polys) / 4.0
    imgs = ss.project_shapely_polygons_to_density(polys, 150, 150, True)
    c00_t, c11_t, _, _ = homogenize_batch_parallel(imgs, 150, 150, num_workers=16, threads_per_worker=1, mtype=-2, chunk_size=10)

    e_c00 = 100.0 * np.abs(ren[:, 6] - c00_t) / np.maximum(c00_t, 1e-12)
    e_c11 = 100.0 * np.abs(ren[:, 7] - c11_t) / np.maximum(c11_t, 1e-12)
    e_vf = 100.0 * np.abs(ren[:, 9] - true_vf) / np.maximum(true_vf, 1e-12)
    e_per = 100.0 * np.abs(ren[:, 8] - true_per) / np.maximum(true_per, 1e-12)
    print(f"  Baseline 2D VAE (100 random z): "
          f"C00 med={np.median(e_c00):.2f}% (P90={np.percentile(e_c00,90):.1f}%), "
          f"C11 med={np.median(e_c11):.2f}% (P90={np.percentile(e_c11,90):.1f}%), "
          f"vf med={np.median(e_vf):.2f}%, perim med={np.median(e_per):.2f}%", flush=True)

    # =========================================================================
    # Part 2: Latent Dimensionality Bottleneck Ablation (dz = 2, 3, 4, 6)
    # =========================================================================
    print("\n=== Part 2: VAE Latent Dimension Bottleneck Ablation (Held-out N_test=1000) ===", flush=True)
    vae_dim_results = []
    for dz in [2, 3, 4, 6]:
        r = eval_vae_latent_dim(norm_all[tr_idx_all], norm_all[te_idx], mx, mn, latent_dim=dz, epochs=400)
        vae_dim_results.append(r)
        print(f"  dz={dz}: recon_MSE={r['recon_mse_te']:.5f} | "
              f"C00 med={r['c00_med_pct']:.2f}%, C11 med={r['c11_med_pct']:.2f}%, "
              f"vf med={r['vf_med_pct']:.2f}%, perim med={r['perim_med_pct']:.2f}%", flush=True)

    # =========================================================================
    # Part 3: Sample Sufficiency Learning Curve (N = 500 .. 5899)
    #   Comparing (A) Raw 6D params -> ResNet vs (B) Physics-Informed Geometric Features -> ResNet
    # =========================================================================
    print("\n=== Part 3: Sample Sufficiency Learning Curve (N_train = 500..5899, N_test = 1000) ===", flush=True)
    t0 = time.time()
    X_geom_all = extract_geometry_features(sp6, num_angles=64)
    print(f"Extracted {X_geom_all.shape[1]}-dim geometric features for {len(sp6)} shapes in {time.time()-t0:.2f}s.", flush=True)

    # Raw 6D params + exact m_eff = 2*round(m)
    X_raw_all = np.column_stack([sp6, 2.0 * np.round(sp6[:, 2])])
    Y_logC_all = np.column_stack([np.log10(np.maximum(c00, 1e-12)), np.log10(np.maximum(c11, 1e-12))])

    sample_curve = []
    for n_tr in [500, 1000, 2000, 4000, len(tr_idx_all)]:
        sub = tr_idx_all[:n_tr]
        res_raw = train_and_eval_forward_model(
            X_raw_all[sub], Y_logC_all[sub], X_raw_all[te_idx], Y_logC_all[te_idx], epochs=350, hidden=256, blocks=3
        )
        res_geom = train_and_eval_forward_model(
            X_geom_all[sub], Y_logC_all[sub], X_geom_all[te_idx], Y_logC_all[te_idx], epochs=350, hidden=256, blocks=3
        )
        sample_curve.append({"n_train": int(n_tr), "raw_6d_resnet": res_raw, "geom_resnet": res_geom})
        print(
            f"  N_train={n_tr:4d} | Raw-6D ResNet: C00={res_raw['c00_med_pct']:5.2f}% (P90={res_raw['c00_p90_pct']:5.1f}%, R2={res_raw['r2_log_c00']:.4f}) | "
            f"Geom-ResNet: C00={res_geom['c00_med_pct']:5.2f}% (P90={res_geom['c00_p90_pct']:5.1f}%, R2={res_geom['r2_log_c00']:.4f}), "
            f"C11={res_geom['c11_med_pct']:5.2f}% (P90={res_geom['c11_p90_pct']:5.1f}%)",
            flush=True,
        )

    out = {
        "baseline_2d_vae_100z_vs_true": {
            "c00_med_pct": float(np.median(e_c00)), "c00_p90_pct": float(np.percentile(e_c00, 90)),
            "c11_med_pct": float(np.median(e_c11)), "c11_p90_pct": float(np.percentile(e_c11, 90)),
            "vf_med_pct": float(np.median(e_vf)), "perim_med_pct": float(np.median(e_per)),
        },
        "vae_latent_dim_ablation": vae_dim_results,
        "sample_sufficiency_curve": sample_curve,
    }
    with open(os.path.join(REPO_ROOT, "results", "surrogate_diagnosis.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved surrogate_diagnosis.json.", flush=True)


if __name__ == "__main__":
    main()
