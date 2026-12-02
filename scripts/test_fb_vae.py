"""Test exact TOMAS-main full-batch VAE training (matching vae/network.py & vae/train_vae.py)."""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from tomas import supershape as ss
from tomas.homogenizer import FastFluidHomogenizer
from tomas.vae_model import (
    VAEParams,
    VariationalAutoencoder,
    VAEField,
    DEFAULT_NORM_TYPES,
    normalize_dataset,
    renormalize_output,
    save_vae_bundle,
)


def train_exact_tomas_fullbatch(
    raw_mat: np.ndarray,
    num_epochs_f32: int = 4000,
    num_epochs_f64: int = 300,
    kl_factor: float = 1e-7,
    lr: float = 8e-3,
    seed: int = 1234,
):
    raw_t = torch.tensor(raw_mat, dtype=torch.float64)
    norm_data, max_feat, min_feat = normalize_dataset(raw_t, DEFAULT_NORM_TYPES)

    params = VAEParams(input_dim=10, encoder_hidden_dim=600, latent_dim=2, decoder_hidden_dim=600)
    vae = VariationalAutoencoder(params, seed=seed)

    # Phase 1: Full-batch float32 with exact TOMAS-main Adam(lr=8e-3) + gentle decay at the end
    vae.float()
    data32 = norm_data.float()
    vae.encoder.is_training = True
    opt = torch.optim.Adam(vae.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=num_epochs_f32, eta_min=5e-4)

    t0 = time.time()
    history = {"epoch": [], "recon_loss": [], "kl_loss": [], "loss": []}
    for ep in range(num_epochs_f32):
        opt.zero_grad()
        # Use exact TOMAS-main KL formula: (sigma^2 + mu^2 - log(sigma) - 0.5).sum()
        h = F.leaky_relu(vae.encoder.linear1(data32))
        h = F.leaky_relu(vae.encoder.linear2(h))
        mu = vae.encoder.linear3(h)
        log_sigma = torch.clamp(vae.encoder.linear4(h), min=-8.0, max=4.0)
        sigma = torch.exp(log_sigma)
        z = mu + sigma * torch.randn_like(mu)
        pred = vae.decoder(z)

        kl_loss = (sigma**2 + mu**2 - log_sigma - 0.5).sum()
        recon_loss = ((data32 - pred) ** 2).mean()
        loss = recon_loss + kl_factor * kl_loss
        loss.backward()
        opt.step()
        sched.step()

        history["epoch"].append(ep)
        history["recon_loss"].append(recon_loss.item())
        history["kl_loss"].append(kl_loss.item())
        history["loss"].append(loss.item())
        if ep % 500 == 0 or ep == num_epochs_f32 - 1:
            print(
                f"[FB32 {ep:4d}/{num_epochs_f32}] recon={recon_loss.item():.3e} "
                f"kl={kl_loss.item():.3e} total={loss.item():.3e} "
                f"z_std=({mu[:,0].std().item():.2f},{mu[:,1].std().item():.2f}) "
                f"sig_med={sigma.median().item():.3f} t={time.time()-t0:.1f}s",
                flush=True,
            )

    # Phase 2: Full-batch float64 polish
    vae.double()
    data64 = norm_data.double()
    opt64 = torch.optim.Adam(vae.parameters(), lr=5e-4)
    sched64 = torch.optim.lr_scheduler.CosineAnnealingLR(opt64, T_max=num_epochs_f64, eta_min=2e-5)
    for pe in range(num_epochs_f64):
        opt64.zero_grad()
        h = F.leaky_relu(vae.encoder.linear1(data64))
        h = F.leaky_relu(vae.encoder.linear2(h))
        mu = vae.encoder.linear3(h)
        log_sigma = torch.clamp(vae.encoder.linear4(h), min=-8.0, max=4.0)
        sigma = torch.exp(log_sigma)
        z = mu + sigma * torch.randn_like(mu) if pe < num_epochs_f64 - 100 else mu
        pred = vae.decoder(z)
        kl_loss = (sigma**2 + mu**2 - log_sigma - 0.5).sum()
        recon_loss = ((data64 - pred) ** 2).mean()
        loss = recon_loss + kl_factor * kl_loss
        loss.backward()
        opt64.step()
        sched64.step()
        history["epoch"].append(num_epochs_f32 + pe)
        history["recon_loss"].append(recon_loss.item())
        history["kl_loss"].append(kl_loss.item())
        history["loss"].append(loss.item())
        if pe % 100 == 0 or pe == num_epochs_f64 - 1:
            print(
                f"[FB64 {pe:4d}/{num_epochs_f64}] recon={recon_loss.item():.3e} "
                f"kl={kl_loss.item():.3e} total={loss.item():.3e} t={time.time()-t0:.1f}s",
                flush=True,
            )

    vae.encoder.is_training = False
    vae.eval()
    return vae, max_feat, min_feat, norm_data, history, time.time() - t0


if __name__ == "__main__":
    ds = np.load(os.path.join(REPO_ROOT, "data", "dataset_7000.npz"))
    raw_mat = np.hstack([
        ds["shape_params"],
        ds["c00"][:, None],
        ds["c11"][:, None],
        ds["norm_perim"][:, None],
        ds["norm_area"][:, None],
    ])
    vae, mx, mn, norm_data, hist, elapsed = train_exact_tomas_fullbatch(
        raw_mat, num_epochs_f32=4000, num_epochs_f64=300, kl_factor=1e-7, lr=8e-3, seed=1234
    )
    save_vae_bundle(os.path.join(REPO_ROOT, "data", "vae_bundle_fb.pt"), vae, mx, mn, hist)
    print(f"Saved vae_bundle_fb.pt in {elapsed:.1f}s ({elapsed/60:.2f} min).", flush=True)

    # Check smoothness of vf = 0.25 contour & global self-consistency!
    g = np.linspace(-3.0, 3.0, 200)
    Z1, Z2 = np.meshgrid(g, g)
    zg = torch.tensor(np.column_stack([Z1.ravel(), Z2.ravel()]), dtype=torch.float64)
    with torch.no_grad():
        ren = renormalize_output(vae.decoder(zg), mx, mn, DEFAULT_NORM_TYPES).numpy()
    vf = ren[:, 9]
    tr = ren[:, 6] + ren[:, 7]
    mask = np.abs(vf - 0.25) <= 0.001
    print(f"vf in 0.25 +/- 0.001 count: {mask.sum()}")
    if mask.sum() > 0:
        best_i = np.where(mask)[0][np.argmax(tr[mask])]
        sp6 = ren[best_i, :6]
        print(f"Best vf=0.25: z=({zg[best_i,0].item():.3f},{zg[best_i,1].item():.3f}), "
              f"pred C00={ren[best_i,6]:.5f}, C11={ren[best_i,7]:.5f}, tr={tr[best_i]:.5f}, "
              f"params={np.round(sp6, 4)}")
        hom = FastFluidHomogenizer(150, 150, mtype=-2)
        mstr = ss.SuperShapes.from_6params(sp6[None, :])
        polys, _ = ss.super_shape_to_shapely_polygon(mstr, prune_out_intersecting_shapes=False)
        img = ss.project_shapely_polygons_to_density(polys, 150, 150, True)[0]
        ch = hom.homogenize(img)
        print(f"  True 150x150: C00={ch[0,0]:.5f}, C11={ch[1,1]:.5f}, tr={ch[0,0]+ch[1,1]:.5f}, "
              f"true_vf={ss.compute_shapely_polygon_area(polys)[0]/4:.4f}")

        # 30-pt random latent self-consistency check
        rng = np.random.default_rng(123)
        zr = torch.tensor(np.clip(rng.normal(0, 1, (30, 2)), -2.5, 2.5), dtype=torch.float64)
        with torch.no_grad():
            rr = renormalize_output(vae.decoder(zr), mx, mn, DEFAULT_NORM_TYPES).numpy()
        errs = {"C00": [], "C11": [], "vf": [], "perim": []}
        for k in range(30):
            ms = ss.SuperShapes.from_6params(rr[k:k+1, :6])
            ps, _ = ss.super_shape_to_shapely_polygon(ms, prune_out_intersecting_shapes=False)
            ta = ss.compute_shapely_polygon_area(ps)[0] / 4.0
            tp = ss.compute_shapely_polygon_perimeter(ps)[0] / 4.0
            im = ss.project_shapely_polygons_to_density(ps, 150, 150, True)[0]
            c = hom.homogenize(im)
            errs["C00"].append(100*abs(rr[k,6]-c[0,0])/max(c[0,0],1e-12))
            errs["C11"].append(100*abs(rr[k,7]-c[1,1])/max(c[1,1],1e-12))
            errs["vf"].append(100*abs(rr[k,9]-ta)/max(ta,1e-12))
            errs["perim"].append(100*abs(rr[k,8]-tp)/max(tp,1e-12))
        hom.close()
        print("30-pt random latent median % err:", {k: round(float(np.median(v)), 2) for k, v in errs.items()})
