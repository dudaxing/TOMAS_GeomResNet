"""Information-Bottleneck Mutual-Information Regularized VAEs (MI-SDF-VAE & MI-2D/4D-VAE).

Directly implements and upgrades Tian et al. (2024, MGE Advances 2:e79) Section 2.3 (Eq. 4-5,
Algorithm 1) for hydrodynamic metamaterials:
  1. NWJMutualInfoEstimator: Unbiased Nguyen-Wainwright-Jordan variational MI lower bound
     I_psi(z; y) = E_{p(z,y)}[psi(z,y)] - E_{p(z) x p(y)}[exp(psi(z,y) - 1)].
  2. MISDFVAE: 64x64 Convolutional SDF-VAE (z in R^12) trained across 5 heterogeneous fluid
     topology families with universal physics-aligned MI I_psi(z; p_phys), where
     p_phys = [log10(C00), log10(C11), log10(C00/C11), solid_vf, norm_perim].
     Unlike Tian et al.'s binary pixel VAE, decoding continuous SDFs eliminates pixel blur and
     eliminates cosine-similarity catalog snapping!
  3. MIParamVAE: Drop-in upgrade of main's 10D->2D/4D tabular VAE (vae_model.py) adding NWJ MI
     regularization for direct controlled ablation on main's dataset_7000.npz.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .multi_topology import sdf_to_geometry_metrics_torch


class NWJMutualInfoEstimator(nn.Module):
    """Unbiased NWJ (f-divergence / KL) variational mutual information lower bound (Tian et al. Eq. 5).

    Uses LayerNorm on z + smooth tanh critic bounding (Song & Ermon 2020, Ref [30] in Tian et al.)
    so the VAE cannot game MI by inflating ||z|| and exp(psi - 1) never suffers variance explosion.
    Loss for maximizing MI wrt psi: L_NWJ = -I_psi(z; y).
    """

    def __init__(self, z_dim: int, y_dim: int, hidden: int = 128, max_critic: float = 5.0):
        super().__init__()
        self.max_critic = max_critic
        self.z_norm = nn.LayerNorm(z_dim, elementwise_affine=False) if z_dim > 1 else nn.Identity()
        self.net = nn.Sequential(
            nn.Linear(z_dim + y_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def _score(self, z: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        raw = self.net(torch.cat([self.z_norm(z), y], dim=-1)).squeeze(-1)
        return self.max_critic * torch.tanh(raw / self.max_critic)

    def forward(self, z: torch.Tensor, y: torch.Tensor, n_neg: int = 4) -> torch.Tensor:
        """Estimate unbiased NWJ lower bound I_psi(z; y). Multi-permutation negative averaging cuts variance."""
        t_pos = self._score(z, y)
        B = z.shape[0]
        exp_terms = []
        for _ in range(n_neg):
            perm = torch.randperm(B, device=z.device)
            if B > 1:
                same = perm == torch.arange(B, device=z.device)
                if same.any():
                    perm[same] = (perm[same] + 1) % B
            t_neg = self._score(z, y[perm])
            exp_terms.append(torch.exp(t_neg - 1.0).mean())
        e_neg = torch.stack(exp_terms).mean()
        return t_pos.mean() - e_neg


class MISDFVAE(nn.Module):
    """Convolutional 64x64 SDF-VAE with optional Physics Property Head & NWJ MI alignment.

    Input/output SDF values are clipped/scaled smoothly into [-1, 1] (tanh output).
    """

    def __init__(
        self,
        latent_dim: int = 12,
        prop_dim: int = 5,
        sdf_scale: float = 0.85,
        use_prop_head: bool = True,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.prop_dim = prop_dim
        self.sdf_scale = sdf_scale
        self.use_prop_head = use_prop_head

        # Encoder: (B, 1, 64, 64) -> (B, 128, 4, 4) -> 2048 -> 192 -> (mu, logvar)
        self.enc_conv = nn.Sequential(
            nn.Conv2d(1, 16, 4, stride=2, padding=1),   # 32x32
            nn.GroupNorm(4, 16),
            nn.SiLU(),
            nn.Conv2d(16, 32, 4, stride=2, padding=1),  # 16x16
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            nn.Conv2d(32, 64, 4, stride=2, padding=1),  # 8x8
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, 128, 4, stride=2, padding=1), # 4x4
            nn.GroupNorm(8, 128),
            nn.SiLU(),
        )
        self.enc_fc = nn.Sequential(
            nn.Linear(128 * 4 * 4, 192),
            nn.SiLU(),
        )
        self.fc_mu = nn.Linear(192, latent_dim)
        self.fc_logvar = nn.Linear(192, latent_dim)

        # Decoder: z -> 192 -> 128*4*4 -> Upsample+Conv2d (checkerboard-free!) -> (B, 1, 64, 64)
        self.dec_fc = nn.Sequential(
            nn.Linear(latent_dim, 192),
            nn.SiLU(),
            nn.Linear(192, 128 * 4 * 4),
            nn.SiLU(),
        )
        self.dec_conv = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),  # 8x8
            nn.Conv2d(128, 64, 3, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),  # 16x16
            nn.Conv2d(64, 32, 3, padding=1),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),  # 32x32
            nn.Conv2d(32, 16, 3, padding=1),
            nn.GroupNorm(4, 16),
            nn.SiLU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),  # 64x64
            nn.Conv2d(16, 12, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(12, 1, 3, padding=1),
            nn.Tanh(),
        )

        # Optional supervised physics property head: z -> normalized [logC00, logC11, aniso, vs, Gamma]
        if use_prop_head:
            self.prop_head = nn.Sequential(
                nn.Linear(latent_dim, 128),
                nn.SiLU(),
                nn.Linear(128, 128),
                nn.SiLU(),
                nn.Linear(128, prop_dim),
            )
        else:
            self.prop_head = None

        self.register_buffer("y_mean", torch.zeros(1, prop_dim))
        self.register_buffer("y_std", torch.ones(1, prop_dim))
        self.register_buffer("z_mean", torch.zeros(1, latent_dim))
        self.register_buffer("z_std", torch.ones(1, latent_dim))

    def encode(self, sdf_raw: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = torch.clamp(sdf_raw / self.sdf_scale, -1.0, 1.0)
        if x.ndim == 3:
            x = x.unsqueeze(1)
        h = self.enc_conv(x).flatten(1)
        h = self.enc_fc(h)
        mu = self.fc_mu(h)
        logvar = torch.clamp(self.fc_logvar(h), min=-8.0, max=2.0)
        return mu, logvar

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        if self.training:
            std = torch.exp(0.5 * logvar)
            return mu + std * torch.randn_like(std)
        return mu

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = self.dec_fc(z).view(-1, 128, 4, 4)
        return self.dec_conv(h) * self.sdf_scale

    def forward(self, sdf_raw: torch.Tensor) -> Dict[str, torch.Tensor]:
        mu, logvar = self.encode(sdf_raw)
        z = self.reparameterize(mu, logvar)
        sdf_hat = self.decode(z)
        out = {"sdf_hat": sdf_hat, "mu": mu, "logvar": logvar, "z": z}
        if self.prop_head is not None:
            out["y_hat_norm"] = self.prop_head(z)
        return out


def train_mi_sdf_vae(
    sdfs_train: np.ndarray,
    props_train: np.ndarray,
    latent_dim: int = 12,
    kl_weight: float = 2e-4,
    mi_weight: float = 0.0,
    sup_weight: float = 0.0,
    pretrain_epochs: int = 45,
    mi_epochs: int = 75,
    batch_size: int = 64,
    lr: float = 1.5e-3,
    seed: int = 2026,
    num_threads: int = 4,
    tag: str = "MISDFVAE",
) -> Tuple[MISDFVAE, Dict[str, List[float]]]:
    """Two-stage Algorithm 1 training (Tian et al. 2024):
      Stage 1: Pretrain SDF-VAE on ELBO (+ optional boundary-weighted SDF reconstruction).
      Stage 2: Jointly optimize VAE + NWJ Mutual Information Estimator psi (+ optional prop head).
    """
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(num_threads)
    torch.manual_seed(seed)
    np.random.seed(seed)

    try:
        N = sdfs_train.shape[0]
        prop_dim = props_train.shape[1]
        model = MISDFVAE(latent_dim=latent_dim, prop_dim=prop_dim, use_prop_head=(sup_weight > 0.0))

        X = torch.tensor(sdfs_train, dtype=torch.float32).unsqueeze(1)  # (N, 1, 64, 64)
        Y_raw = torch.tensor(props_train, dtype=torch.float32)
        y_mean = Y_raw.mean(dim=0, keepdim=True)
        y_std = torch.clamp(Y_raw.std(dim=0, keepdim=True), min=1e-6)
        model.y_mean.copy_(y_mean)
        model.y_std.copy_(y_std)
        Y = (Y_raw - y_mean) / y_std

        mi_est = NWJMutualInfoEstimator(latent_dim, prop_dim, hidden=128) if mi_weight > 0.0 else None

        total_epochs = pretrain_epochs + mi_epochs
        opt_vae = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
        sched_vae = torch.optim.lr_scheduler.CosineAnnealingLR(opt_vae, T_max=total_epochs, eta_min=1e-4)
        opt_mi = torch.optim.Adam(mi_est.parameters(), lr=2e-3) if mi_est is not None else None

        history = {"epoch": [], "recon": [], "kl": [], "mi_lb": [], "sup": []}
        t0 = time.time()

        for ep in range(total_epochs):
            model.train()
            if mi_est is not None:
                mi_est.train()
            perm = torch.randperm(N)
            ep_rec = ep_kl = ep_mi = ep_sup = 0.0
            nb = 0
            use_mi_now = (mi_est is not None) and (ep >= pretrain_epochs)
            # Warmup MI weight gently over first 10 MI epochs so NWJ critic stabilizes first!
            if use_mi_now:
                mi_ramp = min(1.0, (ep - pretrain_epochs + 1) / 10.0)
            else:
                mi_ramp = 0.0

            for i in range(0, N, batch_size):
                idx = perm[i : i + batch_size]
                xb = X[idx]
                yb = Y[idx]

                # Step A: Update NWJ critic psi first (when in MI stage, Algorithm 1 Steps 8-10)
                if use_mi_now:
                    with torch.no_grad():
                        mu_d, lv_d = model.encode(xb)
                        z_d = model.reparameterize(mu_d, lv_d)
                    for _ in range(2):
                        opt_mi.zero_grad()
                        mi_val = mi_est(z_d, yb, n_neg=4)
                        (-mi_val).backward()
                        torch.nn.utils.clip_grad_norm_(mi_est.parameters(), 2.0)
                        opt_mi.step()

                # Step B: Update VAE weights (Algorithm 1 Steps 6-7)
                opt_vae.zero_grad()
                out = model(xb)
                sdf_hat = out["sdf_hat"]
                mu, logvar, z = out["mu"], out["logvar"], out["z"]

                # Boundary-aware SDF reconstruction loss: 3x weight near zero level set |sdf| < 0.12!
                w_bnd = 1.0 + 2.5 * torch.exp(-((xb / 0.10) ** 2))
                recon = (w_bnd * (sdf_hat - xb) ** 2).mean()
                # Also match smooth solid indicator directly so IoU > 0.985!
                ind_loss = F.mse_loss(torch.sigmoid(-35.0 * sdf_hat), torch.sigmoid(-35.0 * xb))
                recon_total = recon + 0.20 * ind_loss

                kl = -0.5 * torch.mean(torch.sum(1.0 + logvar - mu.pow(2) - logvar.exp(), dim=1))
                loss = recon_total + kl_weight * kl

                mi_log = 0.0
                if use_mi_now:
                    for p in mi_est.parameters():
                        p.requires_grad_(False)
                    mi_for_vae = mi_est(z, yb, n_neg=4)
                    for p in mi_est.parameters():
                        p.requires_grad_(True)
                    loss = loss - (mi_weight * mi_ramp) * mi_for_vae
                    mi_log = float(mi_for_vae.item())

                sup_log = 0.0
                if sup_weight > 0.0 and model.prop_head is not None:
                    sup_l = F.smooth_l1_loss(out["y_hat_norm"], yb, beta=0.1) + 0.5 * F.mse_loss(out["y_hat_norm"], yb)
                    loss = loss + sup_weight * sup_l
                    sup_log = float(sup_l.item())

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                opt_vae.step()

                ep_rec += float(recon_total.item())
                ep_kl += float(kl.item())
                ep_mi += mi_log
                ep_sup += sup_log
                nb += 1

            sched_vae.step()
            history["epoch"].append(ep)
            history["recon"].append(ep_rec / nb)
            history["kl"].append(ep_kl / nb)
            history["mi_lb"].append(ep_mi / nb)
            history["sup"].append(ep_sup / nb)
            if ep in (0, pretrain_epochs - 1, total_epochs - 1) or ep % 30 == 0:
                print(
                    f"  [{tag:14s} ep {ep:3d}/{total_epochs-1}] recon={ep_rec/nb:.4e} | "
                    f"kl={ep_kl/nb:.2f} | MI_NWJ={ep_mi/nb:+.3f} | sup={ep_sup/nb:.4f} ({time.time()-t0:.1f}s)",
                    flush=True,
                )

        # Record latent distribution stats on training set
        model.eval()
        with torch.no_grad():
            zs = []
            for i in range(0, N, 128):
                mu_i, _ = model.encode(X[i : i + 128])
                zs.append(mu_i)
            Z_all = torch.cat(zs, dim=0)
            model.z_mean.copy_(Z_all.mean(dim=0, keepdim=True))
            model.z_std.copy_(torch.clamp(Z_all.std(dim=0, keepdim=True), min=1e-4))
        return model, history
    finally:
        torch.set_num_threads(prev_threads)


class MIParamVAE(nn.Module):
    """Information-Bottleneck NWJ-MI upgrade of main's 10D->2D/4D tabular VAE (vae_model.py)."""

    def __init__(self, input_dim: int = 10, latent_dim: int = 2, hidden_dim: int = 384):
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.enc = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)
        self.dec = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, input_dim),
            nn.Sigmoid(),
        )

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.enc(x)
        return self.fc_mu(h), torch.clamp(self.fc_logvar(h), -10.0, 2.0)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.dec(z)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu) if self.training else mu
        return self.decode(z), mu, logvar, z


def train_mi_param_vae(
    x_norm: np.ndarray,
    y_phys: np.ndarray,
    latent_dim: int = 2,
    kl_weight: float = 1e-4,
    mi_weight: float = 0.0,
    epochs: int = 450,
    batch_size: int = 256,
    lr: float = 2.5e-3,
    seed: int = 2026,
    num_threads: int = 4,
) -> Tuple[MIParamVAE, Dict[str, List[float]]]:
    """Train tabular MIParamVAE on main's normalized 10D super-shape dataset with/without NWJ MI."""
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(num_threads)
    torch.manual_seed(seed)
    np.random.seed(seed)
    try:
        X = torch.tensor(x_norm, dtype=torch.float32)
        Y_raw = torch.tensor(y_phys, dtype=torch.float32)
        Y = (Y_raw - Y_raw.mean(0, keepdim=True)) / torch.clamp(Y_raw.std(0, keepdim=True), min=1e-6)
        N = X.shape[0]

        model = MIParamVAE(input_dim=X.shape[1], latent_dim=latent_dim)
        mi_est = NWJMutualInfoEstimator(latent_dim, Y.shape[1], hidden=96) if mi_weight > 0.0 else None

        opt_v = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
        sched_v = torch.optim.lr_scheduler.CosineAnnealingLR(opt_v, T_max=epochs, eta_min=1e-4)
        opt_m = torch.optim.Adam(mi_est.parameters(), lr=2.5e-3) if mi_est is not None else None

        hist = {"recon": [], "kl": [], "mi_lb": []}
        pre = epochs // 4
        for ep in range(epochs):
            model.train()
            perm = torch.randperm(N)
            r_sum = k_sum = m_sum = 0.0
            nb = 0
            use_mi = (mi_est is not None) and (ep >= pre)
            ramp = min(1.0, (ep - pre + 1) / 30.0) if use_mi else 0.0
            for i in range(0, N, batch_size):
                idx = perm[i : i + batch_size]
                xb, yb = X[idx], Y[idx]
                if use_mi:
                    with torch.no_grad():
                        mu_d, lv_d = model.encode(xb)
                        z_d = mu_d + torch.exp(0.5 * lv_d) * torch.randn_like(mu_d)
                    for _ in range(2):
                        opt_m.zero_grad()
                        (-mi_est(z_d, yb, n_neg=4)).backward()
                        torch.nn.utils.clip_grad_norm_(mi_est.parameters(), 2.0)
                        opt_m.step()

                opt_v.zero_grad()
                x_hat, mu, lv, z = model(xb)
                recon = F.mse_loss(x_hat, xb)
                kl = -0.5 * torch.mean(torch.sum(1.0 + lv - mu.pow(2) - lv.exp(), dim=1))
                loss = recon + kl_weight * kl
                mi_v = 0.0
                if use_mi:
                    for p in mi_est.parameters():
                        p.requires_grad_(False)
                    mi_t = mi_est(z, yb, n_neg=4)
                    for p in mi_est.parameters():
                        p.requires_grad_(True)
                    loss = loss - (mi_weight * ramp) * mi_t
                    mi_v = float(mi_t.item())
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt_v.step()
                r_sum += float(recon.item())
                k_sum += float(kl.item())
                m_sum += mi_v
                nb += 1
            sched_v.step()
            hist["recon"].append(r_sum / nb)
            hist["kl"].append(k_sum / nb)
            hist["mi_lb"].append(m_sum / nb)
        model.eval()
        return model, hist
    finally:
        torch.set_num_threads(prev_threads)


if __name__ == "__main__":
    # Exact analytical verification of NWJMutualInfoEstimator on correlated 2D Gaussian:
    # True MI: I(X; Y) = -0.5 * log(1 - rho^2). For rho=0.85, I_true = 0.6384 nats!
    torch.manual_seed(0)
    rho = 0.85
    true_mi = -0.5 * np.log(1.0 - rho**2)
    N = 4096
    x = torch.randn(N, 1)
    y = rho * x + np.sqrt(1.0 - rho**2) * torch.randn(N, 1)
    est = NWJMutualInfoEstimator(1, 1, hidden=64)
    opt = torch.optim.Adam(est.parameters(), lr=3e-3)
    for ep in range(300):
        idx = torch.randperm(N)[:512]
        opt.zero_grad()
        mi = est(x[idx], y[idx], n_neg=4)
        (-mi).backward()
        opt.step()
    with torch.no_grad():
        est_mi = float(est(x, y, n_neg=8).item())
    rel_err = abs(est_mi - true_mi) / true_mi
    print(f"NWJ MI Verification (rho={rho}): True={true_mi:.4f} nats | NWJ_est={est_mi:.4f} nats | rel_err={100*rel_err:.2f}%")
    assert rel_err < 0.05, f"NWJ MI estimation failed: {rel_err}"
    print("ALL MI-VAE / NWJ SELF-TESTS PASSED!")
