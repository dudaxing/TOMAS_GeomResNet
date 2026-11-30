"""Physics-Informed Zero-Bottleneck Differentiable Surrogates for Hexagonal Lattices.

Supports BOTH modeling paradigms on the 60-degree equilateral hexagonal lattice (A_hex = 1.0):
  1. Phase 1 — HexLocalResNetEnsemble ('local'):
       6D super-shape (a, b, m, n1, n2, n3) at theta=0 -> (C00, C11, exact_vf, exact_norm_perim, std).
       Matches TOMAS local-frame rotation R(theta) C^{-1} R(theta)^T for controlled A/B comparison
       against the square-lattice baseline.
  2. Phase 2 — HexGlobalTensorResNetEnsemble ('global'):
       7D (a, b, m, n1, n2, n3, theta_in) inside a GLOBALLY FIXED hexagonal lattice -> guaranteed-SPD
       full 2x2 symmetric permeability tensor (C00, C11, C01, exact_vf, exact_norm_perim, std):
           C00 = 10^{y0},  C11 = 10^{y1},  C01 = 0.995 * tanh(y2) * sqrt(C00 * C11)
       Eliminates local-lattice-rotation mismatch when reconstructing globally staggered pin-fin arrays!
       Includes exact D6 hexagonal symmetry group data augmentation (6x zero-error training multiplier).
"""

from typing import Optional, Tuple
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .geom_resnet_surrogate import _SingleGeomResNet


HEX_PITCH_EQ_AREA = float(np.sqrt(2.0 / np.sqrt(3.0)))        # ~1.07456993 (A_hex = 1.0)
HEX_ROW_SPACING_EQ_AREA = float(0.5 * np.sqrt(3.0) * HEX_PITCH_EQ_AREA)  # ~0.93060486


class HexGeometryLayer(nn.Module):
    """100% differentiable float64 hexagonal-lattice geometry & Stokes throat feature extractor.

    Uses 144 lab-frame angles (exact multiple of 6, 12, 24 -> aligns with 0/30/60/90/120/150 deg axes!)
    and 288 high-resolution boundary points for exact shoelace area, perimeter, 6-axis hexagonal
    fluid throat gaps, lubrication slit conductances, and lab-frame inertia tensor (<x^2>, <y^2>, <xy>).
    """

    def __init__(self, num_angles: int = 144, num_hi: int = 288):
        super().__init__()
        self.num_angles = num_angles
        self.num_hi = num_hi
        th_lo = torch.linspace(0.0, 2.0 * np.pi, num_angles + 1, dtype=torch.float64)[:-1]
        th_hi = torch.linspace(0.0, 2.0 * np.pi, num_hi + 1, dtype=torch.float64)[:-1]
        self.register_buffer("th_lo", th_lo)
        self.register_buffer("th_hi", th_hi)
        self.register_buffer("cos_lo", torch.cos(th_lo))
        self.register_buffer("sin_lo", torch.sin(th_lo))
        self.register_buffer("cos_hi", torch.cos(th_hi))
        self.register_buffer("sin_hi", torch.sin(th_hi))
        self.register_buffer("cos2_lo", torch.cos(2.0 * th_lo))
        self.register_buffer("sin2_lo", torch.sin(2.0 * th_lo))
        self.register_buffer("cos4_lo", torch.cos(4.0 * th_lo))
        self.register_buffer("sin4_lo", torch.sin(4.0 * th_lo))
        self.register_buffer("cos6_lo", torch.cos(6.0 * th_lo))
        self.register_buffer("sin6_lo", torch.sin(6.0 * th_lo))

        # 3 nearest-neighbor hexagonal lattice directions (0, 60, 120 deg) & 3 row normals (30, 90, 150 deg)
        psi_nn = torch.deg2rad(torch.tensor([0.0, 60.0, 120.0], dtype=torch.float64))
        psi_rn = torch.deg2rad(torch.tensor([90.0, 150.0, 30.0], dtype=torch.float64))
        self.register_buffer("dir_nn_cos", torch.cos(psi_nn))  # (3,)
        self.register_buffer("dir_nn_sin", torch.sin(psi_nn))
        self.register_buffer("dir_rn_cos", torch.cos(psi_rn))  # (3,)
        self.register_buffer("dir_rn_sin", torch.sin(psi_rn))

    def _compute_radius(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        m_eff: torch.Tensor,
        n1: torch.Tensor,
        n2: torch.Tensor,
        n3: torch.Tensor,
        alpha: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate super-shape r(alpha) where alpha has shape (B, K)."""
        eps_abs = 1e-8
        arg = 0.25 * m_eff.unsqueeze(1) * alpha
        c_abs = torch.sqrt(torch.cos(arg) ** 2 + eps_abs**2)
        s_abs = torch.sqrt(torch.sin(arg) ** 2 + eps_abs**2)
        t1 = torch.pow(c_abs / a.unsqueeze(1), n2.unsqueeze(1))
        t2 = torch.pow(s_abs / b.unsqueeze(1), n3.unsqueeze(1))
        return torch.pow(t1 + t2 + 1e-16, -1.0 / n1.unsqueeze(1))

    def forward(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        m: torch.Tensor,
        n1: torch.Tensor,
        n2: torch.Tensor,
        n3: torch.Tensor,
        theta: Optional[torch.Tensor] = None,
        use_ste_round_m: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (features_210, exact_solid_vf, exact_norm_perim) for equal-area A_hex=1.0 cell."""
        if use_ste_round_m:
            m_round = torch.round(m)
            m_eff = 2.0 * (m_round - m).detach() + 2.0 * m
        else:
            m_eff = 2.0 * m

        if theta is None:
            theta = torch.zeros_like(a)

        # Evaluate obstacle boundary at fixed lab-frame angles: body angle = lab_angle - theta
        alpha_lo = self.th_lo.unsqueeze(0) - theta.unsqueeze(1)
        r_lo = self._compute_radius(a, b, m_eff, n1, n2, n3, alpha_lo)
        # Safe radial clamp inside hexagonal circumradius (1.2408 in super-shape coords)
        r_lo = torch.clamp(r_lo, max=HEX_PITCH_EQ_AREA)

        alpha_hi = self.th_hi.unsqueeze(0) - theta.unsqueeze(1)
        r_hi = self._compute_radius(a, b, m_eff, n1, n2, n3, alpha_hi)
        r_hi = torch.clamp(r_hi, max=HEX_PITCH_EQ_AREA)

        # Lab-frame coordinates in [-1, 1] super-shape scale (physical = 0.5 * ss)
        x_hi = r_hi * self.cos_hi.unsqueeze(0)
        y_hi = r_hi * self.sin_hi.unsqueeze(0)
        x_next = torch.roll(x_hi, shifts=-1, dims=1)
        y_next = torch.roll(y_hi, shifts=-1, dims=1)

        # Exact solid volume fraction (A_phys / A_hex = (0.25 * A_ss) / 1.0 = A_ss / 4.0)
        signed_2area = torch.sum(x_hi * y_next - x_next * y_hi, dim=1)
        area = 0.5 * torch.sqrt(signed_2area**2 + 1e-24) / 4.0
        fluid_vf = torch.clamp(1.0 - area, min=1e-4)

        # Exact normalized perimeter (P_ss / 4.0 -> unit-cell physical perimeter = 2.0 * perim)
        seg_len = torch.sqrt((x_next - x_hi) ** 2 + (y_next - y_hi) ** 2 + 1e-20)
        perim = torch.sum(seg_len, dim=1) / 4.0

        # Physical coordinates (scaled by 0.5 for A_hex = 1.0 unit cell)
        xp = 0.5 * x_hi
        yp = 0.5 * y_hi

        # Directional spans & fluid throat gaps along all 3 hex lattice axes (0, 60, 120)
        # and 3 perpendicular row-normal axes (90, 150, 30)
        # proj_nn: (B, 3, K)
        proj_nn = xp.unsqueeze(1) * self.dir_nn_cos.view(1, 3, 1) + yp.unsqueeze(1) * self.dir_nn_sin.view(1, 3, 1)
        proj_rn = xp.unsqueeze(1) * self.dir_rn_cos.view(1, 3, 1) + yp.unsqueeze(1) * self.dir_rn_sin.view(1, 3, 1)

        span_nn = torch.clamp(torch.amax(proj_nn, dim=2) - torch.amin(proj_nn, dim=2), min=1e-5)  # (B, 3)
        span_rn = torch.clamp(torch.amax(proj_rn, dim=2) - torch.amin(proj_rn, dim=2), min=1e-5)  # (B, 3)

        # Throat gaps between nearest-neighbor pillars along 0/60/120 (center spacing = L_h)
        gap_nn = torch.clamp(HEX_PITCH_EQ_AREA - span_nn, min=1e-4)           # (B, 3)
        # Straight row channel width perpendicular to 0/60/120 rows (row spacing = sqrt(3)/2 * L_h)
        gap_rn = torch.clamp(HEX_ROW_SPACING_EQ_AREA - span_rn, min=1e-4)     # (B, 3)

        slit_nn = (gap_rn**3) / (span_nn + 0.05)  # Poiseuille conductance along the 3 hex channels!
        slit_rn = (gap_nn**3) / (span_rn + 0.05)  # Cross-row throat conductance

        # Kozeny-Carman & shape compactness
        kc = (fluid_vf**3) / (perim**2 + 1e-4)
        circularity = (np.pi * area) / (perim**2 + 1e-5)
        x_span = span_nn[:, 0]
        y_span = span_rn[:, 0]
        rect_fill = area / (x_span * y_span + 1e-5)

        # Lab-frame boundary inertia tensor (<x^2>, <y^2>, <xy>) -> directly couples to (C00, C11, C01)!
        x2_mom = torch.mean(x_hi**2, dim=1)
        y2_mom = torch.mean(y_hi**2, dim=1)
        xy_mom = torch.mean(x_hi * y_hi, dim=1)

        r_mean = torch.mean(r_lo, dim=1)
        r_std = torch.sqrt(torch.mean((r_lo - r_mean.unsqueeze(1)) ** 2, dim=1) + 1e-16)
        r_max = torch.amax(r_lo, dim=1)
        r_min = torch.amin(r_lo, dim=1)
        r_ratio = r_min / (r_max + 1e-5)

        c2 = torch.mean(r_lo * self.cos2_lo.unsqueeze(0), dim=1)
        s2 = torch.mean(r_lo * self.sin2_lo.unsqueeze(0), dim=1)
        c4 = torch.mean(r_lo * self.cos4_lo.unsqueeze(0), dim=1)
        s4 = torch.mean(r_lo * self.sin4_lo.unsqueeze(0), dim=1)
        c6 = torch.mean(r_lo * self.cos6_lo.unsqueeze(0), dim=1)
        s6 = torch.mean(r_lo * self.sin6_lo.unsqueeze(0), dim=1)

        ab_ratio_log = torch.log10(torch.clamp(a, min=1e-4) / torch.clamp(b, min=1e-4))
        m_feat = m_eff / 22.0

        # Collect 66 physics scalars
        scalars_base = torch.stack([
            area,
            torch.log10(torch.clamp(area, min=1e-6)),
            fluid_vf,
            torch.log10(fluid_vf),
            perim,
            torch.log10(torch.clamp(perim, min=1e-6)),
            kc,
            torch.log10(torch.clamp(kc, min=1e-8)),
            torch.log10(x_span / y_span),
            rect_fill,
            circularity,
            x2_mom,
            y2_mom,
            xy_mom,
            r_mean,
            r_std,
            r_max,
            r_min,
            r_ratio,
            c2, s2, c4, s4, c6, s6,
            m_feat,
            a, b, ab_ratio_log,
            n1 / 10.0, n2 / 10.0, n3 / 10.0,
            torch.cos(2.0 * theta),
            torch.sin(2.0 * theta),
            torch.cos(6.0 * theta),
            torch.sin(6.0 * theta),
        ], dim=1)  # (B, 36)

        hex_gaps = torch.cat([
            span_nn, span_rn,                         # 6
            gap_nn, gap_rn,                           # 6
            torch.log10(gap_nn), torch.log10(gap_rn), # 6
            gap_nn**3, gap_rn**3,                     # 6
            torch.log10(torch.clamp(slit_nn, min=1e-12)),
            torch.log10(torch.clamp(slit_rn, min=1e-12)),  # 6
        ], dim=1)  # (B, 30)

        feats = torch.cat([r_lo, scalars_base, hex_gaps], dim=1)  # 144 + 36 + 30 = 210 dims!
        return feats, area, perim


class HexLocalResNetEnsemble(nn.Module):
    """Phase 1: Hexagonal local-frame surrogate (theta=0, diagonal C00/C11, exact area/perim)."""

    def __init__(self, in_dim: int = 210, hidden: int = 256, num_blocks: int = 4, num_models: int = 5):
        super().__init__()
        self.in_dim = in_dim
        self.hidden = hidden
        self.num_blocks = num_blocks
        self.num_models = num_models
        self.geom = HexGeometryLayer(num_angles=144, num_hi=288)
        self.models = nn.ModuleList([
            _SingleGeomResNet(in_dim=in_dim, out_dim=2, hidden=hidden, num_blocks=num_blocks, dtype=torch.float64)
            for _ in range(num_models)
        ])
        self.register_buffer("x_mean", torch.zeros((1, in_dim), dtype=torch.float64))
        self.register_buffer("x_std", torch.ones((1, in_dim), dtype=torch.float64))
        self.register_buffer("y_mean", torch.zeros((1, 2), dtype=torch.float64))
        self.register_buffer("y_std", torch.ones((1, 2), dtype=torch.float64))

    def predict_logC_from_feats(self, feats: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        xn = (feats - self.x_mean) / self.x_std
        preds = torch.stack([m(xn) for m in self.models], dim=0)
        logC = preds.mean(dim=0) * self.y_std + self.y_mean
        logC_std = preds.std(dim=0) * self.y_std
        return logC, logC_std

    def forward(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        m: torch.Tensor,
        n1: torch.Tensor,
        n2: torch.Tensor,
        n3: torch.Tensor,
        use_ste_round_m: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        feats, area, perim = self.geom(a, b, m, n1, n2, n3, theta=None, use_ste_round_m=use_ste_round_m)
        logC, logC_std = self.predict_logC_from_feats(feats)
        logC = torch.clamp(logC, min=-6.0, max=0.5)
        C00 = torch.pow(10.0, logC[:, 0])
        C11 = torch.pow(10.0, logC[:, 1])
        return C00, C11, area, perim, logC_std


class HexGlobalTensorResNetEnsemble(nn.Module):
    """Phase 2: Globally fixed hexagonal-lattice full-tensor surrogate (guaranteed SPD C00, C11, C01).

    Parameterization:
      y0 = log10(C00),  y1 = log10(C11),  y2 = atanh(rho / 0.995)
      -> C00 = 10^{y0} > 0,  C11 = 10^{y1} > 0,  C01 = 0.995 * tanh(y2) * sqrt(C00 * C11)
      -> det(C) = C00 * C11 * (1 - rho^2) >= 0.009975 * C00 * C11 > 0 ALWAYS!
    """

    RHO_MAX = 0.995

    def __init__(self, in_dim: int = 210, hidden: int = 256, num_blocks: int = 4, num_models: int = 5):
        super().__init__()
        self.in_dim = in_dim
        self.hidden = hidden
        self.num_blocks = num_blocks
        self.num_models = num_models
        self.geom = HexGeometryLayer(num_angles=144, num_hi=288)
        self.models = nn.ModuleList([
            _SingleGeomResNet(in_dim=in_dim, out_dim=3, hidden=hidden, num_blocks=num_blocks, dtype=torch.float64)
            for _ in range(num_models)
        ])
        self.register_buffer("x_mean", torch.zeros((1, in_dim), dtype=torch.float64))
        self.register_buffer("x_std", torch.ones((1, in_dim), dtype=torch.float64))
        self.register_buffer("y_mean", torch.zeros((1, 3), dtype=torch.float64))
        self.register_buffer("y_std", torch.ones((1, 3), dtype=torch.float64))

    def predict_raw_from_feats(self, feats: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        xn = (feats - self.x_mean) / self.x_std
        preds = torch.stack([m(xn) for m in self.models], dim=0)  # (M, B, 3)
        raw = preds.mean(dim=0) * self.y_std + self.y_mean
        raw_std = preds.std(dim=0) * self.y_std
        return raw, raw_std

    def forward(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        m: torch.Tensor,
        n1: torch.Tensor,
        n2: torch.Tensor,
        n3: torch.Tensor,
        theta: torch.Tensor,
        use_ste_round_m: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (C00, C11, C01, exact_solid_vf, exact_norm_perim, raw_uncertainty)."""
        feats, area, perim = self.geom(a, b, m, n1, n2, n3, theta=theta, use_ste_round_m=use_ste_round_m)
        raw, raw_std = self.predict_raw_from_feats(feats)
        logC00 = torch.clamp(raw[:, 0], min=-6.0, max=0.5)
        logC11 = torch.clamp(raw[:, 1], min=-6.0, max=0.5)
        z_rho = torch.clamp(raw[:, 2], min=-4.0, max=4.0)

        C00 = torch.pow(10.0, logC00)
        C11 = torch.pow(10.0, logC11)
        rho = self.RHO_MAX * torch.tanh(z_rho)
        C01 = rho * torch.sqrt(C00 * C11)
        return C00, C11, C01, area, perim, raw_std


def augment_hex_d6_symmetry(
    sp6: np.ndarray,
    theta_rad: np.ndarray,
    c00: np.ndarray,
    c11: np.ndarray,
    c01: np.ndarray,
    weights: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Exact full D6 hexagonal symmetry group augmentation (6 rotations x 2 reflections = 12x) over [0, 2*pi).

    Covers ALL super-shapes including front-back asymmetric m_eff=2 teardrops and 3-fold m_eff=6 trefoils:
      - Rotating obstacle + tensor by k * 60 deg (k=0..5) leaves the hexagonal lattice strictly invariant.
      - Reflecting across x-axis (y -> -y) maps theta -> -theta (mod 2*pi) and C01 -> -C01.
      - By Stokes time-reversal symmetry, +180 deg rotation keeps C identical while flipping m_eff=2/6 orientation.
    """
    sp_list, th_list, c00_list, c11_list, c01_list, w_list = [], [], [], [], [], []
    for k in range(6):
        phi = k * (np.pi / 3.0)
        c, s = np.cos(phi), np.sin(phi)
        # R(phi) C R(phi)^T
        r00 = c * c * c00 - 2.0 * c * s * c01 + s * s * c11
        r11 = s * s * c00 + 2.0 * c * s * c01 + c * c * c11
        r01 = c * s * (c00 - c11) + (c * c - s * s) * c01
        th_rot = np.mod(theta_rad + phi, 2.0 * np.pi)

        # Rotated copy
        sp_list.append(sp6); th_list.append(th_rot)
        c00_list.append(r00); c11_list.append(r11); c01_list.append(r01)
        if weights is not None:
            w_list.append(weights)

        # Exact x-axis reflection (y -> -y): theta -> (-theta) mod 2*pi, C01 -> -C01
        th_ref = np.mod(-th_rot, 2.0 * np.pi)
        sp_list.append(sp6); th_list.append(th_ref)
        c00_list.append(r00); c11_list.append(r11); c01_list.append(-r01)
        if weights is not None:
            w_list.append(weights)

    w_out = np.concatenate(w_list) if weights is not None else None
    return (
        np.vstack(sp_list),
        np.concatenate(th_list),
        np.concatenate(c00_list),
        np.concatenate(c11_list),
        np.concatenate(c01_list),
        w_out,
    )


def train_hex_local_ensemble(
    sp6_train: np.ndarray,
    c00_train: np.ndarray,
    c11_train: np.ndarray,
    hidden: int = 256,
    num_blocks: int = 4,
    num_models: int = 5,
    epochs: int = 420,
    lr: float = 2.5e-3,
    batch_size: int = 512,
    sample_weights: Optional[np.ndarray] = None,
    huber_beta: float = 0.004,
    mse_weight: float = 0.2,
    num_threads: int = 4,
    warm_start: Optional[HexLocalResNetEnsemble] = None,
) -> HexLocalResNetEnsemble:
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(num_threads)
    try:
        ens = warm_start if warm_start is not None else HexLocalResNetEnsemble(
            in_dim=210, hidden=hidden, num_blocks=num_blocks, num_models=num_models
        )
        with torch.no_grad():
            t_sp = torch.tensor(sp6_train, dtype=torch.float64)
            feats_64, _, _ = ens.geom(
                t_sp[:, 0], t_sp[:, 1], t_sp[:, 2], t_sp[:, 3], t_sp[:, 4], t_sp[:, 5], theta=None, use_ste_round_m=True
            )
        Y_64 = torch.tensor(
            np.column_stack([np.log10(np.maximum(c00_train, 1e-12)), np.log10(np.maximum(c11_train, 1e-12))]),
            dtype=torch.float64,
        )
        if warm_start is None:
            ens.x_mean.copy_(feats_64.mean(dim=0, keepdim=True))
            ens.x_std.copy_(torch.clamp(feats_64.std(dim=0, keepdim=True), min=1e-6))
            ens.y_mean.copy_(Y_64.mean(dim=0, keepdim=True))
            ens.y_std.copy_(torch.clamp(Y_64.std(dim=0, keepdim=True), min=1e-6))

        X_n32 = ((feats_64 - ens.x_mean) / ens.x_std).float()
        Y_n32 = ((Y_64 - ens.y_mean) / ens.y_std).float()
        N = X_n32.shape[0]
        W_32 = None
        if sample_weights is not None:
            W_32 = torch.tensor(sample_weights, dtype=torch.float32).unsqueeze(1)
            W_32 = W_32 / W_32.mean()

        for m_idx in range(ens.num_models):
            seed = (600 if warm_start is not None else 200) + 41 * m_idx
            torch.manual_seed(seed); np.random.seed(seed)
            sub = ens.models[m_idx]
            for p in sub.parameters():
                p.requires_grad_(True)
            sub.float(); sub.train()
            opt = torch.optim.AdamW(sub.parameters(), lr=lr, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.005)
            t0 = time.time()
            for ep in range(epochs):
                perm = torch.randperm(N)
                ep_l = 0.0; nb = 0
                for i in range(0, N, batch_size):
                    idx = perm[i : i + batch_size]
                    opt.zero_grad()
                    pred = sub(X_n32[idx])
                    targ = Y_n32[idx]
                    per_e = F.smooth_l1_loss(pred, targ, beta=huber_beta, reduction="none") + mse_weight * ((pred - targ) ** 2)
                    loss = (per_e * W_32[idx]).mean() if W_32 is not None else per_e.mean()
                    loss.backward(); opt.step()
                    ep_l += loss.item(); nb += 1
                sched.step()
                if ep % max(1, epochs // 2) == 0 or ep == epochs - 1:
                    tag = "FT" if warm_start is not None else "Train"
                    print(f"  [HexLocal {tag} #{m_idx+1}/{ens.num_models} ep {ep:3d}/{epochs}] loss={ep_l/nb:.4e} ({time.time()-t0:.1f}s)", flush=True)
            sub.double(); sub.eval()
        ens.eval()
        return ens
    finally:
        torch.set_num_threads(prev_threads)


def train_hex_global_ensemble(
    sp6_train: np.ndarray,
    theta_train: np.ndarray,
    c00_train: np.ndarray,
    c11_train: np.ndarray,
    c01_train: np.ndarray,
    use_d6_augment: bool = True,
    hidden: int = 256,
    num_blocks: int = 4,
    num_models: int = 5,
    epochs: int = 320,
    lr: float = 2.5e-3,
    batch_size: int = 1024,
    sample_weights: Optional[np.ndarray] = None,
    huber_beta: float = 0.004,
    mse_weight: float = 0.2,
    num_threads: int = 4,
    warm_start: Optional[HexGlobalTensorResNetEnsemble] = None,
) -> HexGlobalTensorResNetEnsemble:
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(num_threads)
    try:
        if use_d6_augment:
            sp6_u, th_u, c00_u, c11_u, c01_u, w_u = augment_hex_d6_symmetry(
                sp6_train, theta_train, c00_train, c11_train, c01_train, sample_weights
            )
        else:
            sp6_u, th_u, c00_u, c11_u, c01_u, w_u = sp6_train, theta_train, c00_train, c11_train, c01_train, sample_weights

        ens = warm_start if warm_start is not None else HexGlobalTensorResNetEnsemble(
            in_dim=210, hidden=hidden, num_blocks=num_blocks, num_models=num_models
        )
        # Extract exact PyTorch features in chunks so memory stays tiny
        feats_chunks = []
        with torch.no_grad():
            for i in range(0, len(c00_u), 4096):
                t_sp = torch.tensor(sp6_u[i : i + 4096], dtype=torch.float64)
                t_th = torch.tensor(th_u[i : i + 4096], dtype=torch.float64)
                f_c, _, _ = ens.geom(
                    t_sp[:, 0], t_sp[:, 1], t_sp[:, 2], t_sp[:, 3], t_sp[:, 4], t_sp[:, 5],
                    theta=t_th, use_ste_round_m=True,
                )
                feats_chunks.append(f_c)
        feats_64 = torch.cat(feats_chunks, dim=0)

        c00_safe = np.maximum(c00_u, 1e-12)
        c11_safe = np.maximum(c11_u, 1e-12)
        rho = np.clip(c01_u / np.sqrt(c00_safe * c11_safe), -0.98, 0.98)
        z_rho = np.arctanh(rho / HexGlobalTensorResNetEnsemble.RHO_MAX)
        Y_64 = torch.tensor(
            np.column_stack([np.log10(c00_safe), np.log10(c11_safe), z_rho]),
            dtype=torch.float64,
        )
        if warm_start is None:
            ens.x_mean.copy_(feats_64.mean(dim=0, keepdim=True))
            ens.x_std.copy_(torch.clamp(feats_64.std(dim=0, keepdim=True), min=1e-6))
            ens.y_mean.copy_(Y_64.mean(dim=0, keepdim=True))
            ens.y_std.copy_(torch.clamp(Y_64.std(dim=0, keepdim=True), min=1e-6))

        X_n32 = ((feats_64 - ens.x_mean) / ens.x_std).float()
        Y_n32 = ((Y_64 - ens.y_mean) / ens.y_std).float()
        N = X_n32.shape[0]
        W_32 = None
        if w_u is not None:
            W_32 = torch.tensor(w_u, dtype=torch.float32).unsqueeze(1)
            W_32 = W_32 / W_32.mean()

        # Slightly balance loss weights across [logC00, logC11, z_rho]
        comp_w = torch.tensor([[1.0, 1.0, 0.85]], dtype=torch.float32)

        for m_idx in range(ens.num_models):
            seed = (800 if warm_start is not None else 300) + 43 * m_idx
            torch.manual_seed(seed); np.random.seed(seed)
            sub = ens.models[m_idx]
            for p in sub.parameters():
                p.requires_grad_(True)
            sub.float(); sub.train()
            opt = torch.optim.AdamW(sub.parameters(), lr=lr, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.005)
            t0 = time.time()
            for ep in range(epochs):
                perm = torch.randperm(N)
                ep_l = 0.0; nb = 0
                for i in range(0, N, batch_size):
                    idx = perm[i : i + batch_size]
                    opt.zero_grad()
                    pred = sub(X_n32[idx])
                    targ = Y_n32[idx]
                    per_e = (F.smooth_l1_loss(pred, targ, beta=huber_beta, reduction="none") + mse_weight * ((pred - targ) ** 2)) * comp_w
                    loss = (per_e * W_32[idx]).mean() if W_32 is not None else per_e.mean()
                    loss.backward(); opt.step()
                    ep_l += loss.item(); nb += 1
                sched.step()
                if ep % max(1, epochs // 2) == 0 or ep == epochs - 1:
                    tag = "FT" if warm_start is not None else "Train"
                    print(f"  [HexGlobal {tag} #{m_idx+1}/{ens.num_models} ep {ep:3d}/{epochs} N={N}] loss={ep_l/nb:.4e} ({time.time()-t0:.1f}s)", flush=True)
            sub.double(); sub.eval()
        ens.eval()
        return ens
    finally:
        torch.set_num_threads(prev_threads)


def save_hex_surrogate(path: str, ens: nn.Module, kind: str, meta: Optional[dict] = None):
    torch.save(
        {
            "kind": kind,
            "state_dict": ens.state_dict(),
            "cfg": {
                "in_dim": ens.in_dim,
                "hidden": ens.hidden,
                "num_blocks": ens.num_blocks,
                "num_models": ens.num_models,
            },
            "meta": meta or {},
        },
        path,
    )


def load_hex_surrogate(path: str) -> nn.Module:
    ckpt = torch.load(path, weights_only=False)
    kind = ckpt["kind"]
    if kind == "hex_local":
        ens = HexLocalResNetEnsemble(**ckpt["cfg"])
    elif kind == "hex_global":
        ens = HexGlobalTensorResNetEnsemble(**ckpt["cfg"])
    else:
        raise ValueError(f"Unknown hex surrogate kind: {kind}")
    ens.load_state_dict(ckpt["state_dict"])
    ens.eval()
    return ens
