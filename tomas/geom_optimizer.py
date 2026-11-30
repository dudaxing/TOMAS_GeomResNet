"""Direct Zero-Bottleneck Multiscale Fluid Topology Optimization using GeomResNetEnsemble.

Replaces the 10D -> 2D VAE bottleneck with direct end-to-end differentiable super-shape
parameterization:
    Coordinates x -> Fourier Projection -> Coordinate NN -> Super-shape params (a,b,m,n1,n2,n3,theta)
      -> DifferentiableGeometryLayer (exact area & perimeter: 0.00% error!)
      -> GeomResNetEnsemble (permeability C00, C11: ~0.9% median / ~3% P90 error!)
      -> FastFluidSolver (exact Q2-Q1 Stokes-Brinkman FEA + PARDISO adjoint)
      -> Objective J + Constraints (Perimeter or Volume)
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from .fluid_solver import FastFluidSolver
from .geom_resnet_surrogate import GeomResNetEnsemble
from .optimizer import ConstraintType, FourierProjection, apply_reflection, set_seed


class DirectShapeNet(nn.Module):
    """Coordinate NN outputting super-shape parameters directly in physical bounds."""

    def __init__(
        self,
        input_dim: int,
        mode: str = "smooth_m2",  # 'smooth_m2' (m_eff=2), 'smooth_low_m' (m_eff in {2,4,6}, n1>=2, n2,n3 in [2,8]), 'low_m', 'full_6d'
        num_layers: int = 2,
        num_neurons: int = 32,
        seed: int = 77,
    ):
        super().__init__()
        set_seed(seed)
        self.mode = mode
        if mode == "smooth_m2":
            out_dim = 6
        elif mode == "smooth_low_m":
            # Per-lobe independent shape heads: 3 lobes x (a,b,n1,n2,n3) = 15 + theta(1) + lobe_logits(3) = 19
            out_dim = 19
        else:
            out_dim = 7
        self.layers = nn.ModuleList()
        self.bn_layers = nn.ModuleList()
        cur = input_dim
        for _ in range(num_layers):
            lin = nn.Linear(cur, num_neurons, dtype=torch.float64)
            nn.init.xavier_normal_(lin.weight)
            nn.init.zeros_(lin.bias)
            self.layers.append(lin)
            self.bn_layers.append(nn.BatchNorm1d(num_neurons, dtype=torch.float64))
            cur = num_neurons
        self.out_layer = nn.Linear(cur, out_dim, dtype=torch.float64)
        nn.init.xavier_normal_(self.out_layer.weight, gain=0.5)
        nn.init.zeros_(self.out_layer.bias)
        self.act = nn.LeakyReLU()

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[dict]]:
        h = x
        for lin, bn in zip(self.layers, self.bn_layers):
            h = self.act(bn(lin(h)))
        raw = self.out_layer(h)
        s = torch.sigmoid(raw)

        aux = None
        if self.mode == "smooth_m2":
            a = 0.05 + 0.70 * s[:, 0]
            b = 0.05 + 0.70 * s[:, 1]
            m = torch.ones_like(a)  # m=1.0 -> m_eff = 2.0 (smooth fish/ellipse/teardrop/rounded-square)
            n1 = 0.5 + 9.5 * s[:, 2]
            n2 = 0.5 + 9.5 * s[:, 3]
            n3 = 0.5 + 9.5 * s[:, 4]
            theta = np.pi * s[:, 5]
        elif self.mode == "smooth_low_m":
            # 3 independent smooth parameter heads (k=0: m_eff=2, k=1: m_eff=4, k=2: m_eff=6)
            # Bounds: a,b in [0.05, 0.75], n1 in [2.0, 10.0], n2,n3 in [2.0, 8.0] (strictly smooth, zero cusps/needles)
            s_heads = s[:, :15].view(-1, 3, 5)
            a_k = 0.05 + 0.70 * s_heads[:, :, 0]    # (B, 3)
            b_k = 0.05 + 0.70 * s_heads[:, :, 1]    # (B, 3)
            n1_k = 2.0 + 8.0 * s_heads[:, :, 2]     # (B, 3)
            n2_k = 2.0 + 6.0 * s_heads[:, :, 3]     # (B, 3)
            n3_k = 2.0 + 6.0 * s_heads[:, :, 4]     # (B, 3)
            theta = np.pi * s[:, 15]
            # Bounded logits prevent saturation across warm-started Pareto continuations!
            lobe_logits = 3.0 * torch.tanh(raw[:, 16:19])
            idx = torch.argmax(lobe_logits, dim=1)
            row = torch.arange(a_k.shape[0], device=a_k.device)
            a = a_k[row, idx]
            b = b_k[row, idx]
            m = (idx + 1).to(dtype=torch.float64)
            n1 = n1_k[row, idx]
            n2 = n2_k[row, idx]
            n3 = n3_k[row, idx]
            aux = {"a_k": a_k, "b_k": b_k, "n1_k": n1_k, "n2_k": n2_k, "n3_k": n3_k, "lobe_logits": lobe_logits}
        elif self.mode == "low_m":
            a = 0.05 + 0.70 * s[:, 0]
            b = 0.05 + 0.70 * s[:, 1]
            m = 0.55 + 2.85 * s[:, 2]  # round(m) in {1, 2, 3} -> m_eff in {2, 4, 6}
            n1 = 0.5 + 9.5 * s[:, 3]
            n2 = 0.5 + 9.5 * s[:, 4]
            n3 = 0.5 + 9.5 * s[:, 5]
            theta = np.pi * s[:, 6]
        elif self.mode == "full_6d":
            a = 0.05 + 0.70 * s[:, 0]
            b = 0.05 + 0.70 * s[:, 1]
            m = 0.55 + 10.45 * s[:, 2]  # round(m) in {1..11} -> m_eff in {2..22}
            n1 = 0.5 + 9.5 * s[:, 3]
            n2 = 0.5 + 9.5 * s[:, 4]
            n3 = 0.5 + 9.5 * s[:, 5]
            theta = np.pi * s[:, 6]
        else:
            raise ValueError(f"Unknown mode: {self.mode}")
        return a, b, m, n1, n2, n3, theta, aux


@dataclass
class DirectOptConfig:
    mode: str = "smooth_m2"
    lattice_mode: str = "square"  # 'square', 'hex_local_eq_area', 'hex_local_eq_pitch', 'hex_global_eq_area', 'hex_global_eq_pitch'
    num_epochs: int = 301
    lr: float = 4e-3
    alpha0: float = 1.0
    del_alpha: float = 0.1
    grad_clip_norm: float = 0.5
    constraint_type: ConstraintType = ConstraintType.PERIMETER
    desired_perimeter: float = 60.0
    desired_vol_frac: float = 0.75
    perim_scale: float = 2.0
    sym_x_axis: bool = True
    sym_y_axis: bool = False
    fourier_enabled: bool = True
    num_fourier_terms: int = 100
    max_radius: float = 750.0
    min_radius: float = 15.0
    num_layers: int = 2
    num_neurons: int = 32
    nn_seed: int = 77
    snapshot_epochs: List[int] = field(default_factory=lambda: [0, 20, 100, 300])
    re_init_j0_epoch: Optional[int] = 20
    print_every: int = 100
    init_state_dict: Optional[dict] = None
    # Physical two-scale Brinkman scaling & Module C Trust-Region/Uncertainty Protection (all backward compatible!)
    cell_scale_eps: Optional[float] = None  # None -> use solver.cell_scale_eps (default 1.0); e.g. elem_dx for physical scaling
    uncertainty_penalty_weight: float = 0.0
    lcb_kappa: float = 0.0
    min_solid_vf: Optional[float] = None
    min_solid_vf_weight: float = 0.0
    bimodal_printability: bool = False
    void_solid_vf: float = 0.004
    trust_region_anchor_sp6: Optional[np.ndarray] = None
    trust_region_radius: Optional[float] = None
    trust_region_weight: float = 0.0
    lock_hard_lobes_ce: float = 0.0
    start_hard: bool = False


def evaluate_direct_shape_net_at_points(
    state_dict: dict,
    mesh,
    cfg: DirectOptConfig,
    xy_points: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate a trained DirectShapeNet at arbitrary physical coordinates (e.g. staggered hex lattice centers).

    Returns (shape_params_6 [M, 6], theta_rad [M,]).
    """
    xy_raw = torch.tensor(xy_points, dtype=torch.float64)
    xy_ref, theta_signs = apply_reflection(
        xy_raw,
        sym_x_axis=cfg.sym_x_axis,
        sym_y_axis=cfg.sym_y_axis,
        mid_x=0.5 * mesh.length_x,
        mid_y=0.5 * mesh.length_y,
    )
    fmap = FourierProjection(
        mesh,
        enabled=cfg.fourier_enabled,
        num_terms=cfg.num_fourier_terms,
        max_radius=cfg.max_radius,
        min_radius=cfg.min_radius,
    )
    xy_feat = fmap.apply(xy_ref).detach()
    net = DirectShapeNet(
        input_dim=xy_feat.shape[1],
        mode=cfg.mode,
        num_layers=cfg.num_layers,
        num_neurons=cfg.num_neurons,
        seed=cfg.nn_seed,
    )
    net.load_state_dict(state_dict)
    net.eval()
    with torch.no_grad():
        a, b, m, n1, n2, n3, theta_raw, _ = net(xy_feat)
        theta = theta_raw * theta_signs
        sp6 = torch.stack([a, b, m, n1, n2, n3], dim=1).cpu().numpy()
        th = theta.cpu().numpy()
    return sp6, th


def run_direct_geom_optimization(
    solver: FastFluidSolver,
    surrogate: nn.Module,
    cfg: DirectOptConfig,
) -> Dict:
    """Run direct zero-bottleneck topology optimization using square/hexagonal Geom-ResNet or DKL-calibrated surrogates."""
    t0 = time.time()
    mesh = solver.mesh

    is_global_tensor = cfg.lattice_mode.startswith("hex_global")
    is_eq_pitch = cfg.lattice_mode.endswith("eq_pitch")
    # Exact Stokes dimensional scaling between equal-area (A_hex=1) and scaled-cell equal-pitch (L_h=1, A_hex=sqrt(3)/2):
    #   C_eq_pitch = (sqrt(3)/2) * C_eq_area,   Gamma_eq_pitch = sqrt(2/sqrt(3)) * Gamma_eq_area
    perm_scale = float(np.sqrt(3.0) / 2.0) if is_eq_pitch else 1.0
    perim_mult = float(np.sqrt(2.0 / np.sqrt(3.0))) if is_eq_pitch else 1.0

    for p in surrogate.parameters():
        p.requires_grad_(False)
    surrogate.eval()

    xy_raw = torch.tensor(mesh.elem_centers, dtype=torch.float64)
    xy_ref, theta_signs = apply_reflection(
        xy_raw,
        sym_x_axis=cfg.sym_x_axis,
        sym_y_axis=cfg.sym_y_axis,
        mid_x=0.5 * mesh.length_x,
        mid_y=0.5 * mesh.length_y,
    )
    fmap = FourierProjection(
        mesh,
        enabled=cfg.fourier_enabled,
        num_terms=cfg.num_fourier_terms,
        max_radius=cfg.max_radius,
        min_radius=cfg.min_radius,
    )
    xy_feat = fmap.apply(xy_ref).detach()

    net = DirectShapeNet(
        input_dim=xy_feat.shape[1],
        mode=cfg.mode,
        num_layers=cfg.num_layers,
        num_neurons=cfg.num_neurons,
        seed=cfg.nn_seed,
    )
    if cfg.init_state_dict is not None:
        net.load_state_dict(cfg.init_state_dict)

    optimizer = optim.Adam(net.parameters(), amsgrad=True, lr=cfg.lr)
    use_ste = cfg.mode != "smooth_m2"

    # Optional normalized parameter trust-region anchor (Module C)
    tr_anchor_t = None
    if cfg.trust_region_anchor_sp6 is not None and cfg.trust_region_radius is not None and cfg.trust_region_weight > 0.0:
        # Normalize continuous shape dims (a, b, n1, n2, n3) to [0, 1]
        anc = cfg.trust_region_anchor_sp6
        anc_n = np.column_stack([
            (anc[:, 0] - 0.05) / 0.70,
            (anc[:, 1] - 0.05) / 0.70,
            (anc[:, 3] - 2.0) / 8.0,
            (anc[:, 4] - 2.0) / 6.0,
            (anc[:, 5] - 2.0) / 6.0,
        ])
        tr_anchor_t = torch.tensor(anc_n, dtype=torch.float64)

    history = {
        "epoch": [],
        "dissipated_power": [],
        "contact_area": [],
        "fluid_vol_frac": [],
        "constraint_val": [],
        "logC_std_mean": [],
    }
    snapshots = {}
    J0 = 1.0
    eps = 1e-6
    last_state = {}
    idx_lock = None

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(4)
    try:
        for epoch in range(cfg.num_epochs):
            optimizer.zero_grad()
            a, b, m, n1, n2, n3, theta_raw, aux = net(xy_feat)
            theta = theta_raw * theta_signs
            C01_raw = None

            if cfg.mode == "smooth_low_m":
                # Exact vectorized evaluation of all 3 independent smooth lobe heads (m_eff in {2, 4, 6})
                B = a.shape[0]
                frac = epoch / max(cfg.num_epochs - 1, 1)
                tau = max(0.05, 1.2 * (0.05 / 1.2) ** min(frac / 0.70, 1.0))
                lobe_logits = aux["lobe_logits"]
                w_soft = torch.softmax(lobe_logits / tau, dim=1)  # (B, 3)
                if cfg.start_hard or frac >= 0.70:
                    if cfg.lock_hard_lobes_ce > 0.0 and idx_lock is None:
                        idx_lock = torch.argmax(lobe_logits, dim=1).detach()
                    idx_hard = torch.argmax(lobe_logits, dim=1)
                    w_hard = torch.nn.functional.one_hot(idx_hard, num_classes=3).to(dtype=torch.float64)
                    w = (w_hard - w_soft).detach() + w_soft
                    row = torch.arange(B, device=a.device)
                    a = aux["a_k"][row, idx_hard]
                    b = aux["b_k"][row, idx_hard]
                    m = (idx_hard + 1).to(dtype=torch.float64)
                    n1 = aux["n1_k"][row, idx_hard]
                    n2 = aux["n2_k"][row, idx_hard]
                    n3 = aux["n3_k"][row, idx_hard]
                else:
                    w = w_soft

                # Flatten (B, 3) -> (3*B,) ordered by lobe k=0,1,2
                a3 = aux["a_k"].T.reshape(-1)
                b3 = aux["b_k"].T.reshape(-1)
                m3 = torch.cat([torch.ones(B, dtype=torch.float64), 2.0 * torch.ones(B, dtype=torch.float64), 3.0 * torch.ones(B, dtype=torch.float64)], dim=0)
                n13 = aux["n1_k"].T.reshape(-1)
                n23 = aux["n2_k"].T.reshape(-1)
                n33 = aux["n3_k"].T.reshape(-1)
                if is_global_tensor:
                    th3 = theta.repeat(3)
                    C00_3, C11_3, C01_3, vf_3, per_3, std_3 = surrogate(
                        a3, b3, m3, n13, n23, n33, th3, use_ste_round_m=False
                    )
                    logC00_k = torch.log10(torch.clamp(C00_3, min=1e-12)).view(3, B).T
                    logC11_k = torch.log10(torch.clamp(C11_3, min=1e-12)).view(3, B).T
                    rho_k = (C01_3 / torch.sqrt(torch.clamp(C00_3 * C11_3, min=1e-24))).view(3, B).T
                    vf_k = vf_3.view(3, B).T
                    per_k = per_3.view(3, B).T
                    std0_k = std_3[:, 0].view(3, B).T
                    std1_k = std_3[:, 1].view(3, B).T

                    logC00_mix = torch.sum(w * logC00_k, dim=1)
                    logC11_mix = torch.sum(w * logC11_k, dim=1)
                    std0_mix = torch.sum(w * std0_k, dim=1)
                    std1_mix = torch.sum(w * std1_k, dim=1)
                    if cfg.lcb_kappa > 0.0:
                        C00_raw = torch.pow(10.0, logC00_mix - cfg.lcb_kappa * std0_mix)
                        C11_raw = torch.pow(10.0, logC11_mix - cfg.lcb_kappa * std1_mix)
                    else:
                        C00_raw = torch.pow(10.0, logC00_mix)
                        C11_raw = torch.pow(10.0, logC11_mix)
                    rho_mix = torch.sum(w * rho_k, dim=1)
                    C01_raw = rho_mix * torch.sqrt(C00_raw * C11_raw)
                else:
                    C00_3, C11_3, vf_3, per_3, std_3 = surrogate(
                        a3, b3, m3, n13, n23, n33, use_ste_round_m=False
                    )
                    logC00_k = torch.log10(torch.clamp(C00_3, min=1e-12)).view(3, B).T
                    logC11_k = torch.log10(torch.clamp(C11_3, min=1e-12)).view(3, B).T
                    vf_k = vf_3.view(3, B).T
                    per_k = per_3.view(3, B).T
                    std0_k = std_3[:, 0].view(3, B).T
                    std1_k = std_3[:, 1].view(3, B).T

                    logC00_mix = torch.sum(w * logC00_k, dim=1)
                    logC11_mix = torch.sum(w * logC11_k, dim=1)
                    std0_mix = torch.sum(w * std0_k, dim=1)
                    std1_mix = torch.sum(w * std1_k, dim=1)
                    if cfg.lcb_kappa > 0.0:
                        C00_raw = torch.pow(10.0, logC00_mix - cfg.lcb_kappa * std0_mix)
                        C11_raw = torch.pow(10.0, logC11_mix - cfg.lcb_kappa * std1_mix)
                    else:
                        C00_raw = torch.pow(10.0, logC00_mix)
                        C11_raw = torch.pow(10.0, logC11_mix)
                solid_vf = torch.sum(w * vf_k, dim=1)
                norm_perim = torch.sum(w * per_k, dim=1)
                logC_std = 0.5 * (std0_mix + std1_mix)
            else:
                if is_global_tensor:
                    C00_raw, C11_raw, C01_raw, solid_vf, norm_perim, std_2 = surrogate(
                        a, b, m, n1, n2, n3, theta, use_ste_round_m=use_ste
                    )
                    if cfg.lcb_kappa > 0.0:
                        rho_raw = C01_raw / torch.sqrt(torch.clamp(C00_raw * C11_raw, min=1e-24))
                        C00_raw = C00_raw * torch.pow(10.0, -cfg.lcb_kappa * std_2[:, 0])
                        C11_raw = C11_raw * torch.pow(10.0, -cfg.lcb_kappa * std_2[:, 1])
                        C01_raw = rho_raw * torch.sqrt(C00_raw * C11_raw)
                    logC_std = std_2[:, :2].mean(dim=1)
                else:
                    C00_raw, C11_raw, solid_vf, norm_perim, std_2 = surrogate(
                        a, b, m, n1, n2, n3, use_ste_round_m=use_ste
                    )
                    if cfg.lcb_kappa > 0.0:
                        C00_raw = C00_raw * torch.pow(10.0, -cfg.lcb_kappa * std_2[:, 0])
                        C11_raw = C11_raw * torch.pow(10.0, -cfg.lcb_kappa * std_2[:, 1])
                    logC_std = std_2.mean(dim=1)

            C00 = perm_scale * C00_raw + eps
            C11 = perm_scale * C11_raw + eps
            fluid_vf = 1.0 - solid_vf
            elem_perim = mesh.elem_dx * cfg.perim_scale * perim_mult * norm_perim

            eps_c = solver.cell_scale_eps if cfg.cell_scale_eps is None else float(cfg.cell_scale_eps)
            if is_global_tensor:
                C01 = perm_scale * C01_raw
                fluid_loss, S = solver.solve_and_objective_tensor(C00, C11, C01, cell_scale_eps=eps_c)
            else:
                C01 = None
                fluid_loss, S = solver.solve_and_objective(C00, C11, theta, cell_scale_eps=eps_c)

            if epoch == 0 or (cfg.re_init_j0_epoch is not None and epoch == cfg.re_init_j0_epoch):
                J0 = fluid_loss.item()

            alpha = cfg.alpha0 + epoch * cfg.del_alpha
            if cfg.constraint_type == ConstraintType.PERIMETER:
                g = 1.0 - torch.sum(elem_perim) / cfg.desired_perimeter
            elif cfg.constraint_type == ConstraintType.VOLUME:
                g = torch.mean(fluid_vf) / cfg.desired_vol_frac - 1.0
            else:
                g = torch.tensor(0.0, dtype=torch.float64)

            total_loss = fluid_loss / J0 + alpha * (g**2)

            # Optional Module C regularizers (all disabled by default -> 100% backward compatible!)
            if cfg.uncertainty_penalty_weight > 0.0:
                total_loss = total_loss + cfg.uncertainty_penalty_weight * torch.mean(logC_std.pow(2))
            if cfg.min_solid_vf is not None and cfg.min_solid_vf_weight > 0.0:
                if cfg.bimodal_printability:
                    # Double-well manufacturability barrier: 0 for clean open fluid (v_s <= void_vf)
                    # AND 0 for printable pillars (v_s >= min_solid_vf); penalizes only unprintable slivers!
                    v_lo = float(cfg.void_solid_vf)
                    v_hi = float(cfg.min_solid_vf)
                    half_span = max(0.5 * (v_hi - v_lo), 1e-4)
                    # Normalized in [0, 1] peaking at midpoint, scaled to match relu(v_hi - v_s)^2 magnitude
                    sliver = (torch.relu(solid_vf - v_lo) * torch.relu(v_hi - solid_vf)) / half_span
                    total_loss = total_loss + cfg.min_solid_vf_weight * torch.mean(sliver.pow(2))
                else:
                    total_loss = total_loss + cfg.min_solid_vf_weight * torch.mean(torch.relu(cfg.min_solid_vf - solid_vf).pow(2))
            if tr_anchor_t is not None:
                cur_n = torch.stack([
                    (a - 0.05) / 0.70, (b - 0.05) / 0.70,
                    (n1 - 2.0) / 8.0, (n2 - 2.0) / 6.0, (n3 - 2.0) / 6.0,
                ], dim=1)
                dist_tr = torch.sqrt(torch.mean((cur_n - tr_anchor_t).pow(2), dim=1) + 1e-12)
                total_loss = total_loss + cfg.trust_region_weight * torch.mean(torch.relu(dist_tr - cfg.trust_region_radius).pow(2))
            if cfg.lock_hard_lobes_ce > 0.0 and idx_lock is not None and cfg.mode == "smooth_low_m":
                total_loss = total_loss + cfg.lock_hard_lobes_ce * torch.nn.functional.cross_entropy(aux["lobe_logits"], idx_lock)

            sp6_np = torch.stack([a, b, m, n1, n2, n3], dim=1).detach().cpu().numpy()
            th_np = theta.detach().cpu().numpy()
            G_val = torch.sum(elem_perim).item()
            vf_val = torch.mean(fluid_vf).item()
            J_val = fluid_loss.item()

            history["epoch"].append(epoch)
            history["dissipated_power"].append(J_val)
            history["contact_area"].append(G_val)
            history["fluid_vol_frac"].append(vf_val)
            history["constraint_val"].append(g.item())
            history["logC_std_mean"].append(float(logC_std.mean().item()))

            if epoch in cfg.snapshot_epochs:
                snapshots[epoch] = {
                    "shape_params_6": sp6_np.copy(),
                    "theta": th_np.copy(),
                    "dissipated_power": J_val,
                    "contact_area": G_val,
                    "fluid_vol_frac": vf_val,
                }

            last_state = {
                "epoch": epoch,
                "lattice_mode": cfg.lattice_mode,
                "cell_scale_eps": eps_c,
                "shape_params_6": sp6_np.copy(),
                "theta": th_np.copy(),
                "C00": C00.detach().cpu().numpy().copy(),
                "C11": C11.detach().cpu().numpy().copy(),
                "C01": C01.detach().cpu().numpy().copy() if C01 is not None else np.zeros(len(sp6_np), dtype=np.float64),
                "S": S.detach().cpu().numpy().copy(),
                "dissipated_power": J_val,
                "contact_area": G_val,
                "fluid_vol_frac": vf_val,
                "solid_vf_per_elem": solid_vf.detach().cpu().numpy().copy(),
                "perim_per_elem": elem_perim.detach().cpu().numpy().copy(),
                "logC_std_per_elem": logC_std.detach().cpu().numpy().copy(),
                "logC_std_mean": float(logC_std.mean().item()),
            }

            if epoch % cfg.print_every == 0 or epoch == cfg.num_epochs - 1:
                print(
                    f"  [{cfg.lattice_mode}:{cfg.mode}] Ep {epoch:3d}/{cfg.num_epochs-1} | J={J_val:8.4f} | "
                    f"Gamma={G_val:6.2f} | fluid_vf={vf_val:.4f} | g={g.item():+.4f}",
                    flush=True,
                )

            if epoch < cfg.num_epochs - 1:
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), cfg.grad_clip_norm)
                optimizer.step()
    finally:
        torch.set_num_threads(prev_threads)

    return {
        "history": history,
        "snapshots": snapshots,
        "final": last_state,
        "state_dict": {k: v.clone() for k, v in net.state_dict().items()},
        "elapsed_sec": float(time.time() - t0),
    }
