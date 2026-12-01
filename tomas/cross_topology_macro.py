"""Bridge Stage-0 Cross-Topology MI-SDF-VAE (5 Families) -> Differentiable Macro Adjoint & Explicit Full-Scale PDEs.

Closes the architectural gap between single-cell cross-topology discovery (Stage 0) and
macroscopic multiscale topology optimization (Stages 1-2):
  1. MultiTopSDFLatentSurrogate: 5-model float64 Residual SiLU MLP Ensemble mapping 12D MI-SDF-VAE
     latent vector z -> guaranteed-SPD full 2x2 permeability tensor (C00, C11, C01) + (solid_vf, norm_perim)
     + epistemic uncertainty, trained with exact D4 square-lattice symmetry augmentation (8x free data!).
  2. CrossTopologyMacroNet: Fourier-projected coordinate NN outputting spatially varying z(x) in R^12,
     allowing the adjoint solver to autonomously place Hydrofoils, HollowRings, SlottedDual twin fins,
     CrossLouvers, and SuperShapes at different locations of the same macro fluid/thermal device!
  3. Exact zero-snapping 150x150 unit-cell FEA audit + direct 300x300 global explicit Stokes &
     explicit Navier-Stokes + 2-Layer 3-Hotspot CHT ground-truth verification of decoded SDF arrays!
"""

from typing import Dict, List, Optional, Tuple
import os
import time
import numpy as np
import scipy.ndimage as ndi
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from .fluid_solver import Q2Q1Mesh, BoundingBox, FluidProblem, FastFluidSolver
from .ns_fluid_solver import FastNSFluidSolver, solve_explicit_diffuser_ns_from_polygons
from .thermal_solver import (
    FastThermalSolver,
    maxwell_garnett_2d_conductivity,
    make_multihotspot_flux,
    solve_explicit_2layer_cht,
)
from .optimizer import ConstraintType, FourierProjection, apply_reflection, set_seed
from .geom_resnet_surrogate import _SingleGeomResNet
from .homogenizer import homogenize_batch_parallel
from .mi_vae import MISDFVAE
from .multi_topology import sdf_to_geometry_metrics_np, sdf_to_homog_binary


def _apply_d4_to_sdf_and_tensor(
    sdfs: np.ndarray,
    c00: np.ndarray,
    c11: np.ndarray,
    c01: np.ndarray,
    vf: np.ndarray,
    perim: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact D4 square-lattice symmetry augmentation (4 rotations x 2 reflections = 8x) on (N, H, W) SDFs.

    Convention in multi_topology.make_unit_grid: axis 0 = x, axis 1 = y.
      - Swap x<->y (transpose): C00 <-> C11, C01 unchanged
      - Flip y (axis 1): C00, C11 unchanged, C01 -> -C01
      - Flip x (axis 0): C00, C11 unchanged, C01 -> -C01
    """
    sdf_l, c00_l, c11_l, c01_l, vf_l, per_l = [], [], [], [], [], []
    for transpose in (False, True):
        s_t = np.swapaxes(sdfs, 1, 2) if transpose else sdfs
        a00 = c11 if transpose else c00
        a11 = c00 if transpose else c11
        a01 = c01
        for fx in (False, True):
            for fy in (False, True):
                s_cur = s_t
                sgn = 1.0
                if fx:
                    s_cur = s_cur[:, ::-1, :]
                    sgn *= -1.0
                if fy:
                    s_cur = s_cur[:, :, ::-1]
                    sgn *= -1.0
                sdf_l.append(np.ascontiguousarray(s_cur))
                c00_l.append(a00)
                c11_l.append(a11)
                c01_l.append(sgn * a01)
                vf_l.append(vf)
                per_l.append(perim)
    return (
        np.concatenate(sdf_l, axis=0),
        np.concatenate(c00_l, axis=0),
        np.concatenate(c11_l, axis=0),
        np.concatenate(c01_l, axis=0),
        np.concatenate(vf_l, axis=0),
        np.concatenate(per_l, axis=0),
    )


class MultiTopSDFLatentSurrogate(nn.Module):
    """5-Model Float64 Residual SiLU MLP Ensemble: 12D MI-SDF-VAE latent z -> guaranteed-SPD (C00,C11,C01) + (v_s, Gamma).

    Outputs:
      y0 = log10(C00),  y1 = log10(C11),  y2 = atanh(rho / 0.98),
      y3 = logit(v_s),  y4 = log10(norm_perim)
    Guarantees C00 > 0, C11 > 0, det(C) > 0, v_s in (0, 1), norm_perim > 0 everywhere in R^12!
    """

    RHO_MAX = 0.98

    def __init__(self, latent_dim: int = 12, hidden: int = 256, num_blocks: int = 4, num_models: int = 5):
        super().__init__()
        self.latent_dim = latent_dim
        self.hidden = hidden
        self.num_blocks = num_blocks
        self.num_models = num_models
        self.models = nn.ModuleList([
            _SingleGeomResNet(in_dim=latent_dim, out_dim=5, hidden=hidden, num_blocks=num_blocks, dtype=torch.float64)
            for _ in range(num_models)
        ])
        self.register_buffer("z_mean", torch.zeros((1, latent_dim), dtype=torch.float64))
        self.register_buffer("z_std", torch.ones((1, latent_dim), dtype=torch.float64))
        self.register_buffer("y_mean", torch.zeros((1, 5), dtype=torch.float64))
        self.register_buffer("y_std", torch.ones((1, 5), dtype=torch.float64))

    def forward(
        self, z: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (C00, C11, C01, solid_vf, norm_perim, raw_std_5)."""
        zn = (z - self.z_mean) / self.z_std
        preds = torch.stack([m(zn) for m in self.models], dim=0)  # (M, B, 5)
        raw = preds.mean(dim=0) * self.y_std + self.y_mean
        raw_std = preds.std(dim=0) * self.y_std

        logC00 = torch.clamp(raw[:, 0], min=-5.5, max=0.2)
        logC11 = torch.clamp(raw[:, 1], min=-5.5, max=0.2)
        z_rho = torch.clamp(raw[:, 2], min=-3.5, max=3.5)
        logit_vf = torch.clamp(raw[:, 3], min=-6.0, max=3.0)
        log_per = torch.clamp(raw[:, 4], min=-1.2, max=0.6)

        C00 = torch.pow(10.0, logC00)
        C11 = torch.pow(10.0, logC11)
        rho = self.RHO_MAX * torch.tanh(z_rho)
        C01 = rho * torch.sqrt(C00 * C11)
        solid_vf = torch.sigmoid(logit_vf)
        norm_perim = torch.pow(10.0, log_per)
        return C00, C11, C01, solid_vf, norm_perim, raw_std


def encode_sdfs_with_vae(vae: MISDFVAE, sdfs: np.ndarray, batch_size: int = 256) -> np.ndarray:
    vae.eval()
    zs = []
    with torch.no_grad():
        for i in range(0, len(sdfs), batch_size):
            xb = torch.tensor(sdfs[i : i + batch_size], dtype=torch.float32)
            mu, _ = vae.encode(xb)
            zs.append(mu.cpu().numpy())
    return np.vstack(zs).astype(np.float64)


def train_multitop_latent_surrogate(
    vae: MISDFVAE,
    sdfs_train: np.ndarray,
    c00_train: np.ndarray,
    c11_train: np.ndarray,
    c01_train: np.ndarray,
    vf_train: np.ndarray,
    perim_train: np.ndarray,
    use_d4_augment: bool = True,
    hidden: int = 256,
    num_blocks: int = 4,
    num_models: int = 5,
    epochs: int = 220,
    lr: float = 2.5e-3,
    batch_size: int = 512,
    num_threads: int = 4,
) -> MultiTopSDFLatentSurrogate:
    """Train 5-model float64 SPD latent surrogate over frozen MI-SDF-VAE latent embeddings."""
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(num_threads)
    try:
        if use_d4_augment:
            s_u, c00_u, c11_u, c01_u, vf_u, per_u = _apply_d4_to_sdf_and_tensor(
                sdfs_train, c00_train, c11_train, c01_train, vf_train, perim_train
            )
        else:
            s_u, c00_u, c11_u, c01_u, vf_u, per_u = (
                sdfs_train, c00_train, c11_train, c01_train, vf_train, perim_train
            )

        Z_np = encode_sdfs_with_vae(vae, s_u, batch_size=256)
        Z_64 = torch.tensor(Z_np, dtype=torch.float64)

        c00_s = np.maximum(c00_u, 1e-10)
        c11_s = np.maximum(c11_u, 1e-10)
        rho = np.clip(c01_u / np.sqrt(c00_s * c11_s), -0.96, 0.96)
        z_rho = np.arctanh(rho / MultiTopSDFLatentSurrogate.RHO_MAX)
        vf_s = np.clip(vf_u, 1e-4, 1.0 - 1e-4)
        logit_vf = np.log(vf_s / (1.0 - vf_s))
        log_per = np.log10(np.maximum(per_u, 1e-4))

        Y_64 = torch.tensor(
            np.column_stack([np.log10(c00_s), np.log10(c11_s), z_rho, logit_vf, log_per]),
            dtype=torch.float64,
        )

        ens = MultiTopSDFLatentSurrogate(
            latent_dim=vae.latent_dim, hidden=hidden, num_blocks=num_blocks, num_models=num_models
        )
        ens.z_mean.copy_(Z_64.mean(dim=0, keepdim=True))
        ens.z_std.copy_(torch.clamp(Z_64.std(dim=0, keepdim=True), min=1e-6))
        ens.y_mean.copy_(Y_64.mean(dim=0, keepdim=True))
        ens.y_std.copy_(torch.clamp(Y_64.std(dim=0, keepdim=True), min=1e-6))

        X_n32 = ((Z_64 - ens.z_mean) / ens.z_std).float()
        Y_n32 = ((Y_64 - ens.y_mean) / ens.y_std).float()
        N = X_n32.shape[0]
        comp_w = torch.tensor([[1.1, 1.1, 0.9, 1.0, 1.0]], dtype=torch.float32)

        for m_idx in range(num_models):
            seed = 700 + 31 * m_idx
            torch.manual_seed(seed)
            np.random.seed(seed)
            sub = ens.models[m_idx]
            sub.float()
            sub.train()
            opt = torch.optim.AdamW(sub.parameters(), lr=lr, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.01)
            t0 = time.time()
            for ep in range(epochs):
                perm = torch.randperm(N)
                ep_l = 0.0
                nb = 0
                for i in range(0, N, batch_size):
                    idx = perm[i : i + batch_size]
                    opt.zero_grad()
                    pred = sub(X_n32[idx])
                    targ = Y_n32[idx]
                    per_e = (F.smooth_l1_loss(pred, targ, beta=0.01, reduction="none") + 0.3 * (pred - targ) ** 2) * comp_w
                    loss = per_e.mean()
                    loss.backward()
                    opt.step()
                    ep_l += float(loss.item())
                    nb += 1
                sched.step()
                if ep in (0, epochs // 2, epochs - 1):
                    print(
                        f"  [MultiTopLatentSurr #{m_idx+1}/{num_models} ep {ep:3d}/{epochs} N={N}] "
                        f"loss={ep_l/nb:.4e} ({time.time()-t0:.1f}s)",
                        flush=True,
                    )
            sub.double()
            sub.eval()

        ens.eval()
        return ens
    finally:
        torch.set_num_threads(prev_threads)


def save_multitop_latent_surrogate(path: str, ens: MultiTopSDFLatentSurrogate, meta: Optional[dict] = None):
    torch.save(
        {
            "state_dict": ens.state_dict(),
            "cfg": {
                "latent_dim": ens.latent_dim,
                "hidden": ens.hidden,
                "num_blocks": ens.num_blocks,
                "num_models": ens.num_models,
            },
            "meta": meta or {},
        },
        path,
    )


def load_multitop_latent_surrogate(path: str) -> MultiTopSDFLatentSurrogate:
    ckpt = torch.load(path, weights_only=False)
    ens = MultiTopSDFLatentSurrogate(**ckpt["cfg"])
    ens.load_state_dict(ckpt["state_dict"])
    ens.eval()
    return ens


def load_pretrained_mi_sdf_vae(data_dir: str, model_key: str = "A3_MISup_SDF_VAE") -> MISDFVAE:
    ckpt = torch.load(os.path.join(data_dir, "mi_sdf_vae_ablation.pt"), weights_only=False)
    info = ckpt["models"][model_key]
    model = MISDFVAE(
        latent_dim=info["latent_dim"], prop_dim=info["prop_dim"], use_prop_head=info["use_prop_head"]
    )
    model.load_state_dict(info["state_dict"])
    model.eval()
    return model


class CrossTopologyMacroNet(nn.Module):
    """Coordinate NN outputting spatially varying 12D MI-SDF-VAE latent codes z(x) bounded to the valid manifold."""

    def __init__(
        self,
        input_dim: int,
        z_mean: torch.Tensor,
        z_std: torch.Tensor,
        z_bound_sigma: float = 2.2,
        num_layers: int = 2,
        num_neurons: int = 48,
        seed: int = 2026,
    ):
        super().__init__()
        set_seed(seed)
        self.latent_dim = int(z_mean.shape[-1])
        self.z_bound_sigma = float(z_bound_sigma)
        self.register_buffer("z_mean", z_mean.double().view(1, -1))
        self.register_buffer("z_std", z_std.double().view(1, -1))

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
        self.out_layer = nn.Linear(cur, self.latent_dim, dtype=torch.float64)
        nn.init.xavier_normal_(self.out_layer.weight, gain=0.35)
        nn.init.zeros_(self.out_layer.bias)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for lin, bn in zip(self.layers, self.bn_layers):
            h = self.act(bn(lin(h)))
        raw = self.out_layer(h)
        return self.z_mean + (self.z_bound_sigma * torch.tanh(raw)) * self.z_std


def classify_decoded_sdf_topology(sdf: np.ndarray) -> str:
    """Topological classification of a decoded 64x64 SDF using exact 2D connected components & Euler holes."""
    solid = (sdf <= 0.0)
    fluid = ~solid
    if not np.any(solid):
        return "Empty"
    _, n_solid_islands = ndi.label(solid)
    # Count internal fluid cavities (fluid components NOT touching the outer border!)
    lbl_f, n_f = ndi.label(fluid)
    border_ids = set(np.unique(np.concatenate([lbl_f[0, :], lbl_f[-1, :], lbl_f[:, 0], lbl_f[:, -1]])))
    n_internal_holes = sum(1 for cid in range(1, n_f + 1) if cid not in border_ids)
    if n_internal_holes >= 1:
        return "HollowRing_Genus1"
    if n_solid_islands >= 2:
        return "MultiIsland_Slotted"
    # Single connected island: check aspect ratio & compactness
    vf, per = sdf_to_geometry_metrics_np(sdf, beta=45.0)
    isoperim = (4.0 * np.pi * vf) / max((2.0 * per) ** 2, 1e-8)
    if isoperim < 0.52:
        return "Slender_Foil_or_Cross"
    return "Compact_Single"


def stitch_decoded_sdfs_to_global_mask(
    sdfs_64: np.ndarray,
    nelx: int,
    nely: int,
    sub_res: int = 20,
    clear_io_cols: bool = True,
) -> np.ndarray:
    """Stitch (nelx*nely, 64, 64) decoded SDFs directly into a (nely*sub_res, nelx*sub_res) explicit fluid mask!

    Zero catalog snapping: bicubic-upsamples each cell's continuous SDF to sub_res x sub_res and
    maps into Q2Q1Mesh column-major layout (el = ely + elx * nely) with 1=fluid, 0=solid.
    """
    ny = nely * sub_res
    nx = nelx * sub_res
    global_fluid = np.ones((ny, nx), dtype=np.uint8)
    t_all = torch.tensor(sdfs_64[:, None, :, :], dtype=torch.float32)
    t_up = F.interpolate(t_all, size=(sub_res, sub_res), mode="bicubic", align_corners=False)[:, 0].numpy()
    cell_fluid = (t_up > 0.0).astype(np.uint8)  # (N, sub_res_x, sub_res_y)
    for elx in range(nelx):
        for ely in range(nely):
            el = ely + elx * nely
            global_fluid[
                ely * sub_res : (ely + 1) * sub_res,
                elx * sub_res : (elx + 1) * sub_res,
            ] = cell_fluid[el].T
    if clear_io_cols:
        global_fluid[:, 0] = 1
        global_fluid[:, -1] = 1
    return global_fluid


def run_cross_topology_macro_optimization(
    vae: MISDFVAE,
    latent_surr: MultiTopSDFLatentSurrogate,
    physics_mode: str = "isothermal_stokes",   # 'isothermal_stokes' | 'ns_hotspot_cht'
    problem: FluidProblem = FluidProblem.DIFFUSER,
    nelx: int = 15,
    nely: int = 15,
    lx: float = 2.0,
    ly: float = 2.0,
    desired_perimeter: float = 80.0,
    reynolds: float = 150.0,
    peclet: float = 80.0,
    k_base_tb: float = 4.0,
    w_T: float = 0.70,
    c_F: float = 0.027847610588566097,
    h_lat: float = 41.42742325264591,
    num_epochs: int = 241,
    lr: float = 5e-3,
    alpha0: float = 1.0,
    del_alpha: float = 0.14,
    latent_reg_weight: float = 0.015,
    unc_weight: float = 0.4,
    z_manifold_bank: Optional[np.ndarray] = None,
    manifold_radius: float = 0.45,
    manifold_weight: float = 2.5,
    min_solid_vf: float = 0.035,
    min_solid_vf_weight: float = 15.0,
    nn_seed: int = 2026,
    num_workers: int = 16,
    explicit_res: int = 300,
) -> Dict:
    """End-to-end Differentiable Cross-Topology Macro Adjoint Optimization + 150x150 Audit + 300x300 Explicit Verification."""
    t0 = time.time()
    mesh = Q2Q1Mesh(nelx, nely, BoundingBox(0.0, 0.0, lx, ly))
    eps_c = 1.0 if physics_mode == "isothermal_stokes" else (lx / nelx)
    sg_vs = None if physics_mode == "isothermal_stokes" else 0.005

    for p in latent_surr.parameters():
        p.requires_grad_(False)
    latent_surr.eval()

    xy_raw = torch.tensor(mesh.elem_centers, dtype=torch.float64)
    # Cross-topology SDFs are generally asymmetric (cambered hydrofoils / staggered slotted fins), so no reflection sign flip needed
    fmap = FourierProjection(mesh, enabled=True, num_terms=100, max_radius=750.0, min_radius=15.0)
    xy_feat = fmap.apply(xy_raw).detach()

    net = CrossTopologyMacroNet(
        input_dim=xy_feat.shape[1],
        z_mean=latent_surr.z_mean,
        z_std=latent_surr.z_std,
        z_bound_sigma=2.15,
        num_layers=2,
        num_neurons=48,
        seed=nn_seed,
    )
    opt = optim.Adam(net.parameters(), amsgrad=True, lr=lr)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=num_epochs, eta_min=0.08 * lr)

    if physics_mode == "isothermal_stokes":
        solver = FastFluidSolver(mesh, problem, cell_scale_eps=eps_c, sparse_gate_vs=sg_vs)
        t_solver = None
        J0 = 1.0
    else:
        solver = FastNSFluidSolver(mesh, problem, reynolds=reynolds, cell_scale_eps=eps_c, sparse_gate_vs=sg_vs)
        t_solver = FastThermalSolver(mesh, problem, peclet=peclet, k_base_tb=k_base_tb, q_base=make_multihotspot_flux)
        with torch.no_grad():
            c_open = torch.full((mesh.num_elems,), 1e4, dtype=torch.float64)
            z_zero = torch.zeros(mesh.num_elems, dtype=torch.float64)
            J_ref_t, S_ref = solver.solve_and_objective_tensor(c_open, c_open, z_zero, solid_vf=z_zero, c_F=0.0, cell_scale_eps=eps_c)
            h_ref = torch.full((mesh.num_elems,), 2.0 * 1.0 / 0.25, dtype=torch.float64)
            k_ref = maxwell_garnett_2d_conductivity(z_zero, k_f=1.0, k_s=25.0)
            JT_ref_t, _, _ = t_solver.solve_and_objective(S_ref, h_ref, k_ref, p_norm=12.0, p_norm_weight=0.70)
            J_ref = float(J_ref_t.item())
            JT_ref = float(JT_ref_t.item())

    z_bank_n = None
    if z_manifold_bank is not None and manifold_weight > 0.0:
        zb_t = torch.tensor(z_manifold_bank, dtype=torch.float64)
        z_bank_n = ((zb_t - latent_surr.z_mean) / latent_surr.z_std).detach()

    elem_area = mesh.elem_dx * mesh.elem_dy
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(4)
    try:
        for ep in range(num_epochs):
            opt.zero_grad()
            z = net(xy_feat)
            C00, C11, C01, solid_vf, norm_perim, raw_std = latent_surr(z)
            C00 = C00 + 1e-6
            C11 = C11 + 1e-6
            elem_perim = mesh.elem_dx * 2.0 * norm_perim
            zn = (z - latent_surr.z_mean) / latent_surr.z_std
            reg_z = latent_reg_weight * torch.mean(torch.relu(torch.abs(zn) - 1.5).pow(2))
            if z_bank_n is not None:
                # Differentiable on-manifold distance anchor (keeps z strictly on real 5-family MI-SDF-VAE support!)
                d_min = torch.cdist(zn, z_bank_n).min(dim=1).values
                reg_z = reg_z + manifold_weight * torch.mean(torch.relu(d_min - manifold_radius).pow(2))
            reg_u = unc_weight * torch.mean(raw_std[:, :2].pow(2))
            reg_fab = min_solid_vf_weight * torch.mean(torch.relu(min_solid_vf - solid_vf).pow(2))

            if physics_mode == "isothermal_stokes":
                J_f, S = solver.solve_and_objective_tensor(
                    C00, C11, C01, cell_scale_eps=eps_c, solid_vf=solid_vf, sparse_gate_vs=sg_vs
                )
                if ep in (0, 20):
                    J0 = float(J_f.item())
                alpha = alpha0 + ep * del_alpha
                g = 1.0 - torch.sum(elem_perim) / desired_perimeter
                loss = J_f / J0 + alpha * (g ** 2) + reg_z + reg_u + reg_fab
                if ep in (0, num_epochs // 2, num_epochs - 1):
                    print(
                        f"  [CrossTop-Stokes] Ep {ep:3d}/{num_epochs-1} | J={J_f.item():7.3f} | "
                        f"G={torch.sum(elem_perim).item():6.2f} | fvf={torch.mean(1.0-solid_vf).item():.4f}",
                        flush=True,
                    )
            else:
                J_ns, S = solver.solve_and_objective_tensor(
                    C00, C11, C01, solid_vf=solid_vf, c_F=c_F, cell_scale_eps=eps_c, sparse_gate_vs=sg_vs
                )
                a_s = elem_perim / elem_area
                g_stem = (2.0 * 25.0 / 0.25) * torch.clamp(solid_vf, min=0.0)
                g_lat = h_lat * torch.clamp(a_s, min=0.0)
                h_eff = (2.0 * 1.0 / 0.25) * (1.0 - solid_vf) + (g_stem * g_lat) / (g_stem + g_lat + 1e-12)
                k_eff = maxwell_garnett_2d_conductivity(solid_vf, k_f=1.0, k_s=25.0)
                J_T, T_s, _ = t_solver.solve_and_objective(S, h_eff, k_eff, p_norm=12.0, p_norm_weight=0.70)
                loss = (
                    (1.0 - w_T) * torch.log(torch.clamp(J_ns / J_ref, min=1e-6))
                    + 5.0 * w_T * (J_T / JT_ref)
                    + reg_z + reg_u + reg_fab
                )
                if ep in (0, num_epochs // 2, num_epochs - 1):
                    print(
                        f"  [CrossTop-NS-CHT] Ep {ep:3d}/{num_epochs-1} | J_NS={J_ns.item():7.1f} | "
                        f"maxTs={T_s.max().item():.4f} | G={torch.sum(elem_perim).item():5.1f} | "
                        f"fvf={torch.mean(1.0-solid_vf).item():.4f}",
                        flush=True,
                    )

            if ep < num_epochs - 1:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()
                sched.step()
    finally:
        torch.set_num_threads(prev_threads)

    # ---- Exact Zero-Snapping Decode -> 150x150 Parallel FEA Audit -> Topology Census ----
    with torch.no_grad():
        z_fin = net(xy_feat)
        C00_p, C11_p, C01_p, vf_p, per_p, _ = latent_surr(z_fin)
        sdfs_64 = vae.decode(z_fin.float()).squeeze(1).cpu().numpy()

    imgs_150 = np.stack([sdf_to_homog_binary(sdfs_64[i], target_res=150) for i in range(mesh.num_elems)], axis=0)
    true_vf = np.empty(mesh.num_elems, dtype=np.float64)
    true_per = np.empty(mesh.num_elems, dtype=np.float64)
    topo_counts: Dict[str, int] = {}
    for i in range(mesh.num_elems):
        true_vf[i], true_per[i] = sdf_to_geometry_metrics_np(sdfs_64[i], beta=45.0)
        cls_name = classify_decoded_sdf_topology(sdfs_64[i])
        topo_counts[cls_name] = topo_counts.get(cls_name, 0) + 1

    c00_t, c11_t, c01_t, _ = homogenize_batch_parallel(
        imgs_150, nelx=150, nely=150, lx=1.0, ly=1.0, phi=90.0, exact_integral=True,
        num_workers=num_workers, threads_per_worker=1, mtype=-2, chunk_size=12,
    )
    c00_t = np.maximum(c00_t, 1e-8) + 1e-6
    c11_t = np.maximum(c11_t, 1e-8) + 1e-6

    c00_pn = (C00_p + 1e-6).cpu().numpy()
    c11_pn = (C11_p + 1e-6).cpu().numpy()
    c01_pn = C01_p.cpu().numpy()
    frob = 100.0 * np.sqrt((c00_pn - c00_t) ** 2 + (c11_pn - c11_t) ** 2 + 2.0 * (c01_pn - c01_t) ** 2) / np.sqrt(
        c00_t**2 + c11_t**2 + 2.0 * c01_t**2 + 1e-24
    )
    true_Gamma = float(np.sum(mesh.elem_dx * 2.0 * true_per))
    printable = int(np.sum(true_vf >= 0.03))

    audit = {
        "true_Gamma": true_Gamma,
        "true_fluid_vf": float(np.mean(1.0 - true_vf)),
        "frob_med_err_pct": float(np.median(frob)),
        "frob_p90_err_pct": float(np.percentile(frob, 90)),
        "printable_cells": printable,
        "total_cells": int(mesh.num_elems),
        "printable_pct": float(100.0 * printable / mesh.num_elems),
        "topology_census": topo_counts,
    }

    with torch.no_grad():
        vf_tt = torch.tensor(true_vf, dtype=torch.float64)
        if physics_mode == "isothermal_stokes":
            J_pred_v = float(
                solver.solve_and_objective_tensor(
                    C00_p + 1e-6, C11_p + 1e-6, C01_p, cell_scale_eps=eps_c, solid_vf=vf_p, sparse_gate_vs=sg_vs
                )[0].item()
            )
            J_true_v = float(
                solver.solve_and_objective_tensor(
                    torch.tensor(c00_t), torch.tensor(c11_t), torch.tensor(c01_t),
                    cell_scale_eps=eps_c, solid_vf=vf_tt, sparse_gate_vs=sg_vs,
                )[0].item()
            )
            audit.update({
                "pred_J": J_pred_v,
                "true_J": J_true_v,
                "rel_err_J_pct": float(100.0 * abs(J_pred_v - J_true_v) / max(J_true_v, 1e-12)),
            })
        else:
            solver.reset_warm_start()
            J_ns_t, S_t = solver.solve_and_objective_tensor(
                torch.tensor(c00_t), torch.tensor(c11_t), torch.tensor(c01_t),
                solid_vf=vf_tt, c_F=c_F, cell_scale_eps=eps_c, sparse_gate_vs=sg_vs,
            )
            a_s_t = torch.tensor((mesh.elem_dx * 2.0 * true_per) / elem_area, dtype=torch.float64)
            g_stem = (2.0 * 25.0 / 0.25) * vf_tt
            g_lat = h_lat * a_s_t
            h_eff_t = (2.0 * 1.0 / 0.25) * (1.0 - vf_tt) + (g_stem * g_lat) / (g_stem + g_lat + 1e-12)
            k_eff_t = maxwell_garnett_2d_conductivity(vf_tt, k_f=1.0, k_s=25.0)
            J_T_t, Ts_t, _ = t_solver.solve_and_objective(S_t, h_eff_t, k_eff_t, p_norm=12.0, p_norm_weight=0.70)
            audit.update({
                "true_J_NS": float(J_ns_t.item()),
                "true_J_T": float(J_T_t.item()),
                "true_max_T_s": float(Ts_t.max().item()),
                "true_mean_T_s": float(torch.sum(t_solver.area_weights_norm_t * Ts_t).item()),
            })
    solver.close()
    if t_solver is not None:
        t_solver.close()

    # ---- Explicit Full-Scale 300x300 Ground-Truth Verification of Stitched Cross-Topology SDFs ----
    sub_res = max(1, explicit_res // nelx)
    global_fluid = stitch_decoded_sdfs_to_global_mask(sdfs_64, nelx, nely, sub_res=sub_res, clear_io_cols=True)
    # Solve explicit Stokes (Re=0) or NS (Re=reynolds) directly on rasterized global_fluid mask
    explicit_res_dict = _solve_explicit_from_fluid_mask(
        global_fluid,
        reynolds=0.0 if physics_mode == "isothermal_stokes" else reynolds,
        lx=lx, ly=ly,
        solve_cht=(physics_mode != "isothermal_stokes"),
        peclet=peclet, k_base_tb=k_base_tb,
    )

    return {
        "physics_mode": physics_mode,
        "audit_150": audit,
        "explicit_300": explicit_res_dict,
        "z_opt": z_fin.cpu().numpy(),
        "sdfs_64": sdfs_64,
        "global_fluid": global_fluid,
        "elapsed_sec": float(time.time() - t0),
    }


def _solve_explicit_from_fluid_mask(
    global_fluid: np.ndarray,
    reynolds: float = 0.0,
    lx: float = 2.0,
    ly: float = 2.0,
    char_vel: float = 1.0,
    zeta_solid: float = 1e7,
    solve_cht: bool = False,
    peclet: float = 80.0,
    k_base_tb: float = 4.0,
) -> Dict:
    """Explicit 300x300 stabilized Q1-Q1 Stokes / Navier-Stokes (+ optional 2-Layer 3-Hotspot CHT) directly on a binary fluid mask."""
    import scipy.sparse as sp
    from pypardiso import PyPardisoSolver
    from .homogenizer import _element_mat_vec
    from .thermal_solver import _q1_gauss_basis

    t0 = time.time()
    ny, nx = global_fluid.shape
    nel = nx * ny
    dx, dy = lx / nx, ly / ny
    h_ele = float(np.sqrt(dx * dy))
    rho_target = float(reynolds / ly)

    ke, ke_brink, be, pe, _ = _element_mat_vec(dx / 2.0, dy / 2.0, 90.0)
    nn = (nx + 1) * (ny + 1)
    nodenrs = np.arange(nn, dtype=np.int64).reshape((ny + 1, nx + 1), order="F")
    n_bl = nodenrs[:-1, :-1].reshape(-1, order="F")
    n_br = nodenrs[:-1, 1:].reshape(-1, order="F")
    n_tr = nodenrs[1:, 1:].reshape(-1, order="F")
    n_tl = nodenrs[1:, :-1].reshape(-1, order="F")
    edof_v = np.column_stack([
        2 * n_bl, 2 * n_bl + 1, 2 * n_br, 2 * n_br + 1,
        2 * n_tr, 2 * n_tr + 1, 2 * n_tl, 2 * n_tl + 1,
    ])
    edof_p = 2 * nn + np.column_stack([n_bl, n_br, n_tr, n_tl])
    ndof = 3 * nn

    fluid_flat = global_fluid.reshape(-1, order="F").astype(np.float64)
    zeta = np.where(fluid_flat < 0.5, zeta_solid, 0.0)

    p8, q8 = np.meshgrid(np.arange(8), np.arange(8), indexing="ij")
    iK = edof_v[:, p8.ravel()].ravel()
    jK = edof_v[:, q8.ravel()].ravel()
    valK = (ke.ravel()[None, :] + zeta[:, None] * ke_brink.ravel()[None, :]).ravel()

    pB, qB = np.meshgrid(np.arange(8), np.arange(4), indexing="ij")
    iB = edof_v[:, pB.ravel()].ravel()
    jB = edof_p[:, qB.ravel()].ravel()
    valB = np.tile(be.ravel(), nel)

    pP, qP = np.meshgrid(np.arange(4), np.arange(4), indexing="ij")
    iP = edof_p[:, pP.ravel()].ravel()
    jP = edof_p[:, qP.ravel()].ravel()
    valP = np.tile(-pe.ravel(), nel)

    xs = np.linspace(0.0, lx, nx + 1)
    ys = np.linspace(0.0, ly, ny + 1)
    X_n, Y_n = np.meshgrid(xs, ys)
    xf = X_n.reshape(-1, order="F")
    yf = Y_n.reshape(-1, order="F")
    tol = 1e-9
    left, right, bottom, top = (np.abs(xf) < tol), (np.abs(xf - lx) < tol), (np.abs(yf) < tol), (np.abs(yf - ly) < tol)
    bnd = np.where(left | right | bottom | top)[0]
    fixed_dofs = np.unique(np.concatenate([2 * bnd, 2 * bnd + 1, np.array([2 * nn], dtype=np.int64)]))
    dir_BC = np.zeros(ndof, dtype=np.float64)
    y_in = yf[left]
    dir_BC[2 * np.where(left)[0]] = char_vel * y_in * (ly - y_in) / (0.5 * ly) ** 2
    m_out = right & (yf >= ly / 3.0 - tol) & (yf <= 2.0 * ly / 3.0 + tol)
    y_out = yf[m_out]
    dir_BC[2 * np.where(m_out)[0]] = 3.0 * char_vel * (y_out - ly / 3.0) * (2.0 * ly / 3.0 - y_out) / (ly / 6.0) ** 2

    pen = 1e15
    rows_st = np.concatenate([iK, iB, jB, iP, fixed_dofs])
    cols_st = np.concatenate([jK, jB, iB, jP, fixed_dofs])
    vals_st = np.concatenate([valK, valB, valB, valP, np.full(len(fixed_dofs), pen, dtype=np.float64)])
    K_stokes = sp.coo_matrix((vals_st, (rows_st, cols_st)), shape=(ndof, ndof)).tocsr()
    rhs = np.ascontiguousarray(dir_BC * pen, dtype=np.float64)

    solver = PyPardisoSolver(mtype=11)
    sol = solver.solve(K_stokes, rhs)

    if rho_target > 0.0:
        N_q1, dNx_q1, dNy_q1, w_q1 = _q1_gauss_basis(dx, dy)
        wNN = w_q1[:, None, None] * (N_q1[:, :, None] * N_q1[:, None, :])
        free_mask = np.ones(ndof, dtype=bool)
        free_mask[fixed_dofs] = False
        sol[fixed_dofs] = dir_BC[fixed_dofs]

        def conv_rj(s_vec, rho_c):
            u_e = s_vec[edof_v]
            ux_e, uy_e = u_e[:, 0::2], u_e[:, 1::2]
            ug, vg = ux_e @ N_q1.T, uy_e @ N_q1.T
            ux_x, ux_y = ux_e @ dNx_q1.T, ux_e @ dNy_q1.T
            uy_x, uy_y = uy_e @ dNx_q1.T, uy_e @ dNy_q1.T
            f_wt = rho_c * fluid_flat[:, None]
            spd = np.sqrt(ug * ug + vg * vg + 1e-12)
            tau_g = 1.0 / np.sqrt((2.0 * spd / h_ele) ** 2 + (4.0 / (max(rho_c, 1e-6) * h_ele * h_ele)) ** 2)
            u_dot_dN = ug[:, :, None] * dNx_q1[None, :, :] + vg[:, :, None] * dNy_q1[None, :, :]
            su_fac = f_wt * tau_g
            Rx = np.einsum("g,ga,eg->ea", w_q1, N_q1, f_wt * (ug * ux_x + vg * ux_y)) + np.einsum("g,ega,eg->ea", w_q1, u_dot_dN, su_fac * (ug * ux_x + vg * ux_y))
            Ry = np.einsum("g,ga,eg->ea", w_q1, N_q1, f_wt * (ug * uy_x + vg * uy_y)) + np.einsum("g,ega,eg->ea", w_q1, u_dot_dN, su_fac * (ug * uy_x + vg * uy_y))
            R_c = np.zeros(ndof, dtype=np.float64)
            np.add.at(R_c, edof_v[:, 0::2], Rx)
            np.add.at(R_c, edof_v[:, 1::2], Ry)
            J_adv = np.einsum("g,ga,egb->eab", w_q1, N_q1, f_wt[:, :, None] * u_dot_dN) + np.einsum("g,eg,ega,egb->eab", w_q1, su_fac, u_dot_dN, u_dot_dN)
            J_e = np.empty((nel, 8, 8), dtype=np.float64)
            J_e[:, 0::2, 0::2] = J_adv + np.einsum("eg,gab->eab", f_wt * ux_x, wNN)
            J_e[:, 0::2, 1::2] = np.einsum("eg,gab->eab", f_wt * ux_y, wNN)
            J_e[:, 1::2, 0::2] = np.einsum("eg,gab->eab", f_wt * uy_x, wNN)
            J_e[:, 1::2, 1::2] = J_adv + np.einsum("eg,gab->eab", f_wt * uy_y, wNN)
            return R_c, sp.coo_matrix((J_e.ravel(), (iK, jK)), shape=(ndof, ndof)).tocsr()

        stages = [rho_target] if rho_target <= 30.0 else [25.0, rho_target]
        for rc in stages:
            for _ in range(8):
                R_c, J_c = conv_rj(sol, rc)
                R = K_stokes @ sol + R_c - rhs
                R[fixed_dofs] = pen * (sol[fixed_dofs] - dir_BC[fixed_dofs])
                r_inf = float(np.linalg.norm(R[free_mask], ord=np.inf))
                if r_inf < 1e-7:
                    break
                dsol = solver.solve((K_stokes + J_c).tocsr(), -R)
                alpha = 1.0
                for _ in range(4):
                    s_try = sol + alpha * dsol
                    s_try[fixed_dofs] = dir_BC[fixed_dofs]
                    R_ct, _ = conv_rj(s_try, rc)
                    if float(np.linalg.norm((K_stokes @ s_try + R_ct - rhs)[free_mask], ord=np.inf)) < r_inf or alpha <= 0.125:
                        sol = s_try
                        break
                    alpha *= 0.5
    solver.free_memory(everything=True)

    u_e = sol[edof_v]
    J_fs = float(0.5 * np.sum(np.einsum("ei,ij,ej->e", u_e, ke, u_e) + zeta * np.einsum("ei,ij,ej->e", u_e, ke_brink, u_e)))
    ux = sol[0 : 2 * nn : 2].reshape((ny + 1, nx + 1), order="F")
    uy = sol[1 : 2 * nn : 2].reshape((ny + 1, nx + 1), order="F")
    umag = np.sqrt(ux**2 + uy**2)
    out = {
        "J_fs": J_fs,
        "max_velocity": float(umag.max()),
        "raster_fluid_vf": float(np.mean(global_fluid)),
        "U_mag": umag,
        "solve_sec": float(time.time() - t0),
    }
    if solve_cht:
        cht = solve_explicit_2layer_cht(
            ux, uy, global_fluid, lx=lx, ly=ly, peclet=peclet, k_base_tb=k_base_tb,
            k_f=1.0, k_s=25.0, h_pin=0.25, q_base=make_multihotspot_flux,
        )
        out.update({
            "max_T_s": float(cht["max_T_s"]),
            "p12_T_s": float(cht["p12_T_s"]),
            "mean_T_s": float(cht["mean_T_s"]),
            "J_T_fs": float(0.70 * cht["p12_T_s"] + 0.30 * cht["mean_T_s"]),
            "T_s": cht["T_s"],
        })
    return out
