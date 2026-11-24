"""Multiscale Fluid Topology Optimization Engine (Algorithm 3).

Faithfully implements the coordinate neural network + Fourier projection + reflection
symmetry + VAE decoder + FastFluidSolver optimization loop from TOMAS-main, fixing
all bugs in the original notebooks (Adam double/triple solve, symmetry config flags,
volume constraint typo, float64 precision).
"""

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Dict, List, Optional, Tuple
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from .fluid_solver import FastFluidSolver, Q2Q1Mesh
from .vae_model import VariationalAutoencoder, VAEField, renormalize_output, DEFAULT_NORM_TYPES
from .supershape import SuperShapes


class ConstraintType(Enum):
    VOLUME = auto()
    PERIMETER = auto()
    NONE = auto()  # Used for Section 3.2 orientation-only fixed-microstructure optimization


def set_seed(seed: int):
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(seed)
    np.random.seed(seed)


class FourierProjection:
    def __init__(
        self,
        mesh: Q2Q1Mesh,
        enabled: bool = True,
        num_terms: int = 100,
        max_radius: float = 750.0,
        min_radius: float = 15.0,
        seed: int = 1234,
    ):
        self.mesh = mesh
        self.enabled = enabled
        self.num_terms = num_terms
        self.max_radius = max_radius
        self.min_radius = min_radius
        set_seed(seed)
        size = (2, num_terms)
        freq_sign = np.random.choice([-1.0, 1.0], size)
        std_uniform = np.random.uniform(0.0, 1.0, size)
        wmin = 1.0 / (2.0 * max_radius * mesh.elem_dx)
        wmax = 1.0 / (2.0 * min_radius * mesh.elem_dy)
        wu = wmin + (wmax - wmin) * std_uniform
        self.coord_map = torch.tensor(freq_sign * wu, dtype=torch.float64)

    def apply(self, xy: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return xy
        proj = 2.0 * np.pi * torch.einsum("ed,df->ef", xy, self.coord_map)
        return torch.cat((torch.cos(proj), torch.sin(proj)), dim=1)


def apply_reflection(
    xy: torch.Tensor,
    sym_x_axis: bool,
    sym_y_axis: bool,
    mid_x: float,
    mid_y: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply reflection symmetry across horizontal midline (sym_x_axis) and/or vertical midline (sym_y_axis).

    Returns (reflected_xy, theta_sign_multiplier).
    """
    signs = torch.ones((xy.shape[0],), dtype=torch.float64)
    if sym_y_axis:
        signs = signs * (-torch.sign(xy[:, 0] - mid_x + 1e-6))
        xv = mid_x + torch.abs(xy[:, 0] - mid_x)
    else:
        xv = xy[:, 0]
    if sym_x_axis:
        signs = signs * (-torch.sign(xy[:, 1] - mid_y + 1e-6))
        yv = mid_y + torch.abs(xy[:, 1] - mid_y)
    else:
        yv = xy[:, 1]
    return torch.stack((xv, yv), dim=1), signs


class TopOptNet(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int = 3,
        num_layers: int = 2,
        num_neurons: int = 20,
        seed: int = 77,
        theta_range: float = np.pi,
    ):
        super().__init__()
        set_seed(seed)
        self.output_dim = output_dim
        self.theta_range = theta_range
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
        self.out_layer = nn.Linear(cur, output_dim, dtype=torch.float64)
        self.act = nn.LeakyReLU()

    def forward(self, x: torch.Tensor) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
        h = x
        for lin, bn in zip(self.layers, self.bn_layers):
            h = self.act(bn(lin(h)))
        out = self.out_layer(h)
        if self.output_dim == 1:
            theta = self.theta_range * torch.sigmoid(out[:, 0])
            return None, theta
        z = -3.0 + 6.0 * torch.sigmoid(out[:, :-1])
        theta = self.theta_range * torch.sigmoid(out[:, -1])
        return z, theta


@dataclass
class OptConfig:
    num_epochs: int = 301
    lr: float = 4e-3
    alpha0: float = 1.0
    del_alpha: float = 0.085
    grad_clip_norm: float = 0.2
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
    num_neurons: int = 20
    nn_seed: int = 77
    snapshot_epochs: List[int] = field(default_factory=lambda: [0, 20, 100, 300])
    min_solid_vf: Optional[float] = None      # Optional per-cell minimum area constraint (Sec 3.7)
    min_solid_vf_weight: float = 10.0
    re_init_j0_epoch: int = 20
    print_every: int = 50


def run_multiscale_optimization(
    solver: FastFluidSolver,
    vae: VariationalAutoencoder,
    max_feat: torch.Tensor,
    min_feat: torch.Tensor,
    cfg: OptConfig,
    fixed_microstructure: Optional[Dict[str, np.ndarray]] = None,
) -> Dict:
    """Run Algorithm 3 multiscale topology optimization.

    If `fixed_microstructure` is provided (dict with keys 'C00', 'C11', 'shape_params_6', 'perim', 'area'),
    optimizes ONLY the orientation field theta(x) (Section 3.2 Bent Pipe experiment).
    """
    t0 = time.time()
    mesh = solver.mesh

    # Freeze VAE weights during global topology optimization
    for p in vae.parameters():
        p.requires_grad_(False)
    vae.eval()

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

    orientation_only = fixed_microstructure is not None
    out_dim = 1 if orientation_only else 3
    net = TopOptNet(
        input_dim=xy_feat.shape[1],
        output_dim=out_dim,
        num_layers=cfg.num_layers,
        num_neurons=cfg.num_neurons,
        seed=cfg.nn_seed,
    )
    optimizer = optim.Adam(net.parameters(), amsgrad=True, lr=cfg.lr)

    if orientation_only:
        C00_fixed = torch.full((mesh.num_elems,), float(fixed_microstructure["C00"]), dtype=torch.float64)
        C11_fixed = torch.full((mesh.num_elems,), float(fixed_microstructure["C11"]), dtype=torch.float64)
        sp6_fixed = np.tile(np.asarray(fixed_microstructure["shape_params_6"], dtype=np.float64).reshape(1, 6), (mesh.num_elems, 1))
        perim_fixed = float(fixed_microstructure["perim"]) * mesh.elem_dx * cfg.perim_scale * mesh.num_elems
        vf_fixed = 1.0 - float(fixed_microstructure["area"])

    history = {
        "epoch": [],
        "dissipated_power": [],
        "contact_area": [],
        "fluid_vol_frac": [],
        "solid_vol_frac": [],
        "constraint_val": [],
        "total_loss": [],
    }
    snapshots = {}
    J0 = 1.0
    eps = 1e-6

    last_state = {}
    for epoch in range(cfg.num_epochs):
        optimizer.zero_grad()
        z, theta_raw = net(xy_feat)
        theta = theta_raw * theta_signs

        if orientation_only:
            C_00 = C00_fixed
            C_11 = C11_fixed
            fluid_loss, S = solver.solve_and_objective(C_00, C_11, theta)
            if epoch == 0 or (cfg.re_init_j0_epoch is not None and epoch == cfg.re_init_j0_epoch):
                J0 = fluid_loss.item()
            total_loss = fluid_loss / J0
            total_perim_val = perim_fixed
            mean_fluid_vf_val = vf_fixed
            mean_solid_vf_val = 1.0 - vf_fixed
            cons_val = 0.0
            mstr_6 = sp6_fixed
            z_np = None
        else:
            decoded = vae.decoder(z)
            renorm = renormalize_output(decoded, max_feat, min_feat, DEFAULT_NORM_TYPES)

            C_00 = renorm[:, VAEField.HOMOG_C00.value] + eps
            C_11 = renorm[:, VAEField.HOMOG_C11.value] + eps
            solid_vf = renorm[:, VAEField.SHAPE_AREA.value]
            fluid_vf = 1.0 - solid_vf
            elem_perim = mesh.elem_dx * cfg.perim_scale * renorm[:, VAEField.SHAPE_PERIM.value]

            fluid_loss, S = solver.solve_and_objective(C_00, C_11, theta)

            if epoch == 0 or (cfg.re_init_j0_epoch is not None and epoch == cfg.re_init_j0_epoch):
                J0 = fluid_loss.item()

            alpha = cfg.alpha0 + epoch * cfg.del_alpha
            if cfg.constraint_type == ConstraintType.PERIMETER:
                g = 1.0 - torch.sum(elem_perim) / cfg.desired_perimeter
            elif cfg.constraint_type == ConstraintType.VOLUME:
                g = torch.mean(fluid_vf) / cfg.desired_vol_frac - 1.0
            else:
                g = torch.tensor(0.0, dtype=torch.float64)

            total_loss = fluid_loss / J0 + alpha * (g ** 2)

            if cfg.min_solid_vf is not None:
                # Penalize any microstructure whose solid volume fraction is below min_solid_vf
                # (or between 0 and min_solid_vf if manufacturability threshold is enforced)
                shortfall = torch.relu(cfg.min_solid_vf - solid_vf)
                total_loss = total_loss + cfg.min_solid_vf_weight * torch.mean(shortfall ** 2)

            total_perim_val = torch.sum(elem_perim).item()
            mean_fluid_vf_val = torch.mean(fluid_vf).item()
            mean_solid_vf_val = torch.mean(solid_vf).item()
            cons_val = g.item()
            mstr_6 = renorm[:, :6].detach().cpu().numpy()
            z_np = z.detach().cpu().numpy()

        # Record BEFORE step so epoch 0 is true initial design and epoch num_epochs-1 is final!
        history["epoch"].append(epoch)
        history["dissipated_power"].append(fluid_loss.item())
        history["contact_area"].append(total_perim_val)
        history["fluid_vol_frac"].append(mean_fluid_vf_val)
        history["solid_vol_frac"].append(mean_solid_vf_val)
        history["constraint_val"].append(cons_val)
        history["total_loss"].append(total_loss.item())

        if epoch in cfg.snapshot_epochs:
            snapshots[epoch] = {
                "shape_params_6": mstr_6.copy(),
                "theta": theta.detach().cpu().numpy().copy(),
                "C00": C_00.detach().cpu().numpy().copy(),
                "C11": C_11.detach().cpu().numpy().copy(),
                "dissipated_power": fluid_loss.item(),
                "contact_area": total_perim_val,
                "fluid_vol_frac": mean_fluid_vf_val,
            }

        last_state = {
            "epoch": epoch,
            "shape_params_6": mstr_6.copy(),
            "theta": theta.detach().cpu().numpy().copy(),
            "C00": C_00.detach().cpu().numpy().copy(),
            "C11": C_11.detach().cpu().numpy().copy(),
            "z": z_np,
            "S": S.detach().cpu().numpy().copy(),
            "dissipated_power": fluid_loss.item(),
            "contact_area": total_perim_val,
            "fluid_vol_frac": mean_fluid_vf_val,
            "solid_vf_per_elem": (
                np.full(mesh.num_elems, 1.0 - vf_fixed)
                if orientation_only
                else solid_vf.detach().cpu().numpy().copy()
            ),
            "perim_per_elem": (
                np.full(mesh.num_elems, perim_fixed / mesh.num_elems)
                if orientation_only
                else elem_perim.detach().cpu().numpy().copy()
            ),
        }

        if epoch % cfg.print_every == 0 or epoch == cfg.num_epochs - 1:
            print(
                f"  Epoch {epoch:3d}/{cfg.num_epochs-1} | J={fluid_loss.item():8.4f} | "
                f"Gamma={total_perim_val:6.2f} | fluid_vf={mean_fluid_vf_val:.4f} | g={cons_val:+.4f}",
                flush=True,
            )

        if epoch < cfg.num_epochs - 1:
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), cfg.grad_clip_norm)
            optimizer.step()

    elapsed = time.time() - t0
    return {
        "history": history,
        "snapshots": snapshots,
        "final": last_state,
        "elapsed_sec": elapsed,
    }
