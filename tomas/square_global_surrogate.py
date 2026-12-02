"""Fixed-Lattice Full-SPD-Tensor Square-Global Geom-ResNet Surrogate & Multiscale Optimizer.

Upgrades `Geom-ResNet v2-AL` (which predicted theta=0 diagonal permeability and relied on
the local-frame rotation approximation R(theta) C(0) R(theta)^T) to a true 7D fixed-lattice
physics-informed surrogate:

    (a, b, m, n1, n2, n3, theta)
      -> SquareGlobalGeometryLayer (200D lab-frame fixed-square-cell features:
           128 lab-frame rotated boundary profile, exact clipped area & perimeter,
           x/y AND 45deg/135deg diagonal pore-throat gaps & lubrication conductances,
           2D lab inertia tensor (Ixx, Iyy, Ixy), complex k=1,2,4,6 harmonics)
      -> 5-Model Residual SiLU MLP Ensemble (200 -> 320 x 4 blocks -> [z0, z1, z_rho])
      -> Strictly Guaranteed-SPD 2x2 Permeability Tensor:
           C00 = 10^{z0}, C11 = 10^{z1}, rho = 0.995 * tanh(z_rho), C01 = rho * sqrt(C00 * C11)
      -> Exact D4 Square-Lattice 8x Symmetry Augmentation (0 extra FEA cost)
      -> FastFluidSolver.solve_and_objective_full_tensor (exact analytical PARDISO adjoint,
         supporting both unscaled TOMAS eps=1 and physical eps^2 + smooth open-fluid gate).
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from . import supershape as ss
from .homogenizer import FastFluidHomogenizer
from .fluid_solver import FastFluidSolver
from .optimizer import ConstraintType, FourierProjection, apply_reflection, set_seed
from .geom_optimizer import DirectShapeNet


RHO_MAX = 0.995


# =============================================================================
# 1. EXACT UNIQUE-NODE FIXED-LATTICE ROTATED HOMOGENIZATION & D4 SYMMETRY
# =============================================================================

def homogenize_single_exact_cart(
    img: np.ndarray,
    hom: Optional[FastFluidHomogenizer] = None,
) -> np.ndarray:
    """Exact unique-node periodic Stokes homogenization in Cartesian y-up coordinates.

    Eliminates MATLAB fluidHomogenization.m's periodic-boundary double-counting
    by integrating over exact unique periodic nodes [:-1, :-1].
    Returns symmetric 2x2 Cartesian permeability tensor [[C00, C01], [C01, C11]].
    """
    own = hom is None
    res = img.shape[0]
    if own:
        hom = FastFluidHomogenizer(res, res, mtype=-2)
    _, fields = hom.homogenize_with_fields(img)
    if own:
        hom.close()
    c00 = float(np.mean(fields["u1"][:-1, :-1]))
    c11 = float(np.mean(fields["v2"][:-1, :-1]))
    c01 = 0.5 * (float(np.mean(fields["v1"][:-1, :-1])) + float(np.mean(fields["u2"][:-1, :-1])))
    return np.array([[c00, c01], [c01, c11]], dtype=np.float64)


_SQG_HOM: Optional[FastFluidHomogenizer] = None


def _init_sqg_worker(res: int):
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    global _SQG_HOM
    _SQG_HOM = FastFluidHomogenizer(nelx=res, nely=res, mtype=-2)


def _sqg_worker_chunk(chunk_imgs: np.ndarray) -> np.ndarray:
    global _SQG_HOM
    n = chunk_imgs.shape[0]
    out = np.zeros((n, 3), dtype=np.float64)
    for i in range(n):
        ch = homogenize_single_exact_cart(chunk_imgs[i], hom=_SQG_HOM)
        out[i, 0] = ch[0, 0]
        out[i, 1] = ch[1, 1]
        out[i, 2] = ch[0, 1]
    return out


def homogenize_rotated_square_batch(
    shape_params_6: np.ndarray,
    theta: np.ndarray,
    res: int = 150,
    num_workers: int = 16,
    deduplicate: bool = True,
) -> Dict[str, np.ndarray]:
    """Exact fixed-square-lattice 150x150 homogenization of rotated super-shapes.

    Returns dict with keys: c00, c11, c01, norm_area, norm_perim (all float64, shape (N,)).
    """
    from concurrent.futures import ProcessPoolExecutor, as_completed

    sp6 = np.atleast_2d(np.asarray(shape_params_6, dtype=np.float64))
    th = np.asarray(theta, dtype=np.float64).reshape(-1)

    if deduplicate:
        key = np.round(np.column_stack([sp6, th]), 9)
        _, uniq_idx, inv_idx = np.unique(key, axis=0, return_index=True, return_inverse=True)
        sp6_u, th_u = sp6[uniq_idx], th[uniq_idx]
    else:
        sp6_u, th_u = sp6, th
        inv_idx = np.arange(len(th), dtype=np.int64)

    mstr_u = ss.SuperShapes.from_6params(sp6_u)
    polys_u, _ = ss.super_shape_to_shapely_polygon(
        mstr_u, shape_rotation_rad=th_u, prune_out_intersecting_shapes=False
    )
    areas_u = ss.compute_shapely_polygon_area(polys_u) / 4.0
    perims_u = ss.compute_shapely_polygon_perimeter(polys_u) / 4.0
    imgs_u = ss.project_shapely_polygons_to_density(polys_u, res, res, flip_inside_out=True)

    N = len(imgs_u)
    if N <= 8 or num_workers <= 1 or res <= 24:
        hom = FastFluidHomogenizer(res, res, mtype=-2)
        out = np.zeros((N, 3), dtype=np.float64)
        for i in range(N):
            ch = homogenize_single_exact_cart(imgs_u[i], hom=hom)
            out[i] = [ch[0, 0], ch[1, 1], ch[0, 1]]
        hom.close()
    else:
        chunk_size = max(12, min(40, N // (num_workers * 2) + 1))
        chunks = [imgs_u[i : i + chunk_size] for i in range(0, N, chunk_size)]
        results = [None] * len(chunks)
        env_keys = ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
        prev_env = {k: os.environ.get(k) for k in env_keys}
        for k in env_keys:
            os.environ[k] = "1"
        try:
            with ProcessPoolExecutor(
                max_workers=num_workers,
                initializer=_init_sqg_worker,
                initargs=(res,),
            ) as ex:
                futs = {ex.submit(_sqg_worker_chunk, c): idx for idx, c in enumerate(chunks)}
                for fut in as_completed(futs):
                    results[futs[fut]] = fut.result()
        finally:
            for k, v in prev_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        out = np.vstack(results)

    return {
        "c00": out[inv_idx, 0],
        "c11": out[inv_idx, 1],
        "c01": out[inv_idx, 2],
        "norm_area": areas_u[inv_idx],
        "norm_perim": perims_u[inv_idx],
    }


def d4_augment_square_global(
    sp6: np.ndarray,
    theta: np.ndarray,
    c00: np.ndarray,
    c11: np.ndarray,
    c01: np.ndarray,
    sample_weights: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Exact 8-element D4 square-lattice dihedral group symmetry augmentation.

    Because every Gielis super-shape satisfies r(-alpha) = r(alpha) (x-axis reflection symmetry
    at theta=0), all 8 orthogonal symmetries Q in D4 map any rotated super-shape (sp6, theta)
    EXACTLY to (sp6, theta') with exact permeability tensor C' = Q C Q^T:
      Rotations:
        0   : theta' = theta,          (C00, C11, +C01)
        90  : theta' = theta + pi/2,   (C11, C00, -C01)
        180 : theta' = theta + pi,     (C00, C11, +C01)
        270 : theta' = theta + 3pi/2,  (C11, C00, -C01)
      Reflections:
        Mx  : theta' = -theta,         (C00, C11, -C01)
        Md1 : theta' = pi/2 - theta,   (C11, C00, +C01)
        My  : theta' = pi - theta,     (C00, C11, -C01)
        Md2 : theta' = 3pi/2 - theta,  (C11, C00, +C01)
    """
    two_pi = 2.0 * np.pi
    half_pi = 0.5 * np.pi
    ops = [
        (theta, c00, c11, c01),
        (theta + half_pi, c11, c00, -c01),
        (theta + np.pi, c00, c11, c01),
        (theta + 1.5 * np.pi, c11, c00, -c01),
        (-theta, c00, c11, -c01),
        (half_pi - theta, c11, c00, c01),
        (np.pi - theta, c00, c11, -c01),
        (1.5 * np.pi - theta, c11, c00, c01),
    ]
    sp6_aug = np.vstack([sp6 for _ in ops])
    th_aug = np.concatenate([np.mod(t, two_pi) for t, _, _, _ in ops])
    c00_aug = np.concatenate([x0 for _, x0, _, _ in ops])
    c11_aug = np.concatenate([x1 for _, _, x1, _ in ops])
    c01_aug = np.concatenate([x2 for _, _, _, x2 in ops])
    w_aug = np.concatenate([sample_weights for _ in ops]) if sample_weights is not None else None
    return sp6_aug, th_aug, c00_aug, c11_aug, c01_aug, w_aug


# =============================================================================
# 2. DIFFERENTIABLE LAB-FRAME FIXED-SQUARE GEOMETRY LAYER (200D)
# =============================================================================

class SquareGlobalGeometryLayer(nn.Module):
    """100% differentiable PyTorch geometry feature extractor in the FIXED square cell [-1, 1]^2.

    Evaluates r_lab(phi_k) = r_shape(phi_k - theta) on fixed lab-frame polar angles phi_k,
    so the ResNet directly sees the obstacle's exact orientation relative to the square cell
    walls (x=+/-1, y=+/-1) and corners (+/-1, +/-1), including x/y AND 45deg/135deg diagonal
    pore-throat conductances and lab-frame inertia/harmonic anisotropy couplings!
    """

    def __init__(self, num_angles: int = 128, num_hi: int = 256):
        super().__init__()
        self.num_angles = num_angles
        self.num_hi = num_hi
        self.out_dim = num_angles + 72

        phi_lo = torch.linspace(0.0, 2.0 * np.pi, num_angles + 1, dtype=torch.float64)[:-1]
        phi_hi = torch.linspace(0.0, 2.0 * np.pi, num_hi + 1, dtype=torch.float64)[:-1]
        self.register_buffer("phi_lo", phi_lo)
        self.register_buffer("phi_hi", phi_hi)
        self.register_buffer("cos_lo", torch.cos(phi_lo))
        self.register_buffer("sin_lo", torch.sin(phi_lo))
        self.register_buffer("cos_hi", torch.cos(phi_hi))
        self.register_buffer("sin_hi", torch.sin(phi_hi))
        self.register_buffer("cos1_lo", torch.cos(phi_lo))
        self.register_buffer("sin1_lo", torch.sin(phi_lo))
        self.register_buffer("cos2_lo", torch.cos(2.0 * phi_lo))
        self.register_buffer("sin2_lo", torch.sin(2.0 * phi_lo))
        self.register_buffer("cos4_lo", torch.cos(4.0 * phi_lo))
        self.register_buffer("sin4_lo", torch.sin(4.0 * phi_lo))
        self.register_buffer("cos6_lo", torch.cos(6.0 * phi_lo))
        self.register_buffer("sin6_lo", torch.sin(6.0 * phi_lo))

    def _compute_radius_lab(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        m_eff: torch.Tensor,
        n1: torch.Tensor,
        n2: torch.Tensor,
        n3: torch.Tensor,
        theta: torch.Tensor,
        phi_lab: torch.Tensor,
    ) -> torch.Tensor:
        eps_abs = 1e-8
        alpha = phi_lab.unsqueeze(0) - theta.unsqueeze(1)  # (B, K)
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
        theta: torch.Tensor,
        use_ste_round_m: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute (features_200d, exact_solid_vf, exact_norm_perim)."""
        if use_ste_round_m:
            m_round = torch.round(m)
            m_eff = 2.0 * (m_round - m).detach() + 2.0 * m
        else:
            m_eff = 2.0 * m

        # 128-angle lab-frame boundary profile in [-1, 1]^2
        r_lo = self._compute_radius_lab(a, b, m_eff, n1, n2, n3, theta, self.phi_lo)
        x_lo = torch.clamp(r_lo * self.cos_lo.unsqueeze(0), -1.0, 1.0)
        y_lo = torch.clamp(r_lo * self.sin_lo.unsqueeze(0), -1.0, 1.0)
        r_clip = torch.sqrt(x_lo**2 + y_lo**2 + 1e-16)

        # 256-angle high-resolution exact area, perimeter, gaps & inertia in [-1, 1]^2
        r_hi = self._compute_radius_lab(a, b, m_eff, n1, n2, n3, theta, self.phi_hi)
        x_hi = torch.clamp(r_hi * self.cos_hi.unsqueeze(0), -1.0, 1.0)
        y_hi = torch.clamp(r_hi * self.sin_hi.unsqueeze(0), -1.0, 1.0)
        x_next = torch.roll(x_hi, shifts=-1, dims=1)
        y_next = torch.roll(y_hi, shifts=-1, dims=1)

        # Exact shoelace solid volume fraction in [0, 1]
        signed_2area = torch.sum(x_hi * y_next - x_next * y_hi, dim=1)
        area = 0.5 * torch.sqrt(signed_2area**2 + 1e-24) / 4.0
        fluid_vf = torch.clamp(1.0 - area, min=1e-5)

        # Exact clipped polygon perimeter / 4.0
        seg_len = torch.sqrt((x_next - x_hi) ** 2 + (y_next - y_hi) ** 2 + 1e-20)
        perim = torch.sum(seg_len, dim=1) / 4.0

        # Kozeny-Carman & hydraulic radius proxies
        kc = (fluid_vf**3) / (perim**2 + 1e-4)
        hyd_r = fluid_vf / (perim + 1e-4)

        # Axis-aligned fluid gaps & Stokes slit conductances
        x_span = torch.clamp((torch.amax(x_hi, dim=1) - torch.amin(x_hi, dim=1)) / 2.0, min=1e-5)
        y_span = torch.clamp((torch.amax(y_hi, dim=1) - torch.amin(y_hi, dim=1)) / 2.0, min=1e-5)
        gap_x = torch.clamp(1.0 - y_span, min=1e-4)  # channel height for x-flow
        gap_y = torch.clamp(1.0 - x_span, min=1e-4)  # channel width for y-flow
        cond_x = (gap_x**3) / (x_span + 0.05)
        cond_y = (gap_y**3) / (y_span + 0.05)

        # Diagonal 45deg / 135deg pore-throat spans & conductances (crucial for rotated blades!)
        inv_s2 = 1.0 / np.sqrt(2.0)
        d1_proj = (x_hi + y_hi) * inv_s2  # in [-sqrt(2), +sqrt(2)]
        d2_proj = (x_hi - y_hi) * inv_s2
        d1_span = torch.clamp((torch.amax(d1_proj, dim=1) - torch.amin(d1_proj, dim=1)) / (2.0 * np.sqrt(2.0)), min=1e-5)
        d2_span = torch.clamp((torch.amax(d2_proj, dim=1) - torch.amin(d2_proj, dim=1)) / (2.0 * np.sqrt(2.0)), min=1e-5)
        gap_d1 = torch.clamp(1.0 - d2_span, min=1e-4)
        gap_d2 = torch.clamp(1.0 - d1_span, min=1e-4)
        cond_d1 = (gap_d1**3) / (d1_span + 0.05)
        cond_d2 = (gap_d2**3) / (d2_span + 0.05)

        # Lab-frame 2D boundary moments & inertia tensor (I_xy directly encodes C01 sign/strength!)
        i_xx = torch.mean(x_hi**2, dim=1)
        i_yy = torch.mean(y_hi**2, dim=1)
        i_xy = torch.mean(x_hi * y_hi, dim=1)
        x_cm = torch.mean(x_hi, dim=1)
        y_cm = torch.mean(y_hi, dim=1)

        # Lab-frame complex Fourier harmonics (k=1, 2, 4, 6)
        c1 = torch.mean(r_clip * self.cos1_lo.unsqueeze(0), dim=1)
        s1 = torch.mean(r_clip * self.sin1_lo.unsqueeze(0), dim=1)
        c2 = torch.mean(r_clip * self.cos2_lo.unsqueeze(0), dim=1)
        s2 = torch.mean(r_clip * self.sin2_lo.unsqueeze(0), dim=1)
        c4 = torch.mean(r_clip * self.cos4_lo.unsqueeze(0), dim=1)
        s4 = torch.mean(r_clip * self.sin4_lo.unsqueeze(0), dim=1)
        c6 = torch.mean(r_clip * self.cos6_lo.unsqueeze(0), dim=1)
        s6 = torch.mean(r_clip * self.sin6_lo.unsqueeze(0), dim=1)

        # Radial statistics & roughness
        r_mean = torch.mean(r_clip, dim=1)
        r_std = torch.sqrt(torch.var(r_clip, dim=1, unbiased=False) + 1e-12)
        r_max = torch.amax(r_clip, dim=1)
        r_min = torch.amin(r_clip, dim=1)
        r_sorted, _ = torch.sort(r_clip, dim=1)
        q25 = r_sorted[:, self.num_angles // 4]
        q75 = r_sorted[:, (3 * self.num_angles) // 4]
        dr = torch.sqrt((torch.roll(r_clip, shifts=-1, dims=1) - r_clip) ** 2 + 1e-16)
        r_grad_mean = torch.mean(dr, dim=1)
        r_grad_max = torch.amax(dr, dim=1)
        # Smooth box-clipping indicator and corner proximity
        box_clip_frac = torch.mean(
            torch.sigmoid(20.0 * (torch.maximum(torch.abs(r_hi * self.cos_hi.unsqueeze(0)),
                                                torch.abs(r_hi * self.sin_hi.unsqueeze(0))) - 0.98)),
            dim=1,
        )
        corner_prox = torch.mean((x_hi * y_hi) ** 2, dim=1)

        scalars = torch.stack([
            # 10: Volume, perimeter, Kozeny-Carman
            area, torch.log10(torch.clamp(area, min=1e-6)),
            fluid_vf, torch.log10(fluid_vf),
            perim, torch.log10(torch.clamp(perim, min=1e-6)),
            kc, torch.log10(torch.clamp(kc, min=1e-10)),
            hyd_r, torch.log10(torch.clamp(hyd_r, min=1e-6)),
            # 16: Axis-aligned gaps & conductances
            x_span, y_span, gap_x, gap_y,
            torch.log10(gap_x), torch.log10(gap_y),
            gap_x**2, gap_y**2, gap_x**3, gap_y**3,
            cond_x, cond_y,
            torch.log10(torch.clamp(cond_x, min=1e-12)),
            torch.log10(torch.clamp(cond_y, min=1e-12)),
            torch.log10(x_span / y_span),
            torch.log10(gap_x / gap_y),
            # 14: Diagonal 45/135deg pore-throat gaps & conductances
            d1_span, d2_span, gap_d1, gap_d2,
            torch.log10(gap_d1), torch.log10(gap_d2),
            gap_d1**3, gap_d2**3,
            cond_d1, cond_d2,
            torch.log10(torch.clamp(cond_d1, min=1e-12)),
            torch.log10(torch.clamp(cond_d2, min=1e-12)),
            d1_span - d2_span,
            torch.log10(gap_d1 / gap_d2),
            # 6: Inertia tensor & centroid
            i_xx, i_yy, i_xy, i_xx - i_yy, x_cm, y_cm,
            # 8: Lab-frame complex harmonics
            c1, s1, c2, s2, c4, s4, c6, s6,
            # 10: Radial stats & roughness
            r_mean, r_std, r_max, r_min, q25, q75,
            r_grad_mean, r_grad_max, box_clip_frac, corner_prox,
            # 8: Explicit orientation & shape params
            torch.cos(theta), torch.sin(theta),
            torch.cos(2.0 * theta), torch.sin(2.0 * theta),
            torch.cos(4.0 * theta), torch.sin(4.0 * theta),
            m_eff / 22.0, torch.log10(torch.clamp(n1, min=0.1)),
        ], dim=1)

        feats = torch.cat([r_clip, scalars], dim=1)
        return feats, area, perim


# =============================================================================
# 3. GUARANTEED-SPD 2x2 PERMEABILITY TENSOR RESNET ENSEMBLE
# =============================================================================

class _SPDResBlock(nn.Module):
    def __init__(self, dim: int, dtype=torch.float64):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim, dtype=dtype)
        self.fc2 = nn.Linear(dim, dim, dtype=dtype)
        self.n1 = nn.LayerNorm(dim, dtype=dtype)
        self.n2 = nn.LayerNorm(dim, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.n1(self.fc1(x)))
        h = self.n2(self.fc2(h))
        return F.silu(x + h)


class _SingleSPDNet(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 320, num_blocks: int = 4, dtype=torch.float64):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, hidden, dtype=dtype)
        self.in_norm = nn.LayerNorm(hidden, dtype=dtype)
        self.blocks = nn.ModuleList([_SPDResBlock(hidden, dtype=dtype) for _ in range(num_blocks)])
        self.head = nn.Linear(hidden, 3, dtype=dtype)  # [z0_norm, z1_norm, z_rho_raw]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.in_norm(self.in_proj(x)))
        for blk in self.blocks:
            h = blk(h)
        return self.head(h)


class SquareGlobalSPDEnsemble(nn.Module):
    """5-member Residual MLP Ensemble predicting a strictly guaranteed-SPD 2x2 tensor (C00, C11, C01).

    Parameterization:
        C00 = 10^{z0},  C11 = 10^{z1},  rho = RHO_MAX * tanh(z_rho) in (-0.995, +0.995)
        C01 = rho * sqrt(C00 * C11)
    Guarantees det(C) = C00 * C11 * (1 - rho^2) > 0 everywhere with zero SPD violations!
    """

    def __init__(
        self,
        in_dim: int = 200,
        hidden: int = 320,
        num_blocks: int = 4,
        num_models: int = 5,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.hidden = hidden
        self.num_blocks = num_blocks
        self.num_models = num_models
        self.geom = SquareGlobalGeometryLayer(num_angles=128, num_hi=256)
        self.models = nn.ModuleList([
            _SingleSPDNet(in_dim=in_dim, hidden=hidden, num_blocks=num_blocks, dtype=torch.float64)
            for _ in range(num_models)
        ])
        self.register_buffer("x_mean", torch.zeros((1, in_dim), dtype=torch.float64))
        self.register_buffer("x_std", torch.ones((1, in_dim), dtype=torch.float64))
        self.register_buffer("z_mean", torch.zeros((1, 2), dtype=torch.float64))
        self.register_buffer("z_std", torch.ones((1, 2), dtype=torch.float64))

    def predict_params_from_feats(
        self, feats: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (logC00, logC11, rho, uncertainty_score) from precomputed 200D features."""
        xn = (feats - self.x_mean) / self.x_std
        raw = torch.stack([m(xn) for m in self.models], dim=0)  # (M, B, 3)
        z_diag = raw[:, :, :2] * self.z_std.unsqueeze(0) + self.z_mean.unsqueeze(0)
        rho_m = RHO_MAX * torch.tanh(raw[:, :, 2])  # (M, B)

        logC00 = torch.clamp(z_diag[:, :, 0].mean(dim=0), min=-6.0, max=0.5)
        logC11 = torch.clamp(z_diag[:, :, 1].mean(dim=0), min=-6.0, max=0.5)
        rho = rho_m.mean(dim=0)  # strictly in (-RHO_MAX, +RHO_MAX) by convexity!

        # Combined epistemic uncertainty across log-diagonals and off-diagonal correlation
        unc = z_diag.std(dim=0).mean(dim=1) + 0.5 * rho_m.std(dim=0)
        return logC00, logC11, rho, unc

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
        """Return (C00, C11, C01, exact_solid_vf, exact_norm_perim, uncertainty)."""
        feats, area, perim = self.geom(a, b, m, n1, n2, n3, theta, use_ste_round_m=use_ste_round_m)
        logC00, logC11, rho, unc = self.predict_params_from_feats(feats)
        C00 = torch.pow(10.0, logC00)
        C11 = torch.pow(10.0, logC11)
        C01 = rho * torch.sqrt(C00 * C11 + 1e-24)
        return C00, C11, C01, area, perim, unc


def train_square_global_spd_ensemble(
    sp6_train: np.ndarray,
    theta_train: np.ndarray,
    c00_train: np.ndarray,
    c11_train: np.ndarray,
    c01_train: np.ndarray,
    hidden: int = 320,
    num_blocks: int = 4,
    num_models: int = 5,
    epochs: int = 320,
    lr: float = 1.8e-3,
    batch_size: int = 512,
    sample_weights: Optional[np.ndarray] = None,
    huber_beta: float = 0.005,
    frob_weight: float = 0.35,
    rho_weight: float = 1.5,
    use_d4_aug: bool = True,
    warm_start: Optional[SquareGlobalSPDEnsemble] = None,
    device: Optional[str] = None,
) -> SquareGlobalSPDEnsemble:
    """Train SquareGlobalSPDEnsemble on GPU (if available) in float32, then cast to exact float64."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()

    if use_d4_aug:
        sp6_tr, th_tr, c00_tr, c11_tr, c01_tr, w_tr = d4_augment_square_global(
            sp6_train, theta_train, c00_train, c11_train, c01_train, sample_weights
        )
    else:
        sp6_tr, th_tr, c00_tr, c11_tr, c01_tr, w_tr = (
            sp6_train, theta_train, c00_train, c11_train, c01_train, sample_weights
        )

    if warm_start is not None:
        ens = warm_start.cpu().double()
        num_models = ens.num_models
    else:
        ens = SquareGlobalSPDEnsemble(in_dim=200, hidden=hidden, num_blocks=num_blocks, num_models=num_models)

    # Extract exact 200D lab-frame features in batches (float64 for exactness, then float32 for GPU speed)
    N = len(c00_tr)
    feats_list = []
    with torch.no_grad():
        for i0 in range(0, N, 4096):
            i1 = min(i0 + 4096, N)
            t_sp = torch.tensor(sp6_tr[i0:i1], dtype=torch.float64)
            t_th = torch.tensor(th_tr[i0:i1], dtype=torch.float64)
            f_blk, _, _ = ens.geom(
                t_sp[:, 0], t_sp[:, 1], t_sp[:, 2], t_sp[:, 3], t_sp[:, 4], t_sp[:, 5], t_th,
                use_ste_round_m=True,
            )
            feats_list.append(f_blk)
    feats_64 = torch.cat(feats_list, dim=0)

    c00_safe = np.maximum(c00_tr, 1e-12)
    c11_safe = np.maximum(c11_tr, 1e-12)
    rho_true = np.clip(c01_tr / np.sqrt(c00_safe * c11_safe), -RHO_MAX + 1e-4, RHO_MAX - 1e-4)
    z_diag_64 = torch.tensor(np.column_stack([np.log10(c00_safe), np.log10(c11_safe)]), dtype=torch.float64)

    if warm_start is None:
        x_mean = feats_64.mean(dim=0, keepdim=True)
        x_std = torch.clamp(feats_64.std(dim=0, keepdim=True), min=1e-6)
        z_mean = z_diag_64.mean(dim=0, keepdim=True)
        z_std = torch.clamp(z_diag_64.std(dim=0, keepdim=True), min=1e-6)
        ens.x_mean.copy_(x_mean)
        ens.x_std.copy_(x_std)
        ens.z_mean.copy_(z_mean)
        ens.z_std.copy_(z_std)
    else:
        x_mean, x_std = ens.x_mean.clone(), ens.x_std.clone()
        z_mean, z_std = ens.z_mean.clone(), ens.z_std.clone()

    X_32 = ((feats_64 - x_mean) / x_std).float().to(device)
    Z_norm_32 = ((z_diag_64 - z_mean) / z_std).float().to(device)
    RHO_32 = torch.tensor(rho_true, dtype=torch.float32, device=device)
    C_true_32 = torch.tensor(np.column_stack([c00_safe, c11_safe, c01_tr]), dtype=torch.float32, device=device)
    frob_den_32 = torch.sqrt(C_true_32[:, 0] ** 2 + C_true_32[:, 1] ** 2 + 2.0 * C_true_32[:, 2] ** 2 + 1e-18)
    z_mean_32 = z_mean.float().to(device)
    z_std_32 = z_std.float().to(device)
    W_32 = (
        torch.tensor(w_tr / np.mean(w_tr), dtype=torch.float32, device=device)
        if w_tr is not None
        else torch.ones(N, dtype=torch.float32, device=device)
    )

    print(f"  Training {num_models}-model SquareGlobalSPDEnsemble on {device} (N={N}, epochs={epochs})...", flush=True)
    for m_idx in range(num_models):
        torch.manual_seed(3000 + 101 * m_idx)
        np.random.seed(3000 + 101 * m_idx)
        net = _SingleSPDNet(in_dim=ens.in_dim, hidden=ens.hidden, num_blocks=ens.num_blocks, dtype=torch.float32).to(device)
        if warm_start is not None:
            net.load_state_dict({k: v.float().to(device) for k, v in ens.models[m_idx].state_dict().items()})

        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

        net.train()
        for ep in range(epochs):
            perm = torch.randperm(N, device=device)
            for i in range(0, N, batch_size):
                idx = perm[i : i + batch_size]
                xb = X_32[idx]
                zb = Z_norm_32[idx]
                rb = RHO_32[idx]
                cb = C_true_32[idx]
                fb = frob_den_32[idx]
                wb = W_32[idx]

                opt.zero_grad(set_to_none=True)
                out = net(xb)
                pred_zn = out[:, :2]
                pred_rho = RHO_MAX * torch.tanh(out[:, 2])

                # 1. Normalized log-diagonal Huber + MSE loss
                l_diag = F.smooth_l1_loss(pred_zn, zb, beta=huber_beta, reduction="none").mean(dim=1)
                l_diag = l_diag + 0.15 * ((pred_zn - zb) ** 2).mean(dim=1)

                # 2. Off-diagonal correlation rho Huber + MSE loss
                l_rho = F.smooth_l1_loss(pred_rho, rb, beta=0.01, reduction="none") + 0.25 * (pred_rho - rb) ** 2

                # 3. Direct relative 2x2 tensor Frobenius error loss!
                pred_z = torch.clamp(pred_zn * z_std_32 + z_mean_32, min=-6.0, max=0.5)
                p_c00 = torch.pow(10.0, pred_z[:, 0])
                p_c11 = torch.pow(10.0, pred_z[:, 1])
                p_c01 = pred_rho * torch.sqrt(p_c00 * p_c11 + 1e-24)
                frob_num = torch.sqrt(
                    (p_c00 - cb[:, 0]) ** 2 + (p_c11 - cb[:, 1]) ** 2 + 2.0 * (p_c01 - cb[:, 2]) ** 2 + 1e-20
                )
                l_frob = frob_num / fb

                loss = torch.mean(wb * (l_diag + rho_weight * l_rho + frob_weight * l_frob))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
            sched.step()

        ens.models[m_idx].load_state_dict({k: v.detach().cpu().double() for k, v in net.state_dict().items()})

    ens.eval()
    print(f"  Finished training SquareGlobalSPDEnsemble in {time.time() - t0:.1f}s!", flush=True)
    return ens


def save_square_global_spd(path: str, ens: SquareGlobalSPDEnsemble, meta: Optional[dict] = None):
    torch.save({
        "state_dict": ens.state_dict(),
        "in_dim": ens.in_dim,
        "hidden": ens.hidden,
        "num_blocks": ens.num_blocks,
        "num_models": ens.num_models,
        "meta": meta or {},
    }, path)


def load_square_global_spd(path: str) -> SquareGlobalSPDEnsemble:
    d = torch.load(path, map_location="cpu", weights_only=False)
    ens = SquareGlobalSPDEnsemble(
        in_dim=d["in_dim"],
        hidden=d["hidden"],
        num_blocks=d["num_blocks"],
        num_models=d["num_models"],
    )
    ens.load_state_dict(d["state_dict"])
    ens.eval()
    return ens


# =============================================================================
# 4. DIRECT MULTISCALE TOPOLOGY OPTIMIZER FOR SQUARE-GLOBAL SPD
# =============================================================================

@dataclass
class SquareGlobalOptConfig:
    mode: str = "smooth_low_m"
    num_epochs: int = 301
    lr: float = 4e-3
    alpha0: float = 1.0
    del_alpha: float = 0.25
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
    nn_seed: int = 2026
    snapshot_epochs: List[int] = field(default_factory=lambda: [0, 150, 300])
    re_init_j0_epoch: Optional[int] = 20
    print_every: int = 150
    init_state_dict: Optional[dict] = None
    # Physical two-scale eps^2 & open-fluid gate options (Gen 4b)
    cell_scale_eps: float = 1.0          # 1.0 = TOMAS unscaled; mesh.elem_dx = physical eps^2!
    use_open_fluid_gate: bool = False    # True = smoothly zero phantom Brinkman drag on open cells
    open_vcut_lo: float = 0.0026         # Exact 0.0 drag for min-speck open cells (a=b=0.05 -> vf<=0.0025)
    open_vcut_hi: float = 0.0055         # Exact 1.0 drag above 0.55% solid (prevents thin-fin gate gaming!)
    # Coupled Binary Existence Field & Manufacturable Lower Bound options (Gen 4c)
    use_existence_field: bool = False    # True = explicit chi_e in {0,1} coupled across drag, Gamma, vf & explicit mask
    min_ab: float = 0.05                 # Set 0.12 for Gen 4c printable solid cells (still allows 6.25:1 vanes!)
    exist_beta_start: float = 1.5        # Initial Heaviside sharpness beta
    exist_beta_end: float = 20.0         # Final Heaviside sharpness beta before STE
    exist_ste_frac: float = 0.75         # Epoch fraction where exact binary STE chi_e in {0,1} activates
    exist_ramp_q: float = 3.0            # RAMP concave drag penalty (1+q)*chi/(1+q*chi); exact identity on {0,1}!
    re_init_j0_epochs: Optional[List[int]] = None  # Optional multiple J0 re-anchor epochs (e.g. [20, 60])
    lobe_tau_start: float = 1.2          # Initial Softmax temperature for smooth_low_m lobe switching


def run_square_global_optimization(
    solver: FastFluidSolver,
    surrogate: SquareGlobalSPDEnsemble,
    cfg: SquareGlobalOptConfig,
) -> Dict:
    """Run direct zero-bottleneck multiscale optimization using fixed-lattice SquareGlobalSPDEnsemble."""
    t0 = time.time()
    mesh = solver.mesh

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
        use_existence_field=cfg.use_existence_field,
        min_ab=cfg.min_ab,
    )
    if cfg.init_state_dict is not None:
        net.load_state_dict(cfg.init_state_dict)

    optimizer = optim.Adam(net.parameters(), amsgrad=True, lr=cfg.lr)
    use_ste = cfg.mode not in ("smooth_m2", "ellipse", "fish_school")

    history = {
        "epoch": [],
        "dissipated_power": [],
        "contact_area": [],
        "fluid_vol_frac": [],
        "constraint_val": [],
    }
    snapshots = {}
    J0 = 1.0
    last_state = {}

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(4)
    try:
        for epoch in range(cfg.num_epochs):
            optimizer.zero_grad()
            a, b, m, n1, n2, n3, theta_raw, aux = net(xy_feat)
            theta = theta_raw * theta_signs
            frac = epoch / max(cfg.num_epochs - 1, 1)

            if cfg.mode == "smooth_low_m":
                B = a.shape[0]
                tau_0 = cfg.lobe_tau_start
                tau = max(0.05, tau_0 * (0.05 / tau_0) ** min(frac / 0.70, 1.0))
                lobe_logits = aux["lobe_logits"]
                w_soft = torch.softmax(lobe_logits / tau, dim=1)
                if frac >= 0.70:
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

                a3 = aux["a_k"].T.reshape(-1)
                b3 = aux["b_k"].T.reshape(-1)
                m3 = torch.cat([
                    torch.ones(B, dtype=torch.float64),
                    2.0 * torch.ones(B, dtype=torch.float64),
                    3.0 * torch.ones(B, dtype=torch.float64),
                ], dim=0)
                n13 = aux["n1_k"].T.reshape(-1)
                n23 = aux["n2_k"].T.reshape(-1)
                n33 = aux["n3_k"].T.reshape(-1)
                th3 = theta.repeat(3)

                feats3, vf3, per3 = surrogate.geom(a3, b3, m3, n13, n23, n33, th3, use_ste_round_m=False)
                logC00_3, logC11_3, rho_3, unc_3 = surrogate.predict_params_from_feats(feats3)

                logC00_k = logC00_3.view(3, B).T
                logC11_k = logC11_3.view(3, B).T
                rho_k = rho_3.view(3, B).T
                vf_k = vf3.view(3, B).T
                per_k = per3.view(3, B).T
                unc_k = unc_3.view(3, B).T

                # SPD-preserving convex blending in (logC00, logC11, rho) space!
                logC00 = torch.sum(w * logC00_k, dim=1)
                logC11 = torch.sum(w * logC11_k, dim=1)
                rho = torch.sum(w * rho_k, dim=1)
                C00 = torch.pow(10.0, logC00)
                C11 = torch.pow(10.0, logC11)
                C01 = rho * torch.sqrt(C00 * C11 + 1e-24)
                solid_vf = torch.sum(w * vf_k, dim=1)
                norm_perim = torch.sum(w * per_k, dim=1)
                unc = torch.sum(w * unc_k, dim=1)
            else:
                C00, C11, C01, solid_vf, norm_perim, unc = surrogate(
                    a, b, m, n1, n2, n3, theta, use_ste_round_m=use_ste
                )

            exist_mask_t = None
            exist_prob_t = None
            if cfg.use_existence_field:
                rho_raw = torch.sigmoid(aux["exist_logit"])
                exist_prob_t = rho_raw
                beta = cfg.exist_beta_start * (
                    cfg.exist_beta_end / max(cfg.exist_beta_start, 1e-6)
                ) ** min(frac / max(cfg.exist_ste_frac, 1e-6), 1.0)
                eta = 0.5
                t_eta = torch.tanh(torch.tensor(beta * eta, dtype=torch.float64))
                chi_soft = (t_eta + torch.tanh(beta * (rho_raw - eta))) / (2.0 * t_eta)
                if frac >= cfg.exist_ste_frac:
                    chi_hard = (rho_raw >= eta).to(dtype=torch.float64)
                    chi = (chi_hard - chi_soft).detach() + chi_soft
                else:
                    chi = chi_soft
                exist_mask_t = chi
                # RAMP concave drag penalty repels grayscale chi in (0,1); exact identity on {0,1}!
                q_r = cfg.exist_ramp_q
                solid_gate = ((1.0 + q_r) * chi) / (1.0 + q_r * chi)
                eff_solid_vf = chi * solid_vf
                eff_norm_perim = chi * norm_perim
            elif cfg.use_open_fluid_gate:
                t_g = torch.clamp(
                    (solid_vf - cfg.open_vcut_lo) / max(cfg.open_vcut_hi - cfg.open_vcut_lo, 1e-8),
                    0.0, 1.0,
                )
                solid_gate = t_g * t_g * (3.0 - 2.0 * t_g)
                eff_solid_vf = solid_vf
                eff_norm_perim = norm_perim
            else:
                solid_gate = None
                eff_solid_vf = solid_vf
                eff_norm_perim = norm_perim

            fluid_vf = 1.0 - eff_solid_vf
            elem_perim = mesh.elem_dx * cfg.perim_scale * eff_norm_perim

            fluid_loss, S = solver.solve_and_objective_full_tensor(
                C00, C11, C01, cell_scale_eps=cfg.cell_scale_eps, solid_gate=solid_gate
            )

            reinit_list = cfg.re_init_j0_epochs
            if epoch == 0 or (cfg.re_init_j0_epoch is not None and epoch == cfg.re_init_j0_epoch) or (
                reinit_list is not None and epoch in reinit_list
            ):
                J0 = fluid_loss.item()

            alpha = cfg.alpha0 + epoch * cfg.del_alpha
            if cfg.constraint_type == ConstraintType.PERIMETER:
                g = 1.0 - torch.sum(elem_perim) / cfg.desired_perimeter
            elif cfg.constraint_type == ConstraintType.VOLUME:
                g = torch.mean(fluid_vf) / cfg.desired_vol_frac - 1.0
            else:
                g = torch.tensor(0.0, dtype=torch.float64)

            total_loss = fluid_loss / J0 + alpha * (g**2)
            if cfg.use_existence_field and frac < cfg.exist_ste_frac:
                # Tiny soft-epoch logit L2 regularizer prevents dead-gradient sigmoid saturation
                total_loss = total_loss + 1e-3 * torch.mean(aux["exist_logit"] ** 2)

            sp6_np = torch.stack([a, b, m, n1, n2, n3], dim=1).detach().cpu().numpy()
            th_np = theta.detach().cpu().numpy()
            G_val = torch.sum(elem_perim).item()
            vf_val = torch.mean(fluid_vf).item()
            J_val = fluid_loss.item()
            ex_mask_np = exist_mask_t.detach().cpu().numpy().copy() if exist_mask_t is not None else None
            ex_prob_np = exist_prob_t.detach().cpu().numpy().copy() if exist_prob_t is not None else None

            history["epoch"].append(epoch)
            history["dissipated_power"].append(J_val)
            history["contact_area"].append(G_val)
            history["fluid_vol_frac"].append(vf_val)
            history["constraint_val"].append(g.item())

            if epoch in cfg.snapshot_epochs:
                snap = {
                    "shape_params_6": sp6_np.copy(),
                    "theta": th_np.copy(),
                    "dissipated_power": J_val,
                    "contact_area": G_val,
                    "fluid_vol_frac": vf_val,
                }
                if ex_mask_np is not None:
                    snap["exist_mask"] = ex_mask_np.copy()
                snapshots[epoch] = snap

            last_state = {
                "epoch": epoch,
                "shape_params_6": sp6_np.copy(),
                "theta": th_np.copy(),
                "C00": C00.detach().cpu().numpy().copy(),
                "C11": C11.detach().cpu().numpy().copy(),
                "C01": C01.detach().cpu().numpy().copy(),
                "S": S.detach().cpu().numpy().copy(),
                "dissipated_power": J_val,
                "contact_area": G_val,
                "fluid_vol_frac": vf_val,
                "solid_vf_per_elem": eff_solid_vf.detach().cpu().numpy().copy(),
                "raw_solid_vf_per_elem": solid_vf.detach().cpu().numpy().copy(),
                "perim_per_elem": elem_perim.detach().cpu().numpy().copy(),
                "unc_mean": float(unc.mean().item()),
            }
            if ex_mask_np is not None:
                last_state["exist_mask"] = ex_mask_np
                last_state["exist_prob"] = ex_prob_np

            if epoch % cfg.print_every == 0 or epoch == cfg.num_epochs - 1:
                ex_str = f" | solid={int(np.sum(ex_mask_np > 0.5))}/{len(ex_mask_np)}" if ex_mask_np is not None else ""
                print(
                    f"  [SqGlobal-{cfg.mode} eps={cfg.cell_scale_eps:.3f}] Ep {epoch:3d}/{cfg.num_epochs-1} | "
                    f"J={J_val:9.3f} | Gamma={G_val:6.2f} | fluid_vf={vf_val:.4f} | g={g.item():+.4f}{ex_str}",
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
