"""Step 14: Fixed-Lattice Full-SPD-Tensor Square-Global Geom-ResNet Training & Active Learning.

Pipeline:
  1. Generate & cache Stage-1 7D Rotated Super-Shape Dataset (`data/dataset_square_global_4000.npz`):
     4,000 diverse super-shapes sampled in the exact D4 fundamental orientation domain [0, pi/4]
     (with 10% exact 0 deg, 10% exact 45 deg, 80% uniform in (0, pi/4)), evaluated via exact
     unique-node 150x150 periodic Stokes homogenization -> 8x D4 symmetry augmentation = 32,000
     exact full-tensor (C00, C11, C01) training samples covering all of [0, 2*pi).
  2. Generate & cache Independent Unseen 500-Shape Rotated 7D Test Set (`data/dataset_square_global_test_500.npz`,
     fresh seed 99999, full theta in [0, 2*pi)), PLUS exact theta=0 FEA on the same 500 shapes to measure
     the irreducible physics error floor of any local-frame R(theta) C(0) R(theta)^T approximation!
  3. Train Round-1 5-member `SquareGlobalSPDEnsemble` on GPU (`data/square_global_spd_r1.pt`), verify
     unseen 500-shape full-tensor accuracy, zero SPD violations, and D4 equivariance.
  4. Round-2 Closed-Loop Active Learning (`data/dataset_square_global_al_800.npz` ->
     `data/square_global_spd_al_final.pt`):
     Run exploratory optimizations (nn_seed=77, distinct from production seed 2026) across Bent Pipe,
     Diffuser, Bifurcated Pipe, and Double Pipe at BOTH unscaled eps=1 and physical eps^2 + open gate;
     select 800 highest-uncertainty + diverse optimizer-visited + perturbed cells; homogenize at 150x150;
     8x D4 augment (+6,400 -> 38,400 total samples, weight=2.5 on AL); GPU warm-start fine-tune.
  5. Cross-Generation Rotated Unit-Cell Audit comparing:
     - Gen 1: Baseline 2D VAE (on-manifold rotated 300-cell audit)
     - Gen 2: Calibrated 2D VAE (on-manifold rotated 300-cell audit)
     - Gen 3: Geom-ResNet v2-AL [Local-Frame R(theta) C(0) R(theta)^T] (unseen 500-shape rotated test)
     - Physics Ceiling: Oracle Exact 150x150 theta=0 FEA + R(theta) C(0) R(theta)^T (unseen 500-shape)
     - Gen 4 (R1): Square-Global SPD (unseen 500-shape)
     - Gen 4 (Final AL): Square-Global SPD-AL (unseen 500-shape + on-manifold + D4 equivariance)
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys
import time
import json
import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from tomas import supershape as ss
from tomas.fluid_solver import Q2Q1Mesh, BoundingBox, FluidProblem, FastFluidSolver
from tomas.optimizer import ConstraintType
from tomas.vae_model import load_vae_bundle, renormalize_output, DEFAULT_NORM_TYPES
from tomas.enhanced_surrogate import load_calibrated_vae_bundle
from tomas.geom_resnet_surrogate import load_geom_resnet
from tomas.square_global_surrogate import (
    homogenize_rotated_square_batch,
    d4_augment_square_global,
    SquareGlobalSPDEnsemble,
    train_square_global_spd_ensemble,
    save_square_global_spd,
    load_square_global_spd,
    SquareGlobalOptConfig,
    run_square_global_optimization,
)


# =============================================================================
# 1. SAMPLING HELPERS (D4 Fundamental Domain [0, pi/4] for Training, [0, 2pi) for Test)
# =============================================================================

def _log_uniform(rng: np.random.Generator, lo: float, hi: float, n: int) -> np.ndarray:
    return np.exp(rng.uniform(np.log(lo), np.log(hi), size=n))


def _sample_extreme_n(rng: np.random.Generator, n: int, lo: float = 0.5, hi: float = 10.0) -> np.ndarray:
    n_u = n // 2
    n_l = (n - n_u) // 2
    n_h = n - n_u - n_l
    arr = np.concatenate([
        rng.uniform(lo, hi, n_u),
        rng.uniform(lo, lo + 0.18 * (hi - lo), n_l),
        rng.uniform(hi - 0.25 * (hi - lo), hi, n_h),
    ])
    rng.shuffle(arr)
    return arr


def _sample_fundamental_theta(rng: np.random.Generator, n: int) -> np.ndarray:
    """Sample theta in exact D4 fundamental domain [0, pi/4] with extra density on 0 and pi/4 extrema."""
    n0 = n // 10
    n45 = n // 10
    nu = n - n0 - n45
    th = np.concatenate([
        np.zeros(n0, dtype=np.float64),
        np.full(n45, 0.25 * np.pi, dtype=np.float64),
        rng.uniform(0.0, 0.25 * np.pi, nu),
    ])
    rng.shuffle(th)
    return th


def sample_stage1_7d_shapes(seed: int = 202604) -> tuple:
    """Generate 4,000 diverse 7D super-shapes in D4 fundamental domain [0, pi/4]."""
    rng = np.random.default_rng(seed)
    blocks = []

    # --- Block A: 1,400 m_eff=2 (m=1.0) shapes ---
    # A1: 450 general log-uniform (a,b) + full (n1,n2,n3)
    n = 450
    blocks.append(np.column_stack([
        _log_uniform(rng, 0.05, 0.75, n),
        _log_uniform(rng, 0.05, 0.75, n),
        np.ones(n),
        rng.uniform(0.5, 10.0, n),
        rng.uniform(0.5, 10.0, n),
        rng.uniform(0.5, 10.0, n),
    ]))
    # A2: 550 extreme elongated streamlined blades (highest rotation & lattice-clipping anisotropy!)
    for swap in [False, True]:
        n = 275
        big = rng.uniform(0.38, 0.75, n)
        small = _log_uniform(rng, 0.05, 0.24, n)
        a, b = (small, big) if swap else (big, small)
        blocks.append(np.column_stack([
            a, b, np.ones(n),
            _sample_extreme_n(rng, n, 0.5, 10.0),
            _sample_extreme_n(rng, n, 0.5, 10.0),
            _sample_extreme_n(rng, n, 0.5, 10.0),
        ]))
    # A3: 400 large high-perimeter teardrops / thick airfoils / corner-clipping blocks
    n = 400
    blocks.append(np.column_stack([
        rng.uniform(0.35, 0.75, n),
        rng.uniform(0.30, 0.75, n),
        np.ones(n),
        _sample_extreme_n(rng, n, 0.5, 10.0),
        _sample_extreme_n(rng, n, 0.5, 10.0),
        _sample_extreme_n(rng, n, 0.5, 10.0),
    ]))

    # --- Block B: 1,000 smooth m_eff=4 (m=2.0) shapes (n1 in [2,10], n2,n3 in [2,8]) ---
    # B1: 350 log-uniform (a,b)
    n = 350
    blocks.append(np.column_stack([
        _log_uniform(rng, 0.05, 0.75, n),
        _log_uniform(rng, 0.05, 0.75, n),
        np.full(n, 2.0),
        rng.uniform(2.0, 10.0, n),
        rng.uniform(2.0, 8.0, n),
        rng.uniform(2.0, 8.0, n),
    ]))
    # B2: 350 extreme streamlined m_eff=4 blades / bars
    for swap in [False, True]:
        n = 175
        big = rng.uniform(0.42, 0.75, n)
        small = _log_uniform(rng, 0.05, 0.22, n)
        a, b = (small, big) if swap else (big, small)
        blocks.append(np.column_stack([
            a, b, np.full(n, 2.0),
            _sample_extreme_n(rng, n, 2.0, 10.0),
            _sample_extreme_n(rng, n, 2.0, 8.0),
            _sample_extreme_n(rng, n, 2.0, 8.0),
        ]))
    # B3: 300 large high-perimeter rounded squares / dog-bones / crosses
    n = 300
    blocks.append(np.column_stack([
        rng.uniform(0.38, 0.75, n),
        rng.uniform(0.38, 0.75, n),
        np.full(n, 2.0),
        _sample_extreme_n(rng, n, 2.0, 10.0),
        _sample_extreme_n(rng, n, 2.0, 8.0),
        _sample_extreme_n(rng, n, 2.0, 8.0),
    ]))

    # --- Block C: 1,000 smooth m_eff=6 (m=3.0) shapes (n1 in [2,10], n2,n3 in [2,8]) ---
    # C1: 350 log-uniform (a,b)
    n = 350
    blocks.append(np.column_stack([
        _log_uniform(rng, 0.05, 0.75, n),
        _log_uniform(rng, 0.05, 0.75, n),
        np.full(n, 3.0),
        rng.uniform(2.0, 10.0, n),
        rng.uniform(2.0, 8.0, n),
        rng.uniform(2.0, 8.0, n),
    ]))
    # C2: 350 high-perimeter smooth 3-fin trefoils & 6-lobe wavy gears
    n = 350
    blocks.append(np.column_stack([
        rng.uniform(0.38, 0.75, n),
        rng.uniform(0.38, 0.75, n),
        np.full(n, 3.0),
        rng.uniform(2.0, 6.0, n),
        rng.uniform(3.5, 8.0, n),
        rng.uniform(3.5, 8.0, n),
    ]))
    # C3: 300 asymmetric elongated 3-lobe fins
    for swap in [False, True]:
        n = 150
        big = rng.uniform(0.38, 0.75, n)
        small = _log_uniform(rng, 0.05, 0.25, n)
        a, b = (small, big) if swap else (big, small)
        blocks.append(np.column_stack([
            a, b, np.full(n, 3.0),
            _sample_extreme_n(rng, n, 2.0, 10.0),
            _sample_extreme_n(rng, n, 2.0, 8.0),
            _sample_extreme_n(rng, n, 2.0, 8.0),
        ]))

    # --- Block D: 600 general 6D super-shapes (m in {1..11}, full n in [0.5,10], incl. open & dense regimes) ---
    n = 600
    blocks.append(np.column_stack([
        _log_uniform(rng, 0.05, 0.75, n),
        _log_uniform(rng, 0.05, 0.75, n),
        rng.integers(1, 12, size=n).astype(np.float64),
        rng.uniform(0.5, 10.0, n),
        rng.uniform(0.5, 10.0, n),
        rng.uniform(0.5, 10.0, n),
    ]))

    sp6 = np.vstack(blocks)
    assert sp6.shape == (4000, 6)
    theta = _sample_fundamental_theta(rng, len(sp6))
    return sp6, theta


def sample_unseen_rotated_test_500(seed: int = 99999) -> tuple:
    """Independent 500-shape rotated 7D test set (full theta in [0, 2*pi), NEVER trained on)."""
    rng = np.random.default_rng(seed)
    blocks = []
    tags = []

    # 120 extreme elongated m_eff=2 blades
    for swap in [False, True]:
        n = 60
        big = rng.uniform(0.40, 0.75, n)
        small = _log_uniform(rng, 0.05, 0.20, n)
        a, b = (small, big) if swap else (big, small)
        blocks.append(np.column_stack([
            a, b, np.ones(n),
            rng.uniform(0.5, 10.0, n), rng.uniform(0.5, 10.0, n), rng.uniform(0.5, 10.0, n),
        ]))
        tags.extend(["m2_blade"] * n)

    # 80 general/large m_eff=2
    n = 80
    blocks.append(np.column_stack([
        _log_uniform(rng, 0.05, 0.75, n), _log_uniform(rng, 0.05, 0.75, n), np.ones(n),
        rng.uniform(0.5, 10.0, n), rng.uniform(0.5, 10.0, n), rng.uniform(0.5, 10.0, n),
    ]))
    tags.extend(["m2_general"] * n)

    # 100 smooth m_eff=4
    n = 100
    blocks.append(np.column_stack([
        _log_uniform(rng, 0.05, 0.75, n), _log_uniform(rng, 0.05, 0.75, n), np.full(n, 2.0),
        rng.uniform(2.0, 10.0, n), rng.uniform(2.0, 8.0, n), rng.uniform(2.0, 8.0, n),
    ]))
    tags.extend(["m4_smooth"] * n)

    # 100 smooth m_eff=6
    n = 100
    blocks.append(np.column_stack([
        _log_uniform(rng, 0.05, 0.75, n), _log_uniform(rng, 0.05, 0.75, n), np.full(n, 3.0),
        rng.uniform(2.0, 10.0, n), rng.uniform(2.0, 8.0, n), rng.uniform(2.0, 8.0, n),
    ]))
    tags.extend(["m6_smooth"] * n)

    # 100 general 6D (m in 1..11)
    n = 100
    blocks.append(np.column_stack([
        _log_uniform(rng, 0.05, 0.75, n), _log_uniform(rng, 0.05, 0.75, n),
        rng.integers(1, 12, size=n).astype(np.float64),
        rng.uniform(0.5, 10.0, n), rng.uniform(0.5, 10.0, n), rng.uniform(0.5, 10.0, n),
    ]))
    tags.extend(["general_6d"] * n)

    sp6 = np.vstack(blocks)
    theta = rng.uniform(0.0, 2.0 * np.pi, size=len(sp6))
    return sp6, theta, np.array(tags)


def _filter_valid(sp6, theta, res_dict):
    c00, c11, c01 = res_dict["c00"], res_dict["c11"], res_dict["c01"]
    det = c00 * c11 - c01 * c01
    valid = (
        (c00 > 1e-9) & (c11 > 1e-9) & (det > 1e-18)
        & np.isfinite(c00) & np.isfinite(c11) & np.isfinite(c01)
    )
    return {
        "shape_params": sp6[valid],
        "theta": theta[valid],
        "c00": c00[valid],
        "c11": c11[valid],
        "c01": c01[valid],
        "norm_area": res_dict["norm_area"][valid],
        "norm_perim": res_dict["norm_perim"][valid],
        "valid_mask": valid,
    }


# =============================================================================
# 2. METRICS & CROSS-GENERATION EVALUATORS
# =============================================================================

def tensor_error_metrics(
    p_c00: np.ndarray,
    p_c11: np.ndarray,
    p_c01: np.ndarray,
    t_c00: np.ndarray,
    t_c11: np.ndarray,
    t_c01: np.ndarray,
) -> dict:
    """Compute exact 2x2 tensor Frobenius, diagonal, off-diagonal, log-R^2, and SPD metrics."""
    frob_num = np.sqrt((p_c00 - t_c00) ** 2 + (p_c11 - t_c11) ** 2 + 2.0 * (p_c01 - t_c01) ** 2)
    frob_den = np.sqrt(t_c00 ** 2 + t_c11 ** 2 + 2.0 * t_c01 ** 2 + 1e-24)
    frob_pct = 100.0 * frob_num / frob_den

    e00 = 100.0 * np.abs(p_c00 - t_c00) / np.maximum(t_c00, 1e-12)
    e11 = 100.0 * np.abs(p_c11 - t_c11) / np.maximum(t_c11, 1e-12)
    # Off-diagonal error normalized by diagonal scale sqrt(C00*C11) (well-defined even when C01=0!)
    diag_scale = np.sqrt(np.maximum(t_c00 * t_c11, 1e-24))
    e01_norm = 100.0 * np.abs(p_c01 - t_c01) / diag_scale

    # Relative error on C01 specifically where |rho_true| > 0.05 (strongly anisotropic rotated cells)
    rho_t = t_c01 / diag_scale
    rho_p = p_c01 / np.sqrt(np.maximum(p_c00 * p_c11, 1e-24))
    rho_mae = float(np.mean(np.abs(rho_p - rho_t)))
    aniso_mask = np.abs(rho_t) > 0.05
    if np.any(aniso_mask):
        c01_aniso_med_pct = float(np.median(100.0 * np.abs(p_c01[aniso_mask] - t_c01[aniso_mask]) / np.abs(t_c01[aniso_mask])))
        frob_aniso_med_pct = float(np.median(frob_pct[aniso_mask]))
        frob_aniso_p90_pct = float(np.percentile(frob_pct[aniso_mask], 90))
    else:
        c01_aniso_med_pct, frob_aniso_med_pct, frob_aniso_p90_pct = 0.0, 0.0, 0.0

    # Log-R^2 on diagonals
    r2_00 = 1.0 - np.sum((np.log10(np.maximum(p_c00, 1e-12)) - np.log10(t_c00)) ** 2) / np.sum(
        (np.log10(t_c00) - np.mean(np.log10(t_c00))) ** 2
    )
    r2_11 = 1.0 - np.sum((np.log10(np.maximum(p_c11, 1e-12)) - np.log10(t_c11)) ** 2) / np.sum(
        (np.log10(t_c11) - np.mean(np.log10(t_c11))) ** 2
    )
    r2_rho = 1.0 - np.sum((rho_p - rho_t) ** 2) / max(np.sum((rho_t - np.mean(rho_t)) ** 2), 1e-12)

    det_p = p_c00 * p_c11 - p_c01 ** 2
    spd_violations = int(np.sum((p_c00 <= 0) | (p_c11 <= 0) | (det_p <= 0)))

    return {
        "n_samples": int(len(t_c00)),
        "frob_med_pct": float(np.median(frob_pct)),
        "frob_mean_pct": float(np.mean(frob_pct)),
        "frob_p90_pct": float(np.percentile(frob_pct, 90)),
        "frob_p95_pct": float(np.percentile(frob_pct, 95)),
        "c00_med_pct": float(np.median(e00)),
        "c00_p90_pct": float(np.percentile(e00, 90)),
        "c11_med_pct": float(np.median(e11)),
        "c11_p90_pct": float(np.percentile(e11, 90)),
        "c01_diag_norm_med_pct": float(np.median(e01_norm)),
        "c01_diag_norm_p90_pct": float(np.percentile(e01_norm, 90)),
        "c01_aniso_med_pct": c01_aniso_med_pct,
        "frob_aniso_med_pct": frob_aniso_med_pct,
        "frob_aniso_p90_pct": frob_aniso_p90_pct,
        "rho_mae": rho_mae,
        "log_r2_c00": float(r2_00),
        "log_r2_c11": float(r2_11),
        "r2_rho": float(r2_rho),
        "spd_violations": spd_violations,
    }


def rotate_diag_tensor(c00: np.ndarray, c11: np.ndarray, theta: np.ndarray):
    """R(theta) diag(c00, c11) R(theta)^T."""
    c, s = np.cos(theta), np.sin(theta)
    return c00 * c * c + c11 * s * s, c11 * c * c + c00 * s * s, (c00 - c11) * c * s


def eval_square_global_ensemble(ens: SquareGlobalSPDEnsemble, sp6: np.ndarray, theta: np.ndarray,
                                c00: np.ndarray, c11: np.ndarray, c01: np.ndarray,
                                tags: np.ndarray = None) -> dict:
    with torch.no_grad():
        t_sp = torch.tensor(sp6, dtype=torch.float64)
        t_th = torch.tensor(theta, dtype=torch.float64)
        p00, p11, p01, p_vf, p_per, p_unc = ens(
            t_sp[:, 0], t_sp[:, 1], t_sp[:, 2], t_sp[:, 3], t_sp[:, 4], t_sp[:, 5], t_th,
            use_ste_round_m=True,
        )
    p00_np, p11_np, p01_np = p00.numpy(), p11.numpy(), p01.numpy()
    m = tensor_error_metrics(p00_np, p11_np, p01_np, c00, c11, c01)

    # Check D4 equivariance across all 8 symmetries on 100 test shapes
    n_eq = min(100, len(sp6))
    sp_eq, th_eq = sp6[:n_eq], theta[:n_eq]
    sp_8, th_8, ref00, ref11, ref01, _ = d4_augment_square_global(
        sp_eq, th_eq, p00_np[:n_eq], p11_np[:n_eq], p01_np[:n_eq]
    )
    with torch.no_grad():
        t_sp8 = torch.tensor(sp_8, dtype=torch.float64)
        t_th8 = torch.tensor(th_8, dtype=torch.float64)
        q00, q11, q01, _, _, _ = ens(
            t_sp8[:, 0], t_sp8[:, 1], t_sp8[:, 2], t_sp8[:, 3], t_sp8[:, 4], t_sp8[:, 5], t_th8,
            use_ste_round_m=True,
        )
    eq_num = np.sqrt((q00.numpy() - ref00) ** 2 + (q11.numpy() - ref11) ** 2 + 2.0 * (q01.numpy() - ref01) ** 2)
    eq_den = np.sqrt(ref00 ** 2 + ref11 ** 2 + 2.0 * ref01 ** 2 + 1e-24)
    m["d4_equivariance_med_pct"] = float(np.median(100.0 * eq_num / eq_den))
    m["d4_equivariance_p90_pct"] = float(np.percentile(100.0 * eq_num / eq_den, 90))

    if tags is not None:
        by_tag = {}
        for tg in sorted(set(tags.tolist())):
            msk = tags == tg
            by_tag[tg] = tensor_error_metrics(
                p00_np[msk], p11_np[msk], p01_np[msk], c00[msk], c11[msk], c01[msk]
            )
        m["by_subset"] = by_tag
    return m


def eval_vae_on_manifold_rotated(bundle_path: str, is_calibrated: bool, seed: int = 88888, n_pts: int = 250) -> dict:
    """Evaluate 2D VAE (Baseline or Calibrated) on its own decoded manifold with random rotations theta in [0, 2*pi)
    against exact fixed-lattice rotated 150x150 FEA."""
    rng = np.random.default_rng(seed)
    z = torch.tensor(rng.uniform(-2.4, 2.4, size=(n_pts, 2)), dtype=torch.float64)
    th = rng.uniform(0.0, 2.0 * np.pi, size=n_pts)

    if is_calibrated:
        vae_obj, max_f, min_f = load_calibrated_vae_bundle(bundle_path)
    else:
        vae_obj, max_f, min_f = load_vae_bundle(bundle_path)
    dec = vae_obj.decoder

    with torch.no_grad():
        out_phys = renormalize_output(dec(z), max_f, min_f, DEFAULT_NORM_TYPES).numpy()

    sp6 = out_phys[:, :6]
    # Clamp decoded super-shape bounds to valid geometric ranges matching optimizer
    sp6[:, 0] = np.clip(sp6[:, 0], 0.05, 0.75)
    sp6[:, 1] = np.clip(sp6[:, 1], 0.05, 0.75)
    sp6[:, 2] = np.clip(np.round(sp6[:, 2]), 1.0, 11.0)
    sp6[:, 3:6] = np.clip(sp6[:, 3:6], 0.5, 10.0)

    c00_pred0 = np.maximum(out_phys[:, 6], 1e-12)
    c11_pred0 = np.maximum(out_phys[:, 7], 1e-12)
    p00, p11, p01 = rotate_diag_tensor(c00_pred0, c11_pred0, th)

    hom_res = homogenize_rotated_square_batch(sp6, th, res=150, num_workers=16, deduplicate=False)
    det = hom_res["c00"] * hom_res["c11"] - hom_res["c01"] ** 2
    valid = (hom_res["c00"] > 1e-9) & (hom_res["c11"] > 1e-9) & (det > 1e-18)

    m_vae = tensor_error_metrics(
        p00[valid], p11[valid], p01[valid],
        hom_res["c00"][valid], hom_res["c11"][valid], hom_res["c01"][valid],
    )
    return {
        "metrics": m_vae,
        "sp6": sp6[valid],
        "theta": th[valid],
        "true_c00": hom_res["c00"][valid],
        "true_c11": hom_res["c11"][valid],
        "true_c01": hom_res["c01"][valid],
    }


# =============================================================================
# 3. ROUND-2 ACTIVE LEARNING HARVESTING (EXPLORATORY SEED 77 != PRODUCTION 2026)
# =============================================================================

def harvest_al_round2_samples(ens_r1: SquareGlobalSPDEnsemble, n_target: int = 800) -> tuple:
    """Run exploratory optimizations (seed=77) across all 4 devices (both eps=1 and physical eps^2)
    and select `n_target` highest-uncertainty + diverse + perturbed (sp6, theta) cells."""
    print("\n=== STAGE 3: Round-2 Closed-Loop Active Learning Exploration (seed=77) ===", flush=True)
    EXPLORE_SEED = 77
    pool_sp6 = []
    pool_th = []

    def _collect(res_dict):
        for ep, snap in res_dict["snapshots"].items():
            if ep > 0:
                pool_sp6.append(snap["shape_params_6"])
                pool_th.append(snap["theta"])
        pool_sp6.append(res_dict["final"]["shape_params_6"])
        pool_th.append(res_dict["final"]["theta"])

    # 1. Diffuser (15x15, eps=2/15) — eps=1 and physical eps^2 + gate
    df_mesh = Q2Q1Mesh(15, 15, BoundingBox(0.0, 0.0, 2.0, 2.0))
    df_solver = FastFluidSolver(df_mesh, FluidProblem.DIFFUSER)
    for use_phys in [False, True]:
        eps_val = df_mesh.elem_dx if use_phys else 1.0
        for tgt in [60.0, 80.0]:
            r = run_square_global_optimization(df_solver, ens_r1, SquareGlobalOptConfig(
                mode="smooth_low_m", num_epochs=201, lr=5e-3, alpha0=1.5, del_alpha=0.50,
                constraint_type=ConstraintType.PERIMETER, desired_perimeter=tgt,
                sym_x_axis=True, sym_y_axis=False, snapshot_epochs=[100, 200],
                print_every=200, nn_seed=EXPLORE_SEED,
                cell_scale_eps=eps_val, use_open_fluid_gate=use_phys,
            ))
            _collect(r)
        r_m2 = run_square_global_optimization(df_solver, ens_r1, SquareGlobalOptConfig(
            mode="smooth_m2", num_epochs=201, lr=4e-3, alpha0=1.0, del_alpha=0.20,
            constraint_type=ConstraintType.PERIMETER, desired_perimeter=60.0,
            sym_x_axis=True, sym_y_axis=False, snapshot_epochs=[100, 200],
            print_every=200, nn_seed=EXPLORE_SEED,
            cell_scale_eps=eps_val, use_open_fluid_gate=use_phys,
        ))
        _collect(r_m2)
    df_solver.close()

    # 2. Bent Pipe (20x60, eps=1/20) — Vol=0.75 & Area=75.69
    bp_mesh = Q2Q1Mesh(20, 60, BoundingBox(0.0, 0.0, 1.0, 3.0))
    bp_solver = FastFluidSolver(bp_mesh, FluidProblem.BENT_PIPE)
    for use_phys in [False, True]:
        eps_val = bp_mesh.elem_dx if use_phys else 1.0
        r_v = run_square_global_optimization(bp_solver, ens_r1, SquareGlobalOptConfig(
            mode="smooth_low_m", num_epochs=201, lr=4e-3, alpha0=2.0, del_alpha=1.0,
            constraint_type=ConstraintType.VOLUME, desired_vol_frac=0.75,
            sym_x_axis=True, sym_y_axis=False, max_radius=960.0, min_radius=8.0,
            snapshot_epochs=[100, 200], print_every=200, nn_seed=EXPLORE_SEED,
            cell_scale_eps=eps_val, use_open_fluid_gate=use_phys,
        ))
        _collect(r_v)
        r_p = run_square_global_optimization(bp_solver, ens_r1, SquareGlobalOptConfig(
            mode="smooth_low_m", num_epochs=201, lr=4e-3, alpha0=1.0, del_alpha=0.15,
            constraint_type=ConstraintType.PERIMETER, desired_perimeter=75.69,
            sym_x_axis=True, sym_y_axis=False, max_radius=960.0, min_radius=8.0,
            snapshot_epochs=[100, 200], print_every=200, nn_seed=EXPLORE_SEED,
            cell_scale_eps=eps_val, use_open_fluid_gate=use_phys,
        ))
        _collect(r_p)
    bp_solver.close()

    # 3. Bifurcated Pipe (16x16, eps=2/16) — Gamma=70
    bf_mesh = Q2Q1Mesh(16, 16, BoundingBox(0.0, 0.0, 2.0, 2.0))
    bf_solver = FastFluidSolver(bf_mesh, FluidProblem.BIFFURCATED_PIPE)
    for use_phys in [False, True]:
        eps_val = bf_mesh.elem_dx if use_phys else 1.0
        r_bf = run_square_global_optimization(bf_solver, ens_r1, SquareGlobalOptConfig(
            mode="smooth_low_m", num_epochs=201, lr=4e-3, alpha0=1.0, del_alpha=0.35,
            constraint_type=ConstraintType.PERIMETER, desired_perimeter=70.0,
            sym_x_axis=False, sym_y_axis=False, snapshot_epochs=[100, 200],
            print_every=200, nn_seed=EXPLORE_SEED,
            cell_scale_eps=eps_val, use_open_fluid_gate=use_phys,
        ))
        _collect(r_bf)
    bf_solver.close()

    # 4. Double Pipe (27x18, eps=1/9) — Vol=0.50 & Area=80
    dp_mesh = Q2Q1Mesh(27, 18, BoundingBox(0.0, 0.0, 3.0, 2.0))
    dp_solver = FastFluidSolver(dp_mesh, FluidProblem.DOUBLE_PIPE)
    for use_phys in [False, True]:
        eps_val = dp_mesh.elem_dx if use_phys else 1.0
        r_dv = run_square_global_optimization(dp_solver, ens_r1, SquareGlobalOptConfig(
            mode="smooth_low_m", num_epochs=201, lr=4e-3, alpha0=2.0, del_alpha=0.8,
            constraint_type=ConstraintType.VOLUME, desired_vol_frac=0.50,
            sym_x_axis=True, sym_y_axis=True, snapshot_epochs=[100, 200],
            print_every=200, nn_seed=EXPLORE_SEED,
            cell_scale_eps=eps_val, use_open_fluid_gate=use_phys,
        ))
        _collect(r_dv)
        r_dp = run_square_global_optimization(dp_solver, ens_r1, SquareGlobalOptConfig(
            mode="smooth_low_m", num_epochs=201, lr=4e-3, alpha0=1.5, del_alpha=0.35,
            constraint_type=ConstraintType.PERIMETER, desired_perimeter=80.0,
            sym_x_axis=True, sym_y_axis=True, snapshot_epochs=[100, 200],
            print_every=200, nn_seed=EXPLORE_SEED,
            cell_scale_eps=eps_val, use_open_fluid_gate=use_phys,
        ))
        _collect(r_dp)
    dp_solver.close()

    all_sp6 = np.vstack(pool_sp6)
    all_th = np.mod(np.concatenate(pool_th), 2.0 * np.pi)
    # Deduplicate at 1e-3 resolution
    key = np.round(np.column_stack([all_sp6, all_th]), 3)
    _, uidx = np.unique(key, axis=0, return_index=True)
    cand_sp6 = all_sp6[uidx]
    cand_th = all_th[uidx]
    print(f"  Harvested {len(all_sp6)} visited cells -> {len(cand_sp6)} unique candidates.", flush=True)

    # Score epistemic uncertainty with R1 ensemble
    with torch.no_grad():
        t_sp = torch.tensor(cand_sp6, dtype=torch.float64)
        t_th = torch.tensor(cand_th, dtype=torch.float64)
        _, _, _, _, _, unc = ens_r1(
            t_sp[:, 0], t_sp[:, 1], t_sp[:, 2], t_sp[:, 3], t_sp[:, 4], t_sp[:, 5], t_th,
            use_ste_round_m=True,
        )
    unc_np = unc.numpy()
    order = np.argsort(-unc_np)

    rng = np.random.default_rng(202677)
    n_top = min(420, len(order))
    top_idx = order[:n_top]

    rem_idx = order[n_top:]
    n_div = min(230, len(rem_idx))
    div_idx = rng.choice(rem_idx, size=n_div, replace=False) if n_div > 0 else np.array([], dtype=np.int64)

    sel_sp6 = np.vstack([cand_sp6[top_idx], cand_sp6[div_idx]])
    sel_th = np.concatenate([cand_th[top_idx], cand_th[div_idx]])

    # Add 150 small local perturbations around top-uncertainty cells to smooth gradient landscape
    n_pert = n_target - len(sel_sp6)
    if n_pert > 0:
        base_i = top_idx[rng.integers(0, min(200, len(top_idx)), size=n_pert)]
        p_sp6 = cand_sp6[base_i].copy()
        p_sp6[:, 0] = np.clip(p_sp6[:, 0] + rng.normal(0.0, 0.035, n_pert), 0.05, 0.75)
        p_sp6[:, 1] = np.clip(p_sp6[:, 1] + rng.normal(0.0, 0.035, n_pert), 0.05, 0.75)
        p_sp6[:, 3] = np.clip(p_sp6[:, 3] + rng.normal(0.0, 0.40, n_pert), 0.5, 10.0)
        p_sp6[:, 4] = np.clip(p_sp6[:, 4] + rng.normal(0.0, 0.40, n_pert), 0.5, 10.0)
        p_sp6[:, 5] = np.clip(p_sp6[:, 5] + rng.normal(0.0, 0.40, n_pert), 0.5, 10.0)
        p_th = np.mod(cand_th[base_i] + rng.normal(0.0, 0.15, n_pert), 2.0 * np.pi)
        sel_sp6 = np.vstack([sel_sp6, p_sp6])
        sel_th = np.concatenate([sel_th, p_th])

    print(
        f"  Selected {len(sel_sp6)} AL queries (top-unc={n_top}, diverse={n_div}, pert={n_pert}); "
        f"top unc med={np.median(unc_np[top_idx]):.4f} vs pool med={np.median(unc_np):.4f}",
        flush=True,
    )
    return sel_sp6, sel_th


# =============================================================================
# 4. MAIN PIPELINE
# =============================================================================

def main():
    t_start = time.time()
    data_dir = os.path.join(REPO_ROOT, "data")
    res_dir = os.path.join(REPO_ROOT, "results")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)

    print(f"PyTorch {torch.__version__} | CUDA available: {torch.cuda.is_available()}", flush=True)

    # -------------------------------------------------------------------------
    # STEP 1: Stage-1 7D Training Dataset (4,000 exact 150x150 -> 32,000 via D4)
    # -------------------------------------------------------------------------
    ds1_path = os.path.join(data_dir, "dataset_square_global_4000.npz")
    if os.path.exists(ds1_path):
        print(f"\n=== STEP 1: Loading cached Stage-1 7D dataset from {ds1_path} ===", flush=True)
        d1 = dict(np.load(ds1_path))
    else:
        print("\n=== STEP 1: Generating 4,000 exact 150x150 rotated super-shapes (D4 domain [0, pi/4]) ===", flush=True)
        t0 = time.time()
        sp6_1, th_1 = sample_stage1_7d_shapes(seed=202604)
        hom1 = homogenize_rotated_square_batch(sp6_1, th_1, res=150, num_workers=16, deduplicate=True)
        d1 = _filter_valid(sp6_1, th_1, hom1)
        np.savez_compressed(
            ds1_path,
            shape_params=d1["shape_params"],
            theta=d1["theta"],
            c00=d1["c00"],
            c11=d1["c11"],
            c01=d1["c01"],
            norm_area=d1["norm_area"],
            norm_perim=d1["norm_perim"],
        )
        print(
            f"  Saved {len(d1['c00'])}/4000 valid Stage-1 shapes in {time.time() - t0:.1f}s "
            f"({os.path.getsize(ds1_path)/1024:.1f} KB)",
            flush=True,
        )

    # -------------------------------------------------------------------------
    # STEP 2: Independent Unseen 500-Shape Rotated 7D Test Set + Exact theta=0 Oracle
    # -------------------------------------------------------------------------
    test_path = os.path.join(data_dir, "dataset_square_global_test_500.npz")
    if os.path.exists(test_path):
        print(f"\n=== STEP 2: Loading cached Unseen 500-Shape Rotated Test Set from {test_path} ===", flush=True)
        dtst = dict(np.load(test_path, allow_pickle=True))
    else:
        print("\n=== STEP 2: Generating Unseen 500-Shape Rotated Test Set + Exact theta=0 Oracle ===", flush=True)
        t0 = time.time()
        sp6_t, th_t, tags_t = sample_unseen_rotated_test_500(seed=99999)
        hom_rot = homogenize_rotated_square_batch(sp6_t, th_t, res=150, num_workers=16, deduplicate=False)
        hom_0 = homogenize_rotated_square_batch(
            sp6_t, np.zeros_like(th_t), res=150, num_workers=16, deduplicate=False
        )
        det_r = hom_rot["c00"] * hom_rot["c11"] - hom_rot["c01"] ** 2
        valid = (
            (hom_rot["c00"] > 1e-9) & (hom_rot["c11"] > 1e-9) & (det_r > 1e-18)
            & (hom_0["c00"] > 1e-9) & (hom_0["c11"] > 1e-9)
        )
        dtst = {
            "shape_params": sp6_t[valid],
            "theta": th_t[valid],
            "tags": tags_t[valid],
            "c00": hom_rot["c00"][valid],
            "c11": hom_rot["c11"][valid],
            "c01": hom_rot["c01"][valid],
            "norm_area": hom_rot["norm_area"][valid],
            "norm_perim": hom_rot["norm_perim"][valid],
            "c00_theta0": hom_0["c00"][valid],
            "c11_theta0": hom_0["c11"][valid],
        }
        np.savez_compressed(test_path, **dtst)
        print(
            f"  Saved {len(dtst['c00'])}/500 unseen rotated test shapes in {time.time() - t0:.1f}s "
            f"({os.path.getsize(test_path)/1024:.1f} KB)",
            flush=True,
        )

    # -------------------------------------------------------------------------
    # STEP 3: Train Round-1 SquareGlobalSPDEnsemble (GPU, 8x D4 = 32,000 samples)
    # -------------------------------------------------------------------------
    r1_path = os.path.join(data_dir, "square_global_spd_r1.pt")
    if os.path.exists(r1_path):
        print(f"\n=== STEP 3: Loading cached Round-1 SquareGlobalSPDEnsemble from {r1_path} ===", flush=True)
        ens_r1 = load_square_global_spd(r1_path)
    else:
        print("\n=== STEP 3: Training Round-1 SquareGlobalSPDEnsemble (32,000 D4-augmented samples) ===", flush=True)
        ens_r1 = train_square_global_spd_ensemble(
            d1["shape_params"], d1["theta"], d1["c00"], d1["c11"], d1["c01"],
            hidden=320, num_blocks=4, num_models=5, epochs=320, lr=1.8e-3, batch_size=512,
            use_d4_aug=True,
        )
        save_square_global_spd(r1_path, ens_r1, meta={"stage": "r1", "n_base": int(len(d1["c00"]))})

    m_r1 = eval_square_global_ensemble(
        ens_r1, dtst["shape_params"], dtst["theta"], dtst["c00"], dtst["c11"], dtst["c01"], dtst["tags"]
    )
    print(
        f"  [R1 Unseen 500 Rotated] Frob Med={m_r1['frob_med_pct']:.3f}%, P90={m_r1['frob_p90_pct']:.3f}% | "
        f"C00 Med={m_r1['c00_med_pct']:.3f}%, C11 Med={m_r1['c11_med_pct']:.3f}%, rho MAE={m_r1['rho_mae']:.4f} | "
        f"SPD viol={m_r1['spd_violations']} | D4 eq={m_r1['d4_equivariance_med_pct']:.3f}%",
        flush=True,
    )

    # -------------------------------------------------------------------------
    # STEP 4: Round-2 Closed-Loop Active Learning (+800 exact -> +6,400 D4 -> 38,400 total)
    # -------------------------------------------------------------------------
    al_path = os.path.join(data_dir, "dataset_square_global_al_800.npz")
    if os.path.exists(al_path):
        print(f"\n=== STEP 4: Loading cached Round-2 AL dataset from {al_path} ===", flush=True)
        d_al = dict(np.load(al_path))
    else:
        sel_sp6, sel_th = harvest_al_round2_samples(ens_r1, n_target=800)
        t0 = time.time()
        hom_al = homogenize_rotated_square_batch(sel_sp6, sel_th, res=150, num_workers=16, deduplicate=True)
        d_al = _filter_valid(sel_sp6, sel_th, hom_al)
        np.savez_compressed(
            al_path,
            shape_params=d_al["shape_params"],
            theta=d_al["theta"],
            c00=d_al["c00"],
            c11=d_al["c11"],
            c01=d_al["c01"],
            norm_area=d_al["norm_area"],
            norm_perim=d_al["norm_perim"],
        )
        print(
            f"  Homogenized & saved {len(d_al['c00'])}/{len(sel_sp6)} AL shapes in {time.time() - t0:.1f}s "
            f"({os.path.getsize(al_path)/1024:.1f} KB)",
            flush=True,
        )

    # Evaluate R1 error on AL set BEFORE fine-tuning (proves AL targets real high-error pockets)
    m_r1_on_al = eval_square_global_ensemble(
        ens_r1, d_al["shape_params"], d_al["theta"], d_al["c00"], d_al["c11"], d_al["c01"]
    )
    print(
        f"  [R1 BEFORE AL on 800 Optimizer-Visited Cells] Frob Med={m_r1_on_al['frob_med_pct']:.3f}%, "
        f"P90={m_r1_on_al['frob_p90_pct']:.3f}%",
        flush=True,
    )

    final_path = os.path.join(data_dir, "square_global_spd_al_final.pt")
    if os.path.exists(final_path):
        print(f"\n=== STEP 5: Loading cached Final AL SquareGlobalSPDEnsemble from {final_path} ===", flush=True)
        ens_al = load_square_global_spd(final_path)
    else:
        print("\n=== STEP 5: GPU Warm-Start Fine-Tuning SquareGlobalSPDEnsemble (R2 Active Learning) ===", flush=True)
        sp6_all = np.vstack([d1["shape_params"], d_al["shape_params"]])
        th_all = np.concatenate([d1["theta"], d_al["theta"]])
        c00_all = np.concatenate([d1["c00"], d_al["c00"]])
        c11_all = np.concatenate([d1["c11"], d_al["c11"]])
        c01_all = np.concatenate([d1["c01"], d_al["c01"]])
        w_all = np.concatenate([
            np.ones(len(d1["c00"]), dtype=np.float64),
            np.full(len(d_al["c00"]), 2.5, dtype=np.float64),
        ])
        ens_al = train_square_global_spd_ensemble(
            sp6_all, th_all, c00_all, c11_all, c01_all,
            epochs=160, lr=6e-4, batch_size=512, sample_weights=w_all,
            use_d4_aug=True, warm_start=ens_r1,
        )
        save_square_global_spd(
            final_path, ens_al,
            meta={
                "stage": "r2_al_final",
                "n_base": int(len(d1["c00"])),
                "n_al": int(len(d_al["c00"])),
                "n_aug_total": int(8 * len(c00_all)),
            },
        )

    m_al = eval_square_global_ensemble(
        ens_al, dtst["shape_params"], dtst["theta"], dtst["c00"], dtst["c11"], dtst["c01"], dtst["tags"]
    )
    print(
        f"  [Final AL Unseen 500 Rotated] Frob Med={m_al['frob_med_pct']:.3f}%, P90={m_al['frob_p90_pct']:.3f}% | "
        f"C00 Med={m_al['c00_med_pct']:.3f}%, C11 Med={m_al['c11_med_pct']:.3f}%, rho MAE={m_al['rho_mae']:.4f} | "
        f"SPD viol={m_al['spd_violations']} | D4 eq={m_al['d4_equivariance_med_pct']:.3f}%",
        flush=True,
    )

    # -------------------------------------------------------------------------
    # STEP 6: Cross-Generation Rotated Unit-Cell Comparison
    # -------------------------------------------------------------------------
    print("\n=== STEP 6: Cross-Generation Rotated Unit-Cell Audit ===", flush=True)
    # 6a. Physics Ceiling: Exact 150x150 theta=0 FEA + R(theta) C(0) R(theta)^T
    orc00, orc11, orc01 = rotate_diag_tensor(dtst["c00_theta0"], dtst["c11_theta0"], dtst["theta"])
    m_oracle = tensor_error_metrics(orc00, orc11, orc01, dtst["c00"], dtst["c11"], dtst["c01"])
    m_oracle["by_subset"] = {
        tg: tensor_error_metrics(
            orc00[dtst["tags"] == tg], orc11[dtst["tags"] == tg], orc01[dtst["tags"] == tg],
            dtst["c00"][dtst["tags"] == tg], dtst["c11"][dtst["tags"] == tg], dtst["c01"][dtst["tags"] == tg],
        )
        for tg in sorted(set(dtst["tags"].tolist()))
    }
    print(
        f"  [Oracle Exact theta=0 FEA + Rot-Approx] Frob Med={m_oracle['frob_med_pct']:.3f}%, "
        f"P90={m_oracle['frob_p90_pct']:.3f}%, m2_blade Med={m_oracle['by_subset']['m2_blade']['frob_med_pct']:.3f}%, "
        f"P90={m_oracle['by_subset']['m2_blade']['frob_p90_pct']:.3f}%",
        flush=True,
    )

    # 6b. Gen 3: Geom-ResNet v2-AL [Local-Frame R(theta) C(0) R(theta)^T]
    v2al_ens = load_geom_resnet(os.path.join(data_dir, "geom_resnet_v2_al_final.pt"))
    with torch.no_grad():
        t_sp = torch.tensor(dtst["shape_params"], dtype=torch.float64)
        v00, v11, _, _, _ = v2al_ens(
            t_sp[:, 0], t_sp[:, 1], t_sp[:, 2], t_sp[:, 3], t_sp[:, 4], t_sp[:, 5], use_ste_round_m=True
        )
    vr00, vr11, vr01 = rotate_diag_tensor(v00.numpy(), v11.numpy(), dtst["theta"])
    m_v2al = tensor_error_metrics(vr00, vr11, vr01, dtst["c00"], dtst["c11"], dtst["c01"])
    m_v2al["by_subset"] = {
        tg: tensor_error_metrics(
            vr00[dtst["tags"] == tg], vr11[dtst["tags"] == tg], vr01[dtst["tags"] == tg],
            dtst["c00"][dtst["tags"] == tg], dtst["c11"][dtst["tags"] == tg], dtst["c01"][dtst["tags"] == tg],
        )
        for tg in sorted(set(dtst["tags"].tolist()))
    }
    print(
        f"  [Gen 3: Geom-ResNet v2-AL + Rot-Approx] Frob Med={m_v2al['frob_med_pct']:.3f}%, "
        f"P90={m_v2al['frob_p90_pct']:.3f}%, m2_blade Med={m_v2al['by_subset']['m2_blade']['frob_med_pct']:.3f}%, "
        f"P90={m_v2al['by_subset']['m2_blade']['frob_p90_pct']:.3f}%",
        flush=True,
    )

    # 6c. Gen 1 & Gen 2: Baseline 2D VAE & Calibrated 2D VAE (on-manifold rotated 250-cell audit)
    # Also evaluate Gen 3 (v2-AL) & Gen 4 (Square-Global SPD-AL) on those EXACT same decoded manifolds!
    vae_base_eval = eval_vae_on_manifold_rotated(os.path.join(data_dir, "vae_bundle.pt"), is_calibrated=False, seed=88881, n_pts=250)
    vae_cal_eval = eval_vae_on_manifold_rotated(os.path.join(data_dir, "vae_bundle_calibrated.pt"), is_calibrated=True, seed=88882, n_pts=250)

    # Compare Gen 4 on Calibrated VAE's decoded manifold too
    m_sq_on_cal_manifold = eval_square_global_ensemble(
        ens_al, vae_cal_eval["sp6"], vae_cal_eval["theta"],
        vae_cal_eval["true_c00"], vae_cal_eval["true_c11"], vae_cal_eval["true_c01"],
    )
    print(
        f"  [Gen 1: Baseline 2D VAE (On-Manifold Rot)]   Frob Med={vae_base_eval['metrics']['frob_med_pct']:.2f}%, "
        f"P90={vae_base_eval['metrics']['frob_p90_pct']:.2f}%",
        flush=True,
    )
    print(
        f"  [Gen 2: Calibrated 2D VAE (On-Manifold Rot)] Frob Med={vae_cal_eval['metrics']['frob_med_pct']:.2f}%, "
        f"P90={vae_cal_eval['metrics']['frob_p90_pct']:.2f}%",
        flush=True,
    )
    print(
        f"  [Gen 4: Square-Global SPD-AL (Same Cal Man)] Frob Med={m_sq_on_cal_manifold['frob_med_pct']:.2f}%, "
        f"P90={m_sq_on_cal_manifold['frob_p90_pct']:.2f}%",
        flush=True,
    )

    summary = {
        "dataset_info": {
            "stage1_base_valid": int(len(d1["c00"])),
            "stage1_d4_augmented": int(8 * len(d1["c00"])),
            "al_round2_valid": int(len(d_al["c00"])),
            "al_round2_d4_augmented": int(8 * len(d_al["c00"])),
            "total_d4_training_samples": int(8 * (len(d1["c00"]) + len(d_al["c00"]))),
            "unseen_test_500_valid": int(len(dtst["c00"])),
        },
        "unseen_500_rotated_audit": {
            "gen3_geom_resnet_v2al_rot_approx": m_v2al,
            "oracle_exact_theta0_fea_rot_approx": m_oracle,
            "gen4_square_global_spd_r1": m_r1,
            "gen4_square_global_spd_al_final": m_al,
        },
        "r1_before_al_on_800_visited": m_r1_on_al,
        "vae_on_manifold_rotated_audit": {
            "gen1_baseline_2d_vae": vae_base_eval["metrics"],
            "gen2_calibrated_2d_vae": vae_cal_eval["metrics"],
            "gen4_square_global_spd_al_on_cal_manifold": m_sq_on_cal_manifold,
        },
        "elapsed_sec": float(time.time() - t_start),
    }

    out_json = os.path.join(res_dir, "square_global_spd_training_summary.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved training & rotated audit summary to {out_json} in {summary['elapsed_sec']:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
