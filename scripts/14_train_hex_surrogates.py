"""Step 14: Build & Train Phase 1 (Hex-Local) and Phase 2 (Hex-Global Full-Tensor SPD)
Zero-Bottleneck Physics-Informed Surrogates with Closed-Loop Active Learning.

Outputs (cached on disk):
  - data/dataset_hex_local_5200.npz, dataset_hex_local_test_400.npz, dataset_hex_local_al_800.npz
  - data/dataset_hex_global_3000.npz, dataset_hex_global_test_400.npz, dataset_hex_global_al_600.npz
  - data/hex_local_al_final.pt (5-member ensemble, 6,000 exact hex shapes)
  - data/hex_global_al_final.pt (5-member SPD tensor ensemble, 3,600 unique -> 43,200 D6-augmented pairs)
  - results/hex_surrogate_audit.json & figures/fig_hex_surrogate_audit.png
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys
import time
import json
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from tomas import supershape as ss
from tomas.homogenizer import homogenize_batch_parallel, hex_lattice_dims
from tomas.fluid_solver import Q2Q1Mesh, BoundingBox, FluidProblem, FastFluidSolver
from tomas.optimizer import ConstraintType
from tomas.hex_surrogate import (
    HexLocalResNetEnsemble,
    HexGlobalTensorResNetEnsemble,
    train_hex_local_ensemble,
    train_hex_global_ensemble,
    save_hex_surrogate,
    load_hex_surrogate,
)
from tomas.geom_optimizer import DirectOptConfig, run_direct_geom_optimization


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


def homogenize_hex_batch(
    sp6: np.ndarray,
    theta_rad: np.ndarray = None,
    label: str = "",
    mode: str = "equal_area",
) -> dict:
    """Exact 150x150 hexagonal homogenization with undistorted Wigner-Seitz projection."""
    t0 = time.time()
    lx, ly, _ = hex_lattice_dims(mode)
    shape_scale = 0.5 if mode == "equal_area" else 0.5 * np.sqrt(lx * ly)

    if theta_rad is None:
        theta_rad = np.zeros(len(sp6), dtype=np.float64)

    mstr = ss.SuperShapes.from_6params(sp6)
    polys, _ = ss.super_shape_to_shapely_polygon(
        mstr, shape_rotation_rad=theta_rad, prune_out_intersecting_shapes=False
    )
    vf = ss.compute_shapely_polygon_area(polys) / 4.0
    perim = ss.compute_shapely_polygon_perimeter(polys) / 4.0
    imgs = ss.project_shapely_polygons_to_hex_density(
        polys, 150, 150, lx=lx, ly=ly, phi=60.0, shape_scale=shape_scale, flip_inside_out=True
    )
    c00, c11, c01, c10 = homogenize_batch_parallel(
        imgs, 150, 150, num_workers=16, threads_per_worker=1, mtype=-2, chunk_size=30,
        lx=lx, ly=ly, phi=60.0, exact_integral=True,
    )
    c01_sym = 0.5 * (c01 + c10)
    det = c00 * c11 - c01_sym**2
    valid = (c00 > 1e-10) & (c11 > 1e-10) & (det > 0.0) & np.isfinite(c00) & np.isfinite(c11) & np.isfinite(c01_sym)
    dt = time.time() - t0
    print(f"  [Hex Homog {label}] {valid.sum()}/{len(sp6)} valid 150x150 shapes in {dt:.1f}s ({len(sp6)/dt:.1f} shapes/s)", flush=True)
    return {
        "shape_params": sp6[valid],
        "theta_rad": theta_rad[valid],
        "c00": c00[valid],
        "c11": c11[valid],
        "c01": c01_sym[valid],
        "norm_area": vf[valid],
        "norm_perim": perim[valid],
    }


def sample_hex_global_dataset(seed: int = 202601) -> tuple:
    """Sample 3,000 diverse (sp6, theta_in in [0, pi/3)) pairs for Phase 2 (12x D6 -> 36,000)."""
    rng = np.random.default_rng(seed)
    blocks = []

    # 1,000 m_eff=2 (teardrops, thin blades, large rounded shapes)
    n = 350
    blocks.append(np.column_stack([
        _log_uniform(rng, 0.05, 0.75, n), _log_uniform(rng, 0.05, 0.75, n), np.ones(n),
        rng.uniform(0.5, 10.0, n), rng.uniform(0.5, 10.0, n), rng.uniform(0.5, 10.0, n),
    ]))
    for swap in (False, True):
        n = 175
        big = rng.uniform(0.38, 0.75, n); small = _log_uniform(rng, 0.05, 0.24, n)
        a, b = (small, big) if swap else (big, small)
        blocks.append(np.column_stack([
            a, b, np.ones(n),
            _sample_extreme_n(rng, n, 0.5, 10.0), _sample_extreme_n(rng, n, 0.5, 10.0), _sample_extreme_n(rng, n, 0.5, 10.0),
        ]))
    n = 300
    blocks.append(np.column_stack([
        rng.uniform(0.35, 0.75, n), rng.uniform(0.30, 0.75, n), np.ones(n),
        _sample_extreme_n(rng, n, 0.5, 10.0), _sample_extreme_n(rng, n, 0.5, 10.0), _sample_extreme_n(rng, n, 0.5, 10.0),
    ]))

    # 1,000 m_eff=4 smooth (ellipses, streamlined guide-vanes, rounded squares)
    n = 350
    blocks.append(np.column_stack([
        _log_uniform(rng, 0.05, 0.75, n), _log_uniform(rng, 0.05, 0.75, n), np.full(n, 2.0),
        rng.uniform(2.0, 10.0, n), rng.uniform(2.0, 8.0, n), rng.uniform(2.0, 8.0, n),
    ]))
    for swap in (False, True):
        n = 200
        big = rng.uniform(0.40, 0.75, n); small = _log_uniform(rng, 0.05, 0.22, n)
        a, b = (small, big) if swap else (big, small)
        blocks.append(np.column_stack([
            a, b, np.full(n, 2.0),
            _sample_extreme_n(rng, n, 2.0, 10.0), _sample_extreme_n(rng, n, 2.0, 8.0), _sample_extreme_n(rng, n, 2.0, 8.0),
        ]))
    n = 250
    blocks.append(np.column_stack([
        rng.uniform(0.35, 0.75, n), rng.uniform(0.35, 0.75, n), np.full(n, 2.0),
        _sample_extreme_n(rng, n, 2.0, 10.0), _sample_extreme_n(rng, n, 2.0, 8.0), _sample_extreme_n(rng, n, 2.0, 8.0),
    ]))

    # 700 m_eff=6 smooth (3-fin trefoils, 6-lobe wavy gears)
    n = 250
    blocks.append(np.column_stack([
        _log_uniform(rng, 0.05, 0.75, n), _log_uniform(rng, 0.05, 0.75, n), np.full(n, 3.0),
        rng.uniform(2.0, 10.0, n), rng.uniform(2.0, 8.0, n), rng.uniform(2.0, 8.0, n),
    ]))
    n = 250
    blocks.append(np.column_stack([
        rng.uniform(0.35, 0.75, n), rng.uniform(0.35, 0.75, n), np.full(n, 3.0),
        rng.uniform(2.0, 6.0, n), rng.uniform(3.5, 8.0, n), rng.uniform(3.5, 8.0, n),
    ]))
    for swap in (False, True):
        n = 100
        big = rng.uniform(0.38, 0.75, n); small = _log_uniform(rng, 0.05, 0.25, n)
        a, b = (small, big) if swap else (big, small)
        blocks.append(np.column_stack([
            a, b, np.full(n, 3.0),
            _sample_extreme_n(rng, n, 2.0, 10.0), _sample_extreme_n(rng, n, 2.0, 8.0), _sample_extreme_n(rng, n, 2.0, 8.0),
        ]))

    # 300 general higher-lobe shapes (m_eff in {8..22}) for full-space coverage
    n = 300
    blocks.append(np.column_stack([
        rng.uniform(0.05, 0.75, n), rng.uniform(0.05, 0.75, n), rng.integers(4, 12, size=n).astype(np.float64),
        rng.uniform(0.5, 10.0, n), rng.uniform(0.5, 10.0, n), rng.uniform(0.5, 10.0, n),
    ]))

    sp6 = np.vstack(blocks)
    N = len(sp6)
    # Sample theta_in in fundamental sector [0, pi/3): 15% exact 0 deg, 15% exact 30 deg, 70% continuous (0, 60 deg)
    n0 = int(0.15 * N)
    n30 = int(0.15 * N)
    n_cont = N - n0 - n30
    th = np.concatenate([
        np.zeros(n0),
        np.full(n30, np.pi / 6.0),
        rng.uniform(0.0, np.pi / 3.0, n_cont),
    ])
    rng.shuffle(th)
    return sp6, th


def eval_hex_local(ens: HexLocalResNetEnsemble, ds: dict) -> dict:
    with torch.no_grad():
        t = torch.tensor(ds["shape_params"], dtype=torch.float64)
        p0, p1, pvf, pper, _ = ens(t[:, 0], t[:, 1], t[:, 2], t[:, 3], t[:, 4], t[:, 5], use_ste_round_m=True)
    p0n, p1n = p0.numpy(), p1.numpy()
    c0, c1 = ds["c00"], ds["c11"]
    e0 = 100.0 * np.abs(p0n - c0) / np.maximum(c0, 1e-12)
    e1 = 100.0 * np.abs(p1n - c1) / np.maximum(c1, 1e-12)
    frob = 100.0 * np.sqrt((p0n - c0) ** 2 + (p1n - c1) ** 2) / np.sqrt(c0**2 + c1**2)
    r2_0 = 1.0 - np.sum((np.log10(p0n) - np.log10(c0)) ** 2) / np.sum((np.log10(c0) - np.mean(np.log10(c0))) ** 2)
    r2_1 = 1.0 - np.sum((np.log10(p1n) - np.log10(c1)) ** 2) / np.sum((np.log10(c1) - np.mean(np.log10(c1))) ** 2)
    return {
        "c00_med_pct": float(np.median(e0)), "c00_p90_pct": float(np.percentile(e0, 90)),
        "c11_med_pct": float(np.median(e1)), "c11_p90_pct": float(np.percentile(e1, 90)),
        "frob_med_pct": float(np.median(frob)), "frob_p90_pct": float(np.percentile(frob, 90)),
        "vf_med_pct": float(np.median(100.0 * np.abs(pvf.numpy() - ds["norm_area"]) / np.maximum(ds["norm_area"], 1e-6))),
        "perim_med_pct": float(np.median(100.0 * np.abs(pper.numpy() - ds["norm_perim"]) / np.maximum(ds["norm_perim"], 1e-6))),
        "r2_log_c00": float(r2_0), "r2_log_c11": float(r2_1),
    }


def eval_hex_global(ens: HexGlobalTensorResNetEnsemble, ds: dict) -> dict:
    with torch.no_grad():
        t = torch.tensor(ds["shape_params"], dtype=torch.float64)
        th = torch.tensor(ds["theta_rad"], dtype=torch.float64)
        p0, p1, p01, pvf, pper, _ = ens(t[:, 0], t[:, 1], t[:, 2], t[:, 3], t[:, 4], t[:, 5], th, use_ste_round_m=True)
    p0n, p1n, p01n = p0.numpy(), p1.numpy(), p01.numpy()
    c0, c1, c01 = ds["c00"], ds["c11"], ds["c01"]
    e0 = 100.0 * np.abs(p0n - c0) / np.maximum(c0, 1e-12)
    e1 = 100.0 * np.abs(p1n - c1) / np.maximum(c1, 1e-12)
    # Full 2x2 symmetric tensor Frobenius error: sqrt((dC00)^2 + (dC11)^2 + 2*(dC01)^2) / ||C||_F
    frob = 100.0 * np.sqrt((p0n - c0) ** 2 + (p1n - c1) ** 2 + 2.0 * (p01n - c01) ** 2) / np.sqrt(c0**2 + c1**2 + 2.0 * c01**2)
    # Off-diagonal normalized correlation error |rho_pred - rho_true|
    rho_p = p01n / np.sqrt(p0n * p1n)
    rho_t = c01 / np.sqrt(c0 * c1)
    rho_mae = float(np.mean(np.abs(rho_p - rho_t)))
    det_min = float(np.min(p0n * p1n - p01n**2))
    r2_0 = 1.0 - np.sum((np.log10(p0n) - np.log10(c0)) ** 2) / np.sum((np.log10(c0) - np.mean(np.log10(c0))) ** 2)
    r2_1 = 1.0 - np.sum((np.log10(p1n) - np.log10(c1)) ** 2) / np.sum((np.log10(c1) - np.mean(np.log10(c1))) ** 2)
    return {
        "c00_med_pct": float(np.median(e0)), "c00_p90_pct": float(np.percentile(e0, 90)),
        "c11_med_pct": float(np.median(e1)), "c11_p90_pct": float(np.percentile(e1, 90)),
        "frob_med_pct": float(np.median(frob)), "frob_p90_pct": float(np.percentile(frob, 90)),
        "rho_mae": rho_mae,
        "min_det_C": det_min,
        "spd_violations": int(np.sum((p0n * p1n - p01n**2) <= 0.0)),
        "r2_log_c00": float(r2_0), "r2_log_c11": float(r2_1),
    }


def verify_end_to_end_hex_gradients(ens, is_global: bool) -> dict:
    mesh = Q2Q1Mesh(3, 3, BoundingBox(0.0, 0.0, 2.0, 2.0))
    solver = FastFluidSolver(mesh, FluidProblem.DIFFUSER)
    rng = np.random.default_rng(31)
    n = mesh.num_elems
    a = torch.tensor(rng.uniform(0.15, 0.65, n), dtype=torch.float64, requires_grad=True)
    b = torch.tensor(rng.uniform(0.15, 0.65, n), dtype=torch.float64, requires_grad=True)
    m = torch.full((n,), 2.0, dtype=torch.float64)
    n1 = torch.tensor(rng.uniform(2.2, 6.0, n), dtype=torch.float64, requires_grad=True)
    n2 = torch.tensor(rng.uniform(2.2, 6.0, n), dtype=torch.float64, requires_grad=True)
    n3 = torch.tensor(rng.uniform(2.2, 6.0, n), dtype=torch.float64, requires_grad=True)
    th = torch.tensor(rng.uniform(0.15, 2.8, n), dtype=torch.float64, requires_grad=True)

    def eval_loss():
        if is_global:
            c0, c1, c01, ar, pe, _ = ens(a, b, m, n1, n2, n3, th, use_ste_round_m=False)
            J, _ = solver.solve_and_objective_tensor(c0 + 1e-6, c1 + 1e-6, c01)
        else:
            c0, c1, ar, pe, _ = ens(a, b, m, n1, n2, n3, use_ste_round_m=False)
            J, _ = solver.solve_and_objective(c0 + 1e-6, c1 + 1e-6, th)
        return J + 8.0 * torch.sum(pe) + 4.0 * torch.sum(ar)

    loss = eval_loss()
    loss.backward()

    eps = 1e-6
    errs = {}
    for name, var in [("a", a), ("b", b), ("n1", n1), ("n2", n2), ("n3", n3), ("theta", th)]:
        gad = var.grad.detach().numpy().copy()
        gfd = np.zeros_like(gad)
        for k in range(n):
            with torch.no_grad():
                o = var[k].item()
                var[k] = o + eps
                lp = eval_loss().item()
                var[k] = o - eps
                lm = eval_loss().item()
                var[k] = o
                gfd[k] = (lp - lm) / (2.0 * eps)
        errs[name] = float(np.max(np.abs(gad - gfd) / np.maximum(np.abs(gfd), 1e-8)))
    solver.close()
    tag = "HexGlobal (SPD tensor)" if is_global else "HexLocal (rot diag)"
    print(f"  [FD Gradient Check {tag}] { {k: f'{v:.2e}' for k, v in errs.items()} }", flush=True)
    return errs


def select_al_pool(ens, sp6_pool: np.ndarray, th_pool: np.ndarray, is_global: bool, n_total: int, seed: int):
    """Select n_total optimizer-visited cells: 50% top uncertainty, 33% farthest-point diverse, 17% local jitter."""
    rng = np.random.default_rng(seed)
    cand = sp6_pool.copy()
    cand[:, 2] = np.round(cand[:, 2])
    th_c = np.mod(th_pool.copy(), np.pi) if is_global else np.zeros(len(cand))

    scale = np.array([0.70, 0.70, 2.0, 9.5, 9.5, 9.5])
    if is_global:
        # Fold angle into [0, pi/3) for deduplication (D6 augmentation expands it back to [0, 2pi)!)
        th_fold = np.mod(th_c, np.pi / 3.0)
        q = np.round(np.column_stack([cand / (0.012 * scale), th_fold / 0.04]), 0)
    else:
        th_fold = th_c
        q = np.round(cand / (0.010 * scale), 0)
    _, uidx = np.unique(q, axis=0, return_index=True)
    uidx = np.sort(uidx)
    cand = cand[uidx]
    th_fold = th_fold[uidx]

    with torch.no_grad():
        t = torch.tensor(cand, dtype=torch.float64)
        if is_global:
            _, _, _, _, _, std = ens(t[:, 0], t[:, 1], t[:, 2], t[:, 3], t[:, 4], t[:, 5], torch.tensor(th_fold, dtype=torch.float64), use_ste_round_m=True)
        else:
            _, _, _, _, std = ens(t[:, 0], t[:, 1], t[:, 2], t[:, 3], t[:, 4], t[:, 5], use_ste_round_m=True)
        unc = std.mean(dim=1).numpy()

    X = np.column_stack([cand / scale, th_fold / (np.pi / 3.0)]) if is_global else (cand / scale)
    n_unc = int(0.50 * n_total)
    n_div = int(0.33 * n_total)
    n_jit = n_total - n_unc - n_div

    order = np.argsort(unc)[::-1]
    picked = []
    picked_X = []
    for idx in order:
        if len(picked) >= n_unc:
            break
        if not picked_X or np.min(np.sum((np.array(picked_X) - X[idx]) ** 2, axis=1)) >= 0.018**2:
            picked.append(int(idx))
            picked_X.append(X[idx])
    if len(picked) < n_unc:
        pset = set(picked)
        for idx in order:
            if int(idx) not in pset:
                picked.append(int(idx)); pset.add(int(idx))
            if len(picked) >= n_unc:
                break

    pset = set(picked)
    rem = np.array([i for i in range(len(cand)) if i not in pset], dtype=int)
    if len(rem) > 0:
        d2m = np.full(len(rem), np.inf)
        for p in X[picked]:
            d2m = np.minimum(d2m, np.sum((X[rem] - p) ** 2, axis=1))
        for _ in range(min(n_div, len(rem))):
            bj = int(np.argmax(d2m))
            picked.append(int(rem[bj]))
            d2m = np.minimum(d2m, np.sum((X[rem] - X[rem[bj]]) ** 2, axis=1))
            d2m[bj] = -1.0

    sel_sp = cand[picked]
    sel_th = th_fold[picked]

    top_k = min(n_jit, len(sel_sp))
    jit_idx = np.arange(top_k) if top_k == n_jit else rng.choice(len(sel_sp), size=n_jit, replace=True)
    jit_sp = sel_sp[jit_idx].copy()
    jit_th = sel_th[jit_idx].copy()
    jit_sp[:, 0] = np.clip(jit_sp[:, 0] + rng.normal(0.0, 0.025, len(jit_sp)), 0.05, 0.75)
    jit_sp[:, 1] = np.clip(jit_sp[:, 1] + rng.normal(0.0, 0.025, len(jit_sp)), 0.05, 0.75)
    jit_sp[:, 3] = np.clip(jit_sp[:, 3] + rng.normal(0.0, 0.35, len(jit_sp)), 0.5, 10.0)
    jit_sp[:, 4] = np.clip(jit_sp[:, 4] + rng.normal(0.0, 0.35, len(jit_sp)), 0.5, 10.0)
    jit_sp[:, 5] = np.clip(jit_sp[:, 5] + rng.normal(0.0, 0.35, len(jit_sp)), 0.5, 10.0)
    lm = jit_sp[:, 2] >= 2.0
    jit_sp[lm, 3] = np.clip(jit_sp[lm, 3], 2.0, 10.0)
    jit_sp[lm, 4] = np.clip(jit_sp[lm, 4], 2.0, 8.0)
    jit_sp[lm, 5] = np.clip(jit_sp[lm, 5], 2.0, 8.0)
    if is_global:
        jit_th = np.mod(jit_th + rng.normal(0.0, 0.08, len(jit_th)), np.pi / 3.0)

    return np.vstack([sel_sp, jit_sp]), np.concatenate([sel_th, jit_th])


def collect_exploratory_al_cells(ens, lattice_mode: str, seed: int = 77):
    """Run fast exploratory rollouts (seed=77, completely separate from production seed=2026)."""
    sp_pool, th_pool = [], []
    bp_s = FastFluidSolver(Q2Q1Mesh(20, 60, BoundingBox(0.0, 0.0, 1.0, 3.0)), FluidProblem.BENT_PIPE)
    df_s = FastFluidSolver(Q2Q1Mesh(15, 15, BoundingBox(0.0, 0.0, 2.0, 2.0)), FluidProblem.DIFFUSER)
    bf_s = FastFluidSolver(Q2Q1Mesh(16, 16, BoundingBox(0.0, 0.0, 2.0, 2.0)), FluidProblem.BIFFURCATED_PIPE)

    for mode in ["smooth_m2", "smooth_low_m"]:
        # Bent Pipe Vol & Perim
        for ctype, dval, a0, da in [(ConstraintType.VOLUME, 0.75, 2.0, 1.0), (ConstraintType.PERIMETER, 75.69, 1.0, 0.12)]:
            r = run_direct_geom_optimization(bp_s, ens, DirectOptConfig(
                mode=mode, lattice_mode=lattice_mode, num_epochs=201, lr=4e-3, alpha0=a0, del_alpha=da,
                constraint_type=ctype, desired_vol_frac=dval, desired_perimeter=dval,
                sym_x_axis=True, sym_y_axis=False, max_radius=960.0, min_radius=8.0,
                snapshot_epochs=[200], re_init_j0_epoch=20, print_every=200, nn_seed=seed,
            ))
            sp_pool.append(r["final"]["shape_params_6"]); th_pool.append(r["final"]["theta"])

        # Diffuser Gamma = 80 -> 60 -> 50
        prev_sd = None
        tgts = [80.0, 60.0, 50.0] if mode == "smooth_low_m" else [50.0, 65.0, 80.0]
        for idx_t, tgt in enumerate(tgts):
            r = run_direct_geom_optimization(df_s, ens, DirectOptConfig(
                mode=mode, lattice_mode=lattice_mode, num_epochs=201,
                lr=5e-3 if idx_t == 0 else 2.5e-3,
                alpha0=2.0 if (mode == "smooth_low_m" and idx_t == 0) else 1.5,
                del_alpha=0.80 if (mode == "smooth_low_m" and idx_t == 0) else (0.40 if mode == "smooth_low_m" else 0.12),
                constraint_type=ConstraintType.PERIMETER, desired_perimeter=tgt,
                sym_x_axis=True, sym_y_axis=False, max_radius=750.0, min_radius=15.0,
                snapshot_epochs=[200], re_init_j0_epoch=20 if idx_t == 0 else None,
                print_every=200, nn_seed=seed, init_state_dict=prev_sd,
            ))
            prev_sd = r["state_dict"]
            sp_pool.append(r["final"]["shape_params_6"]); th_pool.append(r["final"]["theta"])

        # Bifurcated Pipe
        r_bf = run_direct_geom_optimization(bf_s, ens, DirectOptConfig(
            mode=mode, lattice_mode=lattice_mode, num_epochs=201, lr=4e-3, alpha0=1.0,
            del_alpha=0.35 if mode == "smooth_low_m" else 0.15,
            constraint_type=ConstraintType.PERIMETER, desired_perimeter=70.0,
            sym_x_axis=False, sym_y_axis=False, max_radius=750.0, min_radius=15.0,
            snapshot_epochs=[200], re_init_j0_epoch=20, print_every=200, nn_seed=seed,
        ))
        sp_pool.append(r_bf["final"]["shape_params_6"]); th_pool.append(r_bf["final"]["theta"])

    bp_s.close(); df_s.close(); bf_s.close()
    return np.vstack(sp_pool), np.concatenate(th_pool)


def main():
    t_all = time.time()
    data_dir = os.path.join(REPO_ROOT, "data")
    res_dir = os.path.join(REPO_ROOT, "results")
    fig_dir = os.path.join(REPO_ROOT, "figures")
    os.makedirs(res_dir, exist_ok=True); os.makedirs(fig_dir, exist_ok=True)

    summary = {}

    # =========================================================================
    # PART 1: PHASE 1 — HexLocalResNetEnsemble (6D -> C00, C11)
    # =========================================================================
    print("=== PART 1: Phase 1 Hex-Local Dataset & Surrogate (5-Ensemble + AL) ===", flush=True)
    p1_data_path = os.path.join(data_dir, "dataset_hex_local_5200.npz")
    p1_test_path = os.path.join(data_dir, "dataset_hex_local_test_400.npz")
    p1_al_path = os.path.join(data_dir, "dataset_hex_local_al_800.npz")
    p1_r1_ckpt = os.path.join(data_dir, "hex_local_r1.pt")
    p1_fin_ckpt = os.path.join(data_dir, "hex_local_al_final.pt")

    if os.path.exists(p1_data_path):
        ds_p1 = dict(np.load(p1_data_path))
        print(f"  Loaded cached Phase 1 dataset: {len(ds_p1['c00'])} shapes", flush=True)
    else:
        ds7 = np.load(os.path.join(data_dir, "dataset_7000.npz"))
        ds_enr = np.load(os.path.join(data_dir, "dataset_enriched_low_m.npz"))
        rng = np.random.default_rng(2026)
        pick_base = rng.choice(len(ds7["c00"]), size=2800, replace=False)
        sp6_p1 = np.vstack([ds7["shape_params"][pick_base], ds_enr["shape_params"]])
        ds_p1 = homogenize_hex_batch(sp6_p1, label="Phase-1 Hex-Local (5200)")
        np.savez_compressed(p1_data_path, **ds_p1)

    if os.path.exists(p1_test_path):
        ds_p1_test = dict(np.load(p1_test_path))
        print(f"  Loaded cached Phase 1 test set: {len(ds_p1_test['c00'])} shapes", flush=True)
    else:
        ds_tsm = np.load(os.path.join(data_dir, "dataset_test_smooth_400.npz"))
        ds_p1_test = homogenize_hex_batch(ds_tsm["shape_params"], label="Phase-1 Unseen Smooth Test (400)")
        np.savez_compressed(p1_test_path, **ds_p1_test)

    if os.path.exists(p1_r1_ckpt):
        p1_r1 = load_hex_surrogate(p1_r1_ckpt)
        print(f"  Loaded cached Phase 1 Round-1 model", flush=True)
    else:
        w_p1 = np.concatenate([np.ones(len(ds_p1["c00"]) - 2400), np.full(2400, 1.6)])
        p1_r1 = train_hex_local_ensemble(
            ds_p1["shape_params"], ds_p1["c00"], ds_p1["c11"],
            num_models=5, epochs=400, lr=2.5e-3, batch_size=512, sample_weights=w_p1,
        )
        save_hex_surrogate(p1_r1_ckpt, p1_r1, kind="hex_local", meta={"n_train": int(len(ds_p1["c00"]))})

    m_p1_r1 = eval_hex_local(p1_r1, ds_p1_test)
    print(f"  [Phase 1 R1 on 400 Unseen Smooth Hex] C00 Med={m_p1_r1['c00_med_pct']:.3f}%, C11 Med={m_p1_r1['c11_med_pct']:.3f}%, Frob Med={m_p1_r1['frob_med_pct']:.3f}% (P90={m_p1_r1['frob_p90_pct']:.2f}%)", flush=True)

    # Round-2 Closed-Loop Active Learning for Phase 1
    if os.path.exists(p1_al_path):
        ds_p1_al = dict(np.load(p1_al_path))
        print(f"  Loaded cached Phase 1 AL dataset: {len(ds_p1_al['c00'])} shapes", flush=True)
    else:
        sp_pool, th_pool = collect_exploratory_al_cells(p1_r1, lattice_mode="hex_local_eq_area", seed=77)
        al_sp, _ = select_al_pool(p1_r1, sp_pool, th_pool, is_global=False, n_total=800, seed=202611)
        ds_p1_al = homogenize_hex_batch(al_sp, label="Phase-1 AL (800)")
        np.savez_compressed(p1_al_path, **ds_p1_al)

    if os.path.exists(p1_fin_ckpt):
        p1_fin = load_hex_surrogate(p1_fin_ckpt)
        print(f"  Loaded cached Phase 1 Final AL model", flush=True)
    else:
        sp_all = np.vstack([ds_p1["shape_params"], ds_p1_al["shape_params"]])
        c0_all = np.concatenate([ds_p1["c00"], ds_p1_al["c00"]])
        c1_all = np.concatenate([ds_p1["c11"], ds_p1_al["c11"]])
        w_all = np.concatenate([np.ones(len(ds_p1["c00"]) - 2400), np.full(2400, 1.5), np.full(len(ds_p1_al["c00"]), 3.0)])
        p1_fin = train_hex_local_ensemble(
            sp_all, c0_all, c1_all,
            epochs=220, lr=7e-4, batch_size=512, sample_weights=w_all,
            huber_beta=0.0025, mse_weight=0.12, warm_start=load_hex_surrogate(p1_r1_ckpt),
        )
        save_hex_surrogate(p1_fin_ckpt, p1_fin, kind="hex_local", meta={"n_train": int(len(c0_all))})

    m_p1_fin = eval_hex_local(p1_fin, ds_p1_test)
    fd_p1 = verify_end_to_end_hex_gradients(p1_fin, is_global=False)
    print(f"  [Phase 1 Final AL on 400 Unseen Smooth Hex] C00 Med={m_p1_fin['c00_med_pct']:.3f}%, C11 Med={m_p1_fin['c11_med_pct']:.3f}%, Frob Med={m_p1_fin['frob_med_pct']:.3f}% (P90={m_p1_fin['frob_p90_pct']:.2f}%)", flush=True)
    summary["phase1_hex_local"] = {"r1_test_400": m_p1_r1, "final_al_test_400": m_p1_fin, "fd_grad_check": fd_p1}

    # =========================================================================
    # PART 2: PHASE 2 — HexGlobalTensorResNetEnsemble (7D + 12x D6 -> SPD C00, C11, C01)
    # =========================================================================
    print("\n=== PART 2: Phase 2 Hex-Global Full-Tensor Dataset & Surrogate (12x D6 + AL) ===", flush=True)
    p2_data_path = os.path.join(data_dir, "dataset_hex_global_3000.npz")
    p2_test_path = os.path.join(data_dir, "dataset_hex_global_test_400.npz")
    p2_al_path = os.path.join(data_dir, "dataset_hex_global_al_600.npz")
    p2_r1_ckpt = os.path.join(data_dir, "hex_global_r1.pt")
    p2_fin_ckpt = os.path.join(data_dir, "hex_global_al_final.pt")

    if os.path.exists(p2_data_path):
        ds_p2 = dict(np.load(p2_data_path))
        print(f"  Loaded cached Phase 2 dataset: {len(ds_p2['c00'])} base shapes", flush=True)
    else:
        sp6_p2, th_p2 = sample_hex_global_dataset(seed=202601)
        ds_p2 = homogenize_hex_batch(sp6_p2, theta_rad=th_p2, label="Phase-2 Hex-Global (3000)")
        np.savez_compressed(p2_data_path, **ds_p2)

    if os.path.exists(p2_test_path):
        ds_p2_test = dict(np.load(p2_test_path))
        print(f"  Loaded cached Phase 2 full-angle test set: {len(ds_p2_test['c00'])} shapes", flush=True)
    else:
        ds_tsm = np.load(os.path.join(data_dir, "dataset_test_smooth_400.npz"))
        rng_t = np.random.default_rng(888888)
        th_test = rng_t.uniform(0.0, 2.0 * np.pi, size=len(ds_tsm["c00"]))
        ds_p2_test = homogenize_hex_batch(ds_tsm["shape_params"], theta_rad=th_test, label="Phase-2 Unseen Full-Angle Test (400)")
        np.savez_compressed(p2_test_path, **ds_p2_test)

    if os.path.exists(p2_r1_ckpt):
        p2_r1 = load_hex_surrogate(p2_r1_ckpt)
        print(f"  Loaded cached Phase 2 Round-1 model", flush=True)
    else:
        p2_r1 = train_hex_global_ensemble(
            ds_p2["shape_params"], ds_p2["theta_rad"], ds_p2["c00"], ds_p2["c11"], ds_p2["c01"],
            use_d6_augment=True, num_models=5, epochs=240, lr=2.5e-3, batch_size=1024,
        )
        save_hex_surrogate(p2_r1_ckpt, p2_r1, kind="hex_global", meta={"n_base": int(len(ds_p2["c00"])), "n_aug": int(12 * len(ds_p2["c00"]))})

    m_p2_r1 = eval_hex_global(p2_r1, ds_p2_test)
    print(f"  [Phase 2 R1 on 400 Unseen Full-Angle Test] C00 Med={m_p2_r1['c00_med_pct']:.3f}%, C11 Med={m_p2_r1['c11_med_pct']:.3f}%, "
          f"Tensor Frob Med={m_p2_r1['frob_med_pct']:.3f}% (P90={m_p2_r1['frob_p90_pct']:.2f}%), rho MAE={m_p2_r1['rho_mae']:.4f}, SPD viol={m_p2_r1['spd_violations']}", flush=True)

    # Round-2 Closed-Loop Active Learning for Phase 2
    if os.path.exists(p2_al_path):
        ds_p2_al = dict(np.load(p2_al_path))
        print(f"  Loaded cached Phase 2 AL dataset: {len(ds_p2_al['c00'])} base shapes", flush=True)
    else:
        sp_pool2, th_pool2 = collect_exploratory_al_cells(p2_r1, lattice_mode="hex_global_eq_area", seed=77)
        al_sp2, al_th2 = select_al_pool(p2_r1, sp_pool2, th_pool2, is_global=True, n_total=600, seed=202622)
        ds_p2_al = homogenize_hex_batch(al_sp2, theta_rad=al_th2, label="Phase-2 AL (600)")
        np.savez_compressed(p2_al_path, **ds_p2_al)

    if os.path.exists(p2_fin_ckpt):
        p2_fin = load_hex_surrogate(p2_fin_ckpt)
        print(f"  Loaded cached Phase 2 Final AL model", flush=True)
    else:
        sp2_all = np.vstack([ds_p2["shape_params"], ds_p2_al["shape_params"]])
        th2_all = np.concatenate([ds_p2["theta_rad"], ds_p2_al["theta_rad"]])
        c0_2 = np.concatenate([ds_p2["c00"], ds_p2_al["c00"]])
        c1_2 = np.concatenate([ds_p2["c11"], ds_p2_al["c11"]])
        c01_2 = np.concatenate([ds_p2["c01"], ds_p2_al["c01"]])
        w2 = np.concatenate([np.ones(len(ds_p2["c00"])), np.full(len(ds_p2_al["c00"]), 3.0)])
        p2_fin = train_hex_global_ensemble(
            sp2_all, th2_all, c0_2, c1_2, c01_2,
            use_d6_augment=True, epochs=140, lr=6e-4, batch_size=1024, sample_weights=w2,
            huber_beta=0.0025, mse_weight=0.12, warm_start=load_hex_surrogate(p2_r1_ckpt),
        )
        save_hex_surrogate(p2_fin_ckpt, p2_fin, kind="hex_global", meta={"n_base": int(len(c0_2)), "n_aug": int(12 * len(c0_2))})

    m_p2_fin = eval_hex_global(p2_fin, ds_p2_test)
    fd_p2 = verify_end_to_end_hex_gradients(p2_fin, is_global=True)
    print(f"  [Phase 2 Final AL on 400 Unseen Full-Angle Test] C00 Med={m_p2_fin['c00_med_pct']:.3f}%, C11 Med={m_p2_fin['c11_med_pct']:.3f}%, "
          f"Tensor Frob Med={m_p2_fin['frob_med_pct']:.3f}% (P90={m_p2_fin['frob_p90_pct']:.2f}%), rho MAE={m_p2_fin['rho_mae']:.4f}, SPD viol={m_p2_fin['spd_violations']}", flush=True)
    summary["phase2_hex_global"] = {"r1_test_400": m_p2_r1, "final_al_test_400": m_p2_fin, "fd_grad_check": fd_p2}
    summary["total_sec"] = float(time.time() - t_all)

    with open(os.path.join(res_dir, "hex_surrogate_audit.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # =========================================================================
    # FIGURE: Phase 1 vs Phase 2 Hexagonal Surrogate Audit
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=200)

    # (a) Phase 1 Hex-Local Parity Plot
    with torch.no_grad():
        t1 = torch.tensor(ds_p1_test["shape_params"], dtype=torch.float64)
        p1_c0, p1_c1, _, _, _ = p1_fin(t1[:, 0], t1[:, 1], t1[:, 2], t1[:, 3], t1[:, 4], t1[:, 5], use_ste_round_m=True)
    axes[0].loglog(ds_p1_test["c00"], p1_c0.numpy(), "o", ms=3.2, alpha=0.65, color="#2563eb", label=f"$C_{{00}}$ (Med {m_p1_fin['c00_med_pct']:.2f}%)")
    axes[0].loglog(ds_p1_test["c11"], p1_c1.numpy(), "^", ms=3.2, alpha=0.65, color="#059669", label=f"$C_{{11}}$ (Med {m_p1_fin['c11_med_pct']:.2f}%)")
    lims = [1e-4, 0.5]
    axes[0].plot(lims, lims, "k--", lw=1.2)
    axes[0].set_xlim(lims); axes[0].set_ylim(lims)
    axes[0].set_xlabel("True $150\\times 150$ Hex Permeability")
    axes[0].set_ylabel("Predicted Permeability")
    axes[0].set_title(f"(a) Phase 1 Hex-Local (400 Unseen)\nFrob Med={m_p1_fin['frob_med_pct']:.2f}%, $R^2$={m_p1_fin['r2_log_c00']:.5f}", fontsize=9.8, fontweight="bold")
    axes[0].grid(True, which="both", alpha=0.25); axes[0].legend(fontsize=8.2)

    # (b) Phase 2 Hex-Global Diagonal Parity Plot
    with torch.no_grad():
        t2 = torch.tensor(ds_p2_test["shape_params"], dtype=torch.float64)
        th2 = torch.tensor(ds_p2_test["theta_rad"], dtype=torch.float64)
        p2_c0, p2_c1, p2_c01, _, _, _ = p2_fin(t2[:, 0], t2[:, 1], t2[:, 2], t2[:, 3], t2[:, 4], t2[:, 5], th2, use_ste_round_m=True)
    axes[1].loglog(ds_p2_test["c00"], p2_c0.numpy(), "o", ms=3.2, alpha=0.65, color="#2563eb", label=f"$C_{{00}}$ (Med {m_p2_fin['c00_med_pct']:.2f}%)")
    axes[1].loglog(ds_p2_test["c11"], p2_c1.numpy(), "^", ms=3.2, alpha=0.65, color="#059669", label=f"$C_{{11}}$ (Med {m_p2_fin['c11_med_pct']:.2f}%)")
    axes[1].plot(lims, lims, "k--", lw=1.2)
    axes[1].set_xlim(lims); axes[1].set_ylim(lims)
    axes[1].set_xlabel("True $150\\times 150$ Fixed-Hex Diagonal")
    axes[1].set_ylabel("Predicted Diagonal")
    axes[1].set_title(f"(b) Phase 2 Hex-Global Full-Angle (400 Unseen)\nTensor Frob Med={m_p2_fin['frob_med_pct']:.2f}% (P90={m_p2_fin['frob_p90_pct']:.2f}%)", fontsize=9.8, fontweight="bold")
    axes[1].grid(True, which="both", alpha=0.25); axes[1].legend(fontsize=8.2)

    # (c) Phase 2 Off-Diagonal Shear Coupling rho = C01 / sqrt(C00*C11) Parity Plot
    rho_true = ds_p2_test["c01"] / np.sqrt(ds_p2_test["c00"] * ds_p2_test["c11"])
    rho_pred = p2_c01.numpy() / np.sqrt(p2_c0.numpy() * p2_c1.numpy())
    axes[2].scatter(rho_true, rho_pred, s=14, alpha=0.65, color="#9333ea", edgecolors="none")
    axes[2].plot([-1, 1], [-1, 1], "k--", lw=1.2)
    axes[2].set_xlim(-0.95, 0.95); axes[2].set_ylim(-0.95, 0.95)
    axes[2].set_xlabel(r"True Off-Diagonal $\rho = C_{01}/\sqrt{C_{00}C_{11}}$")
    axes[2].set_ylabel(r"Predicted $\rho$ (Guaranteed $|\rho|<0.995$)")
    axes[2].set_title(f"(c) Phase 2 Off-Diagonal Coupling $C_{{01}}$\nMAE($\\rho$)={m_p2_fin['rho_mae']:.4f}, SPD Violations={m_p2_fin['spd_violations']}", fontsize=9.8, fontweight="bold")
    axes[2].grid(True, alpha=0.3)

    fig.suptitle("Hexagonal Lattice Surrogates (Geom-ResNet Hex v2-AL): Held-Out Accuracy & Guaranteed-SPD Audit", fontsize=12, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(os.path.join(fig_dir, "fig_hex_surrogate_audit.png"), dpi=200)
    plt.close(fig)
    print(f"\n=== Step 14 Complete in {time.time() - t_all:.1f}s! ===", flush=True)


if __name__ == "__main__":
    main()
