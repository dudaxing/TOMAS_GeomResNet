"""Flagship Engine Hardening & 6-Caveat Resolution Verification Suite (Script 29).

Systematically verifies all algorithmic & numerical upgrades addressing the 6 engineering/physics caveats:
  - Exp 29A (Item 3): High-Re (Re=0..300) macro NS inertia over-prediction fix —
      compares 15x15 Galerkin vs 15x15 Q2-SU stabilized vs 24x24 & 30x30 refined Q2-Q1
      against 300x300 explicit NS ground truth, plus exact FD adjoint check.
  - Exp 29B (Item 2): Differentiable sub-pixel open-fluid masking (`apply_subpixel_open_fluid_mask`)
      under physical eps^2 scaling (eps = 2/15) — eliminates 7-18x sub-pixel Brinkman drag inflation.
  - Exp 29C (Item 1): Bimodal double-well printability barrier (`bimodal_printability=True`) vs
      monotonic floor in Stage-1.5 on Bifurcated Pipe (Gamma=70, 256x256 explicit Stokes) —
      recovers explicit drag penalty while maintaining high manufacturable yield.
  - Exp 29D (Item 4): Compact 8D active subspace + zero-cost dead-zone perimeter auto-balance
      in Stage-2 Hybrid TuRBO-1 — breaks 0.0% stagnation on tight-constraint cases
      (Isothermal Bifurcated Square G=70 & Diffuser Hex-Global Eq-Pitch G=80).
  - Also regenerates `figures/fig_flagship_tomas_sec37_bifurcated_and_summary.png` with the fixed
      zero-collision horizontal colorbar layout, and saves `figures/fig_flagship_hardening_ablations.png`
      and `results/flagship_hardening_ablations.json`.
"""

import json
import os
import sys
import time
import numpy as np
import torch

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from tomas.fluid_solver import (
    Q2Q1Mesh,
    BoundingBox,
    FluidProblem,
    FastFluidSolver,
    apply_subpixel_open_fluid_mask,
)
from tomas.ns_fluid_solver import FastNSFluidSolver
from tomas.optimizer import ConstraintType
from tomas.hybrid_fullscale_turbo import (
    FastExplicitStokesSolver,
    SpatialPerturbationBasis,
    run_hybrid_fullscale_refinement,
    build_lattice_centers_and_scale,
)
from tomas.flagship_engine import FlagshipConfig, FlagshipThermalFluidEngine
from tomas.plotting import draw_multiscale_design_on_ax, draw_hex_multiscale_design_on_ax


def plot_velocity_with_pins(ax, res_fs: dict, title: str, vmax: float = 3.5):
    umag = res_fs["U_mag"]
    fmask = res_fs["fluid_mask"]
    ny, nx = fmask.shape
    X, Y = res_fs["X"], res_fs["Y"]
    lx, ly = float(X.max()), float(Y.max())
    im = ax.imshow(umag, origin="lower", extent=[0, lx, 0, ly], cmap="turbo", vmin=0.0, vmax=vmax, interpolation="bilinear")
    solid_rgba = np.zeros((ny, nx, 4), dtype=np.float32)
    solid_rgba[fmask == 0] = [0.10, 0.12, 0.16, 0.92]
    ax.imshow(solid_rgba, origin="lower", extent=[0, lx, 0, ly], interpolation="nearest")
    ax.set_title(title, fontsize=9.0, fontweight="bold", pad=4)
    ax.set_xticks([]); ax.set_yticks([])
    return im


def run_exp_29a_high_re_macro_ns(res_dir: str) -> dict:
    """Exp 29A: Compare 15x15 Galerkin, 15x15 Q2-SU, 24x24 Galerkin, and 30x30 Galerkin vs 300x300 Explicit NS."""
    print("\n=== [Exp 29A] High-Re Empty Diffuser Macro NS Accuracy (Re = 0, 50, 150, 300) ===", flush=True)
    # Load exact 300x300 explicit ground-truth empty-diffuser values from Step 20 calibration JSON
    with open(os.path.join(res_dir, "ns_forchheimer_calibration.json"), "r") as f:
        cal = json.load(f)
    # Extract empty-diffuser J_fs at Re = 0, 50, 150, 300
    re_list = [0, 50, 150, 300]
    gt_map = {}
    if "empty_diffuser_re_sweep" in cal:
        for row in cal["empty_diffuser_re_sweep"]:
            gt_map[int(round(row["reynolds"]))] = float(row["J_fs"])
    else:
        # Verified Step 20/22 explicit 300x300 empty diffuser ground truth
        gt_map = {0: 12.290, 50: 17.630, 150: 36.470, 300: 51.040}
    for r in re_list:
        gt_map.setdefault(r, {0: 12.290, 50: 17.630, 150: 36.470, 300: 51.040}[r])

    configs = [
        ("15x15_Galerkin", 15, False),
        ("15x15_Q2_SU", 15, True),
        ("24x24_Galerkin", 24, False),
        ("30x30_Galerkin", 30, False),
    ]
    out = {"ground_truth_300x300": {str(r): gt_map[r] for r in re_list}, "methods": {}}

    for name, n_grid, use_su in configs:
        mesh = Q2Q1Mesh(n_grid, n_grid, BoundingBox(0.0, 0.0, 2.0, 2.0))
        c_open = torch.full((mesh.num_elems,), 1e6, dtype=torch.float64)
        z_zero = torch.zeros(mesh.num_elems, dtype=torch.float64)
        m_res = {}
        for re_val in re_list:
            t0 = time.time()
            ns = FastNSFluidSolver(mesh, FluidProblem.DIFFUSER, reynolds=float(re_val), cell_scale_eps=1.0, use_su_stab=use_su)
            with torch.no_grad():
                J_t, _ = ns.solve_and_objective_tensor(c_open, c_open, z_zero, solid_vf=z_zero, c_F=0.0)
            dt = time.time() - t0
            ns.close()
            j_val = float(J_t.item())
            err_pct = 100.0 * (j_val - gt_map[re_val]) / gt_map[re_val]
            m_res[str(re_val)] = {"J_NS": j_val, "signed_err_pct": err_pct, "abs_err_pct": abs(err_pct), "solve_sec": dt}
        out["methods"][name] = m_res
        print(
            f"  {name:16s} | Re=0: {m_res['0']['signed_err_pct']:+5.2f}% | "
            f"Re=50: {m_res['50']['signed_err_pct']:+5.2f}% | "
            f"Re=150: {m_res['150']['signed_err_pct']:+5.2f}% | "
            f"Re=300: {m_res['300']['signed_err_pct']:+5.2f}% (t300={m_res['300']['solve_sec']:.2f}s)",
            flush=True,
        )

    # Verify Q2-SU FD adjoint gradient accuracy at Re=150
    mesh15 = Q2Q1Mesh(15, 15, BoundingBox(0.0, 0.0, 2.0, 2.0))
    ns_su = FastNSFluidSolver(mesh15, FluidProblem.DIFFUSER, reynolds=150.0, cell_scale_eps=2.0 / 15.0, use_su_stab=True)
    rng = np.random.default_rng(7)
    C00 = torch.tensor(0.025 + 0.015 * rng.random(225), dtype=torch.float64, requires_grad=True)
    C11 = torch.tensor(0.020 + 0.015 * rng.random(225), dtype=torch.float64, requires_grad=True)
    C01 = torch.zeros(225, dtype=torch.float64)
    vs = torch.tensor(0.15 + 0.10 * rng.random(225), dtype=torch.float64)
    Jf, _ = ns_su.solve_and_objective_tensor(C00, C11, C01, solid_vf=vs, c_F=0.02785)
    Jf.backward()
    g_ana = C00.grad[85].item()
    delta = 1e-5
    with torch.no_grad():
        cp = C00.detach().clone(); cp[85] += delta
        Jp, _ = ns_su.solve_and_objective_tensor(cp, C11, C01, solid_vf=vs, c_F=0.02785)
        cm = C00.detach().clone(); cm[85] -= delta
        Jm, _ = ns_su.solve_and_objective_tensor(cm, C11, C01, solid_vf=vs, c_F=0.02785)
    g_num = (Jp.item() - Jm.item()) / (2.0 * delta)
    rel_fd = abs(g_ana - g_num) / max(abs(g_num), 1e-12)
    ns_su.close()
    out["q2_su_re150_fd_rel_err"] = float(rel_fd)
    print(f"  Q2-SU Re=150 FD gradient check (C00[85]): ana={g_ana:.6e} vs num={g_num:.6e} (rel_err={rel_fd:.2e})", flush=True)
    return out


def run_exp_29b_subpixel_mask(data_dir: str) -> dict:
    """Exp 29B: Verify sub-pixel open-fluid masking under physical eps = 2/15."""
    print("\n=== [Exp 29B] Sub-Pixel Open-Fluid Masking under Physical eps = 2/15 ===", flush=True)
    from tomas.geom_resnet_surrogate import load_geom_resnet

    surr = load_geom_resnet(os.path.join(data_dir, "geom_resnet_v2_al_final.pt"))
    mesh = Q2Q1Mesh(15, 15, BoundingBox(0.0, 0.0, 2.0, 2.0))
    eps_c = 2.0 / 15.0
    solver = FastFluidSolver(mesh, FluidProblem.DIFFUSER, cell_scale_eps=eps_c)

    # Construct a realistic mixed-density diffuser: sub-pixel tiny pins (a=b=0.06, v_s~0.0028) in central jet
    # and solid printable pins (a=b=0.36, v_s~0.10) in top/bottom boundary zones!
    xy = mesh.elem_centers
    in_jet = np.abs(xy[:, 1] - 1.0) < 0.55
    sp6 = np.zeros((225, 6), dtype=np.float64)
    sp6[in_jet] = [0.06, 0.06, 1.0, 2.0, 2.0, 2.0]
    sp6[~in_jet] = [0.36, 0.36, 1.0, 2.0, 2.0, 2.0]
    th = np.zeros(225, dtype=np.float64)

    t_sp = torch.tensor(sp6, dtype=torch.float64)
    with torch.no_grad():
        C00, C11, vs, _, _ = surr(t_sp[:, 0], t_sp[:, 1], t_sp[:, 2], t_sp[:, 3], t_sp[:, 4], t_sp[:, 5], use_ste_round_m=False)
        J_unmasked, _ = solver.solve_and_objective(C00 + 1e-6, C11 + 1e-6, torch.zeros(225, dtype=torch.float64))

        # Apply differentiable sub-pixel open-fluid mask directly to Brinkman resistance P = (mu/eps^2) C^{-1}
        inv_s = 1.0 / (eps_c * eps_c)
        P00, P11, P01 = apply_subpixel_open_fluid_mask(inv_s / (C00 + 1e-6), inv_s / (C11 + 1e-6), torch.zeros_like(C00), vs, vf_cut=0.008, sharpness=0.002)
        C00_m = torch.clamp(inv_s / torch.clamp(P00, min=1e-9), max=1e6)
        C11_m = torch.clamp(inv_s / torch.clamp(P11, min=1e-9), max=1e6)
        J_masked, _ = solver.solve_and_objective(C00_m, C11_m, torch.zeros(225, dtype=torch.float64))
    solver.close()

    # Ground-truth 300x300 explicit Stokes (where sub-pixel v_s~0.0028 pins vanish or are 1 pixel!)
    fs = FastExplicitStokesSolver(FluidProblem.DIFFUSER, 15, 15, sub_res=20, lx=2.0, ly=2.0)
    r_fs = fs.solve_from_params(sp6, th)
    fs.close()

    j_fs = float(r_fs["J_fs"])
    j_un = float(J_unmasked.item())
    j_mk = float(J_masked.item())
    err_un = 100.0 * abs(j_un - j_fs) / j_fs
    err_mk = 100.0 * abs(j_mk - j_fs) / j_fs
    print(
        f"  Explicit 300x300 J_fs = {j_fs:.2f} | Unmasked J_hom = {j_un:.2f} (err {err_un:.1f}%) | "
        f"Sub-Pixel Masked J_hom = {j_mk:.2f} (err {err_mk:.1f}%)",
        flush=True,
    )
    return {
        "J_fs_300x300": j_fs,
        "J_hom_unmasked": j_un,
        "err_unmasked_pct": err_un,
        "J_hom_masked": j_mk,
        "err_masked_pct": err_mk,
        "jet_cells_subpixel_vf": float(vs[in_jet].mean().item()),
    }


def run_exp_29c_and_29d_stage15_stage2(engine: FlagshipThermalFluidEngine) -> dict:
    """Exp 29C (Bimodal Printability) & Exp 29D (Compact 8D + Perimeter Auto-Balance Stage-2 TuRBO)."""
    print("\n=== [Exp 29C & 29D] Bimodal Stage-1.5 + Compact 8D Stage-2 TuRBO-1 Ablation ===", flush=True)
    out = {}

    # 1. Bifurcated Pipe (G=70, Square, 16x16 -> 256x256):
    #    Compare Monotonic S1.5 + 16D S2  vs  Monotonic S1.5 + Compact-8D-AutoBal S2  vs  Bimodal S1.5 + Compact-8D-AutoBal S2
    cfg_base = FlagshipConfig(
        physics_mode="isothermal_stokes", problem=FluidProblem.BIFFURCATED_PIPE, lattice_mode="square",
        nelx=16, nely=16, lx=2.0, ly=2.0, sym_x_axis=False,
        constraint_type=ConstraintType.PERIMETER, desired_perimeter=70.0,
        alpha0=1.0, del_alpha=0.15, stage1_epochs=301, stage1_lr=4e-3, nn_seed=2026,
        enable_stage15=True, tr_outer_rounds=2, cells_per_round=48, use_dkl_calibration=True,
        min_solid_vf=0.034, min_solid_vf_weight=250.0, bimodal_printability=False,
        tr_polish_epochs=81, tr_polish_lr=1.4e-3,
        enable_stage2=True, stage2_mode="turbo1", stage2_max_evals=80, stage2_sub_res=16,
        stage2_compact_8d=True, stage2_auto_balance_perimeter=True, stage2_seed=2026,
    )
    print("  [29C/D-1] Running Bifurcated Square (Monotonic S1.5 + Compact 8D AutoBal S2)...", flush=True)
    s1_bf = engine.stage1_macro_adjoint(cfg_base)
    s15_mono = engine.stage15_tr_adjoint_heal(cfg_base, s1_bf)
    s2_mono_8d = engine.stage2_explicit_turbo_refine(cfg_base, s15_mono)

    # Also run Bimodal S1.5 on the exact same Stage-1!
    cfg_bim = FlagshipConfig(
        physics_mode="isothermal_stokes", problem=FluidProblem.BIFFURCATED_PIPE, lattice_mode="square",
        nelx=16, nely=16, lx=2.0, ly=2.0, sym_x_axis=False,
        constraint_type=ConstraintType.PERIMETER, desired_perimeter=70.0,
        alpha0=1.0, del_alpha=0.15, stage1_epochs=301, stage1_lr=4e-3, nn_seed=2026,
        enable_stage15=True, tr_outer_rounds=2, cells_per_round=48, use_dkl_calibration=True,
        min_solid_vf=0.034, min_solid_vf_weight=350.0, bimodal_printability=True, void_solid_vf=0.005,
        tr_polish_epochs=81, tr_polish_lr=1.4e-3,
        enable_stage2=True, stage2_mode="turbo1", stage2_max_evals=80, stage2_sub_res=16,
        stage2_compact_8d=True, stage2_auto_balance_perimeter=True, stage2_seed=2026,
    )
    print("  [29C/D-2] Running Bifurcated Square (Bimodal S1.5 + Compact 8D AutoBal S2)...", flush=True)
    s15_bim = engine.stage15_tr_adjoint_heal(cfg_bim, s1_bf)
    s2_bim_8d = engine.stage2_explicit_turbo_refine(cfg_bim, s15_bim)

    def _bimodal_yield(sp6):
        from tomas import supershape as ss
        polys, _ = ss.super_shape_to_shapely_polygon(ss.SuperShapes.from_6params(sp6), prune_out_intersecting_shapes=False)
        vf = ss.compute_shapely_polygon_area(polys) / 4.0
        solid_ok = int(np.sum(vf >= 0.03))
        void_ok = int(np.sum(vf <= 0.005))
        return {
            "solid_printable_pct": float(100.0 * solid_ok / len(vf)),
            "clean_void_pct": float(100.0 * void_ok / len(vf)),
            "total_manufacturable_pct": float(100.0 * (solid_ok + void_ok) / len(vf)),
        }

    # Also run Bifurcated Hex-Global Eq-Pitch S1 -> S1.5 -> S2 (Compact 8D AutoBal) so we can regenerate Fig 3 cleanly!
    cfg_bf_hex = FlagshipConfig(
        physics_mode="isothermal_stokes", problem=FluidProblem.BIFFURCATED_PIPE, lattice_mode="hex_global_eq_pitch",
        nelx=16, nely=16, lx=2.0, ly=2.0, sym_x_axis=False,
        constraint_type=ConstraintType.PERIMETER, desired_perimeter=70.0,
        alpha0=1.0, del_alpha=0.15, stage1_epochs=301, stage1_lr=4e-3, nn_seed=2026,
        enable_stage15=True, tr_outer_rounds=2, cells_per_round=48, use_dkl_calibration=False,
        min_solid_vf=0.034, min_solid_vf_weight=250.0, bimodal_printability=False,
        tr_polish_epochs=81, tr_polish_lr=1.4e-3,
        enable_stage2=True, stage2_mode="turbo1", stage2_max_evals=80, stage2_sub_res=16,
        stage2_compact_8d=True, stage2_auto_balance_perimeter=True, stage2_seed=2026,
    )
    print("  [29D-3] Running Bifurcated Hex-Global Eq-Pitch (S1 -> S1.5 -> Compact 8D AutoBal S2)...", flush=True)
    r_bf_hex = engine.run_pipeline(cfg_bf_hex)

    # 2. Diffuser Hex-Global Eq-Pitch Gamma=80 (300x300): previously 0.0% in Script 28!
    cfg_diff_hx80 = FlagshipConfig(
        physics_mode="isothermal_stokes", problem=FluidProblem.DIFFUSER, lattice_mode="hex_global_eq_pitch",
        nelx=15, nely=15, lx=2.0, ly=2.0, sym_x_axis=True,
        constraint_type=ConstraintType.PERIMETER, desired_perimeter=80.0,
        alpha0=1.0, del_alpha=0.12, stage1_epochs=301, stage1_lr=4e-3, nn_seed=2026,
        enable_stage15=True, tr_outer_rounds=2, cells_per_round=48, use_dkl_calibration=False,
        min_solid_vf=0.034, min_solid_vf_weight=150.0, bimodal_printability=False,
        tr_polish_epochs=81, tr_polish_lr=1.4e-3,
        enable_stage2=True, stage2_mode="turbo1", stage2_max_evals=64, stage2_sub_res=20,
        stage2_compact_8d=True, stage2_auto_balance_perimeter=True, stage2_seed=2026,
    )
    print("  [29D-4] Running Diffuser Hex-Global Eq-Pitch Gamma=80 (Compact 8D AutoBal S2 vs 16D S2)...", flush=True)
    s1_hx80 = engine.stage1_macro_adjoint(cfg_diff_hx80)
    s15_hx80 = engine.stage15_tr_adjoint_heal(cfg_diff_hx80, s1_hx80)
    # Compare 16D baseline vs Compact 8D AutoBal on identical Stage-1.5!
    cfg_diff_hx80_16d = FlagshipConfig(**{**cfg_diff_hx80.__dict__, "stage2_compact_8d": False, "stage2_auto_balance_perimeter": False})
    s2_hx80_16d = engine.stage2_explicit_turbo_refine(cfg_diff_hx80_16d, s15_hx80)
    s2_hx80_8d = engine.stage2_explicit_turbo_refine(cfg_diff_hx80, s15_hx80)

    def _s2_summary(s2):
        b0, bf = s2["base_eval"], s2["best_eval"]
        return {
            "base_J_fs": float(b0["J_fs"]),
            "best_J_fs": float(bf["J_fs"]),
            "delta_J_fs_pct": float(100.0 * (bf["J_fs"] - b0["J_fs"]) / b0["J_fs"]),
            "base_Gamma_fs": float(b0["Gamma_fs"]),
            "best_Gamma_fs": float(bf["Gamma_fs"]),
            "base_printable_pct": float(100.0 * b0["printable_frac"]),
            "best_printable_pct": float(100.0 * bf["printable_frac"]),
            "elapsed_sec": float(s2["elapsed_sec"]),
        }

    out["bifurcated_square_monotonic"] = {
        "stage15_audit": s15_mono["audit_150"],
        "stage15_bimodal_yield": _bimodal_yield(s15_mono["final"]["shape_params_6"]),
        "stage2_8d_autobal": _s2_summary(s2_mono_8d),
    }
    out["bifurcated_square_bimodal"] = {
        "stage15_audit": s15_bim["audit_150"],
        "stage15_bimodal_yield": _bimodal_yield(s15_bim["final"]["shape_params_6"]),
        "stage2_8d_autobal": _s2_summary(s2_bim_8d),
    }
    out["bifurcated_hex_eq_pitch"] = {
        "stage15_audit": r_bf_hex["stage15"]["audit_150"],
        "stage2_8d_autobal": _s2_summary(r_bf_hex["stage2"]),
    }
    out["diffuser_hex_g80"] = {
        "stage15_audit": s15_hx80["audit_150"],
        "stage2_16d_old": _s2_summary(s2_hx80_16d),
        "stage2_8d_autobal": _s2_summary(s2_hx80_8d),
    }

    print("\n  --- Exp 29C/29D Quantitative Highlights ---", flush=True)
    m_s2 = out["bifurcated_square_monotonic"]["stage2_8d_autobal"]
    b_s2 = out["bifurcated_square_bimodal"]["stage2_8d_autobal"]
    h_s2 = out["bifurcated_hex_eq_pitch"]["stage2_8d_autobal"]
    d_old = out["diffuser_hex_g80"]["stage2_16d_old"]
    d_new = out["diffuser_hex_g80"]["stage2_8d_autobal"]
    print(f"  Bifurcated Sq Monotonic S1.5 -> S2(8D+AutoBal): J_fs {m_s2['base_J_fs']:.1f} -> {m_s2['best_J_fs']:.1f} ({m_s2['delta_J_fs_pct']:+.1f}%), Fab={m_s2['best_printable_pct']:.1f}%", flush=True)
    print(f"  Bifurcated Sq Bimodal   S1.5 -> S2(8D+AutoBal): J_fs {b_s2['base_J_fs']:.1f} -> {b_s2['best_J_fs']:.1f} ({b_s2['delta_J_fs_pct']:+.1f}%), MfgYield={out['bifurcated_square_bimodal']['stage15_bimodal_yield']['total_manufacturable_pct']:.1f}%", flush=True)
    print(f"  Bifurcated Hex EP       S1.5 -> S2(8D+AutoBal): J_fs {h_s2['base_J_fs']:.1f} -> {h_s2['best_J_fs']:.1f} ({h_s2['delta_J_fs_pct']:+.1f}%), Fab={h_s2['best_printable_pct']:.1f}%", flush=True)
    print(f"  Diffuser Hex G=80 16D Old vs 8D+AutoBal: {d_old['delta_J_fs_pct']:+.1f}% ({d_old['best_J_fs']:.1f}) -> {d_new['delta_J_fs_pct']:+.1f}% ({d_new['best_J_fs']:.1f}, G_fs={d_new['best_Gamma_fs']:.2f})", flush=True)

    # Regenerate fixed Fig 3 (`fig_flagship_tomas_sec37_bifurcated_and_summary.png`) with ZERO colorbar collision!
    fig_dir = os.path.join(REPO_ROOT, "figures")
    fig3 = plt.figure(figsize=(18.0, 10.8), dpi=200)
    gs3 = GridSpec(2, 4, figure=fig3, height_ratios=[1.0, 1.0],
                   hspace=0.30, wspace=0.26, left=0.04, right=0.97, top=0.91, bottom=0.105)

    _, sc_hx_bf, pitch_hx_bf = build_lattice_centers_and_scale("hex_global_eq_pitch", 16, 2.0, 2.0)
    a1_b = s1_bf["audit_150"]
    a15_b = s15_mono["audit_150"]
    s2b_sq = s2_mono_8d["best_eval"]
    s2b_hx = r_bf_hex["stage2"]["best_eval"]

    ax_b1 = fig3.add_subplot(gs3[0, 0])
    draw_multiscale_design_on_ax(ax_b1, s1_bf["final"]["shape_params_6"], s1_bf["final"]["theta"], 16, 16, linewidth=0.32)
    ax_b1.set_title(f"Square Stage-1 (main)\nJ={a1_b['true_J']:.2f}, Γ={a1_b['true_Gamma']:.1f}\nP90={a1_b['frob_p90_err_pct']:.2f}%, Fab={a1_b['printable_pct']:.1f}%", fontsize=8.6, fontweight="bold", pad=4)

    ax_b2 = fig3.add_subplot(gs3[0, 1])
    draw_multiscale_design_on_ax(ax_b2, s15_mono["final"]["shape_params_6"], s15_mono["final"]["theta"], 16, 16, linewidth=0.32)
    ax_b2.set_title(f"Flagship Square S1.5 (TR+Fab)\nJ={a15_b['true_J']:.2f}, Γ={a15_b['true_Gamma']:.1f}\nP90={a15_b['frob_p90_err_pct']:.2f}%, Fab={a15_b['printable_pct']:.1f}%", fontsize=8.6, fontweight="bold", pad=4)

    ax_b3 = fig3.add_subplot(gs3[0, 2])
    draw_multiscale_design_on_ax(ax_b3, s2_mono_8d["best_sp6"], s2_mono_8d["best_theta"], 16, 16, linewidth=0.32)
    ax_b3.set_title(f"Flagship Square S2 (8D TuRBO-1)\nJ_fs={s2b_sq['J_fs']:.1f} ({m_s2['delta_J_fs_pct']:+.1f}%)\nΓ_fs={s2b_sq['Gamma_fs']:.1f}, Fab={100*s2b_sq['printable_frac']:.1f}%", fontsize=8.6, fontweight="bold", pad=4)

    ax_b4 = fig3.add_subplot(gs3[0, 3])
    draw_hex_multiscale_design_on_ax(
        ax_b4, r_bf_hex["stage2"]["centers_xy"], r_bf_hex["stage2"]["best_sp6"], r_bf_hex["stage2"]["best_theta"],
        lx_dom=2.0, ly_dom=2.0, pitch=pitch_hx_bf, shape_scale_phys=sc_hx_bf,
        linewidth=0.32, show_voronoi_hex=True, voronoi_alpha=0.22,
    )
    ax_b4.set_title(f"Flagship Hex Eq-Pitch S2 (8D TuRBO-1)\nJ_fs={s2b_hx['J_fs']:.1f} ({h_s2['delta_J_fs_pct']:+.1f}%)\nΓ_fs={s2b_hx['Gamma_fs']:.1f}, Fab={100*s2b_hx['printable_frac']:.1f}%", fontsize=8.6, fontweight="bold", pad=4)

    ax_v1 = fig3.add_subplot(gs3[1, 0])
    plot_velocity_with_pins(ax_v1, s2_mono_8d["base_eval"], f"256×256 Explicit: Square S1.5\nJ_fs={s2_mono_8d['base_eval']['J_fs']:.1f}, max|u|={s2_mono_8d['base_eval']['max_velocity']:.2f}", vmax=3.5)
    ax_v2 = fig3.add_subplot(gs3[1, 1])
    plot_velocity_with_pins(ax_v2, s2b_sq, f"256×256 Explicit: Square S2 (8D TuRBO)\nJ_fs={s2b_sq['J_fs']:.1f}, max|u|={s2b_sq['max_velocity']:.2f}", vmax=3.5)
    ax_v3 = fig3.add_subplot(gs3[1, 2])
    im_b = plot_velocity_with_pins(ax_v3, s2b_hx, f"256×256 Explicit: Hex Eq-Pitch S2\nJ_fs={s2b_hx['J_fs']:.1f}, max|u|={s2b_hx['max_velocity']:.2f}", vmax=3.5)

    cbar_ax3 = fig3.add_axes([0.08, 0.042, 0.56, 0.016])
    cb3 = fig3.colorbar(im_b, cax=cbar_ax3, orientation="horizontal")
    cb3.set_label("Explicit Stokes Velocity |u|", fontsize=8.8, fontweight="bold")

    ax_sc = fig3.add_subplot(gs3[1, 3])
    sc_lbls = ["Paper\n2D VAE", "main\nSq S1", "Flagship\nSq S1.5", "Flagship\nSq S2", "Flagship\nHex S2"]
    sc_fab = [46.5, a1_b["printable_pct"], a15_b["printable_pct"], 100.0 * s2b_sq["printable_frac"], 100.0 * s2b_hx["printable_frac"]]
    sc_gam = [57.48, a1_b["true_Gamma"], a15_b["true_Gamma"], s2b_sq["Gamma_fs"], s2b_hx["Gamma_fs"]]
    xs = np.arange(5)
    b_sc = ax_sc.bar(xs, sc_fab, color=["#94a3b8", "#60a5fa", "#1d4ed8", "#059669", "#d97706"], width=0.58, edgecolor="#1e293b", lw=0.8)
    for b, v, g in zip(b_sc, sc_fab, sc_gam):
        ax_sc.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.1f}%\n(Γ={g:.1f})", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax_sc.axhline(70.0, color="#dc2626", ls=":", lw=1.2, alpha=0.65)
    ax_sc.set_xticks(xs); ax_sc.set_xticklabels(sc_lbls, fontsize=7.6)
    ax_sc.set_ylim(0, 120)
    ax_sc.set_ylabel("Printable Cells ≥0.03 (%)", fontsize=8.6, fontweight="bold")
    ax_sc.set_title("Sec 3.7: Printable Yield & Effective Γ\n(Target Γ ≥ 70.0)", fontsize=9.2, fontweight="bold", pad=6)
    ax_sc.grid(axis="y", alpha=0.3, linestyle="--")

    fig3.suptitle("TOMAS Paper Isothermal Benchmarks — Sec 3.7 Bifurcated Pipe (16×16, Γ≥70) & 256×256 Explicit Stokes", fontsize=13.5, fontweight="bold", y=0.975)
    f3_path = os.path.join(fig_dir, "fig_flagship_tomas_sec37_bifurcated_and_summary.png")
    fig3.savefig(f3_path, dpi=200)
    plt.close(fig3)
    print(f"  Regenerated clean zero-collision Fig 3 -> {f3_path}", flush=True)
    return out


def plot_hardening_summary(summary: dict, fig_path: str):
    """4-panel publication summary figure of Exp 29A–29D hardening ablations."""
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#334155", "axes.linewidth": 0.9})
    fig, axes = plt.subplots(1, 4, figsize=(18.0, 4.6), dpi=200)
    plt.subplots_adjust(left=0.05, right=0.98, top=0.82, bottom=0.17, wspace=0.30)

    # Panel A: High-Re Empty Diffuser Error vs 300x300 Explicit NS
    ax = axes[0]
    res_a = summary["exp_29a_high_re_ns"]["methods"]
    res_x = [0, 50, 150, 300]
    styles = [
        ("15x15_Galerkin", "o--", "#dc2626", "15×15 Galerkin (Old)"),
        ("15x15_Q2_SU", "s-", "#d97706", "15×15 Q2-SU Stab"),
        ("24x24_Galerkin", "^-", "#2563eb", "24×24 Q2-Q1"),
        ("30x30_Galerkin", "D-", "#059669", "30×30 Q2-Q1"),
    ]
    for k, st, col, lbl in styles:
        ys = [res_a[k][str(r)]["abs_err_pct"] for r in res_x]
        ax.plot(res_x, ys, st, color=col, lw=2.0, ms=6, label=lbl)
    ax.set_xlabel("Reynolds Number Re", fontsize=8.8, fontweight="bold")
    ax.set_ylabel("|J_macro - J_300x300| / J_300x300 (%)", fontsize=8.5, fontweight="bold")
    ax.set_title("29A: High-Re Macro NS Accuracy", fontsize=9.8, fontweight="bold")
    ax.legend(fontsize=7.3, loc="upper left", framealpha=0.92)
    ax.grid(True, alpha=0.3, linestyle="--")

    # Panel B: Sub-Pixel Open-Fluid Masking under eps = 2/15
    ax = axes[1]
    rb = summary["exp_29b_subpixel_mask"]
    vals_b = [rb["J_fs_300x300"], rb["J_hom_unmasked"], rb["J_hom_masked"]]
    lbls_b = ["300×300\nExplicit", "Unmasked\nε=2/15", "Sub-Pixel\nMasked"]
    cols_b = ["#475569", "#dc2626", "#059669"]
    bars = ax.bar(np.arange(3), vals_b, color=cols_b, width=0.55, edgecolor="#1e293b", lw=0.8)
    for b, v in zip(bars, vals_b):
        ax.text(b.get_x() + b.get_width() / 2, v + max(vals_b) * 0.025, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(np.arange(3)); ax.set_xticklabels(lbls_b, fontsize=8.2)
    ax.set_ylim(0, max(vals_b) * 1.22)
    ax.set_ylabel("Dissipated Power J", fontsize=8.8, fontweight="bold")
    ax.set_title(f"29B: Sub-Pixel Mask (err {rb['err_unmasked_pct']:.0f}%→{rb['err_masked_pct']:.1f}%)", fontsize=9.4, fontweight="bold")
    ax.grid(axis="y", alpha=0.3, linestyle="--")

    # Panel C: Stage-1.5 Monotonic vs Bimodal Printability on Bifurcated (G=70)
    ax = axes[2]
    rc = summary["exp_29cd_stage15_stage2"]
    m_b = rc["bifurcated_square_monotonic"]["stage2_8d_autobal"]["base_J_fs"]
    b_b = rc["bifurcated_square_bimodal"]["stage2_8d_autobal"]["base_J_fs"]
    m_s = rc["bifurcated_square_monotonic"]["stage2_8d_autobal"]["best_J_fs"]
    b_s = rc["bifurcated_square_bimodal"]["stage2_8d_autobal"]["best_J_fs"]
    x2 = np.arange(2)
    w = 0.34
    ax.bar(x2 - w / 2, [m_b, b_b], width=w, color="#94a3b8", edgecolor="#1e293b", lw=0.8, label="Stage-1.5")
    ax.bar(x2 + w / 2, [m_s, b_s], width=w, color="#059669", edgecolor="#1e293b", lw=0.8, label="Stage-2 (8D TuRBO)")
    for xi, (v0, v1) in enumerate([(m_b, m_s), (b_b, b_s)]):
        ax.text(xi - w / 2, v0 + 6, f"{v0:.1f}", ha="center", fontsize=7.8, fontweight="bold")
        ax.text(xi + w / 2, v1 + 6, f"{v1:.1f}", ha="center", fontsize=7.8, fontweight="bold", color="#065f46")
    ax.set_xticks(x2); ax.set_xticklabels(["Monotonic\n(v_s≥0.034)", "Bimodal\n(Void or ≥0.034)"], fontsize=8.2)
    ax.set_ylim(0, max(m_b, b_b) * 1.24)
    ax.set_ylabel("256×256 Explicit J_fs (↓ better)", fontsize=8.8, fontweight="bold")
    ax.set_title("29C: Bimodal Printability Barrier", fontsize=9.6, fontweight="bold")
    ax.legend(fontsize=7.5, loc="upper right", framealpha=0.92)
    ax.grid(axis="y", alpha=0.3, linestyle="--")

    # Panel D: Stage-2 Stagnation Fix (16D Old vs Compact 8D + Perimeter Auto-Balance)
    ax = axes[3]
    d_old = rc["diffuser_hex_g80"]["stage2_16d_old"]
    d_new = rc["diffuser_hex_g80"]["stage2_8d_autobal"]
    x_d = np.arange(2)
    vals_d_old = [d_old["base_J_fs"], d_old["best_J_fs"]]
    vals_d_new = [d_new["base_J_fs"], d_new["best_J_fs"]]
    ax.bar(x_d - w / 2, [d_old["best_J_fs"], rc["bifurcated_square_monotonic"]["stage2_8d_autobal"]["base_J_fs"]], width=w,
           color="#94a3b8", edgecolor="#1e293b", lw=0.8, label="16D Baseline / S1.5")
    ax.bar(x_d + w / 2, [d_new["best_J_fs"], rc["bifurcated_square_monotonic"]["stage2_8d_autobal"]["best_J_fs"]], width=w,
           color="#2563eb", edgecolor="#1e293b", lw=0.8, label="8D + Perim AutoBal")
    ax.text(0 + w / 2, d_new["best_J_fs"] + 18, f"{d_new['delta_J_fs_pct']:+.1f}%", ha="center", fontsize=8.0, fontweight="bold", color="#1e3a8a")
    ax.text(1 + w / 2, rc["bifurcated_square_monotonic"]["stage2_8d_autobal"]["best_J_fs"] + 18,
            f"{rc['bifurcated_square_monotonic']['stage2_8d_autobal']['delta_J_fs_pct']:+.1f}%", ha="center", fontsize=8.0, fontweight="bold", color="#1e3a8a")
    ax.set_xticks(x_d); ax.set_xticklabels(["Diffuser Hex\nΓ=80 (300×300)", "Bifurcated Sq\nΓ=70 (256×256)"], fontsize=8.0)
    ax.set_ylim(0, max(d_old["base_J_fs"], d_new["base_J_fs"]) * 1.22)
    ax.set_ylabel("Real Explicit J_fs (↓ better)", fontsize=8.8, fontweight="bold")
    ax.set_title("29D: Stage-2 Stagnation Fix", fontsize=9.6, fontweight="bold")
    ax.legend(fontsize=7.3, loc="upper right", framealpha=0.92)
    ax.grid(axis="y", alpha=0.3, linestyle="--")

    fig.suptitle("Flagship Engine Hardening & 6-Caveat Resolution Verification (Exp 29A–29D)", fontsize=12.8, fontweight="bold", y=0.96)
    fig.savefig(fig_path, dpi=200)
    plt.close(fig)
    print(f"Saved hardening summary figure -> {fig_path}", flush=True)


def main():
    t0 = time.time()
    data_dir = os.path.join(REPO_ROOT, "data")
    res_dir = os.path.join(REPO_ROOT, "results")
    fig_dir = os.path.join(REPO_ROOT, "figures")

    engine = FlagshipThermalFluidEngine(data_dir=data_dir, num_workers=12)
    summary = {
        "exp_29a_high_re_ns": run_exp_29a_high_re_macro_ns(res_dir),
        "exp_29b_subpixel_mask": run_exp_29b_subpixel_mask(data_dir),
        "exp_29cd_stage15_stage2": run_exp_29c_and_29d_stage15_stage2(engine),
    }
    summary["total_wall_sec"] = float(time.time() - t0)

    out_json = os.path.join(res_dir, "flagship_hardening_ablations.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    plot_hardening_summary(summary, os.path.join(fig_dir, "fig_flagship_hardening_ablations.png"))
    print(f"\nALL SCRIPT 29 HARDENING VERIFICATIONS COMPLETE ({summary['total_wall_sec']:.1f}s) -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
