"""Complete TOMAS Paper (Padhy et al., 2024, SMO) Isothermal Fluid Benchmark Suite
on the Unified Flagship Multiscale Engine (`feat/flagship-thermal-fluid-engine`).

Runs and audits EVERY classic isothermal fluid benchmark from Padhy et al. (2024):
  1. Sec 3.1: Ideal Microstructure Unit Cell (v_s = 0.25) + High-Perimeter Extension (Gamma >= 1.35, v_s <= 0.30)
              via Flagship Stage-0 (MI-SDF-VAE + TuRBO-1 ARD-RBF + exact 150x150 FEA).
  2. Sec 3.2: Bent Pipe Orientation-Only (20x60 = 1,200 cells, 1x3) using Flagship Stage-0 v_s=0.25 cell.
  3. Sec 3.3a & 3.3b: Bent Pipe Full Multiscale Optimization (20x60 = 1,200 cells):
              - Sec 3.3a Volume Constraint (v_f <= 0.75): Square S1 -> S1.5 (DKL + TR-Adjoint + Fab) & Hex Eq-Area S1
              - Sec 3.3b Contact Area Constraint (Gamma >= 75.69): Square S1 -> S1.5 & Hex Eq-Area S1 -> S1.5
  4. Sec 3.4 & 3.5: Diffuser Pareto Front (Gamma in {50, 60, 70, 80}, 15x15 = 225 cells) + 300x300 Explicit Stokes:
              - Full Pareto sweep for Flagship Square (S1 -> S1.5) & Flagship Hex-Global Eq-Pitch (S1 -> S1.5)
              - Stage-2 Hybrid TuRBO-1 real 300x300 explicit Stokes refinement at Gamma=60 & Gamma=80 (Square & Hex!)
  5. Sec 3.7: Bifurcated Pipe (Gamma >= 70, 16x16 = 256 cells) + 256x256 Explicit Stokes:
              - Complete Stage-1 -> Stage-1.5 -> Stage-2 Hybrid TuRBO-1 for BOTH Square & Hex-Global Eq-Pitch!

Outputs:
  - results/flagship_isothermal_tomas_suite.json
  - figures/fig_flagship_tomas_sec31_33_bent_pipe.png
  - figures/fig_flagship_tomas_sec34_35_diffuser.png
  - figures/fig_flagship_tomas_sec37_bifurcated_and_summary.png
"""

import json
import os
import sys
import time
import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tomas import supershape as ss
from tomas.fluid_solver import Q2Q1Mesh, BoundingBox, FluidProblem, FastFluidSolver
from tomas.optimizer import ConstraintType, FourierProjection, apply_reflection, TopOptNet
from tomas.geom_optimizer import DirectOptConfig, evaluate_direct_shape_net_at_points
from tomas.homogenizer import FastFluidHomogenizer
from tomas.mi_vae import MISDFVAE
from tomas.multi_topology import sdf_to_geometry_metrics_np, sdf_to_homog_binary
from tomas.turbo_bo import TuRBOOptimizer
from tomas.hybrid_fullscale_turbo import (
    FastExplicitStokesSolver,
    build_lattice_centers_and_scale,
)
from tomas.flagship_engine import FlagshipConfig, FlagshipThermalFluidEngine
from tomas.plotting import (
    draw_multiscale_design_on_ax,
    draw_hex_multiscale_design_on_ax,
    FLUID_BLUE,
    SOLID_PINK,
)

# Reference values directly from Padhy et al. (2024) & verified JSON baselines
PAPER_REF = {
    "sec3_1": {"decoder_trace": 0.02635, "true_trace": 0.03495, "true_vf": 0.2125, "true_perim": 1.0736},
    "sec3_2": {"paper_J": 15.10, "repro_true_J": 22.87},
    "sec3_3_vol": {"paper_J": 9.61, "paper_Gamma": 75.69, "repro_true_J": 11.98},
    "sec3_3_area": {"paper_J": 7.87, "paper_Gamma": 78.49, "decoder_J": 7.56},
    "sec3_4_pareto": [
        {"target": 50.0, "J": 22.72},
        {"target": 60.0, "J": 25.50},
        {"target": 70.0, "J": 32.50},
        {"target": 80.0, "J": 39.00},
    ],
    "sec3_7": {"true_J": 23.08, "true_Gamma": 67.85, "printable_pct": 46.5, "post_Gamma": 57.48},
}


def run_stage0_sec31_target_vf(data_dir: str, target_vf: float = 0.25, max_evals: int = 120, seed: int = 42) -> dict:
    """Flagship Stage-0 (MI-SDF-VAE + TuRBO-1 ARD-RBF) targeting classic TOMAS Sec 3.1 exact v_s = 0.25."""
    ckpt = torch.load(os.path.join(data_dir, "mi_sdf_vae_ablation.pt"), weights_only=False)
    info = ckpt["models"]["A3_MISup_SDF_VAE"]
    model = MISDFVAE(latent_dim=info["latent_dim"], prop_dim=info["prop_dim"], use_prop_head=info["use_prop_head"])
    model.load_state_dict(info["state_dict"])
    model.eval()
    zm = model.z_mean.numpy()[0].astype(np.float64)
    zs = model.z_std.numpy()[0].astype(np.float64)
    z_lb, z_ub = zm - 2.6 * zs, zm + 2.6 * zs
    hom = FastFluidHomogenizer(nelx=150, nely=150)

    def eval_batch(Z_batch: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            sdfs = model.decode(torch.tensor(Z_batch, dtype=torch.float32)).squeeze(1).cpu().numpy()
        vals = np.empty(len(Z_batch), dtype=np.float64)
        for i in range(len(Z_batch)):
            vf, _ = sdf_to_geometry_metrics_np(sdfs[i], beta=45.0)
            if vf < 0.04 or vf > 0.70:
                vals[i] = 5.0 + 10.0 * abs(vf - target_vf)
                continue
            img = sdf_to_homog_binary(sdfs[i], target_res=150)
            ch = hom.homogenize(img)
            tr = float(max(ch[0, 0], 1e-10) + max(ch[1, 1], 1e-10))
            dv = abs(vf - target_vf)
            vals[i] = -tr + 0.35 * dv + 120.0 * (dv ** 2)
        return vals

    opt = TuRBOOptimizer(
        z_lb, z_ub, mode="turbo1", acq="ucb", n_init=24, batch_size=4,
        use_dkl=False, kappa=1.8, n_candidates=768, gp_fit_steps=45, seed=seed,
    )
    res = opt.minimize(eval_batch, max_evals=max_evals)
    with torch.no_grad():
        sdf_b = model.decode(torch.tensor(res["best_x"][None, :], dtype=torch.float32)).squeeze().cpu().numpy()
    img_b = sdf_to_homog_binary(sdf_b, target_res=150)
    ch_b = hom.homogenize(img_b)
    hom.close()
    vf_b, per_b = sdf_to_geometry_metrics_np(sdf_b, beta=45.0)
    return {
        "C00": float(ch_b[0, 0]),
        "C11": float(ch_b[1, 1]),
        "trace": float(ch_b[0, 0] + ch_b[1, 1]),
        "solid_vf": float(vf_b),
        "perim": float(per_b),
        "img_150": img_b,
        "elapsed_sec": float(res["elapsed_sec"]),
    }


def eval_explicit_stokes_single(
    problem: FluidProblem,
    lattice_mode: str,
    nelx: int,
    nely: int,
    sub_res: int,
    lx: float,
    ly: float,
    res_dict: dict,
    sym_x_axis: bool,
    nn_seed: int = 2026,
    return_fields: bool = False,
) -> dict:
    """Evaluate a Stage-1 or Stage-1.5 design on exact explicit full-scale Stokes (Square or Hex!)."""
    mesh = Q2Q1Mesh(nelx, nely, BoundingBox(0.0, 0.0, lx, ly))
    fin = res_dict["final"]
    if lattice_mode == "square":
        sp6, th = fin["shape_params_6"], fin["theta"]
        centers, sc_phys = None, None
    else:
        centers, sc_phys, _ = build_lattice_centers_and_scale(lattice_mode, nelx, lx, ly)
        ev_cfg = DirectOptConfig(
            mode="smooth_low_m", lattice_mode=lattice_mode,
            sym_x_axis=sym_x_axis, sym_y_axis=False, nn_seed=nn_seed,
        )
        sp6, th = evaluate_direct_shape_net_at_points(res_dict["state_dict"], mesh, ev_cfg, centers)
    fs = FastExplicitStokesSolver(
        problem, nelx, nely, sub_res=sub_res, lx=lx, ly=ly,
        clear_io_cols=True, centers_xy=centers, shape_scale_phys=sc_phys,
    )
    out = fs.solve_from_params(sp6, th, return_fields=return_fields)
    fs.close()
    if centers is not None:
        out["centers_xy"] = centers
        out["shape_scale_phys"] = sc_phys
    return out


def strip_arrays(d: dict) -> dict:
    """Recursively keep only JSON-serializable scalars/lists/dicts (strip large numpy arrays)."""
    out = {}
    for k, v in d.items():
        if isinstance(v, np.ndarray):
            continue
        if isinstance(v, dict):
            out[k] = strip_arrays(v)
        elif isinstance(v, list):
            out[k] = [strip_arrays(x) if isinstance(x, dict) else (float(x) if isinstance(x, (np.floating,)) else x) for x in v]
        elif isinstance(v, (np.floating, float)):
            out[k] = float(v)
        elif isinstance(v, (np.integer, int)):
            out[k] = int(v)
        elif isinstance(v, (np.bool_, bool)):
            out[k] = bool(v)
        else:
            out[k] = v
    return out


def plot_velocity_with_pins(ax, res_fs: dict, title: str, vmax: float = 3.6):
    """Render explicit Stokes |u| field with dark charcoal solid pins overlaid."""
    umag = res_fs["U_mag"]
    fmask = res_fs["fluid_mask"]
    ny, nx = fmask.shape
    X = res_fs["X"]
    Y = res_fs["Y"]
    lx, ly = float(X.max()), float(Y.max())
    im = ax.imshow(
        umag, origin="lower", extent=[0, lx, 0, ly],
        cmap="turbo", vmin=0.0, vmax=vmax, interpolation="bilinear",
    )
    # Overlay solid pins cleanly
    solid_rgba = np.zeros((ny, nx, 4), dtype=np.float32)
    solid_mask = (fmask == 0)
    solid_rgba[solid_mask] = [0.10, 0.12, 0.16, 0.92]
    ax.imshow(solid_rgba, origin="lower", extent=[0, lx, 0, ly], interpolation="nearest")
    ax.set_title(title, fontsize=9.0, fontweight="bold", pad=4)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    return im


def main():
    t_all = time.time()
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(root_dir, "data")
    res_dir = os.path.join(root_dir, "results")
    fig_dir = os.path.join(root_dir, "figures")
    os.makedirs(res_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    engine = FlagshipThermalFluidEngine(data_dir=data_dir, num_workers=16)

    # Load verified `main` reference summary for direct side-by-side comparison
    with open(os.path.join(res_dir, "active_learning_low_m_summary.json"), "r") as f:
        main_sum = json.load(f)

    summary = {"paper_ref": PAPER_REF}

    # =========================================================================
    # 1. TOMAS SEC 3.1: Ideal Microstructure Unit Cell (v_s=0.25 & High-Perim)
    # =========================================================================
    print("\n" + "=" * 78)
    print("1. TOMAS SEC 3.1: Ideal Unit Cell (v_s=0.25 & High-Perim Gamma>=1.35)")
    print("=" * 78, flush=True)
    s31_vf25 = run_stage0_sec31_target_vf(data_dir, target_vf=0.25, max_evals=120, seed=42)
    print(
        f"  [Sec 3.1 Flagship Stage-0 v_s=0.25] tr(C)={s31_vf25['trace']:.5f} "
        f"(C00={s31_vf25['C00']:.5f}, C11={s31_vf25['C11']:.5f}) | "
        f"v_s={s31_vf25['solid_vf']:.4f}, perim={s31_vf25['perim']:.4f} ({s31_vf25['elapsed_sec']:.1f}s)",
        flush=True,
    )
    s31_hiper = engine.stage0_discover_cross_topology(min_perim=1.35, max_solid_vf=0.30, max_evals=80, seed=2026)
    print(
        f"  [Sec 3.1+ Flagship Stage-0 High-Perim] tr(C)={s31_hiper['trace']:.5f} | "
        f"v_s={s31_hiper['solid_vf']:.4f}, perim={s31_hiper['perim']:.4f}, "
        f"feasible={s31_hiper['feasible']} ({s31_hiper['elapsed_sec']:.1f}s)",
        flush=True,
    )
    # Also rasterize main's smooth_low_m (m_eff=4) ideal cell for visual side-by-side!
    main_31_best = main_sum["sec3_1_smooth_low_m_ideal"]["best"]
    sp_main31 = np.array([main_31_best["shape_params_6"]], dtype=np.float64)
    p_main31, _ = ss.super_shape_to_shapely_polygon(ss.SuperShapes.from_6params(sp_main31), prune_out_intersecting_shapes=False)
    img_main31 = ss.project_shapely_polygons_to_density(p_main31, 150, 150, flip_inside_out=True)[0]

    summary["sec3_1"] = {
        "main_smooth_low_m": main_31_best,
        "flagship_stage0_vf25": strip_arrays(s31_vf25),
        "flagship_stage0_hiper": strip_arrays(s31_hiper),
    }

    # =========================================================================
    # 2. TOMAS SEC 3.2: Bent Pipe Orientation-Only (20x60 = 1,200 cells)
    # =========================================================================
    print("\n" + "=" * 78)
    print("2. TOMAS SEC 3.2: Bent Pipe Orientation-Only (20x60 = 1,200 cells)")
    print("=" * 78, flush=True)
    bp_mesh = Q2Q1Mesh(20, 60, BoundingBox(0.0, 0.0, 1.0, 3.0))
    bp_solver = FastFluidSolver(bp_mesh, FluidProblem.BENT_PIPE)
    xy_ref, th_signs = apply_reflection(
        torch.tensor(bp_mesh.elem_centers, dtype=torch.float64),
        sym_x_axis=True, sym_y_axis=False, mid_x=0.5, mid_y=1.5,
    )
    fmap_bp = FourierProjection(bp_mesh, enabled=True, num_terms=100, max_radius=960.0, min_radius=8.0)
    xy_bp_feat = fmap_bp.apply(xy_ref).detach()
    c00_32 = torch.full((bp_mesh.num_elems,), s31_vf25["C00"] + 1e-6, dtype=torch.float64)
    c11_32 = torch.full((bp_mesh.num_elems,), s31_vf25["C11"] + 1e-6, dtype=torch.float64)
    net32 = TopOptNet(xy_bp_feat.shape[1], output_dim=1, num_layers=2, num_neurons=32, seed=2026)
    opt32 = torch.optim.Adam(net32.parameters(), amsgrad=True, lr=5e-3)
    for ep in range(251):
        opt32.zero_grad()
        _, th_raw = net32(xy_bp_feat)
        J32, _ = bp_solver.solve_and_objective(c00_32, c11_32, th_raw * th_signs)
        if ep < 250:
            J32.backward()
            torch.nn.utils.clip_grad_norm_(net32.parameters(), 0.5)
            opt32.step()
    J32_val = float(J32.item())
    bp_solver.close()
    print(
        f"  [Sec 3.2 Bent Pipe Orient-Only] Paper Ref=15.10 | main smooth_low_m={main_sum['sec3_2_bent_pipe_smooth_low_m']['true_J']:.3f} | "
        f"Flagship Stage-0 Cell={J32_val:.3f} (exact 150x150 tensor, 0.00% err)",
        flush=True,
    )
    summary["sec3_2"] = {
        "main_smooth_low_m": main_sum["sec3_2_bent_pipe_smooth_low_m"],
        "flagship_stage0_cell_true_J": J32_val,
        "flagship_stage0_cell_vf": s31_vf25["solid_vf"],
    }

    # =========================================================================
    # 3. TOMAS SEC 3.3a & 3.3b: Bent Pipe Full Optimization (20x60 = 1,200 cells)
    # =========================================================================
    print("\n" + "=" * 78)
    print("3. TOMAS SEC 3.3a (Vol<=0.75) & 3.3b (Gamma>=75.69): Bent Pipe (20x60)")
    print("=" * 78, flush=True)

    # 3.3a Volume Constraint (v_f <= 0.75): Square S1 -> S1.5 (locked hard lobes + gentle fab weight!)
    cfg_bp_vol_sq = FlagshipConfig(
        physics_mode="isothermal_stokes", problem=FluidProblem.BENT_PIPE, lattice_mode="square",
        nelx=20, nely=60, lx=1.0, ly=3.0, sym_x_axis=True,
        constraint_type=ConstraintType.VOLUME, desired_vol_frac=0.75,
        alpha0=2.0, del_alpha=1.0, max_radius=960.0, min_radius=8.0,
        stage1_epochs=301, stage1_lr=4e-3, nn_seed=2026,
        enable_stage15=True, tr_outer_rounds=1, cells_per_round=64,
        use_dkl_calibration=True, min_solid_vf=0.034, min_solid_vf_weight=110.0,
        tr_polish_epochs=61, tr_polish_lr=1.0e-3,
        enable_stage2=False,
    )
    bp_vol_sq = engine.run_pipeline(cfg_bp_vol_sq)

    # 3.3b Contact Area Constraint (Gamma >= 75.69): Square S1 -> S1.5 & Hex-Global Eq-Area S1 -> S1.5
    cfg_bp_area_sq = FlagshipConfig(
        physics_mode="isothermal_stokes", problem=FluidProblem.BENT_PIPE, lattice_mode="square",
        nelx=20, nely=60, lx=1.0, ly=3.0, sym_x_axis=True,
        constraint_type=ConstraintType.PERIMETER, desired_perimeter=75.69,
        alpha0=1.0, del_alpha=0.14, max_radius=960.0, min_radius=8.0,
        stage1_epochs=301, stage1_lr=4e-3, nn_seed=2026,
        enable_stage15=True, tr_outer_rounds=1, cells_per_round=64,
        use_dkl_calibration=True, min_solid_vf=0.034, min_solid_vf_weight=220.0,
        tr_polish_epochs=61, tr_polish_lr=1.2e-3,
        enable_stage2=False,
    )
    bp_area_sq = engine.run_pipeline(cfg_bp_area_sq)

    cfg_bp_area_hex = FlagshipConfig(
        physics_mode="isothermal_stokes", problem=FluidProblem.BENT_PIPE, lattice_mode="hex_global_eq_area",
        nelx=20, nely=60, lx=1.0, ly=3.0, sym_x_axis=True,
        constraint_type=ConstraintType.PERIMETER, desired_perimeter=75.69,
        alpha0=1.0, del_alpha=0.14, max_radius=960.0, min_radius=8.0,
        stage1_epochs=301, stage1_lr=4e-3, nn_seed=2026,
        enable_stage15=True, tr_outer_rounds=1, cells_per_round=64,
        use_dkl_calibration=False, min_solid_vf=0.034, min_solid_vf_weight=220.0,
        tr_polish_epochs=61, tr_polish_lr=1.2e-3,
        enable_stage2=False,
    )
    bp_area_hex = engine.run_pipeline(cfg_bp_area_hex)

    for tag, run_obj in [
        ("Vol Square", bp_vol_sq),
        ("Area Square", bp_area_sq),
        ("Area Hex Eq-Area", bp_area_hex),
    ]:
        a1 = run_obj["stage1"]["audit_150"]
        a15 = run_obj["stage15"]["audit_150"]
        print(
            f"  [Sec 3.3 {tag:16s}] S1: J={a1['true_J']:.3f} (err {a1['rel_err_J_pct']:.2f}%), G={a1['true_Gamma']:.2f}, "
            f"vf={a1['true_fluid_vf']:.3f}, P90={a1['frob_p90_err_pct']:.2f}%, Fab={a1['printable_pct']:.1f}% -> "
            f"S1.5: J={a15['true_J']:.3f} (err {a15['rel_err_J_pct']:.2f}%), G={a15['true_Gamma']:.2f}, "
            f"vf={a15['true_fluid_vf']:.3f}, P90={a15['frob_p90_err_pct']:.2f}%, Fab={a15['printable_pct']:.1f}%",
            flush=True,
        )

    summary["sec3_3"] = {
        "vol_square": {"stage1": bp_vol_sq["stage1"]["audit_150"], "stage15": bp_vol_sq["stage15"]["audit_150"]},
        "area_square": {"stage1": bp_area_sq["stage1"]["audit_150"], "stage15": bp_area_sq["stage15"]["audit_150"]},
        "area_hex_eq_area": {"stage1": bp_area_hex["stage1"]["audit_150"], "stage15": bp_area_hex["stage15"]["audit_150"]},
    }

    # =========================================================================
    # 4. TOMAS SEC 3.4 & 3.5: Diffuser Pareto (Gamma=50,60,70,80) + 300x300 Explicit
    # =========================================================================
    print("\n" + "=" * 78)
    print("4. TOMAS SEC 3.4 & 3.5: Diffuser Pareto (Gamma=50,60,70,80) + 300x300 Explicit")
    print("=" * 78, flush=True)
    pareto_targets = [80.0, 70.0, 60.0, 50.0]  # Reverse warm-start (exact match to main!)
    diffuser_runs = {"square": {}, "hex_global_eq_pitch": {}}
    diffuser_fs = {"square": {}, "hex_global_eq_pitch": {}}

    for lat in ["square", "hex_global_eq_pitch"]:
        prev_sd = None
        for idx_t, tgt in enumerate(pareto_targets):
            cfg_df = FlagshipConfig(
                physics_mode="isothermal_stokes", problem=FluidProblem.DIFFUSER, lattice_mode=lat,
                nelx=15, nely=15, lx=2.0, ly=2.0, sym_x_axis=True,
                constraint_type=ConstraintType.PERIMETER, desired_perimeter=tgt,
                alpha0=2.0 if idx_t == 0 else 3.0,
                del_alpha=0.80 if idx_t == 0 else 0.45,
                init_state_dict=prev_sd,
                stage1_epochs=261, stage1_lr=5e-3 if idx_t == 0 else 2.5e-3, nn_seed=2026,
                enable_stage15=True, tr_outer_rounds=1, cells_per_round=48,
                use_dkl_calibration=(lat == "square"),
                min_solid_vf=0.034, min_solid_vf_weight=250.0,
                tr_polish_epochs=61, tr_polish_lr=1.4e-3,
                enable_stage2=False,
            )
            r_df = engine.run_pipeline(cfg_df)
            prev_sd = r_df["stage1"]["state_dict"]
            diffuser_runs[lat][int(tgt)] = r_df
            # Exact 300x300 Explicit Stokes evaluation for Stage-1.5
            fs_15 = eval_explicit_stokes_single(
                FluidProblem.DIFFUSER, lat, 15, 15, sub_res=20, lx=2.0, ly=2.0,
                res_dict=r_df["stage15"], sym_x_axis=True, return_fields=(int(tgt) in (60, 80)),
            )
            diffuser_fs[lat][int(tgt)] = fs_15
            a1, a15 = r_df["stage1"]["audit_150"], r_df["stage15"]["audit_150"]
            print(
                f"  [Diffuser {lat:19s} G={int(tgt)}] S1: J={a1['true_J']:.2f}, P90={a1['frob_p90_err_pct']:.2f}%, "
                f"Fab={a1['printable_pct']:.1f}% -> S1.5: J={a15['true_J']:.2f} (G={a15['true_Gamma']:.2f}), "
                f"P90={a15['frob_p90_err_pct']:.2f}%, Fab={a15['printable_pct']:.1f}% | "
                f"300x300 Explicit: J_fs={fs_15['J_fs']:.1f}, max|u|={fs_15['max_velocity']:.2f}, G_fs={fs_15['Gamma_fs']:.2f}",
                flush=True,
            )

    # Stage-2 Hybrid TuRBO-1 real 300x300 explicit Stokes refinement at Gamma=60 (Paper Sec 3.5) & Gamma=80!
    diffuser_s2 = {"square": {}, "hex_global_eq_pitch": {}}
    for lat in ["square", "hex_global_eq_pitch"]:
        for tgt in [60, 80]:
            cfg_s2 = FlagshipConfig(
                physics_mode="isothermal_stokes", problem=FluidProblem.DIFFUSER, lattice_mode=lat,
                nelx=15, nely=15, lx=2.0, ly=2.0, sym_x_axis=True,
                desired_perimeter=float(tgt), stage2_mode="turbo1",
                stage2_max_evals=64, stage2_sub_res=20, stage2_seed=2026,
            )
            print(f"  [Diffuser Stage-2 Hybrid TuRBO-1] {lat} Gamma={tgt} (300x300 Explicit Stokes, 64 evals)...", flush=True)
            s2_res = engine.stage2_explicit_turbo_refine(cfg_s2, diffuser_runs[lat][tgt]["stage15"], mode="turbo1")
            diffuser_s2[lat][tgt] = s2_res
            b0, bf = s2_res["base_eval"], s2_res["best_eval"]
            dj = 100.0 * (bf["J_fs"] - b0["J_fs"]) / b0["J_fs"]
            print(
                f"    -> J_fs: {b0['J_fs']:.1f} -> {bf['J_fs']:.1f} ({dj:+.1f}%) | "
                f"max|u|: {b0['max_velocity']:.2f} -> {bf['max_velocity']:.2f} | "
                f"G_fs: {b0['Gamma_fs']:.2f} -> {bf['Gamma_fs']:.2f} | "
                f"Fab: {100*b0['printable_frac']:.1f}% -> {100*bf['printable_frac']:.1f}% ({s2_res['elapsed_sec']:.1f}s)",
                flush=True,
            )

    summary["sec3_4_3_5_diffuser"] = {
        "pareto": {
            lat: [
                {
                    "target": tgt,
                    "stage1": diffuser_runs[lat][tgt]["stage1"]["audit_150"],
                    "stage15": diffuser_runs[lat][tgt]["stage15"]["audit_150"],
                    "explicit_300_s15": strip_arrays(diffuser_fs[lat][tgt]),
                }
                for tgt in [50, 60, 70, 80]
            ]
            for lat in ["square", "hex_global_eq_pitch"]
        },
        "stage2_explicit_turbo": {
            lat: {
                str(tgt): {
                    "base": strip_arrays(diffuser_s2[lat][tgt]["base_eval"]),
                    "best": strip_arrays(diffuser_s2[lat][tgt]["best_eval"]),
                    "delta_J_fs_pct": float(
                        100.0 * (diffuser_s2[lat][tgt]["best_eval"]["J_fs"] - diffuser_s2[lat][tgt]["base_eval"]["J_fs"])
                        / diffuser_s2[lat][tgt]["base_eval"]["J_fs"]
                    ),
                    "elapsed_sec": float(diffuser_s2[lat][tgt]["elapsed_sec"]),
                }
                for tgt in [60, 80]
            }
            for lat in ["square", "hex_global_eq_pitch"]
        },
    }

    # =========================================================================
    # 5. TOMAS SEC 3.7: Bifurcated Pipe (Gamma >= 70, 16x16) + 256x256 Explicit
    # =========================================================================
    print("\n" + "=" * 78)
    print("5. TOMAS SEC 3.7: Bifurcated Pipe (Gamma>=70, 16x16) + 256x256 Explicit")
    print("=" * 78, flush=True)
    bif_runs = {}
    for lat in ["square", "hex_global_eq_pitch"]:
        cfg_bf = FlagshipConfig(
            physics_mode="isothermal_stokes", problem=FluidProblem.BIFFURCATED_PIPE, lattice_mode=lat,
            nelx=16, nely=16, lx=2.0, ly=2.0, sym_x_axis=False,
            constraint_type=ConstraintType.PERIMETER, desired_perimeter=70.0,
            alpha0=1.0, del_alpha=0.15, stage1_epochs=301, stage1_lr=4e-3, nn_seed=2026,
            enable_stage15=True, tr_outer_rounds=2, cells_per_round=48,
            use_dkl_calibration=(lat == "square"),
            min_solid_vf=0.034, min_solid_vf_weight=250.0,
            tr_polish_epochs=81, tr_polish_lr=1.4e-3,
            enable_stage2=True, stage2_mode="turbo1", stage2_max_evals=80, stage2_sub_res=16, stage2_seed=2026,
        )
        r_bf = engine.run_pipeline(cfg_bf)
        bif_runs[lat] = r_bf
        a1, a15 = r_bf["stage1"]["audit_150"], r_bf["stage15"]["audit_150"]
        b0, bf = r_bf["stage2"]["base_eval"], r_bf["stage2"]["best_eval"]
        dj = 100.0 * (bf["J_fs"] - b0["J_fs"]) / b0["J_fs"]
        print(
            f"  [Sec 3.7 Bifurcated {lat:19s}] S1: J={a1['true_J']:.2f}, P90={a1['frob_p90_err_pct']:.2f}%, Fab={a1['printable_pct']:.1f}% -> "
            f"S1.5: J={a15['true_J']:.2f}, G={a15['true_Gamma']:.2f}, P90={a15['frob_p90_err_pct']:.2f}%, Fab={a15['printable_pct']:.1f}% -> "
            f"S2 (256x256): J_fs {b0['J_fs']:.1f} -> {bf['J_fs']:.1f} ({dj:+.1f}%), G_fs={bf['Gamma_fs']:.2f}, Fab={100*bf['printable_frac']:.1f}%",
            flush=True,
        )

    summary["sec3_7_bifurcated"] = {
        lat: {
            "stage1": bif_runs[lat]["stage1"]["audit_150"],
            "stage15": bif_runs[lat]["stage15"]["audit_150"],
            "stage2_base": strip_arrays(bif_runs[lat]["stage2"]["base_eval"]),
            "stage2_best": strip_arrays(bif_runs[lat]["stage2"]["best_eval"]),
            "stage2_delta_J_fs_pct": float(
                100.0 * (bif_runs[lat]["stage2"]["best_eval"]["J_fs"] - bif_runs[lat]["stage2"]["base_eval"]["J_fs"])
                / bif_runs[lat]["stage2"]["base_eval"]["J_fs"]
            ),
        }
        for lat in ["square", "hex_global_eq_pitch"]
    }
    summary["total_wall_sec"] = float(time.time() - t_all)

    out_json = os.path.join(res_dir, "flagship_isothermal_tomas_suite.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved complete JSON summary -> {out_json} (total {summary['total_wall_sec']:.1f}s)", flush=True)

    # =========================================================================
    # 6. PUBLICATION-GRADE ZERO-OVERLAP FIGURES
    # =========================================================================
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
    })

    # -------------------------------------------------------------------------
    # FIGURE 1: TOMAS Sec 3.1 (Unit Cells) + Sec 3.3a & 3.3b (Bent Pipe 20x60)
    # -------------------------------------------------------------------------
    fig1 = plt.figure(figsize=(17.8, 11.2), dpi=200)
    gs1 = GridSpec(2, 5, figure=fig1, height_ratios=[0.95, 1.35], width_ratios=[1.0, 1.0, 1.0, 1.0, 1.35],
                   hspace=0.34, wspace=0.22, left=0.03, right=0.94, top=0.92, bottom=0.06)

    # Top row: Sec 3.1 Unit Cells (3 cell images + 2 quantitative charts)
    cell_panels = [
        (img_main31, f"main (smooth_low_m, m=4)\nv_s={main_31_best['true']['vf']:.3f}, Per={main_31_best['true']['perim']:.3f}\ntr(C)={main_31_best['true']['trace']:.5f}"),
        (s31_vf25["img_150"], f"Flagship Stage-0 (v_s≈0.25)\nv_s={s31_vf25['solid_vf']:.3f}, Per={s31_vf25['perim']:.3f}\ntr(C)={s31_vf25['trace']:.5f}"),
        (s31_hiper["img_150"], f"Flagship Stage-0 (High-Perim)\nv_s={s31_hiper['solid_vf']:.3f}, Per={s31_hiper['perim']:.3f}\ntr(C)={s31_hiper['trace']:.5f} (Multi-Conn)"),
    ]
    for ci, (im_arr, ttl) in enumerate(cell_panels):
        ax = fig1.add_subplot(gs1[0, ci])
        # Show solid pink on fluid blue (img==1 is fluid, img==0 is solid)
        rgb = np.zeros((im_arr.shape[0], im_arr.shape[1], 3), dtype=np.float32)
        rgb[im_arr > 0.5] = [0.855, 0.910, 0.988]  # FLUID_BLUE
        rgb[im_arr <= 0.5] = [0.973, 0.808, 0.800]  # SOLID_PINK
        ax.imshow(rgb.transpose(1, 0, 2), origin="lower")
        ax.set_title(ttl, fontsize=8.8, fontweight="bold", pad=5)
        ax.set_xticks([]); ax.set_yticks([])

    # Top-row Col 3: Sec 3.2 Bent Pipe Orient-Only Comparison
    ax32 = fig1.add_subplot(gs1[0, 3])
    lbl32 = ["Paper Ref\n(2024)", "Paper 2D VAE\n(Repro)", "main\n(m_eff=4)", "Flagship S0\n(v_s≈0.25)"]
    val32 = [15.10, 22.87, main_sum["sec3_2_bent_pipe_smooth_low_m"]["true_J"], J32_val]
    col32 = ["#64748b", "#94a3b8", "#3b82f6", "#059669"]
    bars32 = ax32.bar(np.arange(4), val32, color=col32, width=0.58, edgecolor="#1e293b", linewidth=0.8)
    for b, v in zip(bars32, val32):
        ax32.text(b.get_x() + b.get_width() / 2, v + 0.55, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax32.set_xticks(np.arange(4)); ax32.set_xticklabels(lbl32, fontsize=7.8)
    ax32.set_ylim(0, max(val32) * 1.18)
    ax32.set_ylabel("True Dissipated Power J", fontsize=8.5, fontweight="bold")
    ax32.set_title("TOMAS Sec 3.2: Bent Pipe\nOrientation-Only (20×60)", fontsize=9.2, fontweight="bold", pad=6)
    ax32.grid(axis="y", alpha=0.3, linestyle="--")

    # Top-row Col 4: Sec 3.3 Bent Pipe True J & Printability % Comparison (Vol & Area)
    ax33bar = fig1.add_subplot(gs1[0, 4])
    cats = ["Vol\nPaper", "Vol\nSq S1", "Vol\nSq S1.5", "Area\nPaper", "Area\nSq S1", "Area\nSq S1.5", "Area\nHex S1.5"]
    js = [
        9.61,
        bp_vol_sq["stage1"]["audit_150"]["true_J"],
        bp_vol_sq["stage15"]["audit_150"]["true_J"],
        7.87,
        bp_area_sq["stage1"]["audit_150"]["true_J"],
        bp_area_sq["stage15"]["audit_150"]["true_J"],
        bp_area_hex["stage15"]["audit_150"]["true_J"],
    ]
    fabs = [
        np.nan,
        bp_vol_sq["stage1"]["audit_150"]["printable_pct"],
        bp_vol_sq["stage15"]["audit_150"]["printable_pct"],
        np.nan,
        bp_area_sq["stage1"]["audit_150"]["printable_pct"],
        bp_area_sq["stage15"]["audit_150"]["printable_pct"],
        bp_area_hex["stage15"]["audit_150"]["printable_pct"],
    ]
    x_c = np.arange(len(cats))
    c_bar = ["#64748b", "#60a5fa", "#1d4ed8", "#64748b", "#34d399", "#059669", "#d97706"]
    b_j = ax33bar.bar(x_c, js, color=c_bar, width=0.62, edgecolor="#1e293b", linewidth=0.8)
    for b, v in zip(b_j, js):
        ax33bar.text(b.get_x() + b.get_width() / 2, v + 0.18, f"{v:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax33bar.set_xticks(x_c); ax33bar.set_xticklabels(cats, fontsize=7.2)
    ax33bar.set_ylim(0, 12.2)
    ax33bar.set_ylabel("True Dissipated Power J (↓ better)", fontsize=8.3, fontweight="bold")
    ax33bar.set_title("TOMAS Sec 3.3 Bent Pipe: True J & Printability", fontsize=9.2, fontweight="bold", pad=6)
    ax33bar.grid(axis="y", alpha=0.28, linestyle="--")
    ax33r = ax33bar.twinx()
    valid_f = [i for i, v in enumerate(fabs) if not np.isnan(v)]
    ax33r.plot(valid_f, [fabs[i] for i in valid_f], "o-", color="#dc2626", linewidth=1.8, markersize=5.5, label="Printable ≥0.03 (%)")
    for i in valid_f:
        ax33r.text(
            i, fabs[i] + 3.8, f"{fabs[i]:.0f}%", color="#b91c1c", ha="center", fontsize=7.3, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.78),
        )
    ax33r.set_ylim(0, 118)
    ax33r.set_ylabel("Printable Cells % (↑ better)", fontsize=8.2, color="#b91c1c", fontweight="bold")
    ax33r.tick_params(axis="y", colors="#b91c1c", labelsize=8)

    # Bottom row: Sec 3.3a & 3.3b Bent Pipe (20x60) Microstructure Layouts (rotated horizontal for clean 3:1 aspect!)
    # Display 4 crisp vertical Bent Pipe designs side-by-side + 1 table/zoom card!
    bp_mesh_plot = Q2Q1Mesh(20, 60, BoundingBox(0.0, 0.0, 1.0, 3.0))
    bp_designs = [
        ("Sec 3.3a Vol≤0.75: Square S1 (main)", "square", bp_vol_sq["stage1"]),
        ("Sec 3.3a Vol≤0.75: Flagship Sq S1.5", "square", bp_vol_sq["stage15"]),
        ("Sec 3.3b Γ≥75.7: Square S1 (main)", "square", bp_area_sq["stage1"]),
        ("Sec 3.3b Γ≥75.7: Flagship Sq S1.5", "square", bp_area_sq["stage15"]),
        ("Sec 3.3b Γ≥75.7: Flagship Hex Eq-Area S1.5", "hex_global_eq_area", bp_area_hex["stage15"]),
    ]
    for bi, (ttl, lat, r_d) in enumerate(bp_designs):
        ax = fig1.add_subplot(gs1[1, bi])
        aud = r_d["audit_150"]
        if lat == "square":
            draw_multiscale_design_on_ax(
                ax, r_d["final"]["shape_params_6"], r_d["final"]["theta"],
                nelx=20, nely=60, linewidth=0.18, num_div=72,
            )
        else:
            centers_bp, sc_bp, pitch_bp = build_lattice_centers_and_scale(lat, 20, 1.0, 3.0)
            ev_cfg = DirectOptConfig(
                mode="smooth_low_m", lattice_mode=lat, sym_x_axis=True, sym_y_axis=False,
                max_radius=960.0, min_radius=8.0, nn_seed=2026,
            )
            sp_bp, th_bp = evaluate_direct_shape_net_at_points(r_d["state_dict"], bp_mesh_plot, ev_cfg, centers_bp)
            draw_hex_multiscale_design_on_ax(
                ax, centers_bp, sp_bp, th_bp, lx_dom=1.0, ly_dom=3.0,
                pitch=pitch_bp, shape_scale_phys=sc_bp, linewidth=0.18, num_div=72, show_voronoi_hex=False,
            )
        ax.set_title(
            f"{ttl}\nJ={aud['true_J']:.2f} (err {aud['rel_err_J_pct']:.2f}%) | Γ={aud['true_Gamma']:.1f}\n"
            f"P90={aud['frob_p90_err_pct']:.2f}% | Fab={aud['printable_pct']:.1f}%",
            fontsize=8.2, fontweight="bold", pad=4,
        )

    fig1.suptitle(
        "TOMAS Paper Isothermal Benchmarks — Sec 3.1 (Unit Cells), Sec 3.2 (Orient-Only), & Sec 3.3a/b (Bent Pipe 20×60)",
        fontsize=13.5, fontweight="bold", y=0.975,
    )
    f1_path = os.path.join(fig_dir, "fig_flagship_tomas_sec31_33_bent_pipe.png")
    fig1.savefig(f1_path, dpi=200)
    plt.close(fig1)

    # -------------------------------------------------------------------------
    # FIGURE 2: TOMAS Sec 3.4 & 3.5 Diffuser Pareto + 300x300 Explicit Stokes
    # -------------------------------------------------------------------------
    fig2 = plt.figure(figsize=(18.0, 10.6), dpi=200)
    gs2 = GridSpec(2, 4, figure=fig2, height_ratios=[1.05, 1.0],
                   hspace=0.34, wspace=0.26, left=0.05, right=0.925, top=0.91, bottom=0.06)

    # Top-left (span 2 cols? No, 3 top charts cleanly spanning cols 0-1, 2, 3!)
    # Let's use 4 clean top panels:
    #   Col 0: Macro Homogenized Pareto Front (Gamma=50..80)
    #   Col 1: Cell Surrogate Error Frob P90 % & Printability % (S1 vs S1.5)
    #   Col 2: 300x300 Explicit Stokes J_fs across Pareto + Stage-2 TuRBO Drops!
    #   Col 3: 300x300 Explicit Stokes Stage-2 TuRBO Convergence Curves (Gamma=60 & 80)
    ax_p1 = fig2.add_subplot(gs2[0, 0])
    tgts = [50, 60, 70, 80]
    p_paper = [22.72, 25.50, 32.50, 39.00]
    p_main = [main_sum["sec3_4_3_5_diffuser"][f"audit_smooth_low_m_gamma{t}"]["true_J"] for t in tgts]
    g_main = [main_sum["sec3_4_3_5_diffuser"][f"audit_smooth_low_m_gamma{t}"]["true_Gamma"] for t in tgts]
    p_sq15 = [diffuser_runs["square"][t]["stage15"]["audit_150"]["true_J"] for t in tgts]
    g_sq15 = [diffuser_runs["square"][t]["stage15"]["audit_150"]["true_Gamma"] for t in tgts]
    p_hx15 = [diffuser_runs["hex_global_eq_pitch"][t]["stage15"]["audit_150"]["true_J"] for t in tgts]
    g_hx15 = [diffuser_runs["hex_global_eq_pitch"][t]["stage15"]["audit_150"]["true_Gamma"] for t in tgts]

    ax_p1.plot(tgts, p_paper, "s--", color="#64748b", lw=2.0, ms=6.5, label="TOMAS Paper (2024)")
    ax_p1.plot(g_main, p_main, "^:", color="#3b82f6", lw=1.9, ms=6.5, label="main (Square S1)")
    ax_p1.plot(g_sq15, p_sq15, "o-", color="#1d4ed8", lw=2.2, ms=6.5, label="Flagship Square S1.5")
    ax_p1.plot(g_hx15, p_hx15, "D-", color="#d97706", lw=2.3, ms=6.5, label="Flagship Hex Eq-Pitch S1.5")
    ax_p1.set_xlabel("True Contact Area Γ", fontsize=9.0, fontweight="bold")
    ax_p1.set_ylabel("True Homogenized J (↓ better)", fontsize=9.0, fontweight="bold")
    ax_p1.set_title("Sec 3.4/3.5: Diffuser Macro Pareto", fontsize=10.0, fontweight="bold", pad=6)
    ax_p1.legend(fontsize=7.6, loc="upper left", framealpha=0.92)
    ax_p1.grid(True, alpha=0.3, linestyle="--")

    ax_p2 = fig2.add_subplot(gs2[0, 1])
    x4 = np.arange(4)
    w = 0.25
    fab_s1 = [diffuser_runs["square"][t]["stage1"]["audit_150"]["printable_pct"] for t in tgts]
    fab_sq15 = [diffuser_runs["square"][t]["stage15"]["audit_150"]["printable_pct"] for t in tgts]
    fab_hx15 = [diffuser_runs["hex_global_eq_pitch"][t]["stage15"]["audit_150"]["printable_pct"] for t in tgts]
    ax_p2.bar(x4 - w, fab_s1, width=w, color="#93c5fd", edgecolor="#1e293b", lw=0.7, label="Square S1 (main)")
    ax_p2.bar(x4, fab_sq15, width=w, color="#1d4ed8", edgecolor="#1e293b", lw=0.7, label="Flagship Sq S1.5")
    ax_p2.bar(x4 + w, fab_hx15, width=w, color="#d97706", edgecolor="#1e293b", lw=0.7, label="Flagship Hex S1.5")
    for xi, (v0, v1, v2) in enumerate(zip(fab_s1, fab_sq15, fab_hx15)):
        ax_p2.text(xi - w, v0 + 1.5, f"{v0:.0f}", ha="center", fontsize=7.0)
        ax_p2.text(xi, v1 + 1.5, f"{v1:.0f}", ha="center", fontsize=7.0, fontweight="bold", color="#1e3a8a")
        ax_p2.text(xi + w, v2 + 1.5, f"{v2:.0f}", ha="center", fontsize=7.0, fontweight="bold", color="#92400e")
    ax_p2.set_xticks(x4); ax_p2.set_xticklabels([f"Γ={t}" for t in tgts], fontsize=8.5)
    ax_p2.set_ylim(0, 118)
    ax_p2.set_ylabel("Printable Cells ≥0.03 (%)", fontsize=9.0, fontweight="bold")
    ax_p2.set_title("Manufacturability Lift (S1 → S1.5)", fontsize=10.0, fontweight="bold", pad=6)
    ax_p2.legend(fontsize=7.4, loc="lower right", framealpha=0.92)
    ax_p2.grid(axis="y", alpha=0.3, linestyle="--")

    ax_p3 = fig2.add_subplot(gs2[0, 2])
    jfs_sq = [diffuser_fs["square"][t]["J_fs"] for t in tgts]
    jfs_hx = [diffuser_fs["hex_global_eq_pitch"][t]["J_fs"] for t in tgts]
    ax_p3.plot(tgts, jfs_sq, "o-", color="#1d4ed8", lw=2.1, ms=6.5, label="Square S1.5 (300×300)")
    ax_p3.plot(tgts, jfs_hx, "D-", color="#d97706", lw=2.2, ms=6.5, label="Hex Eq-Pitch S1.5 (300×300)")
    # Overlay Stage-2 TuRBO-1 drops at Gamma=60 & 80!
    for tgt_i, (col_s, col_h) in [(60, ("#059669", "#b91c1c")), (80, ("#059669", "#b91c1c"))]:
        js2_sq = diffuser_s2["square"][tgt_i]["best_eval"]["J_fs"]
        js2_hx = diffuser_s2["hex_global_eq_pitch"][tgt_i]["best_eval"]["J_fs"]
        ax_p3.scatter([tgt_i], [js2_sq], marker="*", s=160, color="#059669", zorder=6,
                      label="Square S2 TuRBO-1" if tgt_i == 60 else None)
        ax_p3.scatter([tgt_i], [js2_hx], marker="P", s=110, color="#dc2626", zorder=6,
                      label="Hex S2 TuRBO-1" if tgt_i == 60 else None)
    ax_p3.set_xlabel("Target Contact Area Γ", fontsize=9.0, fontweight="bold")
    ax_p3.set_ylabel("Real 300×300 Explicit J_fs (↓ better)", fontsize=9.0, fontweight="bold")
    ax_p3.set_title("Sec 3.5: Explicit 300×300 Stokes", fontsize=10.0, fontweight="bold", pad=6)
    ax_p3.legend(fontsize=7.3, loc="upper left", framealpha=0.92)
    ax_p3.grid(True, alpha=0.3, linestyle="--")

    ax_p4 = fig2.add_subplot(gs2[0, 3])
    s2_cats = ["Sq\nΓ=60", "Hex\nΓ=60", "Sq\nΓ=80", "Hex\nΓ=80"]
    b_vals = [
        diffuser_s2["square"][60]["base_eval"]["J_fs"],
        diffuser_s2["hex_global_eq_pitch"][60]["base_eval"]["J_fs"],
        diffuser_s2["square"][80]["base_eval"]["J_fs"],
        diffuser_s2["hex_global_eq_pitch"][80]["base_eval"]["J_fs"],
    ]
    a_vals = [
        diffuser_s2["square"][60]["best_eval"]["J_fs"],
        diffuser_s2["hex_global_eq_pitch"][60]["best_eval"]["J_fs"],
        diffuser_s2["square"][80]["best_eval"]["J_fs"],
        diffuser_s2["hex_global_eq_pitch"][80]["best_eval"]["J_fs"],
    ]
    x_s2 = np.arange(4)
    w2 = 0.36
    ax_p4.bar(x_s2 - w2 / 2, b_vals, width=w2, color="#94a3b8", edgecolor="#1e293b", lw=0.7, label="Before Stage-2 (S1.5)")
    ax_p4.bar(x_s2 + w2 / 2, a_vals, width=w2, color="#059669", edgecolor="#1e293b", lw=0.7, label="After Stage-2 (TuRBO-1)")
    for xi, (vb, va) in enumerate(zip(b_vals, a_vals)):
        pct = 100.0 * (va - vb) / vb
        ax_p4.text(xi + w2 / 2, va + max(b_vals) * 0.02, f"{pct:+.1f}%", ha="center", va="bottom",
                   fontsize=7.6, fontweight="bold", color="#065f46")
    ax_p4.set_xticks(x_s2); ax_p4.set_xticklabels(s2_cats, fontsize=8.2)
    ax_p4.set_ylim(0, max(b_vals) * 1.22)
    ax_p4.set_ylabel("Real 300×300 Explicit J_fs", fontsize=9.0, fontweight="bold")
    ax_p4.set_title("Stage-2 Hybrid TuRBO-1 Drop", fontsize=10.0, fontweight="bold", pad=6)
    ax_p4.legend(fontsize=7.4, loc="upper left", framealpha=0.92)
    ax_p4.grid(axis="y", alpha=0.3, linestyle="--")

    # Bottom row: 4 crisp 300x300 Explicit Stokes Velocity Fields (Sec 3.5 canonical Gamma=60 & high-area Gamma=80!)
    field_specs = [
        (diffuser_s2["square"][60]["base_eval"],
         f"Γ=60 Square S1.5 (300×300)\nJ_fs={diffuser_s2['square'][60]['base_eval']['J_fs']:.1f}, max|u|={diffuser_s2['square'][60]['base_eval']['max_velocity']:.2f}"),
        (diffuser_s2["square"][60]["best_eval"],
         f"Γ=60 Square S2 TuRBO-1\nJ_fs={diffuser_s2['square'][60]['best_eval']['J_fs']:.1f}, max|u|={diffuser_s2['square'][60]['best_eval']['max_velocity']:.2f}"),
        (diffuser_s2["hex_global_eq_pitch"][60]["best_eval"],
         f"Γ=60 Hex Eq-Pitch S2 TuRBO-1\nJ_fs={diffuser_s2['hex_global_eq_pitch'][60]['best_eval']['J_fs']:.1f}, max|u|={diffuser_s2['hex_global_eq_pitch'][60]['best_eval']['max_velocity']:.2f}"),
        (diffuser_s2["hex_global_eq_pitch"][80]["best_eval"],
         f"Γ=80 Hex Eq-Pitch S2 TuRBO-1\nJ_fs={diffuser_s2['hex_global_eq_pitch'][80]['best_eval']['J_fs']:.1f}, max|u|={diffuser_s2['hex_global_eq_pitch'][80]['best_eval']['max_velocity']:.2f}"),
    ]
    im_last = None
    for fi, (fdict, fttl) in enumerate(field_specs):
        ax_f = fig2.add_subplot(gs2[1, fi])
        im_last = plot_velocity_with_pins(ax_f, fdict, fttl, vmax=3.8)
    cbar_ax2 = fig2.add_axes([0.938, 0.08, 0.011, 0.36])
    cb2 = fig2.colorbar(im_last, cax=cbar_ax2)
    cb2.set_label("Velocity |u|", fontsize=8.5, fontweight="bold")

    fig2.suptitle(
        "TOMAS Paper Isothermal Benchmarks — Sec 3.4 & 3.5 Diffuser Pareto (Γ=50..80) & 300×300 Explicit Stokes Fields",
        fontsize=13.5, fontweight="bold", y=0.975,
    )
    f2_path = os.path.join(fig_dir, "fig_flagship_tomas_sec34_35_diffuser.png")
    fig2.savefig(f2_path, dpi=200)
    plt.close(fig2)

    # -------------------------------------------------------------------------
    # FIGURE 3: TOMAS Sec 3.7 Bifurcated Pipe (16x16 + 256x256) + Full Scorecard
    # -------------------------------------------------------------------------
    fig3 = plt.figure(figsize=(18.0, 10.8), dpi=200)
    gs3 = GridSpec(2, 4, figure=fig3, height_ratios=[1.0, 1.0],
                   hspace=0.30, wspace=0.26, left=0.04, right=0.97, top=0.91, bottom=0.105)

    # Top row: 4 Microstructure Layouts for Sec 3.7 Bifurcated Pipe (Gamma >= 70)
    bf_sq = bif_runs["square"]
    bf_hx = bif_runs["hex_global_eq_pitch"]
    _, sc_hx_bf, pitch_hx_bf = build_lattice_centers_and_scale("hex_global_eq_pitch", 16, 2.0, 2.0)

    ax_b1 = fig3.add_subplot(gs3[0, 0])
    draw_multiscale_design_on_ax(ax_b1, bf_sq["stage1"]["final"]["shape_params_6"], bf_sq["stage1"]["final"]["theta"], 16, 16, linewidth=0.32)
    a1_b = bf_sq["stage1"]["audit_150"]
    ax_b1.set_title(
        f"Square Stage-1 (main)\nJ={a1_b['true_J']:.2f}, Γ={a1_b['true_Gamma']:.1f}\nP90={a1_b['frob_p90_err_pct']:.2f}%, Fab={a1_b['printable_pct']:.1f}%",
        fontsize=8.6, fontweight="bold", pad=4,
    )

    ax_b2 = fig3.add_subplot(gs3[0, 1])
    draw_multiscale_design_on_ax(ax_b2, bf_sq["stage15"]["final"]["shape_params_6"], bf_sq["stage15"]["final"]["theta"], 16, 16, linewidth=0.32)
    a15_b = bf_sq["stage15"]["audit_150"]
    ax_b2.set_title(
        f"Flagship Square S1.5 (TR+Fab)\nJ={a15_b['true_J']:.2f}, Γ={a15_b['true_Gamma']:.1f}\nP90={a15_b['frob_p90_err_pct']:.2f}%, Fab={a15_b['printable_pct']:.1f}%",
        fontsize=8.6, fontweight="bold", pad=4,
    )

    ax_b3 = fig3.add_subplot(gs3[0, 2])
    draw_multiscale_design_on_ax(ax_b3, bf_sq["stage2"]["best_sp6"], bf_sq["stage2"]["best_theta"], 16, 16, linewidth=0.32)
    s2b_sq = bf_sq["stage2"]["best_eval"]
    ax_b3.set_title(
        f"Flagship Square S2 (TuRBO-1)\nJ_fs={s2b_sq['J_fs']:.1f} ({summary['sec3_7_bifurcated']['square']['stage2_delta_J_fs_pct']:+.1f}%)\n"
        f"Γ_fs={s2b_sq['Gamma_fs']:.1f}, Fab={100*s2b_sq['printable_frac']:.1f}%",
        fontsize=8.6, fontweight="bold", pad=4,
    )

    ax_b4 = fig3.add_subplot(gs3[0, 3])
    draw_hex_multiscale_design_on_ax(
        ax_b4, bf_hx["stage2"]["centers_xy"], bf_hx["stage2"]["best_sp6"], bf_hx["stage2"]["best_theta"],
        lx_dom=2.0, ly_dom=2.0, pitch=pitch_hx_bf, shape_scale_phys=sc_hx_bf,
        linewidth=0.32, show_voronoi_hex=True, voronoi_alpha=0.22,
    )
    s2b_hx = bf_hx["stage2"]["best_eval"]
    ax_b4.set_title(
        f"Flagship Hex Eq-Pitch S2 (TuRBO-1)\nJ_fs={s2b_hx['J_fs']:.1f} ({summary['sec3_7_bifurcated']['hex_global_eq_pitch']['stage2_delta_J_fs_pct']:+.1f}%)\n"
        f"Γ_fs={s2b_hx['Gamma_fs']:.1f}, Fab={100*s2b_hx['printable_frac']:.1f}%",
        fontsize=8.6, fontweight="bold", pad=4,
    )

    # Bottom row: 3 Explicit 256x256 Stokes Velocity Fields + 1 Sec 3.7 Progression Bar Chart
    ax_v1 = fig3.add_subplot(gs3[1, 0])
    plot_velocity_with_pins(
        ax_v1, bf_sq["stage2"]["base_eval"],
        f"256×256 Explicit: Square S1.5\nJ_fs={bf_sq['stage2']['base_eval']['J_fs']:.1f}, max|u|={bf_sq['stage2']['base_eval']['max_velocity']:.2f}",
        vmax=3.5,
    )
    ax_v2 = fig3.add_subplot(gs3[1, 1])
    plot_velocity_with_pins(
        ax_v2, bf_sq["stage2"]["best_eval"],
        f"256×256 Explicit: Square S2 TuRBO-1\nJ_fs={bf_sq['stage2']['best_eval']['J_fs']:.1f}, max|u|={bf_sq['stage2']['best_eval']['max_velocity']:.2f}",
        vmax=3.5,
    )
    ax_v3 = fig3.add_subplot(gs3[1, 2])
    im_b = plot_velocity_with_pins(
        ax_v3, bf_hx["stage2"]["best_eval"],
        f"256×256 Explicit: Hex Eq-Pitch S2\nJ_fs={bf_hx['stage2']['best_eval']['J_fs']:.1f}, max|u|={bf_hx['stage2']['best_eval']['max_velocity']:.2f}",
        vmax=3.5,
    )
    cbar_ax3 = fig3.add_axes([0.08, 0.042, 0.56, 0.016])
    cb3 = fig3.colorbar(im_b, cax=cbar_ax3, orientation="horizontal")
    cb3.set_label("Explicit Stokes Velocity |u|", fontsize=8.8, fontweight="bold")

    # Bottom-right Col 3: Sec 3.7 Printability & Surrogate Fidelity Comparison (Paper vs main vs Flagship)
    ax_sc = fig3.add_subplot(gs3[1, 3])
    sc_lbls = ["Paper\n2D VAE", "main\nSq S1", "Flagship\nSq S1.5", "Flagship\nSq S2", "Flagship\nHex S2"]
    sc_fab = [
        46.5,
        a1_b["printable_pct"],
        a15_b["printable_pct"],
        100.0 * s2b_sq["printable_frac"],
        100.0 * s2b_hx["printable_frac"],
    ]
    sc_gam = [
        57.48,  # Paper post-processed printable Gamma!
        a1_b["true_Gamma"],
        a15_b["true_Gamma"],
        s2b_sq["Gamma_fs"],
        s2b_hx["Gamma_fs"],
    ]
    xs = np.arange(5)
    b_sc = ax_sc.bar(xs, sc_fab, color=["#94a3b8", "#60a5fa", "#1d4ed8", "#059669", "#d97706"],
                     width=0.58, edgecolor="#1e293b", lw=0.8)
    for b, v, g in zip(b_sc, sc_fab, sc_gam):
        ax_sc.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.1f}%\n(Γ={g:.1f})",
                   ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax_sc.axhline(70.0, color="#dc2626", ls=":", lw=1.2, alpha=0.65)
    ax_sc.set_xticks(xs); ax_sc.set_xticklabels(sc_lbls, fontsize=7.6)
    ax_sc.set_ylim(0, 120)
    ax_sc.set_ylabel("Printable Cells ≥0.03 (%)", fontsize=8.6, fontweight="bold")
    ax_sc.set_title("Sec 3.7: Printable Yield & Effective Γ\n(Target Γ ≥ 70.0)", fontsize=9.2, fontweight="bold", pad=6)
    ax_sc.grid(axis="y", alpha=0.3, linestyle="--")

    fig3.suptitle(
        "TOMAS Paper Isothermal Benchmarks — Sec 3.7 Bifurcated Pipe (16×16, Γ≥70) & 256×256 Explicit Stokes",
        fontsize=13.5, fontweight="bold", y=0.975,
    )
    f3_path = os.path.join(fig_dir, "fig_flagship_tomas_sec37_bifurcated_and_summary.png")
    fig3.savefig(f3_path, dpi=200)
    plt.close(fig3)
    print(f"Saved 3 publication figures:\n  - {f1_path}\n  - {f2_path}\n  - {f3_path}", flush=True)


if __name__ == "__main__":
    main()
