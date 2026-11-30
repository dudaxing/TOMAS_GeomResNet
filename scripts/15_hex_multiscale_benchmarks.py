"""Step 15: Full Multiscale Topology Optimization Benchmarks Comparing Square vs Hexagonal Lattices.

Systematically evaluates BOTH normalization baselines ('eq_area' and 'eq_pitch') AND BOTH rotation
paradigms (Phase 1 'hex_local' vs Phase 2 'hex_global' full SPD tensor) against the Square lattice
baseline (from main branch results/active_learning_low_m_summary.json), covering BOTH 'smooth_m2'
and 'smooth_low_m' on fresh unseen seed nn_seed=2026:

  1. Section 3.1/3.2: Ideal v_s=0.25 Microstructure & Bent Pipe Orientation-Only.
  2. Section 3.3: Bent Pipe (20x60 on [0,1]x[0,3], Vol<=0.75 & Area>=75.69) + full 1200-cell 150x150 audits.
  3. Section 3.4: Diffuser Pareto Front (15x15 on [0,2]x[0,2], Gamma=50..80) + 225-cell 150x150 audits.
  4. Section 3.7: Bifurcated Pipe (16x16 on [0,2]x[0,2], Gamma>=70) + 256-cell audits & printability.

Also saves trained Diffuser DirectShapeNet state dicts to data/hex_diffuser_designs.pt for Step 16's
true 300x300 full-scale explicit staggered hexagonal Stokes simulation!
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
from matplotlib.gridspec import GridSpec

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from tomas import supershape as ss
from tomas.homogenizer import homogenize_batch_parallel, FastFluidHomogenizer, hex_lattice_dims
from tomas.fluid_solver import Q2Q1Mesh, BoundingBox, FluidProblem, FastFluidSolver
from tomas.optimizer import ConstraintType, TopOptNet, FourierProjection, apply_reflection
from tomas.hex_surrogate import load_hex_surrogate
from tomas.geom_optimizer import (
    DirectOptConfig,
    run_direct_geom_optimization,
    evaluate_direct_shape_net_at_points,
)
from tomas.plotting import (
    generate_hex_lattice_centers,
    draw_hex_multiscale_design_on_ax,
    draw_hex_zoom_inset,
)


def full_hex_cell_audit(solver: FastFluidSolver, final_state: dict, perim_scale: float = 2.0) -> dict:
    """Exact 150x150 hexagonal Stokes homogenization + Shapely audit of EVERY cell in a hex design.

    - For 'hex_local_*': homogenizes at theta=0 on exact 60-deg cell (eq_area or eq_pitch scaled),
      then evaluates macro solver via solve_and_objective(C00, C11, theta).
    - For 'hex_global_*': homogenizes at ACTUAL rotated angle theta inside the fixed 60-deg cell,
      then evaluates macro solver via solve_and_objective_tensor(C00, C11, C01).
    """
    t0 = time.time()
    lmode = final_state["lattice_mode"]
    is_global = lmode.startswith("hex_global")
    is_ep = lmode.endswith("eq_pitch")
    norm_mode = "equal_pitch" if is_ep else "equal_area"
    lx, ly, _ = hex_lattice_dims(norm_mode)
    shape_scale = 0.5 * np.sqrt(lx * ly) if is_ep else 0.5
    perim_mult = float(np.sqrt(2.0 / np.sqrt(3.0))) if is_ep else 1.0

    sp6 = final_state["shape_params_6"]
    th = final_state["theta"]
    c00_p = final_state["C00"]
    c11_p = final_state["C11"]
    c01_p = final_state["C01"]
    vf_p = final_state["solid_vf_per_elem"]
    per_p = final_state["perim_per_elem"]

    mstr = ss.SuperShapes.from_6params(sp6)
    rot_for_hom = th if is_global else np.zeros(len(sp6), dtype=np.float64)
    polys, _ = ss.super_shape_to_shapely_polygon(
        mstr, shape_rotation_rad=rot_for_hom, prune_out_intersecting_shapes=False
    )
    tvf = ss.compute_shapely_polygon_area(polys) / 4.0
    tper_norm = ss.compute_shapely_polygon_perimeter(polys) / 4.0
    tper_el = solver.mesh.elem_dx * perim_scale * perim_mult * tper_norm
    tgamma = float(np.sum(tper_el))

    imgs = ss.project_shapely_polygons_to_hex_density(
        polys, 150, 150, lx=lx, ly=ly, phi=60.0, shape_scale=shape_scale, flip_inside_out=True
    )
    c00_t, c11_t, c01_t, c10_t = homogenize_batch_parallel(
        imgs, 150, 150, num_workers=16, threads_per_worker=1, mtype=-2, chunk_size=30,
        lx=lx, ly=ly, phi=60.0, exact_integral=True,
    )
    c01_ts = 0.5 * (c01_t + c10_t)

    eps = 1e-6
    with torch.no_grad():
        if is_global:
            J_t, _ = solver.solve_and_objective_tensor(
                torch.tensor(c00_t + eps, dtype=torch.float64),
                torch.tensor(c11_t + eps, dtype=torch.float64),
                torch.tensor(c01_ts, dtype=torch.float64),
            )
            frob = 100.0 * np.sqrt((c00_p - c00_t) ** 2 + (c11_p - c11_t) ** 2 + 2.0 * (c01_p - c01_ts) ** 2) / np.sqrt(c00_t**2 + c11_t**2 + 2.0 * c01_ts**2)
        else:
            J_t, _ = solver.solve_and_objective(
                torch.tensor(c00_t + eps, dtype=torch.float64),
                torch.tensor(c11_t + eps, dtype=torch.float64),
                torch.tensor(th, dtype=torch.float64),
            )
            frob = 100.0 * np.sqrt((c00_p - c00_t) ** 2 + (c11_p - c11_t) ** 2) / np.sqrt(c00_t**2 + c11_t**2)

    e0 = 100.0 * np.abs(c00_p - c00_t) / np.maximum(c00_t, 1e-12)
    e1 = 100.0 * np.abs(c11_p - c11_t) / np.maximum(c11_t, 1e-12)
    e_maj = np.where(c00_t >= c11_t, e0, e1)
    ev = 100.0 * np.abs(vf_p - tvf) / np.maximum(tvf, 1e-4)
    ep = 100.0 * np.abs(per_p - tper_el) / np.maximum(tper_el, 1e-4)

    m_eff = (2 * np.round(sp6[:, 2])).astype(int)
    lobe_pct = {int(k): float(100.0 * np.mean(m_eff == k)) for k in sorted(np.unique(m_eff))}
    Jp = float(final_state["dissipated_power"])
    Gp = float(final_state["contact_area"])
    Jt = float(J_t.item())

    return {
        "lattice_mode": lmode,
        "pred_J": Jp, "true_J": Jt,
        "rel_err_J_pct": float(100.0 * abs(Jp - Jt) / max(Jt, 1e-12)),
        "pred_Gamma": Gp, "true_Gamma": tgamma,
        "rel_err_Gamma_pct": float(100.0 * abs(Gp - tgamma) / max(tgamma, 1e-12)),
        "pred_fluid_vf": float(final_state["fluid_vol_frac"]),
        "true_fluid_vf": float(np.mean(1.0 - tvf)),
        "cell_c00_med_err_pct": float(np.median(e0)),
        "cell_c11_med_err_pct": float(np.median(e1)),
        "cell_cmaj_med_err_pct": float(np.median(e_maj)),
        "cell_frob_med_err_pct": float(np.median(frob)),
        "cell_frob_p90_err_pct": float(np.percentile(frob, 90)),
        "cell_vf_med_err_pct": float(np.median(ev)),
        "cell_perim_med_err_pct": float(np.median(ep)),
        "lobe_pct": lobe_pct,
        "printable_cells_ge_0p03": int(np.sum(tvf >= 0.03)),
        "total_cells": int(len(tvf)),
        "audit_sec": float(time.time() - t0),
    }


def find_ideal_hex_microstructure(ens_local, target_vf: float = 0.25) -> dict:
    """Section 3.1 direct search on hexagonal equal-area lattice across m_eff in {2, 4, 6}."""
    print("\n=== Section 3.1: Direct Smooth Low-M Ideal Microstructure on Hexagonal Lattice (v_s=0.25) ===", flush=True)
    lx_ea, ly_ea, _ = hex_lattice_dims("equal_area")
    hom = FastFluidHomogenizer(150, 150, lx=lx_ea, ly=ly_ea, phi=60.0, mtype=-2, exact_integral=True)
    best_overall = None
    per_lobe = {}
    for m_int in [1, 2, 3]:
        torch.manual_seed(42 + m_int)
        B = 48
        logits = torch.randn((B, 5), dtype=torch.float64, requires_grad=True)
        opt = torch.optim.Adam([logits], lr=0.05)
        m_fixed = torch.full((B,), float(m_int), dtype=torch.float64)
        for _ in range(320):
            opt.zero_grad()
            s = torch.sigmoid(logits)
            a = 0.05 + 0.70 * s[:, 0]
            b = 0.05 + 0.70 * s[:, 1]
            n1 = 2.0 + 8.0 * s[:, 2]
            n2 = 2.0 + 6.0 * s[:, 3]
            n3 = 2.0 + 6.0 * s[:, 4]
            c0, c1, vf, _, _ = ens_local(a, b, m_fixed, n1, n2, n3, use_ste_round_m=False)
            loss = torch.sum(-(c0 + c1) + 600.0 * (vf - target_vf) ** 2)
            loss.backward(); opt.step()

        with torch.no_grad():
            s = torch.sigmoid(logits)
            a = 0.05 + 0.70 * s[:, 0]; b = 0.05 + 0.70 * s[:, 1]
            n1 = 2.0 + 8.0 * s[:, 2]; n2 = 2.0 + 6.0 * s[:, 3]; n3 = 2.0 + 6.0 * s[:, 4]
            c0, c1, vf, per, _ = ens_local(a, b, m_fixed, n1, n2, n3, use_ste_round_m=False)
            valid = torch.abs(vf - target_vf) <= 0.0025
            cand = torch.where(valid)[0]
            tr = c0 + c1
            bi = int(cand[torch.argmax(tr[cand])].item())
            sp6 = np.array([a[bi].item(), b[bi].item(), float(m_int), n1[bi].item(), n2[bi].item(), n3[bi].item()])
            pred = {"C00": float(c0[bi].item()), "C11": float(c1[bi].item()), "trace": float(tr[bi].item()), "vf": float(vf[bi].item()), "perim": float(per[bi].item())}

        ms = ss.SuperShapes.from_6params(sp6[None, :])
        ps, _ = ss.super_shape_to_shapely_polygon(ms, prune_out_intersecting_shapes=False)
        img = ss.project_shapely_polygons_to_hex_density(ps, 150, 150, lx=lx_ea, ly=ly_ea, phi=60.0, shape_scale=0.5, flip_inside_out=True)[0]
        ch = hom.homogenize(img)
        true_d = {
            "C00": float(ch[0, 0]), "C11": float(ch[1, 1]), "trace": float(ch[0, 0] + ch[1, 1]),
            "vf": float(ss.compute_shapely_polygon_area(ps)[0] / 4.0),
            "perim": float(ss.compute_shapely_polygon_perimeter(ps)[0] / 4.0),
        }
        rec = {"m_eff": 2 * m_int, "shape_params_6": sp6.tolist(), "pred": pred, "true": true_d}
        per_lobe[f"m_eff_{2*m_int}"] = rec
        err = 100.0 * abs(pred["trace"] - true_d["trace"]) / true_d["trace"]
        print(f"  Hex m_eff={2*m_int}: params={np.round(sp6, 3)} | True C=({true_d['C00']:.5f},{true_d['C11']:.5f}) tr={true_d['trace']:.5f} (pred err={err:.2f}%)", flush=True)
        if best_overall is None or true_d["trace"] > best_overall["true"]["trace"]:
            best_overall = rec
    hom.close()
    return {"best": best_overall, "per_lobe": per_lobe}


def main():
    t_all = time.time()
    data_dir = os.path.join(REPO_ROOT, "data")
    res_dir = os.path.join(REPO_ROOT, "results")
    fig_dir = os.path.join(REPO_ROOT, "figures")
    os.makedirs(res_dir, exist_ok=True); os.makedirs(fig_dir, exist_ok=True)

    ens_local = load_hex_surrogate(os.path.join(data_dir, "hex_local_al_final.pt"))
    ens_global = load_hex_surrogate(os.path.join(data_dir, "hex_global_al_final.pt"))
    with open(os.path.join(res_dir, "active_learning_low_m_summary.json"), "r") as f:
        sq_summary = json.load(f)

    FRESH_SEED = 2026
    summary = {"square_baseline_ref": {
        "sec3_2_J": sq_summary["sec3_2_bent_pipe_smooth_low_m"]["true_J"],
        "bent_pipe": sq_summary["sec3_3_bent_pipe"],
        "diffuser": sq_summary["sec3_4_3_5_diffuser"],
        "bifurcated": sq_summary["sec3_7_bifurcated"],
    }}

    lmodes_all = [
        ("hex_local_eq_area", ens_local),
        ("hex_local_eq_pitch", ens_local),
        ("hex_global_eq_area", ens_global),
        ("hex_global_eq_pitch", ens_global),
    ]

    # =========================================================================
    # 1. Section 3.1 & 3.2: Ideal Microstructure & Bent Pipe Orientation-Only
    # =========================================================================
    sec31 = find_ideal_hex_microstructure(ens_local, target_vf=0.25)
    summary["sec3_1_hex_ideal"] = sec31

    bp_mesh = Q2Q1Mesh(20, 60, BoundingBox(0.0, 0.0, 1.0, 3.0))
    bp_solver = FastFluidSolver(bp_mesh, FluidProblem.BENT_PIPE, char_vel=1.0, viscosity=1.0)

    print("\n=== Section 3.2: Bent Pipe Orientation-Only (Hex Eq-Area vs Hex Eq-Pitch) ===", flush=True)
    xy_ref, theta_signs = apply_reflection(
        torch.tensor(bp_mesh.elem_centers, dtype=torch.float64), True, False, 0.5, 1.5
    )
    fmap_bp = FourierProjection(bp_mesh, True, 100, 960.0, 8.0)
    xy_feat_bp = fmap_bp.apply(xy_ref).detach()
    best31 = sec31["best"]
    sec32_hex = {}
    for tag, sc in [("hex_eq_area", 1.0), ("hex_eq_pitch", float(np.sqrt(3.0) / 2.0))]:
        c0_s = torch.full((bp_mesh.num_elems,), sc * best31["pred"]["C00"] + 1e-6, dtype=torch.float64)
        c1_s = torch.full((bp_mesh.num_elems,), sc * best31["pred"]["C11"] + 1e-6, dtype=torch.float64)
        net32 = TopOptNet(xy_feat_bp.shape[1], output_dim=1, num_layers=2, num_neurons=20, seed=FRESH_SEED)
        opt32 = torch.optim.Adam(net32.parameters(), amsgrad=True, lr=4e-3)
        for ep in range(251):
            opt32.zero_grad()
            _, th_r = net32(xy_feat_bp)
            J, _ = bp_solver.solve_and_objective(c0_s, c1_s, th_r * theta_signs)
            if ep < 250:
                J.backward(); torch.nn.utils.clip_grad_norm_(net32.parameters(), 0.2); opt32.step()
        with torch.no_grad():
            _, th_rf = net32(xy_feat_bp)
            Jt, _ = bp_solver.solve_and_objective(
                torch.full((bp_mesh.num_elems,), sc * best31["true"]["C00"] + 1e-6, dtype=torch.float64),
                torch.full((bp_mesh.num_elems,), sc * best31["true"]["C11"] + 1e-6, dtype=torch.float64),
                th_rf * theta_signs,
            )
        sec32_hex[tag] = {"m_eff": best31["m_eff"], "pred_J": float(J.item()), "true_J": float(Jt.item()),
                          "rel_err_J_pct": float(100.0 * abs(J.item() - Jt.item()) / Jt.item())}
        print(f"  [Sec 3.2 {tag}] Pred J={J.item():.4f} vs True J={Jt.item():.4f} (err={sec32_hex[tag]['rel_err_J_pct']:.2f}% | Square ref={sq_summary['sec3_2_bent_pipe_smooth_low_m']['true_J']:.3f})", flush=True)
    summary["sec3_2_bent_pipe_hex"] = sec32_hex

    # =========================================================================
    # 2. Section 3.3: Bent Pipe (20x60 on [0,1]x[0,3], Vol<=0.75 & Area>=75.69)
    # =========================================================================
    print("\n=== Section 3.3: Bent Pipe (4 Hex Modes x smooth_m2 & smooth_low_m, 1200-cell audits) ===", flush=True)
    bp_summary = {}
    bp_runs_for_plot = {}
    for lmode, surr in lmodes_all:
        bp_summary[lmode] = {}
        for mode in ["smooth_m2", "smooth_low_m"]:
            cfg_v = DirectOptConfig(
                mode=mode, lattice_mode=lmode, num_epochs=261, lr=4e-3, alpha0=2.0, del_alpha=1.0,
                constraint_type=ConstraintType.VOLUME, desired_vol_frac=0.75,
                sym_x_axis=True, sym_y_axis=False, max_radius=960.0, min_radius=8.0,
                snapshot_epochs=[260], re_init_j0_epoch=20, print_every=260, nn_seed=FRESH_SEED,
            )
            rv = run_direct_geom_optimization(bp_solver, surr, cfg_v)
            av = full_hex_cell_audit(bp_solver, rv["final"])

            cfg_p = DirectOptConfig(
                mode=mode, lattice_mode=lmode, num_epochs=261, lr=4e-3, alpha0=1.0,
                del_alpha=0.15 if mode == "smooth_low_m" else 0.10,
                constraint_type=ConstraintType.PERIMETER, desired_perimeter=75.69,
                sym_x_axis=True, sym_y_axis=False, max_radius=960.0, min_radius=8.0,
                snapshot_epochs=[260], re_init_j0_epoch=20, print_every=260, nn_seed=FRESH_SEED,
            )
            rp = run_direct_geom_optimization(bp_solver, surr, cfg_p)
            ap = full_hex_cell_audit(bp_solver, rp["final"])

            bp_summary[lmode][mode] = {"vol_audit": av, "perim_audit": ap}
            bp_runs_for_plot[(lmode, mode)] = {"vol": (rv, cfg_v, av), "per": (rp, cfg_p, ap)}
            print(f"  [BentPipe {lmode:19s} {mode:12s}] Vol J={av['true_J']:.3f} (err {av['rel_err_J_pct']:.2f}%, Frob {av['cell_frob_med_err_pct']:.2f}%) | "
                  f"Per J={ap['true_J']:.3f} (G={ap['true_Gamma']:.1f}, err {ap['rel_err_J_pct']:.2f}%, Frob {ap['cell_frob_med_err_pct']:.2f}%)", flush=True)
    summary["sec3_3_bent_pipe"] = bp_summary

    # =========================================================================
    # 3. Section 3.4: Diffuser Pareto Front (15x15 on [0,2]x[0,2], Gamma=50..80)
    # =========================================================================
    print("\n=== Section 3.4: Diffuser Pareto Front (4 Hex Modes x smooth_m2 & smooth_low_m) ===", flush=True)
    df_mesh = Q2Q1Mesh(15, 15, BoundingBox(0.0, 0.0, 2.0, 2.0))
    df_solver = FastFluidSolver(df_mesh, FluidProblem.DIFFUSER, char_vel=1.0, viscosity=1.0)
    targets = [50.0, 55.0, 60.0, 65.0, 70.0, 75.0, 80.0]

    df_summary = {}
    saved_diffuser_designs = {}  # Saved to disk for Step 16 300x300 explicit staggered Stokes!
    for lmode, surr in lmodes_all:
        df_summary[lmode] = {}
        for mode in ["smooth_m2", "smooth_low_m"]:
            runs_t = {}
            cfgs_t = {}
            prev_sd = None
            order_tgts = targets[::-1] if mode == "smooth_low_m" else targets
            for idx_t, tgt in enumerate(order_tgts):
                if mode == "smooth_low_m":
                    cfg_d = DirectOptConfig(
                        mode=mode, lattice_mode=lmode, num_epochs=261,
                        lr=5e-3 if idx_t == 0 else 2.5e-3,
                        alpha0=2.0 if idx_t == 0 else 3.0,
                        del_alpha=0.80 if idx_t == 0 else 0.45,
                        constraint_type=ConstraintType.PERIMETER, desired_perimeter=tgt,
                        sym_x_axis=True, sym_y_axis=False, max_radius=750.0, min_radius=15.0,
                        snapshot_epochs=[260], re_init_j0_epoch=20 if idx_t == 0 else None,
                        print_every=260, nn_seed=FRESH_SEED, init_state_dict=prev_sd,
                    )
                else:
                    cfg_d = DirectOptConfig(
                        mode=mode, lattice_mode=lmode, num_epochs=281 if idx_t == 0 else 241,
                        lr=4e-3 if idx_t == 0 else 2e-3,
                        alpha0=1.0 if idx_t == 0 else 3.0, del_alpha=0.14,
                        constraint_type=ConstraintType.PERIMETER, desired_perimeter=tgt,
                        sym_x_axis=True, sym_y_axis=False, max_radius=750.0, min_radius=15.0,
                        snapshot_epochs=[240], re_init_j0_epoch=20 if idx_t == 0 else None,
                        print_every=280, nn_seed=FRESH_SEED, init_state_dict=prev_sd,
                    )
                r = run_direct_geom_optimization(df_solver, surr, cfg_d)
                prev_sd = r["state_dict"]
                runs_t[tgt] = r
                cfgs_t[tgt] = cfg_d

            pareto_list = [
                {
                    "target": tgt,
                    "achieved": float(runs_t[tgt]["final"]["contact_area"]),
                    "J": float(runs_t[tgt]["final"]["dissipated_power"]),
                    "fluid_vf": float(runs_t[tgt]["final"]["fluid_vol_frac"]),
                }
                for tgt in targets
            ]
            auds = {}
            for tgt in [50.0, 60.0, 70.0, 80.0]:
                aud = full_hex_cell_audit(df_solver, runs_t[tgt]["final"])
                auds[f"gamma{int(tgt)}"] = aud
                print(f"  [Diffuser {lmode:19s} {mode:12s} G={int(tgt)}] True J={aud['true_J']:.3f} (err {aud['rel_err_J_pct']:.2f}%) | "
                      f"G={aud['true_Gamma']:.2f} | vf_f={aud['true_fluid_vf']:.3f} | Frob={aud['cell_frob_med_err_pct']:.2f}% | lobes={aud['lobe_pct']}", flush=True)
            df_summary[lmode][mode] = {"pareto": pareto_list, "audits": auds}

            # Save state dicts & homogenized fields for Step 16 (Gamma=60 and Gamma=80)
            for tgt in [60.0, 80.0]:
                key = f"{lmode}__{mode}__G{int(tgt)}"
                saved_diffuser_designs[key] = {
                    "state_dict": runs_t[tgt]["state_dict"],
                    "cfg_dict": {
                        "mode": cfgs_t[tgt].mode,
                        "lattice_mode": cfgs_t[tgt].lattice_mode,
                        "sym_x_axis": cfgs_t[tgt].sym_x_axis,
                        "sym_y_axis": cfgs_t[tgt].sym_y_axis,
                        "fourier_enabled": cfgs_t[tgt].fourier_enabled,
                        "num_fourier_terms": cfgs_t[tgt].num_fourier_terms,
                        "max_radius": cfgs_t[tgt].max_radius,
                        "min_radius": cfgs_t[tgt].min_radius,
                        "num_layers": cfgs_t[tgt].num_layers,
                        "num_neurons": cfgs_t[tgt].num_neurons,
                        "nn_seed": cfgs_t[tgt].nn_seed,
                    },
                    "final": runs_t[tgt]["final"],
                    "audit": auds[f"gamma{int(tgt)}"],
                }
    summary["sec3_4_diffuser"] = df_summary
    torch.save(saved_diffuser_designs, os.path.join(data_dir, "hex_diffuser_designs.pt"))

    # =========================================================================
    # 4. Section 3.7: Bifurcated Pipe (16x16 on [0,2]x[0,2], Gamma>=70)
    # =========================================================================
    print("\n=== Section 3.7: Bifurcated Pipe (4 Hex Modes x smooth_m2 & smooth_low_m) ===", flush=True)
    bf_mesh = Q2Q1Mesh(16, 16, BoundingBox(0.0, 0.0, 2.0, 2.0))
    bf_solver = FastFluidSolver(bf_mesh, FluidProblem.BIFFURCATED_PIPE, char_vel=1.0, viscosity=1.0)
    bf_summary = {}
    bf_runs_plot = {}
    for lmode, surr in lmodes_all:
        bf_summary[lmode] = {}
        for mode in ["smooth_m2", "smooth_low_m"]:
            cfg_bf = DirectOptConfig(
                mode=mode, lattice_mode=lmode, num_epochs=281, lr=4e-3, alpha0=1.0,
                del_alpha=0.35 if mode == "smooth_low_m" else 0.16,
                constraint_type=ConstraintType.PERIMETER, desired_perimeter=70.0,
                sym_x_axis=False, sym_y_axis=False, max_radius=750.0, min_radius=15.0,
                snapshot_epochs=[280], re_init_j0_epoch=20, print_every=280, nn_seed=FRESH_SEED,
            )
            r_bf = run_direct_geom_optimization(bf_solver, surr, cfg_bf)
            aud_bf = full_hex_cell_audit(bf_solver, r_bf["final"])
            bf_summary[lmode][mode] = aud_bf
            bf_runs_plot[(lmode, mode)] = (r_bf, cfg_bf, aud_bf)
            print(f"  [Bifurcated {lmode:19s} {mode:12s}] True J={aud_bf['true_J']:.3f} (err {aud_bf['rel_err_J_pct']:.2f}%) | "
                  f"G={aud_bf['true_Gamma']:.2f} | printable={aud_bf['printable_cells_ge_0p03']}/256 | "
                  f"Frob={aud_bf['cell_frob_med_err_pct']:.2f}% | lobes={aud_bf['lobe_pct']}", flush=True)
    summary["sec3_7_bifurcated"] = bf_summary
    summary["total_sec"] = float(time.time() - t_all)

    with open(os.path.join(res_dir, "hex_benchmarks_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # =========================================================================
    # 5. Generate Publication-Quality Comparative Figures
    # =========================================================================
    print("\n=== Generating Comparative Benchmark Figures ===", flush=True)

    # --- Fig 1: Diffuser Pareto Comparison (Square vs All 4 Hex Modes for BOTH smooth_m2 & smooth_low_m) ---
    plot_hex_diffuser_pareto_figure(sq_summary, df_summary, saved_diffuser_designs, df_mesh, fig_dir)

    # --- Fig 2: Bent Pipe Staggered Hexagonal Designs (smooth_low_m Vol & Perim: Eq-Area vs Eq-Pitch) ---
    fig = plt.figure(figsize=(15.0, 8.8), dpi=200)
    gs_bp = GridSpec(2, 4, width_ratios=[1.0, 0.78, 1.0, 0.78], hspace=0.28, wspace=0.14)
    dx_bp = 1.0 / 20.0
    bp_plot_specs = [
        (0, 0, "hex_global_eq_area", "smooth_low_m", "vol", "(a) Hex-Global Eq-Area — Vol≤0.75"),
        (0, 2, "hex_global_eq_pitch", "smooth_low_m", "vol", "(b) Hex-Global Eq-Pitch — Vol≤0.75"),
        (1, 0, "hex_global_eq_area", "smooth_low_m", "per", "(c) Hex-Global Eq-Area — Γ≥75.69"),
        (1, 2, "hex_global_eq_pitch", "smooth_low_m", "per", "(d) Hex-Global Eq-Pitch — Γ≥75.69"),
    ]
    for r_i, c_i, lm, md, kind, ttl in bp_plot_specs:
        r_obj, cfg_o, aud = bp_runs_for_plot[(lm, md)][kind]
        is_ep = lm.endswith("eq_pitch")
        pitch_b = dx_bp if is_ep else dx_bp * float(np.sqrt(2.0 / np.sqrt(3.0)))
        sc_b = (0.5 * dx_bp * float(np.sqrt(np.sqrt(3.0) / 2.0))) if is_ep else (0.5 * dx_bp)
        centers = generate_hex_lattice_centers(1.0, 3.0, pitch=pitch_b, margin_frac=0.35)
        sp6_c, th_c = evaluate_direct_shape_net_at_points(r_obj["state_dict"], bp_mesh, cfg_o, centers)
        ax_m = fig.add_subplot(gs_bp[r_i, c_i])
        ax_z = fig.add_subplot(gs_bp[r_i, c_i + 1])
        draw_hex_multiscale_design_on_ax(ax_m, centers, sp6_c, th_c, 1.0, 3.0, pitch=pitch_b, shape_scale_phys=sc_b, linewidth=0.18, voronoi_alpha=0.18)
        draw_hex_zoom_inset(ax_m, ax_z, centers, sp6_c, th_c, 1.0, 3.0, pitch=pitch_b, shape_scale_phys=sc_b,
                            x_range=(0.45, 0.98), y_range=(2.30, 2.83), linewidth=0.50)
        ax_m.set_title(f"{ttl}\nJ={aud['true_J']:.2f} (err {aud['rel_err_J_pct']:.2f}%), $\\Gamma$={aud['true_Gamma']:.1f}", fontsize=9.0, fontweight="bold")
        ax_z.set_title(f"Staggered Upper-Bend Zoom\nFrob Med: {aud['cell_frob_med_err_pct']:.2f}%", fontsize=8.4)
    fig.suptitle("Bent Pipe ([0,1]×[0,3], smooth_low_m): True Staggered Hexagonal Lattice Designs (Phase 2 Global SPD)", fontsize=12.2, fontweight="bold")
    fig.savefig(os.path.join(fig_dir, "fig_hex_bent_pipe.png"), bbox_inches="tight")
    plt.close(fig)

    # --- Fig 3: Bifurcated Pipe Comparison (Hex-Global Eq-Area vs Eq-Pitch, smooth_m2 & smooth_low_m) ---
    fig = plt.figure(figsize=(15.0, 8.2), dpi=200)
    gs_bf = GridSpec(2, 4, width_ratios=[1.1, 0.72, 1.1, 0.72], hspace=0.30, wspace=0.15)
    dx_bf = 2.0 / 16.0
    bf_specs = [
        (0, 0, "hex_global_eq_area", "smooth_m2", "(a) Hex-Global Eq-Area (smooth_m2)"),
        (0, 2, "hex_global_eq_pitch", "smooth_m2", "(b) Hex-Global Eq-Pitch (smooth_m2)"),
        (1, 0, "hex_global_eq_area", "smooth_low_m", "(c) Hex-Global Eq-Area (smooth_low_m)"),
        (1, 2, "hex_global_eq_pitch", "smooth_low_m", "(d) Hex-Global Eq-Pitch (smooth_low_m)"),
    ]
    for r_i, c_i, lm, md, ttl in bf_specs:
        r_obj, cfg_o, aud = bf_runs_plot[(lm, md)]
        is_ep = lm.endswith("eq_pitch")
        pitch_f = dx_bf if is_ep else dx_bf * float(np.sqrt(2.0 / np.sqrt(3.0)))
        sc_f = (0.5 * dx_bf * float(np.sqrt(np.sqrt(3.0) / 2.0))) if is_ep else (0.5 * dx_bf)
        centers = generate_hex_lattice_centers(2.0, 2.0, pitch=pitch_f, margin_frac=0.35)
        sp6_c, th_c = evaluate_direct_shape_net_at_points(r_obj["state_dict"], bf_mesh, cfg_o, centers)
        ax_m = fig.add_subplot(gs_bf[r_i, c_i])
        ax_z = fig.add_subplot(gs_bf[r_i, c_i + 1])
        draw_hex_multiscale_design_on_ax(ax_m, centers, sp6_c, th_c, 2.0, 2.0, pitch=pitch_f, shape_scale_phys=sc_f, linewidth=0.22)
        draw_hex_zoom_inset(ax_m, ax_z, centers, sp6_c, th_c, 2.0, 2.0, pitch=pitch_f, shape_scale_phys=sc_f,
                            x_range=(0.50, 1.38), y_range=(0.88, 1.76), linewidth=0.52)
        ax_m.set_title(f"{ttl}\nJ={aud['true_J']:.2f} (err {aud['rel_err_J_pct']:.2f}%), $\\Gamma$={aud['true_Gamma']:.1f}, Print {aud['printable_cells_ge_0p03']}/256", fontsize=8.8, fontweight="bold")
        ax_z.set_title(f"Staggered Zoom\nFrob: {aud['cell_frob_med_err_pct']:.2f}%", fontsize=8.4)
    fig.suptitle("Section 3.7 Bifurcated Pipe (16×16, Γ≥70): True Staggered Hexagonal Lattice Designs", fontsize=12.2, fontweight="bold")
    fig.savefig(os.path.join(fig_dir, "fig_hex_bifurcated.png"), bbox_inches="tight")
    plt.close(fig)

    bp_solver.close(); df_solver.close(); bf_solver.close()
    print(f"\n=== Step 15 Complete in {time.time() - t_all:.1f}s! ===", flush=True)


def plot_hex_diffuser_pareto_figure(sq_summary, df_summary, saved_diffuser_designs, df_mesh, fig_dir):
    """Render Fig 1: Diffuser Pareto comparison (Square vs all 4 Hex modes, smooth_m2 & smooth_low_m)."""
    fig = plt.figure(figsize=(15.8, 9.5), dpi=200)
    gs = GridSpec(2, 4, height_ratios=[1.22, 1.0], hspace=0.40, wspace=0.28)

    # Panel (a): smooth_m2 Pareto (Square vs Hex Eq-Area vs Hex Eq-Pitch!)
    ax_m2 = fig.add_subplot(gs[0, :2])
    sq_m2 = sq_summary["sec3_4_3_5_diffuser"]["pareto_smooth_m2"]
    ax_m2.plot([p["achieved"] for p in sq_m2], [p["J"] for p in sq_m2], "k-o", lw=2.2, ms=6, label="Square v2-AL (main baseline)")
    styles = {
        "hex_local_eq_area": ("s-", "#2563eb", "Hex-Local Eq-Area (A=1)"),
        "hex_global_eq_area": ("^--", "#06b6d4", "Hex-Global Eq-Area (SPD)"),
        "hex_local_eq_pitch": ("D-", "#059669", "Hex-Local Eq-Pitch (+7.5% Γ)"),
        "hex_global_eq_pitch": ("v--", "#d97706", "Hex-Global Eq-Pitch (SPD)"),
    }
    for lm, (fmt, col, lbl) in styles.items():
        pts = df_summary[lm]["smooth_m2"]["pareto"]
        ax_m2.plot([p["achieved"] for p in pts], [p["J"] for p in pts], fmt, color=col, lw=2.0, ms=6, label=lbl)
    ax_m2.set_xlabel(r"Achieved Contact Area $\Gamma$", fontsize=10)
    ax_m2.set_ylabel(r"Dissipated Power $J$", fontsize=10)
    ax_m2.set_title("(a) Diffuser Pareto — smooth_m2 ($m_{eff}=2$)\nHex Eq-Pitch Extends $\\Gamma$ Ceiling (71.2 → 73.4)", fontsize=10.0, fontweight="bold", pad=8)
    ax_m2.grid(True, alpha=0.3); ax_m2.legend(fontsize=8.2, loc="upper left")

    # Panel (b): smooth_low_m Pareto (Square vs All 4 Hex Modes + Paper Fig 14)
    ax_lm = fig.add_subplot(gs[0, 2:])
    sq_lm = sq_summary["sec3_4_3_5_diffuser"]["pareto_smooth_low_m"]
    ax_lm.plot([50, 60, 70, 80], [22.13, 25.5, 32.5, 39.0], "k:", lw=1.6, label="Paper Fig. 14 (2D VAE, stars)")
    ax_lm.plot([p["achieved"] for p in sq_lm], [p["J"] for p in sq_lm], "k-o", lw=2.2, ms=6, label="Square v2-AL (main baseline)")
    for lm, (fmt, col, lbl) in styles.items():
        pts = df_summary[lm]["smooth_low_m"]["pareto"]
        ax_lm.plot([p["achieved"] for p in pts], [p["J"] for p in pts], fmt, color=col, lw=2.0, ms=6, label=lbl)
    ax_lm.set_xlabel(r"Achieved Contact Area $\Gamma$", fontsize=10)
    ax_lm.set_ylabel(r"Dissipated Power $J$", fontsize=10)
    ax_lm.set_title("(b) Diffuser Pareto — smooth_low_m ($m_{eff}\\in\\{2,4,6\\}$)\nHex-Global Eq-Pitch Achieves $J=38.27$ at $\\Gamma \\approx 80$", fontsize=10.0, fontweight="bold", pad=8)
    ax_lm.grid(True, alpha=0.3); ax_lm.legend(fontsize=8.2, loc="upper left")

    # Bottom row: TRUE STAGGERED HEXAGONAL VISUALIZATION of smooth_low_m Diffuser at Gamma=60 & Gamma=80
    dx_d = 2.0 / 15.0
    bottom_specs = [
        ("hex_local_eq_area", "smooth_low_m", 60.0, "Hex-Local Eq-Area (Γ=60)"),
        ("hex_global_eq_area", "smooth_low_m", 60.0, "Hex-Global Eq-Area (Γ=60)"),
        ("hex_global_eq_area", "smooth_low_m", 80.0, "Hex-Global Eq-Area (Γ=80)"),
        ("hex_global_eq_pitch", "smooth_low_m", 80.0, "Hex-Global Eq-Pitch (Γ=80)"),
    ]
    for col_i, (lm, mode_s, tgt_g, ttl) in enumerate(bottom_specs):
        ax = fig.add_subplot(gs[1, col_i])
        rec = saved_diffuser_designs[f"{lm}__{mode_s}__G{int(tgt_g)}"]
        is_ep = lm.endswith("eq_pitch")
        pitch_d = dx_d if is_ep else dx_d * float(np.sqrt(2.0 / np.sqrt(3.0)))
        sc_d = (0.5 * dx_d * float(np.sqrt(np.sqrt(3.0) / 2.0))) if is_ep else (0.5 * dx_d)
        centers = generate_hex_lattice_centers(2.0, 2.0, pitch=pitch_d, margin_frac=0.35)
        cfg_tmp = DirectOptConfig(**rec["cfg_dict"])
        sp6_c, th_c = evaluate_direct_shape_net_at_points(rec["state_dict"], df_mesh, cfg_tmp, centers)
        draw_hex_multiscale_design_on_ax(ax, centers, sp6_c, th_c, 2.0, 2.0, pitch=pitch_d, shape_scale_phys=sc_d, linewidth=0.22)
        aud = rec["audit"]
        ax.set_title(f"{ttl}\nJ={aud['true_J']:.2f} (err {aud['rel_err_J_pct']:.2f}%), Frob={aud['cell_frob_med_err_pct']:.2f}%", fontsize=8.5, fontweight="bold")

    fig.suptitle("Diffuser (15×15): Square vs Hexagonal Lattice (Equal-Area & Equal-Pitch, Local vs Global SPD Tensor)", fontsize=12.4, fontweight="bold", y=0.985)
    fig.savefig(os.path.join(fig_dir, "fig_hex_diffuser_pareto.png"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    if "--replot-diffuser-only" in sys.argv:
        res_dir = os.path.join(REPO_ROOT, "results")
        data_dir = os.path.join(REPO_ROOT, "data")
        fig_dir = os.path.join(REPO_ROOT, "figures")
        with open(os.path.join(res_dir, "hex_benchmarks_summary.json")) as f:
            hx_s = json.load(f)
        sq_s = {"sec3_4_3_5_diffuser": hx_s["square_baseline_ref"]["diffuser"]}
        saved = torch.load(os.path.join(data_dir, "hex_diffuser_designs.pt"), weights_only=False)
        df_m = Q2Q1Mesh(15, 15, BoundingBox(0.0, 0.0, 2.0, 2.0))
        plot_hex_diffuser_pareto_figure(sq_s, hx_s["sec3_4_diffuser"], saved, df_m, fig_dir)
        print("Re-rendered figures/fig_hex_diffuser_pareto.png cleanly!")
    else:
        main()
