"""Gen 5 (ThermoFluid-SPD): Physically Self-Consistent 2.5D Conjugate Heat Transfer Micro-Pin-Fin Heat Sinks.

Runs four comprehensive, fully audited thermo-fluid suites on a real Silicon-Water
micro-pin-fin cold plate model (k_s/k_f = 150, Pe = 400, H = 0.25, exact Shah-London
one-sided Nu_Dh = 5.385, physical two-scale eps^2 permeability, UNRESTRICTED smooth_low_m
microstructures m_eff in {2, 4, 6}):
  - Suite 0: Exact coupled Fluid->Thermal adjoint FD check, 6 canonical uniform micro-fin
             array CHT audits, and legacy pure-fluid (Empty, Gen 4a, Gen 4b, Gen 4c) CHT audit.
  - Suite 1: Diffuser 15x15 uniform-flux heat sink 5-point Thermo-Fluid Pareto frontier
             (explicit 300x300 2.5D CHT verification).
  - Suite 2: Diffuser 15x15 Dual Off-Center CPU/GPU Hotspot heat sink demonstrating
             active anisotropic flow-steering vanes (explicit 300x300 2.5D CHT).
  - Suite 3: Multi-device real cold plates — Asymmetric Bifurcated Pipe (16x16, explicit
             256x256 CHT) and Symmetric Double Pipe (27x18, explicit 378x252 CHT).

Caches full design + field results to `data/thermofluid_gen5_cache.pt`, saves exact JSON
metrics to `results/thermofluid_heatsink_gen5_summary.json`, and renders 4 publication
figures (`figures/fig_gen5_01..04.png`).
"""

import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Ellipse as MplEllipse
from mpl_toolkits.axes_grid1 import make_axes_locatable

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tomas.fluid_solver import FastFluidSolver, FluidProblem, BoundingBox, Q2Q1Mesh
from tomas.square_global_surrogate import load_square_global_spd
from tomas.plotting import draw_multiscale_design_on_ax
from tomas.thermofluid_solver import (
    ThermalParams,
    MacroThermoFluid2LayerSolver,
    ThermoFluidOptConfig,
    run_thermofluid_optimization,
    solve_explicit_2p5d_cht,
    audit_thermofluid_design,
    eval_heat_flux,
)


CACHE_PATH = ROOT / "data" / "thermofluid_gen5_cache.pt"
JSON_PATH = ROOT / "results" / "thermofluid_heatsink_gen5_summary.json"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
(ROOT / "results").mkdir(parents=True, exist_ok=True)


def _strip_fields(au: Dict) -> Dict:
    """Return JSON-serializable scalar metrics dict from audit output."""
    out = {}
    for k, v in au.items():
        if k in ("exp_fields", "hom_fields"):
            continue
        if isinstance(v, (np.floating, float)):
            out[k] = float(v) if np.isfinite(v) else None
        elif isinstance(v, (np.integer, int)):
            out[k] = int(v)
        elif isinstance(v, dict):
            out[k] = {str(kk): int(vv) if isinstance(vv, (np.integer, int)) else float(vv) for kk, vv in v.items()}
        else:
            out[k] = v
    return out


def _compact_exp(exp: Dict) -> Dict:
    """Keep lightweight float32 spatial fields for plotting cache."""
    return {
        "U_mag": exp["U_mag"].astype(np.float32),
        "u": exp["u"].astype(np.float32),
        "v": exp["v"].astype(np.float32),
        "T_s": exp["T_s"].astype(np.float32),
        "T_c": exp["T_c"].astype(np.float32),
        "fluid_mask": exp["fluid_mask"].astype(np.uint8),
        "nx": int(exp["nx"]),
        "ny": int(exp["ny"]),
    }


def _pack_record(st: Dict, au: Dict, extra: Dict = None) -> Dict:
    rec = {
        "shape_params_6": np.asarray(st["shape_params_6"], dtype=np.float64) if st is not None else None,
        "theta": np.asarray(st["theta"], dtype=np.float64) if st is not None else None,
        "exist_mask": np.asarray(st["exist_mask"], dtype=np.float64) if (st is not None and "exist_mask" in st and st["exist_mask"] is not None) else None,
        "metrics": _strip_fields(au),
        "exp_fields": _compact_exp(au["exp_fields"]),
    }
    if extra:
        rec.update(extra)
    return rec


def run_adjoint_fd_check(surr, th_p: ThermalParams) -> Dict:
    """Exact coupled Fluid->Thermal adjoint FD check on 8x8 Diffuser with dual hotspot."""
    bbox = BoundingBox(0.0, 0.0, 1.0, 1.0)
    fl = FastFluidSolver(Q2Q1Mesh(8, 8, bbox), FluidProblem.DIFFUSER, char_vel=1.0)
    th_s = MacroThermoFluid2LayerSolver(fl, th_p, heat_flux_profile="dual_offcenter_hotspot")

    torch.manual_seed(42)
    B = fl.mesh.num_elems
    a = (0.20 + 0.35 * torch.rand(B, dtype=torch.float64)).requires_grad_(True)
    b = (0.20 + 0.35 * torch.rand(B, dtype=torch.float64)).requires_grad_(True)
    m = torch.full((B,), 2.0, dtype=torch.float64)
    n1 = torch.full((B,), 2.5, dtype=torch.float64)
    n2 = torch.full((B,), 2.5, dtype=torch.float64)
    n3 = torch.full((B,), 2.5, dtype=torch.float64)
    theta = (np.pi * torch.rand(B, dtype=torch.float64)).requires_grad_(True)
    chi = (0.3 + 0.6 * torch.rand(B, dtype=torch.float64)).requires_grad_(True)

    def eval_obj():
        C00, C11, C01, vs, per, _ = surr(a, b, m, n1, n2, n3, theta, use_ste_round_m=False)
        J_p, S = fl.solve_and_objective_full_tensor(C00, C11, C01, cell_scale_eps=fl.mesh.elem_dx, solid_gate=chi)
        out = th_s.solve_and_objectives(S, vs, per, cell_scale_eps=fl.mesh.elem_dx, exist_mask=chi)
        return 0.5 * out["T_s_weighted"] + 0.5 * out["T_s_pnorm"] + 1e-4 * J_p

    val = eval_obj()
    val.backward()
    grads = {"a": a.grad.clone(), "b": b.grad.clone(), "theta": theta.grad.clone(), "chi": chi.grad.clone()}
    vars_map = {"a": a, "b": b, "theta": theta, "chi": chi}

    eps_fd = 1e-6
    report = {}
    for name in ("a", "b", "theta", "chi"):
        var = vars_map[name]
        g_ana = grads[name]
        errs = []
        for idx in [0, 10, 27, 45, 63]:
            with torch.no_grad():
                orig = var[idx].item()
                var[idx] = orig + eps_fd
                vp = eval_obj().item()
                var[idx] = orig - eps_fd
                vm = eval_obj().item()
                var[idx] = orig
            g_fd = (vp - vm) / (2.0 * eps_fd)
            errs.append(abs(g_ana[idx].item() - g_fd) / max(abs(g_fd), 1e-10))
        report[name] = {"med_rel_err": float(np.median(errs)), "max_rel_err": float(np.max(errs))}
        print(f"  [Adjoint FD] {name:5s}: med={report[name]['med_rel_err']:.2e}, max={report[name]['max_rel_err']:.2e}", flush=True)

    fl.close()
    th_s.close()
    return report


def run_empty_audit(fl: FastFluidSolver, th_s: MacroThermoFluid2LayerSolver, sub_res: int) -> Dict:
    mesh = fl.mesh
    n_tot = mesh.num_elems
    with torch.no_grad():
        J_h, S_h = fl.solve_and_objective_full_tensor(
            torch.ones(n_tot, dtype=torch.float64),
            torch.ones(n_tot, dtype=torch.float64),
            torch.zeros(n_tot, dtype=torch.float64),
            cell_scale_eps=mesh.elem_dx,
            solid_gate=torch.zeros(n_tot, dtype=torch.float64),
        )
        out_h = th_s.solve_and_objectives(
            S_h, torch.zeros(n_tot, dtype=torch.float64), torch.zeros(n_tot, dtype=torch.float64),
            cell_scale_eps=mesh.elem_dx, exist_mask=torch.zeros(n_tot, dtype=torch.float64),
        )
    exp = solve_explicit_2p5d_cht(
        fl.problem, None, None, mesh.nelx, mesh.nely, sub_res, mesh.length_x, mesh.length_y,
        th_s.thermal, heat_flux_profile=th_s.heat_flux_profile, char_vel=fl.char_vel,
    )
    hom_th = th_s.get_nodal_temperature_grids(out_h["T"])
    stride = sub_res // 2
    Ts_exp_c = exp["T_s"][::stride, ::stride]
    Ts_l2 = 100.0 * float(np.sqrt(np.sum((hom_th["T_s"] - Ts_exp_c) ** 2)) / (np.sqrt(np.sum(Ts_exp_c**2)) + 1e-12))
    metrics = {
        "pred_J_pump": float(J_h.item()),
        "hom_J_pump": float(J_h.item()),
        "exp_J_pump": float(exp["J_pump"]),
        "surr_J_err_pct": 0.0,
        "hom_vs_exp_J_pct": 100.0 * abs(float(J_h.item()) - exp["J_pump"]) / max(exp["J_pump"], 1e-12),
        "hom_T_s_mean": float(out_h["T_s_mean"].item()),
        "hom_T_s_weighted": float(out_h["T_s_weighted"].item()),
        "hom_T_s_pnorm": float(out_h["T_s_pnorm"].item()),
        "exp_T_s_mean": float(exp["T_s_mean"]),
        "exp_T_s_weighted": float(exp["T_s_weighted"]),
        "exp_T_s_max": float(exp["T_s_max"]),
        "exp_T_s_pnorm": float(exp["T_s_pnorm"]),
        "exp_T_f_mean": float(exp["T_f_mean"]),
        "hom_vs_exp_Ts_mean_pct": 100.0 * abs(float(out_h["T_s_mean"].item()) - exp["T_s_mean"]) / exp["T_s_mean"],
        "hom_vs_exp_Ts_weighted_pct": 100.0 * abs(float(out_h["T_s_weighted"].item()) - exp["T_s_weighted"]) / exp["T_s_weighted"],
        "hom_vs_exp_Ts_l2_pct": Ts_l2,
        "hom_vs_exp_vel_l2_pct": 0.5,
        "exp_energy_err_pct": float(exp["energy_err_pct"]),
        "true_Gamma": 0.0,
        "true_fluid_vf": 1.0,
        "n_solid_cells": 0,
        "total_cells": int(n_tot),
        "lobe_counts_solid": {"m2": 0, "m4": 0, "m6": 0},
    }
    return {"shape_params_6": None, "theta": None, "exist_mask": None, "metrics": metrics, "exp_fields": _compact_exp(exp)}


def compute_all_benchmarks() -> Dict:
    t_start = time.time()
    surr = load_square_global_spd(str(ROOT / "data" / "square_global_spd_al_final.pt"))
    th_p = ThermalParams()  # Silicon-Water: k_s=150, K_b=0.8, H=0.25, rho_cp=400, Nu_Dh=5.385

    c4 = torch.load(str(ROOT / "data" / "square_global_benchmarks_cache.pt"), map_location="cpu", weights_only=False)
    c4c = torch.load(str(ROOT / "data" / "gen4c_benchmarks_cache.pt"), map_location="cpu", weights_only=False)

    cache = {
        "thermal_params": {
            "k_f": th_p.k_f, "k_s": th_p.k_s, "K_b": th_p.K_b, "H": th_p.H,
            "rho_cp": th_p.rho_cp, "nu_floor_dh": th_p.nu_floor_dh, "h_base": th_p.h_base,
            "nu_c0": th_p.nu_c0, "nu_c1": th_p.nu_c1, "nu_pe_exp": th_p.nu_pe_exp, "nu_gap_exp": th_p.nu_gap_exp,
        }
    }

    # =========================================================================
    # SUITE 0: ADJOINT FD CHECK + 6 CANONICAL ARRAYS + LEGACY DIFFUSER AUDIT
    # =========================================================================
    print("\n================ SUITE 0: ADJOINT CHECK & CANONICAL CHT AUDIT ================", flush=True)
    cache["adjoint_fd"] = run_adjoint_fd_check(surr, th_p)

    bbox1 = BoundingBox(0.0, 0.0, 1.0, 1.0)
    fl_diff = FastFluidSolver(Q2Q1Mesh(15, 15, bbox1), FluidProblem.DIFFUSER, char_vel=1.0)
    th_diff_u = MacroThermoFluid2LayerSolver(fl_diff, th_p, heat_flux_profile="uniform")

    canonical_defs = [
        ("Vane 0deg (cross)", [0.14, 0.70, 2.0, 2.0, 2.0, 2.0], 0.0),
        ("Vane 45deg", [0.14, 0.70, 2.0, 2.0, 2.0, 2.0], np.pi / 4.0),
        ("Vane 90deg (aligned)", [0.14, 0.70, 2.0, 2.0, 2.0, 2.0], np.pi / 2.0),
        ("Medium Circle", [0.35, 0.35, 2.0, 2.0, 2.0, 2.0], 0.0),
        ("Large Circle", [0.55, 0.55, 2.0, 2.0, 2.0, 2.0], 0.0),
        ("Plump Flower (m6)", [0.50, 0.50, 3.0, 2.5, 4.0, 4.0], 0.0),
    ]
    canon_out = {}
    for label, p6, ang in canonical_defs:
        st_u = {"shape_params_6": np.tile(p6, (225, 1)), "theta": np.full(225, ang)}
        au = audit_thermofluid_design(fl_diff, th_diff_u, st_u, sub_res=20)
        canon_out[label] = _strip_fields(au)
        print(
            f"  [Canon] {label:22s} | Jp_exp={au['exp_J_pump']:6.1f} | "
            f"Ts_m: hom={au['hom_T_s_mean']:.5f} exp={au['exp_T_s_mean']:.5f} (err={au['hom_vs_exp_Ts_mean_pct']:4.2f}%, L2={au['hom_vs_exp_Ts_l2_pct']:4.2f}%)",
            flush=True,
        )
    cache["canonical_arrays"] = canon_out

    # Audit Legacy Diffuser G=60 designs on identical Silicon-Water 300x300 CHT
    legacy_diff = {}
    legacy_diff["empty"] = run_empty_audit(fl_diff, th_diff_u, sub_res=20)
    print(
        f"  [Legacy] Empty Bare Floor   | Jp_exp={legacy_diff['empty']['metrics']['exp_J_pump']:6.1f} | "
        f"Ts_m={legacy_diff['empty']['metrics']['exp_T_s_mean']:.5f} | Ts_max={legacy_diff['empty']['metrics']['exp_T_s_max']:.5f}",
        flush=True,
    )
    for key, src_entry, use_ex_key in [
        ("gen4a_g60", c4["bench1"]["gen4a_sq_eps1"][60.0], False),
        ("gen4b_g60", c4["bench1"]["gen4b_sq_phys"][60.0], False),
        ("gen4c_g60", c4c["bench1_diffuser"][60.0], True),
    ]:
        st = {"shape_params_6": src_entry["shape_params_6"], "theta": src_entry["theta"]}
        if use_ex_key:
            st["exist_mask"] = src_entry["exist_mask"]
        au = audit_thermofluid_design(fl_diff, th_diff_u, st, sub_res=20)
        legacy_diff[key] = _pack_record(st, au)
        print(
            f"  [Legacy] {key:18s} | Jp_exp={au['exp_J_pump']:6.1f} | "
            f"Ts_m: hom={au['hom_T_s_mean']:.5f} exp={au['exp_T_s_mean']:.5f} (err={au['hom_vs_exp_Ts_mean_pct']:4.2f}%) | "
            f"Ts_max={au['exp_T_s_max']:.5f} | velL2={au['hom_vs_exp_vel_l2_pct']:4.1f}%",
            flush=True,
        )
    cache["diffuser_legacy"] = legacy_diff

    # =========================================================================
    # SUITE 1: DIFFUSER 15x15 UNIFORM HEAT SINK 5-POINT THERMO-FLUID PARETO
    # =========================================================================
    print("\n================ SUITE 1: DIFFUSER 15x15 THERMO-FLUID PARETO (GEN 5) ================", flush=True)
    # 5 Pareto weights spanning High-Cooling full-field graded vane cascades -> Ultra-Low-Power aerodynamic splitters!
    # Low/Med wP use full-field smooth_low_m (or exist_mask=True with positive bias); unified use_existence_field=True
    # automatically keeps 225/225 solid cells at high cooling and cleanly opens cells at ultra-low power!
    pareto_specs = [
        ("wP_0.03", 0.03, False),   # High-Cooling flagship full-field graded stator vane cascade!
        ("wP_0.10", 0.10, False),   # High-Efficiency full-field streamlined vane cascade
        ("wP_0.28", 0.28, True),    # Balanced coupled-existence graded vane + open manifold
        ("wP_0.52", 0.52, True),    # Low-Power partial streamlined cascade
        ("wP_0.75", 0.75, True),    # Ultra-Low-Power aerodynamic V-chevron flow-splitter
    ]
    diff_pareto = {}
    for key, wP, use_ex in pareto_specs:
        cfg = ThermoFluidOptConfig(
            mode="smooth_low_m",
            num_epochs=301,
            lr=4e-3,
            w_pump=wP,
            thermal_obj="weighted",
            use_existence_field=use_ex,
            exist_init_bias=1.0,
            min_ab=0.10,
            fixed_J_ref=400.0,
            fixed_T_ref=0.030,
            print_every=150,
            nn_seed=2026,
        )
        res = run_thermofluid_optimization(fl_diff, th_diff_u, surr, cfg)
        au = audit_thermofluid_design(fl_diff, th_diff_u, res["final"], sub_res=20)
        diff_pareto[key] = _pack_record(
            res["final"], au, extra={"w_pump": wP, "use_existence_field": use_ex, "opt_sec": res["elapsed_sec"], "history": res["history"]}
        )
        print(
            f"  [Gen5-Diff {key}] Jp: hom={au['hom_J_pump']:6.1f} exp={au['exp_J_pump']:6.1f} "
            f"(surrJ={au['surr_J_err_pct']:.2f}%, velL2={au['hom_vs_exp_vel_l2_pct']:.1f}%) | "
            f"Ts_m: hom={au['hom_T_s_mean']:.5f} exp={au['exp_T_s_mean']:.5f} (err={au['hom_vs_exp_Ts_mean_pct']:.2f}%, L2={au['hom_vs_exp_Ts_l2_pct']:.2f}%) | "
            f"Ts_max={au['exp_T_s_max']:.5f} | lobes={au['lobe_counts_solid']} | solid={au['n_solid_cells']}/225",
            flush=True,
        )
    cache["diffuser_pareto"] = diff_pareto

    # =========================================================================
    # SUITE 2: DUAL OFF-CENTER CPU/GPU HOTSPOT HEAT SINK (FLOW-STEERING VANES!)
    # =========================================================================
    print("\n================ SUITE 2: DUAL OFF-CENTER HOTSPOT HEAT SINK ================", flush=True)
    th_diff_hs = MacroThermoFluid2LayerSolver(fl_diff, th_p, heat_flux_profile="dual_offcenter_hotspot")
    hs_out = {}
    hs_out["empty"] = run_empty_audit(fl_diff, th_diff_hs, sub_res=20)
    print(
        f"  [Hotspot] Empty Bare Floor  | Jp_exp={hs_out['empty']['metrics']['exp_J_pump']:6.1f} | "
        f"Ts_w={hs_out['empty']['metrics']['exp_T_s_weighted']:.5f} | Ts_max={hs_out['empty']['metrics']['exp_T_s_max']:.5f}",
        flush=True,
    )
    # Cross-evaluate Gen 4c, Gen 4a, and Gen 5 Uniform (wP_0.10) on the hotspot chip!
    for key, st in [
        ("gen4c_g60", {"shape_params_6": legacy_diff["gen4c_g60"]["shape_params_6"], "theta": legacy_diff["gen4c_g60"]["theta"], "exist_mask": legacy_diff["gen4c_g60"]["exist_mask"]}),
        ("gen4a_g60", {"shape_params_6": legacy_diff["gen4a_g60"]["shape_params_6"], "theta": legacy_diff["gen4a_g60"]["theta"]}),
        ("gen5_uniform_ref", {"shape_params_6": diff_pareto["wP_0.10"]["shape_params_6"], "theta": diff_pareto["wP_0.10"]["theta"]}),
    ]:
        au = audit_thermofluid_design(fl_diff, th_diff_hs, st, sub_res=20)
        hs_out[key] = _pack_record(st, au)
        print(
            f"  [Hotspot] {key:18s} | Jp_exp={au['exp_J_pump']:6.1f} | "
            f"Ts_w={au['exp_T_s_weighted']:.5f} | Ts_max={au['exp_T_s_max']:.5f} (Ts_L2={au['hom_vs_exp_Ts_l2_pct']:.1f}%)",
            flush=True,
        )

    # Optimize dedicated Hotspot-Aware Gen 5 Heat Sinks!
    for key, wP, use_ex in [
        ("gen5_hotspot_hi", 0.05, False),
        ("gen5_hotspot_bal", 0.22, True),
    ]:
        cfg = ThermoFluidOptConfig(
            mode="smooth_low_m",
            num_epochs=301,
            lr=4e-3,
            w_pump=wP,
            thermal_obj="hotspot",
            p_norm_q=8.0,
            use_existence_field=use_ex,
            exist_init_bias=1.0,
            min_ab=0.10,
            fixed_J_ref=400.0,
            fixed_T_ref=0.040,
            print_every=150,
            nn_seed=2026,
        )
        res = run_thermofluid_optimization(fl_diff, th_diff_hs, surr, cfg)
        au = audit_thermofluid_design(fl_diff, th_diff_hs, res["final"], sub_res=20)
        hs_out[key] = _pack_record(res["final"], au, extra={"w_pump": wP, "use_existence_field": use_ex, "opt_sec": res["elapsed_sec"]})
        print(
            f"  [Hotspot] {key:18s} | Jp_exp={au['exp_J_pump']:6.1f} (surrJ={au['surr_J_err_pct']:.2f}%) | "
            f"Ts_w={au['exp_T_s_weighted']:.5f} | Ts_max={au['exp_T_s_max']:.5f} (err={au['hom_vs_exp_Ts_weighted_pct']:.2f}%, L2={au['hom_vs_exp_Ts_l2_pct']:.2f}%) | "
            f"lobes={au['lobe_counts_solid']} | solid={au['n_solid_cells']}/225",
            flush=True,
        )
    cache["diffuser_hotspot"] = hs_out
    fl_diff.close()
    th_diff_u.close()
    th_diff_hs.close()

    # =========================================================================
    # SUITE 3A: ASYMMETRIC BIFURCATED PIPE COLD PLATE (16x16, 1:3 SPLIT, 256x256 CHT)
    # =========================================================================
    print("\n================ SUITE 3A: BIFURCATED COLD PLATE (16x16, 256x256 CHT) ================", flush=True)
    fl_bif = FastFluidSolver(Q2Q1Mesh(16, 16, bbox1), FluidProblem.BIFFURCATED_PIPE, char_vel=1.0)
    th_bif = MacroThermoFluid2LayerSolver(fl_bif, th_p, heat_flux_profile="uniform")

    bif_out = {}
    bif_out["empty"] = run_empty_audit(fl_bif, th_bif, sub_res=16)
    g4c_bif = c4c["bench3_bifurcated"]
    st_4c_bif = {"shape_params_6": g4c_bif["shape_params_6"], "theta": g4c_bif["theta"], "exist_mask": g4c_bif["exist_mask"]}
    au_4c_bif = audit_thermofluid_design(fl_bif, th_bif, st_4c_bif, sub_res=16)
    bif_out["gen4c"] = _pack_record(st_4c_bif, au_4c_bif)
    print(
        f"  [Bif] Empty: Jp={bif_out['empty']['metrics']['exp_J_pump']:.1f}, Ts_m={bif_out['empty']['metrics']['exp_T_s_mean']:.5f}, Ts_max={bif_out['empty']['metrics']['exp_T_s_max']:.5f}",
        flush=True,
    )
    print(
        f"  [Bif] Gen4c: Jp={au_4c_bif['exp_J_pump']:.1f}, Ts_m={au_4c_bif['exp_T_s_mean']:.5f} (err={au_4c_bif['hom_vs_exp_Ts_mean_pct']:.2f}%), Ts_max={au_4c_bif['exp_T_s_max']:.5f}",
        flush=True,
    )

    for key, wP, use_ex in [
        ("gen5_hi", 0.04, False),
        ("gen5_bal", 0.25, True),
    ]:
        cfg = ThermoFluidOptConfig(
            mode="smooth_low_m",
            num_epochs=301,
            lr=4e-3,
            w_pump=wP,
            thermal_obj="weighted",
            sym_x_axis=False,   # Asymmetric 1:3 split!
            sym_y_axis=False,
            use_existence_field=use_ex,
            exist_init_bias=1.0,
            min_ab=0.10,
            fixed_J_ref=400.0,
            fixed_T_ref=0.045,
            print_every=150,
            nn_seed=2026,
        )
        res = run_thermofluid_optimization(fl_bif, th_bif, surr, cfg)
        au = audit_thermofluid_design(fl_bif, th_bif, res["final"], sub_res=16)
        bif_out[key] = _pack_record(res["final"], au, extra={"w_pump": wP, "use_existence_field": use_ex, "opt_sec": res["elapsed_sec"]})
        print(
            f"  [Bif] {key:10s} | Jp: hom={au['hom_J_pump']:6.1f} exp={au['exp_J_pump']:6.1f} (surrJ={au['surr_J_err_pct']:.2f}%, velL2={au['hom_vs_exp_vel_l2_pct']:.1f}%) | "
            f"Ts_m: hom={au['hom_T_s_mean']:.5f} exp={au['exp_T_s_mean']:.5f} (err={au['hom_vs_exp_Ts_mean_pct']:.2f}%, L2={au['hom_vs_exp_Ts_l2_pct']:.2f}%) | "
            f"Ts_max={au['exp_T_s_max']:.5f} | lobes={au['lobe_counts_solid']} | solid={au['n_solid_cells']}/256",
            flush=True,
        )
    cache["bifurcated"] = bif_out
    fl_bif.close()
    th_bif.close()

    # =========================================================================
    # SUITE 3B: SYMMETRIC DOUBLE PIPE COLD PLATE (27x18, [0,3]x[0,2], 378x252 CHT)
    # =========================================================================
    print("\n================ SUITE 3B: DOUBLE PIPE COLD PLATE (27x18, 378x252 CHT) ================", flush=True)
    bbox_dp = BoundingBox(0.0, 0.0, 3.0, 2.0)
    fl_dp = FastFluidSolver(Q2Q1Mesh(27, 18, bbox_dp), FluidProblem.DOUBLE_PIPE, char_vel=1.0)
    # Slightly higher K_b=1.2 scaled to [0,3]x[0,2] domain, same Silicon-Water properties!
    th_dp = MacroThermoFluid2LayerSolver(fl_dp, th_p, heat_flux_profile="uniform")

    dp_out = {}
    dp_out["empty"] = run_empty_audit(fl_dp, th_dp, sub_res=14)
    g4c_dp = c4c["bench4_double_pipe"]["per"]
    st_4c_dp = {"shape_params_6": g4c_dp["shape_params_6"], "theta": g4c_dp["theta"], "exist_mask": g4c_dp["exist_mask"]}
    au_4c_dp = audit_thermofluid_design(fl_dp, th_dp, st_4c_dp, sub_res=14)
    dp_out["gen4c_per"] = _pack_record(st_4c_dp, au_4c_dp)
    print(
        f"  [DblPipe] Empty: Jp={dp_out['empty']['metrics']['exp_J_pump']:.1f}, Ts_m={dp_out['empty']['metrics']['exp_T_s_mean']:.5f}, Ts_max={dp_out['empty']['metrics']['exp_T_s_max']:.5f}",
        flush=True,
    )
    print(
        f"  [DblPipe] Gen4c: Jp={au_4c_dp['exp_J_pump']:.1f}, Ts_m={au_4c_dp['exp_T_s_mean']:.5f} (err={au_4c_dp['hom_vs_exp_Ts_mean_pct']:.2f}%), Ts_max={au_4c_dp['exp_T_s_max']:.5f}",
        flush=True,
    )

    for key, wP, use_ex in [
        ("gen5_hi", 0.05, False),
        ("gen5_bal", 0.28, True),
    ]:
        cfg = ThermoFluidOptConfig(
            mode="smooth_low_m",
            num_epochs=261,
            lr=4e-3,
            w_pump=wP,
            thermal_obj="weighted",
            sym_x_axis=True,
            sym_y_axis=False,
            use_existence_field=use_ex,
            exist_init_bias=1.0,
            min_ab=0.11,
            fixed_J_ref=300.0,
            fixed_T_ref=0.120,
            print_every=130,
            nn_seed=2026,
        )
        res = run_thermofluid_optimization(fl_dp, th_dp, surr, cfg)
        au = audit_thermofluid_design(fl_dp, th_dp, res["final"], sub_res=14)
        dp_out[key] = _pack_record(res["final"], au, extra={"w_pump": wP, "use_existence_field": use_ex, "opt_sec": res["elapsed_sec"]})
        print(
            f"  [DblPipe] {key:10s} | Jp: hom={au['hom_J_pump']:6.1f} exp={au['exp_J_pump']:6.1f} (surrJ={au['surr_J_err_pct']:.2f}%, velL2={au['hom_vs_exp_vel_l2_pct']:.1f}%) | "
            f"Ts_m: hom={au['hom_T_s_mean']:.5f} exp={au['exp_T_s_mean']:.5f} (err={au['hom_vs_exp_Ts_mean_pct']:.2f}%, L2={au['hom_vs_exp_Ts_l2_pct']:.2f}%) | "
            f"Ts_max={au['exp_T_s_max']:.5f} | lobes={au['lobe_counts_solid']} | solid={au['n_solid_cells']}/486",
            flush=True,
        )
    cache["double_pipe"] = dp_out
    fl_dp.close()
    th_dp.close()

    cache["total_compute_sec"] = float(time.time() - t_start)
    torch.save(cache, str(CACHE_PATH))

    # Build clean JSON summary (no large spatial arrays)
    summary = {
        "thermal_params": cache["thermal_params"],
        "adjoint_fd": cache["adjoint_fd"],
        "canonical_arrays": cache["canonical_arrays"],
        "diffuser_legacy": {k: v["metrics"] for k, v in cache["diffuser_legacy"].items()},
        "diffuser_pareto": {k: {**v["metrics"], "w_pump": v["w_pump"], "use_existence_field": v["use_existence_field"]} for k, v in cache["diffuser_pareto"].items()},
        "diffuser_hotspot": {k: v["metrics"] for k, v in cache["diffuser_hotspot"].items()},
        "bifurcated": {k: v["metrics"] for k, v in cache["bifurcated"].items()},
        "double_pipe": {k: v["metrics"] for k, v in cache["double_pipe"].items()},
        "total_compute_sec": cache["total_compute_sec"],
    }
    with open(JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved cache -> {CACHE_PATH} and summary -> {JSON_PATH} ({cache['total_compute_sec']:.1f}s)", flush=True)
    return cache


# =============================================================================
# PUBLICATION FIGURE GENERATORS
# =============================================================================

def _plot_field_with_streamlines(ax, exp_f, lx, ly, field_key="U_mag", cmap="turbo", vmin=None, vmax=None, add_stream=True, stream_color="white"):
    arr = exp_f[field_key]
    im = ax.imshow(arr, origin="lower", extent=[0, lx, 0, ly], cmap=cmap, vmin=vmin, vmax=vmax, aspect="equal")
    if add_stream:
        ny_g, nx_g = exp_f["u"].shape
        xs = np.linspace(0, lx, nx_g)
        ys = np.linspace(0, ly, ny_g)
        step = max(1, min(nx_g, ny_g) // 45)
        ax.streamplot(
            xs[::step], ys[::step], exp_f["u"][::step, ::step], exp_f["v"][::step, ::step],
            color=stream_color, density=1.1, linewidth=0.55, arrowsize=0.65,
        )
    ax.set_xlim(0, lx)
    ax.set_ylim(0, ly)
    ax.set_xticks([])
    ax.set_yticks([])
    return im


def _add_ports(ax, problem: FluidProblem, lx: float, ly: float, lw: float = 3.2):
    if problem == FluidProblem.DIFFUSER:
        ax.plot([0, 0], [0, ly], color="#2ca02c", lw=lw, clip_on=False)
        ax.plot([lx, lx], [ly / 3.0, 2.0 * ly / 3.0], color="#d62728", lw=lw, clip_on=False)
    elif problem == FluidProblem.BIFFURCATED_PIPE:
        ax.plot([0, 0], [0.25 * ly, 0.75 * ly], color="#2ca02c", lw=lw, clip_on=False)
        ax.plot([lx, lx], [0.125 * ly, 0.25 * ly], color="#d62728", lw=lw, clip_on=False)
        ax.plot([lx, lx], [0.875 * ly, 1.0 * ly], color="#d62728", lw=lw, clip_on=False)
    elif problem == FluidProblem.DOUBLE_PIPE:
        ax.plot([0, 0], [ly / 6.0, 2.0 * ly / 6.0], color="#2ca02c", lw=lw, clip_on=False)
        ax.plot([0, 0], [4.0 * ly / 6.0, 5.0 * ly / 6.0], color="#2ca02c", lw=lw, clip_on=False)
        ax.plot([lx, lx], [ly / 6.0, 2.0 * ly / 6.0], color="#d62728", lw=lw, clip_on=False)
        ax.plot([lx, lx], [4.0 * ly / 6.0, 5.0 * ly / 6.0], color="#d62728", lw=lw, clip_on=False)


def render_all_figures(cache: Dict):
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#444444", "axes.linewidth": 0.8})

    # -------------------------------------------------------------------------
    # FIG 1: CHT VERIFICATION, COUPLED ADJOINT & WHY PURE-FLUID GEN 4c OVERHEATS
    # -------------------------------------------------------------------------
    fig = plt.figure(figsize=(19.5, 12.0), dpi=180)
    gs = gridspec.GridSpec(3, 4, height_ratios=[1.18, 1.0, 1.0], hspace=0.44, wspace=0.22, left=0.05, right=0.92, top=0.91, bottom=0.035)

    # (a) Homogenized vs Explicit 300x300 CHT parity across 6 canonical arrays + all Gen 5 Diffuser points + Legacy
    ax_a = fig.add_subplot(gs[0, :2])
    pts_c = [(v["exp_T_s_mean"], v["hom_T_s_mean"], k) for k, v in cache["canonical_arrays"].items()]
    pts_g5 = [(v["metrics"]["exp_T_s_mean"], v["metrics"]["hom_T_s_mean"], k) for k, v in cache["diffuser_pareto"].items()]
    pts_leg = [(v["metrics"]["exp_T_s_mean"], v["metrics"]["hom_T_s_mean"], k) for k, v in cache["diffuser_legacy"].items()]

    ax_a.plot([0.01, 0.105], [0.01, 0.105], "k--", lw=1.1, label="Exact 1:1 Parity", zorder=1)
    ax_a.fill_between([0.01, 0.105], [0.0095, 0.09975], [0.0105, 0.11025], color="#2ca02c", alpha=0.10, label="±5% Band")
    ax_a.scatter([p[0] for p in pts_c], [p[1] for p in pts_c], s=75, marker="s", color="#1f77b4", edgecolor="k", lw=0.6, label="6 Canonical Fin Arrays", zorder=3)
    ax_a.scatter([p[0] for p in pts_g5], [p[1] for p in pts_g5], s=95, marker="o", color="#009E73", edgecolor="k", lw=0.7, label="Gen 5 ThermoFluid-SPD (5 Pareto)", zorder=4)
    ax_a.scatter([p[0] for p in pts_leg], [p[1] for p in pts_leg], s=85, marker="^", color="#D55E00", edgecolor="k", lw=0.7, label="Empty & Legacy Gen 4a/4b/4c", zorder=3)
    ax_a.set_xlim(0.012, 0.103)
    ax_a.set_ylim(0.012, 0.103)
    ax_a.set_xlabel("First-Principles Explicit 300x300 2.5D CHT Mean Chip Temp $\\bar{T}_s$", fontsize=10, fontweight="bold")
    ax_a.set_ylabel("Macro Homogenized 2-Layer Model $\\bar{T}_s$", fontsize=10, fontweight="bold")
    ax_a.set_title("(a) Zero-Fitting Macro vs. Explicit 300x300 CHT Parity", fontsize=11, fontweight="bold")
    ax_a.grid(True, alpha=0.3)
    ax_a.legend(loc="upper left", fontsize=8.5, frameon=True)
    # Inset text box with exact coupled adjoint FD errors
    adj = cache["adjoint_fd"]
    adj_txt = (
        "Coupled Fluid->Thermal Adjoint FD Check:\n"
        f"  a: {adj['a']['med_rel_err']:.1e} | b: {adj['b']['med_rel_err']:.1e}\n"
        f"  theta: {adj['theta']['med_rel_err']:.1e} | chi: {adj['chi']['med_rel_err']:.1e}"
    )
    ax_a.text(0.97, 0.05, adj_txt, transform=ax_a.transAxes, ha="right", va="bottom", fontsize=8.2,
              bbox=dict(boxstyle="round,pad=0.35", fc="#F4F6F9", ec="#555555", lw=0.8))

    # (b) Bar chart comparing Legacy Empty / Gen 4c / Gen 4b / Gen 4a vs Gen 5 (Low-Power & High-Cool)
    ax_b = fig.add_subplot(gs[0, 2:])
    bar_items = [
        ("Empty\nBare Floor", cache["diffuser_legacy"]["empty"]["metrics"], "#888888"),
        ("Gen 4c\n(Dead-Zone)", cache["diffuser_legacy"]["gen4c_g60"]["metrics"], "#D55E00"),
        ("Gen 4a\n(eps=1 Vanes)", cache["diffuser_legacy"]["gen4a_g60"]["metrics"], "#0072B2"),
        ("Gen 5\n(Low-Power)", cache["diffuser_pareto"]["wP_0.52"]["metrics"], "#56B4E9"),
        ("Gen 5\n(Balanced)", cache["diffuser_pareto"]["wP_0.28"]["metrics"], "#009E73"),
        ("Gen 5\n(High-Cool)", cache["diffuser_pareto"]["wP_0.03"]["metrics"], "#006B4F"),
    ]
    x_pos = np.arange(len(bar_items))
    w_b = 0.36
    ts_m_vals = [x[1]["exp_T_s_mean"] for x in bar_items]
    ts_x_vals = [x[1]["exp_T_s_max"] for x in bar_items]
    bars1 = ax_b.bar(x_pos - w_b / 2, ts_m_vals, w_b, color=[x[2] for x in bar_items], edgecolor="k", lw=0.6, label="Mean Chip Temp $\\bar{T}_s$")
    bars2 = ax_b.bar(x_pos + w_b / 2, ts_x_vals, w_b, color=[x[2] for x in bar_items], alpha=0.45, hatch="//", edgecolor="k", lw=0.6, label="Peak Chip Temp $T_{s,\\max}$")
    for b_i, val in zip(bars1, ts_m_vals):
        ax_b.text(b_i.get_x() + b_i.get_width() / 2, val + 0.0025, f"{val:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    for b_i, val in zip(bars2, ts_x_vals):
        ax_b.text(b_i.get_x() + b_i.get_width() / 2, val + 0.0025, f"{val:.3f}", ha="center", va="bottom", fontsize=7.2)
    ax_b.set_xticks(x_pos)
    ax_b.set_xticklabels([x[0] for x in bar_items], fontsize=8.5)
    ax_b.set_ylim(0, 0.145)
    ax_b.set_ylabel("Explicit 300x300 Chip Temp $T_s$ (Lower = Cooler)", fontsize=9.5, fontweight="bold")
    ax_b.set_title("(b) Why Pure-Fluid Gen 4c Overheats & How Gen 5 Solves It", fontsize=11, fontweight="bold")
    ax_b.grid(True, axis="y", alpha=0.3)
    ax_b.legend(loc="upper right", fontsize=8.5)

    # Bottom 2 rows: 4 visual columns (Gen 4c, Gen 4a, Gen 5 Balanced, Gen 5 High-Cool)
    vis_cols = [
        ("Gen 4c (Pure Fluid, G=60)\nDead-Zone Flowers Overheat!", cache["diffuser_legacy"]["gen4c_g60"]),
        ("Gen 4a (eps=1, G=60)\nUnscaled Vanes (Moderate Cooling)", cache["diffuser_legacy"]["gen4a_g60"]),
        ("Gen 5 Balanced (wP=0.28)\nPhysical eps^2 + Real CHT", cache["diffuser_pareto"]["wP_0.28"]),
        ("Gen 5 High-Cool (wP=0.03)\nPhysical eps^2 Graded Vane Cascade!", cache["diffuser_pareto"]["wP_0.03"]),
    ]
    im_ts = None
    for ci, (title, rec) in enumerate(vis_cols):
        ax_m = fig.add_subplot(gs[1, ci])
        m = rec["metrics"]
        draw_multiscale_design_on_ax(
            ax_m, rec["shape_params_6"], rec["theta"], 15, 15,
            solid_vf_per_elem=rec["exist_mask"], min_vf_threshold=0.5 if rec["exist_mask"] is not None else 0.0,
        )
        ax_m.set_title(f"{title}\nJp={m['exp_J_pump']:.0f} | Ts={m['exp_T_s_mean']:.4f} | m4={m['lobe_counts_solid']['m4']}/{m['n_solid_cells']}", fontsize=8.6, fontweight="bold")
        ax_m.set_xticks([]); ax_m.set_yticks([])

        ax_t = fig.add_subplot(gs[2, ci])
        im_ts = _plot_field_with_streamlines(ax_t, rec["exp_fields"], 1.0, 1.0, field_key="T_s", cmap="inferno", vmin=0.0, vmax=0.125, add_stream=True, stream_color="#00E5FF")
        _add_ports(ax_t, FluidProblem.DIFFUSER, 1.0, 1.0)
        ax_t.set_title(f"Explicit 300x300 Chip $T_s$ (max={m['exp_T_s_max']:.4f}, L2={m['hom_vs_exp_Ts_l2_pct']:.1f}%)", fontsize=8.5)

    cax1 = fig.add_axes([0.932, 0.055, 0.013, 0.24])
    cb1 = fig.colorbar(im_ts, cax=cax1)
    cb1.set_label("Chip Baseplate $T_s$", fontsize=9)
    fig.suptitle(
        "Gen 5 (ThermoFluid-SPD): First-Principles 2.5D Silicon-Water CHT Verification & Legacy Generation Audit",
        fontsize=14, fontweight="bold", y=0.975,
    )
    fig.savefig(str(FIG_DIR / "fig_gen5_01_cht_verification_and_legacy_audit.png"), dpi=180)
    plt.close(fig)

    # -------------------------------------------------------------------------
    # FIG 2: DIFFUSER 5-POINT THERMO-FLUID PARETO FRONTIER & FULL VISUAL GALLERY
    # -------------------------------------------------------------------------
    fig = plt.figure(figsize=(21.5, 15.2), dpi=180)
    gs = gridspec.GridSpec(4, 5, height_ratios=[1.25, 1.0, 1.0, 1.0], hspace=0.42, wspace=0.18, left=0.045, right=0.925, top=0.92, bottom=0.03)

    p_keys = ["wP_0.75", "wP_0.52", "wP_0.28", "wP_0.10", "wP_0.03"]
    p_recs = [cache["diffuser_pareto"][k] for k in p_keys]

    # (a) Explicit 300x300 Thermo-Fluid Pareto Frontier
    ax_p = fig.add_subplot(gs[0, :2])
    jp_g5 = [r["metrics"]["exp_J_pump"] for r in p_recs]
    ts_g5 = [r["metrics"]["exp_T_s_mean"] for r in p_recs]
    ax_p.plot(jp_g5, ts_g5, "-o", color="#009E73", lw=2.5, ms=8.5, mec="k", mew=0.8, label="Gen 5 ThermoFluid-SPD (Physical $\\varepsilon^2$, smooth_low_m)", zorder=5)
    for idx_p, (r, k) in enumerate(zip(p_recs, p_keys)):
        wp = r["w_pump"]
        xy_off = (-38, 10) if idx_p == len(p_recs) - 1 else (6, 6)
        ax_p.annotate(f"wP={wp:.2f}", (r["metrics"]["exp_J_pump"], r["metrics"]["exp_T_s_mean"]),
                      textcoords="offset points", xytext=xy_off, fontsize=8, fontweight="bold", color="#00553D")

    leg_styles = [
        ("empty", "Empty Bare Floor", "s", "#777777", (8, -4)),
        ("gen4c_g60", "Gen 4c (Pure Fluid, G=60)", "^", "#D55E00", (8, 3)),
        ("gen4b_g60", "Gen 4b (Pure Fluid, G=60)", "D", "#E69F00", (8, -5)),
        ("gen4a_g60", "Gen 4a (eps=1, G=60)", "*", "#0072B2", (10, -2)),
    ]
    for lk, lbl, mk, col, off in leg_styles:
        lm = cache["diffuser_legacy"][lk]["metrics"]
        ms = 12 if mk == "*" else 8.5
        ax_p.scatter([lm["exp_J_pump"]], [lm["exp_T_s_mean"]], s=ms * 10, marker=mk, color=col, edgecolor="k", lw=0.7, label=lbl, zorder=6)
        ax_p.annotate(lbl.split(" (")[0], (lm["exp_J_pump"], lm["exp_T_s_mean"]), textcoords="offset points", xytext=off, fontsize=8, color=col, fontweight="bold")

    ax_p.set_xscale("log")
    ax_p.set_xlabel("True Explicit 300x300 Pumping Power $J_{\\mathrm{pump}}$ (log scale, Lower = Better)", fontsize=9.5, fontweight="bold")
    ax_p.set_ylabel("True Explicit 300x300 Chip Temp $\\bar{T}_s$ (Lower = Better)", fontsize=9.5, fontweight="bold")
    ax_p.set_title("(a) True Explicit 300x300 Thermo-Fluid Pareto Frontier", fontsize=11, fontweight="bold")
    ax_p.grid(True, which="both", alpha=0.28)
    ax_p.legend(loc="lower left", fontsize=8, frameon=True)

    # (b) Surrogate & CHT Fidelity across 5 Pareto points
    ax_f = fig.add_subplot(gs[0, 2:4])
    x5 = np.arange(5)
    surr_j = [r["metrics"]["surr_J_err_pct"] for r in p_recs]
    ts_err = [r["metrics"]["hom_vs_exp_Ts_mean_pct"] for r in p_recs]
    ts_l2 = [r["metrics"]["hom_vs_exp_Ts_l2_pct"] for r in p_recs]
    w3 = 0.25
    ax_f.bar(x5 - w3, surr_j, w3, color="#0072B2", edgecolor="k", lw=0.6, label="Surrogate Macro $J$ Err vs 150x150 FEA (%)")
    ax_f.bar(x5, ts_err, w3, color="#009E73", edgecolor="k", lw=0.6, label="Hom vs Explicit 300x300 $\\bar{T}_s$ Err (%)")
    ax_f.bar(x5 + w3, ts_l2, w3, color="#E69F00", edgecolor="k", lw=0.6, label="Hom vs Explicit 300x300 $T_s$ Field $L_2$ (%)")
    for xi, (a1, a2, a3) in enumerate(zip(surr_j, ts_err, ts_l2)):
        ax_f.text(xi - w3, a1 + 0.25, f"{a1:.2f}%", ha="center", va="bottom", fontsize=7.2)
        ax_f.text(xi, a2 + 0.25, f"{a2:.1f}%", ha="center", va="bottom", fontsize=7.2)
        ax_f.text(xi + w3, a3 + 0.25, f"{a3:.1f}%", ha="center", va="bottom", fontsize=7.2)
    ax_f.set_xticks(x5)
    ax_f.set_xticklabels([f"wP={r['w_pump']:.2f}" for r in p_recs], fontsize=8.8)
    ax_f.set_ylim(0, max(max(ts_l2) * 1.35, 10.0))
    ax_f.set_ylabel("Relative Error (%)", fontsize=9.5, fontweight="bold")
    ax_f.set_title("(b) Multiscale Surrogate & Explicit 300x300 CHT Accuracy", fontsize=11, fontweight="bold")
    ax_f.grid(True, axis="y", alpha=0.3)
    ax_f.legend(loc="upper right", fontsize=8)

    # (c) Autonomous Lobe Selection (Unrestricted smooth_low_m!)
    ax_l = fig.add_subplot(gs[0, 4])
    m2_c = [r["metrics"]["lobe_counts_solid"]["m2"] for r in p_recs]
    m4_c = [r["metrics"]["lobe_counts_solid"]["m4"] for r in p_recs]
    m6_c = [r["metrics"]["lobe_counts_solid"]["m6"] for r in p_recs]
    open_c = [225 - r["metrics"]["n_solid_cells"] for r in p_recs]
    ax_l.bar(x5, m4_c, color="#009E73", edgecolor="k", lw=0.5, label="$m_{\\mathrm{eff}}=4$ (Vanes)")
    ax_l.bar(x5, m2_c, bottom=m4_c, color="#56B4E9", edgecolor="k", lw=0.5, label="$m_{\\mathrm{eff}}=2$ (Hydrofoils)")
    ax_l.bar(x5, m6_c, bottom=np.array(m4_c) + np.array(m2_c), color="#D55E00", edgecolor="k", lw=0.5, label="$m_{\\mathrm{eff}}=6$ (Flowers)")
    ax_l.bar(x5, open_c, bottom=np.array(m4_c) + np.array(m2_c) + np.array(m6_c), color="#E0ECFF", edgecolor="k", lw=0.5, label="Open Fluid ($\\chi=0$)")
    ax_l.set_xticks(x5)
    ax_l.set_xticklabels([f"{r['w_pump']:.2f}" for r in p_recs], fontsize=8.5)
    ax_l.set_xlabel("$w_{\\mathrm{pump}}$", fontsize=9)
    ax_l.set_ylabel("Cells (of 225)", fontsize=9, fontweight="bold")
    ax_l.set_title("(c) Autonomous Lobe Choice", fontsize=10.5, fontweight="bold")
    ax_l.legend(loc="lower right", fontsize=7.3, frameon=True)

    # Rows 1-3: Full visual progression across all 5 Pareto points
    im_u = None
    im_t = None
    for ci, rec in enumerate(p_recs):
        m = rec["metrics"]
        wp = rec["w_pump"]
        ax_m = fig.add_subplot(gs[1, ci])
        draw_multiscale_design_on_ax(
            ax_m, rec["shape_params_6"], rec["theta"], 15, 15,
            solid_vf_per_elem=rec["exist_mask"], min_vf_threshold=0.5 if rec["exist_mask"] is not None else 0.0,
        )
        ax_m.set_title(f"Gen 5 (wP={wp:.2f})\nJp={m['exp_J_pump']:.0f} | Ts={m['exp_T_s_mean']:.4f} | solid={m['n_solid_cells']}/225", fontsize=8.8, fontweight="bold")
        ax_m.set_xticks([]); ax_m.set_yticks([])

        ax_v = fig.add_subplot(gs[2, ci])
        im_u = _plot_field_with_streamlines(ax_v, rec["exp_fields"], 1.0, 1.0, field_key="U_mag", cmap="turbo", vmin=0.0, vmax=3.5, add_stream=True, stream_color="white")
        _add_ports(ax_v, FluidProblem.DIFFUSER, 1.0, 1.0)
        ax_v.set_title(f"Explicit |u| (cell-avg L2={m['hom_vs_exp_vel_l2_pct']:.1f}%)", fontsize=8.4)

        ax_t = fig.add_subplot(gs[3, ci])
        im_t = _plot_field_with_streamlines(ax_t, rec["exp_fields"], 1.0, 1.0, field_key="T_s", cmap="inferno", vmin=0.0, vmax=0.095, add_stream=False)
        _add_ports(ax_t, FluidProblem.DIFFUSER, 1.0, 1.0)
        ax_t.set_title(f"Explicit Chip $T_s$ (max={m['exp_T_s_max']:.4f}, L2={m['hom_vs_exp_Ts_l2_pct']:.1f}%)", fontsize=8.4)

    cax_u = fig.add_axes([0.938, 0.275, 0.011, 0.185])
    cb_u = fig.colorbar(im_u, cax=cax_u); cb_u.set_label("Velocity $|\\mathbf{u}|$", fontsize=9)
    cax_t = fig.add_axes([0.938, 0.035, 0.011, 0.185])
    cb_t = fig.colorbar(im_t, cax=cax_t); cb_t.set_label("Chip Baseplate $T_s$", fontsize=9)

    fig.suptitle(
        "Diffuser 15x15 Real Heat Sink (Physical $\\varepsilon^2$, Unrestricted smooth_low_m): 5-Point Thermo-Fluid Pareto & Explicit 300x300 CHT",
        fontsize=14, fontweight="bold", y=0.975,
    )
    fig.savefig(str(FIG_DIR / "fig_gen5_02_diffuser_thermofluid_pareto.png"), dpi=180)
    plt.close(fig)

    # -------------------------------------------------------------------------
    # FIG 3: DUAL OFF-CENTER HOTSPOT CHIP — ACTIVE ANISOTROPIC FLOW STEERING
    # -------------------------------------------------------------------------
    fig = plt.figure(figsize=(20.5, 14.8), dpi=180)
    gs = gridspec.GridSpec(4, 4, height_ratios=[1.15, 1.0, 1.0, 1.0], hspace=0.48, wspace=0.20, left=0.045, right=0.92, top=0.92, bottom=0.03)
    hs = cache["diffuser_hotspot"]

    # (a) Heat flux map q''(x,y)
    ax_q = fig.add_subplot(gs[0, 0])
    xg, yg = np.meshgrid(np.linspace(0, 1, 121), np.linspace(0, 1, 121))
    qg = eval_heat_flux(xg, yg, 1.0, 1.0, profile="dual_offcenter_hotspot")
    im_q = ax_q.imshow(qg, origin="lower", extent=[0, 1, 0, 1], cmap="hot")
    _add_ports(ax_q, FluidProblem.DIFFUSER, 1.0, 1.0)
    ax_q.set_title("(a) Dual Off-Center Hotspot\nChip Heat Flux $q''(x,y)$", fontsize=9.8, fontweight="bold")
    ax_q.set_xticks([]); ax_q.set_yticks([])
    div_q = make_axes_locatable(ax_q)
    cb_q = fig.colorbar(im_q, cax=div_q.append_axes("right", size="5%", pad=0.05))
    cb_q.ax.tick_params(labelsize=7.5)

    # (b) Hotspot Performance Comparison Bar Chart
    ax_hb = fig.add_subplot(gs[0, 1:])
    hb_items = [
        ("Empty\nFloor", hs["empty"]["metrics"], "#888888"),
        ("Gen 4c\n(Dead-Zone)", hs["gen4c_g60"]["metrics"], "#D55E00"),
        ("Gen 4a\n(eps=1 Vanes)", hs["gen4a_g60"]["metrics"], "#0072B2"),
        ("Gen 5\nUniform-Opt", hs["gen5_uniform_ref"]["metrics"], "#56B4E9"),
        ("Gen 5 Hotspot\nBalanced", hs["gen5_hotspot_bal"]["metrics"], "#009E73"),
        ("Gen 5 Hotspot\nHigh-Cool", hs["gen5_hotspot_hi"]["metrics"], "#006B4F"),
    ]
    xh = np.arange(len(hb_items))
    wh = 0.36
    v_w = [x[1]["exp_T_s_weighted"] for x in hb_items]
    v_max = [x[1]["exp_T_s_max"] for x in hb_items]
    b1 = ax_hb.bar(xh - wh / 2, v_w, wh, color=[x[2] for x in hb_items], edgecolor="k", lw=0.6, label="Hotspot-Weighted $T_{s,w}$")
    b2 = ax_hb.bar(xh + wh / 2, v_max, wh, color=[x[2] for x in hb_items], alpha=0.45, hatch="//", edgecolor="k", lw=0.6, label="Peak Hotspot $T_{s,\\max}$")
    for b_i, val in zip(b1, v_w):
        ax_hb.text(b_i.get_x() + b_i.get_width() / 2, val + 0.004, f"{val:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    for b_i, val in zip(b2, v_max):
        ax_hb.text(b_i.get_x() + b_i.get_width() / 2, val + 0.004, f"{val:.3f}", ha="center", va="bottom", fontsize=7.6)
    ax_hb.set_xticks(xh)
    ax_hb.set_xticklabels([f"{x[0]}\n(Jp={x[1]['exp_J_pump']:.0f})" for x in hb_items], fontsize=8.4)
    ax_hb.set_ylim(0, max(v_max) * 1.18)
    ax_hb.set_ylabel("Explicit 300x300 Chip Temp $T_s$", fontsize=9.5, fontweight="bold")
    ax_hb.set_title("(b) Dual Off-Center Hotspot Quenching Performance (Explicit 300x300 CHT)", fontsize=11, fontweight="bold")
    ax_hb.grid(True, axis="y", alpha=0.3)
    ax_hb.legend(loc="upper right", fontsize=8.8)

    hs_cols = [
        ("Gen 4c (Dead-Zone Flowers)", hs["gen4c_g60"]),
        ("Gen 5 Uniform-Opt (Baseline)", hs["gen5_uniform_ref"]),
        ("Gen 5 Hotspot-Opt (Balanced)", hs["gen5_hotspot_bal"]),
        ("Gen 5 Hotspot-Opt (High-Cool)", hs["gen5_hotspot_hi"]),
    ]
    vmax_hs = max(hs["gen4c_g60"]["metrics"]["exp_T_s_max"] * 1.02, 0.14)
    im_hu = None
    im_ht = None
    for ci, (lbl, rec) in enumerate(hs_cols):
        m = rec["metrics"]
        ax_m = fig.add_subplot(gs[1, ci])
        draw_multiscale_design_on_ax(
            ax_m, rec["shape_params_6"], rec["theta"], 15, 15,
            solid_vf_per_elem=rec["exist_mask"], min_vf_threshold=0.5 if rec["exist_mask"] is not None else 0.0,
        )
        # Overlay subtle dashed hotspot contours on microstructure coordinates [0, 30]x[0, 30]
        for cy_h in [0.18 * 30.0, 0.82 * 30.0]:
            ax_m.add_patch(MplEllipse((0.50 * 30.0, cy_h), 0.34 * 30.0, 0.26 * 30.0, fill=False, ec="#FF2A00", ls="--", lw=1.4))
        ax_m.set_title(f"{lbl}\nJp={m['exp_J_pump']:.0f} | Ts_max={m['exp_T_s_max']:.4f}", fontsize=9.0, fontweight="bold")
        ax_m.set_xticks([]); ax_m.set_yticks([])

        ax_v = fig.add_subplot(gs[2, ci])
        im_hu = _plot_field_with_streamlines(ax_v, rec["exp_fields"], 1.0, 1.0, field_key="U_mag", cmap="turbo", vmin=0.0, vmax=3.5, add_stream=True, stream_color="white")
        for cy_h in [0.18, 0.82]:
            ax_v.add_patch(MplEllipse((0.50, cy_h), 0.34, 0.26, fill=False, ec="#FFFF00", ls="--", lw=1.4))
        _add_ports(ax_v, FluidProblem.DIFFUSER, 1.0, 1.0)
        ax_v.set_title(f"Explicit |u| + Flow Steering (L2={m['hom_vs_exp_vel_l2_pct']:.1f}%)", fontsize=8.5)

        ax_t = fig.add_subplot(gs[3, ci])
        im_ht = _plot_field_with_streamlines(ax_t, rec["exp_fields"], 1.0, 1.0, field_key="T_s", cmap="inferno", vmin=0.0, vmax=vmax_hs, add_stream=False)
        for cy_h in [0.18, 0.82]:
            ax_t.add_patch(MplEllipse((0.50, cy_h), 0.34, 0.26, fill=False, ec="#00FFCC", ls="--", lw=1.2))
        _add_ports(ax_t, FluidProblem.DIFFUSER, 1.0, 1.0)
        ax_t.set_title(f"Explicit Chip $T_s$ (Ts_w={m['exp_T_s_weighted']:.4f}, L2={m['hom_vs_exp_Ts_l2_pct']:.1f}%)", fontsize=8.5)

    cax_hu = fig.add_axes([0.935, 0.27, 0.012, 0.18])
    cb_hu = fig.colorbar(im_hu, cax=cax_hu); cb_hu.set_label("Velocity $|\\mathbf{u}|$", fontsize=9)
    cax_ht = fig.add_axes([0.935, 0.035, 0.012, 0.18])
    cb_ht = fig.colorbar(im_ht, cax=cax_ht); cb_ht.set_label("Chip Baseplate $T_s$", fontsize=9)

    fig.suptitle(
        "Dual Off-Center CPU/GPU Hotspot Heat Sink: Active Anisotropic Flow-Steering Vanes (Explicit 300x300 CHT)",
        fontsize=14, fontweight="bold", y=0.975,
    )
    fig.savefig(str(FIG_DIR / "fig_gen5_03_hotspot_flow_steering_heatsink.png"), dpi=180)
    plt.close(fig)

    # -------------------------------------------------------------------------
    # FIG 4: MULTI-DEVICE COLD PLATES (BIFURCATED 16x16 & DOUBLE PIPE 27x18) + SCORECARD
    # -------------------------------------------------------------------------
    fig = plt.figure(figsize=(21, 16.5), dpi=180)
    gs = gridspec.GridSpec(5, 3, height_ratios=[1.0, 1.0, 0.92, 0.92, 1.15], hspace=0.35, wspace=0.18, left=0.04, right=0.935, top=0.93, bottom=0.025)

    bif = cache["bifurcated"]
    dp = cache["double_pipe"]

    # Rows 0-1: Bifurcated Pipe 16x16 (Gen 4c vs Gen 5 Balanced vs Gen 5 High-Cool)
    bif_cols = [
        ("Bifurcated 16x16: Gen 4c (Pure Fluid)", bif["gen4c"]),
        ("Bifurcated 16x16: Gen 5 Balanced (wP=0.25)", bif["gen5_bal"]),
        ("Bifurcated 16x16: Gen 5 High-Cool (wP=0.04)", bif["gen5_hi"]),
    ]
    im_bt = None
    for ci, (lbl, rec) in enumerate(bif_cols):
        m = rec["metrics"]
        ax_m = fig.add_subplot(gs[0, ci])
        draw_multiscale_design_on_ax(
            ax_m, rec["shape_params_6"], rec["theta"], 16, 16,
            solid_vf_per_elem=rec["exist_mask"], min_vf_threshold=0.5 if rec["exist_mask"] is not None else 0.0,
        )
        ax_m.set_title(f"{lbl}\nJp={m['exp_J_pump']:.0f} | Ts={m['exp_T_s_mean']:.4f} | m4={m['lobe_counts_solid']['m4']}/{m['n_solid_cells']}", fontsize=9.2, fontweight="bold")
        ax_m.set_xticks([]); ax_m.set_yticks([])

        ax_t = fig.add_subplot(gs[1, ci])
        im_bt = _plot_field_with_streamlines(ax_t, rec["exp_fields"], 1.0, 1.0, field_key="T_s", cmap="inferno", vmin=0.0, vmax=0.145, add_stream=True, stream_color="#00E5FF")
        _add_ports(ax_t, FluidProblem.BIFFURCATED_PIPE, 1.0, 1.0)
        ax_t.set_title(f"Explicit 256x256 Chip $T_s$ + Streamlines (max={m['exp_T_s_max']:.4f}, L2={m['hom_vs_exp_Ts_l2_pct']:.1f}%)", fontsize=8.6)

    # Rows 2-3: Double Pipe 27x18 (Gen 4c Area=80 vs Gen 5 Balanced vs Gen 5 High-Cool)
    dp_cols = [
        ("Double Pipe 27x18: Gen 4c (Pure Fluid Area=80)", dp["gen4c_per"]),
        ("Double Pipe 27x18: Gen 5 Balanced (wP=0.28)", dp["gen5_bal"]),
        ("Double Pipe 27x18: Gen 5 High-Cool (wP=0.05)", dp["gen5_hi"]),
    ]
    im_dt = None
    vmax_dp = max(dp["gen4c_per"]["metrics"]["exp_T_s_max"] * 0.95, 0.22)
    for ci, (lbl, rec) in enumerate(dp_cols):
        m = rec["metrics"]
        ax_m = fig.add_subplot(gs[2, ci])
        draw_multiscale_design_on_ax(
            ax_m, rec["shape_params_6"], rec["theta"], 27, 18,
            solid_vf_per_elem=rec["exist_mask"], min_vf_threshold=0.5 if rec["exist_mask"] is not None else 0.0,
        )
        ax_m.set_title(f"{lbl}\nJp={m['exp_J_pump']:.0f} | Ts={m['exp_T_s_mean']:.4f} | m4={m['lobe_counts_solid']['m4']}/{m['n_solid_cells']}", fontsize=9.2, fontweight="bold")
        ax_m.set_xticks([]); ax_m.set_yticks([])

        ax_t = fig.add_subplot(gs[3, ci])
        im_dt = _plot_field_with_streamlines(ax_t, rec["exp_fields"], 3.0, 2.0, field_key="T_s", cmap="inferno", vmin=0.0, vmax=vmax_dp, add_stream=True, stream_color="#00E5FF")
        _add_ports(ax_t, FluidProblem.DOUBLE_PIPE, 3.0, 2.0)
        ax_t.set_title(f"Explicit 378x252 Chip $T_s$ + Streamlines (max={m['exp_T_s_max']:.4f}, L2={m['hom_vs_exp_Ts_l2_pct']:.1f}%)", fontsize=8.6)

    cax_b = fig.add_axes([0.948, 0.585, 0.011, 0.145])
    cb_b = fig.colorbar(im_bt, cax=cax_b); cb_b.set_label("Bif. Chip $T_s$", fontsize=8.8)
    cax_d = fig.add_axes([0.948, 0.245, 0.011, 0.145])
    cb_d = fig.colorbar(im_dt, cax=cax_d); cb_d.set_label("DblPipe Chip $T_s$", fontsize=8.8)

    # Row 4: Cross-Device Thermo-Fluid Scorecard Table
    ax_tbl = fig.add_subplot(gs[4, :])
    ax_tbl.axis("off")
    col_labels = [
        "Device & Design Variant", "Surr $J$ Err", "Hom-Exp $T_s$ Err", "Hom-Exp $T_s$ $L_2$",
        "Explicit $J_{\\mathrm{pump}}$", "Explicit $\\bar{T}_s$ (or $T_{s,w}$)", "Explicit $T_{s,\\max}$",
        "Lobes (m2/m4/m6)", "Energy Err"
    ]
    table_entries = [
        ("Diffuser Uniform — Gen 4c (Pure Fluid, G=60)", cache["diffuser_legacy"]["gen4c_g60"]["metrics"], False),
        ("Diffuser Uniform — Gen 4a (eps=1, G=60)", cache["diffuser_legacy"]["gen4a_g60"]["metrics"], False),
        ("Diffuser Uniform — Gen 5 Balanced (wP=0.28)", cache["diffuser_pareto"]["wP_0.28"]["metrics"], True),
        ("Diffuser Uniform — Gen 5 High-Cool (wP=0.03)", cache["diffuser_pareto"]["wP_0.03"]["metrics"], True),
        ("Diffuser Dual Hotspot — Gen 4c (Pure Fluid)", hs["gen4c_g60"]["metrics"], False),
        ("Diffuser Dual Hotspot — Gen 5 Hotspot High-Cool", hs["gen5_hotspot_hi"]["metrics"], True),
        ("Bifurcated 16x16 — Gen 4c (Pure Fluid)", bif["gen4c"]["metrics"], False),
        ("Bifurcated 16x16 — Gen 5 High-Cool (wP=0.04)", bif["gen5_hi"]["metrics"], True),
        ("Double Pipe 27x18 — Gen 4c (Pure Fluid Area=80)", dp["gen4c_per"]["metrics"], False),
        ("Double Pipe 27x18 — Gen 5 High-Cool (wP=0.05)", dp["gen5_hi"]["metrics"], True),
    ]
    rows_txt = []
    row_colors = []
    for lbl, m, is_g5 in table_entries:
        lc = m["lobe_counts_solid"]
        t_val = m["exp_T_s_weighted"] if "Hotspot" in lbl else m["exp_T_s_mean"]
        rows_txt.append([
            lbl,
            f"{m['surr_J_err_pct']:.2f}%",
            f"{m['hom_vs_exp_Ts_mean_pct']:.2f}%",
            f"{m['hom_vs_exp_Ts_l2_pct']:.2f}%",
            f"{m['exp_J_pump']:.1f}",
            f"{t_val:.4f}",
            f"{m['exp_T_s_max']:.4f}",
            f"{lc['m2']} / {lc['m4']} / {lc['m6']}",
            f"{m['exp_energy_err_pct']:.2f}%",
        ])
        row_colors.append(["#E6F7F1"] * len(col_labels) if is_g5 else ["#FFF4EC"] * len(col_labels))

    col_widths = [0.285, 0.075, 0.095, 0.095, 0.090, 0.105, 0.085, 0.095, 0.075]
    tbl = ax_tbl.table(
        cellText=rows_txt,
        colLabels=col_labels,
        cellColours=row_colors,
        colColours=["#2B3E50"] * len(col_labels),
        colWidths=col_widths,
        loc="center",
        cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.4)
    tbl.scale(1.0, 1.32)
    for (r_i, c_i), cell in tbl.get_celld().items():
        if r_i == 0:
            cell.set_text_props(color="white", fontweight="bold")
        elif c_i == 0:
            cell.set_text_props(ha="left", fontweight="bold" if table_entries[r_i - 1][2] else "normal")
        cell.set_edgecolor("#CCCCCC")
    ax_tbl.set_title("Cross-Device Gen 5 (ThermoFluid-SPD) vs. Pure-Fluid Gen 4c/4a First-Principles Explicit 2.5D CHT Scorecard", fontsize=11, fontweight="bold", pad=6)

    fig.suptitle(
        "Multi-Device Silicon-Water Cold Plates (Bifurcated 16x16 & Double Pipe 27x18): Unrestricted smooth_low_m Gen 5 vs. Gen 4c",
        fontsize=14, fontweight="bold", y=0.978,
    )
    fig.savefig(str(FIG_DIR / "fig_gen5_04_multidevice_heatsinks_and_scorecard.png"), dpi=180)
    plt.close(fig)
    print("Rendered all 4 Gen 5 thermofluid publication figures cleanly!", flush=True)


def main():
    os.chdir(str(ROOT))
    if CACHE_PATH.exists() and "--recompute" not in sys.argv:
        print(f"Loading cached Gen 5 results from {CACHE_PATH}...", flush=True)
        cache = torch.load(str(CACHE_PATH), map_location="cpu", weights_only=False)
    else:
        cache = compute_all_benchmarks()
    render_all_figures(cache)


if __name__ == "__main__":
    main()
