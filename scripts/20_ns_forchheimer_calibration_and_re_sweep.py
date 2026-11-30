"""Step 20: First-Principles Forchheimer Calibration & Reynolds Sweep (Re in {0, 50, 150, 300}).

Quantifies the exact impact of fluid inertia (Navier-Stokes convection + micro-pillar wake separation
+ quadratic Forchheimer drag) across Re in {0, 50, 150, 300} on the [0, 2]^2 Diffuser (eps = 2/15):
  1. Evaluates 6 canonical geometries (Empty Diffuser, Square/HexEA/HexEP Circles v_s=0.25,
     Square/HexEA 6-Lobes v_s=0.12) on Ground-Truth 300x300 Explicit Navier-Stokes + Explicit
     2-Layer Multi-Hotspot CHT (Pe=80, k_b_tb=4.0, asymmetric 3-core die).
  2. Calibrates the single physical Ward-Forchheimer constant c_F (comparing Stokes vs NS(c_F=0)
     vs NS+Forchheimer(c_F*)) against 300x300 Explicit NS pumping power J_fs(Re).
  3. Verifies our 2-layer series-parallel thermal model (fitting/checking h_lat at Pe=80) under the
     exact asymmetric 3-hotspot die heat flux q(x, y) across Re=0..300.
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys
import time
import json
import numpy as np
import torch
from scipy.optimize import minimize_scalar
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from importlib import import_module

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))

from tomas import supershape as ss
from tomas.homogenizer import homogenize_batch_parallel, hex_lattice_dims
from tomas.fluid_solver import Q2Q1Mesh, BoundingBox, FluidProblem
from tomas.ns_fluid_solver import (
    FastNSFluidSolver,
    solve_explicit_diffuser_ns_from_polygons,
)
from tomas.thermal_solver import (
    FastThermalSolver,
    maxwell_garnett_2d_conductivity,
    solve_explicit_2layer_cht,
    make_multihotspot_flux,
)

step16 = import_module("16_hex_fullscale_explicit_stokes")
step17 = import_module("17_eps_scaling_verification_and_opt")
step18 = import_module("18_thermal_fluid_coupled_opt")

build_physical_polygons = step16.build_physical_polygons
build_lattice_centers_and_scale = step17.build_lattice_centers_and_scale
compute_h_eff_torch = step18.compute_h_eff_torch

# Shared multi-hotspot cold-plate physical constants (Pe=80, k_b_tb=4.0 -> sharp hotspots!)
EPS_PHYS = 2.0 / 15.0
PECLET_HS = 80.0
K_BASE_TB_HS = 4.0
K_F = 1.0
K_S = 25.0
H_PIN = 0.25
G_F = 2.0 * K_F / H_PIN
G_S = 2.0 * K_S / H_PIN


def main():
    t_all = time.time()
    res_dir = os.path.join(REPO_ROOT, "results")
    fig_dir = os.path.join(REPO_ROOT, "figures")
    os.makedirs(res_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    re_list = [0.0, 50.0, 150.0, 300.0]
    mesh = Q2Q1Mesh(15, 15, BoundingBox(0.0, 0.0, 2.0, 2.0))
    tsolver = FastThermalSolver(
        mesh, FluidProblem.DIFFUSER, peclet=PECLET_HS, k_base_tb=K_BASE_TB_HS, q_base=make_multihotspot_flux
    )
    lx_h, ly_h, _ = hex_lattice_dims("equal_area")

    cases = [
        ("Empty Diffuser", "empty", None),
        ("Sq Circle vs=0.25", "square", np.array([[0.5642, 0.5642, 2.0, 2.0, 2.0, 2.0]])),
        ("HexEA Circle vs=0.25", "hex_eq_area", np.array([[0.5642, 0.5642, 2.0, 2.0, 2.0, 2.0]])),
        ("HexEP Circle vs=0.25", "hex_eq_pitch", np.array([[0.5642, 0.5642, 2.0, 2.0, 2.0, 2.0]])),
        ("Sq 6-Lobe vs=0.12", "square", np.array([[0.64, 0.64, 3.0, 2.4, 7.0, 7.0]])),
        ("HexEA 6-Lobe vs=0.12", "hex_eq_area", np.array([[0.64, 0.64, 3.0, 2.4, 7.0, 7.0]])),
    ]

    # Precompute unit-cell permeability & polygons for each case
    case_meta = []
    for cname, lmode, sp6_1 in cases:
        if lmode == "empty":
            case_meta.append({
                "name": cname, "lattice": "empty", "vf": 0.0, "a_s": 0.0,
                "C": np.array([1e6, 1e6, 0.0]), "polys": [], "num_pillars": 0,
            })
            continue
        is_sq = lmode == "square"
        is_ep = lmode.endswith("eq_pitch")
        perm_sc = float(np.sqrt(3.0) / 2.0) if is_ep else 1.0
        perim_m = float(np.sqrt(2.0 / np.sqrt(3.0))) if is_ep else 1.0

        mstr = ss.SuperShapes.from_6params(sp6_1)
        p1, _ = ss.super_shape_to_shapely_polygon(mstr, shape_rotation_rad=np.array([0.0]), prune_out_intersecting_shapes=False)
        vf1 = float(p1[0].area / 4.0)
        per1 = float(p1[0].length / 4.0)
        if is_sq:
            d1 = ss.project_shapely_polygons_to_density(p1, nelx=150, nely=150)
            c0, c1, c01, _ = homogenize_batch_parallel(d1, lx=1.0, ly=1.0, phi=90.0, exact_integral=False, num_workers=1)
        else:
            d1 = ss.project_shapely_polygons_to_hex_density(p1, nelx=150, nely=150, lx=lx_h, ly=ly_h, phi=60.0)
            c0, c1, c01, _ = homogenize_batch_parallel(d1, lx=lx_h, ly=ly_h, phi=60.0, exact_integral=True, num_workers=1)
        C_sc = np.array([perm_sc * c0[0], perm_sc * c1[0], perm_sc * c01[0]], dtype=np.float64)

        centers, sc_phys, _ = build_lattice_centers_and_scale(lmode, 15, 2.0, 2.0)
        sp_all = np.repeat(sp6_1, len(centers), axis=0)
        th_all = np.zeros(len(centers), dtype=np.float64)
        polys_p, G_fs, vf_fs = build_physical_polygons(centers, sp_all, th_all, sc_phys, 2.0, 2.0)
        a_s_val = float((mesh.elem_dx * 2.0 * perim_m * per1) / (mesh.elem_dx * mesh.elem_dy))
        case_meta.append({
            "name": cname, "lattice": lmode, "vf": vf1, "a_s": a_s_val,
            "C": C_sc, "polys": polys_p, "num_pillars": int(len(centers)),
            "G_fs": G_fs, "vf_fs": vf_fs,
        })

    # =========================================================================
    # 1. Ground-Truth 300x300 Explicit Navier-Stokes + 3-Hotspot CHT across Re in {0, 50, 150, 300}
    # =========================================================================
    print("=== [20A] Ground-Truth 300x300 Explicit NS + 3-Hotspot CHT Sweep (Re=0..300) ===", flush=True)
    explicit_results = {m["name"]: {} for m in case_meta}
    empty_fields_for_plot = {}

    for m in case_meta:
        cname = m["name"]
        print(f"\n--- Geometry: {cname} ({m['num_pillars']} pins, v_s={m['vf']:.3f}) ---", flush=True)
        for re_val in re_list:
            fs_ns = solve_explicit_diffuser_ns_from_polygons(
                m["polys"], reynolds=re_val, nx=300, ny=300, lx=2.0, ly=2.0, clear_io_cols=True
            )
            fs_cht = solve_explicit_2layer_cht(
                fs_ns["ux"], fs_ns["uy"], fs_ns["fluid_mask"], lx=2.0, ly=2.0,
                peclet=PECLET_HS, k_base_tb=K_BASE_TB_HS, k_f=K_F, k_s=K_S, h_pin=H_PIN,
                q_base=make_multihotspot_flux,
            )
            explicit_results[cname][str(int(re_val))] = {
                "reynolds": re_val,
                "J_fs": fs_ns["J_fullscale"],
                "max_vel": fs_ns["max_velocity"],
                "newton_iters": fs_ns["newton_iters"],
                "final_res_inf": fs_ns["final_res_inf"],
                "ns_sec": fs_ns["solve_sec"],
                "mean_T_s": fs_cht["mean_T_s"],
                "p12_T_s": fs_cht["p12_T_s"],
                "max_T_s": fs_cht["max_T_s"],
                "Nu_eff": fs_cht["Nu_eff"],
            }
            if cname in ("Empty Diffuser", "HexEA Circle vs=0.25") and re_val in (0.0, 300.0):
                empty_fields_for_plot[(cname, int(re_val))] = (fs_ns, fs_cht)
            j0 = explicit_results[cname]["0"]["J_fs"]
            ratio = fs_ns["J_fullscale"] / max(j0, 1e-12)
            print(
                f"  [Re={int(re_val):3d}] J_fs={fs_ns['J_fullscale']:8.1f} ({ratio:.3f}x Stokes) | "
                f"max|u|={fs_ns['max_velocity']:.2f} | iters={fs_ns['newton_iters']:2d} ({fs_ns['solve_sec']:4.1f}s) | "
                f"3-HS: max_Ts={fs_cht['max_T_s']:.4f}, p12_Ts={fs_cht['p12_T_s']:.4f}, mean_Ts={fs_cht['mean_T_s']:.4f}",
                flush=True,
            )

    # =========================================================================
    # 2. Calibrate Single Physical Forchheimer Constant c_F against 300x300 Explicit NS!
    # =========================================================================
    print("\n=== [20B] Calibrating Ward-Forchheimer Inertial Constant c_F vs Explicit NS ===", flush=True)
    ns_solvers = {
        re_v: FastNSFluidSolver(mesh, FluidProblem.DIFFUSER, reynolds=re_v, cell_scale_eps=EPS_PHYS)
        for re_v in re_list
    }
    pin_cases = [m for m in case_meta if m["lattice"] != "empty"]

    def eval_macro_ns_for_cF(c_f_val: float):
        errs = []
        table = {}
        with torch.no_grad():
            for m in case_meta:
                cname = m["name"]
                table[cname] = {}
                c0 = torch.full((225,), m["C"][0], dtype=torch.float64)
                c1 = torch.full((225,), m["C"][1], dtype=torch.float64)
                c01 = torch.full((225,), m["C"][2], dtype=torch.float64)
                vs_t = torch.full((225,), m["vf"], dtype=torch.float64)
                eps_use = 1.0 if m["lattice"] == "empty" else EPS_PHYS
                for re_v in re_list:
                    ns_solvers[re_v].reset_warm_start()
                    J_m, S_m = ns_solvers[re_v].solve_and_objective_tensor(
                        c0, c1, c01, solid_vf=vs_t, c_F=float(c_f_val), cell_scale_eps=eps_use
                    )
                    j_fs = explicit_results[cname][str(int(re_v))]["J_fs"]
                    table[cname][str(int(re_v))] = {
                        "J_hom": float(J_m.item()), "J_fs": j_fs,
                        "S_macro": S_m.detach(),
                        "rel_err_pct": float(100.0 * (J_m.item() - j_fs) / j_fs),
                    }
                    # Fit c_F on inertial drag ENHANCEMENT ratio J(Re)/J(0) across pin arrays (eliminates finite-eps offset!)
                    if m["lattice"] != "empty" and re_v > 0.0:
                        r_hom = J_m.item() / table[cname]["0"]["J_hom"]
                        r_fs = j_fs / explicit_results[cname]["0"]["J_fs"]
                        errs.append(((r_hom - r_fs) / r_fs) ** 2)
        return float(np.sqrt(np.mean(errs))), table

    rmse_cf0, tbl_cf0 = eval_macro_ns_for_cF(0.0)
    opt_cf = minimize_scalar(lambda x: eval_macro_ns_for_cF(x)[0], bounds=(0.0, 0.80), method="bounded")
    c_F_fit = float(opt_cf.x)
    rmse_cf_fit, tbl_cf_fit = eval_macro_ns_for_cF(c_F_fit)
    print(f"  => Inertial ratio RMSE (c_F=0.00, pure macro NS): {100.0 * rmse_cf0:.2f}%", flush=True)
    print(f"  => Fitted Ward-Forchheimer c_F = {c_F_fit:.4f} => Inertial ratio RMSE = {100.0 * rmse_cf_fit:.2f}%", flush=True)

    for m in pin_cases:
        cname = m["name"]
        r_fs_300 = explicit_results[cname]["300"]["J_fs"] / explicit_results[cname]["0"]["J_fs"]
        r_cf0_300 = tbl_cf0[cname]["300"]["J_hom"] / tbl_cf0[cname]["0"]["J_hom"]
        r_fit_300 = tbl_cf_fit[cname]["300"]["J_hom"] / tbl_cf_fit[cname]["0"]["J_hom"]
        print(f"     {cname:21s} @ Re=300: Explicit J/J0={r_fs_300:.3f}x | Macro(cF=0)={r_cf0_300:.3f}x | Macro(cF={c_F_fit:.3f})={r_fit_300:.3f}x", flush=True)

    # =========================================================================
    # 3. Calibrate/Verify h_lat under Asymmetric 3-Hotspot Die (Pe=80, k_b_tb=4.0, Re=0..300)
    # =========================================================================
    print("\n=== [20C] Verifying/Calibrating 2-Layer Thermal h_lat on Asymmetric 3-Hotspot Die (Pe=80) ===", flush=True)

    def hs_thermal_loss(h_lat_c: float):
        errs = []
        with torch.no_grad():
            for m in pin_cases:
                cname = m["name"]
                vf_t = torch.full((225,), m["vf"], dtype=torch.float64)
                as_t = torch.full((225,), m["a_s"], dtype=torch.float64)
                h_t = compute_h_eff_torch(vf_t, as_t, h_lat=float(h_lat_c))
                k_t = maxwell_garnett_2d_conductivity(vf_t, k_f=K_F, k_s=K_S)
                for re_v in [0.0, 150.0, 300.0]:
                    S_m = tbl_cf_fit[cname][str(int(re_v))]["S_macro"]
                    _, Ts_n, _ = tsolver.solve_and_objective(S_m, h_t, k_t)
                    p12_hom = float(torch.pow(torch.sum(tsolver.area_weights_norm_t * torch.pow(torch.clamp(Ts_n, min=1e-12), 12.0)), 1.0 / 12.0).item())
                    p12_fs = explicit_results[cname][str(int(re_v))]["p12_T_s"]
                    errs.append(((p12_hom - p12_fs) / p12_fs) ** 2)
        return float(np.sqrt(np.mean(errs)))

    opt_h_hs = minimize_scalar(hs_thermal_loss, bounds=(1.0, 45.0), method="bounded")
    h_lat_hs = float(opt_h_hs.x)
    print(f"  => Fitted 3-Hotspot h_lat (Pe=80) = {h_lat_hs:.4f} (p12_T_s Rel RMSE = {100.0 * opt_h_hs.fun:.2f}%)", flush=True)

    hs_cal_records = []
    with torch.no_grad():
        for m in case_meta:
            cname = m["name"]
            vf_t = torch.full((225,), m["vf"], dtype=torch.float64)
            as_t = torch.full((225,), m["a_s"], dtype=torch.float64)
            h_t = compute_h_eff_torch(vf_t, as_t, h_lat=h_lat_hs)
            k_t = maxwell_garnett_2d_conductivity(vf_t, k_f=K_F, k_s=K_S)
            for re_v in [0.0, 150.0, 300.0]:
                S_m = tbl_cf_fit[cname][str(int(re_v))]["S_macro"]
                mean_t, Ts_n, _ = tsolver.solve_and_objective(S_m, h_t, k_t)
                p12_h = float(torch.pow(torch.sum(tsolver.area_weights_norm_t * torch.pow(torch.clamp(Ts_n, min=1e-12), 12.0)), 1.0 / 12.0).item())
                max_h = float(Ts_n.max().item())
                er_fs = explicit_results[cname][str(int(re_v))]
                hs_cal_records.append({
                    "name": cname, "reynolds": re_v,
                    "p12_hom": p12_h, "p12_fs": er_fs["p12_T_s"],
                    "max_hom": max_h, "max_fs": er_fs["max_T_s"],
                    "mean_hom": float(mean_t.item()), "mean_fs": er_fs["mean_T_s"],
                    "rel_err_p12_pct": float(100.0 * (p12_h - er_fs["p12_T_s"]) / er_fs["p12_T_s"]),
                })
                if re_v in (0.0, 300.0):
                    print(f"     {cname:21s} Re={int(re_v):3d}: Hom p12={p12_h:.4f} (max={max_h:.4f}) vs Explicit p12={er_fs['p12_T_s']:.4f} (max={er_fs['max_T_s']:.4f}) | err={100*(p12_h-er_fs['p12_T_s'])/er_fs['p12_T_s']:+.2f}%", flush=True)

    for s in ns_solvers.values():
        s.close()
    tsolver.close()

    # Strip torch tensors before JSON dump
    tbl_cf0_clean = {k: {rk: {kk: vv for kk, vv in rv.items() if kk != "S_macro"} for rk, rv in v.items()} for k, v in tbl_cf0.items()}
    tbl_fit_clean = {k: {rk: {kk: vv for kk, vv in rv.items() if kk != "S_macro"} for rk, rv in v.items()} for k, v in tbl_cf_fit.items()}

    summary = {
        "physics_params": {
            "eps_phys": EPS_PHYS, "peclet": PECLET_HS, "k_base_tb": K_BASE_TB_HS,
            "k_f": K_F, "k_s": K_S, "h_pin": H_PIN, "re_list": re_list,
        },
        "forchheimer_calibration": {
            "c_F_fitted": c_F_fit,
            "ratio_rmse_cF0_pct": float(100.0 * rmse_cf0),
            "ratio_rmse_fitted_pct": float(100.0 * rmse_cf_fit),
        },
        "thermal_3hotspot_calibration": {
            "h_lat_fitted": h_lat_hs,
            "p12_rel_rmse_pct": float(100.0 * opt_h_hs.fun),
            "records": hs_cal_records,
        },
        "explicit_ns_cht_sweep": explicit_results,
        "macro_ns_cF0": tbl_cf0_clean,
        "macro_ns_fitted": tbl_fit_clean,
        "total_sec": float(time.time() - t_all),
    }
    with open(os.path.join(res_dir, "ns_forchheimer_calibration.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # =========================================================================
    # FIGURE: 4-Panel Inertial Calibration & Reynolds Sweep (Re=0..300)
    # =========================================================================
    fig = plt.figure(figsize=(15.8, 10.0), dpi=200)
    gs = GridSpec(2, 2, hspace=0.38, wspace=0.26)

    # (a) Inertial Drag Enhancement J(Re)/J(0) vs Re: Explicit NS vs Macro NS (c_F=0 vs Fitted c_F)
    ax = fig.add_subplot(gs[0, 0])
    cstyles = {
        "Sq Circle vs=0.25": ("-o", "#111827"),
        "HexEA Circle vs=0.25": ("-s", "#2563eb"),
        "HexEP Circle vs=0.25": ("-D", "#059669"),
        "Sq 6-Lobe vs=0.12": ("--^", "#9333ea"),
        "HexEA 6-Lobe vs=0.12": ("--v", "#d97706"),
    }
    for cname, (fmt, col) in cstyles.items():
        r_fs = [explicit_results[cname][str(int(r))]["J_fs"] / explicit_results[cname]["0"]["J_fs"] for r in re_list]
        r_fit = [tbl_fit_clean[cname][str(int(r))]["J_hom"] / tbl_fit_clean[cname]["0"]["J_hom"] for r in re_list]
        ax.plot(re_list, r_fs, fmt, color=col, lw=2.2, ms=6.5, label=f"{cname} (Explicit NS)")
        ax.plot(re_list, r_fit, ":", color=col, lw=1.7, ms=4, alpha=0.85)
    # Legend entry for dotted calibrated curve
    ax.plot([], [], "k:", lw=1.8, label=f"Macro NS+Forchheimer ($c_F={c_F_fit:.3f}$, RMSE={100*rmse_cf_fit:.1f}%)")
    ax.axhline(1.0, color="gray", ls="-.", lw=1.0, alpha=0.6, label="Stokes Baseline (Re=0, flat 1.0x)")
    ax.set_xlabel(r"Channel Reynolds Number $\mathrm{Re} = \rho U L_y / \mu$", fontsize=10)
    ax.set_ylabel(r"Inertial Pumping-Power Multiplier $J(\mathrm{Re}) / J(0)$", fontsize=10)
    ax.set_title("(a) Forchheimer Inertial Drag Multiplier vs $\\mathrm{Re}$\nSolid: $300\\times 300$ Explicit NS | Dotted: Macro NS-Forchheimer", fontsize=10.0, fontweight="bold")
    ax.grid(True, alpha=0.3); ax.legend(fontsize=7.3, loc="upper left")

    # (b) Asymmetric 3-Hotspot Calibration Parity (Hom p12_T_s vs Explicit 300x300 CHT p12_T_s across Re=0..300)
    ax = fig.add_subplot(gs[0, 1])
    for rec in hs_cal_records:
        col = "#ef4444" if rec["name"] == "Empty Diffuser" else ("#111827" if "Sq" in rec["name"] else ("#059669" if "HexEP" in rec["name"] else "#2563eb"))
        mk = {0.0: "o", 150.0: "s", 300.0: "^"}[rec["reynolds"]]
        ax.scatter(rec["p12_fs"], rec["p12_hom"], c=col, marker=mk, s=60, edgecolors="k", lw=0.5, zorder=5)
    vals_all = [r["p12_fs"] for r in hs_cal_records] + [r["p12_hom"] for r in hs_cal_records]
    lo, hi = min(vals_all) * 0.92, max(vals_all) * 1.06
    ax.plot([lo, hi], [lo, hi], "k-", lw=1.4, label="Exact Parity")
    ax.plot([lo, hi], [1.05 * lo, 1.05 * hi], "k:", lw=0.9, alpha=0.6, label="$\\pm 5\\%$ Band")
    ax.plot([lo, hi], [0.95 * lo, 0.95 * hi], "k:", lw=0.9, alpha=0.6)
    ax.scatter([], [], c="#111827", marker="o", s=50, label="Square | o:Re=0, s:Re=150, ^:Re=300")
    ax.scatter([], [], c="#2563eb", marker="s", s=50, label="Hex Eq-Area")
    ax.scatter([], [], c="#059669", marker="s", s=50, label="Hex Eq-Pitch")
    ax.scatter([], [], c="#ef4444", marker="^", s=50, label="Empty Diffuser")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel(r"Explicit $300\times 300$ NS+CHT Hot-Spot $T_{s,p12}$", fontsize=10)
    ax.set_ylabel(r"Macro Homogenized Hot-Spot $T_{s,p12}$", fontsize=10)
    ax.set_title(f"(b) 3-Hotspot Thermal Parity Across $\\mathrm{{Re}}=0..300$ ($\\mathrm{{Pe}}=80$)\nFitted $h_{{lat}}={h_lat_hs:.2f}$ (Rel RMSE = {100*opt_h_hs.fun:.2f}%)", fontsize=10.0, fontweight="bold")
    ax.grid(True, alpha=0.3); ax.legend(fontsize=7.6, loc="upper left")

    # (c) Empty Diffuser Flow Field Shift: Stokes Re=0 vs High-Re NS Re=300 + 3-Hotspot Contours!
    ax = fig.add_subplot(gs[1, 0])
    fs0, cht0 = empty_fields_for_plot[("Empty Diffuser", 0)]
    fs300, cht300 = empty_fields_for_plot[("Empty Diffuser", 300)]
    xg = np.linspace(0, 2, 301); yg = np.linspace(0, 2, 301)
    X2, Y2 = np.meshgrid(xg, yg)
    q_map = make_multihotspot_flux(X2, Y2)
    im = ax.imshow(fs300["U_mag"], origin="lower", extent=[0, 2, 0, 2], cmap="jet", vmin=0.0, vmax=3.2, interpolation="bilinear")
    cs = ax.contour(X2, Y2, q_map, levels=[1.5, 3.0, 4.5], colors="white", linewidths=1.3, linestyles="--")
    ax.clabel(cs, fmt="q=%.1f", fontsize=7.5, colors="white")
    ax.text(0.65, 1.58, "H1", color="white", fontweight="bold", ha="center", va="center", fontsize=9)
    ax.text(1.42, 0.42, "H2", color="white", fontweight="bold", ha="center", va="center", fontsize=9)
    ax.text(1.35, 1.38, "H3", color="white", fontweight="bold", ha="center", va="center", fontsize=9)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="|u| (Re=300)")
    ax.set_title(f"(c) Empty Diffuser Inertia at Re=300 & Asymmetric 3-Hotspot Die\nInertial Jet Misses Off-Axis H1/H2 ($J_{{fs}}$={fs300['J_fullscale']:.1f} vs Re=0:{fs0['J_fullscale']:.1f})", fontsize=9.8, fontweight="bold")
    ax.set_xlabel("x"); ax.set_ylabel("y")

    # (d) Empty Diffuser Chip Baseplate Hot-Spot Temperature T_s at Re=300
    ax = fig.add_subplot(gs[1, 1])
    im2 = ax.imshow(cht300["T_s"], origin="lower", extent=[0, 2, 0, 2], cmap="inferno", interpolation="bilinear")
    ax.contour(X2, Y2, q_map, levels=[2.0, 4.0], colors="cyan", linewidths=1.0, linestyles="--")
    plt.colorbar(im2, ax=ax, fraction=0.046, pad=0.04, label="$T_s$")
    ax.set_title(f"(d) Uncooled Empty-Diffuser Chip Baseplate $T_s$ at Re=300\nSevere Dead-Zone Peak $T_{{s,\\max}}$={cht300['max_T_s']:.3f} at H2 ($p12$={cht300['p12_T_s']:.3f})", fontsize=9.8, fontweight="bold")
    ax.set_xlabel("x"); ax.set_ylabel("y")

    fig.suptitle("Navier-Stokes-Brinkman-Forchheimer Calibration & Asymmetric 3-Hotspot Die Setup (Re = 0 .. 300)", fontsize=12.6, fontweight="bold", y=0.985)
    fig.savefig(os.path.join(fig_dir, "fig_ns_forchheimer_re_sweep.png"), bbox_inches="tight")
    plt.close(fig)
    print(f"\n=== Step 20 Complete in {time.time() - t_all:.1f}s! ===", flush=True)


if __name__ == "__main__":
    main()
