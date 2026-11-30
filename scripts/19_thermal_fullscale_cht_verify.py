"""Step 19: Ground-Truth 300x300 Explicit Stokes + Explicit 2-Layer CHT Verification of Thermal-Fluid Designs.

Evaluates the REAL explicit conjugate heat transfer & hydrodynamic performance of all 5 lattice
paradigms from Step 18 (across all 5 Pareto weights w_T in {0.15, 0.35, 0.55, 0.75, 0.90}) by:
  1. Reconstructing every micro-pillar on its TRUE physical lattice (inline Cartesian vs centered
     staggered hexagonal, margin_frac=0.0 clipped to [0, 2]^2).
  2. Solving 300x300 Explicit Q1-Q1 Stokes (271,803 DOFs) for exact explicit pumping power J_fs & velocity u_fs.
  3. Solving 300x300 Explicit 2-Layer CHT (181,202 DOFs) with resolved metal pins (k_s=25) + coolant (k_f=1)
     and ZERO empirical Nusselt correlation to obtain exact explicit baseplate temperature T_s,fs,
     coolant plume T_c,fs, hot-spot peak T_s,max, and effective Nusselt number Nu_fs!

Directly compares:
  - Homogenized Pareto vs Ground-Truth Explicit 300x300 CHT Pareto (proving BOTH hydraulic eps^2
    fidelity AND thermal CHT fidelity across the entire Pareto front!),
  - Square Inline vs Staggered Hexagonal (Eq-Area & Eq-Pitch, Local vs Global SPD) on REAL explicit
    pumping power vs chip cooling!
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
from importlib import import_module

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))

from tomas.fluid_solver import Q2Q1Mesh, BoundingBox, FluidProblem
from tomas.thermal_solver import solve_explicit_2layer_cht
from tomas.geom_optimizer import DirectOptConfig, evaluate_direct_shape_net_at_points

step16 = import_module("16_hex_fullscale_explicit_stokes")
step17 = import_module("17_eps_scaling_verification_and_opt")
step18 = import_module("18_thermal_fluid_coupled_opt")

solve_explicit_diffuser_stokes_from_polygons = step16.solve_explicit_diffuser_stokes_from_polygons
build_physical_polygons = step16.build_physical_polygons
build_lattice_centers_and_scale = step17.build_lattice_centers_and_scale


def main():
    t0 = time.time()
    data_dir = os.path.join(REPO_ROOT, "data")
    res_dir = os.path.join(REPO_ROOT, "results")
    fig_dir = os.path.join(REPO_ROOT, "figures")

    mesh = Q2Q1Mesh(15, 15, BoundingBox(0.0, 0.0, 2.0, 2.0))
    saved = torch.load(os.path.join(data_dir, "thermal_pareto_designs.pt"), weights_only=False)
    designs = saved["designs"]

    paradigms = [
        ("square", "Square (Inline)"),
        ("hex_local_eq_area", "Hex-Local Eq-Area"),
        ("hex_global_eq_area", "Hex-Global Eq-Area (SPD)"),
        ("hex_local_eq_pitch", "Hex-Local Eq-Pitch"),
        ("hex_global_eq_pitch", "Hex-Global Eq-Pitch (SPD)"),
    ]
    weights_int = [15, 35, 55, 75, 90]

    # Also solve 300x300 Explicit Empty Diffuser baseline (zero obstacles) for exact reference
    fs_empty = solve_explicit_diffuser_stokes_from_polygons([], nx=300, ny=300, lx=2.0, ly=2.0)
    cht_empty = solve_explicit_2layer_cht(
        fs_empty["ux"], fs_empty["uy"], fs_empty["fluid_mask"], lx=2.0, ly=2.0,
        peclet=step18.PECLET, k_base_tb=step18.K_BASE_TB, k_f=step18.K_F,
        k_s=step18.K_S, h_pin=step18.H_PIN, q_base=step18.Q_BASE,
    )
    print(f"=== Empty Diffuser 300x300 Explicit CHT: J_fs={fs_empty['J_fullscale']:.2f} | "
          f"mean_Ts={cht_empty['mean_T_s']:.5f} | max_Ts={cht_empty['max_T_s']:.5f} | Nu={cht_empty['Nu_eff']:.2f} ===", flush=True)

    out_summary = {
        "empty_explicit_cht": {
            "J_fs": fs_empty["J_fullscale"],
            "mean_T_s": cht_empty["mean_T_s"],
            "max_T_s": cht_empty["max_T_s"],
            "Nu_eff": cht_empty["Nu_eff"],
        },
        "explicit_pareto": {},
    }
    field_cache = {}  # Store full 300x300 fields at w_T=0.55 and w_T=0.75 for publication visual comparison

    for lmode, label in paradigms:
        print(f"\n=== 300x300 Explicit Stokes + Explicit 2-Layer CHT: {label} ({lmode}) ===", flush=True)
        centers, sc_phys, _ = build_lattice_centers_and_scale(lmode, 15, 2.0, 2.0)
        rows = []
        for wt_i in weights_int:
            rec = designs[f"{lmode}__wT{wt_i}"]
            fin = rec["final"]
            if lmode == "square":
                sp6_c = fin["shape_params_6"]
                th_c = fin["theta"]
            else:
                cfg_t = DirectOptConfig(**rec["cfg_dict"])
                sp6_c, th_c = evaluate_direct_shape_net_at_points(rec["state_dict"], mesh, cfg_t, centers)

            polys_p, G_fs, vf_fs = build_physical_polygons(centers, sp6_c, th_c, sc_phys, 2.0, 2.0)
            fs_f = solve_explicit_diffuser_stokes_from_polygons(polys_p, nx=300, ny=300, lx=2.0, ly=2.0, clear_io_cols=True)
            fs_t = solve_explicit_2layer_cht(
                fs_f["ux"], fs_f["uy"], fs_f["fluid_mask"], lx=2.0, ly=2.0,
                peclet=step18.PECLET, k_base_tb=step18.K_BASE_TB, k_f=step18.K_F,
                k_s=step18.K_S, h_pin=step18.H_PIN, q_base=step18.Q_BASE,
            )

            j_err = float(100.0 * abs(fin["J_fluid"] - fs_f["J_fullscale"]) / fs_f["J_fullscale"])
            t_err = float(100.0 * abs(fin["mean_T_s"] - fs_t["mean_T_s"]) / fs_t["mean_T_s"])

            row = {
                "w_T": wt_i / 100.0,
                "num_pillars": int(len(centers)),
                "hom_J_fluid": float(fin["J_fluid"]),
                "fs_J_fluid": float(fs_f["J_fullscale"]),
                "rel_err_J_pct": j_err,
                "hom_mean_T_s": float(fin["mean_T_s"]),
                "fs_mean_T_s": float(fs_t["mean_T_s"]),
                "rel_err_T_s_pct": t_err,
                "hom_max_T_s": float(fin["max_T_s"]),
                "fs_max_T_s": float(fs_t["max_T_s"]),
                "fs_Nu_eff": float(fs_t["Nu_eff"]),
                "fs_Gamma": float(G_fs),
                "hom_Gamma": float(fin["Gamma"]),
                "fs_fluid_vf": float(vf_fs),
                "fs_max_vel": float(fs_f["max_velocity"]),
            }
            rows.append(row)
            if wt_i in (55, 75):
                field_cache[(lmode, wt_i)] = (fs_f, fs_t, row)
            print(
                f"  [wT=0.{wt_i:02d}] J_fs={fs_f['J_fullscale']:6.1f} (hom {fin['J_fluid']:6.1f}, gap {j_err:4.1f}%) | "
                f"mean_Ts_fs={fs_t['mean_T_s']:.5f} (hom {fin['mean_T_s']:.5f}, gap {t_err:4.1f}%) | "
                f"max_Ts={fs_t['max_T_s']:.4f} | Nu_fs={fs_t['Nu_eff']:.2f} | G_fs={G_fs:5.1f} | max|u|={fs_f['max_velocity']:.2f}",
                flush=True,
            )
        out_summary["explicit_pareto"][lmode] = {"label": label, "points": rows}

    out_summary["total_sec"] = float(time.time() - t0)
    with open(os.path.join(res_dir, "thermal_fullscale_cht_summary.json"), "w") as f:
        json.dump(out_summary, f, indent=2)

    # =========================================================================
    # FIGURE 1: Ground-Truth Explicit 300x300 CHT Pareto Front & Homogenized-vs-Explicit Parity
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.4), dpi=200)
    styles = {
        "square": ("-o", "#111827", "Square (Inline)"),
        "hex_local_eq_area": ("-s", "#2563eb", "Hex-Local Eq-Area"),
        "hex_global_eq_area": ("--^", "#06b6d4", "Hex-Global Eq-Area (SPD)"),
        "hex_local_eq_pitch": ("-D", "#059669", "Hex-Local Eq-Pitch (+7.5% $a_s$)"),
        "hex_global_eq_pitch": ("--v", "#d97706", "Hex-Global Eq-Pitch (SPD)"),
    }

    # Panel (a): Explicit 300x300 CHT Pareto Front: Mean Baseplate Temp vs Explicit Pumping Power
    ax = axes[0]
    ax.scatter([fs_empty["J_fullscale"]], [cht_empty["mean_T_s"]], c="red", marker="*", s=150, zorder=6,
               label=f"Empty Diffuser ($J_{{fs}}={fs_empty['J_fullscale']:.1f}, \\bar{{T}}_s={cht_empty['mean_T_s']:.3f}$)")
    for lmode, (fmt, col, lbl) in styles.items():
        pts = out_summary["explicit_pareto"][lmode]["points"]
        ax.semilogx([p["fs_J_fluid"] for p in pts], [p["fs_mean_T_s"] for p in pts], fmt, color=col, lw=2.1, ms=6.5, label=lbl)
    ax.set_xlabel(r"Explicit $300\times 300$ Pumping Power $J_{fs}$ (Lower = Better)", fontsize=9.8)
    ax.set_ylabel(r"Explicit $300\times 300$ Mean Chip Temp $\bar{T}_{s,fs}$ (Lower = Cooler)", fontsize=9.8)
    ax.set_title("(a) Ground-Truth $300\\times 300$ Explicit CHT Pareto\nMean Baseplate Temp vs Real Pumping Power", fontsize=10.2, fontweight="bold")
    ax.grid(True, which="both", alpha=0.3); ax.legend(fontsize=7.6, loc="upper right")

    # Panel (b): Explicit 300x300 Peak Hot-Spot Temp T_s,max vs Explicit Pumping Power
    ax = axes[1]
    ax.scatter([fs_empty["J_fullscale"]], [cht_empty["max_T_s"]], c="red", marker="*", s=150, zorder=6,
               label=f"Empty ($T_{{max}}={cht_empty['max_T_s']:.3f}$)")
    for lmode, (fmt, col, lbl) in styles.items():
        pts = out_summary["explicit_pareto"][lmode]["points"]
        ax.semilogx([p["fs_J_fluid"] for p in pts], [p["fs_max_T_s"] for p in pts], fmt, color=col, lw=2.1, ms=6.5, label=lbl)
    ax.set_xlabel(r"Explicit $300\times 300$ Pumping Power $J_{fs}$", fontsize=9.8)
    ax.set_ylabel(r"Explicit $300\times 300$ Peak Hot-Spot $T_{s,\max}$", fontsize=9.8)
    ax.set_title("(b) Chip Hot-Spot Suppression ($T_{s,\\max}$ vs $J_{fs}$)\nStaggered Hexagonal vs Cartesian Square", fontsize=10.2, fontweight="bold")
    ax.grid(True, which="both", alpha=0.3); ax.legend(fontsize=7.6, loc="upper right")

    # Panel (c): Thermal Fidelity Parity (Homogenized mean_T_s vs Explicit 300x300 CHT mean_T_s across all 25 designs!)
    ax = axes[2]
    all_t = []
    for lmode, (fmt, col, lbl) in styles.items():
        pts = out_summary["explicit_pareto"][lmode]["points"]
        xs = [p["fs_mean_T_s"] for p in pts]
        ys = [p["hom_mean_T_s"] for p in pts]
        all_t.extend(xs + ys)
        ax.scatter(xs, ys, c=col, marker=fmt[0] if fmt[0] in "os^Dv" else fmt[-1], s=60, edgecolors="k", lw=0.5, label=lbl, zorder=5)
    lo, hi = min(all_t) * 0.94, max(all_t) * 1.06
    ax.plot([lo, hi], [lo, hi], "k-", lw=1.4, label="Exact Parity")
    ax.plot([lo, hi], [1.05 * lo, 1.05 * hi], "k:", lw=0.9, alpha=0.6, label="$\\pm 5\\%$ Band")
    ax.plot([lo, hi], [0.95 * lo, 0.95 * hi], "k:", lw=0.9, alpha=0.6)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel(r"Explicit $300\times 300$ CHT Mean Temp $\bar{T}_{s,fs}$", fontsize=9.8)
    ax.set_ylabel(r"Homogenized Predicted Mean Temp $\bar{T}_{s,hom}$", fontsize=9.8)
    ax.set_title("(c) Thermal Model Fidelity Across All 25 Designs\nHomogenized vs Explicit $300\\times 300$ CHT", fontsize=10.2, fontweight="bold")
    ax.grid(True, alpha=0.3); ax.legend(fontsize=7.6, loc="upper left")

    fig.suptitle("Ground-Truth $300\\times 300$ Explicit Stokes + 2-Layer CHT Pareto Verification (25 Multiscale Cold-Plate Designs)", fontsize=12.4, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig_thermal_explicit_cht_pareto.png"), bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # FIGURE 2: 3x5 Explicit 300x300 Physical Field Showcase at High-Cooling (w_T = 0.75)
    #   Row 0: Velocity |u_fs|, Row 1: Chip Baseplate Temp T_s,fs, Row 2: Coolant Plume T_c,fs
    # =========================================================================
    wt_show = 75
    fig, axes = plt.subplots(3, 5, figsize=(21.5, 13.0), dpi=200)
    ts_vmax = max(field_cache[(lm, wt_show)][1]["T_s"].max() for lm, _ in paradigms)
    tc_vmax = max(field_cache[(lm, wt_show)][1]["T_c"].max() for lm, _ in paradigms)

    for c_i, (lmode, short_lbl) in enumerate(paradigms):
        fs_f, fs_t, row = field_cache[(lmode, wt_show)]
        x_g = np.linspace(0, 2, fs_f["nx"])
        y_g = np.linspace(0, 2, fs_f["ny"])

        # Row 0: Explicit Velocity |u|
        ax0 = axes[0, c_i]
        im0 = ax0.imshow(fs_f["U_mag"], origin="lower", extent=[0, 2, 0, 2], cmap="jet", vmin=0.0, vmax=3.4, interpolation="bilinear")
        ax0.contour(x_g, y_g, fs_f["fluid_mask"], levels=[0.5], colors="white", linewidths=0.40, alpha=0.88)
        ax0.set_title(
            f"{short_lbl}\n"
            f"$J_{{fs}}$={row['fs_J_fluid']:.1f} (Hom {row['hom_J_fluid']:.1f}) | max|u|={row['fs_max_vel']:.2f}\n"
            f"$\\Gamma_{{fs}}$={row['fs_Gamma']:.1f} ({row['num_pillars']} pins)",
            fontsize=8.4, fontweight="bold", pad=6,
        )
        ax0.set_xticks([]); ax0.set_yticks([])
        if c_i == 0:
            ax0.set_ylabel("Explicit Velocity $|u_{fs}|$", fontsize=10, fontweight="bold")
        if c_i == 4:
            plt.colorbar(im0, ax=ax0, fraction=0.046, pad=0.04, label="|u|")

        # Row 1: Heated Chip Baseplate Temperature T_s (Hot-spot map!)
        ax1 = axes[1, c_i]
        im1 = ax1.imshow(fs_t["T_s"], origin="lower", extent=[0, 2, 0, 2], cmap="inferno", vmin=0.0, vmax=ts_vmax, interpolation="bilinear")
        ax1.contour(x_g, y_g, fs_f["fluid_mask"], levels=[0.5], colors="cyan", linewidths=0.35, alpha=0.65)
        ax1.set_title(
            f"Chip $\\bar{{T}}_{{s,fs}}$={row['fs_mean_T_s']:.4f} (Hom {row['hom_mean_T_s']:.4f}, gap {row['rel_err_T_s_pct']:.1f}%)\n"
            f"Hot-Spot $T_{{s,\\max}}$={row['fs_max_T_s']:.4f} | $\\mathrm{{Nu}}_{{fs}}$={row['fs_Nu_eff']:.2f}",
            fontsize=8.2, fontweight="bold", pad=5,
        )
        ax1.set_xticks([]); ax1.set_yticks([])
        if c_i == 0:
            ax1.set_ylabel("Chip Baseplate $T_{s,fs}$", fontsize=10, fontweight="bold")
        if c_i == 4:
            plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04, label="$T_s$")

        # Row 2: Pin-Fin Channel Temperature T_c (Coolant Plume + Hot Metal Pins!)
        ax2 = axes[2, c_i]
        im2 = ax2.imshow(fs_t["T_c"], origin="lower", extent=[0, 2, 0, 2], cmap="plasma", vmin=0.0, vmax=tc_vmax, interpolation="bilinear")
        ax2.contour(x_g, y_g, fs_f["fluid_mask"], levels=[0.5], colors="white", linewidths=0.35, alpha=0.65)
        ax2.set_title(f"Fluid+Pin Channel $T_{{c,fs}}$ ($\\phi_f$={row['fs_fluid_vf']:.3f})", fontsize=8.2, fontweight="bold", pad=5)
        ax2.set_xticks([]); ax2.set_yticks([])
        if c_i == 0:
            ax2.set_ylabel("Channel Temp $T_{c,fs}$", fontsize=10, fontweight="bold")
        if c_i == 4:
            plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04, label="$T_c$")

    fig.suptitle(
        f"Ground-Truth $300\\times 300$ Explicit Stokes + 2-Layer CHT Fields at High-Cooling Point ($w_T=0.{wt_show}$, $\\mathrm{{Pe}}=40, k_s/k_f=25$)\n"
        f"(Compare vs Empty Diffuser: $\\bar{{T}}_s={cht_empty['mean_T_s']:.4f}$, $T_{{s,\\max}}={cht_empty['max_T_s']:.4f}$, $\\mathrm{{Nu}}={cht_empty['Nu_eff']:.2f}$)",
        fontsize=12.0, fontweight="bold", y=0.985,
    )
    fig.subplots_adjust(top=0.90, bottom=0.02, left=0.03, right=0.96, hspace=0.32, wspace=0.14)
    fig.savefig(os.path.join(fig_dir, "fig_thermal_explicit_cht_fields.png"), dpi=200)
    plt.close(fig)

    print(f"\n=== Step 19 Complete in {time.time() - t0:.1f}s! ===", flush=True)


if __name__ == "__main__":
    main()
