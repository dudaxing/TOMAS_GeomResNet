"""Step 22: Ground-Truth 300x300 Explicit Navier-Stokes + Explicit 2-Layer Multi-Hotspot CHT Verification.

Verifies the REAL high-Re inertial hydrodynamics & asymmetric 3-hotspot cooling performance of
Step 21's optimized cold plates on resolved 300x300 inline Square & staggered Hexagonal pin arrays:
  1. Re = 150 Full 5-Lattice Pareto Verification (w_T in {0.25, 0.50, 0.70, 0.85}, 20 designs).
  2. Re in {0, 50, 150, 300} Reynolds Sweep Verification (Square, Hex-Global Eq-Area, Hex-Global Eq-Pitch).
  3. Direct Explicit Cross-Evaluation at Re = 300: Stokes-designed (Re=0) cold plates vs NS-designed (Re=300)
     cold plates solved on the EXACT SAME 300x300 Explicit Navier-Stokes + Explicit 2-Layer 3-Hotspot CHT!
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
from importlib import import_module

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))

from tomas.fluid_solver import Q2Q1Mesh, BoundingBox
from tomas.ns_fluid_solver import solve_explicit_diffuser_ns_from_polygons
from tomas.thermal_solver import solve_explicit_2layer_cht, make_multihotspot_flux
from tomas.geom_optimizer import DirectOptConfig, evaluate_direct_shape_net_at_points

step16 = import_module("16_hex_fullscale_explicit_stokes")
step17 = import_module("17_eps_scaling_verification_and_opt")
step20 = import_module("20_ns_forchheimer_calibration_and_re_sweep")

build_physical_polygons = step16.build_physical_polygons
build_lattice_centers_and_scale = step17.build_lattice_centers_and_scale


def eval_design_300x300_ns_cht(mesh: Q2Q1Mesh, rec: dict, lmode: str, reynolds: float) -> tuple:
    """Reconstruct explicit physical pin array and solve 300x300 Explicit NS + Explicit 2-Layer 3-Hotspot CHT."""
    centers, sc_phys, _ = build_lattice_centers_and_scale(lmode, 15, 2.0, 2.0)
    fin = rec["final"]
    if lmode == "square":
        sp6_c = fin["shape_params_6"]
        th_c = fin["theta"]
    else:
        cfg_t = DirectOptConfig(**rec["cfg_dict"])
        sp6_c, th_c = evaluate_direct_shape_net_at_points(rec["state_dict"], mesh, cfg_t, centers)

    polys_p, G_fs, vf_fs = build_physical_polygons(centers, sp6_c, th_c, sc_phys, 2.0, 2.0)
    fs_ns = solve_explicit_diffuser_ns_from_polygons(
        polys_p, reynolds=reynolds, nx=300, ny=300, lx=2.0, ly=2.0, clear_io_cols=True
    )
    fs_cht = solve_explicit_2layer_cht(
        fs_ns["ux"], fs_ns["uy"], fs_ns["fluid_mask"], lx=2.0, ly=2.0,
        peclet=step20.PECLET_HS, k_base_tb=step20.K_BASE_TB_HS, k_f=step20.K_F,
        k_s=step20.K_S, h_pin=step20.H_PIN, q_base=make_multihotspot_flux,
    )
    metrics = {
        "reynolds": float(reynolds),
        "num_pillars": int(len(centers)),
        "hom_J_NS": float(fin["J_NS"]),
        "fs_J_NS": float(fs_ns["J_fullscale"]),
        "hom_p12_T_s": float(fin["p12_T_s"]),
        "fs_p12_T_s": float(fs_cht["p12_T_s"]),
        "rel_err_p12_pct": float(100.0 * abs(fin["p12_T_s"] - fs_cht["p12_T_s"]) / max(fs_cht["p12_T_s"], 1e-12)),
        "hom_max_T_s": float(fin["max_T_s"]),
        "fs_max_T_s": float(fs_cht["max_T_s"]),
        "fs_mean_T_s": float(fs_cht["mean_T_s"]),
        "fs_Gamma": float(G_fs),
        "fs_fluid_vf": float(vf_fs),
        "fs_max_vel": float(fs_ns["max_velocity"]),
        "newton_iters": int(fs_ns["newton_iters"]),
        "ns_sec": float(fs_ns["solve_sec"]),
    }
    return fs_ns, fs_cht, metrics


def main():
    t0 = time.time()
    data_dir = os.path.join(REPO_ROOT, "data")
    res_dir = os.path.join(REPO_ROOT, "results")
    fig_dir = os.path.join(REPO_ROOT, "figures")

    mesh = Q2Q1Mesh(15, 15, BoundingBox(0.0, 0.0, 2.0, 2.0))
    saved = torch.load(os.path.join(data_dir, "ns_hotspot_designs.pt"), weights_only=False)

    # Empty diffuser explicit baselines at Re=150 & Re=300
    empty_explicit = {}
    for re_v in [0.0, 150.0, 300.0]:
        fs_e = solve_explicit_diffuser_ns_from_polygons([], reynolds=re_v, nx=300, ny=300, lx=2.0, ly=2.0)
        cht_e = solve_explicit_2layer_cht(
            fs_e["ux"], fs_e["uy"], fs_e["fluid_mask"], lx=2.0, ly=2.0,
            peclet=step20.PECLET_HS, k_base_tb=step20.K_BASE_TB_HS, k_f=step20.K_F,
            k_s=step20.K_S, h_pin=step20.H_PIN, q_base=make_multihotspot_flux,
        )
        empty_explicit[str(int(re_v))] = {
            "J_fs": fs_e["J_fullscale"], "max_T_s": cht_e["max_T_s"],
            "p12_T_s": cht_e["p12_T_s"], "mean_T_s": cht_e["mean_T_s"],
        }
        print(f"=== Empty Die Explicit NS+CHT Re={int(re_v):3d}: J_fs={fs_e['J_fullscale']:.2f} | "
              f"max_Ts={cht_e['max_T_s']:.4f} | p12={cht_e['p12_T_s']:.4f} | mean={cht_e['mean_T_s']:.4f} ===", flush=True)

    all_paradigms = [
        ("square", "Square (Inline)"),
        ("hex_local_eq_area", "Hex-Local Eq-Area"),
        ("hex_global_eq_area", "Hex-Global Eq-Area (SPD)"),
        ("hex_local_eq_pitch", "Hex-Local Eq-Pitch"),
        ("hex_global_eq_pitch", "Hex-Global Eq-Pitch (SPD)"),
    ]
    weights_int = [25, 50, 70, 85]

    out_summary = {"empty_explicit": empty_explicit, "re150_explicit_pareto": {}, "re_sweep_explicit": {}, "cross_eval_explicit_re300": {}}
    field_cache_re150 = {}

    # 1. Verify Re = 150 Full 5-Lattice Pareto (20 designs)
    print("\n=== [22A] 300x300 Explicit NS + 3-Hotspot CHT Verification at Re = 150 (20 Designs) ===", flush=True)
    for lmode, label in all_paradigms:
        print(f"\n--- Re=150 Explicit NS+CHT: {label} ({lmode}) ---", flush=True)
        rows = []
        for wt_i in weights_int:
            rec = saved["re150_pareto"][f"{lmode}__wT{wt_i}"]
            fs_ns, fs_cht, met = eval_design_300x300_ns_cht(mesh, rec, lmode, reynolds=150.0)
            met["w_T"] = wt_i / 100.0
            rows.append(met)
            if wt_i == 70:
                field_cache_re150[lmode] = (fs_ns, fs_cht, met)
            print(f"  [wT=0.{wt_i:02d}] J_fs={met['fs_J_NS']:6.1f} (hom {met['hom_J_NS']:6.1f}) | "
                  f"max_Ts={met['fs_max_T_s']:.4f} | p12_fs={met['fs_p12_T_s']:.4f} (hom {met['hom_p12_T_s']:.4f}, gap {met['rel_err_p12_pct']:4.1f}%) | "
                  f"max|u|={met['fs_max_vel']:.2f} ({met['ns_sec']:.1f}s)", flush=True)
        out_summary["re150_explicit_pareto"][lmode] = {"label": label, "points": rows}

    # 2. Verify Re Sweep {0, 50, 150, 300} + Explicit Re=300 Cross-Eval (Stokes-Design vs NS300-Design!)
    print("\n=== [22B] 300x300 Explicit Re Sweep & Stokes-vs-NS300 Cross-Evaluation at Re=300 ===", flush=True)
    cross_fields = {}
    for lmode in ["square", "hex_global_eq_area", "hex_global_eq_pitch"]:
        out_summary["re_sweep_explicit"][lmode] = {}
        for re_v in [0.0, 50.0, 150.0, 300.0]:
            rec = saved["re_sweep"][f"{lmode}__Re{int(re_v)}"]
            fs_ns, fs_cht, met = eval_design_300x300_ns_cht(mesh, rec, lmode, reynolds=re_v)
            out_summary["re_sweep_explicit"][lmode][str(int(re_v))] = met
            if re_v == 300.0:
                cross_fields[(lmode, "ns300_at_300")] = (fs_ns, fs_cht, met)
            print(f"  [{lmode:19s} Re={int(re_v):3d}] J_fs={met['fs_J_NS']:6.1f} | max_Ts={met['fs_max_T_s']:.4f} | "
                  f"p12_fs={met['fs_p12_T_s']:.4f} (hom {met['hom_p12_T_s']:.4f}, gap {met['rel_err_p12_pct']:4.1f}%)", flush=True)

        # Explicit Cross-Eval: Stokes (Re=0) design solved on 300x300 Explicit NS at REAL Re=300!
        rec0 = saved["re_sweep"][f"{lmode}__Re0"]
        fs_c, cht_c, met_c = eval_design_300x300_ns_cht(mesh, rec0, lmode, reynolds=300.0)
        cross_fields[(lmode, "stokes_at_300")] = (fs_c, cht_c, met_c)
        met_300 = out_summary["re_sweep_explicit"][lmode]["300"]
        out_summary["cross_eval_explicit_re300"][lmode] = {
            "stokes_design_at_Re300": met_c,
            "ns300_design_at_Re300": met_300,
        }
        print(f"  => [EXPLICIT CROSS-EVAL @ Re=300 {lmode}] Stokes-Design: J_fs={met_c['fs_J_NS']:.1f}, max_Ts={met_c['fs_max_T_s']:.4f} "
              f"vs NS300-Design: J_fs={met_300['fs_J_NS']:.1f}, max_Ts={met_300['fs_max_T_s']:.4f}", flush=True)

    out_summary["total_sec"] = float(time.time() - t0)
    with open(os.path.join(res_dir, "ns_hotspot_fullscale_summary.json"), "w") as f:
        json.dump(out_summary, f, indent=2)

    # =========================================================================
    # FIGURE 1: 3-Panel Ground-Truth 300x300 Explicit NS+CHT Pareto, Cross-Eval & Parity
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(17.8, 5.5), dpi=200)
    styles = {
        "square": ("-o", "#111827", "Square (Inline)"),
        "hex_local_eq_area": ("-s", "#2563eb", "Hex-Local Eq-Area"),
        "hex_global_eq_area": ("--^", "#06b6d4", "Hex-Global Eq-Area (SPD)"),
        "hex_local_eq_pitch": ("-D", "#059669", "Hex-Local Eq-Pitch (+7.5% $a_s$)"),
        "hex_global_eq_pitch": ("--v", "#d97706", "Hex-Global Eq-Pitch (SPD)"),
    }

    # (a) Explicit 300x300 Re=150 Pareto: Peak Hot-Spot T_s,max vs Real Pumping Power J_fs
    ax = axes[0]
    e150 = empty_explicit["150"]
    ax.scatter([e150["J_fs"]], [e150["max_T_s"]], c="red", marker="*", s=155, zorder=6,
               label=f"Empty Die ($J_{{fs}}={e150['J_fs']:.1f}, T_{{\\max}}={e150['max_T_s']:.3f}$)")
    for lmode, (fmt, col, lbl) in styles.items():
        pts = out_summary["re150_explicit_pareto"][lmode]["points"]
        ax.semilogx([p["fs_J_NS"] for p in pts], [p["fs_max_T_s"] for p in pts], fmt, color=col, lw=2.1, ms=6.5, label=lbl)
    ax.set_xlabel(r"Explicit $300\times 300$ NS Pumping Power $J_{fs}(\mathrm{Re}=150)$", fontsize=9.8)
    ax.set_ylabel(r"Explicit $300\times 300$ Peak Hot-Spot $T_{s,\max}$", fontsize=9.8)
    ax.set_title("(a) Ground-Truth $300\\times 300$ Explicit NS+CHT Pareto\nAsymmetric 3-Hotspot Die ($\\mathrm{Re}=150, \\mathrm{Pe}=80$)", fontsize=10.1, fontweight="bold")
    ax.grid(True, which="both", alpha=0.3); ax.legend(fontsize=7.5, loc="upper right")

    # (b) Explicit Re=300 Cross-Eval Bar Chart: Stokes Design vs NS-300 Design at Real Re=300
    ax = axes[1]
    cmodes = ["square", "hex_global_eq_area", "hex_global_eq_pitch"]
    clabels = ["Square\n(Inline)", "Hex-Global\nEq-Area", "Hex-Global\nEq-Pitch"]
    x = np.arange(len(cmodes)); w = 0.34
    t_st = [out_summary["cross_eval_explicit_re300"][m]["stokes_design_at_Re300"]["fs_max_T_s"] for m in cmodes]
    t_ns = [out_summary["cross_eval_explicit_re300"][m]["ns300_design_at_Re300"]["fs_max_T_s"] for m in cmodes]
    j_st = [out_summary["cross_eval_explicit_re300"][m]["stokes_design_at_Re300"]["fs_J_NS"] for m in cmodes]
    j_ns = [out_summary["cross_eval_explicit_re300"][m]["ns300_design_at_Re300"]["fs_J_NS"] for m in cmodes]
    b1 = ax.bar(x - w / 2, t_st, w, color="#fca5a5", edgecolor="#991b1b", label="Stokes (Re=0) Design @ Real Re=300")
    b2 = ax.bar(x + w / 2, t_ns, w, color="#2563eb", edgecolor="#1e3a8a", label="NS-Aware (Re=300) Design @ Real Re=300")
    for bar, jv in zip(b1, j_st):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.004, f"$J$={jv:.0f}", ha="center", va="bottom", fontsize=7.6, color="#7f1d1d", fontweight="bold")
    for bar, jv in zip(b2, j_ns):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.004, f"$J$={jv:.0f}", ha="center", va="bottom", fontsize=7.6, color="#1e3a8a", fontweight="bold")
    ax.axhline(empty_explicit["300"]["max_T_s"], color="red", ls=":", lw=1.4, label=f"Uncooled Empty Die ($T_{{\\max}}={empty_explicit['300']['max_T_s']:.3f}$)")
    ax.set_xticks(x); ax.set_xticklabels(clabels, fontsize=9.0)
    ax.set_ylabel(r"Explicit $300\times 300$ Peak Hot-Spot $T_{s,\max}$ @ $\mathrm{Re}=300$", fontsize=9.6)
    ax.set_ylim(0, empty_explicit["300"]["max_T_s"] * 1.35)
    ax.set_title("(b) Explicit $\\mathrm{Re}=300$ Cross-Evaluation\nInertial NS Optimization vs Naive Stokes Design", fontsize=10.1, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3); ax.legend(fontsize=7.6, loc="upper right")

    # (c) Parity Plot: Macro Homogenized p12_T_s vs Explicit 300x300 NS+CHT p12_T_s across ALL verified designs
    ax = axes[2]
    all_v = []
    for lmode, (fmt, col, lbl) in styles.items():
        pts = out_summary["re150_explicit_pareto"][lmode]["points"]
        xs = [p["fs_p12_T_s"] for p in pts]
        ys = [p["hom_p12_T_s"] for p in pts]
        all_v.extend(xs + ys)
        mk = fmt[-1]
        ax.scatter(xs, ys, c=col, marker=mk, s=58, edgecolors="k", lw=0.5, label=lbl, zorder=5)
    for lmode in cmodes:
        for rk in ["0", "50", "150", "300"]:
            p = out_summary["re_sweep_explicit"][lmode][rk]
            ax.scatter([p["fs_p12_T_s"]], [p["hom_p12_T_s"]], c=styles[lmode][1], marker="*", s=75, edgecolors="k", lw=0.4, zorder=6)
            all_v.extend([p["fs_p12_T_s"], p["hom_p12_T_s"]])
    lo, hi = min(all_v) * 0.90, max(all_v) * 1.08
    ax.plot([lo, hi], [lo, hi], "k-", lw=1.4, label="Exact Parity")
    ax.plot([lo, hi], [1.10 * lo, 1.10 * hi], "k:", lw=0.9, alpha=0.6, label="$\\pm 10\\%$ Band")
    ax.plot([lo, hi], [0.90 * lo, 0.90 * hi], "k:", lw=0.9, alpha=0.6)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel(r"Explicit $300\times 300$ NS+CHT Hot-Spot $T_{s,p12}$", fontsize=9.8)
    ax.set_ylabel(r"Macro Homogenized Hot-Spot $T_{s,p12}$", fontsize=9.8)
    ax.set_title("(c) 3-Hotspot Thermal Fidelity (32 Verified Designs)\nRe=150 Pareto (markers) + Re=0..300 Sweep (*)", fontsize=10.1, fontweight="bold")
    ax.grid(True, alpha=0.3); ax.legend(fontsize=7.3, loc="upper left")

    fig.suptitle("Ground-Truth $300\\times 300$ Explicit Navier-Stokes + Multi-Hotspot 2-Layer CHT Verification", fontsize=12.4, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig_ns_explicit_pareto_and_cross_eval.png"), bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # FIGURE 2: 3x5 Explicit 300x300 NS + Multi-Hotspot CHT Physical Fields at Re=150 (w_T=0.70)
    # =========================================================================
    fig, axes = plt.subplots(3, 5, figsize=(21.5, 13.0), dpi=200)
    ts_vmax = max(field_cache_re150[lm][1]["T_s"].max() for lm, _ in all_paradigms)
    tc_vmax = max(field_cache_re150[lm][1]["T_c"].max() for lm, _ in all_paradigms)
    X_q, Y_q = np.meshgrid(np.linspace(0, 2, 301), np.linspace(0, 2, 301))
    q_grid = make_multihotspot_flux(X_q, Y_q)

    for c_i, (lmode, short_lbl) in enumerate(all_paradigms):
        fs_ns, fs_cht, met = field_cache_re150[lmode]
        x_g = np.linspace(0, 2, fs_ns["nx"])
        y_g = np.linspace(0, 2, fs_ns["ny"])

        # Row 0: Explicit Re=150 Navier-Stokes Velocity |u_fs| + Asymmetric Jet Streamlines!
        ax0 = axes[0, c_i]
        im0 = ax0.imshow(fs_ns["U_mag"], origin="lower", extent=[0, 2, 0, 2], cmap="jet", vmin=0.0, vmax=3.5, interpolation="bilinear")
        ax0.contour(x_g, y_g, fs_ns["fluid_mask"], levels=[0.5], colors="white", linewidths=0.40, alpha=0.88)
        ax0.contour(X_q, Y_q, q_grid, levels=[2.5], colors="yellow", linewidths=0.9, linestyles="--", alpha=0.85)
        ax0.set_title(
            f"{short_lbl}\n"
            f"$J_{{fs}}$={met['fs_J_NS']:.0f} (Hom {met['hom_J_NS']:.0f}) | max|u|={met['fs_max_vel']:.2f}\n"
            f"$\\Gamma_{{fs}}$={met['fs_Gamma']:.1f} ({met['num_pillars']} pins)",
            fontsize=8.3, fontweight="bold", pad=6,
        )
        ax0.set_xticks([]); ax0.set_yticks([])
        if c_i == 0:
            ax0.set_ylabel("Explicit NS $|u_{fs}|$ (Re=150)", fontsize=10, fontweight="bold")

        # Row 1: Heated 3-Hotspot Chip Baseplate Temperature T_s,fs
        ax1 = axes[1, c_i]
        im1 = ax1.imshow(fs_cht["T_s"], origin="lower", extent=[0, 2, 0, 2], cmap="inferno", vmin=0.0, vmax=ts_vmax, interpolation="bilinear")
        ax1.contour(x_g, y_g, fs_ns["fluid_mask"], levels=[0.5], colors="cyan", linewidths=0.34, alpha=0.62)
        ax1.contour(X_q, Y_q, q_grid, levels=[2.5], colors="lime", linewidths=0.85, linestyles="--", alpha=0.80)
        ax1.set_title(
            f"Peak $T_{{s,\\max}}$={met['fs_max_T_s']:.4f} (Empty {e150['max_T_s']:.3f})\n"
            f"$p12$={met['fs_p12_T_s']:.4f} (Hom {met['hom_p12_T_s']:.4f}, gap {met['rel_err_p12_pct']:.1f}%)",
            fontsize=8.2, fontweight="bold", pad=5,
        )
        ax1.set_xticks([]); ax1.set_yticks([])
        if c_i == 0:
            ax1.set_ylabel("3-Hotspot Chip $T_{s,fs}$", fontsize=10, fontweight="bold")

        # Row 2: Resolved Channel Temperature Plume T_c,fs
        ax2 = axes[2, c_i]
        im2 = ax2.imshow(fs_cht["T_c"], origin="lower", extent=[0, 2, 0, 2], cmap="plasma", vmin=0.0, vmax=tc_vmax, interpolation="bilinear")
        ax2.contour(x_g, y_g, fs_ns["fluid_mask"], levels=[0.5], colors="white", linewidths=0.34, alpha=0.62)
        ax2.set_title(f"Coolant+Pin Plume $T_{{c,fs}}$ ($\\bar{{T}}_s$={met['fs_mean_T_s']:.4f}, $\\phi_f$={met['fs_fluid_vf']:.3f})", fontsize=8.1, fontweight="bold", pad=5)
        ax2.set_xticks([]); ax2.set_yticks([])
        if c_i == 0:
            ax2.set_ylabel("Channel Temp $T_{c,fs}$", fontsize=10, fontweight="bold")

    fig.suptitle(
        f"Ground-Truth $300\\times 300$ Explicit Navier-Stokes + 3-Hotspot 2-Layer CHT Fields ($\\mathrm{{Re}}=150, w_T=0.70, \\mathrm{{Pe}}=80$)\n"
        f"(Dashed contours mark asymmetric H1/H2/H3 cores; Empty Die peak $T_{{s,\\max}}={e150['max_T_s']:.3f}$)",
        fontsize=12.0, fontweight="bold", y=0.985,
    )
    fig.subplots_adjust(top=0.90, bottom=0.02, left=0.03, right=0.935, hspace=0.32, wspace=0.14)
    for row_idx, (im_ref, cb_lbl) in enumerate([(im0, "|u|"), (im1, "$T_s$"), (im2, "$T_c$")]):
        pos = axes[row_idx, 4].get_position()
        cax = fig.add_axes([0.948, pos.y0, 0.012, pos.height])
        fig.colorbar(im_ref, cax=cax, label=cb_lbl)
    fig.savefig(os.path.join(fig_dir, "fig_ns_hotspot_explicit_fields.png"), dpi=200)
    plt.close(fig)

    print(f"\n=== Step 22 Complete in {time.time() - t0:.1f}s! ===", flush=True)


if __name__ == "__main__":
    main()
