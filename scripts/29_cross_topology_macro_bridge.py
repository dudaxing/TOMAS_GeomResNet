"""Step 29: Stage-0 Cross-Topology MI-SDF-VAE -> Differentiable Macro Adjoint & Explicit 300x300 Bridge.

Trains a 5-model float64 guaranteed-SPD latent permeability+geometry surrogate over the 5-family
MI-SDF-VAE (SuperShape, Hydrofoil, HollowRing, SlottedDual, CrossLouver) with exact 8x D4 symmetry
augmentation, verifies accuracy on 600 unseen cross-topology shapes + FD gradients, then runs
end-to-end differentiable cross-topology macro adjoint optimization on:
  1. Isothermal Diffuser (Gamma = 80) + 150x150 audit + 300x300 explicit Stokes
  2. High-Re (Re=150, Pe=80) Asymmetric 3-Hotspot Chip Cooling + 150x150 audit + 300x300 explicit NS+CHT

Outputs:
  - data/multitop_latent_spd_surrogate.pt
  - results/cross_topology_macro_summary.json
  - figures/fig_cross_topology_macro_bridge.png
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

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from tomas.fluid_solver import Q2Q1Mesh, BoundingBox, FluidProblem, FastFluidSolver
from tomas.cross_topology_macro import (
    load_pretrained_mi_sdf_vae,
    encode_sdfs_with_vae,
    train_multitop_latent_surrogate,
    save_multitop_latent_surrogate,
    load_multitop_latent_surrogate,
    run_cross_topology_macro_optimization,
)


def main():
    t_all = time.time()
    data_dir = os.path.join(REPO_ROOT, "data")
    res_dir = os.path.join(REPO_ROOT, "results")
    fig_dir = os.path.join(REPO_ROOT, "figures")
    os.makedirs(res_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    # 1. Load pretrained MI-SDF-VAE and 3,000-shape 5-family dataset
    vae = load_pretrained_mi_sdf_vae(data_dir, model_key="A3_MISup_SDF_VAE")
    ck_vae = torch.load(os.path.join(data_dir, "mi_sdf_vae_ablation.pt"), weights_only=False)
    tr_idx = ck_vae["tr_idx"]
    te_idx = ck_vae["te_idx"]

    ds = np.load(os.path.join(data_dir, "dataset_multitop_3000.npz"))
    sdfs = ds["sdfs"]
    c00 = ds["c00"]
    c11 = ds["c11"]
    c01 = ds["c01"]
    vf = ds["solid_vf"]
    per = ds["norm_perim"]

    surr_path = os.path.join(data_dir, "multitop_latent_spd_surrogate.pt")
    if os.path.exists(surr_path):
        print(f"Loading cached surrogate from {surr_path} ...", flush=True)
        surr = load_multitop_latent_surrogate(surr_path)
    else:
        print("=== Training 5-Model D4-Augmented SPD Multi-Topology Latent Surrogate ===", flush=True)
        surr = train_multitop_latent_surrogate(
            vae,
            sdfs[tr_idx], c00[tr_idx], c11[tr_idx], c01[tr_idx], vf[tr_idx], per[tr_idx],
            use_d4_augment=True, hidden=256, num_blocks=4, num_models=5,
            epochs=200, lr=2.5e-3, batch_size=512, num_threads=4,
        )
        save_multitop_latent_surrogate(surr_path, surr)

    # 2. Audit on 600 unseen held-out cross-topology cells
    Z_te = encode_sdfs_with_vae(vae, sdfs[te_idx])
    with torch.no_grad():
        c00_p, c11_p, c01_p, vf_p, per_p, _ = surr(torch.tensor(Z_te, dtype=torch.float64))
    c00_pn, c11_pn, c01_pn = c00_p.numpy(), c11_p.numpy(), c01_p.numpy()
    vf_pn, per_pn = vf_p.numpy(), per_p.numpy()

    c00_t, c11_t, c01_t = c00[te_idx], c11[te_idx], c01[te_idx]
    vf_t, per_t = vf[te_idx], per[te_idx]
    e0 = 100.0 * np.abs(c00_pn - c00_t) / np.maximum(c00_t, 1e-12)
    e1 = 100.0 * np.abs(c11_pn - c11_t) / np.maximum(c11_t, 1e-12)
    frob = 100.0 * np.sqrt((c00_pn - c00_t) ** 2 + (c11_pn - c11_t) ** 2 + 2.0 * (c01_pn - c01_t) ** 2) / np.sqrt(
        c00_t**2 + c11_t**2 + 2.0 * c01_t**2 + 1e-24
    )
    det_C = c00_pn * c11_pn - c01_pn**2
    r2_c00 = float(1.0 - np.sum((np.log10(c00_pn) - np.log10(c00_t)) ** 2) / np.sum((np.log10(c00_t) - np.mean(np.log10(c00_t))) ** 2))
    r2_c11 = float(1.0 - np.sum((np.log10(c11_pn) - np.log10(c11_t)) ** 2) / np.sum((np.log10(c11_t) - np.mean(np.log10(c11_t))) ** 2))

    # FD gradient check through surrogate -> FastFluidSolver.solve_and_objective_tensor
    mesh_s = Q2Q1Mesh(4, 4, BoundingBox(0.0, 0.0, 2.0, 2.0))
    fsol_s = FastFluidSolver(mesh_s, FluidProblem.DIFFUSER, cell_scale_eps=1.0)
    z_var = torch.tensor(Z_te[:16].copy(), dtype=torch.float64, requires_grad=True)
    C00_v, C11_v, C01_v, _, _, _ = surr(z_var)
    J_v, _ = fsol_s.solve_and_objective_tensor(C00_v + 1e-6, C11_v + 1e-6, C01_v)
    J_v.backward()
    g_ana = z_var.grad[5, 3].item()
    dz = 1e-6
    with torch.no_grad():
        zp = z_var.detach().clone(); zp[5, 3] += dz
        zm = z_var.detach().clone(); zm[5, 3] -= dz
        Jp, _ = fsol_s.solve_and_objective_tensor(*(surr(zp)[:3]))
        Jm, _ = fsol_s.solve_and_objective_tensor(*(surr(zm)[:3]))
    # Include +1e-6 identically
    with torch.no_grad():
        a0, a1, a2 = surr(zp)[:3]
        Jp, _ = fsol_s.solve_and_objective_tensor(a0 + 1e-6, a1 + 1e-6, a2)
        b0, b1, b2 = surr(zm)[:3]
        Jm, _ = fsol_s.solve_and_objective_tensor(b0 + 1e-6, b1 + 1e-6, b2)
    g_num = (Jp.item() - Jm.item()) / (2.0 * dz)
    fd_rel = abs(g_ana - g_num) / max(abs(g_num), 1e-12)
    fsol_s.close()

    surr_audit = {
        "n_test": int(len(te_idx)),
        "c00_med_err_pct": float(np.median(e0)),
        "c00_p90_err_pct": float(np.percentile(e0, 90)),
        "c11_med_err_pct": float(np.median(e1)),
        "c11_p90_err_pct": float(np.percentile(e1, 90)),
        "frob_med_err_pct": float(np.median(frob)),
        "frob_p90_err_pct": float(np.percentile(frob, 90)),
        "vf_mae": float(np.mean(np.abs(vf_pn - vf_t))),
        "perim_mae": float(np.mean(np.abs(per_pn - per_t))),
        "r2_log_c00": r2_c00,
        "r2_log_c11": r2_c11,
        "spd_violations": int(np.sum(det_C <= 0.0)),
        "fd_grad_rel_err": float(fd_rel),
    }
    print(
        f"[Surrogate Audit 600 unseen] C00 Med={surr_audit['c00_med_err_pct']:.2f}% | "
        f"C11 Med={surr_audit['c11_med_err_pct']:.2f}% | Frob Med={surr_audit['frob_med_err_pct']:.2f}% | "
        f"R2={r2_c00:.5f}/{r2_c11:.5f} | SPD viol={surr_audit['spd_violations']} | FD err={fd_rel:.2e}",
        flush=True,
    )
    assert surr_audit["spd_violations"] == 0
    assert fd_rel < 1e-6

    # Use FULL 2,400-point on-manifold latent anchor bank from real encoded training cells
    z_bank = encode_sdfs_with_vae(vae, sdfs[tr_idx])

    # 3. Benchmark A: Isothermal Diffuser (Gamma = 80)
    print("\n=== Benchmark A: Cross-Topology Macro Adjoint — Isothermal Diffuser (Gamma=80) ===", flush=True)
    res_stokes = run_cross_topology_macro_optimization(
        vae, surr,
        physics_mode="isothermal_stokes",
        problem=FluidProblem.DIFFUSER,
        nelx=15, nely=15, lx=2.0, ly=2.0,
        desired_perimeter=80.0,
        num_epochs=261, lr=5e-3, alpha0=1.0, del_alpha=0.14,
        latent_reg_weight=0.015, unc_weight=0.6,
        z_manifold_bank=z_bank, manifold_radius=1.05, manifold_weight=1.2,
        min_solid_vf=0.035, min_solid_vf_weight=25.0,
        nn_seed=2026, num_workers=16, explicit_res=300,
    )
    print("  Stokes Audit:", json.dumps(res_stokes["audit_150"], indent=2), flush=True)
    print(f"  Stokes 300x300 Explicit: J_fs={res_stokes['explicit_300']['J_fs']:.2f}, max|u|={res_stokes['explicit_300']['max_velocity']:.3f}", flush=True)

    # 4. Benchmark B: High-Re (Re=150, Pe=80) Asymmetric 3-Hotspot Chip Cooling
    print("\n=== Benchmark B: Cross-Topology Macro Adjoint — Re=150 3-Hotspot NS+CHT ===", flush=True)
    res_cht = run_cross_topology_macro_optimization(
        vae, surr,
        physics_mode="ns_hotspot_cht",
        problem=FluidProblem.DIFFUSER,
        nelx=15, nely=15, lx=2.0, ly=2.0,
        reynolds=150.0, peclet=80.0, k_base_tb=4.0, w_T=0.70,
        num_epochs=151, lr=5e-3,
        latent_reg_weight=0.015, unc_weight=0.5,
        z_manifold_bank=z_bank, manifold_radius=1.05, manifold_weight=1.0,
        min_solid_vf=0.035, min_solid_vf_weight=10.0,
        nn_seed=2026, num_workers=16, explicit_res=300,
    )
    print("  NS-CHT Audit:", json.dumps(res_cht["audit_150"], indent=2), flush=True)
    print(
        f"  NS-CHT 300x300 Explicit: J_fs={res_cht['explicit_300']['J_fs']:.1f}, "
        f"maxTs={res_cht['explicit_300']['max_T_s']:.4f}, meanTs={res_cht['explicit_300']['mean_T_s']:.4f}",
        flush=True,
    )

    # 5. Save JSON summary
    summary = {
        "surrogate_audit_600": surr_audit,
        "diffuser_stokes_g80": {
            "audit_150": res_stokes["audit_150"],
            "explicit_300": {k: v for k, v in res_stokes["explicit_300"].items() if not isinstance(v, np.ndarray)},
            "elapsed_sec": res_stokes["elapsed_sec"],
        },
        "ns_hotspot_re150_cht": {
            "audit_150": res_cht["audit_150"],
            "explicit_300": {k: v for k, v in res_cht["explicit_300"].items() if not isinstance(v, np.ndarray)},
            "elapsed_sec": res_cht["elapsed_sec"],
        },
        "total_sec": float(time.time() - t_all),
    }
    out_json = os.path.join(res_dir, "cross_topology_macro_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved {out_json}", flush=True)

    # 6. Publication-quality figure (clean TOMAS blue/pink styling & generous spacing)
    from matplotlib.colors import ListedColormap
    cmap_tomas = ListedColormap(["#E07A7A", "#DAE8FC"])  # 0=solid pink, 1=fluid blue

    fig = plt.figure(figsize=(18.2, 9.8), dpi=180)
    gs = GridSpec(2, 3, figure=fig, hspace=0.35, wspace=0.40)

    # Row 1: Isothermal Diffuser Gamma=80
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.imshow(res_stokes["global_fluid"], origin="lower", extent=[0, 2, 0, 2], cmap=cmap_tomas, vmin=0, vmax=1, interpolation="nearest")
    ax0.set_title(
        f"(a) Cross-Topology Diffuser ($\\Gamma^*=80$)\n"
        f"True $J$={res_stokes['audit_150']['true_J']:.2f} | $\\Gamma$={res_stokes['audit_150']['true_Gamma']:.1f} | "
        f"Print={res_stokes['audit_150']['printable_pct']:.1f}%",
        fontsize=9.8, fontweight="bold", pad=6,
    )
    ax0.set_aspect("equal"); ax0.set_xticks([]); ax0.set_yticks([])

    ax1 = fig.add_subplot(gs[0, 1])
    im1 = ax1.imshow(res_stokes["explicit_300"]["U_mag"], origin="lower", extent=[0, 2, 0, 2], cmap="turbo", vmin=0, vmax=3.8)
    solid_rgba = np.zeros((*res_stokes["global_fluid"].shape, 4), dtype=np.float32)
    solid_rgba[res_stokes["global_fluid"] == 0] = [0.08, 0.10, 0.14, 0.90]
    ax1.imshow(solid_rgba, origin="lower", extent=[0, 2, 0, 2])
    plt.colorbar(im1, ax=ax1, fraction=0.044, pad=0.03, label="$|u|$")
    ax1.set_title(
        f"(b) 300x300 Explicit Stokes $|u|$\n"
        f"$J_{{fs}}$={res_stokes['explicit_300']['J_fs']:.1f} | $\\max|u|$={res_stokes['explicit_300']['max_velocity']:.2f}",
        fontsize=9.8, fontweight="bold", pad=6,
    )
    ax1.set_aspect("equal"); ax1.set_xticks([]); ax1.set_yticks([])

    # Topology census bar chart
    ax2 = fig.add_subplot(gs[0, 2])
    cats = sorted(set(list(res_stokes["audit_150"]["topology_census"].keys()) + list(res_cht["audit_150"]["topology_census"].keys())))
    x_pos = np.arange(len(cats))
    c_st = [res_stokes["audit_150"]["topology_census"].get(c, 0) for c in cats]
    c_ch = [res_cht["audit_150"]["topology_census"].get(c, 0) for c in cats]
    b1 = ax2.bar(x_pos - 0.18, c_st, width=0.34, label="Diffuser Stokes ($\\Gamma=80$)", color="#2563eb")
    b2 = ax2.bar(x_pos + 0.18, c_ch, width=0.34, label="Re=150 3-Hotspot CHT", color="#dc2626")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        if h > 0:
            ax2.text(bar.get_x() + bar.get_width() / 2.0, h + 4, f"{int(h)}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([c.replace("_", "\n") for c in cats], fontsize=8.2)
    ax2.set_ylim(0, 255)
    ax2.set_ylabel("Cell Count (of 225)", fontsize=9)
    ax2.set_title("(c) Autonomous Cross-Topology Census", fontsize=9.8, fontweight="bold", pad=6)
    ax2.legend(fontsize=8.2, loc="upper right")
    ax2.grid(axis="y", alpha=0.3)

    # Row 2: Re=150 3-Hotspot NS+CHT
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.imshow(res_cht["global_fluid"], origin="lower", extent=[0, 2, 0, 2], cmap=cmap_tomas, vmin=0, vmax=1, interpolation="nearest")
    ax3.set_title(
        f"(d) Cross-Topology 3-Hotspot Die ($Re=150$)\n"
        f"$\\Gamma$={res_cht['audit_150']['true_Gamma']:.1f} | fvf={res_cht['audit_150']['true_fluid_vf']:.3f} | "
        f"Print={res_cht['audit_150']['printable_pct']:.1f}%",
        fontsize=9.8, fontweight="bold", pad=6,
    )
    ax3.set_aspect("equal"); ax3.set_xticks([]); ax3.set_yticks([])

    ax4 = fig.add_subplot(gs[1, 1])
    im4 = ax4.imshow(res_cht["explicit_300"]["U_mag"], origin="lower", extent=[0, 2, 0, 2], cmap="turbo", vmin=0, vmax=4.0)
    solid_rgba2 = np.zeros((*res_cht["global_fluid"].shape, 4), dtype=np.float32)
    solid_rgba2[res_cht["global_fluid"] == 0] = [0.08, 0.10, 0.14, 0.90]
    ax4.imshow(solid_rgba2, origin="lower", extent=[0, 2, 0, 2])
    plt.colorbar(im4, ax=ax4, fraction=0.044, pad=0.03, label="$|u|$")
    ax4.set_title(
        f"(e) 300x300 Explicit NS ($Re=150$) $|u|$\n"
        f"$J_{{fs}}$={res_cht['explicit_300']['J_fs']:.1f} | $\\max|u|$={res_cht['explicit_300']['max_velocity']:.2f}",
        fontsize=9.8, fontweight="bold", pad=6,
    )
    ax4.set_aspect("equal"); ax4.set_xticks([]); ax4.set_yticks([])

    ax5 = fig.add_subplot(gs[1, 2])
    im5 = ax5.imshow(res_cht["explicit_300"]["T_s"], origin="lower", extent=[0, 2, 0, 2], cmap="inferno")
    plt.colorbar(im5, ax=ax5, fraction=0.044, pad=0.03, label="$T_s$")
    for hx, hy, lbl in [(0.65, 1.58, "H1"), (1.42, 0.42, "H2"), (1.35, 1.38, "H3")]:
        ax5.plot(hx, hy, "c*", markersize=9, markeredgecolor="k", markeredgewidth=0.6)
        ax5.text(hx + 0.06, hy + 0.04, lbl, color="cyan", fontsize=8.5, fontweight="bold")
    ax5.set_title(
        f"(f) 300x300 Explicit 2-Layer CHT $T_s$\n"
        f"$\\max T_s$={res_cht['explicit_300']['max_T_s']:.4f} | $\\bar{{T}}_s$={res_cht['explicit_300']['mean_T_s']:.4f}",
        fontsize=9.8, fontweight="bold", pad=6,
    )
    ax5.set_aspect("equal"); ax5.set_xticks([]); ax5.set_yticks([])

    fig.suptitle(
        "Stage-0 MI-SDF-VAE to Macro Differentiable Adjoint Bridge (Zero-Snapping 5-Family Cross-Topology Multiscale Design)",
        fontsize=13.0, fontweight="bold", y=0.985,
    )
    out_fig = os.path.join(fig_dir, "fig_cross_topology_macro_bridge.png")
    fig.savefig(out_fig, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_fig} (total {time.time() - t_all:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
