"""Step 17: Biomimetic Pure-Ellipse & Fish-School Cascade Restrictions for Gen 4b & Gen 4c.

Restricts microstructure geometry strictly to two star-free, flower-free biomimetic families:
  1. `ellipse`: Exact mathematical ellipses (m_eff=4, n1=n2=n3=2.0, optimizing (a, b, theta)).
  2. `fish_school`: Smooth convex-like teardrop/fish hydrofoils (m_eff=2, n1 in [2,6], n2,n3 in [2,5],
     theta in [0, 2*pi]).

Evaluates Gen 4b (Phys eps^2 + vf-gate) and Gen 4c (Phys eps^2 + Coupled Binary chi_e in {0,1}, min_ab=0.10)
— plus Gen 4a (eps=1) on Diffuser for direct aesthetic/physics comparison — across all 4 macro devices:
  - Diffuser (15x15, Gamma=50, 60) + 300x300 Explicit Stokes
  - Bent Pipe (20x60, Vol<=0.75 & Area>=75.69) + 200x600 Explicit Stokes
  - Asymmetric Bifurcated Pipe (16x16, Gamma>=60 for ellipse, Gamma>=70 for fish_school) + 256x256 Explicit Stokes
  - Symmetric Double Pipe (27x18, Area>=80 for both, Vol<=0.50 for fish_school) + 324x216 Explicit Stokes

Usage:
  python scripts/17_biomimetic_ellipse_fish_gen4b_4c.py              # Full compute + audit + render 3 figs
  python scripts/17_biomimetic_ellipse_fish_gen4b_4c.py --plot-only  # Re-render all 3 figs from cache
  python scripts/17_biomimetic_ellipse_fish_gen4b_4c.py --recompute  # Force full recomputation
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys
import json
import time
import argparse
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from mpl_toolkits.axes_grid1 import make_axes_locatable
from importlib.machinery import SourceFileLoader

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from tomas.fluid_solver import Q2Q1Mesh, BoundingBox, FluidProblem, FastFluidSolver
from tomas.optimizer import ConstraintType
from tomas.square_global_surrogate import (
    load_square_global_spd,
    SquareGlobalOptConfig,
    run_square_global_optimization,
)
from tomas.plotting import draw_multiscale_design_on_ax
from tomas.visualization import draw_io_ports

_s15 = SourceFileLoader("s15", os.path.join(REPO_ROOT, "scripts", "15_square_global_spd_benchmarks.py")).load_module()
_s16 = SourceFileLoader("s16", os.path.join(REPO_ROOT, "scripts", "16_gen4c_coupled_existence_benchmarks.py")).load_module()
homogenize_rotated_square_d4_exact = _s15.homogenize_rotated_square_d4_exact
audit_design_unified = _s15.audit_design_unified
audit_design_gen4c = _s16.audit_design_gen4c

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.titlesize": 9.2,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 7.4,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})


# =============================================================================
# 1. PHASE A: COMPUTE & AUDIT BIOMIMETIC ELLIPSE & FISH-SCHOOL BENCHMARKS
# =============================================================================

def audit_unit_cell_families(sq_ens) -> dict:
    """Verify frozen SquareGlobalSPDEnsemble on 100 unseen rotated ellipses & 100 fish hydrofoils."""
    print("\n=== STEP 0: Unseen Rotated 150x150 Unit-Cell Audit on Ellipse & Fish-School ===", flush=True)
    rng = np.random.default_rng(202617)
    out = {}
    for fam in ["ellipse", "fish_school"]:
        N = 100
        a = np.exp(rng.uniform(np.log(0.08), np.log(0.74), N))
        b = np.exp(rng.uniform(np.log(0.08), np.log(0.74), N))
        th = rng.uniform(0.0, 2.0 * np.pi, N)
        if fam == "ellipse":
            sp6 = np.column_stack([a, b, np.full(N, 2.0), np.full(N, 2.0), np.full(N, 2.0), np.full(N, 2.0)])
        else:
            sp6 = np.column_stack([
                a, b, np.ones(N),
                rng.uniform(2.0, 6.0, N), rng.uniform(2.0, 5.0, N), rng.uniform(2.0, 5.0, N),
            ])
        hom = homogenize_rotated_square_d4_exact(sp6, th, res=150, num_workers=16)
        with torch.no_grad():
            t_sp = torch.tensor(sp6, dtype=torch.float64)
            t_th = torch.tensor(th, dtype=torch.float64)
            p00, p11, p01, _, _, _ = sq_ens(
                t_sp[:, 0], t_sp[:, 1], t_sp[:, 2], t_sp[:, 3], t_sp[:, 4], t_sp[:, 5], t_th, use_ste_round_m=False
            )
        fnum = np.sqrt((p00.numpy() - hom["c00"]) ** 2 + (p11.numpy() - hom["c11"]) ** 2 + 2.0 * (p01.numpy() - hom["c01"]) ** 2)
        fden = np.sqrt(hom["c00"] ** 2 + hom["c11"] ** 2 + 2.0 * hom["c01"] ** 2 + 1e-24)
        fp = 100.0 * fnum / fden
        out[fam] = {
            "n_samples": N,
            "frob_med_pct": float(np.median(fp)),
            "frob_p90_pct": float(np.percentile(fp, 90)),
            "frob_max_pct": float(np.max(fp)),
        }
        print(f"  [{fam}] Unseen 100 Rotated: Frob Med={np.median(fp):.3f}%, P90={np.percentile(fp,90):.3f}%, Max={np.max(fp):.3f}%", flush=True)
    return out


def compute_all_biomimetic(data_dir: str, res_dir: str, cache_path: str) -> dict:
    t_all = time.time()
    FRESH_SEED = 2026
    sq_ens = load_square_global_spd(os.path.join(data_dir, "square_global_spd_al_final.pt"))

    cache = {
        "unit_cell": audit_unit_cell_families(sq_ens),
        "diffuser": {},
        "bent_pipe": {},
        "bifurcated": {},
        "double_pipe": {},
    }
    summary = {
        "unit_cell": cache["unit_cell"],
        "diffuser": {},
        "bent_pipe": {},
        "bifurcated": {},
        "double_pipe": {},
    }

    # -------------------------------------------------------------------------
    # BENCHMARK 1: Diffuser (15x15, Gamma=50 & Gamma=60) — Gen 4a, Gen 4b, Gen 4c
    # -------------------------------------------------------------------------
    print("\n=== BENCHMARK 1: Diffuser (15x15, Gamma=50 & 60) — Ellipse & Fish-School ===", flush=True)
    df_mesh = Q2Q1Mesh(15, 15, BoundingBox(0.0, 0.0, 2.0, 2.0))
    df_solver = FastFluidSolver(df_mesh, FluidProblem.DIFFUSER)

    for fam in ["ellipse", "fish_school"]:
        cache["diffuser"][fam] = {}
        summary["diffuser"][fam] = {}
        for gen_tag in ["gen4a_eps1", "gen4b_vf_gate", "gen4c_coupled"]:
            cache["diffuser"][fam][gen_tag] = {}
            summary["diffuser"][fam][gen_tag] = {}
            prev_sd = None
            for idx, tgt in enumerate([50.0, 60.0]):
                is_4a = gen_tag == "gen4a_eps1"
                is_4b = gen_tag == "gen4b_vf_gate"
                is_4c = gen_tag == "gen4c_coupled"
                cfg = SquareGlobalOptConfig(
                    mode=fam,
                    num_epochs=321,
                    lr=5e-3 if idx == 0 else 3.5e-3,
                    alpha0=1.5 if is_4a else (2.0 if tgt == 50.0 else 4.0),
                    del_alpha=0.45 if is_4a else (0.90 if tgt == 50.0 else 1.80),
                    constraint_type=ConstraintType.PERIMETER,
                    desired_perimeter=tgt,
                    sym_x_axis=True,
                    sym_y_axis=False,
                    snapshot_epochs=[320],
                    re_init_j0_epoch=20 if is_4a else None,
                    re_init_j0_epochs=None if is_4a else ([20, 60] if idx == 0 else [20]),
                    print_every=320,
                    nn_seed=FRESH_SEED,
                    init_state_dict=prev_sd,
                    cell_scale_eps=1.0 if is_4a else df_mesh.elem_dx,
                    use_open_fluid_gate=is_4b,
                    use_existence_field=is_4c,
                    min_ab=0.10 if is_4c else 0.05,
                    exist_beta_start=1.5 if idx == 0 else 2.0,
                    exist_beta_end=20.0,
                    exist_ste_frac=0.75,
                    exist_ramp_q=3.0,
                )
                r = run_square_global_optimization(df_solver, sq_ens, cfg)
                prev_sd = r["state_dict"]
                if is_4c:
                    aud = audit_design_gen4c(df_solver, FluidProblem.DIFFUSER, r["final"], sub_res=20, store_fields=True)
                else:
                    aud = audit_design_unified(
                        df_solver, FluidProblem.DIFFUSER, r["final"],
                        is_full_tensor_pred=True, is_phys_eps_opt=is_4b, sub_res=20, store_fields=True,
                    )
                cache["diffuser"][fam][gen_tag][tgt] = aud
                summary["diffuser"][fam][gen_tag][f"g{int(tgt)}"] = aud["metrics"]
                m = aud["metrics"]
                j_val = m["true_J_fixed_eps1"] if is_4a else m["true_J_fixed_phys"]
                sol_s = f" | solid={m['n_solid_cells']}/225" if is_4c else ""
                print(
                    f"  [Diffuser {fam:11s} {gen_tag:13s} G={int(tgt)}] G_true={m['true_Gamma']:.1f} | "
                    f"J={j_val:.2f} (err {m['rel_err_J_fixed_pct']:.2f}%) | Frob={m['cell_frob_med_pct']:.2f}% | "
                    f"Explicit J_pump={m['explicit_J_pump']:.1f} (L2={m['hom_phys_vs_exp_vel_l2_pct']:.1f}%){sol_s}",
                    flush=True,
                )
    df_solver.close()

    # -------------------------------------------------------------------------
    # BENCHMARK 2: Bent Pipe (20x60, Vol<=0.75 & Area>=75.69) — Gen 4b & Gen 4c
    # -------------------------------------------------------------------------
    print("\n=== BENCHMARK 2: Bent Pipe (20x60, Vol<=0.75 & Area>=75.69) — Ellipse & Fish-School ===", flush=True)
    bp_mesh = Q2Q1Mesh(20, 60, BoundingBox(0.0, 0.0, 1.0, 3.0))
    bp_solver = FastFluidSolver(bp_mesh, FluidProblem.BENT_PIPE)

    for fam in ["ellipse", "fish_school"]:
        cache["bent_pipe"][fam] = {}
        summary["bent_pipe"][fam] = {}
        for gen_tag in ["gen4b_vf_gate", "gen4c_coupled"]:
            is_4c = gen_tag == "gen4c_coupled"
            cache["bent_pipe"][fam][gen_tag] = {}
            summary["bent_pipe"][fam][gen_tag] = {}

            # Vol <= 0.75
            rv = run_square_global_optimization(bp_solver, sq_ens, SquareGlobalOptConfig(
                mode=fam, num_epochs=301, lr=4.5e-3, alpha0=3.0, del_alpha=1.2,
                constraint_type=ConstraintType.VOLUME, desired_vol_frac=0.75,
                sym_x_axis=True, sym_y_axis=False, max_radius=960.0, min_radius=8.0,
                snapshot_epochs=[300], re_init_j0_epoch=None, re_init_j0_epochs=[20, 60],
                print_every=300, nn_seed=FRESH_SEED,
                cell_scale_eps=bp_mesh.elem_dx,
                use_open_fluid_gate=(not is_4c), use_existence_field=is_4c,
                min_ab=0.10 if is_4c else 0.05,
            ))
            # Area >= 75.69
            rp = run_square_global_optimization(bp_solver, sq_ens, SquareGlobalOptConfig(
                mode=fam, num_epochs=301, lr=4.5e-3, alpha0=8.0 if is_4c else 1.5, del_alpha=1.6 if is_4c else 0.30,
                constraint_type=ConstraintType.PERIMETER, desired_perimeter=75.69,
                sym_x_axis=True, sym_y_axis=False, max_radius=960.0, min_radius=8.0,
                snapshot_epochs=[300], re_init_j0_epoch=None, re_init_j0_epochs=[20, 60],
                print_every=300, nn_seed=FRESH_SEED,
                cell_scale_eps=bp_mesh.elem_dx,
                use_open_fluid_gate=(not is_4c), use_existence_field=is_4c,
                min_ab=0.10 if is_4c else 0.05,
            ))
            for tag, robj in [("vol", rv), ("per", rp)]:
                if is_4c:
                    aud = audit_design_gen4c(bp_solver, FluidProblem.BENT_PIPE, robj["final"], sub_res=10, store_fields=True)
                else:
                    aud = audit_design_unified(
                        bp_solver, FluidProblem.BENT_PIPE, robj["final"],
                        is_full_tensor_pred=True, is_phys_eps_opt=True, sub_res=10, store_fields=True,
                    )
                cache["bent_pipe"][fam][gen_tag][tag] = aud
                summary["bent_pipe"][fam][gen_tag][tag] = aud["metrics"]
                m = aud["metrics"]
                print(
                    f"  [Bent {fam:11s} {gen_tag:13s} {tag}] vf={m['true_fluid_vf']:.3f}, G={m['true_Gamma']:.1f} | "
                    f"J={m['true_J_fixed_phys']:.2f} (err {m['rel_err_J_fixed_pct']:.2f}%) | Frob={m['cell_frob_med_pct']:.2f}% | "
                    f"Explicit J_pump={m['explicit_J_pump']:.1f} (L2={m['hom_phys_vs_exp_vel_l2_pct']:.1f}%)",
                    flush=True,
                )
    bp_solver.close()

    # -------------------------------------------------------------------------
    # BENCHMARK 3: Asymmetric Bifurcated Pipe (16x16) — Ellipse (G>=60), Fish (G>=70)
    # -------------------------------------------------------------------------
    print("\n=== BENCHMARK 3: Bifurcated Pipe (16x16) — Ellipse (G=60) & Fish-School (G=70) ===", flush=True)
    bf_mesh = Q2Q1Mesh(16, 16, BoundingBox(0.0, 0.0, 2.0, 2.0))
    bf_solver = FastFluidSolver(bf_mesh, FluidProblem.BIFFURCATED_PIPE)

    for fam, tgt_g in [("ellipse", 60.0), ("fish_school", 70.0)]:
        cache["bifurcated"][fam] = {}
        summary["bifurcated"][fam] = {}
        for gen_tag in ["gen4b_vf_gate", "gen4c_coupled"]:
            is_4c = gen_tag == "gen4c_coupled"
            r = run_square_global_optimization(bf_solver, sq_ens, SquareGlobalOptConfig(
                mode=fam, num_epochs=321, lr=4.5e-3,
                alpha0=4.0 if is_4c else 1.5, del_alpha=1.4 if is_4c else 0.60,
                constraint_type=ConstraintType.PERIMETER, desired_perimeter=tgt_g,
                sym_x_axis=False, sym_y_axis=False, snapshot_epochs=[320],
                re_init_j0_epoch=None, re_init_j0_epochs=[20, 60],
                print_every=320, nn_seed=FRESH_SEED,
                cell_scale_eps=bf_mesh.elem_dx,
                use_open_fluid_gate=(not is_4c), use_existence_field=is_4c,
                min_ab=0.10 if is_4c else 0.05,
            ))
            if is_4c:
                aud = audit_design_gen4c(bf_solver, FluidProblem.BIFFURCATED_PIPE, r["final"], sub_res=16, store_fields=True)
            else:
                aud = audit_design_unified(
                    bf_solver, FluidProblem.BIFFURCATED_PIPE, r["final"],
                    is_full_tensor_pred=True, is_phys_eps_opt=True, sub_res=16, store_fields=True,
                )
            cache["bifurcated"][fam][gen_tag] = aud
            summary["bifurcated"][fam][gen_tag] = aud["metrics"]
            m = aud["metrics"]
            print(
                f"  [Bifurcated {fam:11s} {gen_tag:13s} G={int(tgt_g)}] G_true={m['true_Gamma']:.1f} | "
                f"J={m['true_J_fixed_phys']:.2f} (err {m['rel_err_J_fixed_pct']:.2f}%) | Frob={m['cell_frob_med_pct']:.2f}% | "
                f"Explicit J_pump={m['explicit_J_pump']:.1f} (L2={m['hom_phys_vs_exp_vel_l2_pct']:.1f}%)",
                flush=True,
            )
    bf_solver.close()

    # -------------------------------------------------------------------------
    # BENCHMARK 4: Double Pipe (27x18, Area>=80 for both, Vol<=0.50 for fish_school)
    # -------------------------------------------------------------------------
    print("\n=== BENCHMARK 4: Double Pipe (27x18, Area>=80 & Fish Vol<=0.50) ===", flush=True)
    dp_mesh = Q2Q1Mesh(27, 18, BoundingBox(0.0, 0.0, 3.0, 2.0))
    dp_solver = FastFluidSolver(dp_mesh, FluidProblem.DOUBLE_PIPE)

    for fam in ["ellipse", "fish_school"]:
        cache["double_pipe"][fam] = {}
        summary["double_pipe"][fam] = {}
        for gen_tag in ["gen4b_vf_gate", "gen4c_coupled"]:
            is_4c = gen_tag == "gen4c_coupled"
            cache["double_pipe"][fam][gen_tag] = {}
            summary["double_pipe"][fam][gen_tag] = {}

            # Area >= 80.0 (both ellipse & fish_school)
            rp = run_square_global_optimization(dp_solver, sq_ens, SquareGlobalOptConfig(
                mode=fam, num_epochs=321, lr=4.5e-3,
                alpha0=4.0 if is_4c else 1.5, del_alpha=1.2 if is_4c else 0.45,
                constraint_type=ConstraintType.PERIMETER, desired_perimeter=80.0,
                sym_x_axis=True, sym_y_axis=True, snapshot_epochs=[320],
                re_init_j0_epoch=None, re_init_j0_epochs=[20, 60],
                print_every=320, nn_seed=FRESH_SEED,
                cell_scale_eps=dp_mesh.elem_dx,
                use_open_fluid_gate=(not is_4c), use_existence_field=is_4c,
                min_ab=0.10 if is_4c else 0.05,
            ))
            runs = [("per", rp)]

            # Vol <= 0.50 (fish_school only; ellipse max solid vf is 0.433 < 0.50)
            if fam == "fish_school":
                rv = run_square_global_optimization(dp_solver, sq_ens, SquareGlobalOptConfig(
                    mode=fam, num_epochs=321, lr=4.5e-3, alpha0=3.0, del_alpha=1.2,
                    constraint_type=ConstraintType.VOLUME, desired_vol_frac=0.50,
                    sym_x_axis=True, sym_y_axis=True, snapshot_epochs=[320],
                    re_init_j0_epoch=None, re_init_j0_epochs=[20, 60],
                    print_every=320, nn_seed=FRESH_SEED,
                    cell_scale_eps=dp_mesh.elem_dx,
                    use_open_fluid_gate=(not is_4c), use_existence_field=is_4c,
                    min_ab=0.10 if is_4c else 0.05,
                ))
                runs.append(("vol", rv))

            for tag, robj in runs:
                if is_4c:
                    aud = audit_design_gen4c(dp_solver, FluidProblem.DOUBLE_PIPE, robj["final"], sub_res=12, store_fields=True)
                else:
                    aud = audit_design_unified(
                        dp_solver, FluidProblem.DOUBLE_PIPE, robj["final"],
                        is_full_tensor_pred=True, is_phys_eps_opt=True, sub_res=12, store_fields=True,
                    )
                cache["double_pipe"][fam][gen_tag][tag] = aud
                summary["double_pipe"][fam][gen_tag][tag] = aud["metrics"]
                m = aud["metrics"]
                print(
                    f"  [DoublePipe {fam:11s} {gen_tag:13s} {tag}] vf={m['true_fluid_vf']:.3f}, G={m['true_Gamma']:.1f} | "
                    f"J={m['true_J_fixed_phys']:.2f} (err {m['rel_err_J_fixed_pct']:.2f}%) | Frob={m['cell_frob_med_pct']:.2f}% | "
                    f"Explicit J_pump={m['explicit_J_pump']:.1f} (L2={m['hom_phys_vs_exp_vel_l2_pct']:.1f}%)",
                    flush=True,
                )
    dp_solver.close()

    summary["total_compute_sec"] = float(time.time() - t_all)
    cache["summary"] = summary
    torch.save(cache, cache_path)
    out_json = os.path.join(res_dir, "biomimetic_ellipse_fish_summary.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved biomimetic cache & summary ({out_json}) in {summary['total_compute_sec']:.1f}s!", flush=True)
    return cache


# =============================================================================
# 2. PHASE B: RENDER 3 PUBLICATION-QUALITY BIOMIMETIC VISUALIZATION FIGURES
# =============================================================================

def _plot_explicit(ax, exp_dict, problem, title, add_cbar=True, vmax=None):
    u = exp_dict["u"].astype(np.float64)
    v = exp_dict["v"].astype(np.float64)
    umag = exp_dict["U_mag"].astype(np.float64)
    fmask = exp_dict["fluid_mask"]
    lx, ly = exp_dict["lx"], exp_dict["ly"]
    ny, nx = fmask.shape

    node_fluid = np.zeros((ny + 1, nx + 1), dtype=bool)
    node_fluid[:-1, :-1] |= (fmask == 1)
    node_fluid[:-1, 1:] |= (fmask == 1)
    node_fluid[1:, :-1] |= (fmask == 1)
    node_fluid[1:, 1:] |= (fmask == 1)
    u_plot = np.where(node_fluid, u, np.nan)
    v_plot = np.where(node_fluid, v, np.nan)
    umag_plot = np.where(node_fluid, umag, np.nan)

    if vmax is None:
        vmax = max(float(np.nanpercentile(umag_plot, 99.5)), 0.5)
    im = ax.imshow(
        umag_plot, origin="lower", extent=[0, lx, 0, ly], cmap="turbo",
        vmin=0.0, vmax=vmax, aspect="equal", interpolation="bilinear",
    )
    solid_rgba = np.zeros((ny, nx, 4), dtype=np.float32)
    solid_rgba[fmask == 0] = [0.16, 0.19, 0.24, 1.0]
    ax.imshow(solid_rgba, origin="lower", extent=[0, lx, 0, ly], aspect="equal", interpolation="nearest", zorder=3)

    xs = np.linspace(0, lx, nx + 1)
    ys = np.linspace(0, ly, ny + 1)
    ax.streamplot(
        xs, ys, np.nan_to_num(u_plot, nan=0.0), np.nan_to_num(v_plot, nan=0.0),
        color="white", linewidth=0.55, density=1.15, arrowsize=0.65, zorder=4,
    )
    draw_io_ports(ax, problem, lx, ly)
    ax.set_xlim(0, lx)
    ax.set_ylim(0, ly)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=8.0, pad=4)
    if add_cbar:
        div = make_axes_locatable(ax)
        cax = div.append_axes("right", size="4.5%", pad=0.05)
        cb = plt.colorbar(im, cax=cax)
        cb.ax.tick_params(labelsize=6.8)
        cb.set_label("|u|", fontsize=7.4)


def _draw_bio_micro(ax, aud, nx_m, ny_m, title, title_color="black", is_4c=False, lw=0.26):
    if is_4c:
        draw_multiscale_design_on_ax(
            ax, aud["shape_params_6"], aud["theta"], nx_m, ny_m,
            solid_vf_per_elem=aud["exist_mask"], min_vf_threshold=0.5, linewidth=lw,
        )
    else:
        draw_multiscale_design_on_ax(
            ax, aud["shape_params_6"], aud["theta"], nx_m, ny_m, linewidth=lw,
        )
    ax.set_title(title, fontsize=8.0, fontweight="bold", color=title_color, pad=4)


def render_fig1_diffuser_gallery(cache: dict, fig_dir: str):
    """Fig 1: Diffuser (Gamma=60) Visual Gallery — Pure Ellipse vs Biomimetic Fish-School across Gen 4a, 4b, 4c."""
    df = cache["diffuser"]
    fig = plt.figure(figsize=(16.8, 12.2), dpi=220)
    gs = GridSpec(4, 3, height_ratios=[1.0, 1.0, 1.0, 1.0], wspace=0.22, hspace=0.28)

    cols = [
        ("gen4a_eps1", "Gen 4a: Unscaled (eps=1)", "#16A085", False),
        ("gen4b_vf_gate", "Gen 4b: Phys eps^2 (vf-gate)", "#C0392B", False),
        ("gen4c_coupled", "Gen 4c: Phys eps^2 (Coupled chi)", "#6C3483", True),
    ]
    fams = [
        ("ellipse", "Pure Ellipse\n(m_eff=4, n=2)", 0),
        ("fish_school", "Biomimetic Fish School\n(m_eff=2, Smooth Hydrofoil)", 2),
    ]

    vmax_sh = max(
        float(np.percentile(df[f][g][60.0]["explicit"]["U_mag"], 99.5))
        for f in ("ellipse", "fish_school") for g, _, _, _ in cols
    )

    for fam, fam_lbl, r_base in fams:
        for c_i, (gkey, glbl, gcol, is_4c) in enumerate(cols):
            aud = df[fam][gkey][60.0]
            m = aud["metrics"]
            ax_m = fig.add_subplot(gs[r_base, c_i])
            sol_s = f" | solid={m['n_solid_cells']}/225" if is_4c else ""
            _draw_bio_micro(
                ax_m, aud, 15, 15,
                f"{glbl}\nG={m['true_Gamma']:.1f} | Frob={m['cell_frob_med_pct']:.2f}% | J err={m['rel_err_J_fixed_pct']:.2f}%{sol_s}",
                title_color=gcol, is_4c=is_4c, lw=0.28,
            )
            if c_i == 0:
                ax_m.set_ylabel(f"{fam_lbl}\nMicrostructure", fontsize=8.8, fontweight="bold", labelpad=6)

            ax_s = fig.add_subplot(gs[r_base + 1, c_i])
            j_hom = m["true_J_fixed_eps1"] if gkey == "gen4a_eps1" else m["true_J_fixed_phys"]
            _plot_explicit(
                ax_s, aud["explicit"], FluidProblem.DIFFUSER,
                f"300x300 Explicit: J_pump={m['explicit_J_pump']:.1f} | Vel L2={m['hom_phys_vs_exp_vel_l2_pct']:.1f}% (J_hom={j_hom:.1f})",
                add_cbar=(c_i == 2), vmax=vmax_sh,
            )
            if c_i == 0:
                ax_s.set_ylabel(f"{fam_lbl}\nExplicit Stokes", fontsize=8.8, fontweight="bold", labelpad=6)

    fig.suptitle(
        "Diffuser (15x15, Gamma=60): Pure-Ellipse & Biomimetic Fish-School Cascades Across Gen 4a, Gen 4b, and Gen 4c",
        fontsize=12.6, fontweight="bold", y=0.985,
    )
    out = os.path.join(fig_dir, "fig_bio_01_diffuser_ellipse_vs_fish.png")
    fig.savefig(out, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    print(f"  Rendered {out}", flush=True)


def render_fig2_devices_gallery(cache: dict, fig_dir: str):
    """Fig 2: Bent Pipe, Bifurcated Pipe, Double Pipe — Pure Ellipse & Fish-School under Gen 4b vs Gen 4c."""
    fig = plt.figure(figsize=(16.8, 12.6), dpi=220)
    gs = GridSpec(3, 4, wspace=0.22, hspace=0.34)

    rows = [
        ("Bent Pipe Area\n(20x60, G>=75.69)", FluidProblem.BENT_PIPE, 20, 60, [
            ("Ellipse G4b", cache["bent_pipe"]["ellipse"]["gen4b_vf_gate"]["per"], False, "#C0392B"),
            ("Ellipse G4c", cache["bent_pipe"]["ellipse"]["gen4c_coupled"]["per"], True, "#6C3483"),
            ("Fish School G4b", cache["bent_pipe"]["fish_school"]["gen4b_vf_gate"]["per"], False, "#D35400"),
            ("Fish School G4c", cache["bent_pipe"]["fish_school"]["gen4c_coupled"]["per"], True, "#1F618D"),
        ]),
        ("Bifurcated Pipe\n(16x16, Ell G=60 / Fish G=70)", FluidProblem.BIFFURCATED_PIPE, 16, 16, [
            ("Ellipse G4b (G=60)", cache["bifurcated"]["ellipse"]["gen4b_vf_gate"], False, "#C0392B"),
            ("Ellipse G4c (G=60)", cache["bifurcated"]["ellipse"]["gen4c_coupled"], True, "#6C3483"),
            ("Fish School G4b (G=70)", cache["bifurcated"]["fish_school"]["gen4b_vf_gate"], False, "#D35400"),
            ("Fish School G4c (G=70)", cache["bifurcated"]["fish_school"]["gen4c_coupled"], True, "#1F618D"),
        ]),
        ("Double Pipe Area\n(27x18, G>=80.0)", FluidProblem.DOUBLE_PIPE, 27, 18, [
            ("Ellipse G4b", cache["double_pipe"]["ellipse"]["gen4b_vf_gate"]["per"], False, "#C0392B"),
            ("Ellipse G4c", cache["double_pipe"]["ellipse"]["gen4c_coupled"]["per"], True, "#6C3483"),
            ("Fish School G4b", cache["double_pipe"]["fish_school"]["gen4b_vf_gate"]["per"], False, "#D35400"),
            ("Fish School G4c", cache["double_pipe"]["fish_school"]["gen4c_coupled"]["per"], True, "#1F618D"),
        ]),
    ]

    for r_i, (rname, prob, nx_m, ny_m, items) in enumerate(rows):
        for c_i, (lbl, aud, is_4c, col_c) in enumerate(items):
            ax = fig.add_subplot(gs[r_i, c_i])
            m = aud["metrics"]
            _draw_bio_micro(
                ax, aud, nx_m, ny_m,
                f"{lbl}\nG={m['true_Gamma']:.1f} | J_pump={m['explicit_J_pump']:.1f}\nJ err={m['rel_err_J_fixed_pct']:.2f}% | L2={m['hom_phys_vs_exp_vel_l2_pct']:.1f}%",
                title_color=col_c, is_4c=is_4c, lw=0.20 if nx_m <= 20 else 0.16,
            )
            if c_i == 0:
                ax.set_ylabel(rname, fontsize=8.6, fontweight="bold", labelpad=6)

    fig.suptitle(
        "Biomimetic Microstructure Gallery Across All Macro Devices: Pure-Ellipse & Fish-School Cascades (Gen 4b vs Gen 4c)",
        fontsize=12.4, fontweight="bold", y=0.985,
    )
    out = os.path.join(fig_dir, "fig_bio_02_bent_bifurc_dblpipe_biomimetic.png")
    fig.savefig(out, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    print(f"  Rendered {out}", flush=True)


def render_fig3_tradeoff_summary(cache: dict, c_prev: dict, c4c_lm: dict, fig_dir: str):
    """Fig 3: Quantitative Aesthetic-vs-Physics Tradeoff (Smooth Low-m vs Pure Ellipse vs Fish-School)."""
    fig = plt.figure(figsize=(16.4, 9.6), dpi=220)
    gs = GridSpec(2, 2, height_ratios=[1.05, 1.0], width_ratios=[1.0, 1.12], wspace=0.24, hspace=0.38)

    # 6 shared tasks across all families (using G=50, G=60 Diffuser, Bent Vol, Bent Per, DblPipe Per, plus Bifurcated)
    tasks = [
        ("Diffuser\nG=50",
         c_prev["bench1"]["gen4b_sq_phys"][50.0]["metrics"],
         c4c_lm["bench1_diffuser"][50.0]["metrics"],
         cache["diffuser"]["ellipse"]["gen4b_vf_gate"][50.0]["metrics"],
         cache["diffuser"]["ellipse"]["gen4c_coupled"][50.0]["metrics"],
         cache["diffuser"]["fish_school"]["gen4b_vf_gate"][50.0]["metrics"],
         cache["diffuser"]["fish_school"]["gen4c_coupled"][50.0]["metrics"]),
        ("Diffuser\nG=60",
         c_prev["bench1"]["gen4b_sq_phys"][60.0]["metrics"],
         c4c_lm["bench1_diffuser"][60.0]["metrics"],
         cache["diffuser"]["ellipse"]["gen4b_vf_gate"][60.0]["metrics"],
         cache["diffuser"]["ellipse"]["gen4c_coupled"][60.0]["metrics"],
         cache["diffuser"]["fish_school"]["gen4b_vf_gate"][60.0]["metrics"],
         cache["diffuser"]["fish_school"]["gen4c_coupled"][60.0]["metrics"]),
        ("Bent Pipe\nVol=0.75",
         c_prev["bench2"]["vol"]["gen4b_sq_phys"]["metrics"],
         c4c_lm["bench2_bent"]["vol"]["metrics"],
         cache["bent_pipe"]["ellipse"]["gen4b_vf_gate"]["vol"]["metrics"],
         cache["bent_pipe"]["ellipse"]["gen4c_coupled"]["vol"]["metrics"],
         cache["bent_pipe"]["fish_school"]["gen4b_vf_gate"]["vol"]["metrics"],
         cache["bent_pipe"]["fish_school"]["gen4c_coupled"]["vol"]["metrics"]),
        ("Bent Pipe\nG=75.69",
         c_prev["bench2"]["per"]["gen4b_sq_phys"]["metrics"],
         c4c_lm["bench2_bent"]["per"]["metrics"],
         cache["bent_pipe"]["ellipse"]["gen4b_vf_gate"]["per"]["metrics"],
         cache["bent_pipe"]["ellipse"]["gen4c_coupled"]["per"]["metrics"],
         cache["bent_pipe"]["fish_school"]["gen4b_vf_gate"]["per"]["metrics"],
         cache["bent_pipe"]["fish_school"]["gen4c_coupled"]["per"]["metrics"]),
        ("Bifurc.\n(G=60/70)",
         c_prev["bench3"]["gen4b_sq_phys"]["metrics"],
         c4c_lm["bench3_bifurcated"]["metrics"],
         cache["bifurcated"]["ellipse"]["gen4b_vf_gate"]["metrics"],
         cache["bifurcated"]["ellipse"]["gen4c_coupled"]["metrics"],
         cache["bifurcated"]["fish_school"]["gen4b_vf_gate"]["metrics"],
         cache["bifurcated"]["fish_school"]["gen4c_coupled"]["metrics"]),
        ("Dbl Pipe\nG=80",
         c_prev["bench4"]["per"]["gen4b_sq_phys"]["metrics"],
         c4c_lm["bench4_double_pipe"]["per"]["metrics"],
         cache["double_pipe"]["ellipse"]["gen4b_vf_gate"]["per"]["metrics"],
         cache["double_pipe"]["ellipse"]["gen4c_coupled"]["per"]["metrics"],
         cache["double_pipe"]["fish_school"]["gen4b_vf_gate"]["per"]["metrics"],
         cache["double_pipe"]["fish_school"]["gen4c_coupled"]["per"]["metrics"]),
    ]

    ser_labels = [
        "G4b Low-m (Flowers)", "G4c Low-m (Flowers)",
        "G4b Pure Ellipse", "G4c Pure Ellipse",
        "G4b Fish School", "G4c Fish School",
    ]
    ser_cols = ["#E59866", "#8E44AD", "#EC7063", "#C0392B", "#5DADE2", "#1F618D"]
    x = np.arange(len(tasks))
    w = 0.132
    t_names = [t[0] for t in tasks]

    # (a) Explicit Stokes J_pump
    ax_a = fig.add_subplot(gs[0, 0])
    all_a = []
    for s_i in range(6):
        vals = [t[s_i + 1]["explicit_J_pump"] for t in tasks]
        all_a.extend(vals)
        ax_a.bar(x + (s_i - 2.5) * w, vals, w, color=ser_cols[s_i], edgecolor="black", lw=0.45, label=ser_labels[s_i])
    ax_a.set_yscale("log")
    ax_a.set_ylim(min(all_a) * 0.5, max(all_a) * 6.0)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(t_names, fontsize=7.5)
    ax_a.set_ylabel("Full-Scale Explicit J_pump (log)")
    ax_a.set_title("(a) True Explicit Stokes Pumping Power", fontweight="bold")
    ax_a.legend(loc="upper right", frameon=True, fontsize=6.5, ncol=2)
    ax_a.grid(True, axis="y", alpha=0.25)

    # (b) Homogenized-vs-Explicit Velocity L2 (%)
    ax_b = fig.add_subplot(gs[0, 1])
    all_b = []
    for s_i in range(6):
        vals = [t[s_i + 1]["hom_phys_vs_exp_vel_l2_pct"] for t in tasks]
        all_b.extend(vals)
        ax_b.bar(x + (s_i - 2.5) * w, vals, w, color=ser_cols[s_i], edgecolor="black", lw=0.45, label=ser_labels[s_i])
    ax_b.axhline(10.0, color="#1F618D", linestyle="--", lw=1.0, alpha=0.8)
    ax_b.set_ylim(0, max(all_b) * 1.38)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(t_names, fontsize=7.5)
    ax_b.set_ylabel("Homogenized vs Explicit Velocity L2 (%)")
    ax_b.set_title("(b) Flow-Field Physical Agreement (Vel L2)", fontweight="bold")
    ax_b.legend(loc="upper right", frameon=True, fontsize=6.5, ncol=2)
    ax_b.grid(True, axis="y", alpha=0.25)

    # (c) Fixed-Lattice Macro J Error (%)
    ax_c = fig.add_subplot(gs[1, 0])
    all_c = []
    for s_i in range(6):
        vals = [max(t[s_i + 1]["rel_err_J_fixed_pct"], 0.005) for t in tasks]
        all_c.extend(vals)
        ax_c.bar(x + (s_i - 2.5) * w, vals, w, color=ser_cols[s_i], edgecolor="black", lw=0.45, label=ser_labels[s_i])
    ax_c.axhline(2.0, color="#0E6251", linestyle="--", lw=1.0, alpha=0.8)
    ax_c.set_yscale("log")
    ax_c.set_ylim(0.003, max(all_c) * 12.0)
    ax_c.set_xticks(x)
    ax_c.set_xticklabels(t_names, fontsize=7.5)
    ax_c.set_ylabel("Macro J Error vs Fixed-Lattice FEA (%)")
    ax_c.set_title("(c) Fixed-Lattice Macro J Accuracy", fontweight="bold")
    ax_c.legend(loc="upper right", frameon=True, fontsize=6.5, ncol=2)
    ax_c.grid(True, axis="y", alpha=0.25)

    # (d) Summary Table
    ax_d = fig.add_subplot(gs[1, 1])
    ax_d.axis("off")
    uc = cache["unit_cell"]
    uc_str = ["0.47%", "0.47%", f"{uc['ellipse']['frob_med_pct']:.2f}%", f"{uc['ellipse']['frob_med_pct']:.2f}%",
              f"{uc['fish_school']['frob_med_pct']:.2f}%", f"{uc['fish_school']['frob_med_pct']:.2f}%"]
    rows_t = []
    for s_i in range(6):
        frob_a = np.mean([t[s_i + 1]["cell_frob_med_pct"] for t in tasks])
        jerr_a = np.mean([t[s_i + 1]["rel_err_J_fixed_pct"] for t in tasks])
        jp_d60 = tasks[1][s_i + 1]["explicit_J_pump"]
        jp_a = np.mean([t[s_i + 1]["explicit_J_pump"] for t in tasks])
        vl2_a = np.mean([t[s_i + 1]["hom_phys_vs_exp_vel_l2_pct"] for t in tasks])
        rows_t.append([ser_labels[s_i], uc_str[s_i], f"{frob_a:.2f}%", f"{jerr_a:.2f}%", f"{jp_d60:.1f}", f"{jp_a:.1f}", f"{vl2_a:.1f}%"])

    col_labels = [
        "Variant & Family", "Unit Cell\nFrob Med", "6-Task\nCell Frob",
        "6-Task\nJ Err", "Diff G=60\nJ_pump", "6-Task Avg\nJ_pump", "6-Task\nVel L2",
    ]
    col_w = [0.25, 0.12, 0.12, 0.12, 0.13, 0.14, 0.12]
    tbl = ax_d.table(cellText=rows_t, colLabels=col_labels, colWidths=col_w, loc="center", cellLoc="center", bbox=[0.0, 0.05, 1.0, 0.86])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(7.3)
    for (r, c), cell in tbl.get_celld().items():
        if r == 0:
            cell.set_facecolor("#2C3E50")
            cell.set_text_props(color="white", fontweight="bold")
        elif r in (3, 4):
            cell.set_facecolor("#FDEDEC")
        elif r in (5, 6):
            cell.set_facecolor("#EBF5FB")
            if r == 6:
                cell.set_text_props(fontweight="bold")
        cell.set_edgecolor("#BDC3C7")
    ax_d.set_title("(d) Biomimetic Family vs. Low-m Summary (6 Tasks)", fontweight="bold", pad=8)

    fig.suptitle(
        "Aesthetics & Physics Unified: Pure-Ellipse and Fish-School Cascades vs. Low-m Flowers (Gen 4b & Gen 4c)",
        fontsize=12.4, fontweight="bold", y=0.985,
    )
    out = os.path.join(fig_dir, "fig_bio_03_aesthetic_vs_physics_tradeoff.png")
    fig.savefig(out, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    print(f"  Rendered {out}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args()

    data_dir = os.path.join(REPO_ROOT, "data")
    res_dir = os.path.join(REPO_ROOT, "results")
    fig_dir = os.path.join(REPO_ROOT, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    cache_path = os.path.join(data_dir, "biomimetic_gen4bc_cache.pt")
    c_prev = torch.load(os.path.join(data_dir, "square_global_benchmarks_cache.pt"), map_location="cpu", weights_only=False)
    c4c_lm = torch.load(os.path.join(data_dir, "gen4c_benchmarks_cache.pt"), map_location="cpu", weights_only=False)

    if args.plot_only:
        assert os.path.exists(cache_path), f"Cache not found: {cache_path}"
        cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    elif os.path.exists(cache_path) and not args.recompute:
        cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    else:
        cache = compute_all_biomimetic(data_dir, res_dir, cache_path)

    print("\n=== PHASE B: Rendering 3 Biomimetic Comparison Figures ===", flush=True)
    render_fig1_diffuser_gallery(cache, fig_dir)
    render_fig2_devices_gallery(cache, fig_dir)
    render_fig3_tradeoff_summary(cache, c_prev, c4c_lm, fig_dir)
    print("All 3 biomimetic comparison figures generated successfully!", flush=True)


if __name__ == "__main__":
    main()
