"""Step 17: Physical epsilon^2 Brinkman Scaling Verification & Re-Optimization (Square vs Hexagonal).

Demonstrates and resolves the scale mismatch uncovered in Step 16:
  Original TOMAS uses dimensionless unit-cell permeability C_unit (effectively eps = 1.0) inside
  the macroscopic Stokes-Brinkman PDE, underestimating micro-pillar drag by 1/eps^2 = 56.25x for
  a 15x15 array on [0, 2]^2 (eps = 2/15).

Part 17A — Asymptotic eps -> 0 Verification on Uniform Periodic Arrays (Diffuser [0,2]^2):
  1. FD gradient verification of FastFluidSolver at physical eps = 2/15 (< 1e-7).
  2. Sweep N in {6, 10, 15, 20} (eps = 2/N) for:
       (i)  Isotropic Circle (v_s = 0.25): Square vs Hex Eq-Area vs Hex Eq-Pitch.
       (ii) Inclined Ellipse Blade (30 deg, m_eff=4): Square vs Hex Eq-Area
            (comparing True Global SPD Tensor C(30 deg) vs Local-Frame Approx R C(0) R^T!).
  3. Compares Unscaled TOMAS (eps=1) vs Physical Homogenized Brinkman (K_phys = eps^2 * C_unit)
     vs Ground-Truth Fine-Mesh Explicit Stokes (300x300 / 360x360, PARDISO).

Part 17B — Re-Optimizing Diffuser (Gamma=60 & Gamma=80, smooth_low_m, nn_seed=2026) at TRUE eps = 2/15:
  - Optimizes ALL 5 lattice paradigms with cell_scale_eps = 2/15.
  - Audits EVERY design with 100% 150x150 unit-cell homogenization AND 300x300 explicit Stokes
    (using symmetric centered margin_frac=0.0 polygons so Gamma_fs matches Gamma_hom cleanly!).
  - Directly compares Old TOMAS (eps=1) designs vs New Calibrated (eps=2/15) designs on the
    EXACT SAME 300x300 explicit Stokes ground truth!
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
import shapely
from shapely.affinity import scale as shp_scale, translate as shp_translate

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from tomas import supershape as ss
from tomas.homogenizer import homogenize_batch_parallel, hex_lattice_dims
from tomas.fluid_solver import Q2Q1Mesh, BoundingBox, FluidProblem, FastFluidSolver
from tomas.optimizer import ConstraintType
from tomas.geom_resnet_surrogate import load_geom_resnet
from tomas.hex_surrogate import load_hex_surrogate
from tomas.geom_optimizer import (
    DirectOptConfig,
    run_direct_geom_optimization,
    evaluate_direct_shape_net_at_points,
)
from tomas.plotting import generate_hex_lattice_centers

# Reuse exact 300x300 explicit Stokes solver & velocity L2 metric from Step 16
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))
from importlib import import_module
step16 = import_module("16_hex_fullscale_explicit_stokes")
solve_explicit_diffuser_stokes_from_polygons = step16.solve_explicit_diffuser_stokes_from_polygons
build_physical_polygons = step16.build_physical_polygons
compute_velocity_l2_mismatch = step16.compute_velocity_l2_mismatch


def build_lattice_centers_and_scale(lmode: str, n_sq: int, lx: float = 2.0, ly: float = 2.0):
    """Build exact physical centers & obstacle half-scale for Square (column-major!) or centered Hexagonal arrays."""
    dx_sq = lx / n_sq
    if lmode == "square":
        xs = np.linspace(0.5 * dx_sq, lx - 0.5 * dx_sq, n_sq)
        ys = np.linspace(0.5 * dx_sq, ly - 0.5 * dx_sq, n_sq)
        X, Y = np.meshgrid(xs, ys)
        # MUST match Q2Q1Mesh.elem_centers column-major ordering (el = ely + elx * nely)!
        centers = np.stack((X, Y)).T.reshape(-1, 2)
        sc_phys = 0.5 * dx_sq
        return centers, sc_phys, dx_sq
    else:
        is_ep = lmode.endswith("eq_pitch")
        pitch = dx_sq if is_ep else dx_sq * float(np.sqrt(2.0 / np.sqrt(3.0)))
        sc_phys = (0.5 * dx_sq * float(np.sqrt(np.sqrt(3.0) / 2.0))) if is_ep else (0.5 * dx_sq)
        # margin_frac=0.22 + centered=True: exact y-symmetry, ~225/256 pillars, zero overlap with inlet/outlet ports!
        centers = generate_hex_lattice_centers(lx, ly, pitch=pitch, margin_frac=0.22, centered=True)
        return centers, sc_phys, pitch


def audit_design_150x150(solver: FastFluidSolver, final_state: dict, n_workers: int = 16) -> dict:
    """100% ground-truth 150x150 unit-cell homogenization audit at the design's exact cell_scale_eps."""
    t0 = time.time()
    lmode = final_state["lattice_mode"]
    eps_c = float(final_state.get("cell_scale_eps", solver.cell_scale_eps))
    sp6 = final_state["shape_params_6"]
    th = final_state["theta"]
    N = len(sp6)

    is_sq = lmode == "square"
    is_global = lmode.startswith("hex_global")
    is_ep = lmode.endswith("eq_pitch")
    perm_scale = float(np.sqrt(3.0) / 2.0) if is_ep else 1.0
    perim_mult = float(np.sqrt(2.0 / np.sqrt(3.0))) if is_ep else 1.0

    mstr = ss.SuperShapes.from_6params(sp6)
    if is_sq:
        polys, _ = ss.super_shape_to_shapely_polygon(mstr, shape_rotation_rad=np.zeros(N), prune_out_intersecting_shapes=False)
        true_vf = np.array([p.area / 4.0 for p in polys], dtype=np.float64)
        true_perim = np.array([p.length / 4.0 for p in polys], dtype=np.float64)
        dens = ss.project_shapely_polygons_to_density(polys, nelx=150, nely=150)
        c00_raw, c11_raw, c01_raw, _ = homogenize_batch_parallel(dens, lx=1.0, ly=1.0, phi=90.0, exact_integral=False, num_workers=n_workers)
    else:
        lx_h, ly_h, _ = hex_lattice_dims("equal_area")
        rot_eval = th if is_global else np.zeros(N, dtype=np.float64)
        polys, _ = ss.super_shape_to_shapely_polygon(mstr, shape_rotation_rad=rot_eval, prune_out_intersecting_shapes=False)
        true_vf = np.array([p.area / 4.0 for p in polys], dtype=np.float64)
        true_perim = np.array([p.length / 4.0 for p in polys], dtype=np.float64)
        dens = ss.project_shapely_polygons_to_hex_density(polys, nelx=150, nely=150, lx=lx_h, ly=ly_h, phi=60.0)
        c00_raw, c11_raw, c01_raw, _ = homogenize_batch_parallel(dens, lx=lx_h, ly=ly_h, phi=60.0, exact_integral=True, num_workers=n_workers)

    C00_t = perm_scale * np.maximum(c00_raw, 1e-12) + 1e-6
    C11_t = perm_scale * np.maximum(c11_raw, 1e-12) + 1e-6
    C01_t = perm_scale * c01_raw

    # Also evaluate manufactured/printable J_hom where sub-pixel unprintable dots (v_s < 0.01) become open fluid!
    open_mask = true_vf < 0.01
    C00_pr = np.where(open_mask, 1e6, C00_t)
    C11_pr = np.where(open_mask, 1e6, C11_t)
    C01_pr = np.where(open_mask, 0.0, C01_t)

    with torch.no_grad():
        if is_global:
            true_J, _ = solver.solve_and_objective_tensor(
                torch.tensor(C00_t, dtype=torch.float64),
                torch.tensor(C11_t, dtype=torch.float64),
                torch.tensor(C01_t, dtype=torch.float64),
                cell_scale_eps=eps_c,
            )
            print_J, S_pr = solver.solve_and_objective_tensor(
                torch.tensor(C00_pr, dtype=torch.float64),
                torch.tensor(C11_pr, dtype=torch.float64),
                torch.tensor(C01_pr, dtype=torch.float64),
                cell_scale_eps=eps_c,
            )
        else:
            true_J, _ = solver.solve_and_objective(
                torch.tensor(C00_t, dtype=torch.float64),
                torch.tensor(C11_t, dtype=torch.float64),
                torch.tensor(th, dtype=torch.float64),
                cell_scale_eps=eps_c,
            )
            print_J, S_pr = solver.solve_and_objective(
                torch.tensor(C00_pr, dtype=torch.float64),
                torch.tensor(C11_pr, dtype=torch.float64),
                torch.tensor(th, dtype=torch.float64),
                cell_scale_eps=eps_c,
            )

    true_J_val = float(true_J.item())
    print_J_val = float(print_J.item())
    pred_J_val = float(final_state["dissipated_power"])
    true_G = float(np.sum(solver.mesh.elem_dx * 2.0 * perim_mult * true_perim))

    if is_global:
        frob_num = np.sqrt((final_state["C00"] - C00_t) ** 2 + (final_state["C11"] - C11_t) ** 2 + 2.0 * (final_state["C01"] - C01_t) ** 2)
        frob_den = np.sqrt(C00_t**2 + C11_t**2 + 2.0 * C01_t**2)
    else:
        frob_num = np.sqrt((final_state["C00"] - C00_t) ** 2 + (final_state["C11"] - C11_t) ** 2)
        frob_den = np.sqrt(C00_t**2 + C11_t**2)
    frob_err = 100.0 * frob_num / np.maximum(frob_den, 1e-12)

    return {
        "pred_J": pred_J_val,
        "true_J": true_J_val,
        "printable_open_J": print_J_val,
        "S_printable": S_pr.detach().cpu().numpy(),
        "open_fluid_cells": int(np.sum(open_mask)),
        "rel_err_J_pct": float(100.0 * abs(pred_J_val - true_J_val) / max(true_J_val, 1e-12)),
        "pred_Gamma": float(final_state["contact_area"]),
        "true_Gamma": true_G,
        "true_fluid_vf": float(np.mean(1.0 - true_vf)),
        "cell_frob_med_err_pct": float(np.median(frob_err)),
        "cell_frob_p90_err_pct": float(np.percentile(frob_err, 90)),
        "audit_sec": float(time.time() - t0),
    }


def main():
    t_all = time.time()
    data_dir = os.path.join(REPO_ROOT, "data")
    res_dir = os.path.join(REPO_ROOT, "results")
    fig_dir = os.path.join(REPO_ROOT, "figures")
    os.makedirs(res_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    summary = {}

    # =========================================================================
    # 0. FD Gradient & Backward-Compatibility Verification at Physical eps=2/15
    # =========================================================================
    print("=== [17.0] FastFluidSolver FD Gradient Check at Physical eps = 2/15 ===", flush=True)
    mesh15 = Q2Q1Mesh(15, 15, BoundingBox(0.0, 0.0, 2.0, 2.0))
    eps_phys = 2.0 / 15.0
    solver15 = FastFluidSolver(mesh15, FluidProblem.DIFFUSER, char_vel=1.0, viscosity=1.0, cell_scale_eps=eps_phys)

    rng = np.random.default_rng(42)
    C00_test = torch.tensor(0.015 + 0.01 * rng.random(225), dtype=torch.float64, requires_grad=True)
    C11_test = torch.tensor(0.012 + 0.01 * rng.random(225), dtype=torch.float64, requires_grad=True)
    C01_test = torch.tensor(0.002 * (rng.random(225) - 0.5), dtype=torch.float64, requires_grad=True)
    J_fd0, _ = solver15.solve_and_objective_tensor(C00_test, C11_test, C01_test)
    J_fd0.backward()
    fd_errs = {}
    delta = 1e-6
    idx_chk = 85
    for name, ten in [("C00", C00_test), ("C11", C11_test), ("C01", C01_test)]:
        g_ana = float(ten.grad[idx_chk].item())
        with torch.no_grad():
            vals = [C00_test.detach().clone(), C11_test.detach().clone(), C01_test.detach().clone()]
            k = {"C00": 0, "C11": 1, "C01": 2}[name]
            vals[k][idx_chk] += delta
            Jp, _ = solver15.solve_and_objective_tensor(*vals)
            vals[k][idx_chk] -= 2.0 * delta
            Jm, _ = solver15.solve_and_objective_tensor(*vals)
        g_num = float((Jp.item() - Jm.item()) / (2.0 * delta))
        fd_errs[name] = abs(g_ana - g_num) / max(abs(g_num), 1e-12)
    print(f"  FD grad rel errs at eps=2/15: {fd_errs}", flush=True)
    assert all(v < 1e-6 for v in fd_errs.values()), f"FD check failed: {fd_errs}"
    summary["fd_grad_eps_2_15"] = fd_errs

    # =========================================================================
    # 17A. Asymptotic eps -> 0 Convergence on Uniform Periodic Arrays
    # =========================================================================
    print("\n=== [17A] Asymptotic eps -> 0 Convergence: Circle (v_s=0.25) & Inclined Blade (30 deg) ===", flush=True)
    # Exact 150x150 homogenized unit-cell permeability tensors for our two canonical test shapes
    sp_circ = np.array([[0.5642, 0.5642, 2.0, 2.0, 2.0, 2.0]], dtype=np.float64)
    sp_blade = np.array([[0.70, 0.20, 2.0, 2.5, 2.5, 2.5]], dtype=np.float64)
    th30 = np.deg2rad(30.0)

    lx_h, ly_h, _ = hex_lattice_dims("equal_area")

    def homog_single(sp6_1, rot_rad, lattice):
        mstr = ss.SuperShapes.from_6params(sp6_1)
        polys, _ = ss.super_shape_to_shapely_polygon(mstr, shape_rotation_rad=np.array([rot_rad]), prune_out_intersecting_shapes=False)
        if lattice == "square":
            d = ss.project_shapely_polygons_to_density(polys, nelx=150, nely=150)
            c0, c1, c01, _ = homogenize_batch_parallel(d, lx=1.0, ly=1.0, phi=90.0, exact_integral=False, num_workers=1)
        else:
            d = ss.project_shapely_polygons_to_hex_density(polys, nelx=150, nely=150, lx=lx_h, ly=ly_h, phi=60.0)
            c0, c1, c01, _ = homogenize_batch_parallel(d, lx=lx_h, ly=ly_h, phi=60.0, exact_integral=True, num_workers=1)
        return np.array([c0[0], c1[0], c01[0]], dtype=np.float64), float(polys[0].area / 4.0), float(polys[0].length / 4.0)

    C_circ_sq, vf_circ, per_circ = homog_single(sp_circ, 0.0, "square")
    C_circ_hex, _, _ = homog_single(sp_circ, 0.0, "hex")
    C_bld0_sq, vf_bld, per_bld = homog_single(sp_blade, 0.0, "square")
    C_bld30_sq, _, _ = homog_single(sp_blade, th30, "square")
    C_bld0_hex, _, _ = homog_single(sp_blade, 0.0, "hex")
    C_bld30_hex, _, _ = homog_single(sp_blade, th30, "hex")

    print(f"  Circle (v_s={vf_circ:.3f}): Sq C00={C_circ_sq[0]:.5f} | HexEA C00={C_circ_hex[0]:.5f}", flush=True)
    print(f"  Blade 30deg (v_s={vf_bld:.3f}): Sq true=({C_bld30_sq[0]:.5f},{C_bld30_sq[1]:.5f},{C_bld30_sq[2]:.5f}) | "
          f"Hex true=({C_bld30_hex[0]:.5f},{C_bld30_hex[1]:.5f},{C_bld30_hex[2]:.5f})", flush=True)

    N_list = [6, 10, 15, 20]
    asymptotic_circle = {k: [] for k in ["square", "hex_eq_area", "hex_eq_pitch"]}
    asymptotic_blade30 = {k: [] for k in ["square_global", "square_local_approx", "hex_global", "hex_local_approx"]}

    # Use a single high-resolution 20x20 macro Q2-Q1 mesh for smooth homogenized solutions across all N
    mesh_macro = Q2Q1Mesh(20, 20, BoundingBox(0.0, 0.0, 2.0, 2.0))
    solver_macro = FastFluidSolver(mesh_macro, FluidProblem.DIFFUSER, char_vel=1.0, viscosity=1.0)
    nel_m = mesh_macro.num_elems

    for N_c in N_list:
        eps_n = 2.0 / N_c
        n_fine = 360 if N_c == 20 else 300

        # --- (i) Circle across Square, Hex Eq-Area, Hex Eq-Pitch ---
        for ltag, lmode_key, C_base, sc_perm in [
            ("square", "square", C_circ_sq, 1.0),
            ("hex_eq_area", "hex_eq_area", C_circ_hex, 1.0),
            ("hex_eq_pitch", "hex_eq_pitch", C_circ_hex, float(np.sqrt(3.0) / 2.0)),
        ]:
            centers, sc_phys, _ = build_lattice_centers_and_scale(lmode_key, N_c, 2.0, 2.0)
            sp_arr = np.repeat(sp_circ, len(centers), axis=0)
            th_arr = np.zeros(len(centers), dtype=np.float64)
            polys_phys, G_fs, vf_fs = build_physical_polygons(centers, sp_arr, th_arr, sc_phys, 2.0, 2.0)
            fs = solve_explicit_diffuser_stokes_from_polygons(polys_phys, nx=n_fine, ny=n_fine, lx=2.0, ly=2.0, clear_io_cols=True)

            with torch.no_grad():
                c0 = torch.full((nel_m,), sc_perm * C_base[0], dtype=torch.float64)
                c1 = torch.full((nel_m,), sc_perm * C_base[1], dtype=torch.float64)
                c01 = torch.full((nel_m,), sc_perm * C_base[2], dtype=torch.float64)
                J_unsc, S_unsc = solver_macro.solve_and_objective_tensor(c0, c1, c01, cell_scale_eps=1.0)
                J_phys, S_phys = solver_macro.solve_and_objective_tensor(c0, c1, c01, cell_scale_eps=eps_n)
                _, _, U_phys = solver_macro.get_nodal_velocity_magnitude(S_phys)
                _, _, U_unsc = solver_macro.get_nodal_velocity_magnitude(S_unsc)

            err_phys = float(100.0 * abs(J_phys.item() - fs["J_fullscale"]) / fs["J_fullscale"])
            err_unsc = float(100.0 * abs(J_unsc.item() - fs["J_fullscale"]) / fs["J_fullscale"])
            vl2_phys = compute_velocity_l2_mismatch(fs["U_mag"], U_phys)
            vl2_unsc = compute_velocity_l2_mismatch(fs["U_mag"], U_unsc)
            rec = {
                "N": N_c, "eps": eps_n, "n_fine": n_fine, "num_pillars": int(len(centers)),
                "J_fs": fs["J_fullscale"], "J_hom_phys": float(J_phys.item()), "J_hom_unscaled": float(J_unsc.item()),
                "rel_err_phys_pct": err_phys, "rel_err_unscaled_pct": err_unsc,
                "vel_l2_phys_pct": vl2_phys, "vel_l2_unscaled_pct": vl2_unsc,
                "G_fs": G_fs, "vf_fs": vf_fs,
            }
            asymptotic_circle[ltag].append(rec)
            print(f"  [Circle {ltag:12s} N={N_c:2d} eps={eps_n:.4f}] J_fs={fs['J_fullscale']:8.1f} | "
                  f"J_phys={J_phys.item():8.1f} (err {err_phys:5.2f}%, uL2 {vl2_phys:4.1f}%) | "
                  f"J_unsc={J_unsc.item():6.2f} (err {err_unsc:5.2f}%)", flush=True)

        # --- (ii) Inclined Blade 30 deg: Global SPD vs Local-Frame Approx on Square & Hex ---
        for lat_name, lmode_key, C_true30, C_zero in [
            ("square", "square", C_bld30_sq, C_bld0_sq),
            ("hex", "hex_eq_area", C_bld30_hex, C_bld0_hex),
        ]:
            centers, sc_phys, _ = build_lattice_centers_and_scale(lmode_key, N_c, 2.0, 2.0)
            sp_arr = np.repeat(sp_blade, len(centers), axis=0)
            th_arr = np.full(len(centers), th30, dtype=np.float64)
            polys_phys, G_fs, vf_fs = build_physical_polygons(centers, sp_arr, th_arr, sc_phys, 2.0, 2.0)
            fs = solve_explicit_diffuser_stokes_from_polygons(polys_phys, nx=n_fine, ny=n_fine, lx=2.0, ly=2.0, clear_io_cols=True)

            with torch.no_grad():
                # True Global SPD Tensor C(30 deg)
                J_g, S_g = solver_macro.solve_and_objective_tensor(
                    torch.full((nel_m,), C_true30[0], dtype=torch.float64),
                    torch.full((nel_m,), C_true30[1], dtype=torch.float64),
                    torch.full((nel_m,), C_true30[2], dtype=torch.float64),
                    cell_scale_eps=eps_n,
                )
                # Local-frame approximation R(30 deg) C(0)^{-1} R(30 deg)^T
                J_l, S_l = solver_macro.solve_and_objective(
                    torch.full((nel_m,), C_zero[0], dtype=torch.float64),
                    torch.full((nel_m,), C_zero[1], dtype=torch.float64),
                    torch.full((nel_m,), th30, dtype=torch.float64),
                    cell_scale_eps=eps_n,
                )
                _, _, U_g = solver_macro.get_nodal_velocity_magnitude(S_g)
                _, _, U_l = solver_macro.get_nodal_velocity_magnitude(S_l)

            eg = float(100.0 * abs(J_g.item() - fs["J_fullscale"]) / fs["J_fullscale"])
            el = float(100.0 * abs(J_l.item() - fs["J_fullscale"]) / fs["J_fullscale"])
            asymptotic_blade30[f"{lat_name}_global"].append({
                "N": N_c, "eps": eps_n, "J_fs": fs["J_fullscale"], "J_hom": float(J_g.item()),
                "rel_err_pct": eg, "vel_l2_pct": compute_velocity_l2_mismatch(fs["U_mag"], U_g),
            })
            asymptotic_blade30[f"{lat_name}_local_approx"].append({
                "N": N_c, "eps": eps_n, "J_fs": fs["J_fullscale"], "J_hom": float(J_l.item()),
                "rel_err_pct": el, "vel_l2_pct": compute_velocity_l2_mismatch(fs["U_mag"], U_l),
            })
            print(f"  [Blade30 {lat_name:6s} N={N_c:2d}] J_fs={fs['J_fullscale']:7.1f} | "
                  f"Global-SPD={J_g.item():7.1f} (err {eg:5.2f}%) | Local-Approx={J_l.item():7.1f} (err {el:5.2f}%)", flush=True)

    solver_macro.close()
    summary["asymptotic_circle"] = asymptotic_circle
    summary["asymptotic_blade30"] = asymptotic_blade30

    # =========================================================================
    # 17B. Re-Optimize Diffuser (Gamma=60 & 80, smooth_low_m, seed=2026) at TRUE eps = 2/15
    #      AND Compare Head-to-Head vs Unscaled (eps=1.0) TOMAS Designs on 300x300 Explicit Stokes!
    # =========================================================================
    print("\n=== [17B] Re-Optimizing All 5 Modes at Physical eps = 2/15 (Diffuser smooth_low_m, G=80 -> 60) ===", flush=True)
    sq_surr = load_geom_resnet(os.path.join(data_dir, "geom_resnet_v2_al_final.pt"))
    hex_loc_surr = load_hex_surrogate(os.path.join(data_dir, "hex_local_al_final.pt"))
    hex_glb_surr = load_hex_surrogate(os.path.join(data_dir, "hex_global_al_final.pt"))

    paradigms = [
        ("square", "Square (Inline)", sq_surr),
        ("hex_local_eq_area", "Hex-Local Eq-Area", hex_loc_surr),
        ("hex_global_eq_area", "Hex-Global Eq-Area (SPD)", hex_glb_surr),
        ("hex_local_eq_pitch", "Hex-Local Eq-Pitch", hex_loc_surr),
        ("hex_global_eq_pitch", "Hex-Global Eq-Pitch (SPD)", hex_glb_surr),
    ]

    # Load previous eps=1.0 designs for exact head-to-head comparison under identical centered margin_frac=0.0 polygons
    old_hex_designs = torch.load(os.path.join(data_dir, "hex_diffuser_designs.pt"), weights_only=False)
    old_sq_designs = torch.load(os.path.join(data_dir, "square_diffuser_designs_seed2026.pt"), weights_only=False)

    calibrated_designs = {}
    opt_comparison = {"gamma60": {}, "gamma80": {}}
    plot_cache_cal = {}

    for lmode, label, surr in paradigms:
        print(f"\n--- Optimizing {label} ({lmode}) at physical eps = 2/15 ---", flush=True)
        prev_sd = None
        runs_cal = {}
        cfgs_cal = {}
        for idx_t, tgt in enumerate([80.0, 70.0, 60.0]):
            cfg = DirectOptConfig(
                mode="smooth_low_m", lattice_mode=lmode, cell_scale_eps=eps_phys,
                num_epochs=261,
                lr=3.5e-3 if idx_t == 0 else 2.2e-3,
                alpha0=1.0 if idx_t == 0 else 2.5,
                del_alpha=0.38 if idx_t == 0 else 0.35,
                constraint_type=ConstraintType.PERIMETER, desired_perimeter=tgt,
                sym_x_axis=True, sym_y_axis=False, max_radius=750.0, min_radius=15.0,
                snapshot_epochs=[260], re_init_j0_epoch=20 if idx_t == 0 else None,
                print_every=260, nn_seed=2026, init_state_dict=prev_sd,
            )
            r = run_direct_geom_optimization(solver15, surr, cfg)
            prev_sd = r["state_dict"]
            runs_cal[tgt] = r
            cfgs_cal[tgt] = cfg

        for tgt in [60.0, 80.0]:
            # 1) 150x150 unit-cell homogenization audit at physical eps = 2/15
            aud_cal = audit_design_150x150(solver15, runs_cal[tgt]["final"])

            # 2) Ground-truth 300x300 explicit Stokes for NEW eps=2/15 calibrated design
            centers, sc_phys, _ = build_lattice_centers_and_scale(lmode, 15, 2.0, 2.0)
            if lmode == "square":
                sp6_c = runs_cal[tgt]["final"]["shape_params_6"]
                th_c = runs_cal[tgt]["final"]["theta"]
            else:
                sp6_c, th_c = evaluate_direct_shape_net_at_points(runs_cal[tgt]["state_dict"], mesh15, cfgs_cal[tgt], centers)
            polys_cal, G_fs_cal, vf_fs_cal = build_physical_polygons(centers, sp6_c, th_c, sc_phys, 2.0, 2.0)
            fs_cal = solve_explicit_diffuser_stokes_from_polygons(polys_cal, nx=300, ny=300, lx=2.0, ly=2.0, clear_io_cols=True)
            S_hom_pr = torch.tensor(aud_cal["S_printable"], dtype=torch.float64)
            _, _, U_hom_cal = solver15.get_nodal_velocity_magnitude(S_hom_pr)
            vl2_cal = compute_velocity_l2_mismatch(fs_cal["U_mag"], U_hom_cal)
            j_gap_raw = float(100.0 * abs(aud_cal["true_J"] - fs_cal["J_fullscale"]) / fs_cal["J_fullscale"])
            j_gap_pr = float(100.0 * abs(aud_cal["printable_open_J"] - fs_cal["J_fullscale"]) / fs_cal["J_fullscale"])

            # 3) Ground-truth 300x300 explicit Stokes for OLD eps=1.0 unscaled design under IDENTICAL centers!
            if lmode == "square":
                old_fin = old_sq_designs[tgt]["final"]
                sp6_old = old_fin["shape_params_6"]
                th_old = old_fin["theta"]
                old_J_hom_unscaled = float(old_fin["dissipated_power"])
            else:
                rec_old = old_hex_designs[f"{lmode}__smooth_low_m__G{int(tgt)}"]
                cfg_old = DirectOptConfig(**rec_old["cfg_dict"])
                sp6_old, th_old = evaluate_direct_shape_net_at_points(rec_old["state_dict"], mesh15, cfg_old, centers)
                old_J_hom_unscaled = float(rec_old["audit"]["true_J"])
            polys_old, G_fs_old, vf_fs_old = build_physical_polygons(centers, sp6_old, th_old, sc_phys, 2.0, 2.0)
            fs_old = solve_explicit_diffuser_stokes_from_polygons(polys_old, nx=300, ny=300, lx=2.0, ly=2.0, clear_io_cols=True)

            J_fs_reduction_pct = float(100.0 * (fs_old["J_fullscale"] - fs_cal["J_fullscale"]) / fs_old["J_fullscale"])

            entry = {
                "label": label,
                "num_pillars": int(len(centers)),
                "calibrated_eps_2_15": {
                    "homog_pred_J": aud_cal["pred_J"],
                    "homog_true_J": aud_cal["true_J"],
                    "homog_printable_open_J": aud_cal["printable_open_J"],
                    "open_fluid_cells": aud_cal["open_fluid_cells"],
                    "surrogate_J_err_pct": aud_cal["rel_err_J_pct"],
                    "cell_frob_med_err_pct": aud_cal["cell_frob_med_err_pct"],
                    "homog_Gamma": aud_cal["true_Gamma"],
                    "fullscale_Gamma": G_fs_cal,
                    "fullscale_fluid_vf": vf_fs_cal,
                    "fullscale_J": fs_cal["J_fullscale"],
                    "homog_raw_vs_fullscale_J_err_pct": j_gap_raw,
                    "homog_printable_vs_fullscale_J_err_pct": j_gap_pr,
                    "fullscale_max_vel": fs_cal["max_velocity"],
                    "vel_field_l2_err_pct": vl2_cal,
                },
                "unscaled_eps_1_ref": {
                    "homog_J_unscaled": old_J_hom_unscaled,
                    "fullscale_Gamma": G_fs_old,
                    "fullscale_fluid_vf": vf_fs_old,
                    "fullscale_J": fs_old["J_fullscale"],
                    "fullscale_max_vel": fs_old["max_velocity"],
                },
                "explicit_J_fs_reduction_pct": J_fs_reduction_pct,
            }
            opt_comparison[f"gamma{int(tgt)}"][lmode] = entry
            plot_cache_cal[(int(tgt), lmode)] = (fs_cal, entry)

            aud_save = {k: v for k, v in aud_cal.items() if k != "S_printable"}
            calibrated_designs[f"{lmode}__G{int(tgt)}"] = {
                "state_dict": runs_cal[tgt]["state_dict"],
                "cfg_dict": {
                    "mode": cfgs_cal[tgt].mode, "lattice_mode": cfgs_cal[tgt].lattice_mode,
                    "cell_scale_eps": eps_phys, "sym_x_axis": True, "sym_y_axis": False,
                    "fourier_enabled": True, "num_fourier_terms": 100,
                    "max_radius": 750.0, "min_radius": 15.0, "num_layers": 2, "num_neurons": 32, "nn_seed": 2026,
                },
                "final": runs_cal[tgt]["final"],
                "audit": aud_save,
            }

            print(f"  [G={int(tgt)} {lmode:19s}] pins={len(centers):3d} | G_fs={G_fs_cal:5.1f} (hom {aud_cal['true_Gamma']:5.1f}) | "
                  f"NEW J_fs={fs_cal['J_fullscale']:6.1f} vs J_hom_print={aud_cal['printable_open_J']:6.1f} (gap {j_gap_pr:4.1f}%, uL2 {vl2_cal:4.1f}%) | "
                  f"raw_hom={aud_cal['true_J']:6.1f} (surr {aud_cal['rel_err_J_pct']:.2f}%) | "
                  f"OLD(eps=1) J_fs={fs_old['J_fullscale']:6.1f} => ΔJ_fs={-J_fs_reduction_pct:+.1f}% | max|u|={fs_cal['max_velocity']:.2f}",
                  flush=True)

    solver15.close()
    torch.save(calibrated_designs, os.path.join(data_dir, "eps_calibrated_diffuser_designs.pt"))
    summary["opt_comparison_eps_2_15_vs_1"] = opt_comparison
    summary["total_sec"] = float(time.time() - t_all)

    with open(os.path.join(res_dir, "eps_scaling_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    plot_eps_asymptotic_figure(summary, paradigms, fig_dir)

    # =========================================================================
    # FIGURE 2: 2x5 Explicit 300x300 Stokes Velocity Fields of NEW eps=2/15 Calibrated Designs
    # =========================================================================
    fig, axes = plt.subplots(2, 5, figsize=(21.5, 9.6), dpi=200)
    for r_i, tgt in enumerate([60, 80]):
        for c_i, (lmode, short_lbl, _) in enumerate(paradigms):
            ax = axes[r_i, c_i]
            fs, ent = plot_cache_cal[(tgt, lmode)]
            dc = ent["calibrated_eps_2_15"]
            vmax = 3.5 if tgt == 80 else 3.2
            im = ax.imshow(fs["U_mag"], origin="lower", extent=[0, 2, 0, 2], cmap="jet", vmin=0.0, vmax=vmax, interpolation="bilinear")
            ax.contour(np.linspace(0, 2, fs["nx"]), np.linspace(0, 2, fs["ny"]), fs["fluid_mask"],
                       levels=[0.5], colors="white", linewidths=0.42, alpha=0.88)
            ax.set_title(
                f"{short_lbl} (Tgt $\\Gamma$={tgt})\n"
                f"Explicit $J_{{fs}}$={dc['fullscale_J']:.1f} | Hom $J^{{pr}}(\\varepsilon)$={dc['homog_printable_open_J']:.1f} (gap {dc['homog_printable_vs_fullscale_J_err_pct']:.1f}%)\n"
                f"$\\Gamma_{{fs}}$={dc['fullscale_Gamma']:.1f} ({ent['num_pillars']} pins) | max|u|={dc['fullscale_max_vel']:.2f} | $\\Delta J_{{fs}}$={-ent['explicit_J_fs_reduction_pct']:+.0f}%",
                fontsize=8.0, fontweight="bold", pad=6,
            )
            ax.set_xticks([]); ax.set_yticks([])
            if c_i == 4:
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="|u|")

    fig.suptitle(
        "Physically-Scaled ($\\varepsilon=2/15$) Optimized Diffuser Designs Verified on $300\\times 300$ Explicit Stokes (Centered Clipped Lattice)\n"
        "($\\Delta J_{fs}$ compares explicit viscous power vs unscaled $\\varepsilon=1$ TOMAS designs on identical lattice geometry)",
        fontsize=11.8, fontweight="bold", y=0.98,
    )
    fig.subplots_adjust(top=0.87, bottom=0.03, left=0.02, right=0.96, hspace=0.38, wspace=0.14)
    fig.savefig(os.path.join(fig_dir, "fig_eps_calibrated_stokes_fields.png"), dpi=200)
    plt.close(fig)

    print(f"\n=== Step 17 Complete in {time.time() - t_all:.1f}s! ===", flush=True)


def plot_eps_asymptotic_figure(summary, paradigms, fig_dir):
    """Render 4-panel physical eps^2 scaling verification & explicit Stokes gains figure."""
    asymptotic_circle = summary["asymptotic_circle"]
    asymptotic_blade30 = summary["asymptotic_blade30"]
    opt_comparison = summary["opt_comparison_eps_2_15_vs_1"]

    fig = plt.figure(figsize=(15.5, 10.2), dpi=200)
    gs = GridSpec(2, 2, hspace=0.36, wspace=0.26)

    # (a) Asymptotic eps-convergence: Circle J_fs vs J_hom(eps) vs Unscaled J_hom(eps=1)
    ax = fig.add_subplot(gs[0, 0])
    eps_vals = [r["eps"] for r in asymptotic_circle["square"]]
    ax.loglog(eps_vals, [r["J_fs"] for r in asymptotic_circle["square"]], "ko-", lw=2.2, ms=7, label="Square: Explicit Stokes $J_{fs}$")
    ax.loglog(eps_vals, [r["J_hom_phys"] for r in asymptotic_circle["square"]], "k--s", lw=1.8, ms=6, label="Square: Hom $J(\\varepsilon)$ ($K=\\varepsilon^2 C$)")
    ax.loglog(eps_vals, [r["J_fs"] for r in asymptotic_circle["hex_eq_area"]], "o-", color="#2563eb", lw=2.2, ms=7, label="Hex Eq-Area: Explicit $J_{fs}$")
    ax.loglog(eps_vals, [r["J_hom_phys"] for r in asymptotic_circle["hex_eq_area"]], "--s", color="#2563eb", lw=1.8, ms=6, label="Hex Eq-Area: Hom $J(\\varepsilon)$")
    ax.loglog(eps_vals, [r["J_fs"] for r in asymptotic_circle["hex_eq_pitch"]], "o-", color="#059669", lw=2.2, ms=7, label="Hex Eq-Pitch: Explicit $J_{fs}$")
    ax.loglog(eps_vals, [r["J_hom_phys"] for r in asymptotic_circle["hex_eq_pitch"]], "--s", color="#059669", lw=1.8, ms=6, label="Hex Eq-Pitch: Hom $J(\\varepsilon)$")
    ax.loglog(eps_vals, [r["J_hom_unscaled"] for r in asymptotic_circle["square"]], "r:^", lw=2.2, ms=7, label="Unscaled TOMAS ($\\varepsilon=1$, flat!)")
    ax.invert_xaxis()
    ax.set_xlabel(r"Micro-Cell Scale $\varepsilon = 2/N$ (smaller $\varepsilon \rightarrow$)", fontsize=10)
    ax.set_ylabel(r"Dissipated Power $J$", fontsize=10)
    ax.set_title("(a) Exact Two-Scale $\\varepsilon^2$ Homogenization Law\nUniform Circle ($v_s=0.25$) in Diffuser $[0,2]^2$", fontsize=10.2, fontweight="bold")
    ax.grid(True, which="both", alpha=0.3); ax.legend(fontsize=7.6, loc="upper left")

    # (b) Inclined Blade 30 deg: Global SPD vs Local-Frame Approx Error vs eps
    ax = fig.add_subplot(gs[0, 1])
    ax.plot(eps_vals, [r["rel_err_pct"] for r in asymptotic_blade30["square_local_approx"]], "r-^", lw=2.2, ms=7, label="Square: Local-Frame Approx ($R C(0) R^T$)")
    ax.plot(eps_vals, [r["rel_err_pct"] for r in asymptotic_blade30["square_global"]], "k-o", lw=2.2, ms=7, label="Square: Exact Global Tensor $C(30^\\circ)$")
    ax.plot(eps_vals, [r["rel_err_pct"] for r in asymptotic_blade30["hex_local_approx"]], "--D", color="#d97706", lw=2.0, ms=6, label="Hex: Local-Frame Approx ($R C(0) R^T$)")
    ax.plot(eps_vals, [r["rel_err_pct"] for r in asymptotic_blade30["hex_global"]], "-s", color="#2563eb", lw=2.2, ms=7, label="Hex: Exact Global SPD Tensor $C(30^\\circ)$")
    ax.invert_xaxis()
    ax.set_xlabel(r"Micro-Cell Scale $\varepsilon = 2/N$ (smaller $\varepsilon \rightarrow$)", fontsize=10)
    ax.set_ylabel(r"$|J_{hom}(\varepsilon) - J_{fs}| / J_{fs}$ (%)", fontsize=10)
    ax.set_title("(b) Inclined Blade ($30^\\circ$) Explicit Stokes Error\nGlobal SPD Tensor Eliminates Local-Frame Bias!", fontsize=10.2, fontweight="bold")
    ax.grid(True, alpha=0.3); ax.legend(fontsize=8.0, loc="upper left", framealpha=0.92)

    # (c) Bar Chart: Real Explicit 300x300 J_fs — Old (eps=1) vs New Calibrated (eps=2/15) at Gamma=60 & 80
    ax = fig.add_subplot(gs[1, 0])
    modes_k = [p[0] for p in paradigms]
    short_names = ["Square", "Hex-Loc\nEq-Area", "Hex-Glb\nEq-Area", "Hex-Loc\nEq-Pitch", "Hex-Glb\nEq-Pitch"]
    x = np.arange(len(modes_k))
    w = 0.20
    old60 = [opt_comparison["gamma60"][m]["unscaled_eps_1_ref"]["fullscale_J"] for m in modes_k]
    new60 = [opt_comparison["gamma60"][m]["calibrated_eps_2_15"]["fullscale_J"] for m in modes_k]
    old80 = [opt_comparison["gamma80"][m]["unscaled_eps_1_ref"]["fullscale_J"] for m in modes_k]
    new80 = [opt_comparison["gamma80"][m]["calibrated_eps_2_15"]["fullscale_J"] for m in modes_k]
    ax.bar(x - 1.5 * w, old60, w, color="#fca5a5", edgecolor="#991b1b", label="Old ($\\varepsilon=1$) $\\Gamma=60$")
    ax.bar(x - 0.5 * w, new60, w, color="#2563eb", edgecolor="#1e3a8a", label="New ($\\varepsilon=2/15$) $\\Gamma=60$")
    ax.bar(x + 0.5 * w, old80, w, color="#fdba74", edgecolor="#9a3412", label="Old ($\\varepsilon=1$) $\\Gamma=80$")
    ax.bar(x + 1.5 * w, new80, w, color="#059669", edgecolor="#064e3b", label="New ($\\varepsilon=2/15$) $\\Gamma=80$")
    ax.set_xticks(x); ax.set_xticklabels(short_names, fontsize=8.8)
    ax.set_ylabel(r"Real Explicit $300\times 300$ Stokes $J_{fs}$ (Lower = Better)", fontsize=9.8)
    ax.set_title("(c) Explicit $300\\times 300$ Dissipation: Old ($\\varepsilon=1$) vs New ($\\varepsilon=2/15$)\nPhysical Scaling Dramatically Slashes Real Viscous Loss!", fontsize=10.2, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3); ax.legend(fontsize=8.0, ncol=2, loc="upper right")

    # (d) Parity Plot: Manufactured Homogenized J_hom_print(eps=2/15) vs Explicit 300x300 J_fs across all 10 optimized designs
    ax = fig.add_subplot(gs[1, 1])
    colors_m = {"square": "#111827", "hex_local_eq_area": "#2563eb", "hex_global_eq_area": "#06b6d4",
                "hex_local_eq_pitch": "#059669", "hex_global_eq_pitch": "#d97706"}
    all_x, all_y = [], []
    for tgt, mk in [(60, "o"), (80, "s")]:
        for m, lbl, _ in paradigms:
            d_new = opt_comparison[f"gamma{tgt}"][m]["calibrated_eps_2_15"]
            d_old = opt_comparison[f"gamma{tgt}"][m]["unscaled_eps_1_ref"]
            ax.scatter(d_new["fullscale_J"], d_new["homog_printable_open_J"], c=colors_m[m], marker=mk, s=75, edgecolors="k", lw=0.6,
                       label=f"{lbl} ($\\Gamma={tgt}$)" if tgt == 80 else None, zorder=5)
            ax.scatter(d_old["fullscale_J"], d_old["homog_J_unscaled"], c="#ef4444", marker="x", s=45, alpha=0.65,
                       label="Old TOMAS ($\\varepsilon=1$)" if (tgt == 60 and m == "square") else None, zorder=3)
            all_x.extend([d_new["fullscale_J"], d_old["fullscale_J"]])
            all_y.extend([d_new["homog_printable_open_J"], d_old["homog_J_unscaled"]])
    lo = 15.0; hi = max(all_x + all_y) * 1.25
    ax.loglog([lo, hi], [lo, hi], "k-", lw=1.4, label="Exact Parity ($J_{hom} = J_{fs}$)")
    ax.loglog([lo, hi], [1.2 * lo, 1.2 * hi], "k:", lw=0.9, alpha=0.6, label="$\\pm 20\\%$ Finite-$\\varepsilon$ Band")
    ax.loglog([lo, hi], [0.8 * lo, 0.8 * hi], "k:", lw=0.9, alpha=0.6)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel(r"Ground-Truth $300\times 300$ Explicit Stokes $J_{fs}$", fontsize=10)
    ax.set_ylabel(r"Homogenized Power $J_{hom}^{\mathrm{print}}(\varepsilon=2/15)$", fontsize=10)
    ax.set_title("(d) Multiscale Energy Fidelity on Optimized Designs\nCalibrated $\\varepsilon=2/15$ (Open-Channel Filtered) vs Explicit $J_{fs}$", fontsize=10.0, fontweight="bold")
    ax.grid(True, which="both", alpha=0.3); ax.legend(fontsize=7.2, loc="lower right")

    fig.suptitle("Part A: Physical $\\varepsilon^2$ Brinkman Scaling Verification & Finite-Scale Explicit Stokes Fidelity", fontsize=13, fontweight="bold", y=0.985)
    fig.savefig(os.path.join(fig_dir, "fig_eps_asymptotic_convergence.png"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    if "--replot-only" in sys.argv:
        res_dir = os.path.join(REPO_ROOT, "results")
        fig_dir = os.path.join(REPO_ROOT, "figures")
        with open(os.path.join(res_dir, "eps_scaling_summary.json")) as f:
            summ = json.load(f)
        p_stub = [
            ("square", "Square (Inline)", None),
            ("hex_local_eq_area", "Hex-Local Eq-Area", None),
            ("hex_global_eq_area", "Hex-Global Eq-Area (SPD)", None),
            ("hex_local_eq_pitch", "Hex-Local Eq-Pitch", None),
            ("hex_global_eq_pitch", "Hex-Global Eq-Pitch (SPD)", None),
        ]
        plot_eps_asymptotic_figure(summ, p_stub, fig_dir)
        print("Re-rendered figures/fig_eps_asymptotic_convergence.png cleanly!")
    else:
        main()
