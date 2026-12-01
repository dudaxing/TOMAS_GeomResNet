"""Step 21: High-Re Navier-Stokes-Brinkman-Forchheimer + Asymmetric 3-Hotspot Multi-Core Cold-Plate Optimization.

Uses calibrated Ward-Forchheimer inertia (c_F) and 2-layer thermal conductance (h_lat) from Step 20.
Asymmetric 3-hotspot die (H1 upper-upstream, H2 lower-downstream dead-zone GPU, H3 upper-downstream)
on [0, 2]^2 Diffuser (eps = 2/15, Pe = 80, k_b_tb = 4.0, sym_x_axis = False -> free asymmetric jet steering!).

Thermal objective directly targets hot-spot suppression via smooth p-norm (p=12):
    J_T = 0.70 * T_{s,p12} + 0.30 * mean(T_s)
    L(w_T) = (1 - w_T) * log(J_NS / J_ref) + 5.0 * w_T * (J_T / J_T_ref)

Experiment 21A — Reynolds Sweep Re in {0, 50, 150, 300} (w_T = 0.65) for Square, Hex-Global Eq-Area, Hex-Global Eq-Pitch:
  + Cross-Evaluation Proof: evaluates Stokes-designed (Re=0) cold plates at real Re=300 vs NS-designed (Re=300)!

Experiment 21B — Full 5-Lattice Pareto Front at High-Inertia Re = 150 (w_T in {0.25, 0.50, 0.70, 0.85}):
  Compares Square Inline vs Hex-Local/Hex-Global (Eq-Area & Eq-Pitch) + 100% 150x150 FEA audits!
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys
import time
import json
import numpy as np
import torch
import torch.optim as optim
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
from tomas.ns_fluid_solver import FastNSFluidSolver
from tomas.thermal_solver import (
    FastThermalSolver,
    maxwell_garnett_2d_conductivity,
    make_multihotspot_flux,
)
from tomas.optimizer import FourierProjection, apply_reflection
from tomas.geom_resnet_surrogate import load_geom_resnet
from tomas.hex_surrogate import load_hex_surrogate
from tomas.geom_optimizer import DirectShapeNet, DirectOptConfig, evaluate_direct_shape_net_at_points
from tomas.plotting import draw_hex_multiscale_design_on_ax, draw_multiscale_design_on_ax

step17 = import_module("17_eps_scaling_verification_and_opt")
step18 = import_module("18_thermal_fluid_coupled_opt")
step20 = import_module("20_ns_forchheimer_calibration_and_re_sweep")

build_lattice_centers_and_scale = step17.build_lattice_centers_and_scale
compute_h_eff_torch = step18.compute_h_eff_torch

EPS_PHYS = step20.EPS_PHYS
PECLET_HS = step20.PECLET_HS
K_BASE_TB_HS = step20.K_BASE_TB_HS
K_F = step20.K_F
K_S = step20.K_S
G_F = step20.G_F


def run_ns_hotspot_opt(
    ns_solver: FastNSFluidSolver,
    t_solver: FastThermalSolver,
    surrogate: torch.nn.Module,
    lattice_mode: str,
    w_T: float,
    c_F: float,
    h_lat: float,
    J_ref: float,
    JT_ref: float,
    num_epochs: int = 161,
    lr: float = 4.5e-3,
    nn_seed: int = 2026,
    init_state_dict: dict = None,
) -> dict:
    """Asymmetric (sym_x_axis=False) coupled NS-Forchheimer + 3-Hotspot p-norm optimization.

    Uses CosineAnnealingLR + smooth softmax lobe exploration (first 70% epochs, tau: 1.0 -> 0.03)
    followed by cross-entropy-locked hard-lobe continuous polishing (final 30% epochs) so the shared
    BatchNorm trunk never flips lobe_logits into untrained heads, with exact lowest-loss hard selection.
    """
    t0 = time.time()
    mesh = ns_solver.mesh
    is_global = lattice_mode.startswith("hex_global")
    is_ep = lattice_mode.endswith("eq_pitch")
    perm_scale = float(np.sqrt(3.0) / 2.0) if is_ep else 1.0
    perim_mult = float(np.sqrt(2.0 / np.sqrt(3.0))) if is_ep else 1.0

    for p in surrogate.parameters():
        p.requires_grad_(False)
    surrogate.eval()
    ns_solver.reset_warm_start()

    xy_raw = torch.tensor(mesh.elem_centers, dtype=torch.float64)
    # Asymmetric 3-hotspot die -> NO reflection symmetry! Free full-domain jet deflection!
    xy_ref, theta_signs = apply_reflection(
        xy_raw, sym_x_axis=False, sym_y_axis=False,
        mid_x=0.5 * mesh.length_x, mid_y=0.5 * mesh.length_y,
    )
    fmap = FourierProjection(mesh, enabled=True, num_terms=100, max_radius=750.0, min_radius=15.0)
    xy_feat = fmap.apply(xy_ref).detach()

    net = DirectShapeNet(input_dim=xy_feat.shape[1], mode="smooth_low_m", num_layers=2, num_neurons=32, seed=nn_seed)
    if init_state_dict is not None:
        net.load_state_dict(init_state_dict)

    optimizer = optim.Adam(net.parameters(), amsgrad=True, lr=lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=0.05 * lr)
    eps_floor = 1e-6
    elem_area = mesh.elem_dx * mesh.elem_dy
    hard_start = int(round(0.70 * (num_epochs - 1)))
    idx_lock = None
    best_hard_loss = float("inf")
    best_state = None
    best_sd = None

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(4)
    try:
        for epoch in range(num_epochs):
            optimizer.zero_grad()
            a, b, m, n1, n2, n3, theta_raw, aux = net(xy_feat)
            theta = theta_raw * theta_signs

            B = a.shape[0]
            is_hard = epoch >= hard_start

            if is_hard:
                if idx_lock is None:
                    idx_lock = torch.argmax(aux["lobe_logits"], dim=1).detach()
                # Exact hard single-branch evaluation matching evaluate_direct_shape_net_at_points
                idx_hard = torch.argmax(aux["lobe_logits"], dim=1).detach()
                row = torch.arange(B, device=a.device)
                a = aux["a_k"][row, idx_hard]
                b = aux["b_k"][row, idx_hard]
                m = (idx_hard + 1).to(dtype=torch.float64)
                n1 = aux["n1_k"][row, idx_hard]
                n2 = aux["n2_k"][row, idx_hard]
                n3 = aux["n3_k"][row, idx_hard]
                if is_global:
                    C00_raw, C11_raw, C01_raw, solid_vf, norm_perim, _ = surrogate(a, b, m, n1, n2, n3, theta, use_ste_round_m=False)
                else:
                    C00_raw, C11_raw, solid_vf, norm_perim, _ = surrogate(a, b, m, n1, n2, n3, use_ste_round_m=False)
                    C01_raw = None
            else:
                frac_s = epoch / max(hard_start, 1)
                tau = max(0.03, 1.0 * (0.03 / 1.0) ** min(frac_s, 1.0))
                w = torch.softmax(aux["lobe_logits"] / tau, dim=1)
                a3 = aux["a_k"].T.reshape(-1)
                b3 = aux["b_k"].T.reshape(-1)
                m3 = torch.cat([
                    torch.ones(B, dtype=torch.float64),
                    2.0 * torch.ones(B, dtype=torch.float64),
                    3.0 * torch.ones(B, dtype=torch.float64),
                ], dim=0)
                n13 = aux["n1_k"].T.reshape(-1)
                n23 = aux["n2_k"].T.reshape(-1)
                n33 = aux["n3_k"].T.reshape(-1)

                if is_global:
                    th3 = theta.repeat(3)
                    C00_3, C11_3, C01_3, vf_3, per_3, _ = surrogate(a3, b3, m3, n13, n23, n33, th3, use_ste_round_m=False)
                    logC00_k = torch.log10(torch.clamp(C00_3, min=1e-12)).view(3, B).T
                    logC11_k = torch.log10(torch.clamp(C11_3, min=1e-12)).view(3, B).T
                    rho_k = (C01_3 / torch.sqrt(torch.clamp(C00_3 * C11_3, min=1e-24))).view(3, B).T
                    vf_k = vf_3.view(3, B).T
                    per_k = per_3.view(3, B).T
                    C00_raw = torch.pow(10.0, torch.sum(w * logC00_k, dim=1))
                    C11_raw = torch.pow(10.0, torch.sum(w * logC11_k, dim=1))
                    C01_raw = torch.sum(w * rho_k, dim=1) * torch.sqrt(C00_raw * C11_raw)
                else:
                    C00_3, C11_3, vf_3, per_3, _ = surrogate(a3, b3, m3, n13, n23, n33, use_ste_round_m=False)
                    logC00_k = torch.log10(torch.clamp(C00_3, min=1e-12)).view(3, B).T
                    logC11_k = torch.log10(torch.clamp(C11_3, min=1e-12)).view(3, B).T
                    vf_k = vf_3.view(3, B).T
                    per_k = per_3.view(3, B).T
                    C00_raw = torch.pow(10.0, torch.sum(w * logC00_k, dim=1))
                    C11_raw = torch.pow(10.0, torch.sum(w * logC11_k, dim=1))
                    C01_raw = None
                solid_vf = torch.sum(w * vf_k, dim=1)
                norm_perim = torch.sum(w * per_k, dim=1)

            C00 = perm_scale * C00_raw + eps_floor
            C11 = perm_scale * C11_raw + eps_floor
            elem_perim = mesh.elem_dx * 2.0 * perim_mult * norm_perim
            a_s = elem_perim / elem_area

            if is_global:
                C01 = perm_scale * C01_raw
                J_ns, S = ns_solver.solve_and_objective_tensor(C00, C11, C01, solid_vf=solid_vf, c_F=c_F, cell_scale_eps=EPS_PHYS)
            else:
                C01 = None
                J_ns, S = ns_solver.solve_and_objective(C00, C11, theta, solid_vf=solid_vf, c_F=c_F, cell_scale_eps=EPS_PHYS)

            h_eff = compute_h_eff_torch(solid_vf, a_s, h_lat=h_lat)
            k_eff = maxwell_garnett_2d_conductivity(solid_vf, k_f=K_F, k_s=K_S)
            J_T, T_s, T_f = t_solver.solve_and_objective(S, h_eff, k_eff, p_norm=12.0, p_norm_weight=0.70)

            loss_phys = (1.0 - w_T) * torch.log(torch.clamp(J_ns / J_ref, min=1e-6)) + 5.0 * w_T * (J_T / JT_ref)
            if is_hard:
                # Cross-entropy consistency lock prevents shared BN trunk from drifting lobe_logits!
                loss = loss_phys + 0.30 * torch.nn.functional.cross_entropy(aux["lobe_logits"], idx_lock)
            else:
                loss = loss_phys

            loss_v = float(loss_phys.item())
            mean_ts = float(torch.sum(t_solver.area_weights_norm_t * T_s).item())
            p12_ts = float(torch.pow(torch.sum(t_solver.area_weights_norm_t * torch.pow(torch.clamp(T_s, min=1e-12), 12.0)), 1.0 / 12.0).item())
            max_ts = float(T_s.max().item())
            jns_v = float(J_ns.item())
            jt_v = float(J_T.item())
            g_v = float(torch.sum(elem_perim).item())
            vf_v = float(torch.mean(1.0 - solid_vf).item())

            if is_hard and loss_v < best_hard_loss:
                best_hard_loss = loss_v
                best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                best_state = {
                    "lattice_mode": lattice_mode,
                    "reynolds": float(ns_solver.reynolds),
                    "w_T": float(w_T),
                    "cell_scale_eps": EPS_PHYS,
                    "shape_params_6": torch.stack([a, b, m, n1, n2, n3], dim=1).detach().cpu().numpy().copy(),
                    "theta": theta.detach().cpu().numpy().copy(),
                    "C00": C00.detach().cpu().numpy().copy(),
                    "C11": C11.detach().cpu().numpy().copy(),
                    "C01": C01.detach().cpu().numpy().copy() if C01 is not None else np.zeros(B, dtype=np.float64),
                    "solid_vf": solid_vf.detach().cpu().numpy().copy(),
                    "a_s": a_s.detach().cpu().numpy().copy(),
                    "S": S.detach().cpu().numpy().copy(),
                    "T_s": T_s.detach().cpu().numpy().copy(),
                    "T_f": T_f.detach().cpu().numpy().copy(),
                    "J_NS": jns_v,
                    "J_T": jt_v,
                    "mean_T_s": mean_ts,
                    "p12_T_s": p12_ts,
                    "max_T_s": max_ts,
                    "Gamma": g_v,
                    "fluid_vf": vf_v,
                }

            if epoch in (0, hard_start - 1, num_epochs - 1):
                print(
                    f"  [NS Re={int(ns_solver.reynolds):3d} {lattice_mode:19s} wT={w_T:.2f}] Ep {epoch:3d}/{num_epochs-1} | "
                    f"J_NS={jns_v:7.1f} | max_Ts={max_ts:.4f} (p12={p12_ts:.4f}, mean={mean_ts:.4f}) | G={g_v:5.1f} | vf_f={vf_v:.3f}",
                    flush=True,
                )

            if epoch < num_epochs - 1:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                optimizer.step()
                scheduler.step()
    finally:
        torch.set_num_threads(prev_threads)

    print(
        f"    -> [Best Hard Re={int(ns_solver.reynolds):3d} {lattice_mode:19s} wT={w_T:.2f}] "
        f"J_NS={best_state['J_NS']:7.1f} | max_Ts={best_state['max_T_s']:.4f} (p12={best_state['p12_T_s']:.4f}) | "
        f"G={best_state['Gamma']:5.1f} | vf_f={best_state['fluid_vf']:.3f} ({time.time() - t0:.1f}s)",
        flush=True,
    )
    return {
        "final": best_state,
        "state_dict": best_sd,
        "elapsed_sec": float(time.time() - t0),
    }


def audit_ns_hotspot_150x150(
    ns_solver: FastNSFluidSolver,
    t_solver: FastThermalSolver,
    final_state: dict,
    c_F: float,
    h_lat: float,
    num_workers: int = 16,
) -> dict:
    """100% 150x150 exact homogenization audit for coupled NS-Forchheimer + 3-Hotspot p-norm."""
    lmode = final_state["lattice_mode"]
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
        c00_r, c11_r, c01_r, _ = homogenize_batch_parallel(dens, lx=1.0, ly=1.0, phi=90.0, exact_integral=False, num_workers=num_workers)
    else:
        lx_h, ly_h, _ = hex_lattice_dims("equal_area")
        rot_eval = th if is_global else np.zeros(N, dtype=np.float64)
        polys, _ = ss.super_shape_to_shapely_polygon(mstr, shape_rotation_rad=rot_eval, prune_out_intersecting_shapes=False)
        true_vf = np.array([p.area / 4.0 for p in polys], dtype=np.float64)
        true_perim = np.array([p.length / 4.0 for p in polys], dtype=np.float64)
        dens = ss.project_shapely_polygons_to_hex_density(polys, nelx=150, nely=150, lx=lx_h, ly=ly_h, phi=60.0)
        c00_r, c11_r, c01_r, _ = homogenize_batch_parallel(dens, lx=lx_h, ly=ly_h, phi=60.0, exact_integral=True, num_workers=num_workers)

    C00_t = perm_scale * np.maximum(c00_r, 1e-12) + 1e-6
    C11_t = perm_scale * np.maximum(c11_r, 1e-12) + 1e-6
    C01_t = perm_scale * c01_r
    elem_perim_t = ns_solver.mesh.elem_dx * 2.0 * perim_mult * true_perim
    a_s_t = elem_perim_t / (ns_solver.mesh.elem_dx * ns_solver.mesh.elem_dy)

    ns_solver.reset_warm_start()
    with torch.no_grad():
        vf_ten = torch.tensor(true_vf, dtype=torch.float64)
        as_ten = torch.tensor(a_s_t, dtype=torch.float64)
        if is_global:
            Jns_t, S_t = ns_solver.solve_and_objective_tensor(
                torch.tensor(C00_t), torch.tensor(C11_t), torch.tensor(C01_t),
                solid_vf=vf_ten, c_F=c_F, cell_scale_eps=EPS_PHYS,
            )
        else:
            Jns_t, S_t = ns_solver.solve_and_objective(
                torch.tensor(C00_t), torch.tensor(C11_t), torch.tensor(th),
                solid_vf=vf_ten, c_F=c_F, cell_scale_eps=EPS_PHYS,
            )
        h_t = compute_h_eff_torch(vf_ten, as_ten, h_lat=h_lat)
        k_t = maxwell_garnett_2d_conductivity(vf_ten, k_f=K_F, k_s=K_S)
        JT_t, Ts_t, _ = t_solver.solve_and_objective(S_t, h_t, k_t, p_norm=12.0, p_norm_weight=0.70)

    p12_t = float(torch.pow(torch.sum(t_solver.area_weights_norm_t * torch.pow(torch.clamp(Ts_t, min=1e-12), 12.0)), 1.0 / 12.0).item())
    lobe_vals = np.round(sp6[:, 2]).astype(int) * 2
    lobe_pct = {str(k): float(100.0 * np.mean(lobe_vals == k)) for k in sorted(np.unique(lobe_vals))}

    return {
        "pred_J_NS": float(final_state["J_NS"]),
        "true_J_NS": float(Jns_t.item()),
        "rel_err_J_NS_pct": float(100.0 * abs(final_state["J_NS"] - Jns_t.item()) / max(Jns_t.item(), 1e-12)),
        "pred_p12_T_s": float(final_state["p12_T_s"]),
        "true_p12_T_s": p12_t,
        "rel_err_p12_pct": float(100.0 * abs(final_state["p12_T_s"] - p12_t) / max(p12_t, 1e-12)),
        "true_max_T_s": float(Ts_t.max().item()),
        "true_mean_T_s": float(torch.sum(t_solver.area_weights_norm_t * Ts_t).item()),
        "true_Gamma": float(np.sum(elem_perim_t)),
        "true_fluid_vf": float(np.mean(1.0 - true_vf)),
        "lobe_pct": lobe_pct,
    }


def main():
    t_all = time.time()
    data_dir = os.path.join(REPO_ROOT, "data")
    res_dir = os.path.join(REPO_ROOT, "results")
    fig_dir = os.path.join(REPO_ROOT, "figures")

    with open(os.path.join(res_dir, "ns_forchheimer_calibration.json")) as f:
        cal20 = json.load(f)
    c_F_fit = float(cal20["forchheimer_calibration"]["c_F_fitted"])
    h_lat_hs = float(cal20["thermal_3hotspot_calibration"]["h_lat_fitted"])
    print(f"=== Loaded Calibrated Physics: c_F = {c_F_fit:.4f}, h_lat (Pe=80 3-Hotspot) = {h_lat_hs:.4f} ===", flush=True)

    mesh = Q2Q1Mesh(15, 15, BoundingBox(0.0, 0.0, 2.0, 2.0))
    t_solver = FastThermalSolver(mesh, FluidProblem.DIFFUSER, peclet=PECLET_HS, k_base_tb=K_BASE_TB_HS, q_base=make_multihotspot_flux)
    re_list = [0.0, 50.0, 150.0, 300.0]
    ns_solvers = {r: FastNSFluidSolver(mesh, FluidProblem.DIFFUSER, reynolds=r, cell_scale_eps=EPS_PHYS) for r in re_list}

    # Compute empty-diffuser reference (J_ref, JT_ref) at each Reynolds number
    empty_refs = {}
    with torch.no_grad():
        for r in re_list:
            ns_solvers[r].reset_warm_start()
            Je, Se = ns_solvers[r].solve_and_objective_tensor(
                torch.full((225,), 1e6, dtype=torch.float64),
                torch.full((225,), 1e6, dtype=torch.float64),
                torch.zeros(225, dtype=torch.float64),
                solid_vf=torch.zeros(225, dtype=torch.float64),
                c_F=0.0, cell_scale_eps=1.0,
            )
            JTe, Tse, _ = t_solver.solve_and_objective(
                Se, torch.full((225,), G_F, dtype=torch.float64), torch.full((225,), K_F, dtype=torch.float64),
                p_norm=12.0, p_norm_weight=0.70,
            )
            p12e = float(torch.pow(torch.sum(t_solver.area_weights_norm_t * torch.pow(torch.clamp(Tse, min=1e-12), 12.0)), 1.0 / 12.0).item())
            empty_refs[r] = {
                "J_NS": float(Je.item()), "J_T": float(JTe.item()),
                "max_T_s": float(Tse.max().item()), "p12_T_s": p12e,
                "mean_T_s": float(torch.sum(t_solver.area_weights_norm_t * Tse).item()),
            }
            print(f"  [Empty Ref Re={int(r):3d}] J_NS={Je.item():.2f} | max_Ts={Tse.max().item():.4f} | p12={p12e:.4f}", flush=True)

    sq_surr = load_geom_resnet(os.path.join(data_dir, "geom_resnet_v2_al_final.pt"))
    hex_loc_surr = load_hex_surrogate(os.path.join(data_dir, "hex_local_al_final.pt"))
    hex_glb_surr = load_hex_surrogate(os.path.join(data_dir, "hex_global_al_final.pt"))

    all_paradigms = [
        ("square", "Square (Inline)", sq_surr),
        ("hex_local_eq_area", "Hex-Local Eq-Area", hex_loc_surr),
        ("hex_global_eq_area", "Hex-Global Eq-Area (SPD)", hex_glb_surr),
        ("hex_local_eq_pitch", "Hex-Local Eq-Pitch", hex_loc_surr),
        ("hex_global_eq_pitch", "Hex-Global Eq-Pitch (SPD)", hex_glb_surr),
    ]
    sweep_paradigms = [
        ("square", "Square (Inline)", sq_surr),
        ("hex_global_eq_area", "Hex-Global Eq-Area (SPD)", hex_glb_surr),
        ("hex_global_eq_pitch", "Hex-Global Eq-Pitch (SPD)", hex_glb_surr),
    ]

    saved_designs = {"c_F": c_F_fit, "h_lat": h_lat_hs, "empty_refs": {str(int(k)): v for k, v in empty_refs.items()}, "re_sweep": {}, "re150_pareto": {}}

    # =========================================================================
    # 21A. Reynolds Sweep Re in {0, 50, 150, 300} (w_T = 0.65) + Stokes-vs-NS Cross-Eval
    # =========================================================================
    print("\n=== [21A] Reynolds Sweep Re in {0, 50, 150, 300} at w_T = 0.65 (Asymmetric 3-Hotspot Die) ===", flush=True)
    re_sweep_summary = {}
    cross_eval_re300 = {}

    for lmode, label, surr in sweep_paradigms:
        print(f"\n--- Re Sweep: {label} ({lmode}) ---", flush=True)
        re_sweep_summary[lmode] = {}
        for idx_r, r in enumerate(re_list):
            run = run_ns_hotspot_opt(
                ns_solvers[r], t_solver, surr, lmode, w_T=0.65, c_F=c_F_fit, h_lat=h_lat_hs,
                J_ref=empty_refs[0.0]["J_NS"], JT_ref=empty_refs[0.0]["J_T"],
                num_epochs=161, lr=4.5e-3,
                nn_seed=2026, init_state_dict=None,
            )
            fin = run["final"]
            rec_out = {
                "J_NS": fin["J_NS"], "J_T": fin["J_T"], "max_T_s": fin["max_T_s"],
                "p12_T_s": fin["p12_T_s"], "mean_T_s": fin["mean_T_s"],
                "Gamma": fin["Gamma"], "fluid_vf": fin["fluid_vf"],
            }
            if r == 300.0:
                aud = audit_ns_hotspot_150x150(ns_solvers[300.0], t_solver, fin, c_F=c_F_fit, h_lat=h_lat_hs)
                rec_out["audit_150x150"] = aud
                print(f"    [Audit Re=300 {lmode}] True J_NS={aud['true_J_NS']:.1f} (err {aud['rel_err_J_NS_pct']:.2f}%) | "
                      f"True p12={aud['true_p12_T_s']:.4f} (err {aud['rel_err_p12_pct']:.2f}%, max={aud['true_max_T_s']:.4f}) | lobes={aud['lobe_pct']}", flush=True)
            re_sweep_summary[lmode][str(int(r))] = rec_out
            saved_designs["re_sweep"][f"{lmode}__Re{int(r)}"] = {
                "state_dict": run["state_dict"],
                "cfg_dict": {
                    "mode": "smooth_low_m", "lattice_mode": lmode, "cell_scale_eps": EPS_PHYS,
                    "sym_x_axis": False, "sym_y_axis": False, "fourier_enabled": True,
                    "num_fourier_terms": 100, "max_radius": 750.0, "min_radius": 15.0,
                    "num_layers": 2, "num_neurons": 32, "nn_seed": 2026,
                },
                "final": fin,
            }

        # Macro cross-evaluation: Evaluate Stokes (Re=0) design at real Re=300!
        fin0 = saved_designs["re_sweep"][f"{lmode}__Re0"]["final"]
        is_global = lmode.startswith("hex_global")
        ns_solvers[300.0].reset_warm_start()
        with torch.no_grad():
            vf0 = torch.tensor(fin0["solid_vf"], dtype=torch.float64)
            as0 = torch.tensor(fin0["a_s"], dtype=torch.float64)
            if is_global:
                Jc, Sc = ns_solvers[300.0].solve_and_objective_tensor(
                    torch.tensor(fin0["C00"]), torch.tensor(fin0["C11"]), torch.tensor(fin0["C01"]),
                    solid_vf=vf0, c_F=c_F_fit, cell_scale_eps=EPS_PHYS,
                )
            else:
                Jc, Sc = ns_solvers[300.0].solve_and_objective(
                    torch.tensor(fin0["C00"]), torch.tensor(fin0["C11"]), torch.tensor(fin0["theta"]),
                    solid_vf=vf0, c_F=c_F_fit, cell_scale_eps=EPS_PHYS,
                )
            JTc, Tsc, _ = t_solver.solve_and_objective(
                Sc, compute_h_eff_torch(vf0, as0, h_lat_hs), maxwell_garnett_2d_conductivity(vf0, K_F, K_S),
                p_norm=12.0, p_norm_weight=0.70,
            )
            p12c = float(torch.pow(torch.sum(t_solver.area_weights_norm_t * torch.pow(torch.clamp(Tsc, min=1e-12), 12.0)), 1.0 / 12.0).item())
        fin300 = saved_designs["re_sweep"][f"{lmode}__Re300"]["final"]
        cross_eval_re300[lmode] = {
            "stokes_design_at_Re300": {"J_NS": float(Jc.item()), "max_T_s": float(Tsc.max().item()), "p12_T_s": p12c},
            "ns300_design_at_Re300": {"J_NS": fin300["J_NS"], "max_T_s": fin300["max_T_s"], "p12_T_s": fin300["p12_T_s"]},
        }
        print(f"  [Cross-Eval @ Re=300 {lmode}] Stokes-Design: J_NS={Jc.item():.1f}, max_Ts={Tsc.max().item():.4f} vs "
              f"NS300-Design: J_NS={fin300['J_NS']:.1f}, max_Ts={fin300['max_T_s']:.4f}", flush=True)

    # =========================================================================
    # 21B. Full 5-Lattice Pareto Front at High-Inertia Re = 150 (w_T in {0.25, 0.50, 0.70, 0.85})
    # =========================================================================
    print("\n=== [21B] Full 5-Lattice Pareto Front at Re = 150 (w_T in {0.25, 0.50, 0.70, 0.85}) ===", flush=True)
    weights_p = [0.25, 0.50, 0.70, 0.85]
    re150_pareto = {}

    for lmode, label, surr in all_paradigms:
        print(f"\n--- Re=150 Pareto: {label} ({lmode}) ---", flush=True)
        pts = []
        aud70 = None
        for idx_w, w_T in enumerate(weights_p):
            run = run_ns_hotspot_opt(
                ns_solvers[150.0], t_solver, surr, lmode, w_T=w_T, c_F=c_F_fit, h_lat=h_lat_hs,
                J_ref=empty_refs[150.0]["J_NS"], JT_ref=empty_refs[150.0]["J_T"],
                num_epochs=161, lr=4.5e-3,
                nn_seed=2026, init_state_dict=None,
            )
            fin = run["final"]
            pts.append({
                "w_T": w_T, "J_NS": fin["J_NS"], "J_T": fin["J_T"],
                "max_T_s": fin["max_T_s"], "p12_T_s": fin["p12_T_s"], "mean_T_s": fin["mean_T_s"],
                "Gamma": fin["Gamma"], "fluid_vf": fin["fluid_vf"],
            })
            if w_T == 0.70:
                aud70 = audit_ns_hotspot_150x150(ns_solvers[150.0], t_solver, fin, c_F=c_F_fit, h_lat=h_lat_hs)
                print(f"    [Audit Re=150 wT=0.70 {lmode}] True J_NS={aud70['true_J_NS']:.1f} (err {aud70['rel_err_J_NS_pct']:.2f}%) | "
                      f"True p12={aud70['true_p12_T_s']:.4f} (err {aud70['rel_err_p12_pct']:.2f}%, max={aud70['true_max_T_s']:.4f}) | lobes={aud70['lobe_pct']}", flush=True)
            saved_designs["re150_pareto"][f"{lmode}__wT{int(round(100*w_T))}"] = {
                "state_dict": run["state_dict"],
                "cfg_dict": {
                    "mode": "smooth_low_m", "lattice_mode": lmode, "cell_scale_eps": EPS_PHYS,
                    "sym_x_axis": False, "sym_y_axis": False, "fourier_enabled": True,
                    "num_fourier_terms": 100, "max_radius": 750.0, "min_radius": 15.0,
                    "num_layers": 2, "num_neurons": 32, "nn_seed": 2026,
                },
                "final": fin,
            }
        re150_pareto[lmode] = {"label": label, "pareto": pts, "audit_wT70": aud70}

    for s in ns_solvers.values():
        s.close()
    t_solver.close()

    torch.save(saved_designs, os.path.join(data_dir, "ns_hotspot_designs.pt"))
    summary = {
        "c_F_used": c_F_fit, "h_lat_used": h_lat_hs,
        "empty_refs": {str(int(k)): v for k, v in empty_refs.items()},
        "re_sweep_wT65": re_sweep_summary,
        "cross_eval_re300": cross_eval_re300,
        "re150_pareto": re150_pareto,
        "total_sec": float(time.time() - t_all),
    }
    with open(os.path.join(res_dir, "ns_multihotspot_opt_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    plot_ns_hotspot_pareto_figure(summary, saved_designs, mesh, fig_dir)
    print(f"\n=== Step 21 Complete in {time.time() - t_all:.1f}s! ===", flush=True)


def plot_ns_hotspot_pareto_figure(summary, saved_designs, mesh, fig_dir):
    fig = plt.figure(figsize=(16.0, 9.8), dpi=200)
    gs = GridSpec(2, 4, height_ratios=[1.22, 1.0], hspace=0.40, wspace=0.28)

    styles = {
        "square": ("-o", "#111827", "Square (Inline)"),
        "hex_local_eq_area": ("-s", "#2563eb", "Hex-Local Eq-Area"),
        "hex_global_eq_area": ("--^", "#06b6d4", "Hex-Global Eq-Area (SPD)"),
        "hex_local_eq_pitch": ("-D", "#059669", "Hex-Local Eq-Pitch (+7.5% $a_s$)"),
        "hex_global_eq_pitch": ("--v", "#d97706", "Hex-Global Eq-Pitch (SPD)"),
    }

    # (a) Re=150 Macro Pareto Front: Peak Hot-Spot T_s,max vs Pumping Power J_NS
    ax_p = fig.add_subplot(gs[0, :2])
    er150 = summary["empty_refs"]["150"]
    ax_p.scatter([er150["J_NS"]], [er150["max_T_s"]], c="red", marker="*", s=150, zorder=6,
                 label=f"Empty Die ($J={er150['J_NS']:.1f}, T_{{\\max}}={er150['max_T_s']:.3f}$)")
    for lmode, (fmt, col, lbl) in styles.items():
        pts = summary["re150_pareto"][lmode]["pareto"]
        ax_p.semilogx([p["J_NS"] for p in pts], [p["max_T_s"] for p in pts], fmt, color=col, lw=2.1, ms=6.5, label=lbl)
    ax_p.set_xlabel(r"Macro NS-Forchheimer Pumping Power $J_{\mathrm{NS}}(\mathrm{Re}=150)$", fontsize=9.8)
    ax_p.set_ylabel(r"Peak Chip Hot-Spot Temperature $T_{s,\max}$", fontsize=9.8)
    ax_p.set_title("(a) Asymmetric 3-Hotspot Pareto Front at $\\mathrm{Re}=150$ ($p=12$ Norm)\nAll 5 Lattice Modes ($\\varepsilon=2/15, \\mathrm{Pe}=80$)", fontsize=10.0, fontweight="bold", pad=8)
    ax_p.grid(True, which="both", alpha=0.3); ax_p.legend(fontsize=7.6, loc="upper right")

    # (b) Reynolds Sweep Re in {0, 50, 150, 300} at w_T=0.65: Pumping Power & Peak Hot-Spot
    ax_r = fig.add_subplot(gs[0, 2:])
    re_v = [0, 50, 150, 300]
    for lmode in ["square", "hex_global_eq_area", "hex_global_eq_pitch"]:
        fmt, col, lbl = styles[lmode]
        ys = [summary["re_sweep_wT65"][lmode][str(r)]["max_T_s"] for r in re_v]
        ax_r.plot(re_v, ys, fmt, color=col, lw=2.2, ms=7, label=f"{lbl} (NS-Optimized)")
        c_st = summary["cross_eval_re300"][lmode]["stokes_design_at_Re300"]["max_T_s"]
        ax_r.scatter([300], [c_st], c=col, marker="X", s=110, edgecolors="red", lw=1.0, zorder=7)
    ax_r.scatter([], [], c="white", marker="X", s=90, edgecolors="red", lw=1.2, label="Stokes (Re=0) Design Tested @ Re=300")
    ax_r.set_xlabel(r"Channel Reynolds Number $\mathrm{Re}$", fontsize=9.8)
    ax_r.set_ylabel(r"Peak Chip Hot-Spot Temperature $T_{s,\max}$", fontsize=9.8)
    ax_r.set_title("(b) Effect of Fluid Inertia ($\\mathrm{Re}=0 \\to 300$, $w_T=0.65$)\nNS-Aware Optimization vs Stokes Design Tested at $\\mathrm{Re}=300$", fontsize=10.0, fontweight="bold", pad=8)
    ax_r.grid(True, alpha=0.3); ax_r.legend(fontsize=7.6, loc="best")

    # Bottom row: Asymmetric microstructure evolution at Re=0 vs Re=300!
    bottom_specs = [
        ("re_sweep", "square__Re300", "square", "Square Inline ($\\mathrm{Re}=300$)"),
        ("re_sweep", "hex_global_eq_pitch__Re0", "hex_global_eq_pitch", "Hex-Global EP ($\\mathrm{Re}=0$ Stokes)"),
        ("re_sweep", "hex_global_eq_pitch__Re150", "hex_global_eq_pitch", "Hex-Global EP ($\\mathrm{Re}=150$)"),
        ("re_sweep", "hex_global_eq_pitch__Re300", "hex_global_eq_pitch", "Hex-Global EP ($\\mathrm{Re}=300$)"),
    ]
    X2, Y2 = np.meshgrid(np.linspace(0, 2, 100), np.linspace(0, 2, 100))
    q_m = make_multihotspot_flux(X2, Y2)
    for c_i, (grp, key, lm, ttl) in enumerate(bottom_specs):
        ax = fig.add_subplot(gs[1, c_i])
        rec = saved_designs[grp][key]
        fin = rec["final"]
        if lm == "square":
            draw_multiscale_design_on_ax(ax, fin["shape_params_6"], fin["theta"], mesh.nelx, mesh.nely, linewidth=0.22)
            # Overlay hotspot circles in square coords [0, 30]
            ax.contour(X2 * 15.0, Y2 * 15.0, q_m, levels=[2.0, 4.0], colors="red", linewidths=0.9, linestyles="--", alpha=0.85)
        else:
            centers, sc_p, pitch_p = build_lattice_centers_and_scale(lm, 15, 2.0, 2.0)
            cfg_t = DirectOptConfig(**rec["cfg_dict"])
            sp6_c, th_c = evaluate_direct_shape_net_at_points(rec["state_dict"], mesh, cfg_t, centers)
            draw_hex_multiscale_design_on_ax(ax, centers, sp6_c, th_c, 2.0, 2.0, pitch=pitch_p, shape_scale_phys=sc_p, linewidth=0.22)
            ax.contour(X2, Y2, q_m, levels=[2.0, 4.0], colors="red", linewidths=0.9, linestyles="--", alpha=0.85)
        ax.set_title(f"{ttl}\n$J_{{NS}}$={fin['J_NS']:.0f} | $T_{{\\max}}$={fin['max_T_s']:.4f} | $p12$={fin['p12_T_s']:.4f}", fontsize=8.2, fontweight="bold")

    fig.suptitle("High-Re Navier-Stokes + Asymmetric 3-Hotspot Multi-Core Cold-Plate Topology Optimization", fontsize=12.6, fontweight="bold", y=0.985)
    fig.savefig(os.path.join(fig_dir, "fig_ns_multihotspot_pareto.png"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    if "--replot-only" in sys.argv:
        res_dir = os.path.join(REPO_ROOT, "results")
        data_dir = os.path.join(REPO_ROOT, "data")
        fig_dir = os.path.join(REPO_ROOT, "figures")
        with open(os.path.join(res_dir, "ns_multihotspot_opt_summary.json")) as f:
            summ = json.load(f)
        saved = torch.load(os.path.join(data_dir, "ns_hotspot_designs.pt"), weights_only=False)
        m = Q2Q1Mesh(15, 15, BoundingBox(0.0, 0.0, 2.0, 2.0))
        plot_ns_hotspot_pareto_figure(summ, saved, m, fig_dir)
        print("Re-rendered figures/fig_ns_multihotspot_pareto.png cleanly!")
    else:
        main()
