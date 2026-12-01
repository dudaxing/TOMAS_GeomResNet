"""Step 18: Coupled Convective Heat Transfer (2-Layer Micro-Pin-Fin Cold Plate) Multi-Objective Optimization.

Eliminates TOMAS's geometric surface-area proxy (Gamma >= Gamma*) by solving the TRUE coupled
2-layer thermal-fluid PDEs with exact two-way analytical adjoints:
  1. Momentum (with physical eps = 2/15 Brinkman scaling):
         -mu * lap(u) + (mu / eps^2) * C^{-1} u + grad(p) = 0,  div(u) = 0
  2. Layer 1 (Heated Silicon/Copper Baseplate T_s):
         -div(k_b_tb * grad T_s) + h_eff(v_s, a_s) * (T_s - T_f) = q_0
  3. Layer 2 (Micro-Pin-Fin Coolant Channel T_f):
         Pe * (u . grad T_f) - div(k_eff(v_s) * grad T_f) + h_eff(v_s, a_s) * (T_f - T_s) = 0

Part 18A — First-Principles Calibration of Interfacial Conductance h_lat against 300x300 Explicit 2-Layer CHT:
  Calibrates the single physical lateral heat-transfer parameter h_lat in the series-parallel fin model:
      h_eff(v_s, a_s) = G_f * (1 - v_s) + (G_s * v_s * h_lat * a_s) / (G_s * v_s + h_lat * a_s + 1e-12)
  directly against 300x300 Explicit Stokes + Explicit 2-Layer CHT on diverse uniform Square & Hex arrays.

Part 18B — Thermal-Hydraulic Pareto Front Optimization (5 Lattice Modes x 5 Pareto Weights, smooth_low_m):
  Minimizes L(w_T) = (1 - w_T) * log(J_fluid / J_empty) + 5.0 * w_T * (mean_T_s / T_s_empty)
  across w_T in {0.15, 0.35, 0.55, 0.75, 0.90} for:
    - Square (inline Cartesian)
    - Hex-Local Eq-Area & Hex-Global Eq-Area (SPD)
    - Hex-Local Eq-Pitch & Hex-Global Eq-Pitch (SPD, +7.46% wetted surface area density!)
  Audits representative designs (w_T=0.55 & w_T=0.75) via 100% 150x150 homogenization and saves
  all state dicts for Step 19 ground-truth 300x300 Explicit 2-Layer CHT verification!
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys
import time
import json
import numpy as np
import torch
import torch.optim as optim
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
from tomas.fluid_solver import Q2Q1Mesh, BoundingBox, FluidProblem, FastFluidSolver
from tomas.thermal_solver import (
    FastThermalSolver,
    maxwell_garnett_2d_conductivity,
    solve_explicit_2layer_cht,
)
from tomas.optimizer import FourierProjection, apply_reflection
from tomas.geom_resnet_surrogate import load_geom_resnet
from tomas.hex_surrogate import load_hex_surrogate
from tomas.geom_optimizer import DirectShapeNet, DirectOptConfig, evaluate_direct_shape_net_at_points
from tomas.plotting import draw_hex_multiscale_design_on_ax, draw_multiscale_design_on_ax

step16 = import_module("16_hex_fullscale_explicit_stokes")
step17 = import_module("17_eps_scaling_verification_and_opt")
solve_explicit_diffuser_stokes_from_polygons = step16.solve_explicit_diffuser_stokes_from_polygons
build_physical_polygons = step16.build_physical_polygons
build_lattice_centers_and_scale = step17.build_lattice_centers_and_scale


# Physical cold-plate constants (shared identically by Macro Homogenized & 300x300 Explicit CHT!)
PECLET = 40.0
K_BASE_TB = 5.0
K_F = 1.0
K_S = 25.0
H_PIN = 0.25
Q_BASE = 1.0
G_F = 2.0 * K_F / H_PIN   # 8.0
G_S = 2.0 * K_S / H_PIN   # 200.0
EPS_PHYS = 2.0 / 15.0


def compute_h_eff_torch(solid_vf: torch.Tensor, a_s: torch.Tensor, h_lat: float) -> torch.Tensor:
    """Series-parallel physical micro-pin-fin interfacial thermal conductance h_eff(v_s, a_s).

    - Fluid floor path: G_f * (1 - v_s)
    - Solid pin stem (G_s * v_s) in series with lateral pin-surface convection (h_lat * a_s):
      zero-thickness needles (v_s -> 0) cannot cheat heat transfer!
    """
    g_stem = G_S * torch.clamp(solid_vf, min=0.0)
    g_lat = float(h_lat) * torch.clamp(a_s, min=0.0)
    h_pin_eff = (g_stem * g_lat) / (g_stem + g_lat + 1e-12)
    return G_F * (1.0 - solid_vf) + h_pin_eff


def run_coupled_thermal_fluid_opt(
    fsolver: FastFluidSolver,
    tsolver: FastThermalSolver,
    surrogate: torch.nn.Module,
    lattice_mode: str,
    w_T: float,
    h_lat: float,
    J_ref: float,
    T_ref: float,
    num_epochs: int = 241,
    lr: float = 4e-3,
    nn_seed: int = 2026,
    init_state_dict: dict = None,
) -> dict:
    """Direct zero-bottleneck smooth_low_m thermal-fluid coupled optimization with exact two-way adjoints."""
    t0 = time.time()
    mesh = fsolver.mesh
    is_global = lattice_mode.startswith("hex_global")
    is_ep = lattice_mode.endswith("eq_pitch")
    perm_scale = float(np.sqrt(3.0) / 2.0) if is_ep else 1.0
    perim_mult = float(np.sqrt(2.0 / np.sqrt(3.0))) if is_ep else 1.0

    for p in surrogate.parameters():
        p.requires_grad_(False)
    surrogate.eval()

    xy_raw = torch.tensor(mesh.elem_centers, dtype=torch.float64)
    xy_ref, theta_signs = apply_reflection(
        xy_raw, sym_x_axis=True, sym_y_axis=False,
        mid_x=0.5 * mesh.length_x, mid_y=0.5 * mesh.length_y,
    )
    fmap = FourierProjection(mesh, enabled=True, num_terms=100, max_radius=750.0, min_radius=15.0)
    xy_feat = fmap.apply(xy_ref).detach()

    net = DirectShapeNet(input_dim=xy_feat.shape[1], mode="smooth_low_m", num_layers=2, num_neurons=32, seed=nn_seed)
    if init_state_dict is not None:
        net.load_state_dict(init_state_dict)

    optimizer = optim.Adam(net.parameters(), amsgrad=True, lr=lr)
    eps_floor = 1e-6
    elem_area = mesh.elem_dx * mesh.elem_dy

    history = {"epoch": [], "J_fluid": [], "mean_T_s": [], "max_T_s": [], "Gamma": [], "fluid_vf": [], "loss": []}
    last_state = {}

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(4)
    try:
        for epoch in range(num_epochs):
            optimizer.zero_grad()
            a, b, m, n1, n2, n3, theta_raw, aux = net(xy_feat)
            theta = theta_raw * theta_signs

            B = a.shape[0]
            frac = epoch / max(num_epochs - 1, 1)
            tau = max(0.05, 1.2 * (0.05 / 1.2) ** min(frac / 0.70, 1.0))
            lobe_logits = aux["lobe_logits"]
            w_soft = torch.softmax(lobe_logits / tau, dim=1)
            if frac >= 0.70:
                idx_hard = torch.argmax(lobe_logits, dim=1)
                w_hard = torch.nn.functional.one_hot(idx_hard, num_classes=3).to(dtype=torch.float64)
                w = (w_hard - w_soft).detach() + w_soft
                row = torch.arange(B, device=a.device)
                a = aux["a_k"][row, idx_hard]
                b = aux["b_k"][row, idx_hard]
                m = (idx_hard + 1).to(dtype=torch.float64)
                n1 = aux["n1_k"][row, idx_hard]
                n2 = aux["n2_k"][row, idx_hard]
                n3 = aux["n3_k"][row, idx_hard]
            else:
                w = w_soft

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
            elem_perim = mesh.elem_dx * 2.0 * perim_mult * norm_perim  # physical wetted perimeter in macro element
            a_s = elem_perim / elem_area  # physical wetted surface area per unit planform area (m^-1)

            if is_global:
                C01 = perm_scale * C01_raw
                J_fluid, S = fsolver.solve_and_objective_tensor(C00, C11, C01, cell_scale_eps=EPS_PHYS)
            else:
                C01 = None
                J_fluid, S = fsolver.solve_and_objective(C00, C11, theta, cell_scale_eps=EPS_PHYS)

            h_eff = compute_h_eff_torch(solid_vf, a_s, h_lat=h_lat)
            k_eff = maxwell_garnett_2d_conductivity(solid_vf, k_f=K_F, k_s=K_S)
            mean_Ts, T_s, T_f = tsolver.solve_and_objective(S, h_eff, k_eff)

            # Strictly Pareto-generating objective across multiple orders of magnitude of J_fluid
            loss = (1.0 - w_T) * torch.log(torch.clamp(J_fluid / J_ref, min=1e-6)) + 5.0 * w_T * (mean_Ts / T_ref)

            jf_v = float(J_fluid.item())
            ts_v = float(mean_Ts.item())
            ts_max = float(T_s.max().item())
            g_v = float(torch.sum(elem_perim).item())
            vf_v = float(torch.mean(1.0 - solid_vf).item())

            history["epoch"].append(epoch)
            history["J_fluid"].append(jf_v)
            history["mean_T_s"].append(ts_v)
            history["max_T_s"].append(ts_max)
            history["Gamma"].append(g_v)
            history["fluid_vf"].append(vf_v)
            history["loss"].append(float(loss.item()))

            last_state = {
                "lattice_mode": lattice_mode,
                "w_T": float(w_T),
                "cell_scale_eps": EPS_PHYS,
                "shape_params_6": torch.stack([a, b, m, n1, n2, n3], dim=1).detach().cpu().numpy().copy(),
                "theta": theta.detach().cpu().numpy().copy(),
                "C00": C00.detach().cpu().numpy().copy(),
                "C11": C11.detach().cpu().numpy().copy(),
                "C01": C01.detach().cpu().numpy().copy() if C01 is not None else np.zeros(B, dtype=np.float64),
                "S": S.detach().cpu().numpy().copy(),
                "T_s": T_s.detach().cpu().numpy().copy(),
                "T_f": T_f.detach().cpu().numpy().copy(),
                "solid_vf": solid_vf.detach().cpu().numpy().copy(),
                "a_s": a_s.detach().cpu().numpy().copy(),
                "J_fluid": jf_v,
                "mean_T_s": ts_v,
                "max_T_s": ts_max,
                "Nu_eff": float(Q_BASE * mesh.length_x / max(K_F * ts_v, 1e-12)),
                "Gamma": g_v,
                "fluid_vf": vf_v,
            }

            if epoch % 120 == 0 or epoch == num_epochs - 1:
                print(
                    f"  [TF {lattice_mode:19s} wT={w_T:.2f}] Ep {epoch:3d}/{num_epochs-1} | "
                    f"J_f={jf_v:7.1f} | mean_Ts={ts_v:.5f} (Nu={last_state['Nu_eff']:.2f}) | "
                    f"max_Ts={ts_max:.4f} | Gamma={g_v:5.1f} | vf_f={vf_v:.3f}",
                    flush=True,
                )

            if epoch < num_epochs - 1:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                optimizer.step()
    finally:
        torch.set_num_threads(prev_threads)

    return {
        "history": history,
        "final": last_state,
        "state_dict": {k: v.clone() for k, v in net.state_dict().items()},
        "elapsed_sec": float(time.time() - t0),
    }


def audit_thermal_fluid_150x150(
    fsolver: FastFluidSolver,
    tsolver: FastThermalSolver,
    final_state: dict,
    h_lat: float,
    num_workers: int = 16,
) -> dict:
    """100% ground-truth 150x150 homogenization audit of BOTH fluid power J_f and coupled mean_T_s!"""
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

    elem_perim_t = fsolver.mesh.elem_dx * 2.0 * perim_mult * true_perim
    a_s_t = elem_perim_t / (fsolver.mesh.elem_dx * fsolver.mesh.elem_dy)

    with torch.no_grad():
        if is_global:
            Jf_t, S_t = fsolver.solve_and_objective_tensor(
                torch.tensor(C00_t), torch.tensor(C11_t), torch.tensor(C01_t), cell_scale_eps=EPS_PHYS
            )
        else:
            Jf_t, S_t = fsolver.solve_and_objective(
                torch.tensor(C00_t), torch.tensor(C11_t), torch.tensor(th), cell_scale_eps=EPS_PHYS
            )
        vf_ten = torch.tensor(true_vf, dtype=torch.float64)
        as_ten = torch.tensor(a_s_t, dtype=torch.float64)
        h_t = compute_h_eff_torch(vf_ten, as_ten, h_lat=h_lat)
        k_t = maxwell_garnett_2d_conductivity(vf_ten, k_f=K_F, k_s=K_S)
        Ts_mean_t, Ts_t, _ = tsolver.solve_and_objective(S_t, h_t, k_t)

    jf_true = float(Jf_t.item())
    ts_true = float(Ts_mean_t.item())
    lobe_vals = np.round(sp6[:, 2]).astype(int) * 2
    lobe_pct = {str(k): float(100.0 * np.mean(lobe_vals == k)) for k in sorted(np.unique(lobe_vals))}

    return {
        "pred_J_fluid": float(final_state["J_fluid"]),
        "true_J_fluid": jf_true,
        "rel_err_J_fluid_pct": float(100.0 * abs(final_state["J_fluid"] - jf_true) / max(jf_true, 1e-12)),
        "pred_mean_T_s": float(final_state["mean_T_s"]),
        "true_mean_T_s": ts_true,
        "rel_err_T_s_pct": float(100.0 * abs(final_state["mean_T_s"] - ts_true) / max(ts_true, 1e-12)),
        "true_max_T_s": float(Ts_t.max().item()),
        "true_Nu_eff": float(Q_BASE * fsolver.mesh.length_x / max(K_F * ts_true, 1e-12)),
        "true_Gamma": float(np.sum(elem_perim_t)),
        "true_fluid_vf": float(np.mean(1.0 - true_vf)),
        "lobe_pct": lobe_pct,
    }


def main():
    t_all = time.time()
    data_dir = os.path.join(REPO_ROOT, "data")
    res_dir = os.path.join(REPO_ROOT, "results")
    fig_dir = os.path.join(REPO_ROOT, "figures")
    os.makedirs(res_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    mesh = Q2Q1Mesh(15, 15, BoundingBox(0.0, 0.0, 2.0, 2.0))
    fsolver = FastFluidSolver(mesh, FluidProblem.DIFFUSER, char_vel=1.0, viscosity=1.0, cell_scale_eps=EPS_PHYS)
    tsolver = FastThermalSolver(mesh, FluidProblem.DIFFUSER, peclet=PECLET, k_base_tb=K_BASE_TB, q_base=Q_BASE)

    summary = {
        "physics_params": {
            "eps_phys": EPS_PHYS, "peclet": PECLET, "k_base_tb": K_BASE_TB,
            "k_f": K_F, "k_s": K_S, "h_pin": H_PIN, "G_f": G_F, "G_s": G_S, "q_base": Q_BASE,
        }
    }

    # =========================================================================
    # 18A. First-Principles Calibration of h_lat against 300x300 Explicit 2-Layer CHT
    # =========================================================================
    print("=== [18A] Calibrating Series-Parallel Pin Conductance h_lat vs 300x300 Explicit 2-Layer CHT ===", flush=True)
    lx_h, ly_h, _ = hex_lattice_dims("equal_area")
    cal_cases = [
        ("Sq Circle vs=0.10", "square", np.array([[0.3568, 0.3568, 2.0, 2.0, 2.0, 2.0]])),
        ("Sq Circle vs=0.25", "square", np.array([[0.5642, 0.5642, 2.0, 2.0, 2.0, 2.0]])),
        ("Sq Circle vs=0.45", "square", np.array([[0.7569, 0.7569, 2.0, 2.0, 2.0, 2.0]])),
        ("Sq 6-Lobe vs=0.12", "square", np.array([[0.64, 0.64, 3.0, 2.4, 7.0, 7.0]])),
        ("HexEA Circle vs=0.25", "hex_eq_area", np.array([[0.5642, 0.5642, 2.0, 2.0, 2.0, 2.0]])),
        ("HexEP Circle vs=0.25", "hex_eq_pitch", np.array([[0.5642, 0.5642, 2.0, 2.0, 2.0, 2.0]])),
        ("HexEA 6-Lobe vs=0.12", "hex_eq_area", np.array([[0.64, 0.64, 3.0, 2.4, 7.0, 7.0]])),
    ]

    cal_records = []
    for cname, lmode_k, sp6_1 in cal_cases:
        is_sq = lmode_k == "square"
        is_ep = lmode_k.endswith("eq_pitch")
        perm_sc = float(np.sqrt(3.0) / 2.0) if is_ep else 1.0
        perim_m = float(np.sqrt(2.0 / np.sqrt(3.0))) if is_ep else 1.0

        mstr = ss.SuperShapes.from_6params(sp6_1)
        polys1, _ = ss.super_shape_to_shapely_polygon(mstr, shape_rotation_rad=np.array([0.0]), prune_out_intersecting_shapes=False)
        vf1 = float(polys1[0].area / 4.0)
        per1 = float(polys1[0].length / 4.0)
        if is_sq:
            d1 = ss.project_shapely_polygons_to_density(polys1, nelx=150, nely=150)
            c0, c1, c01, _ = homogenize_batch_parallel(d1, lx=1.0, ly=1.0, phi=90.0, exact_integral=False, num_workers=1)
        else:
            d1 = ss.project_shapely_polygons_to_hex_density(polys1, nelx=150, nely=150, lx=lx_h, ly=ly_h, phi=60.0)
            c0, c1, c01, _ = homogenize_batch_parallel(d1, lx=lx_h, ly=ly_h, phi=60.0, exact_integral=True, num_workers=1)

        # Solve Explicit 300x300 Stokes + Explicit 300x300 2-Layer CHT
        centers, sc_phys, _ = build_lattice_centers_and_scale(lmode_k, 15, 2.0, 2.0)
        sp_all = np.repeat(sp6_1, len(centers), axis=0)
        th_all = np.zeros(len(centers), dtype=np.float64)
        polys_p, G_fs, vf_fs = build_physical_polygons(centers, sp_all, th_all, sc_phys, 2.0, 2.0)
        fs_f = solve_explicit_diffuser_stokes_from_polygons(polys_p, nx=300, ny=300, lx=2.0, ly=2.0, clear_io_cols=True)
        fs_t = solve_explicit_2layer_cht(
            fs_f["ux"], fs_f["uy"], fs_f["fluid_mask"], lx=2.0, ly=2.0,
            peclet=PECLET, k_base_tb=K_BASE_TB, k_f=K_F, k_s=K_S, h_pin=H_PIN, q_base=Q_BASE,
        )

        # Solve Macro Homogenized Velocity at physical eps = 2/15
        with torch.no_grad():
            Jf_m, S_m = fsolver.solve_and_objective_tensor(
                torch.full((225,), perm_sc * c0[0], dtype=torch.float64),
                torch.full((225,), perm_sc * c1[0], dtype=torch.float64),
                torch.full((225,), perm_sc * c01[0], dtype=torch.float64),
                cell_scale_eps=EPS_PHYS,
            )
        a_s_val = float((mesh.elem_dx * 2.0 * perim_m * per1) / (mesh.elem_dx * mesh.elem_dy))
        cal_records.append({
            "name": cname, "lattice": lmode_k, "vf": vf1, "a_s": a_s_val,
            "S_macro": S_m.detach(), "J_f_macro": float(Jf_m.item()), "J_f_fs": fs_f["J_fullscale"],
            "mean_Ts_fs": fs_t["mean_T_s"], "max_Ts_fs": fs_t["max_T_s"], "Nu_fs": fs_t["Nu_eff"],
        })
        print(f"  [Cal {cname:21s}] v_s={vf1:.3f}, a_s={a_s_val:5.2f} | "
              f"Explicit mean_Ts={fs_t['mean_T_s']:.5f}, max_Ts={fs_t['max_T_s']:.5f}, Nu={fs_t['Nu_eff']:.2f} | "
              f"J_fs={fs_f['J_fullscale']:.1f} vs J_hom={Jf_m.item():.1f}", flush=True)

    # Fit single scalar h_lat minimizing relative RMSE of mean_T_s across all 7 calibration geometries!
    def cal_loss(h_lat_cand):
        errs = []
        with torch.no_grad():
            for rec in cal_records:
                vf_t = torch.full((225,), rec["vf"], dtype=torch.float64)
                as_t = torch.full((225,), rec["a_s"], dtype=torch.float64)
                h_t = compute_h_eff_torch(vf_t, as_t, h_lat=float(h_lat_cand))
                k_t = maxwell_garnett_2d_conductivity(vf_t, k_f=K_F, k_s=K_S)
                ts_m, _, _ = tsolver.solve_and_objective(rec["S_macro"], h_t, k_t)
                errs.append(((ts_m.item() - rec["mean_Ts_fs"]) / rec["mean_Ts_fs"]) ** 2)
        return float(np.sqrt(np.mean(errs)))

    opt_h = minimize_scalar(cal_loss, bounds=(0.5, 40.0), method="bounded")
    h_lat_fit = float(opt_h.x)
    print(f"\n  => Fitted single physical parameter h_lat = {h_lat_fit:.4f} (Rel RMSE = {100.0 * opt_h.fun:.2f}%)", flush=True)

    cal_summary = []
    with torch.no_grad():
        for rec in cal_records:
            vf_t = torch.full((225,), rec["vf"], dtype=torch.float64)
            as_t = torch.full((225,), rec["a_s"], dtype=torch.float64)
            h_t = compute_h_eff_torch(vf_t, as_t, h_lat=h_lat_fit)
            k_t = maxwell_garnett_2d_conductivity(vf_t, k_f=K_F, k_s=K_S)
            ts_m, Ts_nod, _ = tsolver.solve_and_objective(rec["S_macro"], h_t, k_t)
            err_pct = float(100.0 * (ts_m.item() - rec["mean_Ts_fs"]) / rec["mean_Ts_fs"])
            print(f"     {rec['name']:21s}: Hom mean_Ts={ts_m.item():.5f} vs Explicit={rec['mean_Ts_fs']:.5f} (err={err_pct:+.2f}%)", flush=True)
            cal_summary.append({
                "name": rec["name"], "lattice": rec["lattice"], "vf": rec["vf"], "a_s": rec["a_s"],
                "mean_Ts_hom": float(ts_m.item()), "mean_Ts_fs": rec["mean_Ts_fs"],
                "max_Ts_hom": float(Ts_nod.max().item()), "max_Ts_fs": rec["max_Ts_fs"],
                "rel_err_mean_Ts_pct": err_pct,
                "J_f_hom": rec["J_f_macro"], "J_f_fs": rec["J_f_fs"],
            })
    summary["calibration"] = {"h_lat_fitted": h_lat_fit, "rel_rmse_pct": float(100.0 * opt_h.fun), "cases": cal_summary}

    # Compute empty-channel reference (v_s = 0, open diffuser!) for Pareto normalization
    with torch.no_grad():
        J_empty_t, S_empty = fsolver.solve_and_objective_tensor(
            torch.full((225,), 1e6, dtype=torch.float64),
            torch.full((225,), 1e6, dtype=torch.float64),
            torch.zeros(225, dtype=torch.float64),
            cell_scale_eps=1.0,
        )
        T_empty_t, Ts_empty, _ = tsolver.solve_and_objective(
            S_empty,
            torch.full((225,), G_F, dtype=torch.float64),
            torch.full((225,), K_F, dtype=torch.float64),
        )
    J_ref = float(J_empty_t.item())
    T_ref = float(T_empty_t.item())
    print(f"  => Empty Diffuser Reference: J_empty={J_ref:.3f}, mean_Ts_empty={T_ref:.5f} (max_Ts={Ts_empty.max().item():.5f}, Nu={2.0/T_ref:.2f})", flush=True)
    summary["empty_channel_ref"] = {
        "J_fluid": J_ref, "mean_T_s": T_ref, "max_T_s": float(Ts_empty.max().item()), "Nu_eff": float(2.0 / T_ref),
    }

    # =========================================================================
    # 18B. Coupled Thermal-Fluid Multi-Objective Pareto Front (5 Lattice Modes x 5 Weights)
    # =========================================================================
    print("\n=== [18B] Coupled Thermal-Fluid Pareto Optimization (5 Lattice Modes x 5 Weights, smooth_low_m) ===", flush=True)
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
    weights_T = [0.15, 0.35, 0.55, 0.75, 0.90]

    pareto_summary = {}
    saved_thermal_designs = {"h_lat": h_lat_fit, "J_ref": J_ref, "T_ref": T_ref, "designs": {}}

    for lmode, label, surr in paradigms:
        print(f"\n--- Thermal-Fluid Pareto: {label} ({lmode}) ---", flush=True)
        prev_sd = None
        pts = []
        audits = {}
        for idx_w, w_T in enumerate(weights_T):
            r = run_coupled_thermal_fluid_opt(
                fsolver, tsolver, surr, lmode, w_T=w_T, h_lat=h_lat_fit,
                J_ref=J_ref, T_ref=T_ref, num_epochs=241,
                lr=5e-3 if idx_w == 0 else 2.5e-3,
                nn_seed=2026, init_state_dict=prev_sd,
            )
            prev_sd = r["state_dict"]
            fin = r["final"]
            pts.append({
                "w_T": w_T, "J_fluid": fin["J_fluid"], "mean_T_s": fin["mean_T_s"],
                "max_T_s": fin["max_T_s"], "Nu_eff": fin["Nu_eff"],
                "Gamma": fin["Gamma"], "fluid_vf": fin["fluid_vf"],
            })

            # Audit representative points (w_T = 0.55 balanced & w_T = 0.75 high-cooling) via 100% 150x150 FEA
            if w_T in (0.55, 0.75):
                aud = audit_thermal_fluid_150x150(fsolver, tsolver, fin, h_lat=h_lat_fit)
                audits[f"wT_{int(round(100*w_T))}"] = aud
                print(
                    f"    [Audit 150x150 wT={w_T:.2f}] True J_f={aud['true_J_fluid']:.1f} (err {aud['rel_err_J_fluid_pct']:.2f}%) | "
                    f"True mean_Ts={aud['true_mean_T_s']:.5f} (err {aud['rel_err_T_s_pct']:.2f}%, Nu={aud['true_Nu_eff']:.2f}) | "
                    f"G={aud['true_Gamma']:.1f} | vf_f={aud['true_fluid_vf']:.3f} | lobes={aud['lobe_pct']}",
                    flush=True,
                )

            # Save state dict for Step 19 300x300 Explicit CHT verification
            saved_thermal_designs["designs"][f"{lmode}__wT{int(round(100*w_T))}"] = {
                "state_dict": r["state_dict"],
                "cfg_dict": {
                    "mode": "smooth_low_m", "lattice_mode": lmode, "cell_scale_eps": EPS_PHYS,
                    "sym_x_axis": True, "sym_y_axis": False, "fourier_enabled": True,
                    "num_fourier_terms": 100, "max_radius": 750.0, "min_radius": 15.0,
                    "num_layers": 2, "num_neurons": 32, "nn_seed": 2026,
                },
                "final": fin,
            }

        pareto_summary[lmode] = {"label": label, "pareto": pts, "audits": audits}

    fsolver.close()
    tsolver.close()

    torch.save(saved_thermal_designs, os.path.join(data_dir, "thermal_pareto_designs.pt"))
    summary["thermal_pareto"] = pareto_summary
    summary["total_sec"] = float(time.time() - t_all)
    with open(os.path.join(res_dir, "thermal_fluid_pareto_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    plot_thermal_fluid_pareto_figure(summary, saved_thermal_designs, mesh, fig_dir)
    print(f"\n=== Step 18 Complete in {time.time() - t_all:.1f}s! ===", flush=True)


def plot_thermal_fluid_pareto_figure(summary, saved_thermal_designs, mesh, fig_dir):
    cal_summary = summary["calibration"]["cases"]
    h_lat_fit = summary["calibration"]["h_lat_fitted"]
    rel_rmse_pct = summary["calibration"]["rel_rmse_pct"]
    J_ref = summary["empty_channel_ref"]["J_fluid"]
    T_ref = summary["empty_channel_ref"]["mean_T_s"]
    pareto_summary = summary["thermal_pareto"]

    fig = plt.figure(figsize=(16.0, 9.8), dpi=200)
    gs = GridSpec(2, 4, height_ratios=[1.22, 1.0], hspace=0.40, wspace=0.28)

    # (a) Calibration Parity Plot (Homogenized 2-Layer vs 300x300 Explicit CHT)
    ax_cal = fig.add_subplot(gs[0, :2])
    ts_fs_v = [c["mean_Ts_fs"] for c in cal_summary]
    ts_hm_v = [c["mean_Ts_hom"] for c in cal_summary]
    offsets = [(6, -4), (6, -10), (6, 4), (-78, 4), (-84, 8), (-84, -12), (6, 5)]
    for idx_c, c in enumerate(cal_summary):
        col = "#111827" if c["lattice"] == "square" else ("#059669" if "pitch" in c["lattice"] else "#2563eb")
        mk = "o" if c["lattice"] == "square" else ("D" if "pitch" in c["lattice"] else "s")
        ax_cal.scatter(c["mean_Ts_fs"], c["mean_Ts_hom"], c=col, marker=mk, s=72, edgecolors="k", lw=0.6, zorder=5)
        ox, oy = offsets[idx_c % len(offsets)]
        ax_cal.annotate(c["name"].replace("Circle ", "Circ ").replace("6-Lobe ", "6L "),
                        (c["mean_Ts_fs"], c["mean_Ts_hom"]), textcoords="offset points", xytext=(ox, oy), fontsize=7.4)
    lo = min(ts_fs_v + ts_hm_v) * 0.94
    hi = max(ts_fs_v + ts_hm_v) * 1.06
    ax_cal.plot([lo, hi], [lo, hi], "k-", lw=1.4, label="Exact Parity")
    ax_cal.plot([lo, hi], [1.05 * lo, 1.05 * hi], "k:", lw=0.9, alpha=0.6, label="$\\pm 5\\%$ Band")
    ax_cal.plot([lo, hi], [0.95 * lo, 0.95 * hi], "k:", lw=0.9, alpha=0.6)
    ax_cal.set_xlim(lo, hi); ax_cal.set_ylim(lo, hi)
    ax_cal.set_xlabel(r"Explicit $300\times 300$ 2-Layer CHT Mean Baseplate $\bar{T}_{s,fs}$", fontsize=9.8)
    ax_cal.set_ylabel(r"Homogenized 2-Layer Model $\bar{T}_{s,hom}$", fontsize=9.8)
    ax_cal.set_title(f"(a) 2-Layer Thermal Calibration vs $300\\times 300$ Explicit CHT\nSingle Fitted Parameter $h_{{lat}}={h_lat_fit:.2f}$ (RMSE = {rel_rmse_pct:.2f}%)", fontsize=10.0, fontweight="bold", pad=8)
    ax_cal.grid(True, alpha=0.3); ax_cal.legend(fontsize=8.2, loc="upper left")

    # (b) Thermal-Hydraulic Pareto Front: Mean Baseplate Temp vs Pumping Power (log-x)
    ax_pf = fig.add_subplot(gs[0, 2:])
    styles = {
        "square": ("-o", "#111827", "Square (Inline)"),
        "hex_local_eq_area": ("-s", "#2563eb", "Hex-Local Eq-Area"),
        "hex_global_eq_area": ("--^", "#06b6d4", "Hex-Global Eq-Area (SPD)"),
        "hex_local_eq_pitch": ("-D", "#059669", "Hex-Local Eq-Pitch (+7.5% $a_s$)"),
        "hex_global_eq_pitch": ("--v", "#d97706", "Hex-Global Eq-Pitch (SPD)"),
    }
    ax_pf.scatter([J_ref], [T_ref], c="red", marker="*", s=140, zorder=6, label=f"Empty Diffuser ($J={J_ref:.1f}, \\bar{{T}}_s={T_ref:.3f}$)")
    for lmode, (fmt, col, lbl) in styles.items():
        pts = pareto_summary[lmode]["pareto"]
        ax_pf.semilogx([p["J_fluid"] for p in pts], [p["mean_T_s"] for p in pts], fmt, color=col, lw=2.1, ms=6, label=lbl)
    ax_pf.set_xlabel(r"Physically-Scaled Pumping Power $J_{\mathrm{fluid}}(\varepsilon=2/15)$ (Lower = Better)", fontsize=9.8)
    ax_pf.set_ylabel(r"Mean Chip Baseplate Temp $\bar{T}_s$ (Lower = Cooler)", fontsize=9.8)
    ax_pf.set_title("(b) Coupled Thermal-Hydraulic Pareto Front (No $\\Gamma^*$ Proxy!)\nDiffuser Cold Plate ($\\mathrm{Pe}=40, k_s/k_f=25, \\varepsilon=2/15$)", fontsize=10.0, fontweight="bold", pad=8)
    ax_pf.grid(True, which="both", alpha=0.3); ax_pf.legend(fontsize=7.8, loc="upper right")

    # Bottom row: Microstructure layouts at balanced w_T=0.55 & high-cooling w_T=0.75
    bottom_specs = [
        ("square", 75, "Square Inline ($w_T=0.75$)"),
        ("hex_global_eq_area", 75, "Hex-Global Eq-Area ($w_T=0.75$)"),
        ("hex_local_eq_pitch", 75, "Hex-Local Eq-Pitch ($w_T=0.75$)"),
        ("hex_global_eq_pitch", 75, "Hex-Global Eq-Pitch ($w_T=0.75$)"),
    ]
    for c_i, (lm, wt_int, ttl) in enumerate(bottom_specs):
        ax = fig.add_subplot(gs[1, c_i])
        rec = saved_thermal_designs["designs"][f"{lm}__wT{wt_int}"]
        fin = rec["final"]
        if lm == "square":
            draw_multiscale_design_on_ax(ax, fin["shape_params_6"], fin["theta"], mesh.nelx, mesh.nely, linewidth=0.22)
        else:
            centers, sc_p, pitch_p = build_lattice_centers_and_scale(lm, 15, 2.0, 2.0)
            cfg_t = DirectOptConfig(**rec["cfg_dict"])
            sp6_c, th_c = evaluate_direct_shape_net_at_points(rec["state_dict"], mesh, cfg_t, centers)
            draw_hex_multiscale_design_on_ax(ax, centers, sp6_c, th_c, 2.0, 2.0, pitch=pitch_p, shape_scale_phys=sc_p, linewidth=0.22)
        ax.set_title(f"{ttl}\n$J_f$={fin['J_fluid']:.0f} | $\\bar{{T}}_s$={fin['mean_T_s']:.4f} (Nu={fin['Nu_eff']:.1f}) | $\\Gamma$={fin['Gamma']:.1f}", fontsize=8.3, fontweight="bold")

    fig.suptitle("Part B: Coupled Convective Heat Transfer Topology Optimization (Square vs Staggered Hexagonal Cold Plate)", fontsize=12.6, fontweight="bold", y=0.985)
    fig.savefig(os.path.join(fig_dir, "fig_thermal_fluid_pareto.png"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    if "--replot-only" in sys.argv:
        res_dir = os.path.join(REPO_ROOT, "results")
        data_dir = os.path.join(REPO_ROOT, "data")
        fig_dir = os.path.join(REPO_ROOT, "figures")
        with open(os.path.join(res_dir, "thermal_fluid_pareto_summary.json")) as f:
            summ = json.load(f)
        saved = torch.load(os.path.join(data_dir, "thermal_pareto_designs.pt"), weights_only=False)
        m = Q2Q1Mesh(15, 15, BoundingBox(0.0, 0.0, 2.0, 2.0))
        plot_thermal_fluid_pareto_figure(summ, saved, m, fig_dir)
        print("Re-rendered figures/fig_thermal_fluid_pareto.png cleanly!")
    else:
        main()
