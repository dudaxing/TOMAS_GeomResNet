"""Step 30: Full 3D Monolithic CHT on Non-Uniform Stretched Meshes + 2D Unsteady Implicit BDF2 NS Vortex Verification.

Addresses the physical dimensionality & steadiness boundary of 2D/pseudo-3D steady models:
  1. Part A (3D Non-Uniform Stretched Monolithic CHT Multiscale Adjoint):
       - 12x12 stretched XY + (2 baseplate + 5 wall-clustered channel) Z mesh
       - Resolves true 3D parabolic channel velocity u(x,y,z) and 3D baseplate-to-coolant T(x,y,z)
       - Differentiably optimizes Square Inline & Hex-Global Eq-Pitch micro-pin-fin cold plates for
         asymmetric 3-hotspot chip cooling using exact two-way 3D PARDISO adjoint + sparse gating!
  2. Part B (2D Implicit BDF2 Unsteady Navier-Stokes Vortex-Shedding & Wake Stability):
       - B1: Classic channel-cylinder wake at Re_D = 120 (verifies self-sustained Von Karman shedding & Strouhal St)
       - B2: High-Re (Re = 300) transient wake stability & pumping-power oscillation check on explicit
             Square Inline vs Staggered Hexagonal pin-fin cold plates!

Outputs:
  - results/3d_cht_and_unsteady_ns_summary.json
  - figures/fig_3d_cht_and_unsteady_vortex.png
"""

import json
import os
import sys
import time
import numpy as np
import torch
import torch.optim as optim
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from tomas.fluid_solver import FluidProblem, rotate_2d_diagonal_matrix
from tomas.geom_resnet_surrogate import load_geom_resnet
from tomas.hex_surrogate import load_hex_surrogate
from tomas.geom_optimizer import DirectShapeNet
from tomas.optimizer import FourierProjection, set_seed
from tomas.thermal_solver import make_multihotspot_flux
from tomas.hybrid_fullscale_turbo import build_lattice_centers_and_scale, build_physical_polygons
from tomas.solver_3d import (
    make_stretched_coords,
    NonUniformRectMesh3D,
    Fast3DStokesBrinkmanSolver,
    Fast3DCHTSolver,
    run_unsteady_ns_vortex_check,
)
import shapely


class _MeshProxy2D:
    """Minimal proxy so FourierProjection works seamlessly on NonUniformRectMesh3D XY columns."""
    def __init__(self, mesh3d: NonUniformRectMesh3D):
        self.elem_dx = mesh3d.lx / mesh3d.nelx
        self.elem_dy = mesh3d.ly / mesh3d.nely


def optimize_3d_cht_cold_plate(
    mesh3d: NonUniformRectMesh3D,
    f3: Fast3DStokesBrinkmanSolver,
    t3: Fast3DCHTSolver,
    surrogate: torch.nn.Module,
    lattice_mode: str = "square",
    w_T: float = 0.70,
    num_epochs: int = 81,
    lr: float = 5e-3,
    nn_seed: int = 2026,
) -> dict:
    """Differentiable 3D Monolithic CHT + 3D Stokes-Brinkman Multiscale Adjoint Optimization on stretched 3D mesh."""
    t0 = time.time()
    is_global = lattice_mode.startswith("hex_global")
    is_ep = lattice_mode.endswith("eq_pitch")
    perm_scale = float(np.sqrt(3.0) / 2.0) if is_ep else 1.0

    for p in surrogate.parameters():
        p.requires_grad_(False)
    surrogate.eval()

    # Empty 3D channel reference scaling
    with torch.no_grad():
        nxy = mesh3d.n_xy
        c_open = torch.full((nxy,), 1e4, dtype=torch.float64)
        z0 = torch.zeros(nxy, dtype=torch.float64)
        J_ref_t, S_ref = f3.solve_and_objective_tensor(c_open, c_open, z0, solid_vf_xy=z0)
        JT_ref_t, Tbot_ref, _ = t3.solve_and_objective(S_ref, z0, p_norm=12.0, p_norm_weight=0.70)
        J_ref = float(J_ref_t.item())
        JT_ref = float(JT_ref_t.item())
        Tmax_ref = float(Tbot_ref.max().item())

    xy_raw = torch.tensor(mesh3d.xy_elem_centers, dtype=torch.float64)
    fmap = FourierProjection(_MeshProxy2D(mesh3d), enabled=True, num_terms=80, max_radius=500.0, min_radius=12.0)
    xy_feat = fmap.apply(xy_raw).detach()

    net = DirectShapeNet(input_dim=xy_feat.shape[1], mode="smooth_low_m", num_layers=2, num_neurons=32, seed=nn_seed)
    opt = optim.Adam(net.parameters(), amsgrad=True, lr=lr)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=num_epochs, eta_min=0.1 * lr)

    hard_start = int(round(0.70 * (num_epochs - 1)))
    idx_lock = None
    hist = {"epoch": [], "J_3d": [], "J_T_3d": [], "max_T_bot": [], "mean_T_bot": []}
    best_loss = float("inf")
    best_out = None

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(4)
    try:
        for ep in range(num_epochs):
            opt.zero_grad()
            a, b, m, n1, n2, n3, theta, aux = net(xy_feat)
            B = a.shape[0]
            is_hard = ep >= hard_start
            if is_hard:
                if idx_lock is None:
                    idx_lock = torch.argmax(aux["lobe_logits"], dim=1).detach()
                idx_h = torch.argmax(aux["lobe_logits"], dim=1).detach()
                row = torch.arange(B)
                a, b, m = aux["a_k"][row, idx_h], aux["b_k"][row, idx_h], (idx_h + 1).double()
                n1, n2, n3 = aux["n1_k"][row, idx_h], aux["n2_k"][row, idx_h], aux["n3_k"][row, idx_h]
                if is_global:
                    C00_r, C11_r, C01_r, solid_vf, _, _ = surrogate(a, b, m, n1, n2, n3, theta, use_ste_round_m=False)
                else:
                    C00_r, C11_r, solid_vf, _, _ = surrogate(a, b, m, n1, n2, n3, use_ste_round_m=False)
                    C01_r = None
            else:
                tau = max(0.05, 1.0 * (0.05 / 1.0) ** min(ep / max(hard_start, 1), 1.0))
                w = torch.softmax(aux["lobe_logits"] / tau, dim=1)
                a3, b3 = aux["a_k"].T.reshape(-1), aux["b_k"].T.reshape(-1)
                m3 = torch.cat([torch.ones(B), 2.0 * torch.ones(B), 3.0 * torch.ones(B)]).double()
                n13, n23, n33 = aux["n1_k"].T.reshape(-1), aux["n2_k"].T.reshape(-1), aux["n3_k"].T.reshape(-1)
                if is_global:
                    C00_3, C11_3, C01_3, vf_3, _, _ = surrogate(a3, b3, m3, n13, n23, n33, theta.repeat(3), use_ste_round_m=False)
                    l0 = torch.log10(torch.clamp(C00_3, min=1e-12)).view(3, B).T
                    l1 = torch.log10(torch.clamp(C11_3, min=1e-12)).view(3, B).T
                    rh = (C01_3 / torch.sqrt(torch.clamp(C00_3 * C11_3, min=1e-24))).view(3, B).T
                    C00_r = torch.pow(10.0, torch.sum(w * l0, dim=1))
                    C11_r = torch.pow(10.0, torch.sum(w * l1, dim=1))
                    C01_r = torch.sum(w * rh, dim=1) * torch.sqrt(C00_r * C11_r)
                else:
                    C00_3, C11_3, vf_3, _, _ = surrogate(a3, b3, m3, n13, n23, n33, use_ste_round_m=False)
                    l0 = torch.log10(torch.clamp(C00_3, min=1e-12)).view(3, B).T
                    l1 = torch.log10(torch.clamp(C11_3, min=1e-12)).view(3, B).T
                    C00_r = torch.pow(10.0, torch.sum(w * l0, dim=1))
                    C11_r = torch.pow(10.0, torch.sum(w * l1, dim=1))
                    C01_r = None
                solid_vf = torch.sum(w * vf_3.view(3, B).T, dim=1)

            C00 = perm_scale * C00_r + 1e-6
            C11 = perm_scale * C11_r + 1e-6
            if is_global:
                C01 = perm_scale * C01_r
            else:
                # Rotate local diagonal permeability C -> R(theta) diag(C00, C11) R(theta)^T
                C00, C11, C01 = rotate_2d_diagonal_matrix(C00, C11, theta)

            J_3d, S_3d = f3.solve_and_objective_tensor(C00, C11, C01, solid_vf_xy=solid_vf)
            J_T_3d, T_bot, T_all = t3.solve_and_objective(S_3d, solid_vf, p_norm=12.0, p_norm_weight=0.70)

            loss_phys = (1.0 - w_T) * torch.log(torch.clamp(J_3d / J_ref, min=1e-6)) + 5.0 * w_T * (J_T_3d / JT_ref)
            loss_fab = 10.0 * torch.mean(torch.relu(0.034 - solid_vf).pow(2))
            loss = loss_phys + loss_fab + (0.25 * torch.nn.functional.cross_entropy(aux["lobe_logits"], idx_lock) if is_hard else 0.0)

            mean_tb = float(torch.sum(t3.bot_area_weights_norm_t * T_bot).item())
            max_tb = float(T_bot.max().item())
            hist["epoch"].append(ep)
            hist["J_3d"].append(float(J_3d.item()))
            hist["J_T_3d"].append(float(J_T_3d.item()))
            hist["max_T_bot"].append(max_tb)
            hist["mean_T_bot"].append(mean_tb)

            if is_hard and float((loss_phys + loss_fab).item()) < best_loss:
                best_loss = float((loss_phys + loss_fab).item())
                best_out = {
                    "lattice_mode": lattice_mode,
                    "J_3d": float(J_3d.item()),
                    "J_T_3d": float(J_T_3d.item()),
                    "max_T_bot": max_tb,
                    "mean_T_bot": mean_tb,
                    "empty_J_ref": J_ref,
                    "empty_Tmax_ref": Tmax_ref,
                    "hotspot_reduction_pct": float(100.0 * (Tmax_ref - max_tb) / Tmax_ref),
                    "fluid_vf": float(torch.mean(1.0 - solid_vf).item()),
                    "printable_pct": float(100.0 * (solid_vf >= 0.03).double().mean().item()),
                    "solid_vf_xy": solid_vf.detach().cpu().numpy().copy(),
                    "S_3d": S_3d.detach().cpu().numpy().copy(),
                    "T_all": T_all.detach().cpu().numpy().copy(),
                }

            if ep in (0, num_epochs // 2, num_epochs - 1):
                print(
                    f"  [3D-CHT {lattice_mode:19s}] Ep {ep:2d}/{num_epochs-1} | J_3D={J_3d.item():7.1f} | "
                    f"maxT_bot={max_tb:.4f} (vs empty {Tmax_ref:.4f}) | print={100*float((solid_vf>=0.03).double().mean().item()):5.1f}%",
                    flush=True,
                )

            if ep < num_epochs - 1:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()
                sched.step()
    finally:
        torch.set_num_threads(prev_threads)

    best_out["history"] = hist
    best_out["elapsed_sec"] = float(time.time() - t0)
    return best_out


def _rasterize_polys_mask(polys, nx, ny, lx=2.0, ly=2.0) -> np.ndarray:
    dx, dy = lx / nx, ly / ny
    xc = np.linspace(0.5 * dx, lx - 0.5 * dx, nx)
    yc = np.linspace(0.5 * dy, ly - 0.5 * dy, ny)
    mask = np.ones((ny, nx), dtype=np.uint8)
    for poly in polys:
        if poly.is_empty or poly.area < 1e-12:
            continue
        minx, miny, maxx, maxy = poly.bounds
        ix0, ix1 = max(0, int(np.floor(minx / dx)) - 1), min(nx, int(np.ceil(maxx / dx)) + 1)
        iy0, iy1 = max(0, int(np.floor(miny / dy)) - 1), min(ny, int(np.ceil(maxy / dy)) + 1)
        if ix1 <= ix0 or iy1 <= iy0:
            continue
        Xs, Ys = np.meshgrid(xc[ix0:ix1], yc[iy0:iy1])
        mask[iy0:iy1, ix0:ix1][shapely.contains_xy(poly, Xs.ravel(), Ys.ravel()).reshape(Xs.shape)] = 0
    mask[:, 0] = 1
    mask[:, -1] = 1
    return mask


def main():
    t_all = time.time()
    data_dir = os.path.join(REPO_ROOT, "data")
    res_dir = os.path.join(REPO_ROOT, "results")
    fig_dir = os.path.join(REPO_ROOT, "figures")
    os.makedirs(res_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    # =========================================================================
    # PART A: Full 3D Monolithic CHT Multiscale Adjoint on Stretched 3D Mesh
    # =========================================================================
    print("=== PART A: 3D Monolithic CHT on Non-Uniform Stretched Mesh (12x12 x [2_base + 5_ch]) ===", flush=True)
    x_n = make_stretched_coords(0.0, 2.0, 12, beta=0.75, cluster="both")
    y_n = make_stretched_coords(0.0, 2.0, 12, beta=0.75, cluster="both")
    zb_n = make_stretched_coords(0.0, 0.20, 2, beta=0.0)
    zc_n = make_stretched_coords(0.20, 0.45, 5, beta=1.3, cluster="both")  # Wall boundary-layer clustered Z!
    mesh3d = NonUniformRectMesh3D(x_n, y_n, zb_n, zc_n)

    f3 = Fast3DStokesBrinkmanSolver(mesh3d, FluidProblem.DIFFUSER, cell_scale_eps=2.0 / 12.0, sparse_gate_vs=0.005)
    t3 = Fast3DCHTSolver(mesh3d, FluidProblem.DIFFUSER, peclet=80.0, k_base=20.0, q_base=make_multihotspot_flux)

    surr_sq = load_geom_resnet(os.path.join(data_dir, "geom_resnet_v2_al_final.pt"))
    surr_hx = load_hex_surrogate(os.path.join(data_dir, "hex_global_al_final.pt"))

    res_3d_sq = optimize_3d_cht_cold_plate(mesh3d, f3, t3, surr_sq, lattice_mode="square", w_T=0.70, num_epochs=71, lr=5e-3)
    res_3d_hx = optimize_3d_cht_cold_plate(mesh3d, f3, t3, surr_hx, lattice_mode="hex_global_eq_pitch", w_T=0.70, num_epochs=71, lr=5e-3)
    f3.close()
    t3.close()

    # =========================================================================
    # PART B: 2D Implicit BDF2 Unsteady NS Vortex-Shedding & Wake Stability
    # =========================================================================
    print("\n=== PART B1: Classic Von Karman Cylinder Wake Validation (Re_D=120, BDF2) ===", flush=True)
    # Channel Lx=4.0, Ly=1.0, cylinder centered at (0.85, 0.50), D=0.25 (Re_H = Re_D * (Ly/D) = 480)
    nx_c, ny_c = 160, 48
    xc = np.linspace(0.5 * 4.0 / nx_c, 4.0 - 0.5 * 4.0 / nx_c, nx_c)
    yc = np.linspace(0.5 * 1.0 / ny_c, 1.0 - 0.5 * 1.0 / ny_c, ny_c)
    Xc, Yc = np.meshgrid(xc, yc)
    cyl_mask = (((Xc - 0.85) ** 2 + (Yc - 0.50) ** 2) > (0.125 ** 2)).astype(np.uint8)
    cyl_res = run_unsteady_ns_vortex_check(
        cyl_mask, reynolds=480.0, lx=4.0, ly=1.0, char_vel=1.0, dt=0.05, n_steps=60,
        problem="channel_cylinder", perturb_amp=0.06,
    )
    # Physical Strouhal number St = f * D / U_mean (parabolic U_mean = 2/3 * char_vel)
    st_cyl = cyl_res["dominant_freq"] * 0.25 / (2.0 / 3.0)
    print(
        f"  [Cylinder Re_D=120] v_rms={cyl_res['v_probe_rms_tail']:.4f} | f_dom={cyl_res['dominant_freq']:.3f} | "
        f"St={st_cyl:.3f} | J_avg={cyl_res['J_time_avg_tail']:.2f} (osc {cyl_res['J_rel_osc_pct']:.2f}%) | {cyl_res['solve_sec']:.1f}s",
        flush=True,
    )

    print("\n=== PART B2: High-Re (Re=300) Unsteady Wake Stability on Pin-Fin Diffuser (Square vs Staggered Hex) ===", flush=True)
    # Compare explicit 150x150 diffuser arrays at identical solid_vf=0.20 (r_ss=0.5046) under Re=300 BDF2 unsteady NS!
    unsteady_coldplates = {}
    for lm in ("square", "hex_global_eq_pitch"):
        centers, sc, _ = build_lattice_centers_and_scale(lm, n_sq=10, lx=2.0, ly=2.0, boundary_clip=(lm != "square"))
        sp6 = np.tile([0.5046, 0.5046, 2.0, 2.0, 2.0, 2.0], (len(centers), 1))
        th = np.zeros(len(centers))
        polys, G_fs, fvf, _ = build_physical_polygons(centers, sp6, th, sc, 2.0, 2.0, wetted_only=True)
        mask_cp = _rasterize_polys_mask(polys, nx=150, ny=150, lx=2.0, ly=2.0)
        u_res = run_unsteady_ns_vortex_check(
            mask_cp, reynolds=300.0, lx=2.0, ly=2.0, char_vel=1.0, dt=0.03, n_steps=36,
            problem="diffuser", perturb_amp=0.04,
        )
        u_res["Gamma_fs"] = G_fs
        u_res["fluid_vf"] = fvf
        unsteady_coldplates[lm] = u_res
        print(
            f"  [Unsteady Re=300 {lm:19s}] J_tail={u_res['J_time_avg_tail']:.1f} (osc {u_res['J_rel_osc_pct']:.3f}%) | "
            f"v_rms={u_res['v_probe_rms_tail']:.5f} | {u_res['solve_sec']:.1f}s",
            flush=True,
        )

    # Save JSON summary
    summary = {
        "part_a_3d_cht_nonuniform": {
            "mesh": {
                "nelx": mesh3d.nelx, "nely": mesh3d.nely,
                "nz_base": mesh3d.nz_base, "nz_ch": mesh3d.nz_ch,
                "n_nodes_all": mesh3d.n_nodes_all,
                "dx_min_max": [float(mesh3d.dx_arr.min()), float(mesh3d.dx_arr.max())],
                "dz_ch_min_max": [float(mesh3d.dz_ch_arr.min()), float(mesh3d.dz_ch_arr.max())],
            },
            "square": {k: v for k, v in res_3d_sq.items() if not isinstance(v, np.ndarray)},
            "hex_global_eq_pitch": {k: v for k, v in res_3d_hx.items() if not isinstance(v, np.ndarray)},
        },
        "part_b_unsteady_ns_bdf2": {
            "cylinder_ReD120": {
                "reynolds_H": 480.0, "reynolds_D": 120.0,
                "strouhal": float(st_cyl),
                "dominant_freq": cyl_res["dominant_freq"],
                "v_probe_rms_tail": cyl_res["v_probe_rms_tail"],
                "J_time_avg_tail": cyl_res["J_time_avg_tail"],
                "J_rel_osc_pct": cyl_res["J_rel_osc_pct"],
                "solve_sec": cyl_res["solve_sec"],
            },
            "coldplate_Re300": {
                lm: {k: v for k, v in d.items() if not isinstance(v, np.ndarray)}
                for lm, d in unsteady_coldplates.items()
            },
        },
        "total_sec": float(time.time() - t_all),
    }
    out_json = os.path.join(res_dir, "3d_cht_and_unsteady_ns_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved {out_json}", flush=True)

    # Publication Figure (2 rows x 3 cols, generous wspace/hspace for zero label overlap!)
    fig = plt.figure(figsize=(19.0, 10.2), dpi=180)
    gs = GridSpec(2, 3, figure=fig, hspace=0.38, wspace=0.44)

    # Helper to reshape 3D T_all (nx_n, ny_n, nz_n) and S_3d channel |u|
    T3_hx = res_3d_hx["T_all"].reshape((mesh3d.nx_n, mesh3d.ny_n, mesh3d.nz_n))
    S3_hx = res_3d_hx["S_3d"]
    n_c = mesh3d.n_nodes_ch
    umag_3d = np.sqrt(
        S3_hx[0 : 3 * n_c : 3] ** 2 + S3_hx[1 : 3 * n_c : 3] ** 2 + S3_hx[2 : 3 * n_c : 3] ** 2
    ).reshape((mesh3d.nx_n, mesh3d.ny_n, mesh3d.nz_ch_n))

    # (a) 3D Stretched Chip Bottom T(x,y,z=0) for Hex-Global Eq-Pitch
    ax0 = fig.add_subplot(gs[0, 0])
    X2, Y2 = np.meshgrid(mesh3d.x_nodes, mesh3d.y_nodes, indexing="ij")
    im0 = ax0.pcolormesh(X2, Y2, T3_hx[:, :, 0], cmap="inferno", shading="gouraud")
    plt.colorbar(im0, ax=ax0, fraction=0.046, pad=0.03, label="$T(x,y,z=0)$")
    for hx, hy, lbl in [(0.65, 1.58, "H1"), (1.42, 0.42, "H2"), (1.35, 1.38, "H3")]:
        ax0.plot(hx, hy, "c*", markersize=8, markeredgecolor="k", markeredgewidth=0.5)
        ax0.text(hx + 0.05, hy + 0.04, lbl, color="cyan", fontsize=8, fontweight="bold")
    ax0.set_title(
        f"(a) 3D Monolithic CHT Chip Base $T(z=0)$ (Hex)\n"
        f"$\\max T$={res_3d_hx['max_T_bot']:.4f} (-{res_3d_hx['hotspot_reduction_pct']:.1f}% vs empty) | $J_{{3D}}$={res_3d_hx['J_3d']:.0f}",
        fontsize=9.2, fontweight="bold",
    )
    ax0.set_aspect("equal"); ax0.set_xlabel("x"); ax0.set_ylabel("y")

    # (b) 3D Cross-Section X-Z Thermal Boundary Layer through Hotspot H2 (y ~ 0.42)
    ax1 = fig.add_subplot(gs[0, 1])
    iy_h2 = int(np.argmin(np.abs(mesh3d.y_nodes - 0.42)))
    Xz, Zx = np.meshgrid(mesh3d.x_nodes, mesh3d.z_nodes, indexing="ij")
    im1 = ax1.pcolormesh(Xz, Zx, T3_hx[:, iy_h2, :], cmap="inferno", shading="gouraud")
    ax1.axhline(mesh3d.t_base, color="cyan", ls="--", lw=1.2, label="Baseplate / Channel Interface")
    plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.03, label="$T(x, z)$")
    ax1.set_title(f"(b) 3D Stretched $X$-$Z$ Thermal Slice ($y={mesh3d.y_nodes[iy_h2]:.2f}$, H2)", fontsize=9.2, fontweight="bold")
    ax1.set_xlabel("x"); ax1.set_ylabel("z (Baseplate + Channel)")
    ax1.legend(fontsize=7.5, loc="upper left")

    # (c) 3D Parabolic Velocity Profile u(z) + 3D Square vs Hex Convergence
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.plot(res_3d_sq["history"]["epoch"], res_3d_sq["history"]["max_T_bot"], lw=2.0, color="#2563eb",
             label=f"3D Square ($J$={res_3d_sq['J_3d']:.0f}, $\\max T$={res_3d_sq['max_T_bot']:.4f})")
    ax2.plot(res_3d_hx["history"]["epoch"], res_3d_hx["history"]["max_T_bot"], lw=2.0, color="#dc2626",
             label=f"3D Hex-Global ($J$={res_3d_hx['J_3d']:.0f}, $\\max T$={res_3d_hx['max_T_bot']:.4f})")
    ax2.axhline(res_3d_sq["empty_Tmax_ref"], color="gray", ls=":", lw=1.3, label=f"Empty 3D Channel ({res_3d_sq['empty_Tmax_ref']:.4f})")
    ax2.set_title("(c) 3D Coupled CHT Adjoint Convergence (Stretched Mesh)", fontsize=9.2, fontweight="bold")
    ax2.set_xlabel("Adjoint Epoch"); ax2.set_ylabel("Chip Peak Junction Temp $\\max T(z=0)$")
    ax2.legend(fontsize=7.8); ax2.grid(alpha=0.3)

    # (d) Unsteady BDF2 Cylinder Von Karman Vorticity Field
    ax3 = fig.add_subplot(gs[1, 0])
    vmax_w = np.percentile(np.abs(cyl_res["final_vorticity"]), 98)
    im3 = ax3.imshow(cyl_res["final_vorticity"], origin="lower", extent=[0, 4.0, 0, 1.0], cmap="RdBu_r", vmin=-vmax_w, vmax=vmax_w)
    plt.colorbar(im3, ax=ax3, fraction=0.025, pad=0.03, label="$\\omega_z$")
    ax3.set_title(f"(d) BDF2 Unsteady Cylinder Wake ($Re_D=120$)\n$St={st_cyl:.3f}$, $v_{{rms}}={cyl_res['v_probe_rms_tail']:.3f}$", fontsize=9.2, fontweight="bold")
    ax3.set_aspect("equal"); ax3.set_xlabel("x"); ax3.set_ylabel("y")

    # (e) Unsteady Re=300 Staggered Hex Cold-Plate Vorticity
    ax4 = fig.add_subplot(gs[1, 1])
    hx_u = unsteady_coldplates["hex_global_eq_pitch"]
    vmax_cp = np.percentile(np.abs(hx_u["final_vorticity"]), 97)
    im4 = ax4.imshow(hx_u["final_vorticity"], origin="lower", extent=[0, 2, 0, 2], cmap="RdBu_r", vmin=-vmax_cp, vmax=vmax_cp)
    plt.colorbar(im4, ax=ax4, fraction=0.046, pad=0.03, label="$\\omega_z$")
    ax4.set_title(
        f"(e) Unsteady $Re=300$ Staggered Hex Vorticity\n"
        f"$\\bar{{J}}$={hx_u['J_time_avg_tail']:.1f} | Osc={hx_u['J_rel_osc_pct']:.3f}% | $v_{{rms}}$={hx_u['v_probe_rms_tail']:.4f}",
        fontsize=9.2, fontweight="bold",
    )
    ax4.set_aspect("equal"); ax4.set_xticks([]); ax4.set_yticks([])

    # (f) Transient Wake Stability Time Traces (Cylinder vs Re=300 Cold Plates)
    ax5 = fig.add_subplot(gs[1, 2])
    ax5.plot(cyl_res["times"], cyl_res["v_probe_hist"], lw=1.8, color="#ea580c", label=f"Cylinder $Re_D=120$ ($v_{{rms}}={cyl_res['v_probe_rms_tail']:.3f}$)")
    sq_u = unsteady_coldplates["square"]
    ax5.plot(sq_u["times"], sq_u["v_probe_hist"], lw=1.8, color="#2563eb", label=f"Square Pins $Re=300$ ($v_{{rms}}={sq_u['v_probe_rms_tail']:.4f}$)")
    ax5.plot(hx_u["times"], hx_u["v_probe_hist"], lw=1.8, color="#16a34a", label=f"Hex Pins $Re=300$ ($v_{{rms}}={hx_u['v_probe_rms_tail']:.4f}$)")
    ax5.set_title("(f) Wake Probe $v(t)$: Shedding vs Micro-Pin Stabilization", fontsize=9.2, fontweight="bold")
    ax5.set_xlabel("Time $t$"); ax5.set_ylabel("Wake Transverse Velocity $v_{\\mathrm{probe}}(t)$")
    ax5.legend(fontsize=7.8); ax5.grid(alpha=0.3)

    fig.suptitle(
        "Full 3D Monolithic Stretched-Mesh CHT Adjoint & 2D Implicit BDF2 Unsteady Navier-Stokes Verification",
        fontsize=12.5, fontweight="bold", y=0.98,
    )
    out_fig = os.path.join(fig_dir, "fig_3d_cht_and_unsteady_vortex.png")
    fig.savefig(out_fig, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_fig} (total {time.time() - t_all:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
