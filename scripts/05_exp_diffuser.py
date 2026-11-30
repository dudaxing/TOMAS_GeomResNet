"""Step 5: Sections 3.4 & 3.5 — Diffuser Convergence, Pareto Front, Homogenization Validation & Full-Scale Stokes Validation.

Reproduces:
- Section 3.4 (Fig. 13): Diffuser (15x15 mesh, [0,2]x[0,2], max inlet vel=1, max outlet vel=3),
  contact area constraint Gamma_min = 60, 300 epochs. Dual-axis convergence curve of dissipated
  power & contact area with evolving topology snapshots at epochs 0, 20, 100, and 300.
- Section 3.5a (Fig. 14): Pareto trade-off curve for Gamma_min in {50, 55, 60, 65, 70, 75, 80}
  with topology insets.
- Section 3.5b: True 150x150 homogenization + global FEA validation for the Gamma_min = 50 design
  (comparing decoder vs true dissipated power and contact area).
- Section 3.5c (Fig. 15): Velocity magnitude comparison for Gamma_min = 60 between:
    (a) Full-scale explicit-geometry Stokes flow simulation (300x300 stabilized Q1-Q1 Stokes FEM
        resolving all 225 reconstructed super-shape solid obstacles explicitly with no-slip)
    (b) Proposed homogenization Q2-Q1 FEA approach.
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys
import time
import json
import numpy as np
import scipy.sparse as sp
import torch
import shapely
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from pypardiso import PyPardisoSolver

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from tomas import supershape as ss
from tomas.homogenizer import homogenize_batch_parallel, _element_mat_vec
from tomas.vae_model import load_vae_bundle
from tomas.fluid_solver import Q2Q1Mesh, BoundingBox, FluidProblem, FastFluidSolver
from tomas.optimizer import OptConfig, ConstraintType, run_multiscale_optimization
from tomas.plotting import draw_multiscale_design_on_ax


def validate_diffuser_true_homog(solver: FastFluidSolver, shape_params_6: np.ndarray, theta: np.ndarray, perim_scale: float = 2.0):
    t0 = time.time()
    mstr = ss.SuperShapes.from_6params(shape_params_6)
    polys, _ = ss.super_shape_to_shapely_polygon(mstr, prune_out_intersecting_shapes=False)
    true_areas = ss.compute_shapely_polygon_area(polys) / 4.0
    true_perims = ss.compute_shapely_polygon_perimeter(polys) / 4.0
    true_contact_area = float(np.sum(solver.mesh.elem_dx * perim_scale * true_perims))
    imgs = ss.project_shapely_polygons_to_density(polys, 150, 150, flip_inside_out=True)
    c00_true, c11_true, _, _ = homogenize_batch_parallel(
        imgs, nelx=150, nely=150, num_workers=16, threads_per_worker=1, mtype=-2, chunk_size=20
    )
    eps = 1e-6
    with torch.no_grad():
        J_true, S_true = solver.solve_and_objective(
            torch.tensor(c00_true + eps, dtype=torch.float64),
            torch.tensor(c11_true + eps, dtype=torch.float64),
            torch.tensor(theta, dtype=torch.float64),
        )
    return {
        "true_dissipated_power": float(J_true.item()),
        "true_contact_area": true_contact_area,
        "true_fluid_vol_frac": float(np.mean(1.0 - true_areas)),
        "validation_sec": float(time.time() - t0),
    }


def run_fullscale_diffuser_stokes(
    shape_params_6: np.ndarray,
    theta: np.ndarray,
    macro_nelx: int = 15,
    macro_nely: int = 15,
    sub_res: int = 20,
    lx: float = 2.0,
    ly: float = 2.0,
    char_vel: float = 1.0,
    zeta_solid: float = 1e7,
):
    """True full-scale 2D Stokes flow simulation on explicit reconstructed microstructure geometry.

    Discretizes the entire [0, lx] x [0, ly] diffuser into (macro_nelx*sub_res) x (macro_nely*sub_res)
    stabilized Q1-Q1 Stokes elements (e.g. 300 x 300 = 90,000 elements), marking every element
    whose center falls inside any reconstructed super-shape obstacle as impenetrable solid (zeta_solid),
    and solves the full-scale Dirichlet boundary-value problem directly via MKL PARDISO.
    """
    t0 = time.time()
    nx = macro_nelx * sub_res
    ny = macro_nely * sub_res
    nel = nx * ny
    dx = lx / nx
    dy = ly / ny

    # Build global solid mask (nely_global, nelx_global) where 1 = fluid, 0 = solid
    mstr = ss.SuperShapes.from_6params(shape_params_6)
    polys, _ = ss.super_shape_to_shapely_polygon(mstr, shape_rotation_rad=theta, prune_out_intersecting_shapes=False)

    # Project each cell's rotated polygon onto its local sub_res x sub_res subgrid
    cell_imgs = ss.project_shapely_polygons_to_density(polys, sub_res, sub_res, flip_inside_out=True)
    # Assemble into global (ny, nx) array: el = ely + elx * macro_nely, cell_imgs[el] is (ix_sub, iy_sub)
    global_fluid = np.ones((ny, nx), dtype=np.uint8)
    for elx in range(macro_nelx):
        for ely in range(macro_nely):
            el = ely + elx * macro_nely
            global_fluid[
                ely * sub_res : (ely + 1) * sub_res,
                elx * sub_res : (elx + 1) * sub_res,
            ] = cell_imgs[el].T  # (iy_sub, ix_sub)

    # Assemble stabilized Q1-Q1 Stokes system on (nx, ny) non-periodic mesh
    ke, ke_brink, be, pe, _ = _element_mat_vec(dx / 2.0, dy / 2.0, 90.0)
    nn = (nx + 1) * (ny + 1)
    nodenrs = np.arange(nn, dtype=np.int64).reshape((ny + 1, nx + 1), order="F")

    # Element node ordering matching _element_mat_vec:
    # node 0: (x0, y0) bottom-left  -> nodenrs[iy, ix]
    # node 1: (x1, y0) bottom-right -> nodenrs[iy, ix+1]
    # node 2: (x1, y1) top-right    -> nodenrs[iy+1, ix+1]
    # node 3: (x0, y1) top-left     -> nodenrs[iy+1, ix]
    n_bl = nodenrs[:-1, :-1].reshape(-1, order="F")
    n_br = nodenrs[:-1, 1:].reshape(-1, order="F")
    n_tr = nodenrs[1:, 1:].reshape(-1, order="F")
    n_tl = nodenrs[1:, :-1].reshape(-1, order="F")

    edof_v = np.column_stack([
        2 * n_bl, 2 * n_bl + 1,
        2 * n_br, 2 * n_br + 1,
        2 * n_tr, 2 * n_tr + 1,
        2 * n_tl, 2 * n_tl + 1,
    ])
    edof_p = 2 * nn + np.column_stack([n_bl, n_br, n_tr, n_tl])
    ndof = 3 * nn

    # Note: in fluidHomogenization.m, vertical index increases DOWN or UP?
    # Since dx=dy and coords are [-a,a,a,-a], [-b,-b,b,b], y increases from bottom (-b) to top (+b).
    # In global_fluid, row 0 is y=0 (bottom) and row ny-1 is y=ly (top).
    # Flatten in Fortran order -> matches nodenrs[:-1, :-1].reshape(-1, order='F')!
    fluid_flat = global_fluid.reshape(-1, order="F")
    zeta = np.where(fluid_flat == 0, zeta_solid, 0.0)

    # Build sparse matrix A (upper triangular for symmetric indefinite mtype=-2)
    p8, q8 = np.meshgrid(np.arange(8), np.arange(8), indexing="ij")
    iK = edof_v[:, p8.ravel()].ravel()
    jK = edof_v[:, q8.ravel()].ravel()
    valK = (ke.ravel()[None, :] + zeta[:, None] * ke_brink.ravel()[None, :]).ravel()

    pB, qB = np.meshgrid(np.arange(8), np.arange(4), indexing="ij")
    iB = edof_v[:, pB.ravel()].ravel()
    jB = edof_p[:, qB.ravel()].ravel()
    valB = np.tile(be.ravel(), nel)

    pP, qP = np.meshgrid(np.arange(4), np.arange(4), indexing="ij")
    iP = edof_p[:, pP.ravel()].ravel()
    jP = edof_p[:, qP.ravel()].ravel()
    valP = np.tile(-pe.ravel(), nel)

    # Since velocity DOFs < pressure DOFs, iB < jB is ALWAYS strictly upper triangular!
    mask_K = iK <= jK
    mask_P = iP <= jP

    rows = np.concatenate([iK[mask_K], iB, iP[mask_P]])
    cols = np.concatenate([jK[mask_K], jB, jP[mask_P]])
    vals = np.concatenate([valK[mask_K], valB, valP[mask_P]])

    # Node coordinates (matching Fortran order of nodenrs)
    xs = np.linspace(0.0, lx, nx + 1)
    ys = np.linspace(0.0, ly, ny + 1)
    X_node, Y_node = np.meshgrid(xs, ys)  # (ny+1, nx+1)
    x_flat = X_node.reshape(-1, order="F")
    y_flat = Y_node.reshape(-1, order="F")

    tol = 1e-9
    left = x_flat < tol
    right = x_flat > lx - tol
    bottom = y_flat < tol
    top = y_flat > ly - tol
    bnd = np.where(left | right | bottom | top)[0]

    # Dirichlet BCs via strong penalty (same fixture_const=1e15 as macro solver)
    fixture = 1e15
    fixed_dofs = np.concatenate([2 * bnd, 2 * bnd + 1, np.array([ndof - 1], dtype=np.int64)])
    rhs = np.zeros(ndof, dtype=np.float64)

    # Inlet (left): parabolic max=char_vel on [0, ly]
    in_nodes = np.where(left)[0]
    y_in = y_flat[in_nodes]
    u_in = char_vel * y_in * (ly - y_in) / (0.5 * ly) ** 2
    rhs[2 * in_nodes] = fixture * u_in

    # Outlet (right): parabolic max=3*char_vel on [ly/3, 2*ly/3]
    out_nodes = np.where(right & (y_flat >= ly / 3.0 - tol) & (y_flat <= 2.0 * ly / 3.0 + tol))[0]
    y_out = y_flat[out_nodes]
    y0, y1 = ly / 3.0, 2.0 * ly / 3.0
    u_out = 3.0 * char_vel * (y_out - y0) * (y1 - y_out) / (0.5 * (y1 - y0)) ** 2
    rhs[2 * out_nodes] = fixture * u_out

    rows = np.concatenate([rows, fixed_dofs])
    cols = np.concatenate([cols, fixed_dofs])
    vals = np.concatenate([vals, np.full(len(fixed_dofs), fixture, dtype=np.float64)])

    A = sp.coo_matrix((vals, (rows, cols)), shape=(ndof, ndof)).tocsr()
    solver = PyPardisoSolver(mtype=-2)
    sol = solver.solve(A, rhs)
    solver.free_memory(everything=True)

    u_grid = sol[0 : 2 * nn : 2].reshape((ny + 1, nx + 1), order="F")
    v_grid = sol[1 : 2 * nn : 2].reshape((ny + 1, nx + 1), order="F")
    umag = np.sqrt(u_grid**2 + v_grid**2)

    elapsed = time.time() - t0
    return {
        "X": X_node,
        "Y": Y_node,
        "U_mag": umag,
        "fluid_mask": global_fluid,
        "max_velocity": float(np.max(umag)),
        "nx": nx,
        "ny": ny,
        "elapsed_sec": float(elapsed),
    }


def main():
    data_dir = os.path.join(REPO_ROOT, "data")
    fig_dir = os.path.join(REPO_ROOT, "figures")
    res_dir = os.path.join(REPO_ROOT, "results")
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)

    vae, max_feat, min_feat = load_vae_bundle(os.path.join(data_dir, "vae_bundle.pt"))

    nelx, nely = 15, 15
    mesh = Q2Q1Mesh(nelx, nely, BoundingBox(0.0, 0.0, 2.0, 2.0))
    solver = FastFluidSolver(mesh, FluidProblem.DIFFUSER, char_vel=1.0, viscosity=1.0, fixture_const=1e15)

    # =========================================================================
    # Section 3.4 (Fig. 13): Convergence for Diffuser with Contact Area = 60
    # =========================================================================
    print("\n=== Section 3.4: Diffuser Convergence (Gamma_min = 60, 15x15) ===", flush=True)
    cfg_60 = OptConfig(
        num_epochs=301,
        lr=2e-3,
        alpha0=1.0,
        del_alpha=0.085,
        grad_clip_norm=0.2,
        constraint_type=ConstraintType.PERIMETER,
        desired_perimeter=60.0,
        desired_vol_frac=0.5,
        sym_x_axis=True,
        sym_y_axis=False,
        max_radius=750.0,
        min_radius=15.0,
        num_fourier_terms=100,
        snapshot_epochs=[0, 20, 100, 300],
        print_every=50,
    )
    res_60 = run_multiscale_optimization(solver, vae, max_feat, min_feat, cfg_60)
    print(f"Diffuser Gamma=60 finished in {res_60['elapsed_sec']:.2f}s | "
          f"J={res_60['final']['dissipated_power']:.4f}, Gamma={res_60['final']['contact_area']:.2f}", flush=True)

    # --- Plot Fig. 13: Convergence curve + 4 topology snapshots (0, 20, 100, 300) ---
    hist = res_60["history"]
    fig = plt.figure(figsize=(10.5, 7.2), dpi=220)
    gs = GridSpec(2, 4, height_ratios=[1.55, 1.0], hspace=0.32, wspace=0.18)

    ax1 = fig.add_subplot(gs[0, :])
    ax2 = ax1.twinx()
    l1, = ax1.plot(hist["epoch"], hist["contact_area"], color="#2b6cb0", lw=2.2, label="Contact area")
    ax1.axhline(60.0, color="#2b6cb0", ls=":", lw=1.2, alpha=0.7)
    l2, = ax2.plot(hist["epoch"], hist["dissipated_power"], color="#c53030", lw=2.2, label="Dissipated power")
    ax1.set_xlabel("Epoch", fontsize=11)
    ax1.set_ylabel("Contact Area ($\\Gamma$)", color="#2b6cb0", fontsize=11)
    ax2.set_ylabel("Dissipated Power ($J$)", color="#c53030", fontsize=11)
    ax1.tick_params(axis="y", labelcolor="#2b6cb0")
    ax2.tick_params(axis="y", labelcolor="#c53030")
    ax1.set_xlim(0, 300)
    ax1.set_ylim(0, max(100, max(hist["contact_area"]) * 1.15))
    ax2.set_ylim(0, min(2500, max(hist["dissipated_power"]) * 1.1))
    ax1.grid(True, alpha=0.25)
    ax1.legend([l1, l2], ["Contact area", "Dissipated power"], loc="upper right", fontsize=10)
    ax1.set_title("Diffuser Convergence ($15\\times 15$, $\\Gamma_{\\min}=60$)", fontsize=11.5)

    for idx, ep in enumerate([0, 20, 100, 300]):
        ax_s = fig.add_subplot(gs[1, idx])
        snap = res_60["snapshots"][ep]
        draw_multiscale_design_on_ax(ax_s, snap["shape_params_6"], snap["theta"], nelx, nely, linewidth=0.2)
        ax_s.set_title(
            f"Epoch {ep}\n$J={snap['dissipated_power']:.2f}$, $\\Gamma={snap['contact_area']:.1f}$",
            fontsize=8.8,
        )

    fig.suptitle("Fig. 13 Reproduction: Diffuser Convergence and Evolving Topologies (Section 3.4)", fontsize=12)
    fig.savefig(os.path.join(fig_dir, "fig13_diffuser_convergence.png"), bbox_inches="tight")
    plt.close(fig)
    print("Saved Fig. 13.", flush=True)

    # =========================================================================
    # Section 3.5a (Fig. 14): Pareto Trade-off Curve for Gamma_min in [50, 80]
    # =========================================================================
    print("\n=== Section 3.5a: Diffuser Pareto Trade-off (Gamma_min = 50..80) ===", flush=True)
    gamma_targets = [50.0, 55.0, 60.0, 65.0, 70.0, 75.0, 80.0]
    pareto_results = {}
    for g_tgt in gamma_targets:
        if g_tgt == 60.0:
            pareto_results[g_tgt] = res_60
            continue
        print(f"  Running Diffuser for Gamma_min = {g_tgt:.0f}...", flush=True)
        cfg_g = OptConfig(
            num_epochs=301,
            lr=2e-3,
            alpha0=1.0,
            del_alpha=0.085,
            grad_clip_norm=0.2,
            constraint_type=ConstraintType.PERIMETER,
            desired_perimeter=g_tgt,
            desired_vol_frac=0.5,
            sym_x_axis=True,
            sym_y_axis=False,
            max_radius=750.0,
            min_radius=15.0,
            num_fourier_terms=100,
            snapshot_epochs=[300],
            print_every=150,
        )
        pareto_results[g_tgt] = run_multiscale_optimization(solver, vae, max_feat, min_feat, cfg_g)

    gammas_ach = [pareto_results[g]["final"]["contact_area"] for g in gamma_targets]
    powers_ach = [pareto_results[g]["final"]["dissipated_power"] for g in gamma_targets]
    print("\nPareto front summary:")
    for g, ga, pa in zip(gamma_targets, gammas_ach, powers_ach):
        print(f"  Target Gamma={g:4.0f} -> Achieved Gamma={ga:6.2f}, Dissipated Power J={pa:7.3f}")

    # --- Plot Fig. 14: Pareto curve + 4 topology thumbnails (50, 60, 70, 80) ---
    fig = plt.figure(figsize=(11.0, 7.0), dpi=220)
    gs = GridSpec(2, 4, height_ratios=[1.6, 1.0], hspace=0.30, wspace=0.18)

    ax_p = fig.add_subplot(gs[0, :])
    ax_p.plot(gammas_ach, powers_ach, "o--", color="#2b4c7e", lw=1.8, markersize=7, markerfacecolor="#2b4c7e")
    for ga, pa, gt in zip(gammas_ach, powers_ach, gamma_targets):
        ax_p.annotate(f"({ga:.1f}, {pa:.2f})", (ga, pa), xytext=(0, 8), textcoords="offset points",
                      ha="center", fontsize=8.5)
    ax_p.set_xlabel("Contact Area ($\\Gamma$)", fontsize=11.5)
    ax_p.set_ylabel("Dissipated Power ($J$)", fontsize=11.5)
    ax_p.set_title("Pareto Front: Dissipated Power vs. Contact Area (Diffuser $15\\times 15$)", fontsize=11.5)
    ax_p.grid(True, alpha=0.3)

    for idx, g_show in enumerate([50.0, 60.0, 70.0, 80.0]):
        ax_i = fig.add_subplot(gs[1, idx])
        fin = pareto_results[g_show]["final"]
        draw_multiscale_design_on_ax(ax_i, fin["shape_params_6"], fin["theta"], nelx, nely, linewidth=0.2)
        ax_i.set_title(f"$\\Gamma_{{\\min}}={g_show:.0f}$\n$J={fin['dissipated_power']:.2f}$, $\\Gamma={fin['contact_area']:.1f}$", fontsize=9)

    fig.suptitle("Fig. 14 Reproduction: Pareto Curve of Dissipated Power Against Contact Area (Section 3.5)", fontsize=12)
    fig.savefig(os.path.join(fig_dir, "fig14_diffuser_pareto.png"), bbox_inches="tight")
    plt.close(fig)
    print("Saved Fig. 14.", flush=True)

    # =========================================================================
    # Section 3.5b: True 150x150 Homogenization Validation for Gamma_min = 50
    # =========================================================================
    print("\n=== Section 3.5b: True 150x150 Homogenization Validation for Gamma_min = 50 ===", flush=True)
    fin_50 = pareto_results[50.0]["final"]
    val_50 = validate_diffuser_true_homog(solver, fin_50["shape_params_6"], fin_50["theta"])
    err_J50 = 100.0 * abs(fin_50["dissipated_power"] - val_50["true_dissipated_power"]) / val_50["true_dissipated_power"]
    err_G50 = 100.0 * abs(fin_50["contact_area"] - val_50["true_contact_area"]) / val_50["true_contact_area"]
    print(f"Gamma=50 Validation: Decoder J={fin_50['dissipated_power']:.3f} vs True J={val_50['true_dissipated_power']:.3f} (err={err_J50:.2f}%) | "
          f"Decoder Gamma={fin_50['contact_area']:.2f} vs True Gamma={val_50['true_contact_area']:.2f} (err={err_G50:.2f}%)", flush=True)
    print("  (Paper reported: Decoder J=22.13 vs True J=22.72 [2.6%], Decoder Gamma=50.0 vs True Gamma=51.08 [2.9%])", flush=True)

    # =========================================================================
    # Section 3.5c (Fig. 15): Velocity Magnitude Comparison (Full-Scale Explicit vs Homogenized, Gamma_min=60)
    # =========================================================================
    print("\n=== Section 3.5c: Fig. 15 Full-Scale Explicit Stokes vs Homogenized Velocity (Gamma_min = 60) ===", flush=True)
    S_hom_60 = torch.tensor(res_60["final"]["S"], dtype=torch.float64)
    X_hom, Y_hom, U_hom = solver.get_nodal_velocity_magnitude(S_hom_60)
    # Note: maximum interior velocity (and overall velocity magnitude)
    # Check both overall max (boundary outlet peak is 3.0) and interior max (excluding right boundary column)
    max_vel_hom_all = float(np.max(U_hom))
    max_vel_hom_interior = float(np.max(U_hom[:, :-1]))
    # Element-averaged velocity magnitude (as in fluid_fe.get_element_velocity_pressure)
    u_nod = S_hom_60[: mesh.num_velocity_dofs].numpy()
    el_vel = u_nod[mesh.edof_mat_velocity]
    u_el = np.mean(el_vel[:, 0::2], axis=1)
    v_el = np.mean(el_vel[:, 1::2], axis=1)
    umag_el = np.sqrt(u_el**2 + v_el**2).reshape((nelx, nely)).T
    max_vel_hom_elem = float(np.max(umag_el))
    print(f"Homogenized max|u|: nodal_all={max_vel_hom_all:.4f}, nodal_interior={max_vel_hom_interior:.4f}, elem_avg={max_vel_hom_elem:.4f} (Paper: 2.81)", flush=True)

    # Run full-scale explicit Stokes simulation on 300x300 mesh (20x20 per microstructure cell)
    fs = run_fullscale_diffuser_stokes(
        res_60["final"]["shape_params_6"],
        res_60["final"]["theta"],
        macro_nelx=nelx,
        macro_nely=nely,
        sub_res=20,
        lx=2.0,
        ly=2.0,
        char_vel=1.0,
        zeta_solid=1e7,
    )
    # Interior max excluding the exact right outlet boundary node column (where parabolic BC peaks at 3.0)
    max_vel_fs_all = fs["max_velocity"]
    max_vel_fs_interior = float(np.max(fs["U_mag"][:, :-2]))
    # Also compute cell-averaged full-scale velocity magnitude for direct comparison with element-averaged homogenized velocity
    U_fs_cells = fs["U_mag"][:-1, :-1].reshape(nely, 20, nelx, 20).mean(axis=(1, 3))
    max_vel_fs_cellavg = float(np.max(U_fs_cells))
    print(f"Full-scale 300x300 Stokes solved in {fs['elapsed_sec']:.2f}s | "
          f"nodal_all={max_vel_fs_all:.4f}, interior={max_vel_fs_interior:.4f}, cell_avg={max_vel_fs_cellavg:.4f} (Paper Ansys: 2.87)", flush=True)

    # --- Plot Fig. 15: Side-by-side Full-Scale Explicit Stokes (a) vs Homogenized Approach (b) ---
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=220)
    vmax_plot = max(max_vel_fs_all, max_vel_hom_all)

    im0 = axes[0].imshow(
        fs["U_mag"],
        origin="lower",
        extent=[0, 2, 0, 2],
        cmap="jet",
        vmin=0.0,
        vmax=vmax_plot,
        interpolation="bilinear",
    )
    # Overlay crisp solid microstructure outlines on full-scale plot
    axes[0].contour(
        np.linspace(0, 2, fs["nx"]),
        np.linspace(0, 2, fs["ny"]),
        fs["fluid_mask"],
        levels=[0.5],
        colors="white",
        linewidths=0.35,
        alpha=0.7,
    )
    axes[0].set_title(
        f"(a) Full-Scale Explicit Stokes (300×300)\nMax |u| = {max_vel_fs_all:.2f} (interior: {max_vel_fs_interior:.2f})",
        fontsize=10,
    )
    axes[0].set_xticks([])
    axes[0].set_yticks([])
    cb0 = plt.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)
    cb0.set_label("Velocity Magnitude")

    im1 = axes[1].imshow(
        U_hom,
        origin="lower",
        extent=[0, 2, 0, 2],
        cmap="jet",
        vmin=0.0,
        vmax=vmax_plot,
        interpolation="bilinear",
    )
    axes[1].set_title(
        f"(b) Proposed Homogenization Approach (Q2-Q1)\nMax |u| = {max_vel_hom_all:.2f} (elem-avg: {max_vel_hom_elem:.2f})",
        fontsize=10,
    )
    axes[1].set_xticks([])
    axes[1].set_yticks([])
    cb1 = plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
    cb1.set_label("Velocity Magnitude")

    fig.suptitle("Fig. 15 Reproduction: Velocity Magnitude Comparison for Diffuser ($\\Gamma_{\\min}=60$)", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig15_diffuser_velocity_comparison.png"), bbox_inches="tight")
    plt.close(fig)
    print("Saved Fig. 15.", flush=True)

    solver.close()

    summary = {
        "sec3_4_convergence_gamma60": {
            "desired_contact_area": 60.0,
            "initial_J": float(hist["dissipated_power"][0]),
            "final_J": float(res_60["final"]["dissipated_power"]),
            "final_contact_area": float(res_60["final"]["contact_area"]),
            "elapsed_sec": float(res_60["elapsed_sec"]),
        },
        "sec3_5a_pareto": [
            {
                "target_gamma": float(g),
                "achieved_gamma": float(pareto_results[g]["final"]["contact_area"]),
                "dissipated_power": float(pareto_results[g]["final"]["dissipated_power"]),
                "fluid_vol_frac": float(pareto_results[g]["final"]["fluid_vol_frac"]),
                "elapsed_sec": float(pareto_results[g]["elapsed_sec"]),
            }
            for g in gamma_targets
        ],
        "sec3_5b_validation_gamma50": {
            "decoder_J": float(fin_50["dissipated_power"]),
            "decoder_contact_area": float(fin_50["contact_area"]),
            "true_J": float(val_50["true_dissipated_power"]),
            "true_contact_area": float(val_50["true_contact_area"]),
            "rel_err_J_pct": float(err_J50),
            "rel_err_contact_area_pct": float(err_G50),
            "paper_decoder_J": 22.13,
            "paper_true_J": 22.72,
            "paper_decoder_Gamma": 50.0,
            "paper_true_Gamma": 51.08,
            "validation_sec": float(val_50["validation_sec"]),
        },
        "sec3_5c_velocity_comparison_gamma60": {
            "homogenized_max_vel_nodal": max_vel_hom_all,
            "homogenized_max_vel_interior": max_vel_hom_interior,
            "homogenized_max_vel_elem_avg": max_vel_hom_elem,
            "fullscale_max_vel_nodal": max_vel_fs_all,
            "fullscale_max_vel_interior": max_vel_fs_interior,
            "fullscale_max_vel_cell_avg": max_vel_fs_cellavg,
            "fullscale_mesh": [fs["nx"], fs["ny"]],
            "fullscale_solve_sec": fs["elapsed_sec"],
            "paper_ansys_max_vel": 2.87,
            "paper_homog_max_vel": 2.81,
        },
    }
    with open(os.path.join(res_dir, "exp3_4_3_5_diffuser.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("Saved Diffuser results JSON.", flush=True)


if __name__ == "__main__":
    main()
