"""Step 16: Ground-Truth 300x300 Full-Scale Explicit Staggered Hexagonal vs Cartesian Square Stokes Verification.

Evaluates the REAL explicit physical flow performance of our optimized Diffuser designs (Gamma=60 & Gamma=80,
smooth_low_m) by placing every reconstructed obstacle on its TRUE physical lattice inside [0, 2] x [0, 2]:
  1. Square Cartesian (15x15 = 225 inline pillars, main baseline)
  2. Hex-Local Eq-Area (staggered hexagonal ~225 pillars, pitch = dx * sqrt(2/sqrt(3)))
  3. Hex-Global Eq-Area (staggered hexagonal ~225 pillars, ZERO local-frame rotation mismatch!)
  4. Hex-Local Eq-Pitch (denser staggered hexagonal ~260 pillars, pitch = dx)
  5. Hex-Global Eq-Pitch (denser staggered hexagonal ~260 pillars, ZERO local-frame rotation mismatch!)

Solves the 300x300 stabilized Q1-Q1 explicit Stokes system (271,803 DOFs via MKL PARDISO) for every geometry,
directly computing:
  - True reconstructed fluid-solid contact area Gamma_fullscale & fluid volume fraction vf_fullscale
  - True explicit viscous dissipated power J_fullscale = 0.5 * u^T (K_mu + K_brink) u
  - Full-scale vs homogenized velocity field L2 agreement & peak velocity comparison
  - Quantitative proof of Phase 2 (Hex-Global SPD tensor) vs Phase 1 (Hex-Local rotation) fidelity!
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys
import time
import json
import numpy as np
import scipy.sparse as sp
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shapely
from shapely.affinity import scale as shp_scale, translate as shp_translate
from pypardiso import PyPardisoSolver

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from tomas import supershape as ss
from tomas.homogenizer import _element_mat_vec
from tomas.fluid_solver import Q2Q1Mesh, BoundingBox, FluidProblem, FastFluidSolver
from tomas.optimizer import ConstraintType
from tomas.geom_resnet_surrogate import load_geom_resnet
from tomas.geom_optimizer import (
    DirectOptConfig,
    run_direct_geom_optimization,
    evaluate_direct_shape_net_at_points,
)
from tomas.plotting import generate_hex_lattice_centers


def solve_explicit_diffuser_stokes_from_polygons(
    polys_phys: list,
    nx: int = 300,
    ny: int = 300,
    lx: float = 2.0,
    ly: float = 2.0,
    char_vel: float = 1.0,
    zeta_solid: float = 1e7,
    clear_io_cols: bool = False,
) -> dict:
    """Solve true full-scale 2D stabilized Q1-Q1 Stokes flow around arbitrary explicit physical polygons in [0,lx]x[0,ly]."""
    t0 = time.time()
    nel = nx * ny
    dx, dy = lx / nx, ly / ny

    # Fast bounding-box-sliced rasterization of arbitrary staggered or inline polygons onto (ny, nx)
    xc_1d = np.linspace(dx / 2.0, lx - dx / 2.0, nx)
    yc_1d = np.linspace(dy / 2.0, ly - dy / 2.0, ny)
    global_fluid = np.ones((ny, nx), dtype=np.uint8)
    for poly in polys_phys:
        if poly.is_empty or poly.area < 1e-12:
            continue
        minx, miny, maxx, maxy = poly.bounds
        ix0 = max(0, int(np.floor(minx / dx)) - 1)
        ix1 = min(nx, int(np.ceil(maxx / dx)) + 1)
        iy0 = max(0, int(np.floor(miny / dy)) - 1)
        iy1 = min(ny, int(np.ceil(maxy / dy)) + 1)
        if ix1 <= ix0 or iy1 <= iy0:
            continue
        X_sub, Y_sub = np.meshgrid(xc_1d[ix0:ix1], yc_1d[iy0:iy1])
        inside = shapely.contains_xy(poly, X_sub.ravel(), Y_sub.ravel()).reshape(X_sub.shape)
        global_fluid[iy0:iy1, ix0:ix1][inside] = 0

    if clear_io_cols:
        # Keep 1-pixel inlet (x=0) and outlet (x=lx) port columns fluid to prevent artificial
        # Brinkman-Dirichlet penalty spikes when clipped boundary pillars touch port nodes.
        global_fluid[:, 0] = 1
        global_fluid[:, -1] = 1

    ke, ke_brink, be, pe, _ = _element_mat_vec(dx / 2.0, dy / 2.0, 90.0)
    nn = (nx + 1) * (ny + 1)
    nodenrs = np.arange(nn, dtype=np.int64).reshape((ny + 1, nx + 1), order="F")
    n_bl = nodenrs[:-1, :-1].reshape(-1, order="F")
    n_br = nodenrs[:-1, 1:].reshape(-1, order="F")
    n_tr = nodenrs[1:, 1:].reshape(-1, order="F")
    n_tl = nodenrs[1:, :-1].reshape(-1, order="F")
    edof_v = np.column_stack([
        2 * n_bl, 2 * n_bl + 1, 2 * n_br, 2 * n_br + 1,
        2 * n_tr, 2 * n_tr + 1, 2 * n_tl, 2 * n_tl + 1,
    ])
    edof_p = 2 * nn + np.column_stack([n_bl, n_br, n_tr, n_tl])
    ndof = 3 * nn

    fluid_flat = global_fluid.reshape(-1, order="F")
    zeta = np.where(fluid_flat == 0, zeta_solid, 0.0)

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

    mask_K = iK <= jK
    mask_P = iP <= jP
    rows = np.concatenate([iK[mask_K], iB, iP[mask_P]])
    cols = np.concatenate([jK[mask_K], jB, jP[mask_P]])
    vals = np.concatenate([valK[mask_K], valB, valP[mask_P]])

    xs = np.linspace(0.0, lx, nx + 1)
    ys = np.linspace(0.0, ly, ny + 1)
    X_node, Y_node = np.meshgrid(xs, ys)
    x_flat = X_node.reshape(-1, order="F")
    y_flat = Y_node.reshape(-1, order="F")

    tol = 1e-9
    left = np.abs(x_flat) < tol
    right = np.abs(x_flat - lx) < tol
    bottom = np.abs(y_flat) < tol
    top = np.abs(y_flat - ly) < tol
    b_nodes = np.where(left | right | bottom | top)[0]

    fixed_dofs = np.unique(np.concatenate([2 * b_nodes, 2 * b_nodes + 1, np.array([2 * nn], dtype=np.int64)]))
    dir_BC = np.zeros(ndof, dtype=np.float64)
    # Diffuser BCs: left inlet parabolic [0, ly] vmax=1, right outlet parabolic [ly/3, 2*ly/3] vmax=3
    m_in = left
    y_in = y_flat[m_in]
    dir_BC[2 * np.where(m_in)[0]] = char_vel * y_in * (ly - y_in) / (0.5 * ly) ** 2
    m_out = right & (y_flat >= ly / 3.0 - tol) & (y_flat <= 2.0 * ly / 3.0 + tol)
    y_out = y_flat[m_out]
    dir_BC[2 * np.where(m_out)[0]] = 3.0 * char_vel * (y_out - ly / 3.0) * (2.0 * ly / 3.0 - y_out) / (ly / 6.0) ** 2

    pen = 1e15
    rows_all = np.concatenate([rows, fixed_dofs])
    cols_all = np.concatenate([cols, fixed_dofs])
    vals_all = np.concatenate([vals, np.full(len(fixed_dofs), pen, dtype=np.float64)])
    A = sp.coo_matrix((vals_all, (rows_all, cols_all)), shape=(ndof, ndof)).tocsr()
    rhs = np.ascontiguousarray(dir_BC * pen, dtype=np.float64)

    solver = PyPardisoSolver(mtype=-2)
    sol = solver.solve(A, rhs)
    solver.free_memory(everything=True)

    # Exact full-scale viscous + Brinkman dissipated power: J_fs = 0.5 * sum_e u_e^T (ke + zeta_e ke_brink) u_e
    u_e = sol[edof_v]  # (nel, 8)
    e_visc = np.einsum("ei,ij,ej->e", u_e, ke, u_e)
    e_brink = zeta * np.einsum("ei,ij,ej->e", u_e, ke_brink, u_e)
    J_fullscale = float(0.5 * np.sum(e_visc + e_brink))
    J_visc_only = float(0.5 * np.sum(e_visc))

    ux = sol[0 : 2 * nn : 2].reshape((ny + 1, nx + 1), order="F")
    uy = sol[1 : 2 * nn : 2].reshape((ny + 1, nx + 1), order="F")
    U_mag = np.sqrt(ux**2 + uy**2)

    return {
        "U_mag": U_mag,
        "ux": ux,
        "uy": uy,
        "fluid_mask": global_fluid,
        "nx": nx,
        "ny": ny,
        "max_velocity": float(U_mag.max()),
        "interior_max_velocity": float(U_mag[:, :-2].max()),
        "J_fullscale": J_fullscale,
        "J_visc_only": J_visc_only,
        "raster_fluid_vf": float(np.mean(global_fluid)),
        "solve_sec": float(time.time() - t0),
    }


def build_physical_polygons(centers_xy: np.ndarray, sp6: np.ndarray, theta: np.ndarray, shape_scale_phys: float, lx: float = 2.0, ly: float = 2.0):
    """Build exact physical polygons clipped to [0, lx] x [0, ly] and return (polys, true_Gamma, true_fluid_vf)."""
    dom = shapely.geometry.box(0.0, 0.0, lx, ly)
    mstr = ss.SuperShapes.from_6params(sp6)
    base_polys, _ = ss.super_shape_to_shapely_polygon(mstr, shape_rotation_rad=theta, prune_out_intersecting_shapes=False)
    phys_polys = []
    tot_area = 0.0
    tot_perim = 0.0
    for i, (cx, cy) in enumerate(centers_xy):
        p = shp_scale(base_polys[i], xfact=shape_scale_phys, yfact=shape_scale_phys, origin=(0.0, 0.0))
        p = shp_translate(p, xoff=cx, yoff=cy)
        p = p.intersection(dom)
        if not p.is_empty:
            phys_polys.append(p)
            tot_area += p.area
            tot_perim += p.length
    return phys_polys, float(tot_perim), float(1.0 - tot_area / (lx * ly))


def compute_velocity_l2_mismatch(U_fs: np.ndarray, U_hom: np.ndarray) -> float:
    """Compare homogenized Q2-Q1 nodal |u| (31x31) against block-averaged full-scale |u| (301x301)."""
    # Interpolate U_hom onto 301x301 via bilinear scipy RegularGridInterpolator
    from scipy.interpolate import RegularGridInterpolator
    ny_h, nx_h = U_hom.shape
    ny_f, nx_f = U_fs.shape
    interp = RegularGridInterpolator(
        (np.linspace(0, 2, ny_h), np.linspace(0, 2, nx_h)), U_hom, method="linear"
    )
    Y, X = np.meshgrid(np.linspace(0, 2, ny_f), np.linspace(0, 2, nx_f), indexing="ij")
    U_hom_up = interp(np.column_stack([Y.ravel(), X.ravel()])).reshape(U_fs.shape)
    return float(100.0 * np.linalg.norm(U_fs - U_hom_up) / max(np.linalg.norm(U_fs), 1e-12))


def main():
    t0 = time.time()
    data_dir = os.path.join(REPO_ROOT, "data")
    res_dir = os.path.join(REPO_ROOT, "results")
    fig_dir = os.path.join(REPO_ROOT, "figures")

    df_mesh = Q2Q1Mesh(15, 15, BoundingBox(0.0, 0.0, 2.0, 2.0))
    df_solver = FastFluidSolver(df_mesh, FluidProblem.DIFFUSER, char_vel=1.0, viscosity=1.0)
    dx_sq = 2.0 / 15.0

    # Load saved hexagonal designs from Step 15
    hex_designs = torch.load(os.path.join(data_dir, "hex_diffuser_designs.pt"), weights_only=False)

    # Also regenerate (or load cached) Square smooth_low_m Gamma=60 & Gamma=80 reference designs (same FRESH_SEED=2026!)
    sq_cache_path = os.path.join(data_dir, "square_diffuser_designs_seed2026.pt")
    if os.path.exists(sq_cache_path):
        print("=== Loading Cached Square smooth_low_m Reference Designs (seed=2026) ===", flush=True)
        sq_runs = torch.load(sq_cache_path, weights_only=False)
    else:
        print("=== Regenerating Square smooth_low_m Reference Designs (G=80 -> G=60, seed=2026) ===", flush=True)
        sq_ens = load_geom_resnet(os.path.join(data_dir, "geom_resnet_v2_al_final.pt"))
        sq_runs = {}
        prev_sd = None
        for idx_t, tgt in enumerate([80.0, 75.0, 70.0, 65.0, 60.0]):
            r = run_direct_geom_optimization(df_solver, sq_ens, DirectOptConfig(
                mode="smooth_low_m", lattice_mode="square", num_epochs=261,
                lr=5e-3 if idx_t == 0 else 2.5e-3,
                alpha0=2.0 if idx_t == 0 else 3.0,
                del_alpha=0.80 if idx_t == 0 else 0.45,
                constraint_type=ConstraintType.PERIMETER, desired_perimeter=tgt,
                sym_x_axis=True, sym_y_axis=False, max_radius=750.0, min_radius=15.0,
                snapshot_epochs=[260], re_init_j0_epoch=20 if idx_t == 0 else None,
                print_every=260, nn_seed=2026, init_state_dict=prev_sd,
            ))
            prev_sd = r["state_dict"]
            sq_runs[tgt] = r
        torch.save({60.0: {"final": sq_runs[60.0]["final"]}, 80.0: {"final": sq_runs[80.0]["final"]}}, sq_cache_path)

    # Evaluate ALL 5 paradigms at BOTH Gamma=60 and Gamma=80 on TRUE 300x300 Explicit Stokes!
    paradigms = [
        ("square", "Square Cartesian (inline)"),
        ("hex_local_eq_area", "Hex-Local Eq-Area (staggered)"),
        ("hex_global_eq_area", "Hex-Global Eq-Area (SPD staggered)"),
        ("hex_local_eq_pitch", "Hex-Local Eq-Pitch (dense staggered)"),
        ("hex_global_eq_pitch", "Hex-Global Eq-Pitch (SPD dense)"),
    ]

    out_summary = {}
    plot_cache = {}

    for tgt in [60.0, 80.0]:
        print(f"\n=== 300x300 Full-Scale Explicit Stokes Comparison at Target Gamma = {int(tgt)} ===", flush=True)
        out_summary[f"gamma{int(tgt)}"] = {}
        for lmode, label in paradigms:
            if lmode == "square":
                fstate = sq_runs[tgt]["final"]
                centers = df_mesh.elem_centers
                sp6_c = fstate["shape_params_6"]
                th_c = fstate["theta"]
                sc_phys = 0.5 * dx_sq
                J_hom = float(fstate["dissipated_power"])
                G_hom = float(fstate["contact_area"])
                S_hom = torch.tensor(fstate["S"], dtype=torch.float64)
            else:
                rec = hex_designs[f"{lmode}__smooth_low_m__G{int(tgt)}"]
                fstate = rec["final"]
                is_ep = lmode.endswith("eq_pitch")
                pitch = dx_sq if is_ep else dx_sq * float(np.sqrt(2.0 / np.sqrt(3.0)))
                sc_phys = (0.5 * dx_sq * float(np.sqrt(np.sqrt(3.0) / 2.0))) if is_ep else (0.5 * dx_sq)
                centers = generate_hex_lattice_centers(2.0, 2.0, pitch=pitch, margin_frac=0.32)
                cfg_tmp = DirectOptConfig(**rec["cfg_dict"])
                sp6_c, th_c = evaluate_direct_shape_net_at_points(rec["state_dict"], df_mesh, cfg_tmp, centers)
                J_hom = float(rec["audit"]["true_J"])
                G_hom = float(rec["audit"]["true_Gamma"])
                S_hom = torch.tensor(fstate["S"], dtype=torch.float64)

            polys_phys, G_fs, vf_fs = build_physical_polygons(centers, sp6_c, th_c, sc_phys, lx=2.0, ly=2.0)
            fs = solve_explicit_diffuser_stokes_from_polygons(polys_phys, nx=300, ny=300, lx=2.0, ly=2.0)
            _, _, U_hom = df_solver.get_nodal_velocity_magnitude(S_hom)
            vel_l2_pct = compute_velocity_l2_mismatch(fs["U_mag"], U_hom)
            J_gap_pct = float(100.0 * abs(J_hom - fs["J_fullscale"]) / max(fs["J_fullscale"], 1e-12))

            row = {
                "label": label,
                "num_pillars": int(len(centers)),
                "homog_J": J_hom,
                "fullscale_J": fs["J_fullscale"],
                "fullscale_J_visc_only": fs["J_visc_only"],
                "homog_vs_fullscale_J_err_pct": J_gap_pct,
                "homog_Gamma": G_hom,
                "fullscale_Gamma": G_fs,
                "fullscale_fluid_vf": vf_fs,
                "raster_fluid_vf": fs["raster_fluid_vf"],
                "fullscale_max_vel": fs["max_velocity"],
                "fullscale_interior_max_vel": fs["interior_max_velocity"],
                "vel_field_l2_err_pct": vel_l2_pct,
                "solve_sec": fs["solve_sec"],
            }
            out_summary[f"gamma{int(tgt)}"][lmode] = row
            plot_cache[(int(tgt), lmode)] = (fs, U_hom, row)
            print(f"  [{lmode:20s}] pillars={len(centers):3d} | G_fs={G_fs:5.1f} (hom {G_hom:5.1f}) | "
                  f"J_fs={fs['J_fullscale']:6.2f} vs J_hom={J_hom:6.2f} (gap={J_gap_pct:5.2f}%) | "
                  f"max|u|={fs['max_velocity']:.2f} | vel_L2={vel_l2_pct:.2f}% ({fs['solve_sec']:.1f}s)", flush=True)

    df_solver.close()
    out_summary["total_sec"] = float(time.time() - t0)
    with open(os.path.join(res_dir, "hex_fullscale_stokes_summary.json"), "w") as f:
        json.dump(out_summary, f, indent=2)

    # =========================================================================
    # FIGURE: 2x5 Ground-Truth 300x300 Explicit Stokes Comparison (Gamma=60 & Gamma=80)
    # =========================================================================
    fig, axes = plt.subplots(2, 5, figsize=(21.5, 9.6), dpi=200)
    for r_i, tgt in enumerate([60, 80]):
        for c_i, (lmode, short_lbl) in enumerate([
            ("square", "Square (Inline)"),
            ("hex_local_eq_area", "Hex-Local Eq-Area"),
            ("hex_global_eq_area", "Hex-Global Eq-Area (SPD)"),
            ("hex_local_eq_pitch", "Hex-Local Eq-Pitch"),
            ("hex_global_eq_pitch", "Hex-Global Eq-Pitch (SPD)"),
        ]):
            ax = axes[r_i, c_i]
            fs, U_hom, row = plot_cache[(tgt, lmode)]
            vmax = 3.8 if tgt == 80 else 3.2
            im = ax.imshow(fs["U_mag"], origin="lower", extent=[0, 2, 0, 2], cmap="jet", vmin=0.0, vmax=vmax, interpolation="bilinear")
            ax.contour(np.linspace(0, 2, fs["nx"]), np.linspace(0, 2, fs["ny"]), fs["fluid_mask"],
                       levels=[0.5], colors="white", linewidths=0.42, alpha=0.88)
            ax.set_title(
                f"{short_lbl} (Tgt $\\Gamma$={tgt})\n"
                f"Explicit $J_{{fs}}$={row['fullscale_J']:.1f} | Hom $J$={row['homog_J']:.2f} | max|u|={row['fullscale_max_vel']:.2f}\n"
                f"$\\Gamma_{{fs}}$={row['fullscale_Gamma']:.1f} ({row['num_pillars']} pillars) | |u| L2={row['vel_field_l2_err_pct']:.1f}%",
                fontsize=8.3, fontweight="bold", pad=6,
            )
            ax.set_xticks([]); ax.set_yticks([])
            if c_i == 4:
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="|u|")

    fig.suptitle(
        "Ground-Truth 300×300 Full-Scale Explicit Stokes Verification: Square Inline vs Staggered Hexagonal Lattices (smooth_low_m)\n"
        "(Note: Explicit $J_{fs}$ solves finite-scale $\\varepsilon=2/15$ obstacles, whereas Hom $J$ follows TOMAS unit-cell scaling $\\varepsilon=1$)",
        fontsize=12.0, fontweight="bold", y=0.98,
    )
    fig.subplots_adjust(top=0.87, bottom=0.03, left=0.02, right=0.96, hspace=0.38, wspace=0.14)
    fig.savefig(os.path.join(fig_dir, "fig_hex_fullscale_stokes_comparison.png"), dpi=200)
    plt.close(fig)
    print(f"\n=== Step 16 Complete in {time.time() - t0:.1f}s! ===", flush=True)


if __name__ == "__main__":
    main()
