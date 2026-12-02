"""Step 1: Offline Microstructure Dataset Generation & Numerical Homogenization (Algorithm 1).

Reproduces:
- Section 2.3: 7000 random super-shapes on 150x150 mesh with periodic Stokes homogenization
  (Brinkman penalization: 0 for fluid, 1e6 for solid).
- Figs. 2, 3, 4: Super-shape gallery, fish orientations, and Shapely density projection.
- Records exact wall-clock timing for Section 3.6 computational cost analysis.
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys
import time
import json
import numpy as np
import scipy.io as sio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from tomas import supershape as ss
from tomas.homogenizer import homogenize_batch_parallel


def plot_fig2_3_4(fig_dir: str):
    """Reproduce Figs. 2, 3, and 4 from Padhy et al. (2024)."""
    # --- Fig. 2: Variety of super-shapes varying each parameter ---
    base = dict(a=0.5, b=0.5, m=3.0, n1=6.0, n2=6.0, n3=6.0)  # m_eff = 2*round(3) = 6
    variants = [
        ("Base\na=0.5,b=0.5,m=6,n=6", base),
        ("a = 0.2", {**base, "a": 0.2}),
        ("a = 0.6", {**base, "a": 0.6}),
        ("b = 0.2", {**base, "b": 0.2}),
        ("b = 0.6", {**base, "b": 0.6}),
        ("m = 2", {**base, "m": 1.0}),
        ("m = 10", {**base, "m": 5.0}),
        ("n1 = 2", {**base, "n1": 2.0}),
        ("n1 = 10", {**base, "n1": 10.0}),
        ("n2 = 2", {**base, "n2": 2.0}),
        ("n2 = 10", {**base, "n2": 10.0}),
        ("n3 = 2", {**base, "n3": 2.0}),
        ("n3 = 10", {**base, "n3": 10.0}),
    ]
    fig, axes = plt.subplots(2, 7, figsize=(14, 4.2), dpi=200)
    axes = axes.flatten()
    for idx, (title, p) in enumerate(variants):
        ax = axes[idx]
        s = ss.SuperShapes.from_6params(np.array([[p["a"], p["b"], p["m"], p["n1"], p["n2"], p["n3"]]]))
        x, y = ss.get_euclidean_coords_of_points_on_surf_super_shape(s)
        ax.set_facecolor("#DAE8FC")
        ax.fill(x[0], y[0], facecolor="#F8CECC", edgecolor="black", linewidth=0.8)
        ax.set_xlim(-1, 1)
        ax.set_ylim(-1, 1)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title, fontsize=8)
    axes[-1].axis("off")
    fig.suptitle("Fig. 2 Reproduction: Variety of Super-Shape Microstructures", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig02_supershape_gallery.png"), bbox_inches="tight")
    plt.close(fig)

    # --- Fig. 3: Fish-shaped microstructure oriented at various angles ---
    fish = ss.SuperShapes.from_6params(np.array([[0.5, 0.5, 1.0, 0.6, 0.6, 0.6]]))  # m_eff = 2
    angles = [(0.0, r"$\theta = 0$"), (np.pi / 4.0, r"$\theta = \pi/4$"), (np.pi / 2.0, r"$\theta = \pi/2$")]
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.2), dpi=200)
    for ax, (ang, lbl) in zip(axes, angles):
        x, y = ss.get_euclidean_coords_of_points_on_surf_super_shape(fish, np.array([ang]))
        ax.set_facecolor("#DAE8FC")
        ax.fill(x[0], y[0], facecolor="#F8CECC", edgecolor="black", linewidth=1.0)
        ax.set_xlim(-1, 1)
        ax.set_ylim(-1, 1)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(lbl, fontsize=10)
    fig.suptitle("Fig. 3 Reproduction: Fish-Shaped Microstructure at Various Orientations", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig03_fish_orientations.png"), bbox_inches="tight")
    plt.close(fig)

    # --- Fig. 4: Super-shape boundary, discretized points, and Shapely density field ---
    s4 = ss.SuperShapes.from_6params(np.array([[0.5, 0.5, 3.0, 6.0, 6.0, 6.0]]))
    x4, y4 = ss.get_euclidean_coords_of_points_on_surf_super_shape(s4, num_div=300)
    x4_pts, y4_pts = ss.get_euclidean_coords_of_points_on_surf_super_shape(s4, num_div=40)
    polys4, _ = ss.super_shape_to_shapely_polygon(s4, prune_out_intersecting_shapes=False)
    dens4 = ss.project_shapely_polygons_to_density(polys4, 150, 150, flip_inside_out=True)[0]
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 3.2), dpi=200)
    axes[0].set_facecolor("#DAE8FC")
    axes[0].fill(x4[0], y4[0], facecolor="#F8CECC", edgecolor="black", linewidth=1.0)
    axes[0].set_title("(a) Super-shape")
    axes[1].set_facecolor("#DAE8FC")
    axes[1].fill(x4[0], y4[0], facecolor="#F8CECC", edgecolor="none")
    axes[1].scatter(x4_pts[0], y4_pts[0], s=8, c="navy", zorder=3)
    axes[1].set_title("(b) Discretized boundary")
    axes[2].imshow(dens4.T, origin="lower", extent=[-1, 1, -1, 1], cmap="coolwarm_r")
    axes[2].set_title("(c) Density field (150x150)")
    for ax in axes:
        ax.set_xlim(-1, 1)
        ax.set_ylim(-1, 1)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Fig. 4 Reproduction: Super-Shape Density Field Generation via Shapely", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig04_shapely_density.png"), bbox_inches="tight")
    plt.close(fig)


def main():
    data_dir = os.path.join(REPO_ROOT, "data")
    fig_dir = os.path.join(REPO_ROOT, "figures")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    plot_fig2_3_4(fig_dir)
    print("Saved Figs. 2, 3, 4.", flush=True)

    out_npz = os.path.join(data_dir, "dataset_7000.npz")
    if os.path.exists(out_npz):
        print(f"Dataset already exists at {out_npz}, skipping generation.", flush=True)
        return

    num_samples = 7000
    nelx, nely = 150, 150
    seed = 27
    extents = ss.default_shape_extents()

    t_start = time.time()
    print(f"Generating {num_samples} random super-shapes (seed={seed})...", flush=True)
    raw_shapes = ss.generate_random_super_shapes(num_samples, extents, seed=seed)
    polygons, pruned_shapes = ss.super_shape_to_shapely_polygon(
        raw_shapes, prune_out_intersecting_shapes=True, num_div=300
    )
    n_valid = len(polygons)
    print(f"Valid non-intersecting super-shapes: {n_valid}/{num_samples}", flush=True)

    t_proj0 = time.time()
    print(f"Projecting {n_valid} polygons onto {nelx}x{nely} grid...", flush=True)
    shape_density = ss.project_shapely_polygons_to_density(polygons, nelx, nely, flip_inside_out=True)
    t_proj1 = time.time()
    print(f"Shapely projection finished in {t_proj1 - t_proj0:.2f} s.", flush=True)

    shape_perim = ss.compute_shapely_polygon_perimeter(polygons)
    shape_area = ss.compute_shapely_polygon_area(polygons)
    norm_area = shape_area / (raw_shapes.domain_length_x * raw_shapes.domain_length_y)  # / 4.0 -> solid vf in [0,1]
    norm_perim = shape_perim / (raw_shapes.domain_length_x + raw_shapes.domain_length_y)  # / 4.0 (unit-cell perim = 2 * norm_perim)

    # Filter out any degenerate zero-area or zero-perim shapes if any exist
    valid_mask = (norm_area > 1e-6) & (norm_perim > 1e-6)
    if not np.all(valid_mask):
        print(f"Filtering {np.sum(~valid_mask)} degenerate shapes (area<=1e-6 or perim<=1e-6).", flush=True)
        shape_density = shape_density[valid_mask]
        norm_area = norm_area[valid_mask]
        norm_perim = norm_perim[valid_mask]
        shape_params_8 = pruned_shapes.to_stacked_array()[valid_mask]
    else:
        shape_params_8 = pruned_shapes.to_stacked_array()

    n_final = shape_density.shape[0]
    print(f"Running parallel MKL PARDISO homogenization for {n_final} microstructures...", flush=True)
    t_hom0 = time.time()
    last_print = [0]

    def on_progress(done, total):
        if done - last_print[0] >= 500 or done == total:
            elapsed = time.time() - t_hom0
            rate = done / max(elapsed, 1e-6)
            eta = (total - done) / max(rate, 1e-6)
            print(
                f"  Homogenized {done:4d}/{total} ({100.0*done/total:5.1f}%) | "
                f"elapsed={elapsed:6.1f}s | rate={rate:5.1f}/s | ETA={eta:5.1f}s",
                flush=True,
            )
            last_print[0] = done

    c00, c11, c01, c10 = homogenize_batch_parallel(
        shape_density,
        nelx=nelx,
        nely=nely,
        num_workers=16,
        threads_per_worker=1,
        mtype=-2,
        chunk_size=50,
        progress_callback=on_progress,
    )
    t_hom1 = time.time()
    total_time = t_hom1 - t_start

    print(f"Homogenization completed in {t_hom1 - t_hom0:.2f} s (total data gen: {total_time:.2f} s).", flush=True)
    print(f"  solid_vf range:   [{norm_area.min():.5f}, {norm_area.max():.5f}]")
    print(f"  norm_perim range: [{norm_perim.min():.5f}, {norm_perim.max():.5f}]")
    print(f"  C00 range:        [{c00.min():.4e}, {c00.max():.4e}]")
    print(f"  C11 range:        [{c11.min():.4e}, {c11.max():.4e}]")
    print(f"  max |C01|/C00:    {np.max(np.abs(c01) / np.maximum(c00, 1e-12)):.3e}")

    # Save compressed npz (without huge binary images to keep file tiny, plus separate images if needed)
    np.savez_compressed(
        out_npz,
        shape_params=shape_params_8[:, :6],
        shape_params_8=shape_params_8,
        c00=c00,
        c11=c11,
        c01=c01,
        c10=c10,
        norm_area=norm_area,
        norm_perim=norm_perim,
        nelx=nelx,
        nely=nely,
        seed=seed,
    )

    # Also save MATLAB-compatible .mat files
    sio.savemat(os.path.join(data_dir, "mstr_shape_parameters_1.mat"), {"mstr_shape_parameters": shape_params_8})
    sio.savemat(os.path.join(data_dir, "mstr_area_1.mat"), {"mstr_area": norm_area.reshape(-1, 1)})
    sio.savemat(os.path.join(data_dir, "mstr_perim_1.mat"), {"mstr_perim": norm_perim.reshape(-1, 1)})
    sio.savemat(
        os.path.join(data_dir, "homogen_data_1.mat"),
        {"mstr": np.arange(1, n_final + 1).reshape(-1, 1), "c00": c00.reshape(-1, 1),
         "c11": c11.reshape(-1, 1), "c01": c01.reshape(-1, 1), "c10": c10.reshape(-1, 1)},
    )

    timing = {
        "num_samples": int(n_final),
        "shapely_projection_sec": float(t_proj1 - t_proj0),
        "homogenization_sec": float(t_hom1 - t_hom0),
        "total_datagen_sec": float(total_time),
        "sec_per_homogenization_effective": float((t_hom1 - t_hom0) / n_final),
        "num_workers": 16,
    }
    with open(os.path.join(data_dir, "timing_datagen.json"), "w") as f:
        json.dump(timing, f, indent=2)
    print(f"Saved dataset and timing to {data_dir}.", flush=True)


if __name__ == "__main__":
    main()
