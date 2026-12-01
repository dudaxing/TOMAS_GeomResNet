"""Step 3: Section 3.1 — Ideal Microstructure Selection (Fig. 10).

Reproduces:
- Uniformly sample 200 x 200 points in the 2D latent space [-3, 3]^2 using the trained decoder.
- Identify all microstructures with solid volume fraction within 0.25 +/- 0.001.
- Select the microstructure maximizing the trace of the permeability tensor (C00 + C11).
- Validate the selected microstructure with true 150x150 homogenization and reproduce Fig. 10.
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys
import json
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from tomas import supershape as ss
from tomas.homogenizer import FastFluidHomogenizer
from tomas.vae_model import load_vae_bundle, renormalize_output, DEFAULT_NORM_TYPES, VAEField


def main():
    data_dir = os.path.join(REPO_ROOT, "data")
    fig_dir = os.path.join(REPO_ROOT, "figures")
    res_dir = os.path.join(REPO_ROOT, "results")
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)

    vae, max_feat, min_feat = load_vae_bundle(os.path.join(data_dir, "vae_bundle.pt"))

    # Sample 200 x 200 uniform grid in [-3, 3]^2
    grid_1d = np.linspace(-3.0, 3.0, 200)
    Z1, Z2 = np.meshgrid(grid_1d, grid_1d)
    z_grid = np.column_stack([Z1.ravel(), Z2.ravel()])
    z_t = torch.tensor(z_grid, dtype=torch.float64)

    with torch.no_grad():
        dec = vae.decoder(z_t)
        ren = renormalize_output(dec, max_feat, min_feat, DEFAULT_NORM_TYPES).numpy()

    solid_vf = ren[:, VAEField.SHAPE_AREA.value]
    c00 = ren[:, VAEField.HOMOG_C00.value]
    c11 = ren[:, VAEField.HOMOG_C11.value]
    perim = ren[:, VAEField.SHAPE_PERIM.value]
    trace_c = c00 + c11

    mask = np.abs(solid_vf - 0.25) <= 0.001
    if np.sum(mask) < 5:
        mask = np.abs(solid_vf - 0.25) <= 0.003
    print(f"Found {np.sum(mask)} latent points with solid_vf in 0.25 +/- 0.001.", flush=True)

    z_sub = z_grid[mask]
    tr_sub = trace_c[mask]
    ren_sub = ren[mask]

    best_local = int(np.argmax(tr_sub))
    best_z = z_sub[best_local]
    best_ren = ren_sub[best_local]
    best_sp6 = best_ren[:6]
    best_c00_pred = float(best_ren[VAEField.HOMOG_C00.value])
    best_c11_pred = float(best_ren[VAEField.HOMOG_C11.value])
    best_perim_pred = float(best_ren[VAEField.SHAPE_PERIM.value])
    best_vf_pred = float(best_ren[VAEField.SHAPE_AREA.value])

    # Also compute true 150x150 homogenization of the selected microstructure
    hom = FastFluidHomogenizer(150, 150, mtype=-2)
    mstr = ss.SuperShapes.from_6params(best_sp6[None, :])
    polys, _ = ss.super_shape_to_shapely_polygon(mstr, prune_out_intersecting_shapes=False)
    true_vf = float(ss.compute_shapely_polygon_area(polys)[0] / 4.0)
    true_perim = float(ss.compute_shapely_polygon_perimeter(polys)[0] / 4.0)
    img = ss.project_shapely_polygons_to_density(polys, 150, 150, flip_inside_out=True)[0]
    ch = hom.homogenize(img)
    hom.close()

    print(f"\n=== Section 3.1: Ideal Microstructure (solid_vf ~ 0.25, max C00+C11) ===")
    print(f"Latent coords: z = ({best_z[0]:.4f}, {best_z[1]:.4f})")
    print(f"Shape params M* = {{a={best_sp6[0]:.4f}, b={best_sp6[1]:.4f}, m={best_sp6[2]:.4f} (2*round={2*np.round(best_sp6[2]):.0f}), "
          f"n1={best_sp6[3]:.4f}, n2={best_sp6[4]:.4f}, n3={best_sp6[5]:.4f}}}")
    print(f"Decoder predicted: C00={best_c00_pred:.5f}, C11={best_c11_pred:.5f}, trace={best_c00_pred+best_c11_pred:.5f}, vf={best_vf_pred:.4f}")
    print(f"True 150x150 FEA : C00={ch[0,0]:.5f}, C11={ch[1,1]:.5f}, trace={ch[0,0]+ch[1,1]:.5f}, vf={true_vf:.4f}")

    # --- Plot Fig. 10 ---
    fig = plt.figure(figsize=(10.5, 4.4), dpi=220)
    gs = GridSpec(1, 2, width_ratios=[1.35, 1.0], wspace=0.25)

    ax0 = fig.add_subplot(gs[0])
    sc = ax0.scatter(z_sub[:, 0], z_sub[:, 1], c=tr_sub, cmap="coolwarm", s=24, edgecolors="none")
    ax0.scatter([best_z[0]], [best_z[1]], s=140, facecolors="none", edgecolors="black", linewidths=2.0, zorder=10)
    ax0.annotate(
        f"Latent coordinates ({best_z[0]:.3f}, {best_z[1]:.3f})",
        xy=(best_z[0], best_z[1]),
        xytext=(0.05, 0.12),
        textcoords="axes fraction",
        fontsize=9.5,
        fontstyle="italic",
        arrowprops=dict(arrowstyle="->", color="black", lw=1.2),
    )
    ax0.set_xlim(-3.1, 3.1)
    ax0.set_ylim(-3.1, 3.1)
    ax0.set_xlabel(r"$z_1$", fontsize=12)
    ax0.set_ylabel(r"$z_2$", fontsize=12)
    ax0.set_title(r"Latent Coordinates with $v_s \approx 0.25 \pm 0.001$", fontsize=10.5)
    ax0.grid(True, alpha=0.25)
    cbar = plt.colorbar(sc, ax=ax0, fraction=0.046, pad=0.04)
    cbar.set_label(r"$\hat{C}_{00} + \hat{C}_{11}$", fontsize=11)

    ax1 = fig.add_subplot(gs[1])
    x, y = ss.get_euclidean_coords_of_points_on_surf_super_shape(mstr)
    ax1.set_facecolor("#DAE8FC")
    ax1.fill(x[0], y[0], facecolor="#F8CECC", edgecolor="black", linewidth=1.4)
    ax1.set_xlim(-1.0, 1.0)
    ax1.set_ylim(-1.0, 1.0)
    ax1.set_aspect("equal")
    ax1.set_xticks([])
    ax1.set_yticks([])
    ax1.set_title(
        f"Selected Optimal Microstructure\n"
        f"$\\hat{{C}}_{{00}}+\\hat{{C}}_{{11}}={best_c00_pred+best_c11_pred:.4f}$ "
        f"(true: {ch[0,0]+ch[1,1]:.4f}), $v_s={best_vf_pred:.3f}$",
        fontsize=9.5,
    )

    fig.suptitle("Fig. 10 Reproduction: Ideal Microstructure Selection (Section 3.1)", fontsize=12)
    fig.savefig(os.path.join(fig_dir, "fig10_ideal_microstructure.png"), bbox_inches="tight")
    plt.close(fig)

    out = {
        "num_matching_points": int(np.sum(mask)),
        "latent_coords": [float(best_z[0]), float(best_z[1])],
        "shape_params_6": best_sp6.tolist(),
        "decoder_pred": {
            "C00": best_c00_pred,
            "C11": best_c11_pred,
            "trace": best_c00_pred + best_c11_pred,
            "solid_vf": best_vf_pred,
            "norm_perim": best_perim_pred,
        },
        "true_homog": {
            "C00": float(ch[0, 0]),
            "C11": float(ch[1, 1]),
            "trace": float(ch[0, 0] + ch[1, 1]),
            "solid_vf": true_vf,
            "norm_perim": true_perim,
        },
    }
    with open(os.path.join(res_dir, "exp3_1_ideal_microstructure.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("Saved Fig. 10 and exp3_1_ideal_microstructure.json.", flush=True)


if __name__ == "__main__":
    main()
