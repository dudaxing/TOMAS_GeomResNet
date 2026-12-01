"""Publication-quality plotting helpers matching Padhy et al. (2024) style."""

from typing import Optional, Tuple, List
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.collections import PolyCollection

from . import supershape as ss


FLUID_BLUE = "#DAE8FC"
SOLID_PINK = "#F8CECC"


def draw_multiscale_design_on_ax(
    ax: plt.Axes,
    shape_params_6: np.ndarray,
    theta: np.ndarray,
    nelx: int,
    nely: int,
    solid_vf_per_elem: Optional[np.ndarray] = None,
    min_vf_threshold: float = 0.0,
    solid_color: str = SOLID_PINK,
    fluid_color: str = FLUID_BLUE,
    edge_color: str = "black",
    linewidth: float = 0.25,
    num_div: int = 120,
    border_lw: float = 1.0,
):
    """Fast vectorized rendering of all nelx*nely super-shape microstructures on an axes.

    Element ordering matches Q2Q1Mesh: el = ely + elx * nely (x outer, y inner).
    """
    mstr = ss.SuperShapes.from_6params(shape_params_6)
    x, y = ss.get_euclidean_coords_of_points_on_surf_super_shape(mstr, theta, num_div=num_div)

    ax.set_facecolor(fluid_color)
    polys = []
    ctr = 0
    for elx in range(nelx):
        dx = 2.0 * elx + 1.0
        bb_xmin, bb_xmax = 2.0 * elx, 2.0 * elx + 2.0
        for ely in range(nely):
            if solid_vf_per_elem is not None and solid_vf_per_elem[ctr] < min_vf_threshold:
                ctr += 1
                continue
            dy = 2.0 * ely + 1.0
            bb_ymin, bb_ymax = 2.0 * ely, 2.0 * ely + 2.0
            xc = np.clip(x[ctr] + dx, bb_xmin, bb_xmax)
            yc = np.clip(y[ctr] + dy, bb_ymin, bb_ymax)
            polys.append(np.column_stack((xc, yc)))
            ctr += 1

    if polys:
        pc = PolyCollection(polys, facecolors=solid_color, edgecolors=edge_color, linewidths=linewidth)
        ax.add_collection(pc)

    ax.plot([0, 2 * nelx, 2 * nelx, 0, 0], [0, 0, 2 * nely, 2 * nely, 0], "k-", linewidth=border_lw)
    ax.set_xlim(0, 2 * nelx)
    ax.set_ylim(0, 2 * nely)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def draw_zoom_inset(
    ax_main: plt.Axes,
    ax_zoom: plt.Axes,
    shape_params_6: np.ndarray,
    theta: np.ndarray,
    nelx: int,
    nely: int,
    x_cell_range: Tuple[int, int],
    y_cell_range: Tuple[int, int],
    box_color: str = "red",
    linewidth: float = 0.6,
):
    """Draw a red rectangle on ax_main and zoomed microstructures on ax_zoom."""
    x0, x1 = x_cell_range
    y0, y1 = y_cell_range
    rect = Rectangle(
        (2 * x0, 2 * y0),
        2 * (x1 - x0),
        2 * (y1 - y0),
        linewidth=1.5,
        edgecolor=box_color,
        facecolor="none",
        zorder=10,
    )
    ax_main.add_patch(rect)

    # Extract subset
    sub_idx = []
    for elx in range(x0, x1):
        for ely in range(y0, y1):
            sub_idx.append(ely + elx * nely)
    sub_idx = np.array(sub_idx, dtype=np.int64)
    draw_multiscale_design_on_ax(
        ax_zoom,
        shape_params_6[sub_idx],
        theta[sub_idx],
        nelx=x1 - x0,
        nely=y1 - y0,
        linewidth=linewidth,
        border_lw=1.8,
    )
    for spine in ax_zoom.spines.values():
        spine.set_edgecolor(box_color)
        spine.set_linewidth(1.8)


def generate_hex_lattice_centers(
    lx_dom: float,
    ly_dom: float,
    pitch: float,
    margin_frac: float = 0.25,
    centered: bool = False,
    boundary_clip: bool = False,
    io_margin_frac: float = -0.45,
) -> np.ndarray:
    """Generate staggered equilateral hexagonal lattice cell centers inside [0, lx_dom] x [0, ly_dom].

    Row spacing dy_row = (sqrt(3)/2) * pitch; odd rows shift horizontally by +0.5 * pitch.
    When centered=True, rows and columns are centered symmetrically about (lx_dom/2, ly_dom/2)
    so mirror-symmetric domains (e.g. Diffuser) preserve exact y-symmetry and area density.
    When boundary_clip=True, generates the full periodic bounding-box tiling (including wall-clipped
    boundary half-pillars) so the clipped explicit domain matches exact continuous hexagonal area &
    wetted-perimeter density A_dom / A_cell (< 1% discrepancy vs ~5-10% with margin_frac=0.22!).
    Returns centers of shape (M, 2).
    """
    dy_row = 0.5 * np.sqrt(3.0) * pitch
    if boundary_clip:
        xmin_c = io_margin_frac * pitch
        xmax_c = lx_dom - io_margin_frac * pitch
        ymin_c = -0.45 * dy_row
        ymax_c = ly_dom + 0.45 * dy_row
    else:
        xmin_c = margin_frac * pitch
        xmax_c = lx_dom - margin_frac * pitch
        ymin_c = margin_frac * dy_row
        ymax_c = ly_dom - margin_frac * dy_row

    centers = []
    if centered:
        # Place rows symmetrically about y = 0.5 * ly_dom (middle row r=0 at y = 0.5*ly_dom)
        max_r = int(np.ceil(0.5 * ly_dom / dy_row)) + 2
        max_c = int(np.ceil(0.5 * lx_dom / pitch)) + 2
        for r in range(-max_r, max_r + 1):
            yc = 0.5 * ly_dom + r * dy_row
            if yc < ymin_c or yc > ymax_c:
                continue
            x_shift = 0.5 * pitch if (abs(r) % 2 == 1) else 0.0
            for c in range(-max_c, max_c + 1):
                xc = 0.5 * lx_dom + c * pitch + x_shift
                if xc < xmin_c or xc > xmax_c:
                    continue
                centers.append((xc, yc))
    else:
        n_rows = int(np.ceil(ly_dom / dy_row)) + 2
        for r in range(-1, n_rows + 1):
            yc = (r + 0.5) * dy_row
            if yc < ymin_c or yc > ymax_c:
                continue
            x_shift = 0.5 * pitch if (abs(r) % 2 == 1) else 0.0
            n_cols = int(np.ceil(lx_dom / pitch)) + 2
            for c in range(-1, n_cols + 1):
                xc = (c + 0.5) * pitch + x_shift
                if xc < xmin_c or xc > xmax_c:
                    continue
                centers.append((xc, yc))
    return np.array(centers, dtype=np.float64)


def draw_hex_multiscale_design_on_ax(
    ax: plt.Axes,
    centers_xy: np.ndarray,
    shape_params_6: np.ndarray,
    theta: np.ndarray,
    lx_dom: float,
    ly_dom: float,
    pitch: float,
    shape_scale_phys: float,
    solid_vf_per_elem: Optional[np.ndarray] = None,
    min_vf_threshold: float = 0.0,
    solid_color: str = SOLID_PINK,
    fluid_color: str = FLUID_BLUE,
    edge_color: str = "black",
    linewidth: float = 0.25,
    num_div: int = 120,
    border_lw: float = 1.0,
    show_voronoi_hex: bool = True,
    voronoi_alpha: float = 0.22,
):
    """Render rotated super-shape obstacles on a TRUE staggered hexagonal lattice inside [0, lx_dom] x [0, ly_dom]."""
    mstr = ss.SuperShapes.from_6params(shape_params_6)
    x_rel, y_rel = ss.get_euclidean_coords_of_points_on_surf_super_shape(mstr, theta, num_div=num_div)

    ax.set_facecolor(fluid_color)

    if show_voronoi_hex and len(centers_xy) > 0:
        # Regular Wigner-Seitz hexagon vertices (circumradius = pitch / sqrt(3), flat sides vertical)
        r_hex = pitch / np.sqrt(3.0)
        ang = np.deg2rad(np.array([30, 90, 150, 210, 270, 330], dtype=np.float64))
        hx = r_hex * np.cos(ang)
        hy = r_hex * np.sin(ang)
        hex_polys = [
            np.column_stack((cx + hx, cy + hy)) for cx, cy in centers_xy
        ]
        pc_hex = PolyCollection(
            hex_polys, facecolors="none", edgecolors="#64748b", linewidths=0.25, alpha=voronoi_alpha
        )
        ax.add_collection(pc_hex)

    polys = []
    for i, (cx, cy) in enumerate(centers_xy):
        if solid_vf_per_elem is not None and solid_vf_per_elem[i] < min_vf_threshold:
            continue
        xc = np.clip(cx + shape_scale_phys * x_rel[i], 0.0, lx_dom)
        yc = np.clip(cy + shape_scale_phys * y_rel[i], 0.0, ly_dom)
        polys.append(np.column_stack((xc, yc)))

    if polys:
        pc = PolyCollection(polys, facecolors=solid_color, edgecolors=edge_color, linewidths=linewidth)
        ax.add_collection(pc)

    ax.plot([0, lx_dom, lx_dom, 0, 0], [0, 0, ly_dom, ly_dom, 0], "k-", linewidth=border_lw)
    ax.set_xlim(0.0, lx_dom)
    ax.set_ylim(0.0, ly_dom)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def draw_hex_zoom_inset(
    ax_main: plt.Axes,
    ax_zoom: plt.Axes,
    centers_xy: np.ndarray,
    shape_params_6: np.ndarray,
    theta: np.ndarray,
    lx_dom: float,
    ly_dom: float,
    pitch: float,
    shape_scale_phys: float,
    x_range: Tuple[float, float],
    y_range: Tuple[float, float],
    box_color: str = "red",
    linewidth: float = 0.55,
):
    """Draw a red zoom rectangle on ax_main and render staggered hex cells inside x_range x y_range on ax_zoom."""
    x0, x1 = x_range
    y0, y1 = y_range
    rect = Rectangle((x0, y0), x1 - x0, y1 - y0, linewidth=1.5, edgecolor=box_color, facecolor="none", zorder=10)
    ax_main.add_patch(rect)

    pad = pitch
    mask = (
        (centers_xy[:, 0] >= x0 - pad) & (centers_xy[:, 0] <= x1 + pad)
        & (centers_xy[:, 1] >= y0 - pad) & (centers_xy[:, 1] <= y1 + pad)
    )
    draw_hex_multiscale_design_on_ax(
        ax_zoom,
        centers_xy[mask],
        shape_params_6[mask],
        theta[mask],
        lx_dom=lx_dom,
        ly_dom=ly_dom,
        pitch=pitch,
        shape_scale_phys=shape_scale_phys,
        linewidth=linewidth,
        border_lw=0.0,
        show_voronoi_hex=True,
        voronoi_alpha=0.35,
    )
    ax_zoom.set_xlim(x0, x1)
    ax_zoom.set_ylim(y0, y1)
    for spine in ax_zoom.spines.values():
        spine.set_edgecolor(box_color)
        spine.set_linewidth(1.8)
