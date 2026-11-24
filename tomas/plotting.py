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
