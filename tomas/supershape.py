"""Super-shape (Gielis curve) geometry generation and Shapely projection.

Cleaned and bug-fixed version of TOMAS-main/dataset/supershape.py.
"""

from dataclasses import dataclass
import dataclasses
from typing import List, Tuple, Optional
import numpy as np
import shapely
from shapely.geometry.polygon import Polygon


@dataclass
class BoundingBox:
    x_min: float
    x_max: float
    y_min: float
    y_max: float


@dataclass
class Extents:
    min_val: float
    max_val: float

    @property
    def range(self) -> float:
        return self.max_val - self.min_val


@dataclass
class SuperShapeExtents:
    a: Extents
    b: Extents
    m: Extents
    n1: Extents
    n2: Extents
    n3: Extents
    center_x: Extents
    center_y: Extents


@dataclass
class SuperShapes:
    """Super-shapes defined inside [-1, 1] x [-1, 1]."""
    a: np.ndarray
    b: np.ndarray
    m: np.ndarray
    n1: np.ndarray
    n2: np.ndarray
    n3: np.ndarray
    center_x: np.ndarray
    center_y: np.ndarray

    @property
    def num_shapes(self) -> int:
        return self.a.shape[0]

    @property
    def bounding_box(self) -> BoundingBox:
        return BoundingBox(x_min=-1.0, x_max=1.0, y_min=-1.0, y_max=1.0)

    @property
    def domain_length_x(self) -> float:
        return abs(self.bounding_box.x_max - self.bounding_box.x_min)

    @property
    def domain_length_y(self) -> float:
        return abs(self.bounding_box.y_max - self.bounding_box.y_min)

    @classmethod
    def from_6params(cls, arr: np.ndarray) -> "SuperShapes":
        """Create SuperShapes from array of shape (N, 6) = [a, b, m, n1, n2, n3]."""
        arr = np.atleast_2d(np.asarray(arr, dtype=np.float64))
        n = arr.shape[0]
        return cls(
            a=arr[:, 0], b=arr[:, 1], m=arr[:, 2],
            n1=arr[:, 3], n2=arr[:, 4], n3=arr[:, 5],
            center_x=np.zeros(n, dtype=np.float64),
            center_y=np.zeros(n, dtype=np.float64),
        )

    def to_6param_array(self) -> np.ndarray:
        return np.column_stack([self.a, self.b, self.m, self.n1, self.n2, self.n3])

    def to_stacked_array(self) -> np.ndarray:
        return np.column_stack([
            self.a, self.b, self.m, self.n1, self.n2, self.n3,
            self.center_x, self.center_y,
        ])


def compute_radius_of_super_shape(theta: np.ndarray, super_shape_param: SuperShapes) -> np.ndarray:
    """Compute r(theta) matching TOMAS-main/dataset/supershape.py."""
    m_eff = 2.0 * np.round(super_shape_param.m)
    arg = 0.25 * np.einsum("s,sp->sp", m_eff, theta)
    costerm = np.cos(arg)
    sinterm = np.sin(arg)
    a_safe = np.maximum(super_shape_param.a, 1e-6)
    b_safe = np.maximum(super_shape_param.b, 1e-6)
    n1_safe = np.maximum(super_shape_param.n1, 1e-4)
    n2_safe = np.maximum(super_shape_param.n2, 1e-4)
    n3_safe = np.maximum(super_shape_param.n3, 1e-4)
    t1 = np.power(np.abs(costerm / a_safe[:, None]), n2_safe[:, None])
    t2 = np.power(np.abs(sinterm / b_safe[:, None]), n3_safe[:, None])
    return np.power(np.maximum(t1 + t2, 1e-30), -1.0 / n1_safe[:, None])


def get_euclidean_coords_of_points_on_surf_super_shape(
    shape_param: SuperShapes,
    shape_rotation_rad: Optional[np.ndarray] = None,
    num_div: int = 300,
) -> Tuple[np.ndarray, np.ndarray]:
    if shape_rotation_rad is None:
        shape_rotation_rad = np.zeros((shape_param.num_shapes,), dtype=np.float64)
    theta = np.tile(np.linspace(0.0, 2.0 * np.pi, num_div), (shape_param.num_shapes, 1))
    radius = compute_radius_of_super_shape(theta, shape_param)
    x = shape_param.center_x[:, None] + radius * np.cos(theta + shape_rotation_rad[:, None])
    y = shape_param.center_y[:, None] + radius * np.sin(theta + shape_rotation_rad[:, None])
    return x, y


def super_shape_to_shapely_polygon(
    shape_param: SuperShapes,
    shape_rotation_rad: Optional[np.ndarray] = None,
    prune_out_intersecting_shapes: bool = True,
    num_div: int = 300,
) -> Tuple[List[Polygon], SuperShapes]:
    polygons: List[Polygon] = []
    bb = Polygon([
        (shape_param.bounding_box.x_min, shape_param.bounding_box.y_min),
        (shape_param.bounding_box.x_max, shape_param.bounding_box.y_min),
        (shape_param.bounding_box.x_max, shape_param.bounding_box.y_max),
        (shape_param.bounding_box.x_min, shape_param.bounding_box.y_max),
    ])
    x_poly, y_poly = get_euclidean_coords_of_points_on_surf_super_shape(
        shape_param, shape_rotation_rad, num_div
    )
    num_poly = x_poly.shape[0]
    idx_to_delete = []
    for p in range(num_poly):
        xy = np.vstack((x_poly[p, :], y_poly[p, :])).T
        pgn = Polygon(xy)
        if not pgn.is_valid:
            pgn = pgn.buffer(0)
        if (pgn.difference(bb).area > 0.0) and prune_out_intersecting_shapes:
            idx_to_delete.append(p)
            continue
        inter = pgn.intersection(bb)
        polygons.append(inter)

    pruned = SuperShapes(
        a=np.delete(shape_param.a, idx_to_delete),
        b=np.delete(shape_param.b, idx_to_delete),
        m=np.delete(shape_param.m, idx_to_delete),
        n1=np.delete(shape_param.n1, idx_to_delete),
        n2=np.delete(shape_param.n2, idx_to_delete),
        n3=np.delete(shape_param.n3, idx_to_delete),
        center_x=np.delete(shape_param.center_x, idx_to_delete),
        center_y=np.delete(shape_param.center_y, idx_to_delete),
    )
    return polygons, pruned


def compute_shapely_polygon_perimeter(polygons: List[Polygon]) -> np.ndarray:
    return np.array([p.length for p in polygons], dtype=np.float64)


def compute_shapely_polygon_area(polygons: List[Polygon]) -> np.ndarray:
    return np.array([p.area for p in polygons], dtype=np.float64)


def project_shapely_polygons_to_density(
    polygons: List[Polygon],
    nelx: int,
    nely: int,
    flip_inside_out: bool = True,
) -> np.ndarray:
    """Project Shapely polygons onto a (num_polys, nelx, nely) binary density array.
    When flip_inside_out=True: 0 = solid, 1 = fluid (matches TOMAS-main).
    """
    dx, dy = 2.0 / nelx, 2.0 / nely
    x_grid, y_grid = np.meshgrid(
        np.linspace(-1.0 + dx / 2.0, 1.0 - dx / 2.0, nelx),
        np.linspace(-1.0 + dy / 2.0, 1.0 - dy / 2.0, nely),
    )
    elem_centers = np.stack((x_grid, y_grid)).T.reshape((-1, 2))
    points = shapely.points(elem_centers)
    num_blobs = len(polygons)
    density = np.zeros((num_blobs, nelx, nely), dtype=np.uint8)
    for b, poly in enumerate(polygons):
        # shapely.contains_xy is much faster in shapely 2.x!
        mask = shapely.contains_xy(poly, elem_centers[:, 0], elem_centers[:, 1])
        density[b, :, :] = mask.reshape((nelx, nely)).astype(np.uint8)
    if flip_inside_out:
        return (1 - density).astype(np.uint8)
    return density


def project_shapely_polygons_to_hex_density(
    polygons: List[Polygon],
    nelx: int,
    nely: int,
    lx: float,
    ly: float,
    phi: float = 60.0,
    shape_scale: float = 0.5,
    flip_inside_out: bool = True,
) -> np.ndarray:
    """Project Shapely polygons (defined in [-1, 1]^2) onto a tilted parallelogram / 60-deg rhombus
    FEA grid (nelx, nely) with exact Wigner-Seitz periodic wrapping so obstacles are 100% undistorted!

    Matches FastFluidHomogenizer's exact element layout:
      - x_img has shape (num_polys, nelx, nely); homogenizer transposes to (nely, nelx) where
        row iy=0 is TOP (+y) and row iy=nely-1 is BOTTOM (-y), matching fluidHomogenization.m.
      - Primitive lattice vectors: a1 = (lx, 0), a2 = (ly / tan(phi), ly).
      - Each physical element center (x_phys, y_phys) is mapped to its minimum-norm periodic image
        (x_ws, y_ws) inside the regular hexagonal Wigner-Seitz Voronoi cell before testing containment.
      - shape_scale = 0.5 maps [-1, 1] super-shape coords to [-0.5, 0.5] physical units (identical
        absolute obstacle size as unit-square cell).
    """
    phi_rad = np.deg2rad(phi)
    a1 = np.array([lx, 0.0], dtype=np.float64)
    a2 = np.array([ly / np.tan(phi_rad), ly], dtype=np.float64)

    # Element centers in (ix, iy) indexing where iy=0 -> top (+0.5), iy=nely-1 -> bottom (-0.5)
    u_1d = (np.arange(nelx, dtype=np.float64) + 0.5) / nelx - 0.5
    v_1d = 0.5 - (np.arange(nely, dtype=np.float64) + 0.5) / nely
    UU, VV = np.meshgrid(u_1d, v_1d, indexing="ij")  # shape (nelx, nely)

    x_phys = (UU * a1[0] + VV * a2[0]).ravel()
    y_phys = (UU * a1[1] + VV * a2[1]).ravel()

    # Exact Wigner-Seitz periodic wrapping via 9 nearest lattice translations k1*a1 + k2*a2
    best_x = x_phys.copy()
    best_y = y_phys.copy()
    best_r2 = best_x**2 + best_y**2
    for k1 in (-1, 0, 1):
        for k2 in (-1, 0, 1):
            if k1 == 0 and k2 == 0:
                continue
            cx = x_phys + k1 * a1[0] + k2 * a2[0]
            cy = y_phys + k1 * a1[1] + k2 * a2[1]
            r2 = cx**2 + cy**2
            better = r2 < best_r2
            best_r2[better] = r2[better]
            best_x[better] = cx[better]
            best_y[better] = cy[better]

    # Convert physical Wigner-Seitz coordinates to super-shape [-1, 1] coordinates
    qx = best_x / shape_scale
    qy = best_y / shape_scale

    num_blobs = len(polygons)
    density = np.zeros((num_blobs, nelx, nely), dtype=np.uint8)
    for b, poly in enumerate(polygons):
        mask = shapely.contains_xy(poly, qx, qy)
        density[b, :, :] = mask.reshape((nelx, nely)).astype(np.uint8)
    if flip_inside_out:
        return (1 - density).astype(np.uint8)
    return density


def generate_random_super_shapes(
    num_shapes: int,
    shape_extents: SuperShapeExtents,
    seed: int = 27,
) -> SuperShapes:
    rng = np.random.default_rng(seed)
    a = rng.uniform(shape_extents.a.min_val, shape_extents.a.max_val, (num_shapes,))
    b = rng.uniform(shape_extents.b.min_val, shape_extents.b.max_val, (num_shapes,))
    m = rng.uniform(shape_extents.m.min_val, shape_extents.m.max_val, (num_shapes,))
    n1 = rng.uniform(shape_extents.n1.min_val, shape_extents.n1.max_val, (num_shapes,))
    n2 = rng.uniform(shape_extents.n2.min_val, shape_extents.n2.max_val, (num_shapes,))
    n3 = rng.uniform(shape_extents.n3.min_val, shape_extents.n3.max_val, (num_shapes,))
    cx = rng.uniform(shape_extents.center_x.min_val, shape_extents.center_x.max_val, (num_shapes,))
    cy = rng.uniform(shape_extents.center_y.min_val, shape_extents.center_y.max_val, (num_shapes,))
    return SuperShapes(a, b, m, n1, n2, n3, cx, cy)


def default_shape_extents() -> SuperShapeExtents:
    return SuperShapeExtents(
        a=Extents(0.05, 0.75),
        b=Extents(0.05, 0.75),
        m=Extents(0.5, 11.0),
        n1=Extents(0.5, 10.0),
        n2=Extents(0.5, 10.0),
        n3=Extents(0.5, 10.0),
        center_x=Extents(1e-5, 1.1e-5),
        center_y=Extents(1e-5, 1.1e-5),
    )
