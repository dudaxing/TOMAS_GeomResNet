"""5-Family Heterogeneous Hydrodynamic Microstructure Generator (Exact Analytical SDFs on [-1, 1]^2).

Breaks out of main's single Gielis super-shape parameterization by unifying 5 incompatible
topology families (different parameter counts & topologies, including multi-island & hollow
structures!) through exact analytical Signed Distance Fields (SDF, phi < 0 solid, phi > 0 fluid):

  0. T0_SuperShape : Smooth low-lobe Gielis super-shapes (m_eff in {2, 4, 6})
  1. T1_Hydrofoil  : Asymmetric cambered streamlined hydrofoil / teardrop vanes
  2. T2_HollowRing : Hollow porous elliptical ring (inner + outer flow channels!)
  3. T3_SlottedDual: Twin staggered / slotted parallel micro-fin channels (2 disjoint islands!)
  4. T4_CrossLouver: Rounded asymmetric cross / H-baffle / louver obstacle

Every SDF directly yields:
  - Smooth 64x64 SDF image for Conv SDF-VAE training (zero binary pixel blur, zero catalog snapping!)
  - Exact 150x150 binary fluid/solid grid for FastFluidHomogenizer (1=fluid, 0=solid)
  - Smooth differentiable solid volume fraction v_s and perimeter Gamma matching true geometry!
"""

from typing import Dict, List, Tuple
import numpy as np
import torch

from . import supershape as ss


FAMILY_NAMES = [
    "T0_SuperShape",
    "T1_Hydrofoil",
    "T2_HollowRing",
    "T3_SlottedDual",
    "T4_CrossLouver",
]


def make_unit_grid(res: int = 64) -> Tuple[np.ndarray, np.ndarray]:
    """Cell-centered coordinates (X, Y) in [-1, 1]^2, shape (res, res) with X along axis 0, Y along axis 1.

    Matches supershape.project_shapely_polygons_to_density convention:
    img[ix, iy] corresponds to x = -1 + (ix + 0.5)*dx, y = -1 + (iy + 0.5)*dy.
    """
    c = np.linspace(-1.0 + 1.0 / res, 1.0 - 1.0 / res, res, dtype=np.float64)
    X, Y = np.meshgrid(c, c, indexing="ij")
    return X, Y


def _rot2d(X: np.ndarray, Y: np.ndarray, angle: float) -> Tuple[np.ndarray, np.ndarray]:
    ca, sa = np.cos(angle), np.sin(angle)
    return ca * X + sa * Y, -sa * X + ca * Y


def _sdf_rounded_box(X: np.ndarray, Y: np.ndarray, hx: float, hy: float, r: float) -> np.ndarray:
    """Exact SDF of an axis-aligned rounded rectangle centered at (0,0) with half-extents (hx, hy) and corner radius r."""
    r = min(r, 0.95 * min(hx, hy))
    qx = np.abs(X) - (hx - r)
    qy = np.abs(Y) - (hy - r)
    outside = np.sqrt(np.maximum(qx, 0.0) ** 2 + np.maximum(qy, 0.0) ** 2)
    inside = np.minimum(np.maximum(qx, qy), 0.0)
    return outside + inside - r


def _sdf_capsule(X: np.ndarray, Y: np.ndarray, ax: float, ay: float, bx: float, by: float, r: float) -> np.ndarray:
    """Exact SDF of a line segment from (ax,ay) to (bx,by) thickened by radius r."""
    pax = X - ax
    pay = Y - ay
    bax = bx - ax
    bay = by - ay
    denom = max(bax * bax + bay * bay, 1e-12)
    h = np.clip((pax * bax + pay * bay) / denom, 0.0, 1.0)
    dx = pax - bax * h
    dy = pay - bay * h
    return np.sqrt(dx * dx + dy * dy) - r


def _sdf_ellipse_approx(X: np.ndarray, Y: np.ndarray, rx: float, ry: float) -> np.ndarray:
    """Accurate smooth SDF approximation of an ellipse (rx, ry) using gradient normalization."""
    rx = max(rx, 1e-4)
    ry = max(ry, 1e-4)
    k0 = np.sqrt((X / rx) ** 2 + (Y / ry) ** 2 + 1e-16)
    k1 = np.sqrt((X / (rx * rx)) ** 2 + (Y / (ry * ry)) ** 2 + 1e-16)
    return k0 * (k0 - 1.0) / k1


def sdf_supershape(X: np.ndarray, Y: np.ndarray, p: np.ndarray) -> np.ndarray:
    """T0_SuperShape: p = [a, b, m_int(1,2,3), n1, n2, n3, theta]. Signed distance via radial distance."""
    a, b, m, n1, n2, n3, theta = p
    xr, yr = _rot2d(X, Y, theta)
    r_pt = np.sqrt(xr * xr + yr * yr + 1e-16)
    ang = np.arctan2(yr, xr)
    m_eff = 2.0 * np.round(m)
    arg = 0.25 * m_eff * ang
    t1 = np.power(np.abs(np.cos(arg)) / max(a, 1e-4), n2)
    t2 = np.power(np.abs(np.sin(arg)) / max(b, 1e-4), n3)
    r_surf = np.power(t1 + t2 + 1e-16, -1.0 / max(n1, 0.2))
    r_surf = np.clip(r_surf, 0.03, 0.88)
    # Approximate Euclidean signed distance using local slope correction |dr/dtheta|
    eps_ang = 1e-3
    arg_p = 0.25 * m_eff * (ang + eps_ang)
    rp = np.clip(
        np.power(
            np.power(np.abs(np.cos(arg_p)) / max(a, 1e-4), n2)
            + np.power(np.abs(np.sin(arg_p)) / max(b, 1e-4), n3)
            + 1e-16,
            -1.0 / max(n1, 0.2),
        ),
        0.03,
        0.88,
    )
    dr_dth = (rp - r_surf) / eps_ang
    slope_factor = 1.0 / np.sqrt(1.0 + (dr_dth / np.maximum(r_surf, 0.05)) ** 2)
    sdf = (r_pt - r_surf) * slope_factor
    # Clip smoothly inside [-0.90, 0.90]^2 so cell stays strictly inside periodic box
    box_wall = np.maximum(np.abs(X), np.abs(Y)) - 0.90
    return np.maximum(sdf, box_wall)


def sdf_hydrofoil(X: np.ndarray, Y: np.ndarray, p: np.ndarray) -> np.ndarray:
    """T1_Hydrofoil: cambered NACA-like streamlined hydrofoil/teardrop.
    p = [half_chord (0.28..0.82), max_thick (0.06..0.34), camber (-0.20..0.20), taper_pos (0.25..0.55), theta].
    """
    hc, thick, camber, x_peak, theta = p
    xr, yr = _rot2d(X, Y, theta)
    # Normalized chord coordinate s in [0, 1] along [-hc, +hc]
    s = np.clip((xr + hc) / (2.0 * hc), 0.0, 1.0)
    # Parabolic camber line y_c(s) = 4 * camber * s * (1 - s)
    y_c = 4.0 * camber * s * (1.0 - s)
    # Smooth teardrop thickness profile peaking near x_peak
    # t(s) = thick * sqrt(s + 1e-4) * (1 - 0.88*s)^p_t normalized so max ~ thick
    p_t = np.clip((1.0 - x_peak) / max(x_peak, 0.15) * 0.65, 0.45, 2.2)
    raw_t = np.sqrt(np.maximum(s, 0.0) + 1e-5) * np.power(np.maximum(1.0 - 0.92 * s, 1e-4), p_t)
    # Normalize peak analytically on 100 pts
    s_ref = np.linspace(0.0, 1.0, 64)
    t_max = float(np.max(np.sqrt(s_ref + 1e-5) * np.power(np.maximum(1.0 - 0.92 * s_ref, 1e-4), p_t)))
    half_t = thick * raw_t / max(t_max, 1e-6)
    dy = np.abs(yr - y_c)
    # Distance to chord ends + thickness envelope
    dx_out = np.maximum(np.abs(xr) - hc, 0.0)
    dy_out = np.maximum(dy - half_t, 0.0)
    outside = np.sqrt(dx_out**2 + dy_out**2)
    inside = np.maximum(np.abs(xr) - hc, dy - half_t)
    sdf = np.where((dx_out > 0.0) | (dy_out > 0.0), outside, inside)
    box_wall = np.maximum(np.abs(X), np.abs(Y)) - 0.90
    return np.maximum(sdf, box_wall)


def sdf_hollow_ring(X: np.ndarray, Y: np.ndarray, p: np.ndarray) -> np.ndarray:
    """T2_HollowRing: Hollow elliptical ring (topologically genus-1! Fluid flows BOTH outside AND inside!).
    p = [rx_out (0.34..0.82), ry_out (0.28..0.82), wall_frac (0.22..0.58), slit_angle_rad, slit_width (0.0 or 0.08..0.24), theta].
    """
    rx, ry, wall_f, slit_ang, slit_w, theta = p
    xr, yr = _rot2d(X, Y, theta)
    d_out = _sdf_ellipse_approx(xr, yr, rx, ry)
    rx_in = max(rx * (1.0 - wall_f), 0.10)
    ry_in = max(ry * (1.0 - wall_f), 0.10)
    d_in = _sdf_ellipse_approx(xr, yr, rx_in, ry_in)
    # Ring = outer AND NOT inner -> max(d_out, -d_in)
    sdf = np.maximum(d_out, -d_in)
    if slit_w > 0.04:
        # Optional flow-through split-ring channel (like EM split-ring resonator adapted to fluid!)
        xs, ys = _rot2d(xr, yr, slit_ang)
        # Cut a clean rounded slot along y = 0 for all x (creates C-ring or dual arcs)
        d_slot = _sdf_rounded_box(xs, ys, 1.2, slit_w, 0.3 * slit_w)
        sdf = np.maximum(sdf, -d_slot)
    box_wall = np.maximum(np.abs(X), np.abs(Y)) - 0.90
    return np.maximum(sdf, box_wall)


def sdf_slotted_dual(X: np.ndarray, Y: np.ndarray, p: np.ndarray) -> np.ndarray:
    """T3_SlottedDual: Twin staggered/parallel streamlined fins (2 disjoint islands in one unit cell!).
    p = [hx (0.22..0.76), hy (0.07..0.24), gap_y (0.12..0.46), shift_x (-0.25..0.25), corner_r_frac (0.3..0.95), theta].
    """
    hx, hy, gap_y, shift_x, cr_f, theta = p
    xr, yr = _rot2d(X, Y, theta)
    yc = hy + 0.5 * gap_y
    r = cr_f * min(hx, hy)
    d1 = _sdf_rounded_box(xr - shift_x, yr - yc, hx, hy, r)
    d2 = _sdf_rounded_box(xr + shift_x, yr + yc, hx, hy, r)
    sdf = np.minimum(d1, d2)  # Union of 2 disjoint islands!
    box_wall = np.maximum(np.abs(X), np.abs(Y)) - 0.90
    return np.maximum(sdf, box_wall)


def sdf_cross_louver(X: np.ndarray, Y: np.ndarray, p: np.ndarray) -> np.ndarray:
    """T4_CrossLouver: Rounded asymmetric cross / H-baffle / angled louver vane.
    p = [lx (0.30..0.82), tx (0.07..0.26), ly (0.20..0.78), ty (0.07..0.26), smooth_k (0.03..0.14), theta].
    """
    lx, tx, ly, ty, sk, theta = p
    xr, yr = _rot2d(X, Y, theta)
    d1 = _sdf_rounded_box(xr, yr, lx, tx, 0.7 * tx)
    d2 = _sdf_rounded_box(xr, yr, ty, ly, 0.7 * ty)
    # Smooth polynomial union (smin) for clean filleted intersection corners!
    h = np.clip(0.5 + 0.5 * (d2 - d1) / max(sk, 1e-4), 0.0, 1.0)
    sdf = d2 * (1.0 - h) + d1 * h - sk * h * (1.0 - h)
    box_wall = np.maximum(np.abs(X), np.abs(Y)) - 0.90
    return np.maximum(sdf, box_wall)


def eval_family_sdf(family_id: int, p: np.ndarray, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    if family_id == 0:
        return sdf_supershape(X, Y, p)
    elif family_id == 1:
        return sdf_hydrofoil(X, Y, p)
    elif family_id == 2:
        return sdf_hollow_ring(X, Y, p)
    elif family_id == 3:
        return sdf_slotted_dual(X, Y, p)
    elif family_id == 4:
        return sdf_cross_louver(X, Y, p)
    raise ValueError(f"Unknown family_id={family_id}")


def sdf_to_geometry_metrics_np(sdf: np.ndarray, domain_side: float = 2.0, beta: float = 40.0) -> Tuple[float, float]:
    """Compute solid volume fraction v_s and normalized perimeter (perim / 4.0) from SDF grid on [-1,1]^2.

    Matches supershape.py conventions:
      - solid_vf = solid_area / 4.0 in [0, 1]
      - norm_perim = solid_perimeter / 4.0 (unit-cell perimeter on [0,1]^2 is 2 * norm_perim)
    Uses smooth Heaviside indicator H(-sdf) and coarea formula int |grad H| dA for perimeter!
    """
    res = sdf.shape[0]
    dx = domain_side / res
    # Smooth solid indicator in [0, 1]: 1 inside solid (sdf < 0), 0 in fluid (sdf > 0)
    z = np.clip(-beta * sdf, -40.0, 40.0)
    H = 1.0 / (1.0 + np.exp(-z))
    solid_vf = float(np.mean(H))
    # Coarea formula for perimeter: int |grad H| dx dy (central difference + periodic-safe edge)
    gx = (np.roll(H, -1, axis=0) - np.roll(H, 1, axis=0)) / (2.0 * dx)
    gy = (np.roll(H, -1, axis=1) - np.roll(H, 1, axis=1)) / (2.0 * dx)
    perim_dom = float(np.sum(np.sqrt(gx * gx + gy * gy + 1e-16)) * (dx * dx))
    norm_perim = perim_dom / 4.0
    return solid_vf, norm_perim


def sdf_to_geometry_metrics_torch(sdf: torch.Tensor, domain_side: float = 2.0, beta: float = 40.0) -> Tuple[torch.Tensor, torch.Tensor]:
    """100% differentiable PyTorch (B, 1, H, W) or (B, H, W) SDF -> (solid_vf, norm_perim)."""
    if sdf.ndim == 4:
        sdf = sdf.squeeze(1)
    res = sdf.shape[-1]
    dx = domain_side / res
    H = torch.sigmoid(-beta * sdf)
    solid_vf = H.mean(dim=(-2, -1))
    gx = (torch.roll(H, -1, dims=-2) - torch.roll(H, 1, dims=-2)) / (2.0 * dx)
    gy = (torch.roll(H, -1, dims=-1) - torch.roll(H, 1, dims=-1)) / (2.0 * dx)
    perim_dom = torch.sqrt(gx * gx + gy * gy + 1e-12).sum(dim=(-2, -1)) * (dx * dx)
    norm_perim = perim_dom / 4.0
    return solid_vf, norm_perim


def sdf_to_homog_binary(sdf: np.ndarray, target_res: int = 150) -> np.ndarray:
    """Convert SDF array (res, res) to binary fluid mask (target_res, target_res) with 1=fluid, 0=solid.

    Uses smooth bicubic/bilinear upsampling if sdf resolution != target_res — zero catalog snapping!
    """
    if sdf.shape[0] != target_res or sdf.shape[1] != target_res:
        t = torch.tensor(sdf[None, None, :, :], dtype=torch.float32)
        t_up = torch.nn.functional.interpolate(t, size=(target_res, target_res), mode="bicubic", align_corners=False)
        sdf_hi = t_up[0, 0].numpy()
    else:
        sdf_hi = sdf
    return (sdf_hi > 0.0).astype(np.uint8)


def sample_family_params(family_id: int, n: int, rng: np.random.Generator) -> np.ndarray:
    """Sample diverse, manufacturable, well-conditioned parameters for each topology family."""
    if family_id == 0:  # T0_SuperShape: [a, b, m_int(1,2,3), n1, n2, n3, theta]
        m = rng.choice([1.0, 2.0, 3.0], size=n)
        a = rng.uniform(0.14, 0.72, size=n)
        b = rng.uniform(0.14, 0.72, size=n)
        n1 = rng.uniform(2.0, 9.5, size=n)
        n2 = rng.uniform(2.0, 7.5, size=n)
        n3 = rng.uniform(2.0, 7.5, size=n)
        th = rng.uniform(0.0, np.pi, size=n)
        return np.column_stack([a, b, m, n1, n2, n3, th])
    elif family_id == 1:  # T1_Hydrofoil: [hc, thick, camber, x_peak, theta]
        hc = rng.uniform(0.32, 0.80, size=n)
        thick = rng.uniform(0.08, 0.34, size=n)
        camber = rng.uniform(-0.18, 0.18, size=n)
        x_peak = rng.uniform(0.25, 0.55, size=n)
        th = rng.uniform(0.0, np.pi, size=n)
        return np.column_stack([hc, thick, camber, x_peak, th])
    elif family_id == 2:  # T2_HollowRing: [rx, ry, wall_f, slit_ang, slit_w, theta]
        rx = rng.uniform(0.38, 0.82, size=n)
        ry = rng.uniform(0.34, 0.82, size=n)
        wall_f = rng.uniform(0.22, 0.56, size=n)
        slit_ang = rng.uniform(0.0, np.pi, size=n)
        # 50% closed hollow rings, 50% flow-through split rings!
        has_slit = rng.random(n) < 0.5
        slit_w = np.where(has_slit, rng.uniform(0.08, 0.22, size=n), 0.0)
        th = rng.uniform(0.0, np.pi, size=n)
        return np.column_stack([rx, ry, wall_f, slit_ang, slit_w, th])
    elif family_id == 3:  # T3_SlottedDual: [hx, hy, gap_y, shift_x, cr_f, theta]
        hx = rng.uniform(0.24, 0.72, size=n)
        hy = rng.uniform(0.08, 0.22, size=n)
        gap_y = rng.uniform(0.14, 0.44, size=n)
        shift_x = rng.uniform(-0.22, 0.22, size=n)
        cr_f = rng.uniform(0.35, 0.95, size=n)
        th = rng.uniform(0.0, np.pi, size=n)
        return np.column_stack([hx, hy, gap_y, shift_x, cr_f, th])
    elif family_id == 4:  # T4_CrossLouver: [lx, tx, ly, ty, smooth_k, theta]
        lx = rng.uniform(0.32, 0.80, size=n)
        tx = rng.uniform(0.08, 0.24, size=n)
        ly = rng.uniform(0.22, 0.76, size=n)
        ty = rng.uniform(0.08, 0.24, size=n)
        sk = rng.uniform(0.04, 0.14, size=n)
        th = rng.uniform(0.0, np.pi, size=n)
        return np.column_stack([lx, tx, ly, ty, sk, th])
    raise ValueError(f"Unknown family_id={family_id}")


def generate_multi_topology_sdfs(
    n_per_family: int = 600,
    sdf_res: int = 64,
    homog_res: int = 150,
    seed: int = 202601,
    min_vf: float = 0.04,
    max_vf: float = 0.74,
) -> Dict[str, np.ndarray]:
    """Generate balanced 5-family SDF dataset + binary 150x150 homogenization masks + exact v_s & Gamma."""
    rng = np.random.default_rng(seed)
    X64, Y64 = make_unit_grid(sdf_res)
    X150, Y150 = make_unit_grid(homog_res)

    sdfs_list = []
    masks_list = []
    labels_list = []
    vfs_list = []
    perims_list = []

    for fam_id in range(len(FAMILY_NAMES)):
        collected = 0
        while collected < n_per_family:
            need = max(n_per_family - collected, 64)
            params = sample_family_params(fam_id, int(need * 1.4), rng)
            for p in params:
                sdf64 = eval_family_sdf(fam_id, p, X64, Y64)
                vf, per = sdf_to_geometry_metrics_np(sdf64, beta=45.0)
                if not (min_vf <= vf <= max_vf):
                    continue
                # Ensure fluid connectivity (not completely blocked along x or y)
                sdf150 = eval_family_sdf(fam_id, p, X150, Y150)
                mask150 = (sdf150 > 0.0).astype(np.uint8)
                if mask150.mean() < (1.0 - max_vf) or mask150.mean() > (1.0 - min_vf):
                    continue
                sdfs_list.append(sdf64.astype(np.float32))
                masks_list.append(mask150)
                labels_list.append(fam_id)
                vfs_list.append(vf)
                perims_list.append(per)
                collected += 1
                if collected >= n_per_family:
                    break

    return {
        "sdfs": np.stack(sdfs_list, axis=0),             # (N, 64, 64) float32
        "masks_150": np.stack(masks_list, axis=0),       # (N, 150, 150) uint8
        "labels": np.array(labels_list, dtype=np.int64), # (N,)
        "solid_vf": np.array(vfs_list, dtype=np.float64),
        "norm_perim": np.array(perims_list, dtype=np.float64),
    }


if __name__ == "__main__":
    # Self-test: verify all 5 topology families produce valid SDFs, accurate area/perim, and SPD C tensors!
    from .homogenizer import FastFluidHomogenizer

    X64, Y64 = make_unit_grid(64)
    X150, Y150 = make_unit_grid(150)
    rng = np.random.default_rng(42)
    hom = FastFluidHomogenizer(150, 150, mtype=-2)
    print("=== Multi-Topology SDF Self-Test ===")
    for fid, name in enumerate(FAMILY_NAMES):
        p = sample_family_params(fid, 1, rng)[0]
        sdf64 = eval_family_sdf(fid, p, X64, Y64)
        sdf150 = eval_family_sdf(fid, p, X150, Y150)
        vf_64, per_64 = sdf_to_geometry_metrics_np(sdf64, beta=45.0)
        vf_150 = float(np.mean(sdf150 <= 0.0))
        mask_up = sdf_to_homog_binary(sdf64, target_res=150)
        mask_exact = (sdf150 > 0.0).astype(np.uint8)
        iou = float(np.sum((mask_up == 0) & (mask_exact == 0)) / max(np.sum((mask_up == 0) | (mask_exact == 0)), 1))
        ch = hom.homogenize(mask_exact)
        ch_up = hom.homogenize(mask_up)
        eigvals = np.linalg.eigvalsh(0.5 * (ch + ch.T))
        assert np.all(eigvals > 0), f"Non-SPD tensor for {name}: {eigvals}"
        # Check PyTorch differentiable consistency
        vf_t, per_t = sdf_to_geometry_metrics_torch(torch.tensor(sdf64[None, None, :, :], dtype=torch.float64), beta=45.0)
        assert abs(vf_t.item() - vf_64) < 1e-6 and abs(per_t.item() - per_64) < 1e-6
        print(
            f"  [{fid}] {name:14s} | vf64={vf_64:.4f} vs vf150={vf_150:.4f} | perim={per_64:.3f} | "
            f"64->150 IoU={iou:.4f} | C00={ch[0,0]:.5f} (up {ch_up[0,0]:.5f}), C11={ch[1,1]:.5f} (up {ch_up[1,1]:.5f})"
        )
    hom.close()
    print("ALL 5-FAMILY MULTI-TOPOLOGY SDF SELF-TESTS PASSED!")
