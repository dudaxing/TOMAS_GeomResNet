"""Unified 4-Stage Flagship Multiscale Thermal-Fluid Metamaterial Design Engine.

Integrates BOTH research lineages of TOMAS_GeomResNet into one cohesive, modular architecture:
  - Stage 0 (Cross-Topology Unit-Cell Discovery):
      5-Family Physics-Aligned MI-SDF-VAE (Module A) + TuRBO-1 ARD-RBF (Module B) over exact
      150x150 Stokes FEA (zero catalog snapping) to break single-connected super-shape limits.
  - Stage 1 (High-Speed Macro Differentiable Adjoint Warm-Start):
      Zero-bottleneck physics-informed Geom-ResNet v2-AL (Square) or D6-symmetric SPD Hex-Global
      ResNet Ensemble + smooth_low_m 3-head temperature-annealed adjoint optimization across:
        (a) Isothermal Stokes (DIFFUSER, BENT_PIPE, BIFFURCATED_PIPE)
        (b) High-Re Navier-Stokes-Forchheimer + 2-Layer SUPG Asymmetric 3-Hotspot Chip Cooling
            (Re = 0..300, physical eps^2 Brinkman scaling, calibrated Ward-Forchheimer & CHT)
  - Stage 1.5 (DKL-GP Calibration + On-Policy Online TR-Adjoint + Differentiable Printability):
      Fixes raw ensemble overconfidence, heals worst-uncertainty optimizer trajectory cells via
      parallel 150x150 FEA inside a TuRBO trust region (at strictly locked terminal penalties),
      and enforces manufacturability (solid_vf >= 0.034).
  - Stage 2 (Real Full-Scale Explicit Stokes & Explicit NS-CHT Hybrid TuRBO Refinement):
      Reuses a single MKL PARDISO symbolic analysis (phase=11 once) in a 16D flow-aligned or
      18D thermo-fluid-aligned perturbation basis centered at Stage-1.5 (w=0), directly refining
      REAL 256x256/300x300 explicit Stokes OR 240x240/300x300 explicit Navier-Stokes + 2-Layer
      3-Hotspot CHT performance under strict zero-cheating feasibility & printability constraints!
"""

from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple
import copy
import os
import time
import numpy as np
import torch
import torch.optim as optim

from . import supershape as ss
from .homogenizer import homogenize_batch_parallel, hex_lattice_dims, FastFluidHomogenizer
from .fluid_solver import Q2Q1Mesh, BoundingBox, FluidProblem, FastFluidSolver
from .ns_fluid_solver import FastNSFluidSolver, solve_explicit_diffuser_ns_from_polygons
from .thermal_solver import (
    FastThermalSolver,
    maxwell_garnett_2d_conductivity,
    make_multihotspot_flux,
    solve_explicit_2layer_cht,
)
from .optimizer import ConstraintType, FourierProjection, apply_reflection
from .geom_resnet_surrogate import (
    GeomResNetEnsemble,
    DKLCalibratedGeomSurrogate,
    load_geom_resnet,
    train_geom_resnet_ensemble,
)
from .hex_surrogate import (
    HexLocalResNetEnsemble,
    HexGlobalTensorResNetEnsemble,
    load_hex_surrogate,
    train_hex_local_ensemble,
    train_hex_global_ensemble,
)
from .geom_optimizer import (
    DirectShapeNet,
    DirectOptConfig,
    run_direct_geom_optimization,
    evaluate_direct_shape_net_at_points,
)
from .multi_topology import sdf_to_geometry_metrics_np, sdf_to_homog_binary
from .mi_vae import MISDFVAE
from .turbo_bo import TuRBOOptimizer, select_turbo_al_batch
from .hybrid_fullscale_turbo import (
    build_lattice_centers_and_scale,
    build_physical_polygons,
    FastExplicitStokesSolver,
    SpatialPerturbationBasis,
    run_hybrid_fullscale_refinement,
    FastExplicitThermalNSCHTSolver,
    ThermalFluidPerturbationBasis,
    run_hybrid_thermal_cht_refinement,
)

# Physical calibrated thermal-fluid constants (matching Step 20-22 verified to 1.35%-2.24% RMSE!)
EPS_PHYS_15 = 2.0 / 15.0
C_F_CALIBRATED = 0.027847610588566097
H_LAT_3HOTSPOT = 41.42742325264591
K_F_DEFAULT = 1.0
K_S_DEFAULT = 25.0
H_PIN_DEFAULT = 0.25


def compute_h_eff_torch(
    solid_vf: torch.Tensor,
    a_s: torch.Tensor,
    h_lat: float = H_LAT_3HOTSPOT,
    k_f: float = K_F_DEFAULT,
    k_s: float = K_S_DEFAULT,
    h_pin: float = H_PIN_DEFAULT,
) -> torch.Tensor:
    """Series-parallel physical micro-pin-fin interfacial thermal conductance h_eff(v_s, a_s)."""
    g_f = 2.0 * k_f / h_pin
    g_s = 2.0 * k_s / h_pin
    g_stem = g_s * torch.clamp(solid_vf, min=0.0)
    g_lat = float(h_lat) * torch.clamp(a_s, min=0.0)
    h_pin_eff = (g_stem * g_lat) / (g_stem + g_lat + 1e-12)
    return g_f * (1.0 - solid_vf) + h_pin_eff


@dataclass
class FlagshipConfig:
    """Unified configuration for the 4-Stage Flagship Multiscale Thermal-Fluid Engine."""

    # Physics & domain
    physics_mode: str = "isothermal_stokes"     # 'isothermal_stokes' | 'ns_hotspot_cht'
    problem: FluidProblem = FluidProblem.DIFFUSER
    lattice_mode: str = "square"                # 'square' | 'hex_local_eq_area' | 'hex_global_eq_area' | 'hex_local_eq_pitch' | 'hex_global_eq_pitch'
    nelx: int = 15
    nely: int = 15
    lx: float = 2.0
    ly: float = 2.0
    sym_x_axis: Optional[bool] = None           # Auto: True for isothermal Diffuser, False for Bifurcated & 3-hotspot CHT

    # Isothermal Stokes targets
    constraint_type: ConstraintType = ConstraintType.PERIMETER
    desired_vol_frac: float = 0.75
    desired_perimeter: float = 70.0
    alpha0: float = 1.0
    del_alpha: float = 0.12
    max_radius: Optional[float] = None
    min_radius: Optional[float] = None
    init_state_dict: Optional[dict] = None
    cell_scale_eps: Optional[float] = None      # None -> 1.0 (isothermal classic) or 2/nelx (ns_hotspot_cht)
    sparse_gate_vs: Optional[float] = None      # None -> auto 0.005 for physical eps<0.5, disabled for eps=1.0 classic

    # High-Re Navier-Stokes + 3-Hotspot CHT parameters
    reynolds: float = 150.0
    peclet: float = 80.0
    k_base_tb: float = 4.0
    w_T: float = 0.70
    c_F: float = C_F_CALIBRATED
    h_lat: float = H_LAT_3HOTSPOT

    # Stage-1 Macro Adjoint settings
    stage1_epochs: int = 301                    # 301 for isothermal, 161 for ns_hotspot_cht
    stage1_lr: float = 4.0e-3
    nn_seed: int = 2026

    # Stage-1.5 Online TR-Adjoint + Printability Barrier settings (informed by Module C ablations!)
    enable_stage15: bool = True
    tr_outer_rounds: int = 2
    cells_per_round: int = 48
    use_dkl_calibration: bool = True
    use_lcb: bool = False                       # Module C ablation: static LCB alone hurts J; Online TR+Fab wins!
    lcb_kappa: float = 0.0
    min_solid_vf: float = 0.034
    min_solid_vf_weight: float = 250.0          # 250.0 for isothermal J-scale, ~12.0 for log-scaled NS-CHT!
    hex_printability_boost: float = 1.6         # Extra printability barrier multiplier for dense staggered Hex lattices
    tr_polish_epochs: int = 81
    tr_polish_lr: float = 1.4e-3

    # Stage-2 Real Full-Scale Explicit Hybrid TuRBO settings (informed by Module B & D ablations!)
    enable_stage2: bool = True
    stage2_mode: str = "turbo1"                 # 'turbo1', 'turbo3', 'global_bo', 'random'
    stage2_max_evals: int = 80                  # 80 for Stokes (~30s), 48-64 for Re=150 NS-CHT (~2.5 min)
    stage2_sub_res: int = 16                    # Isothermal sub_res (16 -> 256x256, 20 -> 300x300)
    stage2_cht_res: int = 240                   # Explicit NS-CHT fast TuRBO mesh (240x240)
    verify_stage2_at_300: bool = True           # Ground-truth 300x300 final NS-CHT cross-verification!
    stage2_seed: int = 2026
    hex_boundary_clip: bool = True              # Use area-consistent periodic boundary-clipped hex tiling in explicit solves
    stage2_use_diss_basis: bool = True          # Enable 18D dissipation-sensitivity Stage-2 basis
    stage2_preserve_print_floor: bool = True    # Protect printable cells from dropping below v_s=0.03 during Stage-2 search

    def resolve_sparse_gate(self, eps_c: float) -> Optional[float]:
        if self.sparse_gate_vs is not None:
            return None if self.sparse_gate_vs <= 0.0 else float(self.sparse_gate_vs)
        return 0.005 if eps_c < 0.5 else None

    def resolve_sym_x(self) -> bool:
        if self.sym_x_axis is not None:
            return bool(self.sym_x_axis)
        if self.physics_mode == "ns_hotspot_cht":
            return False
        return self.problem == FluidProblem.DIFFUSER


class FlagshipThermalFluidEngine:
    """Unified 4-Stage Flagship Multiscale Thermal-Fluid Metamaterial Design Engine."""

    def __init__(self, data_dir: str, num_workers: int = 16):
        self.data_dir = data_dir
        self.num_workers = int(num_workers)
        self._cache: Dict[str, object] = {}

    def _get_surrogate(self, lattice_mode: str) -> torch.nn.Module:
        if lattice_mode == "square":
            key = "surr_square"
            if key not in self._cache:
                self._cache[key] = load_geom_resnet(os.path.join(self.data_dir, "geom_resnet_v2_al_final.pt"))
            return self._cache[key]
        if lattice_mode.startswith("hex_global"):
            key = "surr_hex_global"
            if key not in self._cache:
                self._cache[key] = load_hex_surrogate(os.path.join(self.data_dir, "hex_global_al_final.pt"))
            return self._cache[key]
        key = "surr_hex_local"
        if key not in self._cache:
            self._cache[key] = load_hex_surrogate(os.path.join(self.data_dir, "hex_local_al_final.pt"))
        return self._cache[key]

    def _get_anchor_pool(self, lattice_mode: str) -> Dict[str, np.ndarray]:
        if lattice_mode == "square":
            key = "pool_square"
            if key not in self._cache:
                d7 = np.load(os.path.join(self.data_dir, "dataset_7000.npz"))
                de = np.load(os.path.join(self.data_dir, "dataset_enriched_low_m.npz"))
                da1 = np.load(os.path.join(self.data_dir, "dataset_al_round2.npz"))
                da2 = np.load(os.path.join(self.data_dir, "dataset_al_round2b_lowm.npz"))
                sp = np.vstack([d7["shape_params"], de["shape_params"], da1["shape_params"], da2["shape_params"]])
                c00 = np.concatenate([d7["c00"], de["c00"], da1["c00"], da2["c00"]])
                c11 = np.concatenate([d7["c11"], de["c11"], da1["c11"], da2["c11"]])
                rng = np.random.default_rng(2026)
                idx = rng.choice(len(c00), size=min(3500, len(c00)), replace=False)
                self._cache[key] = {"sp6": sp[idx], "c00": c00[idx], "c11": c11[idx]}
            return self._cache[key]
        if lattice_mode.startswith("hex_global"):
            key = "pool_hex_global"
            if key not in self._cache:
                d0 = np.load(os.path.join(self.data_dir, "dataset_hex_global_3000.npz"))
                da = np.load(os.path.join(self.data_dir, "dataset_hex_global_al_600.npz"))
                sp = np.vstack([d0["shape_params"], da["shape_params"]])
                th = np.concatenate([d0["theta_rad"], da["theta_rad"]])
                c00 = np.concatenate([d0["c00"], da["c00"]])
                c11 = np.concatenate([d0["c11"], da["c11"]])
                c01 = np.concatenate([d0["c01"], da["c01"]])
                rng = np.random.default_rng(2026)
                idx = rng.choice(len(c00), size=min(1200, len(c00)), replace=False)
                self._cache[key] = {"sp6": sp[idx], "theta": th[idx], "c00": c00[idx], "c11": c11[idx], "c01": c01[idx]}
            return self._cache[key]
        key = "pool_hex_local"
        if key not in self._cache:
            d0 = np.load(os.path.join(self.data_dir, "dataset_hex_local_5200.npz"))
            da = np.load(os.path.join(self.data_dir, "dataset_hex_local_al_800.npz"))
            sp = np.vstack([d0["shape_params"], da["shape_params"]])
            c00 = np.concatenate([d0["c00"], da["c00"]])
            c11 = np.concatenate([d0["c11"], da["c11"]])
            rng = np.random.default_rng(2026)
            idx = rng.choice(len(c00), size=min(2500, len(c00)), replace=False)
            self._cache[key] = {"sp6": sp[idx], "c00": c00[idx], "c11": c11[idx]}
        return self._cache[key]

    # =========================================================================
    # STAGE 0: Cross-Topology 5-Family MI-SDF-VAE + TuRBO-1 ARD-RBF Discovery
    # =========================================================================
    def stage0_discover_cross_topology(
        self,
        min_perim: float = 1.35,
        max_solid_vf: float = 0.30,
        max_evals: int = 80,
        seed: int = 2026,
    ) -> Dict:
        """Discover high-surface-area multi-connected unit cells via MI-SDF-VAE + TuRBO-1 (ARD-RBF) + exact 150x150 FEA."""
        ckpt_path = os.path.join(self.data_dir, "mi_sdf_vae_ablation.pt")
        ckpt = torch.load(ckpt_path, weights_only=False)
        info = ckpt["models"]["A3_MISup_SDF_VAE"]
        model = MISDFVAE(latent_dim=info["latent_dim"], prop_dim=info["prop_dim"], use_prop_head=info["use_prop_head"])
        model.load_state_dict(info["state_dict"])
        model.eval()
        zm = model.z_mean.numpy()[0].astype(np.float64)
        zs = model.z_std.numpy()[0].astype(np.float64)
        z_lb, z_ub = zm - 2.6 * zs, zm + 2.6 * zs
        hom = FastFluidHomogenizer(nelx=150, nely=150)

        def eval_batch(Z_batch: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                zt = torch.tensor(Z_batch, dtype=torch.float32)
                sdfs = model.decode(zt).squeeze(1).cpu().numpy()
            vals = np.empty(len(Z_batch), dtype=np.float64)
            for i in range(len(Z_batch)):
                vf, per = sdf_to_geometry_metrics_np(sdfs[i], beta=45.0)
                if vf < 0.03 or vf > 0.75:
                    vals[i] = 5.0 + 10.0 * abs(vf - 0.20)
                    continue
                img = sdf_to_homog_binary(sdfs[i], target_res=150)
                ch = hom.homogenize(img)
                tr = float(max(ch[0, 0], 1e-10) + max(ch[1, 1], 1e-10))
                p_per = max(0.0, min_perim - per)
                p_vf = max(0.0, vf - max_solid_vf)
                p_min = max(0.0, 0.05 - vf)
                vals[i] = -tr + 2.0 * (p_per + p_vf + p_min) + 25.0 * (p_per**2 + p_vf**2 + p_min**2)
            return vals

        opt = TuRBOOptimizer(
            z_lb, z_ub, mode="turbo1", acq="ucb", n_init=16, batch_size=4,
            use_dkl=False, kappa=1.8, n_candidates=768, gp_fit_steps=45, seed=seed,
        )
        res = opt.minimize(eval_batch, max_evals=max_evals)
        with torch.no_grad():
            sdf_best = model.decode(torch.tensor(res["best_x"][None, :], dtype=torch.float32)).squeeze().cpu().numpy()
        img_best = sdf_to_homog_binary(sdf_best, target_res=150)
        ch_b = hom.homogenize(img_best)
        hom.close()
        vf_b, per_b = sdf_to_geometry_metrics_np(sdf_best, beta=45.0)
        return {
            "C00": float(ch_b[0, 0]),
            "C11": float(ch_b[1, 1]),
            "trace": float(ch_b[0, 0] + ch_b[1, 1]),
            "solid_vf": float(vf_b),
            "perim": float(per_b),
            "feasible": bool(per_b >= min_perim - 1e-3 and vf_b <= max_solid_vf + 1e-3),
            "sdf": sdf_best,
            "img_150": img_best,
            "best_trace": res["best_trace"].tolist(),
            "elapsed_sec": res["elapsed_sec"],
        }

    def stage1_cross_topology_macro(self, cfg: FlagshipConfig, latent_surr_path: Optional[str] = None) -> Dict:
        """Cross-Topology Stage-0 -> Stage-1 Macro Adjoint using 5-Family MI-SDF-VAE + SPD Latent Surrogate."""
        from .cross_topology_macro import (
            load_pretrained_mi_sdf_vae,
            load_multitop_latent_surrogate,
            run_cross_topology_macro_optimization,
        )

        vae = load_pretrained_mi_sdf_vae(self.data_dir)
        s_path = latent_surr_path or os.path.join(self.data_dir, "multitop_latent_spd_surrogate.pt")
        surr = load_multitop_latent_surrogate(s_path)
        return run_cross_topology_macro_optimization(
            vae=vae,
            latent_surr=surr,
            physics_mode=cfg.physics_mode,
            problem=cfg.problem,
            nelx=cfg.nelx,
            nely=cfg.nely,
            lx=cfg.lx,
            ly=cfg.ly,
            desired_perimeter=cfg.desired_perimeter,
            reynolds=cfg.reynolds,
            peclet=cfg.peclet,
            k_base_tb=cfg.k_base_tb,
            w_T=cfg.w_T,
            c_F=cfg.c_F,
            h_lat=cfg.h_lat,
            num_epochs=cfg.stage1_epochs,
            lr=cfg.stage1_lr,
            nn_seed=cfg.nn_seed,
            num_workers=self.num_workers,
        )

    # =========================================================================
    # INTERNAL HELPERS: Exact 150x150 Audits & Coupled NS-Hotspot Adjoint Loop
    # =========================================================================
    def _homogenize_cells(self, lattice_mode: str, sp6: np.ndarray, theta: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Exact parallel 150x150 Stokes homogenization for Square or 60-deg Hexagonal cells."""
        N = len(sp6)
        mstr = ss.SuperShapes.from_6params(sp6)
        if lattice_mode == "square":
            polys, _ = ss.super_shape_to_shapely_polygon(mstr, shape_rotation_rad=np.zeros(N), prune_out_intersecting_shapes=False)
            true_vf = ss.compute_shapely_polygon_area(polys) / 4.0
            true_per = ss.compute_shapely_polygon_perimeter(polys) / 4.0
            imgs = ss.project_shapely_polygons_to_density(polys, nelx=150, nely=150, flip_inside_out=True)
            c00, c11, c01, _ = homogenize_batch_parallel(
                imgs, nelx=150, nely=150, lx=1.0, ly=1.0, phi=90.0, exact_integral=False,
                num_workers=self.num_workers, threads_per_worker=1, mtype=-2, chunk_size=max(12, N // 32),
            )
            return c00, c11, c01, true_vf, true_per
        rot = theta if lattice_mode.startswith("hex_global") else np.zeros(N, dtype=np.float64)
        polys, _ = ss.super_shape_to_shapely_polygon(mstr, shape_rotation_rad=rot, prune_out_intersecting_shapes=False)
        true_vf = ss.compute_shapely_polygon_area(polys) / 4.0
        true_per = ss.compute_shapely_polygon_perimeter(polys) / 4.0
        lx_h, ly_h, _ = hex_lattice_dims("equal_area")
        imgs = ss.project_shapely_polygons_to_hex_density(
            polys, nelx=150, nely=150, lx=lx_h, ly=ly_h, phi=60.0, flip_inside_out=True
        )
        c00, c11, c01, _ = homogenize_batch_parallel(
            imgs, nelx=150, nely=150, lx=lx_h, ly=ly_h, phi=60.0, exact_integral=True,
            num_workers=self.num_workers, threads_per_worker=1, mtype=-2, chunk_size=max(12, N // 32),
        )
        return c00, c11, c01, true_vf, true_per

    def audit_isothermal_150x150(self, solver: FastFluidSolver, final_state: Dict, cfg: FlagshipConfig) -> Dict:
        sp6 = final_state["shape_params_6"]
        th = final_state["theta"]
        eps_c = float(final_state.get("cell_scale_eps", solver.cell_scale_eps))
        is_global = cfg.lattice_mode.startswith("hex_global")
        is_ep = cfg.lattice_mode.endswith("eq_pitch")
        perm_scale = float(np.sqrt(3.0) / 2.0) if is_ep else 1.0
        perim_mult = float(np.sqrt(2.0 / np.sqrt(3.0))) if is_ep else 1.0

        c00_raw, c11_raw, c01_raw, true_vf, true_per = self._homogenize_cells(cfg.lattice_mode, sp6, th)
        c00_t = perm_scale * c00_raw + 1e-6
        c11_t = perm_scale * c11_raw + 1e-6
        c01_t = perm_scale * c01_raw

        with torch.no_grad():
            vf_t = torch.tensor(true_vf, dtype=torch.float64)
            sg_vs = cfg.resolve_sparse_gate(eps_c)
            if is_global:
                J_t, _ = solver.solve_and_objective_tensor(
                    torch.tensor(c00_t), torch.tensor(c11_t), torch.tensor(c01_t),
                    cell_scale_eps=eps_c, solid_vf=vf_t, sparse_gate_vs=sg_vs,
                )
            else:
                J_t, _ = solver.solve_and_objective(
                    torch.tensor(c00_t), torch.tensor(c11_t), torch.tensor(th),
                    cell_scale_eps=eps_c, solid_vf=vf_t, sparse_gate_vs=sg_vs,
                )
            J_true = float(J_t.item())

        c00_p = final_state["C00"]
        c11_p = final_state["C11"]
        c01_p = final_state.get("C01", np.zeros_like(c00_p))
        e0 = 100.0 * np.abs(c00_p - c00_t) / np.maximum(c00_t, 1e-12)
        e1 = 100.0 * np.abs(c11_p - c11_t) / np.maximum(c11_t, 1e-12)
        frob = 100.0 * np.sqrt((c00_p - c00_t) ** 2 + (c11_p - c11_t) ** 2 + 2.0 * (c01_p - c01_t) ** 2) / np.sqrt(
            c00_t**2 + c11_t**2 + 2.0 * c01_t**2 + 1e-24
        )
        J_pred = float(final_state["dissipated_power"])
        true_G = float(np.sum(solver.mesh.elem_dx * 2.0 * perim_mult * true_per))
        printable = int(np.sum(true_vf >= 0.03))
        return {
            "pred_J": J_pred,
            "true_J": J_true,
            "rel_err_J_pct": float(100.0 * abs(J_pred - J_true) / max(J_true, 1e-12)),
            "true_Gamma": true_G,
            "true_fluid_vf": float(np.mean(1.0 - true_vf)),
            "c00_med_err_pct": float(np.median(e0)),
            "c00_p90_err_pct": float(np.percentile(e0, 90)),
            "c11_med_err_pct": float(np.median(e1)),
            "c11_p90_err_pct": float(np.percentile(e1, 90)),
            "frob_med_err_pct": float(np.median(frob)),
            "frob_p90_err_pct": float(np.percentile(frob, 90)),
            "printable_cells": printable,
            "total_cells": int(len(sp6)),
            "printable_pct": float(100.0 * printable / len(sp6)),
        }

    def audit_ns_hotspot_150x150(
        self, ns_solver: FastNSFluidSolver, t_solver: FastThermalSolver, final_state: Dict, cfg: FlagshipConfig
    ) -> Dict:
        sp6 = final_state["shape_params_6"]
        th = final_state["theta"]
        eps_c = float(final_state.get("cell_scale_eps", cfg.lx / cfg.nelx))
        is_global = cfg.lattice_mode.startswith("hex_global")
        is_ep = cfg.lattice_mode.endswith("eq_pitch")
        perm_scale = float(np.sqrt(3.0) / 2.0) if is_ep else 1.0
        perim_mult = float(np.sqrt(2.0 / np.sqrt(3.0))) if is_ep else 1.0
        elem_area = ns_solver.mesh.elem_dx * ns_solver.mesh.elem_dy

        c00_raw, c11_raw, c01_raw, true_vf, true_per = self._homogenize_cells(cfg.lattice_mode, sp6, th)
        c00_t = perm_scale * c00_raw + 1e-6
        c11_t = perm_scale * c11_raw + 1e-6
        c01_t = perm_scale * c01_raw
        a_s_t = (ns_solver.mesh.elem_dx * 2.0 * perim_mult * true_per) / elem_area

        ns_solver.reset_warm_start()
        with torch.no_grad():
            vf_t = torch.tensor(true_vf, dtype=torch.float64)
            as_t = torch.tensor(a_s_t, dtype=torch.float64)
            if is_global:
                J_ns_t, S_t = ns_solver.solve_and_objective_tensor(
                    torch.tensor(c00_t), torch.tensor(c11_t), torch.tensor(c01_t),
                    solid_vf=vf_t, c_F=cfg.c_F, cell_scale_eps=eps_c,
                )
            else:
                J_ns_t, S_t = ns_solver.solve_and_objective(
                    torch.tensor(c00_t), torch.tensor(c11_t), torch.tensor(th),
                    solid_vf=vf_t, c_F=cfg.c_F, cell_scale_eps=eps_c,
                )
            h_eff_t = compute_h_eff_torch(vf_t, as_t, h_lat=cfg.h_lat)
            k_eff_t = maxwell_garnett_2d_conductivity(vf_t, k_f=K_F_DEFAULT, k_s=K_S_DEFAULT)
            J_T_t, Ts_t, _ = t_solver.solve_and_objective(S_t, h_eff_t, k_eff_t, p_norm=12.0, p_norm_weight=0.70)
            p12_t = float(torch.pow(torch.sum(t_solver.area_weights_norm_t * torch.pow(torch.clamp(Ts_t, min=1e-12), 12.0)), 1.0 / 12.0).item())
            max_t = float(Ts_t.max().item())
            mean_t = float(torch.sum(t_solver.area_weights_norm_t * Ts_t).item())

        c00_p = final_state["C00"]
        c11_p = final_state["C11"]
        c01_p = final_state.get("C01", np.zeros_like(c00_p))
        e0 = 100.0 * np.abs(c00_p - c00_t) / np.maximum(c00_t, 1e-12)
        e1 = 100.0 * np.abs(c11_p - c11_t) / np.maximum(c11_t, 1e-12)
        frob = 100.0 * np.sqrt((c00_p - c00_t) ** 2 + (c11_p - c11_t) ** 2 + 2.0 * (c01_p - c01_t) ** 2) / np.sqrt(
            c00_t**2 + c11_t**2 + 2.0 * c01_t**2 + 1e-24
        )
        printable = int(np.sum(true_vf >= 0.03))
        return {
            "pred_J_NS": float(final_state["J_NS"]),
            "true_J_NS": float(J_ns_t.item()),
            "rel_err_J_NS_pct": float(100.0 * abs(final_state["J_NS"] - float(J_ns_t.item())) / max(float(J_ns_t.item()), 1e-12)),
            "pred_J_T": float(final_state["J_T"]),
            "true_J_T": float(J_T_t.item()),
            "true_p12_T_s": p12_t,
            "true_max_T_s": max_t,
            "true_mean_T_s": mean_t,
            "true_Gamma": float(np.sum(ns_solver.mesh.elem_dx * 2.0 * perim_mult * true_per)),
            "true_fluid_vf": float(np.mean(1.0 - true_vf)),
            "c00_med_err_pct": float(np.median(e0)),
            "c00_p90_err_pct": float(np.percentile(e0, 90)),
            "c11_med_err_pct": float(np.median(e1)),
            "c11_p90_err_pct": float(np.percentile(e1, 90)),
            "frob_med_err_pct": float(np.median(frob)),
            "frob_p90_err_pct": float(np.percentile(frob, 90)),
            "printable_cells": printable,
            "total_cells": int(len(sp6)),
            "printable_pct": float(100.0 * printable / len(sp6)),
        }

    def _run_ns_hotspot_adjoint(
        self,
        ns_solver: FastNSFluidSolver,
        t_solver: FastThermalSolver,
        surrogate: torch.nn.Module,
        cfg: FlagshipConfig,
        J_ref: float,
        JT_ref: float,
        num_epochs: int,
        lr: float,
        init_state_dict: Optional[dict] = None,
        min_solid_vf: Optional[float] = None,
        min_solid_vf_weight: float = 0.0,
        trust_region_anchor_sp6: Optional[np.ndarray] = None,
        trust_region_radius: Optional[float] = None,
        trust_region_weight: float = 0.0,
        start_hard: bool = False,
    ) -> Dict:
        """Coupled NS-Forchheimer + 2-Layer SUPG 3-Hotspot adjoint optimization with optional Stage-1.5 TR & Fab barriers."""
        t0 = time.time()
        mesh = ns_solver.mesh
        eps_c = (cfg.lx / cfg.nelx) if cfg.cell_scale_eps is None else float(cfg.cell_scale_eps)
        is_global = cfg.lattice_mode.startswith("hex_global")
        is_ep = cfg.lattice_mode.endswith("eq_pitch")
        perm_scale = float(np.sqrt(3.0) / 2.0) if is_ep else 1.0
        perim_mult = float(np.sqrt(2.0 / np.sqrt(3.0))) if is_ep else 1.0

        for p in surrogate.parameters():
            p.requires_grad_(False)
        surrogate.eval()
        ns_solver.reset_warm_start()

        xy_raw = torch.tensor(mesh.elem_centers, dtype=torch.float64)
        xy_ref, theta_signs = apply_reflection(
            xy_raw, sym_x_axis=cfg.resolve_sym_x(), sym_y_axis=False,
            mid_x=0.5 * mesh.length_x, mid_y=0.5 * mesh.length_y,
        )
        fmap = FourierProjection(mesh, enabled=True, num_terms=100, max_radius=750.0, min_radius=15.0)
        xy_feat = fmap.apply(xy_ref).detach()

        net = DirectShapeNet(input_dim=xy_feat.shape[1], mode="smooth_low_m", num_layers=2, num_neurons=32, seed=cfg.nn_seed)
        if init_state_dict is not None:
            net.load_state_dict(init_state_dict)

        tr_anchor_t = None
        if trust_region_anchor_sp6 is not None and trust_region_radius is not None and trust_region_weight > 0.0:
            anc = trust_region_anchor_sp6
            anc_n = np.column_stack([
                (anc[:, 0] - 0.05) / 0.70, (anc[:, 1] - 0.05) / 0.70,
                (anc[:, 3] - 2.0) / 8.0, (anc[:, 4] - 2.0) / 6.0, (anc[:, 5] - 2.0) / 6.0,
            ])
            tr_anchor_t = torch.tensor(anc_n, dtype=torch.float64)

        optimizer = optim.Adam(net.parameters(), amsgrad=True, lr=lr)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=0.05 * lr)
        elem_area = mesh.elem_dx * mesh.elem_dy
        hard_start = 0 if start_hard else int(round(0.70 * (num_epochs - 1)))
        idx_lock = None
        best_hard_loss = float("inf")
        best_state = None
        best_sd = None

        prev_threads = torch.get_num_threads()
        torch.set_num_threads(4)
        try:
            for epoch in range(num_epochs):
                optimizer.zero_grad()
                a, b, m, n1, n2, n3, theta_raw, aux = net(xy_feat)
                theta = theta_raw * theta_signs
                B = a.shape[0]
                is_hard = epoch >= hard_start

                if is_hard:
                    if idx_lock is None:
                        idx_lock = torch.argmax(aux["lobe_logits"], dim=1).detach()
                    idx_hard = torch.argmax(aux["lobe_logits"], dim=1).detach()
                    row = torch.arange(B, device=a.device)
                    a = aux["a_k"][row, idx_hard]
                    b = aux["b_k"][row, idx_hard]
                    m = (idx_hard + 1).to(dtype=torch.float64)
                    n1 = aux["n1_k"][row, idx_hard]
                    n2 = aux["n2_k"][row, idx_hard]
                    n3 = aux["n3_k"][row, idx_hard]
                    if is_global:
                        C00_raw, C11_raw, C01_raw, solid_vf, norm_perim, std_out = surrogate(
                            a, b, m, n1, n2, n3, theta, use_ste_round_m=False
                        )
                        logC_std = std_out[:, :2].mean(dim=1)
                    else:
                        C00_raw, C11_raw, solid_vf, norm_perim, std_out = surrogate(
                            a, b, m, n1, n2, n3, use_ste_round_m=False
                        )
                        C01_raw = None
                        logC_std = std_out.mean(dim=1)
                else:
                    frac_s = epoch / max(hard_start, 1)
                    tau = max(0.03, 1.0 * (0.03 / 1.0) ** min(frac_s, 1.0))
                    w = torch.softmax(aux["lobe_logits"] / tau, dim=1)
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
                        C00_3, C11_3, C01_3, vf_3, per_3, std_3 = surrogate(a3, b3, m3, n13, n23, n33, th3, use_ste_round_m=False)
                        logC00_k = torch.log10(torch.clamp(C00_3, min=1e-12)).view(3, B).T
                        logC11_k = torch.log10(torch.clamp(C11_3, min=1e-12)).view(3, B).T
                        rho_k = (C01_3 / torch.sqrt(torch.clamp(C00_3 * C11_3, min=1e-24))).view(3, B).T
                        vf_k = vf_3.view(3, B).T
                        per_k = per_3.view(3, B).T
                        std_k = std_3[:, :2].mean(dim=1).view(3, B).T
                        C00_raw = torch.pow(10.0, torch.sum(w * logC00_k, dim=1))
                        C11_raw = torch.pow(10.0, torch.sum(w * logC11_k, dim=1))
                        C01_raw = torch.sum(w * rho_k, dim=1) * torch.sqrt(C00_raw * C11_raw)
                    else:
                        C00_3, C11_3, vf_3, per_3, std_3 = surrogate(a3, b3, m3, n13, n23, n33, use_ste_round_m=False)
                        logC00_k = torch.log10(torch.clamp(C00_3, min=1e-12)).view(3, B).T
                        logC11_k = torch.log10(torch.clamp(C11_3, min=1e-12)).view(3, B).T
                        vf_k = vf_3.view(3, B).T
                        per_k = per_3.view(3, B).T
                        std_k = std_3.mean(dim=1).view(3, B).T
                        C00_raw = torch.pow(10.0, torch.sum(w * logC00_k, dim=1))
                        C11_raw = torch.pow(10.0, torch.sum(w * logC11_k, dim=1))
                        C01_raw = None
                    solid_vf = torch.sum(w * vf_k, dim=1)
                    norm_perim = torch.sum(w * per_k, dim=1)
                    logC_std = torch.sum(w * std_k, dim=1)

                C00 = perm_scale * C00_raw + 1e-6
                C11 = perm_scale * C11_raw + 1e-6
                elem_perim = mesh.elem_dx * 2.0 * perim_mult * norm_perim
                a_s = elem_perim / elem_area

                if is_global:
                    C01 = perm_scale * C01_raw
                    J_ns, S = ns_solver.solve_and_objective_tensor(C00, C11, C01, solid_vf=solid_vf, c_F=cfg.c_F, cell_scale_eps=eps_c)
                else:
                    C01 = None
                    J_ns, S = ns_solver.solve_and_objective(C00, C11, theta, solid_vf=solid_vf, c_F=cfg.c_F, cell_scale_eps=eps_c)

                h_eff = compute_h_eff_torch(solid_vf, a_s, h_lat=cfg.h_lat)
                k_eff = maxwell_garnett_2d_conductivity(solid_vf, k_f=K_F_DEFAULT, k_s=K_S_DEFAULT)
                J_T, T_s, T_f = t_solver.solve_and_objective(S, h_eff, k_eff, p_norm=12.0, p_norm_weight=0.70)

                loss_phys = (1.0 - cfg.w_T) * torch.log(torch.clamp(J_ns / J_ref, min=1e-6)) + 5.0 * cfg.w_T * (J_T / JT_ref)
                loss_reg = torch.tensor(0.0, dtype=torch.float64)
                if min_solid_vf is not None and min_solid_vf_weight > 0.0:
                    loss_reg = loss_reg + min_solid_vf_weight * torch.mean(torch.relu(min_solid_vf - solid_vf).pow(2))
                if tr_anchor_t is not None:
                    cur_n = torch.stack([
                        (a - 0.05) / 0.70, (b - 0.05) / 0.70,
                        (n1 - 2.0) / 8.0, (n2 - 2.0) / 6.0, (n3 - 2.0) / 6.0,
                    ], dim=1)
                    dist_tr = torch.sqrt(torch.mean((cur_n - tr_anchor_t).pow(2), dim=1) + 1e-12)
                    loss_reg = loss_reg + trust_region_weight * torch.mean(torch.relu(dist_tr - trust_region_radius).pow(2))

                loss_track = float((loss_phys + loss_reg).item())
                loss = loss_phys + loss_reg + (0.30 * torch.nn.functional.cross_entropy(aux["lobe_logits"], idx_lock) if is_hard else 0.0)

                min_track_ep = min(6, num_epochs - 1) if start_hard else hard_start
                if is_hard and epoch >= min_track_ep and loss_track < best_hard_loss:
                    best_hard_loss = loss_track
                    best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                    mean_ts = float(torch.sum(t_solver.area_weights_norm_t * T_s).item())
                    p12_ts = float(torch.pow(torch.sum(t_solver.area_weights_norm_t * torch.pow(torch.clamp(T_s, min=1e-12), 12.0)), 1.0 / 12.0).item())
                    best_state = {
                        "lattice_mode": cfg.lattice_mode,
                        "reynolds": float(cfg.reynolds),
                        "w_T": float(cfg.w_T),
                        "cell_scale_eps": eps_c,
                        "shape_params_6": torch.stack([a, b, m, n1, n2, n3], dim=1).detach().cpu().numpy().copy(),
                        "theta": theta.detach().cpu().numpy().copy(),
                        "C00": C00.detach().cpu().numpy().copy(),
                        "C11": C11.detach().cpu().numpy().copy(),
                        "C01": C01.detach().cpu().numpy().copy() if C01 is not None else np.zeros(B, dtype=np.float64),
                        "solid_vf": solid_vf.detach().cpu().numpy().copy(),
                        "logC_std_per_elem": logC_std.detach().cpu().numpy().copy(),
                        "J_NS": float(J_ns.item()),
                        "J_T": float(J_T.item()),
                        "mean_T_s": mean_ts,
                        "p12_T_s": p12_ts,
                        "max_T_s": float(T_s.max().item()),
                        "Gamma": float(torch.sum(elem_perim).item()),
                        "fluid_vf": float(torch.mean(1.0 - solid_vf).item()),
                    }

                if epoch in (0, num_epochs - 1):
                    print(
                        f"  [NS-CHT Re={int(cfg.reynolds):3d} {cfg.lattice_mode:19s}] Ep {epoch:3d}/{num_epochs-1} | "
                        f"J_NS={J_ns.item():7.1f} | maxTs={T_s.max().item():.4f} | G={torch.sum(elem_perim).item():5.1f} | "
                        f"print={100.0*float((solid_vf>=0.03).double().mean().item()):5.1f}%",
                        flush=True,
                    )

                if epoch < num_epochs - 1:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                    optimizer.step()
                    scheduler.step()
        finally:
            torch.set_num_threads(prev_threads)

        return {"final": best_state, "state_dict": best_sd, "elapsed_sec": float(time.time() - t0)}

    # =========================================================================
    # STAGE 1: High-Speed Macro Differentiable Adjoint Warm-Start
    # =========================================================================
    def stage1_macro_adjoint(self, cfg: FlagshipConfig) -> Dict:
        """Run Stage-1 fast macro adjoint optimization (Isothermal Stokes OR High-Re NS 3-Hotspot CHT)."""
        mesh = Q2Q1Mesh(cfg.nelx, cfg.nely, BoundingBox(0.0, 0.0, cfg.lx, cfg.ly))
        base_surr = self._get_surrogate(cfg.lattice_mode)

        if cfg.physics_mode == "isothermal_stokes":
            eps_c = 1.0 if cfg.cell_scale_eps is None else float(cfg.cell_scale_eps)
            sg_vs = cfg.resolve_sparse_gate(eps_c)
            solver = FastFluidSolver(mesh, cfg.problem, cell_scale_eps=eps_c, sparse_gate_vs=sg_vs)
            opt_kwargs = dict(
                mode="smooth_low_m",
                lattice_mode=cfg.lattice_mode,
                num_epochs=cfg.stage1_epochs,
                lr=cfg.stage1_lr,
                alpha0=cfg.alpha0,
                del_alpha=cfg.del_alpha,
                constraint_type=cfg.constraint_type,
                desired_vol_frac=cfg.desired_vol_frac,
                desired_perimeter=cfg.desired_perimeter,
                sym_x_axis=cfg.resolve_sym_x(),
                sym_y_axis=False,
                nn_seed=cfg.nn_seed,
                cell_scale_eps=eps_c,
                sparse_gate_vs=sg_vs,
                init_state_dict=cfg.init_state_dict,
                re_init_j0_epoch=None if cfg.init_state_dict is not None else 20,
                print_every=max(1, cfg.stage1_epochs - 1),
            )
            if cfg.max_radius is not None:
                opt_kwargs["max_radius"] = float(cfg.max_radius)
            if cfg.min_radius is not None:
                opt_kwargs["min_radius"] = float(cfg.min_radius)
            opt_cfg = DirectOptConfig(**opt_kwargs)
            res = run_direct_geom_optimization(solver, base_surr, opt_cfg)
            audit = self.audit_isothermal_150x150(solver, res["final"], cfg)
            solver.close()
            res["audit_150"] = audit
            res["opt_cfg"] = opt_cfg
            return res

        # Coupled High-Re Navier-Stokes-Forchheimer + 2-Layer SUPG 3-Hotspot CHT!
        eps_c = (cfg.lx / cfg.nelx) if cfg.cell_scale_eps is None else float(cfg.cell_scale_eps)
        sg_vs = cfg.resolve_sparse_gate(eps_c)
        ns_solver = FastNSFluidSolver(
            mesh, cfg.problem, reynolds=cfg.reynolds, cell_scale_eps=eps_c, sparse_gate_vs=sg_vs
        )
        t_solver = FastThermalSolver(
            mesh, cfg.problem, peclet=cfg.peclet, k_base_tb=cfg.k_base_tb, q_base=make_multihotspot_flux
        )
        # Compute empty-die reference scaling (identical to Step 21!)
        with torch.no_grad():
            c_open = torch.full((mesh.num_elems,), 1.0e4, dtype=torch.float64)
            z_zero = torch.zeros(mesh.num_elems, dtype=torch.float64)
            J_ref_t, S_ref = ns_solver.solve_and_objective_tensor(c_open, c_open, z_zero, solid_vf=z_zero, c_F=0.0, cell_scale_eps=eps_c)
            h_ref = compute_h_eff_torch(z_zero, z_zero, h_lat=cfg.h_lat)
            k_ref = maxwell_garnett_2d_conductivity(z_zero, k_f=K_F_DEFAULT, k_s=K_S_DEFAULT)
            JT_ref_t, _, _ = t_solver.solve_and_objective(S_ref, h_ref, k_ref, p_norm=12.0, p_norm_weight=0.70)
            J_ref = float(J_ref_t.item())
            JT_ref = float(JT_ref_t.item())

        res = self._run_ns_hotspot_adjoint(
            ns_solver, t_solver, base_surr, cfg, J_ref=J_ref, JT_ref=JT_ref,
            num_epochs=cfg.stage1_epochs, lr=cfg.stage1_lr,
        )
        audit = self.audit_ns_hotspot_150x150(ns_solver, t_solver, res["final"], cfg)
        ns_solver.close()
        t_solver.close()
        res["audit_150"] = audit
        res["J_ref"] = J_ref
        res["JT_ref"] = JT_ref
        return res

    # =========================================================================
    # STAGE 1.5: DKL-GP Calibration + Online TR-Adjoint + Printability Barrier
    # =========================================================================
    def stage15_tr_adjoint_heal(self, cfg: FlagshipConfig, stage1_res: Dict) -> Dict:
        """Online Trust-Region Adjoint Healing + Differentiable Printability Protection at locked terminal penalty."""
        t0 = time.time()
        mesh = Q2Q1Mesh(cfg.nelx, cfg.nely, BoundingBox(0.0, 0.0, cfg.lx, cfg.ly))
        ens_cur = copy.deepcopy(self._get_surrogate(cfg.lattice_mode))
        pool = self._get_anchor_pool(cfg.lattice_mode)
        is_global = cfg.lattice_mode.startswith("hex_global")
        is_ep = cfg.lattice_mode.endswith("eq_pitch")
        perm_scale = float(np.sqrt(3.0) / 2.0) if is_ep else 1.0

        if cfg.lattice_mode == "square" and cfg.use_dkl_calibration:
            surr_cur: torch.nn.Module = DKLCalibratedGeomSurrogate(ens_cur, use_dkl=True)
            surr_cur.fit_residual_gp(pool["sp6"], pool["c00"], pool["c11"], max_landmarks=360, gp_steps=50)
        else:
            surr_cur = ens_cur

        # Track anchor + online verified cells (prevents catastrophic forgetting!)
        online_sp6 = [pool["sp6"]]
        online_th = [pool["theta"]] if is_global else []
        online_c00 = [pool["c00"]]
        online_c11 = [pool["c11"]]
        online_c01 = [pool["c01"]] if is_global else []
        n_anchor = len(pool["c00"])

        res_cur = stage1_res
        tr_radius = 0.25
        tr_log = []
        total_online_fea = 0

        if cfg.physics_mode == "isothermal_stokes":
            eps_c = 1.0 if cfg.cell_scale_eps is None else float(cfg.cell_scale_eps)
            sg_vs = cfg.resolve_sparse_gate(eps_c)
            solver = FastFluidSolver(mesh, cfg.problem, cell_scale_eps=eps_c, sparse_gate_vs=sg_vs)
            opt_cfg0: DirectOptConfig = copy.deepcopy(stage1_res["opt_cfg"])
            alpha_terminal = opt_cfg0.alpha0 + (opt_cfg0.num_epochs - 1) * opt_cfg0.del_alpha
            fab_w = cfg.min_solid_vf_weight * (cfg.hex_printability_boost if cfg.lattice_mode.startswith("hex") else 1.0)

            for r in range(cfg.tr_outer_rounds):
                fin = res_cur["final"]
                sp6_cur = fin["shape_params_6"]
                th_cur = fin["theta"]
                unc_cur = fin["logC_std_per_elem"]
                sel = select_turbo_al_batch(sp6_cur, unc_cur, sp6_cur, n_select=cfg.cells_per_round, tr_radius=0.35, seed=cfg.nn_seed + r)
                c00_s, c11_s, c01_s, _, _ = self._homogenize_cells(cfg.lattice_mode, sp6_cur[sel], th_cur[sel])
                total_online_fea += len(sel)

                e0 = 100.0 * np.abs(fin["C00"][sel] - (perm_scale * c00_s + 1e-6)) / np.maximum(perm_scale * c00_s, 1e-12)
                e1 = 100.0 * np.abs(fin["C11"][sel] - (perm_scale * c11_s + 1e-6)) / np.maximum(perm_scale * c11_s, 1e-12)
                p90_s = float(max(np.percentile(e0, 90), np.percentile(e1, 90)))
                if p90_s <= 2.5:
                    tr_radius = min(0.60, tr_radius * 1.6); action = "EXPAND"
                else:
                    tr_radius = max(0.08, tr_radius * 0.55); action = "CONTRACT+HEAL"
                tr_log.append({"round": r + 1, "queried": int(len(sel)), "p90_err_pct": p90_s, "tr_radius": tr_radius, "action": action})
                print(f"    [Stage-1.5 TR Round {r+1}] Queried {len(sel)} cells | P90={p90_s:.2f}% -> {action} (L={tr_radius:.3f})", flush=True)

                online_sp6.append(sp6_cur[sel]); online_c00.append(c00_s); online_c11.append(c11_s)
                if is_global:
                    online_th.append(th_cur[sel]); online_c01.append(c01_s)
                sp_aug = np.vstack(online_sp6); c00_aug = np.concatenate(online_c00); c11_aug = np.concatenate(online_c11)
                w_aug = np.ones(len(sp_aug), dtype=np.float64); w_aug[n_anchor:] = 20.0

                if cfg.lattice_mode == "square":
                    ens_cur = train_geom_resnet_ensemble(
                        sp_aug, c00_aug, c11_aug, epochs=22, batch_size=256, lr=2.5e-4,
                        sample_weights=w_aug, huber_beta=0.005, mse_weight=0.5, num_threads=4, warm_start=ens_cur,
                    )
                    if cfg.use_dkl_calibration:
                        surr_cur = DKLCalibratedGeomSurrogate(ens_cur, use_dkl=True)
                        surr_cur.fit_residual_gp(sp_aug, c00_aug, c11_aug, max_landmarks=360, gp_steps=45)
                    else:
                        surr_cur = ens_cur
                elif is_global:
                    ens_cur = train_hex_global_ensemble(
                        sp_aug, np.concatenate(online_th), c00_aug, c11_aug, np.concatenate(online_c01),
                        use_d6_augment=True, epochs=12, batch_size=1024, lr=2.0e-4,
                        sample_weights=w_aug, num_threads=4, warm_start=ens_cur,
                    )
                    surr_cur = ens_cur
                else:
                    ens_cur = train_hex_local_ensemble(
                        sp_aug, c00_aug, c11_aug, epochs=18, batch_size=256, lr=2.5e-4,
                        sample_weights=w_aug, num_threads=4, warm_start=ens_cur,
                    )
                    surr_cur = ens_cur

                cfg_r = copy.deepcopy(opt_cfg0)
                cfg_r.num_epochs = cfg.tr_polish_epochs
                cfg_r.lr = cfg.tr_polish_lr
                cfg_r.alpha0 = alpha_terminal
                cfg_r.del_alpha = 0.0
                cfg_r.init_state_dict = res_cur["state_dict"]
                cfg_r.lcb_kappa = cfg.lcb_kappa if cfg.use_lcb else 0.0
                cfg_r.min_solid_vf = cfg.min_solid_vf
                cfg_r.min_solid_vf_weight = fab_w
                cfg_r.trust_region_anchor_sp6 = sp6_cur
                cfg_r.trust_region_radius = tr_radius
                cfg_r.trust_region_weight = 2.0
                cfg_r.lock_hard_lobes_ce = 0.25
                cfg_r.start_hard = True
                cfg_r.re_init_j0_epoch = None
                cfg_r.print_every = max(1, cfg.tr_polish_epochs - 1)
                res_cur = run_direct_geom_optimization(solver, surr_cur, cfg_r)

            audit = self.audit_isothermal_150x150(solver, res_cur["final"], cfg)
            solver.close()
            res_cur["audit_150"] = audit
            res_cur["tr_log"] = tr_log
            res_cur["total_online_fea"] = total_online_fea
            res_cur["opt_cfg"] = opt_cfg0
            res_cur["stage15_sec"] = float(time.time() - t0)
            return res_cur

        # Coupled High-Re Navier-Stokes-Forchheimer + 3-Hotspot CHT Stage-1.5 Online TR-Adjoint!
        eps_c = (cfg.lx / cfg.nelx) if cfg.cell_scale_eps is None else float(cfg.cell_scale_eps)
        sg_vs = cfg.resolve_sparse_gate(eps_c)
        ns_solver = FastNSFluidSolver(
            mesh, cfg.problem, reynolds=cfg.reynolds, cell_scale_eps=eps_c, sparse_gate_vs=sg_vs
        )
        t_solver = FastThermalSolver(
            mesh, cfg.problem, peclet=cfg.peclet, k_base_tb=cfg.k_base_tb, q_base=make_multihotspot_flux
        )
        J_ref = stage1_res["J_ref"]
        JT_ref = stage1_res["JT_ref"]

        for r in range(cfg.tr_outer_rounds):
            fin = res_cur["final"]
            sp6_cur = fin["shape_params_6"]
            th_cur = fin["theta"]
            unc_cur = fin["logC_std_per_elem"]
            sel = select_turbo_al_batch(sp6_cur, unc_cur, sp6_cur, n_select=cfg.cells_per_round, tr_radius=0.35, seed=cfg.nn_seed + r)
            c00_s, c11_s, c01_s, _, _ = self._homogenize_cells(cfg.lattice_mode, sp6_cur[sel], th_cur[sel])
            total_online_fea += len(sel)

            e0 = 100.0 * np.abs(fin["C00"][sel] - (perm_scale * c00_s + 1e-6)) / np.maximum(perm_scale * c00_s, 1e-12)
            e1 = 100.0 * np.abs(fin["C11"][sel] - (perm_scale * c11_s + 1e-6)) / np.maximum(perm_scale * c11_s, 1e-12)
            p90_s = float(max(np.percentile(e0, 90), np.percentile(e1, 90)))
            if p90_s <= 2.5:
                tr_radius = min(0.60, tr_radius * 1.6); action = "EXPAND"
            else:
                tr_radius = max(0.08, tr_radius * 0.55); action = "CONTRACT+HEAL"
            tr_log.append({"round": r + 1, "queried": int(len(sel)), "p90_err_pct": p90_s, "tr_radius": tr_radius, "action": action})
            print(f"    [Stage-1.5 NS-CHT TR Round {r+1}] Queried {len(sel)} cells | P90={p90_s:.2f}% -> {action} (L={tr_radius:.3f})", flush=True)

            online_sp6.append(sp6_cur[sel]); online_c00.append(c00_s); online_c11.append(c11_s)
            if is_global:
                online_th.append(th_cur[sel]); online_c01.append(c01_s)
            sp_aug = np.vstack(online_sp6); c00_aug = np.concatenate(online_c00); c11_aug = np.concatenate(online_c11)
            w_aug = np.ones(len(sp_aug), dtype=np.float64); w_aug[n_anchor:] = 20.0

            if cfg.lattice_mode == "square":
                ens_cur = train_geom_resnet_ensemble(
                    sp_aug, c00_aug, c11_aug, epochs=20, batch_size=256, lr=2.5e-4,
                    sample_weights=w_aug, huber_beta=0.005, mse_weight=0.5, num_threads=4, warm_start=ens_cur,
                )
                if cfg.use_dkl_calibration:
                    surr_cur = DKLCalibratedGeomSurrogate(ens_cur, use_dkl=True)
                    surr_cur.fit_residual_gp(sp_aug, c00_aug, c11_aug, max_landmarks=360, gp_steps=45)
                else:
                    surr_cur = ens_cur
            elif is_global:
                ens_cur = train_hex_global_ensemble(
                    sp_aug, np.concatenate(online_th), c00_aug, c11_aug, np.concatenate(online_c01),
                    use_d6_augment=True, epochs=10, batch_size=1024, lr=2.0e-4,
                    sample_weights=w_aug, num_threads=4, warm_start=ens_cur,
                )
                surr_cur = ens_cur
            else:
                ens_cur = train_hex_local_ensemble(
                    sp_aug, c00_aug, c11_aug, epochs=18, batch_size=256, lr=2.5e-4,
                    sample_weights=w_aug, num_threads=4, warm_start=ens_cur,
                )
                surr_cur = ens_cur

            res_cur = self._run_ns_hotspot_adjoint(
                ns_solver, t_solver, surr_cur, cfg, J_ref=J_ref, JT_ref=JT_ref,
                num_epochs=cfg.tr_polish_epochs, lr=cfg.tr_polish_lr,
                init_state_dict=res_cur["state_dict"],
                min_solid_vf=cfg.min_solid_vf,
                min_solid_vf_weight=cfg.min_solid_vf_weight,
                trust_region_anchor_sp6=sp6_cur,
                trust_region_radius=tr_radius,
                trust_region_weight=1.5,
                start_hard=True,
            )

        audit = self.audit_ns_hotspot_150x150(ns_solver, t_solver, res_cur["final"], cfg)
        ns_solver.close()
        t_solver.close()
        res_cur["audit_150"] = audit
        res_cur["tr_log"] = tr_log
        res_cur["total_online_fea"] = total_online_fea
        res_cur["J_ref"] = J_ref
        res_cur["JT_ref"] = JT_ref
        res_cur["stage15_sec"] = float(time.time() - t0)
        return res_cur

    # =========================================================================
    # STAGE 2: Real Full-Scale Explicit Stokes / Explicit NS-CHT Hybrid TuRBO
    # =========================================================================
    def stage2_explicit_turbo_refine(
        self, cfg: FlagshipConfig, prev_res: Dict, mode: Optional[str] = None
    ) -> Dict:
        """Directly refine Stage-1/1.5 design on REAL full-scale explicit Stokes OR explicit NS+2-Layer CHT."""
        m_str = cfg.stage2_mode if mode is None else mode
        mesh = Q2Q1Mesh(cfg.nelx, cfg.nely, BoundingBox(0.0, 0.0, cfg.lx, cfg.ly))
        fin = prev_res["final"]

        if cfg.physics_mode == "isothermal_stokes":
            if cfg.lattice_mode == "square":
                base_sp6 = fin["shape_params_6"]
                base_th = fin["theta"]
                centers = None
                sc_phys = None
            else:
                centers, sc_phys, _ = build_lattice_centers_and_scale(
                    cfg.lattice_mode, cfg.nelx, cfg.lx, cfg.ly, boundary_clip=cfg.hex_boundary_clip
                )
                eval_cfg = DirectOptConfig(
                    mode="smooth_low_m", lattice_mode=cfg.lattice_mode,
                    sym_x_axis=cfg.resolve_sym_x(), sym_y_axis=False, nn_seed=cfg.nn_seed,
                )
                base_sp6, base_th = evaluate_direct_shape_net_at_points(prev_res["state_dict"], mesh, eval_cfg, centers)
            fs_solver = FastExplicitStokesSolver(
                cfg.problem, cfg.nelx, cfg.nely, sub_res=cfg.stage2_sub_res, lx=cfg.lx, ly=cfg.ly,
                clear_io_cols=True, centers_xy=centers, shape_scale_phys=sc_phys,
            )
            d0 = fs_solver.solve_from_params(base_sp6, base_th, return_fields=True)
            basis = SpatialPerturbationBasis(
                mesh, base_sp6, base_th,
                sym_x_axis=cfg.resolve_sym_x(),
                base_umag=d0["U_mag"],
                centers_xy=centers,
                base_diss_density=d0.get("diss_density") if cfg.stage2_use_diss_basis else None,
                preserve_printability_floor=cfg.stage2_preserve_print_floor,
            )
            res2 = run_hybrid_fullscale_refinement(
                fs_solver, basis, desired_perimeter=cfg.desired_perimeter, mode=m_str, acq="ucb",
                max_evals=cfg.stage2_max_evals, enforce_printability=True, seed=cfg.stage2_seed,
            )
            fs_solver.close()
            if centers is not None:
                res2["centers_xy"] = centers
                res2["shape_scale_phys"] = sc_phys
            return res2

        # Coupled High-Re Explicit Navier-Stokes + 2-Layer 3-Hotspot CHT (Square OR Staggered Hexagonal!)
        centers, sc_phys, _ = build_lattice_centers_and_scale(
            cfg.lattice_mode, cfg.nelx, cfg.lx, cfg.ly, boundary_clip=cfg.hex_boundary_clip
        )
        if cfg.lattice_mode == "square":
            base_sp6 = fin["shape_params_6"]
            base_th = fin["theta"]
        else:
            eval_cfg = DirectOptConfig(
                mode="smooth_low_m", lattice_mode=cfg.lattice_mode,
                sym_x_axis=cfg.resolve_sym_x(), sym_y_axis=False, nn_seed=cfg.nn_seed,
            )
            base_sp6, base_th = evaluate_direct_shape_net_at_points(prev_res["state_dict"], mesh, eval_cfg, centers)

        cht_solver = FastExplicitThermalNSCHTSolver(
            centers, sc_phys, reynolds=cfg.reynolds, peclet=cfg.peclet, k_base_tb=cfg.k_base_tb,
            k_f=K_F_DEFAULT, k_s=K_S_DEFAULT, h_pin=H_PIN_DEFAULT, q_base=make_multihotspot_flux,
            nx=cfg.stage2_cht_res, ny=cfg.stage2_cht_res, lx=cfg.lx, ly=cfg.ly, clear_io_cols=True,
        )
        d0 = cht_solver.solve_from_params(base_sp6, base_th, return_fields=True, cache_as_base=True)
        basis = ThermalFluidPerturbationBasis(
            centers, base_sp6, base_th, base_umag=d0["U_mag"], base_Ts=d0["T_s"], lx=cfg.lx, ly=cfg.ly
        )
        res2 = run_hybrid_thermal_cht_refinement(
            cht_solver, basis, w_T=cfg.w_T, mode=m_str, acq="ucb",
            max_evals=cfg.stage2_max_evals, enforce_printability=True, seed=cfg.stage2_seed,
        )
        cht_solver.close()
        res2["centers_xy"] = centers
        res2["shape_scale_phys"] = sc_phys

        # Optional 300x300 full-resolution independent ground-truth cross-verification (before & after!)
        if cfg.verify_stage2_at_300:
            v300 = {}
            for tag, sp_v, th_v in [("before", base_sp6, base_th), ("after", res2["best_sp6"], res2["best_theta"])]:
                polys_v, G_v, vf_v, uvf_v = build_physical_polygons(centers, sp_v, th_v, sc_phys, cfg.lx, cfg.ly)
                fs_ns = solve_explicit_diffuser_ns_from_polygons(
                    polys_v, reynolds=cfg.reynolds, nx=300, ny=300, lx=cfg.lx, ly=cfg.ly, clear_io_cols=True
                )
                fs_cht = solve_explicit_2layer_cht(
                    fs_ns["ux"], fs_ns["uy"], fs_ns["fluid_mask"], lx=cfg.lx, ly=cfg.ly,
                    peclet=cfg.peclet, k_base_tb=cfg.k_base_tb, k_f=K_F_DEFAULT, k_s=K_S_DEFAULT,
                    h_pin=H_PIN_DEFAULT, q_base=make_multihotspot_flux,
                )
                v300[tag] = {
                    "J_fs": float(fs_ns["J_fullscale"]),
                    "max_T_s": float(fs_cht["max_T_s"]),
                    "p12_T_s": float(fs_cht["p12_T_s"]),
                    "mean_T_s": float(fs_cht["mean_T_s"]),
                    "J_T_fs": float(0.70 * fs_cht["p12_T_s"] + 0.30 * fs_cht["mean_T_s"]),
                    "Gamma_fs": float(G_v),
                    "fluid_vf": float(vf_v),
                    "printable_count": int(np.sum(uvf_v >= 0.03)),
                    "total_cells": int(len(uvf_v)),
                    "printable_pct": float(100.0 * np.mean(uvf_v >= 0.03)),
                    "U_mag": fs_ns["U_mag"],
                    "T_s": fs_cht["T_s"],
                    "fluid_mask": fs_ns["fluid_mask"],
                }
            res2["verify_300"] = v300
        return res2

    # =========================================================================
    # END-TO-END ORCHESTRATOR: Stage-1 -> Stage-1.5 -> Stage-2
    # =========================================================================
    def run_pipeline(self, cfg: FlagshipConfig) -> Dict:
        t0 = time.time()
        cfg_ser = {}
        for k, v in asdict(cfg).items():
            if k == "init_state_dict":
                cfg_ser[k] = v is not None
            elif isinstance(v, (FluidProblem, ConstraintType)):
                cfg_ser[k] = v.name
            else:
                cfg_ser[k] = v
        out = {"config": cfg_ser}
        print(f"\n=== [Flagship Engine] {cfg.physics_mode} | {cfg.problem.name} | {cfg.lattice_mode} ===", flush=True)

        s1 = self.stage1_macro_adjoint(cfg)
        out["stage1"] = s1
        cur = s1

        if cfg.enable_stage15:
            s15 = self.stage15_tr_adjoint_heal(cfg, s1)
            out["stage15"] = s15
            cur = s15

        if cfg.enable_stage2:
            s2 = self.stage2_explicit_turbo_refine(cfg, cur)
            out["stage2"] = s2

        out["total_sec"] = float(time.time() - t0)
        return out
