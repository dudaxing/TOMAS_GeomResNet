# TOMAS_GeomResNet

Full Python/MKL-PARDISO reproduction of **TOMAS** (*Padhy et al., 2024, Structural and Multidisciplinary Optimization — "TOMAS: topology optimization of multiscale fluid flow devices using variational auto-encoders and super-shapes"*) together with a **zero-bottleneck, physics-informed `Geom-ResNet v2-AL` surrogate** and a **3-head temperature-annealed smooth low-lobe microstructure family (`smooth_low_m`)**.

## Key Contributions & Highlights

1. **Exact Python + MKL PARDISO Stokes Homogenization & Macro Solver**
   - `tomas/homogenizer.py`: Exact port of `fluidHomogenization.m` verified to **12 significant digits** against MATLAB, achieving ~24.5 shapes/s via 16-worker parallel symmetric indefinite PARDISO (`mtype=-2`).
   - `tomas/fluid_solver.py`: Float64 Q2-Q1 Taylor-Hood Stokes-Brinkman solver with persistent PARDISO factorization and exact analytical adjoint back-substitution (`torch.autograd.Function`, FD gradient error `1e-9 ~ 1e-7`, 30–120× faster than original implementation).
2. **Eliminating the 10D → 2D VAE Surrogate Bottleneck**
   - Root-cause diagnosis (`scripts/08_surrogate_diagnosis.py`) proved that ~7,000 samples is sufficient, while compressing 6D super-shape geometry into a 2D VAE latent space causes severe Jensen's inequality / projection mismatch (`16.8%` median / `42.2%` P90 error on unseen shapes).
   - Replaced the 2D VAE bottleneck with an end-to-end differentiable **168-feature Physics-Informed `GeomResNetEnsemble` (`v2-AL`, 5 models)**:
     - Exact 256-angle differentiable shoelace solid volume fraction (`0.008%` error) and perimeter (`0.006%` error).
     - Stokes lubrication slit conductance $\text{gap}^3 / (L + 0.05)$, Kozeny-Carman proxy $\varepsilon^3 / p^2$, inertia moments, and 6-fold anisotropy harmonics.
     - Two-stage targeted & closed-loop optimizer active learning (`11,199` exact $150 \times 150$ homogenized samples).
3. **Smooth Low-Lobe Compromise Family (`smooth_low_m`)**
   - Restricts microstructures to star-free, cusp-free geometries: $m_{\text{eff}} \in \{2, 4, 6\}$ with $n_1 \in [2, 10],\; n_2, n_3 \in [2, 8]$.
   - Uses **3 independent per-lobe shape heads + bounded-logit temperature-annealed Softmax** with final hard discrete projection, enabling automatic spatial adaptation (streamlined $m_{\text{eff}}=4$ guide-vanes/ellipses in high-speed channels + plump rounded $m_{\text{eff}}=6$ trefoils/6-lobe fins in low-speed boundary zones).

---

## Surrogate Accuracy Progression

| Surrogate Architecture | Unseen Held-Out Audit | Flow-Axis ($C_{11}$ / $C_{\text{major}}$) Cell Error on Final Designs | Macro Power $J$ Error vs. True $150\times 150$ FEA |
| :--- | :--- | :---: | :---: |
| **Baseline 2D VAE (Paper)** | $C_{00}$ Med `16.76%` (P90 `42.16%`), $R^2=0.9621$ | — | — |
| **Calibrated 2D VAE (On-Manifold)** | $C_{00}$ Med `2.83%` (P90 `14.51%`), $R^2=0.9975$ | `0.72% – 4.03%` | `0.04% – 0.93%` |
| **Geom-ResNet v1 (3-Ensemble, 6,899)** | $C_{00}$ Med `1.00%` (P90 `3.98%`), $R^2=0.99947$ | `1.32% – 5.70%` | `0.36% – 2.60%` |
| **Geom-ResNet v2-AL (5-Ensemble, 11,199)** | Full 6D: **`0.85%–0.95%`** ($R^2=0.99954$)<br>400 Extreme Smooth: **`0.40%–0.46%`** (P90 `1.51%`) | **`0.20% – 0.45%`**<br>(Tensor Frob: **`0.23% – 0.45%`**) | **`0.019% – 0.16%`** |

![Active Learning Error Crushing](figures/fig_v2_al_error_crushing.png)

---

## Multiscale Optimization Benchmarks (Fresh Unseen Seed `nn_seed=2026`)

| Benchmark | Paper Ref | `smooth_m2` ($m_{\text{eff}}=2$) | **`smooth_low_m`** ($m_{\text{eff}} \in \{2,4,6\}$) |
| :--- | :---: | :---: | :---: |
| **Bent Pipe Vol ($v_f \le 0.75$)** | $J = 9.61$ | $J = 8.38$ (err `0.02%`) | **$J = 8.14$** (err `0.045%`, Frob `0.30%`) |
| **Bent Pipe Area ($\Gamma \ge 75.69$)** | $J = 7.56$ | **$J = 7.23$** ($\Gamma=75.3$, err `0.05%`) | $J = 7.46$ ($\Gamma=79.85$, err `0.06%`, Frob `0.43%`) |
| **Diffuser Pareto ($\Gamma = 50 \to 80$)** | `22.1 → 25.5 → 32.5 → 39.0` | `23.8 → 29.3 → 37.9 → 53.2` (ceiling $\Gamma \approx 71.2$) | **`20.60 → 23.71 → 27.88 → 40.91`** (reaches **$\Gamma = 80.28$**, err `0.06%–0.16%`) |
| **Bifurcated Pipe ($\Gamma \ge 70$)** | — | $J = 27.32$ (err `0.02%`, **249/256 printable**) | **$J = 25.02$** (err `0.08%`, 166/256 printable) |

### Visual Showcase

![Diffuser Smooth Low-Lobe Pareto](figures/fig_smooth_low_m_diffuser_pareto.png)
![Bent Pipe Comparison](figures/fig_smooth_low_m_bent_pipe.png)
![Bifurcated Pipe Comparison](figures/fig_smooth_low_m_bifurcated.png)

---

## Unified 4-Stage Flagship Multiscale Thermal-Fluid Engine (`feat/flagship-thermal-fluid-engine`)

Fuses **both lineages** (`main` + `hexagonal-lattice` + `eps-scaling-thermal` + `navier-stokes-hotspot` **and** `mi-vae-turbo-bo` A+B+C+D) into a single modular API ([tomas/flagship_engine.py](tomas/flagship_engine.py)) plus a reusable-PARDISO explicit Navier-Stokes + 2-Layer 3-Hotspot CHT solver (`FastExplicitThermalNSCHTSolver`, verified to **`9.69e-16` / `3.41e-14`** against full reference solvers, `3.5×` faster) and a **compact 6D thermo-fluid active perturbation subspace**:

1. **Stage-0 (Cross-Topology Unit-Cell Discovery)**: `MI-SDF-VAE` + `TuRBO-1 (ARD-RBF)` discovers a multi-connected triple-slotted curved hydrofoil ($\Gamma=1.379 \ge 1.35$, $v_s=0.164 \le 0.30$, $\mathrm{tr}(C)=0.0218$) in `18.3s` where **`0 / 600`** smooth super-shapes are feasible.
2. **Stage-1 → Stage-1.5 (Online TR-Adjoint + Differentiable Printability Protection)**:
   - **Isothermal Bifurcated ($\Gamma=70$, $256\times 256$)**: slashes tensor Frob P90 error **`-55%`** (`2.68% -> 1.20%`) and lifts printability **`+23.0pp`** (`64.5% -> 87.5%`, `224/256`, $\Gamma=70.04$).
   - **High-$Re$ ($Re=150$, $Pe=80$) 3-Hotspot `Square Inline` ($300\times 300$)**: lifts printability **`+38.2pp`** (`59.6% -> 97.8%`, `220/225`) and cools peak hotspot `-11.3%` (`0.0583 -> 0.0517`).
   - **High-$Re$ ($Re=150$, $Pe=80$) 3-Hotspot `Hex-Global Eq-Pitch` ($300\times 300$)**: slashes 60° Hex tensor Frob P90 error **`-69%`** (`5.88% -> 1.82%`), lifts printability **`+38.5pp`** (`45.3% -> 83.8%`), and cools peak hotspot `-17.6%` (`0.0646 -> 0.0532`).
3. **Stage-2 (Compact 6D Explicit NS-CHT `Hybrid TuRBO-1` — Strict Down-and-Left Triple-Pareto Dominance)**:
   - On `Re=150` `Hex-Global Eq-Pitch` (`240×240` explicit NS-CHT ablation, 52 evals): **`Hybrid TuRBO-1` (`obj=0.9671`)** decisively beats `Global-BO` (`0.9781`) and `Sobol` (`1.0081`, `0.0%`).
   - **Independent $300\times 300$ Ground-Truth Cross-Verification**:
     - **`Hex-Global Eq-Pitch`**: cuts real explicit pumping power **`-9.7%`** vs Stage-1.5 (`2107.9 -> 1903.0`), cools peak hotspot even further (`0.0532 -> 0.0527`, **`-18.4%`** vs Stage-1; `max|u|: 4.26 -> 3.23`), and maintains `83.8%` printability (`-24.1%` lower pumping power than `Square S2`!).
     - **`Square Inline`**: simultaneously cuts pumping power (`2541.6 -> 2505.7`, `-1.4%`), cools peak hotspot (`0.0517 -> 0.0516`, `-11.5%` vs Stage-1), and raises printability (`97.8% -> 98.7%`, `222/225`).

![Flagship 4-Stage Quantitative Progression](figures/fig_flagship_4stage_progression.png)
![Flagship Explicit Ground-Truth Physics Showcase](figures/fig_flagship_explicit_fields_showcase.png)

---

## Branch `feat/mi-vae-turbo-bo`: Tian et al. (2024) 4-Module Hybrid Framework & Ablations

Inspired by *Tian et al. (2024, MGE Advances, 2(4):e79 — "High-dimensional Bayesian optimization for metamaterial design")*, this lineage adds four modular, independently ablated upgrades atop `main`:

1. **Module A — Cross-Topology 5-Family Physics-Aligned `MI-SDF-VAE` (`tomas/multi_topology.py`, `tomas/mi_vae.py`, `scripts/23_mi_sdf_vae_cross_topology.py`)**
   - Unifies **5 heterogeneous hydrodynamic topology families** (`SuperShape`, `Hydrofoil`, `HollowRing`, `SlottedDual`, `CrossLouver`) via analytical 2D SDFs on `[-1, 1]^2` (`3,000` exact $150\times 150$ Stokes homogenizations, zero catalog snapping).
   - Unbiased NWJ Mutual Information maximization (bounded smooth critic, $5\tanh(\cdot/5)$) reduces unseen 16D latent GP probe median permeability error by **`-21% / -27%`** (`3.11%/3.34% -> 2.45%/2.43%`) from NWJ alone, and **`-42% / -47%`** (`1.80%/1.76%`, $R^2=0.996$) with `MI+Sup`.
   - Tabular `dataset_7000` ablation reveals a sharp dimensional capacity boundary: NWJ cannot rescue an under-dimensional 2D bottleneck (`41.5% -> 46.9%`), but cuts 4D decoder error by **`-35% / -30%`** (`23.2%/20.7% -> 15.05%/14.54%`).
2. **Module B — Pure-PyTorch `DeepKernelGP` + `TuRBO-1 / TuRBO-3` Unit-Cell Inverse Design (`tomas/turbo_bo.py`, `scripts/24_turbo_unit_cell_inverse_design.py`)**
   - Across 10 unseen cross-topology targets (96 exact $150\times 150$ FEA calls each, zero snapping), **`TuRBO-1 + UCB + ARD-RBF`** achieves **`4.8×` lower objective MSE** and **`3.4×` lower permeability median error (`2.43%` vs `8.30%`)** than Global-BO, reaching `100%` tight convergence.
   - Ablation insight: on an already neural-embedded MI-SDF-VAE latent space at small local $N \le 96$, lean **ARD-RBF GP beats over-parameterized DKL-GP** (`Mean y = 0.00149` vs `0.00248`).
   - Constrained cross-topology discovery (`Gamma >= 1.35, v_s <= 0.30`): **0/600** smooth super-shapes satisfy this constraint, while `TuRBO-1 + MI-SDF-VAE` discovers slotted twin hydrofoils at $\Gamma=1.392, v_s=0.176, \mathrm{tr}(C)=0.0243$.
3. **Module C — Residual `DKL-GP` Calibration, `TuRBO-AL` & Trust-Region Adjoint (`tomas/geom_resnet_surrogate.py`, `tomas/geom_optimizer.py`, `scripts/25_trust_region_adjoint_and_al.py`)**
   - `Combined_DKL_Plus_Ens` fixes raw 5-ensemble overconfidence (`90%` CI coverage **`47.6% -> 95.8%`**) while preserving rank ordering (`Spearman = 0.27–0.29`).
   - On fair terminal-$\alpha$ 4-way ablations, online TR-Adjoint FEA healing (`C2`, 96 cells) simultaneously lowers true $J$, raises $\Gamma$, and cuts $C_{00}$/Frob P90 errors on both `Diffuser Gamma=80` and `Bifurcated Gamma=70`; adding the differentiable printability barrier (`C3`) cuts unprintable cells by **`4×`** on Bifurcated (`33.2% -> 8.2%`, `235/256` printable) and lowers tensor Frob P90 to **`1.75%`**.
4. **Module D — Hybrid Stage-1 Adjoint + Stage-2 Black-Box `TuRBO` Full-Scale Explicit Stokes Refinement (`tomas/hybrid_fullscale_turbo.py`, `scripts/26_hybrid_adjoint_turbo_fullscale.py`)**
   - Reuses a single MKL PARDISO symbolic analysis (`phase=11` once, `phase=23` ~`0.53–0.70s` per $300\times 300 / 256\times 256$ explicit Stokes solve) in a 16D flow-aligned spatial perturbation basis centered at Stage-1 (`w=0`).
   - Under strict zero-cheating triple-Pareto constraints ($\Gamma_{fs} \ge \Gamma_{D0}$, $\text{Printable} \ge \text{Printable}_{D0}$, 80 explicit evals, ~28–38s):
     - **Diffuser ($\Gamma=60$, $300\times 300$)**: `D3 Hybrid TuRBO-1` cuts real explicit pumping power **`-19.2%`** (`645.0 -> 521.0`) while raising $\Gamma_{fs}$ (`57.19 -> 58.15`, `+0.96`) and preserving `83.6%` printability (`Sobol`: `0.0%`, `Global-BO`: `-12.9%`, `TuRBO-3`: `-8.7%`).
     - **Diffuser ($\Gamma=80$, $300\times 300$)**: Flow-aligned jet-clearing seed immediately cuts real explicit power **`-14.6%`** (`2816.7 -> 2404.2`, `Gamma=75.93`, `98.7%` printable) in 1 evaluation, while all 4 Stage-2 searchers saturate at the dense-packing geometric wall (`fluid_vf=0.59`).
     - **Bifurcated ($\Gamma=70$, $256\times 256$)**: `D3 Hybrid TuRBO-1` cuts real explicit power **`-25.6%`** (`323.9 -> 241.1`) while raising both $\Gamma_{fs}$ (`70.57 -> 72.39`, `+1.82`) and printability (`67.2% -> 70.7%`, `+3.5%`), outperforming `Sobol` (`0.0%`), `Global-BO` (`-19.5%`), and `TuRBO-3` (`-23.7%`, `Gamma=80.26`, `77.0%` printable).

![Module A Cross-Topology MI-SDF-VAE Ablation](figures/fig_module_a_mi_sdf_vae_ablation.png)
![Module B TuRBO Unit-Cell Inverse Ablation](figures/fig_module_b_turbo_ablation.png)
![Module C TR-Adjoint Ablation](figures/fig_module_c_tr_adjoint_ablation.png)
![Module D Hybrid Full-Scale Explicit Stokes Ablation](figures/fig_module_d_hybrid_fullscale_ablation.png)
![Module D Explicit Stokes Flow Before vs After](figures/fig_module_d_explicit_fields_before_after.png)

---

## Hexagonal Lattice Branch (`feat/hexagonal-lattice`)

This branch systematically evaluates the hydrodynamic and multiscale optimization impact of replacing the Cartesian **Square** unit-cell arrangement with a **Staggered Hexagonal (Triangular) Lattice** ($\phi = 60^\circ$) across two lattice normalizations (**Equal Unit-Cell Area** $A_{\text{hex}}=1$ and **Equal Center-to-Center Pitch** $L_h=1$, $+15.47\%$ pillar density / $+7.46\%$ surface-area density) and two rotation paradigms:

1. **Phase 1 — `Hex-Local` (`HexLocalResNetEnsemble`, 6,000 shapes, 5-Ensemble)**: TOMAS-equivalent local-frame rotation $\mathbf{R}(\theta)\mathbf{C}_{\text{hex}}(0)^{-1}\mathbf{R}(\theta)^T$ for strict single-variable A/B comparison (`C00` Med `0.35%`, `C11` Med `0.28%`, Frob Med `0.37%`, $R^2=0.99955$).
2. **Phase 2 — `Hex-Global` (`HexGlobalTensorResNetEnsemble`, 3,600 base $\to$ 43,200 $12\times D_6$ symmetry-augmented shapes, 5-Ensemble)**: Globally fixed staggered hexagonal lattice with internal obstacle rotation $\theta_{\text{in}} \in [0, 2\pi)$ predicting a **guaranteed-SPD full $2\times 2$ symmetric permeability tensor** $(C_{00}, C_{11}, C_{01})$ (`0` SPD violations, `C00` Med `0.50%`, `C11` Med `0.56%`, Tensor Frob Med `1.15%`, $R^2=0.99987$).

### Key Hexagonal vs. Square Findings
- **Analytical & Unit-Cell Physics**: Verified against Sangani & Acrivos (1982) and Gebart (1992). Hexagonal equal-area packing delivers **$+2.0\%$ ($v_s=0.25$) $\to$ $+39\%$ ($v_s=0.50$) $\to$ $2.51\times$ ($v_s=0.65$) $\to$ $5.79\times$ ($v_s=0.72$)** higher permeability than square packing, and is nearly **$6\times$ more rotationally isotropic** (max local-frame rotation tensor mismatch `21.05%` vs Square's `119.94%`).
- **Multiscale Benchmarks (`smooth_low_m`, `nn_seed=2026`, 100% audited via $150\times 150$ FEA)**:
  - **Bent Pipe Area ($\Gamma \ge 75.69$)**: All 4 Hex modes beat Square (`7.46`) & Paper (`7.56`), reaching **$J = 7.10$** (`hex_global_eq_area`) and **$J = 7.11$** (`hex_local_eq_area`, err `0.09%`).
  - **Diffuser Pareto ($\Gamma = 80$)**: **`hex_global_eq_pitch` achieves $J = 38.27$** (err `0.85%`), beating both Square (`40.91`) and Paper Fig. 14 (`39.0`), while extending the `smooth_m2` ceiling from $\Gamma=71.2 \to 73.4$.
  - **Ground-Truth $300\times 300$ Explicit Staggered Stokes**: On explicit physical obstacles in $[0,2]^2$, staggered hexagonal arrays reduce peak jet velocity overshoot (`max|u| = 3.00` vs Square's `4.34` at $\Gamma=80$ for `hex_global_eq_pitch`) and substantially lower explicit viscous dissipation across most modes (`J_fs = 68.7–185.8` vs Square's `313.5` at $\Gamma=60$; `543.4–973.8` vs `1126.8` at $\Gamma=80$, with `hex_global_eq_area` at `1398.7`).

![Hexagonal Unit-Cell Physics](figures/fig_hex_unit_cell_physics.png)
![Hexagonal Diffuser Pareto](figures/fig_hex_diffuser_pareto.png)
![Hexagonal Explicit 300x300 Stokes](figures/fig_hex_fullscale_stokes_comparison.png)

---

## Physical $\varepsilon^2$ Scaling & Coupled Convective Heat Transfer (`feat/eps-scaling-thermal`)

Branched from `feat/hexagonal-lattice`, this extension addresses two fundamental multiscale physics challenges:

1. **Part A — Physical Two-Scale $\varepsilon^2$ Brinkman Scaling (`scripts/17_eps_scaling_verification_and_opt.py`)**
   - Restores exact physical micro-cell scaling $\mathbf{K}_{\text{phys}} = \varepsilon^2 \mathbf{C}_{\text{unit}}$ ($\mathbf{P}_{\text{phys}} = \frac{\mu}{\varepsilon^2}\mathbf{C}_{\text{unit}}^{-1}$) inside `FastFluidSolver` (default `cell_scale_eps=1.0` preserves 12-digit backward compatibility).
   - Verified across $\varepsilon = 2/N$ ($N \in \{6, 10, 15, 20\}$) against explicit fine-mesh Stokes (`0.23% – 2.01%` error on Square circles, `0.68% – 1.17%` on $30^\circ$ inclined blades with global SPD tensor vs `43% – 46%` for local-frame approximation).
   - Re-optimizing Diffuser ($\Gamma=60, 80$) at physical $\varepsilon=2/15$ slashes real $300\times 300$ explicit viscous dissipation by **`47% – 87%`** and collapses the multiscale energy gap to **`1.4% – 2.5%`** for `Hex Eq-Pitch` (`J_fs = 135.1` vs `J_hom_print = 136.9`, velocity $L_2 = 8.0\%$ at $\Gamma=80$).

2. **Part B — Differentiable 2-Layer Coupled Convective Heat Transfer (`tomas/thermal_solver.py`, `scripts/18`, `scripts/19`)**
   - Replaces TOMAS's artificial surface-area proxy ($\Gamma \ge \Gamma^*$) with a **two-way coupled 2-layer micro-pin-fin cold-plate PDE** (heated baseplate $T_s$ + SUPG-stabilized advective coolant $T_f$ on Q2 velocity nodes, exact MKL PARDISO transpose adjoint verified to `3.65e-9 ~ 2.33e-7`, `29.5 ms` per coupled fwd+bwd pass).
   - Series-parallel pin-fin conductance $h_{\text{eff}}(v_s, a_s) = G_f(1-v_s) + \frac{(G_s v_s)(h_{\text{lat}} a_s)}{G_s v_s + h_{\text{lat}} a_s}$ calibrated with **one single scalar** ($h_{\text{lat}} = 17.31$, **`2.10%` RMSE**) against first-principles $300\times 300$ explicit 2-layer CHT (`181,202` DOFs, zero empirical Nusselt correlation).
   - **Ground-Truth $300\times 300$ Explicit CHT Pareto Discovery**:
     - **Low-to-moderate pumping power ($J_{\text{fs}} \in [15, 500]$)**: Staggered Hexagonal dominates Square — `Hex-Global Eq-Pitch` cuts mean chip temp by `-15.2%` (`0.0949` vs `0.1119`) at matched $J_{\text{fs}} \approx 175$, while `Hex-Local Eq-Pitch` & `Hex-Global Eq-Area` cut pumping power by **`-50% to -55%`** at matched cooling ($\bar{T}_s \approx 0.110$).
     - **Ultra-high cooling ($J_{\text{fs}} > 1300$)**: Inline Square parallel micro-channels edge out staggered arrays (`Nu_fs = 33.75 → 38.64` vs `30.09 → 36.58`), achieving up to **3.5× Nusselt enhancement** over the empty diffuser (`Nu = 11.00`).

![Physical eps2 Verification](figures/fig_eps_asymptotic_convergence.png)
![Explicit CHT Pareto](figures/fig_thermal_explicit_cht_pareto.png)
![Explicit CHT Fields](figures/fig_thermal_explicit_cht_fields.png)

---

## High-Re Navier-Stokes Inertia & Asymmetric 3-Hotspot Chip Cooling (`feat/navier-stokes-hotspot`)

Branched from `feat/eps-scaling-thermal`, this extension upgrades both hydrodynamics and chip-level thermal targeting to high-Reynolds-number inertial flow and non-uniform multi-core hot-spot suppression:

1. **Nonlinear Navier-Stokes–Brinkman–Forchheimer Solver & Exact Adjoint (`tomas/ns_fluid_solver.py`)**
   - Full steady laminar inertial Q2-Q1 Taylor-Hood solver (`FastNSFluidSolver`) combining macro convective inertia $\rho(\mathbf{u}\cdot\nabla)\mathbf{u}$ (exact $3\times 3$ Gauss-Legendre Q2 quadrature) + smooth pore-scale Ward-Forchheimer drag $\rho \beta_F |\mathbf{u}|_\delta \mathbf{u}$ + $\varepsilon^2$-calibrated Brinkman tensor $\mathbf{P}_{\text{phys}}$.
   - Exact-Jacobian damped Newton-Raphson with warm-start & Reynolds continuation + exact nonlinear transpose adjoint $\mathbf{J}_T(\mathbf{S}^*)^T \boldsymbol{\lambda} = \partial L / \partial \mathbf{S}$ (`51 ms` per Re=300 coupled fwd+bwd pass; all 6 FD gradients `C00, C11, C01, vs, h_eff, k_eff` verified to `1.54e-8 – 1.68e-7`).
   - Ground-truth $300\times 300$ explicit stabilized Q1-Q1 Navier-Stokes Newton solver (`solve_explicit_diffuser_ns_from_polygons`) calibrated across $\mathrm{Re} \in \{0, 50, 150, 300\}$ (`c_F = 0.0278`, halving inertial multiplier RMSE from `4.73%` to `2.24%`).
2. **Asymmetric 3-Hotspot Multi-Core Die & Smooth $p$-Norm ($p=12$) Thermal Objective (`tomas/thermal_solver.py`, `scripts/20..22`)**
   - Models an asymmetric 3-core processor die ($q_{\text{bg}}=0.25$ + H1 `(0.65, 1.58)`, H2 `(1.42, 0.42)` dead-zone GPU core, H3 `(1.35, 1.38)`) with `sym_x_axis=False` so microstructures freely form asymmetric turning-vane louvers and bypass plenums.
   - Single-scalar calibrated thermal conductance ($h_{\text{lat}} = 41.43$ at $\mathrm{Pe}=80$) achieves **`1.35%` RMSE** across $\mathrm{Re} = 0..300$, and **`0.2% – 6.8%`** $T_{s,p12}$ agreement against $300\times 300$ explicit NS+CHT in the active cooling regime (`w_T ∈ {0.70, 0.85}`).
   - **Ground-Truth $300\times 300$ Explicit NS+CHT Pareto Discovery ($\mathrm{Re}=150, \mathrm{Pe}=80$)**:
     - Asymmetric pin-fin grading slashes peak hot-spot temperature by **`-70.8%`** (`0.1446 → 0.0422` for `Hex-Global Eq-Pitch` at `w_T=0.85`).
     - At `w_T=0.70`, both **`Hex-Global Eq-Pitch`** (`J_fs=1142, T_max=0.0531`, **`-15.8%` pumping power**) and **`Hex-Global Eq-Area`** (`J_fs=1279, T_max=0.0522`, **`-5.7%` power & `-3.7%` peak temp**) strictly dominate inline `Square` (`J_fs=1356, T_max=0.0542`) on real explicit Navier-Stokes + CHT physics!

![NS Forchheimer Calibration](figures/fig_ns_forchheimer_re_sweep.png)
![NS Multi-Hotspot Pareto](figures/fig_ns_multihotspot_pareto.png)
![Explicit 300x300 NS+CHT Verification](figures/fig_ns_explicit_pareto_and_cross_eval.png)
![Explicit 300x300 NS+CHT Physical Fields](figures/fig_ns_hotspot_explicit_fields.png)

---

## Next-Generation Extensions: Cross-Topology Macro Bridge, 3D Monolithic CHT & Unsteady NS Verification (`scripts/28–30`)

1. **Complete TOMAS Isothermal Flagship Suite (`scripts/28_flagship_isothermal_tomas_benchmarks.py`)**:
   - Benchmarks every classic Padhy et al. (2024) section (`Sec 3.1 – 3.7`) on `FlagshipThermalFluidEngine`, demonstrating Stage-2 `Hybrid TuRBO-1` explicit Stokes reductions of `-8.9%` (Square) and `-19.7%` (Hex-Global Eq-Pitch, `J_fs = 121.6` vs Square `262.6`) on Bifurcated $\Gamma=70$.
2. **Stage-0 → Macro Cross-Topology Adjoint Bridge (`tomas/cross_topology_macro.py`, `scripts/29_cross_topology_macro_bridge.py`)**:
   - Trains a **5-model float64 $D_4$-augmented guaranteed-SPD latent surrogate** (`MultiTopSDFLatentSurrogate`, 19,200 exact $D_4$ embeddings from `dataset_multitop_3000.npz`): **`C00` Med `0.53%`, `C11` Med `0.57%`, Frob Med `0.67%`, $R^2=0.99953/0.99961$, `0` SPD violations, FD grad err `3.41e-8`**.
   - Adds a differentiable **on-manifold distance anchor** over all 2,400 real encoded latents to prevent off-manifold drift while preserving cross-topology freedom:
     - **Diffuser ($\Gamma^*=80$)**: autonomously co-deploys **4 topological classes** (`175` Multi-Island Slotted Fins, `17` Genus-1 Hollow Rings, `7` Slender Foils/Crosses, `26` Compact Pillars) with `0.72%` macro $J$ audit error (`97.8%` printable).
     - **High-$Re$ ($Re=150, Pe=80$) 3-Hotspot Chip Cooling**: **`100.0%` printable (`225/225`)**, `0.89%` explicit-vs-homogenized pumping-power gap (`J_fs = 2616.6` vs `2640.2`), and **`max T_s = 0.0501`** on ground-truth $300\times 300$ explicit NS+CHT!
3. **Full 3D Monolithic CHT on Non-Uniform Stretched Meshes & 2D Implicit BDF2 Unsteady NS (`tomas/solver_3d.py`, `scripts/30_3d_cht_nonuniform_unsteady_ns.py`)**:
   - **3D Stretched Monolithic CHT**: `NonUniformRectMesh3D` (`12x12 x [2_base + 5_wall-clustered_ch]`) + `Fast3DStokesBrinkmanSolver` + `Fast3DCHTSolver` with exact two-way PARDISO adjoint (FD grad errors `1.78e-8 ~ 2.40e-7`). Resolves true 3D parabolic channel profiles and vertical pin-stem conduction (`k_z = (1-v_s)k_f + v_s k_s`), achieving `-11.2%` peak junction cooling on 3D Square (`J_3D=203.0`) and `-4.0%` lower pumping power on 3D Hex-Global (`J_3D=194.8`).
   - **Unsteady BDF2 Vortex-Shedding Verifier**: validates classic Von Kármán cylinder shedding at $Re_D=120$ (**`St = 0.250`**, `3.39%` $J$ oscillation) and confirms micro-pin-fin viscous confinement damps high-$Re$ ($Re=300$) wake instabilities cleanly (`0.002%` Square / `0.000%` Staggered Hex).
4. **Precision & Robustness Refinements**:
   - **Smooth Sparse-Fluid Brinkman Gating** (`sparse_fluid_brinkman_gate`, $g(v_s) = v_s^4 / (v_s^4 + v_{\text{cut}}^4)$): cuts sparse empty-channel error from `202.5% -> 0.61%` while preserving `>99.99%` drag on real pillars (FD grad err `1.18e-8 / 2.64e-8`).
   - **Boundary-Clipped Periodic Hex Tiling** (`boundary_clip=True, wetted_only=True`): cuts explicit hexagonal wetted-perimeter mismatch from `-9.78%/-4.93%` to `+0.16%/-1.85%`.
   - **Stage-2 18D Dissipation-Sensitivity Basis + Per-Cell Printability Floor**: unlocks strict triple-Pareto gains even after high-printability Stage-1.5 convergence.

![Master 6-Upgrade Quantitative Dashboard](figures/fig_all_6_upgrades_dashboard.png)
![Cross-Topology Macro Adjoint Bridge](figures/fig_cross_topology_macro_bridge.png)
![3D Monolithic CHT & Unsteady BDF2 NS](figures/fig_3d_cht_and_unsteady_vortex.png)

---

## Repository Structure

```text
TOMAS_GeomResNet/
├── tomas/                                  # Core Python package
│   ├── supershape.py                       # Gielis super-shape + Square & 60° Hex periodic density projection
│   ├── homogenizer.py                      # Exact MKL PARDISO 150x150 Stokes homogenizer (Square + 60° Hex)
│   ├── fluid_solver.py                     # Float64 Q2-Q1 Stokes-Brinkman + ε² scaling + sparse gating + SPD tensor adjoints
│   ├── ns_fluid_solver.py                  # Nonlinear Q2-Q1 Navier-Stokes-Forchheimer solver + exact adjoint + 300x300 NS
│   ├── thermal_solver.py                   # Differentiable 2-layer SUPG thermal solver (uniform & 3-hotspot p-norm) + 300x300 CHT
│   ├── solver_3d.py                        # 3D non-uniform stretched monolithic CHT + exact adjoint + 2D BDF2 unsteady NS
│   ├── vae_model.py                        # Baseline 10D -> 2D VAE (Padhy et al. 2024)
│   ├── enhanced_surrogate.py               # On-manifold calibrated 2D VAE (Calibrated2DVAE)
│   ├── geom_resnet_surrogate.py            # Zero-bottleneck DifferentiableGeometryLayer + GeomResNetEnsemble + DKL calibration
│   ├── hex_surrogate.py                    # HexGeometryLayer (210D), HexLocal & HexGlobal SPD Tensor Ensembles + D6 aug
│   ├── optimizer.py                        # Latent-space multiscale topology optimization engine
│   ├── geom_optimizer.py                   # Direct geometry optimizer (Square + 4 Hex modes + ε² scaling + TR/LCB/Fab)
│   ├── multi_topology.py                   # 5-family heterogeneous analytical 2D SDF generator & physics metrics
│   ├── mi_vae.py                           # Unbiased NWJ Mutual Information estimator, MI-SDF-VAE & MI-Param-VAE
│   ├── cross_topology_macro.py             # Stage-0 MI-SDF-VAE -> Differentiable Macro Adjoint + D4 SPD latent surrogate
│   ├── turbo_bo.py                         # Pure-PyTorch float64 DeepKernelGP, TuRBO-1/3 & TuRBO-AL engine
│   ├── hybrid_fullscale_turbo.py           # Fast reusable PARDISO explicit Stokes/CHT solvers & 18D/6D thermo-fluid TuRBO
│   ├── flagship_engine.py                  # Unified 4-Stage Flagship Multiscale Thermal-Fluid Metamaterial Engine
│   └── plotting.py                         # Vectorized Square & Boundary-Clipped Staggered Hexagonal Voronoi visualization
├── scripts/                                # Numbered reproducible experiment pipeline (01 -> 30)
│   ├── 01_generate_dataset.py              # Generate 7,000 homogenized super-shapes (Square)
│   ├── 02_train_vae_and_eval.py            # Train baseline 2D VAE & Table 1 audit
│   ├── 03_exp_ideal_microstructure.py      # Sec 3.1 ideal microstructure search
│   ├── 04_exp_bent_pipe.py                 # Sec 3.2 & 3.3 bent pipe benchmarks
│   ├── 05_exp_diffuser.py                  # Sec 3.4 & 3.5 diffuser Pareto & 300x300 explicit Stokes
│   ├── 06_exp_bifurcated_pipe.py           # Sec 3.7 bifurcated pipe benchmark
│   ├── 07_summary_and_cost.py              # Sec 3.6 computational cost summary
│   ├── 08_surrogate_diagnosis.py           # Sample-size & latent-bottleneck diagnosis
│   ├── 09_train_enhanced_surrogate.py      # On-manifold calibration of 2D VAE
│   ├── 10_rerun_benchmarks_enhanced.py     # Enhanced 2D VAE benchmark re-audits
│   ├── 11_geom_resnet_opt_benchmarks.py    # Zero-bottleneck Geom-ResNet v1 benchmarks
│   ├── 12_active_learning_and_smooth_low_m.py # Active learning (v2-AL) & 3-head smooth_low_m suite
│   ├── 13_hex_homogenization_verify_and_physics.py # 60° Hex homogenizer verification & unit-cell physics atlas
│   ├── 14_train_hex_surrogates.py          # Train & AL-refine Hex-Local & Hex-Global (D6 12x SPD) ensembles
│   ├── 15_hex_multiscale_benchmarks.py     # Full Square vs 4 Hex multiscale benchmark & 150x150 audit suite
│   ├── 16_hex_fullscale_explicit_stokes.py # Ground-truth 300x300 explicit staggered hexagonal Stokes verification
│   ├── 17_eps_scaling_verification_and_opt.py # Physical ε² asymptotic verification & ε=2/15 re-optimization
│   ├── 18_thermal_fluid_coupled_opt.py     # 2-layer thermal calibration & coupled thermal-fluid Pareto optimization
│   ├── 19_thermal_fullscale_cht_verify.py  # Ground-truth 300x300 explicit Stokes + 2-layer CHT Pareto verification
│   ├── 20_ns_forchheimer_calibration_and_re_sweep.py # 300x300 explicit NS Re=0..300 sweep & Ward-Forchheimer/3-HS calibration
│   ├── 21_ns_multihotspot_coupled_opt.py   # Asymmetric 3-hotspot Re=0..300 sweep & 5-lattice Re=150 Pareto optimization
│   ├── 22_ns_hotspot_fullscale_verify.py   # Ground-truth 300x300 explicit NS + 2-layer 3-hotspot CHT verification
│   ├── 23_mi_sdf_vae_cross_topology.py     # Module A: 5-family MI-SDF-VAE & tabular MI-VAE ablations
│   ├── 24_turbo_unit_cell_inverse_design.py # Module B: TuRBO-1/3 vs Global-BO unit-cell inverse & discovery ablations
│   ├── 25_trust_region_adjoint_and_al.py   # Module C: DKL-GP calibration, TuRBO-AL & TR-Adjoint ablations
│   ├── 26_hybrid_adjoint_turbo_fullscale.py # Module D: Hybrid Stage-1 Adjoint + Stage-2 TuRBO explicit Stokes ablation
│   ├── 27_flagship_engine_e2e_benchmarks.py # Unified 4-Stage Flagship Thermal-Fluid Engine E2E Suite (Stokes + Re=150 NS-CHT)
│   ├── 28_flagship_isothermal_tomas_benchmarks.py # Complete Padhy et al. (2024) Sec 3.1-3.7 Flagship Isothermal Suite
│   ├── 29_cross_topology_macro_bridge.py   # Stage-0 MI-SDF-VAE -> Differentiable Macro Adjoint + 300x300 Explicit Bridge
│   ├── 30_3d_cht_nonuniform_unsteady_ns.py # Full 3D Stretched-Mesh Monolithic CHT Adjoint + 2D BDF2 Unsteady NS Verification
│   └── 31_visualize_all_upgrades_dashboard.py # Master 6-Upgrade Quantitative & Visual Dashboard generator
├── data/                                   # Compact homogenized datasets (*.npz)
├── results/                                # Complete JSON audit & benchmark records
├── figures/                                # Publication figures
└── requirements.txt
```

## Quick Start

```bash
pip install -r requirements.txt
# On Windows with PyTorch + MKL PARDISO, set KMP_DUPLICATE_LIB_OK=TRUE
python scripts/11_geom_resnet_opt_benchmarks.py
python scripts/12_active_learning_and_smooth_low_m.py
```

*(Note: Large `.pt` model checkpoints are excluded from git via `.gitignore` and are automatically trained/cached from the included `data/*.npz` datasets when running scripts `02`, `09`, `11`, and `12`.)*
