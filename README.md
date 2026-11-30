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

## Branch `feat/mi-vae-turbo-bo`: Tian et al. (2024) 4-Module Hybrid Framework & Ablations

Inspired by *Tian et al. (2024, MGE Advances, 2(4):e79 — "High-dimensional Bayesian optimization for metamaterial design")*, this branch adds four modular, independently ablated upgrades atop `main`:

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

## Repository Structure

```text
TOMAS_GeomResNet/
├── tomas/                                  # Core Python package
│   ├── supershape.py                       # Gielis super-shape & Shapely density projection
│   ├── homogenizer.py                      # Exact MKL PARDISO 150x150 Stokes homogenizer
│   ├── fluid_solver.py                     # Float64 Q2-Q1 Stokes-Brinkman solver + PARDISO adjoint
│   ├── vae_model.py                        # Baseline 10D -> 2D VAE (Padhy et al. 2024)
│   ├── enhanced_surrogate.py               # On-manifold calibrated 2D VAE (Calibrated2DVAE)
│   ├── geom_resnet_surrogate.py            # Zero-bottleneck DifferentiableGeometryLayer + GeomResNetEnsemble (v1/v2)
│   ├── optimizer.py                        # Latent-space multiscale topology optimization engine
│   ├── geom_optimizer.py                   # Direct geometry optimizer (smooth_m2, smooth_low_m, full_6d + TR/LCB/Fab)
│   ├── multi_topology.py                   # 5-family heterogeneous analytical 2D SDF generator & physics metrics
│   ├── mi_vae.py                           # Unbiased NWJ Mutual Information estimator, MI-SDF-VAE & MI-Param-VAE
│   ├── turbo_bo.py                         # Pure-PyTorch float64 DeepKernelGP, TuRBO-1/3 & TuRBO-AL engine
│   ├── hybrid_fullscale_turbo.py           # Fast reusable PARDISO explicit Stokes solver & 16D flow-aligned TuRBO
│   └── plotting.py                         # Vectorized PolyCollection multiscale visualization helpers
├── scripts/                                # Numbered reproducible experiment pipeline (01 -> 12, 23 -> 26)
│   ├── 01_generate_dataset.py              # Generate 7,000 homogenized super-shapes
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
│   ├── 23_mi_sdf_vae_cross_topology.py     # Module A: 5-family MI-SDF-VAE & tabular MI-VAE ablations
│   ├── 24_turbo_unit_cell_inverse_design.py # Module B: TuRBO-1/3 vs Global-BO unit-cell inverse & discovery ablations
│   ├── 25_trust_region_adjoint_and_al.py   # Module C: DKL-GP calibration, TuRBO-AL & TR-Adjoint ablations
│   └── 26_hybrid_adjoint_turbo_fullscale.py # Module D: Hybrid Stage-1 Adjoint + Stage-2 TuRBO explicit Stokes ablation
├── data/                                   # Compact homogenized datasets (*.npz, ~1.3 MB total)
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
