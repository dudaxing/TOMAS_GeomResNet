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
│   ├── geom_optimizer.py                   # Direct geometry optimizer (smooth_m2, smooth_low_m, full_6d)
│   └── plotting.py                         # Vectorized PolyCollection multiscale visualization helpers
├── scripts/                                # Numbered reproducible experiment pipeline (01 -> 12)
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
│   └── 12_active_learning_and_smooth_low_m.py # Active learning (v2-AL) & 3-head smooth_low_m suite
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
