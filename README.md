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

## Comprehensive All-Cases Multi-Field Visualization Suite (`scripts/13_comprehensive_case_visualization.py`)

Computes, audits against exact $150\times 150$ Stokes homogenization, cross-verifies with a generalized full-scale explicit-obstacle stabilized Q1-Q1 Stokes solver (`tomas/visualization.py`), and renders 9 publication-grade multi-field figures across **all five computable benchmark groups** (`Geom-ResNet v2-AL`, fresh seed `2026`):

- **Case 0 — Unit-Cell Micro-Flow & Sec 3.1 Ideal Microstructures** ([viz01](figures/viz01_unit_cell_microflow_and_sec31.png)): Exact $150\times 150$ periodic Stokes x/y micro-velocity fields & streamlines for Baseline 2D VAE, Calibrated 2D VAE, and `v2-AL` lobe optima ($m_{\text{eff}} \in \{2, 4, 6\}$, `0.23%–0.47%` trace error).
- **Case 1 — Bent Pipe (`20×60`, Sec 3.2 / 3.3a / 3.3b)** ([viz02](figures/viz02_bent_pipe_all_modes_physics.png), [viz03](figures/viz03_bent_pipe_microstructure_diagnostics.png)): Complete multi-field atlas (microstructure + upper-bend zoom, Q2-Q1 velocity & streamlines, $200\times 600$ explicit Stokes, physical pressure $p-\bar{p}$, dissipation density $\log_{10} j_e$, spatial $v_s/\Gamma_e/m_{\text{eff}}/\theta$/anisotropy/$150\times 150$ error heatmaps, convergence curves).
- **Case 2 — Diffuser (`15×15`, Sec 3.4 / 3.5)** ([viz04](figures/viz04_diffuser_evolution_and_full_pareto.png), [viz05](figures/viz05_diffuser_multifield_and_explicit_stokes.png), [viz06](figures/viz06_diffuser_microstructure_diagnostics.png)): Optimization evolution snapshots, full 7-point Pareto gallery ($\Gamma=50..80$), multi-field physics + $300\times 300$ explicit Stokes velocity profiles at $\Gamma \in \{50, 60, 70, 80\}$, and spatial microstructure diagnostics.
- **Case 3 — Asymmetric Bifurcated Pipe (`16×16`, 1:3 Split, Sec 3.7)** ([viz07](figures/viz07_bifurcated_pipe_comprehensive.png)): Raw vs. manufacturable ($v_s \ge 0.03$) designs, Q2-Q1 vs. $256\times 256$ explicit Stokes verification, pressure/dissipation/lobe/error diagnostics, and convergence.
- **Case 4 — Symmetric Double Pipe (`27×18` on `[0,3]×[0,2]`, fixed mass-conserving twin outlets)** ([viz08](figures/viz08_double_pipe_comprehensive.png)): Both Volume ($v_f \le 0.50$, classic Borrvall-Petersson channel merging) and Contact Area ($\Gamma \ge 80$) benchmarks with $324\times 216$ explicit Stokes verification (`0.02%–0.17%` macro power error).
- **Master Executive Atlas** ([viz09](figures/viz09_master_all_cases_atlas.png)): Unified visual & quantitative scorecard across all computable cases.

![Master All-Cases Atlas](figures/viz09_master_all_cases_atlas.png)

---

## Fixed-Lattice Full-SPD-Tensor `Geom-ResNet` (`Square-Global SPD`, Gen 4a & Gen 4b)

Previous surrogate generations (`Gen 1` Baseline 2D VAE, `Gen 2` Calibrated 2D VAE, and `Gen 3` `Geom-ResNet v2-AL`) predicted only the axis-aligned ($\theta = 0$) diagonal permeability $(C_{00}(0), C_{11}(0))$ and approximated rotated cells via tensor rotation $\mathbf{R}(\theta)\mathrm{diag}(C_{00}(0), C_{11}(0))\mathbf{R}(\theta)^T$. On a fixed square periodic lattice $[-1, 1]^2$, rotating an anisotropic obstacle changes its pore-throat clearances relative to the square cell walls and corners, creating an **irreducible local-frame physics error ceiling** (`2.59%` median / `21.19%` P90 on 500 unseen rotated shapes, and up to `47.7%` at $\theta=45^\circ$ on streamlined vanes).

### Architectural Upgrades (`tomas/square_global_surrogate.py` & `tomas/fluid_solver.py`)
1. **200D Lab-Frame Fixed-Square Differentiable Geometry Layer (`SquareGlobalGeometryLayer`)**: Evaluates $r_{\text{lab}}(\phi_k) = r_{\text{shape}}(\phi_k - \theta)$ in the fixed cell $[-1, 1]^2$ with clipped shoelace `solid_vf` (`0.0047%` err) and `norm_perim` (`0.0024%` err), axis-aligned AND $45^\circ/135^\circ$ diagonal pore-throat conductances, lab-frame inertia tensor $(I_{xx}, I_{yy}, I_{xy})$, and $k=1,2,4,6$ complex harmonics.
2. **Strictly Guaranteed-SPD Full 2×2 Permeability Ensemble (`SquareGlobalSPDEnsemble`)**: 5-member Residual SiLU MLP predicting $C_{00}=10^{z_0}$, $C_{11}=10^{z_1}$, $\rho = 0.995\tanh(z_\rho)$, $C_{01} = \rho\sqrt{C_{00}C_{11}}$ — guaranteeing $\det(\mathbf{C}) > 0$ everywhere with **0 SPD violations** and exact analytical PARDISO transpose adjoints (`FD grad err ~ 1e-8`).
3. **Exact $D_4$ 8× Square-Lattice Symmetry Augmentation & Closed-Loop Active Learning (`scripts/14_train_square_global_spd.py`)**: Sampling `4,000` unique-node $150\times 150$ shapes in the exact $D_4$ fundamental domain $[0, \pi/4]$ + `800` closed-loop AL queries expands without extra FEA to **`38,400`** exact training samples covering $[0, 2\pi)$, achieving **`0.465%` median / `1.653%` P90** unseen full-tensor error (**`0.093%` $D_4$ equivariance**).
4. **Full-Tensor Macro Solver & Physical Two-Scale Scaling (`Gen 4a` vs `Gen 4b`)**: `FastFluidSolver.solve_and_objective_full_tensor` supports both unscaled TOMAS $\varepsilon=1$ (`Gen 4a`, pure single-variable A/B test vs `Gen 3 v2-AL`) and physically consistent two-scale scaling $\mathbf{P}_{\text{phys}} = \frac{\mu}{\varepsilon^2} g(v_s)\mathbf{C}_{\text{fixed}}^{-1}$ with a tight $C^1$ smoothstep open-fluid gate $v_s \in [0.0026, 0.0055]$ (`Gen 4b`).

### Multi-Generation Audit Across Rotated Unit Cells & 7 Macro Tasks (`scripts/15_square_global_spd_benchmarks.py`)

All designs (`FRESH_SEED=2026`, `Gen 3`/`4a`/`4b` sharing smooth manufacturable `smooth_low_m`) are audited identically on **exact $D_4$-folded fixed-lattice $150\times 150$ full-tensor FEA** and **full-scale explicit assembled Q1-Q1 Stokes** ($J_{\text{pump}} = J_{\text{visc}} + J_{\text{brink}} + J_{\text{stab}}$):

| Generation | Rot. Unit Cell Frob Med (P90) | 7-Task Avg Cell Frob | 7-Task Avg Macro $J$ Err (Fixed-Lat.) | 7-Task Unscaled $J$ (vs G3) | 7-Task Explicit $J_{\text{pump}}$ (vs G3) | 7-Task Hom-vs-Exp Vel $L_2$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **G1: Baseline 2D VAE** | `19.51%`* (`45.34%`) | `16.44%` | `1.59%` | `125.1%` | `2117.5%` | `17.4%` |
| **G2: Calibrated 2D VAE** | `7.75%`* (`36.21%`) | `7.53%` | `3.11%` | `91.8%` | `681.0%` | `12.5%` |
| **G3: Geom-ResNet v2-AL (Local)** | `3.44%` (`21.57%`) | `14.39%` | `12.47%` | `100.0%` | `100.0%` | `31.8%` |
| *Oracle Exact $\theta=0$ FEA + Rot* | *`2.59%` (`21.19%`)* | — | — | — | — | — |
| **G4a: Square-Global SPD ($\varepsilon=1$)** | **`0.47%`** (**`1.65%`**) | **`0.74%`** (`19.4×` vs G3) | **`0.12%`** (`104×` vs G3) | **`88.2%`** (`-11.8%`) | `98.3%` | `20.8%` |
| **G4b: Square-Global SPD (Phys $\varepsilon^2$)** | **`0.47%`** (**`1.65%`**) | **`1.74%`** (`8.3×` vs G3) | **`2.20%`** (`5.7×` vs G3) | — | **`59.6%`** (**`-40.4%`**) | **`10.2%`** (`3.1×` vs G3) |

*\*G1/G2 unit-cell rotated error audited on their decoded 2D manifolds (`250` random $(z,\theta)$); G1/G2 macro designs use unconstrained high-lobe spiny stars ($m_{\text{eff}} \le 22$), whereas G3/G4a/G4b share strictly smooth manufacturable low-$m$ shapes ($m_{\text{eff}} \in \{2,4,6\}$).*

Key per-device highlights (all audited vs. exact fixed-lattice $150\times 150$ FEA & full-scale explicit Stokes):
- **Diffuser Pareto ($\Gamma=50..80$)**: `Gen 4a` cuts `Gen 3` cell Frob error from `11.8%–22.8%` $\to$ **`0.68%–1.59%`**, macro $J$ error from `5.4%–15.9%` $\to$ **`0.10%–0.76%`**, and true fixed-lattice $J$ by **`-5.5%` to `-18.0%`** (`49.11 -> 40.25` at $\Gamma=80$); `Gen 4b` cuts explicit $J_{\text{pump}}$ at $\Gamma=60$ from `353.9` $\to$ **`215.6`** (`-39%`).
- **Bent Pipe (`20×60`, Vol $0.75$ & Area $75.69$)**: `Gen 4a` achieves **`0.00%–0.01%`** macro $J$ error (`0.10%–0.40%` cell Frob); `Gen 4b` achieves **`0.00%`** macro $J$ error and cuts explicit $J_{\text{pump}}$ to **`10.3`** (Vol, `-42.5%` vs G3) and **`12.7`** (Area, `-18%` vs G3), matching homogenized $J_{\text{phys}}$ (`10.49` / `13.21`) within `1.8%–3.9%`.
- **Bifurcated Pipe (`16×16`, $\Gamma\ge 70$)**: `Gen 3`'s hidden rotation error (`37.19%` cell Frob, `6.55%` $J$ err, $J_{\text{pump}}=329.5$) is crushed by `Gen 4a` (`1.50%` Frob, `0.03%` $J$ err, $J_{\text{pump}}=104.7$) and `Gen 4b` (`0.10%` $J$ err, **$J_{\text{pump}}=76.7$ — `4.3×` lower**).
- **Double Pipe (`27×18`, Vol $0.50$ & Area $80$)**: On Vol $0.50$, `Gen 4a` cuts true fixed-lattice $J$ by **`-44.9%`** (`41.11 -> 22.65`, `0.10%` err) while `Gen 4b` cuts explicit $J_{\text{pump}}$ by **`9.0×`** (`1186.3 -> 132.5`, `0.01%` $J$ err).

![Square-Global SPD Unit-Cell & D4 Audit](figures/fig_sqglobal_01_surrogate_and_d4_audit.png)
![Square-Global SPD Diffuser Pareto & Explicit Stokes](figures/fig_sqglobal_02_diffuser_pareto_and_explicit.png)
![Square-Global SPD Bent, Bifurcated, and Double Pipe Comparison](figures/fig_sqglobal_03_bent_bifurc_dblpipe_comparison.png)
![Square-Global SPD Generational Scorecard](figures/fig_sqglobal_04_generational_scorecard.png)

---

## Gen 4c: Coupled Binary Existence Field ($\chi_e \in \{0,1\}$) & Manufacturable `Square-Global SPD` (`scripts/16_gen4c_coupled_existence_benchmarks.py`)

Diagnosing `Gen 4b` on the Diffuser revealed why an area-only open-fluid gate $g(v_s)$ left a residual flaw (`J err = 10.68%`, `vel L2 = 31.3%`): `111/225` cells sat on the gate ramp as ultra-thin concave 3-armed `Y`-spiders (`a=0.050, b=0.737`, `perim/sqrt(area)=8.53`), stealing `22.6%` of $\Gamma$ at discounted drag while blocking the explicit `300×300` flow.

**Gen 4c** solves all four root causes simultaneously **without retraining `SquareGlobalSPDEnsemble`**:
1. **Explicit Binary Cell-Existence Head (`DirectShapeNet(..., use_existence_field=True, min_ab=0.12)`)**: Heaviside projection ($\beta: 1.5 \to 20$) + final STE binarization $\chi_e \in \{0, 1\}$, initialized with unsaturated linear logit + soft-epoch L2 regularizer (`1e-3`).
2. **RAMP Concave Drag vs. Linear Geometry Coupling**: Brinkman drag scales as $w_{\text{drag}}(\chi) = \frac{4\chi}{1+3\chi}$ (`80%` drag at $\chi=0.5$) while effective perimeter $\Gamma_e^{\text{eff}} = \chi_e \Gamma_e$ and solid volume $v_{s,e}^{\text{eff}} = \chi_e v_{s,e}$ scale linearly (`50%` credit at $\chi=0.5$), repelling grayscale clustering on BOTH perimeter and volume constraints; at binary STE $\chi_e \in \{0, 1\}$, both equal exact $\{0, 1\}$ (`0.0000` phantom perimeter, `0` ramp cells, exact FD adjoint error `1.20e-8`).
3. **100% Consistent Explicit Assembly & Printability**: Open cells ($\chi_e = 0$) are pure unobstructed fluid (`0` solid pixels) in full-scale explicit Stokes, and all present solid cells ($\chi_e = 1$) satisfy $a, b \in [0.12, 0.75]$ (still supporting `6.25:1` streamlined vanes while guaranteeing printable solid thickness).

### Complete 6-Variant Evolutionary Scorecard (`G1 → G4c`, 7 Macro Tasks, `FRESH_SEED=2026`)

| Generation | Rot. Unit Cell Frob | 7-Task Avg Cell Frob | 7-Task Avg Macro $J$ Err | Diffuser $J_{\text{pump}}$ (vs G3) | 7-Task Explicit $J_{\text{pump}}$ (vs G3) | 7-Task Avg Vel $L_2$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **G1: Base 2D VAE** | `19.51%`* | `16.44%` | `1.59%` | `103.7%` | `2117.5%` | `17.4%` |
| **G2: Cal. 2D VAE** | `7.75%`* | `7.53%` | `3.11%` | `4.4%` *(spiny)* | `681.0%` | `12.5%` |
| **G3: v2-AL (Local)** | `3.44%` | `14.39%` | `12.47%` | `100.0%` | `100.0%` | `31.8%` |
| **G4a: Sq-SPD ($\varepsilon=1$)** | `0.47%` | **`0.74%`** | **`0.12%`** | `96.7%` | `98.3%` | `20.8%` |
| **G4b: Sq-SPD (vf-gate)** | `0.47%` | `1.74%` | `2.20%` | `68.1%` | `59.6%` | `10.2%` |
| **G4c: Sq-SPD (Coupled $\chi\in\{0,1\}$)** | **`0.47%`** | `2.85%` | **`0.15%`** (`83×` vs G3) | **`14.9%`** (**`6.7×` ↓**) | **`43.8%`** (**`-56.2%`**) | **`4.8%`** (**`6.6×` ↓**) |

Key `Gen 4c` per-device breakthroughs (all audited against exact fixed-lattice $150\times 150$ FEA & coupled full-scale explicit Stokes):
- **Diffuser Pareto ($\Gamma = 50, 60, 70, 80$)**: Eliminates 100% of open-channel `Y`-spiders (`phantom = 0.0`), dropping explicit `300×300` $J_{\text{pump}}$ to **`53.4 → 46.4 → 63.4 → 225.6`** (`4.5×–10.5×` lower than `G3`/`G4a`/`G4b` across $\Gamma=60, 70, 80$!), macro $J$ error to **`0.00%–0.70%`**, and velocity $L_2$ to **`4.5%–6.7%`**.
- **Bent Pipe (`20×60`)**: Vol `0.75` (`J_pump = 11.7`, `J err = 0.00%`, `vel L2 = 2.1%`), Area `75.7` (`J_pump = 12.8`, `J err = 0.00%`, `vel L2 = 2.4%`, `min_ab = 0.30`).
- **Asymmetric Bifurcated Pipe (`16×16`, $\Gamma \ge 70$)**: **`J_pump = 52.4`** (**`6.3×` lower than G3**, `1.46×` lower than G4b), `J err = 0.18%`, `vel L2 = 6.2%`, `min_ab = 0.37`.
- **Symmetric Double Pipe (`27×18`)**: Vol `0.50` achieves **`J_pump = 55.9`** (**`21.2×` lower than G3**, `2.37×` lower than G4b, `J err = 0.00%`, `vel L2 = 5.1%`); Area `80` discovers a clean Borrvall–Petersson merged central pipe (`J_pump = 18.0`, `J err = 0.10%`, `vel L2 = 5.6%`, `min_ab = 0.66`).

![Gen 4c Diffuser Elimination of Y-Spiders](figures/fig_gen4c_01_diffuser_elimination_of_yspiders.png)
![Gen 4c All Devices Explicit Comparison](figures/fig_gen4c_02_all_devices_explicit_comparison.png)
![TOMAS_GeomResNet Full Evolution G1 to G4c](figures/fig_gen4c_03_full_evolution_g1_to_g4c.png)

---

## Biomimetic Pure-Ellipse & Fish-School Restrictions for Gen 4b & Gen 4c (`scripts/17_biomimetic_ellipse_fish_gen4b_4c.py`)

To remove 6-lobe flower/star motifs while preserving physical two-scale accuracy under `Gen 4b` & `Gen 4c`, two star-free biomimetic geometry modes were added to `DirectShapeNet` (`tomas/geom_optimizer.py`) **with zero retraining of `SquareGlobalSPDEnsemble`**:
- **`ellipse` (Pure Streamlined Ellipses / Guide-Vane Cascades)**: $m_{\text{eff}} = 4$, $n_1 = n_2 = n_3 = 2.0$, $(a, b) \in [\text{min\_ab}, 0.75]$, $\theta \in [0, \pi]$ (unseen 100-shape rotated unit-cell audit: **`0.521%` med / `0.912%` P90**; geometric ceilings $\max v_f = 0.433$, $\max \Gamma = 70.0$ Diffuser / $74.6$ Bifurcated / $125.9$ Double Pipe).
- **`fish_school` (Streamlined Hydrofoil / Teardrop Schools)**: $m_{\text{eff}} = 2$, $n_1 \in [2, 6]$, $n_2, n_3 \in [2, 5]$, $(a, b) \in [\text{min\_ab}, 0.75]$, $\theta \in [0, 2\pi]$ (unseen 100-shape rotated unit-cell audit: **`0.265%` med / `0.577%` P90**; geometric ceilings $\max v_f = 0.609$, $\max \Gamma = 83.0$ Diffuser / $88.6$ Bifurcated / $149.4$ Double Pipe).

### 6-Task Biomimetic vs. Low-$m$ Flower Comparison (`Diffuser G=50/60`, `Bent Vol/Area`, `Bifurcated`, `Double Pipe Area`, `FRESH_SEED=2026`)

| Variant | Rot. Unit Cell Frob | 6-Task Avg Cell Frob | 6-Task Avg Macro $J$ Err | Diffuser $\Gamma=60$ $J_{\text{pump}}$ | 6-Task Avg Explicit $J_{\text{pump}}$ | 6-Task Avg Vel $L_2$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **G4b Low-$m$ (Flowers)** | `0.47%` | `1.51%` | `2.02%` | `215.6` | `91.6` | `11.0%` |
| **G4c Low-$m$ (Flowers)** | `0.47%` | `3.15%` | `0.06%` | **`46.4`** | **`32.4`** | `4.4%` |
| **G4b Pure Ellipse** | `0.52%` | `1.85%` | `0.13%` | `420.1` | `153.9` | `8.9%` |
| **G4c Pure Ellipse** | `0.52%` | `1.67%` | `0.16%` | `577.2` | `229.2` | `5.3%` |
| **G4b Fish School** | **`0.27%`** | **`0.82%`** | **`0.01%`** (`200×` ↓ vs G4b) | `191.4` | `120.4` | `6.3%` |
| **G4c Fish School** | **`0.27%`** | `0.96%` | `0.14%` | `134.0` (`67.2` @ $\Gamma=50$) | `81.3` | **`4.1%`** *(best overall)* |

Key aesthetic-vs-physics takeaways:
- **Eliminating `m_eff=6` flowers completely cures `Gen 4b`'s `Y`-spider gate exploit**: `G4b Fish School` drops 6-task macro $J$ error from `2.02%` $\to$ **`0.01%`** (`Diffuser G=60`: `10.68%` $\to$ `0.008%`) and `Vel L2` from `11.0%` $\to$ `6.3%`.
- **Flow-aligned biomimetic guide-vane cascades under physical $\varepsilon^2$**: On **Bifurcated Pipe (`Ellipse G4b/G4c`)** and **Double Pipe (`Ellipse G4c`)**, the lower per-cell perimeter ceiling of pure ellipses physically forces sleek, rotating streamline cascades right across the flow domain (`Vel L2 = 5.3%–6.8%`).
- **Best overall biomimetic fluid performance (`Fish School`)**: On **Bent Pipe** (`J_pump = 10.6–13.3`, `J err = 0.00%`, `Vel L2 = 1.7%–2.3%`) and **Double Pipe Area $\Gamma=80$** (`J_pump = 11.5` G4b / `13.6` G4c — **beating low-$m$ flowers' `17.7–18.0`** with graceful smooth nozzle curves and `Vel L2 = 4.7%`), `fish_school` matches or surpasses flower microstructures with zero cusp artifacts.

![Biomimetic Diffuser Pure Ellipse vs Fish School](figures/fig_bio_01_diffuser_ellipse_vs_fish.png)
![Biomimetic Bent, Bifurcated, and Double Pipe Comparison](figures/fig_bio_02_bent_bifurc_dblpipe_biomimetic.png)
![Biomimetic Aesthetic vs Physics Trade-off Scorecard](figures/fig_bio_03_aesthetic_vs_physics_tradeoff.png)

---

## Gen 5 (`ThermoFluid-SPD`): Physically Self-Consistent 2.5D Conjugate Heat Transfer Heat Sinks (`feat/thermofluid-heatsink`)

Pure-fluid topology optimization (`Gen 4b/4c`) under exact physical $\varepsilon^2$ Darcy-Brinkman scaling exposed a fundamental modeling flaw of using **static geometric perimeter $\Gamma$** as a thermal proxy: parking high-perimeter flowers in stagnant dead zones minimizes fluid drag while **overheating worse than an empty bare floor** in real conjugate heat transfer (e.g., Double Pipe $\bar{T}_s = 0.2462$ vs. empty `0.1767`).

**Gen 5 (`tomas/thermofluid_solver.py`, `scripts/18_thermofluid_heatsink_gen5.py`)** replaces the artificial static perimeter constraint with **real 2.5D Silicon-Water Conjugate Heat Transfer (CHT)** ($k_s/k_f = 150$, $\mathrm{Pe} = 400$, $H = 0.25$, $K_b = 0.8$, exact Shah–London one-sided bare-floor $\mathrm{Nu}_{D_h} = 5.385$) while keeping **unrestricted `smooth_low_m` ($m_{\text{eff}} \in \{2,4,6\}$)** and **exact physical $\varepsilon^2$ `Square-Global SPD`**:
1. **First-Principles Full-Scale Explicit 2.5D CHT Verifier (`solve_explicit_2p5d_cht`)**: Resolves every super-shape solid fin pixel-by-pixel (`300×300` Diffuser, `256×256` Bifurcated, `378×252` Double Pipe) with Q1-Q1 Stokes-Brinkman + coupled 2-layer Q1-ADR/SUPG baseplate/channel CHT (zero empirical fin-Nusselt closures; energy conservation error `0.02%–2.78%`).
2. **Differentiable Macro 2-Layer Thermal Solver with Exact Coupled Adjoint (`MacroThermoFluid2LayerSolver`)**: Built 1-to-1 on `FastFluidSolver`'s Q2 velocity nodes with persistent PARDISO (`mtype=11`) and exact transpose adjoint backpropagating seamlessly into `_FastStokesSolveFn`, `SquareGlobalSPDEnsemble`, and `DirectShapeNet` (**FD grad check: `a = 1.2e-8`, `b = 1.9e-8`, `θ = 6.7e-8`, `χ = 3.0e-8`**).
3. **Zero-Fitting Physics Closure**: Series vertical fin-conduction + lateral convective resistance matches first-principles explicit `300×300` CHT across canonical arrays & all 5 `Gen 5` Pareto points to **`0.58%–2.70%`** on mean chip temperature (`2.15%–4.63%` field $L_2$) and **`0.00%–0.15%`** surrogate macro $J$ error.

### Cross-Device First-Principles Explicit 2.5D CHT Scorecard (`FRESH_SEED=2026`, Unrestricted `smooth_low_m`)

| Device & Design Variant | Surr $J$ Err | Hom-Exp $T_s$ Err | Hom-Exp $T_s$ $L_2$ | Explicit $J_{\text{pump}}$ | Explicit $\bar{T}_s$ (or $T_{s,w}$) | Explicit $T_{s,\max}$ | Autonomous Lobes ($m_2 / m_4 / m_6$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Diffuser Uniform — Empty Bare Floor** | `0.00%` | `0.13%` | `0.15%` | `12.3` | `0.1092` | `0.1299` | `0 / 0 / 0` |
| **Diffuser Uniform — Gen 4c (Pure Fluid, G=60)** | `0.00%` | `3.46%` | `5.05%` | `46.3` | `0.0938` | `0.1215` | `0 / 12 / 108` |
| **Diffuser Uniform — Gen 4a ($\varepsilon=1$, G=60)** | `0.00%` | `14.05%` | `14.21%` | `368.7` | `0.0665` | `0.1104` | `0 / 153 / 72` |
| **Diffuser Uniform — Gen 5 Low-Power (`wP=0.75`)** | **`0.00%`** | `2.70%` | `3.00%` | **`78.5`** (`4.7×` ↓ vs G4a) | **`0.0455`** (`-32%` vs G4a) | `0.0642` | `80 / 0 / 0` |
| **Diffuser Uniform — Gen 5 Low-Med (`wP=0.52`)** | `0.10%` | **`0.64%`** | **`2.15%`** | `181.2` (`2.0×` ↓ vs G4a) | **`0.0340`** (`2.0×` ↓ vs G4a) | `0.0519` | `72 / 20 / 0` |
| **Diffuser Uniform — Gen 5 Balanced (`wP=0.28`)** | `0.15%` | `0.75%` | `2.38%` | `448.0` | **`0.0273`** (`3.4×` ↓ vs G4c) | `0.0519` | `86 / 70 / 42` |
| **Diffuser Uniform — Gen 5 High-Cool (`wP=0.03`)** | `0.15%` | **`0.58%`** | `4.63%` | `1554.4` | **`0.0147`** (**`6.4×` ↓ vs G4c**) | **`0.0293`** | `22 / 182 / 21` |
| **Diffuser Dual Hotspot — Gen 4c (Pure Fluid)** | `0.00%` | `4.38%` | `6.00%` | `46.3` | `0.1084` | `0.1370` | `0 / 12 / 108` |
| **Diffuser Dual Hotspot — Gen 5 Hotspot Balanced** | `0.32%` | `1.94%` | `3.24%` | `388.3` | **`0.0280`** (`3.9×` ↓) | **`0.0387`** (`3.5×` ↓) | `114 / 0 / 0` *(bow-wave)* |
| **Diffuser Dual Hotspot — Gen 5 Hotspot High-Cool** | `0.09%` | `2.32%` | `3.43%` | `1031.1` | **`0.0185`** (**`5.9×` ↓**) | **`0.0249`** (**`5.5×` ↓**) | `47 / 145 / 33` |
| **Bifurcated 16×16 — Gen 4c (Pure Fluid)** | `0.00%` | `6.78%` | `7.60%` | `51.8` | `0.0987` | `0.1296` | `0 / 0 / 143` |
| **Bifurcated 16×16 — Gen 5 High-Cool (`wP=0.04`)** | `0.09%` | `3.06%` | `3.58%` | `623.1` | **`0.0232`** (**`4.3×` ↓**) | **`0.0425`** | **`12 / 229 / 15`** (`89.5%` vanes) |
| **Double Pipe 27×18 — Gen 4c (Pure Fluid Area=80)** | `0.00%` | `4.45%` | `8.53%` | `18.3` | `0.2462` *(worse than empty!)* | `0.3404` | `0 / 0 / 240` |
| **Double Pipe 27×18 — Gen 5 Balanced (`wP=0.28`)** | `0.07%` | **`0.44%`** | **`2.54%`** | `168.4` | **`0.0941`** (`2.6×` ↓) | `0.1741` | `288 / 178 / 0` |
| **Double Pipe 27×18 — Gen 5 High-Cool (`wP=0.05`)** | `0.48%` | `5.84%` | `6.49%` | `316.4` | **`0.0865`** (**`2.85×` ↓**) | **`0.1599`** | **`28 / 458 / 0`** (`94.2%` vanes) |

Key physical breakthrough: **with zero shape restrictions, real thermo-fluid advection-diffusion physics autonomously suppresses dead-zone 6-lobe flowers (`0` flowers on Double Pipe & low-power Diffuser) and regenerates flow-aligned, spatially graded streamlined vane cascades (`81%–94%` $m_{\text{eff}}=4$ vanes at high cooling, and aerodynamic bow-wave/V-chevron flow-steering hydrofoil arrays under pumping budgets & off-center hotspots)**!

![Gen 5 CHT Verification and Legacy Audit](figures/fig_gen5_01_cht_verification_and_legacy_audit.png)
![Gen 5 Diffuser Thermo-Fluid Pareto Frontier](figures/fig_gen5_02_diffuser_thermofluid_pareto.png)
![Gen 5 Dual Off-Center Hotspot Flow-Steering Heat Sink](figures/fig_gen5_03_hotspot_flow_steering_heatsink.png)
![Gen 5 Multi-Device Cold Plates and Scorecard](figures/fig_gen5_04_multidevice_heatsinks_and_scorecard.png)

---

## Standalone Verification Study: Homogenized vs. Explicit Assembled Microstructures (`homog_vs_explicit_study/`)

An isolated standalone verification module (`homog_vs_explicit_study/`) quantifies all 6 physical and numerical sources of discrepancy between homogenized effective permeability and explicitly assembled microstructures (two-scale $\varepsilon^2$ scaling, open-fluid single-pixel phantom drag, finite scale separation $\varepsilon = \Delta x / L$, fixed-lattice rotated full-tensor breakdown, Q1-Q1 PSPG energy balance $J_{\text{pump}} = J_{\text{visc}} + J_{\text{brink}} + J_{\text{stab}}$, and cell-to-cell spatial heterogeneity). See [homog_vs_explicit_study/README.md](homog_vs_explicit_study/README.md) for details.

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
│   ├── square_global_surrogate.py          # Fixed-lattice 200D lab-frame + guaranteed-SPD full-tensor surrogate (Gen 4)
│   ├── thermofluid_solver.py               # Explicit 2.5D CHT verifier + differentiable 2-layer macro CHT adjoint solver (Gen 5)
│   ├── optimizer.py                        # Latent-space multiscale topology optimization engine
│   ├── geom_optimizer.py                   # Direct geometry optimizer (smooth_m2, smooth_low_m, ellipse, fish_school, full_6d)
│   ├── plotting.py                         # Vectorized PolyCollection multiscale visualization helpers
│   └── visualization.py                    # Universal full-scale explicit Stokes solver, cell audits & multi-field plotters
├── scripts/                                # Numbered reproducible experiment pipeline (01 -> 18)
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
│   ├── 13_comprehensive_case_visualization.py # All-cases computation, 150x150 audits, explicit Stokes & 9-figure atlas
│   ├── 14_train_square_global_spd.py       # 7D D4-augmented dataset, Square-Global SPD training & closed-loop AL
│   ├── 15_square_global_spd_benchmarks.py  # Multi-gen fixed-lattice & explicit-Stokes benchmarks + 4 comparative figures
│   ├── 16_gen4c_coupled_existence_benchmarks.py # Gen 4c coupled binary existence-field benchmarks & G1->G4c evolution figs
│   ├── 17_biomimetic_ellipse_fish_gen4b_4c.py   # Biomimetic pure-ellipse & fish-school restrictions for Gen 4b & Gen 4c
│   └── 18_thermofluid_heatsink_gen5.py          # Gen 5 coupled 2.5D CHT heat sink benchmarks, hotspot steering & 4 figures
├── homog_vs_explicit_study/                # Standalone homogenized-vs-explicit verification study (isolated)
├── data/                                   # Compact homogenized datasets (*.npz, ~1.7 MB total)
├── results/                                # Complete JSON audit & benchmark records
├── figures/                                # Publication figures
└── requirements.txt
```

## Quick Start

```bash
pip install -r requirements.txt
# On Windows with PyTorch + MKL PARDISO, set KMP_DUPLICATE_LIB_OK=TRUE
python scripts/12_active_learning_and_smooth_low_m.py
python scripts/14_train_square_global_spd.py
python scripts/15_square_global_spd_benchmarks.py
```

*(Note: Large `.pt` model checkpoints are excluded from git via `.gitignore` and are automatically trained/cached from the included `data/*.npz` datasets when running scripts `02`, `09`, `11`, `12`, `14`, and `15`.)*
