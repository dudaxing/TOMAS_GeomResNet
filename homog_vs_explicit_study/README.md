# Standalone Verification Study: Homogenized Effective Permeability vs. Real Assembled Microstructures

Completely self-contained verification module (`homog_vs_explicit_study/`, zero modifications to mainline `tomas/` or `scripts/` files) quantitatively dissecting the differences and exact physical/numerical error sources between:

- **Macro Homogenized Stokes–Brinkman Flow**: $-\mu \Delta \mathbf{u} + \mathbf{P}_{\text{eff}}(\mathbf{x})\mathbf{u} + \nabla p = \mathbf{0}$
- **Real Assembled Explicit-Obstacle Stokes Flow**: $-\mu \Delta \mathbf{u} + \nabla p = \mathbf{0}$ in $\Omega_{\text{fluid}}$, $\mathbf{u} = \mathbf{0}$ on $\partial\Omega_{\text{solid}}$.

## Quick Start

```bash
# Full run (5 controlled experiments + 5 publication figures, ~6 min on 32-core CPU)
python homog_vs_explicit_study/run_verification_study.py

# Re-render figures only from local cache (cache_study.pt)
python homog_vs_explicit_study/run_verification_study.py --plot-only
```

## Summary of Decomposed Error Sources

1. **Missing Physical Two-Scale Factor $\varepsilon^2$ (Dominant Amplitude Error: $10\times\text{–}100\times$ in TOMAS)**
   - Exact periodic homogenization yields physical permeability $\mathbf{K}_{\text{phys}} = \varepsilon^2 \mathbf{C}_{\text{unit}}$ ($\mathbf{P}_{\text{phys}} = \frac{\mu}{\varepsilon^2}\mathbf{C}_{\text{unit}}^{-1}$), where $\varepsilon = L/N$ is the physical cell pitch.
   - TOMAS sets $\varepsilon = 1$, causing $O(N^2)$ under-prediction of drag (in Exp 1 at $N=20, \varepsilon=0.10$, unscaled TOMAS errs by **`-98.9%`** / **`94×`** vs. explicit Stokes, while physical $\varepsilon^2$ scaling tracks explicit pumping power within **`-5.0%`** and interior $\Delta p$ within **`+0.05%`** at $N=12$).
   - ![Exp 1 eps^2 Scaling](figures/fig01_eps_scaling_and_asymptotic_convergence.png)

2. **Superficial (Darcy) vs. Pore-Scale Velocity Field & Two-Scale Micro-Reconstruction**
   - Homogenized velocity $\mathbf{u}_{\text{hom}}$ is the smooth **cell-averaged superficial velocity**, whereas true assembled flow vanishes inside every solid pillar and surges to $2.6\times\text{–}4\times$ inside pore throats.
   - Consequently, even when cell-averaged velocity agrees to **`1.39%–2.10%`**, raw pointwise velocity differs by **`65%–67%`**. Applying exact first-order two-scale micro-reconstruction $\mathbf{u}^{(2\text{-scale})}(\mathbf{x}) = \mathbf{W}(\mathbf{x}/\varepsilon)\mathbf{C}^{-1}\mathbf{u}_{\text{hom}}(\mathbf{x})$ collapses pointwise velocity error by **$10\times\text{–}14\times$** down to **`4.78%–6.86%`** and matches peak pore-jet speed (`2.68` vs `2.65`).
   - ![Exp 2 Two-Scale Reconstruction](figures/fig02_twoscale_velocity_reconstruction.png)

3. **Local-Frame Tensor Rotation Approximation vs. Fixed-Lattice Periodicity**
   - TOMAS approximates rotated cells via $\mathbf{R}(\theta)\mathbf{C}(0)\mathbf{R}(\theta)^T$, assuming the periodic lattice itself rotates. In an assembled square grid, obstacles rotate inside a **fixed** square cell, distorting diagonal pore throats and shrinking off-diagonal coupling $C_{xy}$ by $>2\times$.
   - At $\theta = 45^\circ$ on a slender blade (Exp 3), tensor Frobenius mismatch hits **`48.3%`** and macro power error hits **`+70.5%`**, whereas exact fixed-lattice homogenization $\mathbf{C}_{\text{true}}(\theta)$ cuts power error to **`+3.3%`**.
   - ![Exp 3 Rotation Mismatch](figures/fig03_rotation_and_lattice_mismatch.png)

4. **Finite Scale Separation ($\varepsilon > 0$ Boundary Layers) & Spatial Heterogeneity (Periodicity Violation)**
   - Residual error concentrates in the 1-cell wall/inlet/outlet boundary layers (Exp 1d) and across sharp neighbor-to-neighbor discontinuities (Exp 4: interior velocity $L_2$ rises from **`1.06%`** on a uniform array to **`2.10%`** on smooth grading and **`3.34%`** across a sharp sparse/dense step interface, with power error rising from **`0.9%`** to **`3.7%`**).

5. **Open-Fluid Single-Pixel Singularity, Sub-Pixel Rasterization & Periodic-Edge Counting**
   - **Open-fluid phantom drag**: To prevent singular periodic Stokes on empty fluid cells, `fluidHomogenization.m` inserts a single solid pixel ($C_{\text{open}} \approx 0.376$), which under $\varepsilon^2$ scaling generates **`37×` phantom drag** (`98.5` vs true `2.67`) unless open cells are masked to $P=0$.
   - **Thin-blade rasterization**: On real optimized designs with razor-thin vanes (`Diffuser Γ=60`), coarse explicit grids (`sub_res=8..20`) drop/alias sub-pixel blades (`J_pump`: `46.5 → 613.7` across `sub_res=8..26`, converging toward `M3(150×150) = 655.7`).
   - **Periodic-edge double-counting**: Summing all $(\text{res}+1)^2$ nodes instead of unique $\text{res}^2$ periodic nodes introduces a $(1+1/\text{res})^2$ bias (`+1.34%` at `150`, `+10.25%` at `20`).
   - ![Exp 4 Heterogeneity & Rasterization](figures/fig04_heterogeneity_grading_and_rasterization.png)

6. **Complete Waterfall Attribution on 6 Real Optimized TOMAS Devices (`M0 → M4` vs. Explicit Stokes)**
   - Stepping `M0 (TOMAS raw)` → `M1 (+ε²)` → `M2 (+open mask)` → `M3 (+fixed-lattice C150)` → `M4 (+matched C_sub)` collapses macro power & cell-averaged velocity errors dramatically across real optimized devices (e.g. `Diffuser Γ=80`: `J` `41.2 → 1373.8` vs Explicit `1355.3` (`+1.4%`), velocity $L_2$ `26.5% → 5.9%`; `Bent Pipe Area`: velocity $L_2$ `47.4% → 3.8%`).
   - ![Exp 5 Real Waterfall](figures/fig05_real_designs_waterfall_decomposition.png)

## Files
- [solvers.py](solvers.py): Standalone full-SPD-tensor Q2-Q1 Brinkman solver, explicit Q1-Q1 Stokes solver, exact unique-node fixed-lattice homogenizer, and two-scale velocity reconstructor.
- [run_verification_study.py](run_verification_study.py): Reproducible 5-experiment ablation & plotting driver.
- [results/study_summary.json](results/study_summary.json): Complete quantitative JSON audit of all 5 experiments.
