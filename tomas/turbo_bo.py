"""Pure-PyTorch Float64 Deep Kernel Learning GP (DKL-GP) & Trust-Region Bayesian Optimization (TuRBO).

Zero external BO dependencies (pure PyTorch float64 + exact Cholesky + SobolEngine),
faithfully implementing Tian et al. (2024, MGE Advances 2:e79) Section 2.1 & 2.4:
  - DeepKernelGP: ConstantMean + ScaleKernel * ARD-RBFKernel (+ optional neural feature map phi_theta)
    with exact Marginal Log-Likelihood (MLL) optimization and 100% differentiable posterior (mean, std).
  - TuRBOOptimizer: Supports Global-BO, TuRBO-1, and TuRBO-m (multi trust-region) with:
      * 3 acquisitions: Thompson Sampling (TS), Lower/Upper Confidence Bound (UCB/LCB), Expected Improvement (EI)
      * ARD length-scale-weighted hyperrectangle trust regions (Eq. 7): L_i = lambda_i * L / (prod lambda_j)^(1/d)
      * Dynamic expand (tau_succ=3 -> min(L_max, 2L)), shrink (tau_fail=3 -> L/2), and restart (L < L_min)
  - select_turbo_al_batch: Trust-region uncertainty+diversity batch selector for closed-loop active learning.
"""

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class DeepKernelGP(nn.Module):
    """Exact Float64 Gaussian Process with ScaleKernel * ARD-RBFKernel and optional Deep Kernel MLP."""

    def __init__(
        self,
        in_dim: int,
        use_dkl: bool = False,
        dkl_out_dim: Optional[int] = None,
        dkl_hidden: int = 64,
        jitter: float = 1e-6,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.use_dkl = use_dkl
        self.feat_dim = (dkl_out_dim or min(in_dim, 12)) if use_dkl else in_dim
        self.jitter = jitter

        if use_dkl:
            self.feat_net = nn.Sequential(
                nn.Linear(in_dim, dkl_hidden, dtype=torch.float64),
                nn.SiLU(),
                nn.Linear(dkl_hidden, self.feat_dim, dtype=torch.float64),
            )
            # Residual skip when dimensions match so initial mapping is smooth and near-identity
            self.res_proj = nn.Linear(in_dim, self.feat_dim, bias=False, dtype=torch.float64)
            with torch.no_grad():
                for p in self.feat_net.parameters():
                    p.mul_(0.2)
                if in_dim == self.feat_dim:
                    self.res_proj.weight.copy_(torch.eye(in_dim, dtype=torch.float64))
        else:
            self.feat_net = None
            self.res_proj = None

        self.mean_const = nn.Parameter(torch.zeros(1, dtype=torch.float64))
        self.raw_outputscale = nn.Parameter(torch.zeros(1, dtype=torch.float64))
        self.raw_lengthscale = nn.Parameter(torch.zeros(self.feat_dim, dtype=torch.float64))
        self.raw_noise = nn.Parameter(torch.tensor([-4.0], dtype=torch.float64))

        self.register_buffer("X_train", torch.empty((0, in_dim), dtype=torch.float64))
        self.register_buffer("y_train", torch.empty((0,), dtype=torch.float64))
        self.register_buffer("y_mean", torch.tensor(0.0, dtype=torch.float64))
        self.register_buffer("y_std", torch.tensor(1.0, dtype=torch.float64))
        self._L_cache: Optional[torch.Tensor] = None
        self._alpha_cache: Optional[torch.Tensor] = None
        self._Phi_train_cache: Optional[torch.Tensor] = None

    @property
    def outputscale(self) -> torch.Tensor:
        return F.softplus(self.raw_outputscale) + 1e-4

    @property
    def lengthscales(self) -> torch.Tensor:
        return torch.clamp(F.softplus(self.raw_lengthscale), min=0.05, max=20.0)

    @property
    def noise(self) -> torch.Tensor:
        return torch.clamp(F.softplus(self.raw_noise), min=1e-6, max=1.0)

    def _embed(self, X: torch.Tensor) -> torch.Tensor:
        if self.use_dkl and self.feat_net is not None:
            return self.res_proj(X) + self.feat_net(X)
        return X

    def _kernel(self, Phi1: torch.Tensor, Phi2: torch.Tensor) -> torch.Tensor:
        ls = self.lengthscales.unsqueeze(0)
        p1 = Phi1 / ls
        p2 = Phi2 / ls
        # Exact squared Euclidean distance matrix
        dist2 = torch.cdist(p1, p2, p=2.0).pow(2)
        return self.outputscale * torch.exp(-0.5 * dist2)

    def _compute_cholesky(self, Phi: torch.Tensor) -> torch.Tensor:
        N = Phi.shape[0]
        K = self._kernel(Phi, Phi)
        eye = torch.eye(N, dtype=torch.float64, device=Phi.device)
        diag_add = self.noise + self.jitter
        for mult in (1.0, 10.0, 100.0, 1000.0):
            try:
                return torch.linalg.cholesky(K + (diag_add * mult) * eye)
            except RuntimeError:
                continue
        return torch.linalg.cholesky(K + 1e-2 * eye)

    def fit(
        self,
        X_np: np.ndarray,
        y_np: np.ndarray,
        steps: int = 80,
        lr: float = 0.08,
        reset_params: bool = True,
    ) -> float:
        """Fit GP hyperparameters (and optional DKL weights) by maximizing exact Marginal Log-Likelihood."""
        X_t = torch.tensor(X_np, dtype=torch.float64)
        y_raw = torch.tensor(y_np, dtype=torch.float64).reshape(-1)
        ym = y_raw.mean()
        ys = torch.clamp(y_raw.std(), min=1e-8)
        y_norm = (y_raw - ym) / ys

        self.X_train = X_t
        self.y_train = y_norm
        self.y_mean = ym
        self.y_std = ys

        if reset_params:
            with torch.no_grad():
                self.mean_const.zero_()
                self.raw_outputscale.fill_(0.5)
                self.raw_lengthscale.fill_(0.5)
                self.raw_noise.fill_(-4.5)

        self.train()
        opt = torch.optim.Adam(self.parameters(), lr=lr)
        last_nll = float("inf")
        N = X_t.shape[0]
        for _ in range(steps):
            opt.zero_grad()
            Phi = self._embed(X_t)
            L = self._compute_cholesky(Phi)
            r = (y_norm - self.mean_const).unsqueeze(1)
            alpha = torch.cholesky_solve(r, L)
            nll = (
                0.5 * (r.T @ alpha).squeeze()
                + torch.sum(torch.log(torch.diag(L)))
                + 0.5 * N * math.log(2.0 * math.pi)
            ) / N
            # Mild log-prior regularization on lengthscales & noise to prevent collapse on small N
            reg = 1e-3 * torch.mean(self.raw_lengthscale.pow(2)) + 1e-3 * (self.raw_noise + 4.0).pow(2).mean()
            if self.use_dkl and self.feat_net is not None:
                reg = reg + 1e-3 * sum(p.pow(2).mean() for p in self.feat_net.parameters())
            (nll + reg).backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 5.0)
            opt.step()
            last_nll = float(nll.item())

        self.eval()
        with torch.no_grad():
            Phi_tr = self._embed(self.X_train)
            L_tr = self._compute_cholesky(Phi_tr)
            r_tr = (self.y_train - self.mean_const).unsqueeze(1)
            self._Phi_train_cache = Phi_tr.detach()
            self._L_cache = L_tr.detach()
            self._alpha_cache = torch.cholesky_solve(r_tr, L_tr).squeeze(1).detach()
        return last_nll

    def predict(self, X_test: torch.Tensor, return_cov: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        """100% differentiable posterior prediction returning (mean, std) [or (mean, cov) if return_cov]."""
        Phi_s = self._embed(X_test)
        K_s = self._kernel(Phi_s, self._Phi_train_cache)  # (M, N)
        mean_norm = self.mean_const + K_s @ self._alpha_cache
        mean = mean_norm * self.y_std + self.y_mean

        v = torch.linalg.solve_triangular(self._L_cache, K_s.T, upper=False)  # (N, M)
        if return_cov:
            K_ss = self._kernel(Phi_s, Phi_s)
            cov_norm = K_ss - v.T @ v
            cov_norm = 0.5 * (cov_norm + cov_norm.T) + 1e-8 * torch.eye(X_test.shape[0], dtype=torch.float64, device=X_test.device)
            return mean, cov_norm * (self.y_std ** 2)

        k_diag = self.outputscale.expand(X_test.shape[0])
        var_norm = torch.clamp(k_diag - torch.sum(v * v, dim=0), min=1e-10)
        std = torch.sqrt(var_norm) * self.y_std
        return mean, std

    def input_ard_weights(self) -> np.ndarray:
        """Compute effective per-input sensitivity lengthscales lambda_i for TuRBO Eq. (7)."""
        with torch.no_grad():
            ls = self.lengthscales.cpu().numpy()
            if not self.use_dkl or self.in_dim == self.feat_dim and self.feat_net is None:
                return ls
            # For DKL, compute average Jacobian sensitivity ||d(Phi/ls)/dx_i|| across training points
            X_req = self.X_train.detach().clone().requires_grad_(True)
            Phi = self._embed(X_req) / self.lengthscales.unsqueeze(0)
            sens = np.zeros(self.in_dim, dtype=np.float64)
            # Estimate column-wise sensitivity via finite diff on Phi (fast & exact)
            eps = 1e-4
            Phi0 = Phi.detach()
            for j in range(self.in_dim):
                Xp = self.X_train.detach().clone()
                Xp[:, j] += eps
                Phip = self._embed(Xp) / self.lengthscales.unsqueeze(0)
                sens[j] = float(torch.sqrt(torch.mean(((Phip - Phi0) / eps) ** 2)).item())
            # Effective lengthscale is inverse sensitivity (more sensitive -> smaller lengthscale -> tighter TR)
            return 1.0 / np.maximum(sens, 1e-3)


@dataclass
class TrustRegionState:
    dim: int
    length: float = 0.8
    length_min: float = 0.5 ** 7  # 0.0078125 (standard Eriksson 2019 TuRBO)
    length_max: float = 1.6
    failure_counter: int = 0
    success_counter: int = 0
    failure_tolerance: int = 3
    success_tolerance: int = 3
    best_value: float = float("inf")
    restart_triggered: bool = False

    def update(self, y_batch_min: float):
        if y_batch_min < self.best_value - 1e-6 * max(abs(self.best_value), 1.0):
            self.success_counter += 1
            self.failure_counter = 0
            self.best_value = float(y_batch_min)
        else:
            self.success_counter = 0
            self.failure_counter += 1

        if self.success_counter >= self.success_tolerance:
            self.length = min(2.0 * self.length, self.length_max)
            self.success_counter = 0
        elif self.failure_counter >= self.failure_tolerance:
            self.length = 0.5 * self.length
            self.failure_counter = 0

        if self.length < self.length_min:
            self.restart_triggered = True


def _normal_cdf(z: torch.Tensor) -> torch.Tensor:
    return 0.5 * (1.0 + torch.erf(z / math.sqrt(2.0)))


def _normal_pdf(z: torch.Tensor) -> torch.Tensor:
    return torch.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)


class TuRBOOptimizer:
    """High-dimensional Minimization Optimizer supporting Global-BO, TuRBO-1, TuRBO-m, and Random-Sobol.

    Operates on normalized box [0, 1]^d (automatically maps to/from physical bounds [lb, ub]).
    """

    def __init__(
        self,
        lb: np.ndarray,
        ub: np.ndarray,
        mode: str = "turbo1",       # 'random', 'global_bo', 'turbo1', 'turbo3'
        acq: str = "ucb",           # 'ucb' (LCB for minimization), 'ei', 'ts'
        n_init: int = 20,
        batch_size: int = 4,
        use_dkl: bool = True,
        kappa: float = 1.8,
        n_candidates: int = 1024,
        gp_fit_steps: int = 70,
        seed: int = 2026,
    ):
        self.lb = np.asarray(lb, dtype=np.float64)
        self.ub = np.asarray(ub, dtype=np.float64)
        self.dim = len(self.lb)
        self.mode = mode
        self.acq = acq
        self.n_init = n_init
        self.batch_size = batch_size
        self.use_dkl = use_dkl
        self.kappa = kappa
        self.n_candidates = n_candidates
        self.gp_fit_steps = gp_fit_steps
        self.seed = seed
        self.n_tr = 3 if mode == "turbo3" else (1 if mode == "turbo1" else 0)

    def _to_phys(self, U: np.ndarray) -> np.ndarray:
        return self.lb[None, :] + np.clip(U, 0.0, 1.0) * (self.ub - self.lb)[None, :]

    def _sample_sobol(self, n: int, rng: np.random.Generator) -> np.ndarray:
        eng = torch.quasirandom.SobolEngine(dimension=self.dim, scramble=True, seed=int(rng.integers(1, 2**30)))
        return eng.draw(n).double().numpy()

    def _make_tr_candidates(
        self,
        x_center: np.ndarray,
        tr_length: float,
        ard_ls: np.ndarray,
        rng: np.random.Generator,
        n_cand: int,
    ) -> np.ndarray:
        """Exact Tian et al. Eq. (7) ARD-scaled hyperrectangle + TuRBO coordinate-masking perturbation."""
        # Eq. (7): L_i = lambda_i * L / (prod_j lambda_j)^(1/d)
        weights = np.clip(ard_ls, 1e-3, 1e3)
        weights = weights / np.exp(np.mean(np.log(weights)))
        tr_lb = np.clip(x_center - 0.5 * weights * tr_length, 0.0, 1.0)
        tr_ub = np.clip(x_center + 0.5 * weights * tr_length, 0.0, 1.0)

        sobol = self._sample_sobol(n_cand, rng)
        pert = tr_lb[None, :] + (tr_ub - tr_lb)[None, :] * sobol

        # Eriksson et al. (2019) probabilistic coordinate perturbation (crucial in high-D!)
        prob_pert = min(20.0 / self.dim, 1.0)
        mask = rng.random((n_cand, self.dim)) <= prob_pert
        ind = np.where(~np.any(mask, axis=1))[0]
        if len(ind) > 0:
            mask[ind, rng.integers(0, self.dim, size=len(ind))] = True
        X_cand = np.tile(x_center, (n_cand, 1))
        X_cand[mask] = pert[mask]
        return X_cand

    def _select_batch_from_gp(
        self,
        gp: DeepKernelGP,
        X_cand: np.ndarray,
        y_best: float,
        q: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Select q diverse candidates under UCB (LCB), EI, or Thompson Sampling."""
        X_t = torch.tensor(X_cand, dtype=torch.float64)
        with torch.no_grad():
            mean, std = gp.predict(X_t)
            mean_np = mean.numpy()
            std_np = std.numpy()

            if self.acq == "ts":
                # Fast scalable Thompson sampling via sub-sampled Cholesky or independent draws
                # Use exact joint GP sample on top-256 promising points by LCB for speed + exact covariance!
                lcb_rank = np.argsort(mean_np - 1.5 * std_np)[: min(256, len(X_cand))]
                m_sub, cov_sub = gp.predict(X_t[lcb_rank], return_cov=True)
                L_sub = torch.linalg.cholesky(cov_sub + 1e-7 * torch.eye(len(lcb_rank), dtype=torch.float64))
                chosen = []
                for _ in range(q):
                    eps = torch.tensor(rng.standard_normal(len(lcb_rank)), dtype=torch.float64)
                    sample_y = (m_sub + L_sub @ eps).numpy()
                    # Avoid duplicate picks inside batch
                    for idx_c in chosen:
                        sample_y[idx_c] = float("inf")
                    pick = int(np.argmin(sample_y))
                    chosen.append(pick)
                return X_cand[lcb_rank[chosen]]

            elif self.acq == "ucb":
                # Kriging Believer / Local Penalization batch LCB for minimization: min(mu - kappa * sigma)
                chosen_idx = []
                scores = mean_np - self.kappa * std_np
                # Normalize distance penalty radius to encourage batch diversity
                d_scale = max(0.06 * math.sqrt(self.dim), 0.12)
                for _ in range(q):
                    pick = int(np.argmin(scores))
                    chosen_idx.append(pick)
                    # Penalize points very close to already-chosen point in batch
                    dists = np.linalg.norm(X_cand - X_cand[pick : pick + 1], axis=1)
                    scores = scores + (np.max(std_np) * self.kappa + 1e-6) * np.exp(-0.5 * (dists / d_scale) ** 2)
                    scores[pick] = float("inf")
                return X_cand[chosen_idx]

            elif self.acq == "ei":
                # Expected Improvement for minimization: E[max(0, y_best - f(x))]
                imp = torch.tensor(y_best, dtype=torch.float64) - mean
                z = imp / torch.clamp(std, min=1e-9)
                ei = (imp * _normal_cdf(z) + std * _normal_pdf(z)).numpy()
                chosen_idx = []
                d_scale = max(0.06 * math.sqrt(self.dim), 0.12)
                for _ in range(q):
                    pick = int(np.argmax(ei))
                    chosen_idx.append(pick)
                    dists = np.linalg.norm(X_cand - X_cand[pick : pick + 1], axis=1)
                    ei = ei * (1.0 - np.exp(-0.5 * (dists / d_scale) ** 2))
                    ei[pick] = -1.0
                return X_cand[chosen_idx]
            else:
                raise ValueError(f"Unknown acq={self.acq}")

    def minimize(
        self,
        eval_fn: Callable[[np.ndarray], np.ndarray],
        max_evals: int = 120,
        init_points_phys: Optional[np.ndarray] = None,
    ) -> Dict:
        """Run minimization of black-box eval_fn(X_phys [B, d]) -> y [B,].

        Returns dict with full evaluation history, best_x, best_y, best_trace, elapsed_sec.
        """
        t0 = __import__("time").time()
        rng = np.random.default_rng(self.seed)

        # 1. Pure Random/Sobol baseline
        if self.mode == "random":
            U_all = self._sample_sobol(max_evals, rng)
            if init_points_phys is not None:
                U0 = np.clip((init_points_phys - self.lb[None, :]) / np.maximum(self.ub - self.lb, 1e-12)[None, :], 0.0, 1.0)
                U_all[: len(U0)] = U0[:max_evals]
            X_all = self._to_phys(U_all)
            y_all = np.asarray(eval_fn(X_all), dtype=np.float64).reshape(-1)
            best_idx = int(np.argmin(y_all))
            return {
                "X": X_all,
                "y": y_all,
                "best_x": X_all[best_idx].copy(),
                "best_y": float(y_all[best_idx]),
                "best_trace": np.minimum.accumulate(y_all),
                "elapsed_sec": float(__import__("time").time() - t0),
            }

        # 2. Initialize Global-BO or TuRBO-1 / TuRBO-m
        n_tr_eff = max(self.n_tr, 1)
        tr_states: List[TrustRegionState] = []
        tr_U: List[np.ndarray] = []
        tr_y: List[np.ndarray] = []

        n_init_per_tr = max(self.n_init // n_tr_eff, 6)
        U_hist_list = []
        y_hist_list = []

        for m in range(n_tr_eff):
            U0 = self._sample_sobol(n_init_per_tr, rng)
            if m == 0 and init_points_phys is not None and len(init_points_phys) > 0:
                U_in = np.clip((init_points_phys - self.lb[None, :]) / np.maximum(self.ub - self.lb, 1e-12)[None, :], 0.0, 1.0)
                k = min(len(U_in), n_init_per_tr)
                U0[:k] = U_in[:k]
            y0 = np.asarray(eval_fn(self._to_phys(U0)), dtype=np.float64).reshape(-1)
            tr_U.append(U0)
            tr_y.append(y0)
            st = TrustRegionState(dim=self.dim, best_value=float(np.min(y0)))
            tr_states.append(st)
            U_hist_list.append(U0)
            y_hist_list.append(y0)

        n_evals = sum(len(y) for y in y_hist_list)
        gps = [DeepKernelGP(self.dim, use_dkl=self.use_dkl) for _ in range(n_tr_eff)]

        while n_evals < max_evals:
            q_rem = min(self.batch_size, max_evals - n_evals)

            if self.mode == "global_bo":
                # Single global GP over ALL evaluations; search across entire [0, 1]^d
                U_all = np.vstack(U_hist_list)
                y_all = np.concatenate(y_hist_list)
                gps[0].fit(U_all, y_all, steps=self.gp_fit_steps, reset_params=True)
                X_cand = self._sample_sobol(self.n_candidates, rng)
                U_next = self._select_batch_from_gp(gps[0], X_cand, float(np.min(y_all)), q_rem, rng)
                y_next = np.asarray(eval_fn(self._to_phys(U_next)), dtype=np.float64).reshape(-1)
                U_hist_list.append(U_next)
                y_hist_list.append(y_next)
                n_evals += len(y_next)
            else:
                # TuRBO-1 or TuRBO-m: fit local GP per trust region, allocate batch across TRs!
                cand_pools = []
                cand_scores = []
                for m in range(n_tr_eff):
                    # Restart collapsed TR cleanly
                    if tr_states[m].restart_triggered:
                        n_re = min(max(self.dim + 2, 8), max_evals - n_evals)
                        if n_re <= 0:
                            break
                        U_new = self._sample_sobol(n_re, rng)
                        y_new = np.asarray(eval_fn(self._to_phys(U_new)), dtype=np.float64).reshape(-1)
                        tr_U[m] = U_new
                        tr_y[m] = y_new
                        tr_states[m] = TrustRegionState(dim=self.dim, best_value=float(np.min(y_new)))
                        U_hist_list.append(U_new)
                        y_hist_list.append(y_new)
                        n_evals += len(y_new)
                        if n_evals >= max_evals:
                            break

                    gps[m].fit(tr_U[m], tr_y[m], steps=self.gp_fit_steps, reset_params=True)
                    best_i = int(np.argmin(tr_y[m]))
                    x_c = tr_U[m][best_i]
                    ard_ls = gps[m].input_ard_weights()
                    X_c = self._make_tr_candidates(x_c, tr_states[m].length, ard_ls, rng, self.n_candidates)
                    cand_pools.append(X_c)
                    with torch.no_grad():
                        mu_c, sd_c = gps[m].predict(torch.tensor(X_c, dtype=torch.float64))
                        cand_scores.append(float(torch.min(mu_c - self.kappa * sd_c).item()))

                if n_evals >= max_evals or len(cand_pools) == 0:
                    break

                # For TuRBO-1: all q_rem from TR 0; for TuRBO-m: round-robin / score-weighted across active TRs
                if n_tr_eff == 1:
                    U_next = self._select_batch_from_gp(gps[0], cand_pools[0], tr_states[0].best_value, q_rem, rng)
                    y_next = np.asarray(eval_fn(self._to_phys(U_next)), dtype=np.float64).reshape(-1)
                    tr_U[0] = np.vstack([tr_U[0], U_next])
                    tr_y[0] = np.concatenate([tr_y[0], y_next])
                    tr_states[0].update(float(np.min(y_next)))
                    U_hist_list.append(U_next)
                    y_hist_list.append(y_next)
                    n_evals += len(y_next)
                else:
                    # Allocate batch across the m trust regions prioritizing strongest LCB while keeping all alive
                    order = np.argsort(cand_scores)
                    alloc = [0] * n_tr_eff
                    for k in range(q_rem):
                        alloc[int(order[k % n_tr_eff])] += 1
                    for m in range(n_tr_eff):
                        qm = alloc[m]
                        if qm <= 0 or n_evals >= max_evals:
                            continue
                        qm = min(qm, max_evals - n_evals)
                        U_next = self._select_batch_from_gp(gps[m], cand_pools[m], tr_states[m].best_value, qm, rng)
                        y_next = np.asarray(eval_fn(self._to_phys(U_next)), dtype=np.float64).reshape(-1)
                        tr_U[m] = np.vstack([tr_U[m], U_next])
                        tr_y[m] = np.concatenate([tr_y[m], y_next])
                        tr_states[m].update(float(np.min(y_next)))
                        U_hist_list.append(U_next)
                        y_hist_list.append(y_next)
                        n_evals += len(y_next)

        U_all = np.vstack(U_hist_list)[:max_evals]
        y_all = np.concatenate(y_hist_list)[:max_evals]
        X_all = self._to_phys(U_all)
        best_idx = int(np.argmin(y_all))
        return {
            "X": X_all,
            "y": y_all,
            "best_x": X_all[best_idx].copy(),
            "best_y": float(y_all[best_idx]),
            "best_trace": np.minimum.accumulate(y_all),
            "elapsed_sec": float(__import__("time").time() - t0),
        }


def select_turbo_al_batch(
    X_pool: np.ndarray,
    unc_scores: np.ndarray,
    X_anchor_centers: Optional[np.ndarray],
    n_select: int,
    tr_radius: float = 0.25,
    seed: int = 2026,
) -> np.ndarray:
    """Trust-Region Active Learning Batch Selector (combines epistemic uncertainty + TR focus + diversity).

    Focuses sampling within normalized distance tr_radius of active optimizer anchors (or top-uncertainty
    seeds), using greedy uncertainty-weighted k-center selection so batches don't clump on duplicates!
    """
    N = X_pool.shape[0]
    if n_select >= N:
        return np.arange(N, dtype=np.int64)

    # Standardize pool coordinates to [0, 1]
    lo = np.min(X_pool, axis=0, keepdims=True)
    hi = np.max(X_pool, axis=0, keepdims=True)
    span = np.maximum(hi - lo, 1e-8)
    U = (X_pool - lo) / span

    # Trust-region proximity boost around active optimizer trajectory anchors
    if X_anchor_centers is not None and len(X_anchor_centers) > 0:
        Ua = (X_anchor_centers - lo) / span
        # Min distance to any anchor
        d_tr = np.min(np.linalg.norm(U[:, None, :] - Ua[None, :, :], axis=2), axis=1)
        tr_weight = np.exp(-0.5 * (d_tr / max(tr_radius, 0.05)) ** 2) + 0.15
    else:
        tr_weight = np.ones(N, dtype=np.float64)

    u_norm = (unc_scores - np.min(unc_scores)) / max(float(np.max(unc_scores) - np.min(unc_scores)), 1e-12)
    base_score = (u_norm + 0.05) * tr_weight

    chosen = []
    min_dist = np.full(N, np.inf, dtype=np.float64)
    # Pick first highest-score point
    p0 = int(np.argmax(base_score))
    chosen.append(p0)
    min_dist = np.minimum(min_dist, np.linalg.norm(U - U[p0 : p0 + 1], axis=1))
    min_dist[p0] = 0.0

    for _ in range(1, n_select):
        # Diversity-weighted uncertainty score (exact greedy TuRBO-AL acquisition)
        div_norm = min_dist / max(float(np.max(min_dist)), 1e-12)
        score = base_score * (0.25 + 0.75 * div_norm)
        score[chosen] = -1.0
        pk = int(np.argmax(score))
        chosen.append(pk)
        min_dist = np.minimum(min_dist, np.linalg.norm(U - U[pk : pk + 1], axis=1))
        min_dist[pk] = 0.0

    return np.array(chosen, dtype=np.int64)


if __name__ == "__main__":
    # Self-test 1: Differentiable DKL-GP FD gradient check (< 1e-6)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    X_tr = rng.uniform(0.0, 1.0, size=(60, 6))
    y_tr = np.sum(np.sin(3.0 * X_tr) + 0.5 * (X_tr - 0.5) ** 2, axis=1)
    gp = DeepKernelGP(6, use_dkl=True, dkl_out_dim=6, dkl_hidden=32)
    gp.fit(X_tr, y_tr, steps=80, lr=0.05)

    x_pt = torch.tensor(rng.uniform(0.1, 0.9, size=(1, 6)), dtype=torch.float64, requires_grad=True)
    m, s = gp.predict(x_pt)
    obj = m.sum() + 0.5 * s.sum()
    obj.backward()
    g_ana = x_pt.grad.detach().numpy()[0]
    eps = 1e-6
    g_num = np.zeros(6)
    for j in range(6):
        xp = x_pt.detach().clone(); xp[0, j] += eps
        xm = x_pt.detach().clone(); xm[0, j] -= eps
        with torch.no_grad():
            mp, sp = gp.predict(xp)
            mm, sm = gp.predict(xm)
        g_num[j] = ((mp + 0.5 * sp) - (mm + 0.5 * sm)).item() / (2 * eps)
    rel = np.linalg.norm(g_ana - g_num) / max(np.linalg.norm(g_num), 1e-12)
    print(f"DKL-GP Autograd FD check: rel_err={rel:.2e}")
    assert rel < 1e-6, f"DKL-GP grad failed: {rel}"

    # Self-test 2: 12D Ackley benchmark — TuRBO-1 vs Global-BO vs Random!
    def ackley_12d(X: np.ndarray) -> np.ndarray:
        # True global min = 0 at x = 0.35 (shifted inside [-5, 10]^12)
        Z = X - 0.35
        d = Z.shape[1]
        t1 = -20.0 * np.exp(-0.2 * np.sqrt(np.mean(Z**2, axis=1)))
        t2 = -np.exp(np.mean(np.cos(2.0 * np.pi * Z), axis=1))
        return t1 + t2 + 20.0 + np.e

    lb = np.full(12, -5.0)
    ub = np.full(12, 10.0)
    res_rand = TuRBOOptimizer(lb, ub, mode="random", seed=7).minimize(ackley_12d, max_evals=100)
    res_gbo = TuRBOOptimizer(lb, ub, mode="global_bo", acq="ucb", n_init=20, batch_size=4, use_dkl=False, gp_fit_steps=40, seed=7).minimize(ackley_12d, max_evals=100)
    res_t1 = TuRBOOptimizer(lb, ub, mode="turbo1", acq="ucb", n_init=20, batch_size=4, use_dkl=False, gp_fit_steps=40, seed=7).minimize(ackley_12d, max_evals=100)
    print(
        f"12D Ackley (100 evals): Random={res_rand['best_y']:.3f} | "
        f"Global-BO={res_gbo['best_y']:.3f} | TuRBO-1={res_t1['best_y']:.3f}"
    )
    assert res_t1["best_y"] < res_gbo["best_y"] and res_t1["best_y"] < res_rand["best_y"]
    print("ALL DKL-GP & TuRBO SELF-TESTS PASSED!")
