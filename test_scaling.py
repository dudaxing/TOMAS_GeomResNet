import os
import sys, types, time
sys.modules["geopandas"] = types.ModuleType("geopandas")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "TOMAS-main", "dataset"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "TOMAS-main", "fluid_TO"))

import numpy as np
import scipy.sparse as sp
import torch
from pypardiso import PyPardisoSolver

# Provide custom differentiable torch_sparse_solve module using PyPardisoSolver!
class _SparseSolveFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, A_sparse, b):
        # A_sparse: (1, N, N) coalesced sparse_coo_tensor (float64)
        # b: (1, N, 1) dense tensor (float64)
        A_c = A_sparse.coalesce()
        idx = A_c.indices().detach().cpu().numpy()
        vals = A_c.values().detach().cpu().numpy().astype(np.float64)
        N = A_c.shape[1]
        rows = idx[1]
        cols = idx[2]
        A_csr = sp.coo_matrix((vals, (rows, cols)), shape=(N, N)).tocsr()
        rhs = b[0, :, 0].detach().cpu().numpy().astype(np.float64)

        solver = PyPardisoSolver(mtype=11)
        x_np = solver.solve(A_csr, rhs)
        ctx.solver = solver
        ctx.A_csr = A_csr
        ctx.rows = rows
        ctx.cols = cols
        ctx.shape = A_c.shape
        x = torch.from_numpy(x_np).to(dtype=b.dtype, device=b.device).view(1, N, 1)
        ctx.save_for_backward(x)
        return x

    @staticmethod
    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors
        g_np = grad_output[0, :, 0].detach().cpu().numpy().astype(np.float64)
        # A is symmetric (Stokes saddle-point matrix), so A^T = A; solve A^T lam = g
        # Reuse existing factorization! Wait: check if A_csr is symmetric
        lam_np = ctx.solver.solve(ctx.A_csr.T.tocsr(), g_np)
        x_np = x[0, :, 0].detach().cpu().numpy()
        grad_vals = -lam_np[ctx.rows] * x_np[ctx.cols]
        idx_t = torch.tensor(
            np.vstack([np.zeros(len(ctx.rows), dtype=np.int64), ctx.rows, ctx.cols]),
            dtype=torch.long, device=grad_output.device
        )
        grad_A = torch.sparse_coo_tensor(
            idx_t,
            torch.from_numpy(grad_vals).to(dtype=grad_output.dtype, device=grad_output.device),
            size=ctx.shape,
        )
        grad_b = torch.from_numpy(lam_np).to(dtype=grad_output.dtype, device=grad_output.device).view(1, -1, 1)
        ctx.solver.free_memory(everything=True)
        return grad_A, grad_b


tss_mod = types.ModuleType("torch_sparse_solve")
tss_mod.solve = _SparseSolveFn.apply
sys.modules["torch_sparse_solve"] = tss_mod

import material_constants
import fluid_mesher
import fluid_bcs
import fluid_material
import fluid_fe

# 1) Bent Pipe test with fish microstructure (C00=0.014875, C11=0.005052)
bb_bp = fluid_mesher.BoundingBox(0.0, 0.0, 1.0, 3.0)
mesh_bp = fluid_mesher.fluid_mesher(20, 60, bb_bp)
bc_bp = fluid_bcs.get_dirichlet_bc_and_fixed_dofs(mesh_bp, 1.0, fluid_bcs.FluidSampleProblems.BENT_PIPE)
mat_bp = fluid_material.FluidMaterial(mesh_bp.elem_dx, mesh_bp.elem_dy, material_constants.MaterialConstants(1.0))
solver_bp = fluid_fe.FluidSolver(mesh_bp, bc_bp, fixture_const=1e15)

C00 = torch.full((mesh_bp.num_elems,), 0.0148752344, dtype=torch.float64)
C11 = torch.full((mesh_bp.num_elems,), 0.00505216824, dtype=torch.float64)

for angle_deg in [0.0, 45.0, 90.0]:
    theta = torch.full((mesh_bp.num_elems,), np.deg2rad(angle_deg), dtype=torch.float64)
    t0 = time.time()
    J, vp = solver_bp.fluid_objective_function(mat_bp, C00, C11, theta)
    print(f"Bent Pipe (unscaled C) theta={angle_deg:4.1f} deg: J = {J.item():.4f}  (time={time.time()-t0:.3f}s)")

# Also test with l^2 scaling just to compare
l2 = mesh_bp.elem_dx ** 2
J_l2, _ = solver_bp.fluid_objective_function(mat_bp, C00 * l2, C11 * l2, torch.zeros_like(C00))
print(f"Bent Pipe (l^2 scaled C) theta=0: J = {J_l2.item():.4f}")

# 2) Diffuser test: 1x1 vs 2x2 with 15x15 elements, empty (huge C) and moderate C
for L in [1.0, 2.0]:
    bb_d = fluid_mesher.BoundingBox(0.0, 0.0, L, L)
    mesh_d = fluid_mesher.fluid_mesher(15, 15, bb_d)
    bc_d = fluid_bcs.get_dirichlet_bc_and_fixed_dofs(mesh_d, 1.0, fluid_bcs.FluidSampleProblems.DIFFUSER)
    mat_d = fluid_material.FluidMaterial(mesh_d.elem_dx, mesh_d.elem_dy, material_constants.MaterialConstants(1.0))
    solver_d = fluid_fe.FluidSolver(mesh_d, bc_d, fixture_const=1e15)
    for Cval in [1e6, 0.05, 0.02]:
        C_t = torch.full((mesh_d.num_elems,), Cval, dtype=torch.float64)
        theta_t = torch.zeros_like(C_t)
        J_d, vp_d = solver_d.fluid_objective_function(mat_d, C_t, C_t, theta_t)
        vel = vp_d[:mesh_d.num_velocity_dofs].detach().numpy()
        umag = np.sqrt(vel[0::2]**2 + vel[1::2]**2)
        print(f"Diffuser L={L:.1f}, uniform C={Cval:7.3f}: J = {J_d.item():.4f}, max|u| = {umag.max():.4f}")

# 3) Verify gradient accuracy with finite differences on small 4x4 diffuser!
bb_s = fluid_mesher.BoundingBox(0.0, 0.0, 2.0, 2.0)
mesh_s = fluid_mesher.fluid_mesher(4, 4, bb_s)
bc_s = fluid_bcs.get_dirichlet_bc_and_fixed_dofs(mesh_s, 1.0, fluid_bcs.FluidSampleProblems.DIFFUSER)
mat_s = fluid_material.FluidMaterial(mesh_s.elem_dx, mesh_s.elem_dy, material_constants.MaterialConstants(1.0))
solver_s = fluid_fe.FluidSolver(mesh_s, bc_s, fixture_const=1e15)

rng = np.random.default_rng(42)
C00_s = torch.tensor(rng.uniform(0.01, 0.05, mesh_s.num_elems), dtype=torch.float64, requires_grad=True)
C11_s = torch.tensor(rng.uniform(0.01, 0.05, mesh_s.num_elems), dtype=torch.float64, requires_grad=True)
th_s = torch.tensor(rng.uniform(0.0, np.pi, mesh_s.num_elems), dtype=torch.float64, requires_grad=True)
J_s, _ = solver_s.fluid_objective_function(mat_s, C00_s, C11_s, th_s)
J_s.backward()
eps = 1e-6
max_rel_err = 0.0
for name, var in [("C00", C00_s), ("C11", C11_s), ("theta", th_s)]:
    grad_ad = var.grad.detach().numpy()
    grad_fd = np.zeros_like(grad_ad)
    for k in range(len(grad_ad)):
        with torch.no_grad():
            orig = var[k].item()
            var[k] = orig + eps
            Jp, _ = solver_s.fluid_objective_function(mat_s, C00_s, C11_s, th_s)
            var[k] = orig - eps
            Jm, _ = solver_s.fluid_objective_function(mat_s, C00_s, C11_s, th_s)
            var[k] = orig
            grad_fd[k] = (Jp.item() - Jm.item()) / (2 * eps)
    rel_err = np.max(np.abs(grad_ad - grad_fd) / np.maximum(np.abs(grad_fd), 1e-12))
    max_rel_err = max(max_rel_err, rel_err)
    print(f"Grad check {name}: max rel err = {rel_err:.2e}")
