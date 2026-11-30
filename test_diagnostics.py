import os
import sys, types, time
sys.modules["geopandas"] = types.ModuleType("geopandas")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "TOMAS-main", "dataset"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "TOMAS-main", "fluid_TO"))

import numpy as np
import scipy.sparse as sp
import torch
from pypardiso import PyPardisoSolver
import supershape as ss

# Fast sparse solve
class _SparseSolveFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, A_sparse, b):
        A_c = A_sparse.coalesce()
        idx = A_c.indices().detach().cpu().numpy()
        vals = A_c.values().detach().cpu().numpy().astype(np.float64)
        N = A_c.shape[1]
        rows, cols = idx[1], idx[2]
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

import material_constants, fluid_mesher, fluid_bcs, fluid_material, fluid_fe

# 1. Check dataset pruning rate & range of solid_vf, perimeter, C00, C11
ext = ss.SuperShapeExtents(
    a=ss.Extents(0.05, 0.75), b=ss.Extents(0.05, 0.75),
    m=ss.Extents(0.5, 11.0),
    n1=ss.Extents(0.5, 10.0), n2=ss.Extents(0.5, 10.0), n3=ss.Extents(0.5, 10.0),
    center_x=ss.Extents(1e-5, 1.1e-5), center_y=ss.Extents(1e-5, 1.1e-5),
)
shapes = ss.generate_random_super_shapes(2000, ext, seed=27)
polys, pruned = ss.super_shape_to_shapely_polygon(shapes, prune_out_intersecting_shapes=True)
areas = ss.compute_shapely_polygon_area(polys) / 4.0
perims_unit = ss.compute_shapely_polygon_perimeter(polys) / 2.0  # perimeter in [0,1]^2
print(f"Generated 2000 -> surviving {len(polys)} ({100*len(polys)/2000:.1f}%)")
print(f"solid_vf: min={areas.min():.5f}, median={np.median(areas):.4f}, max={areas.max():.4f}")
print(f"unit_cell_perim: min={perims_unit.min():.4f}, median={np.median(perims_unit):.4f}, p95={np.percentile(perims_unit,95):.4f}, max={perims_unit.max():.4f}")
print(f"Diffuser 15x15 max possible total perim if L=1 (dx=1/15): {225*(1/15)*perims_unit.max():.1f} (p95={225*(1/15)*np.percentile(perims_unit,95):.1f})")
print(f"Diffuser 15x15 max possible total perim if L=2 (dx=2/15): {225*(2/15)*perims_unit.max():.1f} (p95={225*(2/15)*np.percentile(perims_unit,95):.1f})")
print(f"Bent Pipe 20x60 max possible total perim (L=1x3, dx=0.05): {1200*0.05*perims_unit.max():.1f} (median={1200*0.05*np.median(perims_unit):.1f})")

# 2. Check empty Bent Pipe J and optimal-angle Bent Pipe J!
bb_bp = fluid_mesher.BoundingBox(0.0, 0.0, 1.0, 3.0)
mesh_bp = fluid_mesher.fluid_mesher(20, 60, bb_bp)
bc_bp = fluid_bcs.get_dirichlet_bc_and_fixed_dofs(mesh_bp, 1.0, fluid_bcs.FluidSampleProblems.BENT_PIPE)
mat_bp = fluid_material.FluidMaterial(mesh_bp.elem_dx, mesh_bp.elem_dy, material_constants.MaterialConstants(1.0))
solver_bp = fluid_fe.FluidSolver(mesh_bp, bc_bp, fixture_const=1e15)

C_inf = torch.full((mesh_bp.num_elems,), 1e9, dtype=torch.float64)
J_empty, _ = solver_bp.fluid_objective_function(mat_bp, C_inf, C_inf, torch.zeros_like(C_inf))
print(f"Bent Pipe EMPTY (pure Stokes): J = {J_empty.item():.4f}")

# Check Bent Pipe with C00=0.014875, C11=0.005052 optimizing theta directly (20 steps of Adam)
C00 = torch.full((mesh_bp.num_elems,), 0.0148752344, dtype=torch.float64)
C11 = torch.full((mesh_bp.num_elems,), 0.00505216824, dtype=torch.float64)
theta_var = torch.full((mesh_bp.num_elems,), np.pi/4, dtype=torch.float64, requires_grad=True)
opt = torch.optim.Adam([theta_var], lr=0.2)
for it in range(15):
    opt.zero_grad()
    J, _ = solver_bp.fluid_objective_function(mat_bp, C00, C11, theta_var)
    J.backward()
    opt.step()
print(f"Bent Pipe (fish C00=0.0149, C11=0.0051) opt theta (15 iters): J = {J.item():.4f}")

# Check what Bent Pipe J is if C_eff uses 1/C or if C00=0.03, C11=0.01 or if mu=1 vs ...
# Wait: also check double-check of Amu scaling! Check Poiseuille flow in straight 1x1 channel!
bb_sq = fluid_mesher.BoundingBox(0.0, 0.0, 1.0, 1.0)
mesh_sq = fluid_mesher.fluid_mesher(10, 10, bb_sq)
bc_sq = fluid_bcs.get_dirichlet_bc_and_fixed_dofs(mesh_sq, 1.0, fluid_bcs.FluidSampleProblems.DIFFUSER)
# Wait: compare J with C00=0.03, C11=0.01 on Bent Pipe
C00_hi = torch.full((mesh_bp.num_elems,), 0.03, dtype=torch.float64)
C11_hi = torch.full((mesh_bp.num_elems,), 0.01, dtype=torch.float64)
J_hi, _ = solver_bp.fluid_objective_function(mat_bp, C00_hi, C11_hi, theta_var.detach())
print(f"Bent Pipe (C00=0.03, C11=0.01) same theta: J = {J_hi.item():.4f}")

# Check if Bent Pipe in Wu(2019) / Padhy(2023) used a different C scaling (e.g. dx=1, or 1/2 factor, or what?)
# Wait: what if Bent Pipe has C00, C11 from homogenize with l=1 AND what is max C00 for solid_vf=0.25?
# Wait: check what happens if we test C00=0.014875, C11=0.005052 with alpha = 1/(C * ...) or with L=1 vs L=3
print("Done diagnostics.")
