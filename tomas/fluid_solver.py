"""Fast, exact, differentiable Q2-Q1 Taylor-Hood Stokes-Brinkman Fluid Solver.

Faithfully implements the exact Q2-Q1 element matrices, mesh numbering, and boundary
conditions from TOMAS-main/fluid_TO/, accelerated via precomputed CSR scatter maps and
persistent MKL PARDISO symmetric indefinite (mtype=-2) symbolic+numeric factorization.
"""

from dataclasses import dataclass
from enum import Enum, auto
from typing import Tuple, Optional
import numpy as np
import scipy.sparse as sp
import torch
from pypardiso import PyPardisoSolver


@dataclass
class BoundingBox:
    x_min: float
    y_min: float
    x_max: float
    y_max: float


class FluidProblem(Enum):
    DOUBLE_PIPE = auto()
    BENT_PIPE = auto()
    DIFFUSER = auto()
    BIFFURCATED_PIPE = auto()


def compute_fluid_matrices(dx: float, dy: float, mu0: float) -> Tuple[np.ndarray, ...]:
    """Exact Q2-Q1 element matrices from TOMAS-main/fluid_TO/fluid_stiffness_template.py (float64)."""
    t2 = dx**2
    t3 = dy**2
    t4 = 1.0 / dx
    t5 = 1.0 / dy
    t10 = mu0 / 3.0
    t11 = mu0 / 4.0
    t19 = (dx * dy) / 4.0
    t20 = dx / 9.0
    t21 = dx * (2.0 / 9.0)
    t22 = dx / 18.0
    t23 = dx * (5.0 / 18.0)
    t24 = dx / 36.0
    t25 = dx * (5.0 / 36.0)
    t26 = dy / 9.0
    t27 = dy * (2.0 / 9.0)
    t28 = dy / 18.0
    t29 = dy * (5.0 / 18.0)
    t30 = dy / 36.0
    t31 = dy * (5.0 / 36.0)
    t34 = mu0 / 9.0
    t35 = mu0 / 12.0
    t36 = mu0 * (4.0 / 9.0)
    t37 = mu0 / 36.0
    t56 = (dx * dy) / 225.0
    t57 = dx * dy * (2.0 / 225.0)
    t58 = dx * dy * (4.0 / 225.0)
    t59 = (dx * dy) / 450.0
    t62 = dx * dy * (8.0 / 225.0)
    t63 = dx * dy * (16.0 / 225.0)
    t65 = (dx * dy) / 900.0
    t68 = dx * dy * (64.0 / 225.0)
    t6 = t2 * 2.0
    t7 = t2 * 7.0
    t8 = t3 * 2.0
    t9 = t3 * 7.0
    t12 = t2 * 8.0
    t13 = t2 * 32.0
    t14 = -t3
    t17 = t3 * 8.0
    t18 = t3 * 32.0
    t32 = -t10
    t33 = -t11
    t40 = -t20
    t41 = -t21
    t42 = -t22
    t43 = -t23
    t44 = -t24
    t45 = -t25
    t46 = -t26
    t47 = -t27
    t48 = -t28
    t49 = -t29
    t50 = -t30
    t51 = -t31
    t52 = -t34
    t53 = -t36
    t54 = -t35
    t55 = -t37
    t60 = -t56
    t61 = -t58
    t64 = -t59
    t15 = -t8
    t16 = -t9
    t38 = -t17
    t39 = -t18
    t66 = t3 + t6
    t67 = t2 + t8
    t70 = t3 + t12
    t71 = t2 + t17
    t73 = t6 + t9
    t74 = t7 + t8
    t78 = t7 + t17
    t79 = t9 + t12
    t108 = mu0 * t4 * t5 * (t3 - t6) * (-8.0 / 45.0)
    t110 = mu0 * t4 * t5 * (t9 - t12) * (-2.0 / 45.0)
    t113 = mu0 * t4 * t5 * (t3 - t6) * (-32.0 / 45.0)
    t115 = mu0 * t4 * t5 * (t9 - t13) * (-1.0 / 45.0)
    t116 = mu0 * t4 * t5 * (t3 - t6) * (8.0 / 45.0)
    t117 = mu0 * t4 * t5 * (t9 - t12) * (2.0 / 45.0)
    t118 = mu0 * t4 * t5 * (t3 - t12) * (-16.0 / 45.0)
    t119 = mu0 * t4 * t5 * (t3 - t6) * (32.0 / 45.0)
    t120 = (mu0 * t4 * t5 * (t9 - t13)) / 45.0
    t122 = mu0 * t4 * t5 * (t9 - t12) * (-1.0 / 90.0)
    t123 = mu0 * t4 * t5 * (t3 - t12) * (16.0 / 45.0)
    t69 = t2 + t15
    t72 = t2 + t38
    t76 = t6 + t16
    t77 = t7 + t15
    t81 = t7 + t38
    t83 = t7 + t39
    t85 = mu0 * t4 * t5 * t66 * (2.0 / 45.0)
    t86 = mu0 * t4 * t5 * t67 * (2.0 / 45.0)
    t87 = (mu0 * t4 * t5 * t70) / 45.0
    t88 = (mu0 * t4 * t5 * t71) / 45.0
    t89 = mu0 * t4 * t5 * t66 * (8.0 / 45.0)
    t90 = mu0 * t4 * t5 * t67 * (8.0 / 45.0)
    t91 = mu0 * t4 * t5 * t66 * (14.0 / 45.0)
    t92 = mu0 * t4 * t5 * t67 * (14.0 / 45.0)
    t93 = (mu0 * t4 * t5 * t66) / 90.0
    t94 = (mu0 * t4 * t5 * t67) / 90.0
    t105 = mu0 * t4 * t5 * t73 * (16.0 / 45.0)
    t106 = mu0 * t4 * t5 * t74 * (16.0 / 45.0)
    t111 = mu0 * t4 * t5 * t78 * (8.0 / 45.0)
    t112 = mu0 * t4 * t5 * t79 * (8.0 / 45.0)
    t95 = -t89
    t96 = mu0 * t4 * t5 * t69 * (8.0 / 45.0)
    t97 = -t90
    t98 = mu0 * t4 * t5 * t69 * (32.0 / 45.0)
    t99 = -t93
    t100 = -t94
    t102 = mu0 * t4 * t5 * t72 * (16.0 / 45.0)
    t103 = (mu0 * t4 * t5 * t76) / 45.0
    t104 = (mu0 * t4 * t5 * t77) / 45.0
    t109 = mu0 * t4 * t5 * t81 * (2.0 / 45.0)
    t114 = (mu0 * t4 * t5 * t83) / 45.0
    t121 = (mu0 * t4 * t5 * t81) / 90.0
    t101 = -t96
    t107 = -t104
    t124 = -t121

    mt1 = np.array([
        t92,t11,t124,t35,t100,t55,t103,t54,t114,t32,t85,t34,t88,t34,t117,t10,t97,t53,
        t11,t91,t54,t107,t55,t99,t35,t122,t10,t109,t34,t87,t34,t86,t32,t120,t53,t95,
        t124,t54,t92,t33,t103,t35,t100,t37,t114,t10,t117,t32,t88,t52,t85,t52,t97,t36,
        t35,t107,t33,t91,t54,t122,t37,t99,t32,t109,t10,t120,t52,t86,t52,t87,t36,t95,
        t100,t55,t103,t54,t92,t11,t124,t35,t88,t34,t117,t10,t114,t32,t85,t34,t97,t53,
        t55,t99,t35,t122,t11,t91,t54,t107,t34,t86,t32,t120,t10,t109,t34,t87,t53,t95,
        t103,t35,t100,t37,t124,t54,t92,t33,t88,t52,t85,t52,t114,t10,t117,t32,t97,t36,
        t54,t122,t37,t99,t35,t107,t33,t91,t52,t86,t52,t87,t32,t109,t10,t120,t36,t95,
        t114,t10,t114,t32,t88,t34,t88,t52,t111,0.0,t97,t53,t96,0.0,t97,t36,t119,0.0,
        t32,t109,t10,t109,t34,t86,t52,t86,0.0,t106,t53,t95,0.0,t108,t36,t95,0.0,t123,
        t85,t34,t117,t10,t117,t32,t85,t52,t97,t53,t105,0.0,t97,t36,t101,0.0,t102,0.0,t34,t87,
    ], dtype=np.float64)
    mt2 = np.array([
        t32,t120,t10,t120,t52,t87,t53,t95,0.0,t112,t36,t95,0.0,t116,0.0,t98,
        t88,t34,t88,t52,t114,t10,t114,t32,t96,0.0,t97,t36,t111,0.0,t97,t53,t119,0.0,
        t34,t86,t52,t86,t32,t109,t10,t109,0.0,t108,t36,t95,0.0,t106,t53,t95,0.0,t123,
        t117,t32,t85,t52,t85,t34,t117,t10,t97,t36,t101,0.0,t97,t53,t105,0.0,t102,0.0,
        t10,t120,t52,t87,t34,t87,t32,t120,t36,t95,0.0,t116,t53,t95,0.0,t112,0.0,t98,
        t97,t53,t97,t36,t97,t53,t97,t36,t119,0.0,t102,0.0,t119,0.0,t102,0.0,
        mu0 * t4 * t5 * t67 * (128.0 / 45.0),0.0,
        t53,t95,t36,t95,t53,t95,t36,t95,0.0,t123,0.0,t98,0.0,t123,0.0,t98,0.0,
        mu0 * t4 * t5 * t66 * (128.0 / 45.0),
    ], dtype=np.float64)
    Amu_18 = np.concatenate([mt1, mt2]).reshape((18, 18), order="F")

    mt3 = np.array([
        t58,0.0,t60,0.0,t65,0.0,t60,0.0,t57,0.0,t64,0.0,t64,0.0,t57,0.0,t56,0.0,
        0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,
        t60,0.0,t58,0.0,t60,0.0,t65,0.0,t57,0.0,t57,0.0,t64,0.0,t64,0.0,t56,0.0,
        0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,
        t65,0.0,t60,0.0,t58,0.0,t60,0.0,t64,0.0,t57,0.0,t57,0.0,t64,0.0,t56,0.0,
        0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,
        t60,0.0,t65,0.0,t60,0.0,t58,0.0,t64,0.0,t64,0.0,t57,0.0,t57,0.0,t56,0.0,
        0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,
        t57,0.0,t57,0.0,t64,0.0,t64,0.0,t63,0.0,t56,0.0,t61,0.0,t56,0.0,t62,0.0,
        0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,
        t64,0.0,t57,0.0,t57,0.0,t64,0.0,t56,0.0,t63,0.0,t56,0.0,t61,0.0,t62,0.0,0.0,0.0,
    ], dtype=np.float64)
    mt4 = np.array([
        0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,
        t64,0.0,t64,0.0,t57,0.0,t57,0.0,t61,0.0,t56,0.0,t63,0.0,t56,0.0,t62,0.0,
        0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,
        t57,0.0,t64,0.0,t64,0.0,t57,0.0,t56,0.0,t61,0.0,t56,0.0,t63,0.0,t62,0.0,
        0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,
        t56,0.0,t56,0.0,t56,0.0,t56,0.0,t62,0.0,t62,0.0,t62,0.0,t62,0.0,t68,0.0,
        0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,
    ], dtype=np.float64)
    AalphaX_18 = np.concatenate([mt3, mt4]).reshape((18, 18), order="F")

    mt5 = np.array([
        0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,
        0.0,t58,0.0,t60,0.0,t65,0.0,t60,0.0,t57,0.0,t64,0.0,t64,0.0,t57,0.0,t56,
        0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,
        0.0,t60,0.0,t58,0.0,t60,0.0,t65,0.0,t57,0.0,t57,0.0,t64,0.0,t64,0.0,t56,
        0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,
        0.0,t65,0.0,t60,0.0,t58,0.0,t60,0.0,t64,0.0,t57,0.0,t57,0.0,t64,0.0,t56,
        0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,
        0.0,t60,0.0,t65,0.0,t60,0.0,t58,0.0,t64,0.0,t64,0.0,t57,0.0,t57,0.0,t56,
        0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,
        0.0,t57,0.0,t57,0.0,t64,0.0,t64,0.0,t63,0.0,t56,0.0,t61,0.0,t56,0.0,t62,
        0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,t64,
    ], dtype=np.float64)
    mt6 = np.array([
        0.0,t57,0.0,t57,0.0,t64,0.0,t56,0.0,t63,0.0,t56,0.0,t61,0.0,t62,
        0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,
        0.0,t64,0.0,t64,0.0,t57,0.0,t57,0.0,t61,0.0,t56,0.0,t63,0.0,t56,0.0,t62,
        0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,
        0.0,t57,0.0,t64,0.0,t64,0.0,t57,0.0,t56,0.0,t61,0.0,t56,0.0,t63,0.0,t62,
        0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,
        0.0,t56,0.0,t56,0.0,t56,0.0,t56,0.0,t62,0.0,t62,0.0,t62,0.0,t62,0.0,t68,
    ], dtype=np.float64)
    AalphaY_18 = np.concatenate([mt5, mt6]).reshape((18, 18), order="F")

    mt7 = np.array([
        0.0,t58,0.0,t60,0.0,t65,0.0,t60,0.0,t57,0.0,t64,0.0,t64,0.0,t57,0.0,t56,
        t58,0.0,t60,0.0,t65,0.0,t60,0.0,t57,0.0,t64,0.0,t64,0.0,t57,0.0,t56,0.0,
        0.0,t60,0.0,t58,0.0,t60,0.0,t65,0.0,t57,0.0,t57,0.0,t64,0.0,t64,0.0,t56,
        t60,0.0,t58,0.0,t60,0.0,t65,0.0,t57,0.0,t57,0.0,t64,0.0,t64,0.0,t56,0.0,
        0.0,t65,0.0,t60,0.0,t58,0.0,t60,0.0,t64,0.0,t57,0.0,t57,0.0,t64,0.0,t56,
        t65,0.0,t60,0.0,t58,0.0,t60,0.0,t64,0.0,t57,0.0,t57,0.0,t64,0.0,t56,0.0,
        0.0,t60,0.0,t65,0.0,t60,0.0,t58,0.0,t64,0.0,t64,0.0,t57,0.0,t57,0.0,t56,
        t60,0.0,t65,0.0,t60,0.0,t58,0.0,t64,0.0,t64,0.0,t57,0.0,t57,0.0,t56,0.0,
        0.0,t57,0.0,t57,0.0,t64,0.0,t64,0.0,t63,0.0,t56,0.0,t61,0.0,t56,0.0,t62,
        t57,0.0,t57,0.0,t64,0.0,t64,0.0,t63,0.0,t56,0.0,t61,0.0,t56,0.0,t62,0.0,
        0.0,t64,0.0,t57,0.0,t57,0.0,t64,0.0,t56,0.0,t63,0.0,t56,0.0,t61,0.0,t62,t64,0.0,
    ], dtype=np.float64)
    mt8 = np.array([
        t57,0.0,t57,0.0,t64,0.0,t56,0.0,t63,0.0,t56,0.0,t61,0.0,t62,0.0,
        0.0,t64,0.0,t64,0.0,t57,0.0,t57,0.0,t61,0.0,t56,0.0,t63,0.0,t56,0.0,t62,
        t64,0.0,t64,0.0,t57,0.0,t57,0.0,t61,0.0,t56,0.0,t63,0.0,t56,0.0,t62,0.0,
        0.0,t57,0.0,t64,0.0,t64,0.0,t57,0.0,t56,0.0,t61,0.0,t56,0.0,t63,0.0,t62,
        t57,0.0,t64,0.0,t64,0.0,t57,0.0,t56,0.0,t61,0.0,t56,0.0,t63,0.0,t62,0.0,
        0.0,t56,0.0,t56,0.0,t56,0.0,t56,0.0,t62,0.0,t62,0.0,t62,0.0,t62,0.0,t68,
        t56,0.0,t56,0.0,t56,0.0,t56,0.0,t62,0.0,t62,0.0,t62,0.0,t62,0.0,t68,0.0,
    ], dtype=np.float64)
    AalphaXY_18 = np.concatenate([mt7, mt8]).reshape((18, 18), order="F")

    B_18x4 = np.array([
        t51,t45,t30,0.0,0.0,0.0,0.0,t24,t26,t43,t28,0.0,0.0,t22,t49,t20,t27,t21,
        t50,0.0,t31,t45,0.0,t24,0.0,0.0,t46,t43,t29,t20,0.0,t22,t48,0.0,t47,t21,
        0.0,0.0,0.0,t44,t31,t25,t50,0.0,0.0,t42,t29,t40,t46,t23,t48,0.0,t47,t41,
        0.0,t44,0.0,0.0,t30,0.0,t51,t25,0.0,t42,t28,0.0,t26,t23,t49,t40,t27,t41,
    ], dtype=np.float64).reshape((18, 4), order="F")

    h_4 = np.array([t19, t19, t19, t19], dtype=np.float64).reshape((4, 1))

    # Full 23x23 constant part: [[Amu, B, 0], [B^T, 0, h], [0, h^T, 0]]
    K_const_23 = np.zeros((23, 23), dtype=np.float64)
    K_const_23[:18, :18] = Amu_18
    K_const_23[:18, 18:22] = B_18x4
    K_const_23[18:22, :18] = B_18x4.T
    K_const_23[18:22, 22:23] = h_4
    K_const_23[22:23, 18:22] = h_4.T

    return K_const_23, Amu_18, AalphaX_18, AalphaY_18, AalphaXY_18


class Q2Q1Mesh:
    """Q2-Q1 structured rectangular mesh matching TOMAS-main/fluid_TO/fluid_mesher.py."""

    def __init__(self, nelx: int, nely: int, bounding_box: BoundingBox):
        self.num_dim = 2
        self.nelx = nelx
        self.nely = nely
        self.bounding_box = bounding_box
        self.length_x = abs(bounding_box.x_max - bounding_box.x_min)
        self.length_y = abs(bounding_box.y_max - bounding_box.y_min)
        self.elem_dx = self.length_x / nelx
        self.elem_dy = self.length_y / nely
        self.elem_area = self.elem_dx * self.elem_dy
        self.num_elems = nelx * nely

        self.num_velocity_nodes = (2 * nelx + 1) * (2 * nely + 1)
        self.num_pressure_nodes = (nelx + 1) * (nely + 1)
        self.num_velocity_dofs = 2 * self.num_velocity_nodes
        self.num_pressure_dofs = self.num_pressure_nodes
        self.num_total_dofs = self.num_velocity_dofs + self.num_pressure_dofs + 1

        self.u_velocity_dofs = np.arange(0, self.num_velocity_dofs, 2, dtype=np.int64)
        self.v_velocity_dofs = np.arange(1, self.num_velocity_dofs, 2, dtype=np.int64)
        self.node_to_vel_dof = np.column_stack((self.u_velocity_dofs, self.v_velocity_dofs))

        # Element centers in column-major (el = ely + elx * nely) order matching fluid_mesher.py
        x_grid, y_grid = np.meshgrid(
            np.linspace(self.elem_dx / 2.0, self.length_x - self.elem_dx / 2.0, nelx),
            np.linspace(self.elem_dy / 2.0, self.length_y - self.elem_dy / 2.0, nely),
        )
        self.elem_centers = np.stack((x_grid, y_grid)).T.reshape(-1, 2)

        x = np.linspace(0.0, self.length_x, 2 * nelx + 1)
        y = np.linspace(0.0, self.length_y, 2 * nely + 1)
        Y, X = np.meshgrid(y, x)
        self.node_xy = np.column_stack((X.reshape(-1), Y.reshape(-1)))

        edof_vel = np.zeros((self.num_elems, 18), dtype=np.int64)
        edof_p = np.zeros((self.num_elems, 4), dtype=np.int64)
        for elx in range(nelx):
            for ely in range(nely):
                el = ely + elx * nely
                n1 = (2 * nely + 1) * 2 * elx + 2 * ely
                n2 = (2 * nely + 1) * (2 * elx + 1) + 2 * ely
                n3 = (2 * nely + 1) * (2 * elx + 2) + 2 * ely
                edof_vel[el, :] = [
                    2 * n1, 2 * n1 + 1,
                    2 * n3, 2 * n3 + 1,
                    2 * (n3 + 2), 2 * (n3 + 2) + 1,
                    2 * (n1 + 2), 2 * (n1 + 2) + 1,
                    2 * n2, 2 * n2 + 1,
                    2 * (n3 + 1), 2 * (n3 + 1) + 1,
                    2 * (n2 + 2), 2 * (n2 + 2) + 1,
                    2 * (n1 + 1), 2 * (n1 + 1) + 1,
                    2 * (n2 + 1), 2 * (n2 + 1) + 1,
                ]
                pn1 = (nely + 1) * elx + ely
                pn2 = (nely + 1) * (elx + 1) + ely
                edof_p[el, :] = [pn1, pn2, pn2 + 1, pn1 + 1]

        self.edof_mat_velocity = edof_vel
        self.edof_mat_pressure = edof_p
        lam_col = np.full((self.num_elems, 1), self.num_velocity_dofs + self.num_pressure_dofs, dtype=np.int64)
        self.edof_mat_global = np.hstack((edof_vel, self.num_velocity_dofs + edof_p, lam_col))


def _y_parabolic(y0: float, y1: float, vmax: float):
    def f(y):
        return vmax * (y - y0) * (y1 - y) / (0.5 * (y1 - y0)) ** 2
    return f


def build_boundary_conditions(
    mesh: Q2Q1Mesh,
    problem: FluidProblem,
    char_vel: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build exact (dir_BC, fixed_dofs) matching TOMAS-main/fluid_TO/fluid_bcs.py."""
    tol = 1e-8
    lx, ly = mesh.length_x, mesh.length_y
    x = mesh.node_xy[:, 0]
    y = mesh.node_xy[:, 1]

    left_mask = np.abs(x - 0.0) < tol
    right_mask = np.abs(x - lx) < tol
    bottom_mask = np.abs(y - 0.0) < tol
    top_mask = np.abs(y - ly) < tol
    boundary_nodes = np.where(left_mask | right_mask | bottom_mask | top_mask)[0]

    u_fixed = mesh.node_to_vel_dof[boundary_nodes, 0]
    v_fixed = mesh.node_to_vel_dof[boundary_nodes, 1]
    fixed_dofs = np.unique(np.concatenate([u_fixed, v_fixed]))

    dir_BC = np.zeros(mesh.num_total_dofs, dtype=np.float64)

    if problem == FluidProblem.BENT_PIPE:
        # Top-left inlet y in [4/5, 1]*ly (+char_vel), bottom-left outlet y in [0, 1/5]*ly (-char_vel)
        m1 = left_mask & (y >= 0.8 * ly - tol) & (y <= 1.0 * ly + tol)
        m2 = left_mask & (y >= 0.0 - tol) & (y <= 0.2 * ly + tol)
        dir_BC[mesh.node_to_vel_dof[m1, 0]] = _y_parabolic(0.8 * ly, 1.0 * ly, char_vel)(y[m1])
        dir_BC[mesh.node_to_vel_dof[m2, 0]] = _y_parabolic(0.0, 0.2 * ly, -char_vel)(y[m2])

    elif problem == FluidProblem.DIFFUSER:
        # Left inlet y in [0, 1]*ly (+char_vel), right outlet y in [1/3, 2/3]*ly (+3*char_vel)
        m_in = left_mask & (y >= -tol) & (y <= ly + tol)
        m_out = right_mask & (y >= ly / 3.0 - tol) & (y <= 2.0 * ly / 3.0 + tol)
        dir_BC[mesh.node_to_vel_dof[m_in, 0]] = _y_parabolic(0.0, ly, char_vel)(y[m_in])
        dir_BC[mesh.node_to_vel_dof[m_out, 0]] = _y_parabolic(ly / 3.0, 2.0 * ly / 3.0, 3.0 * char_vel)(y[m_out])

    elif problem == FluidProblem.BIFFURCATED_PIPE:
        # Left inlet y in [1/4, 3/4]*ly (+char_vel)
        # Right outlet 1: y in [1/8, 2/8]*ly (+1*char_vel)
        # Right outlet 2: y in [7/8, 1]*ly (+3*char_vel)
        m_in = left_mask & (y >= 0.25 * ly - tol) & (y <= 0.75 * ly + tol)
        m_out1 = right_mask & (y >= 0.125 * ly - tol) & (y <= 0.25 * ly + tol)
        m_out2 = right_mask & (y >= 0.875 * ly - tol) & (y <= 1.0 * ly + tol)
        dir_BC[mesh.node_to_vel_dof[m_in, 0]] = _y_parabolic(0.25 * ly, 0.75 * ly, char_vel)(y[m_in])
        dir_BC[mesh.node_to_vel_dof[m_out1, 0]] = _y_parabolic(0.125 * ly, 0.25 * ly, 1.0 * char_vel)(y[m_out1])
        dir_BC[mesh.node_to_vel_dof[m_out2, 0]] = _y_parabolic(0.875 * ly, 1.0 * ly, 3.0 * char_vel)(y[m_out2])

    elif problem == FluidProblem.DOUBLE_PIPE:
        # Classic Borrvall & Petersson (2003) Double Pipe:
        # Two parabolic inlets on left wall y in [1/6, 2/6]*ly and [4/6, 5/6]*ly (+char_vel)
        # Two matching parabolic outlets on right wall y in [1/6, 2/6]*ly and [4/6, 5/6]*ly (+char_vel)
        m_in1 = left_mask & (y >= ly / 6.0 - tol) & (y <= 2.0 * ly / 6.0 + tol)
        m_in2 = left_mask & (y >= 4.0 * ly / 6.0 - tol) & (y <= 5.0 * ly / 6.0 + tol)
        m_out1 = right_mask & (y >= ly / 6.0 - tol) & (y <= 2.0 * ly / 6.0 + tol)
        m_out2 = right_mask & (y >= 4.0 * ly / 6.0 - tol) & (y <= 5.0 * ly / 6.0 + tol)
        dir_BC[mesh.node_to_vel_dof[m_in1, 0]] = _y_parabolic(ly / 6.0, 2.0 * ly / 6.0, char_vel)(y[m_in1])
        dir_BC[mesh.node_to_vel_dof[m_in2, 0]] = _y_parabolic(4.0 * ly / 6.0, 5.0 * ly / 6.0, char_vel)(y[m_in2])
        dir_BC[mesh.node_to_vel_dof[m_out1, 0]] = _y_parabolic(ly / 6.0, 2.0 * ly / 6.0, char_vel)(y[m_out1])
        dir_BC[mesh.node_to_vel_dof[m_out2, 0]] = _y_parabolic(4.0 * ly / 6.0, 5.0 * ly / 6.0, char_vel)(y[m_out2])
    else:
        raise ValueError(f"Unknown problem: {problem}")

    return dir_BC, fixed_dofs


def rotate_2d_diagonal_matrix(
    P_00: torch.Tensor, P_11: torch.Tensor, theta: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    c = torch.cos(theta)
    s = torch.sin(theta)
    rot_P_00 = P_00 * c * c + P_11 * s * s
    rot_P_11 = P_11 * c * c + P_00 * s * s
    rot_P_01 = (P_00 - P_11) * c * s
    return rot_P_00, rot_P_11, rot_P_01


class _FastStokesSolveFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, rot_P_00, rot_P_11, rot_P_01, solver_obj):
        p00 = rot_P_00.detach().cpu().numpy().astype(np.float64)
        p11 = rot_P_11.detach().cpu().numpy().astype(np.float64)
        p01 = rot_P_01.detach().cpu().numpy().astype(np.float64)

        S_np = solver_obj._solve_forward_np(p00, p11, p01)
        S = torch.from_numpy(S_np).to(dtype=rot_P_00.dtype, device=rot_P_00.device)
        ctx.solver_obj = solver_obj
        ctx.save_for_backward(S)
        return S

    @staticmethod
    def backward(ctx, grad_S):
        (S,) = ctx.saved_tensors
        solver_obj = ctx.solver_obj
        g_np = np.ascontiguousarray(grad_S.detach().cpu().numpy(), dtype=np.float64)
        lam_np = solver_obj._solve_adjoint_np(g_np)
        S_np = S.detach().cpu().numpy()

        # Vectorized exact elemental sensitivity: dL/dP_e = -lam_e^T A_alpha u_e
        edof = solver_obj.mesh.edof_mat_velocity
        u_e = S_np[edof]      # (nel, 18)
        lam_e = lam_np[edof]  # (nel, 18)

        dP00 = -np.einsum("ei,ij,ej->e", lam_e, solver_obj.AalphaX_18, u_e)
        dP11 = -np.einsum("ei,ij,ej->e", lam_e, solver_obj.AalphaY_18, u_e)
        dP01 = -np.einsum("ei,ij,ej->e", lam_e, solver_obj.AalphaXY_18, u_e)

        return (
            torch.from_numpy(dP00).to(dtype=grad_S.dtype, device=grad_S.device),
            torch.from_numpy(dP11).to(dtype=grad_S.dtype, device=grad_S.device),
            torch.from_numpy(dP01).to(dtype=grad_S.dtype, device=grad_S.device),
            None,
        )


class FastFluidSolver:
    """High-speed exact differentiable Q2-Q1 Stokes-Brinkman solver using MKL PARDISO."""

    def __init__(
        self,
        mesh: Q2Q1Mesh,
        problem: FluidProblem,
        char_vel: float = 1.0,
        viscosity: float = 1.0,
        fixture_const: float = 1e15,
    ):
        self.mesh = mesh
        self.problem = problem
        self.char_vel = char_vel
        self.viscosity = viscosity
        self.fixture_const = fixture_const

        dir_BC, fixed_dofs = build_boundary_conditions(mesh, problem, char_vel=char_vel)
        self.dir_BC = dir_BC
        self.fixed_dofs = fixed_dofs
        self.rhs = np.ascontiguousarray(dir_BC * fixture_const, dtype=np.float64)

        K_const_23, Amu_18, AalphaX_18, AalphaY_18, AalphaXY_18 = compute_fluid_matrices(
            mesh.elem_dx, mesh.elem_dy, viscosity
        )
        self.Amu_18 = Amu_18
        self.AalphaX_18 = AalphaX_18
        self.AalphaY_18 = AalphaY_18
        self.AalphaXY_18 = AalphaXY_18

        self.Amu_18_t = torch.from_numpy(Amu_18).double()
        self.AalphaX_18_t = torch.from_numpy(AalphaX_18).double()
        self.AalphaY_18_t = torch.from_numpy(AalphaY_18).double()
        self.AalphaXY_18_t = torch.from_numpy(AalphaXY_18).double()
        self.edof_vel_t = torch.from_numpy(mesh.edof_mat_velocity).long()

        # Precompute symmetric upper-triangular CSR sparsity & linear scatter maps!
        N = mesh.num_total_dofs
        nel = mesh.num_elems

        # 1. Constant global matrix K0 = sum_e K_const_23 + fixture_const * diag(fixed_dofs)
        p23, q23 = np.meshgrid(np.arange(23), np.arange(23), indexing="ij")
        i_all = mesh.edof_mat_global[:, p23.ravel()].ravel()
        j_all = mesh.edof_mat_global[:, q23.ravel()].ravel()
        v_const = np.tile(K_const_23.ravel(), nel)

        # Keep upper triangular entries (i <= j) since K is strictly symmetric!
        mask_u23 = i_all <= j_all
        K0_upper = sp.coo_matrix(
            (v_const[mask_u23], (i_all[mask_u23], j_all[mask_u23])), shape=(N, N)
        ).tocsr()
        K_bc = sp.coo_matrix(
            (np.full(len(fixed_dofs), fixture_const, dtype=np.float64), (fixed_dofs, fixed_dofs)),
            shape=(N, N),
        ).tocsr()
        K0_upper = (K0_upper + K_bc).tocsr()

        # 2. Velocity block sparsity for Brinkman terms (i <= j)
        p18, q18 = np.meshgrid(np.arange(18), np.arange(18), indexing="ij")
        iv = mesh.edof_mat_velocity[:, p18.ravel()].ravel()
        jv = mesh.edof_mat_velocity[:, q18.ravel()].ravel()
        mask_u18 = iv <= jv
        iv_u = iv[mask_u18]
        jv_u = jv[mask_u18]
        elem_ids_u = np.repeat(np.arange(nel, dtype=np.int64), 324)[mask_u18]

        K_vel_ones = sp.csr_matrix((np.ones(len(iv_u), dtype=np.float64), (iv_u, jv_u)), shape=(N, N))
        K_union = (K0_upper + K_vel_ones).tocsr()
        K_union.sort_indices()

        self.indptr = K_union.indptr.astype(np.int32)
        self.indices = K_union.indices.astype(np.int32)
        self.nnz = len(self.indices)

        # Align K0_upper into union CSR data
        self.const_data = np.zeros(self.nnz, dtype=np.float64)
        for r in range(N):
            u0, u1 = self.indptr[r], self.indptr[r + 1]
            m0, m1 = K0_upper.indptr[r], K0_upper.indptr[r + 1]
            if m1 > m0:
                locs = np.searchsorted(self.indices[u0:u1], K0_upper.indices[m0:m1])
                self.const_data[u0 + locs] += K0_upper.data[m0:m1]

        # Vectorized lookup of CSR positions for upper-triangular velocity entries
        starts = self.indptr[iv_u]
        ends = self.indptr[iv_u + 1]
        max_row_len = int(np.max(np.diff(self.indptr)))
        offsets = np.arange(max_row_len, dtype=np.int64)[None, :]
        cand = np.minimum(starts[:, None] + offsets, ends[:, None] - 1)
        pos = starts + np.argmax(self.indices[cand] == jv_u[:, None], axis=1)

        # Sparse scatter matrices M_x, M_y, M_xy of shape (nnz, nel)
        vx = np.tile(AalphaX_18.ravel(), nel)[mask_u18]
        vy = np.tile(AalphaY_18.ravel(), nel)[mask_u18]
        vxy = np.tile(AalphaXY_18.ravel(), nel)[mask_u18]

        nz_x = vx != 0.0
        nz_y = vy != 0.0
        nz_xy = vxy != 0.0

        self.M_x = sp.coo_matrix((vx[nz_x], (pos[nz_x], elem_ids_u[nz_x])), shape=(self.nnz, nel)).tocsr()
        self.M_y = sp.coo_matrix((vy[nz_y], (pos[nz_y], elem_ids_u[nz_y])), shape=(self.nnz, nel)).tocsr()
        self.M_xy = sp.coo_matrix((vxy[nz_xy], (pos[nz_xy], elem_ids_u[nz_xy])), shape=(self.nnz, nel)).tocsr()

        self.pardiso = PyPardisoSolver(mtype=-2)
        self._analyzed = False
        self._last_A: Optional[sp.csr_matrix] = None

    def _solve_forward_np(self, p00: np.ndarray, p11: np.ndarray, p01: np.ndarray) -> np.ndarray:
        N = self.mesh.num_total_dofs
        data = self.const_data + self.M_x @ p00 + self.M_y @ p11 + self.M_xy @ p01
        A = sp.csr_matrix((data, self.indices, self.indptr), shape=(N, N))
        self._last_A = A
        if not self._analyzed:
            self.pardiso.set_phase(11)
            self.pardiso._call_pardiso(A, self.rhs)
            self._analyzed = True
        self.pardiso.set_phase(23)
        return self.pardiso._call_pardiso(A, self.rhs)

    def _solve_adjoint_np(self, grad_S: np.ndarray) -> np.ndarray:
        # Reuse numerical factorization from the immediately preceding forward solve!
        self.pardiso.set_phase(33)
        return self.pardiso._call_pardiso(self._last_A, grad_S)

    def solve_and_objective(
        self,
        C_00: torch.Tensor,
        C_11: torch.Tensor,
        theta: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Solve Stokes-Brinkman FEA and return (dissipated_power, velocity_pressure_field).

        Matches TOMAS-main/fluid_TO/fluid_fe.py exact formulation:
            P_00 = 1 / C_00, P_11 = 1 / C_11
            rot_P = R(theta) diag(P_00, P_11) R(theta)^T
            J = 0.5 * sum_e u_e^T (A_mu + rot_P_00 A_x + rot_P_11 A_y + rot_P_01 A_xy) u_e
        """
        P_00 = 1.0 / C_00
        P_11 = 1.0 / C_11
        rot_P_00, rot_P_11, rot_P_01 = rotate_2d_diagonal_matrix(P_00, P_11, theta)

        S = _FastStokesSolveFn.apply(rot_P_00, rot_P_11, rot_P_01, self)

        u_e = S[self.edof_vel_t]  # (nel, 18)
        e_mu = torch.einsum("ei,ij,ej->e", u_e, self.Amu_18_t, u_e)
        e_x = torch.einsum("ei,ij,ej->e", u_e, self.AalphaX_18_t, u_e)
        e_y = torch.einsum("ei,ij,ej->e", u_e, self.AalphaY_18_t, u_e)
        e_xy = torch.einsum("ei,ij,ej->e", u_e, self.AalphaXY_18_t, u_e)

        dissipated_power = 0.5 * torch.sum(e_mu + rot_P_00 * e_x + rot_P_11 * e_y + rot_P_01 * e_xy)
        return dissipated_power, S

    def solve_and_objective_full_tensor(
        self,
        C_00: torch.Tensor,
        C_11: torch.Tensor,
        C_01: torch.Tensor,
        cell_scale_eps: float = 1.0,
        solid_gate: Optional[torch.Tensor] = None,
        eps_reg: float = 1e-6,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact differentiable Q2-Q1 Stokes-Brinkman solve for a full 2x2 SPD permeability tensor.

        Inverts C_reg = [[C_00 + eps, C_01], [C_01, C_11 + eps]] analytically:
            P_phys = (viscosity / cell_scale_eps^2) * solid_gate * C_reg^{-1}
        where solid_gate in [0, 1] optionally suppresses open-fluid single-pixel phantom drag
        smoothly and differentiably.
        """
        c00 = torch.clamp(C_00, min=0.0) + eps_reg
        c11 = torch.clamp(C_11, min=0.0) + eps_reg
        max_off = 0.995 * torch.sqrt(c00 * c11)
        c01 = torch.clamp(C_01, min=-max_off, max=max_off)

        det = torch.clamp(c00 * c11 - c01 * c01, min=1e-18)
        scale = float(self.viscosity) / (float(cell_scale_eps) ** 2)
        if solid_gate is not None:
            scale_vec = scale * solid_gate
        else:
            scale_vec = scale

        P_00 = scale_vec * (c11 / det)
        P_11 = scale_vec * (c00 / det)
        P_01 = scale_vec * (-c01 / det)

        S = _FastStokesSolveFn.apply(P_00, P_11, P_01, self)

        u_e = S[self.edof_vel_t]
        e_mu = torch.einsum("ei,ij,ej->e", u_e, self.Amu_18_t, u_e)
        e_x = torch.einsum("ei,ij,ej->e", u_e, self.AalphaX_18_t, u_e)
        e_y = torch.einsum("ei,ij,ej->e", u_e, self.AalphaY_18_t, u_e)
        e_xy = torch.einsum("ei,ij,ej->e", u_e, self.AalphaXY_18_t, u_e)

        dissipated_power = 0.5 * torch.sum(e_mu + P_00 * e_x + P_11 * e_y + P_01 * e_xy)
        return dissipated_power, S

    def get_nodal_fields(self, S: torch.Tensor) -> dict:
        """Return velocity vectors (u, v, |u|) on (2*nely+1, 2*nelx+1) and pressure P on (nely+1, nelx+1)."""
        S_np = S.detach().cpu().numpy() if isinstance(S, torch.Tensor) else np.asarray(S, dtype=np.float64)
        u = S_np[self.mesh.u_velocity_dofs]
        v = S_np[self.mesh.v_velocity_dofs]
        umag = np.sqrt(u * u + v * v)
        nx_v = 2 * self.mesh.nelx + 1
        ny_v = 2 * self.mesh.nely + 1
        X_v = self.mesh.node_xy[:, 0].reshape((nx_v, ny_v)).T
        Y_v = self.mesh.node_xy[:, 1].reshape((nx_v, ny_v)).T
        u_grid = u.reshape((nx_v, ny_v)).T
        v_grid = v.reshape((nx_v, ny_v)).T
        U_grid = umag.reshape((nx_v, ny_v)).T

        p_start = self.mesh.num_velocity_dofs
        p_end = p_start + self.mesh.num_pressure_dofs
        p_raw = S_np[p_start:p_end]
        nx_p = self.mesh.nelx + 1
        ny_p = self.mesh.nely + 1
        # pn = (nely + 1) * elx + ely -> shape (nx_p, ny_p) row-major -> transpose to (ny_p, nx_p)
        # Note: B_18x4 uses +int (div v) q, so physical pressure p_phys = -p_raw (high at inlet, low at outlet).
        P_grid = -p_raw.reshape((nx_p, ny_p)).T
        P_grid = P_grid - np.mean(P_grid)
        xp = np.linspace(0.0, self.mesh.length_x, nx_p)
        yp = np.linspace(0.0, self.mesh.length_y, ny_p)
        X_p, Y_p = np.meshgrid(xp, yp)
        return {
            "X_v": X_v, "Y_v": Y_v, "u": u_grid, "v": v_grid, "U_mag": U_grid,
            "X_p": X_p, "Y_p": Y_p, "P": P_grid,
        }

    def get_elemental_dissipation(
        self,
        C_00: np.ndarray,
        C_11: np.ndarray,
        theta: np.ndarray,
        S: np.ndarray,
    ) -> dict:
        """Compute exact per-element viscous, Brinkman, and total dissipated power grids (nely, nelx)."""
        S_np = S.detach().cpu().numpy() if isinstance(S, torch.Tensor) else np.asarray(S, dtype=np.float64)
        c00 = np.asarray(C_00, dtype=np.float64)
        c11 = np.asarray(C_11, dtype=np.float64)
        th = np.asarray(theta, dtype=np.float64)
        p00 = 1.0 / c00
        p11 = 1.0 / c11
        c = np.cos(th)
        s = np.sin(th)
        rp00 = p00 * c * c + p11 * s * s
        rp11 = p11 * c * c + p00 * s * s
        rp01 = (p00 - p11) * c * s

        u_e = S_np[self.mesh.edof_mat_velocity]
        e_mu = 0.5 * np.einsum("ei,ij,ej->e", u_e, self.Amu_18, u_e)
        e_brink = 0.5 * (
            rp00 * np.einsum("ei,ij,ej->e", u_e, self.AalphaX_18, u_e)
            + rp11 * np.einsum("ei,ij,ej->e", u_e, self.AalphaY_18, u_e)
            + rp01 * np.einsum("ei,ij,ej->e", u_e, self.AalphaXY_18, u_e)
        )
        e_tot = e_mu + e_brink
        nelx, nely = self.mesh.nelx, self.mesh.nely
        # el = ely + elx * nely -> reshape (nelx, nely).T -> (nely, nelx)
        return {
            "j_total": e_tot.reshape((nelx, nely)).T,
            "j_visc": e_mu.reshape((nelx, nely)).T,
            "j_brink": e_brink.reshape((nelx, nely)).T,
            "j_density": (e_tot / self.mesh.elem_area).reshape((nelx, nely)).T,
        }

    def get_nodal_velocity_magnitude(self, S: torch.Tensor) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (X_grid, Y_grid, U_mag) on the (2*nely+1, 2*nelx+1) velocity node grid."""
        f = self.get_nodal_fields(S)
        return f["X_v"], f["Y_v"], f["U_mag"]

    def close(self):
        self.pardiso.free_memory(everything=True)
