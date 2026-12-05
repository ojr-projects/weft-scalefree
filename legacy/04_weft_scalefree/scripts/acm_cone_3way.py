#!/usr/bin/env python3
"""Exact 4^3 Three-Way Scott LP & C-Accelerated PAVA Monotone Cone Engine (WEFT-ScaleFree v0.2).

Extends WEFT-ScaleFree to 4x4x4 (64-cell) three-way epistasis under BOTH scale-free nulls:
  1. M_add(4^3)  [12-variable Scott LP, d = 9 free params]:
       M_{abc} = g(alpha_a + beta_b + gamma_c),  g non-decreasing.
     Rejecting M_add(4^3) certifies non-removable >= Order-2 epistasis on triad (i,j,k).
  2. M_pair(4^3) [37-variable Scott LP, d = 36 free params, 27 Order-3 df]:
       M_{abc} = g(phi_{ab} + phi_{ac} + phi_{bc}),  g non-decreasing.
     Rejecting M_pair(4^3) certifies GENUINE NON-REMOVABLE ORDER-3 EPISTASIS that NO
     arbitrary pairwise interaction model + NO monotone link on Earth can represent!

Architecture:
  - Exact Scott LP zero-distance certificates (HiGHS) for both M_add(4^3) and M_pair(4^3),
    plus relaxed minimum-violation LP warm starts.
  - Auto-compiled C shared library (`_acm_pava_3way.so`) implementing exact Chan/Welford
    zero-subtraction 64-cell PAVA, weighted-LS alternating monotone refinement, multi-scale
    coordinate + random-ray pattern polish, and OpenMP batch projection with exact lower-abort.
  - Doubly-Robust (AIPW) WEFT LD-balancing on 64 cells (for both Order-1 and Order-2 SIMs)
    and plateau-aware GMS + plugin single-bootstrap max-T FWER calibration.
"""

from __future__ import annotations

import ctypes
import os
import subprocess
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linprog
from scipy.stats import norm

from scalefree_engine import (
    _make_s_basis,
    entropy_balance_weights,
    eval_ispline_basis,
    fit_oof_sim,
)

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]
SCRATCH_DIR = REPO_ROOT / "scratch" / "04_weft_scalefree"
SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
SO_3WAY_PATH = SCRATCH_DIR / "_acm_pava_3way.so"


# =============================================================================
# 1. Orthonormal Subspace Bases for M_add(4^3) [d=9] and M_pair(4^3) [d=36]
# =============================================================================

def _build_3way_bases() -> Tuple[np.ndarray, np.ndarray]:
    """Construct orthonormal bases (64, 9) for L_{<=1}^0(4^3) and (64, 36) for L_{<=2}^0(4^3).
    Cell index encoding: idx = a*16 + b*4 + c for a, b, c in {0,1,2,3}.
    """
    # Centered 3-column Helmert orthonormal contrast matrix for a single 4-state site
    H1 = np.array(
        [
            [ 1.0,  1.0,  1.0],
            [-1.0,  1.0,  1.0],
            [ 0.0, -2.0,  1.0],
            [ 0.0,  0.0, -3.0],
        ],
        dtype=np.float64,
    )
    H1 /= np.linalg.norm(H1, axis=0, keepdims=True)  # (4, 3), columns orthonormal & zero-sum
    ones4 = np.full((4, 1), 0.5, dtype=np.float64)   # unit-norm constant vector on 4 states

    cols_o1 = []
    # Order-1: (H1 x 1 x 1), (1 x H1 x 1), (1 x 1 x H1) -> 9 orthonormal columns
    for r in range(3):
        cols_o1.append(np.kron(np.kron(H1[:, r], ones4[:, 0]), ones4[:, 0]))
    for r in range(3):
        cols_o1.append(np.kron(np.kron(ones4[:, 0], H1[:, r]), ones4[:, 0]))
    for r in range(3):
        cols_o1.append(np.kron(np.kron(ones4[:, 0], ones4[:, 0]), H1[:, r]))
    B_add = np.column_stack(cols_o1)  # (64, 9)

    cols_o2 = []
    # Order-2: (H1 x H1 x 1), (H1 x 1 x H1), (1 x H1 x H1) -> 27 orthonormal columns
    for r1 in range(3):
        for r2 in range(3):
            cols_o2.append(np.kron(np.kron(H1[:, r1], H1[:, r2]), ones4[:, 0]))
    for r1 in range(3):
        for r2 in range(3):
            cols_o2.append(np.kron(np.kron(H1[:, r1], ones4[:, 0]), H1[:, r2]))
    for r1 in range(3):
        for r2 in range(3):
            cols_o2.append(np.kron(np.kron(ones4[:, 0], H1[:, r1]), H1[:, r2]))
    B_pair = np.column_stack(cols_o1 + cols_o2)  # (64, 36)

    # Verify exact orthonormality
    assert np.max(np.abs(B_add.T @ B_add - np.eye(9))) < 1e-12
    assert np.max(np.abs(B_pair.T @ B_pair - np.eye(36))) < 1e-12
    return np.ascontiguousarray(B_add, dtype=np.float64), np.ascontiguousarray(B_pair, dtype=np.float64)


BASIS_ADD_3WAY, BASIS_PAIR_3WAY = _build_3way_bases()


def _build_2way_basis() -> np.ndarray:
    """Orthonormal basis (16, 6) for L_{<=1}^0(4x4) (for exact parity testing vs ACM4x4Projector)."""
    H1 = np.array(
        [[1.0, 1.0, 1.0], [-1.0, 1.0, 1.0], [0.0, -2.0, 1.0], [0.0, 0.0, -3.0]],
        dtype=np.float64,
    )
    H1 /= np.linalg.norm(H1, axis=0, keepdims=True)
    ones4 = np.full((4,), 0.5, dtype=np.float64)
    cols = [np.kron(H1[:, r], ones4) for r in range(3)] + [np.kron(ones4, H1[:, r]) for r in range(3)]
    return np.ascontiguousarray(np.column_stack(cols), dtype=np.float64)


BASIS_ADD_2WAY = _build_2way_basis()


# =============================================================================
# 2. Exact 12-Var & 37-Var Scott LPs + Relaxed Violation Warm-Start LP
# =============================================================================

def _group_tie_blocks(vals: np.ndarray, active_mask: Optional[np.ndarray] = None, tol: float = 1e-10) -> List[List[int]]:
    idxs = np.arange(len(vals)) if active_mask is None else np.flatnonzero(active_mask)
    if len(idxs) <= 1:
        return [idxs.tolist()] if len(idxs) == 1 else []
    order = idxs[np.argsort(vals[idxs])]
    blocks = []
    cur = [int(order[0])]
    for idx in order[1:]:
        idx = int(idx)
        if vals[idx] - vals[cur[-1]] <= tol:
            cur.append(idx)
        else:
            blocks.append(cur)
            cur = [idx]
    blocks.append(cur)
    return blocks


def scott_lp_3way_additive(
    M: np.ndarray,
    active_mask: Optional[np.ndarray] = None,
    tol: Optional[float] = None,
) -> Tuple[bool, float, Optional[np.ndarray]]:
    """Exact 12-variable Scott LP zero-distance shortcut for M_add(4^3): M_{abc} = g(a_a + b_b + c_c).

    Uses scale-relative tie tolerance 1e-8 * max(span, 1.0) and margin cutoff 1e-6 (above
    HiGHS primal feasibility tolerance 1e-7).
    """
    vals = np.asarray(M, dtype=np.float64).ravel()
    assert vals.shape == (64,)
    am = None if active_mask is None else np.asarray(active_mask, dtype=bool).ravel()
    act_vals = vals if am is None else vals[am]
    span = float(np.max(act_vals) - np.min(act_vals)) if len(act_vals) > 0 else 0.0
    tol_use = (1e-8 * max(span, 1.0)) if tol is None else float(tol)
    blocks = _group_tie_blocks(vals, active_mask=am, tol=tol_use)
    if len(blocks) <= 1:
        return True, 1.0, np.zeros(64, dtype=np.float64)

    rows = []
    for k in range(len(blocks) - 1):
        for u in blocks[k]:
            au, rem = divmod(u, 16)
            bu, cu = divmod(rem, 4)
            for v in blocks[k + 1]:
                av, rem2 = divmod(v, 16)
                bv, cv = divmod(rem2, 4)
                row = np.zeros(13, dtype=np.float64)
                row[au] += 1.0
                row[4 + bu] += 1.0
                row[8 + cu] += 1.0
                row[av] -= 1.0
                row[4 + bv] -= 1.0
                row[8 + cv] -= 1.0
                row[12] = 1.0
                rows.append(row)

    A_ub = np.asarray(rows, dtype=np.float64)
    b_ub = np.zeros(A_ub.shape[0], dtype=np.float64)
    c_obj = np.zeros(13, dtype=np.float64)
    c_obj[12] = -1.0
    bounds = (
        [(0.0, 0.0)] + [(-1.0, 1.0)] * 3
        + [(0.0, 0.0)] + [(-1.0, 1.0)] * 3
        + [(0.0, 0.0)] + [(-1.0, 1.0)] * 3
        + [(0.0, 1.0)]
    )
    res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if res.success and res.x[12] > 1e-6:
        a = res.x[0:4]
        b = res.x[4:8]
        c = res.x[8:12]
        theta = (a[:, None, None] + b[None, :, None] + c[None, None, :]).ravel()
        return True, float(res.x[12]), theta
    return False, (float(res.x[12]) if res.success else 0.0), None


def scott_lp_3way_pairwise(
    M: np.ndarray,
    active_mask: Optional[np.ndarray] = None,
    tol: Optional[float] = None,
) -> Tuple[bool, float, Optional[np.ndarray]]:
    """Exact 37-variable Scott LP zero-distance shortcut for M_pair(4^3): M_{abc} = g(phi_{ab}+phi_{ac}+phi_{bc}).

    By Farkas' Lemma / Scott's Theorem on the 36-dim linear subspace L_{<=2}^0(4^3),
    M is representable as a monotone transform of SOME arbitrary Order-1 + Order-2
    model (with ZERO Order-3 interaction) iff this LP has optimal margin t > 0.
    Uses scale-relative tie tolerance 1e-8 * max(span, 1.0) and margin cutoff 1e-6.
    """
    vals = np.asarray(M, dtype=np.float64).ravel()
    assert vals.shape == (64,)
    am = None if active_mask is None else np.asarray(active_mask, dtype=bool).ravel()
    act_vals = vals if am is None else vals[am]
    span = float(np.max(act_vals) - np.min(act_vals)) if len(act_vals) > 0 else 0.0
    tol_use = (1e-8 * max(span, 1.0)) if tol is None else float(tol)
    blocks = _group_tie_blocks(vals, active_mask=am, tol=tol_use)
    if len(blocks) <= 1:
        return True, 1.0, np.zeros(64, dtype=np.float64)

    B = BASIS_PAIR_3WAY  # (64, 36)
    d = B.shape[1]
    rows = []
    for k in range(len(blocks) - 1):
        for u in blocks[k]:
            bu = B[u]
            for v in blocks[k + 1]:
                row = np.empty(d + 1, dtype=np.float64)
                row[:d] = bu - B[v]
                row[d] = 1.0
                rows.append(row)

    A_ub = np.asarray(rows, dtype=np.float64)
    b_ub = np.zeros(A_ub.shape[0], dtype=np.float64)
    c_obj = np.zeros(d + 1, dtype=np.float64)
    c_obj[d] = -1.0
    bounds = [(-1.0, 1.0)] * d + [(0.0, 1.0)]
    res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if res.success and res.x[d] > 1e-6:
        theta = B @ res.x[:d]
        return True, float(res.x[d]), theta
    return False, (float(res.x[d]) if res.success else 0.0), None


def scott_lp_3way_warmstart(
    Y: np.ndarray,
    W: np.ndarray,
    mode: str = "additive",
) -> Optional[np.ndarray]:
    """Relaxed weighted minimum-violation Scott LP returning a globally informed
    witness coefficient vector beta in R^d (d=9 for additive, d=36 for pairwise).
    """
    y = np.asarray(Y, dtype=np.float64).ravel()
    w = np.asarray(W, dtype=np.float64).ravel()
    B = BASIS_ADD_3WAY if mode == "additive" else BASIS_PAIR_3WAY
    d = B.shape[1]

    active = np.flatnonzero(w > 1e-10 * max(float(np.max(w)), 1.0))
    if len(active) < 4:
        return None
    ord_a = active[np.argsort(y[active])]
    na = len(ord_a)

    # Compare pairs at rank strides 1, 2, 4, 8 where y[v] > y[u] -> ~180-220 constraints
    pair_u = []
    pair_v = []
    pair_wt = []
    for stride in (1, 2, 4, 8):
        for p in range(0, na - stride):
            u = int(ord_a[p])
            v = int(ord_a[p + stride])
            dy = float(y[v] - y[u])
            if dy > 1e-10:
                pair_u.append(u)
                pair_v.append(v)
                # Weight by precision harmonic mean * rank-gap relevance
                pair_wt.append(float(np.sqrt((w[u] * w[v]) / (w[u] + w[v]))))

    M_c = len(pair_u)
    if M_c == 0:
        return None
    pair_wt_arr = np.asarray(pair_wt, dtype=np.float64)
    pair_wt_arr /= max(float(np.mean(pair_wt_arr)), 1e-12)

    # Variables: beta (0..d-1), slacks xi_0..xi_{M_c-1} >= 0
    # Constraints: (B[u] - B[v]) @ beta - xi_m <= -1.0  (enforces theta_v - theta_u >= 1 - xi_m)
    # Fix scale via ||beta||_inf <= 10.0 so trivial beta=0 incurs full slack cost
    from scipy.sparse import csc_matrix, hstack, eye as speye

    diff_B = B[pair_u] - B[pair_v]  # (M_c, d)
    A_ub = hstack([csc_matrix(diff_B), -speye(M_c, format="csc")], format="csc")
    b_ub = np.full(M_c, -1.0, dtype=np.float64)
    c_obj = np.concatenate([np.zeros(d, dtype=np.float64), pair_wt_arr])
    bounds = [(-10.0, 10.0)] * d + [(0.0, None)] * M_c
    res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if res.success:
        beta = res.x[:d]
        nrm = float(np.linalg.norm(beta))
        if nrm > 1e-10:
            return beta / nrm
    return None


# =============================================================================
# 3. C-Accelerated Exact Chan/Welford N-Cell PAVA + Multi-Start Projection
# =============================================================================

_C_3WAY_SOURCE = r"""
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* Exact zero-subtraction Chan/Welford weighted PAVA for arbitrary n <= 64 */
static inline double pava_n_early(
    const double *y, const double *w, const int32_t *ord, int n, double best_sse
) {
    double m[64], sw[64];
    int top = 0;
    double sse = 0.0;
    for (int i = 0; i < n; ++i) {
        int idx = ord[i];
        double cw = w[idx];
        if (cw <= 0.0) continue;
        double cm = y[idx];
        while (top > 0 && m[top - 1] > cm) {
            top--;
            double pm = m[top];
            double pw = sw[top];
            double nw = pw + cw;
            double delta = pm - cm;
            sse += (pw * cw / nw) * delta * delta;
            if (sse >= best_sse) {
                return sse;
            }
            cm = (pw * pm + cw * cm) / nw;
            cw = nw;
        }
        m[top] = cm;
        sw[top] = cw;
        top++;
    }
    return sse;
}

static inline void pava_n_reconstruct(
    const double *y, const double *w, const int32_t *ord, int n, double *out
) {
    double m[64], sw[64];
    int st[64], en[64];
    int top = 0;
    for (int i = 0; i < n; ++i) {
        int idx = ord[i];
        double cm = y[idx];
        double cw = w[idx] > 0.0 ? w[idx] : 1e-30;
        int s = i;
        while (top > 0 && m[top - 1] > cm) {
            top--;
            double pw = sw[top];
            double nw = pw + cw;
            cm = (pw * m[top] + cw * cm) / nw;
            cw = nw;
            s = st[top];
        }
        m[top] = cm;
        sw[top] = cw;
        st[top] = s;
        en[top] = i;
        top++;
    }
    for (int k = 0; k < top; ++k) {
        double mv = m[k];
        for (int i = st[k]; i <= en[k]; ++i) {
            out[ord[i]] = mv;
        }
    }
}

/* Fast insertion sort of n <= 64 indices by theta[idx] (ties broken stably by index) */
static inline void argsort_n(const double *theta, int n, int32_t *ord) {
    for (int i = 0; i < n; ++i) {
        double v = theta[i];
        int j = i;
        while (j > 0 && theta[ord[j - 1]] > v) {
            ord[j] = ord[j - 1];
            j--;
        }
        ord[j] = i;
    }
}

/* Evaluate PAVA SSE for witness beta (length d) given basis B (n x d, row-major) */
static inline double eval_beta_sse(
    const double *beta, const double *B, int n, int d,
    const double *Y, const double *W, double best_sse, int32_t *ord_buf
) {
    double theta[64];
    for (int i = 0; i < n; ++i) {
        const double *Bi = B + (size_t)i * (size_t)d;
        double s = 0.0;
        for (int j = 0; j < d; ++j) s += Bi[j] * beta[j];
        theta[i] = s;
    }
    argsort_n(theta, n, ord_buf);
    return pava_n_early(Y, W, ord_buf, n, best_sse);
}

/* Cholesky solve (L L^T) x = rhs in place for lower-triangular L (d x d) */
static inline void chol_solve(const double *L, int d, double *x) {
    for (int i = 0; i < d; ++i) {
        double s = x[i];
        const double *Li = L + (size_t)i * (size_t)d;
        for (int j = 0; j < i; ++j) s -= Li[j] * x[j];
        x[i] = s / Li[i];
    }
    for (int i = d - 1; i >= 0; --i) {
        double s = x[i];
        for (int j = i + 1; j < d; ++j) s -= L[(size_t)j * (size_t)d + i] * x[j];
        x[i] = s / L[(size_t)i * (size_t)d + i];
    }
}

static inline int cholesky_decomp(const double *A, int d, double *L) {
    memset(L, 0, (size_t)d * (size_t)d * sizeof(double));
    for (int i = 0; i < d; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = A[(size_t)i * (size_t)d + j];
            for (int k = 0; k < j; ++k) {
                s -= L[(size_t)i * (size_t)d + k] * L[(size_t)j * (size_t)d + k];
            }
            if (i == j) {
                if (s <= 1e-14) return 0;
                L[(size_t)i * (size_t)d + j] = sqrt(s);
            } else {
                L[(size_t)i * (size_t)d + j] = s / L[(size_t)j * (size_t)d + j];
            }
        }
    }
    return 1;
}

static inline void normalize_vec(double *v, int d) {
    double n2 = 0.0;
    for (int j = 0; j < d; ++j) n2 += v[j] * v[j];
    if (n2 > 1e-24) {
        double inv = 1.0 / sqrt(n2);
        for (int j = 0; j < d; ++j) v[j] *= inv;
    }
}

/* Deterministic splitmix64 PRNG for zero-overhead thread-safe random-ray polish */
static inline double next_uniform_signed(uint64_t *st) {
    uint64_t z = (*st += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z = z ^ (z >> 31);
    return ((double)(z >> 11) * (1.0 / 4503599627370496.0)) * 2.0 - 1.0;
}

/* Multi-start alternating PAVA-LS + coordinate/ray polish projection onto M_L(n).
 * Guarantees every candidate is strictly feasible (certified by witness beta in R^d).
 * Supports exact lower_abort fast-path (aborts as soon as sse < lower_abort).
 */
double project_cone_multistart(
    const double *Y,           /* length n (<= 64) */
    const double *W,           /* length n, non-negative weights */
    const double *B,           /* shape (n, d), row-major basis of L */
    int32_t n,
    int32_t d,                 /* <= 36 */
    const double *starts,      /* shape (S, d), row-major initial witnesses */
    int32_t S,
    int32_t als_iters,
    int32_t polish_rounds,
    double lower_abort,        /* <= 0 disables */
    uint64_t seed,
    double *out_beta,          /* optional length d */
    int32_t *out_ord,          /* optional length n */
    double *out_proj           /* optional length n */
) {
    /* Scale-invariant zero tolerance */
    double sw_tot = 0.0, ym = 0.0;
    for (int i = 0; i < n; ++i) { sw_tot += W[i]; ym += W[i] * Y[i]; }
    ym /= (sw_tot > 0.0 ? sw_tot : 1.0);
    double y_wvar = 0.0;
    for (int i = 0; i < n; ++i) { double diff = Y[i] - ym; y_wvar += W[i] * diff * diff; }
    double zero_tol = 1e-22 * (y_wvar > 0.0 ? y_wvar : 1.0);

    /* Precompute weighted Gram matrix G = B^T W B + eps*I and Cholesky L (d <= 36) */
    double G[36 * 36], Lchol[36 * 36];
    double g_tr = 0.0;
    for (int j = 0; j < d; ++j) {
        for (int k = 0; k <= j; ++k) {
            double s = 0.0;
            for (int i = 0; i < n; ++i) {
                s += W[i] * B[(size_t)i * (size_t)d + j] * B[(size_t)i * (size_t)d + k];
            }
            G[(size_t)j * (size_t)d + k] = s;
            G[(size_t)k * (size_t)d + j] = s;
            if (j == k) g_tr += s;
        }
    }
    double reg = 1e-6 * (g_tr / (double)d + 1e-12);
    for (int j = 0; j < d; ++j) G[(size_t)j * (size_t)d + j] += reg;
    int has_chol = cholesky_decomp(G, d, Lchol);

    double best_sse = 1e300;
    double best_beta[36];
    int32_t best_ord[64];
    memset(best_beta, 0, sizeof(best_beta));
    for (int i = 0; i < n; ++i) best_ord[i] = i;

    double cur_beta[36], cand_beta[36], pava_fit[64], rhs[36];
    int32_t cur_ord[64], tmp_ord[64];

    for (int s_idx = 0; s_idx < S; ++s_idx) {
        for (int j = 0; j < d; ++j) cur_beta[j] = starts[(size_t)s_idx * (size_t)d + j];
        normalize_vec(cur_beta, d);
        double cur_sse = eval_beta_sse(cur_beta, B, n, d, Y, W, 1e300, cur_ord);

        if (cur_sse < best_sse) {
            best_sse = cur_sse;
            memcpy(best_beta, cur_beta, (size_t)d * sizeof(double));
            memcpy(best_ord, cur_ord, (size_t)n * sizeof(int32_t));
            if (best_sse <= zero_tol) { best_sse = 0.0; goto done; }
            if (lower_abort > 0.0 && best_sse < lower_abort) goto done;
        }

        /* Alternating PAVA -> Weighted-LS projection refinement */
        if (has_chol && als_iters > 0) {
            for (int it = 0; it < als_iters; ++it) {
                pava_n_reconstruct(Y, W, cur_ord, n, pava_fit);
                /* Center pava_fit weighted by W */
                double pm = 0.0;
                for (int i = 0; i < n; ++i) pm += W[i] * pava_fit[i];
                pm /= (sw_tot > 0.0 ? sw_tot : 1.0);
                for (int j = 0; j < d; ++j) {
                    double acc = 0.0;
                    for (int i = 0; i < n; ++i) {
                        acc += W[i] * B[(size_t)i * (size_t)d + j] * (pava_fit[i] - pm);
                    }
                    rhs[j] = acc;
                }
                chol_solve(Lchol, d, rhs);
                normalize_vec(rhs, d);

                int improved = 0;
                static const double alphas[3] = {1.0, 0.5, 0.25};
                for (int ai = 0; ai < 3; ++ai) {
                    double a = alphas[ai];
                    for (int j = 0; j < d; ++j) cand_beta[j] = (1.0 - a) * cur_beta[j] + a * rhs[j];
                    normalize_vec(cand_beta, d);
                    double cs = eval_beta_sse(cand_beta, B, n, d, Y, W, cur_sse, tmp_ord);
                    if (cs < cur_sse - 1e-12) {
                        cur_sse = cs;
                        memcpy(cur_beta, cand_beta, (size_t)d * sizeof(double));
                        memcpy(cur_ord, tmp_ord, (size_t)n * sizeof(int32_t));
                        improved = 1;
                        if (cur_sse < best_sse) {
                            best_sse = cur_sse;
                            memcpy(best_beta, cur_beta, (size_t)d * sizeof(double));
                            memcpy(best_ord, cur_ord, (size_t)n * sizeof(int32_t));
                            if (best_sse <= zero_tol) { best_sse = 0.0; goto done; }
                            if (lower_abort > 0.0 && best_sse < lower_abort) goto done;
                        }
                        break;
                    }
                }
                if (!improved) break;
            }
        }
    }

    /* Multi-scale coordinate + random-ray pattern polish around best_beta */
    if (polish_rounds > 0) {
        static const double scales[5] = {0.35, 0.16, 0.07, 0.03, 0.012};
        uint64_t rng_st = seed ^ 0xA5A5A5A55A5A5A5AULL;
        for (int rd = 0; rd < polish_rounds; ++rd) {
            int any_imp = 0;
            for (int si = 0; si < 5; ++si) {
                double h = scales[si];
                /* Coordinate probes */
                for (int j = 0; j < d; ++j) {
                    for (int sgn = -1; sgn <= 1; sgn += 2) {
                        memcpy(cand_beta, best_beta, (size_t)d * sizeof(double));
                        cand_beta[j] += (double)sgn * h;
                        normalize_vec(cand_beta, d);
                        double cs = eval_beta_sse(cand_beta, B, n, d, Y, W, best_sse, tmp_ord);
                        if (cs < best_sse - 1e-12) {
                            best_sse = cs;
                            memcpy(best_beta, cand_beta, (size_t)d * sizeof(double));
                            memcpy(best_ord, tmp_ord, (size_t)n * sizeof(int32_t));
                            any_imp = 1;
                            if (best_sse <= zero_tol) { best_sse = 0.0; goto done; }
                            if (lower_abort > 0.0 && best_sse < lower_abort) goto done;
                        }
                    }
                }
                /* Random-ray probes to cross diagonal cone boundaries */
                int n_rays = (d <= 12) ? 24 : 40;
                for (int r = 0; r < n_rays; ++r) {
                    double dir[36];
                    for (int j = 0; j < d; ++j) dir[j] = next_uniform_signed(&rng_st);
                    normalize_vec(dir, d);
                    for (int j = 0; j < d; ++j) cand_beta[j] = best_beta[j] + h * dir[j];
                    normalize_vec(cand_beta, d);
                    double cs = eval_beta_sse(cand_beta, B, n, d, Y, W, best_sse, tmp_ord);
                    if (cs < best_sse - 1e-12) {
                        best_sse = cs;
                        memcpy(best_beta, cand_beta, (size_t)d * sizeof(double));
                        memcpy(best_ord, tmp_ord, (size_t)n * sizeof(int32_t));
                        any_imp = 1;
                        if (best_sse <= zero_tol) { best_sse = 0.0; goto done; }
                        if (lower_abort > 0.0 && best_sse < lower_abort) goto done;
                    }
                }
            }
            if (!any_imp) break;
        }
    }

done:
    if (out_beta != NULL) memcpy(out_beta, best_beta, (size_t)d * sizeof(double));
    if (out_ord != NULL) memcpy(out_ord, best_ord, (size_t)n * sizeof(int32_t));
    if (out_proj != NULL) pava_n_reconstruct(Y, W, best_ord, n, out_proj);
    return best_sse;
}

void project_cone_batch(
    const double *Y_batch,     /* shape (B_sz, n) */
    const double *W,           /* shape (n,) */
    const double *B,           /* shape (n, d) */
    int32_t B_sz,
    int32_t n,
    int32_t d,
    const double *starts_batch,/* shape (B_sz, S, d) */
    int32_t S,
    int32_t als_iters,
    int32_t polish_rounds,
    double lower_abort,
    uint64_t base_seed,
    const int32_t *draw_ids,   /* optional global draw indices (length B_sz) for order-invariant seeding */
    double *out_sse            /* shape (B_sz,) */
) {
    #pragma omp parallel for schedule(dynamic, 4)
    for (int b = 0; b < B_sz; ++b) {
        uint64_t gid = (draw_ids != NULL) ? (uint64_t)draw_ids[b] : (uint64_t)b;
        out_sse[b] = project_cone_multistart(
            Y_batch + (size_t)b * (size_t)n,
            W, B, n, d,
            starts_batch + (size_t)b * (size_t)S * (size_t)d,
            S, als_iters, polish_rounds, lower_abort,
            base_seed + gid * 1000003ULL,
            NULL, NULL, NULL
        );
    }
}
"""


def _build_monotone_invariant_starts(
    Y: np.ndarray,
    W: np.ndarray,
    B: np.ndarray,
    n_random: int = 10,
    extra_starts: Optional[List[np.ndarray]] = None,
    seed: int = 0,
) -> np.ndarray:
    """Construct monotone-link-invariant deterministic starts in R^d for a table Y (n,).

    Includes weighted OLS projections of:
      0. Raw Y
      1. Normal-score ranks Phi^{-1}(rank(Y))  [exact invariant to ANY monotone g!]
      2. log(Y - Y_min + 0.05*sd)              [convex/exp/log-normal links]
      3. -log(Y_max - Y + 0.05*sd)             [concave/ceiling-saturated links]
      4. rank^2 and -(1-rank)^2                [hard floor / hard ceiling links]
      + extra_starts (e.g. relaxed Scott LP witness) + deterministic seeded random starts.
    """
    y = np.asarray(Y, dtype=np.float64).ravel()
    w = np.asarray(W, dtype=np.float64).ravel()
    n, d = B.shape

    # Precompute weighted projection matrix P_W = (B^T W B + eps I)^{-1} B^T W
    Bw = B * w[:, None]
    G = B.T @ Bw
    reg = 1e-6 * (float(np.trace(G)) / max(d, 1) + 1e-12)
    G_inv_BtW = np.linalg.solve(G + reg * np.eye(d), Bw.T)  # (d, n)

    w_sum = max(float(np.sum(w)), 1e-15)

    def proj_target(t: np.ndarray) -> np.ndarray:
        tm = float(np.sum(w * t)) / w_sum
        b = G_inv_BtW @ (t - tm)
        nrm = float(np.linalg.norm(b))
        return (b / nrm) if nrm > 1e-12 else np.eye(1, d)[0]

    # Ranks in (0, 1)
    ord_y = np.argsort(y)
    ranks = np.empty(n, dtype=np.float64)
    ranks[ord_y] = (np.arange(n, dtype=np.float64) + 0.5) / float(n)
    z_rank = norm.ppf(ranks)
    sd_y = max(float(np.std(y)), 1e-8)
    y_log = np.log(np.maximum(y - float(np.min(y)), 0.0) + 0.05 * sd_y)
    y_nlog = -np.log(np.maximum(float(np.max(y)) - y, 0.0) + 0.05 * sd_y)

    starts = [
        proj_target(y),
        proj_target(z_rank),
        proj_target(y_log),
        proj_target(y_nlog),
        proj_target(ranks * ranks),
        proj_target(-((1.0 - ranks) ** 2)),
    ]
    if extra_starts is not None:
        for es in extra_starts:
            if es is not None and len(es) == d:
                nrm = float(np.linalg.norm(es))
                if nrm > 1e-12:
                    starts.append(np.asarray(es, dtype=np.float64) / nrm)

    if n_random > 0:
        rng = np.random.default_rng(seed)
        # Half perturbed around rank start, half pure random unit directions
        n_pert = n_random // 2
        for _ in range(n_pert):
            v = starts[1] + 0.4 * rng.normal(size=d)
            starts.append(v / max(float(np.linalg.norm(v)), 1e-12))
        for _ in range(n_random - n_pert):
            v = rng.normal(size=d)
            starts.append(v / max(float(np.linalg.norm(v)), 1e-12))

    return np.ascontiguousarray(np.vstack(starts), dtype=np.float64)


class ACM3WayProjector:
    """Fast C-accelerated multi-start PAVA + Scott LP projector for 4^3 tables.

    Supports mode="additive" (M_add(4^3), 12-var Scott LP, d=9) and
    mode="pairwise" (M_pair(4^3), 37-var Scott LP, d=36, 27 Order-3 df),
    plus mode="2way_test" (4x4, d=6) for exact parity checks against ACM4x4Projector.
    """

    def __init__(self, mode: str = "pairwise"):
        if mode == "additive":
            self.B = BASIS_ADD_3WAY
            self.n = 64
        elif mode == "pairwise":
            self.B = BASIS_PAIR_3WAY
            self.n = 64
        elif mode == "2way_test":
            self.B = BASIS_ADD_2WAY
            self.n = 16
        else:
            raise ValueError(f"Unknown mode: {mode}")
        self.mode = mode
        self.d = int(self.B.shape[1])
        self._lib = self._load_or_compile_c()

    @staticmethod
    def _load_or_compile_c():
        c_file = SCRATCH_DIR / "_acm_pava_3way.c"
        needs_build = (not SO_3WAY_PATH.exists()) or (
            not c_file.exists() or c_file.read_text() != _C_3WAY_SOURCE
        )
        if needs_build:
            tmp_c = SCRATCH_DIR / f"_acm_pava_3way.{os.getpid()}.c"
            tmp_so = SCRATCH_DIR / f"_acm_pava_3way.{os.getpid()}.so"
            tmp_c.write_text(_C_3WAY_SOURCE)
            cmd = [
                "gcc", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC",
                str(tmp_c), "-o", str(tmp_so), "-lm",
            ]
            subprocess.run(cmd, check=True)
            os.replace(tmp_so, SO_3WAY_PATH)
            os.replace(tmp_c, c_file)
        lib = ctypes.CDLL(str(SO_3WAY_PATH))
        lib.project_cone_multistart.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_double,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.project_cone_multistart.restype = ctypes.c_double
        lib.project_cone_batch.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_double,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.project_cone_batch.restype = None
        return lib

    def project(
        self,
        Y: np.ndarray,
        W: np.ndarray,
        use_scott_lp: bool = True,
        n_random_starts: int = 16,
        als_iters: int = 15,
        polish_rounds: int = 3,
        seed: int = 0,
        extra_starts: Optional[List[np.ndarray]] = None,
    ) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        """Project single table Y onto M_add(4^3) or M_pair(4^3).
        Returns (sse, proj_flat, best_beta, best_ord).
        """
        y_arr = np.ascontiguousarray(np.asarray(Y, dtype=np.float64).ravel())
        w_arr = np.ascontiguousarray(np.asarray(W, dtype=np.float64).ravel())
        assert y_arr.shape == (self.n,) and w_arr.shape == (self.n,)

        extra = list(extra_starts) if extra_starts is not None else []
        if use_scott_lp and self.n == 64:
            active = w_arr > 1e-10 * max(float(np.max(w_arr)), 1.0)
            if self.mode == "additive":
                ok, _, th = scott_lp_3way_additive(y_arr, active_mask=active)
            else:
                ok, _, th = scott_lp_3way_pairwise(y_arr, active_mask=active)
            if ok and th is not None:
                # Exact zero-distance certificate! Reconstruct ord from witness th
                ord_exact = np.argsort(th).astype(np.int32)
                beta_exact = self.B.T @ th
                nrm = float(np.linalg.norm(beta_exact))
                if nrm > 1e-12:
                    beta_exact /= nrm
                return 0.0, y_arr.copy(), beta_exact, ord_exact
            # Add relaxed Scott LP warm-start for global cone guidance
            lp_ws = scott_lp_3way_warmstart(y_arr, w_arr, mode=self.mode)
            if lp_ws is not None:
                extra.append(lp_ws)

        starts = _build_monotone_invariant_starts(
            y_arr, w_arr, self.B, n_random=n_random_starts, extra_starts=extra, seed=seed
        )
        out_beta = np.empty(self.d, dtype=np.float64)
        out_ord = np.empty(self.n, dtype=np.int32)
        out_proj = np.empty(self.n, dtype=np.float64)
        sse = self._lib.project_cone_multistart(
            y_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            w_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            self.B.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            self.n,
            self.d,
            starts.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            int(starts.shape[0]),
            int(als_iters),
            int(polish_rounds),
            0.0,
            ctypes.c_uint64(seed + 13),
            out_beta.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_ord.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_proj.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return float(sse), out_proj, out_beta, out_ord

    def project_batch(
        self,
        Y_batch: np.ndarray,
        W: np.ndarray,
        n_random_starts: int = 2,
        als_iters: int = 10,
        polish_rounds: int = 2,
        lower_abort: float = 0.0,
        seed: int = 0,
        draw_ids: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Batch feasible-point projection for bootstrap draws (seeded by global draw index)."""
        yb = np.ascontiguousarray(np.asarray(Y_batch, dtype=np.float64).reshape(-1, self.n))
        w_arr = np.ascontiguousarray(np.asarray(W, dtype=np.float64).ravel())
        B_sz = yb.shape[0]
        if B_sz == 0:
            return np.empty(0, dtype=np.float64)
        gids = np.arange(B_sz, dtype=np.int32) if draw_ids is None else np.ascontiguousarray(np.asarray(draw_ids, dtype=np.int32).ravel())
        assert len(gids) == B_sz

        # Vectorized monotone-invariant starts for all B_sz tables in Python (~0.3 ms total!)
        Bw = self.B * w_arr[:, None]
        G = self.B.T @ Bw
        reg = 1e-6 * (float(np.trace(G)) / max(self.d, 1) + 1e-12)
        G_inv_BtW = np.linalg.solve(G + reg * np.eye(self.d), Bw.T)  # (d, n)
        w_sum = max(float(np.sum(w_arr)), 1e-15)
        wn = w_arr / w_sum

        def batch_proj(T: np.ndarray) -> np.ndarray:
            tm = T @ wn
            coef = (T - tm[:, None]) @ G_inv_BtW.T  # (B_sz, d)
            nrm = np.linalg.norm(coef, axis=1, keepdims=True)
            return np.where(nrm > 1e-12, coef / np.maximum(nrm, 1e-12), 1.0 / np.sqrt(self.d))

        # 6 core monotone-invariant starts
        ord_y = np.argsort(yb, axis=1)
        ranks = np.empty_like(yb)
        rows = np.arange(B_sz)[:, None]
        ranks[rows, ord_y] = (np.arange(self.n, dtype=np.float64) + 0.5) / float(self.n)
        z_rank = norm.ppf(ranks)
        sd_y = np.maximum(np.std(yb, axis=1, keepdims=True), 1e-8)
        y_log = np.log(np.maximum(yb - np.min(yb, axis=1, keepdims=True), 0.0) + 0.05 * sd_y)
        y_nlog = -np.log(np.maximum(np.max(yb, axis=1, keepdims=True) - yb, 0.0) + 0.05 * sd_y)

        s_list = [
            batch_proj(yb),
            batch_proj(z_rank),
            batch_proj(y_log),
            batch_proj(y_nlog),
            batch_proj(ranks * ranks),
            batch_proj(-((1.0 - ranks) ** 2)),
        ]
        if n_random_starts > 0:
            # Seed each draw's random starts strictly by its global draw index (AUDIT 1 T04-S7)
            rand_blocks = np.empty((B_sz, n_random_starts, self.d), dtype=np.float64)
            for b_i in range(B_sz):
                rng_b = np.random.default_rng(int(seed) + 991 + 10007 * int(gids[b_i]))
                v = s_list[1][b_i][None, :] + 0.4 * rng_b.normal(size=(n_random_starts, self.d))
                v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
                rand_blocks[b_i] = v
            starts_b = np.ascontiguousarray(
                np.concatenate([np.stack(s_list, axis=1), rand_blocks], axis=1), dtype=np.float64
            )
        else:
            starts_b = np.ascontiguousarray(np.stack(s_list, axis=1), dtype=np.float64)

        S = int(starts_b.shape[1])
        out_sse = np.empty(B_sz, dtype=np.float64)
        self._lib.project_cone_batch(
            yb.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            w_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            self.B.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            B_sz,
            self.n,
            self.d,
            starts_b.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            S,
            int(als_iters),
            int(polish_rounds),
            float(lower_abort),
            ctypes.c_uint64(seed + 77),
            gids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_sse.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return out_sse


# =============================================================================
# 4. GMS Plateau-Aware 64-Cell Snapping & Doubly-Robust 3-Way WEFT Balancing
# =============================================================================

def _gms_snap_64(proj_64: np.ndarray, W_64: np.ndarray, ord_64: np.ndarray, kappa: float) -> np.ndarray:
    """Plateau-aware GMS snapping along optimal 64-cell cone order (stays strictly in C_ord).

    Safely skips inactive cells (W_64 <= 0) during block formation/merging so empty/sparse
    cells never cause ZeroDivisionError or inflate max_cell_var to 1e15, and fills inactive
    positions monotonically from adjacent active blocks along ord_64.
    """
    Mp = proj_64[ord_64]
    Wp = W_64[ord_64]
    n_cells = len(Mp)
    blocks = []  # [sum_wm, sum_w, idxs, max_cell_var]
    for pos in range(n_cells):
        wt = float(Wp[pos])
        if wt <= 0.0:
            continue
        val = float(Mp[pos])
        cvar = 1.0 / wt
        if blocks and abs(val - blocks[-1][0] / blocks[-1][1]) <= 1e-10:
            blocks[-1][0] += wt * val
            blocks[-1][1] += wt
            blocks[-1][2].append(pos)
            blocks[-1][3] = max(blocks[-1][3], cvar)
        else:
            blocks.append([wt * val, wt, [pos], cvar])

    if not blocks:
        return proj_64.copy()

    while len(blocks) > 1:
        best_g = -1
        best_z = float("inf")
        for g in range(len(blocks) - 1):
            m1 = blocks[g][0] / blocks[g][1]
            m2 = blocks[g + 1][0] / blocks[g + 1][1]
            se_pool = np.sqrt(1.0 / blocks[g][1] + 1.0 / blocks[g + 1][1])
            se_cell = np.sqrt(blocks[g][3] + blocks[g + 1][3])
            k_tot = len(blocks[g][2]) + len(blocks[g + 1][2])
            se_eff = max(se_pool, se_cell * np.sqrt(max(1.0, np.log(k_tot))))
            z = (m2 - m1) / max(se_eff, 1e-12)
            if z < best_z:
                best_z = z
                best_g = g
        if best_z < kappa:
            blocks[best_g][0] += blocks[best_g + 1][0]
            blocks[best_g][1] += blocks[best_g + 1][1]
            blocks[best_g][2].extend(blocks[best_g + 1][2])
            blocks[best_g][3] = max(blocks[best_g][3], blocks[best_g + 1][3])
            blocks.pop(best_g + 1)
        else:
            break

    snapped_ord = np.full(n_cells, np.nan, dtype=np.float64)
    for swm, sw, idxs, _ in blocks:
        m = swm / sw
        for pos in idxs:
            snapped_ord[pos] = m

    # Monotonically fill any inactive (W <= 0) positions along ord_64
    if np.any(np.isnan(snapped_ord)):
        first_val = blocks[0][0] / blocks[0][1]
        cur_val = first_val
        for pos in range(n_cells):
            if np.isnan(snapped_ord[pos]):
                snapped_ord[pos] = cur_val
            else:
                cur_val = snapped_ord[pos]

    snapped = np.empty_like(proj_64)
    snapped[ord_64] = snapped_ord
    return snapped


def compute_triad_cell_stats(
    X: np.ndarray,
    y: np.ndarray,
    i: int,
    j: int,
    k: int,
    mode: str = "pairwise",
    oof: Optional[Dict] = None,
    use_ld_balancing: bool = True,
    pair_list_in_oof: Optional[List[Tuple[int, int]]] = None,
) -> Dict:
    """Compute Doubly-Robust WEFT-balanced 64-cell means, variances, and active-cell count
    for triad (i, j, k).

    - mode="additive": g_base(a,b,c) = E_{s}[g_bar(b_i(a) + b_j(b) + b_k(c) + s)] in M_add(4^3).
    - mode="pairwise": extracts all Order-1 (i,j,k) + Order-2 ((i,j),(i,k),(j,k)) terms present
      in oof (Order-2 SIM) so g_base(a,b,c) lies IDENTICALLY in M_pair(4^3), and balances
      residuals Y - yhat_oof over S_{-ijk}^{out}!
    """
    N, L = X.shape
    cell_code = X[:, i] * 16 + X[:, j] * 4 + X[:, k]

    if use_ld_balancing and oof is not None:
        fold_id = oof["fold_id"]
        Z_oof = oof["Z"]
        models = oof["models"]
        n_folds = oof["n_folds"]

        # Identify which columns of Z_oof belong strictly inside triad (i, j, k)
        in_cols = list(range(3 * i, 3 * i + 3)) + list(range(3 * j, 3 * j + 3)) + list(range(3 * k, 3 * k + 3))
        if mode == "pairwise" and pair_list_in_oof is not None:
            # Z_oof layout: [3*L additive, (optional Z_extra), 9-col blocks for pair_list_in_oof]
            # Locate pair blocks from the end of Z_oof
            n_pair_cols = 9 * len(pair_list_in_oof)
            pair_base = Z_oof.shape[1] - n_pair_cols
            assert pair_base >= 3 * L, (
                f"Z_oof width {Z_oof.shape[1]} < 3*L ({3 * L}) + 9*len(pair_list_in_oof) ({n_pair_cols})"
            )
            triad_pairs = {(min(a, b), max(a, b)) for a, b in ((i, j), (i, k), (j, k))}
            for p_idx, p_tup in enumerate(pair_list_in_oof):
                p_norm = (min(int(p_tup[0]), int(p_tup[1])), max(int(p_tup[0]), int(p_tup[1])))
                if p_norm in triad_pairs:
                    c0 = pair_base + 9 * p_idx
                    in_cols.extend(range(c0, c0 + 9))

        in_cols_arr = np.array(in_cols, dtype=np.int32)
        # Compute OOF phi_in for each observation using its own held-out fold model
        phi_in_obs = np.empty(N, dtype=np.float64)
        for fk in range(n_folds):
            va = fold_id == fk
            beta_in = models[fk]["beta"][in_cols_arr]
            phi_in_obs[va] = Z_oof[va][:, in_cols_arr] @ beta_in

        s_rest = oof["phi_oof"] - phi_in_obs
        psi_all = _make_s_basis(s_rest)
        target_mean = np.zeros(psi_all.shape[1], dtype=np.float64)

        # Build exact 64-cell phi_in_table (guaranteed in L_{<=1} or L_{<=2}!)
        mean_beta_in = np.mean([m["beta"][in_cols_arr] for m in models], axis=0)
        # Compute per-cell value of Z_oof[:, in_cols_arr] (identical for all rows in cell c!)
        # For cells with n_c > 0, read directly from first member; for empty cells, fill 0
        phi_in_64 = np.zeros(64, dtype=np.float64)
        for c in range(64):
            idx_c = np.flatnonzero(cell_code == c)
            if len(idx_c) > 0:
                phi_in_64[c] = float(Z_oof[idx_c[0], in_cols_arr] @ mean_beta_in)

        # Guaranteed-M g-computation baseline over 64 midpoint quantile points of P*(S_{-ijk})
        s_grid = np.quantile(s_rest, (np.arange(64) + 0.5) / 64.0)
        gb = oof["g_bar"]
        g_base = np.zeros(64, dtype=np.float64)
        for c in range(64):
            I_c, _ = eval_ispline_basis(phi_in_64[c] + s_grid, gb["knots"])
            g_base[c] = float(np.mean(gb["c0"] + I_c @ gb["coef"]))
        y_res = y - oof["yhat_oof"]
    else:
        psi_all = None
        target_mean = None
        g_base = np.zeros(64, dtype=np.float64)
        y_res = y

    mu = np.zeros(64, dtype=np.float64)
    var = np.zeros(64, dtype=np.float64)
    counts = np.zeros(64, dtype=np.int32)
    cell_idx_list: List[np.ndarray] = []
    cell_w_list: List[np.ndarray] = []
    res_centered = np.zeros(N, dtype=np.float64)

    for c in range(64):
        idx = np.flatnonzero(cell_code == c)
        cell_idx_list.append(idx)
        n_c = len(idx)
        counts[c] = n_c
        if n_c < 2:
            cell_w_list.append(np.empty(0, dtype=np.float64))
            mu[c] = g_base[c] if (use_ld_balancing and oof is not None) else float(np.mean(y))
            var[c] = 1e12  # effectively masked out (weight ~ 1e-12)
            continue
        yc = y_res[idx]
        if psi_all is not None and n_c >= 12:
            w = entropy_balance_weights(psi_all[idx], target_mean, ridge=2e-2)
        else:
            w = np.full(n_c, 1.0 / n_c, dtype=np.float64)
        cell_w_list.append(w)
        r_bar = float(w @ yc)
        mu[c] = g_base[c] + r_bar
        res_centered[idx] = yc - r_bar
        sum_w2 = float(np.sum(w * w))
        denom = max(1.0 - sum_w2, 0.2)
        var[c] = float(np.sum((w * w) * ((yc - r_bar) ** 2))) / denom

    active = counts >= 2
    pos_vars = var[active & (var > 1e-12)]
    v_med = float(np.median(pos_vars)) if len(pos_vars) > 0 else float(np.var(y_res)) / max(N / 64.0, 1.0)
    v_floor = max(1e-3 * v_med, 1e-10)
    W = np.where(active, 1.0 / np.maximum(var, v_floor), 0.0)

    # Interior-active 4^3 cell rank (Fatal-Flaw Fence #2, AUDIT 1 T04-S7): cells with >=5 obs
    # whose raw cell mean sits strictly off the 2% floor/ceiling boundary!
    y_min, y_max = float(np.min(y)), float(np.max(y))
    y_span = max(y_max - y_min, 1e-12)
    raw_sums = np.bincount(cell_code, weights=y, minlength=64)
    raw_means = raw_sums / np.maximum(counts, 1)
    interior_active = (counts >= 5) & (raw_means > y_min + 0.02 * y_span) & (raw_means < y_max - 0.02 * y_span)

    return {
        "mu": mu,
        "var": var,
        "W": W,
        "counts": counts,
        "n_active_cells": int(np.sum(active)),
        "n_interior_active_64": int(np.sum(interior_active)),
        "cell_idx_list": cell_idx_list,
        "cell_w_list": cell_w_list,
        "res_centered": res_centered,
    }


def run_acm_3way(
    X: np.ndarray,
    y: np.ndarray,
    projector: ACM3WayProjector,
    candidate_triads: Optional[Sequence[Tuple[int, int, int]]] = None,
    oof: Optional[Dict] = None,
    pair_list_in_oof: Optional[List[Tuple[int, int]]] = None,
    use_ld_balancing: bool = True,
    n_boot: int = 200,
    seed: int = 0,
    xi: Optional[np.ndarray] = None,
    fast_max_only: bool = True,
    target_triad_idx: Optional[int] = None,
    precomputed_stats: Optional[List[Dict]] = None,
    warm_extra_starts: Optional[List[Optional[List[np.ndarray]]]] = None,
    n_obs_random_starts: int = 24,
    obs_polish_rounds: int = 3,
    n_boot_random_starts: int = 2,
) -> Dict:
    """Run Tier-1 4^3 Three-Way ACM-L2 (mode='additive' or 'pairwise') across candidate triads
    with Scott LP zero-distance shortcut, WEFT LD-balancing, and GMS+plugin envelope FWER.

    Supports precomputed_stats & warm_extra_starts so ACM3_add and ACM3_pair can be evaluated
    on IDENTICAL (mu, W) with ACM3_pair warm-started from ACM3_add (guaranteeing T_pair <= T_add).
    """
    N, L = X.shape
    if precomputed_stats is None and use_ld_balancing and oof is None:
        oof = fit_oof_sim(X, y, n_folds=5, seed=seed)

    triads = list(candidate_triads) if candidate_triads is not None else list(combinations(range(L), 3))
    M = len(triads)
    if xi is None:
        rng = np.random.default_rng(seed + 60017)
        xi = rng.choice(np.array([-1, 1], dtype=np.int8), size=(N, n_boot))
    B = xi.shape[1]

    t_obs = np.zeros(M, dtype=np.float64)
    scott_feasible = np.zeros(M, dtype=bool)
    n_active_arr = np.zeros(M, dtype=np.int32)
    n_int_active_arr = np.zeros(M, dtype=np.int32)
    stats_all = []
    projs = []
    betas = []
    ords = []

    for idx, (i, j, k) in enumerate(triads):
        if precomputed_stats is not None:
            st = precomputed_stats[idx]
        else:
            st = compute_triad_cell_stats(
                X, y, i, j, k,
                mode=projector.mode,
                oof=oof,
                use_ld_balancing=use_ld_balancing,
                pair_list_in_oof=pair_list_in_oof,
            )
        es = warm_extra_starts[idx] if (warm_extra_starts is not None and idx < len(warm_extra_starts)) else None
        sse, proj, beta_k, ord_k = projector.project(
            st["mu"], st["W"], use_scott_lp=True,
            n_random_starts=n_obs_random_starts, als_iters=15, polish_rounds=obs_polish_rounds,
            seed=seed + 17 * idx, extra_starts=es,
        )
        t_obs[idx] = sse
        scott_feasible[idx] = (sse <= 1e-12)
        n_active_arr[idx] = st["n_active_cells"]
        n_int_active_arr[idx] = st["n_interior_active_64"]
        stats_all.append(st)
        projs.append(proj)
        betas.append(beta_k)
        ords.append(ord_k)

    max_t_obs = float(np.max(t_obs)) if M > 0 else 0.0
    kappa = float(np.clip(np.sqrt(np.log(max(N / 64.0, 10.0))), 2.2, 3.5))
    triad_order = np.argsort(-t_obs) if fast_max_only else np.arange(M)

    def eval_max_exceedance(tau: float) -> Tuple[np.ndarray, np.ndarray]:
        mb_plug = np.zeros(B, dtype=np.float64)
        mb_env = np.zeros(B, dtype=np.float64)
        if tau <= 1e-12:
            return np.ones(B, dtype=bool), np.ones(B, dtype=bool)
        la = tau * (1.0 - 1e-12) if fast_max_only else 0.0
        us = tau * (1.0 + 1e-12) if fast_max_only else float("inf")
        for idx in triad_order:
            act_p = mb_plug < us
            act_e = mb_env < us
            any_act = act_p | act_e
            if not np.any(any_act):
                break
            st = stats_all[idx]
            W = st["W"]
            proj = projs[idx]
            ord_k = ords[idx]
            act_idx = np.flatnonzero(any_act)

            eps_b = np.zeros((len(act_idx), 64), dtype=np.float64)
            c_idxs = st["cell_idx_list"]
            c_ws = st["cell_w_list"]
            r_cent = st["res_centered"]
            for c in range(64):
                ci = c_idxs[c]
                if len(ci) < 2:
                    continue
                cw = c_ws[c]
                scale = 1.0 / np.sqrt(max(1.0 - float(np.sum(cw * cw)), 0.2))
                eps_b[:, c] = (r_cent[ci] * cw * scale) @ xi[np.ix_(ci, act_idx)].astype(np.float64, copy=False)

            sse_p = projector.project_batch(
                proj[None, :] + eps_b, W,
                n_random_starts=n_boot_random_starts, als_iters=10, polish_rounds=2, lower_abort=la,
                seed=seed + 31 * idx, draw_ids=act_idx,
            )
            mb_plug[act_idx] = np.maximum(mb_plug[act_idx], sse_p)
            mb_env[act_idx] = np.maximum(mb_env[act_idx], sse_p)

            sub_e = np.flatnonzero((mb_env < us)[act_idx])
            if len(sub_e) > 0:
                gms_c = _gms_snap_64(proj, W, ord_k, kappa=kappa)
                g_idx = act_idx[sub_e]
                sse_g = projector.project_batch(
                    gms_c[None, :] + eps_b[sub_e], W,
                    n_random_starts=n_boot_random_starts, als_iters=10, polish_rounds=2, lower_abort=la,
                    seed=seed + 31 * idx + 500, draw_ids=g_idx,
                )
                mb_env[g_idx] = np.maximum(mb_env[g_idx], sse_g)
        return (mb_plug >= tau), (mb_env >= tau)

    if fast_max_only and target_triad_idx is not None and M > 1:
        t_targ = float(t_obs[target_triad_idx])
        other = [k for k in range(M) if k != target_triad_idx]
        max_o_idx = other[int(np.argmax(t_obs[other]))]
        t_other = float(t_obs[max_o_idx])
        ep_t, ee_t = eval_max_exceedance(t_targ)
        ep_o, ee_o = eval_max_exceedance(t_other)
        p_plug = np.ones(M, dtype=np.float64)
        p_env = np.ones(M, dtype=np.float64)
        p_plug[target_triad_idx] = (1.0 + float(np.sum(ep_t))) / (B + 1.0)
        p_plug[max_o_idx] = (1.0 + float(np.sum(ep_o))) / (B + 1.0)
        p_env[target_triad_idx] = (1.0 + float(np.sum(ee_t))) / (B + 1.0)
        p_env[max_o_idx] = (1.0 + float(np.sum(ee_o))) / (B + 1.0)
    elif fast_max_only:
        ep_m, ee_m = eval_max_exceedance(max_t_obs)
        max_idx = int(np.argmax(t_obs))
        p_plug = np.ones(M, dtype=np.float64)
        p_env = np.ones(M, dtype=np.float64)
        p_plug[max_idx] = (1.0 + float(np.sum(ep_m))) / (B + 1.0)
        p_env[max_idx] = (1.0 + float(np.sum(ee_m))) / (B + 1.0)
    else:
        mb_plug = np.zeros(B, dtype=np.float64)
        mb_env = np.zeros(B, dtype=np.float64)
        all_gids = np.arange(B, dtype=np.int32)
        for idx in range(M):
            st = stats_all[idx]
            W, proj, ord_k = st["W"], projs[idx], ords[idx]
            eps_b = np.zeros((B, 64), dtype=np.float64)
            c_idxs, c_ws, r_cent = st["cell_idx_list"], st["cell_w_list"], st["res_centered"]
            for c in range(64):
                ci = c_idxs[c]
                if len(ci) < 2:
                    continue
                cw = c_ws[c]
                scale = 1.0 / np.sqrt(max(1.0 - float(np.sum(cw * cw)), 0.2))
                eps_b[:, c] = (r_cent[ci] * cw * scale) @ xi[ci, :].astype(np.float64, copy=False)
            sp = projector.project_batch(
                proj[None, :] + eps_b, W,
                n_random_starts=n_boot_random_starts, als_iters=10, polish_rounds=2, lower_abort=0.0,
                seed=seed + 31 * idx, draw_ids=all_gids,
            )
            gms_c = _gms_snap_64(proj, W, ord_k, kappa=kappa)
            sg = projector.project_batch(
                gms_c[None, :] + eps_b, W,
                n_random_starts=n_boot_random_starts, als_iters=10, polish_rounds=2, lower_abort=0.0,
                seed=seed + 31 * idx + 500, draw_ids=all_gids,
            )
            mb_plug = np.maximum(mb_plug, sp)
            mb_env = np.maximum(mb_env, np.maximum(sp, sg))
        p_plug = (1.0 + np.sum(mb_plug[None, :] >= t_obs[:, None], axis=1)) / (B + 1.0)
        p_env = (1.0 + np.sum(mb_env[None, :] >= t_obs[:, None], axis=1)) / (B + 1.0)

    return {
        "mode": projector.mode,
        "triads": triads,
        "t_obs": t_obs,
        "max_t_obs": max_t_obs,
        "scott_feasible_count": int(np.sum(scott_feasible)),
        "min_active_cells": int(np.min(n_active_arr)) if M > 0 else 0,
        "min_interior_active_64": int(np.min(n_int_active_arr)) if M > 0 else 0,
        "median_interior_active_64": float(np.median(n_int_active_arr)) if M > 0 else 0.0,
        "betas": betas,
        "stats_all": stats_all,
        "p_fwer_plugin": p_plug,
        "p_fwer_envelope": p_env,
        "min_p_plugin": float(np.min(p_plug)) if M > 0 else 1.0,
        "min_p_envelope": float(np.min(p_env)) if M > 0 else 1.0,
    }
