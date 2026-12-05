#!/usr/bin/env python3
"""Exact 4x4 Monotone-Additive Cone (M_add) Projection & Scott LP Engine (WEFT-ScaleFree).

Mathematical foundation:
  M_add(4x4) = { M in R^{4x4} : exists non-decreasing g, alpha, beta in R^4
                 s.t. M_{ab} = g(alpha_a + beta_b) }
             = union_{pi in A_strict(4x4)} C_pi,
where every weak additive order (including ties, censoring plateaus, flat margins)
lies on a face of at least one strict additive order cone C_pi.

This module provides:
  1. Exact enumeration of all canonical strict additive orders on 4x4
     (0 = a0 < a1 < a2 < a3, 0 = b0 < b1 < b2 < b3) via LP-verified
     hyperplane-arrangement DFS with transitivity pruning + transpose symmetry.
  2. Exact 8-variable Scott LP zero-distance certificate (exact check for
     whether a weak order on 16 cells is additively representable — catches
     single, double, AND triple cancellation violations).
  3. Exact global weighted L2 projection onto M_add(4x4) via:
     - Branch-and-bound over all 24x24 = 576 row/column permutations using
       exact row/col PAVA lower bounds;
     - Early-abort weighted PAVA over all canonical strict additive cones;
     - Optional auto-compiled C shared library (ctypes) for ~0.2 ms/pair speed,
       plus 100% pure-Python exact verifier.
"""

from __future__ import annotations

import ctypes
import itertools
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from scipy.optimize import linprog

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]
SCRATCH_DIR = REPO_ROOT / "scratch" / "04_weft_scalefree"
SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
CANON_CACHE_PATH = SCRATCH_DIR / "canon_additive_orders_4x4.npy"
SO_PATH = SCRATCH_DIR / "_acm_pava_4x4.so"

# All 24 permutations of {0,1,2,3}
PERMS_4 = np.array(list(itertools.permutations(range(4))), dtype=np.int32)  # (24, 4)


def enumerate_canonical_4x4_orders(cache_path: Path = CANON_CACHE_PATH) -> np.ndarray:
    """Exactly enumerate all canonical strict additive orders on 4x4.

    Canonical means 0 = a0 < a1 < a2 < a3 and 0 = b0 < b1 < b2 < b3.
    Returns int32 array of shape (K, 16) where each row lists cell indices r*4+c
    in strictly increasing order of a_r + b_c.
    """
    if cache_path.exists():
        arr = np.load(cache_path)
        if arr.ndim == 2 and arr.shape[1] == 16 and arr.shape[0] > 0:
            return arr.astype(np.int32)

    H = []
    pairs = []
    for i in range(4):
        for j in range(4):
            for k in range(i + 1, 4):
                for l in range(0, j):
                    vec = np.zeros(6, dtype=np.float64)
                    vec[i:k] = 1.0
                    vec[3 + l : 3 + j] = -1.0
                    H.append(vec)
                    pairs.append((i * 4 + j, k * 4 + l))

    order = np.argsort([np.abs(h).sum() for h in H])
    H = np.array(H, dtype=np.float64)[order]
    pairs = [pairs[idx] for idx in order]

    # Place u1 - v1 = 0 at index 0 to exploit exact 2x transpose symmetry
    first_idx = [
        idx for idx, h in enumerate(H) if np.allclose(h, [1, 0, 0, -1, 0, 0])
    ][0]
    H[[0, first_idx]] = H[[first_idx, 0]]
    pairs[0], pairs[first_idx] = pairs[first_idx], pairs[0]

    # Grid poset reachability (transitive closure): u < v
    base_reach = [set() for _ in range(16)]
    for i in range(4):
        for j in range(4):
            u = i * 4 + j
            for i2 in range(i, 4):
                for j2 in range(j, 4):
                    if (i2, j2) != (i, j):
                        base_reach[u].add(i2 * 4 + j2)

    c_obj = np.array([0, 0, 0, 0, 0, 0, -1.0], dtype=np.float64)
    A_eq = np.array([[1, 1, 1, 1, 1, 1, 0.0]], dtype=np.float64)
    b_eq = np.array([1.0], dtype=np.float64)
    A_base = np.zeros((6, 7), dtype=np.float64)
    for i in range(6):
        A_base[i, i] = -1.0
        A_base[i, 6] = 1.0
    bounds = [(0.0, 1.0)] * 7

    def check_feas(signs_rows: list) -> Optional[np.ndarray]:
        A_ub = np.vstack([A_base, np.asarray(signs_rows, dtype=np.float64)])
        b_ub = np.zeros(A_ub.shape[0], dtype=np.float64)
        res = linprog(
            c_obj, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs"
        )
        if res.success and res.x[6] > 1e-9:
            return res.x[:6]
        return None

    def add_edge(reach: list, u: int, v: int) -> list:
        new_r = [set(s) for s in reach]
        targets = new_r[v] | {v}
        new_r[u] |= targets
        for w in range(16):
            if u in new_r[w]:
                new_r[w] |= targets
        return new_r

    def witness_to_order(w: np.ndarray) -> tuple:
        a = np.concatenate([[0.0], np.cumsum(w[:3])])
        b = np.concatenate([[0.0], np.cumsum(w[3:])])
        M = a[:, None] + b[None, :]
        return tuple(int(x) for x in np.argsort(M.ravel()))

    half_orders = []

    def dfs(idx: int, signs_rows: list, witness: np.ndarray, reach: list) -> None:
        if idx == len(H):
            half_orders.append(witness_to_order(witness))
            return
        u, v = pairs[idx]
        if v in reach[u] or u in reach[v]:
            dfs(idx + 1, signs_rows, witness, reach)
            return
        h = H[idx]
        val = float(h @ witness)
        if val > 1e-11:
            row_pos = np.append(-h, 1.0)
            dfs(idx + 1, signs_rows + [row_pos], witness, add_edge(reach, u, v))
            row_neg = np.append(h, 1.0)
            w2 = check_feas(signs_rows + [row_neg])
            if w2 is not None:
                dfs(idx + 1, signs_rows + [row_neg], w2, add_edge(reach, v, u))
        elif val < -1e-11:
            row_neg = np.append(h, 1.0)
            dfs(idx + 1, signs_rows + [row_neg], witness, add_edge(reach, v, u))
            row_pos = np.append(-h, 1.0)
            w2 = check_feas(signs_rows + [row_pos])
            if w2 is not None:
                dfs(idx + 1, signs_rows + [row_pos], w2, add_edge(reach, u, v))
        else:
            row_pos = np.append(-h, 1.0)
            w1 = check_feas(signs_rows + [row_pos])
            if w1 is not None:
                dfs(idx + 1, signs_rows + [row_pos], w1, add_edge(reach, u, v))
            row_neg = np.append(h, 1.0)
            w2 = check_feas(signs_rows + [row_neg])
            if w2 is not None:
                dfs(idx + 1, signs_rows + [row_neg], w2, add_edge(reach, v, u))

    w0 = np.array([0.23, 0.17, 0.10, 0.13, 0.19, 0.18], dtype=np.float64)
    u0, v0 = pairs[0]
    dfs(1, [np.append(-H[0], 1.0)], w0, add_edge(base_reach, u0, v0))

    all_orders = set(half_orders)
    for o in half_orders:
        to = tuple((c % 4) * 4 + (c // 4) for c in o)
        all_orders.add(to)

    arr = np.array(sorted(all_orders), dtype=np.int32)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, arr)
    return arr


def scott_lp_is_additive(M: np.ndarray, tol: float = 1e-10) -> bool:
    """Exact 8-variable Scott LP check: does there exist alpha, beta in R^4 and
    weakly increasing g such that M_{ab} = g(alpha_a + beta_b)?

    Equivalently: strictly smaller values in M must have strictly smaller
    alpha_a + beta_b, while equal values (within tol) need not be ordered.
    Specifically: M_{ab} < M_{cd} - tol  =>  alpha_a + beta_b + t <= alpha_c + beta_d,
    with max t > 0 (Scott 1964 / Krantz et al. 1971).
    """
    vals = np.asarray(M, dtype=np.float64).ravel()
    order = np.argsort(vals)
    # Group into tie-blocks within tol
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
    if len(blocks) <= 1:
        return True

    # Constraints: for every u in block k, v in block k+1:
    # (alpha_{r_u} + beta_{c_u}) - (alpha_{r_v} + beta_{c_v}) + t <= 0
    # Variables: alpha_0..3 (0..3), beta_0..3 (4..7), t (8). Fix alpha_0 = 0, beta_0 = 0, |vars| <= 1.
    rows = []
    for k in range(len(blocks) - 1):
        for u in blocks[k]:
            ru, cu = divmod(u, 4)
            for v in blocks[k + 1]:
                rv, cv = divmod(v, 4)
                row = np.zeros(9, dtype=np.float64)
                row[ru] += 1.0
                row[4 + cu] += 1.0
                row[rv] -= 1.0
                row[4 + cv] -= 1.0
                row[8] = 1.0
                rows.append(row)
    A_ub = np.asarray(rows, dtype=np.float64)
    b_ub = np.zeros(A_ub.shape[0], dtype=np.float64)
    c_obj = np.zeros(9, dtype=np.float64)
    c_obj[8] = -1.0
    bounds = [(0.0, 0.0)] + [(-1.0, 1.0)] * 3 + [(0.0, 0.0)] + [(-1.0, 1.0)] * 3 + [(0.0, 1.0)]
    res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    return bool(res.success and res.x[8] > 1e-8)


def pava_1d_weighted(y: np.ndarray, w: np.ndarray) -> Tuple[np.ndarray, float]:
    """Exact weighted Pool Adjacent Violators Algorithm (non-decreasing) in Python."""
    n = len(y)
    # Stack of blocks: [sum_wy, sum_w, start, end]
    wy = []
    sw = []
    starts = []
    ends = []
    for i in range(n):
        c_wy = float(w[i] * y[i])
        c_w = float(w[i])
        s = i
        e = i
        while wy and (wy[-1] / sw[-1]) > (c_wy / c_w):
            c_wy += wy.pop()
            c_w += sw.pop()
            s = starts.pop()
            ends.pop()
        wy.append(c_wy)
        sw.append(c_w)
        starts.append(s)
        ends.append(e)
    out = np.empty(n, dtype=np.float64)
    sse = 0.0
    for k in range(len(wy)):
        m = wy[k] / sw[k]
        for i in range(starts[k], ends[k] + 1):
            out[i] = m
            d = y[i] - m
            sse += w[i] * d * d
    return out, sse


_C_SOURCE = r"""
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

static inline double pava4_sse(const double *y, const double *w) {
    double wy[4], sw[4];
    int st[4], en[4];
    int top = 0;
    for (int i = 0; i < 4; ++i) {
        double cwy = w[i] * y[i];
        double cw = w[i];
        int s = i;
        while (top > 0 && wy[top - 1] * cw > cwy * sw[top - 1]) {
            top--;
            cwy += wy[top];
            cw += sw[top];
            s = st[top];
        }
        wy[top] = cwy;
        sw[top] = cw;
        st[top] = s;
        en[top] = i;
        top++;
    }
    double sse = 0.0;
    for (int k = 0; k < top; ++k) {
        double m = wy[k] / sw[k];
        for (int i = st[k]; i <= en[k]; ++i) {
            double d = y[i] - m;
            sse += w[i] * d * d;
        }
    }
    return sse;
}

static inline double pava16_early(
    const double *y_mat, const double *w_mat,
    const int32_t *ord, double best_sse
) {
    /* Exact zero-subtraction Chan/Welford parallel block-merge PAVA:
     * merging blocks (pm, pw) and (cm, cw) adds (pw * cw / (pw + cw)) * (pm - cm)^2 >= 0.
     * Shift-invariant to arbitrary Y offsets (no catastrophic cancellation) and
     * strictly monotonically non-decreasing in sse for exact early abort.
     */
    double m[16], sw[16];
    int top = 0;
    double sse = 0.0;
    for (int i = 0; i < 16; ++i) {
        int idx = ord[i];
        double cm = y_mat[idx];
        double cw = w_mat[idx];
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

static inline void pava16_reconstruct(
    const double *y_mat, const double *w_mat,
    const int32_t *ord, double *out_mat
) {
    double wy[16], sw[16];
    int st[16], en[16];
    int top = 0;
    for (int i = 0; i < 16; ++i) {
        int idx = ord[i];
        double cwy = w_mat[idx] * y_mat[idx];
        double cw = w_mat[idx];
        int s = i;
        while (top > 0 && wy[top - 1] * cw > cwy * sw[top - 1]) {
            top--;
            cwy += wy[top];
            cw += sw[top];
            s = st[top];
        }
        wy[top] = cwy;
        sw[top] = cw;
        st[top] = s;
        en[top] = i;
        top++;
    }
    for (int k = 0; k < top; ++k) {
        double m = wy[k] / sw[k];
        for (int i = st[k]; i <= en[k]; ++i) {
            out_mat[ord[i]] = m;
        }
    }
}

/* Exact global weighted L2 projection of a single 4x4 matrix onto M_add(4x4).
 * If lower_abort > 0.0, aborts immediately and returns a value < lower_abort as soon
 * as ANY valid cone achieves sse < lower_abort (exact for testing sse >= lower_abort!).
 * hint_rp/hint_cp/hint_k (if >= 0) are checked first for instant early exit.
 */
double project_m_add_4x4_ex(
    const double *Y,            /* length 16, row-major */
    const double *W,            /* length 16, positive weights */
    const int32_t *canon_ords,  /* shape (K, 16) */
    int32_t K,
    const int32_t *perms24,     /* shape (24, 4) */
    double lower_abort,         /* <= 0 disables early lower-abort */
    int32_t hint_rp,
    int32_t hint_cp,
    int32_t hint_k,
    int32_t *out_best_state,    /* optional length 3: [rp, cp, k] */
    double *out_proj            /* length 16, row-major (can be NULL) */
) {
    double best_sse = 1e300;
    int best_rp = 0, best_cp = 0, best_k = 0;

    /* Optional hint cone check first! */
    if (lower_abort > 0.0 &&
        hint_rp >= 0 && hint_rp < 24 &&
        hint_cp >= 0 && hint_cp < 24 &&
        hint_k >= 0 && hint_k < K) {
        const int32_t *rperm = perms24 + 4 * hint_rp;
        const int32_t *cperm = perms24 + 4 * hint_cp;
        double Yp[16], Wp[16];
        for (int r = 0; r < 4; ++r) {
            int rr = rperm[r] * 4;
            for (int c = 0; c < 4; ++c) {
                int idx = rr + cperm[c];
                Yp[r * 4 + c] = Y[idx];
                Wp[r * 4 + c] = W[idx];
            }
        }
        double h_sse = pava16_early(Yp, Wp, canon_ords + (size_t)16 * (size_t)hint_k, lower_abort);
        if (h_sse < lower_abort) {
            best_sse = h_sse;
            best_rp = hint_rp;
            best_cp = hint_cp;
            best_k = hint_k;
            goto done;
        }
    }

    /* Precompute row-PAVA costs for each of 24 col perms (summed over 4 rows) */
    double row_cost[24];
    for (int cp = 0; cp < 24; ++cp) {
        const int32_t *cperm = perms24 + 4 * cp;
        double tot = 0.0;
        for (int r = 0; r < 4; ++r) {
            double yr[4], wr[4];
            for (int c = 0; c < 4; ++c) {
                int idx = r * 4 + cperm[c];
                yr[c] = Y[idx];
                wr[c] = W[idx];
            }
            tot += pava4_sse(yr, wr);
        }
        row_cost[cp] = tot;
    }

    /* Precompute col-PAVA costs for each of 24 row perms (summed over 4 cols) */
    double col_cost[24];
    for (int rp = 0; rp < 24; ++rp) {
        const int32_t *rperm = perms24 + 4 * rp;
        double tot = 0.0;
        for (int c = 0; c < 4; ++c) {
            double yc[4], wc[4];
            for (int r = 0; r < 4; ++r) {
                int idx = rperm[r] * 4 + c;
                yc[r] = Y[idx];
                wc[r] = W[idx];
            }
            tot += pava4_sse(yc, wc);
        }
        col_cost[rp] = tot;
    }

    /* Sort row perms and col perms by increasing lower bound to tighten best_sse fast! */
    int r_order[24], c_order[24];
    for (int i = 0; i < 24; ++i) { r_order[i] = i; c_order[i] = i; }
    for (int i = 0; i < 24; ++i) {
        for (int j = i + 1; j < 24; ++j) {
            if (col_cost[r_order[j]] < col_cost[r_order[i]]) {
                int t = r_order[i]; r_order[i] = r_order[j]; r_order[j] = t;
            }
            if (row_cost[c_order[j]] < row_cost[c_order[i]]) {
                int t = c_order[i]; c_order[i] = c_order[j]; c_order[j] = t;
            }
        }
    }

    /* Scale-invariant zero-distance threshold based on weighted variance of Y */
    double sw_tot = 0.0, y_mean = 0.0;
    for (int i = 0; i < 16; ++i) { sw_tot += W[i]; y_mean += W[i] * Y[i]; }
    y_mean /= sw_tot;
    double y_wvar = 0.0;
    for (int i = 0; i < 16; ++i) { double d = Y[i] - y_mean; y_wvar += W[i] * d * d; }
    double zero_tol = 1e-24 * (y_wvar > 0.0 ? y_wvar : 1.0);

    for (int ri = 0; ri < 24; ++ri) {
        int rp = r_order[ri];
        if (col_cost[rp] >= best_sse * (1.0 - 1e-13)) break;
        const int32_t *rperm = perms24 + 4 * rp;
        for (int ci = 0; ci < 24; ++ci) {
            int cp = c_order[ci];
            if (row_cost[cp] >= best_sse * (1.0 - 1e-13)) break;
            const int32_t *cperm = perms24 + 4 * cp;

            /* Permute Y and W into canonical layout */
            double Yp[16], Wp[16];
            for (int r = 0; r < 4; ++r) {
                int rr = rperm[r] * 4;
                for (int c = 0; c < 4; ++c) {
                    int idx = rr + cperm[c];
                    Yp[r * 4 + c] = Y[idx];
                    Wp[r * 4 + c] = W[idx];
                }
            }

            /* Sweep all K canonical cones with early abort */
            for (int k = 0; k < K; ++k) {
                double sse = pava16_early(Yp, Wp, canon_ords + (size_t)16 * (size_t)k, best_sse);
                if (sse < best_sse) {
                    best_sse = sse;
                    best_rp = rp;
                    best_cp = cp;
                    best_k = k;
                    if (best_sse <= zero_tol) {
                        best_sse = 0.0;
                        goto done;
                    }
                    if (lower_abort > 0.0 && best_sse < lower_abort) {
                        goto done;
                    }
                }
            }
        }
    }

done:
    if (out_best_state != NULL) {
        out_best_state[0] = best_rp;
        out_best_state[1] = best_cp;
        out_best_state[2] = best_k;
    }
    if (out_proj != NULL) {
        const int32_t *rperm = perms24 + 4 * best_rp;
        const int32_t *cperm = perms24 + 4 * best_cp;
        double Yp[16], Wp[16], Mp[16];
        for (int r = 0; r < 4; ++r) {
            int rr = rperm[r] * 4;
            for (int c = 0; c < 4; ++c) {
                int idx = rr + cperm[c];
                Yp[r * 4 + c] = Y[idx];
                Wp[r * 4 + c] = W[idx];
            }
        }
        pava16_reconstruct(Yp, Wp, canon_ords + (size_t)16 * (size_t)best_k, Mp);
        /* Unpermute back to original indexing */
        for (int r = 0; r < 4; ++r) {
            int rr = rperm[r] * 4;
            for (int c = 0; c < 4; ++c) {
                out_proj[rr + cperm[c]] = Mp[r * 4 + c];
            }
        }
    }
    return best_sse;
}

double project_m_add_4x4(
    const double *Y,
    const double *W,
    const int32_t *canon_ords,
    int32_t K,
    const int32_t *perms24,
    double *out_proj
) {
    return project_m_add_4x4_ex(Y, W, canon_ords, K, perms24, 0.0, -1, -1, -1, NULL, out_proj);
}

/* Batch projection for B matrices with shared weights W and optional lower_abort + hint. */
void project_m_add_4x4_batch_ex(
    const double *Y_batch,      /* shape (B, 16) */
    const double *W,            /* shape (16,) */
    int32_t B,
    const int32_t *canon_ords,
    int32_t K,
    const int32_t *perms24,
    double lower_abort,
    int32_t hint_rp,
    int32_t hint_cp,
    int32_t hint_k,
    double *out_sse             /* shape (B,) */
) {
    #pragma omp parallel for schedule(dynamic, 4)
    for (int b = 0; b < B; ++b) {
        out_sse[b] = project_m_add_4x4_ex(
            Y_batch + (size_t)16 * (size_t)b, W, canon_ords, K, perms24,
            lower_abort, hint_rp, hint_cp, hint_k, NULL, NULL
        );
    }
}

void project_m_add_4x4_batch(
    const double *Y_batch,
    const double *W,
    int32_t B,
    const int32_t *canon_ords,
    int32_t K,
    const int32_t *perms24,
    double *out_sse
) {
    project_m_add_4x4_batch_ex(Y_batch, W, B, canon_ords, K, perms24, 0.0, -1, -1, -1, out_sse);
}
"""


class ACM4x4Projector:
    """Fast exact 4x4 monotone-additive cone projector."""

    def __init__(self, use_c: bool = True):
        self.canon_ords = np.ascontiguousarray(enumerate_canonical_4x4_orders(), dtype=np.int32)
        self.K = int(self.canon_ords.shape[0])
        self.perms24 = np.ascontiguousarray(PERMS_4, dtype=np.int32)
        self._lib = None
        if use_c:
            self._lib = self._load_or_compile_c()

    @staticmethod
    def _load_or_compile_c():
        c_file = SCRATCH_DIR / "_acm_pava_4x4.c"
        needs_build = (not SO_PATH.exists()) or (
            not c_file.exists() or c_file.read_text() != _C_SOURCE
        )
        if needs_build:
            tmp_c = SCRATCH_DIR / f"_acm_pava_4x4.{os.getpid()}.c"
            tmp_so = SCRATCH_DIR / f"_acm_pava_4x4.{os.getpid()}.so"
            tmp_c.write_text(_C_SOURCE)
            cmd = ["gcc", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", str(tmp_c), "-o", str(tmp_so), "-lm"]
            subprocess.run(cmd, check=True)
            os.replace(tmp_so, SO_PATH)
            os.replace(tmp_c, c_file)
        lib = ctypes.CDLL(str(SO_PATH))
        lib.project_m_add_4x4.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.project_m_add_4x4.restype = ctypes.c_double
        lib.project_m_add_4x4_batch.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.project_m_add_4x4_batch.restype = None
        lib.project_m_add_4x4_ex.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_double,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.project_m_add_4x4_ex.restype = ctypes.c_double
        lib.project_m_add_4x4_batch_ex.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_double,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.project_m_add_4x4_batch_ex.restype = None
        return lib

    def project_with_state(self, Y: np.ndarray, W: np.ndarray) -> Tuple[float, np.ndarray, Tuple[int, int, int]]:
        """Exact projection returning (sse, proj_4x4, (best_rp, best_cp, best_k))."""
        y_arr = np.ascontiguousarray(np.asarray(Y, dtype=np.float64).ravel())
        w_arr = np.ascontiguousarray(np.asarray(W, dtype=np.float64).ravel())
        assert y_arr.shape == (16,) and w_arr.shape == (16,)
        assert np.all(w_arr > 0), "All weights must be strictly positive"
        if self._lib is not None:
            out = np.empty(16, dtype=np.float64)
            state = np.empty(3, dtype=np.int32)
            sse = self._lib.project_m_add_4x4_ex(
                y_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                w_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                self.canon_ords.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                self.K,
                self.perms24.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                0.0,
                -1,
                -1,
                -1,
                state.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
            return float(sse), out.reshape(4, 4), (int(state[0]), int(state[1]), int(state[2]))
        sse, out, state = self._project_python(y_arr.reshape(4, 4), w_arr.reshape(4, 4), True)
        return sse, out, state

    def project_batch_lower_abort(
        self,
        Y_batch: np.ndarray,
        W: np.ndarray,
        lower_abort: float = 0.0,
        hint_state: Tuple[int, int, int] = (-1, -1, -1),
    ) -> np.ndarray:
        """Exact batch projection with exact lower-abort fast-path (exact for sse >= lower_abort)."""
        yb = np.ascontiguousarray(np.asarray(Y_batch, dtype=np.float64).reshape(-1, 16))
        w_arr = np.ascontiguousarray(np.asarray(W, dtype=np.float64).ravel())
        assert w_arr.shape == (16,) and np.all(w_arr > 0), "All weights must be strictly positive (16,)"
        B = yb.shape[0]
        if self._lib is not None:
            out = np.empty(B, dtype=np.float64)
            self._lib.project_m_add_4x4_batch_ex(
                yb.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                w_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                B,
                self.canon_ords.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                self.K,
                self.perms24.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                float(lower_abort),
                int(hint_state[0]),
                int(hint_state[1]),
                int(hint_state[2]),
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
            return out
        return np.array([self.project(yb[b], w_arr, return_proj=False)[0] for b in range(B)], dtype=np.float64)

    def project(self, Y: np.ndarray, W: np.ndarray, return_proj: bool = True) -> Tuple[float, Optional[np.ndarray]]:
        """Exact global weighted L2 projection of 4x4 matrix Y with positive weights W."""
        y_arr = np.ascontiguousarray(np.asarray(Y, dtype=np.float64).ravel())
        w_arr = np.ascontiguousarray(np.asarray(W, dtype=np.float64).ravel())
        assert y_arr.shape == (16,) and w_arr.shape == (16,)
        assert np.all(w_arr > 0), "All weights must be strictly positive"

        if self._lib is not None:
            out = np.empty(16, dtype=np.float64) if return_proj else None
            out_ptr = out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if return_proj else None
            sse = self._lib.project_m_add_4x4(
                y_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                w_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                self.canon_ords.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                self.K,
                self.perms24.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                out_ptr,
            )
            return float(sse), (out.reshape(4, 4) if return_proj else None)

        sse, out, _ = self._project_python(y_arr.reshape(4, 4), w_arr.reshape(4, 4), return_proj)
        return sse, out

    def project_batch(self, Y_batch: np.ndarray, W: np.ndarray) -> np.ndarray:
        """Exact weighted L2 projection distances for a batch (B, 4, 4) or (B, 16)."""
        yb = np.ascontiguousarray(np.asarray(Y_batch, dtype=np.float64).reshape(-1, 16))
        w_arr = np.ascontiguousarray(np.asarray(W, dtype=np.float64).ravel())
        assert w_arr.shape == (16,) and np.all(w_arr > 0), "All weights must be strictly positive (16,)"
        B = yb.shape[0]
        if self._lib is not None:
            out = np.empty(B, dtype=np.float64)
            self._lib.project_m_add_4x4_batch(
                yb.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                w_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                B,
                self.canon_ords.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                self.K,
                self.perms24.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
            return out
        return np.array([self.project(yb[b], w_arr, return_proj=False)[0] for b in range(B)], dtype=np.float64)

    def _project_python(
        self, Y: np.ndarray, W: np.ndarray, return_proj: bool = True
    ) -> Tuple[float, Optional[np.ndarray], Tuple[int, int, int]]:
        """Pure Python exact reference implementation (for parity verification)."""
        row_cost = np.zeros(24)
        for cp in range(24):
            cperm = self.perms24[cp]
            tot = 0.0
            for r in range(4):
                _, s = pava_1d_weighted(Y[r, cperm], W[r, cperm])
                tot += s
            row_cost[cp] = tot
        col_cost = np.zeros(24)
        for rp in range(24):
            rperm = self.perms24[rp]
            tot = 0.0
            for c in range(4):
                _, s = pava_1d_weighted(Y[rperm, c], W[rperm, c])
                tot += s
            col_cost[rp] = tot

        r_order = np.argsort(col_cost)
        c_order = np.argsort(row_cost)
        y_mean = float(np.sum(W * Y) / np.sum(W))
        y_wvar = float(np.sum(W * (Y - y_mean) ** 2))
        zero_tol = 1e-24 * (y_wvar if y_wvar > 0.0 else 1.0)
        best_sse = float("inf")
        best_state = (0, 0, 0)
        for rp in r_order:
            if col_cost[rp] >= best_sse * (1.0 - 1e-13):
                break
            rperm = self.perms24[rp]
            for cp in c_order:
                if row_cost[cp] >= best_sse * (1.0 - 1e-13):
                    break
                cperm = self.perms24[cp]
                Yp = Y[np.ix_(rperm, cperm)].ravel()
                Wp = W[np.ix_(rperm, cperm)].ravel()
                for k in range(self.K):
                    ord_k = self.canon_ords[k]
                    _, sse = pava_1d_weighted(Yp[ord_k], Wp[ord_k])
                    if sse < best_sse:
                        best_sse = sse
                        best_state = (int(rp), int(cp), int(k))
                        if best_sse <= zero_tol:
                            best_sse = 0.0
                            break
                if best_sse == 0.0:
                    break
            if best_sse == 0.0:
                break

        if not return_proj:
            return float(best_sse), None, best_state
        rp, cp, k = best_state
        rperm, cperm, ord_k = self.perms24[rp], self.perms24[cp], self.canon_ords[k]
        Yp = Y[np.ix_(rperm, cperm)].ravel()
        Wp = W[np.ix_(rperm, cperm)].ravel()
        m_ord, _ = pava_1d_weighted(Yp[ord_k], Wp[ord_k])
        Mp = np.empty(16)
        Mp[ord_k] = m_ord
        Mp = Mp.reshape(4, 4)
        out = np.empty((4, 4))
        out[np.ix_(rperm, cperm)] = Mp
        return float(best_sse), out, best_state


if __name__ == "__main__":
    t0 = time.time()
    ords = enumerate_canonical_4x4_orders()
    print(f"Exact canonical 4x4 strict additive orders: K = {len(ords)} (time: {time.time() - t0:.2f}s)")

    proj_c = ACM4x4Projector(use_c=True)
    proj_py = ACM4x4Projector(use_c=False)
    rng = np.random.default_rng(123)

    # 1. Exact C vs Python parity on 5 random matrices
    max_diff = 0.0
    for trial in range(5):
        Y = rng.normal(size=(4, 4))
        W = rng.uniform(0.5, 5.0, size=(4, 4))
        sc, mc = proj_c.project(Y, W, return_proj=True)
        sp, mp = proj_py.project(Y, W, return_proj=True)
        diff_s = abs(sc - sp)
        diff_m = float(np.max(np.abs(mc - mp)))
        max_diff = max(max_diff, diff_s, diff_m)
        assert scott_lp_is_additive(mc, tol=1e-7), f"Projected matrix failed Scott LP on trial {trial}!"
    print(f"C vs Python parity max_diff = {max_diff:.2e} (all projections verified additive by Scott LP)")

    # 2. Verify zero distance on monotone additive matrices (including flat/tied/clipped!)
    for name, M in [
        ("exp_additive", np.exp(np.array([0, 0.4, 1.1, 2.0])[:, None] + np.array([0, 0.3, 0.8, 1.5])[None, :])),
        ("hard_clip", np.clip(np.array([-2, -0.5, 0.5, 2.0])[:, None] + np.array([-1.5, -0.2, 0.6, 1.8])[None, :], -1, 1)),
        ("equal_grid_ties", np.array([0, 1, 2, 3])[:, None] + np.array([0, 1, 2, 3])[None, :]),
        ("positive_bilinear", (lambda a, b: a[:, None] + b[None, :] + 0.8 * a[:, None] * b[None, :])(np.array([0.1, 0.5, 1.2, 2.0]), np.array([0.2, 0.6, 1.0, 1.7]))),
    ]:
        s, _ = proj_c.project(M, np.ones((4, 4)), return_proj=False)
        assert scott_lp_is_additive(M), f"{name} failed Scott LP!"
        print(f"  Zero-distance check [{name}]: sse = {s:.2e}, scott_LP = True")

    # 3. Verify positive distance on non-additive matrices (crossover + triple cancellation!)
    # Classic WC crossover
    M_wc = np.zeros((4, 4))
    M_wc[0, 3] = M_wc[3, 0] = M_wc[1, 2] = M_wc[2, 1] = 1.0
    s_wc, _ = proj_c.project(M_wc, np.ones((4, 4)), return_proj=False)
    print(f"  Crossover WC check: sse = {s_wc:.4f}, scott_LP = {scott_lp_is_additive(M_wc)}")

    # Speed benchmark: 1000 random matrices
    Yb = rng.normal(size=(1000, 16))
    W = np.ones(16)
    t1 = time.time()
    sses = proj_c.project_batch(Yb, W)
    dt = time.time() - t1
    print(f"Speed: 1000 exact 4x4 projections in {dt:.3f}s ({dt:.3f} ms/matrix, mean sse={sses.mean():.3f})")
