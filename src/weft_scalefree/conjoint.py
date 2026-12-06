"""Exact Scale-Free Monotone-Conjoint Cone Engine (`4x4`, `4^3`, and `2^3` Binary) + DR LD-Balancing.

Consolidates:
  - Pillar 1 (`04_weft_scalefree`): Exact `K = 6,660` canonical strict additive cones on `4x4`,
    8-var / 12-var / 37-var Scott LPs, C/OpenMP Chan/Welford branch-and-bound PAVA (`ACM4x4Projector`,
    `ACM3WayProjector`), Doubly-Robust AIPW WEFT LD-balancing (`compute_pair_cell_stats`,
    `compute_triad_cell_stats`), and single-bootstrap GMS/envelope FWER (`run_acm_l2`, `run_acm_3way`).
  - Pillar 1 x Pillar 3 New Integration: Exact `2^3` (8-cell) binary conjoint LP (`4-var` additive
    and `7-var` pairwise), exact Catalan rank-dominance theorem, exact 56-face microsecond
    global weighted L2 projector (`Binary3WayConjointProjector`), and `run_acm_binary_3way`.
"""

from __future__ import annotations

import ctypes
import hashlib
import itertools
import os
import subprocess
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linprog
from scipy.stats import norm

from weft_scalefree.sim_ho import eval_ispline_basis, fit_oof_generic_sim, fit_oof_sim

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = REPO_ROOT / "scratch" / "weft_scalefree_cache"
CANON_CACHE_PATH = CACHE_DIR / "canon_additive_orders_4x4.npy"
SO_2WAY_PATH = CACHE_DIR / "_acm_pava_4x4.so"
SO_3WAY_PATH = CACHE_DIR / "_acm_pava_3way.so"

PERMS_4 = np.array(list(itertools.permutations(range(4))), dtype=np.int32)


# =============================================================================
# 1. Doubly-Robust (AIPW) WEFT Entropy Balancing
# =============================================================================

def entropy_balance_weights(psi_cell: np.ndarray, target_mean: np.ndarray, ridge: float = 1e-3) -> np.ndarray:
    """Convex dual Amari I-projection (entropy balancing) for a single cell."""
    n, d = psi_cell.shape
    if n <= 2:
        return np.full(n, 1.0 / max(n, 1), dtype=np.float64)
    D = psi_cell - target_mean[None, :]
    lam = np.zeros(d, dtype=np.float64)
    eye_d = ridge * np.eye(d, dtype=np.float64)

    for _ in range(12):
        logits = D @ lam
        logits -= np.max(logits)
        ew = np.exp(logits)
        w = ew / np.sum(ew)
        grad = D.T @ w + ridge * lam
        if float(np.max(np.abs(grad))) < 1e-7:
            break
        Dw = D - (w @ D)[None, :]
        H = (Dw.T * w[None, :]) @ Dw + eye_d
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            break
        z0 = D @ lam
        z0m = float(np.max(z0))
        f0 = float(np.log(np.mean(np.exp(z0 - z0m))) + z0m + 0.5 * ridge * (lam @ lam))
        alpha = 1.0
        for _ls in range(6):
            l_try = lam - alpha * step
            z_try = D @ l_try
            zm = float(np.max(z_try))
            f_try = float(np.log(np.mean(np.exp(z_try - zm))) + zm + 0.5 * ridge * (l_try @ l_try))
            if f_try <= f0 + 1e-12:
                lam = l_try
                break
            alpha *= 0.5
        else:
            break

    logits = D @ lam
    logits -= np.max(logits)
    w = np.exp(logits)
    w /= np.sum(w)
    cap = max(0.15, 5.0 / n)
    if cap < 1.0 and np.max(w) > cap:
        for _ in range(10):
            over = w > cap
            if not np.any(over):
                break
            rem = 1.0 - cap * float(np.sum(over))
            under_sum = float(np.sum(w[~over]))
            if rem <= 1e-15 or under_sum <= 1e-15:
                w = np.full(n, 1.0 / n, dtype=np.float64)
                break
            w[over] = cap
            w[~over] *= rem / under_sum
    return w


def _make_s_basis(s: np.ndarray) -> np.ndarray:
    """Smooth 5-feature basis of standardized S_{-ij} for WEFT LD entropy balancing."""
    sd = float(np.std(s))
    if sd < 1e-10:
        return np.zeros((len(s), 1), dtype=np.float64)
    z = (s - float(np.mean(s))) / sd
    zc = np.clip(z, -3.0, 3.0)
    q25, q50, q75 = np.quantile(zc, [0.25, 0.50, 0.75])
    B = np.column_stack([
        zc,
        zc * zc,
        np.maximum(0.0, zc - q25),
        np.maximum(0.0, zc - q50),
        np.maximum(0.0, zc - q75),
    ])
    B -= B.mean(axis=0, keepdims=True)
    bsd = B.std(axis=0, keepdims=True)
    B = np.where(bsd > 1e-8, B / np.maximum(bsd, 1e-8), 0.0)
    return B


# =============================================================================
# 2. Exact 4x4 Monotone-Additive Conjoint Cone (K = 6,660) & C/OpenMP PAVA
# =============================================================================

def enumerate_canonical_4x4_orders(cache_path: Path = CANON_CACHE_PATH) -> np.ndarray:
    """Exactly enumerate all K = 6,660 canonical strict additive orders on 4x4."""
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

    first_idx = [idx for idx, h in enumerate(H) if np.allclose(h, [1, 0, 0, -1, 0, 0])][0]
    H[[0, first_idx]] = H[[first_idx, 0]]
    pairs[0], pairs[first_idx] = pairs[first_idx], pairs[0]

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
        res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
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


def _group_tie_blocks(
    vals: np.ndarray, active_mask: Optional[np.ndarray] = None, tol: float = 1e-10
) -> List[List[int]]:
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


def scott_lp_is_additive(M: np.ndarray, tol: float = 1e-10) -> bool:
    """Exact 8-variable Scott LP check for M_add(4x4): M_{ab} = g(alpha_a + beta_b)."""
    vals = np.asarray(M, dtype=np.float64).ravel()
    blocks = _group_tie_blocks(vals, tol=tol)
    if len(blocks) <= 1:
        return True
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
    wy, sw, starts, ends = [], [], [], []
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


_C_2WAY_SOURCE = r"""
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

double project_m_add_4x4_ex(
    const double *Y,
    const double *W,
    const int32_t *canon_ords,
    int32_t K,
    const int32_t *perms24,
    double lower_abort,
    int32_t hint_rp,
    int32_t hint_cp,
    int32_t hint_k,
    int32_t *out_best_state,
    double *out_proj
) {
    double best_sse = 1e300;
    int best_rp = 0, best_cp = 0, best_k = 0;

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

            double Yp[16], Wp[16];
            for (int r = 0; r < 4; ++r) {
                int rr = rperm[r] * 4;
                for (int c = 0; c < 4; ++c) {
                    int idx = rr + cperm[c];
                    Yp[r * 4 + c] = Y[idx];
                    Wp[r * 4 + c] = W[idx];
                }
            }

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

void project_m_add_4x4_batch_ex(
    const double *Y_batch,
    const double *W,
    int32_t B,
    const int32_t *canon_ords,
    int32_t K,
    const int32_t *perms24,
    double lower_abort,
    int32_t hint_rp,
    int32_t hint_cp,
    int32_t hint_k,
    double *out_sse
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


def _compile_shared_lib(c_name: str, so_path: Path, source: str, force_rebuild: bool = False) -> ctypes.CDLL:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    c_file = CACHE_DIR / c_name
    needs_build = force_rebuild or (not so_path.exists()) or (not c_file.exists()) or (c_file.read_text() != source)
    if needs_build:
        tmp_c = CACHE_DIR / f"{c_name}.{os.getpid()}.c"
        tmp_so = CACHE_DIR / f"{c_name}.{os.getpid()}.so"
        tmp_c.write_text(source)
        cmd = [
            "gcc", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC",
            str(tmp_c), "-o", str(tmp_so), "-lm",
        ]
        subprocess.run(cmd, check=True)
        os.replace(tmp_so, so_path)
        os.replace(tmp_c, c_file)
    return ctypes.CDLL(str(so_path))


def _sha256_path(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_compiled_cache_integrity(force_rebuild: bool = False) -> Dict[str, str]:
    """Verify/rebuild compiled C/OpenMP shared objects and canonical 4x4 order table, returning SHA256s (U-S11)."""
    _compile_shared_lib("_acm_pava_4x4.c", SO_2WAY_PATH, _C_2WAY_SOURCE, force_rebuild=force_rebuild)
    _compile_shared_lib("_acm_pava_3way.c", SO_3WAY_PATH, _C_3WAY_SOURCE, force_rebuild=force_rebuild)
    if force_rebuild and CANON_CACHE_PATH.exists():
        CANON_CACHE_PATH.unlink()
    ords = enumerate_canonical_4x4_orders(CANON_CACHE_PATH)
    if ords.shape != (6660, 16):
        raise RuntimeError(f"Unexpected canonical 4x4 order table shape: {ords.shape}")
    return {
        "_acm_pava_4x4.so": _sha256_path(SO_2WAY_PATH),
        "_acm_pava_3way.so": _sha256_path(SO_3WAY_PATH),
        "canon_additive_orders_4x4.npy": _sha256_path(CANON_CACHE_PATH),
    }


class ACM4x4Projector:
    """Fast exact 4x4 monotone-additive cone projector."""

    def __init__(self, use_c: bool = True):
        self.canon_ords = np.ascontiguousarray(enumerate_canonical_4x4_orders(), dtype=np.int32)
        self.K = int(self.canon_ords.shape[0])
        self.perms24 = np.ascontiguousarray(PERMS_4, dtype=np.int32)
        self._lib = self._load_or_compile_c() if use_c else None

    @staticmethod
    def _load_or_compile_c():
        lib = _compile_shared_lib("_acm_pava_4x4.c", SO_2WAY_PATH, _C_2WAY_SOURCE)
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
                0.0, -1, -1, -1,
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
        yb = np.ascontiguousarray(np.asarray(Y_batch, dtype=np.float64).reshape(-1, 16))
        w_arr = np.ascontiguousarray(np.asarray(W, dtype=np.float64).ravel())
        assert w_arr.shape == (16,) and np.all(w_arr > 0)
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
        yb = np.ascontiguousarray(np.asarray(Y_batch, dtype=np.float64).reshape(-1, 16))
        w_arr = np.ascontiguousarray(np.asarray(W, dtype=np.float64).ravel())
        assert w_arr.shape == (16,) and np.all(w_arr > 0)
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
        row_cost = np.zeros(24)
        for cp in range(24):
            cperm = self.perms24[cp]
            row_cost[cp] = sum(pava_1d_weighted(Y[r, cperm], W[r, cperm])[1] for r in range(4))
        col_cost = np.zeros(24)
        for rp in range(24):
            rperm = self.perms24[rp]
            col_cost[rp] = sum(pava_1d_weighted(Y[rperm, c], W[rperm, c])[1] for c in range(4))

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
        out = np.empty((4, 4))
        out[np.ix_(rperm, cperm)] = Mp.reshape(4, 4)
        return float(best_sse), out, best_state


def _gms_snap_projection(
    proj_4x4: np.ndarray,
    W_4x4: np.ndarray,
    state: Tuple[int, int, int],
    projector: ACM4x4Projector,
    kappa: float,
) -> np.ndarray:
    """Plateau-aware GMS snapping along optimal 4x4 cone order."""
    rp, cp, k = state
    rperm = projector.perms24[rp]
    cperm = projector.perms24[cp]
    ord_k = projector.canon_ords[k]

    Mp = proj_4x4[np.ix_(rperm, cperm)].ravel()[ord_k]
    Wp = W_4x4[np.ix_(rperm, cperm)].ravel()[ord_k]
    wp_max = float(np.max(Wp))
    w_thresh = (1e-9 * wp_max) if wp_max > 0.0 else 0.0

    blocks = []
    inactive_pos = []
    for pos in range(16):
        wt = float(Wp[pos])
        if wt <= w_thresh:
            inactive_pos.append(pos)
            continue
        val = float(Mp[pos])
        cvar = 1.0 / max(wt, 1e-15)
        snap_tol = 1e-10 * max(float(np.ptp(Mp)), 1e-12)
        if blocks and abs(val - blocks[-1][0] / blocks[-1][1]) <= snap_tol:
            blocks[-1][0] += wt * val
            blocks[-1][1] += wt
            blocks[-1][2].append(pos)
            blocks[-1][3] = max(blocks[-1][3], cvar)
        else:
            blocks.append([wt * val, wt, [pos], cvar])

    if not blocks:
        return proj_4x4.copy()

    while len(blocks) > 1:
        best_g = -1
        best_z = float("inf")
        for g in range(len(blocks) - 1):
            m1 = blocks[g][0] / blocks[g][1]
            m2 = blocks[g + 1][0] / blocks[g + 1][1]
            se_cell = np.sqrt(blocks[g][3] + blocks[g + 1][3])
            k_tot = len(blocks[g][2]) + len(blocks[g + 1][2])
            se_eff = se_cell * np.sqrt(max(1.0, np.log(k_tot)))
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

    snapped_ord = np.full(16, np.nan, dtype=np.float64)
    for swm, sw, idxs, _ in blocks:
        m = swm / sw
        for pos in idxs:
            snapped_ord[pos] = m
    if inactive_pos:
        last_val = blocks[0][0] / blocks[0][1]
        for pos in range(16):
            if np.isnan(snapped_ord[pos]):
                snapped_ord[pos] = last_val
            else:
                last_val = snapped_ord[pos]

    Mp_out = np.empty(16, dtype=np.float64)
    Mp_out[ord_k] = snapped_ord
    out = np.empty((4, 4), dtype=np.float64)
    out[np.ix_(rperm, cperm)] = Mp_out.reshape(4, 4)
    return out


def _marginal_boundary_centers(mu: np.ndarray, W: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Row-only (beta=0) and col-only (alpha=0) boundary matrices in M_add(4x4)."""
    row_m = np.sum(W * mu, axis=1, keepdims=True) / np.sum(W, axis=1, keepdims=True)
    col_m = np.sum(W * mu, axis=0, keepdims=True) / np.sum(W, axis=0, keepdims=True)
    return np.broadcast_to(row_m, (4, 4)).copy(), np.broadcast_to(col_m, (4, 4)).copy()


def compute_pair_cell_stats(
    X: np.ndarray,
    y: np.ndarray,
    i: int,
    j: int,
    oof: Optional[Dict] = None,
    use_ld_balancing: bool = True,
) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray], List[np.ndarray], np.ndarray]:
    """Compute Doubly-Robust WEFT-balanced 4x4 cell means, sandwich variances, and residuals."""
    N = len(y)
    cell_code = X[:, i] * 4 + X[:, j]

    if use_ld_balancing and oof is not None:
        fold_id = oof["fold_id"]
        site_betas = oof["site_betas_folds"]
        bi = site_betas[fold_id, i, X[:, i]]
        bj = site_betas[fold_id, j, X[:, j]]
        s_rest = oof["phi_oof"] - bi - bj
        psi_all = _make_s_basis(s_rest)
        target_mean = np.zeros(psi_all.shape[1], dtype=np.float64)

        mean_bi = site_betas[:, i, :].mean(axis=0)
        mean_bj = site_betas[:, j, :].mean(axis=0)
        s_grid = np.quantile(s_rest, (np.arange(64) + 0.5) / 64.0)
        gb = oof["g_bar"]
        g_base = np.zeros(16, dtype=np.float64)
        for a in range(4):
            for b in range(4):
                phi_ab = mean_bi[a] + mean_bj[b] + s_grid
                I_ab, _ = eval_ispline_basis(phi_ab, gb["knots"])
                g_base[a * 4 + b] = float(np.mean(gb["c0"] + I_ab @ gb["coef"]))
        y_res = y - oof["yhat_oof"]
    else:
        psi_all = None
        target_mean = None
        g_base = np.zeros(16, dtype=np.float64)
        y_res = y

    mu = np.zeros(16, dtype=np.float64)
    var = np.zeros(16, dtype=np.float64)
    cell_idx_list: List[np.ndarray] = []
    cell_w_list: List[np.ndarray] = []
    res_centered = np.zeros(N, dtype=np.float64)
    counts = np.zeros(16, dtype=np.int32)

    for c in range(16):
        idx = np.flatnonzero(cell_code == c)
        cell_idx_list.append(idx)
        n_c = len(idx)
        counts[c] = n_c
        if n_c < 2:
            cell_w_list.append(np.empty(0, dtype=np.float64))
            mu[c] = g_base[c] if (use_ld_balancing and oof is not None) else float(np.mean(y))
            var[c] = np.nan
            continue
        yc = y_res[idx]
        if psi_all is not None and n_c >= 8:
            w = entropy_balance_weights(psi_all[idx], target_mean, ridge=1e-2)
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
    pos_vars = var[active & np.isfinite(var) & (var > 1e-12)]
    v_med = float(np.median(pos_vars)) if len(pos_vars) > 0 else float(np.var(y_res)) / max(N / 16.0, 1.0)
    v_floor = max(1e-3 * v_med, 1e-10)
    var = np.where(active, np.maximum(var, v_floor), 1e12 * max(v_med, 1.0))

    return mu.reshape(4, 4), var.reshape(4, 4), cell_idx_list, cell_w_list, res_centered


def run_acm_l2(
    X: np.ndarray,
    y: np.ndarray,
    projector: ACM4x4Projector,
    oof: Optional[Dict] = None,
    use_ld_balancing: bool = True,
    n_boot: int = 250,
    seed: int = 0,
    xi: Optional[np.ndarray] = None,
    calibrators: Tuple[str, ...] = ("plugin", "gms", "envelope"),
    fast_max_only: bool = True,
    target_pair_idx: Optional[int] = None,
) -> Dict:
    """Run Tier-1 4x4 ACM-L2 across all pairs with DR WEFT LD-balancing and GMS/envelope FWER."""
    N, L = X.shape
    if use_ld_balancing and oof is None:
        oof = fit_oof_sim(X, y, n_folds=5, seed=seed)

    pairs = [(i, j) for i in range(L) for j in range(i + 1, L)]
    P = len(pairs)
    if xi is None:
        rng = np.random.default_rng(seed + 20011)
        xi = rng.choice(np.array([-1, 1], dtype=np.int8), size=(N, n_boot))
    n_boot = xi.shape[1]

    t_obs = np.zeros(P, dtype=np.float64)
    projs, states, Ws, mus = [], [], [], []
    cell_idxs_all, cell_ws_all, res_cent_all = [], [], []

    for idx, (i, j) in enumerate(pairs):
        mu, var, c_idxs, c_ws, r_cent = compute_pair_cell_stats(
            X, y, i, j, oof=oof, use_ld_balancing=use_ld_balancing
        )
        W = 1.0 / var
        sse, proj, st = projector.project_with_state(mu, W)
        t_obs[idx] = sse
        projs.append(proj)
        states.append(st)
        Ws.append(W)
        mus.append(mu)
        cell_idxs_all.append(c_idxs)
        cell_ws_all.append(c_ws)
        res_cent_all.append(r_cent)

    max_t_obs = float(np.max(t_obs))
    kappa = float(np.clip(np.sqrt(np.log(max(N / 16.0, 10.0))), 2.2, 3.5))
    need_plug = ("plugin" in calibrators) or ("envelope" in calibrators)
    need_gms = ("gms" in calibrators) or ("envelope" in calibrators)
    need_env = "envelope" in calibrators
    pair_order = np.argsort(-t_obs) if fast_max_only else np.arange(P)

    def eval_max_exceedance(tau: float) -> Dict[str, np.ndarray]:
        mb = {cal: np.zeros(n_boot, dtype=np.float64) for cal in calibrators}
        if tau <= 1e-12:
            return {cal: np.ones(n_boot, dtype=bool) for cal in calibrators}
        la = tau * (1.0 - 1e-12) if fast_max_only else 0.0
        us = tau * (1.0 + 1e-12) if fast_max_only else float("inf")
        for idx in pair_order:
            act_plug = (mb["plugin"] < us) if "plugin" in calibrators else np.zeros(n_boot, dtype=bool)
            act_gms = (mb["gms"] < us) if "gms" in calibrators else np.zeros(n_boot, dtype=bool)
            act_env = (mb["envelope"] < us) if "envelope" in calibrators else np.zeros(n_boot, dtype=bool)
            any_act = act_plug | act_gms | act_env
            if not np.any(any_act):
                break
            mu, W, proj, st = mus[idx], Ws[idx], projs[idx], states[idx]
            c_idxs, c_ws, r_cent = cell_idxs_all[idx], cell_ws_all[idx], res_cent_all[idx]

            act_idx = np.flatnonzero(any_act)
            eps_b = np.zeros((len(act_idx), 16), dtype=np.float64)
            for c in range(16):
                ci = c_idxs[c]
                if len(ci) < 2:
                    continue
                cw = c_ws[c]
                scale = 1.0 / np.sqrt(max(1.0 - float(np.sum(cw * cw)), 0.2))
                eps_b[:, c] = (r_cent[ci] * cw * scale) @ xi[np.ix_(ci, act_idx)].astype(np.float64, copy=False)

            if need_plug:
                sub_pos = np.flatnonzero((act_plug | act_env)[act_idx])
                if len(sub_pos) > 0:
                    sse_p = projector.project_batch_lower_abort(
                        proj.ravel()[None, :] + eps_b[sub_pos], W, lower_abort=la, hint_state=st
                    )
                    g_idx = act_idx[sub_pos]
                    if "plugin" in calibrators:
                        mb["plugin"][g_idx] = np.maximum(mb["plugin"][g_idx], sse_p)
                    if need_env:
                        mb["envelope"][g_idx] = np.maximum(mb["envelope"][g_idx], sse_p)

            if need_gms:
                act_env_now = (mb["envelope"] < us) if need_env else np.zeros(n_boot, dtype=bool)
                sub_pos = np.flatnonzero((act_gms | act_env_now)[act_idx])
                if len(sub_pos) > 0:
                    gms_center = _gms_snap_projection(proj, W, st, projector, kappa=kappa)
                    sse_g = projector.project_batch_lower_abort(
                        gms_center.ravel()[None, :] + eps_b[sub_pos], W, lower_abort=la, hint_state=st
                    )
                    g_idx = act_idx[sub_pos]
                    if "gms" in calibrators:
                        mb["gms"][g_idx] = np.maximum(mb["gms"][g_idx], sse_g)
                    if need_env:
                        mb["envelope"][g_idx] = np.maximum(mb["envelope"][g_idx], sse_g)

            if need_env:
                sub_pos = np.flatnonzero((mb["envelope"] < us)[act_idx])
                if len(sub_pos) > 0:
                    row_c, col_c = _marginal_boundary_centers(mu, W)
                    g_idx = act_idx[sub_pos]
                    sse_r = projector.project_batch_lower_abort(
                        row_c.ravel()[None, :] + eps_b[sub_pos], W, lower_abort=la, hint_state=st
                    )
                    mb["envelope"][g_idx] = np.maximum(mb["envelope"][g_idx], sse_r)
                    sub_pos2 = np.flatnonzero((mb["envelope"] < us)[act_idx])
                    if len(sub_pos2) > 0:
                        g_idx2 = act_idx[sub_pos2]
                        sse_c = projector.project_batch_lower_abort(
                            col_c.ravel()[None, :] + eps_b[sub_pos2], W, lower_abort=la, hint_state=st
                        )
                        mb["envelope"][g_idx2] = np.maximum(mb["envelope"][g_idx2], sse_c)
        return {cal: (mb[cal] >= tau) for cal in calibrators}

    res_cal = {}
    if fast_max_only and target_pair_idx is not None and P > 1:
        t_targ = float(t_obs[target_pair_idx])
        other_idxs = [k for k in range(P) if k != target_pair_idx]
        max_other_idx = other_idxs[int(np.argmax(t_obs[other_idxs]))]
        t_other = float(t_obs[max_other_idx])
        exc_targ = eval_max_exceedance(t_targ)
        exc_other = eval_max_exceedance(t_other)
        for cal in calibrators:
            p_vec = np.ones(P, dtype=np.float64)
            p_vec[target_pair_idx] = (1.0 + float(np.sum(exc_targ[cal]))) / (n_boot + 1.0)
            p_vec[max_other_idx] = (1.0 + float(np.sum(exc_other[cal]))) / (n_boot + 1.0)
            res_cal[cal] = {"p_fwer": p_vec, "min_p_fwer": float(np.min(p_vec))}
    elif fast_max_only:
        exc_max = eval_max_exceedance(max_t_obs)
        max_idx = int(np.argmax(t_obs))
        for cal in calibrators:
            p_vec = np.ones(P, dtype=np.float64)
            p_vec[max_idx] = (1.0 + float(np.sum(exc_max[cal]))) / (n_boot + 1.0)
            res_cal[cal] = {"p_fwer": p_vec, "min_p_fwer": float(p_vec[max_idx])}
    else:
        mb_full = {cal: np.zeros(n_boot, dtype=np.float64) for cal in calibrators}
        for idx in range(P):
            mu, W, proj, st = mus[idx], Ws[idx], projs[idx], states[idx]
            c_idxs, c_ws, r_cent = cell_idxs_all[idx], cell_ws_all[idx], res_cent_all[idx]
            eps_b = np.zeros((n_boot, 16), dtype=np.float64)
            for c in range(16):
                ci = c_idxs[c]
                if len(ci) < 2:
                    continue
                cw = c_ws[c]
                scale = 1.0 / np.sqrt(max(1.0 - float(np.sum(cw * cw)), 0.2))
                eps_b[:, c] = (r_cent[ci] * cw * scale) @ xi[ci, :].astype(np.float64, copy=False)
            if need_plug:
                sp = projector.project_batch_lower_abort(proj.ravel()[None, :] + eps_b, W, 0.0, st)
                if "plugin" in calibrators:
                    mb_full["plugin"] = np.maximum(mb_full["plugin"], sp)
                if need_env:
                    mb_full["envelope"] = np.maximum(mb_full["envelope"], sp)
            if need_gms:
                gc = _gms_snap_projection(proj, W, st, projector, kappa=kappa)
                sg = projector.project_batch_lower_abort(gc.ravel()[None, :] + eps_b, W, 0.0, st)
                if "gms" in calibrators:
                    mb_full["gms"] = np.maximum(mb_full["gms"], sg)
                if need_env:
                    mb_full["envelope"] = np.maximum(mb_full["envelope"], sg)
            if need_env:
                rc, cc = _marginal_boundary_centers(mu, W)
                sr = projector.project_batch_lower_abort(rc.ravel()[None, :] + eps_b, W, 0.0, st)
                sc = projector.project_batch_lower_abort(cc.ravel()[None, :] + eps_b, W, 0.0, st)
                mb_full["envelope"] = np.maximum(mb_full["envelope"], np.maximum(sr, sc))
        for cal in calibrators:
            mb = mb_full[cal]
            p_fwer = (1.0 + np.sum(mb[None, :] >= t_obs[:, None], axis=1)) / (n_boot + 1.0)
            res_cal[cal] = {"p_fwer": p_fwer, "min_p_fwer": float(np.min(p_fwer))}

    return {"pairs": pairs, "t_obs": t_obs, "max_t_obs": max_t_obs, "calibrators": res_cal}


# =============================================================================
# 3. Exact 4^3 Three-Way Scott LPs (12-Var & 37-Var) + C/OpenMP 64-Cell PAVA
# =============================================================================

def _build_3way_bases() -> Tuple[np.ndarray, np.ndarray]:
    H1 = np.array(
        [[1.0, 1.0, 1.0], [-1.0, 1.0, 1.0], [0.0, -2.0, 1.0], [0.0, 0.0, -3.0]],
        dtype=np.float64,
    )
    H1 /= np.linalg.norm(H1, axis=0, keepdims=True)
    ones4 = np.full((4, 1), 0.5, dtype=np.float64)
    cols_o1 = []
    for r in range(3):
        cols_o1.append(np.kron(np.kron(H1[:, r], ones4[:, 0]), ones4[:, 0]))
    for r in range(3):
        cols_o1.append(np.kron(np.kron(ones4[:, 0], H1[:, r]), ones4[:, 0]))
    for r in range(3):
        cols_o1.append(np.kron(np.kron(ones4[:, 0], ones4[:, 0]), H1[:, r]))
    B_add = np.column_stack(cols_o1)

    cols_o2 = []
    for r1 in range(3):
        for r2 in range(3):
            cols_o2.append(np.kron(np.kron(H1[:, r1], H1[:, r2]), ones4[:, 0]))
    for r1 in range(3):
        for r2 in range(3):
            cols_o2.append(np.kron(np.kron(H1[:, r1], ones4[:, 0]), H1[:, r2]))
    for r1 in range(3):
        for r2 in range(3):
            cols_o2.append(np.kron(np.kron(ones4[:, 0], H1[:, r1]), H1[:, r2]))
    B_pair = np.column_stack(cols_o1 + cols_o2)
    return np.ascontiguousarray(B_add, dtype=np.float64), np.ascontiguousarray(B_pair, dtype=np.float64)


def _build_2way_basis() -> np.ndarray:
    H1 = np.array(
        [[1.0, 1.0, 1.0], [-1.0, 1.0, 1.0], [0.0, -2.0, 1.0], [0.0, 0.0, -3.0]],
        dtype=np.float64,
    )
    H1 /= np.linalg.norm(H1, axis=0, keepdims=True)
    ones4 = np.full((4,), 0.5, dtype=np.float64)
    cols = [np.kron(H1[:, r], ones4) for r in range(3)] + [np.kron(ones4, H1[:, r]) for r in range(3)]
    return np.ascontiguousarray(np.column_stack(cols), dtype=np.float64)


BASIS_ADD_3WAY, BASIS_PAIR_3WAY = _build_3way_bases()
BASIS_CHAIN_3WAY = np.ascontiguousarray(
    np.column_stack([BASIS_PAIR_3WAY[:, :9], BASIS_PAIR_3WAY[:, 18:36]]),
    dtype=np.float64,
)
BASIS_ADD_2WAY = _build_2way_basis()


def _scott_lp_subspace(
    vals: np.ndarray,
    B: np.ndarray,
    active_mask: Optional[np.ndarray] = None,
    tol: Optional[float] = None,
    margin_cutoff: float = 1e-6,
) -> Tuple[bool, float, Optional[np.ndarray]]:
    """General exact Scott LP zero-distance check on any linear subspace basis B (n x d)."""
    n, d = B.shape
    v_arr = np.asarray(vals, dtype=np.float64).ravel()
    assert v_arr.shape == (n,)
    am = None if active_mask is None else np.asarray(active_mask, dtype=bool).ravel()
    act_vals = v_arr if am is None else v_arr[am]
    span = float(np.max(act_vals) - np.min(act_vals)) if len(act_vals) > 0 else 0.0
    tol_use = (1e-8 * max(span, 1.0)) if tol is None else float(tol)
    blocks = _group_tie_blocks(v_arr, active_mask=am, tol=tol_use)
    if len(blocks) <= 1:
        return True, 1.0, np.zeros(n, dtype=np.float64)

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
    if res.success and res.x[d] > margin_cutoff:
        return True, float(res.x[d]), B @ res.x[:d]
    return False, (float(res.x[d]) if res.success else 0.0), None


def scott_lp_3way_additive(
    M: np.ndarray, active_mask: Optional[np.ndarray] = None, tol: Optional[float] = None
) -> Tuple[bool, float, Optional[np.ndarray]]:
    """Exact 12-variable Scott LP zero-distance shortcut for M_add(4^3)."""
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
        a, b, c = res.x[0:4], res.x[4:8], res.x[8:12]
        theta = (a[:, None, None] + b[None, :, None] + c[None, None, :]).ravel()
        return True, float(res.x[12]), theta
    return False, (float(res.x[12]) if res.success else 0.0), None


def scott_lp_3way_chain(
    M: np.ndarray, active_mask: Optional[np.ndarray] = None, tol: Optional[float] = None
) -> Tuple[bool, float, Optional[np.ndarray]]:
    """Exact 28-variable Scott LP zero-distance shortcut for M_chain(4^3): M_{abc} = g(alpha_{ac} + beta_{bc})."""
    return _scott_lp_subspace(M, BASIS_CHAIN_3WAY, active_mask=active_mask, tol=tol, margin_cutoff=1e-6)


def scott_lp_3way_pairwise(
    M: np.ndarray, active_mask: Optional[np.ndarray] = None, tol: Optional[float] = None
) -> Tuple[bool, float, Optional[np.ndarray]]:
    """Exact 37-variable Scott LP zero-distance shortcut for M_pair(4^3)."""
    return _scott_lp_subspace(M, BASIS_PAIR_3WAY, active_mask=active_mask, tol=tol, margin_cutoff=1e-6)


def _solve_3way_basis_from_mode(mode: str) -> np.ndarray:
    if mode == "additive":
        return BASIS_ADD_3WAY
    if mode == "chain":
        return BASIS_CHAIN_3WAY
    if mode == "pairwise":
        return BASIS_PAIR_3WAY
    raise ValueError(f"Unknown mode for scott_lp_3way_warmstart: {mode!r}")


def scott_lp_3way_warmstart_multi(Y: np.ndarray, W: np.ndarray, mode: str = "additive") -> List[np.ndarray]:
    """Multi-scale unweighted + statistical-gap Scott LP warm-starts in R^d for floor-censored/warped 4^3 tables."""
    from scipy.sparse import csc_matrix, eye as speye, hstack

    y = np.asarray(Y, dtype=np.float64).ravel()
    w = np.asarray(W, dtype=np.float64).ravel()
    B = _solve_3way_basis_from_mode(mode)
    d = B.shape[1]

    w_max = float(np.max(w))
    if w_max <= 0.0:
        return []
    active = np.flatnonzero(w > 1e-10 * w_max)
    if len(active) < 4:
        return []

    starts: List[np.ndarray] = []
    # Unweighted active-cell & floor-clipped LS projections prevent extreme W_floor/exp weights from drowning active slopes.
    Ba = B[active]
    G0 = Ba.T @ Ba + 1e-8 * np.eye(d, dtype=np.float64)
    G_pinv = np.linalg.solve(G0, Ba.T)
    y_act = y[active]
    for tgt in (y_act, np.maximum(y_act - float(np.quantile(y_act, 0.35)), 0.0)):
        b_ls = G_pinv @ (tgt - float(np.mean(tgt)))
        nrm_ls = float(np.linalg.norm(b_ls))
        if nrm_ls > 1e-12:
            starts.append(b_ls / nrm_ls)

    def _solve_slack_lp(pu: np.ndarray, pv: np.ndarray, pw: np.ndarray) -> Optional[np.ndarray]:
        Mc = len(pu)
        if Mc == 0:
            return None
        pw_norm = pw / max(float(np.mean(pw)), 1e-12)
        A_ub = hstack([csc_matrix(B[pu] - B[pv]), -speye(Mc, format="csc")], format="csc")
        b_ub = np.full(Mc, -1.0, dtype=np.float64)
        c_obj = np.concatenate([np.zeros(d, dtype=np.float64), pw_norm])
        bounds = [(-10.0, 10.0)] * d + [(0.0, None)] * Mc
        res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
        if res.success:
            beta = res.x[:d]
            nrm = float(np.linalg.norm(beta))
            if nrm > 1e-10:
                return beta / nrm
        return None

    # All-pairs statistical-gap Scott LPs (ignores flat noise-floor ties within z_gap * se_uv)
    wi = w[active]
    dy = y_act[None, :] - y_act[:, None]
    se = np.sqrt(1.0 / wi[:, None] + 1.0 / wi[None, :])
    w_pair = np.sqrt((wi[:, None] * wi[None, :]) / (wi[:, None] + wi[None, :]))
    span_act = max(float(np.max(y_act) - np.min(y_act)), 1e-300)
    added_gap_lp = False
    for z_gap in (2.0, 3.5):
        ui, vi = np.where(dy > np.maximum(1e-10 * span_act, z_gap * se))
        if len(ui) == 0:
            continue
        pu, pv = active[ui], active[vi]
        pw = w_pair[ui, vi] * dy[ui, vi]
        bg = _solve_slack_lp(pu, pv, pw)
        if bg is not None:
            starts.append(bg)
            added_gap_lp = True

    # Fallback stride (1,2,4,8) IVW warm-start when no pairs clear z_gap * se
    if not added_gap_lp:
        ord_a = active[np.argsort(y_act)]
        na = len(ord_a)
        pu0, pv0, pw0 = [], [], []
        for stride in (1, 2, 4, 8):
            for p in range(0, na - stride):
                u, v = int(ord_a[p]), int(ord_a[p + stride])
                if float(y[v] - y[u]) > 1e-10 * span_act:
                    pu0.append(u)
                    pv0.append(v)
                    pw0.append(float(np.sqrt((w[u] * w[v]) / (w[u] + w[v]))))
        b0 = _solve_slack_lp(np.asarray(pu0, dtype=np.int32), np.asarray(pv0, dtype=np.int32), np.asarray(pw0, dtype=np.float64))
        if b0 is not None:
            starts.append(b0)

    return starts


def scott_lp_3way_warmstart(Y: np.ndarray, W: np.ndarray, mode: str = "additive") -> Optional[np.ndarray]:
    """Relaxed weighted minimum-violation Scott LP returning primary global witness beta in R^d."""
    starts = scott_lp_3way_warmstart_multi(Y, W, mode=mode)
    return starts[-1] if starts else None


_C_3WAY_SOURCE = r"""
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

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

static inline double next_uniform_signed(uint64_t *st) {
    uint64_t z = (*st += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z = z ^ (z >> 31);
    return ((double)(z >> 11) * (1.0 / 4503599627370496.0)) * 2.0 - 1.0;
}

double project_cone_multistart(
    const double *Y, const double *W, const double *B, int32_t n, int32_t d,
    const double *starts, int32_t S, int32_t als_iters, int32_t polish_rounds,
    double lower_abort, uint64_t seed,
    double *out_beta, int32_t *out_ord, double *out_proj
) {
    double sw_tot = 0.0, ym = 0.0;
    for (int i = 0; i < n; ++i) { sw_tot += W[i]; ym += W[i] * Y[i]; }
    ym /= (sw_tot > 0.0 ? sw_tot : 1.0);
    double y_wvar = 0.0;
    for (int i = 0; i < n; ++i) { double diff = Y[i] - ym; y_wvar += W[i] * diff * diff; }
    double zero_tol = 1e-22 * (y_wvar > 0.0 ? y_wvar : 1.0);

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

        if (has_chol && als_iters > 0) {
            for (int it = 0; it < als_iters; ++it) {
                pava_n_reconstruct(Y, W, cur_ord, n, pava_fit);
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

    if (polish_rounds > 0) {
        static const double scales[5] = {0.35, 0.16, 0.07, 0.03, 0.012};
        uint64_t rng_st = seed ^ 0xA5A5A5A55A5A5A5AULL;
        for (int rd = 0; rd < polish_rounds; ++rd) {
            int any_imp = 0;
            for (int si = 0; si < 5; ++si) {
                double h = scales[si];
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
    const double *Y_batch, const double *W, const double *B,
    int32_t B_sz, int32_t n, int32_t d,
    const double *starts_batch, int32_t S, int32_t als_iters, int32_t polish_rounds,
    double lower_abort, uint64_t base_seed, const int32_t *draw_ids, double *out_sse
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
    y = np.asarray(Y, dtype=np.float64).ravel()
    w = np.asarray(W, dtype=np.float64).ravel()
    n, d = B.shape

    Bw = B * w[:, None]
    G = B.T @ Bw
    reg = 1e-6 * (float(np.trace(G)) / max(d, 1) + 1e-12)
    G_inv_BtW = np.linalg.solve(G + reg * np.eye(d), Bw.T)
    w_sum = max(float(np.sum(w)), 1e-15)

    def proj_target(t: np.ndarray) -> np.ndarray:
        tm = float(np.sum(w * t)) / w_sum
        b = G_inv_BtW @ (t - tm)
        nrm = float(np.linalg.norm(b))
        return (b / nrm) if nrm > 1e-12 else np.eye(1, d)[0]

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
        n_pert = n_random // 2
        for _ in range(n_pert):
            v = starts[1] + 0.4 * rng.normal(size=d)
            starts.append(v / max(float(np.linalg.norm(v)), 1e-12))
        for _ in range(n_random - n_pert):
            v = rng.normal(size=d)
            starts.append(v / max(float(np.linalg.norm(v)), 1e-12))

    return np.ascontiguousarray(np.vstack(starts), dtype=np.float64)


class ACM3WayProjector:
    """Fast C-accelerated multi-start PAVA + Scott LP projector for 4^3 tables."""

    def __init__(self, mode: str = "pairwise"):
        if mode == "additive":
            self.B, self.n = BASIS_ADD_3WAY, 64
        elif mode == "chain":
            self.B, self.n = BASIS_CHAIN_3WAY, 64
        elif mode == "pairwise":
            self.B, self.n = BASIS_PAIR_3WAY, 64
        elif mode == "2way_test":
            self.B, self.n = BASIS_ADD_2WAY, 16
        else:
            raise ValueError(f"Unknown mode: {mode}")
        self.mode = mode
        self.d = int(self.B.shape[1])
        self._lib = self._load_or_compile_c()

    @staticmethod
    def _load_or_compile_c():
        lib = _compile_shared_lib("_acm_pava_3way.c", SO_3WAY_PATH, _C_3WAY_SOURCE)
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
        y_arr = np.ascontiguousarray(np.asarray(Y, dtype=np.float64).ravel())
        w_arr = np.ascontiguousarray(np.asarray(W, dtype=np.float64).ravel())
        assert y_arr.shape == (self.n,) and w_arr.shape == (self.n,)

        extra = list(extra_starts) if extra_starts is not None else []
        if use_scott_lp and self.n == 64:
            w_max = float(np.max(w_arr))
            if w_max <= 0.0:
                return (
                    0.0,
                    y_arr.copy(),
                    np.zeros(self.d, dtype=np.float64),
                    np.arange(self.n, dtype=np.int32),
                )
            active = w_arr > 1e-10 * w_max
            if self.mode == "additive":
                ok, _, th = scott_lp_3way_additive(y_arr, active_mask=active)
            elif self.mode == "chain":
                ok, _, th = scott_lp_3way_chain(y_arr, active_mask=active)
            else:
                ok, _, th = scott_lp_3way_pairwise(y_arr, active_mask=active)
            if ok and th is not None:
                ord_exact = np.argsort(th).astype(np.int32)
                beta_exact = self.B.T @ th
                nrm = float(np.linalg.norm(beta_exact))
                if nrm > 1e-12:
                    beta_exact /= nrm
                return 0.0, y_arr.copy(), beta_exact, ord_exact
            extra.extend(scott_lp_3way_warmstart_multi(y_arr, w_arr, mode=self.mode))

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
            self.n, self.d,
            starts.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            int(starts.shape[0]), int(als_iters), int(polish_rounds), 0.0,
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
        yb = np.ascontiguousarray(np.asarray(Y_batch, dtype=np.float64).reshape(-1, self.n))
        w_arr = np.ascontiguousarray(np.asarray(W, dtype=np.float64).ravel())
        B_sz = yb.shape[0]
        if B_sz == 0:
            return np.empty(0, dtype=np.float64)
        gids = np.arange(B_sz, dtype=np.int32) if draw_ids is None else np.ascontiguousarray(np.asarray(draw_ids, dtype=np.int32).ravel())
        assert len(gids) == B_sz

        Bw = self.B * w_arr[:, None]
        G = self.B.T @ Bw
        reg = 1e-6 * (float(np.trace(G)) / max(self.d, 1) + 1e-12)
        G_inv_BtW = np.linalg.solve(G + reg * np.eye(self.d), Bw.T)
        w_sum = max(float(np.sum(w_arr)), 1e-15)
        wn = w_arr / w_sum

        def batch_proj(T: np.ndarray) -> np.ndarray:
            tm = T @ wn
            coef = (T - tm[:, None]) @ G_inv_BtW.T
            nrm = np.linalg.norm(coef, axis=1, keepdims=True)
            return np.where(nrm > 1e-12, coef / np.maximum(nrm, 1e-12), 1.0 / np.sqrt(self.d))

        ord_y = np.argsort(yb, axis=1)
        ranks = np.empty_like(yb)
        rows = np.arange(B_sz)[:, None]
        ranks[rows, ord_y] = (np.arange(self.n, dtype=np.float64) + 0.5) / float(self.n)
        z_rank = norm.ppf(ranks)
        sd_y = np.maximum(np.std(yb, axis=1, keepdims=True), 1e-8)
        y_log = np.log(np.maximum(yb - np.min(yb, axis=1, keepdims=True), 0.0) + 0.05 * sd_y)
        y_nlog = -np.log(np.maximum(np.max(yb, axis=1, keepdims=True) - yb, 0.0) + 0.05 * sd_y)

        s_list = [
            batch_proj(yb), batch_proj(z_rank), batch_proj(y_log),
            batch_proj(y_nlog), batch_proj(ranks * ranks), batch_proj(-((1.0 - ranks) ** 2)),
        ]
        if n_random_starts > 0:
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
            B_sz, self.n, self.d,
            starts_b.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            S, int(als_iters), int(polish_rounds), float(lower_abort),
            ctypes.c_uint64(seed + 77),
            gids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_sse.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return out_sse


def _gms_snap_n(proj_n: np.ndarray, W_n: np.ndarray, ord_n: np.ndarray, kappa: float) -> np.ndarray:
    """Plateau-aware GMS snapping along optimal N-cell cone order (used for 64-cell and 8-cell)."""
    Mp = proj_n[ord_n]
    Wp = W_n[ord_n]
    n_cells = len(Mp)
    blocks = []
    for pos in range(n_cells):
        wt = float(Wp[pos])
        if wt <= 0.0:
            continue
        val = float(Mp[pos])
        cvar = 1.0 / wt
        snap_tol = 1e-10 * max(float(np.ptp(Mp)), 1e-12)
        if blocks and abs(val - blocks[-1][0] / blocks[-1][1]) <= snap_tol:
            blocks[-1][0] += wt * val
            blocks[-1][1] += wt
            blocks[-1][2].append(pos)
            blocks[-1][3] = max(blocks[-1][3], cvar)
        else:
            blocks.append([wt * val, wt, [pos], cvar])

    if not blocks:
        return proj_n.copy()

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

    if np.any(np.isnan(snapped_ord)):
        cur_val = blocks[0][0] / blocks[0][1]
        for pos in range(n_cells):
            if np.isnan(snapped_ord[pos]):
                snapped_ord[pos] = cur_val
            else:
                cur_val = snapped_ord[pos]

    snapped = np.empty_like(proj_n)
    snapped[ord_n] = snapped_ord
    return snapped


def _gms_snap_64(proj_64: np.ndarray, W_64: np.ndarray, ord_64: np.ndarray, kappa: float) -> np.ndarray:
    """Plateau-aware GMS snapping along optimal 64-cell cone order."""
    return _gms_snap_n(proj_64, W_64, ord_64, kappa)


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
    """Compute Doubly-Robust WEFT-balanced 64-cell means, variances, and active-cell rank."""
    N, L = X.shape
    cell_code = X[:, i] * 16 + X[:, j] * 4 + X[:, k]

    if use_ld_balancing and oof is not None:
        fold_id = oof["fold_id"]
        Z_oof = oof["Z"]
        models = oof["models"]
        n_folds = oof["n_folds"]

        in_cols = list(range(3 * i, 3 * i + 3)) + list(range(3 * j, 3 * j + 3)) + list(range(3 * k, 3 * k + 3))
        if mode == "pairwise" and pair_list_in_oof is not None:
            n_pair_cols = 9 * len(pair_list_in_oof)
            pair_base = Z_oof.shape[1] - n_pair_cols
            assert pair_base >= 3 * L
            triad_pairs = {(min(a, b), max(a, b)) for a, b in ((i, j), (i, k), (j, k))}
            for p_idx, p_tup in enumerate(pair_list_in_oof):
                p_norm = (min(int(p_tup[0]), int(p_tup[1])), max(int(p_tup[0]), int(p_tup[1])))
                if p_norm in triad_pairs:
                    c0 = pair_base + 9 * p_idx
                    in_cols.extend(range(c0, c0 + 9))

        in_cols_arr = np.array(in_cols, dtype=np.int32)
        phi_in_obs = np.empty(N, dtype=np.float64)
        for fk in range(n_folds):
            va = fold_id == fk
            phi_in_obs[va] = Z_oof[va][:, in_cols_arr] @ models[fk]["beta"][in_cols_arr]

        s_rest = oof["phi_oof"] - phi_in_obs
        psi_all = _make_s_basis(s_rest)
        target_mean = np.zeros(psi_all.shape[1], dtype=np.float64)

        mean_beta_in = np.mean([m["beta"][in_cols_arr] for m in models], axis=0)
        phi_in_64 = np.zeros(64, dtype=np.float64)
        for c in range(64):
            idx_c = np.flatnonzero(cell_code == c)
            if len(idx_c) > 0:
                phi_in_64[c] = float(Z_oof[idx_c[0], in_cols_arr] @ mean_beta_in)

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
            var[c] = 1e12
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
    parent_fallbacks: Optional[List[Optional[Tuple[float, np.ndarray, np.ndarray, np.ndarray]]]] = None,
    n_obs_random_starts: int = 24,
    obs_polish_rounds: int = 3,
    n_boot_random_starts: int = 2,
) -> Dict:
    """Run Tier-1 4^3 Three-Way ACM-L2 across candidate triads with GMS+plugin envelope FWER."""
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
    stats_all, projs, betas, ords = [], [], [], []

    for idx, (i, j, k) in enumerate(triads):
        st = (
            precomputed_stats[idx]
            if precomputed_stats is not None
            else compute_triad_cell_stats(
                X, y, i, j, k,
                mode=projector.mode,
                oof=oof,
                use_ld_balancing=use_ld_balancing,
                pair_list_in_oof=pair_list_in_oof,
            )
        )
        es = warm_extra_starts[idx] if (warm_extra_starts is not None and idx < len(warm_extra_starts)) else None
        sse, proj, beta_k, ord_k = projector.project(
            st["mu"], st["W"], use_scott_lp=True,
            n_random_starts=n_obs_random_starts, als_iters=15, polish_rounds=obs_polish_rounds,
            seed=seed + 17 * idx, extra_starts=es,
        )
        if parent_fallbacks is not None and idx < len(parent_fallbacks) and parent_fallbacks[idx] is not None:
            p_sse, p_proj, p_beta, p_ord = parent_fallbacks[idx]
            if sse > float(p_sse):
                sse = float(p_sse)
                proj = p_proj.copy()
                beta_k = p_beta.copy()
                ord_k = p_ord.copy()
        t_obs[idx] = sse
        scott_feasible[idx] = sse <= 1e-12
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
            any_act = (mb_plug < us) | (mb_env < us)
            if not np.any(any_act):
                break
            st = stats_all[idx]
            W, proj, ord_k = st["W"], projs[idx], ords[idx]
            act_idx = np.flatnonzero(any_act)

            eps_b = np.zeros((len(act_idx), 64), dtype=np.float64)
            c_idxs, c_ws, r_cent = st["cell_idx_list"], st["cell_w_list"], st["res_centered"]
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
        p_plug, p_env = np.ones(M, dtype=np.float64), np.ones(M, dtype=np.float64)
        p_plug[target_triad_idx] = (1.0 + float(np.sum(ep_t))) / (B + 1.0)
        p_plug[max_o_idx] = (1.0 + float(np.sum(ep_o))) / (B + 1.0)
        p_env[target_triad_idx] = (1.0 + float(np.sum(ee_t))) / (B + 1.0)
        p_env[max_o_idx] = (1.0 + float(np.sum(ee_o))) / (B + 1.0)
    elif fast_max_only:
        ep_m, ee_m = eval_max_exceedance(max_t_obs)
        max_idx = int(np.argmax(t_obs))
        p_plug, p_env = np.ones(M, dtype=np.float64), np.ones(M, dtype=np.float64)
        p_plug[max_idx] = (1.0 + float(np.sum(ep_m))) / (B + 1.0)
        p_env[max_idx] = (1.0 + float(np.sum(ee_m))) / (B + 1.0)
    else:
        mb_plug, mb_env = np.zeros(B, dtype=np.float64), np.zeros(B, dtype=np.float64)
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
        "projs": projs,
        "ords": ords,
        "stats_all": stats_all,
        "p_fwer_plugin": p_plug,
        "p_fwer_envelope": p_env,
        "min_p_plugin": float(np.min(p_plug)) if M > 0 else 1.0,
        "min_p_envelope": float(np.min(p_env)) if M > 0 else 1.0,
    }


# =============================================================================
# 4. Exact 2^3 Binary Conjoint LP & Microsecond 56-Face Projector (Integration B)
# =============================================================================

BINARY_3WAY_EVEN_IDX = np.array([0, 3, 5, 6], dtype=np.int32)
BINARY_3WAY_ODD_IDX = np.array([1, 2, 4, 7], dtype=np.int32)


def _build_2cube_bases() -> Tuple[np.ndarray, np.ndarray]:
    """Orthonormal Walsh bases on {0,1}^3 (idx = 4*a + 2*b + c) for L_{<=1}^0 (8x3) and L_{<=2}^0 (8x6)."""
    b_add = np.empty((8, 3), dtype=np.float64)
    b_pair = np.empty((8, 6), dtype=np.float64)
    inv_s8 = 1.0 / np.sqrt(8.0)
    for idx in range(8):
        a, b, c = (idx >> 2) & 1, (idx >> 1) & 1, idx & 1
        sa, sb, sc = (2.0 * a - 1.0) * inv_s8, (2.0 * b - 1.0) * inv_s8, (2.0 * c - 1.0) * inv_s8
        b_add[idx] = [sa, sb, sc]
        b_pair[idx] = [sa, sb, sc, (2.0 * a - 1.0) * (2.0 * b - 1.0) * inv_s8,
                       (2.0 * a - 1.0) * (2.0 * c - 1.0) * inv_s8,
                       (2.0 * b - 1.0) * (2.0 * c - 1.0) * inv_s8]
    return np.ascontiguousarray(b_add), np.ascontiguousarray(b_pair)


BASIS_ADD_2CUBE, BASIS_PAIR_2CUBE = _build_2cube_bases()


def scott_lp_binary_3way_additive(
    M: np.ndarray, active_mask: Optional[np.ndarray] = None, tol: Optional[float] = None
) -> Tuple[bool, float, Optional[np.ndarray]]:
    """Exact 4-variable Scott LP check for M_add(2^3): M_{abc} = g(alpha*a + beta*b + gamma*c)."""
    return _scott_lp_subspace(M, BASIS_ADD_2CUBE, active_mask=active_mask, tol=tol, margin_cutoff=1e-7)


def scott_lp_binary_3way_pairwise(
    M: np.ndarray, active_mask: Optional[np.ndarray] = None, tol: Optional[float] = None
) -> Tuple[bool, float, Optional[np.ndarray]]:
    """Exact 7-variable Scott LP check for M_pair(2^3): M_{abc} = g(phi_{ab} + phi_{ac} + phi_{bc})."""
    return _scott_lp_subspace(M, BASIS_PAIR_2CUBE, active_mask=active_mask, tol=tol, margin_cutoff=1e-7)


def binary_3way_is_pairwise_exact(M: np.ndarray, tol: Optional[float] = None) -> bool:
    """Closed-form Catalan rank-dominance characterization of M_pair(2^3).

    M lies in M_pair(2^3) iff sorted even-parity values E = {0,3,5,6} and sorted
    odd-parity values O = {1,2,4,7} do NOT exhibit strict elementwise dominance
    (i.e. neither all(e > o + tol) nor all(o > e + tol)).
    Mathematically equivalent to the 7-variable Scott LP on all 8-cell tables.
    """
    vals = np.asarray(M, dtype=np.float64).ravel()
    assert vals.shape == (8,)
    span = float(np.max(vals) - np.min(vals))
    if span <= 0.0:
        return True
    tol_use = (1e-8 * span) if tol is None else float(tol)
    es = np.sort(vals[BINARY_3WAY_EVEN_IDX])
    os_ = np.sort(vals[BINARY_3WAY_ODD_IDX])
    return not (bool(np.all(es > os_ + tol_use)) or bool(np.all(os_ > es + tol_use)))


def _build_56_faces_2cube() -> List[Tuple[Tuple[int, ...], Tuple[int, ...]]]:
    """Precompute all 56 minimal boundary faces (A subset E, B subset O, |A|+|B|=5) of M_pair(2^3)."""
    e_list = [int(x) for x in BINARY_3WAY_EVEN_IDX]
    o_list = [int(x) for x in BINARY_3WAY_ODD_IDX]
    faces: List[Tuple[Tuple[int, ...], Tuple[int, ...]]] = []
    for k in range(1, 5):
        for a_sub in combinations(e_list, k):
            for b_sub in combinations(o_list, 5 - k):
                faces.append((a_sub, b_sub))
    return faces


_FACES_56_2CUBE = _build_56_faces_2cube()


class Binary3WayConjointProjector:
    """Exact microsecond global weighted L2 projector onto M_pair(2^3) across all 24,192 cones.

    Exploits the exact 56-face geometry (|A| + |B| = 5, A subset E, B subset O) of M_pair(2^3):
    every boundary optimum pulls down a subset A to <= tau and pulls up B to >= tau along
    a single common plateau level tau, solved in closed form in O(1) operations.
    """

    def __init__(self) -> None:
        self.faces = _FACES_56_2CUBE
        # Precompute boolean masks (56, 8) for vectorized batch projection
        self._mask_e = np.zeros((56, 8), dtype=bool)
        self._mask_o = np.zeros((56, 8), dtype=bool)
        for f_idx, (a_sub, b_sub) in enumerate(self.faces):
            self._mask_e[f_idx, list(a_sub)] = True
            self._mask_o[f_idx, list(b_sub)] = True

    def project(
        self,
        Y: np.ndarray,
        W: np.ndarray,
        tol: Optional[float] = None,
    ) -> Tuple[float, np.ndarray, np.ndarray]:
        """Exact global weighted L2 projection of an 8-cell {0,1}^3 table onto M_pair(2^3).

        Returns (sse, proj_8, ord_8) where `proj_8` is guaranteed Scott-LP feasible and
        `ord_8` is a monotone-compatible permutation for GMS plateau snapping.
        """
        y_arr = np.asarray(Y, dtype=np.float64).ravel()
        w_arr = np.asarray(W, dtype=np.float64).ravel()
        assert y_arr.shape == (8,) and w_arr.shape == (8,)

        w_max = float(np.max(w_arr))
        if w_max <= 0.0:
            return 0.0, y_arr.copy(), np.argsort(y_arr).astype(np.int32)
        w_thresh = 1e-12 * w_max
        if np.sum(w_arr > w_thresh) < 8:
            # With any missing cell in 2^3, all orderings on <=7 active cells are pairwise representable!
            return 0.0, y_arr.copy(), np.argsort(y_arr).astype(np.int32)

        span = float(np.max(y_arr) - np.min(y_arr))
        if span <= 0.0:
            return 0.0, y_arr.copy(), np.arange(8, dtype=np.int32)
        tol_use = (1e-8 * span) if tol is None else float(tol)
        es = np.sort(y_arr[BINARY_3WAY_EVEN_IDX])
        os_ = np.sort(y_arr[BINARY_3WAY_ODD_IDX])
        dom_e = bool(np.all(es > os_ + tol_use))
        dom_o = bool(np.all(os_ > es + tol_use))
        if not (dom_e or dom_o):
            return 0.0, y_arr.copy(), np.argsort(y_arr).astype(np.int32)

        best_sse = float("inf")
        best_proj = y_arr.copy()
        best_tau = 0.0
        best_face = ((), ())
        tol_span = max(span, 1e-300)

        for a_raw, b_raw in self.faces:
            A = a_raw if dom_e else b_raw
            Bsub = b_raw if dom_e else a_raw
            a_idx = np.array(A, dtype=np.int32)
            b_idx = np.array(Bsub, dtype=np.int32)
            pts = np.sort(np.concatenate([y_arr[a_idx], y_arr[b_idx]]))

            cand_taus: List[float] = []
            for r in range(len(pts) - 1):
                if pts[r + 1] - pts[r] <= 1e-15 * tol_span:
                    continue
                t_mid = 0.5 * (pts[r] + pts[r + 1])
                act_a = a_idx[y_arr[a_idx] > t_mid]
                act_b = b_idx[y_arr[b_idx] < t_mid]
                w_sum = float(np.sum(w_arr[act_a]) + np.sum(w_arr[act_b]))
                if w_sum > 0.0:
                    tau = float(
                        (np.sum(w_arr[act_a] * y_arr[act_a]) + np.sum(w_arr[act_b] * y_arr[act_b])) / w_sum
                    )
                    if pts[r] - 1e-12 * tol_span <= tau <= pts[r + 1] + 1e-12 * tol_span:
                        cand_taus.append(tau)
            for t_pt in pts:
                cand_taus.append(float(t_pt))

            for tau in cand_taus:
                da = np.maximum(y_arr[a_idx] - tau, 0.0)
                db = np.maximum(tau - y_arr[b_idx], 0.0)
                sse = float(np.sum(w_arr[a_idx] * (da * da)) + np.sum(w_arr[b_idx] * (db * db)))
                if sse < best_sse:
                    best_sse = sse
                    best_tau = tau
                    best_face = (A, Bsub)

        best_proj = y_arr.copy()
        for a in best_face[0]:
            if best_proj[a] > best_tau:
                best_proj[a] = best_tau
        for b in best_face[1]:
            if best_proj[b] < best_tau:
                best_proj[b] = best_tau

        # Order compatible with the boundary tie block: M[A] <= tau <= M[Bsub], so A precedes Bsub
        in_tie = np.abs(best_proj - best_tau) <= 1e-12 * tol_span
        a_set = set(best_face[0])
        tie_rank = np.array([0 if (in_tie[i] and i in a_set) else (1 if in_tie[i] else 0) for i in range(8)])
        ord_8 = np.lexsort((tie_rank, best_proj)).astype(np.int32)
        return float(best_sse), best_proj, ord_8

    def project_batch(self, Y_batch: np.ndarray, W: np.ndarray, tol: Optional[float] = None) -> np.ndarray:
        """Vectorized exact weighted L2 projection distance for a batch (B, 8) onto M_pair(2^3)."""
        yb = np.asarray(Y_batch, dtype=np.float64).reshape(-1, 8)
        w_arr = np.asarray(W, dtype=np.float64).ravel()
        assert w_arr.shape == (8,)
        B_sz = yb.shape[0]
        if B_sz == 0:
            return np.empty(0, dtype=np.float64)

        w_max = float(np.max(w_arr))
        if w_max <= 0.0:
            return np.zeros(B_sz, dtype=np.float64)
        w_thresh = 1e-12 * w_max
        if np.sum(w_arr > w_thresh) < 8:
            return np.zeros(B_sz, dtype=np.float64)

        es = np.sort(yb[:, BINARY_3WAY_EVEN_IDX], axis=1)
        os_ = np.sort(yb[:, BINARY_3WAY_ODD_IDX], axis=1)
        spans = np.max(yb, axis=1) - np.min(yb, axis=1)
        tols = (1e-8 * spans) if tol is None else np.full(B_sz, float(tol))

        dom_e = (spans > 0.0) & np.all(es > os_ + tols[:, None], axis=1)
        dom_o = (spans > 0.0) & np.all(os_ > es + tols[:, None], axis=1)
        need = dom_e | dom_o
        out_sse = np.zeros(B_sz, dtype=np.float64)
        if not np.any(need):
            return out_sse

        # Evaluate only violating rows across all 56 faces x 5 breakpoints + 4 interior candidates (vectorized!)
        sub_idx = np.flatnonzero(need)
        Ys = yb[sub_idx]            # (M, 8)
        de = dom_e[sub_idx]         # (M,)
        M = Ys.shape[0]

        # Build (M, 56, 8) masks: A gets pulled down (Y > tau), B gets pulled up (Y < tau)
        mask_A = np.where(de[:, None, None], self._mask_e[None, :, :], self._mask_o[None, :, :])  # (M, 56, 8)
        mask_B = np.where(de[:, None, None], self._mask_o[None, :, :], self._mask_e[None, :, :])  # (M, 56, 8)

        # Extract the 5 points per (M, 56): shape (M, 56, 5)
        mask_5 = mask_A | mask_B
        # Gather indices of the 5 elements per face (for each of dom_e and dom_o)
        # Simpler & exact: evaluate candidate tau at all 5 sorted breakpoints + 4 interval stationary points
        pts_5 = np.sort(
            np.where(mask_5, Ys[:, None, :], np.inf), axis=2
        )[:, :, :5]  # (M, 56, 5)
        mids_4 = 0.5 * (pts_5[:, :, :-1] + pts_5[:, :, 1:])  # (M, 56, 4)

        # Stationary tau for each of the 4 interior regions (M, 56, 4):
        # act_A = mask_A & (Y > mid), act_B = mask_B & (Y < mid)
        Ym = Ys[:, None, None, :]                              # (M, 1, 1, 8)
        Wm = w_arr[None, None, None, :]                        # (1, 1, 1, 8)
        act_a = mask_A[:, :, None, :] & (Ym > mids_4[:, :, :, None])
        act_b = mask_B[:, :, None, :] & (Ym < mids_4[:, :, :, None])
        act = act_a | act_b
        w_act = np.where(act, Wm, 0.0)
        w_sum = np.sum(w_act, axis=-1)                         # (M, 56, 4)
        tau_stat = np.where(
            w_sum > 0.0,
            np.sum(w_act * Ym, axis=-1) / np.where(w_sum > 0.0, w_sum, 1.0),
            pts_5[:, :, :-1],
        )
        # Combine all 9 candidate taus per (M, 56): 4 stationary + 5 breakpoints -> (M, 56, 9)
        taus = np.concatenate([tau_stat, pts_5], axis=2)       # (M, 56, 9)

        da = np.maximum(Ym - taus[:, :, :, None], 0.0)
        db = np.maximum(taus[:, :, :, None] - Ym, 0.0)
        loss_a = np.where(mask_A[:, :, None, :], Wm * (da * da), 0.0)
        loss_b = np.where(mask_B[:, :, None, :], Wm * (db * db), 0.0)
        sse_all = np.sum(loss_a + loss_b, axis=-1)             # (M, 56, 9)
        out_sse[sub_idx] = np.min(sse_all, axis=(1, 2))
        return out_sse


def compute_binary_triad_cell_stats(
    X: np.ndarray,
    y: np.ndarray,
    i: int,
    j: int,
    k: int,
    oof: Optional[Dict] = None,
    use_ld_balancing: bool = False,
    pair_list_in_oof: Optional[List[Tuple[int, int]]] = None,
) -> Dict:
    """Compute Doubly-Robust WEFT-balanced 8-cell means, heteroscedastic variances, and residuals for 2^3 triad (i, j, k)."""
    N, L = X.shape
    cell_code = (X[:, i].astype(np.int32) << 2) | (X[:, j].astype(np.int32) << 1) | X[:, k].astype(np.int32)

    if use_ld_balancing and oof is not None:
        if "models" not in oof or "g_bar" not in oof:
            raise ValueError(
                "compute_binary_triad_cell_stats(use_ld_balancing=True) requires oof with 'models' and 'g_bar' (e.g. from fit_oof_generic_sim)."
            )
        fold_id = oof["fold_id"]
        Z_oof = oof["Z"] if "Z" in oof else oof["Zc"]
        models = oof["models"]
        n_folds = oof["n_folds"]

        in_cols = [int(i), int(j), int(k)]
        if pair_list_in_oof is not None:
            n_pair_cols = len(pair_list_in_oof)
            pair_base = Z_oof.shape[1] - n_pair_cols
            assert pair_base >= L
            triad_pairs = {(min(a, b), max(a, b)) for a, b in ((i, j), (i, k), (j, k))}
            for p_idx, p_tup in enumerate(pair_list_in_oof):
                p_norm = (min(int(p_tup[0]), int(p_tup[1])), max(int(p_tup[0]), int(p_tup[1])))
                if p_norm in triad_pairs:
                    in_cols.append(pair_base + p_idx)

        in_cols_arr = np.array(in_cols, dtype=np.int32)
        phi_in_obs = np.empty(N, dtype=np.float64)
        for fk in range(n_folds):
            va = fold_id == fk
            phi_in_obs[va] = Z_oof[va][:, in_cols_arr] @ models[fk]["beta"][in_cols_arr]

        s_rest = oof["phi_oof"] - phi_in_obs
        psi_all = _make_s_basis(s_rest)
        target_mean = np.zeros(psi_all.shape[1], dtype=np.float64)

        mean_beta_in = np.mean([m["beta"][in_cols_arr] for m in models], axis=0)
        phi_in_8 = np.zeros(8, dtype=np.float64)
        for c in range(8):
            idx_c = np.flatnonzero(cell_code == c)
            if len(idx_c) > 0:
                phi_in_8[c] = float(Z_oof[idx_c[0], in_cols_arr] @ mean_beta_in)

        s_grid = np.quantile(s_rest, (np.arange(64) + 0.5) / 64.0)
        gb = oof["g_bar"]
        g_base = np.zeros(8, dtype=np.float64)
        for c in range(8):
            I_c, _ = eval_ispline_basis(phi_in_8[c] + s_grid, gb["knots"])
            g_base[c] = float(np.mean(gb["c0"] + I_c @ gb["coef"]))
        y_res = y - oof["yhat_oof"]
    else:
        psi_all = None
        target_mean = None
        g_base = np.zeros(8, dtype=np.float64)
        y_res = y

    mu = np.zeros(8, dtype=np.float64)
    var = np.zeros(8, dtype=np.float64)
    counts = np.zeros(8, dtype=np.int32)
    cell_idx_list: List[np.ndarray] = []
    cell_w_list: List[np.ndarray] = []
    res_centered = np.zeros(N, dtype=np.float64)

    for c in range(8):
        idx = np.flatnonzero(cell_code == c)
        cell_idx_list.append(idx)
        n_c = len(idx)
        counts[c] = n_c
        if n_c < 2:
            cell_w_list.append(np.empty(0, dtype=np.float64))
            mu[c] = g_base[c] if (use_ld_balancing and oof is not None) else float(np.mean(y))
            var[c] = 1e12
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
    v_med = float(np.median(pos_vars)) if len(pos_vars) > 0 else float(np.var(y_res)) / max(N / 8.0, 1.0)
    v_floor = max(1e-3 * v_med, 1e-10)
    W = np.where(active, 1.0 / np.maximum(var, v_floor), 0.0)

    return {
        "mu": mu,
        "var": var,
        "W": W,
        "counts": counts,
        "n_active_cells": int(np.sum(active)),
        "cell_idx_list": cell_idx_list,
        "cell_w_list": cell_w_list,
        "res_centered": res_centered,
    }


def run_acm_binary_3way(
    X: np.ndarray,
    y: np.ndarray,
    projector: Optional[Binary3WayConjointProjector] = None,
    candidate_triads: Optional[Sequence[Tuple[int, int, int]]] = None,
    oof: Optional[Dict] = None,
    use_ld_balancing: bool = False,
    pair_list_in_oof: Optional[List[Tuple[int, int]]] = None,
    n_boot: int = 300,
    seed: int = 0,
    xi: Optional[np.ndarray] = None,
) -> Dict:
    """Certify exact 2^3 non-removable k=3 couplings via `M_pair(2^3)` + GMS/envelope FWER."""
    N, L = X.shape
    proj_engine = Binary3WayConjointProjector() if projector is None else projector
    if use_ld_balancing and oof is None:
        oof = fit_oof_generic_sim(2.0 * X.astype(np.float64) - 1.0, y, n_folds=5, seed=seed, use_irls=False)
    triads = list(candidate_triads) if candidate_triads is not None else list(combinations(range(L), 3))
    M = len(triads)
    if xi is None:
        rng = np.random.default_rng(seed + 71019)
        xi = rng.choice(np.array([-1, 1], dtype=np.int8), size=(N, n_boot))
    B = xi.shape[1]

    t_obs = np.zeros(M, dtype=np.float64)
    scott_feasible = np.zeros(M, dtype=bool)
    n_active_arr = np.zeros(M, dtype=np.int32)
    stats_all, projs, ords = [], [], []

    for idx, (i, j, k) in enumerate(triads):
        st = compute_binary_triad_cell_stats(
            X, y, i, j, k, oof=oof, use_ld_balancing=use_ld_balancing, pair_list_in_oof=pair_list_in_oof
        )
        sse, proj, ord_k = proj_engine.project(st["mu"], st["W"])
        t_obs[idx] = sse
        scott_feasible[idx] = sse <= 1e-12
        n_active_arr[idx] = st["n_active_cells"]
        stats_all.append(st)
        projs.append(proj)
        ords.append(ord_k)

    kappa = float(np.clip(np.sqrt(np.log(max(N / 8.0, 10.0))), 2.2, 3.5))
    mb_plug = np.zeros(B, dtype=np.float64)
    mb_env = np.zeros(B, dtype=np.float64)

    for idx in range(M):
        st = stats_all[idx]
        W, proj, ord_k = st["W"], projs[idx], ords[idx]
        eps_b = np.zeros((B, 8), dtype=np.float64)
        c_idxs, c_ws, r_cent = st["cell_idx_list"], st["cell_w_list"], st["res_centered"]
        for c in range(8):
            ci = c_idxs[c]
            if len(ci) < 2:
                continue
            cw = c_ws[c]
            scale = 1.0 / np.sqrt(max(1.0 - float(np.sum(cw * cw)), 0.2))
            eps_b[:, c] = (r_cent[ci] * cw * scale) @ xi[ci, :].astype(np.float64, copy=False)

        sp = proj_engine.project_batch(proj[None, :] + eps_b, W)
        gms_c = _gms_snap_n(proj, W, ord_k, kappa=kappa)
        sg = proj_engine.project_batch(gms_c[None, :] + eps_b, W)
        mb_plug = np.maximum(mb_plug, sp)
        mb_env = np.maximum(mb_env, np.maximum(sp, sg))

    p_plug = (1.0 + np.sum(mb_plug[None, :] >= t_obs[:, None], axis=1)) / (B + 1.0)
    p_env = (1.0 + np.sum(mb_env[None, :] >= t_obs[:, None], axis=1)) / (B + 1.0)
    return {
        "triads": triads,
        "t_obs": t_obs,
        "max_t_obs": float(np.max(t_obs)) if M > 0 else 0.0,
        "scott_feasible_count": int(np.sum(scott_feasible)),
        "min_active_cells": int(np.min(n_active_arr)) if M > 0 else 0,
        "p_fwer_plugin": p_plug,
        "p_fwer_envelope": p_env,
        "min_p_plugin": float(np.min(p_plug)) if M > 0 else 1.0,
        "min_p_envelope": float(np.min(p_env)) if M > 0 else 1.0,
    }


__all__ = [
    "ACM3WayProjector",
    "ACM4x4Projector",
    "BASIS_ADD_2CUBE",
    "BASIS_ADD_3WAY",
    "BASIS_CHAIN_3WAY",
    "BASIS_PAIR_2CUBE",
    "BASIS_PAIR_3WAY",
    "BINARY_3WAY_EVEN_IDX",
    "BINARY_3WAY_ODD_IDX",
    "Binary3WayConjointProjector",
    "PERMS_4",
    "binary_3way_is_pairwise_exact",
    "compute_binary_triad_cell_stats",
    "compute_pair_cell_stats",
    "compute_triad_cell_stats",
    "entropy_balance_weights",
    "enumerate_canonical_4x4_orders",
    "pava_1d_weighted",
    "run_acm_3way",
    "run_acm_binary_3way",
    "run_acm_l2",
    "scott_lp_3way_additive",
    "scott_lp_3way_chain",
    "scott_lp_3way_pairwise",
    "scott_lp_3way_warmstart",
    "scott_lp_binary_3way_additive",
    "scott_lp_binary_3way_pairwise",
    "scott_lp_is_additive",
]
