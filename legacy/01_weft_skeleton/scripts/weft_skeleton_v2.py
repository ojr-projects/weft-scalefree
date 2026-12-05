"""WEFT-Skeleton v0.2 extensions:
  1. Order-2 conditioning (|S|=2, 4x4x16 = 256 cells, 16 strata) with exact
     Pythagorean decomposition, O(1)-in-N exact within-S permutation, and
     `eff_stratum_n` sparsity diagnostics.
  2. Two-Sample (2 x 4^3 = 128 cells) Case-vs-Control Dual:
       D_KL(P || Q_0) = Delta^{(2)}_{Y; ij|k} + D_3^Y(i, j, k)
     where Q_0 = P_hat_{[ijk][Yik][Yjk]} decouples into 4 independent 2x4x4 IPF
     problems and Q_2 = P_hat_{[ijk][Yij][Yik][Yjk]} is the 4-marginal e-flat MLE,
     calibrated via conditional-binomial bootstrap preserving N_ijk identically.
  3. WEFT-Secant: Hidden K-State Order-1 PWM Mixture vs. Irreducible 3-Body
     Synergy via 4x16 mode-m flattening spectra AND multi-start exact EM for
     Rank-K Non-Negative Tensor Factorization (KL-NTF) + Q_NTF parametric bootstrap.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linprog

from weft_skeleton import EPS, kl_div, sample_4x4_fixed_margins, xlogy_safe


# ===========================================================================
# 1. Generalized (4, 4, K) Pythagorean Engine (|S|=1 -> K=4, |S|=2 -> K=16)
# ===========================================================================

def count_quadruplet_table(
    xi: np.ndarray,
    xj: np.ndarray,
    xk1: np.ndarray,
    xk2: np.ndarray,
) -> np.ndarray:
    """Count a 4x4x16 table for (X_i, X_j | S=(X_k1, X_k2)) with S = 4*k1 + k2."""
    s = (xk1.astype(np.int64) << 2) | xk2.astype(np.int64)
    idx = (xi.astype(np.int64) << 6) | (xj.astype(np.int64) << 4) | s
    return np.bincount(idx, minlength=256).reshape(4, 4, 16).astype(np.float64)


def stratum_diagnostics(table_4_4_K: np.ndarray) -> dict[str, float]:
    """Compute mandatory sparsity & effective-stratum diagnostics for a (4, 4, K) table."""
    tab = np.asarray(table_4_4_K, dtype=np.float64)
    k_strata = tab.shape[-1]
    n_total = float(tab.sum())
    if n_total <= 0.0:
        return {
            "k_strata": int(k_strata),
            "n_total": 0.0,
            "n_populated_strata": 0,
            "n_informative_strata": 0,
            "frac_informative_n": 0.0,
            "total_active_df": 0,
            "eff_stratum_n": 0.0,
            "kish_n_strata": 0.0,
            "min_informative_stratum_n": 0.0,
            "n_per_active_df": 0.0,
        }

    n_s = tab.sum(axis=(0, 1))  # (K,)
    df_s = np.zeros(k_strata, dtype=np.int64)
    for s in range(k_strata):
        sl = tab[:, :, s]
        rc = int(np.sum(sl.sum(axis=1) > 0.0))
        cc = int(np.sum(sl.sum(axis=0) > 0.0))
        if rc > 1 and cc > 1:
            df_s[s] = (rc - 1) * (cc - 1)

    inf_mask = df_s > 0
    n_pop = int(np.sum(n_s > 0.0))
    n_inf = int(np.sum(inf_mask))
    n_inf_total = float(np.sum(n_s[inf_mask]))
    total_df = int(np.sum(df_s))

    # Mean count per informative stratum (eff_stratum_n), Kish effective number of strata
    # (N_total^2 / sum_s N_s^2), minimum informative stratum count, and N per active df.
    sum_ns_sq = float(np.sum(n_s * n_s))
    kish_n_strata = float((n_total * n_total) / sum_ns_sq) if sum_ns_sq > 0.0 else 0.0
    if n_inf > 0:
        eff_stratum_n = float(n_inf_total / n_inf)
        min_inf_n = float(np.min(n_s[inf_mask]))
        n_per_df = float(n_inf_total / max(total_df, 1))
    else:
        eff_stratum_n = 0.0
        min_inf_n = 0.0
        n_per_df = 0.0

    return {
        "k_strata": int(k_strata),
        "n_total": n_total,
        "n_populated_strata": n_pop,
        "n_informative_strata": n_inf,
        "frac_informative_n": round(n_inf_total / n_total, 4),
        "total_active_df": total_df,
        "eff_stratum_n": round(eff_stratum_n, 2),
        "kish_n_strata": round(kish_n_strata, 2),
        "min_informative_stratum_n": round(min_inf_n, 2),
        "n_per_active_df": round(n_per_df, 2),
    }


def _frechet_support_3way(
    p_flat: np.ndarray,
    p_ij: np.ndarray,
    p_js: np.ndarray,
    p_is: np.ndarray,
    n_passes: int = 8,
) -> np.ndarray:
    """Vectorized Fréchet bound tightening on arbitrary (B, 4, 4, K) tables."""
    hi = np.minimum(p_ij, np.minimum(p_js, p_is)).copy()
    lo = np.zeros_like(hi)
    for _ in range(n_passes):
        l_ij = p_ij - (hi.sum(axis=-1, keepdims=True) - hi)
        l_js = p_js - (hi.sum(axis=-3, keepdims=True) - hi)
        l_is = p_is - (hi.sum(axis=-2, keepdims=True) - hi)
        lo = np.maximum(lo, np.maximum(l_ij, np.maximum(l_js, l_is)))
        u_ij = p_ij - (lo.sum(axis=-1, keepdims=True) - lo)
        u_js = p_js - (lo.sum(axis=-3, keepdims=True) - lo)
        u_is = p_is - (lo.sum(axis=-2, keepdims=True) - lo)
        hi = np.minimum(hi, np.minimum(u_ij, np.minimum(u_js, u_is)))
        hi = np.maximum(hi, 0.0)
    return (hi > 1e-15) | (p_flat > 0.0)


_MARG_MATRIX_CACHE: dict[int, np.ndarray] = {}


def _get_3way_marginal_matrix(k_strata: int) -> np.ndarray:
    """Build exact (16 + 4*K + 4*K) x (16*K) incidence matrix for (4, 4, K) tables."""
    if k_strata in _MARG_MATRIX_CACHE:
        return _MARG_MATRIX_CACHE[k_strata]
    n_vars = 16 * k_strata
    n_rows = 16 + 8 * k_strata
    a_mat = np.zeros((n_rows, n_vars), dtype=np.float64)
    row = 0
    # (i, j) marginals
    for a in range(4):
        for b in range(4):
            for s in range(k_strata):
                a_mat[row, a * (4 * k_strata) + b * k_strata + s] = 1.0
            row += 1
    # (j, s) marginals
    for b in range(4):
        for s in range(k_strata):
            for a in range(4):
                a_mat[row, a * (4 * k_strata) + b * k_strata + s] = 1.0
            row += 1
    # (i, s) marginals
    for a in range(4):
        for s in range(k_strata):
            for b in range(4):
                a_mat[row, a * (4 * k_strata) + b * k_strata + s] = 1.0
            row += 1
    _MARG_MATRIX_CACHE[k_strata] = a_mat
    return a_mat


def _lp_facial_reduce_3way(p_tab: np.ndarray, supp_tab: np.ndarray, q_curr: np.ndarray) -> np.ndarray:
    """Exact LP facial reduction for a single (4, 4, K) boundary table."""
    k_strata = p_tab.shape[-1]
    a_mat = _get_3way_marginal_matrix(k_strata)
    p = p_tab.ravel()
    b_eq = a_mat @ p
    supp_flat = supp_tab.ravel().copy()
    suspects = np.where((p == 0.0) & supp_flat)[0]
    if suspects.size == 0:
        return supp_tab
    order = np.argsort(q_curr.ravel()[suspects])
    suspects = suspects[order]
    proven_pos = p > 0.0
    n_vars = p.size
    bounds = [(0.0, 1.0) if supp_flat[e] else (0.0, 0.0) for e in range(n_vars)]
    for e in suspects:
        if proven_pos[e]:
            continue
        c_obj = np.zeros(n_vars, dtype=np.float64)
        c_obj[e] = -1.0
        res = linprog(c_obj, A_eq=a_mat, b_eq=b_eq, bounds=bounds, method="highs")
        if res.success:
            if (-res.fun) <= 1e-13:
                supp_flat[e] = False
                bounds[e] = (0.0, 0.0)
            elif res.x is not None:
                proven_pos |= res.x > 1e-12
    return supp_flat.reshape(4, 4, k_strata)


def _ipf_step_3way(q: np.ndarray, p_ij: np.ndarray, p_js: np.ndarray, p_is: np.ndarray) -> np.ndarray:
    q_ij = q.sum(axis=-1, keepdims=True)
    q = np.where(q_ij > 0.0, q * (p_ij / np.where(q_ij > 0.0, q_ij, 1.0)), 0.0)
    q_js = q.sum(axis=-3, keepdims=True)
    q = np.where(q_js > 0.0, q * (p_js / np.where(q_js > 0.0, q_js, 1.0)), 0.0)
    q_is = q.sum(axis=-2, keepdims=True)
    q = np.where(q_is > 0.0, q * (p_is / np.where(q_is > 0.0, q_is, 1.0)), 0.0)
    return q


def fit_q_pair_3way(
    p: np.ndarray,
    tol: float = 1e-15,
    max_iter: int = 2000,
    exact_facial_lp: bool = True,
) -> np.ndarray:
    """Fit all-2-way MLE Q_pair on (..., 4, 4, K) tables via e-flat IPF + facial reduction."""
    orig_shape = p.shape
    k_strata = orig_shape[-1]
    p_flat = np.asarray(p, dtype=np.float64).reshape(-1, 4, 4, k_strata)
    batch = p_flat.shape[0]

    p_ij = p_flat.sum(axis=-1, keepdims=True)
    p_js = p_flat.sum(axis=-3, keepdims=True)
    p_is = p_flat.sum(axis=-2, keepdims=True)

    support = _frechet_support_3way(p_flat, p_ij, p_js, p_is, n_passes=8)
    q = np.where(support, 1.0, 0.0)
    q_sum = q.sum(axis=(-3, -2, -1), keepdims=True)
    q = np.where(q_sum > 0.0, q / np.where(q_sum > 0.0, q_sum, 1.0), 0.0)

    def _run_loop(q_arr: np.ndarray, act_idx: np.ndarray, n_iters: int) -> np.ndarray:
        active = act_idx.copy()
        for it in range(n_iters):
            if active.size == 0:
                break
            qa = q_arr[active]
            p_ij_a, p_js_a, p_is_a = p_ij[active], p_js[active], p_is[active]
            q1 = _ipf_step_3way(qa, p_ij_a, p_js_a, p_is_a)
            if it >= 15 and (it % 4 == 0):
                q2 = _ipf_step_3way(q1, p_ij_a, p_js_a, p_is_a)
                pos = (qa > 1e-300) & (q1 > 1e-300) & (q2 > 1e-300)
                u0 = np.where(pos, np.log(np.where(pos, qa, 1.0)), 0.0)
                u1 = np.where(pos, np.log(np.where(pos, q1, 1.0)), 0.0)
                u2 = np.where(pos, np.log(np.where(pos, q2, 1.0)), 0.0)
                r = np.where(pos, u1 - u0, 0.0)
                v = np.where(pos, (u2 - u1) - r, 0.0)
                v_n2 = np.sum(v * v, axis=(-3, -2, -1), keepdims=True)
                r_n2 = np.sum(r * r, axis=(-3, -2, -1), keepdims=True)
                alpha = np.clip(-np.sqrt(r_n2 / np.maximum(v_n2, 1e-300)), -12.0, -1.0)
                u_acc = u0 - 2.0 * alpha * r + (alpha * alpha) * v
                u_max = np.max(np.where(pos, u_acc, -1e30), axis=(-3, -2, -1), keepdims=True)
                u_shift = np.where(pos, u_acc - u_max, 0.0)
                u_min = np.min(np.where(pos, u_shift, 0.0), axis=(-3, -2, -1))
                q_acc = np.where(pos, np.exp(np.clip(u_shift, -700.0, 0.0)), 0.0)
                acc_sum = q_acc.sum(axis=(-3, -2, -1), keepdims=True)
                ok = (acc_sum[:, 0, 0, 0] > 0.0) & (u_min > -500.0) & np.all(np.isfinite(q_acc), axis=(-3, -2, -1))
                q_acc = np.where(acc_sum > 0.0, q_acc / np.where(acc_sum > 0.0, acc_sum, 1.0), 0.0)
                q_cand = _ipf_step_3way(np.where(ok[:, None, None, None], q_acc, q2), p_ij_a, p_js_a, p_is_a)
                err_c = np.maximum(
                    np.max(np.abs(q_cand.sum(axis=-1, keepdims=True) - p_ij_a), axis=(-3, -2, -1)),
                    np.maximum(
                        np.max(np.abs(q_cand.sum(axis=-3, keepdims=True) - p_js_a), axis=(-3, -2, -1)),
                        np.max(np.abs(q_cand.sum(axis=-2, keepdims=True) - p_is_a), axis=(-3, -2, -1)),
                    ),
                )
                err_2 = np.maximum(
                    np.max(np.abs(q2.sum(axis=-1, keepdims=True) - p_ij_a), axis=(-3, -2, -1)),
                    np.maximum(
                        np.max(np.abs(q2.sum(axis=-3, keepdims=True) - p_js_a), axis=(-3, -2, -1)),
                        np.max(np.abs(q2.sum(axis=-2, keepdims=True) - p_is_a), axis=(-3, -2, -1)),
                    ),
                )
                better = err_c <= err_2
                q_next = np.where(better[:, None, None, None], q_cand, q2)
                err = np.where(better, err_c, err_2)
            else:
                q_next = q1
                err = np.maximum(
                    np.max(np.abs(q_next.sum(axis=-1, keepdims=True) - p_ij_a), axis=(-3, -2, -1)),
                    np.maximum(
                        np.max(np.abs(q_next.sum(axis=-3, keepdims=True) - p_js_a), axis=(-3, -2, -1)),
                        np.max(np.abs(q_next.sum(axis=-2, keepdims=True) - p_is_a), axis=(-3, -2, -1)),
                    ),
                )
            q_arr[active] = q_next
            active = active[err > tol]
        return active

    first_pass = min(120, max_iter)
    remaining = _run_loop(q, np.arange(batch), first_pass)
    if exact_facial_lp and remaining.size > 0:
        for idx in remaining:
            new_supp = _lp_facial_reduce_3way(p_flat[idx], support[idx], q[idx])
            if not np.array_equal(new_supp, support[idx]):
                support[idx] = new_supp
                q_new = np.where(new_supp, 1.0, 0.0)
                s = q_new.sum()
                q[idx] = q_new / s if s > 0.0 else 0.0
        if max_iter > first_pass:
            _run_loop(q, remaining, max_iter - first_pass)
    elif remaining.size > 0 and max_iter > first_pass:
        _run_loop(q, remaining, max_iter - first_pass)

    q[q < 1e-300] = 0.0
    q_sum = q.sum(axis=(-3, -2, -1), keepdims=True)
    q = np.where(q_sum > 0.0, q / np.where(q_sum > 0.0, q_sum, 1.0), 0.0)
    return q.reshape(orig_shape)


def cmi_only_3way(tables: np.ndarray) -> np.ndarray:
    """Fast exact CMI = I(X_i; X_j | S) on (..., 4, 4, K) tables without running IPF."""
    arr = np.asarray(tables, dtype=np.float64)
    totals = arr.sum(axis=(-3, -2, -1), keepdims=True)
    p = np.where(totals > 0.0, arr / np.where(totals > 0.0, totals, 1.0), 0.0)
    p_is = p.sum(axis=-2)
    p_js = p.sum(axis=-3)
    p_s = p_is.sum(axis=-2)
    denom = np.where(p_s[..., None, None, :] > 0.0, p_s[..., None, None, :], 1.0)
    q_chain = np.where(
        p_s[..., None, None, :] > 0.0,
        (p_is[..., :, None, :] * p_js[..., None, :, :]) / denom,
        0.0,
    )
    return kl_div(p, q_chain)


def pythagorean_decompose_3way(
    tables: np.ndarray,
    tol: float = 1e-15,
    max_iter: int = 2000,
    exact_facial_lp: bool = True,
) -> dict[str, np.ndarray]:
    """Exact Pythagorean decomposition I(i; j | S) = Delta^(2)_{ij|S} + D_{3+}(i, j; S)
    for arbitrary K-stratum conditioning variable S (K=4 for |S|=1, K=16 for |S|=2).
    """
    arr = np.asarray(tables, dtype=np.float64)
    totals = arr.sum(axis=(-3, -2, -1), keepdims=True)
    p = np.where(totals > 0.0, arr / np.where(totals > 0.0, totals, 1.0), 0.0)

    p_ij = p.sum(axis=-1)
    p_is = p.sum(axis=-2)
    p_js = p.sum(axis=-3)
    p_i = p_ij.sum(axis=-1)
    p_j = p_ij.sum(axis=-2)
    p_s = p_is.sum(axis=-2)

    denom = np.where(p_s[..., None, None, :] > 0.0, p_s[..., None, None, :], 1.0)
    q_chain = np.where(
        p_s[..., None, None, :] > 0.0,
        (p_is[..., :, None, :] * p_js[..., None, :, :]) / denom,
        0.0,
    )
    q_pair = fit_q_pair_3way(p, tol=tol, max_iter=max_iter, exact_facial_lp=exact_facial_lp)

    mi_ij = np.sum(xlogy_safe(p_ij, p_i[..., :, None] * p_j[..., None, :]), axis=(-2, -1))
    cmi = kl_div(p, q_chain)
    delta2 = kl_div(q_pair, q_chain)
    d3_plus = kl_div(p, q_pair)
    pyth_res = np.abs(cmi - (delta2 + d3_plus))

    return {
        "mi_ij": mi_ij,
        "cmi": cmi,
        "delta2": delta2,
        "d3_plus": d3_plus,
        "pyth_res": pyth_res,
        "q_pair": q_pair,
        "q_chain": q_chain,
    }


def permute_within_s_tables(
    obs_tables: np.ndarray,
    n_perm: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Exact O(1)-in-N within-S stratified permutation for arbitrary (..., 4, 4, K) tables.

    Preserves N_iS, N_jS, and N_S identically for all K strata (K=4 or K=16).
    Returns C-contiguous float64 array of shape (n_perm, ..., 4, 4, K).
    """
    arr = np.rint(obs_tables).astype(np.int64)
    row_sums = np.swapaxes(arr.sum(axis=-2), -2, -1)  # (..., K, 4_i)
    col_sums = np.swapaxes(arr.sum(axis=-3), -2, -1)  # (..., K, 4_j)
    drawn = sample_4x4_fixed_margins(row_sums, col_sums, n_perm, rng)
    return np.ascontiguousarray(np.moveaxis(drawn, -3, -1))


# ===========================================================================
# 2. Two-Sample (2 x 4^3 = 128-Cell) Case-vs-Control Dual
# ===========================================================================

def count_twosample_triplet(
    y: np.ndarray,
    xi: np.ndarray,
    xj: np.ndarray,
    xk: np.ndarray,
) -> np.ndarray:
    """Count a 2x4x4x4 (128-cell) case-control triplet table for y in {0,1}."""
    idx = (
        (y.astype(np.int64) << 6)
        | (xi.astype(np.int64) << 4)
        | (xj.astype(np.int64) << 2)
        | xk.astype(np.int64)
    )
    return np.bincount(idx, minlength=128).reshape(2, 4, 4, 4).astype(np.float64)


def _frechet_support_2x4x4(p_flat: np.ndarray, p_ij: np.ndarray, p_yi: np.ndarray, p_yj: np.ndarray) -> np.ndarray:
    """Fréchet bound tightening on (B, 2, 4, 4) decoupled slice tables for Q_0."""
    hi = np.minimum(p_ij, np.minimum(p_yi, p_yj)).copy()
    lo = np.zeros_like(hi)
    for _ in range(6):
        l_ij = p_ij - (hi.sum(axis=-3, keepdims=True) - hi)
        l_yi = p_yi - (hi.sum(axis=-1, keepdims=True) - hi)
        l_yj = p_yj - (hi.sum(axis=-2, keepdims=True) - hi)
        lo = np.maximum(lo, np.maximum(l_ij, np.maximum(l_yi, l_yj)))
        u_ij = p_ij - (lo.sum(axis=-3, keepdims=True) - lo)
        u_yi = p_yi - (lo.sum(axis=-1, keepdims=True) - lo)
        u_yj = p_yj - (lo.sum(axis=-2, keepdims=True) - lo)
        hi = np.minimum(hi, np.minimum(u_ij, np.minimum(u_yi, u_yj)))
        hi = np.maximum(hi, 0.0)
    return (hi > 1e-15) | (p_flat > 0.0)


def _build_twosample_q0_matrix() -> np.ndarray:
    """Build exact 32x32 incidence matrix for a single decoupled 2x4x4 slice [ij][Yi][Yj]."""
    a_mat = np.zeros((32, 32), dtype=np.float64)
    row = 0
    # [ij]: 16 rows
    for a in range(4):
        for b in range(4):
            for y in range(2):
                a_mat[row, y * 16 + a * 4 + b] = 1.0
            row += 1
    # [Yi]: 8 rows
    for y in range(2):
        for a in range(4):
            for b in range(4):
                a_mat[row, y * 16 + a * 4 + b] = 1.0
            row += 1
    # [Yj]: 8 rows
    for y in range(2):
        for b in range(4):
            for a in range(4):
                a_mat[row, y * 16 + a * 4 + b] = 1.0
            row += 1
    return a_mat


_A_TWOSAMPLE_Q0 = _build_twosample_q0_matrix()


def _lp_facial_reduce_2x4x4(p_244: np.ndarray, supp_244: np.ndarray, q_curr: np.ndarray) -> np.ndarray:
    """Exact LP facial reduction for a single normalized 2x4x4 slice (catches Hall-cut faces)."""
    p = p_244.ravel()
    b_eq = _A_TWOSAMPLE_Q0 @ p
    supp_flat = supp_244.ravel().copy()
    suspects = np.where((p == 0.0) & supp_flat)[0]
    if suspects.size == 0:
        return supp_244
    order = np.argsort(q_curr.ravel()[suspects])
    suspects = suspects[order]
    proven_pos = p > 0.0
    bounds = [(0.0, 1.0) if supp_flat[e] else (0.0, 0.0) for e in range(32)]
    for e in suspects:
        if proven_pos[e]:
            continue
        c_obj = np.zeros(32, dtype=np.float64)
        c_obj[e] = -1.0
        res = linprog(c_obj, A_eq=_A_TWOSAMPLE_Q0, b_eq=b_eq, bounds=bounds, method="highs")
        if res.success:
            if (-res.fun) <= 1e-13:
                supp_flat[e] = False
                bounds[e] = (0.0, 0.0)
            elif res.x is not None:
                proven_pos |= res.x > 1e-12
    return supp_flat.reshape(2, 4, 4)


def fit_q0_twosample(
    p: np.ndarray,
    tol: float = 1e-15,
    max_iter: int = 1000,
    exact_facial_lp: bool = True,
) -> np.ndarray:
    """Fit null model Q_0 = P_hat_{[ijk][Yik][Yjk]} on (..., 2, 4, 4, 4) tables.

    Decouples EXACTLY across X_k in {0,1,2,3} into 4 independent 2x4x4 IPF problems,
    with scale-invariant per-slice normalization and optional exact LP facial reduction
    for rare Hall-cut capacitated-transportation boundary faces.
    """
    orig_shape = p.shape
    # Move k axis before (Y, i, j) => (..., 4_k, 2_Y, 4_i, 4_j) and flatten to (B*4, 2, 4, 4)
    p_kfirst = np.moveaxis(np.asarray(p, dtype=np.float64), -1, -4)
    flat_raw = p_kfirst.reshape(-1, 2, 4, 4)
    slice_mass = flat_raw.sum(axis=(-3, -2, -1), keepdims=True)
    # Normalize each populated slice to unit mass so Fréchet, tol, and LP thresholds are scale-invariant
    flat = np.where(slice_mass > 0.0, flat_raw / np.where(slice_mass > 0.0, slice_mass, 1.0), 0.0)

    p_ij = flat.sum(axis=-3, keepdims=True)  # (B', 1, 4, 4)
    p_yi = flat.sum(axis=-1, keepdims=True)  # (B', 2, 4, 1)
    p_yj = flat.sum(axis=-2, keepdims=True)  # (B', 2, 1, 4)

    support = _frechet_support_2x4x4(flat, p_ij, p_yi, p_yj)
    q = np.where(support, 1.0, 0.0)
    q_sum = q.sum(axis=(-3, -2, -1), keepdims=True)
    q = np.where(q_sum > 0.0, q / np.where(q_sum > 0.0, q_sum, 1.0), 0.0)

    def _run_q0_loop(q_arr: np.ndarray, act_idx: np.ndarray, n_iters: int) -> np.ndarray:
        active = act_idx.copy()
        for _ in range(n_iters):
            if active.size == 0:
                break
            qa = q_arr[active]
            p_ij_a, p_yi_a, p_yj_a = p_ij[active], p_yi[active], p_yj[active]
            q_ij = qa.sum(axis=-3, keepdims=True)
            qa = np.where(q_ij > 0.0, qa * (p_ij_a / np.where(q_ij > 0.0, q_ij, 1.0)), 0.0)
            q_yi = qa.sum(axis=-1, keepdims=True)
            qa = np.where(q_yi > 0.0, qa * (p_yi_a / np.where(q_yi > 0.0, q_yi, 1.0)), 0.0)
            q_yj = qa.sum(axis=-2, keepdims=True)
            qa = np.where(q_yj > 0.0, qa * (p_yj_a / np.where(q_yj > 0.0, q_yj, 1.0)), 0.0)
            q_arr[active] = qa

            err = np.maximum(
                np.max(np.abs(qa.sum(axis=-3, keepdims=True) - p_ij_a), axis=(-3, -2, -1)),
                np.maximum(
                    np.max(np.abs(qa.sum(axis=-1, keepdims=True) - p_yi_a), axis=(-3, -2, -1)),
                    np.max(np.abs(qa.sum(axis=-2, keepdims=True) - p_yj_a), axis=(-3, -2, -1)),
                ),
            )
            active = active[err > tol]
        return active

    init_active = np.where(slice_mass[:, 0, 0, 0] > 0.0)[0]
    first_pass = min(100, max_iter)
    remaining = _run_q0_loop(q, init_active, first_pass)
    if exact_facial_lp and remaining.size > 0:
        for idx in remaining:
            new_supp = _lp_facial_reduce_2x4x4(flat[idx], support[idx], q[idx])
            if not np.array_equal(new_supp, support[idx]):
                support[idx] = new_supp
                q_new = np.where(new_supp, 1.0, 0.0)
                s = q_new.sum()
                q[idx] = q_new / s if s > 0.0 else 0.0
        if max_iter > first_pass:
            _run_q0_loop(q, remaining, max_iter - first_pass)
    elif remaining.size > 0 and max_iter > first_pass:
        _run_q0_loop(q, remaining, max_iter - first_pass)

    q = q * slice_mass
    q[q < 1e-300] = 0.0
    out_kfirst = q.reshape(p_kfirst.shape)
    return np.ascontiguousarray(np.moveaxis(out_kfirst, -4, -1)).reshape(orig_shape)


def _build_twosample_q2_matrix() -> np.ndarray:
    """Build exact 160x128 incidence matrix for 4-marginal [ijk][Yij][Yik][Yjk] model."""
    a_mat = np.zeros((160, 128), dtype=np.float64)
    row = 0
    # [ijk]: 64 rows
    for a in range(4):
        for b in range(4):
            for c in range(4):
                for y in range(2):
                    a_mat[row, y * 64 + a * 16 + b * 4 + c] = 1.0
                row += 1
    # [Yij]: 32 rows
    for y in range(2):
        for a in range(4):
            for b in range(4):
                for c in range(4):
                    a_mat[row, y * 64 + a * 16 + b * 4 + c] = 1.0
                row += 1
    # [Yik]: 32 rows
    for y in range(2):
        for a in range(4):
            for c in range(4):
                for b in range(4):
                    a_mat[row, y * 64 + a * 16 + b * 4 + c] = 1.0
                row += 1
    # [Yjk]: 32 rows
    for y in range(2):
        for b in range(4):
            for c in range(4):
                for a in range(4):
                    a_mat[row, y * 64 + a * 16 + b * 4 + c] = 1.0
                row += 1
    return a_mat


_A_TWOSAMPLE_Q2 = _build_twosample_q2_matrix()


def _lp_facial_reduce_q2(p_2444: np.ndarray, supp_2444: np.ndarray, q_curr: np.ndarray) -> np.ndarray:
    """Exact LP facial reduction for a single 2x4x4x4 boundary table in Q_2."""
    p = p_2444.ravel()
    b_eq = _A_TWOSAMPLE_Q2 @ p
    supp_flat = supp_2444.ravel().copy()
    suspects = np.where((p == 0.0) & supp_flat)[0]
    if suspects.size == 0:
        return supp_2444
    order = np.argsort(q_curr.ravel()[suspects])
    suspects = suspects[order]
    proven_pos = p > 0.0
    bounds = [(0.0, 1.0) if supp_flat[e] else (0.0, 0.0) for e in range(128)]
    for e in suspects:
        if proven_pos[e]:
            continue
        c_obj = np.zeros(128, dtype=np.float64)
        c_obj[e] = -1.0
        res = linprog(c_obj, A_eq=_A_TWOSAMPLE_Q2, b_eq=b_eq, bounds=bounds, method="highs")
        if res.success:
            if (-res.fun) <= 1e-13:
                supp_flat[e] = False
                bounds[e] = (0.0, 0.0)
            elif res.x is not None:
                proven_pos |= res.x > 1e-12
    return supp_flat.reshape(2, 4, 4, 4)


def _ipf_step_q2(
    q: np.ndarray,
    p_ijk: np.ndarray,
    p_yij: np.ndarray,
    p_yik: np.ndarray,
    p_yjk: np.ndarray,
) -> np.ndarray:
    q_ijk = q.sum(axis=-4, keepdims=True)
    q = np.where(q_ijk > 0.0, q * (p_ijk / np.where(q_ijk > 0.0, q_ijk, 1.0)), 0.0)
    q_yij = q.sum(axis=-1, keepdims=True)
    q = np.where(q_yij > 0.0, q * (p_yij / np.where(q_yij > 0.0, q_yij, 1.0)), 0.0)
    q_yik = q.sum(axis=-2, keepdims=True)
    q = np.where(q_yik > 0.0, q * (p_yik / np.where(q_yik > 0.0, q_yik, 1.0)), 0.0)
    q_yjk = q.sum(axis=-3, keepdims=True)
    q = np.where(q_yjk > 0.0, q * (p_yjk / np.where(q_yjk > 0.0, q_yjk, 1.0)), 0.0)
    return q


def fit_q2_twosample(
    p: np.ndarray,
    tol: float = 1e-15,
    max_iter: int = 2000,
    exact_facial_lp: bool = True,
) -> np.ndarray:
    """Fit pairwise-modulated model Q_2 = P_hat_{[ijk][Yij][Yik][Yjk]} via e-flat IPF + facial reduction."""
    orig_shape = p.shape
    p_flat = np.asarray(p, dtype=np.float64).reshape(-1, 2, 4, 4, 4)
    batch = p_flat.shape[0]

    p_ijk = p_flat.sum(axis=-4, keepdims=True)
    p_yij = p_flat.sum(axis=-1, keepdims=True)
    p_yik = p_flat.sum(axis=-2, keepdims=True)
    p_yjk = p_flat.sum(axis=-3, keepdims=True)

    # Vectorized Fréchet bound pruning across all 4 marginals
    hi = np.minimum(np.minimum(p_ijk, p_yij), np.minimum(p_yik, p_yjk)).copy()
    lo = np.zeros_like(hi)
    for _ in range(8):
        l1 = p_ijk - (hi.sum(axis=-4, keepdims=True) - hi)
        l2 = p_yij - (hi.sum(axis=-1, keepdims=True) - hi)
        l3 = p_yik - (hi.sum(axis=-2, keepdims=True) - hi)
        l4 = p_yjk - (hi.sum(axis=-3, keepdims=True) - hi)
        lo = np.maximum(lo, np.maximum(np.maximum(l1, l2), np.maximum(l3, l4)))
        u1 = p_ijk - (lo.sum(axis=-4, keepdims=True) - lo)
        u2 = p_yij - (lo.sum(axis=-1, keepdims=True) - lo)
        u3 = p_yik - (lo.sum(axis=-2, keepdims=True) - lo)
        u4 = p_yjk - (lo.sum(axis=-3, keepdims=True) - lo)
        hi = np.minimum(hi, np.minimum(np.minimum(u1, u2), np.minimum(u3, u4)))
        hi = np.maximum(hi, 0.0)
    support = (hi > 1e-15) | (p_flat > 0.0)

    q = np.where(support, 1.0, 0.0)
    q_sum = q.sum(axis=(-4, -3, -2, -1), keepdims=True)
    q = np.where(q_sum > 0.0, q / np.where(q_sum > 0.0, q_sum, 1.0), 0.0)

    def _merr(qa, a1, a2, a3, a4):
        return np.maximum(
            np.maximum(
                np.max(np.abs(qa.sum(axis=-4, keepdims=True) - a1), axis=(-4, -3, -2, -1)),
                np.max(np.abs(qa.sum(axis=-1, keepdims=True) - a2), axis=(-4, -3, -2, -1)),
            ),
            np.maximum(
                np.max(np.abs(qa.sum(axis=-2, keepdims=True) - a3), axis=(-4, -3, -2, -1)),
                np.max(np.abs(qa.sum(axis=-3, keepdims=True) - a4), axis=(-4, -3, -2, -1)),
            ),
        )

    def _run_loop(q_arr: np.ndarray, act_idx: np.ndarray, n_iters: int) -> np.ndarray:
        active = act_idx.copy()
        for it in range(n_iters):
            if active.size == 0:
                break
            qa = q_arr[active]
            a1, a2, a3, a4 = p_ijk[active], p_yij[active], p_yik[active], p_yjk[active]
            q1 = _ipf_step_q2(qa, a1, a2, a3, a4)
            if it >= 15 and (it % 4 == 0):
                q2 = _ipf_step_q2(q1, a1, a2, a3, a4)
                pos = (qa > 1e-300) & (q1 > 1e-300) & (q2 > 1e-300)
                u0 = np.where(pos, np.log(np.where(pos, qa, 1.0)), 0.0)
                u1 = np.where(pos, np.log(np.where(pos, q1, 1.0)), 0.0)
                u2 = np.where(pos, np.log(np.where(pos, q2, 1.0)), 0.0)
                r = np.where(pos, u1 - u0, 0.0)
                v = np.where(pos, (u2 - u1) - r, 0.0)
                v_n2 = np.sum(v * v, axis=(-4, -3, -2, -1), keepdims=True)
                r_n2 = np.sum(r * r, axis=(-4, -3, -2, -1), keepdims=True)
                alpha = np.clip(-np.sqrt(r_n2 / np.maximum(v_n2, 1e-300)), -12.0, -1.0)
                u_acc = u0 - 2.0 * alpha * r + (alpha * alpha) * v
                u_max = np.max(np.where(pos, u_acc, -1e30), axis=(-4, -3, -2, -1), keepdims=True)
                u_shift = np.where(pos, u_acc - u_max, 0.0)
                u_min = np.min(np.where(pos, u_shift, 0.0), axis=(-4, -3, -2, -1))
                q_acc = np.where(pos, np.exp(np.clip(u_shift, -700.0, 0.0)), 0.0)
                acc_sum = q_acc.sum(axis=(-4, -3, -2, -1), keepdims=True)
                ok = (acc_sum[:, 0, 0, 0, 0] > 0.0) & (u_min > -500.0) & np.all(np.isfinite(q_acc), axis=(-4, -3, -2, -1))
                q_acc = np.where(acc_sum > 0.0, q_acc / np.where(acc_sum > 0.0, acc_sum, 1.0), 0.0)
                q_cand = _ipf_step_q2(np.where(ok[:, None, None, None, None], q_acc, q2), a1, a2, a3, a4)
                err_c = _merr(q_cand, a1, a2, a3, a4)
                err_2 = _merr(q2, a1, a2, a3, a4)
                better = err_c <= err_2
                q_next = np.where(better[:, None, None, None, None], q_cand, q2)
                err = np.where(better, err_c, err_2)
            else:
                q_next = q1
                err = _merr(q_next, a1, a2, a3, a4)
            q_arr[active] = q_next
            active = active[err > tol]
        return active

    first_pass = min(120, max_iter)
    remaining = _run_loop(q, np.arange(batch), first_pass)
    if exact_facial_lp and remaining.size > 0:
        for idx in remaining:
            new_supp = _lp_facial_reduce_q2(p_flat[idx], support[idx], q[idx])
            if not np.array_equal(new_supp, support[idx]):
                support[idx] = new_supp
                q_new = np.where(new_supp, 1.0, 0.0)
                s = q_new.sum()
                q[idx] = q_new / s if s > 0.0 else 0.0
        if max_iter > first_pass:
            _run_loop(q, remaining, max_iter - first_pass)
    elif remaining.size > 0 and max_iter > first_pass:
        _run_loop(q, remaining, max_iter - first_pass)

    q[q < 1e-300] = 0.0
    q_sum = q.sum(axis=(-4, -3, -2, -1), keepdims=True)
    q = np.where(q_sum > 0.0, q / np.where(q_sum > 0.0, q_sum, 1.0), 0.0)
    return q.reshape(orig_shape)


def twosample_pythagorean_decompose(
    tables_2444: np.ndarray,
    tol: float = 1e-15,
    max_iter: int = 2000,
    exact_facial_lp: bool = True,
) -> dict[str, np.ndarray]:
    """Exact Two-Sample (2 x 4^3) Pythagorean decomposition:
        D_KL(P || Q_0) = Delta^{(2)}_{Y; ij|k} + D_3^Y(i, j, k)
    """
    arr = np.asarray(tables_2444, dtype=np.float64)
    totals = arr.sum(axis=(-4, -3, -2, -1), keepdims=True)
    p = np.where(totals > 0.0, arr / np.where(totals > 0.0, totals, 1.0), 0.0)

    q0 = fit_q0_twosample(p, tol=tol, max_iter=max_iter, exact_facial_lp=exact_facial_lp)
    q2 = fit_q2_twosample(p, tol=tol, max_iter=max_iter, exact_facial_lp=exact_facial_lp)

    axes = (-4, -3, -2, -1)
    g_cond = kl_div(p, q0, axis=axes)
    delta2_y = kl_div(q2, q0, axis=axes)
    d3_y = kl_div(p, q2, axis=axes)
    pyth_res = np.abs(g_cond - (delta2_y + d3_y))

    return {
        "g_cond": g_cond,
        "delta2_y": delta2_y,
        "d3_y": d3_y,
        "pyth_res": pyth_res,
        "q0": q0,
        "q2": q2,
    }


def _cond_binomial_boot(n_ijk: np.ndarray, q_2444: np.ndarray, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """Conditional binomial parametric bootstrap preserving exact background N_ijk."""
    n_int = np.rint(n_ijk).astype(np.int64)
    q_tot = q_2444[0] + q_2444[1]
    p1 = np.where(q_tot > 0.0, np.clip(q_2444[1] / np.where(q_tot > 0.0, q_tot, 1.0), 0.0, 1.0), 0.0)
    # Vectorized binomial draw over (n_boot, 4, 4, 4)
    n1 = rng.binomial(n_int[None, :, :, :], p1[None, :, :, :], size=(n_boot, 4, 4, 4))
    n0 = n_int[None, :, :, :] - n1
    return np.ascontiguousarray(np.stack([n0, n1], axis=1).astype(np.float64))


def _jeffreys_smooth_table(tab_2444: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """Apply principled Jeffreys (Beta(alpha/2, alpha/2) scaled by marginal Y rate) smoothing
    strictly on populated (a,b,c) cells to prevent boundary separation in plug-in bootstrap nulls.
    """
    tot = float(tab_2444.sum())
    if tot <= 0.0 or alpha <= 0.0:
        return tab_2444.copy()
    p_y = tab_2444.sum(axis=(1, 2, 3)) / tot
    out = tab_2444.copy()
    pop = (tab_2444[0] + tab_2444[1]) > 0.0
    out[0, pop] += alpha * p_y[0]
    out[1, pop] += alpha * p_y[1]
    return out


def calibrate_twosample_triplet(
    tab_2444: np.ndarray,
    n_boot: int = 200,
    rng: np.random.Generator | None = None,
    boot_tol: float = 1e-10,
    boot_max_iter: int = 250,
    jeffreys_alpha: float = 0.5,
) -> dict[str, float]:
    """Calibrate Two-Sample G_cond, Delta^{(2)}_{Y;ij|k}, and D_3^Y via conditional-binomial bootstrap.

    Uses strictly exchangeable IPF settings between observed and bootstrap tables for p-values,
    Jeffreys smoothing strictly on the plug-in null generator (preventing sparse-cell separation
    collapse), and exact unsmoothed tol=1e-15 MLE for returned statistics and Pythagorean residual.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    if float(np.sum(tab_2444)) <= 0.0:
        return {
            "g_cond": 0.0,
            "delta2_y": 0.0,
            "d3_y": 0.0,
            "pyth_res": 0.0,
            "p_g_cond": 1.0,
            "p_delta2_y": 1.0,
            "p_d3_y": 1.0,
        }
    obs_exact = twosample_pythagorean_decompose(tab_2444, tol=1e-15, max_iter=2000, exact_facial_lp=True)
    obs_ex = twosample_pythagorean_decompose(tab_2444, tol=boot_tol, max_iter=boot_max_iter, exact_facial_lp=False)

    n_ijk = tab_2444[0] + tab_2444[1]
    if jeffreys_alpha > 0.0:
        tab_sm = _jeffreys_smooth_table(tab_2444, alpha=jeffreys_alpha)
        p_sm = tab_sm / float(tab_sm.sum())
        q0_gen = fit_q0_twosample(p_sm, tol=1e-12, max_iter=500)
        q2_gen = fit_q2_twosample(p_sm, tol=1e-12, max_iter=500, exact_facial_lp=False)
    else:
        q0_gen = obs_exact["q0"]
        q2_gen = obs_exact["q2"]

    # 1) Null H_0: Q_0 (no direct Y-modulated (i,j) edge) -> calibrates G_cond & Delta2_Y
    b0_tabs = _cond_binomial_boot(n_ijk, q0_gen, n_boot, rng)
    b0_dec = twosample_pythagorean_decompose(b0_tabs, tol=boot_tol, max_iter=boot_max_iter, exact_facial_lp=False)
    p_g_cond = float((1 + np.sum(b0_dec["g_cond"] >= obs_ex["g_cond"] - 1e-15)) / (n_boot + 1))
    p_delta2_y = float((1 + np.sum(b0_dec["delta2_y"] >= obs_ex["delta2_y"] - 1e-15)) / (n_boot + 1))

    # 2) Null H_0: Q_2 (no 3-body Y-(i,j,k) synergy) -> calibrates D_3^Y even when Delta2_Y > 0
    b2_tabs = _cond_binomial_boot(n_ijk, q2_gen, n_boot, rng)
    b2_dec = twosample_pythagorean_decompose(b2_tabs, tol=boot_tol, max_iter=boot_max_iter, exact_facial_lp=False)
    p_d3_y = float((1 + np.sum(b2_dec["d3_y"] >= obs_ex["d3_y"] - 1e-15)) / (n_boot + 1))

    return {
        "g_cond": float(obs_exact["g_cond"]),
        "delta2_y": float(obs_exact["delta2_y"]),
        "d3_y": float(obs_exact["d3_y"]),
        "pyth_res": float(obs_exact["pyth_res"]),
        "p_g_cond": p_g_cond,
        "p_delta2_y": p_delta2_y,
        "p_d3_y": p_d3_y,
    }


def twosample_unconditioned_2x4x4_g2(tab_2444: np.ndarray, tol: float = 1e-14, max_iter: int = 500) -> float:
    """Naive unconditioned 2-sample pairwise WEFT (marginalizing out X_k -> 2x4x4 IPF).

    Used as the Oracle-Fail comparator proving mediator/Simpson leakage when X_k is ignored!
    """
    tab_244 = np.asarray(tab_2444, dtype=np.float64).sum(axis=-1)  # (2, 4, 4)
    n_tot = float(tab_244.sum())
    if n_tot <= 0.0:
        return 0.0
    p = tab_244 / n_tot
    # Fit additive log-odds model [ij][Yi][Yj] via single-slice Q_0 solver (reshaped as 2x4x4x1)
    p_4d = p[..., None]
    q_add = fit_q0_twosample(p_4d, tol=tol, max_iter=max_iter)[..., 0]
    return float(kl_div(p, q_add, axis=(-3, -2, -1)))


# ===========================================================================
# 3. WEFT-Secant: Hidden K-State PWM Mixture vs. Irreducible 3-Body Synergy
# ===========================================================================

def flattening_singular_values(p_444: np.ndarray) -> dict[str, list[float]]:
    """Compute singular values of all three 4x16 mode-m tensor flattenings.

    By Segre secant / Kruskal geometry, any K=2 order-1 PWM mixture has algebraic
    rank <= 2 (sigma_3 = sigma_4 = 0). Note: binary XOR also has matrix rank 2,
    which is why non-negative rank-2 KL-NTF below is strictly stronger!
    """
    p = np.asarray(p_444, dtype=np.float64)
    s_tot = float(p.sum())
    if s_tot > 0.0:
        p = p / s_tot
    sv1 = np.linalg.svd(p.reshape(4, 16), compute_uv=False)
    sv2 = np.linalg.svd(np.transpose(p, (1, 0, 2)).reshape(4, 16), compute_uv=False)
    sv3 = np.linalg.svd(np.transpose(p, (2, 0, 1)).reshape(4, 16), compute_uv=False)
    max_s3 = float(max(sv1[2], sv2[2], sv3[2]))
    return {
        "mode1_sv": [float(x) for x in sv1],
        "mode2_sv": [float(x) for x in sv2],
        "mode3_sv": [float(x) for x in sv3],
        "max_sigma3": max_s3,
    }


def fit_ntf_kl(
    p_444: np.ndarray,
    rank: int = 2,
    n_restarts: int = 24,
    max_iter: int = 300,
    tol: float = 1e-11,
    rng: np.random.Generator | None = None,
) -> dict[str, object]:
    """Fit exact Rank-K Non-Negative Tensor Factorization (order-1 PWM mixture)
    minimizing D_KL(P || sum_{r=1}^K pi_r u_r (x) v_r (x) w_r) via vectorized
    multi-start latent-class EM.

    Args:
        p_444: probability or count table of shape (4, 4, 4).
        rank: mixture rank K (default 2).
        n_restarts: parallel random Dirichlet restarts (vectorized in NumPy).
        max_iter: max EM iterations per restart.
        tol: convergence tolerance on KL decrease.

    Returns:
        dict with 'kl_residual' (float), 'q_ntf' (4x4x4), 'pi', 'u', 'v', 'w'.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    p = np.asarray(p_444, dtype=np.float64)
    tot = float(p.sum())
    if tot <= 0.0:
        return {
            "kl_residual": 0.0,
            "q_ntf": np.zeros((4, 4, 4), dtype=np.float64),
            "pi": np.zeros(rank, dtype=np.float64),
            "u": np.full((rank, 4), 0.25, dtype=np.float64),
            "v": np.full((rank, 4), 0.25, dtype=np.float64),
            "w": np.full((rank, 4), 0.25, dtype=np.float64),
        }
    p = p / tot

    # Vectorized multi-start initialization: shape (R, K, 4) and pi (R, K)
    r_cnt = int(n_restarts)
    pi = rng.dirichlet(np.ones(rank), size=r_cnt)  # (R, K)
    u = rng.dirichlet(np.ones(4), size=(r_cnt, rank))  # (R, K, 4)
    v = rng.dirichlet(np.ones(4), size=(r_cnt, rank))  # (R, K, 4)
    w = rng.dirichlet(np.ones(4), size=(r_cnt, rank))  # (R, K, 4)

    # Seed restart 0 with deterministic marginal perturbation for reproducibility
    pi[0] = np.full(rank, 1.0 / rank)
    p_i = p.sum(axis=(1, 2))
    p_j = p.sum(axis=(0, 2))
    p_k = p.sum(axis=(0, 1))
    for k_idx in range(rank):
        jitter = 0.05 * (k_idx + 1)
        u[0, k_idx] = (p_i + jitter * np.roll(np.array([1.0, 0.2, 0.2, 0.2]), k_idx))
        u[0, k_idx] /= u[0, k_idx].sum()
        v[0, k_idx] = (p_j + jitter * np.roll(np.array([0.2, 1.0, 0.2, 0.2]), k_idx))
        v[0, k_idx] /= v[0, k_idx].sum()
        w[0, k_idx] = (p_k + jitter * np.roll(np.array([0.2, 0.2, 1.0, 0.2]), k_idx))
        w[0, k_idx] /= w[0, k_idx].sum()

    p_b = p[None, None, :, :, :]  # (1, 1, 4, 4, 4)
    prev_kl = np.full(r_cnt, np.inf)

    for it in range(max_iter):
        # Component tensors: comp[r, k, a, b, c] = pi[r,k] * u[r,k,a] * v[r,k,b] * w[r,k,c]
        comp = (
            pi[:, :, None, None, None]
            * u[:, :, :, None, None]
            * v[:, :, None, :, None]
            * w[:, :, None, None, :]
        )
        q_mix = comp.sum(axis=1)  # (R, 4, 4, 4)

        if (it % 10 == 0) or (it == max_iter - 1):
            kl_cur = kl_div(p[None, :, :, :], q_mix)
            if np.all(np.abs(prev_kl - kl_cur) < tol):
                break
            prev_kl = kl_cur

        # E-step: expected weighted count M[r, k, a, b, c] = P(a,b,c) * comp / q_mix
        denom = np.where(q_mix[:, None, :, :, :] > 0.0, q_mix[:, None, :, :, :], 1.0)
        m_post = np.where(q_mix[:, None, :, :, :] > 0.0, p_b * comp / denom, 0.0)

        # M-step: exact closed-form updates
        pi_new = m_post.sum(axis=(2, 3, 4))  # (R, K)
        pi_safe = np.where(pi_new > 1e-300, pi_new, 1.0)
        u = np.where(pi_new[:, :, None] > 1e-300, m_post.sum(axis=(3, 4)) / pi_safe[:, :, None], 0.25)
        v = np.where(pi_new[:, :, None] > 1e-300, m_post.sum(axis=(2, 4)) / pi_safe[:, :, None], 0.25)
        w = np.where(pi_new[:, :, None] > 1e-300, m_post.sum(axis=(2, 3)) / pi_safe[:, :, None], 0.25)
        pi = pi_new

    # Final exact evaluation across all restarts
    comp = (
        pi[:, :, None, None, None]
        * u[:, :, :, None, None]
        * v[:, :, None, :, None]
        * w[:, :, None, None, :]
    )
    q_mix = comp.sum(axis=1)
    kls = kl_div(p[None, :, :, :], q_mix)
    best = int(np.argmin(kls))

    return {
        "kl_residual": float(max(kls[best], 0.0)),
        "q_ntf": q_mix[best],
        "pi": pi[best],
        "u": u[best],
        "v": v[best],
        "w": w[best],
    }


def fit_ntf_kl_batch(
    tables_b444: np.ndarray,
    rank: int = 2,
    n_restarts: int = 12,
    max_iter: int = 200,
    tol: float = 1e-10,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Batched multi-start KL-NTF EM over (B, 4, 4, 4) tables. Returns min KL residual shape (B,)."""
    if rng is None:
        rng = np.random.default_rng(0)
    arr = np.asarray(tables_b444, dtype=np.float64)
    totals = arr.sum(axis=(-3, -2, -1), keepdims=True)
    p = np.where(totals > 0.0, arr / np.where(totals > 0.0, totals, 1.0), 0.0)
    b_cnt = p.shape[0]
    r_cnt = int(n_restarts)

    pi = rng.dirichlet(np.ones(rank), size=(b_cnt, r_cnt))          # (B, R, K)
    u = rng.dirichlet(np.ones(4), size=(b_cnt, r_cnt, rank))        # (B, R, K, 4)
    v = rng.dirichlet(np.ones(4), size=(b_cnt, r_cnt, rank))
    w = rng.dirichlet(np.ones(4), size=(b_cnt, r_cnt, rank))

    p_b = p[:, None, None, :, :, :]  # (B, 1, 1, 4, 4, 4)
    prev_kl = np.full((b_cnt, r_cnt), np.inf)

    for it in range(max_iter):
        comp = (
            pi[:, :, :, None, None, None]
            * u[:, :, :, :, None, None]
            * v[:, :, :, None, :, None]
            * w[:, :, :, None, None, :]
        )
        q_mix = comp.sum(axis=2)  # (B, R, 4, 4, 4)

        if (it % 15 == 0) or (it == max_iter - 1):
            kl_cur = kl_div(p[:, None, :, :, :], q_mix)
            if np.all(np.abs(prev_kl - kl_cur) < tol):
                break
            prev_kl = kl_cur

        q_exp = q_mix[:, :, None, :, :, :]
        denom = np.where(q_exp > 0.0, q_exp, 1.0)
        m_post = np.where(q_exp > 0.0, p_b * comp / denom, 0.0)

        pi_new = m_post.sum(axis=(3, 4, 5))  # (B, R, K)
        pi_safe = np.where(pi_new > 1e-300, pi_new, 1.0)
        u = np.where(pi_new[:, :, :, None] > 1e-300, m_post.sum(axis=(4, 5)) / pi_safe[:, :, :, None], 0.25)
        v = np.where(pi_new[:, :, :, None] > 1e-300, m_post.sum(axis=(3, 5)) / pi_safe[:, :, :, None], 0.25)
        w = np.where(pi_new[:, :, :, None] > 1e-300, m_post.sum(axis=(3, 4)) / pi_safe[:, :, :, None], 0.25)
        pi = pi_new

    comp = (
        pi[:, :, :, None, None, None]
        * u[:, :, :, :, None, None]
        * v[:, :, :, None, :, None]
        * w[:, :, :, None, None, :]
    )
    q_mix = comp.sum(axis=2)
    kls = kl_div(p[:, None, :, :, :], q_mix)
    return np.maximum(np.min(kls, axis=1), 0.0)


def calibrate_weft_secant(
    obs_tab_444: np.ndarray,
    rank: int = 2,
    n_boot: int = 100,
    n_restarts_obs: int = 24,
    n_restarts_boot: int = 12,
    rng: np.random.Generator | None = None,
) -> dict[str, float]:
    """WEFT-Secant test: H_0: P_ijk is a Rank-K order-1 PWM mixture vs. non-rank-K (D_3 not explained by K-state mixture).

    Uses parametric multinomial bootstrap from fitted Q_NTF (with identical multi-start EM
    settings on observed and bootstrap tables for strict exchangeability!).
    """
    if rng is None:
        rng = np.random.default_rng(0)
    n_seq = int(np.rint(obs_tab_444.sum()))
    sv = flattening_singular_values(obs_tab_444)
    if n_seq <= 0:
        return {
            "ntf_kl_residual": 0.0,
            "p_secant": 1.0,
            "max_sigma3": sv["max_sigma3"],
            "boot_kl_q95": 0.0,
        }

    # High-precision fit for Q_NTF null model
    fit_hi = fit_ntf_kl(obs_tab_444, rank=rank, n_restarts=n_restarts_obs, max_iter=300, rng=rng)
    # Strictly exchangeable observed + bootstrap KL residuals computed in ONE batched call!
    q_flat = np.maximum(np.asarray(fit_hi["q_ntf"]).ravel(), 0.0)
    q_flat /= q_flat.sum()
    boot_tabs = rng.multinomial(n_seq, q_flat, size=n_boot).reshape(n_boot, 4, 4, 4).astype(np.float64)
    all_tabs = np.concatenate([obs_tab_444[None, :, :, :], boot_tabs], axis=0)
    all_kls = fit_ntf_kl_batch(all_tabs, rank=rank, n_restarts=n_restarts_boot, max_iter=200, rng=rng)
    obs_kl_ex = float(all_kls[0])
    boot_kls = all_kls[1:]

    p_secant = float((1 + np.sum(boot_kls >= obs_kl_ex - 1e-12)) / (n_boot + 1))
    return {
        "ntf_kl_residual": float(fit_hi["kl_residual"]),
        "p_secant": p_secant,
        "max_sigma3": sv["max_sigma3"],
        "boot_kl_q95": float(np.quantile(boot_kls, 0.95)),
    }


def calibrate_weft_secant_excess(
    obs_tab_444: np.ndarray,
    rank: int = 2,
    n_boot: int = 100,
    n_restarts_obs: int = 24,
    n_restarts_boot: int = 8,
    rng: np.random.Generator | None = None,
) -> dict[str, object]:
    """Pairwise-baselined WEFT-Secant Excess Intersection-Union Test (v0.4).

    Defines the pairwise-baselined secant excess:
        Delta_secant^(K)(P) = D_secant^(K)(P) - D_secant^(K)(Q_pair)

    Geometric properties across all 4 regimes:
      1. Pure pairwise rank-4 stem (D_3 = 0): P = Q_pair => Delta_secant = 0 identically!
         (Fixes raw D_secant^(2)(P) false rejections on 4-state WC stems!)
      2. Hidden K=2 PWM mixture (D_3 > 0): in population (N -> inf), D_secant^(2)(P) = 0
         <= D_secant^(2)(Q_pair) => population Delta_secant <= 0 (finite-sample 27-df projection
         adds +O(27/(2N)), which is why p_secant_mix2 in p_iut is essential!).
      3. Pure 3-body synergy with zero pairwise marginals (D_3 > 0 and I(i;j)=I(i;k)=I(j;k)=0):
         Q_pair is rank-1 => D_secant^(2)(Q_pair) = 0 < D_secant^(2)(P) => Delta_secant > 0!
         (Note: Delta^(2) = 0 alone does NOT imply Q_pair is rank-1 if I(i;k) > 0 or I(j;k) > 0.)
      4. Mixed rank-4 stem + 3-body base triple (e.g., tRNA 13-22-46):
         D_3 > 0 AND D_secant^(2)(P) > D_secant^(2)(Q_pair) => Delta_secant > 0!

    Intersection-Union Calibration:
      - p_pair : parametric Q_pair bootstrap for H_0^pair (D_3 = 0, testing D_3 AND Delta_secant)
      - p_mix2 : parametric Q_NTF2 bootstrap for H_0^mix2 (K=2 order-1 mixture, testing D_secant^(2))
      - p_iut  = max(p_d3_pair, p_secant_mix2)  (valid level-alpha IUT rejecting ONLY when
                 BOTH pairwise-only AND hidden K=2 mixture nulls are rejected! Note that
                 Delta_secant is reported as an excess diagnostic and does not enter p_iut;
                 the rank-4 WC-stem fix is driven by the p_d3_pair gate inside p_iut.
                 Rejection implies "D_3 > 0 and not explained by a K=2 order-1 mixture",
                 NOT exclusion of K >= 3 latent mixtures.)
    """
    if rng is None:
        rng = np.random.default_rng(0)
    tot = float(np.sum(obs_tab_444))
    n_seq = int(np.rint(tot))
    if n_seq <= 0:
        return {
            "d3": 0.0,
            "ntf_kl_p": 0.0,
            "ntf_kl_qpair": 0.0,
            "delta_secant": 0.0,
            "p_d3_pair": 1.0,
            "p_delta_secant_pair": 1.0,
            "p_secant_mix2": 1.0,
            "p_iut": 1.0,
            "verdict": "empty_table",
        }

    # Import here to avoid circular import at module load time
    from weft_skeleton import pythagorean_decompose

    obs_dec = pythagorean_decompose(obs_tab_444, tol=1e-15, max_iter=2000, exact_facial_lp=True)
    obs_ex = pythagorean_decompose(obs_tab_444, tol=1e-11, max_iter=400, exact_facial_lp=False)
    q_pair = np.maximum(obs_dec["q_pair"], 0.0)
    q_pair_sum = float(q_pair.sum())
    if q_pair_sum > 0.0:
        q_pair = q_pair / q_pair_sum

    # High-precision NTF fits for point estimates & Q_NTF2 bootstrap generator.
    # Use paired Common Random Numbers (CRN) so fit_p and fit_qp share identical starts
    # (eliminating local-optimum EM mismatch when P == Q_pair on boundary faces!).
    crn_hi = int(rng.integers(0, 2**63))
    fit_p = fit_ntf_kl(obs_tab_444, rank=rank, n_restarts=n_restarts_obs, max_iter=300, rng=np.random.default_rng(crn_hi))
    fit_qp = fit_ntf_kl(q_pair, rank=rank, n_restarts=n_restarts_obs, max_iter=300, rng=np.random.default_rng(crn_hi))
    ntf_kl_p = float(fit_p["kl_residual"])
    ntf_kl_qp = float(fit_qp["kl_residual"])
    delta_secant_hi = ntf_kl_p - ntf_kl_qp

    # 1) Parametric Q_pair bootstrap: calibrates D_3 AND Delta_secant under H_0^pair (P = Q_pair)
    qp_flat = q_pair.ravel()
    boot_pair = rng.multinomial(n_seq, qp_flat, size=n_boot).reshape(n_boot, 4, 4, 4).astype(np.float64)
    bd_pair = pythagorean_decompose(boot_pair, tol=1e-11, max_iter=400, exact_facial_lp=False)
    p_d3_pair = float((1 + np.sum(bd_pair["d3"] >= float(obs_ex["d3"]) - 1e-15)) / (n_boot + 1))

    # Compute strictly exchangeable paired-CRN Delta_secant = NTF(P) - NTF(Q_pair(P)) on [obs, boot_pair]:
    # each replicate b in 0..n_boot gets i.i.d. random starts shared between P_b and Q_pair(P_b).
    all_p_pair = np.concatenate([obs_tab_444[None, :, :, :], boot_pair], axis=0)
    all_qp_pair = np.concatenate([obs_ex["q_pair"][None, :, :, :], bd_pair["q_pair"]], axis=0)
    crn_boot = int(rng.integers(0, 2**63))
    kl_p_pair = fit_ntf_kl_batch(
        all_p_pair, rank=rank, n_restarts=n_restarts_boot, max_iter=180, rng=np.random.default_rng(crn_boot)
    )
    kl_qp_pair = fit_ntf_kl_batch(
        all_qp_pair, rank=rank, n_restarts=n_restarts_boot, max_iter=180, rng=np.random.default_rng(crn_boot)
    )
    dsec_pair_all = kl_p_pair - kl_qp_pair
    p_dsec_pair = float((1 + np.sum(dsec_pair_all[1:] >= dsec_pair_all[0] - 1e-12)) / (n_boot + 1))

    # 2) Parametric Q_NTF2 bootstrap: calibrates D_secant^(K)(P) under H_0^mix2 (hidden K-state mixture)
    qntf_flat = np.maximum(np.asarray(fit_p["q_ntf"]).ravel(), 0.0)
    qntf_flat /= max(float(qntf_flat.sum()), 1e-300)
    boot_mix = rng.multinomial(n_seq, qntf_flat, size=n_boot).reshape(n_boot, 4, 4, 4).astype(np.float64)
    all_mix = np.concatenate([obs_tab_444[None, :, :, :], boot_mix], axis=0)
    kl_mix_all = fit_ntf_kl_batch(all_mix, rank=rank, n_restarts=n_restarts_boot, max_iter=180, rng=rng)
    p_secant_mix2 = float((1 + np.sum(kl_mix_all[1:] >= kl_mix_all[0] - 1e-12)) / (n_boot + 1))

    # Valid Intersection-Union Test p-value: must reject BOTH H_0^pair (D_3=0) AND H_0^mix2 (K=2 mixture)
    p_iut = max(p_d3_pair, p_secant_mix2)
    if p_d3_pair > 0.05:
        verdict = "pairwise_only_no_d3" if ntf_kl_qp > 0.01 else "null_no_d3"
    elif p_secant_mix2 > 0.05:
        verdict = "explained_by_K2_mixture"
    elif p_dsec_pair <= 0.05 and delta_secant_hi > 0.0:
        verdict = "d3_not_K2_mixture_excess"
    elif ntf_kl_qp > 0.01:
        verdict = "d3_not_K2_mixture_on_rank4_stem"
    else:
        verdict = "d3_not_K2_mixture_iut"

    return {
        "d3": float(obs_dec["d3"]),
        "ntf_kl_p": ntf_kl_p,
        "ntf_kl_qpair": ntf_kl_qp,
        "delta_secant": float(delta_secant_hi),
        "p_d3_pair": p_d3_pair,
        "p_delta_secant_pair": p_dsec_pair,
        "p_secant_mix2": p_secant_mix2,
        "p_iut": float(p_iut),
        "verdict": verdict,
    }
