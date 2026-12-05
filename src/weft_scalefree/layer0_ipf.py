"""Layer-0 Discrete Amari I-Projection & Exact Pythagorean KL Engine (`WEFT v1` / Track 01).

Implements:
  - Batched `4x4x4` and generalized `(4, 4, K)` (`K=4` for `|S|=1`, `K=16` for `|S|=2`)
    e-flat IPF with vectorized Fréchet facial pruning, log-space SQUAREM acceleration,
    and exact HiGHS LP facial reduction (`Q_pair`).
  - Closed-form conditional independence MLE `Q_chain` and exact Pythagorean CMI
    decomposition: `I(X_i; X_j | S) = Delta^{(2)}_{ij|S} + D_3(i, j; S)`.
  - Exact `O(1)`-in-N fixed-margin stratified permutation samplers via sequential
    multivariate hypergeometric draws.
  - Two-sample (`2 x 4^3 = 128-cell`) case-vs-control dual:
    `D_KL(P || Q_0) = Delta^{(2)}_{Y; ij|k} + D_3^Y(i, j, k)`.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linprog

EPS = 1e-300

_MARG_MATRIX_CACHE: dict[int, np.ndarray] = {}


def _get_3way_marginal_matrix(k_strata: int) -> np.ndarray:
    """Build exact (16 + 8*K) x (16*K) marginal incidence matrix for (4, 4, K) tables."""
    if k_strata in _MARG_MATRIX_CACHE:
        return _MARG_MATRIX_CACHE[k_strata]
    n_vars = 16 * k_strata
    n_rows = 16 + 8 * k_strata
    a_mat = np.zeros((n_rows, n_vars), dtype=np.float64)
    row = 0
    for a in range(4):
        for b in range(4):
            for s in range(k_strata):
                a_mat[row, a * (4 * k_strata) + b * k_strata + s] = 1.0
            row += 1
    for b in range(4):
        for s in range(k_strata):
            for a in range(4):
                a_mat[row, a * (4 * k_strata) + b * k_strata + s] = 1.0
            row += 1
    for a in range(4):
        for s in range(k_strata):
            for b in range(4):
                a_mat[row, a * (4 * k_strata) + b * k_strata + s] = 1.0
            row += 1
    _MARG_MATRIX_CACHE[k_strata] = a_mat
    return a_mat


def _build_twosample_q0_matrix() -> np.ndarray:
    """Build exact 32x32 incidence matrix for a decoupled 2x4x4 slice [ij][Yi][Yj]."""
    a_mat = np.zeros((32, 32), dtype=np.float64)
    row = 0
    for a in range(4):
        for b in range(4):
            for y in range(2):
                a_mat[row, y * 16 + a * 4 + b] = 1.0
            row += 1
    for y in range(2):
        for a in range(4):
            for b in range(4):
                a_mat[row, y * 16 + a * 4 + b] = 1.0
            row += 1
    for y in range(2):
        for b in range(4):
            for a in range(4):
                a_mat[row, y * 16 + a * 4 + b] = 1.0
            row += 1
    return a_mat


def _build_twosample_q2_matrix() -> np.ndarray:
    """Build exact 160x128 incidence matrix for 4-marginal [ijk][Yij][Yik][Yjk] model."""
    a_mat = np.zeros((160, 128), dtype=np.float64)
    row = 0
    for a in range(4):
        for b in range(4):
            for c in range(4):
                for y in range(2):
                    a_mat[row, y * 64 + a * 16 + b * 4 + c] = 1.0
                row += 1
    for y in range(2):
        for a in range(4):
            for b in range(4):
                for c in range(4):
                    a_mat[row, y * 64 + a * 16 + b * 4 + c] = 1.0
                row += 1
    for y in range(2):
        for a in range(4):
            for c in range(4):
                for b in range(4):
                    a_mat[row, y * 64 + a * 16 + b * 4 + c] = 1.0
                row += 1
    for y in range(2):
        for b in range(4):
            for c in range(4):
                for a in range(4):
                    a_mat[row, y * 64 + a * 16 + b * 4 + c] = 1.0
                row += 1
    return a_mat


_A_MARG = _get_3way_marginal_matrix(4)
_A_TWOSAMPLE_Q0 = _build_twosample_q0_matrix()
_A_TWOSAMPLE_Q2 = _build_twosample_q2_matrix()


def _lp_facial_reduce_with_matrix(
    p_tab: np.ndarray,
    supp_tab: np.ndarray,
    q_curr: np.ndarray,
    a_mat: np.ndarray,
) -> np.ndarray:
    """Exact LP facial reduction (Fienberg & Rinaldo 2012) for a single boundary table."""
    orig_shape = p_tab.shape
    p = p_tab.ravel()
    b_eq = a_mat @ p
    supp_flat = supp_tab.ravel().copy()
    suspects = np.where((p == 0.0) & supp_flat)[0]
    if suspects.size == 0:
        return supp_tab
    suspects = suspects[np.argsort(q_curr.ravel()[suspects])]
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
    return supp_flat.reshape(orig_shape)


def xlogy_safe(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Compute p * log(p / q) safely with 0 * log(0 / q) = 0."""
    p_b, q_b = np.broadcast_arrays(np.asarray(p, dtype=np.float64), np.asarray(q, dtype=np.float64))
    out = np.zeros_like(p_b, dtype=np.float64)
    mask = p_b > 0.0
    out[mask] = p_b[mask] * np.log(p_b[mask] / np.maximum(q_b[mask], EPS))
    return out


def kl_div(p: np.ndarray, q: np.ndarray, axis=(-3, -2, -1)) -> np.ndarray:
    """KL divergence D_KL(p || q) in nats over trailing axes."""
    return np.sum(xlogy_safe(p, q), axis=axis)


def count_triplet_table(xi: np.ndarray, xj: np.ndarray, xk: np.ndarray) -> np.ndarray:
    """Count a single 4x4x4 triplet table from integer arrays in {0, 1, 2, 3}."""
    idx = (xi.astype(np.int64) << 4) | (xj.astype(np.int64) << 2) | xk.astype(np.int64)
    return np.bincount(idx, minlength=64).reshape(4, 4, 4).astype(np.float64)


def count_all_triplets(seqs: np.ndarray) -> tuple[np.ndarray, list[tuple[int, int, int]]]:
    """Count all L*(L-1)*(L-2)/2 ordered triplets (i, j | k) with i < j, k != i, j."""
    _, length = seqs.shape
    s = seqs.astype(np.int64)
    tables = []
    triplets = []
    for i in range(length):
        si = s[:, i] << 4
        for j in range(i + 1, length):
            sij = si | (s[:, j] << 2)
            for k in range(length):
                if k == i or k == j:
                    continue
                idx = sij | s[:, k]
                tables.append(np.bincount(idx, minlength=64).reshape(4, 4, 4))
                triplets.append((i, j, k))
    return np.asarray(tables, dtype=np.float64), triplets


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


def count_twosample_triplet(
    y: np.ndarray,
    xi: np.ndarray,
    xj: np.ndarray,
    xk: np.ndarray,
) -> np.ndarray:
    """Count a 2x4x4x4 (128-cell) case-control triplet table for y in {0, 1}."""
    idx = (
        (y.astype(np.int64) << 6)
        | (xi.astype(np.int64) << 4)
        | (xj.astype(np.int64) << 2)
        | xk.astype(np.int64)
    )
    return np.bincount(idx, minlength=128).reshape(2, 4, 4, 4).astype(np.float64)


def stratum_diagnostics(table_4_4_k: np.ndarray) -> dict[str, float]:
    """Compute mandatory sparsity & effective-stratum diagnostics for a (4, 4, K) table."""
    tab = np.asarray(table_4_4_k, dtype=np.float64)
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

    n_s = tab.sum(axis=(0, 1))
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


def _ipf_step_3way(q: np.ndarray, p_ij: np.ndarray, p_js: np.ndarray, p_is: np.ndarray) -> np.ndarray:
    """One full 3-marginal IPF cycle on shape (..., 4, 4, K)."""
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
    frechet_passes: int = 8,
) -> np.ndarray:
    """Fit all-2-way MLE Q_pair on (..., 4, 4, K) tables via e-flat IPF + SQUAREM + facial LP."""
    orig_shape = p.shape
    k_strata = orig_shape[-1]
    p_flat = np.asarray(p, dtype=np.float64).reshape(-1, 4, 4, k_strata)
    batch = p_flat.shape[0]

    p_ij = p_flat.sum(axis=-1, keepdims=True)
    p_js = p_flat.sum(axis=-3, keepdims=True)
    p_is = p_flat.sum(axis=-2, keepdims=True)

    support = _frechet_support_3way(p_flat, p_ij, p_js, p_is, n_passes=frechet_passes)
    q = np.where(support, 1.0, 0.0)
    q_sum = q.sum(axis=(-3, -2, -1), keepdims=True)
    q = np.where(q_sum > 0.0, q / np.where(q_sum > 0.0, q_sum, 1.0), 0.0)

    def _merr(qa: np.ndarray, a_ij: np.ndarray, a_js: np.ndarray, a_is: np.ndarray) -> np.ndarray:
        return np.maximum(
            np.max(np.abs(qa.sum(axis=-1, keepdims=True) - a_ij), axis=(-3, -2, -1)),
            np.maximum(
                np.max(np.abs(qa.sum(axis=-3, keepdims=True) - a_js), axis=(-3, -2, -1)),
                np.max(np.abs(qa.sum(axis=-2, keepdims=True) - a_is), axis=(-3, -2, -1)),
            ),
        )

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
                r_norm2 = np.sum(r * r, axis=(-3, -2, -1), keepdims=True)
                alpha = np.clip(-np.sqrt(r_norm2 / np.maximum(v_n2, 1e-300)), -12.0, -1.0)
                u_acc = u0 - 2.0 * alpha * r + (alpha * alpha) * v
                u_max = np.max(np.where(pos, u_acc, -1e30), axis=(-3, -2, -1), keepdims=True)
                u_shift = np.where(pos, u_acc - u_max, 0.0)
                u_min = np.min(np.where(pos, u_shift, 0.0), axis=(-3, -2, -1))
                q_acc = np.where(pos, np.exp(np.clip(u_shift, -700.0, 0.0)), 0.0)
                acc_sum = q_acc.sum(axis=(-3, -2, -1), keepdims=True)
                ok = (
                    (acc_sum[:, 0, 0, 0] > 0.0)
                    & (u_min > -500.0)
                    & np.all(np.isfinite(q_acc), axis=(-3, -2, -1))
                )
                q_acc = np.where(acc_sum > 0.0, q_acc / np.where(acc_sum > 0.0, acc_sum, 1.0), 0.0)
                q_cand = _ipf_step_3way(np.where(ok[:, None, None, None], q_acc, q2), p_ij_a, p_js_a, p_is_a)
                err_c = _merr(q_cand, p_ij_a, p_js_a, p_is_a)
                err_2 = _merr(q2, p_ij_a, p_js_a, p_is_a)
                better = err_c <= err_2
                q_next = np.where(better[:, None, None, None], q_cand, q2)
                err = np.where(better, err_c, err_2)
            else:
                q_next = q1
                err = _merr(q_next, p_ij_a, p_js_a, p_is_a)
            q_arr[active] = q_next
            active = active[err > tol]
        return active

    first_pass = min(120, max_iter)
    remaining = _run_loop(q, np.arange(batch), first_pass)
    if exact_facial_lp and remaining.size > 0:
        a_mat = _get_3way_marginal_matrix(k_strata)
        for idx in remaining:
            new_supp = _lp_facial_reduce_with_matrix(p_flat[idx], support[idx], q[idx], a_mat)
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


def fit_q_pair_ipf(
    p: np.ndarray,
    tol: float = 1e-15,
    max_iter: int = 2000,
    exact_facial_lp: bool = True,
) -> np.ndarray:
    """Compute all-2-way pairwise Potts MLE Q_pair on (..., 4, 4, 4) tables."""
    return fit_q_pair_3way(
        p, tol=tol, max_iter=max_iter, exact_facial_lp=exact_facial_lp, frechet_passes=6
    )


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
        (p_is[..., :, None, :] * p_jk_or_js(p_js)) / denom,
        0.0,
    )
    return kl_div(p, q_chain)


def p_jk_or_js(p_js: np.ndarray) -> np.ndarray:
    return p_js[..., None, :, :]


def cmi_only(tables: np.ndarray) -> np.ndarray:
    """Fast exact CMI = D_KL(P || Q_chain) without running IPF, for (..., 4, 4, 4) tables."""
    return cmi_only_3way(tables)


def pythagorean_decompose(
    tables: np.ndarray,
    tol: float = 1e-15,
    max_iter: int = 2000,
    exact_facial_lp: bool = True,
) -> dict[str, np.ndarray]:
    """Exact Pythagorean CMI & multi-information decomposition on (..., 4, 4, 4) tables."""
    arr = np.asarray(tables, dtype=np.float64)
    totals = arr.sum(axis=(-3, -2, -1), keepdims=True)
    p = np.where(totals > 0.0, arr / np.where(totals > 0.0, totals, 1.0), 0.0)

    p_ij = p.sum(axis=-1)
    p_ik = p.sum(axis=-2)
    p_jk = p.sum(axis=-3)

    p_i = p_ij.sum(axis=-1)
    p_j = p_ij.sum(axis=-2)
    p_k = p_ik.sum(axis=-2)

    denom = np.where(p_k[..., None, None, :] > 0.0, p_k[..., None, None, :], 1.0)
    q_chain = np.where(
        p_k[..., None, None, :] > 0.0,
        (p_ik[..., :, None, :] * p_jk[..., None, :, :]) / denom,
        0.0,
    )

    q_pair = fit_q_pair_ipf(p, tol=tol, max_iter=max_iter, exact_facial_lp=exact_facial_lp)

    mi_ij = np.sum(xlogy_safe(p_ij, p_i[..., :, None] * p_j[..., None, :]), axis=(-2, -1))
    mi_ik = np.sum(xlogy_safe(p_ik, p_i[..., :, None] * p_k[..., None, :]), axis=(-2, -1))
    mi_jk = np.sum(xlogy_safe(p_jk, p_j[..., :, None] * p_k[..., None, :]), axis=(-2, -1))

    cmi = kl_div(p, q_chain)
    delta2 = kl_div(q_pair, q_chain)
    d3 = kl_div(p, q_pair)

    p_ind = p_i[..., :, None, None] * p_j[..., None, :, None] * p_k[..., None, None, :]
    multi_info = kl_div(p, p_ind)

    pyth_res = np.abs(cmi - (delta2 + d3))
    multi_res = np.abs(multi_info - (mi_ik + mi_jk + delta2 + d3))

    return {
        "mi_ij": mi_ij,
        "mi_ik": mi_ik,
        "mi_jk": mi_jk,
        "cmi": cmi,
        "delta2": delta2,
        "d3": d3,
        "multi_info": multi_info,
        "pyth_res": pyth_res,
        "multi_res": multi_res,
        "q_pair": q_pair,
        "q_chain": q_chain,
    }


def pythagorean_decompose_3way(
    tables: np.ndarray,
    tol: float = 1e-15,
    max_iter: int = 2000,
    exact_facial_lp: bool = True,
) -> dict[str, np.ndarray]:
    """Exact Pythagorean decomposition I(i; j | S) = Delta^(2)_{ij|S} + D_{3+}(i, j; S)
    for arbitrary K-stratum conditioning variable S (K=4 or K=16).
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


def _safe_hypergeom(
    ngood: np.ndarray,
    nbad: np.ndarray,
    nsample: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Vectorized exact hypergeometric draw handling zero boundaries safely."""
    ng = np.asarray(ngood, dtype=np.int64)
    nb = np.asarray(nbad, dtype=np.int64)
    ns = np.asarray(nsample, dtype=np.int64)
    shape = np.broadcast_shapes(ng.shape, nb.shape, ns.shape)
    ng = np.broadcast_to(ng, shape)
    nb = np.broadcast_to(nb, shape)
    ns = np.broadcast_to(ns, shape)

    out = np.zeros(shape, dtype=np.int64)
    det_all = (nb == 0) & (ns > 0)
    out[det_all] = ns[det_all]
    stoch = (ng > 0) & (nb > 0) & (ns > 0) & (ns < (ng + nb))
    if np.any(stoch):
        out[stoch] = rng.hypergeometric(ng[stoch], nb[stoch], ns[stoch])
    det_full = (ng > 0) & (nb > 0) & (ns == (ng + nb))
    out[det_full] = ng[det_full]
    return out


def sample_4x4_fixed_margins(
    row_sums: np.ndarray,
    col_sums: np.ndarray,
    n_perm: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Exact uniform permutation draw of 4x4 tables with fixed margins (O(1) in N)."""
    r = np.asarray(row_sums, dtype=np.int64)
    c = np.asarray(col_sums, dtype=np.int64)
    lead_shape = r.shape[:-1]
    batch_shape = (n_perm,) + lead_shape

    out = np.zeros(batch_shape + (4, 4), dtype=np.int64)
    rem_c = np.broadcast_to(c, batch_shape + (4,)).copy()

    for row in range(3):
        rem_r = np.broadcast_to(r[..., row], batch_shape).copy()
        for col in range(3):
            ng = rem_c[..., col]
            nb = np.sum(rem_c[..., col + 1:], axis=-1)
            x = _safe_hypergeom(ng, nb, rem_r, rng)
            out[..., row, col] = x
            rem_c[..., col] -= x
            rem_r -= x
        out[..., row, 3] = rem_r
        rem_c[..., 3] -= rem_r
    out[..., 3, :] = rem_c
    return out.astype(np.float64)


def permute_within_s_tables(
    obs_tables: np.ndarray,
    n_perm: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Exact O(1)-in-N within-S stratified permutation for (..., 4, 4, K) tables."""
    arr = np.rint(obs_tables).astype(np.int64)
    row_sums = np.swapaxes(arr.sum(axis=-2), -2, -1)
    col_sums = np.swapaxes(arr.sum(axis=-3), -2, -1)
    drawn = sample_4x4_fixed_margins(row_sums, col_sums, n_perm, rng)
    return np.ascontiguousarray(np.moveaxis(drawn, -3, -1))


def permute_within_k_tables(
    obs_tables: np.ndarray,
    n_perm: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Exact within-X_k stratified permutation of 4x4x4 count tables (O(1) in N)."""
    return permute_within_s_tables(obs_tables, n_perm, rng)


def permute_within_k(
    xi: np.ndarray,
    xj: np.ndarray,
    xk: np.ndarray,
    n_perm: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Exact within-X_k stratified permutation of X_i preserving N_ik, N_jk, N_k."""
    return permute_within_k_tables(count_triplet_table(xi, xj, xk), n_perm, rng)


# =============================================================================
# Two-Sample (2 x 4^3 = 128-Cell) Case-vs-Control Dual
# =============================================================================

def _frechet_support_2x4x4(
    p_flat: np.ndarray, p_ij: np.ndarray, p_yi: np.ndarray, p_yj: np.ndarray
) -> np.ndarray:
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


def fit_q0_twosample(
    p: np.ndarray,
    tol: float = 1e-15,
    max_iter: int = 1000,
    exact_facial_lp: bool = True,
) -> np.ndarray:
    """Fit null model Q_0 = P_hat_{[ijk][Yik][Yjk]} on (..., 2, 4, 4, K) tables."""
    orig_shape = p.shape
    p_kfirst = np.moveaxis(np.asarray(p, dtype=np.float64), -1, -4)
    flat_raw = p_kfirst.reshape(-1, 2, 4, 4)
    slice_mass = flat_raw.sum(axis=(-3, -2, -1), keepdims=True)
    flat = np.where(slice_mass > 0.0, flat_raw / np.where(slice_mass > 0.0, slice_mass, 1.0), 0.0)

    p_ij = flat.sum(axis=-3, keepdims=True)
    p_yi = flat.sum(axis=-1, keepdims=True)
    p_yj = flat.sum(axis=-2, keepdims=True)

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
            new_supp = _lp_facial_reduce_with_matrix(flat[idx], support[idx], q[idx], _A_TWOSAMPLE_Q0)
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
    """Fit pairwise-modulated model Q_2 = P_hat_{[ijk][Yij][Yik][Yjk]} via e-flat IPF + facial LP."""
    orig_shape = p.shape
    p_flat = np.asarray(p, dtype=np.float64).reshape(-1, 2, 4, 4, 4)
    batch = p_flat.shape[0]

    p_ijk = p_flat.sum(axis=-4, keepdims=True)
    p_yij = p_flat.sum(axis=-1, keepdims=True)
    p_yik = p_flat.sum(axis=-2, keepdims=True)
    p_yjk = p_flat.sum(axis=-3, keepdims=True)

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
                ok = (
                    (acc_sum[:, 0, 0, 0, 0] > 0.0)
                    & (u_min > -500.0)
                    & np.all(np.isfinite(q_acc), axis=(-4, -3, -2, -1))
                )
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
            new_supp = _lp_facial_reduce_with_matrix(p_flat[idx], support[idx], q[idx], _A_TWOSAMPLE_Q2)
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
    D_KL(P || Q_0) = Delta^{(2)}_{Y; ij|k} + D_3^Y(i, j, k).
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


def twosample_unconditioned_2x4x4_g2(
    tab_2444: np.ndarray, tol: float = 1e-14, max_iter: int = 500
) -> float:
    """Naive unconditioned 2-sample pairwise WEFT G^2/(2N) marginalizing out X_k (2x4x4 IPF)."""
    tab_244 = np.asarray(tab_2444, dtype=np.float64).sum(axis=-1)
    n_tot = float(tab_244.sum())
    if n_tot <= 0.0:
        return 0.0
    p = tab_244 / n_tot
    q_add = fit_q0_twosample(p[..., None], tol=tol, max_iter=max_iter)[..., 0]
    return float(kl_div(p, q_add, axis=(-3, -2, -1)))


__all__ = [
    "EPS",
    "cmi_only",
    "cmi_only_3way",
    "count_all_triplets",
    "count_quadruplet_table",
    "count_triplet_table",
    "count_twosample_triplet",
    "fit_q0_twosample",
    "fit_q2_twosample",
    "fit_q_pair_3way",
    "fit_q_pair_ipf",
    "kl_div",
    "permute_within_k",
    "permute_within_k_tables",
    "permute_within_s_tables",
    "pythagorean_decompose",
    "pythagorean_decompose_3way",
    "sample_4x4_fixed_margins",
    "stratum_diagnostics",
    "twosample_pythagorean_decompose",
    "twosample_unconditioned_2x4x4_g2",
    "xlogy_safe",
]
