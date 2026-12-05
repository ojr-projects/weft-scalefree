"""WEFT-Skeleton core: Exact Pythagorean CMI decomposition on 4x4x4 tables.

Implements:
  - Batched 4x4x4 triplet counting and closed-form Q_chain MLE
  - Batched high-precision Iterative Proportional Fitting (IPF) for Q_pair
    with exact boundary-zero handling and Anderson/SQUAREM acceleration
  - Exact Pythagorean decomposition:
        I(X_i; X_j | X_k) = Delta^{(2)}_{ij|k} + D_3(i, j, k)
    and multi-information identity:
        D_KL(P_ijk || P_i P_j P_k) = I(i;k) + I(j;k) + Delta^{(2)}_{ij|k} + D_3
  - Exact finite-sample within-X_k stratified permutation calibration
  - Parametric Q_pair bootstrap for testing H_0: D_3(i, j, k) = 0
  - 5-regime triplet classifier
"""

from __future__ import annotations
import numpy as np
from scipy.optimize import linprog

EPS = 1e-300

# Precompute the 48x64 2-way marginal incidence matrix A for 4x4x4 tables (used only for rare polytope boundary faces)
def _build_marginal_matrix() -> np.ndarray:
    a_mat = np.zeros((48, 64), dtype=np.float64)
    row = 0
    for a in range(4):
        for b in range(4):
            for c in range(4):
                a_mat[row, a * 16 + b * 4 + c] = 1.0
            row += 1
    for b in range(4):
        for c in range(4):
            for a in range(4):
                a_mat[row, a * 16 + b * 4 + c] = 1.0
            row += 1
    for a in range(4):
        for c in range(4):
            for b in range(4):
                a_mat[row, a * 16 + b * 4 + c] = 1.0
            row += 1
    return a_mat


_A_MARG = _build_marginal_matrix()


def _frechet_support(
    p_ij: np.ndarray,
    p_jk: np.ndarray,
    p_ik: np.ndarray,
    n_passes: int = 6,
) -> np.ndarray:
    """Vectorized Fréchet bound tightening to prune polytope boundary zero-face cells.

    For every table in batch (B, 4, 4, 4), tightens exact feasibility bounds [lo, hi]
    subject to the 2-way marginals. Any cell with hi <= 1e-15 is provably a facial zero.
    """
    hi = np.minimum(p_ij, np.minimum(p_jk, p_ik)).copy()
    lo = np.zeros_like(hi)
    for _ in range(n_passes):
        # Lower bounds: q_abc >= p_ij(a,b) - sum_{c' != c} hi(a,b,c') = p_ij - (sum_c hi - hi)
        l_ij = p_ij - (hi.sum(axis=-1, keepdims=True) - hi)
        l_jk = p_jk - (hi.sum(axis=-3, keepdims=True) - hi)
        l_ik = p_ik - (hi.sum(axis=-2, keepdims=True) - hi)
        lo = np.maximum(lo, np.maximum(l_ij, np.maximum(l_jk, l_ik)))
        # Upper bounds: q_abc <= p_ij(a,b) - sum_{c' != c} lo(a,b,c')
        u_ij = p_ij - (lo.sum(axis=-1, keepdims=True) - lo)
        u_jk = p_jk - (lo.sum(axis=-3, keepdims=True) - lo)
        u_ik = p_ik - (lo.sum(axis=-2, keepdims=True) - lo)
        hi = np.minimum(hi, np.minimum(u_ij, np.minimum(u_jk, u_ik)))
        hi = np.maximum(hi, 0.0)
    return hi > 1e-15


def _lp_facial_reduce_single(p_444: np.ndarray, supp_444: np.ndarray, q_curr: np.ndarray) -> np.ndarray:
    """Exact LP facial reduction (Fienberg & Rinaldo 2012) for a single boundary 4x4x4 table."""
    p = p_444.ravel()
    b_eq = _A_MARG @ p
    supp_flat = supp_444.ravel().copy()
    # Any cell with p > 0 is strictly in the relative interior of the marginal polytope.
    # Test all remaining zero cells in ascending order of current IPF mass, skipping any
    # cell already proven strictly feasible (res.x > 1e-12) by an earlier LP solution.
    proven_pos = p > 0.0
    suspects = np.where((p == 0.0) & supp_flat)[0]
    if suspects.size == 0:
        return supp_444
    suspects = suspects[np.argsort(q_curr.ravel()[suspects])]
    bounds = [(0.0, 1.0) if supp_flat[e] else (0.0, 0.0) for e in range(64)]
    for e in suspects:
        if proven_pos[e]:
            continue
        c_obj = np.zeros(64, dtype=np.float64)
        c_obj[e] = -1.0  # maximize q[e] s.t. A q = b_eq, q >= 0
        res = linprog(c_obj, A_eq=_A_MARG, b_eq=b_eq, bounds=bounds, method="highs")
        if res.success:
            if (-res.fun) <= 1e-13:
                supp_flat[e] = False
                bounds[e] = (0.0, 0.0)
            elif res.x is not None:
                proven_pos |= (res.x > 1e-12)
    return supp_flat.reshape(4, 4, 4)


def xlogy_safe(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Compute p * log(p / q) safely with 0 * log(0 / q) = 0."""
    p_b, q_b = np.broadcast_arrays(np.asarray(p, dtype=np.float64), np.asarray(q, dtype=np.float64))
    out = np.zeros_like(p_b, dtype=np.float64)
    mask = p_b > 0.0
    out[mask] = p_b[mask] * np.log(p_b[mask] / np.maximum(q_b[mask], EPS))
    return out


def kl_div(p: np.ndarray, q: np.ndarray, axis=(-3, -2, -1)) -> np.ndarray:
    """KL divergence D_KL(p || q) in nats over trailing (4, 4, 4) axes."""
    return np.sum(xlogy_safe(p, q), axis=axis)


def count_triplet_table(xi: np.ndarray, xj: np.ndarray, xk: np.ndarray) -> np.ndarray:
    """Count a single 4x4x4 triplet table from uint8/int arrays in {0,1,2,3}."""
    idx = (xi.astype(np.int64) << 4) | (xj.astype(np.int64) << 2) | xk.astype(np.int64)
    return np.bincount(idx, minlength=64).reshape(4, 4, 4).astype(np.float64)


def count_all_triplets(seqs: np.ndarray) -> tuple[np.ndarray, list[tuple[int, int, int]]]:
    """Count all L*(L-1)*(L-2)/2 ordered triplets (i, j | k) with i < j, k != i, j.

    Args:
        seqs: integer array of shape (N, L) with entries in {0, 1, 2, 3}.

    Returns:
        tables: float64 array of shape (M, 4, 4, 4)
        triplets: list of (i, j, k) tuples of length M
    """
    n_seq, length = seqs.shape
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


def _ipf_step(q: np.ndarray, p_ij: np.ndarray, p_jk: np.ndarray, p_ik: np.ndarray) -> np.ndarray:
    """One full 3-marginal IPF cycle on shape (..., 4, 4, 4)."""
    # Match (i, j)
    q_ij = q.sum(axis=-1, keepdims=True)
    q = np.where(q_ij > 0.0, q * (p_ij / np.where(q_ij > 0.0, q_ij, 1.0)), 0.0)
    # Match (j, k)
    q_jk = q.sum(axis=-3, keepdims=True)
    q = np.where(q_jk > 0.0, q * (p_jk / np.where(q_jk > 0.0, q_jk, 1.0)), 0.0)
    # Match (i, k)
    q_ik = q.sum(axis=-2, keepdims=True)
    q = np.where(q_ik > 0.0, q * (p_ik / np.where(q_ik > 0.0, q_ik, 1.0)), 0.0)
    return q


def fit_q_pair_ipf(
    p: np.ndarray,
    tol: float = 1e-15,
    max_iter: int = 2000,
    exact_facial_lp: bool = True,
) -> np.ndarray:
    """Compute all-2-way pairwise Potts MLE Q_pair via batched e-flat IPF + exact facial reduction.

    Uses vectorized Fréchet facial pruning + e-flat log-space SQUAREM acceleration,
    with optional exact LP facial reduction fallback for complex boundary polytope faces
    so every table converges geometrically to machine precision on E_{[ij][jk][ik]}.

    Args:
        p: normalized probability tables of shape (..., 4, 4, 4).
        tol: L_inf marginal error tolerance.
        max_iter: maximum IPF iterations.
        exact_facial_lp: if True, run exact LP facial reduction on any slow boundary table.

    Returns:
        q: pairwise MLE tables matching shape of p.
    """
    orig_shape = p.shape
    p_flat = np.asarray(p, dtype=np.float64).reshape(-1, 4, 4, 4)
    batch = p_flat.shape[0]

    p_ij = p_flat.sum(axis=-1, keepdims=True)
    p_jk = p_flat.sum(axis=-3, keepdims=True)
    p_ik = p_flat.sum(axis=-2, keepdims=True)

    # Vectorized Fréchet facial pruning eliminates 1-step & multi-step polytope zero faces instantly!
    # Hard guard: any cell with p > 0 is strictly feasible and can never be a facial zero.
    support = _frechet_support(p_ij, p_jk, p_ik, n_passes=6) | (p_flat > 0.0)
    q = np.where(support, 1.0, 0.0)
    q_sum = q.sum(axis=(-3, -2, -1), keepdims=True)
    q = np.where(q_sum > 0.0, q / np.where(q_sum > 0.0, q_sum, 1.0), 0.0)

    def _run_ipf_loop(q_arr: np.ndarray, act_idx: np.ndarray, n_iters: int) -> np.ndarray:
        active = act_idx.copy()
        for it in range(n_iters):
            if active.size == 0:
                break
            qa = q_arr[active]
            p_ij_a, p_jk_a, p_ik_a = p_ij[active], p_jk[active], p_ik[active]

            q1 = _ipf_step(qa, p_ij_a, p_jk_a, p_ik_a)
            if it >= 15 and (it % 4 == 0):
                q2 = _ipf_step(q1, p_ij_a, p_jk_a, p_ik_a)
                pos = (qa > 1e-300) & (q1 > 1e-300) & (q2 > 1e-300)
                u0 = np.where(pos, np.log(np.where(pos, qa, 1.0)), 0.0)
                u1 = np.where(pos, np.log(np.where(pos, q1, 1.0)), 0.0)
                u2 = np.where(pos, np.log(np.where(pos, q2, 1.0)), 0.0)
                r = np.where(pos, u1 - u0, 0.0)
                v = np.where(pos, (u2 - u1) - r, 0.0)
                v_norm2 = np.sum(v * v, axis=(-3, -2, -1), keepdims=True)
                r_norm2 = np.sum(r * r, axis=(-3, -2, -1), keepdims=True)
                alpha = -np.sqrt(r_norm2 / np.maximum(v_norm2, 1e-300))
                alpha = np.clip(alpha, -12.0, -1.0)
                u_acc = u0 - 2.0 * alpha * r + (alpha * alpha) * v
                u_max = np.max(np.where(pos, u_acc, -1e30), axis=(-3, -2, -1), keepdims=True)
                u_shift = np.where(pos, u_acc - u_max, 0.0)
                u_min = np.min(u_shift, axis=(-3, -2, -1))
                q_acc = np.where(pos, np.exp(np.clip(u_shift, -700.0, 0.0)), 0.0)
                acc_sum = q_acc.sum(axis=(-3, -2, -1), keepdims=True)
                # Reject steps that would clip log-probs (preserving the e-flat pairwise manifold exactly)
                ok = (u_min > -500.0) & (acc_sum[:, 0, 0, 0] > 0.0) & np.all(np.isfinite(q_acc), axis=(-3, -2, -1))
                q_acc = np.where(acc_sum > 0.0, q_acc / np.where(acc_sum > 0.0, acc_sum, 1.0), 0.0)
                q_cand = np.where(ok[:, None, None, None], q_acc, q2)
                q_cand = _ipf_step(q_cand, p_ij_a, p_jk_a, p_ik_a)
                err_cand = np.maximum(
                    np.max(np.abs(q_cand.sum(axis=-1, keepdims=True) - p_ij_a), axis=(-3, -2, -1)),
                    np.maximum(
                        np.max(np.abs(q_cand.sum(axis=-3, keepdims=True) - p_jk_a), axis=(-3, -2, -1)),
                        np.max(np.abs(q_cand.sum(axis=-2, keepdims=True) - p_ik_a), axis=(-3, -2, -1)),
                    ),
                )
                err_q2 = np.maximum(
                    np.max(np.abs(q2.sum(axis=-1, keepdims=True) - p_ij_a), axis=(-3, -2, -1)),
                    np.maximum(
                        np.max(np.abs(q2.sum(axis=-3, keepdims=True) - p_jk_a), axis=(-3, -2, -1)),
                        np.max(np.abs(q2.sum(axis=-2, keepdims=True) - p_ik_a), axis=(-3, -2, -1)),
                    ),
                )
                better = err_cand <= err_q2
                q_next = np.where(better[:, None, None, None], q_cand, q2)
                err = np.where(better, err_cand, err_q2)
            else:
                q_next = q1
                err = np.maximum(
                    np.max(np.abs(q_next.sum(axis=-1, keepdims=True) - p_ij_a), axis=(-3, -2, -1)),
                    np.maximum(
                        np.max(np.abs(q_next.sum(axis=-3, keepdims=True) - p_jk_a), axis=(-3, -2, -1)),
                        np.max(np.abs(q_next.sum(axis=-2, keepdims=True) - p_ik_a), axis=(-3, -2, -1)),
                    ),
                )

            q_arr[active] = q_next
            active = active[err > tol]
        return active

    first_pass = min(120, max_iter)
    remaining = _run_ipf_loop(q, np.arange(batch), first_pass)

    # Exact LP facial reduction for any rare remaining complex boundary tables
    if exact_facial_lp and remaining.size > 0:
        for idx in remaining:
            new_supp = _lp_facial_reduce_single(p_flat[idx], support[idx], q[idx])
            if not np.array_equal(new_supp, support[idx]):
                support[idx] = new_supp
                q_new = np.where(new_supp, 1.0, 0.0)
                s = q_new.sum()
                q[idx] = q_new / s if s > 0.0 else 0.0
        if max_iter > first_pass:
            _run_ipf_loop(q, remaining, max_iter - first_pass)
    elif remaining.size > 0 and max_iter > first_pass:
        _run_ipf_loop(q, remaining, max_iter - first_pass)

    q[q < 1e-300] = 0.0
    q_sum = q.sum(axis=(-3, -2, -1), keepdims=True)
    q = np.where(q_sum > 0.0, q / np.where(q_sum > 0.0, q_sum, 1.0), 0.0)
    return q.reshape(orig_shape)


def cmi_only(tables: np.ndarray) -> np.ndarray:
    """Fast exact CMI = D_KL(P || Q_chain) without running IPF, for (..., 4, 4, 4) tables."""
    arr = np.asarray(tables, dtype=np.float64)
    totals = arr.sum(axis=(-3, -2, -1), keepdims=True)
    p = np.where(totals > 0.0, arr / np.where(totals > 0.0, totals, 1.0), 0.0)
    p_ik = p.sum(axis=-2)
    p_jk = p.sum(axis=-3)
    p_k = p_ik.sum(axis=-2)
    denom = np.where(p_k[..., None, None, :] > 0.0, p_k[..., None, None, :], 1.0)
    q_chain = np.where(
        p_k[..., None, None, :] > 0.0,
        (p_ik[..., :, None, :] * p_jk[..., None, :, :]) / denom,
        0.0,
    )
    return kl_div(p, q_chain)


def pythagorean_decompose(
    tables: np.ndarray,
    tol: float = 1e-15,
    max_iter: int = 2000,
    exact_facial_lp: bool = True,
) -> dict[str, np.ndarray]:
    """Compute exact Pythagorean CMI & multi-information decomposition on (..., 4, 4, 4) tables.

    Returns dict of arrays with shape tables.shape[:-3]:
        mi_ij, mi_ik, mi_jk, cmi, delta2, d3, multi_info, pyth_res, multi_res, q_pair, q_chain
    """
    arr = np.asarray(tables, dtype=np.float64)
    totals = arr.sum(axis=(-3, -2, -1), keepdims=True)
    p = np.where(totals > 0.0, arr / np.where(totals > 0.0, totals, 1.0), 0.0)

    p_ij = p.sum(axis=-1)  # (..., 4, 4)
    p_ik = p.sum(axis=-2)  # (..., 4, 4)
    p_jk = p.sum(axis=-3)  # (..., 4, 4)

    p_i = p_ij.sum(axis=-1)  # (..., 4)
    p_j = p_ij.sum(axis=-2)  # (..., 4)
    p_k = p_ik.sum(axis=-2)  # (..., 4)

    # Closed-form conditional independence MLE Q_chain(a, b, c) = P_ik(a,c) P_jk(b,c) / P_k(c)
    denom = np.where(p_k[..., None, None, :] > 0.0, p_k[..., None, None, :], 1.0)
    q_chain = np.where(
        p_k[..., None, None, :] > 0.0,
        (p_ik[..., :, None, :] * p_jk[..., None, :, :]) / denom,
        0.0,
    )

    q_pair = fit_q_pair_ipf(p, tol=tol, max_iter=max_iter, exact_facial_lp=exact_facial_lp)

    # Marginal mutual informations
    mi_ij = np.sum(xlogy_safe(p_ij, p_i[..., :, None] * p_j[..., None, :]), axis=(-2, -1))
    mi_ik = np.sum(xlogy_safe(p_ik, p_i[..., :, None] * p_k[..., None, :]), axis=(-2, -1))
    mi_jk = np.sum(xlogy_safe(p_jk, p_j[..., :, None] * p_k[..., None, :]), axis=(-2, -1))

    # Exact Pythagorean CMI terms
    cmi = kl_div(p, q_chain)
    delta2 = kl_div(q_pair, q_chain)
    d3 = kl_div(p, q_pair)

    # Total multi-information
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
    # Deterministic edge: nbad == 0 => all drawn items are good
    det_all = (nb == 0) & (ns > 0)
    out[det_all] = ns[det_all]
    # Non-trivial stochastic cells: ngood > 0, nbad > 0, 0 < nsample < ngood + nbad
    stoch = (ng > 0) & (nb > 0) & (ns > 0) & (ns < (ng + nb))
    if np.any(stoch):
        out[stoch] = rng.hypergeometric(ng[stoch], nb[stoch], ns[stoch])
    # Deterministic edge: nsample == ngood + nbad => draw all ngood
    det_full = (ng > 0) & (nb > 0) & (ns == (ng + nb))
    out[det_full] = ng[det_full]
    return out


def sample_4x4_fixed_margins(
    row_sums: np.ndarray,
    col_sums: np.ndarray,
    n_perm: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Exact Fisher-Yates (uniform permutation) draw of 4x4 tables with fixed margins.

    Mathematically identical to uniformly permuting X_i within a stratum of size N
    and cross-tabulating (perm(X_i), X_j), but runs in O(1) independent of N!

    Args:
        row_sums: int64 array of shape (..., 4)
        col_sums: int64 array of shape (..., 4) matching row_sums total
        n_perm: number of exact permutation draws
    Returns:
        tables: float64 array of shape (n_perm, ..., 4, 4)
    """
    r = np.asarray(row_sums, dtype=np.int64)
    c = np.asarray(col_sums, dtype=np.int64)
    lead_shape = r.shape[:-1]
    batch_shape = (n_perm,) + lead_shape

    out = np.zeros(batch_shape + (4, 4), dtype=np.int64)
    rem_c = np.broadcast_to(c, batch_shape + (4,)).copy()

    for row in range(3):
        rem_r = np.broadcast_to(r[..., row], batch_shape).copy()
        # Draw 4 columns sequentially via exact multivariate hypergeometric decomposition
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


def permute_within_k_tables(
    obs_tables: np.ndarray,
    n_perm: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Exact within-X_k stratified permutation of 4x4x4 count tables (O(1) in N).

    Preserves N_ik, N_jk, N_k identically for every stratum c in {0,1,2,3}.

    Args:
        obs_tables: count array of shape (..., 4, 4, 4)
        n_perm: number of permutation draws
    Returns:
        perm_tables: float64 array of shape (n_perm, ..., 4, 4, 4)
    """
    arr = np.rint(obs_tables).astype(np.int64)
    # Swap axes so stratum c is in the leading batch dimension: (..., 4_c, 4_i, 4_j)
    # N_ik has shape (..., 4_i, 4_c) -> transpose to (..., 4_c, 4_i)
    row_sums = np.swapaxes(arr.sum(axis=-2), -2, -1)  # (..., 4_c, 4_i)
    col_sums = np.swapaxes(arr.sum(axis=-3), -2, -1)  # (..., 4_c, 4_j)
    # Sample (n_perm, ..., 4_c, 4_i, 4_j)
    drawn = sample_4x4_fixed_margins(row_sums, col_sums, n_perm, rng)
    # Move stratum axis back to trailing position and ensure C-contiguous layout
    # so downstream floating-point reductions sum in the exact same order as obs_tables.
    return np.ascontiguousarray(np.moveaxis(drawn, -3, -1))


def permute_within_k(
    xi: np.ndarray,
    xj: np.ndarray,
    xk: np.ndarray,
    n_perm: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Exact within-X_k stratified permutation of X_i preserving N_ik, N_jk, N_k identically.

    Returns array of shape (n_perm, 4, 4, 4) of permuted count tables.
    """
    obs_tab = count_triplet_table(xi, xj, xk)
    return permute_within_k_tables(obs_tab, n_perm, rng)


def calibrate_triplet(
    xi: np.ndarray,
    xj: np.ndarray,
    xk: np.ndarray,
    n_perm: int = 300,
    rng: np.random.Generator | None = None,
    ipf_tol: float = 1e-12,
) -> dict[str, float]:
    """Calibrate I(i;j), I(i;k), I(j;k), CMI, Delta^(2), and D_3 for one triplet (i, j | k).

    - I(i;j), I(i;k), I(j;k): exact marginal fixed-margin permutation p-values (O(1) in N).
    - CMI, Delta^(2): exact within-X_k stratified permutation p-values (O(1) in N).
    - D_3: parametric bootstrap from fitted pairwise MLE Q_pair (valid even when Delta^(2) > 0!).
    """
    if rng is None:
        rng = np.random.default_rng(0)
    n_seq = xi.shape[0]
    obs_tab = count_triplet_table(xi, xj, xk)
    obs = pythagorean_decompose(obs_tab, tol=1e-14)
    # Strictly exchangeable observed decomposition using the identical IPF settings as perm/boot draws
    obs_ex = pythagorean_decompose(obs_tab, tol=ipf_tol, max_iter=500)

    # 1. Exact within-X_k permutation for CMI and Delta^(2)
    perm_tabs = permute_within_k_tables(obs_tab, n_perm, rng)
    perm_dec = pythagorean_decompose(perm_tabs, tol=ipf_tol, max_iter=500)
    p_cmi = float((1 + np.sum(perm_dec["cmi"] >= obs_ex["cmi"] - 1e-15)) / (n_perm + 1))
    p_delta2 = float((1 + np.sum(perm_dec["delta2"] >= obs_ex["delta2"] - 1e-15)) / (n_perm + 1))

    # 2. Exact marginal permutations via fixed-margin 4x4 table sampling (O(1) in N)
    def _marg_perm_p(tab_2d: np.ndarray, obs_mi: float) -> float:
        r_sum = np.rint(tab_2d.sum(axis=1)).astype(np.int64)
        c_sum = np.rint(tab_2d.sum(axis=0)).astype(np.int64)
        drawn = sample_4x4_fixed_margins(r_sum, c_sum, n_perm, rng) / n_seq
        prod = (r_sum / n_seq)[:, None] * (c_sum / n_seq)[None, :]
        mi_b = np.sum(xlogy_safe(drawn, prod[None, :, :]), axis=(-2, -1))
        return float((1 + np.sum(mi_b >= obs_mi - 1e-15)) / (n_perm + 1))

    p_mi_ij = _marg_perm_p(obs_tab.sum(axis=2), float(obs["mi_ij"]))
    p_mi_ik = _marg_perm_p(obs_tab.sum(axis=1), float(obs["mi_ik"]))
    p_mi_jk = _marg_perm_p(obs_tab.sum(axis=0), float(obs["mi_jk"]))

    # 3. Parametric bootstrap from fitted Q_pair for H_0: D_3 = 0 (valid under both null and pairwise triangles!)
    q_flat = np.maximum(obs["q_pair"].ravel(), 0.0)
    q_flat = q_flat / q_flat.sum()
    boot_tabs = rng.multinomial(n_seq, q_flat, size=n_perm).reshape(n_perm, 4, 4, 4).astype(np.float64)
    boot_dec = pythagorean_decompose(boot_tabs, tol=ipf_tol, max_iter=500)
    p_d3 = float((1 + np.sum(boot_dec["d3"] >= obs_ex["d3"] - 1e-15)) / (n_perm + 1))

    return {
        "mi_ij": float(obs["mi_ij"]),
        "mi_ik": float(obs["mi_ik"]),
        "mi_jk": float(obs["mi_jk"]),
        "cmi": float(obs["cmi"]),
        "delta2": float(obs["delta2"]),
        "d3": float(obs["d3"]),
        "pyth_res": float(obs["pyth_res"]),
        "multi_res": float(obs["multi_res"]),
        "p_mi_ij": p_mi_ij,
        "p_mi_ik": p_mi_ik,
        "p_mi_jk": p_mi_jk,
        "p_cmi": p_cmi,
        "p_delta2": p_delta2,
        "p_d3": p_d3,
    }


def classify_regime(cal: dict[str, float], alpha: float = 0.01) -> str:
    """Classify a triplet (i, j | k) into the exact 5-Regime Taxonomy (+ Null).

    Regimes:
      - 'null'      : no dependence between i, j (marginally or conditionally) and D_3 = 0
      - 'chain'     : Regime 1 — Transitive Chain (I(i;j)>0, Delta^(2)=0, D_3=0)
      - 'synergy'   : Regime 2 — Pure 3-Body Synergy (Delta^(2)=0, D_3>0)
      - 'collider'  : Regime 3 — Unshielded Collider (I(i;j)=0, Delta^(2)>0, D_3=0)
      - 'triangle'  : Regime 4 — Direct Pairwise Triangle (I(i;j)>0, Delta^(2)>0, D_3=0)
      - 'mixed'     : Regime 5 — Mixed Triangle + Ternary (Delta^(2)>0, D_3>0)
    """
    sig_ij = cal["p_mi_ij"] <= alpha
    sig_ik = cal["p_mi_ik"] <= alpha
    sig_jk = cal["p_mi_jk"] <= alpha
    sig_d2 = cal["p_delta2"] <= alpha
    sig_d3 = cal["p_d3"] <= alpha

    if sig_d2 and sig_d3:
        return "mixed"
    if (not sig_d2) and sig_d3:
        return "synergy"
    if sig_d2 and (not sig_d3):
        if sig_ij:
            return "triangle"
        return "collider" if (sig_ik and sig_jk) else "null"
    # Neither Delta^(2) nor D_3 is significant:
    return "chain" if (sig_ij and sig_ik and sig_jk) else "null"
