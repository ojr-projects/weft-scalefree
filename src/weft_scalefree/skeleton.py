"""WEFT-Skeleton & ScaleFree-Skeleton Core: 5-Regime Disambiguation, Two-Sample Dual & WEFT-Secant.

Consolidates:
  - Pillar 2 (`01_weft_skeleton`): Exact within-X_k / Q_pair calibration (`calibrate_triplet`),
    5-regime taxonomy (`classify_regime`), conditional-binomial Jeffreys two-sample calibration
    (`calibrate_twosample_triplet`), and Rank-K KL-NTF `WEFT-Secant` + IUT Excess test
    (`flattening_singular_values`, `fit_ntf_kl`, `fit_ntf_kl_batch`, `calibrate_weft_secant`,
    `calibrate_weft_secant_excess`).
  - `ScaleFree-Skeleton` Foundation (`01 x 04` Integration A):
    Exact 27-dim orthonormal chain subspace `BASIS_CHAIN_3WAY` (`L_chain^0(4^3)`) and
    28-variable Scott LP `scott_lp_3way_chain` certifying M_add(4^3) subset M_chain(4^3) subset M_pair(4^3).
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from weft_scalefree.conjoint import BASIS_PAIR_3WAY, _scott_lp_subspace
from weft_scalefree.layer0_ipf import (
    count_triplet_table,
    fit_q0_twosample,
    fit_q2_twosample,
    kl_div,
    permute_within_k_tables,
    pythagorean_decompose,
    sample_4x4_fixed_margins,
    twosample_pythagorean_decompose,
    xlogy_safe,
)

# 27-dimensional orthonormal basis for L_chain^0(4^3) = {alpha_{ik} + beta_{jk}}:
# cols 0..8 (order-1) + cols 18..26 (i,k) + cols 27..35 (j,k) from BASIS_PAIR_3WAY.
BASIS_CHAIN_3WAY = np.ascontiguousarray(
    np.column_stack([BASIS_PAIR_3WAY[:, :9], BASIS_PAIR_3WAY[:, 18:36]]),
    dtype=np.float64,
)


def scott_lp_3way_chain(
    M: np.ndarray,
    active_mask: Optional[np.ndarray] = None,
    tol: Optional[float] = None,
) -> Tuple[bool, float, Optional[np.ndarray]]:
    """Exact 28-variable Scott LP check for M_chain(4^3): M_{abc} = g(alpha_{ac} + beta_{bc}).

    Strictly nested between M_add(4^3) (d=9) and M_pair(4^3) (d=36):
      M_add(4^3) subset M_chain(4^3) subset M_pair(4^3).
    """
    return _scott_lp_subspace(M, BASIS_CHAIN_3WAY, active_mask=active_mask, tol=tol, margin_cutoff=1e-6)


# =============================================================================
# 1. One-Sample 5-Regime Calibration & Classifier
# =============================================================================

def calibrate_triplet(
    xi: np.ndarray,
    xj: np.ndarray,
    xk: np.ndarray,
    n_perm: int = 300,
    rng: np.random.Generator | None = None,
    ipf_tol: float = 1e-12,
) -> dict[str, float]:
    """Calibrate I(i;j), I(i;k), I(j;k), CMI, Delta^(2), and D_3 for one triplet (i, j | k)."""
    if rng is None:
        rng = np.random.default_rng(0)
    n_seq = xi.shape[0]
    obs_tab = count_triplet_table(xi, xj, xk)
    obs = pythagorean_decompose(obs_tab, tol=1e-14)
    obs_ex = pythagorean_decompose(obs_tab, tol=ipf_tol, max_iter=500)

    perm_tabs = permute_within_k_tables(obs_tab, n_perm, rng)
    perm_dec = pythagorean_decompose(perm_tabs, tol=ipf_tol, max_iter=500)
    p_cmi = float((1 + np.sum(perm_dec["cmi"] >= obs_ex["cmi"] - 1e-15)) / (n_perm + 1))
    p_delta2 = float((1 + np.sum(perm_dec["delta2"] >= obs_ex["delta2"] - 1e-15)) / (n_perm + 1))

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
    """Classify a triplet (i, j | k) into the exact 5-Regime Taxonomy (+ Null)."""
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
    return "chain" if (sig_ij and sig_ik and sig_jk) else "null"


# =============================================================================
# 2. Two-Sample Case-vs-Control Calibration
# =============================================================================

def _cond_binomial_boot(
    n_ijk: np.ndarray, q_2444: np.ndarray, n_boot: int, rng: np.random.Generator
) -> np.ndarray:
    """Conditional binomial parametric bootstrap preserving exact background N_ijk."""
    n_int = np.rint(n_ijk).astype(np.int64)
    q_tot = q_2444[0] + q_2444[1]
    p1 = np.where(q_tot > 0.0, np.clip(q_2444[1] / np.where(q_tot > 0.0, q_tot, 1.0), 0.0, 1.0), 0.0)
    n1 = rng.binomial(n_int[None, :, :, :], p1[None, :, :, :], size=(n_boot, 4, 4, 4))
    n0 = n_int[None, :, :, :] - n1
    return np.ascontiguousarray(np.stack([n0, n1], axis=1).astype(np.float64))


def _jeffreys_smooth_table(tab_2444: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """Jeffreys smoothing strictly on populated (a,b,c) cells for plug-in bootstrap nulls."""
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
    """Calibrate Two-Sample G_cond, Delta^{(2)}_{Y;ij|k}, and D_3^Y via conditional-binomial bootstrap."""
    if rng is None:
        rng = np.random.default_rng(0)
    if float(np.sum(tab_2444)) <= 0.0:
        return {
            "g_cond": 0.0, "delta2_y": 0.0, "d3_y": 0.0, "pyth_res": 0.0,
            "p_g_cond": 1.0, "p_delta2_y": 1.0, "p_d3_y": 1.0,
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

    b0_tabs = _cond_binomial_boot(n_ijk, q0_gen, n_boot, rng)
    b0_dec = twosample_pythagorean_decompose(b0_tabs, tol=boot_tol, max_iter=boot_max_iter, exact_facial_lp=False)
    p_g_cond = float((1 + np.sum(b0_dec["g_cond"] >= obs_ex["g_cond"] - 1e-15)) / (n_boot + 1))
    p_delta2_y = float((1 + np.sum(b0_dec["delta2_y"] >= obs_ex["delta2_y"] - 1e-15)) / (n_boot + 1))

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


# =============================================================================
# 3. WEFT-Secant: Hidden K-State PWM Mixture vs. Irreducible 3-Body Synergy
# =============================================================================

def flattening_singular_values(p_444: np.ndarray) -> dict[str, list[float] | float]:
    """Compute singular values of all three 4x16 mode-m tensor flattenings."""
    p = np.asarray(p_444, dtype=np.float64)
    s_tot = float(p.sum())
    if s_tot > 0.0:
        p = p / s_tot
    sv1 = np.linalg.svd(p.reshape(4, 16), compute_uv=False)
    sv2 = np.linalg.svd(np.transpose(p, (1, 0, 2)).reshape(4, 16), compute_uv=False)
    sv3 = np.linalg.svd(np.transpose(p, (2, 0, 1)).reshape(4, 16), compute_uv=False)
    return {
        "mode1_sv": [float(x) for x in sv1],
        "mode2_sv": [float(x) for x in sv2],
        "mode3_sv": [float(x) for x in sv3],
        "max_sigma3": float(max(sv1[2], sv2[2], sv3[2])),
    }


def fit_ntf_kl(
    p_444: np.ndarray,
    rank: int = 2,
    n_restarts: int = 24,
    max_iter: int = 300,
    tol: float = 1e-11,
    rng: np.random.Generator | None = None,
) -> dict[str, object]:
    """Fit exact Rank-K Non-Negative Tensor Factorization minimizing D_KL(P || Q_NTF)."""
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

    r_cnt = int(n_restarts)
    pi = rng.dirichlet(np.ones(rank), size=r_cnt)
    u = rng.dirichlet(np.ones(4), size=(r_cnt, rank))
    v = rng.dirichlet(np.ones(4), size=(r_cnt, rank))
    w = rng.dirichlet(np.ones(4), size=(r_cnt, rank))

    pi[0] = np.full(rank, 1.0 / rank)
    p_i, p_j, p_k = p.sum(axis=(1, 2)), p.sum(axis=(0, 2)), p.sum(axis=(0, 1))
    for k_idx in range(rank):
        jitter = 0.05 * (k_idx + 1)
        u[0, k_idx] = p_i + jitter * np.roll(np.array([1.0, 0.2, 0.2, 0.2]), k_idx)
        u[0, k_idx] /= u[0, k_idx].sum()
        v[0, k_idx] = p_j + jitter * np.roll(np.array([0.2, 1.0, 0.2, 0.2]), k_idx)
        v[0, k_idx] /= v[0, k_idx].sum()
        w[0, k_idx] = p_k + jitter * np.roll(np.array([0.2, 0.2, 1.0, 0.2]), k_idx)
        w[0, k_idx] /= w[0, k_idx].sum()

    p_b = p[None, None, :, :, :]
    prev_kl = np.full(r_cnt, np.inf)

    for it in range(max_iter):
        comp = (
            pi[:, :, None, None, None]
            * u[:, :, :, None, None]
            * v[:, :, None, :, None]
            * w[:, :, None, None, :]
        )
        q_mix = comp.sum(axis=1)
        if (it % 10 == 0) or (it == max_iter - 1):
            kl_cur = kl_div(p[None, :, :, :], q_mix)
            if np.all(np.abs(prev_kl - kl_cur) < tol):
                break
            prev_kl = kl_cur
        denom = np.where(q_mix[:, None, :, :, :] > 0.0, q_mix[:, None, :, :, :], 1.0)
        m_post = np.where(q_mix[:, None, :, :, :] > 0.0, p_b * comp / denom, 0.0)
        pi_new = m_post.sum(axis=(2, 3, 4))
        pi_safe = np.where(pi_new > 1e-300, pi_new, 1.0)
        u = np.where(pi_new[:, :, None] > 1e-300, m_post.sum(axis=(3, 4)) / pi_safe[:, :, None], 0.25)
        v = np.where(pi_new[:, :, None] > 1e-300, m_post.sum(axis=(2, 4)) / pi_safe[:, :, None], 0.25)
        w = np.where(pi_new[:, :, None] > 1e-300, m_post.sum(axis=(2, 3)) / pi_safe[:, :, None], 0.25)
        pi = pi_new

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
    """Batched multi-start KL-NTF EM over (B, 4, 4, 4) tables."""
    if rng is None:
        rng = np.random.default_rng(0)
    arr = np.asarray(tables_b444, dtype=np.float64)
    totals = arr.sum(axis=(-3, -2, -1), keepdims=True)
    p = np.where(totals > 0.0, arr / np.where(totals > 0.0, totals, 1.0), 0.0)
    b_cnt = p.shape[0]
    r_cnt = int(n_restarts)

    pi = rng.dirichlet(np.ones(rank), size=(b_cnt, r_cnt))
    u = rng.dirichlet(np.ones(4), size=(b_cnt, r_cnt, rank))
    v = rng.dirichlet(np.ones(4), size=(b_cnt, r_cnt, rank))
    w = rng.dirichlet(np.ones(4), size=(b_cnt, r_cnt, rank))
    p_b = p[:, None, None, :, :, :]
    prev_kl = np.full((b_cnt, r_cnt), np.inf)

    for it in range(max_iter):
        comp = (
            pi[:, :, :, None, None, None]
            * u[:, :, :, :, None, None]
            * v[:, :, :, None, :, None]
            * w[:, :, :, None, None, :]
        )
        q_mix = comp.sum(axis=2)
        if (it % 15 == 0) or (it == max_iter - 1):
            kl_cur = kl_div(p[:, None, :, :, :], q_mix)
            if np.all(np.abs(prev_kl - kl_cur) < tol):
                break
            prev_kl = kl_cur
        q_exp = q_mix[:, :, None, :, :, :]
        denom = np.where(q_exp > 0.0, q_exp, 1.0)
        m_post = np.where(q_exp > 0.0, p_b * comp / denom, 0.0)
        pi_new = m_post.sum(axis=(3, 4, 5))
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
    """WEFT-Secant test: H_0: P_ijk is a Rank-K order-1 PWM mixture."""
    if rng is None:
        rng = np.random.default_rng(0)
    n_seq = int(np.rint(obs_tab_444.sum()))
    sv = flattening_singular_values(obs_tab_444)
    if n_seq <= 0:
        return {
            "ntf_kl_residual": 0.0,
            "p_secant": 1.0,
            "max_sigma3": float(sv["max_sigma3"]),
            "boot_kl_q95": 0.0,
        }

    fit_hi = fit_ntf_kl(obs_tab_444, rank=rank, n_restarts=n_restarts_obs, max_iter=300, rng=rng)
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
        "max_sigma3": float(sv["max_sigma3"]),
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
    """Pairwise-baselined WEFT-Secant Excess Intersection-Union Test (p_iut = max(p_d3_pair, p_secant_mix2))."""
    if rng is None:
        rng = np.random.default_rng(0)
    tot = float(np.sum(obs_tab_444))
    n_seq = int(np.rint(tot))
    if n_seq <= 0:
        return {
            "d3": 0.0, "ntf_kl_p": 0.0, "ntf_kl_qpair": 0.0, "delta_secant": 0.0,
            "p_d3_pair": 1.0, "p_delta_secant_pair": 1.0, "p_secant_mix2": 1.0,
            "p_iut": 1.0, "verdict": "empty_table",
        }

    obs_dec = pythagorean_decompose(obs_tab_444, tol=1e-15, max_iter=2000, exact_facial_lp=True)
    obs_ex = pythagorean_decompose(obs_tab_444, tol=1e-11, max_iter=400, exact_facial_lp=False)
    q_pair = np.maximum(obs_dec["q_pair"], 0.0)
    q_pair_sum = float(q_pair.sum())
    if q_pair_sum > 0.0:
        q_pair = q_pair / q_pair_sum

    crn_hi = int(rng.integers(0, 2**63))
    fit_p = fit_ntf_kl(obs_tab_444, rank=rank, n_restarts=n_restarts_obs, max_iter=300, rng=np.random.default_rng(crn_hi))
    fit_qp = fit_ntf_kl(q_pair, rank=rank, n_restarts=n_restarts_obs, max_iter=300, rng=np.random.default_rng(crn_hi))
    ntf_kl_p = float(fit_p["kl_residual"])
    ntf_kl_qp = float(fit_qp["kl_residual"])
    delta_secant_hi = ntf_kl_p - ntf_kl_qp

    qp_flat = q_pair.ravel()
    boot_pair = rng.multinomial(n_seq, qp_flat, size=n_boot).reshape(n_boot, 4, 4, 4).astype(np.float64)
    bd_pair = pythagorean_decompose(boot_pair, tol=1e-11, max_iter=400, exact_facial_lp=False)
    p_d3_pair = float((1 + np.sum(bd_pair["d3"] >= float(obs_ex["d3"]) - 1e-15)) / (n_boot + 1))

    all_p_pair = np.concatenate([obs_tab_444[None, :, :, :], boot_pair], axis=0)
    all_qp_pair = np.concatenate([obs_ex["q_pair"][None, :, :, :], bd_pair["q_pair"]], axis=0)
    crn_boot = int(rng.integers(0, 2**63))
    kl_p_pair = fit_ntf_kl_batch(all_p_pair, rank=rank, n_restarts=n_restarts_boot, max_iter=180, rng=np.random.default_rng(crn_boot))
    kl_qp_pair = fit_ntf_kl_batch(all_qp_pair, rank=rank, n_restarts=n_restarts_boot, max_iter=180, rng=np.random.default_rng(crn_boot))
    dsec_pair_all = kl_p_pair - kl_qp_pair
    p_dsec_pair = float((1 + np.sum(dsec_pair_all[1:] >= dsec_pair_all[0] - 1e-12)) / (n_boot + 1))

    qntf_flat = np.maximum(np.asarray(fit_p["q_ntf"]).ravel(), 0.0)
    qntf_flat /= max(float(qntf_flat.sum()), 1e-300)
    boot_mix = rng.multinomial(n_seq, qntf_flat, size=n_boot).reshape(n_boot, 4, 4, 4).astype(np.float64)
    all_mix = np.concatenate([obs_tab_444[None, :, :, :], boot_mix], axis=0)
    kl_mix_all = fit_ntf_kl_batch(all_mix, rank=rank, n_restarts=n_restarts_boot, max_iter=180, rng=rng)
    p_secant_mix2 = float((1 + np.sum(kl_mix_all[1:] >= kl_mix_all[0] - 1e-12)) / (n_boot + 1))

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


__all__ = [
    "BASIS_CHAIN_3WAY",
    "calibrate_triplet",
    "calibrate_twosample_triplet",
    "calibrate_weft_secant",
    "calibrate_weft_secant_excess",
    "classify_regime",
    "fit_ntf_kl",
    "fit_ntf_kl_batch",
    "flattening_singular_values",
    "scott_lp_3way_chain",
]
