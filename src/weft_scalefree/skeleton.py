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

from itertools import combinations
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import f as scipy_f_dist

from weft_scalefree.conjoint import (
    ACM3WayProjector,
    BASIS_ADD_3WAY,
    BASIS_CHAIN_3WAY,
    BASIS_PAIR_3WAY,
    compute_triad_cell_stats,
    run_acm_3way,
    scott_lp_3way_chain,
)
from weft_scalefree.sim_ho import (
    _pair_interaction_cols,
    encode_additive_design,
    fast_qr_orth,
    fit_oof_sim,
)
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

# Re-exported directly from weft_scalefree.conjoint (BASIS_CHAIN_3WAY, scott_lp_3way_chain).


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


# =============================================================================
# 4. ScaleFree-Skeleton: M_chain(4^3) subset M_pair(4^3) Conditional Independence
# =============================================================================

_PERM_IDX_CACHE: Dict[Tuple[int, int, int], np.ndarray] = {}


def _triad_perm_index(perm: Tuple[int, int, int]) -> np.ndarray:
    """Return length-64 gather index `p_idx` mapping permuted (4,4,4) cell -> original cell."""
    if perm not in _PERM_IDX_CACHE:
        _PERM_IDX_CACHE[perm] = np.ascontiguousarray(
            np.arange(64, dtype=np.int32).reshape(4, 4, 4).transpose(perm).ravel(),
            dtype=np.int32,
        )
    return _PERM_IDX_CACHE[perm]


def permute_triad_cell_stats(st: Dict, perm: Tuple[int, int, int]) -> Dict:
    """Permute (4,4,4) axes of DR-AIPW cell stats so chain orientations share identical statistics."""
    if perm == (0, 1, 2):
        return st
    p_idx = _triad_perm_index(perm)
    return {
        "mu": st["mu"][p_idx].copy(),
        "var": st["var"][p_idx].copy(),
        "W": st["W"][p_idx].copy(),
        "counts": st["counts"][p_idx].copy(),
        "n_active_cells": st["n_active_cells"],
        "n_interior_active_64": st["n_interior_active_64"],
        "cell_idx_list": [st["cell_idx_list"][int(u)] for u in p_idx],
        "cell_w_list": [st["cell_w_list"][int(u)] for u in p_idx],
        "res_centered": st["res_centered"],
    }


def fixed_link_chain_anova_test(
    X: np.ndarray,
    y: np.ndarray,
    i: int,
    j: int,
    k: int,
) -> Dict[str, float]:
    """Fixed-link OLS partial F-test for edge (i,j) | k (adjusting for additive + (i,k) + (j,k))."""
    N = len(y)
    y_arr = np.asarray(y, dtype=np.float64)
    yc = y_arr - float(np.mean(y_arr))

    Z_add = encode_additive_design(X)
    W_ik = _pair_interaction_cols(X, i, k)
    W_jk = _pair_interaction_cols(X, j, k)
    W_ij = _pair_interaction_cols(X, i, j)

    H_red = np.column_stack([np.ones((N, 1), dtype=np.float64), Z_add, W_ik, W_jk])
    Q_red = fast_qr_orth(H_red, rcond=1e-9)
    rk_red = int(Q_red.shape[1])

    W_ij_perp = W_ij - Q_red @ (Q_red.T @ W_ij)
    Q_ij = fast_qr_orth(W_ij_perp, rcond=1e-9)
    df1 = int(Q_ij.shape[1])
    df2 = max(N - rk_red - df1, 1)

    r_red = yc - Q_red @ (Q_red.T @ yc)
    proj_ij = Q_ij.T @ r_red
    ss_num = float(np.sum(proj_ij * proj_ij))
    ss_den = max(float(np.sum(r_red * r_red)) - ss_num, 1e-15)
    if df1 <= 0:
        return {"f_stat": 0.0, "p_value": 1.0, "df1": 0, "df2": df2}
    f_stat = (ss_num / float(df1)) / (ss_den / float(df2))
    p_val = float(scipy_f_dist.sf(max(f_stat, 0.0), df1, df2))
    return {"f_stat": float(f_stat), "p_value": p_val, "df1": df1, "df2": df2}


def classify_scalefree_regime(
    p_add: float,
    p_ij_k: float,
    p_ik_j: float,
    p_jk_i: float,
    p_pair: float,
    alpha: float = 0.05,
) -> str:
    """Classify a 4^3 triad into 5 link-invariant causal regimes (`M_add subset M_chain subset M_pair`)."""
    if p_pair <= alpha:
        return "R4_irreducible_3way"
    if p_add > alpha:
        return "R0_additive"
    n_sig_edges = int(p_ij_k <= alpha) + int(p_ik_j <= alpha) + int(p_jk_i <= alpha)
    if n_sig_edges == 0:
        return "R0_additive"
    if n_sig_edges == 1:
        return "R1_single_edge"
    if n_sig_edges == 2:
        return "R2_chain_fork"
    return "R3_pairwise_triangle"


def run_scalefree_skeleton_triads(
    X: np.ndarray,
    y: np.ndarray,
    candidate_triads: Optional[Sequence[Tuple[int, int, int]]] = None,
    oof: Optional[Dict] = None,
    pair_list_in_oof: Optional[List[Tuple[int, int]]] = None,
    use_ld_balancing: bool = True,
    n_boot: int = 200,
    seed: int = 0,
    alpha: float = 0.05,
    fast_max_only: bool = False,
    n_obs_random_starts: int = 16,
    obs_polish_rounds: int = 2,
    n_boot_random_starts: int = 2,
    include_fixed_link_anova: bool = True,
) -> Dict:
    """Run nested ScaleFree-Skeleton across candidate 4^3 triads with shared-xi GMS/envelope FWER."""
    N, L = X.shape
    triads = list(candidate_triads) if candidate_triads is not None else list(combinations(range(L), 3))
    M = len(triads)

    if use_ld_balancing and oof is None:
        oof = fit_oof_sim(X, y, n_folds=5, seed=seed, use_irls=False)

    stats_orig = [
        compute_triad_cell_stats(
            X, y, i, j, k,
            mode="pairwise", oof=oof, use_ld_balancing=use_ld_balancing,
            pair_list_in_oof=pair_list_in_oof,
        )
        for (i, j, k) in triads
    ]

    rng = np.random.default_rng(seed + 88103)
    xi = rng.choice(np.array([-1, 1], dtype=np.int8), size=(N, n_boot))

    proj_add = ACM3WayProjector(mode="additive")
    proj_chain = ACM3WayProjector(mode="chain")
    proj_pair = ACM3WayProjector(mode="pairwise")

    res_add = run_acm_3way(
        X, y, proj_add, candidate_triads=triads, oof=oof,
        pair_list_in_oof=pair_list_in_oof, use_ld_balancing=use_ld_balancing,
        n_boot=n_boot, seed=seed, xi=xi, fast_max_only=fast_max_only,
        precomputed_stats=stats_orig, n_obs_random_starts=n_obs_random_starts,
        obs_polish_rounds=obs_polish_rounds, n_boot_random_starts=n_boot_random_starts,
    )

    orientations = (
        ("ij_given_k", (0, 1, 2)),
        ("ik_given_j", (0, 2, 1)),
        ("jk_given_i", (1, 2, 0)),
    )
    res_chain: Dict[str, Dict] = {}
    for o_idx, (label, perm) in enumerate(orientations):
        p_idx = _triad_perm_index(perm)
        inv_p = np.argsort(p_idx).astype(np.int32)
        stats_p = [permute_triad_cell_stats(st, perm) for st in stats_orig]
        ws_chain: List[List[np.ndarray]] = []
        fb_chain: List[Optional[Tuple[float, np.ndarray, np.ndarray, np.ndarray]]] = []
        for idx in range(M):
            v_add_perm = (BASIS_ADD_3WAY @ res_add["betas"][idx])[p_idx]
            b_ws = BASIS_CHAIN_3WAY.T @ v_add_perm
            nrm = float(np.linalg.norm(b_ws))
            b_unit = (b_ws / nrm) if nrm > 1e-12 else np.zeros(BASIS_CHAIN_3WAY.shape[1], dtype=np.float64)
            ws_chain.append([b_unit] if nrm > 1e-12 else [])
            fb_chain.append((
                float(res_add["t_obs"][idx]),
                res_add["projs"][idx][p_idx],
                b_unit,
                inv_p[res_add["ords"][idx]],
            ))
        res_chain[label] = run_acm_3way(
            X, y, proj_chain, candidate_triads=triads, oof=oof,
            pair_list_in_oof=pair_list_in_oof, use_ld_balancing=use_ld_balancing,
            n_boot=n_boot, seed=seed + 100 * (o_idx + 1), xi=xi, fast_max_only=fast_max_only,
            precomputed_stats=stats_p, warm_extra_starts=ws_chain,
            parent_fallbacks=fb_chain,
            n_obs_random_starts=n_obs_random_starts, obs_polish_rounds=obs_polish_rounds,
            n_boot_random_starts=n_boot_random_starts,
        )

    ws_pair: List[List[np.ndarray]] = []
    fb_pair: List[Optional[Tuple[float, np.ndarray, np.ndarray, np.ndarray]]] = []
    for idx in range(M):
        cand_ws = []
        best_c_sse = float("inf")
        best_fb: Optional[Tuple[float, np.ndarray, np.ndarray, np.ndarray]] = None
        for label, perm in orientations:
            p_idx = _triad_perm_index(perm)
            v_perm = BASIS_CHAIN_3WAY @ res_chain[label]["betas"][idx]
            v_orig = np.empty(64, dtype=np.float64)
            v_orig[p_idx] = v_perm
            b_ws = BASIS_PAIR_3WAY.T @ v_orig
            nrm = float(np.linalg.norm(b_ws))
            b_unit = (b_ws / nrm) if nrm > 1e-12 else np.zeros(BASIS_PAIR_3WAY.shape[1], dtype=np.float64)
            if nrm > 1e-12:
                cand_ws.append(b_unit)
            c_sse = float(res_chain[label]["t_obs"][idx])
            if c_sse < best_c_sse:
                best_c_sse = c_sse
                proj_orig = np.empty(64, dtype=np.float64)
                proj_orig[p_idx] = res_chain[label]["projs"][idx]
                ord_orig = p_idx[res_chain[label]["ords"][idx]]
                best_fb = (c_sse, proj_orig, b_unit, ord_orig)
        ws_pair.append(cand_ws)
        fb_pair.append(best_fb)

    res_pair = run_acm_3way(
        X, y, proj_pair, candidate_triads=triads, oof=oof,
        pair_list_in_oof=pair_list_in_oof, use_ld_balancing=use_ld_balancing,
        n_boot=n_boot, seed=seed + 500, xi=xi, fast_max_only=fast_max_only,
        precomputed_stats=stats_orig, warm_extra_starts=ws_pair,
        parent_fallbacks=fb_pair,
        n_obs_random_starts=n_obs_random_starts, obs_polish_rounds=obs_polish_rounds,
        n_boot_random_starts=n_boot_random_starts,
    )

    records: List[Dict] = []
    regimes: List[str] = []
    for idx, (i, j, k) in enumerate(triads):
        p_add = float(res_add["p_fwer_envelope"][idx])
        p_ij = float(res_chain["ij_given_k"]["p_fwer_envelope"][idx])
        p_ik = float(res_chain["ik_given_j"]["p_fwer_envelope"][idx])
        p_jk = float(res_chain["jk_given_i"]["p_fwer_envelope"][idx])
        p_pair = float(res_pair["p_fwer_envelope"][idx])
        reg = classify_scalefree_regime(p_add, p_ij, p_ik, p_jk, p_pair, alpha=alpha)
        regimes.append(reg)

        rec: Dict = {
            "triad": [int(i), int(j), int(k)],
            "t_add": float(res_add["t_obs"][idx]),
            "t_chain_ij_k": float(res_chain["ij_given_k"]["t_obs"][idx]),
            "t_chain_ik_j": float(res_chain["ik_given_j"]["t_obs"][idx]),
            "t_chain_jk_i": float(res_chain["jk_given_i"]["t_obs"][idx]),
            "t_pair": float(res_pair["t_obs"][idx]),
            "p_fwer_add": p_add,
            "p_fwer_chain_ij_k": p_ij,
            "p_fwer_chain_ik_j": p_ik,
            "p_fwer_chain_jk_i": p_jk,
            "p_fwer_pair": p_pair,
            "min_interior_active_64": int(stats_orig[idx]["n_interior_active_64"]),
            "regime": reg,
        }
        if include_fixed_link_anova:
            fl_ij = fixed_link_chain_anova_test(X, y, i, j, k)
            fl_ik = fixed_link_chain_anova_test(X, y, i, k, j)
            fl_jk = fixed_link_chain_anova_test(X, y, j, k, i)
            rec["fixed_link_p_ij_k"] = fl_ij["p_value"]
            rec["fixed_link_p_ij_k_bonf"] = min(1.0, fl_ij["p_value"] * max(M, 1))
            rec["fixed_link_p_ik_j_bonf"] = min(1.0, fl_ik["p_value"] * max(M, 1))
            rec["fixed_link_p_jk_i_bonf"] = min(1.0, fl_jk["p_value"] * max(M, 1))
        records.append(rec)

    regime_counts = {
        r: int(sum(1 for x in regimes if x == r))
        for r in (
            "R0_additive",
            "R1_single_edge",
            "R2_chain_fork",
            "R3_pairwise_triangle",
            "R4_irreducible_3way",
        )
    }

    return {
        "triads": triads,
        "alpha": alpha,
        "n_triads": M,
        "records": records,
        "regime_counts": regime_counts,
        "res_add": res_add,
        "res_chain": res_chain,
        "res_pair": res_pair,
    }


__all__ = [
    "BASIS_CHAIN_3WAY",
    "calibrate_triplet",
    "calibrate_twosample_triplet",
    "calibrate_weft_secant",
    "calibrate_weft_secant_excess",
    "classify_regime",
    "classify_scalefree_regime",
    "fit_ntf_kl",
    "fit_ntf_kl_batch",
    "fixed_link_chain_anova_test",
    "flattening_singular_values",
    "permute_triad_cell_stats",
    "run_scalefree_skeleton_triads",
    "scott_lp_3way_chain",
]
