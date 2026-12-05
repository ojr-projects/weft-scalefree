"""Track 01 (WEFT-Skeleton) v0.2: Order-2 (|S|=2) Diamond Pruning, Two-Sample 2x4^3
Dual Power/Calibration, and WEFT-Secant Mixture-vs-Synergy Gates.

Verifies all v0.2 gates from tracks/01_weft_skeleton.md:
  Gate 1 : |S|=2 (4x4x16 = 256 cells, 16 strata) exact Pythagorean identity (<1e-12),
           4-cycle double-stacked RNA hairpin diamond recovery (F1=1.0 vs Oracle-Fail
           |S|=1 F1=0.80), and 95%-conserved diamond sparsity stress test with
           mandatory `eff_stratum_n` reporting.
  Gate 2 : Two-Sample (2x4^3 = 128 cells) exact Pythagorean identity (<1e-12),
           Oracle-Fail Simpson/mediator leakage check (naive 2x4^2 WEFT explodes
           to ~1.00 while conditioned dual holds FWER <= 0.05), and clean power &
           orthogonality curves across N in [500, 50_000] for pure 2-body vs pure
           3-body differential interactions.
  Gate 3 : WEFT-Secant (Rank-2 KL-NTF + Q_NTF2 parametric bootstrap) separating
           hidden K=2 order-1 PWM mixtures (50/50 & 90/10 U2/U12-like) from
           3-body synergies not explained by K=2 mixtures (Z_4 parity AND adversarial binary XOR where
           4x16 matrix flattening rank is only 2!).

Outputs:
  workspaces/01_weft_skeleton/results/v02_gate_summary.json
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import chi2

from weft_skeleton import (
    cmi_only,
    count_triplet_table,
    permute_within_k_tables,
    pythagorean_decompose,
)
from weft_skeleton_v2 import (
    calibrate_twosample_triplet,
    calibrate_weft_secant,
    cmi_only_3way,
    count_quadruplet_table,
    count_twosample_triplet,
    flattening_singular_values,
    permute_within_s_tables,
    pythagorean_decompose_3way,
    stratum_diagnostics,
    twosample_pythagorean_decompose,
    twosample_unconditioned_2x4x4_g2,
)


# ===========================================================================
# Gate 1: Order-2 Conditioning (|S|=2, 16 Strata) on 4-Cycle Diamond Graphs
# ===========================================================================

def _sample_diamond_4site(
    n: int,
    rng: np.random.Generator,
    beta_wc: float = 1.8,
    beta_stack: float = 1.4,
    field: np.ndarray | None = None,
) -> np.ndarray:
    """Exact Boltzmann sample of a 4-cycle double-stacked RNA hairpin diamond:
        0 --(WC)-- 3
        |          |
      (stack)    (stack)
        |          |
        1 --(WC)-- 2
    True edges: (0,1), (1,2), (2,3), (0,3).
    Indirect diagonal shadows: (0,2) [sep by (1,3)] and (1,3) [sep by (0,2)].
    """
    grid = np.meshgrid(np.arange(4), np.arange(4), np.arange(4), np.arange(4), indexing="ij")
    x0, x1, x2, x3 = grid
    logits = (
        beta_wc * (((x0 + x3) == 3).astype(float) + ((x1 + x2) == 3).astype(float))
        + beta_stack * ((x0 == x1).astype(float) + (x2 == x3).astype(float))
    )
    if field is not None:
        # field shape (4,) applied to all 4 sites (allows 95% conservation & structural zero via -inf)
        logits = logits + field[x0] + field[x1] + field[x2] + field[x3]
    valid = np.isfinite(logits)
    probs = np.zeros_like(logits, dtype=np.float64)
    m = float(np.max(logits[valid]))
    probs[valid] = np.exp(logits[valid] - m)
    p_flat = probs.ravel()
    p_flat /= p_flat.sum()
    idx = rng.choice(256, size=n, p=p_flat)
    s0 = (idx >> 6) & 3
    s1 = (idx >> 4) & 3
    s2 = (idx >> 2) & 3
    s3 = idx & 3
    return np.stack([s0, s1, s2, s3], axis=1)


def _sample_skewed_conserved_diamond(n: int, rng: np.random.Generator) -> np.ndarray:
    """95%-conserved 4-cycle diamond with structural zero at symbol 3 (T) on sites 1,3
    (so conditioning set S=(1,3) has 95% conservation + structural zeros!).
    """
    # Exact Boltzmann 4-cycle on active alphabet {0, 1, 2} (symbol 3 = structural zero, -inf):
    # High field favoring state 0 yields ~92-95% conservation at every site while preserving
    # exact conditional independence (0 _|_ 2 | 1, 3) and (1 _|_ 3 | 0, 2)!
    grid = np.meshgrid(np.arange(4), np.arange(4), np.arange(4), np.arange(4), indexing="ij")
    x0, x1, x2, x3 = grid
    # Field: state 0 strongly favored, states 1,2 rare, state 3 structurally forbidden (-inf)
    f = np.array([0.0, -3.5, -3.9, -np.inf])
    # Pairwise cycle couplings on (0,1), (1,2), (2,3), (0,3) among active states
    beta = 1.6
    logits = (
        f[x0] + f[x1] + f[x2] + f[x3]
        + beta * (
            ((x0 == x1) & (x0 > 0)).astype(float)
            + ((x1 == x2) & (x1 > 0)).astype(float)
            + ((x2 == x3) & (x2 > 0)).astype(float)
            + ((x0 == x3) & (x0 > 0)).astype(float)
        )
    )
    valid = np.isfinite(logits)
    probs = np.zeros_like(logits, dtype=np.float64)
    probs[valid] = np.exp(logits[valid] - float(np.max(logits[valid])))
    p_flat = probs.ravel()
    p_flat /= p_flat.sum()
    idx = rng.choice(256, size=n, p=p_flat)
    return np.stack([(idx >> 6) & 3, (idx >> 4) & 3, (idx >> 2) & 3, idx & 3], axis=1)


def run_gate1_diamond_s2(seed: int = 201) -> dict:
    """Gate 1: |S|=2 exactness, 4-cycle diamond recovery vs |S|=1 oracle-fail,
    and 95%-conserved sparsity/eff_stratum_n stress test.
    """
    rng = np.random.default_rng(seed)
    true_edges = {(0, 1), (1, 2), (2, 3), (0, 3)}
    all_pairs = [(i, j) for i in range(4) for j in range(i + 1, 4)]
    alpha_prune = 0.01

    # Part 1A: 25 replicates of N=5,000 double-stacked RNA hairpin diamond
    n_reps_d = 25
    n_seq_d = 5000
    s1_f1s, s2_f1s = [], []
    s1_diag_fp, s2_diag_fp = 0, 0
    max_pyth_res_s2 = 0.0
    diag_s2_example = None

    for rep in range(n_reps_d):
        seqs = _sample_diamond_4site(n_seq_d, rng, beta_wc=1.8, beta_stack=1.4)
        edges_s1 = set()
        edges_s2 = set()
        for i, j in all_pairs:
            others = [u for u in range(4) if u != i and u != j]
            # Test |S|=1 pruning (try both single separators)
            pruned_s1 = False
            for k in others:
                tab1 = count_triplet_table(seqs[:, i], seqs[:, j], seqs[:, k])
                obs_c1 = float(cmi_only(tab1))
                p_tabs1 = permute_within_k_tables(tab1, 300, rng)
                p1 = float((1 + np.sum(cmi_only(p_tabs1) >= obs_c1 - 1e-15)) / 301.0)
                if p1 > alpha_prune:
                    pruned_s1 = True
                    break
            if not pruned_s1:
                edges_s1.add((i, j))

            # Test |S|=2 pruning (condition on S = (others[0], others[1]))
            tab2 = count_quadruplet_table(seqs[:, i], seqs[:, j], seqs[:, others[0]], seqs[:, others[1]])
            dec2 = pythagorean_decompose_3way(tab2, tol=1e-15, max_iter=2000, exact_facial_lp=True)
            max_pyth_res_s2 = max(max_pyth_res_s2, float(dec2["pyth_res"]))
            p_tabs2 = permute_within_s_tables(tab2, 300, rng)
            p2 = float((1 + np.sum(cmi_only_3way(p_tabs2) >= float(dec2["cmi"]) - 1e-15)) / 301.0)
            if p2 <= alpha_prune:
                edges_s2.add((i, j))
            if rep == 0 and (i, j) == (0, 2):
                diag_s2_example = {
                    "cmi": round(float(dec2["cmi"]), 6),
                    "delta2": round(float(dec2["delta2"]), 6),
                    "d3_plus": round(float(dec2["d3_plus"]), 6),
                    "pyth_res": float(dec2["pyth_res"]),
                    "p_cmi_s2": round(p2, 4),
                    "stratum_diag": stratum_diagnostics(tab2),
                }

        def _f1(pred: set[tuple[int, int]]) -> float:
            tp = len(pred & true_edges)
            fp = len(pred - true_edges)
            fn = len(true_edges - pred)
            return (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0

        s1_f1s.append(_f1(edges_s1))
        s2_f1s.append(_f1(edges_s2))
        s1_diag_fp += len(edges_s1 - true_edges)
        s2_diag_fp += len(edges_s2 - true_edges)

    # Part 1B: 95%-conserved diamond sparsity stress test across N in [500, 2000, 5000, 20000]
    sparsity_curve = []
    max_pyth_skewed_s2 = 0.0
    n_reps_sp = 200
    for n_sp in [500, 2000, 5000, 20000]:
        null_fpr = 0
        true_edge_power = 0
        eff_ns, n_infs, n_per_dfs, maj_cons = [], [], [], []
        for rep_sp in range(n_reps_sp):
            seqs = _sample_skewed_conserved_diamond(n_sp, rng)
            maj_cons.append(float(np.mean(seqs == 0)))
            # Null indirect diagonal (0, 2 | 1, 3): exact conditional independence!
            tab_null = count_quadruplet_table(seqs[:, 0], seqs[:, 2], seqs[:, 1], seqs[:, 3])
            # Verify exact Pythagorean residual on first 50 tables per N (200 skewed 16-stratum tables total)
            if rep_sp < 50:
                dec_n = pythagorean_decompose_3way(tab_null, tol=1e-15, max_iter=2000, exact_facial_lp=True)
                max_pyth_skewed_s2 = max(max_pyth_skewed_s2, float(dec_n["pyth_res"]))
                cmi_n = float(dec_n["cmi"])
            else:
                cmi_n = float(cmi_only_3way(tab_null))
            pt_n = permute_within_s_tables(tab_null, 200, rng)
            p_n = float((1 + np.sum(cmi_only_3way(pt_n) >= cmi_n - 1e-15)) / 201.0)
            if p_n <= 0.05:
                null_fpr += 1

            # True direct edge (0, 1 | 2, 3)
            tab_true = count_quadruplet_table(seqs[:, 0], seqs[:, 1], seqs[:, 2], seqs[:, 3])
            cmi_t = float(cmi_only_3way(tab_true))
            pt_t = permute_within_s_tables(tab_true, 200, rng)
            p_t = float((1 + np.sum(cmi_only_3way(pt_t) >= cmi_t - 1e-15)) / 201.0)
            if p_t <= 0.05:
                true_edge_power += 1

            sd = stratum_diagnostics(tab_null)
            eff_ns.append(sd["eff_stratum_n"])
            n_infs.append(sd["n_informative_strata"])
            n_per_dfs.append(sd["n_per_active_df"])

        sparsity_curve.append({
            "n_seq": n_sp,
            "n_reps": n_reps_sp,
            "mean_major_allele_freq": round(float(np.mean(maj_cons)), 4),
            "null_diag_fpr_alpha05": round(null_fpr / n_reps_sp, 4),
            "true_edge_power_alpha05": round(true_edge_power / n_reps_sp, 4),
            "mean_eff_stratum_n": round(float(np.mean(eff_ns)), 2),
            "mean_n_informative_strata": round(float(np.mean(n_infs)), 2),
            "mean_n_per_active_df": round(float(np.mean(n_per_dfs)), 2),
        })

    gate1_pass = (
        max_pyth_res_s2 < 1e-12
        and max_pyth_skewed_s2 < 1e-12
        and float(np.mean(s2_f1s)) >= 0.98
        and float(np.mean(s1_f1s)) <= 0.85  # Oracle-fail: |S|=1 fails to prune diamond!
        and all(row["null_diag_fpr_alpha05"] <= 0.075 for row in sparsity_curve)
        and sparsity_curve[-1]["true_edge_power_alpha05"] >= 0.95
    )

    return {
        "n_reps_diamond": n_reps_d,
        "max_pyth_res_diamond_s2": max_pyth_res_s2,
        "max_pyth_res_skewed_s2": max_pyth_skewed_s2,
        "s2_diamond_mean_f1": round(float(np.mean(s2_f1s)), 4),
        "s2_total_diag_fp": int(s2_diag_fp),
        "oracle_fail_s1_diamond_mean_f1": round(float(np.mean(s1_f1s)), 4),
        "oracle_fail_s1_total_diag_fp": int(s1_diag_fp),
        "diag_s2_example": diag_s2_example,
        "conserved_diamond_sparsity_curve": sparsity_curve,
        "gate1_pass": bool(gate1_pass),
    }


# ===========================================================================
# Gate 2: Two-Sample (2 x 4^3) Dual Exactness, Oracle-Fail, & Power Curve
# ===========================================================================

def _gen_twosample_mediator_null(n: int, rng: np.random.Generator) -> np.ndarray:
    """Simpson's / Mediator Leakage Null:
    Background is Markov chain i - k - j (stay=0.78).
    Label Y depends ONLY on X_k and additive (i,k) + (j,k) terms (ZERO direct (i,j) or 3-body term!):
        logit P(Y=1 | a, b, c) = -1.8 + 3.6*1[c in {0,2}] + 1.0*1[a==c] + 1.0*1[b==c]
    Exact population Delta^{(2)}_{Y;ij|k} = 0 and D_3^Y = 0,
    YET marginalizing out k induces massive fake unconditioned 2x4^2 (Y, i, j) interaction!
    """
    xk = rng.integers(0, 4, size=n)
    def _step(parent):
        keep = rng.random(n) < 0.78
        return np.where(keep, parent, (parent + rng.integers(1, 4, size=n)) & 3)
    xi = _step(xk)
    xj = _step(xk)
    eta = -1.8 + 3.6 * ((xk == 0) | (xk == 2)).astype(float) + 1.0 * (xi == xk) + 1.0 * (xj == xk)
    p1 = 1.0 / (1.0 + np.exp(-eta))
    y = (rng.random(n) < p1).astype(np.int64)
    return count_twosample_triplet(y, xi, xj, xk)


def _gen_twosample_pure_2body(n: int, rng: np.random.Generator, beta_ij: float = 0.85) -> np.ndarray:
    """Pure 2-body differential edge (Delta^{(2)}_{Y;ij|k} > 0, exact population D_3^Y = 0)."""
    xk = rng.integers(0, 4, size=n)
    xi = np.where(rng.random(n) < 0.45, xk, rng.integers(0, 4, size=n))
    xj = np.where(rng.random(n) < 0.45, xk, rng.integers(0, 4, size=n))
    eta = -0.35 + beta_ij * ((xi + xj) == 3).astype(float) + 0.6 * ((xk == 0) | (xk == 2)).astype(float)
    p1 = 1.0 / (1.0 + np.exp(-eta))
    y = (rng.random(n) < p1).astype(np.int64)
    return count_twosample_triplet(y, xi, xj, xk)


def _gen_twosample_pure_3body(n: int, rng: np.random.Generator, gamma_ijk: float = 1.15) -> np.ndarray:
    """Pure 3-body differential synergy (exact population Delta^{(2)}_{Y;ij|k} = 0, D_3^Y > 0)."""
    xi = rng.integers(0, 4, size=n)
    xj = rng.integers(0, 4, size=n)
    xk = rng.integers(0, 4, size=n)
    eta = -0.30 + gamma_ijk * (((xi + xj + xk) % 4) == 0).astype(float)
    p1 = 1.0 / (1.0 + np.exp(-eta))
    y = (rng.random(n) < p1).astype(np.int64)
    return count_twosample_triplet(y, xi, xj, xk)


def run_gate2_twosample(seed: int = 202) -> dict:
    """Gate 2: Two-Sample 2x4^3 exactness, mediator-leakage oracle-fail, and power curve N in [500, 50k]."""
    rng = np.random.default_rng(seed)
    alpha = 0.05
    max_pyth_res = 0.0

    # Part 2A: Mediator-Leakage Null Calibration + Oracle-Fail (200 reps, N=5,000)
    n_null_reps = 200
    n_null = 5000
    rej_g_cond, rej_d2_y, rej_d3_y, rej_uncond_naive = 0, 0, 0, 0
    for _ in range(n_null_reps):
        tab = _gen_twosample_mediator_null(n_null, rng)
        cal = calibrate_twosample_triplet(tab, n_boot=150, rng=rng, jeffreys_alpha=0.5)
        max_pyth_res = max(max_pyth_res, cal["pyth_res"])
        if cal["p_g_cond"] <= alpha:
            rej_g_cond += 1
        if cal["p_delta2_y"] <= alpha:
            rej_d2_y += 1
        if cal["p_d3_y"] <= alpha:
            rej_d3_y += 1
        # Oracle-Fail: naive unconditioned 2x4^2 WEFT (marginalizing out X_k) vs chi^2_9
        g2_uncond = 2.0 * n_null * twosample_unconditioned_2x4x4_g2(tab)
        if float(chi2.sf(g2_uncond, df=9)) <= alpha:
            rej_uncond_naive += 1

    null_summary = {
        "n_seq": n_null,
        "n_reps": n_null_reps,
        "cond_g_fpr": round(rej_g_cond / n_null_reps, 4),
        "cond_delta2_y_fpr": round(rej_d2_y / n_null_reps, 4),
        "cond_d3_y_fpr": round(rej_d3_y / n_null_reps, 4),
        "oracle_fail_unconditioned_2x4x4_fpr": round(rej_uncond_naive / n_null_reps, 4),
    }

    # Part 2B: Power & Orthogonality Curve across N in [500, 1000, 2000, 5000, 10000, 25000, 50000]
    n_grid = [500, 1000, 2000, 5000, 10000, 25000, 50000]
    n_pwr_reps = 50
    power_curve = []

    for n_val in n_grid:
        p2_det_d2, p2_fp_d3 = 0, 0
        p3_det_d3, p3_fp_d2 = 0, 0
        eff_ns_2, eff_ns_3 = [], []

        for _ in range(n_pwr_reps):
            # Pure 2-body differential edge
            t2 = _gen_twosample_pure_2body(n_val, rng, beta_ij=0.85)
            c2 = calibrate_twosample_triplet(t2, n_boot=120, rng=rng, jeffreys_alpha=0.5)
            max_pyth_res = max(max_pyth_res, c2["pyth_res"])
            if c2["p_delta2_y"] <= alpha:
                p2_det_d2 += 1
            if c2["p_d3_y"] <= alpha:
                p2_fp_d3 += 1
            eff_ns_2.append(stratum_diagnostics(t2[0] + t2[1])["eff_stratum_n"])

            # Pure 3-body differential synergy
            t3 = _gen_twosample_pure_3body(n_val, rng, gamma_ijk=1.15)
            c3 = calibrate_twosample_triplet(t3, n_boot=120, rng=rng, jeffreys_alpha=0.5)
            max_pyth_res = max(max_pyth_res, c3["pyth_res"])
            if c3["p_d3_y"] <= alpha:
                p3_det_d3 += 1
            if c3["p_delta2_y"] <= alpha:
                p3_fp_d2 += 1
            eff_ns_3.append(stratum_diagnostics(t3[0] + t3[1])["eff_stratum_n"])

        power_curve.append({
            "n_seq": n_val,
            "n_reps": n_pwr_reps,
            "pure2_delta2_power": round(p2_det_d2 / n_pwr_reps, 4),
            "pure2_d3_fpr": round(p2_fp_d3 / n_pwr_reps, 4),
            "pure3_d3_power": round(p3_det_d3 / n_pwr_reps, 4),
            "pure3_delta2_fpr": round(p3_fp_d2 / n_pwr_reps, 4),
            "mean_eff_stratum_n_pure2": round(float(np.mean(eff_ns_2)), 1),
            "mean_eff_stratum_n_pure3": round(float(np.mean(eff_ns_3)), 1),
        })

    # Verify nominal calibration on mediator null (n_reps=200 => MC SE=0.015),
    # oracle-fail unconditioned explosion, and clean power + orthogonality at N >= 2000 (eff_stratum_n >= 500)
    gate2_pass = (
        max_pyth_res < 1e-12
        and null_summary["cond_g_fpr"] <= 0.075
        and null_summary["cond_delta2_y_fpr"] <= 0.075
        and null_summary["cond_d3_y_fpr"] <= 0.075
        and null_summary["oracle_fail_unconditioned_2x4x4_fpr"] >= 0.90
        and power_curve[-1]["pure2_delta2_power"] >= 0.95
        and power_curve[-1]["pure3_d3_power"] >= 0.95
        and np.mean([r["pure2_d3_fpr"] for r in power_curve if r["n_seq"] >= 1000]) <= 0.075
        and np.mean([r["pure3_delta2_fpr"] for r in power_curve if r["n_seq"] >= 1000]) <= 0.075
    )

    return {
        "max_pyth_res": max_pyth_res,
        "mediator_null": null_summary,
        "power_curve": power_curve,
        "gate2_pass": bool(gate2_pass),
    }


# ===========================================================================
# Gate 3: WEFT-Secant — Hidden K=2 PWM Mixture vs. Irreducible 3-Body Synergy
# ===========================================================================

def _gen_k2_pwm_mixture(n: int, rng: np.random.Generator, pi1: float = 0.5) -> np.ndarray:
    """Hidden K=2 mixture of two independent order-1 PWMs (zero within-subtype epistasis!)."""
    # Subtype 1: prefers (A, G, C); Subtype 2: prefers (T, C, G) — strong Simpson's D_3!
    u1 = np.array([0.70, 0.10, 0.10, 0.10])
    v1 = np.array([0.10, 0.10, 0.70, 0.10])
    w1 = np.array([0.10, 0.70, 0.10, 0.10])

    u2 = np.array([0.10, 0.10, 0.10, 0.70])
    v2 = np.array([0.10, 0.70, 0.10, 0.10])
    w2 = np.array([0.10, 0.10, 0.70, 0.10])

    p_mix = pi1 * np.einsum("a,b,c->abc", u1, v1, w1) + (1.0 - pi1) * np.einsum("a,b,c->abc", u2, v2, w2)
    p_flat = p_mix.ravel()
    p_flat /= p_flat.sum()
    return rng.multinomial(n, p_flat).reshape(4, 4, 4).astype(np.float64)


def _gen_z4_synergy_table(n: int, rng: np.random.Generator, gamma: float = 1.4) -> np.ndarray:
    a, b, c = np.meshgrid(np.arange(4), np.arange(4), np.arange(4), indexing="ij")
    logits = gamma * (((a + b + c) % 4) == 0).astype(float)
    p = np.exp(logits - logits.max()).ravel()
    p /= p.sum()
    return rng.multinomial(n, p).reshape(4, 4, 4).astype(np.float64)


def _gen_binary_xor_synergy_table(n: int, rng: np.random.Generator, gamma: float = 1.4) -> np.ndarray:
    """Adversarial Binary Purine/Pyrimidine XOR 3-body synergy!
    All three 4x16 matrix flattenings have exact algebraic rank = 2 (sigma_3 = 0!),
    so naive matrix-flattening SVD is COMPLETELY BLIND, whereas non-negative Rank-2
    KL-NTF (WEFT-Secant) has strictly positive residual (non-negative rank = 4 > 2)!
    """
    a, b, c = np.meshgrid(np.arange(4), np.arange(4), np.arange(4), indexing="ij")
    ry_a = (a % 2)
    ry_b = (b % 2)
    ry_c = (c % 2)
    logits = gamma * (((ry_a + ry_b + ry_c) % 2) == 0).astype(float)
    p = np.exp(logits - logits.max()).ravel()
    p /= p.sum()
    return rng.multinomial(n, p).reshape(4, 4, 4).astype(np.float64)


def run_gate3_secant(seed: int = 203, n_seq: int = 5000, n_reps: int = 40) -> dict:
    """Gate 3: WEFT-Secant separating K=2 mixtures (50/50 & 90/10) from non-K2 3-body synergies
    (Z_4 parity & adversarial rank-2-flattening binary XOR).
    """
    rng = np.random.default_rng(seed)
    alpha = 0.05

    # First verify exact analytical population properties of all 4 regimes
    pop_checks = {}
    u1, v1, w1 = np.array([0.7, 0.1, 0.1, 0.1]), np.array([0.1, 0.1, 0.7, 0.1]), np.array([0.1, 0.7, 0.1, 0.1])
    u2, v2, w2 = np.array([0.1, 0.1, 0.1, 0.7]), np.array([0.1, 0.7, 0.1, 0.1]), np.array([0.1, 0.1, 0.7, 0.1])
    p_m50 = 0.5 * np.einsum("a,b,c->abc", u1, v1, w1) + 0.5 * np.einsum("a,b,c->abc", u2, v2, w2)
    p_m90 = 0.9 * np.einsum("a,b,c->abc", u1, v1, w1) + 0.1 * np.einsum("a,b,c->abc", u2, v2, w2)
    a, b, c = np.meshgrid(np.arange(4), np.arange(4), np.arange(4), indexing="ij")
    p_z4 = np.exp(1.4 * (((a + b + c) % 4) == 0))
    p_z4 /= p_z4.sum()
    p_xor = np.exp(1.4 * ((((a % 2) + (b % 2) + (c % 2)) % 2) == 0))
    p_xor /= p_xor.sum()

    for name, p_pop in [("mix2_balanced", p_m50), ("mix2_90_10", p_m90), ("synergy_z4", p_z4), ("synergy_bin_xor", p_xor)]:
        dec = pythagorean_decompose(p_pop, tol=1e-15, max_iter=2000)
        sv = flattening_singular_values(p_pop)
        pop_checks[name] = {
            "pop_d3": round(float(dec["d3"]), 6),
            "pop_max_sigma3": round(sv["max_sigma3"], 6),
        }

    regimes = [
        ("mix2_balanced", False, lambda r: _gen_k2_pwm_mixture(n_seq, r, pi1=0.50)),
        ("mix2_90_10", False, lambda r: _gen_k2_pwm_mixture(n_seq, r, pi1=0.90)),
        ("synergy_z4", True, lambda r: _gen_z4_synergy_table(n_seq, r, gamma=1.4)),
        ("synergy_bin_xor", True, lambda r: _gen_binary_xor_synergy_table(n_seq, r, gamma=1.4)),
    ]

    summary = {}
    tp, fp, fn = 0, 0, 0
    for name, is_true_synergy, gen_fn in regimes:
        d3_calls = 0
        secant_calls = 0
        sigma3_vals = []
        ntf_kls = []

        for _ in range(n_reps):
            tab = gen_fn(rng)
            # Check naive D_3 (via parametric Q_pair bootstrap or 2*N*D_3 vs chi^2_27)
            dec = pythagorean_decompose(tab, tol=1e-12, max_iter=500, exact_facial_lp=False)
            g2_d3 = 2.0 * n_seq * float(dec["d3"])
            if float(chi2.sf(g2_d3, df=27)) <= alpha:
                d3_calls += 1

            # WEFT-Secant calibrated test
            sec = calibrate_weft_secant(tab, rank=2, n_boot=100, n_restarts_obs=20, n_restarts_boot=8, rng=rng)
            sigma3_vals.append(sec["max_sigma3"])
            ntf_kls.append(sec["ntf_kl_residual"])
            called = sec["p_secant"] <= alpha
            if called:
                secant_calls += 1

            if is_true_synergy:
                if called:
                    tp += 1
                else:
                    fn += 1
            else:
                if called:
                    fp += 1

        summary[name] = {
            "is_true_synergy": is_true_synergy,
            "n_reps": n_reps,
            "oracle_fail_naive_d3_call_rate": round(d3_calls / n_reps, 4),
            "weft_secant_call_rate": round(secant_calls / n_reps, 4),
            "mean_ntf2_kl_residual": round(float(np.mean(ntf_kls)), 6),
            "mean_max_sigma3": round(float(np.mean(sigma3_vals)), 6),
        }

    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0

    gate3_pass = (
        f1 >= 0.95
        and summary["mix2_balanced"]["oracle_fail_naive_d3_call_rate"] >= 0.95
        and summary["mix2_90_10"]["oracle_fail_naive_d3_call_rate"] >= 0.95
        and summary["mix2_balanced"]["weft_secant_call_rate"] <= 0.10
        and summary["mix2_90_10"]["weft_secant_call_rate"] <= 0.10
        and summary["synergy_z4"]["weft_secant_call_rate"] >= 0.95
        and summary["synergy_bin_xor"]["weft_secant_call_rate"] >= 0.95
        and pop_checks["synergy_bin_xor"]["pop_max_sigma3"] < 1e-12
    )

    return {
        "n_seq": n_seq,
        "n_reps_per_regime": n_reps,
        "population_checks": pop_checks,
        "regimes": summary,
        "overall_synergy_vs_mixture": {
            "tp": tp, "fp": fp, "fn": fn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        },
        "gate3_pass": bool(gate3_pass),
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=== WEFT-Skeleton v0.2 Gates (|S|=2 Diamond + Two-Sample 2x4^3 + WEFT-Secant) ===")

    t1 = time.perf_counter()
    g1 = run_gate1_diamond_s2(seed=201)
    print(f"[Gate 1] |S|=2 Diamond Pruning & Sparsity ({time.perf_counter() - t1:.2f}s):")
    print(f"  max_pyth_res: diamond={g1['max_pyth_res_diamond_s2']:.2e}, skewed={g1['max_pyth_res_skewed_s2']:.2e}")
    print(f"  |S|=2 diamond F1 = {g1['s2_diamond_mean_f1']} (diag FP={g1['s2_total_diag_fp']}) vs "
          f"Oracle-Fail |S|=1 F1 = {g1['oracle_fail_s1_diamond_mean_f1']} (diag FP={g1['oracle_fail_s1_total_diag_fp']})")
    for row in g1["conserved_diamond_sparsity_curve"]:
        print(f"    N={row['n_seq']:5d} (maj={row['mean_major_allele_freq']:.3f}): null_FPR={row['null_diag_fpr_alpha05']:.3f}, "
              f"true_pwr={row['true_edge_power_alpha05']:.3f}, eff_stratum_n={row['mean_eff_stratum_n']:.1f}, n/df={row['mean_n_per_active_df']:.1f}")
    print(f"  Gate 1 PASS = {g1['gate1_pass']}")

    t2 = time.perf_counter()
    g2 = run_gate2_twosample(seed=202)
    print(f"[Gate 2] Two-Sample 2x4^3 Dual ({time.perf_counter() - t2:.2f}s):")
    print(f"  max_pyth_res = {g2['max_pyth_res']:.2e}")
    mn = g2["mediator_null"]
    print(f"  Mediator Null (N=5k): G_cond FPR={mn['cond_g_fpr']}, Delta2_Y FPR={mn['cond_delta2_y_fpr']}, "
          f"D3_Y FPR={mn['cond_d3_y_fpr']} | Oracle-Fail uncond 2x4^2 FPR={mn['oracle_fail_unconditioned_2x4x4_fpr']}")
    for row in g2["power_curve"]:
        print(f"    N={row['n_seq']:5d}: pure2 [pwr_D2={row['pure2_delta2_power']:.3f}, fpr_D3={row['pure2_d3_fpr']:.3f}] | "
              f"pure3 [pwr_D3={row['pure3_d3_power']:.3f}, fpr_D2={row['pure3_delta2_fpr']:.3f}] (eff_n={row['mean_eff_stratum_n_pure2']:.0f})")
    print(f"  Gate 2 PASS = {g2['gate2_pass']}")

    t3 = time.perf_counter()
    g3 = run_gate3_secant(seed=203, n_seq=5000, n_reps=40)
    print(f"[Gate 3] WEFT-Secant Mixture vs. Synergy ({time.perf_counter() - t3:.2f}s):")
    for name, r in g3["regimes"].items():
        pc = g3["population_checks"][name]
        print(f"  {name:16s}: pop_D3={pc['pop_d3']:.4f}, pop_s3={pc['pop_max_sigma3']:.4f} | "
              f"naive_D3={r['oracle_fail_naive_d3_call_rate']:.3f} -> WEFT-Secant={r['weft_secant_call_rate']:.3f} (KL={r['mean_ntf2_kl_residual']:.5f})")
    ov = g3["overall_synergy_vs_mixture"]
    print(f"  WEFT-Secant F1 = {ov['f1']} (TP={ov['tp']}, FP={ov['fp']}, FN={ov['fn']}) | Gate 3 PASS = {g3['gate3_pass']}")

    elapsed = round(time.perf_counter() - t0, 2)
    all_pass = bool(g1["gate1_pass"] and g2["gate2_pass"] and g3["gate3_pass"])
    print(f"\nALL v0.2 GATES PASS: {all_pass}  (total wall time: {elapsed}s)")

    out = {
        "version": "v0.2",
        "elapsed_seconds": elapsed,
        "all_gates_pass": all_pass,
        "gate1_diamond_s2": g1,
        "gate2_twosample": g2,
        "gate3_secant": g3,
    }
    out_path = Path(__file__).resolve().parent.parent / "results" / "v02_gate_summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
