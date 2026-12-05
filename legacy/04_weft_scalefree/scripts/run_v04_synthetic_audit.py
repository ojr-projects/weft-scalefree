#!/usr/bin/env python3
"""WEFT-ScaleFree (Track 04) v0.4 AUDIT 1 Pass-2 Unified Synthetic & Boundary Suite.

Addresses AUDIT 1 Pass-1 steers T04-S1, T04-S2, T04-S3 (with O.J.R.-waived compute scopes):
  1. Unit & Exactness Parity Checks (Gram-NNLS, fast basis, lower-abort=0, 12-LP & 37-LP,
     T_pair <= T_add on identical (mu, W), global draw-index parity, n_c==1 masking).
  2. Deployed-Path Cone-Boundary Suite (fresh pre-declared seed 20260401):
     - Runs ACTUAL deployed run_acm_l2 (observation-level wild bootstrap + deployed kappa):
       B1/B2/B3 (R=150 each), B4_70pct_dead_floor (R=500).
     - Runs ACTUAL deployed run_acm_3way(mode="pairwise") on B4_3way_70pct_dead_floor (R=200).
     - Outside-Site-Pair Null (N=20,000, R=25) testing s_rest DR balancing for 2-way & 3-way ACM
       when strong Order-2 pairs link target sites to outside sites under a steep sigmoid.
  3. All 10 Two-Way Monotonic Nulls (N01-N10, R=100 each) + 3 Alternatives (Alt1-Alt3, R=50 each):
     - Naive WEFT_ANOVA oracle-fail in EVERY null.
     - Per-null empirical FWER + exact Clopper-Pearson 95% CIs (never pooled-only).
  4. 4^3 Three-Way Gate (Null3A, Null3B, Alt3A, Alt3B, R=50 each, L=8, 56 triads):
     - Naive unstratified OLS 3-way & phi1-only GE3 oracle-fails on BOTH Null3A and Null3B.
     - Frozen v0.4 engine (with OOF-CV guard) + Clopper-Pearson 95% CIs.

Writes:
  workspaces/04_weft_scalefree/results/v04_synthetic_audit.json (with git commit provenance)
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from itertools import combinations
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from scipy.optimize import nnls
from scipy.special import expit
from scipy.stats import beta as beta_dist

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from acm_cone import ACM4x4Projector
from acm_cone_3way import (
    ACM3WayProjector,
    compute_triad_cell_stats,
    run_acm_3way,
    scott_lp_3way_additive,
    scott_lp_3way_pairwise,
)
from run_v01_gate import (
    ALT_LIST,
    NULL_LIST,
    build_additive_index,
    generate_alt_dataset,
    generate_null_dataset,
)
from run_v02_synthetic_gate import generate_3way_dataset
from scalefree_engine import (
    _fast_orthonormal_basis,
    _gram_nnls,
    _pair_interaction_cols,
    _sandwich_wald_and_boot,
    _triad_interaction_cols,
    compute_pair_cell_stats,
    encode_additive_design,
    eval_ispline_basis,
    fit_oof_generic_sim,
    fit_oof_sim,
    make_quantile_knots,
    run_acm_l2,
    run_carlson_rank_inversion,
    run_ge_weft_3way_stepdown,
    run_ge_weft_stepdown,
    run_weft_anova,
)

RESULTS_DIR = SCRIPT_DIR.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def get_git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(SCRIPT_DIR), text=True
        ).strip()
    except Exception:
        return "unknown"


def cp_ci95(k: int, n: int) -> Dict:
    """Exact Clopper-Pearson 95% confidence interval for binomial proportion k/n."""
    rate = float(k) / float(n) if n > 0 else 0.0
    lo = 0.0 if k == 0 else float(beta_dist.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(0.975, k + 1, n - k))
    return {"k": int(k), "n": int(n), "rate": round(rate, 4), "cp95_lo": round(lo, 4), "cp95_hi": round(hi, 4)}


# =============================================================================
# 1. Unit & Parity Verification
# =============================================================================

def run_unit_checks(proj_2way: ACM4x4Projector, proj_3add: ACM3WayProjector, proj_3pair: ACM3WayProjector) -> Dict:
    rng = np.random.default_rng(20260401)

    # 1a. Gram-NNLS vs direct nnls
    phi = rng.normal(size=4000)
    y = expit(2.5 * phi) + 0.1 * rng.normal(size=4000)
    knots = make_quantile_knots(phi, n_knots=20)
    I_mat, _ = eval_ispline_basis(phi, knots)
    I_mean = I_mat.mean(axis=0)
    coef_dir, _ = nnls(I_mat - I_mean, y - y.mean())
    c0_dir = float(y.mean() - I_mean @ coef_dir)
    c0_g, coef_g = _gram_nnls(I_mat, y, weights=None)
    gram_nnls_err = float(np.max(np.abs((c0_dir + I_mat @ coef_dir) - (c0_g + I_mat @ coef_g))))
    assert gram_nnls_err < 1e-9

    # 1b. Chunked orthonormal basis vs SVD
    U_big = rng.normal(size=(30000, 32))
    U_big[:, -1] = U_big[:, 0] + 0.5 * U_big[:, 1]
    Q_fast = _fast_orthonormal_basis(U_big, tol=1e-9)
    orth_err = float(np.max(np.abs(Q_fast.T @ Q_fast - np.eye(Q_fast.shape[1]))))
    u_svd, s_svd, _ = np.linalg.svd(U_big, full_matrices=False)
    Q_svd = u_svd[:, s_svd > 1e-9 * s_svd[0]]
    v_test = rng.normal(size=30000)
    proj_err = float(np.max(np.abs(Q_fast @ (Q_fast.T @ v_test) - Q_svd @ (Q_svd.T @ v_test))))
    assert orth_err < 1e-11 and proj_err < 1e-10

    # 1c. 4x4 lower-abort exact parity
    Yb = rng.normal(size=(200, 16))
    W16 = rng.uniform(0.5, 3.0, size=16)
    exact16 = proj_2way.project_batch(Yb, W16)
    tau16 = float(np.quantile(exact16, 0.75))
    abort16 = proj_2way.project_batch_lower_abort(Yb, W16, lower_abort=tau16, hint_state=(0, 0, 0))
    lower_abort_mismatches = int(np.sum((exact16 >= tau16) != (abort16 >= tau16)))
    assert lower_abort_mismatches == 0

    # 1d. 12-LP & 37-LP exact separation + warm-start T_pair <= T_add on identical (mu, W)
    a = np.array([0.0, 0.7, 1.8, 3.1])
    b = np.array([0.0, 0.4, 1.3, 2.5])
    c = np.array([0.0, 0.9, 1.5, 2.9])
    M_add = expit(0.8 * (a[:, None, None] + b[None, :, None] + c[None, None, :] - 4.0))
    H12 = np.zeros((4, 4))
    H12[0, 3] = H12[3, 0] = H12[1, 2] = H12[2, 1] = 2.0
    M_pair = expit(1.2 * (a[:, None, None] + b[None, :, None] + c[None, None, :] + H12[:, :, None] - 4.0))
    par = np.array([-1.0, 1.0, -1.0, 1.0])
    M_xor = expit(0.2 * (a[:, None, None] + b[None, :, None] + c[None, None, :]) + 2.5 * (par[:, None, None] * par[None, :, None] * par[None, None, :]))
    assert scott_lp_3way_additive(M_add)[0] and scott_lp_3way_pairwise(M_add)[0]
    assert (not scott_lp_3way_additive(M_pair)[0]) and scott_lp_3way_pairwise(M_pair)[0]
    assert (not scott_lp_3way_additive(M_xor)[0]) and (not scott_lp_3way_pairwise(M_xor)[0])

    W64 = rng.uniform(0.5, 2.0, size=64)
    Y_noisy = M_xor.ravel() + 0.15 * rng.normal(size=64)
    t_add, _, beta_add, _ = proj_3add.project(Y_noisy, W64, seed=7)
    beta_warm = np.zeros(36, dtype=np.float64)
    beta_warm[:9] = beta_add
    t_pair, _, _, _ = proj_3pair.project(Y_noisy, W64, seed=7, extra_starts=[beta_warm])
    assert t_pair <= t_add + 1e-10, f"Nested violation: t_pair={t_pair} > t_add={t_add}"

    # 1e. Global draw-index invariance for project_batch (T04-S7)
    Yb64 = Y_noisy[None, :] + 0.1 * rng.normal(size=(12, 64))
    all_sse = proj_3pair.project_batch(Yb64, W64, n_random_starts=2, seed=99, draw_ids=np.arange(12, dtype=np.int32))
    sub_ids = np.array([2, 7, 11], dtype=np.int32)
    sub_sse = proj_3pair.project_batch(Yb64[sub_ids], W64, n_random_starts=2, seed=99, draw_ids=sub_ids)
    draw_id_max_diff = float(np.max(np.abs(all_sse[sub_ids] - sub_sse)))
    assert draw_id_max_diff < 1e-12

    # 1f. 2-way n_c == 1 masking check (T04-S13)
    X_sp = rng.integers(0, 4, size=(400, 2), dtype=np.int32)
    mask_00 = (X_sp[:, 0] == 0) & (X_sp[:, 1] == 0)
    idx_00 = np.flatnonzero(mask_00)
    if len(idx_00) > 1:
        X_sp[idx_00[1:], 0] = 1  # leave exactly 1 obs in cell (0,0)
    y_sp = rng.normal(size=400)
    _, var_sp, _, _, rc_sp = compute_pair_cell_stats(X_sp, y_sp, 0, 1, oof=None, use_ld_balancing=False)
    assert var_sp[0, 0] > 1e9 * float(np.median(var_sp)), f"n_c==1 cell not masked: {var_sp[0,0]}"
    assert rc_sp[idx_00[0]] == 0.0

    return {
        "gram_nnls_max_err": gram_nnls_err,
        "fast_basis_orth_err": orth_err,
        "fast_basis_proj_err": proj_err,
        "lower_abort_mismatches": lower_abort_mismatches,
        "nested_3way_t_add": round(t_add, 4),
        "nested_3way_t_pair": round(t_pair, 4),
        "draw_id_invariance_max_diff": draw_id_max_diff,
        "single_obs_cell_masked": True,
    }


# =============================================================================
# 2. Deployed-Path Cone-Boundary Suite (Fresh Pre-Declared Seed 20260401, T04-S3)
# =============================================================================

def run_deployed_boundary_suite(
    proj_2way: ACM4x4Projector,
    proj_3pair: ACM3WayProjector,
    reps_b123: int = 150,
    reps_b4: int = 500,
    reps_b4_3way: int = 200,
    reps_outside_pair: int = 25,
    n_boot: int = 200,
) -> Dict:
    """Validates ACTUAL deployed run_acm_l2 / run_acm_3way code paths (observation-level
    wild bootstrap + deployed kappa) on fresh pre-declared seeds."""
    t0 = time.time()
    rng = np.random.default_rng(20260401)
    N_2way = 2400  # 150 obs/cell

    boundaries_2way = {
        "B1_flat_apex": (np.zeros((4, 4)), reps_b123),
        "B2_row_cliff_flat_col": (np.array([0.0, 20.0, 40.0, 60.0])[:, None] + np.zeros((1, 4)), reps_b123),
        "B3_equal_grid_ties": (np.array([0.0, 8.0, 16.0, 24.0])[:, None] + np.array([0.0, 8.0, 16.0, 24.0])[None, :], reps_b123),
        "B4_70pct_dead_floor": (
            np.maximum(0.0, np.array([0.0, 4.0, 10.0, 18.0])[:, None] + np.array([0.0, 4.0, 10.0, 18.0])[None, :] - 20.0),
            reps_b4,
        ),
    }

    out_2way = {}
    for name, (M0, n_reps) in boundaries_2way.items():
        t_b = time.time()
        rej = {"plugin": 0, "gms": 0, "envelope": 0}
        for r in range(n_reps):
            # Balanced 150 obs per cell -> exact deployed run_acm_l2 path (use_ld_balancing=False for L=2)
            X = np.empty((N_2way, 2), dtype=np.int32)
            X[:, 0] = np.repeat(np.arange(4), N_2way // 4)
            X[:, 1] = np.tile(np.repeat(np.arange(4), N_2way // 16), 4)
            cell_mu = M0[X[:, 0], X[:, 1]]
            if name == "B4_70pct_dead_floor":
                # Observation-level heteroscedasticity matching 70% dead floor (low noise on floor, high off floor)
                obs_sd = np.where(cell_mu <= 0.0, np.sqrt(0.02 * 150.0), np.sqrt(1.0 * 150.0))
            else:
                cell_sd = rng.uniform(0.7, 1.4, size=(4, 4)) * np.sqrt(150.0)
                obs_sd = cell_sd[X[:, 0], X[:, 1]]
            y = cell_mu + rng.normal(0.0, obs_sd)
            res = run_acm_l2(
                X, y, projector=proj_2way, oof=None, use_ld_balancing=False,
                n_boot=n_boot, seed=20260401 + 1000 * r,
                calibrators=("plugin", "gms", "envelope"), fast_max_only=True,
            )
            for cal in ("plugin", "gms", "envelope"):
                if res["calibrators"][cal]["min_p_fwer"] <= 0.05:
                    rej[cal] += 1
        out_2way[name] = {cal: cp_ci95(rej[cal], n_reps) for cal in ("plugin", "gms", "envelope")}
        out_2way[name]["elapsed_sec"] = round(time.time() - t_b, 1)
        print(
            f"  [Deployed 2-Way {name:22s}] (R={n_reps}, {out_2way[name]['elapsed_sec']:4.1f}s) "
            f"plugin={out_2way[name]['plugin']['rate']:.3f}, gms={out_2way[name]['gms']['rate']:.3f}, "
            f"env={out_2way[name]['envelope']['rate']:.3f} [{out_2way[name]['envelope']['cp95_lo']:.3f},{out_2way[name]['envelope']['cp95_hi']:.3f}]"
        )

    # New 4^3 dead-floor boundary on deployed run_acm_3way(mode="pairwise")
    t_3b = time.time()
    a3 = np.array([0.0, 4.0, 10.0, 18.0])
    M0_3 = np.maximum(0.0, a3[:, None, None] + a3[None, :, None] + a3[None, None, :] - 32.0)  # ~70% dead floor!
    floor_frac_3 = float(np.mean(M0_3 <= 0.0))
    N_3way = 64 * 100  # 100 obs/cell
    X3_base = np.empty((N_3way, 3), dtype=np.int32)
    c_rep = np.repeat(np.arange(64), 100)
    X3_base[:, 0] = c_rep // 16
    X3_base[:, 1] = (c_rep // 4) % 4
    X3_base[:, 2] = c_rep % 4
    mu3_obs = M0_3.ravel()[c_rep]
    sd3_obs = np.where(mu3_obs <= 0.0, np.sqrt(0.02 * 100.0), np.sqrt(1.0 * 100.0))

    rej3 = {"plugin": 0, "envelope": 0}
    for r in range(reps_b4_3way):
        y3 = mu3_obs + rng.normal(0.0, sd3_obs)
        res3 = run_acm_3way(
            X3_base, y3, projector=proj_3pair, candidate_triads=[(0, 1, 2)],
            oof=None, use_ld_balancing=False, n_boot=n_boot, seed=30260401 + r,
            fast_max_only=True, n_obs_random_starts=16, obs_polish_rounds=2,
        )
        if res3["min_p_plugin"] <= 0.05: rej3["plugin"] += 1
        if res3["min_p_envelope"] <= 0.05: rej3["envelope"] += 1
    out_3way_b4 = {
        "floor_frac": round(floor_frac_3, 3),
        "plugin": cp_ci95(rej3["plugin"], reps_b4_3way),
        "envelope": cp_ci95(rej3["envelope"], reps_b4_3way),
        "elapsed_sec": round(time.time() - t_3b, 1),
    }
    print(
        f"  [Deployed 3-Way B4_3way_dead_floor     ] (R={reps_b4_3way}, floor={floor_frac_3:.2f}, {out_3way_b4['elapsed_sec']:4.1f}s) "
        f"plugin={out_3way_b4['plugin']['rate']:.3f}, env={out_3way_b4['envelope']['rate']:.3f} "
        f"[{out_3way_b4['envelope']['cp95_lo']:.3f},{out_3way_b4['envelope']['cp95_hi']:.3f}]"
    )

    # New Outside-Site-Pair Null (N=20,000, L=6, R=reps_outside_pair):
    # Strong Order-2 pairs (0,3) and (1,4) connect target sites {0,1,2} to outside sites {3,4,5}
    # under steep sigmoid! Tests whether s_rest DR balancing keeps target (0,1) & (0,1,2) null <= 0.05!
    t_out = time.time()
    N_out = 20000
    L_out = 6
    H_wc = np.zeros((4, 4))
    H_wc[0, 3] = H_wc[3, 0] = H_wc[1, 2] = H_wc[2, 1] = 1.0
    H_wc = (H_wc - H_wc.mean()) / H_wc.std()
    rej_out = {"acm2_env": 0, "acm3_pair_env": 0}
    for r in range(reps_outside_pair):
        rng_o = np.random.default_rng(40260401 + r)
        Xo = rng_o.integers(0, 4, size=(N_out, L_out), dtype=np.int32)
        z1, _ = build_additive_index(rng_o, Xo)
        # Strong outside-site pairs (0,3) and (1,4), ZERO interaction on (0,1) or (0,1,2)!
        phi_o = z1 + 0.65 * H_wc[Xo[:, 0], Xo[:, 3]] - 0.65 * H_wc[Xo[:, 1], Xo[:, 4]]
        phi_o = (phi_o - phi_o.mean()) / phi_o.std()
        yo = expit(3.5 * phi_o - 0.3) + rng_o.normal(0.0, 0.08, size=N_out)
        xi_o = np.random.default_rng(40260900 + r).choice(np.array([-1, 1], dtype=np.int8), size=(N_out, n_boot))

        oof1_o = fit_oof_sim(Xo, yo, n_folds=5, seed=40260401 + r)
        # 2-way ACM on target pair (0, 1) (index 0 of all pairs)
        r2_o = run_acm_l2(
            Xo, yo, projector=proj_2way, oof=oof1_o, use_ld_balancing=True,
            n_boot=n_boot, seed=40260401 + r, xi=xi_o, calibrators=("envelope",),
            fast_max_only=True, target_pair_idx=0,
        )
        if r2_o["calibrators"]["envelope"]["p_fwer"][0] <= 0.05:
            rej_out["acm2_env"] += 1

        # 3-way ACM3_pair on target triad (0, 1, 2) with Order-2 SIM containing the 2 outside pairs
        Z12_o = np.column_stack([oof1_o["Z"], _pair_interaction_cols(Xo, 0, 3), _pair_interaction_cols(Xo, 1, 4)])
        oof2_o = fit_oof_generic_sim(Z12_o, yo, n_folds=5, ridge_init=2.0, seed=40260401 + r)
        r3_o = run_acm_3way(
            Xo, yo, projector=proj_3pair, candidate_triads=[(0, 1, 2)],
            oof=oof2_o, pair_list_in_oof=[(0, 3), (1, 4)], use_ld_balancing=True,
            n_boot=n_boot, seed=40260401 + r, xi=xi_o, fast_max_only=True,
        )
        if r3_o["min_p_envelope"] <= 0.05:
            rej_out["acm3_pair_env"] += 1

    out_outside = {
        "N": N_out,
        "acm2_env_target_pair": cp_ci95(rej_out["acm2_env"], reps_outside_pair),
        "acm3_pair_env_target_triad": cp_ci95(rej_out["acm3_pair_env"], reps_outside_pair),
        "elapsed_sec": round(time.time() - t_out, 1),
    }
    print(
        f"  [Outside-Site-Pair Null N=20k          ] (R={reps_outside_pair}, {out_outside['elapsed_sec']:4.1f}s) "
        f"ACM2_env={out_outside['acm2_env_target_pair']['rate']:.3f}, ACM3_pair_env={out_outside['acm3_pair_env_target_triad']['rate']:.3f}"
    )

    return {
        "seed": 20260401,
        "two_way_deployed": out_2way,
        "three_way_b4_deployed": out_3way_b4,
        "outside_site_pair_null": out_outside,
        "elapsed_sec": round(time.time() - t0, 1),
    }


# =============================================================================
# 3. All 10 Two-Way Monotonic Nulls (R=100) + 3 Alternatives (R=50) [T04-S2]
# =============================================================================

def run_all10_nulls_and_alts(
    proj_2way: ACM4x4Projector,
    reps_null: int = 100,
    reps_alt: int = 50,
    N: int = 3000,
    L: int = 20,
    n_boot: int = 200,
) -> Dict:
    out_nulls = {}
    for n_idx, null_name in enumerate(NULL_LIST):
        t0 = time.time()
        cnt = {"WEFT_ANOVA": 0, "ACM_env": 0, "GE_SD": 0, "Unified_SD": 0}
        if null_name == "N10_emp_cdf_strong_LD":
            cnt["Carlson_raw"] = 0
            cnt["ACM_noLD_env"] = 0
        for r in range(reps_null):
            seed = 140000 + 1000 * n_idx + r
            rng = np.random.default_rng(seed)
            X, y = generate_null_dataset(null_name, rng, N=N, L=L)
            xi = np.random.default_rng(seed + 555).choice(np.array([-1, 1], dtype=np.int8), size=(N, n_boot))

            r_an = run_weft_anova(X, y, n_boot=n_boot, seed=seed, log_transform=False, xi=xi)
            r_ge = run_ge_weft_stepdown(X, y, alpha=0.05, max_steps=2, n_boot=n_boot, seed=seed, xi=xi)
            r_ac = run_acm_l2(
                X, y, projector=proj_2way, oof=r_ge["oof_step0"], use_ld_balancing=True,
                n_boot=n_boot, seed=seed, xi=xi, calibrators=("envelope",), fast_max_only=True,
            )
            if r_an["min_p_fwer"] <= 0.05: cnt["WEFT_ANOVA"] += 1
            if r_ac["calibrators"]["envelope"]["min_p_fwer"] <= 0.05: cnt["ACM_env"] += 1
            if r_ge["min_p_fwer"] <= 0.05: cnt["GE_SD"] += 1
            if (r_ge["min_p_fwer"] <= 0.025) or (r_ac["calibrators"]["envelope"]["min_p_fwer"] <= 0.025):
                cnt["Unified_SD"] += 1
            if null_name == "N10_emp_cdf_strong_LD":
                r_ca = run_carlson_rank_inversion(X, y, use_ld_balancing=False)
                r_nl = run_acm_l2(
                    X, y, projector=proj_2way, oof=None, use_ld_balancing=False,
                    n_boot=n_boot, seed=seed, xi=xi, calibrators=("envelope",), fast_max_only=True,
                )
                if r_ca["min_p_fwer"] <= 0.05: cnt["Carlson_raw"] += 1
                if r_nl["calibrators"]["envelope"]["min_p_fwer"] <= 0.05: cnt["ACM_noLD_env"] += 1

        out_nulls[null_name] = {k: cp_ci95(v, reps_null) for k, v in cnt.items()}
        out_nulls[null_name]["elapsed_sec"] = round(time.time() - t0, 1)
        d = out_nulls[null_name]
        extra = f", Carl={d['Carlson_raw']['rate']:.2f}, noLD={d['ACM_noLD_env']['rate']:.2f}" if "Carlson_raw" in d else ""
        print(
            f"  [Null {null_name:22s}] (R={reps_null}, {d['elapsed_sec']:5.1f}s) "
            f"ANOVA={d['WEFT_ANOVA']['rate']:.2f} | ACM_env={d['ACM_env']['rate']:.2f} [{d['ACM_env']['cp95_hi']:.3f}], "
            f"GE_SD={d['GE_SD']['rate']:.2f}, Unif_SD={d['Unified_SD']['rate']:.2f}{extra}"
        )

    out_alts = {}
    for a_idx, alt_name in enumerate(ALT_LIST):
        t0 = time.time()
        cnt = {
            "Carlson_pow": 0, "Carlson_off": 0,
            "GE_1p_pow": 0, "GE_1p_off": 0,
            "GE_SD_pow": 0, "GE_SD_off": 0,
            "ACM_env_pow": 0, "ACM_env_off": 0,
            "Unif_SD_pow": 0, "Unif_SD_off": 0,
        }
        for r in range(reps_alt):
            seed = 190000 + 1000 * a_idx + r
            rng = np.random.default_rng(seed)
            X, y, target = generate_alt_dataset(alt_name, rng, N=N, L=L)
            xi = np.random.default_rng(seed + 777).choice(np.array([-1, 1], dtype=np.int8), size=(N, n_boot))
            r_ca = run_carlson_rank_inversion(X, y, use_ld_balancing=False)
            r_sd = run_ge_weft_stepdown(X, y, alpha=0.05, max_steps=5, n_boot=n_boot, seed=seed, xi=xi)
            t_idx = r_sd["pairs"].index(target)
            r_ac = run_acm_l2(
                X, y, projector=proj_2way, oof=r_sd["oof_step0"], use_ld_balancing=True,
                n_boot=n_boot, seed=seed, xi=xi, calibrators=("envelope",), fast_max_only=True,
                target_pair_idx=t_idx,
            )
            p_un = np.minimum(1.0, 2.0 * np.minimum(r_sd["p_fwer"], r_ac["calibrators"]["envelope"]["p_fwer"]))
            for pref, pv in [
                ("Carlson", r_ca["p_fwer"]), ("GE_1p", r_sd["p_fwer_1pass"]),
                ("GE_SD", r_sd["p_fwer"]), ("ACM_env", r_ac["calibrators"]["envelope"]["p_fwer"]),
                ("Unif_SD", p_un),
            ]:
                if pv[t_idx] <= 0.05: cnt[f"{pref}_pow"] += 1
                if np.any(np.delete(pv, t_idx) <= 0.05): cnt[f"{pref}_off"] += 1

        out_alts[alt_name] = {k: cp_ci95(v, reps_alt) for k, v in cnt.items()}
        out_alts[alt_name]["elapsed_sec"] = round(time.time() - t0, 1)
        d = out_alts[alt_name]
        print(
            f"  [Alt  {alt_name:30s}] (R={reps_alt}, {d['elapsed_sec']:5.1f}s) "
            f"Pow(Carl/ACM/GE_SD/Unif)={d['Carlson_pow']['rate']:.2f}/{d['ACM_env_pow']['rate']:.2f}/{d['GE_SD_pow']['rate']:.2f}/{d['Unif_SD_pow']['rate']:.2f} | "
            f"Off(1p->SD/Unif)={d['GE_1p_off']['rate']:.2f}->{d['GE_SD_off']['rate']:.2f}/{d['Unif_SD_off']['rate']:.2f}"
        )

    return {"nulls": out_nulls, "alternatives": out_alts}


# =============================================================================
# 4. 4^3 Three-Way Gate (R=50, with Naive OLS-3way Oracle-Fail on Null3A & 3B)
# =============================================================================

def _run_naive_ols_3way(X: np.ndarray, y: np.ndarray, triads, xi: np.ndarray) -> float:
    """Naive unstratified linear-additive OLS 3-way Wald test (oracle-fail on curved Null3A/3B)."""
    N = len(y)
    Z1 = encode_additive_design(X)
    U = np.column_stack([np.ones(N), Z1])
    Q = _fast_orthonormal_basis(U, tol=1e-9)
    h_lev = np.sum(Q * Q, axis=1)
    hc2 = 1.0 / np.sqrt(np.maximum(1.0 - h_lev, 0.25))
    e_orth = (y - Q @ (Q.T @ y)) * hc2
    B = xi.shape[1]
    t_obs = np.zeros(len(triads), dtype=np.float64)
    max_b = np.zeros(B, dtype=np.float64)
    for idx, (i, j, k) in enumerate(triads):
        W = _triad_interaction_cols(X, i, j, k)
        W_orth = W - Q @ (Q.T @ W)
        to, tb = _sandwich_wald_and_boot(W_orth, e_orth, rcond=1e-3, xi=xi)
        t_obs[idx] = to
        max_b = np.maximum(max_b, tb)
    p_fwer = (1.0 + np.sum(max_b[None, :] >= t_obs[:, None], axis=1)) / (B + 1.0)
    return float(np.min(p_fwer))


def run_3way_audit_gate(
    proj_3add: ACM3WayProjector,
    proj_3pair: ACM3WayProjector,
    reps: int = 50,
    N: int = 6000,
    L: int = 8,
    n_boot: int = 200,
) -> Dict:
    all_pairs = list(combinations(range(L), 2))
    all_triads = list(combinations(range(L), 3))
    out = {}
    for s_idx, scen in enumerate([
        "Null3A_pure_add_sigmoid_floor",
        "Null3B_strong_order2_leakage",
        "Alt3A_nonremovable_xor_triad",
        "Alt3B_order_preserving_triad",
    ]):
        t0 = time.time()
        is_alt = scen.startswith("Alt")
        cnt = {"oracle_ols_3way": 0, "oracle_phi1_GE3": 0, "ACM3_add_env": 0, "ACM3_pair_env": 0, "GE3_SD": 0}
        if is_alt:
            cnt.update({"ACM3_pair_off": 0, "GE3_1p_off": 0, "GE3_SD_off": 0})

        for r in range(reps):
            seed = 270000 + 1000 * s_idx + r
            rng = np.random.default_rng(seed)
            X, y, target = generate_3way_dataset(scen, rng, N=N, L=L)
            t_idx = all_triads.index(target)
            xi = np.random.default_rng(seed + 333).choice(np.array([-1, 1], dtype=np.int8), size=(N, n_boot))

            if not is_alt:
                if _run_naive_ols_3way(X, y, all_triads, xi) <= 0.05:
                    cnt["oracle_ols_3way"] += 1

            oof1 = fit_oof_sim(X, y, n_folds=5, seed=seed)
            Z1 = oof1["Z"]
            Z12 = np.column_stack([Z1] + [_pair_interaction_cols(X, i, j) for i, j in all_pairs])
            oof2 = fit_oof_generic_sim(Z12, y, n_folds=5, ridge_init=5.0, seed=seed)

            r_ge3_bad = run_ge_weft_3way_stepdown(
                X, y, Z_order2_nuis=Z1, candidate_triads=all_triads,
                max_steps=1, n_boot=n_boot, seed=seed, xi=xi, oof_order2_init=oof1,
            )
            r_ge3_sd = run_ge_weft_3way_stepdown(
                X, y, Z_order2_nuis=Z12, candidate_triads=all_triads,
                max_steps=3, n_boot=n_boot, seed=seed, xi=xi, oof_order2_init=oof2, oof_cv_guard=True,
            )

            # Identical (mu, W) from oof2 for ACM3_add & ACM3_pair (T04-S7) on Null3A/3B
            if not is_alt:
                r_acm_add = run_acm_3way(
                    X, y, projector=proj_3add, candidate_triads=all_triads,
                    oof=oof2, pair_list_in_oof=all_pairs, use_ld_balancing=True,
                    n_boot=n_boot, seed=seed, xi=xi, fast_max_only=True,
                )
                warm_starts = []
                for b_add in r_acm_add["betas"]:
                    bw = np.zeros(36, dtype=np.float64)
                    bw[:9] = b_add
                    warm_starts.append([bw])
                r_acm_pair = run_acm_3way(
                    X, y, projector=proj_3pair, candidate_triads=all_triads,
                    precomputed_stats=r_acm_add["stats_all"], warm_extra_starts=warm_starts,
                    n_boot=n_boot, seed=seed, xi=xi, fast_max_only=True,
                )
                if r_acm_add["min_p_envelope"] <= 0.05: cnt["ACM3_add_env"] += 1
                if r_ge3_bad["min_p_fwer"] <= 0.05: cnt["oracle_phi1_GE3"] += 1
                if r_acm_pair["min_p_envelope"] <= 0.05: cnt["ACM3_pair_env"] += 1
                if r_ge3_sd["min_p_fwer"] <= 0.05: cnt["GE3_SD"] += 1
            else:
                r_acm_pair = run_acm_3way(
                    X, y, projector=proj_3pair, candidate_triads=all_triads,
                    oof=oof2, pair_list_in_oof=all_pairs, use_ld_balancing=True,
                    n_boot=n_boot, seed=seed, xi=xi, fast_max_only=True, target_triad_idx=t_idx,
                )
                if r_ge3_bad["p_fwer_1pass"][t_idx] <= 0.05: cnt["oracle_phi1_GE3"] += 1
                if r_acm_pair["p_fwer_envelope"][t_idx] <= 0.05: cnt["ACM3_pair_env"] += 1
                if np.any(np.delete(r_acm_pair["p_fwer_envelope"], t_idx) <= 0.05): cnt["ACM3_pair_off"] += 1
                if r_ge3_sd["p_fwer"][t_idx] <= 0.05: cnt["GE3_SD"] += 1
                if np.any(np.delete(r_ge3_sd["p_fwer_1pass"], t_idx) <= 0.05): cnt["GE3_1p_off"] += 1
                if np.any(np.delete(r_ge3_sd["p_fwer"], t_idx) <= 0.05): cnt["GE3_SD_off"] += 1

        out[scen] = {k: cp_ci95(v, reps) for k, v in cnt.items()}
        out[scen]["elapsed_sec"] = round(time.time() - t0, 1)
        d = out[scen]
        if not is_alt:
            print(
                f"  [3-Way {scen:30s}] (R={reps}, {d['elapsed_sec']:5.1f}s) "
                f"OLS3={d['oracle_ols_3way']['rate']:.2f}, phi1_GE3={d['oracle_phi1_GE3']['rate']:.2f}, "
                f"ACM3_add={d['ACM3_add_env']['rate']:.2f} | ACM3_pair={d['ACM3_pair_env']['rate']:.2f} [{d['ACM3_pair_env']['cp95_hi']:.3f}], "
                f"GE3_SD={d['GE3_SD']['rate']:.2f} [{d['GE3_SD']['cp95_hi']:.3f}]"
            )
        else:
            print(
                f"  [3-Way {scen:30s}] (R={reps}, {d['elapsed_sec']:5.1f}s) "
                f"Pow: ACM3_pair={d['ACM3_pair_env']['rate']:.2f}, GE3_SD={d['GE3_SD']['rate']:.2f} | "
                f"Off: ACM3_pair={d['ACM3_pair_off']['rate']:.2f}, GE3(1p->SD)={d['GE3_1p_off']['rate']:.2f}->{d['GE3_SD_off']['rate']:.2f}"
            )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reps-null", type=int, default=100)
    parser.add_argument("--reps-alt", type=int, default=50)
    parser.add_argument("--reps-3way", type=int, default=50)
    parser.add_argument("--reps-b4", type=int, default=500)
    parser.add_argument("--reps-b4-3way", type=int, default=200)
    parser.add_argument("--n-boot", type=int, default=200)
    args = parser.parse_args()

    t_all = time.time()
    proj_2way = ACM4x4Projector(use_c=True)
    proj_3add = ACM3WayProjector(mode="additive")
    proj_3pair = ACM3WayProjector(mode="pairwise")

    print("=== 1. v0.4 Unit & Parity Checks ===")
    u_res = run_unit_checks(proj_2way, proj_3add, proj_3pair)
    print("  PASS:", json.dumps(u_res, indent=2))

    print("\n=== 2. Deployed Cone-Boundary & Outside-Site-Pair Null Suite (Fresh Seed 20260401) ===")
    b_res = run_deployed_boundary_suite(
        proj_2way, proj_3pair, reps_b123=150, reps_b4=args.reps_b4,
        reps_b4_3way=args.reps_b4_3way, reps_outside_pair=25, n_boot=args.n_boot,
    )

    print(f"\n=== 3. All 10 Two-Way Nulls (R={args.reps_null}) + 3 Alts (R={args.reps_alt}) ===")
    t2_res = run_all10_nulls_and_alts(
        proj_2way, reps_null=args.reps_null, reps_alt=args.reps_alt, n_boot=args.n_boot
    )

    print(f"\n=== 4. 4^3 Three-Way Gate (R={args.reps_3way}, L=8, 56 triads) ===")
    t3_res = run_3way_audit_gate(
        proj_3add, proj_3pair, reps=args.reps_3way, n_boot=args.n_boot
    )

    payload = {
        "engine_version": "v0.4",
        "git_commit": get_git_commit(),
        "config": vars(args),
        "elapsed_sec": round(time.time() - t_all, 1),
        "unit_checks": u_res,
        "deployed_boundaries": b_res,
        "two_way_nulls_and_alts": t2_res,
        "three_way_gate": t3_res,
    }
    out_path = RESULTS_DIR / "v04_synthetic_audit.json"
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved {out_path} in {payload['elapsed_sec']}s")


if __name__ == "__main__":
    main()
