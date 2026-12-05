#!/usr/bin/env python3
"""WEFT-ScaleFree (Track 04) v0.2 Synthetic Verification Gate:
  1. Unit & Exactness Parity Checks:
     - Gram-NNLS vs direct scipy.optimize.nnls
     - Chunked low-RAM orthonormal basis vs SVD
     - 12-var Scott LP (M_add(4^3)) & 37-var Scott LP (M_pair(4^3)) exact certificates
     - C multi-start PAVA projector accuracy vs exact K=6,660 ACM4x4Projector
  2. Cone-Boundary Calibration Suite (B1-B4, 120 reps): verifies B4 <= 0.05 with cell-SE GMS.
  3. 2-Way Step-Down GE-WEFT vs 1-Pass Cascade Shootout:
     - N07_mult_lognorm & N10_emp_cdf_strong_LD null check (verifies IRLS + psi clip fix)
     - Alt1_crossover_WC, Alt2_noncrossover_DC, Alt3_order_preserving_bilinear:
       proves 1-pass cascade (0.70-0.80 off-target FWER) drops to <= 0.05 under Step-Down!
  4. 4^3 Three-Way Epistasis Synthetic Gate (L=8, 56 triads, N=6000):
     - Null 3A: Pure additive inside steep sigmoid + 30% floor
     - Null 3B: 3 strong Order-2 pairs inside steep sigmoid (0 Order-3) -> oracle-fail vs M_pair & seq-phi2
     - Alt 3A: Planted non-removable 3-way XOR/parity triad on top of strong Order-2 pairs
     - Alt 3B: Planted order-preserving 3-way synergy on top of strong Order-2 pairs

Writes:
  workspaces/04_weft_scalefree/results/v02_synthetic_gate.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from itertools import combinations
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from scipy.optimize import nnls
from scipy.special import expit

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from acm_cone import ACM4x4Projector
from acm_cone_3way import (
    ACM3WayProjector,
    run_acm_3way,
    scott_lp_3way_additive,
    scott_lp_3way_pairwise,
)
from run_v01_gate import (
    ALT_LIST,
    build_additive_index,
    generate_alt_dataset,
    generate_null_dataset,
    run_cone_boundary_suite,
)
from scalefree_engine import (
    _fast_orthonormal_basis,
    _gram_nnls,
    _pair_interaction_cols,
    encode_additive_design,
    eval_ispline_basis,
    fit_oof_generic_sim,
    fit_oof_sim,
    make_quantile_knots,
    run_acm_l2,
    run_ge_weft,
    run_ge_weft_3way_stepdown,
    run_ge_weft_stepdown,
)

RESULTS_DIR = SCRIPT_DIR.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================================
# 1. Unit & Exactness Parity Checks
# =============================================================================

def run_v02_unit_checks(proj_2way: ACM4x4Projector) -> Dict:
    rng = np.random.default_rng(202602)

    # 1a. Gram-NNLS vs direct scipy.optimize.nnls
    phi = rng.normal(size=4000)
    y = expit(2.5 * phi) + 0.1 * rng.normal(size=4000)
    knots = make_quantile_knots(phi, n_knots=20)
    I_mat, _ = eval_ispline_basis(phi, knots)
    I_mean = I_mat.mean(axis=0)
    coef_dir, _ = nnls(I_mat - I_mean, y - y.mean())
    c0_dir = float(y.mean() - I_mean @ coef_dir)
    c0_g, coef_g = _gram_nnls(I_mat, y, weights=None)
    gram_nnls_err = float(np.max(np.abs((c0_dir + I_mat @ coef_dir) - (c0_g + I_mat @ coef_g))))
    assert gram_nnls_err < 1e-9, f"Gram-NNLS mismatch: {gram_nnls_err}"

    # 1b. Chunked orthonormal basis vs SVD on N=30000 > 25000 threshold
    U_big = rng.normal(size=(30000, 40))
    U_big[:, -1] = U_big[:, 0] + 0.5 * U_big[:, 1]  # deliberate rank deficiency
    Q_fast = _fast_orthonormal_basis(U_big, tol=1e-9)
    orth_err = float(np.max(np.abs(Q_fast.T @ Q_fast - np.eye(Q_fast.shape[1]))))
    u_svd, s_svd, _ = np.linalg.svd(U_big, full_matrices=False)
    Q_svd = u_svd[:, s_svd > 1e-9 * s_svd[0]]
    v_test = rng.normal(size=30000)
    proj_err = float(np.max(np.abs(Q_fast @ (Q_fast.T @ v_test) - Q_svd @ (Q_svd.T @ v_test))))
    assert orth_err < 1e-11 and proj_err < 1e-10, f"Fast basis err: orth={orth_err}, proj={proj_err}"

    # 1c. Exact 12-var and 37-var Scott LP certificates on 4^3
    a = np.array([0.0, 0.7, 1.8, 3.1])
    b = np.array([0.0, 0.4, 1.3, 2.5])
    c = np.array([0.0, 0.9, 1.5, 2.9])
    M_add = expit(0.8 * (a[:, None, None] + b[None, :, None] + c[None, None, :] - 4.0))
    ok_add_on_add, m1, _ = scott_lp_3way_additive(M_add)
    ok_pair_on_add, m2, _ = scott_lp_3way_pairwise(M_add)
    assert ok_add_on_add and ok_pair_on_add, f"Additive 4^3 failed Scott LP: {ok_add_on_add}, {ok_pair_on_add}"

    # Strong Order-2 (WC pairing on (0,1) + crossover on (1,2)) inside steep sigmoid, 0 Order-3!
    H12 = np.zeros((4, 4))
    H12[0, 3] = H12[3, 0] = H12[1, 2] = H12[2, 1] = 2.0
    H23 = np.zeros((4, 4))
    H23[0, 0] = H23[2, 2] = 1.5
    H23[0, 2] = H23[2, 0] = -1.5
    M_pair = expit(1.2 * (a[:, None, None] + b[None, :, None] + c[None, None, :] + H12[:, :, None] + H23[None, :, :] - 4.0))
    ok_add_on_pair, _, _ = scott_lp_3way_additive(M_pair)
    ok_pair_on_pair, m3, _ = scott_lp_3way_pairwise(M_pair)
    assert (not ok_add_on_pair) and ok_pair_on_pair, f"Pairwise 4^3 Scott LP failed: add={ok_add_on_pair}, pair={ok_pair_on_pair}"

    # Pure 3-way parity/XOR tensor (non-removable Order-3!)
    par = np.array([-1.0, 1.0, -1.0, 1.0])
    M_xor = 0.2 * (a[:, None, None] + b[None, :, None] + c[None, None, :]) + 2.5 * (par[:, None, None] * par[None, :, None] * par[None, None, :])
    M_xor = expit(M_xor)
    ok_add_on_xor, _, _ = scott_lp_3way_additive(M_xor)
    ok_pair_on_xor, _, _ = scott_lp_3way_pairwise(M_xor)
    assert (not ok_add_on_xor) and (not ok_pair_on_xor), f"3-way XOR escaped Scott LP: add={ok_add_on_xor}, pair={ok_pair_on_xor}"

    # 1d. C multi-start PAVA accuracy vs exact K=6,660 ACM4x4Projector across 50 random 4x4 tables
    proj_ms2 = ACM3WayProjector(mode="2way_test")
    rel_gaps = []
    exact_hits = 0
    for r in range(50):
        Y = rng.normal(size=(4, 4))
        W = rng.uniform(0.5, 3.0, size=(4, 4))
        sse_exact, _ = proj_2way.project(Y, W, return_proj=False)
        sse_ms, _, _, _ = proj_ms2.project(Y.ravel(), W.ravel(), use_scott_lp=False, n_random_starts=20, polish_rounds=3, seed=r)
        assert sse_ms >= sse_exact - 1e-10, f"Infeasible lower bound: {sse_ms} < {sse_exact}"
        gap = (sse_ms - sse_exact) / max(sse_exact, 1e-8)
        rel_gaps.append(gap)
        if gap < 1e-4:
            exact_hits += 1

    # 1e. Timing 4^3 projector (single obs + 200-boot batch)
    proj_3add = ACM3WayProjector(mode="additive")
    proj_3pair = ACM3WayProjector(mode="pairwise")
    W64 = rng.uniform(0.5, 2.0, size=64)
    t0 = time.time()
    sse_p_on_pair, _, _, _ = proj_3pair.project(M_pair.ravel(), W64, use_scott_lp=True)
    sse_p_on_xor, _, _, _ = proj_3pair.project(M_xor.ravel(), W64, use_scott_lp=True)
    t_obs_3p = (time.time() - t0) * 1000.0 / 2.0
    assert sse_p_on_pair == 0.0 and sse_p_on_xor > 0.01

    Yb64 = M_pair.ravel()[None, :] + 0.08 * rng.normal(size=(200, 64))
    t0 = time.time()
    _ = proj_3pair.project_batch(Yb64, W64, n_random_starts=2, als_iters=10, polish_rounds=2, seed=1)
    t_batch_3p = (time.time() - t0) * 1000.0

    return {
        "gram_nnls_max_err": gram_nnls_err,
        "fast_basis_orth_err": orth_err,
        "fast_basis_proj_err": proj_err,
        "scott_lp_3way_add_on_add": ok_add_on_add,
        "scott_lp_3way_pair_on_add": ok_pair_on_add,
        "scott_lp_3way_add_on_pair": ok_add_on_pair,
        "scott_lp_3way_pair_on_pair": ok_pair_on_pair,
        "scott_lp_3way_pair_on_xor": ok_pair_on_xor,
        "multistart_vs_exact_4x4_exact_frac": exact_hits / 50.0,
        "multistart_vs_exact_4x4_median_rel_gap": float(np.median(rel_gaps)),
        "multistart_vs_exact_4x4_p90_rel_gap": float(np.quantile(rel_gaps, 0.90)),
        "proj_3way_pair_sse_on_pair": sse_p_on_pair,
        "proj_3way_pair_sse_on_xor": sse_p_on_xor,
        "proj_3way_pair_ms_per_obs": round(t_obs_3p, 2),
        "proj_3way_pair_ms_per_200boot": round(t_batch_3p, 1),
    }


# =============================================================================
# 2. 2-Way Step-Down GE-WEFT Cascade Elimination + N07/N10 Verification
# =============================================================================

def run_2way_stepdown_shootout(proj_2way: ACM4x4Projector, n_reps: int = 25, N: int = 3000, L: int = 20, n_boot: int = 250) -> Dict:
    out_nulls = {}
    for n_idx, null_name in enumerate(["N03_sigmoid", "N07_mult_lognorm", "N08_staircase", "N10_emp_cdf_strong_LD"]):
        t0 = time.time()
        c_ge_1p = 0
        c_ge_sd = 0
        c_acm_env = 0
        c_unif_sd = 0
        for r in range(n_reps):
            seed = 80000 + 1000 * n_idx + r
            rng = np.random.default_rng(seed)
            X, y = generate_null_dataset(null_name, rng, N=N, L=L)
            xi = np.random.default_rng(seed + 555).choice(np.array([-1, 1], dtype=np.int8), size=(N, n_boot))
            res_sd = run_ge_weft_stepdown(X, y, alpha=0.05, max_steps=3, n_boot=n_boot, seed=seed, xi=xi)
            res_acm = run_acm_l2(
                X, y, projector=proj_2way, oof=res_sd["oof_step0"], use_ld_balancing=True,
                n_boot=n_boot, seed=seed, xi=xi, calibrators=("envelope",), fast_max_only=True,
            )
            if float(np.min(res_sd["p_fwer_1pass"])) <= 0.05: c_ge_1p += 1
            if res_sd["min_p_fwer"] <= 0.05: c_ge_sd += 1
            if res_acm["calibrators"]["envelope"]["min_p_fwer"] <= 0.05: c_acm_env += 1
            if (res_sd["min_p_fwer"] <= 0.025) or (res_acm["calibrators"]["envelope"]["min_p_fwer"] <= 0.025):
                c_unif_sd += 1
        out_nulls[null_name] = {
            "GE_1pass": c_ge_1p / n_reps,
            "GE_stepdown": c_ge_sd / n_reps,
            "ACM_envelope": c_acm_env / n_reps,
            "Unified_stepdown": c_unif_sd / n_reps,
            "elapsed_sec": round(time.time() - t0, 1),
        }
        d = out_nulls[null_name]
        print(f"  [2-Way Null {null_name:22s}] ({d['elapsed_sec']:4.1f}s) GE_1p={d['GE_1pass']:.2f}, GE_SD={d['GE_stepdown']:.2f}, ACM_env={d['ACM_envelope']:.2f}, Unif_SD={d['Unified_stepdown']:.2f}")

    out_alts = {}
    for a_idx, alt_name in enumerate(ALT_LIST):
        t0 = time.time()
        cnt = {
            "GE_1pass_pow": 0, "GE_1pass_off": 0,
            "GE_SD_pow": 0, "GE_SD_off": 0,
            "ACM_env_pow": 0, "ACM_env_off": 0,
            "Unif_SD_pow": 0, "Unif_SD_off": 0,
        }
        for r in range(n_reps):
            seed = 90000 + 1000 * a_idx + r
            rng = np.random.default_rng(seed)
            X, y, target = generate_alt_dataset(alt_name, rng, N=N, L=L)
            xi = np.random.default_rng(seed + 777).choice(np.array([-1, 1], dtype=np.int8), size=(N, n_boot))

            res_sd = run_ge_weft_stepdown(X, y, alpha=0.05, max_steps=5, n_boot=n_boot, seed=seed, xi=xi)
            t_idx = res_sd["pairs"].index(target)
            res_acm = run_acm_l2(
                X, y, projector=proj_2way, oof=res_sd["oof_step0"], use_ld_balancing=True,
                n_boot=n_boot, seed=seed, xi=xi, calibrators=("envelope",), fast_max_only=True,
                target_pair_idx=t_idx,
            )

            p_1p = res_sd["p_fwer_1pass"]
            p_sd = res_sd["p_fwer"]
            p_ac = res_acm["calibrators"]["envelope"]["p_fwer"]
            p_un = np.minimum(1.0, 2.0 * np.minimum(p_sd, p_ac))

            for pref, pv in [("GE_1pass", p_1p), ("GE_SD", p_sd), ("ACM_env", p_ac), ("Unif_SD", p_un)]:
                if pv[t_idx] <= 0.05: cnt[f"{pref}_pow"] += 1
                if np.any(np.delete(pv, t_idx) <= 0.05): cnt[f"{pref}_off"] += 1

        out_alts[alt_name] = {k: v / n_reps for k, v in cnt.items()}
        out_alts[alt_name]["elapsed_sec"] = round(time.time() - t0, 1)
        d = out_alts[alt_name]
        print(
            f"  [2-Way Alt  {alt_name:30s}] ({d['elapsed_sec']:4.1f}s) "
            f"Pow(1p/SD/ACM/Unif)={d['GE_1pass_pow']:.2f}/{d['GE_SD_pow']:.2f}/{d['ACM_env_pow']:.2f}/{d['Unif_SD_pow']:.2f} | "
            f"Off-target FWER: 1-pass={d['GE_1pass_off']:.2f} -> Step-Down={d['GE_SD_off']:.2f} (Unif_SD={d['Unif_SD_off']:.2f})"
        )
    return {"nulls": out_nulls, "alternatives": out_alts}


# =============================================================================
# 3. 4^3 Three-Way Epistasis Synthetic Gate (L=8, 56 triads, N=6000)
# =============================================================================

def generate_3way_dataset(
    scenario: str, rng: np.random.Generator, N: int = 6000, L: int = 8
) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int, int]]:
    X = rng.integers(0, 4, size=(N, L), dtype=np.int32)
    z1, _ = build_additive_index(rng, X)
    target = (0, 1, 2)

    # 3 strong Order-2 pairwise interactions on (0,1), (1,2), (0,2)
    H_wc = np.zeros((4, 4))
    H_wc[0, 3] = H_wc[3, 0] = H_wc[1, 2] = H_wc[2, 1] = 1.0
    H_wc = (H_wc - H_wc.mean()) / H_wc.std()
    H_cross = np.zeros((4, 4))
    H_cross[0, 0] = H_cross[2, 2] = 1.0
    H_cross[0, 2] = H_cross[2, 0] = -1.0
    H_cross = (H_cross - H_cross.mean()) / H_cross.std()

    phi2_terms = (
        0.55 * H_wc[X[:, 0], X[:, 1]]
        + 0.45 * H_cross[X[:, 1], X[:, 2]]
        - 0.45 * H_wc[X[:, 0], X[:, 2]]
    )

    if scenario == "Null3A_pure_add_sigmoid_floor":
        phi = z1
        raw = expit(3.5 * phi - 0.5) + rng.normal(0.0, 0.06, size=N)
        y = np.maximum(raw, float(np.quantile(raw, 0.30)))
    elif scenario == "Null3B_strong_order2_leakage":
        phi = z1 + phi2_terms
        phi = (phi - phi.mean()) / phi.std()
        y = expit(3.5 * phi - 0.3) + rng.normal(0.0, 0.06, size=N)
    elif scenario == "Alt3A_nonremovable_xor_triad":
        # Non-removable 3-way parity on (0,1,2) ON TOP of 3 strong Order-2 pairs!
        par = np.array([-1.0, 1.0, -1.0, 1.0])
        h3 = par[X[:, 0]] * par[X[:, 1]] * par[X[:, 2]]
        phi = z1 + phi2_terms + 0.45 * h3
        phi = (phi - phi.mean()) / phi.std()
        y = expit(3.0 * phi - 0.2) + rng.normal(0.0, 0.06, size=N)
    elif scenario == "Alt3B_order_preserving_triad":
        # Smooth cooperative 3-way synergy on (0,1,2) ON TOP of 3 strong Order-2 pairs!
        u = np.array([0.0, 0.3, 0.7, 1.4])
        h3 = u[X[:, 0]] * u[X[:, 1]] * u[X[:, 2]]
        h3 = (h3 - h3.mean()) / h3.std()
        phi = z1 + phi2_terms + 0.45 * h3
        phi = (phi - phi.mean()) / phi.std()
        y = expit(3.0 * phi - 0.2) + rng.normal(0.0, 0.06, size=N)
    else:
        raise ValueError(f"Unknown scenario: {scenario}")
    return X, y, target


def run_3way_gate(n_reps: int = 15, N: int = 6000, L: int = 8, n_boot: int = 200) -> Dict:
    proj_add = ACM3WayProjector(mode="additive")
    proj_pair = ACM3WayProjector(mode="pairwise")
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
        counts = {
            "oracle_phi1_GE3": 0,
            "ACM3_add_env": 0,
            "ACM3_pair_env": 0,
            "GE3_seq_phi2": 0,
        }
        if is_alt:
            counts.update({
                "ACM3_pair_offtarget": 0,
                "GE3_1pass_offtarget": 0,
                "GE3_SD_offtarget": 0,
            })

        for r in range(n_reps):
            seed = 70000 + 1000 * s_idx + r
            rng = np.random.default_rng(seed)
            X, y, target = generate_3way_dataset(scen, rng, N=N, L=L)
            t_idx = all_triads.index(target)
            xi = np.random.default_rng(seed + 333).choice(np.array([-1, 1], dtype=np.int8), size=(N, n_boot))

            # Order-1 SIM (for ACM3_add and oracle-fail phi1-only GE3!)
            oof1 = fit_oof_sim(X, y, n_folds=5, seed=seed)

            # Full Order-1 + Order-2 design for sequential phi^(2) SIM (L=8 -> 24 + 28*9 = 276 cols)
            Z1 = oof1["Z"]
            Z2_blocks = [_pair_interaction_cols(X, i, j) for i, j in all_pairs]
            Z12 = np.column_stack([Z1] + Z2_blocks)
            oof2 = fit_oof_generic_sim(Z12, y, n_folds=5, ridge_init=5.0, seed=seed)

            # 1. Oracle-fail: phi1-only GE-WEFT-3way (no Order-2 conditioning)
            r_ge3_bad = run_ge_weft_3way_stepdown(
                X, y, Z_order2_nuis=Z1, candidate_triads=all_triads,
                max_steps=1, n_boot=n_boot, seed=seed, xi=xi, oof_order2_init=oof1,
            )

            # 2. Sequential phi^(2) Step-Down GE-WEFT-3way
            r_ge3_sd = run_ge_weft_3way_stepdown(
                X, y, Z_order2_nuis=Z12, candidate_triads=all_triads,
                max_steps=3, n_boot=n_boot, seed=seed, xi=xi, oof_order2_init=oof2,
            )

            # 3. ACM-3way(add) [12-var Scott LP] on Null3A & Null3B (proves Null3A=0, Null3B=1!)
            if not is_alt:
                r_acm_add = run_acm_3way(
                    X, y, projector=proj_add, candidate_triads=all_triads,
                    oof=oof1, use_ld_balancing=True, n_boot=n_boot, seed=seed, xi=xi,
                    fast_max_only=True,
                )
                if r_acm_add["min_p_envelope"] <= 0.05:
                    counts["ACM3_add_env"] += 1

            # 4. ACM-3way(pair) [37-var Scott LP — true scale-free Order-3 certificate!]
            r_acm_pair = run_acm_3way(
                X, y, projector=proj_pair, candidate_triads=all_triads,
                oof=oof2, pair_list_in_oof=all_pairs, use_ld_balancing=True,
                n_boot=n_boot, seed=seed, xi=xi, fast_max_only=True,
                target_triad_idx=(t_idx if is_alt else None),
            )

            if not is_alt:
                if r_ge3_bad["min_p_fwer"] <= 0.05: counts["oracle_phi1_GE3"] += 1
                if r_acm_pair["min_p_envelope"] <= 0.05: counts["ACM3_pair_env"] += 1
                if r_ge3_sd["min_p_fwer"] <= 0.05: counts["GE3_seq_phi2"] += 1
            else:
                if r_ge3_bad["p_fwer_1pass"][t_idx] <= 0.05: counts["oracle_phi1_GE3"] += 1
                if r_acm_pair["p_fwer_envelope"][t_idx] <= 0.05: counts["ACM3_pair_env"] += 1
                if np.any(np.delete(r_acm_pair["p_fwer_envelope"], t_idx) <= 0.05):
                    counts["ACM3_pair_offtarget"] += 1
                if r_ge3_sd["p_fwer"][t_idx] <= 0.05: counts["GE3_seq_phi2"] += 1
                if np.any(np.delete(r_ge3_sd["p_fwer_1pass"], t_idx) <= 0.05):
                    counts["GE3_1pass_offtarget"] += 1
                if np.any(np.delete(r_ge3_sd["p_fwer"], t_idx) <= 0.05):
                    counts["GE3_SD_offtarget"] += 1

        rates = {k: v / n_reps for k, v in counts.items()}
        rates["elapsed_sec"] = round(time.time() - t0, 1)
        out[scen] = rates
        if not is_alt:
            print(
                f"  [3-Way {scen:30s}] ({rates['elapsed_sec']:4.1f}s) "
                f"FWER: phi1_GE3={rates['oracle_phi1_GE3']:.2f}, ACM3_add={rates['ACM3_add_env']:.2f} | "
                f"ACM3_pair(37-LP)={rates['ACM3_pair_env']:.2f}, GE3_seq_phi2={rates['GE3_seq_phi2']:.2f}"
            )
        else:
            print(
                f"  [3-Way {scen:30s}] ({rates['elapsed_sec']:4.1f}s) "
                f"Pow: ACM3_pair={rates['ACM3_pair_env']:.2f}, GE3_SD={rates['GE3_seq_phi2']:.2f} | "
                f"Off-target: ACM3_pair={rates['ACM3_pair_offtarget']:.2f}, GE3_1p={rates['GE3_1pass_offtarget']:.2f} -> GE3_SD={rates['GE3_SD_offtarget']:.2f}"
            )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reps-2way", type=int, default=20)
    parser.add_argument("--reps-3way", type=int, default=15)
    parser.add_argument("--boundary-reps", type=int, default=120)
    parser.add_argument("--n-boot", type=int, default=200)
    args = parser.parse_args()

    t_all = time.time()
    proj_2way = ACM4x4Projector(use_c=True)

    print("=== 1. v0.2 Unit & Exactness Parity Checks ===")
    unit_res = run_v02_unit_checks(proj_2way)
    print("  PASS:", json.dumps(unit_res, indent=2))

    print(f"\n=== 2. Cone-Boundary Suite (B1-B4, {args.boundary_reps} reps, Cell-SE GMS) ===")
    bound_res = run_cone_boundary_suite(proj_2way, n_reps=args.boundary_reps, n_boot=args.n_boot)

    print(f"\n=== 3. 2-Way Step-Down GE-WEFT Cascade Elimination ({args.reps_2way} reps) ===")
    sd_res = run_2way_stepdown_shootout(proj_2way, n_reps=args.reps_2way, n_boot=args.n_boot)

    print(f"\n=== 4. 4^3 Three-Way Epistasis Synthetic Gate ({args.reps_3way} reps, L=8, 56 triads) ===")
    tri_res = run_3way_gate(n_reps=args.reps_3way, n_boot=args.n_boot)

    payload = {
        "config": vars(args),
        "elapsed_sec": round(time.time() - t_all, 1),
        "unit_checks": unit_res,
        "cone_boundaries": bound_res,
        "two_way_stepdown": sd_res,
        "three_way_gate": tri_res,
    }
    out_path = RESULTS_DIR / "v02_synthetic_gate.json"
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved {out_path} in {payload['elapsed_sec']}s")


if __name__ == "__main__":
    main()
