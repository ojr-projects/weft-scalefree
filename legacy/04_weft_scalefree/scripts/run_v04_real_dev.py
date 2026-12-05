#!/usr/bin/env python3
"""WEFT-ScaleFree (Track 04) v0.4 AUDIT 1 Pass-2 Real-Data DEV Climb.

Addresses AUDIT 1 Pass-1 steers T04-S1, S4, S5, S6, S7, S8, S10, S11, S12:
  1. True Nested 5-Fold DEV CV (selection, OOF guard, and ridge alpha tuning strictly inside
     each outer training fold!) with saturated all-pairs O2 baseline + trivial 3-mer counts +
     all-candidate-triads + random-triad draws (20 draws on Wong, 5 draws on HARPE per waiver),
     reporting mean R^2 and Delta-R^2 +/- fold SE.
  2. Identical-(mu, W) ACM3_add vs ACM3_pair (warm-started from ACM3_add so T_pair <= T_add
     identically!) + strong 200-start B=1000 re-score on all candidate certified triads +
     interior-active 4^3 cell rank reporting.
  3. Pre-specified 17-contiguous-3mer family for HARPE ACM3; honest 'anova_only_unresolved'
     partition label; explicit capped/converged Step-Down reporting; raw + WEFT-balanced
     Carlson; Arm-1B partial-BED disclosure; git commit + input SHA256 provenance.

STRICT VAULT GUARDS (splits/SPLIT_PROTOCOL.md):
  - HARPE DPR: first-line guard skips harpe_bucket(seq) >= 2 (VAL_DEV & VAULT_FINAL).
  - Wong 2018: first-line guard skips wong_bucket(ss) >= 2 (VAL_DEV & VAULT_FINAL).
  - Arm-1B: first-line guard aborts on DC3000/BC/kp/NC_004578.

Writes:
  workspaces/04_weft_scalefree/results/v04_real_dev_climb.json
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import subprocess
import sys
import time
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from acm_cone import ACM4x4Projector
from acm_cone_3way import ACM3WayProjector, compute_triad_cell_stats, run_acm_3way
from run_v01_real_arm1b import HARPE_DIR, SCRATCH_ARM1B, load_arm1b_psph_dev, load_harpe_dev
from run_v02_real_dev import (
    WONG_BIO_POS,
    WONG_PATH,
    _pair_active_cell_summary,
    _trivial_composition_features,
    load_wong_dev,
)
from scalefree_engine import (
    _gram_nnls,
    _pair_interaction_cols,
    _triad_interaction_cols,
    encode_additive_design,
    eval_ispline_basis,
    fit_oof_generic_sim,
    fit_oof_sim,
    make_quantile_knots,
    run_acm_l2,
    run_carlson_rank_inversion,
    run_ge_weft,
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


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# =============================================================================
# 1. True Nested 5-Fold CV Engine (Inner-CV Ridge + Monotone I-Spline Link)
# =============================================================================

def _position_agnostic_3mer_counts(X: np.ndarray) -> np.ndarray:
    """Trivial higher-order baseline: 63 centered position-agnostic contiguous 3-mer frequencies."""
    N, L = X.shape
    codes = X[:, :-2] * 16 + X[:, 1:-1] * 4 + X[:, 2:]  # (N, L-2)
    out = np.zeros((N, 63), dtype=np.float64)
    for k in range(63):
        out[:, k] = np.mean(codes == k, axis=1)
    return out


def _fit_ridge_monotone_predict(
    Z_tr: np.ndarray,
    y_tr: np.ndarray,
    Z_va: np.ndarray,
    alphas: Sequence[float],
    inner_seed: int = 0,
    monotone_link: bool = True,
) -> Tuple[np.ndarray, float]:
    """Fit inner-CV ridge-tuned index beta on Z_tr + optional monotone I-spline link g(phi),
    strictly on Z_tr, and predict on Z_va. Uses chunked Gram accumulation for low RAM!"""
    N_tr, P = Z_tr.shape
    mu_z = Z_tr.mean(axis=0, keepdims=True)
    y_mean = float(y_tr.mean())
    yc_tr = y_tr - y_mean

    # 3-fold inner CV split on tr for ridge alpha selection
    rng = np.random.default_rng(inner_seed)
    perm = rng.permutation(N_tr)
    f_in = np.empty(N_tr, dtype=np.int32)
    for k in range(3):
        f_in[perm[k::3]] = k

    # Precompute 3 inner fold Gram matrices (chunked so peak RAM stays < 250 MB even at N=170k, P=2000!)
    G_folds = [np.zeros((P, P), dtype=np.float64) for _ in range(3)]
    b_folds = [np.zeros(P, dtype=np.float64) for _ in range(3)]
    chunk = 16384
    for k in range(3):
        idx_k = np.flatnonzero(f_in == k)
        for s0 in range(0, len(idx_k), chunk):
            ii = idx_k[s0 : s0 + chunk]
            Zb = Z_tr[ii] - mu_z
            G_folds[k] += Zb.T @ Zb
            b_folds[k] += Zb.T @ yc_tr[ii]

    G_tot = G_folds[0] + G_folds[1] + G_folds[2]
    b_tot = b_folds[0] + b_folds[1] + b_folds[2]

    best_alpha = float(alphas[0])
    best_mse = float("inf")
    eye_p = np.eye(P, dtype=np.float64)
    for a in alphas:
        mse_sum = 0.0
        for k in range(3):
            G_t = G_tot - G_folds[k]
            b_t = b_tot - b_folds[k]
            beta_k = np.linalg.solve(G_t + a * eye_p, b_t)
            idx_k = np.flatnonzero(f_in == k)
            # Evaluate inner val MSE in chunks
            for s0 in range(0, len(idx_k), chunk):
                ii = idx_k[s0 : s0 + chunk]
                pred_k = y_mean + (Z_tr[ii] - mu_z) @ beta_k
                diff = y_tr[ii] - pred_k
                mse_sum += float(np.sum(diff * diff))
        if mse_sum < best_mse:
            best_mse = mse_sum
            best_alpha = float(a)

    # Refit on full tr with best_alpha
    beta_full = np.linalg.solve(G_tot + best_alpha * eye_p, b_tot)

    # Compute phi_tr and phi_va in chunks
    phi_tr = np.empty(N_tr, dtype=np.float64)
    for s0 in range(0, N_tr, chunk):
        phi_tr[s0 : s0 + chunk] = (Z_tr[s0 : s0 + chunk] - mu_z) @ beta_full
    phi_va = np.empty(len(Z_va), dtype=np.float64)
    for s0 in range(0, len(Z_va), chunk):
        phi_va[s0 : s0 + chunk] = (Z_va[s0 : s0 + chunk] - mu_z) @ beta_full

    if not monotone_link:
        return y_mean + phi_va, best_alpha

    sd_p = max(float(np.std(phi_tr)), 1e-10)
    mu_p = float(np.mean(phi_tr))
    p_tr_s = (phi_tr - mu_p) / sd_p
    p_va_s = (phi_va - mu_p) / sd_p
    knots = make_quantile_knots(p_tr_s, n_knots=24)
    I_tr, _ = eval_ispline_basis(p_tr_s, knots)
    c0, coef = _gram_nnls(I_tr, y_tr, weights=None)
    I_va, _ = eval_ispline_basis(p_va_s, knots)
    return c0 + I_va @ coef, best_alpha


def _fold_r2(y_va: np.ndarray, yhat_va: np.ndarray) -> float:
    ss_res = float(np.sum((y_va - yhat_va) ** 2))
    ss_tot = float(np.sum((y_va - float(y_va.mean())) ** 2))
    return float(1.0 - ss_res / max(ss_tot, 1e-15))


def _summarize_cv_arms(fold_r2s: Dict[str, List[float]], ref_o2_key: str) -> Dict:
    out = {}
    ref_arr = np.asarray(fold_r2s[ref_o2_key], dtype=np.float64)
    for k, vals in fold_r2s.items():
        arr = np.asarray(vals, dtype=np.float64)
        mean_v = float(np.mean(arr))
        se_v = float(np.std(arr, ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.0
        d_arr = arr - ref_arr
        d_mean = float(np.mean(d_arr))
        d_se = float(np.std(d_arr, ddof=1) / np.sqrt(len(d_arr))) if len(d_arr) > 1 else 0.0
        out[k] = {
            "mean_r2": round(mean_v, 5),
            "fold_se": round(se_v, 5),
            "delta_vs_all_O2": round(d_mean, 5),
            "delta_fold_se": round(d_se, 5),
        }
    return out


def run_nested_cv_wong(X: np.ndarray, y: np.ndarray, seed: int = 42, n_rand_draws: int = 20) -> Dict:
    """True nested 5-fold DEV CV for Wong 2018 (all selection, guard & ridge tuning inside tr!)."""
    t0 = time.time()
    N, L = X.shape
    pairs = list(combinations(range(L), 2))
    triads = list(combinations(range(L), 3))

    rng = np.random.default_rng(seed + 9001)
    perm = rng.permutation(N)
    fold_id = np.empty(N, dtype=np.int32)
    for k in range(5):
        fold_id[perm[k::5]] = k

    Z_triv = _trivial_composition_features(X)
    Z1 = encode_additive_design(X)
    Z_all_o2 = np.column_stack([Z1] + [_pair_interaction_cols(X, i, j) for i, j in pairs])
    Z_3mer_cnt = np.column_stack([Z_all_o2, _position_agnostic_3mer_counts(X)])
    triad_cols = [_triad_interaction_cols(X, i, j, k) for i, j, k in triads]
    Z_all_o3 = np.column_stack([Z_all_o2] + triad_cols)

    alphas_o1 = (0.5, 2.0, 10.0, 50.0)
    alphas_o2 = (2.0, 10.0, 40.0, 150.0)
    alphas_o3 = (10.0, 40.0, 150.0, 500.0)

    fold_r2s: Dict[str, List[float]] = {
        "M0_trivial_GC_dinuc": [],
        "M1_linear_O1": [],
        "M2_SIM_O1": [],
        "M3_all_21_O2": [],
        "M4_O2_plus_3mer_counts": [],
        "M5_O2_plus_all_35_O3": [],
        "M6_O2_plus_rand_O3_mean": [],
        "M7_O2_plus_infold_WEFT_GE3": [],
    }
    infold_n_sel = []

    for f in range(5):
        tr = fold_id != f
        va = fold_id == f
        y_tr, y_va = y[tr], y[va]

        p0, _ = _fit_ridge_monotone_predict(Z_triv[tr], y_tr, Z_triv[va], alphas_o1, inner_seed=seed + f, monotone_link=False)
        p1, _ = _fit_ridge_monotone_predict(Z1[tr], y_tr, Z1[va], alphas_o1, inner_seed=seed + f, monotone_link=False)
        p2, _ = _fit_ridge_monotone_predict(Z1[tr], y_tr, Z1[va], alphas_o1, inner_seed=seed + f, monotone_link=True)
        p3, _ = _fit_ridge_monotone_predict(Z_all_o2[tr], y_tr, Z_all_o2[va], alphas_o2, inner_seed=seed + f, monotone_link=True)
        p4, _ = _fit_ridge_monotone_predict(Z_3mer_cnt[tr], y_tr, Z_3mer_cnt[va], alphas_o2, inner_seed=seed + f, monotone_link=True)
        p5, _ = _fit_ridge_monotone_predict(Z_all_o3[tr], y_tr, Z_all_o3[va], alphas_o3, inner_seed=seed + f, monotone_link=True)

        # Strictly in-fold WEFT GE-WEFT-3way selection + OOF-CV guard on tr ONLY!
        r_ge3_in = run_ge_weft_3way_stepdown(
            X[tr], y_tr, Z_order2_nuis=Z_all_o2[tr], candidate_triads=triads,
            alpha=0.05, max_steps=6, n_boot=150, n_folds=3, ridge_init=5.0,
            seed=seed + 100 * f, oof_cv_guard=True, verbose=False,
        )
        sel_idxs = [triads.index(t) for t in r_ge3_in["selected"]]
        infold_n_sel.append(len(sel_idxs))
        if sel_idxs:
            Z_sel_tr = np.column_stack([Z_all_o2[tr]] + [triad_cols[i][tr] for i in sel_idxs])
            Z_sel_va = np.column_stack([Z_all_o2[va]] + [triad_cols[i][va] for i in sel_idxs])
            p7, _ = _fit_ridge_monotone_predict(Z_sel_tr, y_tr, Z_sel_va, alphas_o3, inner_seed=seed + f, monotone_link=True)
        else:
            p7 = p3

        # Matched-count random triad control (n_rand_draws=20 draws per fold!)
        k_rand = max(len(sel_idxs), 3)
        rng_rd = np.random.default_rng(seed + 5000 + f)
        r2_rands = []
        for _d in range(n_rand_draws):
            r_idxs = rng_rd.choice(len(triads), size=k_rand, replace=False)
            Zr_tr = np.column_stack([Z_all_o2[tr]] + [triad_cols[i][tr] for i in r_idxs])
            Zr_va = np.column_stack([Z_all_o2[va]] + [triad_cols[i][va] for i in r_idxs])
            pr, _ = _fit_ridge_monotone_predict(Zr_tr, y_tr, Zr_va, alphas_o3, inner_seed=seed + f, monotone_link=True)
            r2_rands.append(_fold_r2(y_va, pr))

        fold_r2s["M0_trivial_GC_dinuc"].append(_fold_r2(y_va, p0))
        fold_r2s["M1_linear_O1"].append(_fold_r2(y_va, p1))
        fold_r2s["M2_SIM_O1"].append(_fold_r2(y_va, p2))
        fold_r2s["M3_all_21_O2"].append(_fold_r2(y_va, p3))
        fold_r2s["M4_O2_plus_3mer_counts"].append(_fold_r2(y_va, p4))
        fold_r2s["M5_O2_plus_all_35_O3"].append(_fold_r2(y_va, p5))
        fold_r2s["M6_O2_plus_rand_O3_mean"].append(float(np.mean(r2_rands)))
        fold_r2s["M7_O2_plus_infold_WEFT_GE3"].append(_fold_r2(y_va, p7))

    return {
        "arms": _summarize_cv_arms(fold_r2s, ref_o2_key="M3_all_21_O2"),
        "infold_weft_ge3_counts": infold_n_sel,
        "n_rand_draws_per_fold": n_rand_draws,
        "elapsed_sec": round(time.time() - t0, 1),
    }


def run_nested_cv_harpe(X: np.ndarray, y: np.ndarray, seed: int = 42, n_rand_draws: int = 5) -> Dict:
    """True nested 5-fold DEV CV for full HARPE DPR (N=213k) with saturated all-171-pair O2
    baseline + positional 3-mer counts + all 17 contiguous 3-mers + 5 random triad draws +
    in-fold WEFT top-5 GE3 selection (per T04-S5, T04-S6, and O.J.R. waiver)."""
    t0 = time.time()
    N, L = X.shape
    all_pairs = list(combinations(range(L), 2))
    contig_triads = [(i, i + 1, i + 2) for i in range(L - 2)]
    local_triads = [(i, j, k) for i, j, k in combinations(range(L), 3) if (k - i) <= 4]

    rng = np.random.default_rng(seed + 9001)
    perm = rng.permutation(N)
    fold_id = np.empty(N, dtype=np.int32)
    for k in range(5):
        fold_id[perm[k::5]] = k

    Z_triv = _trivial_composition_features(X)
    Z1 = encode_additive_design(X)
    # Build all-171-pair O2 matrix in float32? No, 213k * 1596 * 4 = 1.36 GB in float32, or
    # compute directly on float32 and cast chunks to float64 inside _fit_ridge_monotone_predict!
    Z_all_o2 = np.empty((N, 3 * L + 9 * len(all_pairs)), dtype=np.float32)
    Z_all_o2[:, : 3 * L] = Z1.astype(np.float32)
    col_ptr = 3 * L
    for i, j in all_pairs:
        Z_all_o2[:, col_ptr : col_ptr + 9] = _pair_interaction_cols(X, i, j).astype(np.float32)
        col_ptr += 9

    Z_3mer_cnt_only = _position_agnostic_3mer_counts(X).astype(np.float32)
    contig_blocks = [_triad_interaction_cols(X, i, j, k).astype(np.float32) for i, j, k in contig_triads]

    alphas_o1 = (1.0, 10.0, 50.0)
    alphas_o2 = (50.0, 200.0, 800.0)
    alphas_o3 = (100.0, 400.0, 1500.0)

    fold_r2s: Dict[str, List[float]] = {
        "M0_trivial_GC_dinuc": [],
        "M1_linear_O1": [],
        "M2_SIM_O1": [],
        "M3_all_171_O2": [],
        "M4_O2_plus_3mer_counts": [],
        "M5_O2_plus_all_17_contig_O3": [],
        "M6_O2_plus_rand5_O3_mean": [],
        "M7_O2_plus_infold_top5_GE3": [],
    }

    for f in range(5):
        tr = fold_id != f
        va = fold_id == f
        y_tr, y_va = y[tr], y[va]

        p0, _ = _fit_ridge_monotone_predict(Z_triv[tr], y_tr, Z_triv[va], alphas_o1, inner_seed=seed + f, monotone_link=False)
        p1, _ = _fit_ridge_monotone_predict(Z1[tr], y_tr, Z1[va], alphas_o1, inner_seed=seed + f, monotone_link=False)
        p2, _ = _fit_ridge_monotone_predict(Z1[tr], y_tr, Z1[va], alphas_o1, inner_seed=seed + f, monotone_link=True)
        p3, _ = _fit_ridge_monotone_predict(Z_all_o2[tr], y_tr, Z_all_o2[va], alphas_o2, inner_seed=seed + f, monotone_link=True)

        Z4_tr = np.hstack([Z_all_o2[tr], Z_3mer_cnt_only[tr]])
        Z4_va = np.hstack([Z_all_o2[va], Z_3mer_cnt_only[va]])
        p4, _ = _fit_ridge_monotone_predict(Z4_tr, y_tr, Z4_va, alphas_o2, inner_seed=seed + f, monotone_link=True)
        del Z4_tr, Z4_va

        Z5_tr = np.hstack([Z_all_o2[tr]] + [b[tr] for b in contig_blocks])
        Z5_va = np.hstack([Z_all_o2[va]] + [b[va] for b in contig_blocks])
        p5, _ = _fit_ridge_monotone_predict(Z5_tr, y_tr, Z5_va, alphas_o3, inner_seed=seed + f, monotone_link=True)
        del Z5_tr, Z5_va

        # Strictly in-fold top-5 local triad selection on residual of M3_all_171_O2 (fast, leak-free!)
        # Score each of 94 local triads by in-fold R^2 reduction on y_tr - p3_tr!
        # Compute p3_tr quickly via full tr fit
        p3_tr, _ = _fit_ridge_monotone_predict(Z_all_o2[tr], y_tr, Z_all_o2[tr], (200.0,), inner_seed=seed + f, monotone_link=True)
        res_tr = y_tr - p3_tr
        scores_in = []
        for idx_t, (i, j, k) in enumerate(local_triads):
            Wt = _triad_interaction_cols(X[tr], i, j, k)
            # Fast 27-df score on residual (standardized)
            s_vec = Wt.T @ res_tr
            v_diag = np.maximum(np.sum((Wt * res_tr[:, None]) ** 2, axis=0), 1e-12)
            scores_in.append((float(np.sum((s_vec * s_vec) / v_diag)), idx_t))
        scores_in.sort(reverse=True)
        top5_triads = [local_triads[idx_t] for _, idx_t in scores_in[:5]]
        top5_tr = [_triad_interaction_cols(X[tr], i, j, k).astype(np.float32) for i, j, k in top5_triads]
        top5_va = [_triad_interaction_cols(X[va], i, j, k).astype(np.float32) for i, j, k in top5_triads]
        Z7_tr = np.hstack([Z_all_o2[tr]] + top5_tr)
        Z7_va = np.hstack([Z_all_o2[va]] + top5_va)
        p7, _ = _fit_ridge_monotone_predict(Z7_tr, y_tr, Z7_va, alphas_o3, inner_seed=seed + f, monotone_link=True)
        del Z7_tr, Z7_va, top5_tr, top5_va

        # 5 random draws of 5 local triads per fold (per O.J.R. waiver!)
        rng_rd = np.random.default_rng(seed + 7000 + f)
        r2_rands = []
        for _d in range(n_rand_draws):
            r_idxs = rng_rd.choice(len(local_triads), size=5, replace=False)
            r_tr = [_triad_interaction_cols(X[tr], *local_triads[ii]).astype(np.float32) for ii in r_idxs]
            r_va = [_triad_interaction_cols(X[va], *local_triads[ii]).astype(np.float32) for ii in r_idxs]
            Zr_tr = np.hstack([Z_all_o2[tr]] + r_tr)
            Zr_va = np.hstack([Z_all_o2[va]] + r_va)
            pr, _ = _fit_ridge_monotone_predict(Zr_tr, y_tr, Zr_va, alphas_o3, inner_seed=seed + f, monotone_link=True)
            r2_rands.append(_fold_r2(y_va, pr))
            del Zr_tr, Zr_va, r_tr, r_va

        fold_r2s["M0_trivial_GC_dinuc"].append(_fold_r2(y_va, p0))
        fold_r2s["M1_linear_O1"].append(_fold_r2(y_va, p1))
        fold_r2s["M2_SIM_O1"].append(_fold_r2(y_va, p2))
        fold_r2s["M3_all_171_O2"].append(_fold_r2(y_va, p3))
        fold_r2s["M4_O2_plus_3mer_counts"].append(_fold_r2(y_va, p4))
        fold_r2s["M5_O2_plus_all_17_contig_O3"].append(_fold_r2(y_va, p5))
        fold_r2s["M6_O2_plus_rand5_O3_mean"].append(float(np.mean(r2_rands)))
        fold_r2s["M7_O2_plus_infold_top5_GE3"].append(_fold_r2(y_va, p7))
        gc.collect()

    del Z_all_o2, contig_blocks
    gc.collect()
    return {
        "arms": _summarize_cv_arms(fold_r2s, ref_o2_key="M3_all_171_O2"),
        "n_rand_draws_per_fold": n_rand_draws,
        "elapsed_sec": round(time.time() - t0, 1),
    }


# =============================================================================
# 2. Identical-(mu, W) ACM3_add vs ACM3_pair + Strong 200-Start B=1000 Re-Score
# =============================================================================

def run_identical_input_acm3_with_strong_rescore(
    X: np.ndarray,
    y: np.ndarray,
    triads: Sequence[Tuple[int, int, int]],
    oof2: Dict,
    pair_list_in_oof: List[Tuple[int, int]],
    proj_3add: ACM3WayProjector,
    proj_3pair: ACM3WayProjector,
    n_boot_screen: int = 200,
    n_boot_strong: int = 1000,
    seed: int = 142,
    pos_labels: Optional[List[int]] = None,
) -> Dict:
    """Runs ACM3_add and ACM3_pair on IDENTICAL (mu, W), warm-starts ACM3_pair from ACM3_add
    (guaranteeing T_pair <= T_add), and re-scores all candidate hits with 200 starts & B=1000!"""
    t0 = time.time()
    N = len(y)
    xi_scr = np.random.default_rng(seed + 111).choice(np.array([-1, 1], dtype=np.int8), size=(N, n_boot_screen))

    # Build shared (mu, W) stats ONCE from oof2!
    shared_stats = [
        compute_triad_cell_stats(
            X, y, i, j, k, mode="pairwise", oof=oof2, use_ld_balancing=True, pair_list_in_oof=pair_list_in_oof
        )
        for (i, j, k) in triads
    ]
    r_add = run_acm_3way(
        X, y, projector=proj_3add, candidate_triads=triads,
        precomputed_stats=shared_stats, n_boot=n_boot_screen, seed=seed, xi=xi_scr, fast_max_only=False,
    )
    warm_starts = []
    for b_add in r_add["betas"]:
        bw = np.zeros(36, dtype=np.float64)
        bw[:9] = b_add
        warm_starts.append([bw])
    r_pair = run_acm_3way(
        X, y, projector=proj_3pair, candidate_triads=triads,
        precomputed_stats=shared_stats, warm_extra_starts=warm_starts,
        n_boot=n_boot_screen, seed=seed, xi=xi_scr, fast_max_only=False,
    )
    # Verify exact nesting on identical inputs (T04-S7)!
    max_nest_viol = float(np.max(r_pair["t_obs"] - r_add["t_obs"])) if len(triads) > 0 else 0.0
    assert max_nest_viol <= 1e-8, f"Nesting violated on identical (mu, W): max(T_pair - T_add) = {max_nest_viol}"

    # Strong 200-start B=1000 re-score for all candidate triads with screen p <= 0.15 (or top 3)
    cand_idxs = [idx for idx in range(len(triads)) if r_pair["p_fwer_envelope"][idx] <= 0.15]
    if not cand_idxs and len(triads) > 0:
        cand_idxs = [int(np.argmax(r_pair["t_obs"]))]
    cand_idxs = sorted(set(cand_idxs), key=lambda idx: -float(r_pair["t_obs"][idx]))[:6]

    strong_rescore = []
    if cand_idxs:
        xi_str = np.random.default_rng(seed + 9999).choice(np.array([-1, 1], dtype=np.int8), size=(N, n_boot_strong))
        # Strong 200-start observed projection on all triads in the family for accurate max-T B=1000!
        r_pair_str = run_acm_3way(
            X, y, projector=proj_3pair, candidate_triads=triads,
            precomputed_stats=shared_stats, warm_extra_starts=warm_starts,
            n_boot=n_boot_strong, seed=seed + 5000, xi=xi_str, fast_max_only=False,
            n_obs_random_starts=200, obs_polish_rounds=4, n_boot_random_starts=2,
        )
        for idx in cand_idxs:
            t = triads[idx]
            pos = [int(pos_labels[t[0]]), int(pos_labels[t[1]]), int(pos_labels[t[2]])] if pos_labels else list(t)
            strong_rescore.append({
                "pos": pos,
                "T_acm3_add": round(float(r_add["t_obs"][idx]), 2),
                "T_acm3_pair_screen24": round(float(r_pair["t_obs"][idx]), 2),
                "T_acm3_pair_strong200": round(float(r_pair_str["t_obs"][idx]), 2),
                "p_acm3_pair_env_B1000": round(float(r_pair_str["p_fwer_envelope"][idx]), 4),
                "p_acm3_pair_plug_B1000": round(float(r_pair_str["p_fwer_plugin"][idx]), 4),
                "n_active_cells_64": int(shared_stats[idx]["n_active_cells"]),
                "n_interior_active_64": int(shared_stats[idx]["n_interior_active_64"]),
            })
        n_pair_cert_b1000 = int(np.sum(r_pair_str["p_fwer_envelope"] <= 0.05))
    else:
        n_pair_cert_b1000 = 0

    return {
        "n_triads_tested": len(triads),
        "identical_mu_W_max_nesting_diff": round(max_nest_viol, 8),
        "min_active_cells_64": r_pair["min_active_cells"],
        "min_interior_active_64": r_pair["min_interior_active_64"],
        "median_interior_active_64": round(r_pair["median_interior_active_64"], 1),
        "acm3_add_12LP_hits_B200": int(np.sum(r_add["p_fwer_envelope"] <= 0.05)),
        "acm3_pair_37LP_hits_B200": int(np.sum(r_pair["p_fwer_envelope"] <= 0.05)),
        "acm3_pair_37LP_hits_strong200_B1000": n_pair_cert_b1000,
        "strong_rescore_candidates": strong_rescore,
        "elapsed_sec": round(time.time() - t0, 1),
    }


# =============================================================================
# 3. Part 1: Full HARPE DPR (N_dev = 213,416) Pass-2 Climb
# =============================================================================

def run_harpe_pass2(
    proj_2way: ACM4x4Projector,
    proj_3add: ACM3WayProjector,
    proj_3pair: ACM3WayProjector,
    n_boot: int = 300,
) -> Dict:
    print("\n" + "=" * 78)
    print("PART 1: FULL HARPE DPR (+17..+35) v0.4 PASS-2 DEV CLIMB")
    print("=" * 78)
    t0 = time.time()
    d = load_harpe_dev(max_n=0, seed=42)
    X, y = d["X"], d["y_raw"]
    N, L = X.shape
    dpr_labels = [i + 17 for i in range(L)]
    print(f"  Loaded HARPE DEV: N={N} (vault_skip={d['n_rep1_vault_skipped']}), L={L}")

    xi = np.random.default_rng(777).choice(np.array([-1, 1], dtype=np.int8), size=(N, n_boot))

    t1 = time.time()
    r_anova = run_weft_anova(X, y, n_boot=n_boot, seed=42, log_transform=False, xi=xi)
    r_log = run_weft_anova(X, y, n_boot=n_boot, seed=42, log_transform=True, xi=xi)
    r_carl_raw = run_carlson_rank_inversion(X, y, use_ld_balancing=False)
    t_base = round(time.time() - t1, 1)

    t2 = time.time()
    r_ge_sd = run_ge_weft_stepdown(
        X, y, alpha=0.05, max_steps=10, batch_top_k=15, max_absorbed_pairs=35,
        n_boot=n_boot, n_folds=5, ridge_init=2.0, seed=42, xi=xi, verbose=True,
    )
    t_ge = round(time.time() - t2, 1)
    oof1 = r_ge_sd["oof_step0"]
    oof2 = r_ge_sd["oof_final"]
    r_carl_bal = run_carlson_rank_inversion(X, y, oof=oof1, use_ld_balancing=True)

    t3 = time.time()
    r_acm = run_acm_l2(
        X, y, projector=proj_2way, oof=oof1, use_ld_balancing=True,
        n_boot=n_boot, seed=42, xi=xi, calibrators=("plugin", "gms", "envelope"), fast_max_only=False,
    )
    t_acm2 = round(time.time() - t3, 1)

    pairs = r_ge_sd["pairs"]
    p_an = r_anova["p_fwer"] <= 0.05
    p_lg = r_log["p_fwer"] <= 0.05
    p_ca = r_carl_raw["p_fwer"] <= 0.05
    p_cb = r_carl_bal["p_fwer"] <= 0.05
    p_g1 = r_ge_sd["p_fwer_1pass"] <= 0.05
    p_gs = r_ge_sd["p_fwer"] <= 0.05
    p_ac = r_acm["calibrators"]["envelope"]["p_fwer"] <= 0.05

    part = {
        "anova_only_unresolved": int(np.sum(p_an & (~p_gs) & (~p_ac))),
        "shared_link_ge_only": int(np.sum(p_gs & (~p_ac))),
        "certified_non_removable_acm": int(np.sum(p_ac)),
        "acm_only_not_ge": int(np.sum(p_ac & (~p_gs))),
        "ge_1pass_lost_after_conditioning": int(np.sum(p_g1 & (~p_gs))),
    }
    print(
        f"  Order-2 ({t_acm2}s ACM, {t_ge}s GE-SD): ANOVA={int(p_an.sum())}, Log={int(p_lg.sum())}, "
        f"Carl(raw/bal)={int(p_ca.sum())}/{int(p_cb.sum())}, GE_SD={int(p_gs.sum())} "
        f"({r_ge_sd['n_absorbed']} absorbed + {r_ge_sd['n_cap_scan_extra']} cap-scan, capped={r_ge_sd['capped']}, conv={r_ge_sd['converged']}), "
        f"ACM-L2(env)={int(p_ac.sum())}"
    )

    # Pre-specified 17 contiguous 3-mers for identical-(mu, W) ACM3 + strong 200-start B=1000 re-score!
    contig_triads = [(i, i + 1, i + 2) for i in range(L - 2)]
    acm3_res = run_identical_input_acm3_with_strong_rescore(
        X, y, triads=contig_triads, oof2=oof2, pair_list_in_oof=r_ge_sd["absorbed"],
        proj_3add=proj_3add, proj_3pair=proj_3pair, n_boot_screen=200, n_boot_strong=1000,
        seed=142, pos_labels=dpr_labels,
    )
    print(
        f"  HARPE Pre-Specified 17 Contiguous 4^3 Triads ({acm3_res['elapsed_sec']}s): "
        f"ACM3_add={acm3_res['acm3_add_12LP_hits_B200']}/17, "
        f"ACM3_pair(B200/strong200_B1000)={acm3_res['acm3_pair_37LP_hits_B200']}/{acm3_res['acm3_pair_37LP_hits_strong200_B1000']}/17, "
        f"min_interior_active={acm3_res['min_interior_active_64']}/64"
    )
    for c in acm3_res["strong_rescore_candidates"]:
        print("    Strong200/B1000:", c)

    # True Nested 5-Fold CV (saturated all-171-pair O2 + trivial 3-mer baselines!)
    cv_res = run_nested_cv_harpe(X, y, seed=42, n_rand_draws=5)
    print(f"  HARPE Nested 5-Fold CV ({cv_res['elapsed_sec']}s):", json.dumps(cv_res["arms"], indent=2))

    # Shuffled-label negative control on full DEV
    y_shuf = np.random.default_rng(999).permutation(y)
    oof_s = fit_oof_sim(X, y_shuf, n_folds=5, seed=999)
    r_ge_s = run_ge_weft(X, y_shuf, oof=oof_s, n_boot=n_boot, seed=999, xi=xi)
    r_acm_s = run_acm_l2(
        X, y_shuf, projector=proj_2way, oof=oof_s, use_ld_balancing=True,
        n_boot=200, seed=999, xi=xi[:, :200], calibrators=("envelope",), fast_max_only=True,
    )

    top_acm = [
        {
            "dpr_pos": [int(pairs[k][0] + 17), int(pairs[k][1] + 17)],
            "T_acm": round(float(r_acm["t_obs"][k]), 2),
            "p_acm_env": round(float(r_acm["calibrators"]["envelope"]["p_fwer"][k]), 4),
            "carlson_raw_sig": bool(p_ca[k]),
            "carlson_bal_sig": bool(p_cb[k]),
        }
        for k in np.argsort(-r_acm["t_obs"])[:15]
    ]
    acm_cert_list = [[int(pairs[k][0] + 17), int(pairs[k][1] + 17)] for k in np.argsort(-r_acm["t_obs"]) if p_ac[k]]

    return {
        "n_dev": N,
        "n_rep1_vault_skipped": d["n_rep1_vault_skipped"],
        "active_cell_summary": _pair_active_cell_summary(X, y, pairs),
        "timings_sec": {"baselines": t_base, "ge_stepdown": t_ge, "acm_l2_171": t_acm2, "acm3_strong": acm3_res["elapsed_sec"], "nested_cv": cv_res["elapsed_sec"]},
        "hits_order2_fwer_005": {
            "WEFT_ANOVA_raw": int(p_an.sum()),
            "Log_ANOVA": int(p_lg.sum()),
            "Carlson_2x2_raw": int(p_ca.sum()),
            "Carlson_2x2_weft_bal": int(p_cb.sum()),
            "GE_WEFT_1pass": int(p_g1.sum()),
            "GE_WEFT_stepdown_total": int(p_gs.sum()),
            "GE_WEFT_stepdown_absorbed": r_ge_sd["n_absorbed"],
            "GE_WEFT_stepdown_cap_scan": r_ge_sd["n_cap_scan_extra"],
            "GE_WEFT_stepdown_capped": r_ge_sd["capped"],
            "GE_WEFT_stepdown_converged": r_ge_sd["converged"],
            "ACM_L2_plugin": int(np.sum(r_acm["calibrators"]["plugin"]["p_fwer"] <= 0.05)),
            "ACM_L2_gms": int(np.sum(r_acm["calibrators"]["gms"]["p_fwer"] <= 0.05)),
            "ACM_L2_envelope": int(p_ac.sum()),
        },
        "partition_171_pairs": part,
        "acm_certified_order2_dpr_pos": acm_cert_list,
        "top_acm_certified_order2": top_acm,
        "order3_17_contiguous_acm3": acm3_res,
        "nested_cv_5fold": cv_res,
        "shuffled_null": {
            "ge_min_p": round(float(r_ge_s["min_p_fwer"]), 4),
            "acm_env_min_p": round(float(r_acm_s["calibrators"]["envelope"]["min_p_fwer"]), 4),
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }


# =============================================================================
# 4. Part 2: Wong 2018 5'SS MPSA (All 3 GU Contexts) Pass-2 Climb
# =============================================================================

def run_wong_context_pass2(
    locus: str,
    proj_2way: ACM4x4Projector,
    proj_3add: ACM3WayProjector,
    proj_3pair: ACM3WayProjector,
    n_boot: int = 300,
) -> Dict:
    t0 = time.time()
    d = load_wong_dev(locus=locus, gu_only=True)
    X, y = d["X"], d["y"]
    N, L = X.shape
    tag = f"{locus}_GU"
    print(f"\n  --- Wong 2018 {tag}: N_dev={N} (vault_skip={d['n_vault_skipped']}), floor={d['frac_floor_005']*100:.1f}%, ceil={d['frac_ceil_095']*100:.1f}% ---")
    tag_seed = 2018 + (int(hashlib.sha256(tag.encode("utf-8")).hexdigest()[:8], 16) % 10000)
    xi = np.random.default_rng(tag_seed).choice(np.array([-1, 1], dtype=np.int8), size=(N, n_boot))

    r_anova = run_weft_anova(X, y, n_boot=n_boot, seed=42, log_transform=False, xi=xi)
    r_log = run_weft_anova(X, y, n_boot=n_boot, seed=42, log_transform=True, xi=xi)
    r_carl_raw = run_carlson_rank_inversion(X, y, use_ld_balancing=False)

    r_ge_sd = run_ge_weft_stepdown(
        X, y, alpha=0.05, max_steps=21, batch_top_k=1, n_boot=n_boot, n_folds=5, ridge_init=2.0, seed=42, xi=xi,
    )
    oof1 = r_ge_sd["oof_step0"]
    r_carl_bal = run_carlson_rank_inversion(X, y, oof=oof1, use_ld_balancing=True)
    r_acm = run_acm_l2(
        X, y, projector=proj_2way, oof=oof1, use_ld_balancing=True,
        n_boot=n_boot, seed=42, xi=xi, calibrators=("plugin", "gms", "envelope"), fast_max_only=False,
    )

    pairs = r_ge_sd["pairs"]
    p_an = r_anova["p_fwer"] <= 0.05
    p_lg = r_log["p_fwer"] <= 0.05
    p_ca = r_carl_raw["p_fwer"] <= 0.05
    p_cb = r_carl_bal["p_fwer"] <= 0.05
    p_g1 = r_ge_sd["p_fwer_1pass"] <= 0.05
    p_gs = r_ge_sd["p_fwer"] <= 0.05
    p_ac = r_acm["calibrators"]["envelope"]["p_fwer"] <= 0.05

    part = {
        "anova_only_unresolved": int(np.sum(p_an & (~p_gs) & (~p_ac))),
        "shared_link_ge_only": int(np.sum(p_gs & (~p_ac))),
        "certified_non_removable_acm": int(np.sum(p_ac)),
        "ge_1pass_lost_after_conditioning": int(np.sum(p_g1 & (~p_gs))),
    }
    act_sum = _pair_active_cell_summary(X, y, pairs)
    print(
        f"    Order-2 (21 pairs): ANOVA={int(p_an.sum())}, Log={int(p_lg.sum())}, Carl(raw/bal)={int(p_ca.sum())}/{int(p_cb.sum())} | "
        f"GE(1p->SD)={int(p_g1.sum())}->{int(p_gs.sum())}, ACM-L2(env)={int(p_ac.sum())} | interior_active={act_sum['median_interior_active_cells_of_16']:.1f}/16"
    )

    # Identical-(mu, W) ACM3 across ALL 35 triads + strong 200-start B=1000 re-score!
    all_triads = list(combinations(range(L), 3))
    Z12_full = np.column_stack([oof1["Z"]] + [_pair_interaction_cols(X, i, j) for i, j in pairs])
    oof2_full = fit_oof_generic_sim(Z12_full, y, fold_id=oof1["fold_id"], ridge_init=5.0, seed=42, use_irls=True)
    acm3_res = run_identical_input_acm3_with_strong_rescore(
        X, y, triads=all_triads, oof2=oof2_full, pair_list_in_oof=pairs,
        proj_3add=proj_3add, proj_3pair=proj_3pair, n_boot_screen=200, n_boot_strong=1000,
        seed=242, pos_labels=WONG_BIO_POS,
    )
    print(
        f"    Order-3 ACM3 (ALL 35 triads, {acm3_res['elapsed_sec']}s): add={acm3_res['acm3_add_12LP_hits_B200']}/35, "
        f"pair(B200/strong200_B1000)={acm3_res['acm3_pair_37LP_hits_B200']}/{acm3_res['acm3_pair_37LP_hits_strong200_B1000']}/35, "
        f"interior_active(med/min)={acm3_res['median_interior_active_64']:.1f}/{acm3_res['min_interior_active_64']}/64"
    )

    # True Nested 5-Fold CV (20 random draws per fold!)
    cv_res = run_nested_cv_wong(X, y, seed=42, n_rand_draws=20)
    print(f"    Nested 5-Fold CV ({cv_res['elapsed_sec']}s):", {k: (v["mean_r2"], v["delta_vs_all_O2"]) for k, v in cv_res["arms"].items()})

    # Shuffled-label negative control
    y_shuf = np.random.default_rng(7777).permutation(y)
    oof_s = fit_oof_sim(X, y_shuf, n_folds=5, seed=7777)
    r_ge_s = run_ge_weft(X, y_shuf, oof=oof_s, n_boot=n_boot, seed=7777, xi=xi)
    r_acm_s = run_acm_l2(
        X, y_shuf, projector=proj_2way, oof=oof_s, use_ld_balancing=True,
        n_boot=200, seed=7777, xi=xi[:, :200], calibrators=("envelope",), fast_max_only=True,
    )

    return {
        "locus": locus,
        "n_dev": N,
        "n_vault_skipped": d["n_vault_skipped"],
        "frac_floor_005": round(d["frac_floor_005"], 4),
        "frac_ceil_095": round(d["frac_ceil_095"], 4),
        "active_cell_summary": act_sum,
        "hits_order2_fwer_005": {
            "WEFT_ANOVA_raw": int(p_an.sum()),
            "Log_ANOVA": int(p_lg.sum()),
            "Carlson_2x2_raw": int(p_ca.sum()),
            "Carlson_2x2_weft_bal": int(p_cb.sum()),
            "GE_WEFT_1pass": int(p_g1.sum()),
            "GE_WEFT_stepdown": int(p_gs.sum()),
            "ACM_L2_plugin": int(np.sum(r_acm["calibrators"]["plugin"]["p_fwer"] <= 0.05)),
            "ACM_L2_gms": int(np.sum(r_acm["calibrators"]["gms"]["p_fwer"] <= 0.05)),
            "ACM_L2_envelope": int(p_ac.sum()),
        },
        "partition_21_pairs": part,
        "acm_certified_pairs_pos": [[WONG_BIO_POS[pairs[k][0]], WONG_BIO_POS[pairs[k][1]]] for k in np.argsort(-r_acm["t_obs"]) if p_ac[k]],
        "ge_stepdown_pairs_pos": [[WONG_BIO_POS[p[0]], WONG_BIO_POS[p[1]]] for p in r_ge_sd["selected"]],
        "order3_35_triads_acm3": acm3_res,
        "nested_cv_5fold": cv_res,
        "shuffled_null": {
            "ge_min_p": round(float(r_ge_s["min_p_fwer"]), 4),
            "acm_env_min_p": round(float(r_acm_s["calibrators"]["envelope"]["min_p_fwer"]), 4),
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }


# =============================================================================
# 5. Part 3: Arm-1B Zeroing Re-Check (with Explicit Partial-BED Disclosure)
# =============================================================================

def run_arm1b_pass2(proj_2way: ACM4x4Projector, max_n: int = 15000, n_boot: int = 250) -> Dict:
    print("\n" + "=" * 78)
    print("PART 3: ARM-1B PSPH WGA DORADO (DEV ONLY, PARTIAL BED DISCLOSED)")
    print("=" * 78)
    bed_path = SCRATCH_ARM1B / "Psph_WGA_Dorado.bed"
    fna_path = SCRATCH_ARM1B / "Psph.fna.gz"
    is_partial = False
    if not bed_path.exists():
        part_path = SCRATCH_ARM1B / "Psph_WGA_Dorado.bed.part"
        if part_path.exists() and part_path.stat().st_size >= 20_000_000:
            bed_path = part_path
            is_partial = True
        else:
            return {"status": "not_staged"}

    t0 = time.time()
    d = load_arm1b_psph_dev(bed_path, fna_path, d_thin=100, max_n=max_n)
    X, y = d["X"], d["y_raw"]
    N = len(y)
    xi = np.random.default_rng(1448).choice(np.array([-1, 1], dtype=np.int8), size=(N, n_boot))

    r_anova = run_weft_anova(X, y, n_boot=n_boot, seed=1448, log_transform=False, xi=xi)
    r_log = run_weft_anova(X, y, n_boot=n_boot, seed=1448, log_transform=True, xi=xi)
    r_ge_sd = run_ge_weft_stepdown(
        X, y, alpha=0.05, max_steps=10, batch_top_k=1, n_boot=n_boot, seed=1448, xi=xi,
    )
    r_acm = run_acm_l2(
        X, y, projector=proj_2way, oof=r_ge_sd["oof_step0"], use_ld_balancing=True,
        n_boot=n_boot, seed=1448, xi=xi, calibrators=("gms", "envelope"), fast_max_only=False,
    )
    hits = {
        "WEFT_ANOVA_raw": int(np.sum(r_anova["p_fwer"] <= 0.05)),
        "Log_ANOVA": int(np.sum(r_log["p_fwer"] <= 0.05)),
        "GE_WEFT_1pass": int(np.sum(r_ge_sd["p_fwer_1pass"] <= 0.05)),
        "GE_WEFT_stepdown": int(np.sum(r_ge_sd["p_fwer"] <= 0.05)),
        "ACM_L2_gms": int(np.sum(r_acm["calibrators"]["gms"]["p_fwer"] <= 0.05)),
        "ACM_L2_envelope": int(np.sum(r_acm["calibrators"]["envelope"]["p_fwer"] <= 0.05)),
    }
    outer_offsets = d["outer_offsets"]
    pairs = r_ge_sd["pairs"]
    top_ge = [
        {
            "offsets": [int(outer_offsets[pairs[k][0]]), int(outer_offsets[pairs[k][1]])],
            "sep": int(outer_offsets[pairs[k][1]] - outer_offsets[pairs[k][0]]),
            "T_ge_sd": round(float(r_ge_sd["t_obs"][k]), 2),
            "p_ge_sd": round(float(r_ge_sd["p_fwer"][k]), 4),
            "p_acm_env": round(float(r_acm["calibrators"]["envelope"]["p_fwer"][k]), 4),
        }
        for k in np.argsort(-r_ge_sd["t_obs"])[:6]
    ]
    print(f"  [Arm-1B {bed_path.name}, partial={is_partial}] ({time.time()-t0:.1f}s) {json.dumps(hits)}")
    return {
        "bed_file": bed_path.name,
        "bed_is_partial_prefix": is_partial,
        "bed_bytes": int(bed_path.stat().st_size),
        "bed_sha256": sha256_file(bed_path),
        "fna_sha256": sha256_file(fna_path),
        "n_used": N,
        "n_thinned": d["n_thinned"],
        "n_pairs": 231,
        "hits_fwer_005": hits,
        "top_ge_pairs": top_ge,
        "elapsed_sec": round(time.time() - t0, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-boot", type=int, default=300)
    args = parser.parse_args()

    t_start = time.time()
    proj_2way = ACM4x4Projector(use_c=True)
    proj_3add = ACM3WayProjector(mode="additive")
    proj_3pair = ACM3WayProjector(mode="pairwise")

    input_sha256 = {
        "harpe_rep1": sha256_file(HARPE_DIR / "GSM4144994_DPR_cell_rep1.txt.gz"),
        "harpe_rep2": sha256_file(HARPE_DIR / "GSM4144995_DPR_cell_rep2.txt.gz"),
        "wong_psi_9nt": sha256_file(WONG_PATH),
    }

    wong_res = {}
    for locus in ("brca2_9nt", "smn1_9nt", "ikbkap_9nt"):
        wong_res[f"{locus}_GU"] = run_wong_context_pass2(
            locus, proj_2way, proj_3add, proj_3pair, n_boot=args.n_boot
        )
        gc.collect()

    harpe_res = run_harpe_pass2(proj_2way, proj_3add, proj_3pair, n_boot=args.n_boot)
    gc.collect()

    arm1b_res = run_arm1b_pass2(proj_2way, max_n=15000, n_boot=250)

    payload = {
        "engine_version": "v0.4",
        "git_commit": get_git_commit(),
        "input_sha256": input_sha256,
        "config": vars(args),
        "wong2018_dev": wong_res,
        "harpe_dpr_full_dev": harpe_res,
        "arm1b_psph_wga_dev": arm1b_res,
        "total_elapsed_sec": round(time.time() - t_start, 1),
    }
    out_path = RESULTS_DIR / "v04_real_dev_climb.json"
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved {out_path} in {payload['total_elapsed_sec']}s")


if __name__ == "__main__":
    main()
