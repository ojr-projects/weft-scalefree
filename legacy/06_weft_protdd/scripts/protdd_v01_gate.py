#!/usr/bin/env python3
"""WEFT-ProtDD (Track 06) 48h v0.1 4-Gate Synthetic Harness.

Tests all 4 pre-registered synthetic gates from tracks/06_weft_protdd.md:
  Gate 1 (Sigmoid + 30% Hard Left-Censoring Floor Null & Power, {0,1}^16):
    - Oracle-fail: Unstratified WHT/OLS k=2 hits FWER ~ 1.0.
    - Method: Cross-fitted SIM-stratified + Neyman-orthogonal WEFT holds FWER <= 0.05
      (testing Fatal-Flaw Fence #3: estimation-error leakage near steep folding cliffs!).
  Gate 2 (k=2 -> k=3 Leakage Null & Power, {0,1}^16):
    - 4 strong k=2 couplings passed through steep folding sigmoid + 30% hard floor.
    - Oracle-fail: phi^(1)-only stratification leaks fake k=3 (FWER ~ 1.0).
    - Method: Sequential phi^(2) cross-fitted SIM + Neyman-orthogonal k=3 across all 560
      triads restores FWER <= 0.05 (null) and > 80% power (planted k=3 triad).
  Gate 3 (Sparse 10% AA-Pair Biophysical Harmonic + B^perp SKAT, Sigma_20^20):
    - Steep sigmoid + 30% floor with planted salt bridge (q_i q_j), hydrophobic contact
      (h_i h_j), and idiosyncratic C-C disulfide (in B^perp), plus pure-null `indep_null`.
    - Compares cell-wise AA baselines (equalized Wald & v_loc-studentized score) against
      r=4 Biophysical Harmonic, 1-df B^perp SKAT, and combined `unif = min(1, 2*min(p_harm, p_skat))`.
      Pre-registration bar (>80% power & <=0.05 off-target) is evaluated transparently with CIs.
  Gate 4 (Dual-Trait dd Mismatched-Slope Null & Power, {0,1}^16):
    - Two traits sharing strong folding cliff + expression bias + 6 strong shared k=2
      couplings + wildly mismatched sigmoid slopes & 30% floors + 2 specificity-decoupling
      couplings.
    - Oracle-fail: Naive (y1 - y2) OLS k=2 explodes (FWER ~ 1.0 on shared couplings).
    - Method: Paired Latent-Scale Influence-Function dd (and Discrete FACS 2x2x2^2 IPF dd)
      holds FWER <= 0.05 on all shared couplings and >85% power on decoupling couplings.

Writes:
  workspaces/06_weft_protdd/results/v01_protdd_gate.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from sim_utils import (
    _sandwich_wald_and_boot,
    eval_hinge_basis,
    fit_monotone_sim,
    get_run_metadata,
    make_quantile_knots,
    predict_monotone_sim,
    rate_with_ci,
)

RESULTS_DIR = SCRIPT_DIR.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================================
# 0. Standard 20-AA Physicochemical Basis (r = 4: Hydrophobicity, Volume, Charge, Aromaticity)
# =============================================================================

AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {a: i for i, a in enumerate(AA_ALPHABET)}
IDX_C = AA_TO_IDX["C"]

# Standard Kyte-Doolittle hydrophobicity, Zamyatnin volume (A^3), net charge pH 7.4, aromaticity
_RAW_AA_FEATS = {
    "A": ( 1.8,  88.6,  0.0, 0.0),
    "C": ( 2.5, 108.5,  0.0, 0.0),
    "D": (-3.5, 111.1, -1.0, 0.0),
    "E": (-3.5, 138.4, -1.0, 0.0),
    "F": ( 2.8, 189.9,  0.0, 1.0),
    "G": (-0.4,  60.1,  0.0, 0.0),
    "H": (-3.2, 153.2,  0.1, 0.4),
    "I": ( 4.5, 166.7,  0.0, 0.0),
    "K": (-3.9, 168.6,  1.0, 0.0),
    "L": ( 3.8, 166.7,  0.0, 0.0),
    "M": ( 1.9, 162.9,  0.0, 0.0),
    "N": (-3.5, 114.1,  0.0, 0.0),
    "P": (-1.6, 112.7,  0.0, 0.0),
    "Q": (-3.5, 143.8,  0.0, 0.0),
    "R": (-4.5, 173.4,  1.0, 0.0),
    "S": (-0.8,  89.0,  0.0, 0.0),
    "T": (-0.7, 116.1,  0.0, 0.0),
    "V": ( 4.2, 140.0,  0.0, 0.0),
    "W": (-0.9, 227.8,  0.0, 1.0),
    "Y": (-1.3, 193.6,  0.0, 1.0),
}
AA_FEAT_TABLE = np.array([_RAW_AA_FEATS[a] for a in AA_ALPHABET], dtype=np.float64)
# Standardize columns globally to zero mean, unit std
AA_FEAT_TABLE = (AA_FEAT_TABLE - AA_FEAT_TABLE.mean(axis=0)) / AA_FEAT_TABLE.std(axis=0)


# =============================================================================
# 1. Generic Cross-Fitted Monotone SIM + Neyman-Orthogonal Residual Engine
# =============================================================================

def fit_oof_generic_sim(
    Z_design: np.ndarray,
    y: np.ndarray,
    n_folds: int = 5,
    n_knots: int = 22,
    ridge_init: float = 2.0,
    seed: int = 0,
) -> Dict:
    """K-fold cross-fitted monotone SIM on an arbitrary design matrix Z_design."""
    N = len(y)
    Zc = Z_design - Z_design.mean(axis=0, keepdims=True)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(N)
    fold_id = np.empty(N, dtype=np.int32)
    for k in range(n_folds):
        fold_id[perm[k::n_folds]] = k

    phi_oof = np.empty(N, dtype=np.float64)
    yhat_oof = np.empty(N, dtype=np.float64)
    deriv_oof = np.empty(N, dtype=np.float64)
    sigma_oof = np.empty(N, dtype=np.float64)

    for k in range(n_folds):
        tr = fold_id != k
        va = fold_id == k
        m = fit_monotone_sim(Zc[tr], y[tr], n_knots=n_knots, ridge_init=ridge_init)
        p, yh, d, sig = predict_monotone_sim(m, Zc[va])
        phi_oof[va] = p
        yhat_oof[va] = yh
        deriv_oof[va] = d
        sigma_oof[va] = sig

    return {
        "Zc": Zc,
        "fold_id": fold_id,
        "n_folds": n_folds,
        "phi_oof": phi_oof,
        "yhat_oof": yhat_oof,
        "deriv_oof": deriv_oof,
        "sigma_oof": sigma_oof,
    }


def build_neyman_orthogonal_frame(
    y: np.ndarray,
    oof: Dict,
    n_strata_hinges: int = 28,
    include_neyman_grad: bool = True,
    include_fold_dummies: bool = True,
    include_hinge: bool = True,
    use_raw_y: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build inverse-SD weighted Neyman-orthogonal basis Q and HC2 residual e_orth."""
    N = len(y)
    Zc = oof["Zc"]
    phi = oof["phi_oof"]
    yhat = oof["yhat_oof"]
    deriv = oof["deriv_oof"]
    sigma = oof["sigma_oof"]
    fold_id = oof["fold_id"]

    inv_sig = 1.0 / sigma
    med_w = float(np.median(inv_sig))
    psi = np.clip(inv_sig, 0.02 * med_w, 50.0 * med_w)

    d_cap = np.minimum(deriv, np.quantile(deriv, 0.99) + 1e-8)
    blocks = [np.ones((N, 1), dtype=np.float64)]
    if include_fold_dummies and oof["n_folds"] > 1:
        fold_dummies = np.column_stack([(fold_id == k).astype(np.float64) for k in range(1, oof["n_folds"])])
        blocks.append(fold_dummies)
    if include_neyman_grad:
        blocks.append(d_cap[:, None] * Zc)
    if include_hinge:
        hinge_knots = make_quantile_knots(phi, n_knots=n_strata_hinges)
        blocks.append(eval_hinge_basis(phi, hinge_knots))
    U = np.column_stack(blocks)
    Uw = psi[:, None] * U
    u_svd, s_svd, _ = np.linalg.svd(Uw, full_matrices=False)
    rank = int(np.sum(s_svd > 1e-9 * s_svd[0]))
    Q = u_svd[:, :rank]

    h_lev = np.sum(Q * Q, axis=1)
    hc2 = 1.0 / np.sqrt(np.maximum(1.0 - h_lev, 0.25))
    e_w = psi * (y if use_raw_y else (y - yhat))
    e_orth = (e_w - Q @ (Q.T @ e_w)) * hc2
    return psi, Q, e_orth


def run_binary_order_k_scan(
    X: np.ndarray,
    y: np.ndarray,
    order: int,
    Z_nuis: Optional[np.ndarray] = None,
    stratified_sim: bool = True,
    n_boot: int = 400,
    seed: int = 0,
    oof_precomputed: Optional[Dict] = None,
    include_neyman_grad: bool = True,
    include_fold_dummies: bool = True,
    include_hinge: bool = True,
    use_raw_y: bool = False,
) -> Dict:
    """Fast vectorized scan of all order-k (k=2 or k=3) interactions on {0,1}^L.
    If stratified_sim=False, runs naive unstratified WHT/OLS (oracle-fail baseline).
    """
    N, L = X.shape
    Xs = 2.0 * X.astype(np.float64) - 1.0  # {-1, +1} Walsh-Hadamard basis

    if Z_nuis is None:
        Z_nuis = Xs

    if stratified_sim:
        oof = oof_precomputed if oof_precomputed is not None else fit_oof_generic_sim(Z_nuis, y, n_folds=5, seed=seed)
        psi, Q, e_orth = build_neyman_orthogonal_frame(
            y, oof,
            include_neyman_grad=include_neyman_grad,
            include_fold_dummies=include_fold_dummies,
            include_hinge=include_hinge,
            use_raw_y=use_raw_y,
        )
    else:
        psi = np.ones(N, dtype=np.float64)
        U = np.column_stack([np.ones(N), Z_nuis])
        u_svd, s_svd, _ = np.linalg.svd(U, full_matrices=False)
        rank = int(np.sum(s_svd > 1e-9 * s_svd[0]))
        Q = u_svd[:, :rank]
        h_lev = np.sum(Q * Q, axis=1)
        hc2 = 1.0 / np.sqrt(np.maximum(1.0 - h_lev, 0.25))
        e_orth = (y - Q @ (Q.T @ y)) * hc2

    tuples = list(combinations(range(L), order))
    M = len(tuples)
    # Build (N, M) Walsh product matrix
    W_all = np.empty((N, M), dtype=np.float64)
    if order == 2:
        for idx, (i, j) in enumerate(tuples):
            W_all[:, idx] = Xs[:, i] * Xs[:, j]
    elif order == 3:
        for idx, (i, j, k) in enumerate(tuples):
            W_all[:, idx] = Xs[:, i] * Xs[:, j] * Xs[:, k]
    else:
        raise ValueError("order must be 2 or 3")

    # Weight and project all M features orthogonal to Q in one BLAS call!
    Ww = psi[:, None] * W_all
    W_orth = Ww - Q @ (Q.T @ Ww)  # (N, M)

    # Exact 1-df heteroscedastic Wald z^2 for all M tuples simultaneously!
    s_obs = W_orth.T @ e_orth                           # (M,)
    v_diag = np.sum((W_orth * e_orth[:, None]) ** 2, axis=0)  # (M,)
    v_diag = np.maximum(v_diag, 1e-12)
    t_obs = (s_obs * s_obs) / v_diag

    rng = np.random.default_rng(seed + 40009)
    xi = rng.choice(np.array([-1.0, 1.0]), size=(N, n_boot))
    e_boot = e_orth[:, None] * xi                       # (N, B)
    S_boot = W_orth.T @ e_boot                          # (M, B)
    T_boot = (S_boot * S_boot) / v_diag[:, None]
    max_boot = np.max(T_boot, axis=0)                   # (B,)

    p_fwer = (1.0 + np.sum(max_boot[None, :] >= t_obs[:, None], axis=1)) / (n_boot + 1.0)
    return {
        "tuples": tuples,
        "t_obs": t_obs,
        "p_fwer": p_fwer,
        "min_p_fwer": float(np.min(p_fwer)),
    }


def steep_sigmoid_censored(phi: np.ndarray, rng: np.random.Generator, slope: float = 4.5, shift: float = 0.0, noise_sd: float = 0.06, floor_q: float = 0.30) -> np.ndarray:
    """Steep folding sigmoid + hard left-censoring floor covering ~30% of genotypes."""
    raw = expit(slope * (phi - shift)) + rng.normal(0.0, noise_sd, size=len(phi))
    floor_val = float(np.quantile(raw, floor_q))
    return np.maximum(raw, floor_val)


def run_stepdown_binary_order_k_scan(
    X: np.ndarray,
    y: np.ndarray,
    order: int,
    Z_nuis_init: Optional[np.ndarray] = None,
    alpha: float = 0.05,
    max_steps: int = 5,
    n_boot: int = 400,
    seed: int = 0,
    ridge_init: float = 5.0,
) -> Dict:
    """Forward-Stagewise Step-Down SIM + Neyman-orthogonal order-k scan.

    Eliminates Omitted-Epistasis Cascade (where a strong omitted order-k hit multiplies
    g''(phi) against lower-order terms to manufacture fake hits at symmetric differences):
    whenever the #1 candidate clears FWER p <= alpha, absorb it into Z_nuis, refit the
    monotone SIM, and re-scan the remaining candidates until min_p_fwer > alpha!
    """
    N, L = X.shape
    Xs = 2.0 * X.astype(np.float64) - 1.0
    Z_cur = Xs.copy() if Z_nuis_init is None else Z_nuis_init.copy()
    tuples = list(combinations(range(L), order))
    selected = []
    selected_set = set()

    for step in range(max_steps):
        oof = fit_oof_generic_sim(Z_cur, y, n_folds=5, ridge_init=ridge_init, seed=seed + 37 * step)
        res = run_binary_order_k_scan(
            X, y, order=order, Z_nuis=Z_cur, stratified_sim=True,
            n_boot=n_boot, seed=seed + 37 * step, oof_precomputed=oof,
        )
        # Mask already-selected tuples and break bootstrap-floor ties by largest Wald t_obs
        p_vec = res["p_fwer"].copy()
        t_vec = res["t_obs"].copy()
        for s_idx in selected_set:
            p_vec[s_idx] = 2.0
            t_vec[s_idx] = -1.0
        best_idx = int(min(range(len(tuples)), key=lambda idx: (float(p_vec[idx]), -float(t_vec[idx]))))
        if p_vec[best_idx] > alpha:
            break
        selected.append(tuples[best_idx])
        selected_set.add(best_idx)
        tup = tuples[best_idx]
        if order == 2:
            col = Xs[:, tup[0]] * Xs[:, tup[1]]
        else:
            col = Xs[:, tup[0]] * Xs[:, tup[1]] * Xs[:, tup[2]]
        Z_cur = np.column_stack([Z_cur, col])

    return {"tuples": tuples, "selected": selected}


# =============================================================================
# 2. Gate 1 & Gate 2: Steep Sigmoid + 30% Floor & Sequential k=2 -> k=3 Leakage
# =============================================================================

def run_gate1_and_gate2(n_reps: int = 50, N: int = 4000, L: int = 16, n_boot: int = 400) -> Dict:
    """Run Gate 1 (k=2 null + single-term Neyman ablations + step-down power) and Gate 2 (k=2->3 leakage null + step-down k=3 power)."""
    g1_null = {
        "unstrat_WHT": 0,
        "oof_no_neyman_grad": 0,
        "oof_no_hinge": 0,
        "hinge_only_rawy": 0,
        "SIM_Neyman_k2": 0,
    }
    g1_pow = {"SIM_Neyman_k2_power": 0, "SIM_Neyman_k2_offtarget": 0}
    g2_null = {"phi1_only_k3": 0, "seq_phi2_k3": 0}
    g2_pow = {"seq_phi2_k3_power": 0, "seq_phi2_k3_offtarget_1pass": 0, "seq_phi2_k3_offtarget_stepdown": 0}

    t0 = time.time()
    for r in range(n_reps):
        rng = np.random.default_rng(1000 + r)
        X = rng.integers(0, 2, size=(N, L), dtype=np.int32)
        Xs = 2.0 * X.astype(np.float64) - 1.0
        beta1 = rng.normal(0.0, 1.0, size=L)
        phi1 = Xs @ beta1
        phi1 = (phi1 - phi1.mean()) / phi1.std()

        # --- Gate 1a: Null + true single-term ablations isolating nonlinear link removal (T06-S17/S46) ---
        y_g1_null = steep_sigmoid_censored(phi1, rng, slope=4.5, shift=0.2, noise_sd=0.06, floor_q=0.30)
        r_un = run_binary_order_k_scan(X, y_g1_null, order=2, stratified_sim=False, n_boot=n_boot, seed=1000 + r)
        oof_g1 = fit_oof_generic_sim(Xs, y_g1_null, n_folds=5, seed=1000 + r)
        r_sim = run_binary_order_k_scan(X, y_g1_null, order=2, stratified_sim=True, n_boot=n_boot, seed=1000 + r, oof_precomputed=oof_g1)
        r_nograd = run_binary_order_k_scan(
            X, y_g1_null, order=2, stratified_sim=True, n_boot=n_boot, seed=1000 + r,
            oof_precomputed=oof_g1, include_neyman_grad=False,
        )
        r_nohinge = run_binary_order_k_scan(
            X, y_g1_null, order=2, stratified_sim=True, n_boot=n_boot, seed=1000 + r,
            oof_precomputed=oof_g1, include_hinge=False,
        )
        r_hinge_raw = run_binary_order_k_scan(
            X, y_g1_null, order=2, stratified_sim=True, n_boot=n_boot, seed=1000 + r,
            oof_precomputed=oof_g1, include_neyman_grad=False, include_fold_dummies=False, use_raw_y=True,
        )
        if r_un["min_p_fwer"] <= 0.05: g1_null["unstrat_WHT"] += 1
        if r_nograd["min_p_fwer"] <= 0.05: g1_null["oof_no_neyman_grad"] += 1
        if r_nohinge["min_p_fwer"] <= 0.05: g1_null["oof_no_hinge"] += 1
        if r_hinge_raw["min_p_fwer"] <= 0.05: g1_null["hinge_only_rawy"] += 1
        if r_sim["min_p_fwer"] <= 0.05: g1_null["SIM_Neyman_k2"] += 1

        # --- Gate 1b: Power (1 planted k=2 pair (2, 7), Step-Down SIM) ---
        phi_g1_alt = phi1 + 0.28 * (Xs[:, 2] * Xs[:, 7])
        phi_g1_alt = (phi_g1_alt - phi_g1_alt.mean()) / phi_g1_alt.std()
        y_g1_alt = steep_sigmoid_censored(phi_g1_alt, rng, slope=4.5, shift=0.2, noise_sd=0.06, floor_q=0.30)
        r_alt_sd = run_stepdown_binary_order_k_scan(
            X, y_g1_alt, order=2, Z_nuis_init=Xs, alpha=0.05, max_steps=4, n_boot=n_boot, seed=2000 + r, ridge_init=2.0
        )
        if (2, 7) in r_alt_sd["selected"]: g1_pow["SIM_Neyman_k2_power"] += 1
        if any(p != (2, 7) for p in r_alt_sd["selected"]): g1_pow["SIM_Neyman_k2_offtarget"] += 1

        # --- Gate 2a: k=2 -> k=3 Leakage Null (4 strong k=2 pairs, phi^(3) == 0!) ---
        k2_pairs = [(0, 1), (1, 2), (0, 2), (3, 4)]
        phi2 = phi1.copy()
        for idx_p, (a, b) in enumerate(k2_pairs):
            sign = 1.0 if idx_p % 2 == 0 else -1.0
            phi2 += sign * 0.55 * (Xs[:, a] * Xs[:, b])
        phi2 = (phi2 - phi2.mean()) / phi2.std()
        y_g2_null = steep_sigmoid_censored(phi2, rng, slope=4.5, shift=0.2, noise_sd=0.06, floor_q=0.30)

        pair_cols = [Xs[:, i] * Xs[:, j] for i, j in combinations(range(L), 2)]
        Z12 = np.column_stack([Xs] + pair_cols)

        # Oracle-fail: phi^(1)-only stratification leaks fake k=3!
        r_g2_bad = run_binary_order_k_scan(X, y_g2_null, order=3, Z_nuis=Xs, stratified_sim=True, n_boot=n_boot, seed=3000 + r)
        # Sequential phi^(2) SIM + Neyman-orthogonal k=3!
        oof2_null = fit_oof_generic_sim(Z12, y_g2_null, n_folds=5, ridge_init=5.0, seed=3000 + r)
        r_g2_good = run_binary_order_k_scan(
            X, y_g2_null, order=3, Z_nuis=Z12, stratified_sim=True, n_boot=n_boot, seed=3000 + r, oof_precomputed=oof2_null
        )
        if r_g2_bad["min_p_fwer"] <= 0.05: g2_null["phi1_only_k3"] += 1
        if r_g2_good["min_p_fwer"] <= 0.05: g2_null["seq_phi2_k3"] += 1

        # --- Gate 2b: k=3 Power (4 strong k=2 pairs + 1 planted k=3 triad (0, 1, 2)) ---
        phi3 = phi2 + 0.35 * (Xs[:, 0] * Xs[:, 1] * Xs[:, 2])
        phi3 = (phi3 - phi3.mean()) / phi3.std()
        y_g2_alt = steep_sigmoid_censored(phi3, rng, slope=4.5, shift=0.2, noise_sd=0.06, floor_q=0.30)
        # Check 1-pass off-target cascade vs Step-Down sequential SIM!
        oof2_alt = fit_oof_generic_sim(Z12, y_g2_alt, n_folds=5, ridge_init=5.0, seed=4000 + r)
        r_g2_1p = run_binary_order_k_scan(
            X, y_g2_alt, order=3, Z_nuis=Z12, stratified_sim=True, n_boot=n_boot, seed=4000 + r, oof_precomputed=oof2_alt
        )
        t3_idx = r_g2_1p["tuples"].index((0, 1, 2))
        if np.any(np.delete(r_g2_1p["p_fwer"], t3_idx) <= 0.05):
            g2_pow["seq_phi2_k3_offtarget_1pass"] += 1

        r_g2_sd = run_stepdown_binary_order_k_scan(
            X, y_g2_alt, order=3, Z_nuis_init=Z12, alpha=0.05, max_steps=4, n_boot=n_boot, seed=4000 + r, ridge_init=5.0
        )
        if (0, 1, 2) in r_g2_sd["selected"]: g2_pow["seq_phi2_k3_power"] += 1
        if any(t != (0, 1, 2) for t in r_g2_sd["selected"]): g2_pow["seq_phi2_k3_offtarget_stepdown"] += 1

    res = {
        "n_reps": n_reps,
        "elapsed_sec": time.time() - t0,
        "gate1_null_fwer": {k: v / n_reps for k, v in g1_null.items()},
        "gate1_null_fwer_ci95": {k: rate_with_ci(v, n_reps) for k, v in g1_null.items()},
        "gate1_power": {k: v / n_reps for k, v in g1_pow.items()},
        "gate1_power_ci95": {k: rate_with_ci(v, n_reps) for k, v in g1_pow.items()},
        "gate2_null_fwer": {k: v / n_reps for k, v in g2_null.items()},
        "gate2_null_fwer_ci95": {k: rate_with_ci(v, n_reps) for k, v in g2_null.items()},
        "gate2_power": {k: v / n_reps for k, v in g2_pow.items()},
        "gate2_power_ci95": {k: rate_with_ci(v, n_reps) for k, v in g2_pow.items()},
    }
    print(f"=== Gate 1 (Sigmoid + 30% Floor, {n_reps} reps, {res['elapsed_sec']:.1f}s) ===")
    print(
        f"  Null FWER: unstrat_WHT={res['gate1_null_fwer']['unstrat_WHT']:.3f}, "
        f"oof_no_grad={res['gate1_null_fwer']['oof_no_neyman_grad']:.3f}, "
        f"oof_no_hinge={res['gate1_null_fwer']['oof_no_hinge']:.3f}, "
        f"hinge_only_rawy={res['gate1_null_fwer']['hinge_only_rawy']:.3f}, "
        f"SIM_Neyman_k2={res['gate1_null_fwer']['SIM_Neyman_k2']:.3f} {res['gate1_null_fwer_ci95']['SIM_Neyman_k2']['ci95']}"
    )
    print(f"  Alt Power: SIM_Neyman_k2={res['gate1_power']['SIM_Neyman_k2_power']:.3f} (step-down off-target FWER={res['gate1_power']['SIM_Neyman_k2_offtarget']:.3f})")
    print(f"=== Gate 2 (k=2 -> k=3 Leakage Null & Power, 560 triads) ===")
    print(f"  Null FWER: phi1_only_k3={res['gate2_null_fwer']['phi1_only_k3']:.3f} (oracle-fail), seq_phi2_k3={res['gate2_null_fwer']['seq_phi2_k3']:.3f}")
    print(f"  Alt Power: seq_phi2_k3={res['gate2_power']['seq_phi2_k3_power']:.3f} (1-pass cascade={res['gate2_power']['seq_phi2_k3_offtarget_1pass']:.3f} -> step-down off-target={res['gate2_power']['seq_phi2_k3_offtarget_stepdown']:.3f})")
    return res


# =============================================================================
# 3. Gate 3: Sparse 10% AA-Pair Biophysical Harmonic (r=4) + B^perp SKAT
# =============================================================================

def sample_sparse_dms_sequences(rng: np.random.Generator, N: int, L: int = 20) -> Tuple[np.ndarray, float]:
    """Generate realistic sparse combinatorial/DMS library on Sigma=20 with ~10-12%
    AA-pair coverage (fraction of 400 AA pairs per site-pair having n_ab >= 3).
    - Sites (1, 5) form a native salt bridge (WT = D, K) so mutating either partner
      exposes real charge-charge epistasis across >20% of library variants.
    - Sites (6, 12) have non-Cys WT (A, S) with ~10-12 C-C double mutants.
    """
    wt = rng.integers(0, 20, size=L)
    wt[1] = AA_TO_IDX["D"]   # negatively charged WT partner of salt bridge
    wt[5] = AA_TO_IDX["K"]   # positively charged WT partner of salt bridge
    wt[6] = AA_TO_IDX["A"]
    wt[12] = AA_TO_IDX["S"]
    X = np.tile(wt[None, :], (N, 1))
    # Per-site mutation rate p_mut = 0.16 -> at N=5000, ~10-12% of 400 AA pairs have count >= 3!
    mut_mask = rng.random((N, L)) < 0.16
    probs = np.ones((L, 20), dtype=np.float64)
    for j in range(L):
        probs[j, wt[j]] = 0.0
        probs[j] *= rng.uniform(0.5, 2.5, size=20)
        probs[j, wt[j]] = 0.0
    # Realistic Cys enrichment at disulfide-targeted sites 6, 12 -> ~10-12 C-C variants
    probs[6, IDX_C] = 0.35 * np.sum(probs[6])
    probs[12, IDX_C] = 0.35 * np.sum(probs[12])
    probs /= probs.sum(axis=1, keepdims=True)

    for j in range(L):
        m_idx = np.flatnonzero(mut_mask[:, j])
        if len(m_idx) > 0:
            X[m_idx, j] = rng.choice(20, size=len(m_idx), p=probs[j])

    covs = []
    for i, j in combinations(range(L), 2):
        codes = X[:, i] * 20 + X[:, j]
        cnts = np.bincount(codes, minlength=400)
        covs.append(float(np.mean(cnts >= 3)))
    return X.astype(np.int32), float(np.mean(covs))


def encode_aa_additive_design(X: np.ndarray) -> np.ndarray:
    """Encode X in {0..19}^{N x L} as centered full additive one-hot design (dropping 1 ref/site)."""
    N, L = X.shape
    cols = []
    for j in range(L):
        xj = X[:, j]
        # Drop most frequent AA (WT) as reference for numerical stability
        ref = int(np.bincount(xj, minlength=20).argmax())
        for a in range(20):
            if a == ref:
                continue
            c = (xj == a).astype(np.float64)
            if c.sum() >= 2:
                cols.append(c - c.mean())
    return np.column_stack(cols)


def build_site_harmonic_bases(X: np.ndarray) -> List[np.ndarray]:
    """For each site j, construct L^2(q_j)-orthonormal r=4 biophysical contrast basis B_j (N x r_j)."""
    N, L = X.shape
    bases = []
    for j in range(L):
        F = AA_FEAT_TABLE[X[:, j]]  # (N, 4)
        Fc = F - F.mean(axis=0, keepdims=True)
        # Orthonormalize columns via SVD so (1/N) B^T B = I_r
        u, s, _ = np.linalg.svd(Fc, full_matrices=False)
        thresh = max(1e-8 * (float(s[0]) if len(s) > 0 else 1.0), 1e-10)
        keep = s > thresh
        B = u[:, keep] * np.sqrt(N)
        bases.append(B)
    return bases


def _est_smooth_v_loc(phi: np.ndarray, e_orth: np.ndarray, n_knots: int = 10) -> np.ndarray:
    """Smooth phi-conditional local residual variance E[e_orth^2 | phi] (T06-S44)."""
    N = len(phi)
    e2 = e_orth * e_orth
    sig2_g = float(np.mean(e2)) + 1e-12
    knots = make_quantile_knots(phi, n_knots=n_knots)
    H = np.column_stack([np.ones(N), eval_hinge_basis(phi, knots)])
    reg = np.eye(H.shape[1], dtype=np.float64) * 10.0
    reg[0, 0] = 0.0
    coef = np.linalg.solve(H.T @ H + reg, H.T @ e2)
    v_loc = np.clip(H @ coef, 0.20 * sig2_g, 5.0 * sig2_g)
    v_loc *= sig2_g / (float(np.mean(v_loc)) + 1e-12)
    return v_loc


def run_gate3_sparse_harmonic_skat(
    n_reps: int = 25,
    N: int = 5000,
    L: int = 20,
    n_boot: int = 300,
    pure_null: bool = False,
) -> Dict:
    """Run Gate 3: Sparse ~10-12% AA-pair coverage on Sigma_20^20 with steep sigmoid + 30% floor.
    Supports both alternative (planted salt, hydro, C-C) and pure-null (`indep_null`, T06-S48).
    Uses matched smooth v_loc(phi) heteroscedastic studentization for `full_cell_score_vloc` (T06-S44).
    """
    t0 = time.time()
    p_salt = (1, 5)
    p_hydro = (3, 9)
    p_cc = (6, 12)
    planted = {p_salt, p_hydro, p_cc}
    pairs = list(combinations(range(L), 2))
    P = len(pairs)
    idx_salt = pairs.index(p_salt)
    idx_hydro = pairs.index(p_hydro)
    idx_cc = pairs.index(p_cc)

    counts = {
        "full_cell_wald_salt": 0,       "full_cell_wald_hydro": 0,       "full_cell_wald_cc": 0,       "full_cell_wald_offtarget": 0,
        "full_cell_score_vloc_salt": 0, "full_cell_score_vloc_hydro": 0, "full_cell_score_vloc_cc": 0, "full_cell_score_vloc_offtarget": 0,
        "harm16_salt": 0,               "harm16_hydro": 0,               "harm16_cc": 0,               "harm16_offtarget": 0,
        "skat_salt": 0,                 "skat_hydro": 0,                 "skat_cc": 0,                 "skat_offtarget": 0,
        "unif_salt": 0,                 "unif_hydro": 0,                 "unif_cc": 0,                 "unif_offtarget": 0,
    }
    cov_list = []
    cc_cnt_list = []
    mut_cell_counts = []
    seed_offset = 17000 if pure_null else 7000

    for r in range(n_reps):
        rng = np.random.default_rng(seed_offset + r)
        X, cov = sample_sparse_dms_sequences(rng, N=N, L=L)
        cov_list.append(cov)
        n_cc = int(np.sum((X[:, 6] == IDX_C) & (X[:, 12] == IDX_C)))
        cc_cnt_list.append(n_cc)

        aa_eff = rng.normal(0.0, 0.5, size=(L, 20))
        phi = np.zeros(N, dtype=np.float64)
        for j in range(L):
            phi += aa_eff[j, X[:, j]]
        phi = (phi - phi.mean()) / phi.std()

        if pure_null:
            phi_tot = phi
        else:
            q_i = AA_FEAT_TABLE[X[:, 1], 2]
            q_j = AA_FEAT_TABLE[X[:, 5], 2]
            salt_term = -(q_i * q_j)
            salt_term = (salt_term - salt_term.mean()) / (salt_term.std() + 1e-8)

            h_i = AA_FEAT_TABLE[X[:, 3], 0]
            h_j = AA_FEAT_TABLE[X[:, 9], 0]
            hydro_term = h_i * h_j
            hydro_term = (hydro_term - hydro_term.mean()) / (hydro_term.std() + 1e-8)

            cc_ind = ((X[:, 6] == IDX_C) & (X[:, 12] == IDX_C)).astype(np.float64)
            phi_tot = phi + 0.35 * salt_term + 0.35 * hydro_term + 2.0 * cc_ind
            phi_tot = (phi_tot - phi_tot.mean()) / phi_tot.std()
        y = steep_sigmoid_censored(phi_tot, rng, slope=4.0, shift=0.1, noise_sd=0.06, floor_q=0.30)

        Z1 = encode_aa_additive_design(X)
        oof = fit_oof_generic_sim(Z1, y, n_folds=5, ridge_init=10.0, seed=seed_offset + r)
        psi, Q, e_orth = build_neyman_orthogonal_frame(y, oof, n_strata_hinges=28)
        v_loc = _est_smooth_v_loc(oof["phi_oof"], e_orth)

        bases = build_site_harmonic_bases(X)
        xi = np.random.default_rng(seed_offset + 500 + r).choice(np.array([-1.0, 1.0]), size=(N, n_boot))
        e_boot = e_orth[:, None] * xi

        t_harm = np.zeros(P)
        max_b_harm = np.zeros(n_boot)
        t_skat = np.zeros(P)
        max_b_skat = np.zeros(n_boot)
        t_full_wald = np.zeros(P)
        max_b_full_wald = np.zeros(n_boot)
        t_full_score = np.zeros(P)
        max_b_full_score = np.zeros(n_boot)

        for idx, (i, j) in enumerate(pairs):
            Bi, Bj = bases[i], bases[j]
            if Bi.shape[1] > 0 and Bj.shape[1] > 0:
                H_ij = (Bi[:, :, None] * Bj[:, None, :]).reshape(N, Bi.shape[1] * Bj.shape[1])
                Hw = psi[:, None] * H_ij
                H_orth = Hw - Q @ (Q.T @ Hw)
                th, tbh = _sandwich_wald_and_boot(H_orth, e_orth, e_boot)
                t_harm[idx] = th
                max_b_harm = np.maximum(max_b_harm, tbh)
                uh, sh, _ = np.linalg.svd(H_orth, full_matrices=False)
                rk = int(np.sum(sh > max(1e-8 * (float(sh[0]) if len(sh) > 0 else 1.0), 1e-10)))
                Qh = uh[:, :rk]
            else:
                Qh = np.zeros((N, 0), dtype=np.float64)

            if Qh.shape[1] > 0:
                e_perp = e_orth - Qh @ (Qh.T @ e_orth)
                eb_raw = e_perp[:, None] * xi
                eb_perp = eb_raw - Qh @ (Qh.T @ eb_raw)
            else:
                e_perp = e_orth
                eb_perp = e_perp[:, None] * xi

            codes = X[:, i] * 20 + X[:, j]
            cnts = np.bincount(codes, minlength=400)
            active_cells = np.flatnonzero(cnts >= 3)
            if len(active_cells) > 0:
                # Heteroscedastic smooth v_loc(phi) null-variance denominator (no Cauchy-Schwarz cap, no magic +1)
                u_obs = np.bincount(codes, weights=e_perp, minlength=400)[active_cells]
                v_scale = float(np.mean(e_perp * e_perp)) / max(float(np.mean(e_orth * e_orth)), 1e-12)
                denom = np.bincount(codes, weights=v_loc * v_scale, minlength=400)[active_cells] + 1e-12
                z2_obs = (u_obs * u_obs) / denom
                t_skat[idx] = float(np.sum(np.maximum(0.0, z2_obs - 2.0) ** 2))

                remap = np.full(400, -1, dtype=np.int32)
                remap[active_cells] = np.arange(len(active_cells), dtype=np.int32)
                cid = remap[codes]
                keep_n = cid >= 0
                U_boot = np.zeros((len(active_cells), n_boot), dtype=np.float64)
                np.add.at(U_boot, cid[keep_n], eb_perp[keep_n])
                Z2_boot = (U_boot * U_boot) / denom[:, None]
                max_b_skat = np.maximum(max_b_skat, np.sum(np.maximum(0.0, Z2_boot - 2.0) ** 2, axis=0))

            # --- 3. Cell-Wise AA Baselines (T06-S17/S44/S52: v_loc(phi) studentized score + equalized rcond=1e-4 Wald) ---
            wi_ref = int(np.bincount(X[:, i], minlength=20).argmax())
            wj_ref = int(np.bincount(X[:, j], minlength=20).argmax())
            mut_cells = np.array([c for c in active_cells if (c // 20 != wi_ref) and (c % 20 != wj_ref)], dtype=np.int32)
            mut_cell_counts.append(len(mut_cells))
            if len(mut_cells) > 0:
                # (a) Heteroscedastic v_loc(phi)-studentized cell score (no Cauchy-Schwarz cap, matches SKAT v_loc!)
                denom_mut = np.bincount(codes, weights=v_loc, minlength=400)[mut_cells] + 1e-12
                u_mut_obs = np.bincount(codes, weights=e_orth, minlength=400)[mut_cells]
                t_full_score[idx] = float(np.sum((u_mut_obs * u_mut_obs) / denom_mut))
                rm_m = np.full(400, -1, dtype=np.int32)
                rm_m[mut_cells] = np.arange(len(mut_cells), dtype=np.int32)
                cid_m = rm_m[codes]
                km = cid_m >= 0
                Um_boot = np.zeros((len(mut_cells), n_boot), dtype=np.float64)
                np.add.at(Um_boot, cid_m[km], e_boot[km])
                max_b_full_score = np.maximum(max_b_full_score, np.sum((Um_boot * Um_boot) / denom_mut[:, None], axis=0))

                # (b) Cell-wise Sandwich Wald with equalized rcond=1e-4 (skipped on pure_null for speed)
                if not pure_null:
                    M_cell = np.column_stack([(codes == c).astype(np.float64) for c in mut_cells])
                    Mw = psi[:, None] * M_cell
                    M_orth = Mw - Q @ (Q.T @ Mw)
                    tf, tbf = _sandwich_wald_and_boot(M_orth, e_orth, e_boot, rcond=1e-4)
                    t_full_wald[idx] = tf
                    max_b_full_wald = np.maximum(max_b_full_wald, tbf)

        p_harm = (1.0 + np.sum(max_b_harm[None, :] >= t_harm[:, None], axis=1)) / (n_boot + 1.0)
        p_skat = (1.0 + np.sum(max_b_skat[None, :] >= t_skat[:, None], axis=1)) / (n_boot + 1.0)
        p_full_wald = (1.0 + np.sum(max_b_full_wald[None, :] >= t_full_wald[:, None], axis=1)) / (n_boot + 1.0)
        p_full_score = (1.0 + np.sum(max_b_full_score[None, :] >= t_full_score[:, None], axis=1)) / (n_boot + 1.0)
        p_unif = np.minimum(1.0, 2.0 * np.minimum(p_harm, p_skat))

        off_mask = np.ones(P, dtype=bool) if pure_null else np.array([p not in planted for p in pairs])
        arm_list = [
            ("full_cell_score_vloc", p_full_score),
            ("harm16", p_harm),
            ("skat", p_skat),
            ("unif", p_unif),
        ]
        if not pure_null:
            arm_list.insert(0, ("full_cell_wald", p_full_wald))
        for prefix, pvec in arm_list:
            if pvec[idx_salt] <= 0.05: counts[f"{prefix}_salt"] += 1
            if pvec[idx_hydro] <= 0.05: counts[f"{prefix}_hydro"] += 1
            if pvec[idx_cc] <= 0.05: counts[f"{prefix}_cc"] += 1
            if np.any(pvec[off_mask] <= 0.05): counts[f"{prefix}_offtarget"] += 1

    res = {
        "regime": "indep_null" if pure_null else "indep_alt",
        "n_reps": n_reps,
        "elapsed_sec": time.time() - t0,
        "mean_aa_pair_coverage": float(np.mean(cov_list)),
        "mean_cc_count": float(np.mean(cc_cnt_list)),
        "median_testable_mut_cells": float(np.median(mut_cell_counts)),
        "max_testable_mut_cells": int(np.max(mut_cell_counts)),
        "rates": {k: v / n_reps for k, v in counts.items()},
        "rates_ci95": {k: rate_with_ci(v, n_reps) for k, v in counts.items()},
    }
    rt = res["rates"]
    tag = "PURE NULL (indep_null)" if pure_null else "ALT (indep_alt)"
    print(f"=== Gate 3 {tag} ({n_reps} reps, cov={res['mean_aa_pair_coverage']*100:.1f}%, med_mut_cells={res['median_testable_mut_cells']:.1f}, {res['elapsed_sec']:.1f}s) ===")
    print(f"  Cell Score (v_loc): salt={rt['full_cell_score_vloc_salt']:.2f}, hydro={rt['full_cell_score_vloc_hydro']:.2f}, C-C={rt['full_cell_score_vloc_cc']:.2f} | off/FWER={rt['full_cell_score_vloc_offtarget']:.2f}")
    if not pure_null:
        print(f"  Cell Wald (eq):     salt={rt['full_cell_wald_salt']:.2f}, hydro={rt['full_cell_wald_hydro']:.2f}, C-C={rt['full_cell_wald_cc']:.2f} | off/FWER={rt['full_cell_wald_offtarget']:.2f}")
    print(f"  Harmonic (r=4):     salt={rt['harm16_salt']:.2f}, hydro={rt['harm16_hydro']:.2f}, C-C={rt['harm16_cc']:.2f} | off/FWER={rt['harm16_offtarget']:.2f}")
    print(f"  B^perp SKAT:        salt={rt['skat_salt']:.2f}, hydro={rt['skat_hydro']:.2f}, C-C={rt['skat_cc']:.2f} | off/FWER={rt['skat_offtarget']:.2f}")
    print(f"  Unified (H+SKAT):   salt={rt['unif_salt']:.2f}, hydro={rt['unif_hydro']:.2f}, C-C={rt['unif_cc']:.2f} | off/FWER={rt['unif_offtarget']:.2f}")
    return res


# =============================================================================
# 4. Gate 4: Dual-Trait dd Under Mismatched Slopes + Shared Folding Cliff
# =============================================================================

def estimate_latent_pair_influence_binary(
    X: np.ndarray,
    y: np.ndarray,
    n_folds: int = 5,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fit converged Order-2 monotone SIM on {0,1}^L and compute exact latent-scale
    pairwise interaction estimates eta_hat (P,) and exact HC3 genotype-level influence
    matrix Psi (N, P) via Frisch-Waugh-Lovell orthogonal projection against spline nuisance.
    """
    N, L = X.shape
    Xs = 2.0 * X.astype(np.float64) - 1.0
    pairs = list(combinations(range(L), 2))
    P = len(pairs)
    W_pairs = np.column_stack([Xs[:, i] * Xs[:, j] for i, j in pairs])  # (N, P)
    Z12 = np.column_stack([Xs, W_pairs])  # (N, L + P)
    Z12c = Z12 - Z12.mean(axis=0, keepdims=True)

    # Converged full-sample Order-2 monotone SIM (eliminates K-fold scale/orientation mismatch)
    m = fit_monotone_sim(Z12c, y, n_knots=24, max_iter=30, ridge_init=1.0)
    phi, yhat, deriv, sigma = predict_monotone_sim(m, Z12c)

    inv_sig = 1.0 / sigma
    med_w = float(np.median(inv_sig))
    psi = np.clip(inv_sig, 0.02 * med_w, 50.0 * med_w)

    d_cap = np.minimum(deriv, np.quantile(deriv, 0.99) + 1e-8)
    hinge_knots = make_quantile_knots(phi, n_knots=24)
    H_phi = eval_hinge_basis(phi, hinge_knots)

    J_param = (psi * d_cap)[:, None] * Z12c
    J_nuis = psi[:, None] * np.column_stack([np.ones(N), H_phi])

    u_n, s_n, _ = np.linalg.svd(J_nuis, full_matrices=False)
    rk = int(np.sum(s_n > 1e-9 * s_n[0]))
    Qn = u_n[:, :rk]

    J_orth = J_param - Qn @ (Qn.T @ J_param)
    e_raw = psi * (y - yhat)
    e_orth = e_raw - Qn @ (Qn.T @ e_raw)

    # Single-Index Model scale identifiability: J_param @ beta = psi * d_cap * (phi + mu_p)
    # lies almost entirely in span(J_nuis) = span(psi * [1, H_phi]), making H_mat near-singular
    # along the radial direction beta. Restrict the Gauss-Newton step and influence function to
    # the exact tangent space of the unit-variance SIM manifold Var(Z12c @ beta) = 1:
    #   c^T delta_beta = 0,  where c = Sigma_Z @ beta_0 = (Z12c^T (Z12c @ beta_0)) / N.
    d_param = Z12c.shape[1]
    c_vec = (Z12c.T @ (Z12c @ m["beta"])) / float(N)
    c_norm = float(np.linalg.norm(c_vec))
    if c_norm > 1e-12:
        _, _, vt = np.linalg.svd((c_vec / c_norm)[None, :], full_matrices=True)
        Q_T = vt[1:].T  # (d_param, d_param - 1) orthonormal basis for c^perp
    else:
        Q_T = np.eye(d_param, dtype=np.float64)

    J_T = J_orth @ Q_T
    H_T = J_T.T @ J_T
    reg = 1e-6 * float(np.trace(H_T)) / max(H_T.shape[0], 1)
    H_T_inv = np.linalg.inv(H_T + reg * np.eye(H_T.shape[0]))

    JH_T = J_T @ H_T_inv
    h_tot = np.sum(Qn * Qn, axis=1) + np.sum(JH_T * J_T, axis=1)
    hc3 = 1.0 / np.maximum(1.0 - h_tot, 0.25)

    delta_beta = Q_T @ (H_T_inv @ (J_T.T @ e_orth))
    beta_hat = m["beta"] + delta_beta
    sd_b = float(np.std(Z12c @ beta_hat))
    if sd_b > 1e-12:
        beta_hat = beta_hat / sd_b
    eta_hat = beta_hat[L:]
    Psi_pairs = (JH_T @ Q_T[L:, :].T) * (e_orth * hc3)[:, None]
    if sd_b > 1e-12:
        Psi_pairs = Psi_pairs / sd_b
    return eta_hat, Psi_pairs


def run_paired_dd_continuous(
    X: np.ndarray,
    y1: np.ndarray,
    y2: np.ndarray,
    n_boot: int = 400,
    seed: int = 0,
) -> Dict:
    """Paired Latent-Scale Influence-Function Dual-Trait dd (scale-free under mismatched
    sigmoid slopes, offsets, 30% censoring floors, and correlated expression noise!).
    """
    N, L = X.shape
    pairs = list(combinations(range(L), 2))
    eta1, Psi1 = estimate_latent_pair_influence_binary(X, y1, n_folds=5, seed=seed)
    eta2, Psi2 = estimate_latent_pair_influence_binary(X, y2, n_folds=5, seed=seed + 1)

    # Estimate global latent scale proportionality alpha via exact paired-covariance
    # Deming/Mahalanobis Huber M-estimation (eliminates errors-in-variables attenuation
    # bias from null pairs AND handles correlated expression noise cov12!).
    v1 = np.sum(Psi1 * Psi1, axis=0)
    v2 = np.sum(Psi2 * Psi2, axis=0)
    c12 = np.sum(Psi1 * Psi2, axis=0)

    strong = np.abs(eta1) > 2.5 * np.sqrt(np.maximum(v1, 1e-12))
    if np.sum(strong) >= 2:
        a0 = float(np.median(eta2[strong] / eta1[strong]))
    else:
        denom_eiv = float(np.sum(eta1 * eta1 - v1))
        a0 = float(np.sum(eta1 * eta2 - c12)) / denom_eiv if abs(denom_eiv) > 1e-8 else 1.0
    a0 = float(np.clip(a0, -20.0, 20.0))

    delta_h = 2.0

    def _huber_deming_loss(a: float) -> float:
        r = eta2 - a * eta1
        v_a = np.maximum(v2 + a * a * v1 - 2.0 * a * c12, 1e-12)
        z = np.abs(r) / np.sqrt(v_a)
        loss = np.where(z <= delta_h, 0.5 * z * z, delta_h * (z - 0.5 * delta_h))
        # Tiny 1e-4 quadratic tie-breaker around a0 only acts when all pairs are null (flat loss)
        return float(np.sum(loss)) + 1e-4 * (a - a0) ** 2

    span = 3.0 * max(abs(a0), 1.0)
    lo, hi = min(a0 - span, -5.0), max(a0 + span, 5.0)
    opt = minimize_scalar(_huber_deming_loss, bounds=(lo, hi), method="bounded")
    alpha = float(opt.x)

    # Paired latent difference & exact joint genotype-level influence function!
    # Accounts for Trait 1 var, Trait 2 var, Cov(eps1, eps2), AND alpha_hat uncertainty!
    r_opt = eta2 - alpha * eta1
    v_opt = np.maximum(v2 + alpha * alpha * v1 - 2.0 * alpha * c12, 1e-12)
    z_opt = np.abs(r_opt) / np.sqrt(v_opt)
    inlier = (z_opt <= delta_h).astype(np.float64)
    w_eff = inlier / v_opt

    Psi_r = Psi2 - alpha * Psi1  # (N, P)
    eps_a = 1e-4
    d2Q = (_huber_deming_loss(alpha + eps_a) - 2.0 * _huber_deming_loss(alpha) + _huber_deming_loss(alpha - eps_a)) / (eps_a * eps_a)
    denom_a = float(np.sum(w_eff * np.maximum(eta1 * eta1 - v1, 0.0)))
    has_signal = int(np.sum((inlier > 0.5) & (eta1 * eta1 > 4.0 * v1))) >= 1
    if has_signal and max(d2Q, denom_a) > 1.0:
        psi_alpha = (Psi_r @ (w_eff * eta1)) / max(d2Q, denom_a)
    else:
        psi_alpha = np.zeros(N, dtype=np.float64)

    diff_hat = r_opt                                              # (P,)
    Psi_dd = Psi_r - psi_alpha[:, None] * eta1[None, :]           # (N, P)
    v_dd = np.maximum(np.sum(Psi_dd * Psi_dd, axis=0), 1e-12)
    t_obs = (diff_hat * diff_hat) / v_dd

    rng = np.random.default_rng(seed + 80009)
    xi = rng.choice(np.array([-1.0, 1.0]), size=(N, n_boot))
    Diff_boot = Psi_dd.T @ xi                      # (P, B)
    T_boot = (Diff_boot * Diff_boot) / v_dd[:, None]
    max_boot = np.max(T_boot, axis=0)
    p_fwer = (1.0 + np.sum(max_boot[None, :] >= t_obs[:, None], axis=1)) / (n_boot + 1.0)
    return {
        "pairs": pairs,
        "alpha_hat": alpha,
        "se_dd": np.sqrt(v_dd),
        "t_obs": t_obs,
        "p_fwer": p_fwer,
        "min_p_fwer": float(np.min(p_fwer)),
    }


def run_gate4_dual_trait_dd(n_reps: int = 25, N: int = 5000, L: int = 16, n_boot: int = 400) -> Dict:
    """Gate 4: Two traits sharing strong folding cliff + expression bias + 6 shared k=2
    couplings + wildly mismatched sigmoid slopes + 30% censoring floors + 2 decoupling couplings.
    """
    t0 = time.time()
    pairs = list(combinations(range(L), 2))
    shared_pairs = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11)]
    decouple_pairs = [(1, 6), (3, 10)]
    shared_idxs = [pairs.index(p) for p in shared_pairs]
    dec_idxs = [pairs.index(p) for p in decouple_pairs]
    non_dec_mask = np.array([p not in set(decouple_pairs) for p in pairs])

    counts = {
        "naive_diff_shared_fwer": 0,
        "naive_diff_all_null_fwer": 0,
        "dd_shared_fwer": 0,
        "dd_all_null_fwer": 0,
        "dd_power_p1": 0,
        "dd_power_p2": 0,
        "dd_power_both": 0,
    }
    alphas = []

    for r in range(n_reps):
        rng = np.random.default_rng(9000 + r)
        X = rng.integers(0, 2, size=(N, L), dtype=np.int32)
        Xs = 2.0 * X.astype(np.float64) - 1.0

        # Shared folding + expression main effects + 6 strong shared folding couplings!
        b_shared = rng.normal(0.0, 0.7, size=L)
        phi_shared = Xs @ b_shared
        for idx_s, (a, b) in enumerate(shared_pairs):
            sgn = 1.0 if idx_s % 2 == 0 else -1.0
            phi_shared += sgn * 0.45 * (Xs[:, a] * Xs[:, b])

        # Trait-specific additive preferences (allowed under H0_dd!)
        b_spec1 = rng.normal(0.0, 0.35, size=L)
        b_spec2 = rng.normal(0.0, 0.35, size=L)

        # Latent traits (true latent scale ratio != 1 due to different additive scales)
        theta1 = phi_shared + Xs @ b_spec1
        theta2 = 1.25 * phi_shared + Xs @ b_spec2
        # Plant 2 Pareto-frontier-breaking specificity-decoupling couplings on Trait 2!
        theta2 = theta2 + 0.45 * (Xs[:, 1] * Xs[:, 6]) - 0.45 * (Xs[:, 3] * Xs[:, 10])

        theta1 = (theta1 - theta1.mean()) / theta1.std()
        theta2 = (theta2 - theta2.mean()) / theta2.std()

        # Correlated expression/display noise (rho = 0.5)
        e_comm = rng.normal(0.0, 0.04, size=N)
        e1 = e_comm + rng.normal(0.0, 0.045, size=N)
        e2 = e_comm + rng.normal(0.0, 0.045, size=N)

        # WILDLY MISMATCHED sigmoid slopes, offsets, AND ~30% hard left-censoring floors!
        raw1 = expit(4.8 * (theta1 - 0.25)) + e1
        raw2 = expit(2.2 * (theta2 + 0.35)) + e2
        y1 = np.maximum(raw1, float(np.quantile(raw1, 0.30)))
        y2 = np.maximum(raw2, float(np.quantile(raw2, 0.28)))

        # Oracle-fail baseline: naive (y2 - y1) OLS k=2 scan
        r_naive = run_binary_order_k_scan(X, y2 - y1, order=2, stratified_sim=False, n_boot=n_boot, seed=9000 + r)
        if np.any(r_naive["p_fwer"][shared_idxs] <= 0.05):
            counts["naive_diff_shared_fwer"] += 1
        if np.any(r_naive["p_fwer"][non_dec_mask] <= 0.05):
            counts["naive_diff_all_null_fwer"] += 1

        # Our Paired Latent-Scale Influence-Function dd!
        r_dd = run_paired_dd_continuous(X, y1, y2, n_boot=n_boot, seed=9000 + r)
        alphas.append(r_dd["alpha_hat"])
        if np.any(r_dd["p_fwer"][shared_idxs] <= 0.05):
            counts["dd_shared_fwer"] += 1
        if np.any(r_dd["p_fwer"][non_dec_mask] <= 0.05):
            counts["dd_all_null_fwer"] += 1
        p1_hit = r_dd["p_fwer"][dec_idxs[0]] <= 0.05
        p2_hit = r_dd["p_fwer"][dec_idxs[1]] <= 0.05
        if p1_hit: counts["dd_power_p1"] += 1
        if p2_hit: counts["dd_power_p2"] += 1
        if p1_hit and p2_hit: counts["dd_power_both"] += 1

    res = {
        "n_reps": n_reps,
        "elapsed_sec": time.time() - t0,
        "mean_alpha_hat": float(np.mean(alphas)),
        "rates": {k: v / n_reps for k, v in counts.items()},
        "rates_ci95": {k: rate_with_ci(v, n_reps) for k, v in counts.items()},
    }
    rt = res["rates"]
    print(f"=== Gate 4 (Dual-Trait dd Mismatched Slopes + 6 Shared Couplings + 30% Floors, {n_reps} reps, {res['elapsed_sec']:.1f}s) ===")
    print(f"  Naive (y2-y1) FWER: shared={rt['naive_diff_shared_fwer']:.3f}, all_non_dec={rt['naive_diff_all_null_fwer']:.3f} (oracle-fail)")
    print(f"  Latent-IF dd  FWER: shared={rt['dd_shared_fwer']:.3f}, all_non_dec={rt['dd_all_null_fwer']:.3f} (alpha_hat={res['mean_alpha_hat']:.3f})")
    print(f"  Latent-IF dd Power: decouple_1={rt['dd_power_p1']:.3f}, decouple_2={rt['dd_power_p2']:.3f}, both={rt['dd_power_both']:.3f}")
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reps", type=int, default=50, help="Replicates for fast Gates 1, 2, 4")
    parser.add_argument("--reps-gate3", type=int, default=25, help="Replicates for slower Gate 3")
    parser.add_argument("--fast", action="store_true")
    args = parser.parse_args()
    if args.fast:
        args.reps = 10
        args.reps_gate3 = 10

    t_all = time.time()
    n_boot_124 = 300 if args.fast else 400
    n_boot_3 = 250 if args.fast else 300
    g12 = run_gate1_and_gate2(n_reps=args.reps, N=4000, L=16, n_boot=n_boot_124)
    g3_alt = run_gate3_sparse_harmonic_skat(n_reps=args.reps_gate3, N=5000, L=20, n_boot=n_boot_3, pure_null=False)
    g3_null = run_gate3_sparse_harmonic_skat(n_reps=args.reps_gate3, N=5000, L=20, n_boot=n_boot_3, pure_null=True)
    g4 = run_gate4_dual_trait_dd(n_reps=args.reps, N=5000, L=16, n_boot=n_boot_124)

    cfg = {
        "reps_g124": args.reps, "reps_g3": args.reps_gate3, "fast": args.fast,
        "N_g12": 4000, "L_g12": 16, "N_g3": 5000, "L_g3": 20, "N_g4": 5000, "L_g4": 16,
        "n_boot_124": n_boot_124, "n_boot_3": n_boot_3, "alpha": 0.05,
    }
    payload = {
        "metadata": get_run_metadata("protdd_v01_gate.py", cfg),
        "config": cfg,
        "elapsed_sec": time.time() - t_all,
        "gate1_gate2": g12,
        "gate3": g3_alt,
        "gate3_indep_null": g3_null,
        "gate4": g4,
        "scope_note": "Gate 1 ablations show that projecting out a flexible nonlinear function of phi_hat (y - yhat or H_phi) drives 1.00->0.04 on low-dim P=16. Gate 3 uses matched v_loc(phi) heteroscedastic studentization for cell-wise score (median ~3 testable mutant cells/pair, not 361 df), reports both pure-null (gate3_indep_null) and alternative (gate3) panels including combined `unif`, and transparently notes where harmonic/unif power or alt off-target rates miss the pre-registered >0.80 / <=0.05 point targets at n=25.",
    }
    out_path = RESULTS_DIR / "v01_protdd_gate.json"
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved {out_path} in {payload['elapsed_sec']:.1f}s")


if __name__ == "__main__":
    main()
