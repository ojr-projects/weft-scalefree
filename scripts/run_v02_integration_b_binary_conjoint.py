#!/usr/bin/env python3
"""Milestone v0.2 — Integration B: Exact 2^3 Binary Conjoint Non-Removability Certificates.

Executes strictly in Mode A — SANDBOX (DEV & synthetic only; VAL_DEV and VAULT_FINAL 100% SEALED):
  Part 1: Synthetic 2^3 Binary Conjoint Calibration Gate (N_reps=40, L=8, N=2000, n_boot=250):
          (a) ~80%-floor-censored warped pairwise-only null + linear ANOVA k=3 oracle-fail;
          (b) Block-LD (rho=0.5) warped pairwise-only null: raw vs DR-AIPW balanced `run_acm_binary_3way`;
          (c) Non-removable 3-body synergy power check.
  Part 2: Phillips CR9114 (2^16) DEV (`H1` & `H3`, all 560 triads, B=1000, raw + DR-AIPW + perm null)
          cross-tabulated against Order-3 SIM, MoCHI-2S residual k=3, & vcregression k=3.
  Part 3: Moulana Omicron BA.1 RBD (2^15) ACE2 DEV (all 455 triads, B=1000, raw + DR-AIPW + perm null)
          cross-tabulated against Order-3 SIM, MoCHI-2S residual k=3, & vcregression k=3.

Writes:
  results/v02_binary_2cube_conjoint.json
"""

from __future__ import annotations

import csv
import json
import os
import sys
import time
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import numpy as np
from scipy.stats import norm

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
RESULTS_DIR = REPO_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(SRC_DIR))

from weft_scalefree import vault_guard as vg
from weft_scalefree.conjoint import Binary3WayConjointProjector, run_acm_binary_3way
from weft_scalefree.incumbents import (
    extract_vc_order_k_coefs,
    fit_mochi_2state,
    fit_vcregression,
    predict_mochi_2state,
)
from weft_scalefree.sim_ho import (
    build_dynamic_fairness_note,
    build_dynamic_scope_note,
    fit_oof_generic_sim,
    make_cv_folds,
    rate_with_ci,
    run_binary_order_k_scan,
)

CR9114_VH_POS = [30, 35, 36, 57, 64, 65, 66, 79, 82, 83, 84, 85, 92, 95, 103, 113]
H3_REQUIRED_IDX0 = {3, 8, 9}  # VH57, VH82, VH83
OMICRON_MUTS = [
    "G339D", "S371L", "S373P", "S375F", "K417N",
    "N440K", "G446S", "S477N", "T478K", "E484A",
    "Q493R", "G496S", "Q498R", "N501Y", "Y505H",
]


def _linear_binary_3way_anova_fwer(X: np.ndarray, y: np.ndarray) -> float:
    """Oracle-fail: unwarped linear OLS k=3 residual Wald/Bonferroni min FWER p-value."""
    N, L = X.shape
    Xs = 2.0 * X.astype(np.float64) - 1.0
    pairs = list(combinations(range(L), 2))
    triads = list(combinations(range(L), 3))
    Z12 = np.column_stack([np.ones(N), Xs] + [Xs[:, i] * Xs[:, j] for i, j in pairs])
    Q, _ = np.linalg.qr(Z12, mode="reduced")
    res = y - Q @ (Q.T @ y)

    W3 = np.column_stack([Xs[:, i] * Xs[:, j] * Xs[:, k] for i, j, k in triads])
    W3_orth = W3 - Q @ (Q.T @ W3)
    h_lev = np.sum(Q * Q, axis=1)
    res_hc2 = res / np.sqrt(np.maximum(1.0 - h_lev, 0.25))
    num = W3_orth.T @ res_hc2
    var = np.maximum(np.sum((W3_orth * res_hc2[:, None]) ** 2, axis=0), 1e-12)
    z_max = float(np.max(np.abs(num) / np.sqrt(var)))
    p_single = float(2.0 * norm.sf(z_max))
    return min(1.0, p_single * max(len(triads), 1))


def _sample_block_ld_binary(rng: np.random.Generator, N: int, L: int, rho: float = 0.5) -> np.ndarray:
    """Generate binary sequences X in {0,1}^L with correlated Gaussian copula block LD."""
    blocks = [[0, 1, 2, 3], list(range(4, L))]
    Z_g = np.empty((N, L), dtype=np.float64)
    for blk in blocks:
        m = len(blk)
        cov = np.full((m, m), rho, dtype=np.float64)
        np.fill_diagonal(cov, 1.0)
        Z_g[:, blk] = rng.multivariate_normal(np.zeros(m), cov, size=N)
    return (Z_g > 0.0).astype(np.int32)


def run_part1_synthetic_binary_gate(n_reps: int = 40, N: int = 2000, L: int = 8, n_boot: int = 250) -> Dict:
    """Synthetic 2^3 calibration gate: censored null, block-LD null, and non-removable synergy."""
    t0 = time.perf_counter()
    proj = Binary3WayConjointProjector()

    # (a) ~80% floor-censored warped pairwise-only null (indep X)
    n_a_acm_rej = 0
    n_a_anova_rej = 0
    floor_fracs: List[float] = []
    rng_a = np.random.default_rng(2026061)
    for rep in range(n_reps):
        X = rng_a.integers(0, 2, size=(N, L), dtype=np.int32)
        Xs = 2.0 * X.astype(np.float64) - 1.0
        b1 = rng_a.normal(0.0, 0.55, size=L)
        u = Xs @ b1 + 0.7 * Xs[:, 0] * Xs[:, 1] - 0.65 * Xs[:, 1] * Xs[:, 2] + 0.55 * Xs[:, 0] * Xs[:, 2]
        # Floor near 0 on ~80% of genotypes, steep exponential rise above threshold
        sig = 1.0 / (1.0 + np.exp(-3.5 * (u - 1.0)))
        y = np.maximum(np.exp(2.4 * sig) - 1.65, 0.0) + rng_a.normal(0.0, 0.015, size=N)
        floor_fracs.append(float(np.mean(y <= 0.03)))
        res_acm = run_acm_binary_3way(X, y, projector=proj, use_ld_balancing=False, n_boot=n_boot, seed=100 + rep)
        if res_acm["min_p_envelope"] <= 0.05:
            n_a_acm_rej += 1
        if _linear_binary_3way_anova_fwer(X, y) <= 0.05:
            n_a_anova_rej += 1

    # (b) Warped pairwise-only null under Block LD (rho=0.5): raw vs DR-AIPW balanced
    n_b_raw_rej = 0
    n_b_dr_rej = 0
    rng_b = np.random.default_rng(2026062)
    for rep in range(n_reps):
        X = _sample_block_ld_binary(rng_b, N=N, L=L, rho=0.5)
        Xs = 2.0 * X.astype(np.float64) - 1.0
        # Strong effect on site 3 + pairwise (3,4) and (0,1), coupled via block LD to (0,1,2)
        u = 0.8 * Xs[:, 3] + 0.7 * Xs[:, 0] + 0.6 * Xs[:, 1] + 0.5 * Xs[:, 2] + 0.85 * Xs[:, 0] * Xs[:, 3] + 0.75 * Xs[:, 1] * Xs[:, 3]
        y = np.exp(1.25 * u) + rng_b.normal(0.0, 0.25, size=N)
        r_raw = run_acm_binary_3way(X, y, projector=proj, use_ld_balancing=False, n_boot=n_boot, seed=1000 + rep)
        r_dr = run_acm_binary_3way(X, y, projector=proj, use_ld_balancing=True, n_boot=n_boot, seed=1000 + rep)
        if r_raw["min_p_envelope"] <= 0.05:
            n_b_raw_rej += 1
        if r_dr["min_p_envelope"] <= 0.05:
            n_b_dr_rej += 1

    # (c) Non-removable 3-body synergy power check
    n_c_power = 0
    rng_c = np.random.default_rng(2026063)
    for rep in range(n_reps):
        X = rng_c.integers(0, 2, size=(N, L), dtype=np.int32)
        Xs = 2.0 * X.astype(np.float64) - 1.0
        u = 0.4 * Xs[:, 0] + 0.35 * Xs[:, 1] - 0.3 * Xs[:, 2] + 0.9 * (Xs[:, 0] * Xs[:, 1] * Xs[:, 2])
        y = np.maximum(1.0 / (1.0 + np.exp(-3.0 * u)) - 0.3, 0.0) + rng_c.normal(0.0, 0.03, size=N)
        r_p = run_acm_binary_3way(X, y, projector=proj, use_ld_balancing=False, n_boot=n_boot, seed=2000 + rep)
        t_idx = r_p["triads"].index((0, 1, 2))
        if float(r_p["p_fwer_envelope"][t_idx]) <= 0.05:
            n_c_power += 1

    out = {
        "n_reps": n_reps,
        "N": N,
        "L": L,
        "n_boot": n_boot,
        "arm_a_censored_pairwise_null": {
            "mean_floor_frac": round(float(np.mean(floor_fracs)), 3),
            "binary_acm_2cube_fwer": rate_with_ci(n_a_acm_rej, n_reps),
            "oracle_fail_linear_anova_k3_fwer": rate_with_ci(n_a_anova_rej, n_reps),
        },
        "arm_b_block_ld_rho05_null": {
            "raw_binary_acm_fwer": rate_with_ci(n_b_raw_rej, n_reps),
            "dr_aipw_balanced_binary_acm_fwer": rate_with_ci(n_b_dr_rej, n_reps),
        },
        "arm_c_nonremovable_k3_synergy_power": rate_with_ci(n_c_power, n_reps),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    print(
        f"  [2^3 Gate {n_reps} reps] Censored Null (floor={out['arm_a_censored_pairwise_null']['mean_floor_frac']*100:.1f}%): "
        f"ACM={n_a_acm_rej}/{n_reps} vs LinANOVA={n_a_anova_rej}/{n_reps} | "
        f"BlockLD: raw={n_b_raw_rej}/{n_reps}, DR={n_b_dr_rej}/{n_reps} | "
        f"Power(0,1,2)={n_c_power}/{n_reps} ({out['elapsed_sec']}s)",
        flush=True,
    )
    return out


def _cross_tabulate_k3_methods(
    X: np.ndarray,
    y: np.ndarray,
    site_names: Sequence[str],
    proj: Binary3WayConjointProjector,
    seed: int,
    n_boot_acm: int = 1000,
) -> Dict:
    """Scan all C(L,3) triads with 2^3 conjoint (raw & DR-AIPW + perm null), Order-3 SIM, MoCHI-2S, & vcregression."""
    t0 = time.perf_counter()
    N, L = X.shape
    Xs = 2.0 * X.astype(np.float64) - 1.0
    pairs = list(combinations(range(L), 2))
    triads = list(combinations(range(L), 3))
    Z12 = np.column_stack([Xs] + [Xs[:, i] * Xs[:, j] for i, j in pairs])

    # 1. Exact 2^3 Binary Conjoint (raw & DR-AIPW balanced) + permuted-label negative control
    xi = np.random.default_rng(seed + 71019).choice(np.array([-1, 1], dtype=np.int8), size=(N, n_boot_acm))
    res_raw = run_acm_binary_3way(X, y, projector=proj, use_ld_balancing=False, n_boot=n_boot_acm, seed=seed, xi=xi)

    oof1 = fit_oof_generic_sim(Xs, y, n_folds=5, n_knots=20, max_iter=15, seed=seed, use_irls=False)
    res_dr = run_acm_binary_3way(
        X, y, projector=proj, oof=oof1, use_ld_balancing=True, n_boot=n_boot_acm, seed=seed + 11, xi=xi
    )

    y_perm = np.random.default_rng(seed + 999).permutation(y)
    res_perm_raw = run_acm_binary_3way(
        X, y_perm, projector=proj, use_ld_balancing=False, n_boot=250, seed=seed + 999
    )

    # 2. Neyman-orthogonal Order-3 SIM residual scan (adjusting for all k=1,2 terms in SIM)
    oof2 = fit_oof_generic_sim(Z12, y, n_folds=5, n_knots=22, max_iter=15, ridge_init=5.0, seed=seed + 22, use_irls=False)
    sim_k3 = run_binary_order_k_scan(
        X, y, order=3, Z_nuis=Z12, stratified_sim=True, n_boot=400, seed=seed + 33, oof_precomputed=oof2
    )

    # 3. MoCHI-2S (Order-2) OOF residual k=3 Wald Bonferroni scan (converged L-BFGS-B)
    fold_id = make_cv_folds(N, n_folds=5, seed=seed + 44)
    mochi2_oof = np.empty(N, dtype=np.float64)
    mochi2_nits: List[int] = []
    mochi2_conv = True
    for fk in range(5):
        tr, va = fold_id != fk, fold_id == fk
        mk = fit_mochi_2state(Z12[tr], y[tr], l2_reg=1e-4, max_iter=1500, require_converged=True)
        mochi2_oof[va] = predict_mochi_2state(mk, Z12[va])
        mochi2_nits.append(int(mk["nit"]))
        mochi2_conv = mochi2_conv and bool(mk["converged"])
    r_mochi = y - mochi2_oof
    W3 = np.column_stack([Xs[:, i] * Xs[:, j] * Xs[:, k] for i, j, k in triads])
    W3c = W3 - W3.mean(axis=0, keepdims=True)
    rc_m = r_mochi - float(r_mochi.mean())
    num_m = W3c.T @ rc_m
    var_m = np.maximum(np.sum((W3c * rc_m[:, None]) ** 2, axis=0), 1e-12)
    z_m = np.abs(num_m) / np.sqrt(var_m)
    p_mochi_k3_bonf = np.minimum(1.0, 2.0 * norm.sf(z_m) * float(len(triads)))

    # 4. Exact vcregression posterior Order-3 coefficients (converged CG)
    vc_fit = fit_vcregression(X, y, max_cg_iter=1000, cg_tol=1e-6, require_converged=True)
    _, vc_k3_coefs = extract_vc_order_k_coefs(vc_fit, order=3)
    vc_abs = np.abs(vc_k3_coefs)
    vc_ranks = np.empty(len(triads), dtype=np.int32)
    vc_ranks[np.argsort(-vc_abs)] = np.arange(1, len(triads) + 1, dtype=np.int32)

    p_raw = res_raw["p_fwer_envelope"]
    p_dr = res_dr["p_fwer_envelope"]
    p_sim = sim_k3["p_fwer"]

    cert_raw_mask = p_raw <= 0.05
    cert_dr_mask = p_dr <= 0.05
    sim_sig_mask = p_sim <= 0.05
    mochi_sig_mask = p_mochi_k3_bonf <= 0.05

    top_certified = []
    for idx in np.argsort(-np.where(cert_dr_mask | cert_raw_mask, np.maximum(res_dr["t_obs"], res_raw["t_obs"]), -1.0)):
        if not (cert_dr_mask[idx] or cert_raw_mask[idx]) and len(top_certified) >= 12:
            break
        if len(top_certified) >= 20:
            break
        tr = triads[idx]
        entry = {
            "triad_idx": [int(x) for x in tr],
            "sites": [site_names[x] for x in tr],
            "t_2cube_raw": round(float(res_raw["t_obs"][idx]), 2),
            "p_2cube_raw": round(float(p_raw[idx]), 4),
            "t_2cube_dr": round(float(res_dr["t_obs"][idx]), 2),
            "p_2cube_dr": round(float(p_dr[idx]), 4),
            "sim_k3_p_fwer": round(float(p_sim[idx]), 4),
            "mochi2_resid_k3_bonf_p": float(f"{p_mochi_k3_bonf[idx]:.2e}"),
            "vc_k3_rank": int(vc_ranks[idx]),
            "vc_k3_coef": round(float(vc_k3_coefs[idx]), 5),
        }
        top_certified.append(entry)

    return {
        "N": N,
        "L": L,
        "n_triads": len(triads),
        "n_boot_acm": n_boot_acm,
        "certified_raw_count": int(np.sum(cert_raw_mask)),
        "certified_dr_aipw_count": int(np.sum(cert_dr_mask)),
        "min_active_cells": int(res_raw["min_active_cells"]),
        "scott_feasible_raw_count": int(res_raw["scott_feasible_count"]),
        "incumbent_convergence": {
            "mochi2_fold_nits": mochi2_nits,
            "mochi2_max_nit": max(mochi2_nits),
            "mochi2_all_converged": bool(mochi2_conv),
            "vc_cg_iters": int(vc_fit["cg_iters"]),
            "vc_cg_rel_res": float(vc_fit["cg_rel_res"]),
            "vc_cg_converged": bool(vc_fit["cg_converged"]),
        },
        "permuted_null_raw_min_p": round(float(res_perm_raw["min_p_envelope"]), 4),
        "sim_k3_fwer_count": int(np.sum(sim_sig_mask)),
        "mochi2_resid_k3_bonf_count": int(np.sum(mochi_sig_mask)),
        "cross_tab": {
            "dr_cert_and_sim_k3": int(np.sum(cert_dr_mask & sim_sig_mask)),
            "dr_cert_only_beyond_sim_k3": int(np.sum(cert_dr_mask & (~sim_sig_mask))),
            "dr_cert_and_mochi2_resid": int(np.sum(cert_dr_mask & mochi_sig_mask)),
            "dr_cert_only_beyond_mochi2": int(np.sum(cert_dr_mask & (~mochi_sig_mask))),
            "dr_cert_in_vc_top25": int(np.sum(cert_dr_mask & (vc_ranks <= 25))),
        },
        "top_triads": top_certified,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def run_part2_cr9114_dev(proj: Binary3WayConjointProjector) -> Dict:
    """CR9114 H1 & H3 DEV exact 2^3 conjoint scan (first-line vault guard)."""
    data_dir = vg.get_data_paths()["protdd_data"]
    X_list, h1_v, h3_v = [], [], []
    n_total, n_vault_skipped = 0, 0
    with (data_dir / "cr9114_merged.csv").open("rt", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            n_total += 1
            g = row["variant"].strip()
            # FIRST-LINE VAULT EXCLUSION GUARD (splits/SPLIT_PROTOCOL.md)
            if vg.cr9114_split(g) != "dev":
                n_vault_skipped += 1
                continue
            try:
                v1 = float(row["h1_mean"])
                v3 = float(row["h3_mean"])
            except (ValueError, KeyError):
                continue
            if not (np.isfinite(v1) and np.isfinite(v3)):
                continue
            X_list.append([int(c) for c in g])
            h1_v.append(v1)
            h3_v.append(v3)

    X = np.asarray(X_list, dtype=np.int32)
    h1 = np.asarray(h1_v, dtype=np.float64)
    h3 = np.asarray(h3_v, dtype=np.float64)
    site_names = [f"VH{pos}" for pos in CR9114_VH_POS]

    r_h1 = _cross_tabulate_k3_methods(X, h1, site_names, proj, seed=91141, n_boot_acm=1000)
    r_h3 = _cross_tabulate_k3_methods(X, h3, site_names, proj, seed=91143, n_boot_acm=1000)

    for arm in (r_h1, r_h3):
        for tr in arm["top_triads"]:
            idxs = set(tr["triad_idx"])
            tr["contains_h3_required_57_82_83"] = sorted([CR9114_VH_POS[i] for i in (idxs & H3_REQUIRED_IDX0)])

    print(
        f"  [CR9114 DEV N={len(X):,}] H1: ACM2^3(raw/DR)={r_h1['certified_raw_count']}/{r_h1['certified_dr_aipw_count']}, "
        f"perm_min_p={r_h1['permuted_null_raw_min_p']}, cross={r_h1['cross_tab']} | "
        f"H3: ACM2^3(raw/DR)={r_h3['certified_raw_count']}/{r_h3['certified_dr_aipw_count']}, "
        f"perm_min_p={r_h3['permuted_null_raw_min_p']}, cross={r_h3['cross_tab']}",
        flush=True,
    )
    return {
        "n_total_file": n_total,
        "n_vault_skipped": n_vault_skipped,
        "N_dev": len(X),
        "CR9114_H1": r_h1,
        "CR9114_H3": r_h3,
    }


def run_part3_omicron_ace2_dev(proj: Binary3WayConjointProjector) -> Dict:
    """Omicron BA.1 RBD ACE2 DEV exact 2^3 conjoint scan (first-line vault guard)."""
    data_dir = vg.get_data_paths()["protdd_data"]
    X_list, ace2_v = [], []
    n_total, n_vault_skipped = 0, 0
    with (data_dir / "omicron_ace2.tsv").open("rt", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            n_total += 1
            g = row["geno"].strip()
            # FIRST-LINE VAULT EXCLUSION GUARD (splits/SPLIT_PROTOCOL.md)
            if vg.omicron_split(g) != "dev":
                n_vault_skipped += 1
                continue
            try:
                kd = float(row["log10Kd_pinned"])
            except (ValueError, KeyError):
                continue
            if np.isfinite(kd) and len(g) == 15:
                X_list.append([int(c) for c in g])
                ace2_v.append(kd)

    X = np.asarray(X_list, dtype=np.int32)
    y = np.asarray(ace2_v, dtype=np.float64)
    r_ace2 = _cross_tabulate_k3_methods(X, y, OMICRON_MUTS, proj, seed=31501, n_boot_acm=1000)

    print(
        f"  [Omicron ACE2 DEV N={len(X):,}] ACM2^3(raw/DR)={r_ace2['certified_raw_count']}/{r_ace2['certified_dr_aipw_count']}, "
        f"perm_min_p={r_ace2['permuted_null_raw_min_p']}, cross={r_ace2['cross_tab']}",
        flush=True,
    )
    return {
        "n_total_file": n_total,
        "n_vault_skipped": n_vault_skipped,
        "N_dev": len(X),
        "Omicron_ACE2": r_ace2,
    }


def main() -> None:
    t0 = time.perf_counter()
    vg.assert_sandbox_dev_only(REPO_ROOT)
    print("=== Integration B: Exact 2^3 Binary Conjoint Certificates (DEV & Synthetic Only) ===", flush=True)
    proj = Binary3WayConjointProjector()

    p1 = run_part1_synthetic_binary_gate(n_reps=40, N=2000, L=8, n_boot=250)
    p2 = run_part2_cr9114_dev(proj)
    p3 = run_part3_omicron_ace2_dev(proj)
    elapsed = round(time.perf_counter() - t0, 2)

    a = p1["arm_a_censored_pairwise_null"]
    b = p1["arm_b_block_ld_rho05_null"]
    note_metrics = {
        "n_reps": p1["n_reps"],
        "floor_pct": round(a["mean_floor_frac"] * 100.0, 1),
        "cens_acm": f"{a['binary_acm_2cube_fwer']['k']}/{p1['n_reps']}",
        "cens_anova": f"{a['oracle_fail_linear_anova_k3_fwer']['k']}/{p1['n_reps']}",
        "ld_raw": f"{b['raw_binary_acm_fwer']['k']}/{p1['n_reps']}",
        "ld_dr": f"{b['dr_aipw_balanced_binary_acm_fwer']['k']}/{p1['n_reps']}",
        "pwr": f"{p1['arm_c_nonremovable_k3_synergy_power']['k']}/{p1['n_reps']}",
        "n_boot": p2["CR9114_H1"]["n_boot_acm"],
        "h1_dr": p2["CR9114_H1"]["certified_dr_aipw_count"],
        "h1_n": p2["CR9114_H1"]["n_triads"],
        "h3_dr": p2["CR9114_H3"]["certified_dr_aipw_count"],
        "h3_n": p2["CR9114_H3"]["n_triads"],
        "ace2_dr": p3["Omicron_ACE2"]["certified_dr_aipw_count"],
        "ace2_n": p3["Omicron_ACE2"]["n_triads"],
        "elapsed": elapsed,
    }
    scope_note = build_dynamic_scope_note(
        "SANDBOX Integration B (DEV & synthetic only; VAL_DEV & VAULT_FINAL 100% SEALED): "
        "2^3 Binary Conjoint synthetic gate ({n_reps} reps): {floor_pct}%-censored null FWER ACM={cens_acm} vs "
        "Linear ANOVA k=3 oracle-fail={cens_anova}; Block-LD rho=0.5 null raw={ld_raw} vs DR-AIPW={ld_dr}; "
        "synergy power={pwr}. DEV certified triads (B={n_boot}, DR-AIPW): CR9114_H1={h1_dr}/{h1_n}, "
        "CR9114_H3={h3_dr}/{h3_n}, Omicron_ACE2={ace2_dr}/{ace2_n}; elapsed={elapsed}s.",
        note_metrics,
    )
    fairness_note = build_dynamic_fairness_note({
        "vaults_sealed": "VAL_DEV & VAULT_FINAL untouched",
        "cr9114_vault_skipped": p2["n_vault_skipped"],
        "omicron_vault_skipped": p3["n_vault_skipped"],
        "cr9114_h1_perm_min_p": p2["CR9114_H1"]["permuted_null_raw_min_p"],
        "cr9114_h3_perm_min_p": p2["CR9114_H3"]["permuted_null_raw_min_p"],
        "omicron_perm_min_p": p3["Omicron_ACE2"]["permuted_null_raw_min_p"],
    })

    payload = {
        "version": "v0.2_integration_b_binary_conjoint",
        "elapsed_seconds": elapsed,
        "scope_note": scope_note,
        "fairness_note": fairness_note,
        "part1_synthetic_2cube_gate": p1,
        "part2_cr9114_dev": p2,
        "part3_omicron_ace2_dev": p3,
    }
    out_path = RESULTS_DIR / "v02_binary_2cube_conjoint.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nIntegration B DONE in {elapsed}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
