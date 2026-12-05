#!/usr/bin/env python3
"""WEFT-ProtDD (Track 06) v0.1 Real-Data DEV Smoke:
  1. Phillips et al. (eLife 2021) CR9114 (2^16):
     - Real-data replicate null check: dd(H1_repa, H1_repb) (exact zero true dd on real cliff + floor!)
     - Real-data biological discovery: dd(H1_mean, H3_mean) comparing Naive (H3-H1) vs Latent-IF dd
       and Exact Binary-Binder 2x2x2^2 Conditional-Logistic dd!
     - Single-trait H1 sequential k=2 and k=3 scan (checking Phillips et al. higher-order epistasis).
  2. Makowski et al. (Nat Commun 2022) Emibetuzumab (6^8, ANT Binding vs OVA Polyreactivity):
     - Exact Discordant Conditional-Logistic dd (ANT=1,OVA=0 vs ANT=0,OVA=1 -> algebraically cancels
       shared expression/folding epistasis!) with Biophysical Harmonic (r=4) + B^perp SKAT + Full Cell.
     - Exchangeable label-permuted null check on DEV sequences.

VAULT GUARD (SPLIT_PROTOCOL.md):
  Strict first-line SHA256 hash exclusion guard drops VAL_DEV (bucket==2) and VAULT_FINAL (bucket==3)
  before any phenotype is parsed or stored.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
import time
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from protdd_v01_gate import (
    AA_TO_IDX,
    build_neyman_orthogonal_frame,
    build_site_harmonic_bases,
    encode_aa_additive_design,
    fit_oof_generic_sim,
    run_binary_order_k_scan,
    run_paired_dd_continuous,
    run_stepdown_binary_order_k_scan,
)
from sim_utils import get_run_metadata, rate_with_ci
from sim_utils import _sandwich_wald_and_boot

REPO_ROOT = SCRIPT_DIR.parents[2]
DATA_DIR = REPO_ROOT / "scratch" / "06_weft_protdd" / "protdd_data"
RESULTS_DIR = SCRIPT_DIR.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def split_bucket(salt: str, key: str) -> int:
    h = hashlib.sha256(f"{salt}:{key}".encode("utf-8")).hexdigest()[:8]
    return int(h, 16) % 4


# =============================================================================
# 1. Phillips CR9114 (2^16) DEV Loader & Analysis
# =============================================================================

def load_cr9114_dev(path: Path) -> Dict[str, np.ndarray]:
    """Load strictly DEV split (bucket in {0, 1}) of CR9114 merged dataset."""
    X_list = []
    cols = {k: [] for k in ("h1_repa", "h1_repb", "h1_mean", "h3_repa", "h3_repb", "h3_mean", "fluB_mean")}
    n_total = 0
    n_vault_skipped = 0

    with path.open("rt", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            n_total += 1
            geno = row["variant"].strip()
            # FIRST-LINE VAULT EXCLUSION GUARD (SPLIT_PROTOCOL.md)
            if split_bucket("weft_protdd_cr9114_v1", geno) >= 2:
                n_vault_skipped += 1
                continue
            try:
                vals = {
                    "h1_repa": float(row["repa_x"]),
                    "h1_repb": float(row["repb_x"]),
                    "h1_mean": float(row["h1_mean"]),
                    "h3_repa": float(row["repa_y"]),
                    "h3_repb": float(row["repb_y"]),
                    "h3_mean": float(row["h3_mean"]),
                    "fluB_mean": float(row["fluB_mean"]),
                }
            except (ValueError, KeyError):
                continue
            if any(not np.isfinite(v) for v in vals.values()):
                continue
            X_list.append([int(c) for c in geno])
            for k, v in vals.items():
                cols[k].append(v)

    out = {"X": np.array(X_list, dtype=np.int32), "n_total_rows": n_total, "n_vault_skipped": n_vault_skipped}
    for k, v in cols.items():
        out[k] = np.array(v, dtype=np.float64)
    return out


def run_discordant_binary_dd(
    X: np.ndarray,
    a_bin: np.ndarray,
    o_bin: np.ndarray,
    is_aa: bool = False,
    n_boot: int = 500,
    seed: int = 0,
) -> Dict:
    """Exact Conditional-Logistic Discordant Dual-Trait dd!
    Conditions on discordant genotypes {a_bin + o_bin == 1}, where:
      logit P(A=1, O=0 | A+O=1, X=x) = (a_A - a_O) + (b_A - b_O)^T x + (phi_A^(2) - phi_O^(2))
    Shared folding/display/expression epistasis f(x) cancels ALGEBRAICALLY to identical zero!
    Fits additive logistic model on discordant genotypes (Newton IRLS), projects out additive
    score tangent space, and tests all pairs via HC2 sandwich Wald + wild bootstrap max-T.
    """
    disc = (a_bin + o_bin) == 1
    Xd = X[disc]
    yd = a_bin[disc].astype(np.float64)  # 1 = (A=1, O=0), 0 = (A=0, O=1)
    Nd, L = Xd.shape

    if is_aa:
        Z = encode_aa_additive_design(Xd)
    else:
        Z = 2.0 * Xd.astype(np.float64) - 1.0
        Z -= Z.mean(axis=0, keepdims=True)

    # Fit ridge-regularized additive logistic regression via Newton-Raphson IRLS
    U_des = np.column_stack([np.ones(Nd), Z])
    P_add = U_des.shape[1]
    beta = np.zeros(P_add, dtype=np.float64)
    reg = np.eye(P_add, dtype=np.float64) * 1.0
    reg[0, 0] = 0.0
    for _ in range(15):
        eta = np.clip(U_des @ beta, -15.0, 15.0)
        p = expit(eta)
        w = np.maximum(p * (1.0 - p), 1e-6)
        grad = U_des.T @ (yd - p) - reg @ beta
        H = (U_des.T * w[None, :]) @ U_des + reg
        step = np.linalg.solve(H, grad)
        beta += step
        if float(np.max(np.abs(step))) < 1e-7:
            break

    p_hat = expit(np.clip(U_des @ beta, -15.0, 15.0))
    w_irls = np.maximum(p_hat * (1.0 - p_hat), 1e-6)
    sw = np.sqrt(w_irls)
    # Score residual in Fisher-weighted metric: e_w = (y - p) / sqrt(w), Jacobian U_w = sqrt(w) * U_des
    Uw = sw[:, None] * U_des
    u_svd, s_svd, _ = np.linalg.svd(Uw, full_matrices=False)
    Q = u_svd[:, : int(np.sum(s_svd > 1e-9 * s_svd[0]))]
    h_lev = np.sum(Q * Q, axis=1)
    hc2 = 1.0 / np.sqrt(np.maximum(1.0 - h_lev, 0.25))
    e_raw = (yd - p_hat) / sw
    e_orth = (e_raw - Q @ (Q.T @ e_raw)) * hc2

    rng = np.random.default_rng(seed + 111)
    xi = rng.choice(np.array([-1.0, 1.0]), size=(Nd, n_boot))
    e_boot = e_orth[:, None] * xi

    pairs = list(combinations(range(L), 2))
    P = len(pairs)
    t_obs = np.zeros(P, dtype=np.float64)
    max_boot = np.zeros(n_boot, dtype=np.float64)

    if not is_aa:
        Xs = 2.0 * Xd.astype(np.float64) - 1.0
        for idx, (i, j) in enumerate(pairs):
            W = (sw * (Xs[:, i] * Xs[:, j]))[:, None]
            W_orth = W - Q @ (Q.T @ W)
            to, tb = _sandwich_wald_and_boot(W_orth, e_orth, e_boot)
            t_obs[idx] = to
            max_boot = np.maximum(max_boot, tb)
        p_fwer = (1.0 + np.sum(max_boot[None, :] >= t_obs[:, None], axis=1)) / (n_boot + 1.0)
        return {
            "n_discordant": int(Nd),
            "n_pos_disc": int(yd.sum()),
            "pairs": pairs,
            "t_obs": t_obs,
            "p_fwer": p_fwer,
            "n_sig_005": int(np.sum(p_fwer <= 0.05)),
        }
    else:
        # Biophysical Harmonic (r=4) + B^perp SKAT on AA sequences!
        bases = build_site_harmonic_bases(Xd)
        t_skat = np.zeros(P, dtype=np.float64)
        max_b_skat = np.zeros(n_boot, dtype=np.float64)
        for idx, (i, j) in enumerate(pairs):
            Bi, Bj = bases[i], bases[j]
            H_ij = (Bi[:, :, None] * Bj[:, None, :]).reshape(Nd, Bi.shape[1] * Bj.shape[1])
            Hw = sw[:, None] * H_ij
            H_orth = Hw - Q @ (Q.T @ Hw)
            th, tbh = _sandwich_wald_and_boot(H_orth, e_orth, e_boot)
            t_obs[idx] = th
            max_boot = np.maximum(max_boot, tbh)

            # B^perp SKAT orthogonal to Harmonic (bootstrap already-residualized e_perp!)
            uh, sh, _ = np.linalg.svd(H_orth, full_matrices=False)
            Qh = uh[:, : int(np.sum(sh > 1e-8 * (sh[0] if len(sh) > 0 else 1.0)))]
            e_perp = e_orth - Qh @ (Qh.T @ e_orth)
            eb_raw = e_perp[:, None] * xi
            eb_perp = eb_raw - Qh @ (Qh.T @ eb_raw)
            codes = Xd[:, i] * 20 + Xd[:, j]
            cnts = np.bincount(codes, minlength=400)
            active = np.flatnonzero(cnts >= 5)
            if len(active) > 0:
                n_act = cnts[active].astype(np.float64)
                u_o = np.bincount(codes, weights=e_perp, minlength=400)[active]
                sig2 = float(np.mean(e_perp * e_perp)) + 1e-12
                denom = (n_act + 1.0) * sig2
                z2_o = (u_o * u_o) / denom
                t_skat[idx] = float(np.sum(np.maximum(0.0, z2_o - 2.0) ** 2))
                remap = np.full(400, -1, dtype=np.int32)
                remap[active] = np.arange(len(active), dtype=np.int32)
                cid = remap[codes]
                keep = cid >= 0
                Ub = np.zeros((len(active), n_boot), dtype=np.float64)
                np.add.at(Ub, cid[keep], eb_perp[keep])
                Z2b = (Ub * Ub) / denom[:, None]
                max_b_skat = np.maximum(max_b_skat, np.sum(np.maximum(0.0, Z2b - 2.0) ** 2, axis=0))

        p_harm = (1.0 + np.sum(max_boot[None, :] >= t_obs[:, None], axis=1)) / (n_boot + 1.0)
        p_skat = (1.0 + np.sum(max_b_skat[None, :] >= t_skat[:, None], axis=1)) / (n_boot + 1.0)
        return {
            "n_discordant": int(Nd),
            "n_pos_disc": int(yd.sum()),
            "pairs": pairs,
            "t_harm": t_obs,
            "p_harm": p_harm,
            "t_skat": t_skat,
            "p_skat": p_skat,
            "n_sig_harm_005": int(np.sum(p_harm <= 0.05)),
            "n_sig_skat_005": int(np.sum(p_skat <= 0.05)),
        }


def run_cr9114_smoke() -> Dict:
    print("=== Part A: Phillips CR9114 (2^16) Real DEV Smoke ===")
    t0 = time.time()
    d = load_cr9114_dev(DATA_DIR / "cr9114_merged.csv")
    X = d["X"]
    N, L = X.shape
    h1_a, h1_b, h1 = d["h1_repa"], d["h1_repb"], d["h1_mean"]
    h3 = d["h3_mean"]
    flub = d["fluB_mean"]
    print(
        f"  Loaded CR9114 DEV: N={N} (vault skipped={d['n_vault_skipped']}/{d['n_total_rows']}), L={L} | "
        f"above-floor (>6.01): H1={np.mean(h1>6.01)*100:.1f}%, H3={np.mean(h3>6.01)*100:.1f}%, FluB={np.mean(flub>6.01)*100:.1f}%"
    )

    # 1. REAL-DATA REPLICATE NULL CHECKS on CR9114 H1 (N=31,334):
    #    (a) Raw rep_a vs rep_b (note: unadjusted Tite-Seq replicates have real batch-by-genotype drift!)
    #    (b) Exchangeable per-genotype replicate-swap null (preserves REAL cliff + REAL experimental noise,
    #        zero batch-by-genotype drift!)
    r_rep_naive = run_binary_order_k_scan(X, h1_b - h1_a, order=2, stratified_sim=False, n_boot=400, seed=101)
    r_rep_dd = run_paired_dd_continuous(X, h1_a, h1_b, n_boot=400, seed=101)
    Xs = 2.0 * X.astype(np.float64) - 1.0
    Z12_diag = np.column_stack([np.ones(N), Xs] + [Xs[:, i] * Xs[:, j] for i, j in combinations(range(L), 2)])
    c_diff, _, _, _ = np.linalg.lstsq(Z12_diag, h1_b - h1_a, rcond=None)
    r2_rep_batch = float(1.0 - np.var((h1_b - h1_a) - Z12_diag @ c_diff) / np.var(h1_b - h1_a))
    rng_sw = np.random.default_rng(42)
    swap = rng_sw.random(N) < 0.5
    h1_ex_a = np.where(swap, h1_a, h1_b)
    h1_ex_b = np.where(swap, h1_b, h1_a)
    r_ex_dd = run_paired_dd_continuous(X, h1_ex_a, h1_ex_b, n_boot=400, seed=102)
    print(
        f"  [Raw Replicate Batch H1_repa vs H1_repb, N={N}] R^2(repb-repa ~ Z12)={r2_rep_batch:.4f} | "
        f"Naive hits={int(np.sum(r_rep_naive['p_fwer']<=0.05))} | Latent-IF dd hits={int(np.sum(r_rep_dd['p_fwer']<=0.05))} (alpha={r_rep_dd['alpha_hat']:.3f})"
    )
    print(
        f"  [Exchangeable Replicate-Swap Null on REAL CR9114 H1 cliff (N={N})] "
        f"Latent-IF dd hits={int(np.sum(r_ex_dd['p_fwer']<=0.05))}/120 (min_p={r_ex_dd['min_p_fwer']:.3f}, alpha={r_ex_dd['alpha_hat']:.4f})"
    )

    # 2. REAL-DATA BIOLOGICAL DUAL-TRAIT dd: H1 vs H3!
    # Compare Naive (H3 - H1) vs Continuous Latent-IF dd vs Exact Discordant Binary-Binder dd (H1>6.5 vs H3>6.5)!
    r_h1h3_naive = run_binary_order_k_scan(X, h3 - h1, order=2, stratified_sim=False, n_boot=400, seed=202)
    r_h1h3_dd = run_paired_dd_continuous(X, h1, h3, n_boot=400, seed=202)
    a_bin = (h1 > 6.5).astype(np.int32)
    o_bin = (h3 > 6.5).astype(np.int32)
    r_h1h3_disc = run_discordant_binary_dd(X, a_bin, o_bin, is_aa=False, n_boot=400, seed=202)

    top_dd = [
        {"pair_1based": [int(r_h1h3_dd["pairs"][k][0] + 1), int(r_h1h3_dd["pairs"][k][1] + 1)],
         "T": round(float(r_h1h3_dd["t_obs"][k]), 2), "p_fwer": round(float(r_h1h3_dd["p_fwer"][k]), 4)}
        for k in np.argsort(-r_h1h3_dd["t_obs"])[:10]
    ]
    top_disc = [
        {"pair_1based": [int(r_h1h3_disc["pairs"][k][0] + 1), int(r_h1h3_disc["pairs"][k][1] + 1)],
         "T": round(float(r_h1h3_disc["t_obs"][k]), 2), "p_fwer": round(float(r_h1h3_disc["p_fwer"][k]), 4)}
        for k in np.argsort(-r_h1h3_disc["t_obs"])[:10]
    ]
    print(
        f"  [Biological H1 vs H3 dd] Naive (H3-H1) hits={int(np.sum(r_h1h3_naive['p_fwer']<=0.05))}/120 | "
        f"Latent-IF dd hits={int(np.sum(r_h1h3_dd['p_fwer']<=0.05))}/120 (alpha={r_h1h3_dd['alpha_hat']:.3f}) | "
        f"Discordant Binary-Binder dd (n_disc={r_h1h3_disc['n_discordant']}) hits={r_h1h3_disc['n_sig_005']}/120"
    )
    print("    Top 6 Latent-IF dd (H1 vs H3, 1-based pos):", top_dd[:6])
    print("    Top 6 Discordant Binary dd (H1>6.5 vs H3>6.5):", top_disc[:6])

    # 3. Single-trait H1 Sequential k=2 -> k=3 scan on DEV (checking genuine higher-order epistasis!)
    Xs = 2.0 * X.astype(np.float64) - 1.0
    Z12 = np.column_stack([Xs] + [Xs[:, i] * Xs[:, j] for i, j in combinations(range(L), 2)])
    oof2_h1 = fit_oof_generic_sim(Z12, h1, n_folds=5, ridge_init=5.0, seed=303)
    r_h1_k3 = run_binary_order_k_scan(X, h1, order=3, Z_nuis=Z12, stratified_sim=True, n_boot=400, seed=303, oof_precomputed=oof2_h1)
    # Compare against phi^(1)-only oracle-fail!
    r_h1_k3_bad = run_binary_order_k_scan(X, h1, order=3, Z_nuis=Xs, stratified_sim=True, n_boot=400, seed=303)
    top_k3 = [
        {"triad_1based": [int(x + 1) for x in r_h1_k3["tuples"][k]],
         "T": round(float(r_h1_k3["t_obs"][k]), 2), "p_fwer": round(float(r_h1_k3["p_fwer"][k]), 4)}
        for k in np.argsort(-r_h1_k3["t_obs"])[:10]
    ]
    print(
        f"  [H1 k=3 Epistasis] phi^(1)-only hits={int(np.sum(r_h1_k3_bad['p_fwer']<=0.05))}/560 | "
        f"Sequential phi^(2) hits={int(np.sum(r_h1_k3['p_fwer']<=0.05))}/560"
    )
    print("    Top 6 Sequential H1 k=3 triads (1-based):", top_k3[:6])

    return {
        "n_dev": N,
        "n_vault_skipped": d["n_vault_skipped"],
        "above_floor_frac": {
            "H1": float(np.mean(h1 > 6.01)),
            "H3": float(np.mean(h3 > 6.01)),
            "FluB": float(np.mean(flub > 6.01)),
        },
        "replicate_null_H1a_vs_H1b": {
            "raw_rep_batch_r2_z12": r2_rep_batch,
            "naive_hits": int(np.sum(r_rep_naive["p_fwer"] <= 0.05)),
            "naive_min_p": float(r_rep_naive["min_p_fwer"]),
            "dd_hits": int(np.sum(r_rep_dd["p_fwer"] <= 0.05)),
            "dd_min_p": float(r_rep_dd["min_p_fwer"]),
            "dd_alpha_hat": float(r_rep_dd["alpha_hat"]),
            "exchangeable_swap_dd_hits": int(np.sum(r_ex_dd["p_fwer"] <= 0.05)),
            "exchangeable_swap_dd_min_p": float(r_ex_dd["min_p_fwer"]),
            "exchangeable_swap_dd_alpha": float(r_ex_dd["alpha_hat"]),
        },
        "biological_H1_vs_H3": {
            "naive_hits": int(np.sum(r_h1h3_naive["p_fwer"] <= 0.05)),
            "latent_if_dd_hits": int(np.sum(r_h1h3_dd["p_fwer"] <= 0.05)),
            "latent_if_alpha_hat": float(r_h1h3_dd["alpha_hat"]),
            "top_latent_if_dd": top_dd,
            "discordant_binary_n": r_h1h3_disc["n_discordant"],
            "discordant_binary_hits": r_h1h3_disc["n_sig_005"],
            "top_discordant_binary": top_disc,
        },
        "single_trait_H1_k3": {
            "phi1_only_hits": int(np.sum(r_h1_k3_bad["p_fwer"] <= 0.05)),
            "seq_phi2_hits": int(np.sum(r_h1_k3["p_fwer"] <= 0.05)),
            "top_seq_k3": top_k3,
        },
        "elapsed_sec": time.time() - t0,
    }


# =============================================================================
# 2. Makowski Emibetuzumab (6^8) DEV Loader & Analysis
# =============================================================================

def load_emibetuzumab_dev(path: Path) -> Dict:
    """Load strictly DEV split (bucket in {0, 1}) of Makowski Emibetuzumab (ANT vs OVA)."""
    seqs_all = []
    ant_all = []
    ova_all = []
    n_total = 0
    n_vault_skipped = 0

    with path.open("rt", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            n_total += 1
            seq = row["VH Sequence"].strip()
            # FIRST-LINE VAULT EXCLUSION GUARD (SPLIT_PROTOCOL.md)
            if split_bucket("weft_protdd_emi_v1", seq) >= 2:
                n_vault_skipped += 1
                continue
            try:
                ant = int(float(row["ANT Binding"]))
                ova = int(float(row["OVA Binding"]))
            except (ValueError, KeyError):
                continue
            seqs_all.append(seq)
            ant_all.append(ant)
            ova_all.append(ova)

    # Identify the true combinatorial library CDR positions (MAF > 0.05, excluding sporadic PCR singletons!)
    L_full = len(seqs_all[0])
    all_var = [p for p in range(L_full) if len({s[p] for s in seqs_all}) > 1]
    var_pos = []
    for p in all_var:
        col = [AA_TO_IDX[s[p]] for s in seqs_all]
        cnts = np.bincount(col, minlength=20)
        maf = 1.0 - float(cnts.max()) / len(col)
        if maf > 0.05:
            var_pos.append(p)
    X = np.array([[AA_TO_IDX[s[p]] for p in var_pos] for s in seqs_all], dtype=np.int32)
    ant_arr = np.array(ant_all, dtype=np.int32)
    ova_arr = np.array(ova_all, dtype=np.int32)
    alphabets = [sorted({s[p] for s in seqs_all}) for p in var_pos]
    return {
        "X": X,
        "var_pos_0based": var_pos,
        "alphabets": alphabets,
        "ant": ant_arr,
        "ova": ova_arr,
        "n_total_rows": n_total,
        "n_vault_skipped": n_vault_skipped,
    }


def run_emibetuzumab_smoke() -> Dict:
    print("\n=== Part B: Makowski Emibetuzumab (6^8 ANT vs OVA) Real DEV Smoke ===")
    t0 = time.time()
    d = load_emibetuzumab_dev(DATA_DIR / "emi_binding.csv")
    X, ant, ova = d["X"], d["ant"], d["ova"]
    N, L = X.shape
    ct = {
        "A0_O0": int(np.sum((ant == 0) & (ova == 0))),
        "A1_O0_Pareto": int(np.sum((ant == 1) & (ova == 0))),
        "A0_O1_Poly": int(np.sum((ant == 0) & (ova == 1))),
        "A1_O1_Both": int(np.sum((ant == 1) & (ova == 1))),
    }
    print(
        f"  Loaded Emibetuzumab DEV: N={N} (vault skipped={d['n_vault_skipped']}/{d['n_total_rows']}), "
        f"L_var={L} positions={d['var_pos_0based']} | 2x2 counts={ct}"
    )

    # 1. Exact Discordant Conditional-Logistic Biophysical Harmonic + B^perp SKAT dd!
    res_dd = run_discordant_binary_dd(X, ant, ova, is_aa=True, n_boot=500, seed=404)
    # 2. Label-permuted null check on discordant set (20 reps) to verify FWER <= 0.05 on real sequences!
    disc = (ant + ova) == 1
    Xd = X[disc]
    yd = ant[disc]
    null_harm_fp = 0
    null_skat_fp = 0
    for r in range(20):
        rng = np.random.default_rng(5000 + r)
        yp = rng.permutation(yd)
        a_p = yp
        o_p = 1 - yp
        rn = run_discordant_binary_dd(Xd, a_p, o_p, is_aa=True, n_boot=300, seed=5000 + r)
        if rn["n_sig_harm_005"] > 0: null_harm_fp += 1
        if rn["n_sig_skat_005"] > 0: null_skat_fp += 1

    # 3. Also test Single-Trait ANT and Single-Trait OVA (to see which pairs are shared vs Pareto-decoupling!)
    # Run single-trait logistic Harmonic + SKAT via discordant helper by setting a_bin=ant, o_bin=1-ant!
    res_ant = run_discordant_binary_dd(X, ant, 1 - ant, is_aa=True, n_boot=500, seed=405)
    res_ova = run_discordant_binary_dd(X, ova, 1 - ova, is_aa=True, n_boot=500, seed=406)

    vp = d["var_pos_0based"]
    top_harm = [
        {"vh_pos_1based": [vp[res_dd["pairs"][k][0]] + 1, vp[res_dd["pairs"][k][1]] + 1],
         "var_idx": list(res_dd["pairs"][k]),
         "T_harm": round(float(res_dd["t_harm"][k]), 2), "p_harm": round(float(res_dd["p_harm"][k]), 4),
         "T_skat": round(float(res_dd["t_skat"][k]), 2), "p_skat": round(float(res_dd["p_skat"][k]), 4)}
        for k in np.argsort(-res_dd["t_harm"])[:8]
    ]
    top_skat = [
        {"vh_pos_1based": [vp[res_dd["pairs"][k][0]] + 1, vp[res_dd["pairs"][k][1]] + 1],
         "var_idx": list(res_dd["pairs"][k]),
         "T_skat": round(float(res_dd["t_skat"][k]), 2), "p_skat": round(float(res_dd["p_skat"][k]), 4),
         "T_harm": round(float(res_dd["t_harm"][k]), 2), "p_harm": round(float(res_dd["p_harm"][k]), 4)}
        for k in np.argsort(-res_dd["t_skat"])[:8]
    ]
    print(
        f"  [Emibetuzumab Discordant dd (n_disc={res_dd['n_discordant']})] "
        f"Harmonic hits={res_dd['n_sig_harm_005']}/{len(res_dd['pairs'])}, "
        f"B^perp SKAT hits={res_dd['n_sig_skat_005']}/{len(res_dd['pairs'])} | "
        f"Single-trait ANT(H/S)={res_ant['n_sig_harm_005']}/{res_ant['n_sig_skat_005']}, "
        f"OVA(H/S)={res_ova['n_sig_harm_005']}/{res_ova['n_sig_skat_005']}"
    )
    print(f"  [Real-Seq Permuted Null (20 reps)] Harmonic FWER={null_harm_fp/20:.2f}, B^perp SKAT FWER={null_skat_fp/20:.2f}")
    print("    Top 5 Pareto-Decoupling Harmonic pairs (1-based VH pos):", top_harm[:5])
    print("    Top 5 Pareto-Decoupling B^perp SKAT pairs (1-based VH pos):", top_skat[:5])

    return {
        "n_dev": N,
        "n_vault_skipped": d["n_vault_skipped"],
        "n_var_pos": L,
        "var_pos_1based": [p + 1 for p in vp],
        "alphabets": d["alphabets"],
        "contingency_2x2": ct,
        "discordant_dd": {
            "n_discordant": res_dd["n_discordant"],
            "n_sig_harm_005": res_dd["n_sig_harm_005"],
            "n_sig_skat_005": res_dd["n_sig_skat_005"],
            "top_harm": top_harm,
            "top_skat": top_skat,
        },
        "single_trait": {
            "ANT_harm_hits": res_ant["n_sig_harm_005"],
            "ANT_skat_hits": res_ant["n_sig_skat_005"],
            "OVA_harm_hits": res_ova["n_sig_harm_005"],
            "OVA_skat_hits": res_ova["n_sig_skat_005"],
        },
        "permuted_null_20reps": {
            "harm_fwer": null_harm_fp / 20.0,
            "harm_fwer_ci95": rate_with_ci(null_harm_fp, 20),
            "skat_fwer": null_skat_fp / 20.0,
            "skat_fwer_ci95": rate_with_ci(null_skat_fp, 20),
        },
        "elapsed_sec": time.time() - t0,
    }


def main() -> None:
    res = {
        "metadata": get_run_metadata("run_v01_real_smoke.py", {"n_perm_emi": 20}),
        "cr9114_dev": run_cr9114_smoke(),
        "emibetuzumab_dev": run_emibetuzumab_smoke(),
    }
    out_path = RESULTS_DIR / "v01_real_dev_smoke.json"
    out_path.write_text(json.dumps(res, indent=2))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
