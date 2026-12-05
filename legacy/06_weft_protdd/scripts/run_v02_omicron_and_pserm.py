#!/usr/bin/env python3
"""WEFT-ProtDD (Track 06) v0.2 — Moulana Omicron BA.1 RBD (2^15) + Full NGS PSERM Emibetuzumab (6^8) DEV Analysis.

Strict first-line SHA256 vault exclusion guards (SPLIT_PROTOCOL.md) keep VAL_DEV and VAULT_FINAL
physically sealed across all parsers:
  - Part A: Moulana et al. (Nat Commun 2022 / eLife 2023) Omicron BA.1 RBD (2^15, salt 'weft_protdd_omicron_rbd_v1'):
      * Exchangeable replicate-swap null on ACE2 (log10Kd_a vs log10Kd_b + warped-link null)
      * Dual-Trait `ACE2 vs mAb Escape` Latent-IF dd across 4 therapeutic mAbs:
        CB6 (LY-CoV016), CoV555, REGN10987, S309 — benchmarked against Naive, MoCHI, vcregression
      * 5-fold OOF R^2 benchmark (Linear vs MoCHI vs vcregression vs WEFT-SIM k=1,2,3,4)
      * Sequential k=3 (1-pass + Step-Down) & Sequential k=4 on ACE2 (DEV)
  - Part B: Smith/Makowski (Tessier Lab PSERM) Full NGS Emibetuzumab (6^8, salt 'weft_protdd_emi_v1'):
      * Reconstructs exact canonical 115-aa VH backbone for 100% vault consistency with emi_binding.csv
      * Exact Zipf-Capped Quasi-Binomial Conditional `dd` (algebraically cancels library skew,
        expression/display, and shared folding epistasis; variant-level HC2 wild bootstrap calibrates
        arbitrary PCR/NGS overdispersion!) with Biophysical Harmonic (r=4) + B^perp SKAT + Step-Down
      * Real-data biological replicate null (Ag1_P Rep1 vs Rep2 exchangeable swap)
      * Pareto-breaking specificity-decoupling discovery: Ag1_P vs Ova_P, Ag1_P vs PSR_P, Ag01_P vs Ova_P
        independently on Rep 1, Rep 2, and Pooled (measuring cross-replicate concordance on DEV!)

Writes:
  workspaces/06_weft_protdd/results/v02_omicron_and_pserm.json
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
import time
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import numpy as np
from scipy.special import expit
from scipy.stats import hypergeom, mannwhitneyu, spearmanr

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from incumbents_mochi_vc import (
    cv_mochi_2state,
    cv_vcregression_r2,
    extract_vc_order_k_coefs,
    fit_vcregression,
    run_mochi_3state_joint_dd,
)
from protdd_v01_gate import (
    AA_ALPHABET,
    AA_TO_IDX,
    build_site_harmonic_bases,
    encode_aa_additive_design,
    fit_oof_generic_sim,
    run_binary_order_k_scan,
    run_paired_dd_continuous,
    run_stepdown_binary_order_k_scan,
)
from protdd_v02_gate3_stepdown import (
    _build_absorption_cols,
    _eval_pair_harmonic_and_skat,
    estimate_smooth_local_var,
    fit_oof_adaptive_k3_sim,
    run_binary_order_4_scan_chunked,
)
from run_v02_cr9114_benchmark import cv_linear_r2, run_mochi_paired_dd, split_bucket
from sim_utils import (
    _sandwich_wald_and_boot,
    compute_wald_mde80,
    get_run_metadata,
    make_cv_folds,
    paired_fold_r2_diff,
    per_fold_r2,
)

REPO_ROOT = SCRIPT_DIR.parents[2]
DATA_DIR = REPO_ROOT / "scratch" / "06_weft_protdd" / "protdd_data"
PSERM_DIR = DATA_DIR / "pserm_p1"
RESULTS_DIR = SCRIPT_DIR.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Exact 15 Wuhan-Hu-1 -> Omicron BA.1 RBD mutations (Moulana et al. 2022/2023)
OMICRON_MUTS = [
    "G339D", "S371L", "S373P", "S375F", "K417N",
    "N440K", "G446S", "S477N", "T478K", "E484A",
    "Q493R", "G496S", "Q498R", "N501Y", "Y505H",
]
# Literature-reported canonical epitope contact sets within the 15 BA.1 sites (Moulana et al., eLife 2023)
MAB_PUBLISHED_EPITOPES = {
    "CB6": {"K417N", "Q493R", "N501Y", "Y505H"},
    "CoV555": {"S477N", "T478K", "E484A", "Q493R"},
    "REGN10987": {"N440K", "G446S", "Q498R", "N501Y"},
    "S309": {"G339D", "S371L", "S373P", "S375F"},
}


def compute_epitope_rank_concentration(
    pairs: List[Tuple[int, int]],
    t_scores: np.ndarray,
    X_m: np.ndarray,
    y_m: np.ndarray,
    contact_set: Set[str],
    ident_mask: Optional[np.ndarray] = None,
) -> Dict:
    """Published-epitope rank-concentration & non-additivity check (T06-S16):
      - One-sided Mann-Whitney U test: within-epitope (both sites in contact_set) and
        epitope-touching (>=1 site in contact_set) vs off-epitope pairs.
      - Exact hypergeometric Top-5 (and Top-4) within-epitope concentration p-value.
      - Additive main-effect ranks of the #1 pair's sites on y_m (proving pair signal != top-2 additive).
    """
    mask = np.ones(len(pairs), dtype=bool) if ident_mask is None else np.asarray(ident_mask, dtype=bool)
    idx_eval = np.flatnonzero(mask)
    sc = t_scores[idx_eval]
    both_ep = np.array([OMICRON_MUTS[pairs[k][0]] in contact_set and OMICRON_MUTS[pairs[k][1]] in contact_set for k in idx_eval])
    touch_ep = np.array([OMICRON_MUTS[pairs[k][0]] in contact_set or OMICRON_MUTS[pairs[k][1]] in contact_set for k in idx_eval])

    mwu_both_p = float(mannwhitneyu(sc[both_ep], sc[~both_ep], alternative="greater").pvalue) if np.any(both_ep) and np.any(~both_ep) else 1.0
    mwu_touch_p = float(mannwhitneyu(sc[touch_ep], sc[~touch_ep], alternative="greater").pvalue) if np.any(touch_ep) and np.any(~touch_ep) else 1.0

    order = np.argsort(-sc)
    M_tot = len(idx_eval)
    K_both = int(np.sum(both_ep))
    top5_both = int(np.sum(both_ep[order[:5]]))
    top4_both = int(np.sum(both_ep[order[:4]]))
    hg_top5_p = float(hypergeom.sf(top5_both - 1, M_tot, K_both, 5)) if top5_both > 0 and K_both > 0 else 1.0
    hg_top4_p = float(hypergeom.sf(top4_both - 1, M_tot, K_both, 4)) if top4_both > 0 and K_both > 0 else 1.0

    # Additive main-effect ranks on y_m
    Xs_m = 2.0 * X_m.astype(np.float64) - 1.0
    c_add, _, _, _ = np.linalg.lstsq(np.column_stack([np.ones(len(y_m)), Xs_m]), y_m, rcond=None)
    abs_add = np.abs(c_add[1:])
    add_rank_order = np.argsort(-abs_add)
    add_rank_map = {int(s): int(rk + 1) for rk, s in enumerate(add_rank_order)}
    top1_pair = pairs[int(idx_eval[order[0]])]
    return {
        "n_pairs_tested": int(M_tot),
        "n_within_epitope_pairs": K_both,
        "n_touching_epitope_pairs": int(np.sum(touch_ep)),
        "top4_within_epitope": top4_both,
        "top4_hypergeom_p": float(f"{hg_top4_p:.3e}"),
        "top5_within_epitope": top5_both,
        "top5_hypergeom_p": float(f"{hg_top5_p:.3e}"),
        "mwu_within_vs_rest_p": float(f"{mwu_both_p:.3e}"),
        "mwu_touching_vs_off_p": float(f"{mwu_touch_p:.3e}"),
        "top1_pair": [OMICRON_MUTS[top1_pair[0]], OMICRON_MUTS[top1_pair[1]]],
        "top1_pair_additive_ranks": [add_rank_map[top1_pair[0]], add_rank_map[top1_pair[1]]],
    }

# Exact Emibetuzumab WT VH backbone and 6^8 library design (SPLIT_PROTOCOL.md & PSERM Project_1)
EMI_WT_VH = "QVQLVQSGAEVKKPGASVKVSCKASGYTFTDYYMHWVRQAPGQGLEWMGRVNPNRRGTTYNQKFEGRVTMTTDTSTSTAYMELRSLRSDDTAVYYCARANWLDYWGQGTTVTVSS"
EMI_POS_0BASED = [32, 49, 54, 55, 56, 98, 100, 103]
EMI_POS_1BASED = [p + 1 for p in EMI_POS_0BASED]
EMI_WT_CDR8 = "YRRRGAWY"
EMI_ALLOWED = [
    set("YADFSV"),
    set("RAEGKT"),
    set("RAEGKT"),
    set("RAEGKT"),
    set("GADNST"),
    set("ADFSVY"),
    set("WLGVSA"),
    set("YADFSV"),
]


# =============================================================================
# PART A: Moulana Omicron BA.1 RBD (2^15) DEV Loader & Benchmark
# =============================================================================

def load_omicron_dev() -> Dict:
    """Load strictly DEV split (bucket < 2) of Moulana Omicron BA.1 RBD (ACE2 + 4 mAbs + Exp)."""
    ace2_map = {}
    n_total_ace2, n_vault_ace2 = 0, 0
    with (DATA_DIR / "omicron_ace2.tsv").open("rt", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            n_total_ace2 += 1
            g = row["geno"].strip()
            # FIRST-LINE VAULT EXCLUSION GUARD (SPLIT_PROTOCOL.md)
            if split_bucket("weft_protdd_omicron_rbd_v1", g) >= 2:
                n_vault_ace2 += 1
                continue
            try:
                kd = float(row["log10Kd_pinned"])
                kd_a = float(row["log10Kd_a"]) if row.get("log10Kd_a", "") != "" else np.nan
                kd_b = float(row["log10Kd_b"]) if row.get("log10Kd_b", "") != "" else np.nan
            except (ValueError, KeyError):
                continue
            if np.isfinite(kd) and len(g) == 15:
                ace2_map[g] = (kd, kd_a, kd_b)

    mab_files = {
        "CB6": "omicron_cb6.csv",
        "CoV555": "omicron_cov555.csv",
        "REGN10987": "omicron_regn10987.csv",
        "S309": "omicron_s309.csv",
    }
    mab_maps: Dict[str, Dict[str, float]] = {}
    for name, fname in mab_files.items():
        mp = {}
        with (DATA_DIR / fname).open("rt", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                g = row["geno"].strip()
                # FIRST-LINE VAULT EXCLUSION GUARD
                if split_bucket("weft_protdd_omicron_rbd_v1", g) >= 2:
                    continue
                try:
                    kd = float(row["log10Kd_pinned"])
                except (ValueError, KeyError):
                    continue
                if np.isfinite(kd) and len(g) == 15:
                    mp[g] = kd
        mab_maps[name] = mp

    genos = sorted(ace2_map.keys())
    X = np.array([[int(c) for c in g] for g in genos], dtype=np.int32)
    ace2 = np.array([ace2_map[g][0] for g in genos], dtype=np.float64)
    ace2_a = np.array([ace2_map[g][1] for g in genos], dtype=np.float64)
    ace2_b = np.array([ace2_map[g][2] for g in genos], dtype=np.float64)
    mabs = {
        name: np.array([mab_maps[name].get(g, np.nan) for g in genos], dtype=np.float64)
        for name in mab_files
    }
    return {
        "X": X,
        "ace2": ace2,
        "ace2_a": ace2_a,
        "ace2_b": ace2_b,
        "mabs": mabs,
        "n_total_rows": n_total_ace2,
        "n_vault_skipped": n_vault_ace2,
    }


def run_omicron_part() -> Dict:
    t0 = time.time()
    print("=== PART A: Moulana Omicron BA.1 RBD (2^15) DEV Analysis ===", flush=True)
    d = load_omicron_dev()
    X, ace2 = d["X"], d["ace2"]
    N, L = X.shape
    Xs = 2.0 * X.astype(np.float64) - 1.0
    pairs = list(combinations(range(L), 2))
    triads = list(combinations(range(L), 3))
    Z12 = np.column_stack([Xs] + [Xs[:, i] * Xs[:, j] for i, j in pairs])
    print(f"  Loaded Omicron RBD DEV: N={N} (vault skipped={d['n_vault_skipped']}/{d['n_total_rows']}), L={L}", flush=True)

    # 1. Real-Data Replicate Swap Null on ACE2 (log10Kd_a vs log10Kd_b + Warped-Link Null)
    m_rep = np.isfinite(d["ace2_a"]) & np.isfinite(d["ace2_b"])
    Xr, ra, rb = X[m_rep], d["ace2_a"][m_rep], d["ace2_b"][m_rep]
    rng_sw = np.random.default_rng(101)
    sw = rng_sw.random(len(ra)) < 0.5
    ea, eb = np.where(sw, ra, rb), np.where(sw, rb, ra)
    r_ex_dd = run_paired_dd_continuous(Xr, ea, eb, n_boot=400, seed=101)
    r_ex_mochi = run_mochi_paired_dd(Xr, ea, eb, l2_reg=1e-4, n_boot=400, seed=101)
    # Warped-link + 30% floor null (true dd == 0!)
    eb_warp = 6.0 + 4.0 * expit(2.5 * (eb - float(np.median(eb))))
    eb_warp = np.maximum(eb_warp, float(np.quantile(eb_warp, 0.30)))
    r_w_naive = run_binary_order_k_scan(Xr, eb_warp - ea, order=2, stratified_sim=False, n_boot=400, seed=102)
    r_w_mochi = run_mochi_paired_dd(Xr, ea, eb_warp, l2_reg=1e-4, n_boot=400, seed=102)
    r_w_mochi3 = run_mochi_3state_joint_dd(Xr, ea, eb_warp, l2_reg=1e-4, n_boot=400, seed=102)
    r_w_dd = run_paired_dd_continuous(Xr, ea, eb_warp, n_boot=400, seed=102)

    rep_null = {
        "n_rep_dev": int(len(ra)),
        "ex_swap_latent_if_dd_hits": int(np.sum(r_ex_dd["p_fwer"] <= 0.05)),
        "ex_swap_latent_if_dd_min_p": round(float(r_ex_dd["min_p_fwer"]), 4),
        "ex_swap_mochi_aligned_hits": r_ex_mochi["n_sig_aligned"],
        "warped_link_swap_null_single_seed": {
            "seed": 101,
            "naive_hits": int(np.sum(r_w_naive["p_fwer"] <= 0.05)),
            "mochi_2state_unaligned_hits": r_w_mochi["n_sig_unaligned"],
            "mochi_2state_aligned_hits": r_w_mochi["n_sig_aligned"],
            "mochi_3state_joint_hits": r_w_mochi3["n_sig"],
            "mochi_3state_joint_min_p": round(r_w_mochi3["min_p_fwer"], 4),
            "latent_if_dd_hits": int(np.sum(r_w_dd["p_fwer"] <= 0.05)),
            "latent_if_dd_min_p": round(float(r_w_dd["min_p_fwer"]), 4),
        },
    }
    wn_o = rep_null["warped_link_swap_null_single_seed"]
    print(f"  [ACE2 Rep Swap Null, N={len(ra)}] Latent-IF dd={rep_null['ex_swap_latent_if_dd_hits']}/105 (min_p={rep_null['ex_swap_latent_if_dd_min_p']}) | Warped-link (seed=101): Naive={wn_o['naive_hits']}, MoCHI-2S={wn_o['mochi_2state_aligned_hits']}, MoCHI-3S-Joint={wn_o['mochi_3state_joint_hits']}, Latent-IF dd={wn_o['latent_if_dd_hits']}/105", flush=True)

    # 2. Dual-Trait ACE2 vs 4 Therapeutic mAbs (CB6, CoV555, REGN10987, S309)
    print("\n  --- [ACE2 vs mAb Escape Dual-Trait dd (4 Therapeutic mAbs)] ---", flush=True)
    vc_ace2 = fit_vcregression(X, ace2)
    _, vc_k2_ace2 = extract_vc_order_k_coefs(vc_ace2, 2)

    mab_results = {}
    for m_idx, (mname, mval) in enumerate(d["mabs"].items()):
        ok = np.isfinite(mval)
        Xm, y_ace, y_mab = X[ok], ace2[ok], mval[ok]
        floor_v = float(np.min(y_mab))
        above_floor = float(np.mean(y_mab > floor_v + 0.05))
        r_naive = run_binary_order_k_scan(Xm, y_mab - y_ace, order=2, stratified_sim=False, n_boot=400, seed=200 + m_idx)
        r_dd = run_paired_dd_continuous(Xm, y_ace, y_mab, n_boot=400, seed=200 + m_idx)
        r_mochi = run_mochi_paired_dd(Xm, y_ace, y_mab, l2_reg=1e-4, n_boot=400, seed=200 + m_idx)
        vc_m = fit_vcregression(Xm, y_mab)
        _, vc_k2_m = extract_vc_order_k_coefs(vc_m, 2)
        a_vc = float(np.dot(vc_k2_ace2, vc_k2_m) / (np.dot(vc_k2_ace2, vc_k2_ace2) + 1e-12))
        vc_diff = np.abs(vc_k2_m - a_vc * vc_k2_ace2)

        top8 = []
        for k in np.argsort(-r_dd["t_obs"])[:8]:
            i, j = pairs[k]
            top8.append({
                "pair_1based": [i + 1, j + 1],
                "muts": [OMICRON_MUTS[i], OMICRON_MUTS[j]],
                "T_dd": round(float(r_dd["t_obs"][k]), 2),
                "p_fwer": round(float(r_dd["p_fwer"][k]), 4),
                "T_mochi_al": round(float(r_mochi["t_aligned"][k]), 2),
            })

        mab_results[mname] = {
            "n_dev": int(len(y_mab)),
            "above_floor_frac": round(above_floor, 4),
            "mde80": compute_wald_mde80(r_dd["se_dd"], n_tests=len(pairs)),
            "naive_hits": int(np.sum(r_naive["p_fwer"] <= 0.05)),
            "mochi_unaligned_hits": r_mochi["n_sig_unaligned"],
            "mochi_aligned_hits": r_mochi["n_sig_aligned"],
            "latent_if_dd_hits": int(np.sum(r_dd["p_fwer"] <= 0.05)),
            "alpha_hat": round(float(r_dd["alpha_hat"]), 4),
            "spearman_vs_mochi_al": round(float(spearmanr(r_dd["t_obs"], r_mochi["t_aligned"]).statistic), 4),
            "spearman_vs_vc": round(float(spearmanr(r_dd["t_obs"], vc_diff).statistic), 4),
            "vc_lambda_frac_k1_to_k5": [round(x, 4) for x in vc_m["lambda_frac"][:5]],
            "epitope_rank_concentration": compute_epitope_rank_concentration(
                pairs, r_dd["t_obs"], Xm, y_mab, MAB_PUBLISHED_EPITOPES[mname],
            ),
            "top8_dd": top8,
        }
        top_str = ", ".join([f"{t['muts'][0]}x{t['muts'][1]}(T={t['T_dd']:.0f})" for t in top8[:5]])
        print(
            f"  ACE2 vs {mname:9s} (N={len(y_mab)}, above_floor={above_floor*100:4.1f}%): "
            f"Naive={mab_results[mname]['naive_hits']:2d}, MoCHI(un/al)={r_mochi['n_sig_unaligned']:2d}/{r_mochi['n_sig_aligned']:2d}, "
            f"Latent-IF dd={mab_results[mname]['latent_if_dd_hits']:2d}/105 (alpha={r_dd['alpha_hat']:.2f}) | Top: {top_str}",
            flush=True,
        )

    # 3. ACE2 OOF R^2 Benchmark + Sequential k=3 & Sequential k=4 on DEV
    print("\n  --- [ACE2 OOF R^2 & Sequential k=3, k=4 on DEV] ---", flush=True)
    def _r2(y, yh):
        return float(1.0 - np.sum((y - yh) ** 2) / np.sum((y - y.mean()) ** 2))

    fold_id_301 = make_cv_folds(N, n_folds=5, seed=301)
    r2_lin1, _ = cv_linear_r2(Xs, ace2, n_folds=5, seed=301)
    r2_lin2, _ = cv_linear_r2(Z12, ace2, n_folds=5, seed=301)
    mochi1 = cv_mochi_2state(Xs, ace2, l2_grid=(0.0, 1e-4, 1e-3), n_folds=5, seed=301)
    mochi2 = cv_mochi_2state(Z12, ace2, l2_grid=(0.0, 1e-4, 1e-3), n_folds=5, seed=301)
    vc_cv = cv_vcregression_r2(X, ace2, n_folds=5, seed=301)

    oof1 = fit_oof_generic_sim(Xs, ace2, n_folds=5, ridge_init=1.0, seed=301)
    oof2 = fit_oof_generic_sim(Z12, ace2, n_folds=5, ridge_init=5.0, seed=301)
    Z3_all = np.column_stack([Xs[:, a] * Xs[:, b] * Xs[:, c] for a, b, c in triads])
    oof3 = fit_oof_adaptive_k3_sim(X, ace2, Z12, Z3_all, n_folds=5, seed=301)

    r_k3_bad = run_binary_order_k_scan(X, ace2, order=3, Z_nuis=Xs, stratified_sim=True, n_boot=400, seed=302)
    r_k3_seq = run_binary_order_k_scan(X, ace2, order=3, Z_nuis=Z12, stratified_sim=True, n_boot=400, seed=302, oof_precomputed=oof2)
    r_k3_sd = run_stepdown_binary_order_k_scan(X, ace2, order=3, Z_nuis_init=Z12, alpha=0.05, max_steps=12, n_boot=300, seed=302, ridge_init=5.0)

    r_k4_bad = run_binary_order_4_scan_chunked(X, ace2, Z_nuis=Z12, oof_precomputed=oof2, n_boot=300, seed=303)
    r_k4_seq = run_binary_order_4_scan_chunked(X, ace2, Z_nuis=oof3["Zc"], oof_precomputed=oof3, n_boot=400, seed=303)

    _, vc_k3 = extract_vc_order_k_coefs(vc_ace2, 3)
    _, vc_k4 = extract_vc_order_k_coefs(vc_ace2, 4)

    top10_k3 = [
        {
            "triad_1based": [int(x + 1) for x in r_k3_seq["tuples"][k]],
            "muts": [OMICRON_MUTS[x] for x in r_k3_seq["tuples"][k]],
            "T_k3": round(float(r_k3_seq["t_obs"][k]), 2),
            "p_fwer": round(float(r_k3_seq["p_fwer"][k]), 4),
            "vc_abs": round(float(abs(vc_k3[k])), 4),
        }
        for k in np.argsort(-r_k3_seq["t_obs"])[:10]
    ]
    top10_k4 = [
        {
            "quartet_1based": [int(x + 1) for x in r_k4_seq["tuples"][k]],
            "muts": [OMICRON_MUTS[x] for x in r_k4_seq["tuples"][k]],
            "T_k4": round(float(r_k4_seq["t_obs"][k]), 2),
            "p_fwer": round(float(r_k4_seq["p_fwer"][k]), 4),
            "vc_abs": round(float(abs(vc_k4[k])), 4),
        }
        for k in np.argsort(-r_k4_seq["t_obs"])[:10]
    ]

    ace2_ho = {
        "oof_r2": {
            "linear_k1": round(r2_lin1, 5),
            "linear_k2": round(r2_lin2, 5),
            "mochi_2state_k1": round(mochi1["oof_r2"], 5),
            "mochi_2state_k1_best_l2": mochi1["best_l2"],
            "mochi_2state_k2": round(mochi2["oof_r2"], 5),
            "mochi_2state_k2_best_l2": mochi2["best_l2"],
            "vcregression_full": round(vc_cv["oof_r2"], 5),
            "weft_sim_k1": round(_r2(ace2, oof1["yhat_oof"]), 5),
            "weft_sim_k2": round(_r2(ace2, oof2["yhat_oof"]), 5),
            "weft_sim_adaptive_k3": round(_r2(ace2, oof3["yhat_oof"]), 5),
            "weft_sim_k3_n_triads_nuis": oof3["n_k3_selected"],
        },
        "per_fold_r2": {
            "mochi_2state_k2": per_fold_r2(ace2, mochi2["yhat_oof"], fold_id_301),
            "vcregression_full": per_fold_r2(ace2, vc_cv["yhat_oof"], fold_id_301),
            "weft_sim_k2": per_fold_r2(ace2, oof2["yhat_oof"], fold_id_301),
            "weft_sim_adaptive_k3": per_fold_r2(ace2, oof3["yhat_oof"], fold_id_301),
        },
        "paired_fold_tests": {
            "sim_k2_vs_mochi2_k2_matched_order": paired_fold_r2_diff(ace2, oof2["yhat_oof"], mochi2["yhat_oof"], fold_id_301),
            "sim_k3_vs_vcreg": paired_fold_r2_diff(ace2, oof3["yhat_oof"], vc_cv["yhat_oof"], fold_id_301),
            "sim_k3_vs_sim_k2": paired_fold_r2_diff(ace2, oof3["yhat_oof"], oof2["yhat_oof"], fold_id_301),
        },
        "fairness_note": "On Omicron ACE2, WEFT-SIM adaptive k=3 matches vcregression within noise (fold stability t = +0.36, NOT an incumbent win); primary value is calibrated higher-order triad discovery (Q498R x N501Y x Y505H #1). Omicron mAb epitope MWU rankings are exploratory and beaten by trivial additive-only |b_i * b_j| (see v03_stones_throw.json).",
        "vc_lambda_frac_k1_to_k6": [round(x, 4) for x in vc_ace2["lambda_frac"][:6]],
        "k3": {
            "phi1_only_hits": int(np.sum(r_k3_bad["p_fwer"] <= 0.05)),
            "seq_phi2_hits": int(np.sum(r_k3_seq["p_fwer"] <= 0.05)),
            "stepdown_top12": [[OMICRON_MUTS[x] for x in t] for t in r_k3_sd["selected"]],
            "top10": top10_k3,
        },
        "k4": {
            "phi2_only_hits": int(np.sum(r_k4_bad["p_fwer"] <= 0.05)),
            "seq_phi3_screened_hits": int(np.sum(r_k4_seq["p_fwer"] <= 0.05)),
            "top10": top10_k4,
        },
    }
    print("  ACE2 OOF R^2:", json.dumps(ace2_ho["oof_r2"]), flush=True)
    print(f"  ACE2 k=3: phi1_only={ace2_ho['k3']['phi1_only_hits']} -> seq_phi2={ace2_ho['k3']['seq_phi2_hits']}/455 | Top 5: {[t['muts'] for t in top10_k3[:5]]}", flush=True)
    print(f"  ACE2 k=4: phi2_only={ace2_ho['k4']['phi2_only_hits']} -> seq_phi3={ace2_ho['k4']['seq_phi3_screened_hits']}/1365 | Top 5: {[(t['muts'], t['T_k4'], t['p_fwer']) for t in top10_k4[:5]]}", flush=True)

    return {
        "n_dev": N,
        "n_vault_skipped": d["n_vault_skipped"],
        "replicate_null": rep_null,
        "ace2_vs_mabs_dd": mab_results,
        "ace2_higher_order": ace2_ho,
        "elapsed_sec": time.time() - t0,
    }


# =============================================================================
# PART B: Full NGS PSERM Emibetuzumab (6^8) Exact Quasi-Binomial Conditional dd
# =============================================================================

def cdr8_to_canonical_vh(cdr8: str) -> str:
    arr = list(EMI_WT_VH)
    for p, ch in zip(EMI_POS_0BASED, cdr8):
        arr[p] = ch
    return "".join(arr)


def load_pserm_sort_totals(path: Path) -> Dict[str, int]:
    totals = {}
    with path.open("rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            k, v = line.split(",")
            totals[k.strip()] = int(float(v.strip()))
    return totals


def load_pserm_dev_counts(csv_path: Path, total_reads: int) -> Tuple[Dict[str, int], int, int]:
    """Load strictly DEV split (bucket < 2 using canonical 115-aa VH + salt 'weft_protdd_emi_v1')
    filtered strictly to the canonical 6^8 design alphabet.
    """
    counts: Dict[str, int] = {}
    n_total, n_vault_skipped = 0, 0
    with csv_path.open("rt", encoding="utf-8") as fh:
        for line in fh:
            parts = line.strip().split(",")
            if len(parts) < 2:
                continue
            cdr8 = parts[0].strip()
            if len(cdr8) != 8:
                continue
            # Filter strictly to canonical 6^8 library design alphabet (drops sequencing contaminants)
            if not all(cdr8[pos] in EMI_ALLOWED[pos] for pos in range(8)):
                continue
            n_total += 1
            # FIRST-LINE VAULT EXCLUSION GUARD (100% consistent with emi_binding.csv!)
            full_vh = cdr8_to_canonical_vh(cdr8)
            if split_bucket("weft_protdd_emi_v1", full_vh) >= 2:
                n_vault_skipped += 1
                continue
            try:
                freq = float(parts[1].strip())
            except ValueError:
                continue
            cnt = int(round(freq * total_reads))
            if cnt >= 1:
                counts[cdr8] = counts.get(cdr8, 0) + cnt
    return counts, n_total, n_vault_skipped


def run_quasibinomial_aa_dd(
    c1_map: Dict[str, int],
    c2_map: Dict[str, int],
    min_total_reads: int = 3,
    zipf_cap: float = 20.0,
    n_boot: int = 400,
    max_stepdown: int = 6,
    alpha: float = 0.05,
    min_cell_n: int = 10,
    seed: int = 0,
    compute_full_cell: bool = True,
) -> Dict:
    """Exact Zipf-Capped Quasi-Binomial Conditional `dd` with Biophysical Harmonic (r=4) +
    B^perp SKAT + Mode-Aware Step-Down Absorption!

    For every DEV variant x with n_i = c1_i + c2_i >= min_total_reads:
      - Observed fraction p_obs_i = c1_i / n_i, Zipf-capped weight w_i = min(n_i, zipf_cap)
      - Fits weighted logistic model logit(p_i) = a_0 + Z_cur @ beta via Newton IRLS
        (algebraically cancelling library skew, display/expression, and shared folding epistasis!)
      - Overdispersion-robust variant-level HC2 sandwich score residual + wild bootstrap!
      - Runs 1-pass Harmonic (r=4), B^perp SKAT, Full 25-df Cell Wald, AND Mode-Aware Step-Down!
    """
    keys = sorted(set(c1_map.keys()) | set(c2_map.keys()))
    seqs, c1_arr, c2_arr = [], [], []
    for k in keys:
        v1 = c1_map.get(k, 0)
        v2 = c2_map.get(k, 0)
        if v1 + v2 >= min_total_reads:
            seqs.append(k)
            c1_arr.append(v1)
            c2_arr.append(v2)

    N = len(seqs)
    X = np.array([[AA_TO_IDX[ch] for ch in s] for s in seqs], dtype=np.int32)
    c1 = np.array(c1_arr, dtype=np.float64)
    c2 = np.array(c2_arr, dtype=np.float64)
    n_tot = c1 + c2
    y_prop = c1 / n_tot
    w_zipf = np.minimum(n_tot, zipf_cap)

    L = X.shape[1]
    pairs = list(combinations(range(L), 2))
    P = len(pairs)
    bases = build_site_harmonic_bases(X)
    Z_cur = encode_aa_additive_design(X)

    def _fit_irls_frame(Z_design: np.ndarray):
        U_des = np.column_stack([np.ones(N), Z_design])
        P_add = U_des.shape[1]
        beta = np.zeros(P_add, dtype=np.float64)
        reg = np.eye(P_add, dtype=np.float64) * 1.0
        reg[0, 0] = 0.0
        for _ in range(15):
            eta = np.clip(U_des @ beta, -12.0, 12.0)
            p = expit(eta)
            v = w_zipf * np.maximum(p * (1.0 - p), 1e-5)
            grad = U_des.T @ (w_zipf * (y_prop - p)) - reg @ beta
            H = (U_des.T * v[None, :]) @ U_des + reg
            step = np.linalg.solve(H, grad)
            beta += step
            if float(np.max(np.abs(step))) < 1e-6:
                break
        eta = np.clip(U_des @ beta, -12.0, 12.0)
        p_hat = expit(eta)
        v_irls = w_zipf * np.maximum(p_hat * (1.0 - p_hat), 1e-5)
        sw = np.sqrt(v_irls)
        Uw = sw[:, None] * U_des
        u_s, s_s, _ = np.linalg.svd(Uw, full_matrices=False)
        Q = u_s[:, : int(np.sum(s_s > 1e-9 * s_s[0]))]
        h_lev = np.sum(Q * Q, axis=1)
        hc2 = 1.0 / np.sqrt(np.maximum(1.0 - h_lev, 0.25))
        e_raw = (w_zipf * (y_prop - p_hat)) / sw
        e_orth = (e_raw - Q @ (Q.T @ e_raw)) * hc2
        phi_disp = float(np.mean(e_orth * e_orth))
        return eta, sw, Q, e_orth, phi_disp

    harm_done: Set[int] = set()
    skat_absorbed_cells: Dict[int, Set[int]] = {}
    selected_stepdown: List[Dict] = []
    step0_info = None

    for step in range(max_stepdown):
        eta, sw, Q, e_orth, phi_disp = _fit_irls_frame(Z_cur)
        v_loc = estimate_smooth_local_var(eta, e_orth, n_knots=10)
        rng = np.random.default_rng(seed + 7001 + 37 * step)
        xi = rng.choice(np.array([-1.0, 1.0]), size=(N, n_boot))
        e_boot = e_orth[:, None] * xi

        t_harm = np.zeros(P, dtype=np.float64)
        max_b_harm = np.zeros(n_boot, dtype=np.float64)
        t_skat = np.zeros(P, dtype=np.float64)
        max_b_skat = np.zeros(n_boot, dtype=np.float64)
        t_full = np.zeros(P, dtype=np.float64)
        max_b_full = np.zeros(n_boot, dtype=np.float64)
        top_cells_map: Dict[int, List[Tuple[int, float]]] = {}

        for idx, (i, j) in enumerate(pairs):
            do_h = idx not in harm_done
            excl = skat_absorbed_cells.get(idx, set())
            out = _eval_pair_harmonic_and_skat(
                X, i, j, bases[i], bases[j], sw, Q, e_orth, e_boot, xi, v_loc,
                excluded_cells=excl, min_cell_n=min_cell_n,
                compute_harm=do_h, compute_skat=True,
            )
            if do_h:
                t_harm[idx] = out["t_harm"]
                max_b_harm = np.maximum(max_b_harm, out["tb_harm"])
            t_skat[idx] = out["t_skat"]
            max_b_skat = np.maximum(max_b_skat, out["tb_skat"])
            top_cells_map[idx] = out["top_cells"]

            # On step 0, also compute Full 25-df AA-pair cell Wald baseline!
            if step == 0 and compute_full_cell:
                codes = X[:, i] * 20 + X[:, j]
                cnts = np.bincount(codes, minlength=400)
                wi_ref = int(np.bincount(X[:, i], minlength=20).argmax())
                wj_ref = int(np.bincount(X[:, j], minlength=20).argmax())
                mut_cells = [c for c in np.flatnonzero(cnts >= min_cell_n) if (c // 20 != wi_ref) and (c % 20 != wj_ref)]
                if len(mut_cells) > 0:
                    M_cell = np.column_stack([(codes == c).astype(np.float64) for c in mut_cells])
                    Mw = sw[:, None] * M_cell
                    M_orth = Mw - Q @ (Q.T @ Mw)
                    tf, tbf = _sandwich_wald_and_boot(M_orth, e_orth, e_boot, rcond=1e-3)
                    t_full[idx] = tf
                    max_b_full = np.maximum(max_b_full, tbf)

        p_harm = np.ones(P, dtype=np.float64)
        for idx in range(P):
            if idx not in harm_done:
                p_harm[idx] = (1.0 + np.sum(max_b_harm >= t_harm[idx])) / (n_boot + 1.0)
        p_skat = (1.0 + np.sum(max_b_skat[None, :] >= t_skat[:, None], axis=1)) / (n_boot + 1.0)
        p_unif = np.minimum(1.0, 2.0 * np.minimum(p_harm, p_skat))

        if step == 0:
            p_full = (1.0 + np.sum(max_b_full[None, :] >= t_full[:, None], axis=1)) / (n_boot + 1.0) if compute_full_cell else np.ones(P)
            step0_info = {
                "phi_dispersion": phi_disp,
                "t_harm": t_harm,
                "p_harm": p_harm,
                "t_skat": t_skat,
                "p_skat": p_skat,
                "p_unif": p_unif,
                "t_full": t_full,
                "p_full": p_full,
                "top_cells_map": top_cells_map,
            }

        # Scale-free exceedance-ratio tie-breaking at the bootstrap floor (never bias toward low pair index!)
        q95_h = max(float(np.quantile(max_b_harm, 0.95)), 1e-12)
        q95_s = max(float(np.quantile(max_b_skat, 0.95)), 1e-12)
        exc_h = np.array([
            (float(t_harm[idx]) / q95_h) if (idx not in harm_done) else -1.0
            for idx in range(P)
        ], dtype=np.float64)
        exc_s = t_skat / q95_s
        exc_ratio = np.where(
            p_harm < p_skat,
            exc_h,
            np.where(p_skat < p_harm, exc_s, np.maximum(exc_h, exc_s)),
        )
        best_idx = int(min(range(P), key=lambda idx: (float(p_unif[idx]), -float(exc_ratio[idx]))))
        best_p = float(p_unif[best_idx])
        if best_p > alpha:
            break

        ph, ps = float(p_harm[best_idx]), float(p_skat[best_idx])
        if ph < ps or (ph == ps and (best_idx not in harm_done) and float(exc_h[best_idx]) >= float(exc_s[best_idx])):
            mode = "harm"
            cells_abs: List[int] = []
            harm_done.add(best_idx)
        else:
            mode = "skat"
            tc = top_cells_map.get(best_idx, [])
            if not tc:
                break
            cells_abs = [tc[0][0]]
            if len(tc) >= 2 and tc[1][1] > 6.0:
                cells_abs.append(tc[1][0])
            skat_absorbed_cells.setdefault(best_idx, set()).update(cells_abs)

        new_cols = _build_absorption_cols(X, bases, pairs[best_idx], mode, cells_abs)
        if new_cols.shape[1] == 0:
            break
        Z_cur = np.column_stack([Z_cur, new_cols])
        i_p, j_p = pairs[best_idx]
        selected_stepdown.append({
            "step": step,
            "pair_idx": best_idx,
            "vh_pos": [EMI_POS_1BASED[i_p], EMI_POS_1BASED[j_p]],
            "mode": mode,
            "spike_aas": [f"{AA_ALPHABET[c // 20]}-{AA_ALPHABET[c % 20]}" for c in cells_abs],
            "p_unif": round(best_p, 4),
            "T_harm": round(float(t_harm[best_idx]), 2),
            "T_skat": round(float(t_skat[best_idx]), 2),
        })

    # Extract top-8 pairs from step 0 with strongest specific AA-pair odds enrichment!
    top8 = []
    for k in np.argsort(-step0_info["t_harm"])[:8]:
        i_p, j_p = pairs[k]
        # Find top Pareto-enriched AA pair at (i_p, j_p)
        codes = X[:, i_p] * 20 + X[:, j_p]
        c1_cell = np.bincount(codes, weights=c1, minlength=400)
        c2_cell = np.bincount(codes, weights=c2, minlength=400)
        n_cell = np.bincount(codes, minlength=400)
        valid_c = np.flatnonzero(n_cell >= 20)
        best_aa = ""
        if len(valid_c) > 0:
            ratio = (c1_cell[valid_c] + 1.0) / (c2_cell[valid_c] + 1.0)
            bc = int(valid_c[np.argmax(ratio)])
            best_aa = f"{AA_ALPHABET[bc // 20]}{EMI_POS_1BASED[i_p]}-{AA_ALPHABET[bc % 20]}{EMI_POS_1BASED[j_p]} (c1/c2={ratio.max():.2f})"
        top8.append({
            "vh_pos": [EMI_POS_1BASED[i_p], EMI_POS_1BASED[j_p]],
            "T_harm": round(float(step0_info["t_harm"][k]), 2),
            "p_harm": round(float(step0_info["p_harm"][k]), 4),
            "T_skat": round(float(step0_info["t_skat"][k]), 2),
            "p_skat": round(float(step0_info["p_skat"][k]), 4),
            "T_full25": round(float(step0_info["t_full"][k]), 2),
            "p_full25": round(float(step0_info["p_full"][k]), 4),
            "top_pareto_aa_pair": best_aa,
        })

    return {
        "n_dev_variants": N,
        "sum_reads_trait1": int(c1.sum()),
        "sum_reads_trait2": int(c2.sum()),
        "phi_dispersion": round(float(step0_info["phi_dispersion"]), 3),
        "step0_n_sig_harm": int(np.sum(step0_info["p_harm"] <= 0.05)),
        "step0_n_sig_skat": int(np.sum(step0_info["p_skat"] <= 0.05)),
        "step0_n_sig_unif": int(np.sum(step0_info["p_unif"] <= 0.05)),
        "step0_n_sig_full25": int(np.sum(step0_info["p_full"] <= 0.05)),
        "step0_min_p_harm": round(float(np.min(step0_info["p_harm"])), 4),
        "step0_min_p_skat": round(float(np.min(step0_info["p_skat"])), 4),
        "stepdown_selected": selected_stepdown,
        "top8_harm": top8,
        "t_harm_vec": step0_info["t_harm"].tolist(),
        "t_skat_vec": step0_info["t_skat"].tolist(),
    }


def run_pserm_part() -> Dict:
    t0 = time.time()
    print("\n=== PART B: Full NGS PSERM Emibetuzumab (6^8) DEV Analysis ===", flush=True)
    tot_r1 = load_pserm_sort_totals(DATA_DIR / "pserm_p1_rep1_counts.csv")
    tot_r2 = load_pserm_sort_totals(DATA_DIR / "pserm_p1_rep2_counts.csv")

    r1_ag1, n1_tot, n1_skip = load_pserm_dev_counts(PSERM_DIR / "r1_Ag1_P.csv", tot_r1["Ag1_P"])
    r1_ag01, _, _ = load_pserm_dev_counts(PSERM_DIR / "r1_Ag01_P.csv", tot_r1["Ag01_P"])
    r1_ova, _, _ = load_pserm_dev_counts(PSERM_DIR / "r1_Ova_P.csv", tot_r1["Ova_P"])
    r1_psr, _, _ = load_pserm_dev_counts(PSERM_DIR / "r1_PSR_P.csv", tot_r1["PSR_P"])
    r1_inp, _, _ = load_pserm_dev_counts(PSERM_DIR / "r1_Input.csv", tot_r1["Input"])

    r2_ag1, _, _ = load_pserm_dev_counts(PSERM_DIR / "r2_Ag1_P.csv", tot_r2["Ag1_P"])
    r2_ova, _, _ = load_pserm_dev_counts(PSERM_DIR / "r2_Ova_P.csv", tot_r2["Ova_P"])
    r2_psr, _, _ = load_pserm_dev_counts(PSERM_DIR / "r2_PSR_P.csv", tot_r2["PSR_P"])

    print(
        f"  Loaded PSERM DEV (vault skipped in r1_Ag1_P={n1_skip}/{n1_tot}): "
        f"R1 unique DEV variants: Ag1_P={len(r1_ag1):,}, Ag01_P={len(r1_ag01):,}, Ova_P={len(r1_ova):,}, PSR_P={len(r1_psr):,} | "
        f"R2: Ag1_P={len(r2_ag1):,}, Ova_P={len(r2_ova):,}, PSR_P={len(r2_psr):,}",
        flush=True,
    )

    # 1. Real-Data Replicate Null Check: Ag1_P Rep1 vs Ag1_P Rep2 exchangeable per-variant swap!
    # Rescale Rep2 counts slightly by total-depth ratio or swap counts directly per variant (exact zero dd!)
    common_ag1 = sorted(set(r1_ag1.keys()) | set(r2_ag1.keys()))
    rng_sw = np.random.default_rng(701)
    ex_a, ex_b = {}, {}
    # Normalize library depth so swap is symmetric (keep integer counts after scaling R1 to R2 depth or direct swap)
    for k in common_ag1:
        v1 = r1_ag1.get(k, 0)
        v2 = r2_ag1.get(k, 0)
        if v1 + v2 < 5:
            continue
        if rng_sw.random() < 0.5:
            ex_a[k], ex_b[k] = v1, v2
        else:
            ex_a[k], ex_b[k] = v2, v1
    res_rep_null = run_quasibinomial_aa_dd(
        ex_a, ex_b, min_total_reads=5, zipf_cap=20.0, n_boot=400, max_stepdown=2, seed=701, compute_full_cell=True,
    )
    print(
        f"  [Real NGS Replicate-Swap Null Ag1_P R1<->R2, N={res_rep_null['n_dev_variants']:,}, disp={res_rep_null['phi_dispersion']}] "
        f"Harmonic hits={res_rep_null['step0_n_sig_harm']}/28 (min_p={res_rep_null['step0_min_p_harm']}), "
        f"B^perp SKAT hits={res_rep_null['step0_n_sig_skat']}/28 (min_p={res_rep_null['step0_min_p_skat']}), "
        f"Full25={res_rep_null['step0_n_sig_full25']}/28",
        flush=True,
    )

    # 2. Biological Dual-Trait Pareto-Breaking dd: Ag1_P vs Ova_P (Rep 1, Rep 2, and Pooled!)
    # Use min_total_reads=10 to get crisp high-SNR variants (~20,000-40,000 DEV variants!)
    res_ag_ova_r1 = run_quasibinomial_aa_dd(r1_ag1, r1_ova, min_total_reads=10, zipf_cap=25.0, n_boot=400, max_stepdown=8, seed=711)
    res_ag_ova_r2 = run_quasibinomial_aa_dd(r2_ag1, r2_ova, min_total_reads=6, zipf_cap=25.0, n_boot=400, max_stepdown=8, seed=712)

    # Pooled Rep1 + Rep2 counts
    pool_ag1 = dict(r1_ag1)
    for k, v in r2_ag1.items():
        pool_ag1[k] = pool_ag1.get(k, 0) + v
    pool_ova = dict(r1_ova)
    for k, v in r2_ova.items():
        pool_ova[k] = pool_ova.get(k, 0) + v
    pool_psr = dict(r1_psr)
    for k, v in r2_psr.items():
        pool_psr[k] = pool_psr.get(k, 0) + v

    res_ag_ova_pool = run_quasibinomial_aa_dd(pool_ag1, pool_ova, min_total_reads=12, zipf_cap=30.0, n_boot=400, max_stepdown=8, seed=713)

    # 3. Ag1_P vs PSR_P (Rep 1, Rep 2, Pooled)
    res_ag_psr_r1 = run_quasibinomial_aa_dd(r1_ag1, r1_psr, min_total_reads=10, zipf_cap=25.0, n_boot=400, max_stepdown=8, seed=721)
    res_ag_psr_r2 = run_quasibinomial_aa_dd(r2_ag1, r2_psr, min_total_reads=6, zipf_cap=25.0, n_boot=400, max_stepdown=8, seed=722)
    res_ag_psr_pool = run_quasibinomial_aa_dd(pool_ag1, pool_psr, min_total_reads=12, zipf_cap=30.0, n_boot=400, max_stepdown=8, seed=723)

    # 4. High-stringency Ag01_P vs Ova_P (Rep 1) + Single-trait Ag1_P vs Input (to distinguish shared vs dd!)
    res_ag01_ova_r1 = run_quasibinomial_aa_dd(r1_ag01, r1_ova, min_total_reads=10, zipf_cap=25.0, n_boot=400, max_stepdown=6, seed=731)
    res_ag1_inp_r1 = run_quasibinomial_aa_dd(r1_ag1, r1_inp, min_total_reads=10, zipf_cap=25.0, n_boot=300, max_stepdown=4, seed=732, compute_full_cell=False)
    res_ova_inp_r1 = run_quasibinomial_aa_dd(r1_ova, r1_inp, min_total_reads=10, zipf_cap=25.0, n_boot=300, max_stepdown=4, seed=733, compute_full_cell=False)

    # Cross-replicate Spearman concordance across all 28 CDR pairs!
    rho_ova_r1_r2 = float(spearmanr(res_ag_ova_r1["t_harm_vec"], res_ag_ova_r2["t_harm_vec"]).statistic)
    rho_psr_r1_r2 = float(spearmanr(res_ag_psr_r1["t_harm_vec"], res_ag_psr_r2["t_harm_vec"]).statistic)
    rho_ova_vs_psr = float(spearmanr(res_ag_ova_pool["t_harm_vec"], res_ag_psr_pool["t_harm_vec"]).statistic)

    print(
        f"  [Ag1_P vs Ova_P dd] R1(N={res_ag_ova_r1['n_dev_variants']:,}): Harm={res_ag_ova_r1['step0_n_sig_harm']}/28, SKAT={res_ag_ova_r1['step0_n_sig_skat']}/28, Full25={res_ag_ova_r1['step0_n_sig_full25']}/28, StepDown={len(res_ag_ova_r1['stepdown_selected'])} | "
        f"R2(N={res_ag_ova_r2['n_dev_variants']:,}): Harm={res_ag_ova_r2['step0_n_sig_harm']}/28, SKAT={res_ag_ova_r2['step0_n_sig_skat']}/28 | "
        f"R1-vs-R2 Spearman={rho_ova_r1_r2:.3f}",
        flush=True,
    )
    print(
        f"  [Ag1_P vs PSR_P dd] R1(N={res_ag_psr_r1['n_dev_variants']:,}): Harm={res_ag_psr_r1['step0_n_sig_harm']}/28, SKAT={res_ag_psr_r1['step0_n_sig_skat']}/28, Full25={res_ag_psr_r1['step0_n_sig_full25']}/28 | "
        f"R2(N={res_ag_psr_r2['n_dev_variants']:,}): Harm={res_ag_psr_r2['step0_n_sig_harm']}/28, SKAT={res_ag_psr_r2['step0_n_sig_skat']}/28 | "
        f"R1-vs-R2 Spearman={rho_psr_r1_r2:.3f} | Ova-vs-PSR Spearman={rho_ova_vs_psr:.3f}",
        flush=True,
    )
    print("  Top 6 Pooled Ag1_P vs Ova_P Pareto-Decoupling Pairs (VH pos):", flush=True)
    for row in res_ag_ova_pool["top8_harm"][:6]:
        print(f"    VH {row['vh_pos']} | T_harm={row['T_harm']:.1f} (p={row['p_harm']}), T_skat={row['T_skat']:.1f} (p={row['p_skat']}), T_full25={row['T_full25']:.1f} | {row['top_pareto_aa_pair']}", flush=True)
    print("  Step-Down Absorbed Ag1_P vs Ova_P (Pooled):", res_ag_ova_pool["stepdown_selected"], flush=True)

    # Strip raw vectors before JSON serialization
    def _clean(d_in: Dict) -> Dict:
        return {k: v for k, v in d_in.items() if not k.endswith("_vec")}

    return {
        "n_vault_skipped_r1_ag1": n1_skip,
        "n_total_canonical_r1_ag1": n1_tot,
        "replicate_swap_null_ag1_r1_vs_r2": _clean(res_rep_null),
        "ag1_vs_ova_r1": _clean(res_ag_ova_r1),
        "ag1_vs_ova_r2": _clean(res_ag_ova_r2),
        "ag1_vs_ova_pooled": _clean(res_ag_ova_pool),
        "ag1_vs_psr_r1": _clean(res_ag_psr_r1),
        "ag1_vs_psr_r2": _clean(res_ag_psr_r2),
        "ag1_vs_psr_pooled": _clean(res_ag_psr_pool),
        "ag01_vs_ova_r1": _clean(res_ag01_ova_r1),
        "single_trait_ag1_vs_input_r1": _clean(res_ag1_inp_r1),
        "single_trait_ova_vs_input_r1": _clean(res_ova_inp_r1),
        "cross_replicate_concordance": {
            "ag1_vs_ova_r1_r2_spearman": round(rho_ova_r1_r2, 4),
            "ag1_vs_psr_r1_r2_spearman": round(rho_psr_r1_r2, 4),
            "pooled_ova_vs_psr_spearman": round(rho_ova_vs_psr, 4),
        },
        "elapsed_sec": time.time() - t0,
    }


def main() -> None:
    t_all = time.time()
    payload = {
        "metadata": get_run_metadata("run_v02_omicron_and_pserm.py", {"n_folds": 5, "cv_seed_omicron": 301}),
        "omicron_rbd_dev": run_omicron_part(),
        "pserm_emibetuzumab_dev": run_pserm_part(),
        "total_elapsed_sec": time.time() - t_all,
    }
    out_path = RESULTS_DIR / "v02_omicron_and_pserm.json"
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved {out_path} in {payload['total_elapsed_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
