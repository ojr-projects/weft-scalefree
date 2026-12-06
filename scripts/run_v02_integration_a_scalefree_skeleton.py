#!/usr/bin/env python3
"""Milestone v0.2 — Integration A: ScaleFree-Skeleton (M_chain(4^3) subset M_pair(4^3)).

Executes strictly in Mode A — SANDBOX (DEV & synthetic only; VAL_DEV and VAULT_FINAL 100% SEALED):
  Part 1: Synthetic 5-Regime Warped & Floor-Censored Calibration Gate (N_reps=30 per cell)
          + dual oracle-fails on R2_chain_fork (`FixedLink_Chain_ANOVA` & top-25% `Layer0_CMI`).
  Part 2: HARPE DPR Unified DEV (`DEV_01 U {b04 < 2}`) Order-2 & 17-Contiguous-3mer
          `ScaleFree-Skeleton` with MANDATORY Steer 31 decomposition:
          Junction-touching (`+17`/`+35`) vs Strictly Interior (`+18..+34`) + `score > 0` subset.
  Part 3: Wong 2018 5'SS Unified DEV (`BRCA2`, `SMN1`, `IKBKAP`) 35-Triad `ScaleFree-Skeleton`
          5-regime causal interaction graph vs `FixedLink_Chain_ANOVA`.

Writes:
  results/v02_scalefree_skeleton.json
"""

from __future__ import annotations

import csv
import gzip
import json
import os
import sys
import time
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
RESULTS_DIR = REPO_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(SRC_DIR))

from weft_scalefree import vault_guard as vg
from weft_scalefree.conjoint import ACM4x4Projector, run_acm_l2
from weft_scalefree.incumbents import run_weft_anova
from weft_scalefree.sim_ho import (
    build_dynamic_fairness_note,
    build_dynamic_scope_note,
    fit_oof_sim,
    rate_with_ci,
    run_ge_weft,
)
from weft_scalefree.skeleton import calibrate_triplet, run_scalefree_skeleton_triads

BASE_MAP_DNA = {"A": 0, "C": 1, "G": 2, "T": 3}
BASE_MAP_RNA = {"A": 0, "C": 1, "G": 2, "U": 3}
HARPE_DPR_POS = list(range(17, 36))  # +17..+35 (len=19)
WONG_VAR_IDXS = [0, 1, 2, 5, 6, 7, 8]
WONG_BIO_POS = [-3, -2, -1, 3, 4, 5, 6]


def _gen_synthetic_5regime(
    rng: np.random.Generator,
    regime: str,
    warp: str,
    N: int = 4000,
    L: int = 5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate one synthetic 4^L draw from R0..R4 under warped (`exp`) or floor-censored (`censored`) links."""
    X = rng.integers(0, 4, size=(N, L), dtype=np.int32)
    a0 = rng.normal(0.0, 0.35, size=4)
    a0 -= a0.mean()
    a1 = rng.normal(0.0, 0.35, size=4)
    a1 -= a1.mean()
    a2 = rng.normal(0.0, 0.35, size=4)
    a2 -= a2.mean()
    u = a0[X[:, 0]] + a1[X[:, 1]] + a2[X[:, 2]] + 0.2 * (X[:, 3] == 1) - 0.15 * (X[:, 4] == 2)

    if regime == "R1_single_edge":
        w01 = np.array([[0.7, -0.7, 0.0, 0.0], [-0.7, 0.7, 0.0, 0.0], [0.0, 0.0, 0.4, -0.4], [0.0, 0.0, -0.4, 0.4]])
        u = u + w01[X[:, 0], X[:, 1]]
    elif regime == "R2_chain_fork":
        w02 = np.array([[0.7, -0.7, 0.0, 0.0], [-0.7, 0.7, 0.0, 0.0], [0.0, 0.0, 0.5, -0.5], [0.0, 0.0, -0.5, 0.5]])
        w12 = np.array([[0.0, -0.6, 0.6, 0.0], [-0.6, 0.0, 0.0, 0.6], [0.6, 0.0, -0.6, 0.0], [0.0, 0.6, 0.0, -0.6]])
        u = u + w02[X[:, 0], X[:, 2]] + w12[X[:, 1], X[:, 2]]
    elif regime == "R3_pairwise_triangle":
        w01 = np.array([[0.6, -0.6, 0.0, 0.0], [-0.6, 0.6, 0.0, 0.0], [0.0, 0.0, 0.4, -0.4], [0.0, 0.0, -0.4, 0.4]])
        w02 = np.array([[0.0, -0.5, 0.5, 0.0], [0.5, 0.0, -0.5, 0.0], [-0.5, 0.5, 0.0, 0.0], [0.0, 0.0, 0.4, -0.4]])
        w12 = np.array([[0.5, 0.0, -0.5, 0.0], [0.0, 0.5, 0.0, -0.5], [-0.5, 0.0, 0.5, 0.0], [0.0, -0.5, 0.0, 0.5]])
        u = u + w01[X[:, 0], X[:, 1]] + w02[X[:, 0], X[:, 2]] + w12[X[:, 1], X[:, 2]]
    elif regime == "R4_irreducible_3way":
        w02 = np.array([[0.4, -0.4, 0.0, 0.0], [-0.4, 0.4, 0.0, 0.0], [0.0, 0.0, 0.3, -0.3], [0.0, 0.0, -0.3, 0.3]])
        w12 = np.array([[0.0, -0.4, 0.4, 0.0], [-0.4, 0.0, 0.0, 0.4], [0.4, 0.0, -0.4, 0.0], [0.0, 0.4, 0.0, -0.4]])
        z4_syn = 1.0 * (((X[:, 0] + X[:, 1] + X[:, 2]) % 4) == 0) - 0.5 * (((X[:, 0] + X[:, 1] + X[:, 2]) % 4) == 2)
        u = u + w02[X[:, 0], X[:, 2]] + w12[X[:, 1], X[:, 2]] + 1.3 * z4_syn

    if warp == "exp":
        y = np.exp(1.6 * u) + rng.normal(0.0, 0.25, size=N)
    elif warp == "censored":
        y = np.maximum(1.0 / (1.0 + np.exp(-3.5 * u)) - 0.45, 0.0) + rng.normal(0.0, 0.03, size=N)
    else:
        raise ValueError(f"Unknown warp: {warp!r}")
    return X, y


def run_part1_synthetic_5regime_gate(n_reps: int = 30, N: int = 4000, n_boot: int = 200) -> Dict:
    """5-regime synthetic warped/censored calibration gate + dual oracle-fails on R2_chain_fork."""
    t0 = time.perf_counter()
    regimes = (
        "R0_additive",
        "R1_single_edge",
        "R2_chain_fork",
        "R3_pairwise_triangle",
        "R4_irreducible_3way",
    )
    warps = ("exp", "censored")
    rng = np.random.default_rng(202604)

    summary: Dict[str, Dict] = {}
    for warp in warps:
        warp_block: Dict[str, Dict] = {}
        for reg in regimes:
            counts_rec = {r: 0 for r in regimes}
            n_rej_add = 0
            n_rej_ij_k = 0
            n_rej_pair = 0
            n_fl_ij_rej = 0
            n_cmi_q75_rej = 0
            min_t_chain_violations = 0
            max_hier_err = 0.0

            for rep in range(n_reps):
                X, y = _gen_synthetic_5regime(rng, reg, warp, N=N, L=5)
                res = run_scalefree_skeleton_triads(
                    X,
                    y,
                    candidate_triads=[(0, 1, 2)],
                    use_ld_balancing=False,
                    n_boot=n_boot,
                    seed=1000 * regimes.index(reg) + rep + (50000 if warp == "censored" else 0),
                    alpha=0.05,
                    fast_max_only=False,
                    n_obs_random_starts=16,
                    obs_polish_rounds=2,
                    n_boot_random_starts=2,
                    include_fixed_link_anova=True,
                )
                r = res["records"][0]
                counts_rec[r["regime"]] += 1
                if r["p_fwer_add"] <= 0.05:
                    n_rej_add += 1
                if r["p_fwer_chain_ij_k"] <= 0.05:
                    n_rej_ij_k += 1
                if r["p_fwer_pair"] <= 0.05:
                    n_rej_pair += 1
                if r["fixed_link_p_ij_k"] <= 0.05:
                    n_fl_ij_rej += 1

                # Verify nested monotonicity: T_pair <= min(T_chain) <= T_add
                min_tc = min(r["t_chain_ij_k"], r["t_chain_ik_j"], r["t_chain_jk_i"])
                d1 = r["t_pair"] - min_tc
                d2 = min_tc - r["t_add"]
                max_hier_err = max(max_hier_err, d1, d2)
                if d1 > 1e-8 or d2 > 1e-8:
                    min_t_chain_violations += 1

                if reg == "R2_chain_fork":
                    sel = y >= np.quantile(y, 0.75)
                    cmi_res = calibrate_triplet(X[sel, 0], X[sel, 1], X[sel, 2], n_perm=150, rng=rng)
                    if cmi_res["p_cmi"] <= 0.05:
                        n_cmi_q75_rej += 1

            cell_out: Dict = {
                "n_reps": n_reps,
                "exact_regime_recovery": rate_with_ci(counts_rec[reg], n_reps),
                "classified_distribution": counts_rec,
                "reject_add_rate": rate_with_ci(n_rej_add, n_reps),
                "reject_chain_ij_k_rate": rate_with_ci(n_rej_ij_k, n_reps),
                "reject_pair_rate": rate_with_ci(n_rej_pair, n_reps),
                "oracle_fail_fixed_link_anova_ij_k_rate": rate_with_ci(n_fl_ij_rej, n_reps),
                "hierarchy_violations": int(min_t_chain_violations),
                "max_hierarchy_diff": float(max_hier_err),
            }
            if reg == "R2_chain_fork":
                cell_out["oracle_fail_berkson_q75_layer0_cmi_rate"] = rate_with_ci(n_cmi_q75_rej, n_reps)
            warp_block[reg] = cell_out
            print(
                f"  [Gate {warp:8s} | {reg:20s}] rec={counts_rec[reg]}/{n_reps}, "
                f"add={n_rej_add}/{n_reps}, ij|k={n_rej_ij_k}/{n_reps}, pair={n_rej_pair}/{n_reps} | "
                f"FixedLink={n_fl_ij_rej}/{n_reps}"
                + (f", BerksonCMI={n_cmi_q75_rej}/{n_reps}" if reg == "R2_chain_fork" else ""),
                flush=True,
            )
        summary[warp] = warp_block

    return {"n_reps": n_reps, "N": N, "n_boot": n_boot, "elapsed_sec": round(time.perf_counter() - t0, 2), "results": summary}


def load_harpe_unified_dev(max_n: int = 25000, seed: int = 42) -> Dict:
    """Load strictly unified DEV split (`DEV_01 U {b04 < 2}`) for HARPE DPR (+17..+35).

    VAL_DEV_unified and VAULT_FINAL_unified are excluded on line 1 of every parser loop.
    """
    paths = vg.get_data_paths()
    harpe_dir = paths["harpe_raw"]
    dev_01_set = vg.load_harpe_manifest_set("dev")

    rep1: Dict[str, float] = {}
    n_rep1_total = 0
    n_rep1_vault_skipped = 0
    with gzip.open(harpe_dir / "GSM4144994_DPR_cell_rep1.txt.gz", "rt", encoding="utf-8") as fh:
        _hdr = fh.readline()
        for ln in fh:
            n_rep1_total += 1
            parts = ln.strip().split()
            if len(parts) < 7:
                continue
            seq = parts[1].strip('"').upper()
            # FIRST-LINE UNIFIED VAULT EXCLUSION GUARD (splits/SPLIT_PROTOCOL.md)
            if not vg.harpe_in_split(seq, "dev", dev_01_set=dev_01_set):
                n_rep1_vault_skipped += 1
                continue
            if len(seq) != 19 or any(c not in BASE_MAP_DNA for c in seq):
                continue
            rep1[seq] = float(parts[6])

    seqs: List[str] = []
    scores: List[float] = []
    n_rep2_vault_skipped = 0
    with gzip.open(harpe_dir / "GSM4144995_DPR_cell_rep2.txt.gz", "rt", encoding="utf-8") as fh:
        _hdr = fh.readline()
        for ln in fh:
            parts = ln.strip().split()
            if len(parts) < 7:
                continue
            seq = parts[1].strip('"').upper()
            # FIRST-LINE UNIFIED VAULT EXCLUSION GUARD (splits/SPLIT_PROTOCOL.md)
            if not vg.harpe_in_split(seq, "dev", dev_01_set=dev_01_set):
                n_rep2_vault_skipped += 1
                continue
            if seq in rep1:
                seqs.append(seq)
                scores.append(0.5 * (rep1[seq] + float(parts[6])))

    X_all = np.array([[BASE_MAP_DNA[c] for c in s] for s in seqs], dtype=np.int32)
    y_all = np.array(scores, dtype=np.float64)
    n_dev_full = len(y_all)
    if max_n > 0 and n_dev_full > max_n:
        rng = np.random.default_rng(seed)
        idx = rng.choice(n_dev_full, size=max_n, replace=False)
        X_use, y_use = X_all[idx], y_all[idx]
    else:
        X_use, y_use = X_all, y_all

    return {
        "X": X_use,
        "y_raw": y_use,
        "n_dev_full": n_dev_full,
        "n_used": len(y_use),
        "n_rep1_total": n_rep1_total,
        "n_rep1_vault_skipped": n_rep1_vault_skipped,
        "n_rep2_vault_skipped": n_rep2_vault_skipped,
    }


def _analyze_harpe_arm(X: np.ndarray, y: np.ndarray, proj2: ACM4x4Projector, tag: str, n_boot_2way: int = 300, n_boot_3way: int = 200, seed: int = 42) -> Dict:
    """Run Order-2 (171 pairs) + 17-Contiguous-3mer ScaleFree-Skeleton with mandatory Steer 31 decomposition."""
    t0 = time.perf_counter()
    N, L = X.shape
    xi2 = np.random.default_rng(seed + 777).choice(np.array([-1, 1], dtype=np.int8), size=(N, n_boot_2way))

    r_an = run_weft_anova(X, y, n_boot=n_boot_2way, seed=seed, log_transform=False, xi=xi2)
    oof = fit_oof_sim(X, y, n_folds=5, seed=seed, use_irls=False)
    r_ge = run_ge_weft(X, y, oof=oof, n_boot=n_boot_2way, seed=seed, xi=xi2)
    r_acm = run_acm_l2(
        X, y, projector=proj2, oof=oof, use_ld_balancing=True,
        n_boot=n_boot_2way, seed=seed, xi=xi2, calibrators=("gms", "envelope"), fast_max_only=False,
    )

    pairs = r_ge["pairs"]
    junc_pair = np.array([(0 in (i, j) or (L - 1) in (i, j)) for i, j in pairs], dtype=bool)
    p_an = r_an["p_fwer"] <= 0.05
    p_ge = r_ge["p_fwer"] <= 0.05
    p_ac = r_acm["calibrators"]["envelope"]["p_fwer"] <= 0.05

    def _pair_decomp(mask: np.ndarray) -> Dict:
        return {
            "total": int(np.sum(mask)),
            "junction_touching_17_or_35": int(np.sum(mask & junc_pair)),
            "strictly_interior_18_to_34": int(np.sum(mask & (~junc_pair))),
            "interior_pairs_dpr_pos": [[int(pairs[k][0] + 17), int(pairs[k][1] + 17)] for k in np.flatnonzero(mask & (~junc_pair))],
        }

    contig_triads = [(i, i + 1, i + 2) for i in range(L - 2)]
    sk = run_scalefree_skeleton_triads(
        X, y, candidate_triads=contig_triads, oof=oof, use_ld_balancing=True,
        n_boot=n_boot_3way, seed=seed + 100, alpha=0.05, fast_max_only=False,
        n_obs_random_starts=16, obs_polish_rounds=2, n_boot_random_starts=2,
        include_fixed_link_anova=True,
    )
    recs = sk["records"]
    for r in recs:
        r["dpr_pos"] = [p + 17 for p in r["triad"]]
        r["touches_junction_17_or_35"] = (0 in r["triad"]) or ((L - 1) in r["triad"])

    junc_recs = [r for r in recs if r["touches_junction_17_or_35"]]
    int_recs = [r for r in recs if not r["touches_junction_17_or_35"]]

    def _triad_regime_counts(sub: List[Dict]) -> Dict[str, int]:
        return {
            rg: int(sum(1 for r in sub if r["regime"] == rg))
            for rg in ("R0_additive", "R1_single_edge", "R2_chain_fork", "R3_pairwise_triangle", "R4_irreducible_3way")
        }

    n_fl_bonf_ij_int = int(sum(1 for r in int_recs if r["fixed_link_p_ij_k_bonf"] <= 0.05))
    n_sf_ij_int = int(sum(1 for r in int_recs if r["p_fwer_chain_ij_k"] <= 0.05))

    out = {
        "arm": tag,
        "N": N,
        "frac_score_zero_or_neg": float(np.mean(y <= 0.0)),
        "order2_steer31_decomposition": {
            "n_pairs_total": len(pairs),
            "n_pairs_junction": int(np.sum(junc_pair)),
            "n_pairs_strictly_interior": int(np.sum(~junc_pair)),
            "WEFT_ANOVA_raw": _pair_decomp(p_an),
            "GE_WEFT": _pair_decomp(p_ge),
            "ACM_L2_envelope": _pair_decomp(p_ac),
        },
        "order3_17_contig_scalefree_skeleton": {
            "all_17_regimes": sk["regime_counts"],
            "junction_2_triads_regimes": _triad_regime_counts(junc_recs),
            "strictly_interior_15_triads_regimes": _triad_regime_counts(int_recs),
            "interior_fixed_link_chain_ij_k_bonf_sig": n_fl_bonf_ij_int,
            "interior_scalefree_chain_ij_k_fwer_sig": n_sf_ij_int,
            "records": [
                {
                    "dpr_pos": r["dpr_pos"],
                    "touches_junction_17_or_35": r["touches_junction_17_or_35"],
                    "regime": r["regime"],
                    "p_add": round(r["p_fwer_add"], 4),
                    "p_ij_k": round(r["p_fwer_chain_ij_k"], 4),
                    "p_ik_j": round(r["p_fwer_chain_ik_j"], 4),
                    "p_jk_i": round(r["p_fwer_chain_jk_i"], 4),
                    "p_pair": round(r["p_fwer_pair"], 4),
                    "fixed_link_p_ij_k_bonf": float(f"{r['fixed_link_p_ij_k_bonf']:.2e}"),
                }
                for r in recs
            ],
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    print(
        f"  [HARPE {tag}] N={N:,} | ACM2 tot={out['order2_steer31_decomposition']['ACM_L2_envelope']['total']} "
        f"(junc={out['order2_steer31_decomposition']['ACM_L2_envelope']['junction_touching_17_or_35']}, "
        f"int={out['order2_steer31_decomposition']['ACM_L2_envelope']['strictly_interior_18_to_34']}) | "
        f"Skel17={sk['regime_counts']} | Int15={_triad_regime_counts(int_recs)}",
        flush=True,
    )
    return out


def run_part2_harpe_dev(max_n: int = 25000) -> Dict:
    """HARPE DPR Unified DEV + Mandatory Steer 31 Junction vs Interior + score > 0 Sensitivity."""
    proj2 = ACM4x4Projector(use_c=True)
    d = load_harpe_unified_dev(max_n=max_n, seed=42)
    X_full, y_full = d["X"], d["y_raw"]

    res_full = _analyze_harpe_arm(X_full, y_full, proj2, tag="unified_dev_all", n_boot_2way=300, n_boot_3way=200, seed=42)

    pos_mask = y_full > 0.0
    res_pos = _analyze_harpe_arm(
        X_full[pos_mask], y_full[pos_mask], proj2,
        tag="unified_dev_strict_score_gt_0", n_boot_2way=300, n_boot_3way=200, seed=142,
    )

    return {
        "n_dev_full": d["n_dev_full"],
        "n_used": d["n_used"],
        "n_rep1_vault_skipped": d["n_rep1_vault_skipped"],
        "n_rep2_vault_skipped": d["n_rep2_vault_skipped"],
        "all_rows_arm": res_full,
        "strict_score_gt_0_sensitivity_arm": res_pos,
    }


def load_wong_unified_dev(locus: str = "brca2_9nt", gu_only: bool = True) -> Dict:
    """Load strictly unified DEV split (`b01 < 50 or b04 < 2`) from Wong 2018 5'SS MPSA."""
    wong_path = vg.get_data_paths()["wong_psi"]
    seqs_x: List[List[int]] = []
    ys: List[float] = []
    n_total = 0
    n_vault_skipped = 0
    with wong_path.open("rt", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            n_total += 1
            ss = row["ss"].strip().upper()
            # FIRST-LINE UNIFIED VAULT EXCLUSION GUARD (splits/SPLIT_PROTOCOL.md)
            if not vg.wong_in_split(ss, "dev"):
                n_vault_skipped += 1
                continue
            if len(ss) != 9 or ss[3] != "G" or ss[4] not in ("U", "C"):
                continue
            if gu_only and ss[4] != "U":
                continue
            val_s = row[locus].strip()
            if val_s in ("", "NA", "nan", "NaN"):
                continue
            val = float(val_s)
            if not np.isfinite(val):
                continue
            seqs_x.append([BASE_MAP_RNA[ss[p]] for p in WONG_VAR_IDXS])
            ys.append(val)

    return {
        "X": np.asarray(seqs_x, dtype=np.int32),
        "y": np.asarray(ys, dtype=np.float64),
        "n_total_file": n_total,
        "n_vault_skipped": n_vault_skipped,
        "n_dev": len(ys),
    }


def run_part3_wong_dev() -> Dict:
    """Wong 2018 5'SS Unified DEV ScaleFree-Skeleton across BRCA2, SMN1, IKBKAP (all 35 triads each)."""
    out: Dict[str, Dict] = {}
    for idx_loc, locus in enumerate(("brca2_9nt", "smn1_9nt", "ikbkap_9nt")):
        t0 = time.perf_counter()
        d = load_wong_unified_dev(locus=locus, gu_only=True)
        X, y = d["X"], d["y"]
        all_triads = list(combinations(range(X.shape[1]), 3))
        oof = fit_oof_sim(X, y, n_folds=5, seed=2018 + idx_loc, use_irls=False)
        sk = run_scalefree_skeleton_triads(
            X, y, candidate_triads=all_triads, oof=oof, use_ld_balancing=True,
            n_boot=200, seed=2018 + 100 * idx_loc, alpha=0.05, fast_max_only=False,
            n_obs_random_starts=16, obs_polish_rounds=2, n_boot_random_starts=2,
            include_fixed_link_anova=True,
        )
        recs = sk["records"]
        n_fl_ij = int(sum(1 for r in recs if r["fixed_link_p_ij_k_bonf"] <= 0.05))
        n_sf_ij = int(sum(1 for r in recs if r["p_fwer_chain_ij_k"] <= 0.05))
        r4_triads = [[WONG_BIO_POS[x] for x in r["triad"]] for r in recs if r["regime"] == "R4_irreducible_3way"]
        r2_examples = [
            {
                "bio_pos": [WONG_BIO_POS[x] for x in r["triad"]],
                "p_add": round(r["p_fwer_add"], 4),
                "p_ij_k": round(r["p_fwer_chain_ij_k"], 4),
                "p_ik_j": round(r["p_fwer_chain_ik_j"], 4),
                "p_jk_i": round(r["p_fwer_chain_jk_i"], 4),
                "p_pair": round(r["p_fwer_pair"], 4),
                "fixed_link_p_ij_k_bonf": float(f"{r['fixed_link_p_ij_k_bonf']:.2e}"),
            }
            for r in recs
            if r["regime"] == "R2_chain_fork"
        ][:8]

        out[locus] = {
            "n_dev": d["n_dev"],
            "n_vault_skipped": d["n_vault_skipped"],
            "n_triads": len(all_triads),
            "regime_counts": sk["regime_counts"],
            "fixed_link_anova_ij_k_bonf_sig": n_fl_ij,
            "scalefree_chain_ij_k_fwer_sig": n_sf_ij,
            "r4_irreducible_3way_bio_pos": r4_triads,
            "r2_chain_fork_examples": r2_examples,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }
        print(
            f"  [Wong {locus}] N_dev={d['n_dev']:,} | regimes={sk['regime_counts']} | "
            f"ij|k sig: FixedLink={n_fl_ij}/35 vs ScaleFree={n_sf_ij}/35 | {out[locus]['elapsed_sec']}s",
            flush=True,
        )
    return out


def main() -> None:
    t0 = time.perf_counter()
    print("=== Integration A: ScaleFree-Skeleton (SANDBOX DEV & Synthetic Only) ===", flush=True)
    p1 = run_part1_synthetic_5regime_gate(n_reps=30, N=4000, n_boot=200)
    p2 = run_part2_harpe_dev(max_n=25000)
    p3 = run_part3_wong_dev()

    elapsed = round(time.perf_counter() - t0, 2)
    r2_exp = p1["results"]["exp"]["R2_chain_fork"]
    r2_cen = p1["results"]["censored"]["R2_chain_fork"]
    h_all = p2["all_rows_arm"]["order2_steer31_decomposition"]["ACM_L2_envelope"]
    h_pos = p2["strict_score_gt_0_sensitivity_arm"]["order2_steer31_decomposition"]["ACM_L2_envelope"]

    note_metrics = {
        "n_reps": p1["n_reps"],
        "r2_exp_rej": f"{r2_exp['reject_chain_ij_k_rate']['k']}/{p1['n_reps']}",
        "r2_cen_rej": f"{r2_cen['reject_chain_ij_k_rate']['k']}/{p1['n_reps']}",
        "fl_exp": f"{r2_exp['oracle_fail_fixed_link_anova_ij_k_rate']['k']}/{p1['n_reps']}",
        "cmi_cen": f"{r2_cen['oracle_fail_berkson_q75_layer0_cmi_rate']['k']}/{p1['n_reps']}",
        "harpe_acm_tot": h_all["total"],
        "harpe_acm_junc": h_all["junction_touching_17_or_35"],
        "harpe_acm_int": h_all["strictly_interior_18_to_34"],
        "harpe_gt0_int": h_pos["strictly_interior_18_to_34"],
        "wong_brca2": p3["brca2_9nt"]["regime_counts"],
        "elapsed": elapsed,
    }
    scope_note = build_dynamic_scope_note(
        "SANDBOX Integration A (DEV & synthetic only; VAL_DEV & VAULT_FINAL 100% SEALED): "
        "5-regime ScaleFree-Skeleton gate ({n_reps} reps) held R2_chain_fork ij|k FWER at exp={r2_exp_rej}, "
        "censored={r2_cen_rej} while FixedLink ANOVA rejected {fl_exp} and Berkson top-25% CMI rejected {cmi_cen}; "
        "HARPE DEV ACM-L2={harpe_acm_tot} pairs (junction={harpe_acm_junc}, interior={harpe_acm_int}; "
        "score>0 interior={harpe_gt0_int}); Wong BRCA2 regimes={wong_brca2}; elapsed={elapsed}s.",
        note_metrics,
    )
    fairness_note = build_dynamic_fairness_note({
        "vaults_sealed": "VAL_DEV & VAULT_FINAL untouched",
        "harpe_n_used": p2["n_used"],
        "harpe_vault_skipped": p2["n_rep1_vault_skipped"],
        "wong_vault_skipped": {k: v["n_vault_skipped"] for k, v in p3.items()},
    })

    payload = {
        "version": "v0.2_integration_a_scalefree_skeleton",
        "elapsed_seconds": elapsed,
        "scope_note": scope_note,
        "fairness_note": fairness_note,
        "part1_synthetic_5regime_gate": p1,
        "part2_harpe_unified_dev_steer31": p2,
        "part3_wong_unified_dev": p3,
    }
    out_path = RESULTS_DIR / "v02_scalefree_skeleton.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nIntegration A DONE in {elapsed}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
