#!/usr/bin/env python3
"""WEFT-ScaleFree (Track 04) v0.1 Real-Data Zeroing & Positive-Control Smoke:
  1. Positive Control — HARPE DPR (+17..+35 Randomized Promoters, DEV ONLY):
     Tests BOTH raw skewed score (RNArpm/DNArpm, ZERO manual log()!) and log2(score),
     partitioning all 171 DPR pairs into:
       (a) Removable global curvature (WEFT_ANOVA only),
       (b) Shared-link order-preserving specific epistasis (GE-WEFT),
       (c) Certified non-removable epistasis (ACM-L2 envelope).
     Includes a shuffled-label negative control on DEV!
  2. Negative Control — weft-microbe Arm 1B (Psph_WGA_Dorado.bed, DEV ONLY):
     Raw unmethylated Dorado 6mA fraction (ZERO manual log()!) across the 22 outer
     offsets [-15..-5, +5..+15] (231 pairs):
       - Verifies WEFT_ANOVA explodes with raw-scale false order-2 hits;
       - Measures how completely WEFT-ScaleFree (ACM-L2 + GE-WEFT) crushes them!

VAULT GUARD (SPLIT_PROTOCOL.md):
  - Arm 1B: First-line guard aborts on DC3000/BC/kp/NC_004578.
  - HARPE DPR: First-line SHA256 hash guard skips bucket >= 2 (VAL_DEV & VAULT_FINAL).
"""

from __future__ import annotations

import gzip
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from acm_cone import ACM4x4Projector
from scalefree_engine import (
    fit_oof_sim,
    run_acm_l2,
    run_carlson_rank_inversion,
    run_ge_weft,
    run_weft_anova,
)

REPO_ROOT = SCRIPT_DIR.parents[2]
SCRATCH_ARM1B = REPO_ROOT / "scratch" / "04_weft_scalefree" / "arm1b"
HARPE_DIR = Path("/home/oliver/code/weft-audit/data/raw/harpe")
RESULTS_DIR = SCRIPT_DIR.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BASE_MAP = {"A": 0, "C": 1, "G": 2, "T": 3}
ARM1B_FORBIDDEN = ("DC3000", "BCWT", "BCWGA", "kp_wgs", "kp_wga", "NC_004578")


def harpe_bucket(seq: str) -> int:
    h = hashlib.sha256(f"weft_scalefree_harpe_v1:{seq}".encode("utf-8")).hexdigest()[:8]
    return int(h, 16) % 4


def load_harpe_dev(max_n: int = 15000, seed: int = 42) -> Dict:
    """Load strictly DEV split (bucket in {0, 1}) of HARPE DPR rep1+rep2 mean score."""
    rep1_scores: Dict[str, float] = {}
    n_total = 0
    n_vault = 0
    with gzip.open(HARPE_DIR / "GSM4144994_DPR_cell_rep1.txt.gz", "rt", encoding="utf-8") as fh:
        header = fh.readline()
        for ln in fh:
            n_total += 1
            parts = ln.strip().split()
            if len(parts) < 7:
                continue
            seq = parts[1].strip('"').upper()
            # FIRST-LINE VAULT EXCLUSION GUARD (SPLIT_PROTOCOL.md)
            if harpe_bucket(seq) >= 2:
                n_vault += 1
                continue
            if len(seq) != 19 or any(c not in BASE_MAP for c in seq):
                continue
            rep1_scores[seq] = float(parts[6])

    seqs = []
    y_raw = []
    with gzip.open(HARPE_DIR / "GSM4144995_DPR_cell_rep2.txt.gz", "rt", encoding="utf-8") as fh:
        header = fh.readline()
        for ln in fh:
            parts = ln.strip().split()
            if len(parts) < 7:
                continue
            seq = parts[1].strip('"').upper()
            # FIRST-LINE VAULT EXCLUSION GUARD (SPLIT_PROTOCOL.md)
            if harpe_bucket(seq) >= 2:
                continue
            if seq in rep1_scores:
                seqs.append(seq)
                y_raw.append(0.5 * (rep1_scores[seq] + float(parts[6])))

    X_all = np.array([[BASE_MAP[c] for c in s] for s in seqs], dtype=np.int32)
    y_all = np.array(y_raw, dtype=np.float64)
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
        "n_rep1_vault_skipped": n_vault,
    }


def run_harpe_positive_control(projector: ACM4x4Projector, max_n: int = 15000) -> Dict:
    print("=== Part A: HARPE DPR (+17..+35) DEV Positive Control (Raw Skewed Score, Zero Manual Log!) ===")
    t0 = time.time()
    d = load_harpe_dev(max_n=max_n, seed=42)
    X, y_raw = d["X"], d["y_raw"]
    N, L = X.shape
    print(f"  Loaded HARPE DEV: N_used={N} / N_dev_full={d['n_dev_full']} (vault skipped={d['n_rep1_vault_skipped']}), L={L}, y_raw range=[{y_raw.min():.3f}, {y_raw.max():.3f}]")

    n_boot = 300
    xi = np.random.default_rng(777).choice(np.array([-1.0, 1.0]), size=(N, n_boot))

    r_anova = run_weft_anova(X, y_raw, n_boot=n_boot, seed=42, log_transform=False, xi=xi)
    r_log = run_weft_anova(X, y_raw, n_boot=n_boot, seed=42, log_transform=True, xi=xi)
    r_carl = run_carlson_rank_inversion(X, y_raw)
    oof = fit_oof_sim(X, y_raw, n_folds=5, seed=42)
    r_ge = run_ge_weft(X, y_raw, oof=oof, n_boot=n_boot, seed=42, xi=xi)
    # Full p-value vector across all 171 pairs for exact pair-by-pair partitioning!
    r_acm = run_acm_l2(
        X, y_raw, projector=projector, oof=oof, use_ld_balancing=True,
        n_boot=n_boot, seed=42, xi=xi, calibrators=("gms", "envelope"), fast_max_only=False,
    )

    p_an = r_anova["p_fwer"] <= 0.05
    p_lg = r_log["p_fwer"] <= 0.05
    p_ca = r_carl["p_fwer"] <= 0.05
    p_ge = r_ge["p_fwer"] <= 0.05
    p_ac = r_acm["calibrators"]["envelope"]["p_fwer"] <= 0.05

    # Partitioning!
    n_removable_global = int(np.sum(p_an & (~p_ge) & (~p_ac)))
    n_ge_only = int(np.sum(p_ge & (~p_ac)))
    n_acm_cert = int(np.sum(p_ac))
    pairs = r_ge["pairs"]
    top_acm = [
        {"dpr_pos": [int(pairs[k][0] + 17), int(pairs[k][1] + 17)],
         "sep": int(pairs[k][1] - pairs[k][0]),
         "T_acm": round(float(r_acm["t_obs"][k]), 2),
         "p_acm_env": round(float(r_acm["calibrators"]["envelope"]["p_fwer"][k]), 4),
         "T_ge": round(float(r_ge["t_obs"][k]), 2),
         "p_ge": round(float(r_ge["p_fwer"][k]), 4)}
        for k in np.argsort(-r_acm["t_obs"])[:10]
    ]

    # Shuffled-label negative control on HARPE DEV!
    rng_s = np.random.default_rng(999)
    y_shuf = rng_s.permutation(y_raw)
    oof_s = fit_oof_sim(X, y_shuf, n_folds=5, seed=999)
    r_ge_s = run_ge_weft(X, y_shuf, oof=oof_s, n_boot=n_boot, seed=999, xi=xi)
    r_acm_s = run_acm_l2(
        X, y_shuf, projector=projector, oof=oof_s, use_ld_balancing=True,
        n_boot=n_boot, seed=999, xi=xi, calibrators=("envelope",), fast_max_only=True,
    )

    print(
        f"  [HARPE DPR RAW score, 171 pairs] ANOVA={int(p_an.sum())}, Log-ANOVA={int(p_lg.sum())}, "
        f"Carlson={int(p_ca.sum())} | GE-WEFT={int(p_ge.sum())}, ACM-L2(env)={n_acm_cert}"
    )
    print(
        f"    3-Way Partition: Removable Global Curvature={n_removable_global}, "
        f"Shared-Link Order-Preserving (GE only)={n_ge_only}, Certified Non-Removable (ACM-L2)={n_acm_cert}"
    )
    print(
        f"    Shuffled-Label Null on HARPE DEV: GE min_p={r_ge_s['min_p_fwer']:.3f}, "
        f"ACM-L2(env) min_p={r_acm_s['calibrators']['envelope']['min_p_fwer']:.3f}"
    )
    print("    Top 6 Certified Non-Removable HARPE DPR pairs:", top_acm[:6])

    return {
        "n_used": N,
        "n_dev_full": d["n_dev_full"],
        "hits_fwer_005": {
            "WEFT_ANOVA_raw": int(p_an.sum()),
            "Log_ANOVA": int(p_lg.sum()),
            "Carlson_2x2": int(p_ca.sum()),
            "GE_WEFT": int(p_ge.sum()),
            "ACM_L2_gms": int(np.sum(r_acm["calibrators"]["gms"]["p_fwer"] <= 0.05)),
            "ACM_L2_envelope": n_acm_cert,
        },
        "partition_171_pairs": {
            "removable_global_curvature_only": n_removable_global,
            "shared_link_order_preserving_only": n_ge_only,
            "certified_non_removable_acm": n_acm_cert,
        },
        "top_acm_certified": top_acm,
        "shuffled_null": {
            "ge_min_p": float(r_ge_s["min_p_fwer"]),
            "acm_env_min_p": float(r_acm_s["calibrators"]["envelope"]["min_p_fwer"]),
        },
        "elapsed_sec": time.time() - t0,
    }


def load_arm1b_psph_dev(bed_path: Path, fna_path: Path, d_thin: int = 100, max_n: int = 20000) -> Dict:
    """Load strictly DEV strain Psph (NC_005773.3) + strand A-sites from Dorado WGA BED."""
    for bad in ARM1B_FORBIDDEN:
        if bad in str(bed_path) or bad in str(fna_path):
            raise RuntimeError(f"VAULT GUARD TRIGGERED on {bed_path} / {fna_path}")

    # Load NC_005773.3 sequence
    seq_parts = []
    in_chr = False
    with gzip.open(fna_path, "rt", encoding="utf-8") as fh:
        for ln in fh:
            if ln.startswith(">"):
                in_chr = "NC_005773.3" in ln
            elif in_chr:
                seq_parts.append(ln.strip().upper())
    ref_seq = "".join(seq_parts)
    assert len(ref_seq) > 5_000_000, f"Unexpected Psph length: {len(ref_seq)}"

    # Parse + strand 6mA rows on NC_005773.3 with coverage >= 10
    pts = []
    with bed_path.open("rt", encoding="utf-8") as fh:
        for ln in fh:
            parts = ln.split("\t")
            if len(parts) < 11:
                continue
            if "NC_005773.3" not in parts[0]:
                continue
            # Check strand and mod code 'a' (6mA)
            if parts[5] != "+" or parts[3] != "a":
                continue
            p0 = int(parts[1])
            cov = int(parts[9])
            if cov < 10 or p0 < 15 or p0 + 16 > len(ref_seq):
                continue
            if ref_seq[p0] != "A":
                continue
            frac = float(parts[10]) / 100.0
            pts.append((p0, frac))

    pts.sort(key=lambda x: x[0])
    # Spatial thinning at d_thin bp
    kept = []
    last_p = -10**9
    for p0, frac in pts:
        if p0 - last_p >= d_thin:
            w = ref_seq[p0 - 15 : p0 + 16]
            if len(w) == 31 and all(c in BASE_MAP for c in w):
                kept.append((p0, frac, w))
                last_p = p0

    # Extract the 22 outer offsets [-15..-5, +5..+15] (indices 0..10 and 20..30 of the 31-bp window)
    outer_idx = list(range(0, 11)) + list(range(20, 31))
    outer_offsets = list(range(-15, -4)) + list(range(5, 16))
    n_thinned = len(kept)
    if max_n > 0 and n_thinned > max_n:
        rng = np.random.default_rng(1448)
        sel = np.sort(rng.choice(n_thinned, size=max_n, replace=False))
        kept = [kept[i] for i in sel]

    X = np.array([[BASE_MAP[w[idx]] for idx in outer_idx] for _, _, w in kept], dtype=np.int32)
    y_raw = np.array([frac for _, frac, _ in kept], dtype=np.float64)
    return {
        "X": X,
        "y_raw": y_raw,
        "outer_offsets": outer_offsets,
        "n_raw_sites": len(pts),
        "n_thinned": n_thinned,
        "n_used": len(y_raw),
    }


def run_arm1b_zeroing_test(projector: ACM4x4Projector, max_n: int = 15000) -> Dict:
    print("\n=== Part B: weft-microbe Arm 1B (Psph Dorado WGA, DEV ONLY, Zero Manual Log!) ===")
    bed_path = SCRATCH_ARM1B / "Psph_WGA_Dorado.bed"
    fna_path = SCRATCH_ARM1B / "Psph.fna.gz"
    if not bed_path.exists():
        # Check if partial file has >= 50 MB (still valid early-chrom DEV prefix if Zenodo is slow)
        part_path = SCRATCH_ARM1B / "Psph_WGA_Dorado.bed.part"
        if part_path.exists() and part_path.stat().st_size >= 20_000_000:
            print(f"  NOTE: Using partial Zenodo stream ({part_path.stat().st_size / 1e6:.1f} MB) for quick DEV check")
            bed_path = part_path
        else:
            print("  SKIPPED: Psph_WGA_Dorado.bed not yet staged")
            return {"status": "not_staged"}

    t0 = time.time()
    d = load_arm1b_psph_dev(bed_path, fna_path, d_thin=100, max_n=max_n)
    X, y_raw = d["X"], d["y_raw"]
    N, L = X.shape
    print(f"  Loaded Psph WGA DEV: N_used={N} (thinned={d['n_thinned']}, raw={d['n_raw_sites']}), L={L} outer offsets (231 pairs), mean y_raw={y_raw.mean():.4f}")

    n_boot = 250
    xi = np.random.default_rng(1448).choice(np.array([-1.0, 1.0]), size=(N, n_boot))

    r_anova = run_weft_anova(X, y_raw, n_boot=n_boot, seed=1448, log_transform=False, xi=xi)
    r_log = run_weft_anova(X, y_raw, n_boot=n_boot, seed=1448, log_transform=True, xi=xi)
    r_carl = run_carlson_rank_inversion(X, y_raw)
    oof = fit_oof_sim(X, y_raw, n_folds=5, seed=1448)
    r_ge = run_ge_weft(X, y_raw, oof=oof, n_boot=n_boot, seed=1448, xi=xi)
    r_acm = run_acm_l2(
        X, y_raw, projector=projector, oof=oof, use_ld_balancing=True,
        n_boot=n_boot, seed=1448, xi=xi, calibrators=("gms", "envelope"), fast_max_only=False,
    )

    hits = {
        "WEFT_ANOVA_raw": int(np.sum(r_anova["p_fwer"] <= 0.05)),
        "Log_ANOVA": int(np.sum(r_log["p_fwer"] <= 0.05)),
        "Carlson_2x2": int(np.sum(r_carl["p_fwer"] <= 0.05)),
        "GE_WEFT": int(np.sum(r_ge["p_fwer"] <= 0.05)),
        "ACM_L2_gms": int(np.sum(r_acm["calibrators"]["gms"]["p_fwer"] <= 0.05)),
        "ACM_L2_envelope": int(np.sum(r_acm["calibrators"]["envelope"]["p_fwer"] <= 0.05)),
    }
    print(
        f"  [Arm 1B Psph WGA DEV, 231 outer pairs, ZERO manual log()] "
        f"WEFT_ANOVA_raw={hits['WEFT_ANOVA_raw']}/231 (oracle-fail!), Log_ANOVA={hits['Log_ANOVA']}/231, "
        f"Carlson={hits['Carlson_2x2']}/231 | GE_WEFT={hits['GE_WEFT']}/231, "
        f"ACM_L2(gms)={hits['ACM_L2_gms']}/231, ACM_L2(env)={hits['ACM_L2_envelope']}/231"
    )
    return {
        "bed_used": bed_path.name,
        "n_used": N,
        "n_thinned": d["n_thinned"],
        "n_pairs": len(r_ge["pairs"]),
        "hits_fwer_005": hits,
        "min_p_fwer": {
            "WEFT_ANOVA_raw": float(r_anova["min_p_fwer"]),
            "GE_WEFT": float(r_ge["min_p_fwer"]),
            "ACM_L2_envelope": float(r_acm["calibrators"]["envelope"]["min_p_fwer"]),
        },
        "elapsed_sec": time.time() - t0,
    }


def main() -> None:
    projector = ACM4x4Projector(use_c=True)
    res = {
        "harpe_dpr_dev": run_harpe_positive_control(projector, max_n=15000),
        "arm1b_psph_wga_dev": run_arm1b_zeroing_test(projector, max_n=15000),
    }
    out_path = RESULTS_DIR / "v01_real_dev_smoke.json"
    out_path.write_text(json.dumps(res, indent=2))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
