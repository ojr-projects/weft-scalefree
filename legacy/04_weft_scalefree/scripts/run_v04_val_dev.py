#!/usr/bin/env python3
"""WEFT-ScaleFree (Track 04) Frozen Confirmatory VAL_DEV Runner (AUDIT 1 Pass 3, T04-S14).

Executes the exact pre-registered H1-H4 endpoints (splits/SPLIT_PROTOCOL.md §4)
using the audited, frozen v0.4 engine (scalefree_engine.py, acm_cone.py,
run_v04_real_dev.py) with hard-coded frozen parameters, pair lists, seeds, and
first-line vault guards.

MODES:
  1. Dry-run on DEV (allowed before AUDIT 1 GO):
       python3 workspaces/04_weft_scalefree/scripts/run_v04_val_dev.py --split dev
     Writes: workspaces/04_weft_scalefree/results/v04_val_dev_dryrun.json
     Reproduces the committed v04_real_dev_climb.json H1/H2/H3/H4 numbers.

  2. One-shot confirmatory VAL_DEV (ONLY after AUDIT 1 GO; HALTED in weft-hillclimb
     for merged-repo execution per O.J.R. directive):
       python3 workspaces/04_weft_scalefree/scripts/run_v04_val_dev.py --split val_dev --confirm-audit1-go
     Writes: workspaces/04_weft_scalefree/results/v05_val_dev.json (refuses to overwrite).

VAULT GUARDS (FIRST LINE OF EVERY LOADER):
  - HARPE DPR: bucket == 3 (VAULT_FINAL) is ALWAYS skipped first; --split dev selects
    bucket in {0, 1}; --split val_dev selects bucket == 2 only.
  - Wong 2018: bucket == 3 (VAULT_FINAL) is ALWAYS skipped first; --split dev selects
    bucket in {0, 1}; --split val_dev selects bucket == 2 only.
  - Arm-1B: VAULT_FINAL tokens ("BCWT", "BCWGA", "kp_wgs", "kp_wga") ALWAYS abort;
    --split dev also aborts on ("DC3000", "NC_004578") and parses Psph NC_005773.3;
    --split val_dev relaxes ONLY DC3000/NC_004578, verifies Zenodo record 15165726
    MD5 (dc3fe048bba8a98f27deade67a21e178), and records SHA256 before parsing.
"""

from __future__ import annotations

import argparse
import csv
import gc
import gzip
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from acm_cone import ACM4x4Projector
from run_v01_real_arm1b import BASE_MAP, HARPE_DIR, SCRATCH_ARM1B, harpe_bucket
from run_v02_real_dev import RNA_MAP, WONG_BIO_POS, WONG_PATH, WONG_VAR_IDXS, wong_bucket
from run_v04_real_dev import run_nested_cv_harpe, run_nested_cv_wong
from scalefree_engine import (
    fit_oof_sim,
    run_acm_l2,
    run_carlson_rank_inversion,
    run_weft_anova,
)

RESULTS_DIR = SCRIPT_DIR.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# =============================================================================
# Frozen Pre-Registered Constants (splits/SPLIT_PROTOCOL.md §4)
# =============================================================================

H1_FROZEN_TOP10: List[List[int]] = [
    [17, 18], [18, 19], [27, 29], [29, 30], [30, 31],
    [26, 27], [19, 20], [34, 35], [31, 32], [32, 33],
]
H1_N_BOOT: int = 300
H1_SEED: int = 42
H1_XI_SEED: int = 777

H2_FROZEN_6: List[List[int]] = [
    [3, 4], [-2, -1], [5, 6], [-3, -1], [-3, 3], [-3, -2],
]
H2_N_BOOT: int = 300
H2_SEED: int = 42

H3_SEED: int = 42
H3_HARPE_RAND_DRAWS: int = 5
H3_WONG_RAND_DRAWS: int = 20

H4_MAX_N: int = 15000
H4_D_THIN: int = 100
H4_N_BOOT: int = 250
H4_SEED: int = 1448

# Zenodo record 15165726 & NCBI GCF_000007805.1 metadata for VAL_DEV Arm-1B
DC3000_BED_SOURCE_URL = "https://zenodo.org/api/records/15165726/files/DC3000WGA_Dorado.bed/content"
DC3000_BED_EXPECTED_MD5 = "dc3fe048bba8a98f27deade67a21e178"
DC3000_FNA_SOURCE_URL = (
    "https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/007/805/"
    "GCF_000007805.1_ASM780v1/GCF_000007805.1_ASM780v1_genomic.fna.gz"
)

VAULT_FINAL_ARM1B_TOKENS = ("BCWT", "BCWGA", "kp_wgs", "kp_wga")
DEV_EXTRA_FORBIDDEN_ARM1B_TOKENS = ("DC3000", "NC_004578")


# =============================================================================
# Provenance Helpers (T04-S16)
# =============================================================================

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_provenance() -> Dict:
    repo_root = SCRIPT_DIR.parents[2]
    try:
        git_head = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(repo_root), text=True
        ).strip()
    except Exception:
        git_head = "unknown"
    try:
        porcelain = subprocess.check_output(
            ["git", "status", "--porcelain", "--", "workspaces/04_weft_scalefree"],
            cwd=str(repo_root),
            text=True,
        ).splitlines()
    except Exception:
        porcelain = ["<git status unavailable>"]

    self_path = Path(__file__).resolve()
    import_files = [
        "scalefree_engine.py",
        "acm_cone.py",
        "acm_cone_3way.py",
        "run_v01_real_arm1b.py",
        "run_v02_real_dev.py",
        "run_v04_real_dev.py",
    ]
    return {
        "git_head": git_head,
        "workspace_dirty": len(porcelain) > 0,
        "git_status_porcelain": porcelain,
        "script_path": str(self_path.relative_to(repo_root)),
        "script_sha256": sha256_file(self_path),
        "import_sha256": {f: sha256_file(SCRIPT_DIR / f) for f in import_files},
    }


# =============================================================================
# Guarded Split Loaders (First-Line VAULT_FINAL Exclusion)
# =============================================================================

def load_harpe_split(split: str) -> Dict:
    """Load HARPE DPR split: dev (bucket in {0,1}) or val_dev (bucket == 2).
    bucket == 3 (VAULT_FINAL) is ALWAYS skipped on line 1."""
    assert split in ("dev", "val_dev")
    rep1_path = HARPE_DIR / "GSM4144994_DPR_cell_rep1.txt.gz"
    rep2_path = HARPE_DIR / "GSM4144995_DPR_cell_rep2.txt.gz"
    rep1_scores: Dict[str, float] = {}
    n_vault_final = 0
    n_other_split = 0

    with gzip.open(rep1_path, "rt", encoding="utf-8") as fh:
        _ = fh.readline()
        for ln in fh:
            parts = ln.strip().split()
            if len(parts) < 7:
                continue
            seq = parts[1].strip('"').upper()
            b = harpe_bucket(seq)
            # FIRST-LINE VAULT_FINAL EXCLUSION GUARD
            if b == 3:
                n_vault_final += 1
                continue
            if split == "dev" and b >= 2:
                n_other_split += 1
                continue
            if split == "val_dev" and b != 2:
                n_other_split += 1
                continue
            if len(seq) != 19 or any(c not in BASE_MAP for c in seq):
                continue
            rep1_scores[seq] = float(parts[6])

    seqs: List[str] = []
    y_raw: List[float] = []
    has_zero_rep: List[bool] = []
    with gzip.open(rep2_path, "rt", encoding="utf-8") as fh:
        _ = fh.readline()
        for ln in fh:
            parts = ln.strip().split()
            if len(parts) < 7:
                continue
            seq = parts[1].strip('"').upper()
            b = harpe_bucket(seq)
            # FIRST-LINE VAULT_FINAL EXCLUSION GUARD
            if b == 3:
                continue
            if split == "dev" and b >= 2:
                continue
            if split == "val_dev" and b != 2:
                continue
            if seq in rep1_scores:
                s1 = rep1_scores[seq]
                s2 = float(parts[6])
                seqs.append(seq)
                y_raw.append(0.5 * (s1 + s2))
                has_zero_rep.append((s1 == 0.0) or (s2 == 0.0))

    X = np.array([[BASE_MAP[c] for c in s] for s in seqs], dtype=np.int32)
    y = np.array(y_raw, dtype=np.float64)
    zero_mask = np.array(has_zero_rep, dtype=bool)
    return {
        "X": X,
        "y": y,
        "has_zero_rep": zero_mask,
        "n_used": int(len(y)),
        "n_rep1_vault_final_skipped": int(n_vault_final),
        "n_rep1_other_split_skipped": int(n_other_split),
        "frac_zero_in_ge1_rep": round(float(np.mean(zero_mask)), 4) if len(zero_mask) else 0.0,
        "rep1_sha256": sha256_file(rep1_path),
        "rep2_sha256": sha256_file(rep2_path),
    }


def load_wong_split(locus: str, split: str) -> Dict:
    """Load Wong 2018 5'SS GU split: dev (bucket in {0,1}) or val_dev (bucket == 2).
    bucket == 3 (VAULT_FINAL) is ALWAYS skipped on line 1."""
    assert split in ("dev", "val_dev")
    seqs_x: List[List[int]] = []
    ys: List[float] = []
    n_vault_final = 0
    n_other_split = 0
    n_nan = 0
    with WONG_PATH.open("rt", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            ss = row["ss"].strip().upper()
            b = wong_bucket(ss)
            # FIRST-LINE VAULT_FINAL EXCLUSION GUARD
            if b == 3:
                n_vault_final += 1
                continue
            if split == "dev" and b >= 2:
                n_other_split += 1
                continue
            if split == "val_dev" and b != 2:
                n_other_split += 1
                continue
            if len(ss) != 9 or ss[3] != "G" or ss[4] != "U":
                continue
            val_s = row[locus].strip()
            if val_s in ("", "NA", "nan", "NaN"):
                n_nan += 1
                continue
            val = float(val_s)
            if not np.isfinite(val):
                n_nan += 1
                continue
            seqs_x.append([RNA_MAP[ss[p]] for p in WONG_VAR_IDXS])
            ys.append(val)

    X = np.asarray(seqs_x, dtype=np.int32)
    y = np.asarray(ys, dtype=np.float64)
    return {
        "X": X,
        "y": y,
        "n_used": int(len(y)),
        "n_vault_final_skipped": int(n_vault_final),
        "n_other_split_skipped": int(n_other_split),
        "n_nan_skipped": int(n_nan),
        "frac_floor_005": round(float(np.mean(y <= 0.05)), 4) if len(y) else 0.0,
        "frac_ceil_095": round(float(np.mean(y >= 0.95)), 4) if len(y) else 0.0,
        "wong_sha256": sha256_file(WONG_PATH),
    }


def load_arm1b_split(
    split: str,
    bed_path: Optional[Path] = None,
    fna_path: Optional[Path] = None,
    d_thin: int = H4_D_THIN,
    max_n: int = H4_MAX_N,
) -> Dict:
    """Load Arm-1B Dorado WGA split with strict VAULT_FINAL exclusion.
    - dev: Psph (NC_005773.3), aborts on DC3000/NC_004578/BCWT/BCWGA/kp_wgs/kp_wga.
    - val_dev: DC3000 (NC_004578.1), aborts on BCWT/BCWGA/kp_wgs/kp_wga, verifies
      Zenodo record 15165726 MD5 and records SHA256 before parsing a single row."""
    assert split in ("dev", "val_dev")
    if split == "dev":
        if bed_path is None:
            full_p = SCRATCH_ARM1B / "Psph_WGA_Dorado.bed"
            bed_path = full_p if full_p.exists() else (SCRATCH_ARM1B / "Psph_WGA_Dorado.bed.part")
        if fna_path is None:
            fna_path = SCRATCH_ARM1B / "Psph.fna.gz"
        forbidden = VAULT_FINAL_ARM1B_TOKENS + DEV_EXTRA_FORBIDDEN_ARM1B_TOKENS
        target_contig = "NC_005773.3"
    else:
        if bed_path is None:
            bed_path = SCRATCH_ARM1B / "DC3000WGA_Dorado.bed"
        if fna_path is None:
            fna_path = SCRATCH_ARM1B / "DC3000.fna.gz"
        forbidden = VAULT_FINAL_ARM1B_TOKENS
        target_contig = "NC_004578.1"

    # FIRST-LINE VAULT GUARD ON PATHS
    for bad in forbidden:
        if bad in str(bed_path) or bad in str(fna_path):
            raise RuntimeError(f"VAULT GUARD TRIGGERED ({split}) on {bed_path} / {fna_path}")

    if not bed_path.exists() or not fna_path.exists():
        raise FileNotFoundError(
            f"Missing Arm-1B files for split={split}: bed={bed_path} (exists={bed_path.exists()}), "
            f"fna={fna_path} (exists={fna_path.exists()}). "
            f"Sources: bed={DC3000_BED_SOURCE_URL}, fna={DC3000_FNA_SOURCE_URL}"
        )

    # Record hashes BEFORE parsing a single row
    bed_sha256 = sha256_file(bed_path)
    bed_md5 = md5_file(bed_path)
    fna_sha256 = sha256_file(fna_path)
    if split == "val_dev" and bed_md5 != DC3000_BED_EXPECTED_MD5:
        raise RuntimeError(
            f"DC3000WGA_Dorado.bed MD5 mismatch! Got {bed_md5}, expected {DC3000_BED_EXPECTED_MD5} "
            f"(Zenodo record 15165726)."
        )

    # Parse reference chromosome
    seq_parts: List[str] = []
    in_chr = False
    with gzip.open(fna_path, "rt", encoding="utf-8") as fh:
        for ln in fh:
            if ln.startswith(">"):
                for bad in forbidden:
                    if bad in ln:
                        raise RuntimeError(f"VAULT GUARD TRIGGERED on FASTA header: {ln.strip()}")
                in_chr = target_contig in ln
            elif in_chr:
                seq_parts.append(ln.strip().upper())
    ref_seq = "".join(seq_parts)
    assert len(ref_seq) > 5_000_000, f"Unexpected {target_contig} length: {len(ref_seq)}"

    # Parse + strand 6mA rows with coverage >= 10
    pts: List[Tuple[int, float]] = []
    with bed_path.open("rt", encoding="utf-8") as fh:
        for ln in fh:
            parts = ln.split("\t")
            if len(parts) < 11:
                continue
            chrom = parts[0]
            for bad in forbidden:
                if bad in chrom:
                    raise RuntimeError(f"VAULT GUARD TRIGGERED on BED contig: {chrom}")
            if target_contig not in chrom:
                continue
            if parts[5] != "+" or parts[3] != "a":
                continue
            p0 = int(parts[1])
            cov = int(parts[9])
            if cov < 10 or p0 < 15 or p0 + 16 > len(ref_seq):
                continue
            if ref_seq[p0] != "A":
                continue
            pts.append((p0, float(parts[10]) / 100.0))

    pts.sort(key=lambda x: x[0])
    kept = []
    last_p = -10**9
    for p0, frac in pts:
        if p0 - last_p >= d_thin:
            w = ref_seq[p0 - 15 : p0 + 16]
            if len(w) == 31 and all(c in BASE_MAP for c in w):
                kept.append((p0, frac, w))
                last_p = p0

    outer_idx = list(range(0, 11)) + list(range(20, 31))
    outer_offsets = list(range(-15, -4)) + list(range(5, 16))
    n_thinned = len(kept)
    if max_n > 0 and n_thinned > max_n:
        rng = np.random.default_rng(H4_SEED)
        sel = np.sort(rng.choice(n_thinned, size=max_n, replace=False))
        kept = [kept[i] for i in sel]

    X = np.array([[BASE_MAP[w[idx]] for idx in outer_idx] for _, _, w in kept], dtype=np.int32)
    y_raw = np.array([frac for _, frac, _ in kept], dtype=np.float64)
    return {
        "X": X,
        "y": y_raw,
        "outer_offsets": outer_offsets,
        "target_contig": target_contig,
        "bed_file": bed_path.name,
        "bed_is_partial_prefix": bed_path.name.endswith(".part"),
        "bed_bytes": int(bed_path.stat().st_size),
        "bed_sha256": bed_sha256,
        "bed_md5": bed_md5,
        "fna_sha256": fna_sha256,
        "n_raw_sites": int(len(pts)),
        "n_thinned": int(n_thinned),
        "n_used": int(len(y_raw)),
    }


# =============================================================================
# Pre-Registered Endpoint Runners (H1, H2, H3, H4)
# =============================================================================

def run_h1_harpe(d_harpe: Dict, proj_2way: ACM4x4Projector) -> Dict:
    t0 = time.time()
    X, y = d_harpe["X"], d_harpe["y"]
    N, L = X.shape
    xi = np.random.default_rng(H1_XI_SEED).choice(
        np.array([-1, 1], dtype=np.int8), size=(N, H1_N_BOOT)
    )
    oof1 = fit_oof_sim(X, y, n_folds=5, n_knots=24, seed=H1_SEED)
    r_carl_raw = run_carlson_rank_inversion(X, y, use_ld_balancing=False)
    r_carl_bal = run_carlson_rank_inversion(X, y, oof=oof1, use_ld_balancing=True)
    r_acm = run_acm_l2(
        X, y, projector=proj_2way, oof=oof1, use_ld_balancing=True,
        n_boot=H1_N_BOOT, seed=H1_SEED, xi=xi,
        calibrators=("plugin", "gms", "envelope"), fast_max_only=False,
    )

    pairs = r_acm["pairs"]
    p_ac = r_acm["calibrators"]["envelope"]["p_fwer"] <= 0.05
    p_ca = r_carl_raw["p_fwer"] <= 0.05
    p_cb = r_carl_bal["p_fwer"] <= 0.05

    cert_pairs = [
        [int(pairs[k][0] + 17), int(pairs[k][1] + 17)]
        for k in np.argsort(-r_acm["t_obs"])
        if p_ac[k]
    ]
    cert_set = {tuple(p) for p in cert_pairs}
    replicated_top10 = [p for p in H1_FROZEN_TOP10 if tuple(p) in cert_set]

    n_acm = int(p_ac.sum())
    n_carl_raw = int(p_ca.sum())
    n_carl_bal = int(p_cb.sum())
    n_rep = len(replicated_top10)

    # Pre-registered H1 decision rule (amended per T04-S15.2: beats BOTH raw & balanced Carlson)
    h1_pass = bool((n_rep >= 8) and (n_acm > n_carl_raw) and (n_acm > n_carl_bal))

    # Secondary/diagnostic plasmid-junction (+17/+35) vs strictly interior (+18..+34) breakdown
    # (docs/CROSS_FEED_NOTES.md §2; secondary diagnostic only, cannot rescue primary H1)
    n_junc = sum(1 for a, b in cert_pairs if a == 17 or b == 35)
    n_interior = len(cert_pairs) - n_junc
    top10_rep_interior = sum(1 for a, b in replicated_top10 if a != 17 and b != 35)

    # Secondary/diagnostic nonzero-rep sensitivity (rows with rep1 > 0 and rep2 > 0)
    nz_mask = ~d_harpe["has_zero_rep"]
    X_nz, y_nz = X[nz_mask], y[nz_mask]
    xi_nz = np.random.default_rng(H1_XI_SEED).choice(
        np.array([-1, 1], dtype=np.int8), size=(len(y_nz), H1_N_BOOT)
    )
    oof_nz = fit_oof_sim(X_nz, y_nz, n_folds=5, n_knots=24, seed=H1_SEED)
    r_acm_nz = run_acm_l2(
        X_nz, y_nz, projector=proj_2way, oof=oof_nz, use_ld_balancing=True,
        n_boot=H1_N_BOOT, seed=H1_SEED, xi=xi_nz,
        calibrators=("envelope",), fast_max_only=False,
    )
    p_ac_nz = r_acm_nz["calibrators"]["envelope"]["p_fwer"] <= 0.05
    cert_nz = [
        [int(pairs[k][0] + 17), int(pairs[k][1] + 17)]
        for k in np.argsort(-r_acm_nz["t_obs"])
        if p_ac_nz[k]
    ]
    n_nz_interior = sum(1 for a, b in cert_nz if a != 17 and b != 35)

    return {
        "n_used": int(N),
        "frozen_top10": H1_FROZEN_TOP10,
        "replicated_top10": replicated_top10,
        "n_top10_replicated": n_rep,
        "hits_fwer_005": {
            "ACM_L2_plugin": int(np.sum(r_acm["calibrators"]["plugin"]["p_fwer"] <= 0.05)),
            "ACM_L2_gms": int(np.sum(r_acm["calibrators"]["gms"]["p_fwer"] <= 0.05)),
            "ACM_L2_envelope": n_acm,
            "Carlson_2x2_raw": n_carl_raw,
            "Carlson_2x2_weft_bal": n_carl_bal,
        },
        "acm_certified_order2_dpr_pos": cert_pairs,
        "h1_pass": h1_pass,
        "secondary_diagnostic_junction_and_zero_rep": {
            "note": "Secondary diagnostic only (docs/CROSS_FEED_NOTES.md §2); cannot rescue primary H1.",
            "n_certified_strictly_interior_18_34": int(n_interior),
            "n_certified_touching_junction_17_35": int(n_junc),
            "replicated_top10_strictly_interior": int(top10_rep_interior),
            "frac_zero_in_ge1_rep": d_harpe["frac_zero_in_ge1_rep"],
            "nonzero_both_reps_n": int(len(y_nz)),
            "nonzero_both_reps_acm_env_hits": int(len(cert_nz)),
            "nonzero_both_reps_interior_hits": int(n_nz_interior),
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }


def run_h2_wong_smn1(d_smn1: Dict, proj_2way: ACM4x4Projector) -> Dict:
    t0 = time.time()
    X, y = d_smn1["X"], d_smn1["y"]
    N = len(y)
    tag = "smn1_9nt_GU"
    tag_seed = 2018 + (int(hashlib.sha256(tag.encode("utf-8")).hexdigest()[:8], 16) % 10000)
    xi = np.random.default_rng(tag_seed).choice(
        np.array([-1, 1], dtype=np.int8), size=(N, H2_N_BOOT)
    )
    oof1 = fit_oof_sim(X, y, n_folds=5, n_knots=24, seed=H2_SEED)
    r_carl_raw = run_carlson_rank_inversion(X, y, use_ld_balancing=False)
    r_carl_bal = run_carlson_rank_inversion(X, y, oof=oof1, use_ld_balancing=True)
    r_acm = run_acm_l2(
        X, y, projector=proj_2way, oof=oof1, use_ld_balancing=True,
        n_boot=H2_N_BOOT, seed=H2_SEED, xi=xi,
        calibrators=("plugin", "gms", "envelope"), fast_max_only=False,
    )

    pairs = r_acm["pairs"]
    p_ac = r_acm["calibrators"]["envelope"]["p_fwer"] <= 0.05
    p_ca = r_carl_raw["p_fwer"] <= 0.05
    p_cb = r_carl_bal["p_fwer"] <= 0.05

    cert_pairs = [
        [WONG_BIO_POS[pairs[k][0]], WONG_BIO_POS[pairs[k][1]]]
        for k in np.argsort(-r_acm["t_obs"])
        if p_ac[k]
    ]
    cert_set = {tuple(p) for p in cert_pairs}
    replicated_6 = [p for p in H2_FROZEN_6 if tuple(p) in cert_set]

    n_acm = int(p_ac.sum())
    n_carl_raw = int(p_ca.sum())
    n_carl_bal = int(p_cb.sum())
    n_rep = len(replicated_6)

    # Pre-registered H2 decision rule (amended per T04-S15.2: >= BOTH raw & balanced Carlson)
    h2_pass = bool((n_rep >= 3) and (n_acm >= n_carl_raw) and (n_acm >= n_carl_bal))

    return {
        "n_used": int(N),
        "frozen_6": H2_FROZEN_6,
        "replicated_6": replicated_6,
        "n_frozen6_replicated": n_rep,
        "hits_fwer_005": {
            "ACM_L2_plugin": int(np.sum(r_acm["calibrators"]["plugin"]["p_fwer"] <= 0.05)),
            "ACM_L2_gms": int(np.sum(r_acm["calibrators"]["gms"]["p_fwer"] <= 0.05)),
            "ACM_L2_envelope": n_acm,
            "Carlson_2x2_raw": n_carl_raw,
            "Carlson_2x2_weft_bal": n_carl_bal,
        },
        "acm_certified_pairs_pos": cert_pairs,
        "h2_pass": h2_pass,
        "elapsed_sec": round(time.time() - t0, 1),
    }


def run_h3_nested_cv(d_harpe: Dict, d_brca2: Dict, d_smn1: Dict) -> Dict:
    """Method-agnostic within-split nested 5-fold CV (T04-S15.1, T04-S15.3, T04-S19)."""
    t0 = time.time()
    cv_brca2 = run_nested_cv_wong(d_brca2["X"], d_brca2["y"], seed=H3_SEED, n_rand_draws=H3_WONG_RAND_DRAWS)
    cv_smn1 = run_nested_cv_wong(d_smn1["X"], d_smn1["y"], seed=H3_SEED, n_rand_draws=H3_WONG_RAND_DRAWS)
    cv_harpe = run_nested_cv_harpe(d_harpe["X"], d_harpe["y"], seed=H3_SEED, n_rand_draws=H3_HARPE_RAND_DRAWS)

    # T04-S19: rename HARPE M7 arm from *_GE3 to *_score (it uses a diagonal-variance residual score)
    if "M7_O2_plus_infold_top5_GE3" in cv_harpe["arms"]:
        cv_harpe["arms"]["M7_O2_plus_infold_top5_score"] = cv_harpe["arms"].pop("M7_O2_plus_infold_top5_GE3")

    def _extract_contrasts(cv: Dict, m3_key: str, m5_key: str) -> Dict:
        arms = cv["arms"]
        d_m3_m2 = round(-arms["M2_SIM_O1"]["delta_vs_all_O2"], 5)
        se_m3_m2 = arms["M2_SIM_O1"]["delta_fold_se"]
        d_m5_m3 = arms[m5_key]["delta_vs_all_O2"]
        se_m5_m3 = arms[m5_key]["delta_fold_se"]
        d_m5_m4 = round(arms[m5_key]["mean_r2"] - arms["M4_O2_plus_3mer_counts"]["mean_r2"], 5)
        se_m5_m4_upper = round(
            float(np.hypot(arms[m5_key]["delta_fold_se"], arms["M4_O2_plus_3mer_counts"]["delta_fold_se"])), 5
        )
        return {
            "delta_M3_minus_M2": d_m3_m2,
            "delta_M3_minus_M2_fold_se": se_m3_m2,
            "delta_M5_minus_M3": d_m5_m3,
            "delta_M5_minus_M3_fold_se": se_m5_m3,
            "delta_M5_minus_M4": d_m5_m4,
            "delta_M5_minus_M4_se_upper": se_m5_m4_upper,
        }

    c_harpe = _extract_contrasts(cv_harpe, "M3_all_171_O2", "M5_O2_plus_all_17_contig_O3")
    c_brca2 = _extract_contrasts(cv_brca2, "M3_all_21_O2", "M5_O2_plus_all_35_O3")
    c_smn1 = _extract_contrasts(cv_smn1, "M3_all_21_O2", "M5_O2_plus_all_35_O3")

    # Pre-registered H3 decision rule (amended per T04-S15.1: add M5 - M4 > 0 on HARPE & smn1)
    o2_pass = (
        (c_harpe["delta_M3_minus_M2"] > 0.05)
        and (c_brca2["delta_M3_minus_M2"] > 0.05)
        and (c_smn1["delta_M3_minus_M2"] > 0.05)
    )
    o3_vs_o2_pass = (c_harpe["delta_M5_minus_M3"] > 0.01) and (c_smn1["delta_M5_minus_M3"] > 0.01)
    o3_vs_3mer_pass = (c_harpe["delta_M5_minus_M4"] > 0.0) and (c_smn1["delta_M5_minus_M4"] > 0.0)
    h3_pass = bool(o2_pass and o3_vs_o2_pass and o3_vs_3mer_pass)

    return {
        "claim_scope": "method_agnostic_positional_O3_signal",
        "harpe_dpr": {"contrasts": c_harpe, "nested_cv_5fold": cv_harpe},
        "wong_brca2_9nt_GU": {"contrasts": c_brca2, "nested_cv_5fold": cv_brca2},
        "wong_smn1_9nt_GU": {"contrasts": c_smn1, "nested_cv_5fold": cv_smn1},
        "subchecks": {
            "o2_gt_005_all3": bool(o2_pass),
            "o3_minus_o2_gt_001_harpe_smn1": bool(o3_vs_o2_pass),
            "o3_minus_3mer_gt_0_harpe_smn1": bool(o3_vs_3mer_pass),
        },
        "h3_pass": h3_pass,
        "elapsed_sec": round(time.time() - t0, 1),
    }


def run_h4_arm1b(d_arm1b: Dict, proj_2way: ACM4x4Projector) -> Dict:
    t0 = time.time()
    X, y = d_arm1b["X"], d_arm1b["y"]
    N = len(y)
    xi = np.random.default_rng(H4_SEED).choice(
        np.array([-1, 1], dtype=np.int8), size=(N, H4_N_BOOT)
    )
    r_anova = run_weft_anova(X, y, n_boot=H4_N_BOOT, seed=H4_SEED, log_transform=False, xi=xi)
    r_log = run_weft_anova(X, y, n_boot=H4_N_BOOT, seed=H4_SEED, log_transform=True, xi=xi)
    oof1 = fit_oof_sim(X, y, n_folds=5, n_knots=24, seed=H4_SEED)
    r_acm = run_acm_l2(
        X, y, projector=proj_2way, oof=oof1, use_ld_balancing=True,
        n_boot=H4_N_BOOT, seed=H4_SEED, xi=xi,
        calibrators=("gms", "envelope"), fast_max_only=False,
    )
    n_anova = int(np.sum(r_anova["p_fwer"] <= 0.05))
    n_log = int(np.sum(r_log["p_fwer"] <= 0.05))
    n_gms = int(np.sum(r_acm["calibrators"]["gms"]["p_fwer"] <= 0.05))
    n_env = int(np.sum(r_acm["calibrators"]["envelope"]["p_fwer"] <= 0.05))
    h4_pass = bool((n_anova >= 10) and (n_env == 0))

    return {
        "target_contig": d_arm1b["target_contig"],
        "bed_file": d_arm1b["bed_file"],
        "bed_is_partial_prefix": d_arm1b["bed_is_partial_prefix"],
        "bed_bytes": d_arm1b["bed_bytes"],
        "bed_sha256": d_arm1b["bed_sha256"],
        "bed_md5": d_arm1b["bed_md5"],
        "fna_sha256": d_arm1b["fna_sha256"],
        "n_raw_sites": d_arm1b["n_raw_sites"],
        "n_thinned": d_arm1b["n_thinned"],
        "n_used": d_arm1b["n_used"],
        "n_pairs": 231,
        "hits_fwer_005": {
            "WEFT_ANOVA_raw": n_anova,
            "Log_ANOVA": n_log,
            "ACM_L2_gms": n_gms,
            "ACM_L2_envelope": n_env,
        },
        "h4_pass": h4_pass,
        "elapsed_sec": round(time.time() - t0, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Track 04 frozen VAL_DEV confirmatory runner")
    parser.add_argument("--split", choices=("dev", "val_dev"), required=True)
    parser.add_argument("--confirm-audit1-go", action="store_true")
    parser.add_argument("--arm1b-bed", type=Path, default=None)
    parser.add_argument("--arm1b-fna", type=Path, default=None)
    args = parser.parse_args()

    # ONE-SHOT & SEAL GUARDS BEFORE ANY DATA I/O
    if args.split == "val_dev":
        if not args.confirm_audit1_go:
            raise RuntimeError(
                "SEALED: --split val_dev requires --confirm-audit1-go after AUDIT 1 GO."
            )
        out_path = RESULTS_DIR / "v05_val_dev.json"
        if out_path.exists():
            raise RuntimeError(
                f"ONE-SHOT GUARD: {out_path} already exists; refusing to overwrite."
            )
    else:
        out_path = RESULTS_DIR / "v04_val_dev_dryrun.json"

    t_start = time.time()
    prov = collect_provenance()
    proj_2way = ACM4x4Projector(use_c=True)

    print(f"=== Track 04 Frozen Confirmatory Runner (split={args.split}) ===")
    d_harpe = load_harpe_split(args.split)
    d_brca2 = load_wong_split("brca2_9nt", args.split)
    d_smn1 = load_wong_split("smn1_9nt", args.split)
    d_arm1b = load_arm1b_split(args.split, bed_path=args.arm1b_bed, fna_path=args.arm1b_fna)

    print(
        f"  Loaded ({args.split}): HARPE N={d_harpe['n_used']}, "
        f"brca2 N={d_brca2['n_used']}, smn1 N={d_smn1['n_used']}, "
        f"Arm-1B {d_arm1b['target_contig']} N={d_arm1b['n_used']} (thinned={d_arm1b['n_thinned']})"
    )

    h1 = run_h1_harpe(d_harpe, proj_2way)
    print(f"  H1 HARPE: pass={h1['h1_pass']}, rep={h1['n_top10_replicated']}/10, hits={h1['hits_fwer_005']}")
    gc.collect()

    h2 = run_h2_wong_smn1(d_smn1, proj_2way)
    print(f"  H2 Wong smn1: pass={h2['h2_pass']}, rep={h2['n_frozen6_replicated']}/6, hits={h2['hits_fwer_005']}")
    gc.collect()

    h3 = run_h3_nested_cv(d_harpe, d_brca2, d_smn1)
    print(f"  H3 Nested CV (method-agnostic O3): pass={h3['h3_pass']}, subchecks={h3['subchecks']}")
    gc.collect()

    h4 = run_h4_arm1b(d_arm1b, proj_2way)
    print(f"  H4 Arm-1B: pass={h4['h4_pass']}, hits={h4['hits_fwer_005']}")

    all_pass = bool(h1["h1_pass"] and h2["h2_pass"] and h3["h3_pass"] and h4["h4_pass"])
    payload = {
        "runner_version": "v0.4_val_dev_frozen",
        "split": args.split,
        "provenance": prov,
        "input_sha256": {
            "harpe_rep1": d_harpe["rep1_sha256"],
            "harpe_rep2": d_harpe["rep2_sha256"],
            "wong_psi_9nt": d_smn1["wong_sha256"],
            "arm1b_bed": d_arm1b["bed_sha256"],
            "arm1b_fna": d_arm1b["fna_sha256"],
        },
        "frozen_config": {
            "H1_FROZEN_TOP10": H1_FROZEN_TOP10,
            "H1_N_BOOT": H1_N_BOOT,
            "H1_SEED": H1_SEED,
            "H1_XI_SEED": H1_XI_SEED,
            "H2_FROZEN_6": H2_FROZEN_6,
            "H2_N_BOOT": H2_N_BOOT,
            "H2_SEED": H2_SEED,
            "H3_SEED": H3_SEED,
            "H3_HARPE_RAND_DRAWS": H3_HARPE_RAND_DRAWS,
            "H3_WONG_RAND_DRAWS": H3_WONG_RAND_DRAWS,
            "H4_MAX_N": H4_MAX_N,
            "H4_D_THIN": H4_D_THIN,
            "H4_N_BOOT": H4_N_BOOT,
            "H4_SEED": H4_SEED,
            "DC3000_BED_SOURCE_URL": DC3000_BED_SOURCE_URL,
            "DC3000_BED_EXPECTED_MD5": DC3000_BED_EXPECTED_MD5,
            "DC3000_FNA_SOURCE_URL": DC3000_FNA_SOURCE_URL,
        },
        "H1_harpe_order2": h1,
        "H2_wong_smn1_order2": h2,
        "H3_method_agnostic_order3_cv": h3,
        "H4_arm1b_zeroing": h4,
        "summary": {
            "H1_pass": h1["h1_pass"],
            "H2_pass": h2["h2_pass"],
            "H3_pass": h3["h3_pass"],
            "H4_pass": h4["h4_pass"],
            "all_primary_pass": all_pass,
        },
        "total_elapsed_sec": round(time.time() - t_start, 1),
    }

    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved {out_path} in {payload['total_elapsed_sec']}s | all_primary_pass={all_pass}")


if __name__ == "__main__":
    main()
