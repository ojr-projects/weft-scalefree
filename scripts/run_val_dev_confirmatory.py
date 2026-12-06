#!/usr/bin/env python3
"""Locked Unified One-Shot Confirmatory Runner (`scripts/run_val_dev_confirmatory.py`).

Evaluates ALL 7 pre-registered confirmatory families (`splits/VAL_DEV_PREREGISTRATION.md`)
strictly using the unified `src/weft_scalefree/` package:
  F1. Arm-1B Dorado WGA (DEV: Psph NC_005773.3 -> VAL_DEV: DC3000 NC_004578.1)
  F2. HARPE DPR Order-2 & 17-Contiguous Order-3 ScaleFree-Skeleton (Steer 31 decomposed)
  F3. Wong 2018 5'SS ScaleFree-Skeleton (BRCA2, SMN1, IKBKAP — all 35 triads each)
  F4. PCAWG APOBEC3A (SBS2, SBS13, + null/SBS{2,13}_ctrl_null)
  F5. Phillips CR9114 (H3 OOF R^2 + exact 2^3 Binary Conjoint on H1 & H3)
  F6. Moulana Omicron BA.1 RBD ACE2 (exact 2^3 Binary Conjoint)
  F7. Emibetuzumab PSERM Rep 2 (fair inner-CV l2_add + Harm28 + HarmPerp + null_add_proj)

MODES:
  1. SANDBOX DEV dry-run (reads ONLY DEV splits; zero held-out I/O; zero locks created):
       python3 scripts/run_val_dev_confirmatory.py --split dev
     Writes: results/v03_val_dev_dryrun.json

  2. One-shot VAL_DEV confirmatory execution (ONLY after Claude Fable AUDIT 1 GO):
       python3 scripts/run_val_dev_confirmatory.py --split val_dev --confirm-audit1-go
     Enforces BEFORE reading row 1:
       - Explicit --confirm-audit1-go flag;
       - No existing results/val_dev_confirmatory.json (one-shot no-overwrite);
       - Clean tracked git tree + full SHA256 verification of runner & src/weft_scalefree/*.py
         against splits/VAL_DEV_RUNNER_SHA256SUMS.txt;
       - Atomic O_CREAT | O_EXCL creation & fsync of splits/VAL_DEV_OPENED.lock (`T01-S19`, `T04-S21`);
       - VAL_DEV input SHA256 verification against splits/SHA256SUMS + DC3000 MD5 check.
     Writes: results/val_dev_confirmatory.json

VAULT_FINAL remains 100% SEALED and is NEVER opened in either mode.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import sys
import time
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import chi2, norm

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
SPLITS_DIR = REPO_ROOT / "splits"
RESULTS_DIR = REPO_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(SRC_DIR))

import weft_scalefree as ws
from weft_scalefree import vault_guard as vg
from weft_scalefree.conjoint import Binary3WayConjointProjector, run_acm_binary_3way
from weft_scalefree.skeleton import run_scalefree_skeleton_triads

# =============================================================================
# Frozen Pre-Registered Constants (splits/VAL_DEV_PREREGISTRATION.md)
# =============================================================================

BASE_MAP_DNA = {"A": 0, "C": 1, "G": 2, "T": 3}
BASE_MAP_RNA = {"A": 0, "C": 1, "G": 2, "U": 3}
BASE_LUT_DNA = np.full(256, -1, dtype=np.int32)
for _b, _i in BASE_MAP_DNA.items():
    BASE_LUT_DNA[ord(_b)] = _i

WONG_VAR_IDXS = [0, 1, 2, 5, 6, 7, 8]
WONG_BIO_POS = [-3, -2, -1, 3, 4, 5, 6]

APOBEC_POS_14 = [-7, -6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6, 7]
APOBEC_POS_TO_IDX = {p: i for i, p in enumerate(APOBEC_POS_14)}

CR9114_VH_POS = [30, 35, 36, 57, 64, 65, 66, 79, 82, 83, 84, 85, 92, 95, 103, 113]
CR9114_FROZEN_H1_TRIAD = (5, 8, 9)  # [VH65, VH82, VH83]
OMICRON_MUTS = [
    "G339D", "S371L", "S373P", "S375F", "K417N",
    "N440K", "G446S", "S477N", "T478K", "E484A",
    "Q493R", "G496S", "Q498R", "N501Y", "Y505H",
]
EMI_ALLOWED = [
    set("YADFSV"), set("RAEGKT"), set("RAEGKT"), set("RAEGKT"),
    set("GADNST"), set("ADFSVY"), set("WLGVSA"), set("YADFSV"),
]

HARPE_FROZEN_DEV_INTERIOR_7 = [(18, 19), (26, 27), (27, 29), (28, 29), (30, 31), (31, 32), (32, 33)]
DC3000_BED_SOURCE_URL = "https://zenodo.org/api/records/15165726/files/DC3000WGA_Dorado.bed/content"
DC3000_BED_EXPECTED_MD5 = "dc3fe048bba8a98f27deade67a21e178"
DC3000_FNA_SOURCE_URL = (
    "https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/007/805/"
    "GCF_000007805.1_ASM780v1/GCF_000007805.1_ASM780v1_genomic.fna.gz"
)


def _load_sha256_manifest(path: Path) -> Dict[str, str]:
    if not path.exists():
        raise vg.VaultIntegrityError(f"Missing required SHA256 manifest: {path}")
    out: Dict[str, str] = {}
    for ln in path.read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        dig, pth = s.split(None, 1)
        out[pth.strip()] = dig.lower()
    return out


def _atomic_write_json(path: Path, payload: Dict) -> None:
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    data = json.dumps(payload, indent=2) + "\n"
    fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        os.write(fd, data.encode("utf-8"))
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(tmp_path, path)


def _resolve_arm1b_paths(
    split: str,
    bed_override: Optional[Path] = None,
    fna_override: Optional[Path] = None,
) -> Tuple[Path, Path, bool, str]:
    paths = vg.get_data_paths()
    if split == "dev":
        arm1b_dir = paths["arm1b"]
        if bed_override is not None:
            bed_path = bed_override
            partial_bed = bed_path.name.endswith(".part")
        else:
            bed_path = arm1b_dir / "Psph_WGA_Dorado.bed"
            partial_bed = False
            if not bed_path.exists():
                bed_path = arm1b_dir / "Psph_WGA_Dorado.bed.part"
                partial_bed = True
        fna_path = fna_override if fna_override is not None else (arm1b_dir / "Psph.fna.gz")
        return bed_path, fna_path, partial_bed, "NC_005773.3"

    arm1b_val_dir = paths["arm1b_val_dev"]
    bed_path = bed_override if bed_override is not None else (arm1b_val_dir / "DC3000WGA_Dorado.bed")
    fna_path = fna_override if fna_override is not None else (arm1b_val_dir / "DC3000.fna.gz")
    return bed_path, fna_path, False, "NC_004578.1"


def _verify_val_dev_inputs(
    bed_override: Optional[Path] = None,
    fna_override: Optional[Path] = None,
) -> Dict[str, str]:
    """Verify SHA256/MD5 digests of VAL_DEV-readable inputs BEFORE lock creation, never opening VAULT_FINAL."""
    sums = _load_sha256_manifest(SPLITS_DIR / "SHA256SUMS")
    pro_sums = _load_sha256_manifest(SPLITS_DIR / "SHA256SUMS_PROTDD.txt")

    paths = vg.get_data_paths()
    arm1b_val_dir = paths["arm1b_val_dev"]
    dc_bed_key = str(arm1b_val_dir / "DC3000WGA_Dorado.bed")
    dc_fna_key = str(arm1b_val_dir / "DC3000.fna.gz")
    if dc_bed_key not in sums or dc_fna_key not in sums:
        raise vg.VaultIntegrityError(
            "splits/SHA256SUMS missing pinned DC3000 VAL_DEV hashes; refusing to unseal VAL_DEV."
        )

    bed_path, fna_path, _, _ = _resolve_arm1b_paths("val_dev", bed_override=bed_override, fna_override=fna_override)
    vg.assert_arm1b_allowed(str(bed_path), "val_dev")
    vg.assert_arm1b_allowed(str(fna_path), "val_dev")
    if not bed_path.exists() or not fna_path.exists():
        raise FileNotFoundError(
            f"Missing Arm-1B VAL_DEV files: bed={bed_path}, fna={fna_path}. "
            f"VAL_DEV sources: bed={DC3000_BED_SOURCE_URL}, fna={DC3000_FNA_SOURCE_URL}"
        )
    bed_md5 = vg.md5_file(bed_path)
    if bed_md5 != DC3000_BED_EXPECTED_MD5:
        raise vg.VaultIntegrityError(
            f"DC3000WGA_Dorado.bed MD5 mismatch: {bed_md5} != {DC3000_BED_EXPECTED_MD5}"
        )

    # Check strictly non-VAULT_FINAL files in splits/SHA256SUMS (never open VAULT_FINAL or harpe_dpr_cell_dev)
    required: Dict[str, str] = {}
    for k, v in sums.items():
        if "harpe_dpr_cell_vault_final.tsv" in k or "/validation/" in k or "harpe_dpr_cell_dev.tsv" in k:
            continue
        if bed_override is not None and k == dc_bed_key:
            required[str(bed_path)] = v
        elif fna_override is not None and k == dc_fna_key:
            required[str(fna_path)] = v
        else:
            required[k] = v
    protdd_dir = paths["protdd_data"]
    for fname in ("cr9114_merged.csv", "omicron_ace2.tsv", "pserm_p1_rep2_counts.csv", "pserm_p1/r2_Ag1_P.csv", "pserm_p1/r2_Ova_P.csv"):
        if fname in pro_sums:
            required[str(protdd_dir / fname)] = pro_sums[fname]
    vg.verify_runtime_hashes(required, base_dir=REPO_ROOT)
    return {"dc3000_bed_md5": bed_md5, "dc3000_bed_sha256": sums[dc_bed_key], "dc3000_fna_sha256": sums[dc_fna_key]}


# =============================================================================
# F1: Arm-1B Dorado WGA (`Psph` DEV vs `DC3000` VAL_DEV)
# =============================================================================

def run_f1_arm1b(
    split: str,
    bed_override: Optional[Path] = None,
    fna_override: Optional[Path] = None,
    max_n: int = 20000,
) -> Dict:
    t0 = time.perf_counter()
    bed_path, fna_path, partial_bed, target_contig = _resolve_arm1b_paths(
        split, bed_override=bed_override, fna_override=fna_override
    )

    vg.assert_arm1b_allowed(str(bed_path), split)
    vg.assert_arm1b_allowed(str(fna_path), split)
    if not bed_path.exists() or not fna_path.exists():
        raise FileNotFoundError(
            f"Missing Arm-1B files for split={split}: bed={bed_path}, fna={fna_path}. "
            f"VAL_DEV sources: bed={DC3000_BED_SOURCE_URL}, fna={DC3000_FNA_SOURCE_URL}"
        )

    bed_sha256 = vg.sha256_file(bed_path)
    bed_md5 = vg.md5_file(bed_path)
    fna_sha256 = vg.sha256_file(fna_path)
    if split == "val_dev" and bed_md5 != DC3000_BED_EXPECTED_MD5:
        raise vg.VaultIntegrityError(
            f"DC3000WGA_Dorado.bed MD5 mismatch: {bed_md5} != {DC3000_BED_EXPECTED_MD5}"
        )

    seq_parts: List[str] = []
    in_chr = False
    with gzip.open(fna_path, "rt", encoding="utf-8") as fh:
        for ln in fh:
            if ln.startswith(">"):
                vg.assert_arm1b_allowed(ln.strip(), split)
                in_chr = target_contig in ln
            elif in_chr:
                seq_parts.append(ln.strip().upper())
    ref_seq = "".join(seq_parts)
    assert len(ref_seq) > 5_000_000, f"Unexpected {target_contig} length: {len(ref_seq)}"

    pts: List[Tuple[int, float]] = []
    with bed_path.open("rt", encoding="utf-8") as fh:
        for ln in fh:
            parts = ln.split("\t")
            if len(parts) < 11:
                continue
            vg.assert_arm1b_allowed(parts[0], split)
            if target_contig not in parts[0] or parts[5] != "+" or parts[3] != "a":
                continue
            p0 = int(parts[1])
            cov = int(parts[9])
            if cov < 10 or p0 < 15 or p0 + 16 > len(ref_seq) or ref_seq[p0] != "A":
                continue
            pts.append((p0, float(parts[10]) / 100.0))

    pts.sort(key=lambda x: x[0])
    kept = []
    last_p = -(10**9)
    for p0, frac in pts:
        if p0 - last_p >= 100:
            w = ref_seq[p0 - 15 : p0 + 16]
            if len(w) == 31 and all(c in BASE_MAP_DNA for c in w):
                kept.append((frac, w))
                last_p = p0

    outer_idx = list(range(0, 11)) + list(range(20, 31))
    n_thinned = len(kept)
    if max_n > 0 and n_thinned > max_n:
        sel = np.sort(np.random.default_rng(1448).choice(n_thinned, size=max_n, replace=False))
        kept = [kept[i] for i in sel]

    X = np.array([[BASE_MAP_DNA[w[idx]] for idx in outer_idx] for _, w in kept], dtype=np.int32)
    y_raw = np.array([frac for frac, _ in kept], dtype=np.float64)
    N = len(y_raw)

    proj = ws.ACM4x4Projector(use_c=True)
    n_boot = 250
    xi = np.random.default_rng(1448).choice(np.array([-1, 1], dtype=np.int8), size=(N, n_boot))
    r_an = ws.run_weft_anova(X, y_raw, n_boot=n_boot, seed=1448, log_transform=False, xi=xi)
    r_log = ws.run_weft_anova(X, y_raw, n_boot=n_boot, seed=1448, log_transform=True, xi=xi)
    oof = ws.fit_oof_sim(X, y_raw, n_folds=5, seed=1448, use_irls=False)
    r_ge = ws.run_ge_weft(X, y_raw, oof=oof, n_boot=n_boot, seed=1448, xi=xi)
    r_acm = ws.run_acm_l2(
        X, y_raw, projector=proj, oof=oof, use_ld_balancing=True,
        n_boot=n_boot, seed=1448, xi=xi, calibrators=("gms", "envelope"), fast_max_only=False,
    )
    hits = {
        "WEFT_ANOVA_raw": int(np.sum(r_an["p_fwer"] <= 0.05)),
        "Log_ANOVA": int(np.sum(r_log["p_fwer"] <= 0.05)),
        "GE_WEFT": int(np.sum(r_ge["p_fwer"] <= 0.05)),
        "ACM_L2_gms": int(np.sum(r_acm["calibrators"]["gms"]["p_fwer"] <= 0.05)),
        "ACM_L2_envelope": int(np.sum(r_acm["calibrators"]["envelope"]["p_fwer"] <= 0.05)),
    }
    e1_pass = (hits["WEFT_ANOVA_raw"] >= 30) and (hits["ACM_L2_envelope"] <= 1)
    print(f"  [F1 Arm-1B {split} N={N:,}] hits={hits}, E1_pass={e1_pass}", flush=True)
    return {
        "bed_used": bed_path.name,
        "bed_sha256": bed_sha256,
        "bed_md5": bed_md5,
        "fna_sha256": fna_sha256,
        "partial_bed_disclosure": (
            f"Evaluated on truncated {bed_path.name} ({bed_path.stat().st_size / 1e6:.1f} MB) per SHA256-locked DEV staging."
            if partial_bed
            else f"Full {bed_path.name}"
        ),
        "n_raw_sites": len(pts),
        "n_thinned_100bp": n_thinned,
        "n_used": N,
        "n_pairs": len(r_ge["pairs"]),
        "hits_fwer_005": hits,
        "endpoints": {"E1_pass": bool(e1_pass)},
        "family_pass": bool(e1_pass),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


# =============================================================================
# F2: HARPE DPR (Steer 31 Junction vs Interior + score > 0 + Order-3 Skeleton)
# =============================================================================

def _analyze_harpe_arm(
    X: np.ndarray,
    y: np.ndarray,
    proj2: ws.ACM4x4Projector,
    tag: str,
    seed: int = 42,
) -> Dict:
    t0 = time.perf_counter()
    N, L = X.shape
    n_boot_2way, n_boot_3way = 300, 200
    xi2 = np.random.default_rng(seed + 777).choice(np.array([-1, 1], dtype=np.int8), size=(N, n_boot_2way))

    r_an = ws.run_weft_anova(X, y, n_boot=n_boot_2way, seed=seed, log_transform=False, xi=xi2)
    oof = ws.fit_oof_sim(X, y, n_folds=5, seed=seed, use_irls=False)
    r_ge = ws.run_ge_weft(X, y, oof=oof, n_boot=n_boot_2way, seed=seed, xi=xi2)
    r_acm = ws.run_acm_l2(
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

    pair_p_map = {(int(pairs[k][0] + 17), int(pairs[k][1] + 17)): float(r_acm["calibrators"]["envelope"]["p_fwer"][k]) for k in range(len(pairs))}
    frozen_replicated = sum(1 for a, b in HARPE_FROZEN_DEV_INTERIOR_7 if pair_p_map.get((a, b), 1.0) <= 0.05)

    contig_triads = [(i, i + 1, i + 2) for i in range(L - 2)]
    sk = run_scalefree_skeleton_triads(
        X, y, candidate_triads=contig_triads, oof=oof, use_ld_balancing=True,
        n_boot=n_boot_3way, seed=seed + 100, alpha=0.05, fast_max_only=False,
        n_obs_random_starts=16, obs_polish_rounds=2, n_boot_random_starts=2,
        include_fixed_link_anova=True,
    )
    recs = sk["records"]
    max_hdiff = 0.0
    n_hviol = 0
    for r in recs:
        r["dpr_pos"] = [p + 17 for p in r["triad"]]
        r["touches_junction_17_or_35"] = (0 in r["triad"]) or ((L - 1) in r["triad"])
        chains = (float(r["t_chain_ij_k"]), float(r["t_chain_ik_j"]), float(r["t_chain_jk_i"]))
        d1 = max(float(r["t_pair"]) - min(chains), max(chains) - float(r["t_add"]))
        max_hdiff = max(max_hdiff, d1)
        if d1 > 1e-8:
            n_hviol += 1

    junc_recs = [r for r in recs if r["touches_junction_17_or_35"]]
    int_recs = [r for r in recs if not r["touches_junction_17_or_35"]]

    def _triad_regime_counts(sub: List[Dict]) -> Dict[str, int]:
        return {
            rg: int(sum(1 for r in sub if r["regime"] == rg))
            for rg in ("R0_additive", "R1_single_edge", "R2_chain_fork", "R3_pairwise_triangle", "R4_irreducible_3way")
        }

    return {
        "arm": tag,
        "N": N,
        "frac_score_zero_or_neg": float(np.mean(y <= 0.0)),
        "frozen_dev_7_interior_replicated": int(frozen_replicated),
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
            "interior_fixed_link_chain_ij_k_bonf_sig": int(sum(1 for r in int_recs if r["fixed_link_p_ij_k_bonf"] <= 0.05)),
            "interior_scalefree_chain_ij_k_fwer_sig": int(sum(1 for r in int_recs if r["p_fwer_chain_ij_k"] <= 0.05)),
            "hierarchy_violations": int(n_hviol),
            "max_hierarchy_diff": float(max_hdiff),
            "per_triad_records": recs,
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def run_f2_harpe(split: str, max_n: int = 25000) -> Dict:
    t0 = time.perf_counter()
    paths = vg.get_data_paths()
    harpe_dir = paths["harpe_raw"]
    if split == "dev":
        dev_01_set = vg.load_harpe_manifest_set("dev")
        val_dev_01_set = None
    else:
        dev_01_set = None
        val_dev_01_set = vg.load_harpe_manifest_set("val_dev", confirm_val_dev=True)

    rep1: Dict[str, float] = {}
    n_rep1_total, n_rep1_skipped = 0, 0
    with gzip.open(harpe_dir / "GSM4144994_DPR_cell_rep1.txt.gz", "rt", encoding="utf-8") as fh:
        _ = fh.readline()
        for ln in fh:
            n_rep1_total += 1
            parts = ln.strip().split()
            if len(parts) < 7:
                continue
            seq = parts[1].strip('"').upper()
            # FIRST-LINE UNIFIED VAULT EXCLUSION GUARD (splits/SPLIT_PROTOCOL.md)
            if not vg.harpe_in_split(seq, split, dev_01_set=dev_01_set, val_dev_01_set=val_dev_01_set):
                n_rep1_skipped += 1
                continue
            if len(seq) != 19 or any(c not in BASE_MAP_DNA for c in seq):
                continue
            rep1[seq] = float(parts[6])

    seqs, scores = [], []
    n_rep2_skipped = 0
    with gzip.open(harpe_dir / "GSM4144995_DPR_cell_rep2.txt.gz", "rt", encoding="utf-8") as fh:
        _ = fh.readline()
        for ln in fh:
            parts = ln.strip().split()
            if len(parts) < 7:
                continue
            seq = parts[1].strip('"').upper()
            # FIRST-LINE UNIFIED VAULT EXCLUSION GUARD (splits/SPLIT_PROTOCOL.md)
            if not vg.harpe_in_split(seq, split, dev_01_set=dev_01_set, val_dev_01_set=val_dev_01_set):
                n_rep2_skipped += 1
                continue
            if seq in rep1:
                seqs.append(seq)
                scores.append(0.5 * (rep1[seq] + float(parts[6])))

    X_all = np.array([[BASE_MAP_DNA[c] for c in s] for s in seqs], dtype=np.int32)
    y_all = np.array(scores, dtype=np.float64)
    n_split_full = len(y_all)
    if max_n > 0 and n_split_full > max_n:
        idx = np.random.default_rng(42).choice(n_split_full, size=max_n, replace=False)
        X_use, y_use = X_all[idx], y_all[idx]
    else:
        X_use, y_use = X_all, y_all

    proj2 = ws.ACM4x4Projector(use_c=True)
    res_full = _analyze_harpe_arm(X_use, y_use, proj2, tag=f"{split}_all", seed=42)
    pos_mask = y_use > 0.0
    res_pos = _analyze_harpe_arm(X_use[pos_mask], y_use[pos_mask], proj2, tag=f"{split}_strict_score_gt_0", seed=142)

    # Order-2 shuffled null
    y_shuf = y_use[np.random.default_rng(4242).permutation(len(y_use))]
    oof_shuf = ws.fit_oof_sim(X_use, y_shuf, n_folds=5, seed=4242, use_irls=False)
    r_shuf = ws.run_acm_l2(
        X_use, y_shuf, projector=proj2, oof=oof_shuf, use_ld_balancing=True,
        n_boot=300, seed=4242, calibrators=("envelope",), fast_max_only=True,
    )
    shuf_min_p = float(np.min(r_shuf["calibrators"]["envelope"]["p_fwer"]))
    shuf_hits = int(shuf_min_p <= 0.05)

    e21_pass = (
        res_full["frozen_dev_7_interior_replicated"] >= 4
        and res_pos["order2_steer31_decomposition"]["ACM_L2_envelope"]["strictly_interior_18_to_34"] >= 4
        and shuf_hits == 0
        and shuf_min_p > 0.05
    )
    sk_int = res_full["order3_17_contig_scalefree_skeleton"]
    e22_pass = (
        sk_int["hierarchy_violations"] == 0
        and sk_int["interior_scalefree_chain_ij_k_fwer_sig"] < sk_int["interior_fixed_link_chain_ij_k_bonf_sig"]
    )
    print(
        f"  [F2 HARPE {split} N={len(y_use):,}] frozen7_rep={res_full['frozen_dev_7_interior_replicated']}/7, "
        f"pos_int={res_pos['order2_steer31_decomposition']['ACM_L2_envelope']['strictly_interior_18_to_34']}, "
        f"shuf_min_p={shuf_min_p:.4f}, E2.1={e21_pass}, E2.2={e22_pass}",
        flush=True,
    )
    return {
        "n_split_full": n_split_full,
        "n_used": len(y_use),
        "n_rep1_other_skipped": n_rep1_skipped,
        "n_rep2_other_skipped": n_rep2_skipped,
        "all_rows_arm": res_full,
        "strict_score_gt_0_sensitivity_arm": res_pos,
        "shuffled_null_order2": {"hits_fwer_005": shuf_hits, "min_p_envelope": shuf_min_p},
        "endpoints": {"E2_1_pass": bool(e21_pass), "E2_2_pass": bool(e22_pass)},
        "family_pass": bool(e21_pass and e22_pass),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


# =============================================================================
# F3: Wong 2018 5'SS (`BRCA2`, `SMN1`, `IKBKAP`)
# =============================================================================

def run_f3_wong(split: str) -> Dict:
    t0 = time.perf_counter()
    wong_path = vg.get_data_paths()["wong_psi"]
    loci = ("brca2_9nt", "smn1_9nt", "ikbkap_9nt")
    per_locus: Dict[str, Dict] = {}
    fl_counts, sf_counts, r4_counts, hviols = [], [], [], []

    for idx_loc, locus in enumerate(loci):
        seqs_x, ys = [], []
        n_skipped = 0
        with wong_path.open("rt", encoding="utf-8") as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                ss = row["ss"].strip().upper()
                # FIRST-LINE UNIFIED VAULT EXCLUSION GUARD (splits/SPLIT_PROTOCOL.md)
                if not vg.wong_in_split(ss, split):
                    n_skipped += 1
                    continue
                if len(ss) != 9 or ss[3] != "G" or ss[4] != "U":
                    continue
                vs = row[locus].strip()
                if vs in ("", "NA", "nan", "NaN"):
                    continue
                val = float(vs)
                if np.isfinite(val):
                    seqs_x.append([BASE_MAP_RNA[ss[p]] for p in WONG_VAR_IDXS])
                    ys.append(val)
        X = np.asarray(seqs_x, dtype=np.int32)
        y = np.asarray(ys, dtype=np.float64)
        all_triads = list(combinations(range(X.shape[1]), 3))
        oof = ws.fit_oof_sim(X, y, n_folds=5, seed=2018 + idx_loc, use_irls=False)
        sk = run_scalefree_skeleton_triads(
            X, y, candidate_triads=all_triads, oof=oof, use_ld_balancing=True,
            n_boot=200, seed=2018 + 100 * idx_loc, alpha=0.05, fast_max_only=False,
            n_obs_random_starts=16, obs_polish_rounds=2, n_boot_random_starts=2,
            include_fixed_link_anova=True,
        )
        recs = sk["records"]
        n_fl = int(sum(1 for r in recs if r["fixed_link_p_ij_k_bonf"] <= 0.05))
        n_sf = int(sum(1 for r in recs if r["p_fwer_chain_ij_k"] <= 0.05))
        n_r4 = int(sk["regime_counts"]["R4_irreducible_3way"])
        hv = 0
        for r in recs:
            chains = (float(r["t_chain_ij_k"]), float(r["t_chain_ik_j"]), float(r["t_chain_jk_i"]))
            if max(float(r["t_pair"]) - min(chains), max(chains) - float(r["t_add"])) > 1e-8:
                hv += 1
        fl_counts.append(n_fl)
        sf_counts.append(n_sf)
        r4_counts.append(n_r4)
        hviols.append(hv)
        per_locus[locus] = {
            "n_used": len(y),
            "n_other_split_skipped": n_skipped,
            "n_triads": len(all_triads),
            "regime_counts": sk["regime_counts"],
            "fixed_link_anova_ij_k_bonf_sig": n_fl,
            "scalefree_chain_ij_k_fwer_sig": n_sf,
            "hierarchy_violations": hv,
        }

    e3_pass = (
        float(np.mean(fl_counts)) >= 10.0
        and all(c <= 2 for c in sf_counts)
        and all(c <= 1 for c in r4_counts)
        and all(h == 0 for h in hviols)
    )
    print(f"  [F3 Wong {split}] FL={fl_counts}, SF={sf_counts}, R4={r4_counts}, E3_pass={e3_pass}", flush=True)
    return {
        "loci": per_locus,
        "endpoints": {"E3_pass": bool(e3_pass)},
        "family_pass": bool(e3_pass),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


# =============================================================================
# F4: PCAWG APOBEC3A (`SBS2`, `SBS13`, & `null/SBS{2,13}_ctrl_null`)
# =============================================================================

def _load_pcawg_split(path_gz: Path, split: str) -> Tuple[np.ndarray, np.ndarray, int]:
    seqs, ys = [], []
    n_skipped = 0
    with gzip.open(path_gz, "rt", encoding="ascii") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            # FIRST-LINE VAULT EXCLUSION GUARD (`dev`: odd autosomes; `val_dev`: even autosomes + chrX)
            if vg.pcawg_apobec_split(parts[2], cohort_dir="discovery") != split:
                n_skipped += 1
                continue
            s30 = parts[0]
            if len(s30) != 30:
                continue
            w14 = s30[8:22]
            if any(ch not in "ACGT" for ch in w14):
                continue
            seqs.append(w14)
            ys.append(int(parts[1]))
    raw = np.frombuffer("".join(seqs).encode("ascii"), dtype=np.uint8).reshape(len(seqs), 14)
    return BASE_LUT_DNA[raw].astype(np.int64), np.asarray(ys, dtype=np.int64), n_skipped


def _analyze_apobec_split_cohort(name: str, path_gz: Path, split: str, seed: int) -> Dict:
    rng = np.random.default_rng(seed)
    seqs, y, n_skip = _load_pcawg_split(path_gz, split)
    n_tot = seqs.shape[0]
    n_case = int(np.sum(y == 1))
    assert float(np.mean(seqs[y == 1, APOBEC_POS_TO_IDX[-1]] == 3)) > 0.90

    pairs_91 = [(i, j) for i in range(14) for j in range(i + 1, 14)]
    tabs_p = np.zeros((len(pairs_91), 2, 4, 4, 1), dtype=np.float64)
    y_shift = y << 4
    for idx_p, (i, j) in enumerate(pairs_91):
        code = y_shift | (seqs[:, i] << 2) | seqs[:, j]
        tabs_p[idx_p, :, :, :, 0] = np.bincount(code, minlength=32).reshape(2, 4, 4)
    p_tabs = tabs_p / float(n_tot)
    q_add = ws.fit_q0_twosample(p_tabs, tol=1e-13, max_iter=500, exact_facial_lp=False)
    g2_p = 2.0 * n_tot * np.sum(ws.xlogy_safe(p_tabs, q_add), axis=(-4, -3, -2, -1))
    g2_mat = np.zeros((14, 14), dtype=np.float64)
    for (i, j), g2v in zip(pairs_91, g2_p):
        g2_mat[i, j] = g2_mat[j, i] = float(g2v)
    alpha_p = 0.05 / 91.0

    groups = {
        "stem_core_4": [(-3, 1), (-4, 2), (-5, 3), (-5, 2)],
        "off_diagonal_shadows": [(-5, 1), (-6, 2), (-3, 2), (-4, 3), (-6, 1), (-5, 4)],
    }
    max_pyth_2s = 0.0
    stem_audit = {}
    for gname, plist in groups.items():
        rows = []
        for pa, pb in plist:
            ia, ib = APOBEC_POS_TO_IDX[pa], APOBEC_POS_TO_IDX[pb]
            ks = [k for k in range(14) if k not in (ia, ib)]
            tabs_k = np.stack([ws.count_twosample_triplet(y, seqs[:, ia], seqs[:, ib], seqs[:, k]) for k in ks], axis=0)
            dec_k = ws.twosample_pythagorean_decompose(tabs_k, tol=1e-13, max_iter=600, exact_facial_lp=False)
            max_pyth_2s = max(max_pyth_2s, float(np.max(dec_k["pyth_res"])))
            g2_d2 = 2.0 * n_tot * dec_k["delta2_y"]
            min_idx = int(np.argmin(g2_d2))
            min_d2 = float(g2_d2[min_idx])
            g2_u = float(g2_mat[ia, ib])
            rows.append({
                "pair": f"({pa:+d},{pb:+d})",
                "g2_uncond": round(g2_u, 2),
                "min_delta2_y_g2": round(min_d2, 2),
                "best_s1_k": APOBEC_POS_14[ks[min_idx]],
                "retention_frac": round(min_d2 / max(g2_u, 1e-12), 4),
                "survives_bonf_s1": bool(float(chi2.sf(min_d2, df=9)) <= alpha_p),
            })
        stem_audit[gname] = rows

    cases = seqs[y == 1]
    tri_audit = []
    for p1, p2, p3 in [(-4, 1, 2), (-5, 2, 3), (2, 3, 4)]:
        i1, i2, i3 = APOBEC_POS_TO_IDX[p1], APOBEC_POS_TO_IDX[p2], APOBEC_POS_TO_IDX[p3]
        tab2s = ws.count_twosample_triplet(y, seqs[:, i1], seqs[:, i2], seqs[:, i3])
        cal2s = ws.calibrate_twosample_triplet(tab2s, n_boot=150, rng=rng, jeffreys_alpha=0.5)
        max_pyth_2s = max(max_pyth_2s, float(cal2s["pyth_res"]))
        g2_d3 = 2.0 * n_tot * float(cal2s["d3_y"])
        tab1s = ws.count_triplet_table(cases[:, i1], cases[:, i2], cases[:, i3])
        ex_sec = ws.calibrate_weft_secant_excess(tab1s, rank=2, n_boot=80, n_restarts_obs=16, n_restarts_boot=6, rng=rng)
        tri_audit.append({
            "triplet": [p1, p2, p3],
            "hypothesis_provenance": "Track-03-informed" if (p1, p2, p3) == (2, 3, 4) else "Track-01-hairpin-register",
            "twosample_d3_y_g2": round(g2_d3, 2),
            "p_d3_y_chi2_27": float(chi2.sf(g2_d3, df=27)),
            "p_d3_y_boot150": float(cal2s["p_d3_y"]),
            "case_d3_g2": round(2.0 * n_case * float(ex_sec["d3"]), 2),
            "case_secant_iut_p": round(float(ex_sec["p_iut"]), 4),
            "secant_verdict": ex_sec["verdict"],
        })

    return {
        "cohort": name,
        "n_total": n_tot,
        "n_cases": n_case,
        "n_other_chroms_skipped": n_skip,
        "max_pyth_res_2x4x4x4": max_pyth_2s,
        "n_core4_surviving": int(sum(1 for r in stem_audit["stem_core_4"] if r["survives_bonf_s1"])),
        "n_shadow6_surviving": int(sum(1 for r in stem_audit["off_diagonal_shadows"] if r["survives_bonf_s1"])),
        "stem_vs_shadow_2sample": stem_audit,
        "hairpin_triplets_d3_and_secant": tri_audit,
    }


def _analyze_apobec_null_split(name: str, path_gz: Path, split: str) -> Dict:
    seqs, y, n_skip = _load_pcawg_split(path_gz, split)
    n_tot = seqs.shape[0]
    pairs_91 = [(i, j) for i in range(14) for j in range(i + 1, 14)]
    tabs_p = np.zeros((len(pairs_91), 2, 4, 4, 1), dtype=np.float64)
    y_shift = y << 4
    for idx_p, (i, j) in enumerate(pairs_91):
        code = y_shift | (seqs[:, i] << 2) | seqs[:, j]
        tabs_p[idx_p, :, :, :, 0] = np.bincount(code, minlength=32).reshape(2, 4, 4)
    p_tabs = tabs_p / float(n_tot)
    q_add = ws.fit_q0_twosample(p_tabs, tol=1e-13, max_iter=500, exact_facial_lp=False)
    g2_p = 2.0 * n_tot * np.sum(ws.xlogy_safe(p_tabs, q_add), axis=(-4, -3, -2, -1))
    return {
        "cohort_null": name,
        "n_total": n_tot,
        "n_other_chroms_skipped": n_skip,
        "n_bonf_sig_pairs_of_91": int(np.sum(chi2.sf(g2_p, df=9) <= (0.05 / 91.0))),
        "max_pair_g2": round(float(np.max(g2_p)), 2),
    }


def run_f4_apobec(split: str) -> Dict:
    t0 = time.perf_counter()
    paths = vg.get_data_paths()
    sbs2 = _analyze_apobec_split_cohort("SBS2", paths["pcawg_discovery"] / "SBS2.tsv.gz", split, seed=304)
    sbs13 = _analyze_apobec_split_cohort("SBS13", paths["pcawg_discovery"] / "SBS13.tsv.gz", split, seed=305)
    null_key = "real_genome_null_dev" if split == "dev" else "real_genome_null_val_dev"
    ctrl_null = {
        "sbs2_ctrl_vs_ctrl": _analyze_apobec_null_split("SBS2_ctrl_null", paths["pcawg_null"] / "SBS2_ctrl_null.tsv.gz", split),
        "sbs13_ctrl_vs_ctrl": _analyze_apobec_null_split("SBS13_ctrl_null", paths["pcawg_null"] / "SBS13_ctrl_null.tsv.gz", split),
    }
    e41 = (ctrl_null["sbs2_ctrl_vs_ctrl"]["n_bonf_sig_pairs_of_91"] <= 1) and (ctrl_null["sbs13_ctrl_vs_ctrl"]["n_bonf_sig_pairs_of_91"] <= 1)
    e42 = (
        sbs2["n_core4_surviving"] == 4 and sbs13["n_core4_surviving"] == 4
        and sbs2["n_shadow6_surviving"] <= 1 and sbs13["n_shadow6_surviving"] <= 1
        and max(sbs2["max_pyth_res_2x4x4x4"], sbs13["max_pyth_res_2x4x4x4"]) < 1e-11
    )
    t_reg = [r for r in sbs2["hairpin_triplets_d3_and_secant"] if r["triplet"] == [-4, 1, 2]][0]
    e43 = (t_reg["p_d3_y_boot150"] <= 0.05) and (float(t_reg["p_d3_y_chi2_27"]) <= (0.05 / 7.0))
    print(
        f"  [F4 APOBEC3A {split}] null=({ctrl_null['sbs2_ctrl_vs_ctrl']['n_bonf_sig_pairs_of_91']}/91, "
        f"{ctrl_null['sbs13_ctrl_vs_ctrl']['n_bonf_sig_pairs_of_91']}/91), "
        f"core4=({sbs2['n_core4_surviving']},{sbs13['n_core4_surviving']}), "
        f"shadow6=({sbs2['n_shadow6_surviving']},{sbs13['n_shadow6_surviving']}), E4=({e41},{e42},{e43})",
        flush=True,
    )
    return {
        "SBS2": sbs2,
        "SBS13": sbs13,
        null_key: ctrl_null,
        "limitations_disclosure": (
            "Chromosome-parity split shares cancer donors across odd/even chroms (VAL_DEV includes hemizygous chrX, "
            "chrY unassigned); upstream controls match chromosome x trinucleotide only."
        ),
        "endpoints": {"E4_1_pass": bool(e41), "E4_2_pass": bool(e42), "E4_3_pass": bool(e43)},
        "family_pass": bool(e41 and e42 and e43),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


# =============================================================================
# Shared 2^3 Binary Conjoint + Cross-Tab (F5.2 CR9114 & F6 Omicron ACE2)
# =============================================================================

def _cross_tabulate_k3(
    X: np.ndarray,
    y: np.ndarray,
    site_names: Sequence[str],
    proj: Binary3WayConjointProjector,
    seed: int,
    n_boot_acm: int = 1000,
) -> Dict:
    N, L = X.shape
    Xs = 2.0 * X.astype(np.float64) - 1.0
    pairs = list(combinations(range(L), 2))
    triads = list(combinations(range(L), 3))
    Z12 = np.column_stack([Xs] + [Xs[:, a] * Xs[:, b] for a, b in pairs])

    xi = np.random.default_rng(seed + 71019).choice(np.array([-1, 1], dtype=np.int8), size=(N, n_boot_acm))
    res_raw = run_acm_binary_3way(X, y, projector=proj, use_ld_balancing=False, n_boot=n_boot_acm, seed=seed, xi=xi)

    oof1 = ws.fit_oof_generic_sim(Xs, y, n_folds=5, n_knots=20, max_iter=15, seed=seed, use_irls=False)
    res_dr = run_acm_binary_3way(
        X, y, projector=proj, oof=oof1, use_ld_balancing=True, n_boot=n_boot_acm, seed=seed + 11, xi=xi
    )

    y_perm = np.random.default_rng(seed + 999).permutation(y)
    res_perm = run_acm_binary_3way(X, y_perm, projector=proj, use_ld_balancing=False, n_boot=250, seed=seed + 999)

    oof2 = ws.fit_oof_generic_sim(Z12, y, n_folds=5, n_knots=22, max_iter=15, ridge_init=5.0, seed=seed + 22, use_irls=False)
    sim_k3 = ws.run_binary_order_k_scan(
        X, y, order=3, Z_nuis=Z12, stratified_sim=True, n_boot=400, seed=seed + 33, oof_precomputed=oof2
    )

    fold_id = ws.make_cv_folds(N, n_folds=5, seed=seed + 44)
    mochi2_oof = np.empty(N, dtype=np.float64)
    m2_nits, m2_conv = [], True
    for fk in range(5):
        tr, va = fold_id != fk, fold_id == fk
        mk = ws.fit_mochi_2state(Z12[tr], y[tr], l2_reg=1e-4, max_iter=1500, gtol=1e-6, require_converged=True)
        m2_nits.append(int(mk["nit"]))
        m2_conv = m2_conv and bool(mk["converged"])
        mochi2_oof[va] = ws.predict_mochi_2state(mk, Z12[va])
    r_m2 = y - mochi2_oof
    W3 = np.column_stack([Xs[:, i] * Xs[:, j] * Xs[:, k] for i, j, k in triads])
    W3c = W3 - W3.mean(axis=0, keepdims=True)
    rc_m = r_m2 - float(r_m2.mean())
    z_m = np.abs(W3c.T @ rc_m) / np.sqrt(np.maximum(np.sum((W3c * rc_m[:, None]) ** 2, axis=0), 1e-12))
    p_mochi_k3 = np.minimum(1.0, 2.0 * norm.sf(z_m) * float(len(triads)))

    vc_fit = ws.fit_vcregression(X, y, max_cg_iter=1000, cg_tol=1e-6, require_converged=True)
    _, vc_k3 = ws.extract_vc_order_k_coefs(vc_fit, order=3)
    vc_ranks = np.empty(len(triads), dtype=np.int32)
    vc_ranks[np.argsort(-np.abs(vc_k3))] = np.arange(1, len(triads) + 1, dtype=np.int32)

    p_raw, p_dr, p_sim = res_raw["p_fwer_envelope"], res_dr["p_fwer_envelope"], sim_k3["p_fwer"]
    cert_raw, cert_dr, sim_sig, m2_sig = p_raw <= 0.05, p_dr <= 0.05, p_sim <= 0.05, p_mochi_k3 <= 0.05

    triad_lookup = {}
    top_triads = []
    for idx in np.argsort(-np.where(cert_dr | cert_raw, np.maximum(res_dr["t_obs"], res_raw["t_obs"]), -1.0)):
        tr = triads[idx]
        rec = {
            "triad_idx": [int(x) for x in tr],
            "sites": [site_names[x] for x in tr],
            "t_2cube_raw": float(res_raw["t_obs"][idx]),
            "p_2cube_raw": float(p_raw[idx]),
            "t_2cube_dr": float(res_dr["t_obs"][idx]),
            "p_2cube_dr": float(p_dr[idx]),
            "sim_k3_p_fwer": float(p_sim[idx]),
            "mochi2_resid_k3_bonf_p": float(p_mochi_k3[idx]),
            "vc_k3_rank": int(vc_ranks[idx]),
        }
        triad_lookup[tr] = rec
        if len(top_triads) < 10 and (cert_dr[idx] or cert_raw[idx] or len(top_triads) < 3):
            top_triads.append(rec)

    return {
        "N": N,
        "L": L,
        "n_triads": len(triads),
        "n_boot_acm": n_boot_acm,
        "certified_raw_count": int(np.sum(cert_raw)),
        "certified_dr_aipw_count": int(np.sum(cert_dr)),
        "min_active_cells": int(res_raw["min_active_cells"]),
        "permuted_null_raw_min_p": float(res_perm["min_p_envelope"]),
        "sim_k3_fwer_count": int(np.sum(sim_sig)),
        "mochi2_resid_k3_bonf_count": int(np.sum(m2_sig)),
        "convergence_telemetry": {
            "mochi2_fold_nits": m2_nits,
            "mochi2_all_converged": m2_conv,
            "vcregression_cg_iters": int(vc_fit["cg_iters"]),
            "vcregression_cg_rel_res": float(vc_fit["cg_rel_res"]),
            "vcregression_converged": bool(vc_fit["cg_converged"]),
        },
        "cross_tab": {
            "dr_cert_and_sim_k3": int(np.sum(cert_dr & sim_sig)),
            "dr_cert_only_beyond_sim_k3": int(np.sum(cert_dr & (~sim_sig))),
            "dr_cert_and_mochi2_resid": int(np.sum(cert_dr & m2_sig)),
            "dr_cert_only_beyond_mochi2": int(np.sum(cert_dr & (~m2_sig))),
            "dr_cert_in_vc_top25": int(np.sum(cert_dr & (vc_ranks <= 25))),
        },
        "top_triads": top_triads,
        "_frozen_h1_record": triad_lookup.get(CR9114_FROZEN_H1_TRIAD),
    }


# =============================================================================
# F5: Phillips CR9114 (H3 OOF R^2 + H1/H3 2^3 Binary Conjoint)
# =============================================================================

def run_f5_cr9114(split: str) -> Dict:
    t0 = time.perf_counter()
    data_dir = vg.get_data_paths()["protdd_data"]
    X_list, h1_v, h3_v = [], [], []
    n_skip = 0
    with (data_dir / "cr9114_merged.csv").open("rt", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            g = row["variant"].strip()
            # FIRST-LINE VAULT EXCLUSION GUARD (splits/SPLIT_PROTOCOL.md)
            if vg.cr9114_split(g) != split:
                n_skip += 1
                continue
            try:
                v1, v3 = float(row["h1_mean"]), float(row["h3_mean"])
            except (ValueError, KeyError):
                continue
            if np.isfinite(v1) and np.isfinite(v3):
                X_list.append([int(c) for c in g])
                h1_v.append(v1)
                h3_v.append(v3)
    X = np.asarray(X_list, dtype=np.int32)
    h1 = np.asarray(h1_v, dtype=np.float64)
    h3 = np.asarray(h3_v, dtype=np.float64)
    N, L = X.shape
    Xs = 2.0 * X.astype(np.float64) - 1.0
    pairs = list(combinations(range(L), 2))
    triads = list(combinations(range(L), 3))
    Z12 = np.column_stack([Xs] + [Xs[:, i] * Xs[:, j] for i, j in pairs])
    Z3 = np.column_stack([Xs[:, a] * Xs[:, b] * Xs[:, c] for a, b, c in triads])
    fold_id = ws.make_cv_folds(N, n_folds=5, seed=21)

    def _r2(y, yh):
        return float(1.0 - np.sum((y - yh) ** 2) / max(float(np.sum((y - y.mean()) ** 2)), 1e-12))

    m2_h3 = ws.cv_mochi_2state(Z12, h3, l2_grid=(0.0, 1e-4, 1e-3), n_folds=5, seed=21, max_iter=1500, require_converged=True)
    best_l2_sum, best_yh1, best_yh3, best_m3_nits, best_m3_conv = 1e-4, None, None, [], False
    best_r2_sum = -1e9
    for l2 in (1e-5, 1e-4, 1e-3):
        yh1 = np.empty(N, dtype=np.float64)
        yh3 = np.empty(N, dtype=np.float64)
        nits_l2 = []
        conv_l2 = True
        for fk in range(5):
            tr, va = fold_id != fk, fold_id == fk
            mk = ws.fit_mochi_3state_joint(Z12[tr], h1[tr], h3[tr], l2_reg=l2, max_iter=4000, require_converged=True)
            nits_l2.append(int(mk["nit"]))
            conv_l2 = conv_l2 and bool(mk["converged"])
            yh1[va], yh3[va] = ws.predict_mochi_3state_joint(mk, Z12[va])
        sr2 = _r2(h1, yh1) + _r2(h3, yh3)
        if sr2 > best_r2_sum:
            best_r2_sum, best_l2_sum, best_yh1, best_yh3, best_m3_nits, best_m3_conv = sr2, l2, yh1, yh3, nits_l2, conv_l2

    vc_h3 = ws.cv_vcregression_r2(X, h3, n_folds=5, seed=21, max_cg_iter=1000, cg_tol=1e-6, require_converged=True)
    sim2_h3 = ws.fit_oof_generic_sim(Z12, h3, n_folds=5, ridge_init=5.0, seed=21, use_irls=False)
    sim3_h3 = ws.fit_oof_adaptive_k3_sim(X, h3, Z12, Z3, n_folds=5, active_thresh=0.015, seed=21)
    diff_h3_k2_vs_m2 = ws.paired_fold_r2_diff(h3, sim2_h3["yhat_oof"], m2_h3["yhat_oof"], fold_id)
    diff_h3_k2 = ws.paired_fold_r2_diff(h3, sim2_h3["yhat_oof"], best_yh3, fold_id)
    diff_h3_k3_vc = ws.paired_fold_r2_diff(h3, sim3_h3["yhat_oof"], vc_h3["yhat_oof"], fold_id)
    diff_h3_k3_m3 = ws.paired_fold_r2_diff(h3, sim3_h3["yhat_oof"], best_yh3, fold_id)
    print(
        f"  [F5a CR9114 {split} H3 OOF] dR2(SIMk2-M2)={diff_h3_k2_vs_m2['pooled_delta_r2']:+.5f} "
        f"(z={diff_h3_k2_vs_m2['per_obs_paired_se_test']['z_stat']}), "
        f"dR2(SIMk3-VC)={diff_h3_k3_vc['pooled_delta_r2']:+.5f}",
        flush=True,
    )

    proj_bin = Binary3WayConjointProjector()
    sites = [f"VH{p}" for p in CR9114_VH_POS]
    c_h1 = _cross_tabulate_k3(X, h1, sites, proj_bin, seed=11011, n_boot_acm=1000)
    c_h3 = _cross_tabulate_k3(X, h3, sites, proj_bin, seed=11013, n_boot_acm=1000)
    h1_froz = c_h1.pop("_frozen_h1_record")
    c_h3.pop("_frozen_h1_record", None)

    all_inc_conv = (
        bool(m2_h3["all_folds_converged"])
        and bool(best_m3_conv)
        and bool(vc_h3["all_folds_converged"])
        and bool(c_h1["convergence_telemetry"]["mochi2_all_converged"])
        and bool(c_h1["convergence_telemetry"]["vcregression_converged"])
        and bool(c_h3["convergence_telemetry"]["mochi2_all_converged"])
        and bool(c_h3["convergence_telemetry"]["vcregression_converged"])
    )
    e51 = (
        all_inc_conv
        and diff_h3_k2_vs_m2["pooled_delta_r2"] >= 0.003
        and diff_h3_k2_vs_m2["n_folds_positive"] == 5
        and diff_h3_k2_vs_m2["per_obs_paired_se_test"]["z_stat"] >= 5.0
        and diff_h3_k3_vc["pooled_delta_r2"] >= 0.010
        and diff_h3_k3_vc["n_folds_positive"] == 5
        and diff_h3_k3_vc["per_obs_paired_se_test"]["z_stat"] >= 5.0
    )
    e52 = (
        c_h1["permuted_null_raw_min_p"] > 0.05
        and c_h3["permuted_null_raw_min_p"] > 0.05
        and (h1_froz is not None and h1_froz["p_2cube_dr"] <= 0.05)
    )
    print(
        f"  [F5 CR9114 {split} N={N:,}] H3 dR2(SIMk2-M2)={diff_h3_k2_vs_m2['pooled_delta_r2']:+.5f} "
        f"(z={diff_h3_k2_vs_m2['per_obs_paired_se_test']['z_stat']}), "
        f"dR2(SIMk3-VC)={diff_h3_k3_vc['pooled_delta_r2']:+.5f}, "
        f"H1 frozen [5,8,9] p_dr={h1_froz['p_2cube_dr'] if h1_froz else None}, E5=({e51},{e52})",
        flush=True,
    )
    return {
        "N": N,
        "n_other_skipped": n_skip,
        "H3_oof_r2": {
            "mochi_2state_k2": float(m2_h3["oof_r2"]),
            "mochi_2state_best_l2": m2_h3["best_l2"],
            "mochi_3state_joint_k2": float(_r2(h3, best_yh3)),
            "mochi_3state_joint_l2": best_l2_sum,
            "vcregression_full": float(vc_h3["oof_r2"]),
            "weft_sim_k2_136col": float(_r2(h3, sim2_h3["yhat_oof"])),
            "weft_sim_adaptive_k3": float(_r2(h3, sim3_h3["yhat_oof"])),
            "sim_k2_minus_mochi2_k2_single_trait": diff_h3_k2_vs_m2,
            "sim_k2_minus_mochi3_k2_matched_order": diff_h3_k2,
            "sim_k3_minus_vc": diff_h3_k3_vc,
            "sim_k3_minus_mochi3_k2": diff_h3_k3_m3,
            "mochi_2state_convergence": {
                "fold_nits": m2_h3["fold_nits"],
                "all_folds_converged": bool(m2_h3["all_folds_converged"]),
            },
            "mochi_3state_convergence": {
                "fold_nits": best_m3_nits,
                "all_folds_converged": bool(best_m3_conv),
            },
            "vcregression_convergence": {
                "fold_cg_iters": vc_h3["fold_cg_iters"],
                "max_cg_rel_res": vc_h3["max_cg_rel_res"],
                "all_folds_converged": bool(vc_h3["all_folds_converged"]),
            },
        },
        "cv_overlap_caveat_T06_S61c": (
            "Standard 5-fold CV paired fold deltas share 60% training overlap across folds; "
            "supported alongside per-observation disjoint OOF paired SE test. "
            "Note (U-S2): converged 2-trait MoCHI-3S Joint k2 (415 params) ties single-trait WEFT-SIM k2 (~159 params); "
            "E5.1 tests single-trait SIM-k2 vs converged MoCHI-2S k2 and adaptive SIM-k3 vs converged vcregression."
        ),
        "binary_2cube_H1": c_h1,
        "binary_2cube_H3": c_h3,
        "frozen_dev_h1_triad_VH65_VH82_VH83": h1_froz,
        "endpoints": {"E5_1_pass": bool(e51), "E5_2_pass": bool(e52)},
        "family_pass": bool(e51 and e52),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


# =============================================================================
# F6: Moulana Omicron BA.1 RBD ACE2 (2^3 Binary Conjoint)
# =============================================================================

def run_f6_omicron_ace2(split: str) -> Dict:
    t0 = time.perf_counter()
    data_dir = vg.get_data_paths()["protdd_data"]
    X_list, ace2_v = [], []
    n_skip = 0
    with (data_dir / "omicron_ace2.tsv").open("rt", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            g = row["geno"].strip()
            # FIRST-LINE VAULT EXCLUSION GUARD (splits/SPLIT_PROTOCOL.md)
            if vg.omicron_split(g) != split:
                n_skip += 1
                continue
            try:
                val = float(row["log10Kd_pinned"])
            except (ValueError, KeyError):
                continue
            if np.isfinite(val) and len(g) == 15:
                X_list.append([int(c) for c in g])
                ace2_v.append(val)
    X = np.asarray(X_list, dtype=np.int32)
    y = np.asarray(ace2_v, dtype=np.float64)
    proj_bin = Binary3WayConjointProjector()
    res = _cross_tabulate_k3(X, y, OMICRON_MUTS, proj_bin, seed=31501, n_boot_acm=1000)
    res.pop("_frozen_h1_record", None)
    e6 = (
        bool(res["convergence_telemetry"]["mochi2_all_converged"])
        and bool(res["convergence_telemetry"]["vcregression_converged"])
        and (res["permuted_null_raw_min_p"] > 0.05)
        and (res["min_active_cells"] == 8)
    )
    print(
        f"  [F6 Omicron ACE2 {split} N={len(X):,}] ACM2^3(raw/DR)={res['certified_raw_count']}/{res['certified_dr_aipw_count']}, "
        f"perm_min_p={res['permuted_null_raw_min_p']}, E6={e6}",
        flush=True,
    )
    return {
        "n_other_skipped": n_skip,
        "Omicron_ACE2": res,
        "endpoints": {"E6_pass": bool(e6)},
        "family_pass": bool(e6),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


# =============================================================================
# F7: Emibetuzumab PSERM Rep 2 (Fair l2_add + Harm28 + HarmPerp + null_add_proj)
# =============================================================================

def _fit_logistic_lbfgs(U: np.ndarray, y_prop: np.ndarray, l2_vec: np.ndarray, max_iter: int = 160) -> np.ndarray:
    inv_n = 1.0 / float(U.shape[0])
    x0 = np.zeros(U.shape[1], dtype=np.float64)
    p_bar = float(np.clip(np.mean(y_prop), 1e-4, 1.0 - 1e-4))
    x0[0] = float(np.log(p_bar / (1.0 - p_bar)))

    def loss_grad(beta: np.ndarray) -> Tuple[float, np.ndarray]:
        eta = np.clip(U @ beta, -15.0, 15.0)
        loss = float(np.mean(np.logaddexp(0.0, eta) - y_prop * eta)) + 0.5 * float(np.sum(l2_vec * (beta * beta)))
        grad = (U.T @ (expit(eta) - y_prop)) * inv_n + l2_vec * beta
        return loss, grad

    return minimize(loss_grad, x0, method="L-BFGS-B", jac=True, options={"maxiter": max_iter, "ftol": 1e-10}).x


def run_f7_pserm(split: str, n_splits: int = 20) -> Dict:
    t0 = time.perf_counter()
    data_dir = vg.get_data_paths()["protdd_data"]
    pserm_dir = data_dir / "pserm_p1"
    totals = {}
    with (data_dir / "pserm_p1_rep2_counts.csv").open("rt", encoding="utf-8") as fh:
        for ln in fh:
            s = ln.strip()
            if s:
                k, v = s.split(",")
                totals[k.strip()] = int(float(v.strip()))

    def _load_r2(fname: str, tot_r: int) -> Tuple[Dict[str, int], int]:
        mp: Dict[str, int] = {}
        n_skip = 0
        with (pserm_dir / fname).open("rt", encoding="utf-8") as fh:
            for ln in fh:
                parts = ln.strip().split(",")
                if len(parts) < 2:
                    continue
                cdr8 = parts[0].strip()
                if len(cdr8) != 8 or not all(cdr8[pos] in EMI_ALLOWED[pos] for pos in range(8)):
                    continue
                # FIRST-LINE VAULT EXCLUSION GUARD (splits/SPLIT_PROTOCOL.md)
                vh = vg.emibetuzumab_vh_from_cdr8(cdr8)
                if vg.emibetuzumab_split(vh) != split:
                    n_skip += 1
                    continue
                try:
                    cnt = int(round(float(parts[1].strip()) * tot_r))
                except ValueError:
                    continue
                if cnt >= 1:
                    mp[cdr8] = mp.get(cdr8, 0) + cnt
        return mp, n_skip

    r2_ag1, skip1 = _load_r2("r2_Ag1_P.csv", totals["Ag1_P"])
    r2_ova, skip2 = _load_r2("r2_Ova_P.csv", totals["Ova_P"])
    keys = [k for k in sorted(set(r2_ag1) | set(r2_ova)) if r2_ag1.get(k, 0) + r2_ova.get(k, 0) >= 10]
    X2 = np.array([[ws.AA_TO_IDX[c] for c in s] for s in keys], dtype=np.int32)
    c21 = np.array([r2_ag1.get(s, 0) for s in keys], dtype=np.float64)
    c22 = np.array([r2_ova.get(s, 0) for s in keys], dtype=np.float64)

    def _fit_pserm_ref(X_ref: np.ndarray):
        ref_al, bstats = [], []
        for j in range(8):
            cnts = np.bincount(X_ref[:, j], minlength=20)
            ref = int(cnts.argmax())
            ref_al.append([a for a in range(20) if a != ref and cnts[a] >= 5])
            F = ws.AA_FEAT_TABLE[X_ref[:, j]]
            mu = F.mean(axis=0)
            _, sj, vtj = np.linalg.svd(F - mu[None, :], full_matrices=False)
            keep = sj > 1e-8 * float(sj[0])
            bstats.append((mu, vtj[keep].T * (np.sqrt(len(X_ref)) / sj[keep])[None, :]))
        return ref_al, bstats

    def _build_des(X_in: np.ndarray, ral, bs):
        N_i = len(X_in)
        Za = np.column_stack([(X_in[:, j] == a).astype(np.float64) for j in range(8) for a in ral[j]])
        bases = [(ws.AA_FEAT_TABLE[X_in[:, j]] - bs[j][0][None, :]) @ bs[j][1] for j in range(8)]
        Ph = np.column_stack([
            (bases[i][:, :, None] * bases[j][:, None, :]).reshape(N_i, bases[i].shape[1] * bases[j].shape[1])
            for i, j in combinations(range(8), 2)
        ])
        Pf = np.column_stack([
            ((X_in[:, i] == ai) & (X_in[:, j] == aj)).astype(np.float64)
            for i, j in combinations(range(8), 2) for ai in ral[i] for aj in ral[j]
        ])
        return Za, Ph, Pf

    def _inner_cv_l2_add(Ua_tr, y_tr, sd):
        perm = np.random.default_rng(sd).permutation(len(y_tr))
        best_l2, best_ll = 1e-4, -1e9
        for l2 in (0.0, 1e-5, 1e-4, 1e-3, 1e-2):
            lv = np.full(Ua_tr.shape[1], l2, dtype=np.float64)
            lv[0] = 0.0
            lls = []
            for fk in range(3):
                va = perm[fk::3]
                tr = np.setdiff1d(perm, va, assume_unique=True)
                b = _fit_logistic_lbfgs(Ua_tr[tr], y_tr[tr], lv, max_iter=100)
                p = np.clip(expit(np.clip(Ua_tr[va] @ b, -15.0, 15.0)), 1e-6, 1.0 - 1e-6)
                lls.append(float(np.mean(y_tr[va] * np.log(p) + (1.0 - y_tr[va]) * np.log(1.0 - p))))
            m_ll = float(np.mean(lls))
            if m_ll > best_ll:
                best_ll, best_l2 = m_ll, l2
        return float(best_l2)

    def _inner_cv_l2_pair(U_tr, y_tr, na, l2_add, sd):
        perm = np.random.default_rng(sd).permutation(len(y_tr))
        best_l2, best_ll = 1e-2, -1e9
        for l2 in (1e-2, 1e-1, 1.0):
            lv = np.full(U_tr.shape[1], l2, dtype=np.float64)
            lv[0] = 0.0
            lv[1 : 1 + na] = l2_add
            lls = []
            for fk in range(3):
                va = perm[fk::3]
                tr = np.setdiff1d(perm, va, assume_unique=True)
                b = _fit_logistic_lbfgs(U_tr[tr], y_tr[tr], lv, max_iter=100)
                p = np.clip(expit(np.clip(U_tr[va] @ b, -15.0, 15.0)), 1e-6, 1.0 - 1e-6)
                lls.append(float(np.mean(y_tr[va] * np.log(p) + (1.0 - y_tr[va]) * np.log(1.0 - p))))
            m_ll = float(np.mean(lls))
            if m_ll > best_ll:
                best_ll, best_l2 = m_ll, l2
        return float(best_l2)

    recs = []
    for s in range(n_splits):
        perm = np.random.default_rng(500 + s).permutation(len(X2))
        h = len(X2) // 2
        tr_m = np.zeros(len(X2), dtype=bool)
        tr_m[perm[:h]] = True
        te_m = ~tr_m
        Xtr, c1tr, c2tr = X2[tr_m], c21[tr_m], c22[tr_m]
        Xte, c1te, c2te = X2[te_m], c21[te_m], c22[te_m]

        ral, bs = _fit_pserm_ref(Xtr)
        Za_tr, Ph_tr0, Pf_tr0 = _build_des(Xtr, ral, bs)
        Za_te, Ph_te0, Pf_te0 = _build_des(Xte, ral, bs)
        na = Za_tr.shape[1]

        def _std(A, B):
            mu = A.mean(axis=0, keepdims=True)
            sd_v = np.maximum(A.std(axis=0, keepdims=True), 1e-6)
            return (A - mu) / sd_v, (B - mu) / sd_v

        Ph_tr, Ph_te = _std(Ph_tr0, Ph_te0)
        Pf_tr, Pf_te = _std(Pf_tr0, Pf_te0)
        Ua_tr_0 = np.column_stack([np.ones(len(Xtr)), Za_tr])
        Ua_te_0 = np.column_stack([np.ones(len(Xte)), Za_te])
        C_perp, _, _, _ = np.linalg.lstsq(Ua_tr_0, Ph_tr, rcond=None)
        Ph_perp_tr, Ph_perp_te = _std(Ph_tr - Ua_tr_0 @ C_perp, Ph_te - Ua_te_0 @ C_perp)
        R_null = np.random.default_rng(500 + s + 77777).normal(0.0, 1.0, size=(na, Ph_tr.shape[1]))
        Pn_tr, Pn_te = _std(Za_tr @ R_null, Za_te @ R_null)

        ytr = c1tr / (c1tr + c2tr)
        yte = c1te / np.maximum(c1te + c2te, 1.0)
        l2_add = _inner_cv_l2_add(Ua_tr_0, ytr, 500 + s + 500)
        models = {
            "additive": (Ua_tr_0, Ua_te_0, l2_add),
            "null_add_proj": (np.column_stack([Ua_tr_0, Pn_tr]), np.column_stack([Ua_te_0, Pn_te]), _inner_cv_l2_pair(np.column_stack([Ua_tr_0, Pn_tr]), ytr, na, l2_add, 2500 + s)),
            "harm28": (np.column_stack([Ua_tr_0, Ph_tr]), np.column_stack([Ua_te_0, Ph_te]), _inner_cv_l2_pair(np.column_stack([Ua_tr_0, Ph_tr]), ytr, na, l2_add, 500 + s)),
            "harm_perp": (np.column_stack([Ua_tr_0, Ph_perp_tr]), np.column_stack([Ua_te_0, Ph_perp_te]), _inner_cv_l2_pair(np.column_stack([Ua_tr_0, Ph_perp_tr]), ytr, na, l2_add, 3500 + s)),
            "full28": (np.column_stack([Ua_tr_0, Pf_tr]), np.column_stack([Ua_te_0, Pf_te]), _inner_cv_l2_pair(np.column_stack([Ua_tr_0, Pf_tr]), ytr, na, l2_add, 1500 + s)),
        }
        ll_map, ll_i_map = {}, {}
        for nm, (Utr, Ute, l2p) in models.items():
            lv = np.full(Utr.shape[1], l2p, dtype=np.float64)
            lv[0] = 0.0
            if Utr.shape[1] > 1 + na:
                lv[1 : 1 + na] = l2_add
            b = _fit_logistic_lbfgs(Utr, ytr, lv)
            p = np.clip(expit(np.clip(Ute @ b, -15.0, 15.0)), 1e-6, 1.0 - 1e-6)
            ll_i = yte * np.log(p) + (1.0 - yte) * np.log(1.0 - p)
            ll_i_map[nm] = ll_i
            ll_map[nm] = float(np.mean(ll_i))

        d_harm_i = ll_i_map["harm28"] - ll_i_map["additive"]
        se_i = float(np.std(d_harm_i, ddof=1) / np.sqrt(len(d_harm_i)))
        recs.append({
            "dll_null_add_proj": ll_map["null_add_proj"] - ll_map["additive"],
            "dll_harm28": ll_map["harm28"] - ll_map["additive"],
            "dll_harm_perp": ll_map["harm_perp"] - ll_map["additive"],
            "dll_full28": ll_map["full28"] - ll_map["additive"],
            "variant_se": se_i,
            "variant_z": float(np.mean(d_harm_i) / max(se_i, 1e-12)),
            "variant_mde80": float((1.959964 + 0.841621) * se_i),
        })

    def _agg(k: str) -> Dict:
        arr = np.array([r[k] for r in recs], dtype=np.float64)
        return {
            "mean": float(np.mean(arr)),
            "sd_across_splits": float(np.std(arr, ddof=1)),
            "n_pos": int(np.sum(arr > 0)),
            "n_splits": len(arr),
        }

    null_s, h28_s, hp_s, f28_s = _agg("dll_null_add_proj"), _agg("dll_harm28"), _agg("dll_harm_perp"), _agg("dll_full28")
    med_se = float(np.median([r["variant_se"] for r in recs]))
    med_z = float(np.median([r["variant_z"] for r in recs]))
    med_mde = float(np.median([r["variant_mde80"] for r in recs]))
    e7 = (
        abs(null_s["mean"]) < 0.002
        and h28_s["mean"] >= 0.006
        and h28_s["n_pos"] >= 18
        and med_z >= 3.0
        and hp_s["mean"] >= 0.006
    )
    print(
        f"  [F7 PSERM {split} N={len(X2):,}] null={null_s['mean']:+.5f}, Harm28={h28_s['mean']:+.5f} "
        f"({h28_s['n_pos']}/{n_splits}+, z={med_z:.2f}), HarmPerp={hp_s['mean']:+.5f}, E7={e7}",
        flush=True,
    )
    return {
        "n_r2_variants_min_tot_10": int(len(X2)),
        "n_other_skipped": int(skip1 + skip2),
        "rep2_only_disclosure": (
            "Evaluated strictly on Emibetuzumab PSERM Rep 2 (Ag1_P vs Ova_P, min_tot >= 10); "
            "Rep 1 contains severe clonal jackpot outliers (T06-S35) and is excluded by protocol."
        ),
        "null_add_proj_minus_add": null_s,
        "harm28_minus_add": h28_s,
        "harm_perp_minus_add": hp_s,
        "full28_minus_add": f28_s,
        "heldout_variant_se_summary_T06_S61b": {
            "median_variant_se": med_se,
            "median_variant_z": med_z,
            "median_variant_mde80": med_mde,
        },
        "endpoints": {"E7_pass": bool(e7)},
        "family_pass": bool(e7),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Locked one-shot confirmatory VAL_DEV / DEV dry-run runner.")
    parser.add_argument("--split", choices=("dev", "val_dev"), default="dev")
    parser.add_argument("--confirm-audit1-go", action="store_true")
    parser.add_argument("--arm1b-val-dev-bed", type=Path, default=None)
    parser.add_argument("--arm1b-val-dev-fna", type=Path, default=None)
    args = parser.parse_args()

    t0 = time.perf_counter()
    thread_env = {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
    if args.split == "dev":
        vg.assert_sandbox_dev_only(REPO_ROOT)
        vg.assert_no_data_env_overrides()
        cache_info = ws.verify_compiled_cache_integrity(force_rebuild=False)
        out_path = RESULTS_DIR / "v03_val_dev_dryrun.json"
        lock_path_str: Optional[str] = None
        prov = vg.collect_git_provenance(REPO_ROOT)
        val_input_hashes: Optional[Dict[str, str]] = None
    else:
        if not args.confirm_audit1_go:
            raise vg.VaultSealError(
                "REFUSED: VAL_DEV is sealed and requires --confirm-audit1-go after Claude Fable AUDIT 1 GO."
            )
        out_path = RESULTS_DIR / "val_dev_confirmatory.json"
        if out_path.exists():
            raise FileExistsError(f"ONE-SHOT REFUSED: {out_path} already exists; refusing to overwrite.")

        # All pre-lock integrity checks run BEFORE creating splits/VAL_DEV_OPENED.lock (`U-S1`, `U-S11`)
        vg.assert_no_data_env_overrides()
        val_input_hashes = _verify_val_dev_inputs(
            bed_override=args.arm1b_val_dev_bed, fna_override=args.arm1b_val_dev_fna
        )
        cache_info = ws.verify_compiled_cache_integrity(force_rebuild=True)

        expected_hashes = _load_sha256_manifest(SPLITS_DIR / "VAL_DEV_RUNNER_SHA256SUMS.txt")
        import_paths = sorted((SRC_DIR / "weft_scalefree").glob("*.py"))
        lock_path = vg.acquire_vault_unseal_lock(
            "VAL_DEV",
            confirm_flag=args.confirm_audit1_go,
            runner_path=Path(__file__),
            import_paths=import_paths,
            expected_hashes=expected_hashes,
            require_clean_tree=True,
            require_expected_hashes=True,
            repo_root=REPO_ROOT,
        )
        lock_path_str = str(lock_path.relative_to(REPO_ROOT))
        prov = vg.collect_git_provenance(REPO_ROOT)

    partial_path = out_path.with_name(out_path.stem + ".partial.json")
    families: Dict[str, Dict] = {}

    def _checkpoint(key: str, res: Dict) -> None:
        families[key] = res
        _atomic_write_json(
            partial_path,
            {
                "version": "v0.3_confirmatory_runner_partial",
                "split": args.split,
                "val_dev_lock_path": lock_path_str,
                "completed_families": list(families.keys()),
                "provenance": {**prov, "thread_env": thread_env},
                "families": families,
            },
        )

    print(f"=== Unified Confirmatory Runner (--split {args.split}) ===", flush=True)
    _checkpoint("F1_arm1b", run_f1_arm1b(args.split, bed_override=args.arm1b_val_dev_bed, fna_override=args.arm1b_val_dev_fna))
    _checkpoint("F2_harpe", run_f2_harpe(args.split, max_n=25000))
    _checkpoint("F3_wong", run_f3_wong(args.split))
    _checkpoint("F4_apobec3a", run_f4_apobec(args.split))
    _checkpoint("F5_cr9114", run_f5_cr9114(args.split))
    _checkpoint("F6_omicron_ace2", run_f6_omicron_ace2(args.split))
    _checkpoint("F7_pserm", run_f7_pserm(args.split, n_splits=20))

    f1, f2, f3, f4, f5, f6, f7 = (
        families["F1_arm1b"],
        families["F2_harpe"],
        families["F3_wong"],
        families["F4_apobec3a"],
        families["F5_cr9114"],
        families["F6_omicron_ace2"],
        families["F7_pserm"],
    )
    all_primary_pass = all(bool(fam["family_pass"]) for fam in families.values())
    elapsed = round(time.perf_counter() - t0, 2)

    pass_map = {k: ("PASS" if v["family_pass"] else "FAIL") for k, v in families.items()}
    note_metrics = {
        "split": args.split,
        "n_pass": sum(1 for v in families.values() if v["family_pass"]),
        "n_tot": len(families),
        "f1": f"{f1['hits_fwer_005']['WEFT_ANOVA_raw']}->{f1['hits_fwer_005']['ACM_L2_envelope']}",
        "f2_rep": f"{f2['all_rows_arm']['frozen_dev_7_interior_replicated']}/7",
        "f3_r4": sum(x["regime_counts"]["R4_irreducible_3way"] for x in f3["loci"].values()),
        "f4_core": f"{f4['SBS2']['n_core4_surviving']}/4 & {f4['SBS13']['n_core4_surviving']}/4",
        "f5_dr2": f"{f5['H3_oof_r2']['sim_k2_minus_mochi2_k2_single_trait']['pooled_delta_r2']:+.5f}",
        "f5_vc": f"{f5['H3_oof_r2']['sim_k3_minus_vc']['pooled_delta_r2']:+.5f}",
        "f6_p": round(float(f6["Omicron_ACE2"]["permuted_null_raw_min_p"]), 4),
        "f7_h28": f"{f7['harm28_minus_add']['mean']:+.5f}",
        "elapsed": elapsed,
    }
    scope_note = ws.build_dynamic_scope_note(
        "Unified {split} confirmatory summary ({n_pass}/{n_tot} families PASS; VAULT_FINAL 100% SEALED): "
        "F1 Arm-1B ANOVA->ACM={f1}; F2 HARPE interior7 rep={f2_rep}; F3 Wong total R4={f3_r4}; "
        "F4 APOBEC core4={f4_core}; F5 CR9114 H3 dR2(SIMk2-M2)={f5_dr2}, dR2(SIMk3-VC)={f5_vc}; "
        "F6 Omicron perm_min_p={f6_p}; F7 PSERM Harm28 dLL={f7_h28}; elapsed={elapsed}s.",
        note_metrics,
    )
    fairness_note = ws.build_dynamic_fairness_note({
        "split": args.split,
        "vault_final_status": "100% SEALED (UNTOUCHED)",
        "family_verdicts": pass_map,
        "runner_sha256": vg.sha256_file(Path(__file__)),
    })

    payload = {
        "version": "v0.3_confirmatory_runner",
        "split": args.split,
        "val_dev_lock_path": lock_path_str,
        "all_primary_pass": all_primary_pass,
        "family_verdicts": {k: bool(v["family_pass"]) for k, v in families.items()},
        "elapsed_seconds": elapsed,
        "scope_note": scope_note,
        "fairness_note": fairness_note,
        "provenance": {
            **prov,
            "thread_env": thread_env,
            "compiled_cache_integrity": cache_info,
            "val_dev_input_hashes": val_input_hashes,
            "runner_sha256": vg.sha256_file(Path(__file__)),
            "import_sha256": {
                str(p.relative_to(REPO_ROOT)).replace("\\", "/"): vg.sha256_file(p)
                for p in sorted((SRC_DIR / "weft_scalefree").glob("*.py"))
            },
        },
        "families": families,
    }
    _atomic_write_json(out_path, payload)
    if partial_path.exists():
        partial_path.unlink()
    print(
        f"\nConfirmatory runner (--split {args.split}) DONE in {elapsed}s | all_primary_pass={all_primary_pass} -> {out_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
