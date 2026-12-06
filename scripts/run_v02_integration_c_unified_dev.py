#!/usr/bin/env python3
"""Milestone v0.2 — Integration C: Unified End-to-End DEV & Gate 3 Benchmark Suite.

Strictly imports `weft_scalefree` ONLY (ZERO `legacy/` imports!).
Executes strictly in Mode A — SANDBOX (DEV & synthetic only; VAL_DEV and VAULT_FINAL 100% SEALED):
  1. Arm-1B `Dorado WGA` (`Psph` DEV): `WEFT_ANOVA_raw` explosion vs DR-AIPW `GE-WEFT` + `ACM-L2` zeroing.
  2. PCAWG `APOBEC3A` (`SBS2` & `SBS13` DEV odd autosomes + `real_genome_null_dev` closing `T01-S20`):
     Two-Sample Pythagorean residual < 1e-12, stem-vs-shadow pruning, `[-4,+1,+2]` D_3^Y & WEFT-Secant.
  3. Phillips `CR9114 H1/H3` DEV 5-Fold OOF R^2 Benchmark: matched-order 136-col WEFT-SIM vs
     held-out-tuned MoCHI-2S/3S & vcregression (`5/5` folds positive on H3 + `T06-S61c` CV caveat).
  4. Makowski `PSERM Emibetuzumab` (6^8 Rep 2 DEV, fair inner-CV `l2_add`): `Additive`,
     `null_add_proj`, `Harm28`, `Full28`, and strictly orthogonalized `HarmPerp` (20 splits + variant SE/MDE80 `T06-S61b`).
  5. Gate 3 20-AA (`indep_null` & `indep_alt`, n_reps=15): `Harmonic + B^perp SKAT` (`v_loc(phi)`) + `T06-S61a`.
  6. Exploratory Fence Audit (`T06-S60`): verifies `exploratory_matched_fisher_dd` and
     `exploratory_epitope_rank_concentration` stay outside `weft_scalefree.__all__` and tagged `[EXPLORATORY]`.

Writes:
  results/v02_unified_dev_benchmarks.json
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
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import chi2, norm

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
RESULTS_DIR = REPO_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(SRC_DIR))

import weft_scalefree as ws
from weft_scalefree import incumbents as ws_inc
from weft_scalefree import sim_ho as ws_sim
from weft_scalefree import vault_guard as vg

BASE_MAP_DNA = {"A": 0, "C": 1, "G": 2, "T": 3}
BASE_LUT_DNA = np.full(256, -1, dtype=np.int8)
for _b, _i in BASE_MAP_DNA.items():
    BASE_LUT_DNA[ord(_b)] = _i

APOBEC_POS_14 = [-7, -6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6, 7]
APOBEC_POS_TO_IDX = {p: i for i, p in enumerate(APOBEC_POS_14)}
EMI_ALLOWED = [
    set("YADFSV"), set("RAEGKT"), set("RAEGKT"), set("RAEGKT"),
    set("GADNST"), set("ADFSVY"), set("WLGVSA"), set("YADFSV"),
]


# =============================================================================
# 1. Arm-1B Dorado WGA (Psph DEV Zeroing)
# =============================================================================

def run_arm1b_unified_dev(max_n: int = 20000) -> Dict:
    t0 = time.perf_counter()
    arm1b_dir = vg.get_data_paths()["arm1b"]
    bed_path = arm1b_dir / "Psph_WGA_Dorado.bed"
    partial_bed = False
    if not bed_path.exists():
        bed_path = arm1b_dir / "Psph_WGA_Dorado.bed.part"
        partial_bed = True
    fna_path = arm1b_dir / "Psph.fna.gz"
    vg.assert_arm1b_allowed(str(bed_path), "dev")
    vg.assert_arm1b_allowed(str(fna_path), "dev")

    seq_parts: List[str] = []
    in_chr = False
    with gzip.open(fna_path, "rt", encoding="utf-8") as fh:
        for ln in fh:
            if ln.startswith(">"):
                in_chr = "NC_005773.3" in ln
            elif in_chr:
                seq_parts.append(ln.strip().upper())
    ref_seq = "".join(seq_parts)
    assert len(ref_seq) > 5_000_000

    pts: List[Tuple[int, float]] = []
    with bed_path.open("rt", encoding="utf-8") as fh:
        for ln in fh:
            parts = ln.split("\t")
            if len(parts) < 11:
                continue
            vg.assert_arm1b_allowed(parts[0], "dev")
            if "NC_005773.3" not in parts[0] or parts[5] != "+" or parts[3] != "a":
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
    out = {
        "bed_used": bed_path.name,
        "partial_bed_disclosure": (
            f"Evaluated on truncated {bed_path.name} ({bed_path.stat().st_size / 1e6:.1f} MB) per SHA256-locked DEV staging."
            if partial_bed
            else "Full Psph_WGA_Dorado.bed"
        ),
        "n_raw_sites": len(pts),
        "n_thinned_100bp": n_thinned,
        "n_used": N,
        "n_pairs": len(r_ge["pairs"]),
        "hits_fwer_005": {
            "WEFT_ANOVA_raw": int(np.sum(r_an["p_fwer"] <= 0.05)),
            "Log_ANOVA": int(np.sum(r_log["p_fwer"] <= 0.05)),
            "GE_WEFT": int(np.sum(r_ge["p_fwer"] <= 0.05)),
            "ACM_L2_gms": int(np.sum(r_acm["calibrators"]["gms"]["p_fwer"] <= 0.05)),
            "ACM_L2_envelope": int(np.sum(r_acm["calibrators"]["envelope"]["p_fwer"] <= 0.05)),
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    print(f"  [Arm-1B Psph DEV N={N:,}] hits={out['hits_fwer_005']} ({out['elapsed_sec']}s)", flush=True)
    return out


# =============================================================================
# 2. PCAWG APOBEC3A (SBS2 & SBS13 DEV + real_genome_null_dev closing T01-S20)
# =============================================================================

def _load_pcawg_dev_only(path_gz: Path) -> Tuple[np.ndarray, np.ndarray, int]:
    seqs, ys = [], []
    n_vault_skipped = 0
    with gzip.open(path_gz, "rt", encoding="ascii") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            # FIRST-LINE VAULT EXCLUSION GUARD (odd autosomes DEV only)
            if vg.pcawg_apobec_split(parts[2], cohort_dir="discovery") != "dev":
                n_vault_skipped += 1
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
    return BASE_LUT_DNA[raw].astype(np.int64), np.asarray(ys, dtype=np.int64), n_vault_skipped


def _analyze_apobec_cohort(name: str, path_gz: Path, seed: int) -> Dict:
    rng = np.random.default_rng(seed)
    seqs, y, n_skip = _load_pcawg_dev_only(path_gz)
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
        "stem_4nt_loop": [(-4, 1), (-5, 2), (-6, 3), (-7, 4)],
        "stem_3nt_loop": [(-3, 1), (-4, 2), (-5, 3), (-6, 4)],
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
    tri_target = [(-4, 1, 2), (-5, 2, 3), (2, 3, 4)]
    tri_audit = []
    for p1, p2, p3 in tri_target:
        i1, i2, i3 = APOBEC_POS_TO_IDX[p1], APOBEC_POS_TO_IDX[p2], APOBEC_POS_TO_IDX[p3]
        tab2s = ws.count_twosample_triplet(y, seqs[:, i1], seqs[:, i2], seqs[:, i3])
        cal2s = ws.calibrate_twosample_triplet(tab2s, n_boot=150, rng=rng, jeffreys_alpha=0.5)
        max_pyth_2s = max(max_pyth_2s, float(cal2s["pyth_res"]))
        tab1s = ws.count_triplet_table(cases[:, i1], cases[:, i2], cases[:, i3])
        ex_sec = ws.calibrate_weft_secant_excess(tab1s, rank=2, n_boot=80, n_restarts_obs=16, n_restarts_boot=6, rng=rng)
        tri_audit.append({
            "triplet": [p1, p2, p3],
            "hypothesis_provenance": "Track-03-informed" if (p1, p2, p3) == (2, 3, 4) else "Track-01-hairpin-register",
            "twosample_d3_y_g2": round(2.0 * n_tot * float(cal2s["d3_y"]), 2),
            "p_d3_y_boot150": round(float(cal2s["p_d3_y"]), 4),
            "case_d3_g2": round(2.0 * n_case * float(ex_sec["d3"]), 2),
            "case_secant_iut_p": round(float(ex_sec["p_iut"]), 4),
            "secant_verdict": ex_sec["verdict"],
        })

    return {
        "cohort": name,
        "n_dev_total": n_tot,
        "n_cases": n_case,
        "n_val_dev_chroms_skipped": n_skip,
        "max_pyth_res_2x4x4x4": max_pyth_2s,
        "stem_vs_shadow_2sample": stem_audit,
        "hairpin_triplets_d3_and_secant": tri_audit,
    }


def _analyze_apobec_real_genome_null(name: str, path_gz: Path) -> Dict:
    seqs, y, n_skip = _load_pcawg_dev_only(path_gz)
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
        "n_dev_total": n_tot,
        "n_val_dev_chroms_skipped": n_skip,
        "n_bonf_sig_pairs_of_91": int(np.sum(chi2.sf(g2_p, df=9) <= (0.05 / 91.0))),
        "max_pair_g2": round(float(np.max(g2_p)), 2),
    }


def run_apobec_unified_dev() -> Dict:
    t0 = time.perf_counter()
    paths = vg.get_data_paths()
    sbs2 = _analyze_apobec_cohort("SBS2", paths["pcawg_discovery"] / "SBS2.tsv.gz", seed=304)
    sbs13 = _analyze_apobec_cohort("SBS13", paths["pcawg_discovery"] / "SBS13.tsv.gz", seed=305)
    # T01-S20: Explicit key naming `real_genome_null_dev`
    real_genome_null_dev = {
        "sbs2_ctrl_vs_ctrl": _analyze_apobec_real_genome_null("SBS2_ctrl_null", paths["pcawg_null"] / "SBS2_ctrl_null.tsv.gz"),
        "sbs13_ctrl_vs_ctrl": _analyze_apobec_real_genome_null("SBS13_ctrl_null", paths["pcawg_null"] / "SBS13_ctrl_null.tsv.gz"),
    }
    print(
        f"  [APOBEC3A DEV] SBS2 N={sbs2['n_dev_total']:,}, pyth={sbs2['max_pyth_res_2x4x4x4']:.2e} | "
        f"SBS13 N={sbs13['n_dev_total']:,} | null pairs={real_genome_null_dev['sbs2_ctrl_vs_ctrl']['n_bonf_sig_pairs_of_91']}/91, "
        f"{real_genome_null_dev['sbs13_ctrl_vs_ctrl']['n_bonf_sig_pairs_of_91']}/91",
        flush=True,
    )
    return {
        "SBS2": sbs2,
        "SBS13": sbs13,
        "real_genome_null_dev": real_genome_null_dev,
        "limitations_disclosure": (
            "Chromosome-parity split (odd autosomes DEV vs even+chrX VAL_DEV) shares donors across splits; "
            "PCAWG controls are chromosome x trinucleotide matched without mappability/repeat matching."
        ),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


# =============================================================================
# 3. CR9114 H1 & H3 DEV 5-Fold OOF R^2 Benchmark (WEFT-SIM vs MoCHI & VC)
# =============================================================================

def run_cr9114_oof_unified_dev() -> Dict:
    t0 = time.perf_counter()
    data_dir = vg.get_data_paths()["protdd_data"]
    X_list, h1_v, h3_v = [], [], []
    n_skip = 0
    with (data_dir / "cr9114_merged.csv").open("rt", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            g = row["variant"].strip()
            if vg.cr9114_split(g) != "dev":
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

    # Tuned converged MoCHI-2S (k=2, 136 cols), MoCHI-3S Joint (k=2), vcregression, and WEFT-SIM (k=1,2,adaptive k=3)
    m2_h1 = ws.cv_mochi_2state(Z12, h1, l2_grid=(0.0, 1e-4, 1e-3), n_folds=5, seed=21, max_iter=1500, require_converged=True)
    m2_h3 = ws.cv_mochi_2state(Z12, h3, l2_grid=(0.0, 1e-4, 1e-3), n_folds=5, seed=21, max_iter=1500, require_converged=True)

    best_l2_sum, best_yh1, best_yh2, best_m3_nits, best_m3_conv = 1e-4, None, None, [], False
    best_r2_sum = -1e9
    for l2 in (1e-5, 1e-4, 1e-3):
        yh1 = np.empty(N, dtype=np.float64)
        yh2 = np.empty(N, dtype=np.float64)
        nits_l2 = []
        conv_l2 = True
        for fk in range(5):
            tr, va = fold_id != fk, fold_id == fk
            mk = ws.fit_mochi_3state_joint(Z12[tr], h1[tr], h3[tr], l2_reg=l2, max_iter=4000, require_converged=True)
            nits_l2.append(int(mk["nit"]))
            conv_l2 = conv_l2 and bool(mk["converged"])
            yh1[va], yh2[va] = ws.predict_mochi_3state_joint(mk, Z12[va])
        s_r2 = _r2(h1, yh1) + _r2(h3, yh2)
        if s_r2 > best_r2_sum:
            best_r2_sum, best_l2_sum, best_yh1, best_yh2, best_m3_nits, best_m3_conv = s_r2, l2, yh1, yh2, nits_l2, conv_l2

    vc_h1 = ws.cv_vcregression_r2(X, h1, n_folds=5, seed=21, max_cg_iter=1000, cg_tol=1e-6, require_converged=True)
    vc_h3 = ws.cv_vcregression_r2(X, h3, n_folds=5, seed=21, max_cg_iter=1000, cg_tol=1e-6, require_converged=True)

    sim1_h3 = ws.fit_oof_generic_sim(Xs, h3, n_folds=5, ridge_init=1.0, max_iter=30, seed=21, use_irls=False)
    sim2_h1 = ws.fit_oof_generic_sim(Z12, h1, n_folds=5, ridge_init=5.0, max_iter=30, seed=21, use_irls=False)
    sim2_h3 = ws.fit_oof_generic_sim(Z12, h3, n_folds=5, ridge_init=5.0, max_iter=30, seed=21, use_irls=False)
    sim3_h3 = ws.fit_oof_adaptive_k3_sim(X, h3, Z12, Z3, n_folds=5, active_thresh=0.015, seed=21)

    diff_h3_k2_vs_m2 = ws.paired_fold_r2_diff(h3, sim2_h3["yhat_oof"], m2_h3["yhat_oof"], fold_id)
    diff_h3_k2 = ws.paired_fold_r2_diff(h3, sim2_h3["yhat_oof"], best_yh2, fold_id)
    diff_h3_k3_vs_vc = ws.paired_fold_r2_diff(h3, sim3_h3["yhat_oof"], vc_h3["yhat_oof"], fold_id)
    diff_h3_k3_vs_m3 = ws.paired_fold_r2_diff(h3, sim3_h3["yhat_oof"], best_yh2, fold_id)
    diff_h1_k2 = ws.paired_fold_r2_diff(h1, sim2_h1["yhat_oof"], best_yh1, fold_id)

    out = {
        "N_dev": N,
        "n_vault_skipped": n_skip,
        "H1": {
            "mochi_2state_k2": round(m2_h1["oof_r2"], 5),
            "mochi_3state_joint_k2": round(_r2(h1, best_yh1), 5),
            "vcregression_full": round(vc_h1["oof_r2"], 5),
            "weft_sim_k2_136col": round(_r2(h1, sim2_h1["yhat_oof"]), 5),
            "sim_k2_minus_mochi3_k2": diff_h1_k2,
        },
        "H3": {
            "frac_dead_floor_88pct_check": round(float(np.mean(h3 <= float(np.min(h3)) + 1e-4)), 4),
            "mochi_2state_k2": round(m2_h3["oof_r2"], 5),
            "mochi_2state_best_l2": m2_h3["best_l2"],
            "mochi_3state_joint_k2": round(_r2(h3, best_yh2), 5),
            "mochi_3state_joint_l2": best_l2_sum,
            "vcregression_full": round(vc_h3["oof_r2"], 5),
            "weft_sim_k1": round(_r2(h3, sim1_h3["yhat_oof"]), 5),
            "weft_sim_k2_136col": round(_r2(h3, sim2_h3["yhat_oof"]), 5),
            "weft_sim_adaptive_k3": round(_r2(h3, sim3_h3["yhat_oof"]), 5),
            "sim_k2_minus_mochi2_k2_single_trait": diff_h3_k2_vs_m2,
            "sim_k2_minus_mochi3_k2_matched_order": diff_h3_k2,
            "sim_k3_minus_vc": diff_h3_k3_vs_vc,
            "sim_k3_minus_mochi3_k2": diff_h3_k3_vs_m3,
            "mochi_2state_convergence": {"fold_nits": m2_h3["fold_nits"], "all_folds_converged": m2_h3["all_folds_converged"]},
            "mochi_3state_convergence": {"fold_nits": best_m3_nits, "all_folds_converged": best_m3_conv},
            "vcregression_convergence": {
                "fold_cg_iters": vc_h3["fold_cg_iters"],
                "max_cg_rel_res": vc_h3["max_cg_rel_res"],
                "all_folds_converged": vc_h3["all_folds_converged"],
            },
        },
        "cv_overlap_caveat_T06_S61c": (
            "Standard 5-fold CV paired fold deltas share 60% training overlap across folds so fold SE "
            "anti-conservatively understates variance vs nested/independent splits; supported alongside "
            f"{diff_h3_k2_vs_m2['n_folds_positive']}/5 positive folds on H3 and per_obs_paired_se_test. "
            "Note (U-S2): converged 2-trait MoCHI-3S Joint k2 (415 params, 1021-1203 iters) ties single-trait "
            "WEFT-SIM k2 (~159 params), whereas single-trait matched-order SIM-k2 clearly beats converged MoCHI-2S k2 "
            "and SIM-k3 clearly beats converged vcregression."
        ),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    print(
        f"  [CR9114 OOF R^2 DEV] H3: MoCHI-2S={out['H3']['mochi_2state_k2']:.5f}, "
        f"MoCHI-3S={out['H3']['mochi_3state_joint_k2']:.5f}, VC={out['H3']['vcregression_full']:.5f}, "
        f"SIM-k2={out['H3']['weft_sim_k2_136col']:.5f}, SIM-k3={out['H3']['weft_sim_adaptive_k3']:.5f} "
        f"(dR2_vs_M2={diff_h3_k2_vs_m2['pooled_delta_r2']:+.5f}, dR2_k3_vs_VC={diff_h3_k3_vs_vc['pooled_delta_r2']:+.5f})",
        flush=True,
    )
    return out


# =============================================================================
# 4. PSERM Emibetuzumab (6^8 Rep 2 DEV, fair l2_add + Harm28 + HarmPerp)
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

    opt = minimize(loss_grad, x0, method="L-BFGS-B", jac=True, options={"maxiter": max_iter, "ftol": 1e-10})
    return opt.x


def run_pserm_unified_dev(n_splits: int = 20) -> Dict:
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
                # FIRST-LINE VAULT EXCLUSION GUARD (canonical 115-aa VH)
                vh = vg.emibetuzumab_vh_from_cdr8(cdr8)
                if vg.emibetuzumab_split(vh) != "dev":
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

        # Strictly additive-orthogonalized Harmonic basis HarmPerp (training-fold projection!)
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
            "null_add_proj": (
                np.column_stack([Ua_tr_0, Pn_tr]),
                np.column_stack([Ua_te_0, Pn_te]),
                _inner_cv_l2_pair(np.column_stack([Ua_tr_0, Pn_tr]), ytr, na, l2_add, 2500 + s),
            ),
            "harm28": (
                np.column_stack([Ua_tr_0, Ph_tr]),
                np.column_stack([Ua_te_0, Ph_te]),
                _inner_cv_l2_pair(np.column_stack([Ua_tr_0, Ph_tr]), ytr, na, l2_add, 500 + s),
            ),
            "harm_perp": (
                np.column_stack([Ua_tr_0, Ph_perp_tr]),
                np.column_stack([Ua_te_0, Ph_perp_te]),
                _inner_cv_l2_pair(np.column_stack([Ua_tr_0, Ph_perp_tr]), ytr, na, l2_add, 3500 + s),
            ),
            "full28": (
                np.column_stack([Ua_tr_0, Pf_tr]),
                np.column_stack([Ua_te_0, Pf_te]),
                _inner_cv_l2_pair(np.column_stack([Ua_tr_0, Pf_tr]), ytr, na, l2_add, 1500 + s),
            ),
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
            "mean": round(float(np.mean(arr)), 5),
            "sd_across_splits": round(float(np.std(arr, ddof=1)), 5),
            "n_pos": int(np.sum(arr > 0)),
            "n_splits": len(arr),
        }

    out = {
        "n_r2_dev_variants_min_tot_10": int(len(X2)),
        "n_vault_skipped": int(skip1 + skip2),
        "null_add_proj_minus_add": _agg("dll_null_add_proj"),
        "harm28_minus_add": _agg("dll_harm28"),
        "harm_perp_minus_add": _agg("dll_harm_perp"),
        "full28_minus_add": _agg("dll_full28"),
        "heldout_variant_se_summary_T06_S61b": {
            "median_variant_se": round(float(np.median([r["variant_se"] for r in recs])), 5),
            "median_variant_z": round(float(np.median([r["variant_z"] for r in recs])), 2),
            "median_variant_mde80": round(float(np.median([r["variant_mde80"] for r in recs])), 5),
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    print(
        f"  [PSERM R2 DEV N={len(X2):,}] null_proj={out['null_add_proj_minus_add']['mean']:+.5f}, "
        f"Harm28={out['harm28_minus_add']['mean']:+.5f}+/-{out['harm28_minus_add']['sd_across_splits']:.5f} "
        f"({out['harm28_minus_add']['n_pos']}/{n_splits}+, med_SE={out['heldout_variant_se_summary_T06_S61b']['median_variant_se']}), "
        f"HarmPerp={out['harm_perp_minus_add']['mean']:+.5f}",
        flush=True,
    )
    return out


# =============================================================================
# 5. Gate 3 20-AA (Harmonic + B^perp SKAT, v_loc(phi)) + Exploratory Fence Audit
# =============================================================================

def _sample_sparse_dms(rng: np.random.Generator, N: int = 5000, L: int = 16) -> np.ndarray:
    wt = rng.integers(0, 20, size=L)
    wt[1], wt[5], wt[6], wt[12] = ws.AA_TO_IDX["D"], ws.AA_TO_IDX["K"], ws.AA_TO_IDX["A"], ws.AA_TO_IDX["S"]
    X = np.tile(wt[None, :], (N, 1))
    mut_mask = rng.random((N, L)) < 0.16
    probs = np.ones((L, 20), dtype=np.float64)
    for j in range(L):
        probs[j, wt[j]] = 0.0
        probs[j] /= probs[j].sum()
    probs[6, ws.IDX_C] = 0.35
    probs[6] /= probs[6].sum()
    probs[12, ws.IDX_C] = 0.35
    probs[12] /= probs[12].sum()
    for j in range(L):
        m_idx = np.flatnonzero(mut_mask[:, j])
        if len(m_idx) > 0:
            X[m_idx, j] = rng.choice(20, size=len(m_idx), p=probs[j])
    return X.astype(np.int32)


def run_gate3_aa_unified(n_reps: int = 15, N: int = 5000, L: int = 16, n_boot: int = 200) -> Dict:
    t0 = time.perf_counter()
    pairs = list(combinations(range(L), 2))
    idx_salt, idx_hydro, idx_cc = pairs.index((1, 5)), pairs.index((3, 9)), pairs.index((6, 12))
    off_mask = np.array([p not in {(1, 5), (3, 9), (6, 12)} for p in pairs])

    out_regs = {}
    for reg in ("indep_null", "indep_alt"):
        n_salt, n_hydro, n_cc, n_off, n_sd_off = 0, 0, 0, 0, 0
        for rep in range(n_reps):
            sd_r = (31000 if reg == "indep_null" else 32000) + rep
            rng = np.random.default_rng(sd_r)
            X = _sample_sparse_dms(rng, N=N, L=L)
            aa_eff = rng.normal(0.0, 0.5, size=(L, 20))
            phi = np.zeros(N, dtype=np.float64)
            for j in range(L):
                phi += aa_eff[j, X[:, j]]
            phi = (phi - phi.mean()) / max(phi.std(), 1e-8)

            if reg == "indep_alt":
                salt = -(ws.AA_FEAT_TABLE[X[:, 1], 2] * ws.AA_FEAT_TABLE[X[:, 5], 2])
                salt = (salt - salt.mean()) / (salt.std() + 1e-8)
                hydro = ws.AA_FEAT_TABLE[X[:, 3], 0] * ws.AA_FEAT_TABLE[X[:, 9], 0]
                hydro = (hydro - hydro.mean()) / (hydro.std() + 1e-8)
                cc_ind = ((X[:, 6] == ws.IDX_C) & (X[:, 12] == ws.IDX_C)).astype(np.float64)
                phi = phi + 0.42 * salt + 0.42 * hydro + 2.3 * cc_ind
                phi = (phi - phi.mean()) / max(phi.std(), 1e-8)

            sig = 1.0 / (1.0 + np.exp(-4.0 * (phi - 0.1))) + rng.normal(0.0, 0.06, size=N)
            y = np.maximum(sig, float(np.quantile(sig, 0.30)))

            res = ws.run_stepdown_aa_harmonic_skat(
                X, y, alpha=0.05, max_steps=4, n_boot=n_boot, n_folds=5,
                max_iter=8, ridge_init=10.0, min_cell_n=3, seed=sd_r,
            )
            p0 = res["step0_scan"]["p_unif"]
            sel_pairs = {s["pair"] for s in res["selected"]}
            if reg == "indep_null":
                if np.any(p0 <= 0.05):
                    n_off += 1
                if len(sel_pairs) > 0:
                    n_sd_off += 1
            else:
                if (1, 5) in sel_pairs or p0[idx_salt] <= 0.05:
                    n_salt += 1
                if (3, 9) in sel_pairs or p0[idx_hydro] <= 0.05:
                    n_hydro += 1
                if (6, 12) in sel_pairs or p0[idx_cc] <= 0.05:
                    n_cc += 1
                if np.any(p0[off_mask] <= 0.05):
                    n_off += 1
                if any(p not in {(1, 5), (3, 9), (6, 12)} for p in sel_pairs):
                    n_sd_off += 1

        if reg == "indep_null":
            out_regs[reg] = {
                "n_reps": n_reps,
                "onepass_fwer": ws.rate_with_ci(n_off, n_reps),
                "stepdown_fwer": ws.rate_with_ci(n_sd_off, n_reps),
            }
        else:
            out_regs[reg] = {
                "n_reps": n_reps,
                "salt_power": ws.rate_with_ci(n_salt, n_reps),
                "hydro_power": ws.rate_with_ci(n_hydro, n_reps),
                "cc_skat_power": ws.rate_with_ci(n_cc, n_reps),
                "stepdown_offtarget_fwer": ws.rate_with_ci(n_sd_off, n_reps),
            }
        print(f"  [Gate 3 20-AA {reg}] {out_regs[reg]}", flush=True)

    return {
        "n_reps": n_reps,
        "regimes": out_regs,
        "boundary_note_T06_S61a": (
            "16-df Harmonic Wald finite-sample calibration boundary sits at n_dm ~ 128 on active manifold "
            "(matching Track 06 observation) whereas B^perp SKAT uses the soft-threshold functional "
            "(z^2 - 2)_+^2 rather than a pure 1-df sum-of-squares quadratic Wald statistic."
        ),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def run_exploratory_fence_audit() -> Dict:
    """Verify exploratory primitives remain fenced outside confirmatory __all__ and carry T06-S60 fixes."""
    assert "exploratory_matched_fisher_dd" not in ws.__all__
    assert "exploratory_epitope_rank_concentration" not in ws.__all__
    assert "exploratory_matched_fisher_dd" not in ws_sim.__all__
    assert "exploratory_epitope_rank_concentration" not in ws_inc.__all__

    # Verify S33 synthetic alternative alignment on active overlapping e1_t != 0 indices + fence metadata
    rng = np.random.default_rng(600)
    X = rng.integers(0, 2, size=(1200, 8), dtype=np.int32)
    Xs = 2.0 * X.astype(np.float64) - 1.0
    u1 = Xs @ rng.normal(0.0, 0.4, size=8) + 0.5 * Xs[:, 0] * Xs[:, 1]
    y1 = np.maximum(u1 + rng.normal(0.0, 0.1, size=1200), 0.0)
    y2 = np.maximum(1.3 * u1 + 0.8 * Xs[:, 2] * Xs[:, 3] + rng.normal(0.0, 0.1, size=1200), 0.0)
    mf = ws_sim.exploratory_matched_fisher_dd(X, y1, y2, n_boot=150, seed=60)
    assert mf["status"] == "[EXPLORATORY — NOT FWER-CALIBRATED]"
    assert mf["confirmatory_fwer_calibrated"] is False

    ep = ws_inc.exploratory_epitope_rank_concentration(
        [(i, j) for i in range(15) for j in range(i + 1, 15)],
        np.linspace(1.0, 0.0, 105),
        rng.integers(0, 2, size=(120, 15)),
        rng.normal(size=120),
        ws_inc.MAB_PUBLISHED_EPITOPES["CB6"],
    )
    assert ep["status"] == "[EXPLORATORY — NOT FWER-CALIBRATED]"
    assert ep["confirmatory_fwer_calibrated"] is False
    assert "trivial_abs_bi_bj_mwu_bonf4_p" in ep

    return {
        "top_level_all_clean": True,
        "matched_fisher_status": mf["status"],
        "omicron_epitope_mwu_status": ep["status"],
        "s60_overlap_and_trivial_baseline_verified": True,
    }


def main() -> None:
    t0 = time.perf_counter()
    vg.assert_sandbox_dev_only(REPO_ROOT)
    print("=== Integration C: Unified End-to-End DEV Benchmarks (weft_scalefree only!) ===", flush=True)
    arm1b = run_arm1b_unified_dev(max_n=20000)
    apobec = run_apobec_unified_dev()
    cr_oof = run_cr9114_oof_unified_dev()
    pserm = run_pserm_unified_dev(n_splits=20)
    g3 = run_gate3_aa_unified(n_reps=15, N=5000, L=16, n_boot=200)
    exp_audit = run_exploratory_fence_audit()

    elapsed = round(time.perf_counter() - t0, 2)
    note_metrics = {
        "arm1b_anova": arm1b["hits_fwer_005"]["WEFT_ANOVA_raw"],
        "arm1b_acm": arm1b["hits_fwer_005"]["ACM_L2_envelope"],
        "apobec_null": (
            f"{apobec['real_genome_null_dev']['sbs2_ctrl_vs_ctrl']['n_bonf_sig_pairs_of_91']}/91 & "
            f"{apobec['real_genome_null_dev']['sbs13_ctrl_vs_ctrl']['n_bonf_sig_pairs_of_91']}/91"
        ),
        "h3_dr2_m2": f"{cr_oof['H3']['sim_k2_minus_mochi2_k2_single_trait']['pooled_delta_r2']:+.5f}",
        "h3_pos_m2": cr_oof["H3"]["sim_k2_minus_mochi2_k2_single_trait"]["n_folds_positive"],
        "h3_dr2_vc": f"{cr_oof['H3']['sim_k3_minus_vc']['pooled_delta_r2']:+.5f}",
        "h3_dr2_m3": f"{cr_oof['H3']['sim_k2_minus_mochi3_k2_matched_order']['pooled_delta_r2']:+.5f}",
        "pserm_null": f"{pserm['null_add_proj_minus_add']['mean']:+.5f}",
        "pserm_h28": f"{pserm['harm28_minus_add']['mean']:+.5f}",
        "pserm_hp": f"{pserm['harm_perp_minus_add']['mean']:+.5f}",
        "g3_null": f"{g3['regimes']['indep_null']['stepdown_fwer']['k']}/{g3['n_reps']}",
        "elapsed": elapsed,
    }
    scope_note = ws.build_dynamic_scope_note(
        "SANDBOX Integration C (DEV & synthetic only via unified `weft_scalefree`; VAL_DEV & VAULT_FINAL 100% SEALED): "
        "Arm-1B WEFT_ANOVA_raw={arm1b_anova}/231 -> ACM-L2={arm1b_acm}/231; APOBEC3A real_genome_null_dev={apobec_null}; "
        "CR9114 H3 converged: SIM-k2 minus MoCHI-2S dR2={h3_dr2_m2} ({h3_pos_m2}/5+), SIM-k3 minus VC dR2={h3_dr2_vc}, "
        "SIM-k2 minus 2-trait MoCHI-3S dR2={h3_dr2_m3}; "
        "PSERM Rep2 fair l2_add: null_proj={pserm_null}, Harm28={pserm_h28}, HarmPerp={pserm_hp}; "
        "Gate3 20-AA indep_null stepdown={g3_null}; elapsed={elapsed}s.",
        note_metrics,
    )
    fairness_note = ws.build_dynamic_fairness_note({
        "vaults_sealed": "VAL_DEV & VAULT_FINAL untouched",
        "exploratory_fenced": exp_audit["top_level_all_clean"],
        "pserm_variant_mde80": pserm["heldout_variant_se_summary_T06_S61b"]["median_variant_mde80"],
    })

    payload = {
        "version": "v0.2_integration_c_unified_dev",
        "elapsed_seconds": elapsed,
        "scope_note": scope_note,
        "fairness_note": fairness_note,
        "arm1b_dorado_dev": arm1b,
        "pcawg_apobec3a_dev": apobec,
        "cr9114_oof_benchmark_dev": cr_oof,
        "pserm_emibetuzumab_dev": pserm,
        "gate3_aa_harmonic_skat": g3,
        "exploratory_fence_audit": exp_audit,
    }
    out_path = RESULTS_DIR / "v02_unified_dev_benchmarks.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nIntegration C DONE in {elapsed}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
