"""Track 01 (WEFT-Skeleton) — Frozen One-Shot `VAL_DEV` Confirmatory Runner (`v06_val_dev_confirmatory.py`).

EXECUTION LOCK (T01-S14):
  - Committed and SHA256-locked in `splits/VAL_DEV_PREREGISTRATION.md` BEFORE any `VAL_DEV` byte is parsed.
  - Refuses to execute `VAL_DEV` unless `--confirm-audit1-go` is explicitly supplied on the CLI.
  - Refuses to overwrite an existing `results/v06_val_dev_confirmatory.json` (single-execution seal).
  - `VAULT_FINAL` remains 100% SEALED and unreferenced.

CONFIRMATORY TARGETS (Strict Decision Rule: confirmed iff ALL primary endpoints pass):
  - T1  HARPE DPR (`harpe_dpr_cell_val_dev.tsv`, SHA256-verified): E1.1 AND E1.2.
        Secondary/diagnostic (cannot rescue primary): E1.3 (vs 17-contig 3-mers),
        plasmid-junction (+17/+35) vs strictly-interior (+18..+34) split & both-rep score > 0
        sensitivity (docs/CROSS_FEED_NOTES.md §2).
  - T2B Wong 2018 MPSA (`psi_9nt.txt` SHA256 buckets 50..74): E2.1 AND E2.2 AND E2.3 AND E2.4.
        Secondary/diagnostic: IKBKAP, linear scale, Bonferroni-gated WEFT_pair_bonf.
  - T3  PCAWG APOBEC3A (`discovery/` & `null/` even autosomes + chrX): E3.1 AND E3.2 AND E3.3.
        Secondary/diagnostic: SBS2 vs SBS13 heterogeneity, Track-03-informed (2,3,4),
        two-sample-gated case-only Secant. (Discloses shared donors across odd/even chroms,
        upstream chrom x tri matching, chrX inclusion, and fixed-best_k retention CIs.)

EXPLICITLY EXCLUDED (Exploratory Only): T2A GENCODE 5'SS, T4 Rfam tRNA & SAM-I.
"""

from __future__ import annotations

import argparse
import gc
import gzip
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy.sparse import hstack as sp_hstack
from scipy.stats import chi2, pearsonr, spearmanr
from sklearn.isotonic import IsotonicRegression

from v03_t1_harpe_dpr import (
    MIN_DNA_COUNT,
    REP1_GZ,
    REP2_GZ,
    composition_features,
    encode_seqs,
    order1_onehot,
    scan_all_pairs_2x4x4,
    sha256_file,
)
from v03_t2_human_5ss import BASE_LUT, VAR_IDX_7, VAR_LABELS_7, WONG_PSI, WONG_SALT
from v03_t3_apobec3a_hairpins import (
    POS_14,
    POS_TO_IDX,
    SBS2_DISC,
    SBS2_NULL,
    SBS13_DISC,
    SBS13_NULL,
    WIN_SLICE,
    test_sbs2_vs_sbs13_heterogeneity,
)
from v05_s2_s3_stress import (
    ALPHA_GRID,
    SchurFoldGram,
    build_pair_features,
    build_triplet_sparse,
    fast_scan_d3y_all_triplets,
    fit_saturating_logistic_link,
    r2_score,
    shuffled_kfold_splits,
)
from weft_skeleton import count_triplet_table, pythagorean_decompose, xlogy_safe
from weft_skeleton_v2 import (
    calibrate_twosample_triplet,
    calibrate_weft_secant,
    count_twosample_triplet,
    fit_ntf_kl,
    fit_q0_twosample,
    stratum_diagnostics,
    twosample_pythagorean_decompose,
)

# ---------------------------------------------------------------------------
# Frozen Paths, Locked SHA256 Digests, Fixed Seeds & Frozen DEV Triplet Lists
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parents[3]
WS_DIR = REPO_ROOT / "workspaces" / "01_weft_skeleton"
OUT_PATH = WS_DIR / "results" / "v06_val_dev_confirmatory.json"

HARPE_VAL_DEV_MANIFEST = Path(
    "/home/oliver/code/weft-audit/splits/manifests/habitat3_harpe/harpe_dpr_cell_val_dev.tsv"
)

LOCKED_INPUT_SHA256 = {
    "harpe_val_dev_manifest": (
        HARPE_VAL_DEV_MANIFEST,
        "6f820cd5e06d8f956559afd87ec9ced68a20e76b2e9ca064f90caaa8e176d9d6",
    ),
    "harpe_rep1": (
        REP1_GZ,
        "6e6c1cd8656f51d49c4cb26c379e09c0398472bb6f9379efd69ab60ca93bc02d",
    ),
    "harpe_rep2": (
        REP2_GZ,
        "5ec2c9358e31ff668cd04a6c53b829e0ee92eb601ff004bfd1811d977ec02964",
    ),
    "wong_psi": (
        WONG_PSI,
        "c86059ef2d89179f04a604b5a730751c3f55fbb7e918c33593427245350f3984",
    ),
    "pcawg_sbs2_disc": (
        SBS2_DISC,
        "765ba9ed3151288ed8a6777ef07b274f5802553e0650970dc7d39be431439975",
    ),
    "pcawg_sbs13_disc": (
        SBS13_DISC,
        "cd05cd39e86c89f587c33a61ddb7ecaae7e59c4e1422265dff61d3a74c8f267e",
    ),
    "pcawg_sbs2_ctrl_null": (
        SBS2_NULL,
        "3eba2bfd92456c62214ba23913b687740f3aaf5b4a6ce1d8ee1e754254dc2a1b",
    ),
    "pcawg_sbs13_ctrl_null": (
        SBS13_NULL,
        "b1b218e04cd83fe6fa19b61148cc9a5833dc16ddbb0d20cc65fe404cd4ce5fc9",
    ),
}

# Fixed seeds (matching DEV scripts verbatim per T01-S14b)
SEED_HARPE = 501
SEED_WONG = 502
SEED_SBS2 = 304
SEED_SBS13 = 305
SEED_HET = 306

# T3 VAL_DEV chromosomes: even autosomes + chrX (chrY unassigned; validation/ VAULT_FINAL sealed!)
VAL_DEV_CHROMS = {f"chr{c}" for c in range(2, 23, 2)} | {"chrX"}

# Frozen T1 HARPE DEV triplet lists (0-based offsets inside +17..+35)
FROZEN_T1_TOP10_PAIR_RES_GENOMIC = [
    (17, 18, 19), (27, 28, 29), (18, 19, 20), (19, 20, 21), (33, 34, 35),
    (28, 29, 30), (26, 27, 28), (25, 26, 27), (29, 30, 31), (20, 21, 22),
]
FROZEN_T1_TOP9_NONCONTIG_GENOMIC = [
    (18, 20, 21), (17, 19, 20), (17, 18, 20), (32, 34, 35), (28, 29, 31),
    (32, 33, 35), (27, 28, 31), (23, 28, 29), (20, 22, 23),
]
FROZEN_T1_TOP10_PAIR_RES = [(a - 17, b - 17, c - 17) for a, b, c in FROZEN_T1_TOP10_PAIR_RES_GENOMIC]
FROZEN_T1_TOP9_NONCONTIG = [(a - 17, b - 17, c - 17) for a, b, c in FROZEN_T1_TOP9_NONCONTIG_GENOMIC]

# T3 E3.2 exact named pair lists (T01-S14a)
T3_CORE_STEM_RUNGS = [(-3, 1), (-4, 2), (-5, 3), (-5, 2)]
T3_RUNG_4NT = [(-4, 1), (-5, 2), (-6, 3), (-7, 4)]
T3_RUNG_3NT = [(-3, 1), (-4, 2), (-5, 3), (-6, 4)]
T3_OFF_DIAG_SHADOWS = [(-5, 1), (-6, 2), (-3, 2), (-4, 3), (-6, 1), (-5, 4)]
T3_CAND_TRIS = [(-4, 1, 2), (-5, 1, 2), (-4, -5, 2), (-5, 2, 3), (-3, -4, 1), (-6, 2, 3), (2, 3, 4)]


def collect_provenance() -> dict:
    """Record git HEAD, dirty status, and SHA256 of this script & all imported Track 01 modules (T01-S15)."""
    git_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    dirty = bool(
        subprocess.check_output(
            ["git", "status", "--porcelain", "--", "workspaces/01_weft_skeleton/"],
            cwd=REPO_ROOT,
            text=True,
        ).strip()
    )
    mod_dir = WS_DIR / "scripts"
    mods = [
        "v06_val_dev_confirmatory.py",
        "weft_skeleton.py",
        "weft_skeleton_v2.py",
        "v03_t1_harpe_dpr.py",
        "v03_t2_human_5ss.py",
        "v03_t3_apobec3a_hairpins.py",
        "v05_s2_s3_stress.py",
    ]
    return {
        "git_head": git_head,
        "workspace_dirty": dirty,
        "script_and_import_sha256": {m: sha256_file(mod_dir / m) for m in mods},
        "seeds": {
            "harpe": SEED_HARPE,
            "wong": SEED_WONG,
            "sbs2": SEED_SBS2,
            "sbs13": SEED_SBS13,
            "het": SEED_HET,
        },
        "alpha_grid": [float(a) for a in ALPHA_GRID],
    }


def verify_locked_inputs() -> dict[str, str]:
    digests = {}
    for key, (path, expected) in LOCKED_INPUT_SHA256.items():
        actual = sha256_file(path)
        if actual != expected:
            raise RuntimeError(f"Input SHA256 mismatch for {key} ({path}): {actual} != {expected}")
        digests[key] = actual
    return digests


# ---------------------------------------------------------------------------
# Target 1 — HARPE DPR (`VAL_DEV`: harpe_dpr_cell_val_dev.tsv)
# ---------------------------------------------------------------------------

def load_harpe_val_dev() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load HARPE VAL_DEV with FIRST-LINE `if seq not in val_dev_set: continue` guard."""
    val_dev_set = set()
    with HARPE_VAL_DEV_MANIFEST.open("r", encoding="utf-8") as fh:
        _hdr = fh.readline()
        for line in fh:
            seq = line.split("\t", 1)[0].strip()
            if len(seq) == 19:
                val_dev_set.add(seq)

    def _parse_rep(path_gz: Path) -> dict[str, tuple[int, float]]:
        out: dict[str, tuple[int, float]] = {}
        with gzip.open(path_gz, "rt", encoding="utf-8") as fh:
            _hdr = fh.readline()
            for line in fh:
                parts = line.strip().split()
                if len(parts) < 7:
                    continue
                seq = parts[1].strip('"')
                # FIRST-LINE VAL_DEV GUARD: strictly excludes DEV, CAL, and VAULT_FINAL!
                if seq not in val_dev_set:
                    continue
                dna = int(parts[2])
                if dna < MIN_DNA_COUNT:
                    continue
                out[seq] = (dna, float(parts[6]))
        return out

    rep1 = _parse_rep(REP1_GZ)
    rep2 = _parse_rep(REP2_GZ)
    common = sorted(set(rep1.keys()) & set(rep2.keys()))
    seqs = encode_seqs(common)
    s1 = np.array([rep1[s][1] for s in common], dtype=np.float64)
    s2 = np.array([rep2[s][1] for s in common], dtype=np.float64)
    y1 = np.log2(s1 + 1.0)
    y2 = np.log2(s2 + 1.0)
    y = 0.5 * (y1 + y2)
    emp_rep_sd = np.abs(y1 - y2) / 2.0
    both_pos_mask = (s1 > 0.0) & (s2 > 0.0)
    return seqs, y, emp_rep_sd, both_pos_mask


def run_t1_harpe_val_dev() -> dict:
    t0 = time.perf_counter()
    rng = np.random.default_rng(SEED_HARPE)
    seqs, y, emp_rep_sd, both_pos_mask = load_harpe_val_dev()
    n_seq = seqs.shape[0]
    frac_zero_any = float(1.0 - np.mean(both_pos_mask))
    print(f"[T1 HARPE VAL_DEV] N={n_seq:,} (score=0 in >=1 rep: {frac_zero_any*100:.2f}%)")

    x_base = np.hstack([order1_onehot(seqs), composition_features(seqs)]).astype(np.float32)
    all_171_pairs = [(i, j) for i in range(19) for j in range(i + 1, 19)]
    x_o1_pairs = np.hstack([x_base, build_pair_features(seqs, all_171_pairs)])

    all_969_tris = [(i, j, k) for i in range(19) for j in range(i + 1, 19) for k in range(j + 1, 19)]
    tri_to_idx = {t: i for i, t in enumerate(all_969_tris)}
    contig_17_tris = [(i, i + 1, i + 2) for i in range(17)]
    z_contig17 = build_triplet_sparse(seqs, contig_17_tris)
    z_frozen10 = build_triplet_sparse(seqs, FROZEN_T1_TOP10_PAIR_RES)
    z_frozen9_nc = build_triplet_sparse(seqs, FROZEN_T1_TOP9_NONCONTIG)
    alpha_969 = 0.05 / 969.0
    alpha_9 = 0.05 / 9.0

    # 1. Non-tautological Independent-Half O2 Null
    perm_idx = rng.permutation(n_seq)
    h1, h2 = perm_idx[: n_seq // 2], perm_idx[n_seq // 2 :]
    g_h1 = SchurFoldGram(x_base[h1])
    r_h1 = g_h1.fit_predict_sparse(y[h1], x_base[h2], apply_isotonic=True)
    res_sd_h1 = float(np.std(y[h1] - r_h1["mono_oof_tr"]))
    y_h2_null = r_h1["pred_mono_va"] + rng.normal(0.0, res_sd_h1, size=len(h2))
    del g_h1
    oof_h2 = np.zeros(len(h2), dtype=np.float64)
    for tr_h2, va_h2 in shuffled_kfold_splits(len(h2), n_splits=5, seed=SEED_HARPE):
        oof_h2[va_h2] = SchurFoldGram(x_base[h2[tr_h2]]).fit_predict_sparse(
            y_h2_null[tr_h2], x_base[h2[va_h2]], apply_isotonic=True
        )["pred_mono_va"]
    y_res_h2 = ((y_h2_null - oof_h2) > np.median(y_h2_null - oof_h2)).astype(np.int64)
    g2_h2, p_h2 = scan_all_pairs_2x4x4(y_res_h2, seqs[h2])
    n_fp_o2_indep = int(np.sum(np.triu(p_h2 <= (0.05 / 171.0), k=1)))

    # 2. Pairwise-only + Isotonic and + Saturating Logistic nulls
    perm_full = rng.permutation(n_seq)
    full_pg = SchurFoldGram(x_o1_pairs[perm_full])
    eta_pair = full_pg.fit_predict_sparse(y[perm_full], x_o1_pairs)["pred_lin_va"]
    del full_pg
    gc.collect()
    iso_pair = IsotonicRegression(out_of_bounds="clip").fit(eta_pair, y)
    mu_iso = iso_pair.predict(eta_pair)
    res_pair = y - mu_iso
    var_bio = max(float(np.var(res_pair)) - float(np.mean(emp_rep_sd ** 2)), 0.0)
    het_sd = np.sqrt(emp_rep_sd ** 2 + var_bio)
    het_sd = het_sd * (float(np.std(res_pair)) / max(float(np.sqrt(np.mean(het_sd ** 2))), 1e-6))
    y_null_iso = mu_iso + rng.normal(0.0, het_sd)
    mu_log, log_params = fit_saturating_logistic_link(eta_pair, y, y_lo=0.0, y_hi=float(np.quantile(y, 0.999)))
    het_sd_log = het_sd * (float(np.std(y - mu_log)) / max(float(np.std(res_pair)), 1e-6))
    y_null_log = mu_log + rng.normal(0.0, het_sd_log)

    # 3. Single-fold-at-a-time 5-fold nested CV across real + 2 nulls + 20 random-10 draws
    splits = shuffled_kfold_splits(n_seq, n_splits=5, seed=SEED_HARPE)
    targets = {
        "real_val_dev": y,
        "null_pairwise_isotonic": y_null_iso,
        "null_pairwise_logistic": y_null_log,
    }
    rand_draws = [[all_969_tris[int(i)] for i in rng.choice(len(all_969_tris), size=10, replace=False)] for _ in range(20)]
    z_rand_draws = [build_triplet_sparse(seqs, ch) for ch in rand_draws]

    arm_keys = [
        "a_mono", "p_lin", "p_mono",
        "c17_lin", "c17_mono",
        "f10_lin", "f10_mono",
        "wp10_lin", "wp10_mono",
        "wp17_lin", "wp17_mono",
        "c17f9_lin", "c17f9_mono",
        "c17nc10_lin", "c17nc10_mono",
    ]
    oofs = {tk: {k: np.zeros(n_seq, dtype=np.float64) for k in arm_keys} for tk in targets}
    oof_rand_lin = [np.zeros(n_seq, dtype=np.float64) for _ in range(20)]
    oof_rand_mono = [np.zeros(n_seq, dtype=np.float64) for _ in range(20)]

    for f_idx, (tr, va) in enumerate(splits):
        t_f = time.perf_counter()
        bg = SchurFoldGram(x_base[tr])
        pg = SchurFoldGram(x_o1_pairs[tr])
        for tk, yt in targets.items():
            rb = bg.fit_predict_sparse(yt[tr], x_base[va], apply_isotonic=True)
            oofs[tk]["a_mono"][va] = rb["pred_mono_va"]
            rp = pg.fit_predict_sparse(yt[tr], x_o1_pairs[va], apply_isotonic=True)
            oofs[tk]["p_lin"][va], oofs[tk]["p_mono"][va] = rp["pred_lin_va"], rp["pred_mono_va"]
            m_tr_p = rp["mono_oof_tr"]

            rc17 = pg.fit_predict_sparse(yt[tr], x_o1_pairs[va], z_contig17[tr], z_contig17[va], apply_isotonic=True)
            oofs[tk]["c17_lin"][va], oofs[tk]["c17_mono"][va] = rc17["pred_lin_va"], rc17["pred_mono_va"]

            rf10 = pg.fit_predict_sparse(yt[tr], x_o1_pairs[va], z_frozen10[tr], z_frozen10[va], apply_isotonic=True)
            oofs[tk]["f10_lin"][va], oofs[tk]["f10_mono"][va] = rf10["pred_lin_va"], rf10["pred_mono_va"]

            zf9_tr = sp_hstack([z_contig17[tr], z_frozen9_nc[tr]], format="csr")
            zf9_va = sp_hstack([z_contig17[va], z_frozen9_nc[va]], format="csr")
            rc17f9 = pg.fit_predict_sparse(yt[tr], x_o1_pairs[va], zf9_tr, zf9_va, apply_isotonic=True)
            oofs[tk]["c17f9_lin"][va], oofs[tk]["c17f9_mono"][va] = rc17f9["pred_lin_va"], rc17f9["pred_mono_va"]

            yb_tr_p = ((yt[tr] - m_tr_p) > np.median(yt[tr] - m_tr_p)).astype(np.int64)
            ord_p = np.argsort(fast_scan_d3y_all_triplets(yb_tr_p, seqs[tr], all_969_tris))[::-1]
            top10_p = [all_969_tris[int(i)] for i in ord_p[:10]]
            top17_p = [all_969_tris[int(i)] for i in ord_p[:17]]
            zp10_tr, zp10_va = build_triplet_sparse(seqs[tr], top10_p), build_triplet_sparse(seqs[va], top10_p)
            rwp10 = pg.fit_predict_sparse(yt[tr], x_o1_pairs[va], zp10_tr, zp10_va, apply_isotonic=True)
            oofs[tk]["wp10_lin"][va], oofs[tk]["wp10_mono"][va] = rwp10["pred_lin_va"], rwp10["pred_mono_va"]

            zp17_tr, zp17_va = build_triplet_sparse(seqs[tr], top17_p), build_triplet_sparse(seqs[va], top17_p)
            rwp17 = pg.fit_predict_sparse(yt[tr], x_o1_pairs[va], zp17_tr, zp17_va, apply_isotonic=True)
            oofs[tk]["wp17_lin"][va], oofs[tk]["wp17_mono"][va] = rwp17["pred_lin_va"], rwp17["pred_mono_va"]

            nc_idx = [
                int(i) for i in ord_p
                if not (all_969_tris[int(i)][1] == all_969_tris[int(i)][0] + 1 and all_969_tris[int(i)][2] == all_969_tris[int(i)][1] + 1)
            ][:10]
            top10_nc = [all_969_tris[i] for i in nc_idx]
            znc_tr = sp_hstack([z_contig17[tr], build_triplet_sparse(seqs[tr], top10_nc)], format="csr")
            znc_va = sp_hstack([z_contig17[va], build_triplet_sparse(seqs[va], top10_nc)], format="csr")
            rc17nc = pg.fit_predict_sparse(yt[tr], x_o1_pairs[va], znc_tr, znc_va, apply_isotonic=True)
            oofs[tk]["c17nc10_lin"][va], oofs[tk]["c17nc10_mono"][va] = rc17nc["pred_lin_va"], rc17nc["pred_mono_va"]

            if tk == "real_val_dev":
                for d_i, zr in enumerate(z_rand_draws):
                    rr = pg.fit_predict_sparse(yt[tr], x_o1_pairs[va], zr[tr], zr[va], apply_isotonic=True)
                    oof_rand_lin[d_i][va], oof_rand_mono[d_i][va] = rr["pred_lin_va"], rr["pred_mono_va"]
        del bg, pg
        gc.collect()
        print(f"  [T1 fold {f_idx + 1}/5 done ({time.perf_counter() - t_f:.1f}s)]")

    out_t1: dict[str, object] = {
        "n_seq": n_seq,
        "frac_zero_in_ge1_rep": round(frac_zero_any, 4),
        "independent_half_o2_null": {
            "n_test_half": len(h2),
            "n_bonf_fake_pairs": n_fp_o2_indep,
            "max_g2": round(float(np.max(g2_h2)), 2),
        },
        "logistic_link_params": log_params,
    }
    for tk, yt in targets.items():
        o = oofs[tk]
        yb_a = ((yt - o["a_mono"]) > np.median(yt - o["a_mono"])).astype(np.int64)
        yb_p = ((yt - o["p_mono"]) > np.median(yt - o["p_mono"])).astype(np.int64)
        g2_a = fast_scan_d3y_all_triplets(yb_a, seqs, all_969_tris)
        g2_p = fast_scan_d3y_all_triplets(yb_p, seqs, all_969_tris)
        p_a = chi2.sf(g2_a, df=27)
        p_p = chi2.sf(g2_p, df=27)

        sig_p_idx = np.where(p_p <= alpha_969)[0]
        sig_p_tris = [all_969_tris[int(i)] for i in sig_p_idx[np.argsort(g2_p[sig_p_idx])[::-1]]]
        n_junc = sum(1 for t in sig_p_tris if (0 in t) or (18 in t))
        n_inter = len(sig_p_tris) - n_junc

        # Frozen list replication counts (exact T01-S14c significance levels!)
        frozen10_sig_969 = sum(1 for t in FROZEN_T1_TOP10_PAIR_RES if p_p[tri_to_idx[t]] <= alpha_969)
        frozen9_nc_sig_9 = sum(1 for t in FROZEN_T1_TOP9_NONCONTIG if p_p[tri_to_idx[t]] <= alpha_9)

        r2_bm = r2_score(yt, o["a_mono"])
        r2_pl, r2_pm = r2_score(yt, o["p_lin"]), r2_score(yt, o["p_mono"])
        r2_c17l, r2_c17m = r2_score(yt, o["c17_lin"]), r2_score(yt, o["c17_mono"])
        r2_f10l, r2_f10m = r2_score(yt, o["f10_lin"]), r2_score(yt, o["f10_mono"])
        r2_wp10l, r2_wp10m = r2_score(yt, o["wp10_lin"]), r2_score(yt, o["wp10_mono"])
        r2_wp17l, r2_wp17m = r2_score(yt, o["wp17_lin"]), r2_score(yt, o["wp17_mono"])
        r2_f9l, r2_f9m = r2_score(yt, o["c17f9_lin"]), r2_score(yt, o["c17f9_mono"])
        r2_ncl, r2_ncm = r2_score(yt, o["c17nc10_lin"]), r2_score(yt, o["c17nc10_mono"])

        rand_ld = [r2_score(yt, oof_rand_lin[d_i]) - r2_pl for d_i in range(20)] if tk == "real_val_dev" else []
        rand_md = [r2_score(yt, oof_rand_mono[d_i]) - r2_pm for d_i in range(20)] if tk == "real_val_dev" else []

        out_t1[tk] = {
            "d3_scan_all969": {
                "n_bonf_sig_add_res": int(np.sum(p_a <= alpha_969)),
                "max_g2_add_res": round(float(np.max(g2_a)), 2),
                "n_bonf_sig_pair_res": int(len(sig_p_tris)),
                "max_g2_pair_res": round(float(np.max(g2_p)), 2),
                "n_sig_junction_touching_17_or_35": n_junc,
                "n_sig_strictly_interior_18_to_34": n_inter,
                "frozen_dev_top10_replicated_bonf969": frozen10_sig_969,
                "frozen_dev_noncontig9_replicated_bonf9": frozen9_nc_sig_9,
            },
            "nested_cv_r2_tuned_alpha": {
                "base_O1_mono": round(r2_bm, 5),
                "linear_scale": {
                    "all_171_pairs": round(r2_pl, 5),
                    "delta_17_contig": round(r2_c17l - r2_pl, 5),
                    "delta_frozen_top10": round(r2_f10l - r2_pl, 5),
                    "delta_weft_pair10": round(r2_wp10l - r2_pl, 5),
                    "delta_weft_pair17": round(r2_wp17l - r2_pl, 5),
                    "delta_frozen9_nc_above_17_contig": round(r2_f9l - r2_c17l, 5),
                    "delta_noncontig10_above_17_contig": round(r2_ncl - r2_c17l, 5),
                    "random10_20draws_mean_delta": round(float(np.mean(rand_ld)), 5) if rand_ld else None,
                },
                "monotone_link_scale": {
                    "all_171_pairs_mono": round(r2_pm, 5),
                    "delta_17_contig_mono": round(r2_c17m - r2_pm, 5),
                    "delta_frozen_top10_mono": round(r2_f10m - r2_pm, 5),
                    "delta_weft_pair10_mono": round(r2_wp10m - r2_pm, 5),
                    "delta_weft_pair17_mono": round(r2_wp17m - r2_pm, 5),
                    "delta_frozen9_nc_above_17_contig_mono": round(r2_f9m - r2_c17m, 5),
                    "delta_noncontig10_above_17_contig_mono": round(r2_ncm - r2_c17m, 5),
                    "random10_20draws_mean_delta_mono": round(float(np.mean(rand_md)), 5) if rand_md else None,
                },
            },
        }

    # Secondary diagnostic (docs/CROSS_FEED_NOTES.md §2): strictly-positive (score > 0 in both reps)
    # and junction (+17/+35) vs strictly-interior (+18..+34) D_3^Y scan on real VAL_DEV!
    yb_pos = ((y[both_pos_mask] - oofs["real_val_dev"]["p_mono"][both_pos_mask]) > np.median(
        y[both_pos_mask] - oofs["real_val_dev"]["p_mono"][both_pos_mask]
    )).astype(np.int64)
    g2_pos = fast_scan_d3y_all_triplets(yb_pos, seqs[both_pos_mask], all_969_tris)
    p_pos = chi2.sf(g2_pos, df=27)
    sig_pos_tris = [all_969_tris[int(i)] for i in np.where(p_pos <= alpha_969)[0]]
    out_t1["secondary_harpe_junction_and_positive_diagnostic"] = {
        "n_both_reps_score_gt0": int(np.sum(both_pos_mask)),
        "both_pos_n_bonf_sig_all969": len(sig_pos_tris),
        "both_pos_n_sig_junction_17_or_35": sum(1 for t in sig_pos_tris if (0 in t) or (18 in t)),
        "both_pos_n_sig_interior_18_to_34": sum(1 for t in sig_pos_tris if (0 not in t) and (18 not in t)),
        "both_pos_max_g2_interior": round(
            float(np.max([g2_pos[i] for i, t in enumerate(all_969_tris) if (0 not in t) and (18 not in t)])), 2
        ),
    }

    # Evaluate exact pre-registered primary endpoints E1.1 and E1.2
    rd = out_t1["real_val_dev"]["d3_scan_all969"]
    ni = out_t1["null_pairwise_isotonic"]["d3_scan_all969"]
    nl = out_t1["null_pairwise_logistic"]["d3_scan_all969"]
    e11_pass = (
        rd["n_bonf_sig_pair_res"] >= 10
        and rd["frozen_dev_top10_replicated_bonf969"] >= 8
        and rd["frozen_dev_noncontig9_replicated_bonf9"] >= 3
        and ni["n_bonf_sig_pair_res"] <= 1
        and nl["n_bonf_sig_pair_res"] <= 1
        and max(ni["max_g2_pair_res"], nl["max_g2_pair_res"]) < 0.25 * rd["max_g2_pair_res"]
    )
    rm = out_t1["real_val_dev"]["nested_cv_r2_tuned_alpha"]["monotone_link_scale"]
    nim = out_t1["null_pairwise_isotonic"]["nested_cv_r2_tuned_alpha"]["monotone_link_scale"]
    nlm = out_t1["null_pairwise_logistic"]["nested_cv_r2_tuned_alpha"]["monotone_link_scale"]
    d_wp10 = rm["delta_weft_pair10_mono"]
    e12_pass = (
        d_wp10 >= 0.010
        and (d_wp10 - rm["random10_20draws_mean_delta_mono"]) >= 0.010
        and (d_wp10 - max(nim["delta_weft_pair10_mono"], nlm["delta_weft_pair10_mono"])) >= 0.010
    )
    out_t1["primary_endpoints"] = {
        "E1_1_anti_mirage_d3_discovery": bool(e11_pass),
        "E1_2_blind_selection_vs_random_and_nulls": bool(e12_pass),
        "T1_CONFIRMED": bool(e11_pass and e12_pass),
    }
    out_t1["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
    return out_t1


# ---------------------------------------------------------------------------
# Target 2B — Wong 2018 3-Loci (`VAL_DEV`: SHA256 Buckets 50..74)
# ---------------------------------------------------------------------------

def run_t2b_wong_val_dev() -> dict:
    t0 = time.perf_counter()
    loci_cols = {"BRCA2": (1, 2), "IKBKAP": (3, 4), "SMN1": (5, 6)}
    data = {k: ([], [], []) for k in loci_cols}

    with WONG_PSI.open("r", encoding="utf-8") as fh:
        _hdr = fh.readline()
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 7:
                continue
            ss = parts[0].strip().upper().replace("U", "T")
            # FIRST-LINE VAL_DEV GUARD: strictly buckets 50..74 ONLY (75..99 VAULT_FINAL sealed!)
            bucket = int(hashlib.sha256(f"{WONG_SALT}:{ss}".encode("ascii")).hexdigest()[:8], 16) % 100
            if not (50 <= bucket < 75):
                continue
            if len(ss) != 9 or ss[3:5] != "GT" or any(ch not in "ACGT" for ch in ss):
                continue
            for lname, (c_psi, c_se) in loci_cols.items():
                try:
                    v_psi = float(parts[c_psi])
                except ValueError:
                    continue
                if not np.isfinite(v_psi):
                    continue
                try:
                    v_se = float(parts[c_se])
                except ValueError:
                    v_se = np.nan
                se_clean = v_se if (np.isfinite(v_se) and v_se > 0.0) else np.nan
                data[lname][0].append(ss)
                data[lname][1].append(v_psi)
                data[lname][2].append(se_clean)

    all_21_pairs = [(i, j) for i in range(7) for j in range(i + 1, 7)]
    all_35_tris = [(i, j, k) for i in range(7) for j in range(i + 1, 7) for k in range(j + 1, 7)]
    alpha_35 = 0.05 / 35.0
    out_loci = {}
    real_g2_vecs = {}

    for idx_l, lname in enumerate(["BRCA2", "IKBKAP", "SMN1"]):
        l_seed = SEED_WONG + idx_l * 17
        rng = np.random.default_rng(l_seed)
        seqs_str, vals, ses = data[lname]
        raw = np.frombuffer("".join(seqs_str).encode("ascii"), dtype=np.uint8).reshape(len(seqs_str), 9)
        s7 = BASE_LUT[raw].astype(np.int64)[:, VAR_IDX_7]
        y = np.asarray(vals, dtype=np.float64)
        se_arr = np.asarray(ses, dtype=np.float64)
        med_se = float(np.nanmedian(se_arr)) if np.any(np.isfinite(se_arr)) else float(np.std(y) * 0.1)
        se_arr = np.where(np.isfinite(se_arr), np.clip(se_arr, 0.0, float(np.nanquantile(se_arr, 0.99))), med_se)
        n_seq = s7.shape[0]

        x_o1 = np.zeros((n_seq, 21), dtype=np.float32)
        for pos in range(7):
            for b in range(3):
                x_o1[:, pos * 3 + b] = (s7[:, pos] == b).astype(np.float32)
        gc_f = np.mean((s7 == 1) | (s7 == 2), axis=1) - 0.5
        gf = np.mean(s7 == 2, axis=1) - 0.25
        af = np.mean(s7 == 0, axis=1) - 0.25
        x_comp = np.column_stack([v ** p for v in (gc_f, gf, af) for p in (1, 2, 3)]).astype(np.float32)
        x_base = np.hstack([x_o1, x_comp])
        x_o1_pairs = np.hstack([x_base, build_pair_features(s7, all_21_pairs)])
        z_all35 = build_triplet_sparse(s7, all_35_tris)

        perm_full = rng.permutation(n_seq)
        full_pg = SchurFoldGram(x_o1_pairs[perm_full])
        eta_pair = full_pg.fit_predict_sparse(y[perm_full], x_o1_pairs)["pred_lin_va"]
        del full_pg
        iso_pair = IsotonicRegression(out_of_bounds="clip").fit(eta_pair, y)
        mu_iso = iso_pair.predict(eta_pair)
        res_pair = y - mu_iso
        var_bio = max(float(np.var(res_pair)) - float(np.mean(se_arr ** 2)), 0.0)
        het_sd = np.sqrt(se_arr ** 2 + var_bio)
        het_sd = het_sd * (float(np.std(res_pair)) / max(float(np.sqrt(np.mean(het_sd ** 2))), 1e-6))
        y_null_iso = np.clip(mu_iso + rng.normal(0.0, het_sd), 0.0, float(np.max(y)))
        mu_log, log_params = fit_saturating_logistic_link(eta_pair, y, y_lo=0.0, y_hi=float(np.quantile(y, 0.995)))
        het_sd_log = het_sd * (float(np.std(y - mu_log)) / max(float(np.std(res_pair)), 1e-6))
        y_null_log = np.clip(mu_log + rng.normal(0.0, het_sd_log), 0.0, float(np.max(y)))

        splits = shuffled_kfold_splits(n_seq, n_splits=5, seed=l_seed)
        targets = {"real_val_dev": y, "null_pairwise_isotonic": y_null_iso, "null_pairwise_logistic": y_null_log}
        rand_draws = [[all_35_tris[int(i)] for i in rng.choice(35, size=5, replace=False)] for _ in range(20)]
        z_rand_draws = [build_triplet_sparse(s7, ch) for ch in rand_draws]

        arm_keys = ["a_mono", "p_lin", "p_mono", "all35_lin", "all35_mono", "wa5_lin", "wa5_mono", "wp5_lin", "wp5_mono", "wpb_lin", "wpb_mono"]
        oofs = {tk: {k: np.zeros(n_seq, dtype=np.float64) for k in arm_keys} for tk in targets}
        oof_rand_lin = [np.zeros(n_seq, dtype=np.float64) for _ in range(20)]
        oof_rand_mono = [np.zeros(n_seq, dtype=np.float64) for _ in range(20)]

        for _f_idx, (tr, va) in enumerate(splits):
            bg = SchurFoldGram(x_base[tr])
            pg = SchurFoldGram(x_o1_pairs[tr])
            for tk, yt in targets.items():
                rb = bg.fit_predict_sparse(yt[tr], x_base[va], apply_isotonic=True)
                oofs[tk]["a_mono"][va] = rb["pred_mono_va"]
                m_tr_a = rb["mono_oof_tr"]
                rp = pg.fit_predict_sparse(yt[tr], x_o1_pairs[va], apply_isotonic=True)
                oofs[tk]["p_lin"][va], oofs[tk]["p_mono"][va] = rp["pred_lin_va"], rp["pred_mono_va"]
                m_tr_p = rp["mono_oof_tr"]

                r35 = pg.fit_predict_sparse(yt[tr], x_o1_pairs[va], z_all35[tr], z_all35[va], apply_isotonic=True)
                oofs[tk]["all35_lin"][va], oofs[tk]["all35_mono"][va] = r35["pred_lin_va"], r35["pred_mono_va"]

                yb_tr_a = ((yt[tr] - m_tr_a) > np.median(yt[tr] - m_tr_a)).astype(np.int64)
                top5_a = [all_35_tris[int(i)] for i in np.argsort(fast_scan_d3y_all_triplets(yb_tr_a, s7[tr], all_35_tris))[::-1][:5]]
                za_tr, za_va = build_triplet_sparse(s7[tr], top5_a), build_triplet_sparse(s7[va], top5_a)
                rwa5 = pg.fit_predict_sparse(yt[tr], x_o1_pairs[va], za_tr, za_va, apply_isotonic=True)
                oofs[tk]["wa5_lin"][va], oofs[tk]["wa5_mono"][va] = rwa5["pred_lin_va"], rwa5["pred_mono_va"]

                yb_tr_p = ((yt[tr] - m_tr_p) > np.median(yt[tr] - m_tr_p)).astype(np.int64)
                g2_tr_p = fast_scan_d3y_all_triplets(yb_tr_p, s7[tr], all_35_tris)
                ord_p = np.argsort(g2_tr_p)[::-1]
                top5_p = [all_35_tris[int(i)] for i in ord_p[:5]]
                zp_tr, zp_va = build_triplet_sparse(s7[tr], top5_p), build_triplet_sparse(s7[va], top5_p)
                rwp5 = pg.fit_predict_sparse(yt[tr], x_o1_pairs[va], zp_tr, zp_va, apply_isotonic=True)
                oofs[tk]["wp5_lin"][va], oofs[tk]["wp5_mono"][va] = rwp5["pred_lin_va"], rwp5["pred_mono_va"]

                bonf_p = [all_35_tris[int(i)] for i in ord_p if float(chi2.sf(float(g2_tr_p[int(i)]), df=27)) <= alpha_35]
                if bonf_p:
                    zb_tr, zb_va = build_triplet_sparse(s7[tr], bonf_p), build_triplet_sparse(s7[va], bonf_p)
                    rwpb = pg.fit_predict_sparse(yt[tr], x_o1_pairs[va], zb_tr, zb_va, apply_isotonic=True)
                    oofs[tk]["wpb_lin"][va], oofs[tk]["wpb_mono"][va] = rwpb["pred_lin_va"], rwpb["pred_mono_va"]
                else:
                    oofs[tk]["wpb_lin"][va], oofs[tk]["wpb_mono"][va] = rp["pred_lin_va"], rp["pred_mono_va"]

                if tk == "real_val_dev":
                    for d_i, zr in enumerate(z_rand_draws):
                        rr = pg.fit_predict_sparse(yt[tr], x_o1_pairs[va], zr[tr], zr[va], apply_isotonic=True)
                        oof_rand_lin[d_i][va], oof_rand_mono[d_i][va] = rr["pred_lin_va"], rr["pred_mono_va"]
            del bg, pg

        locus_out: dict[str, object] = {"n_gt_val_dev": n_seq, "logistic_link_params": log_params}
        rng_j = np.random.default_rng(l_seed + 1000)
        for tk, yt in targets.items():
            o = oofs[tk]
            yb_p = ((yt - o["p_mono"]) > np.median(yt - o["p_mono"])).astype(np.int64)
            g2_p35 = fast_scan_d3y_all_triplets(yb_p, s7, all_35_tris)
            if tk == "real_val_dev":
                real_g2_vecs[lname] = g2_p35
            # Jeffreys n_boot=200 calibration for all chi2-Bonf-significant triplets (E2.1!)
            n_sig_both = 0
            sig_names = []
            for idx_t in np.argsort(g2_p35)[::-1]:
                idx_t = int(idx_t)
                if float(chi2.sf(float(g2_p35[idx_t]), df=27)) > alpha_35:
                    break
                i, j, k = all_35_tris[idx_t]
                tab = count_twosample_triplet(yb_p, s7[:, i], s7[:, j], s7[:, k])
                cal = calibrate_twosample_triplet(tab, n_boot=200, rng=rng_j, jeffreys_alpha=0.5)
                if cal["p_d3_y"] <= 0.05:
                    n_sig_both += 1
                    sig_names.append([VAR_LABELS_7[i], VAR_LABELS_7[j], VAR_LABELS_7[k]])

            r2_pl, r2_pm = r2_score(yt, o["p_lin"]), r2_score(yt, o["p_mono"])
            rand_ld = [r2_score(yt, oof_rand_lin[d_i]) - r2_pl for d_i in range(20)] if tk == "real_val_dev" else []
            rand_md = [r2_score(yt, oof_rand_mono[d_i]) - r2_pm for d_i in range(20)] if tk == "real_val_dev" else []
            locus_out[tk] = {
                "n_bonf_sig_chi2_only": int(np.sum(chi2.sf(g2_p35, df=27) <= alpha_35)),
                "n_bonf_sig_chi2_and_jeffreys": n_sig_both,
                "sig_triplets": sig_names,
                "max_g2_pair_res": round(float(np.max(g2_p35)), 2),
                "nested_cv_r2_tuned_alpha": {
                    "base_O1_mono": round(r2_score(yt, o["a_mono"]), 5),
                    "linear_scale": {
                        "all_21_pairs": round(r2_pl, 5),
                        "delta_all35": round(r2_score(yt, o["all35_lin"]) - r2_pl, 5),
                        "delta_weft_add5": round(r2_score(yt, o["wa5_lin"]) - r2_pl, 5),
                        "delta_weft_pair5": round(r2_score(yt, o["wp5_lin"]) - r2_pl, 5),
                        "delta_weft_pair_bonf": round(r2_score(yt, o["wpb_lin"]) - r2_pl, 5),
                        "random5_20draws_mean_delta": round(float(np.mean(rand_ld)), 5) if rand_ld else None,
                    },
                    "monotone_link_scale": {
                        "all_21_pairs_mono": round(r2_pm, 5),
                        "delta_all35_mono": round(r2_score(yt, o["all35_mono"]) - r2_pm, 5),
                        "delta_weft_add5_mono": round(r2_score(yt, o["wa5_mono"]) - r2_pm, 5),
                        "delta_weft_pair5_mono": round(r2_score(yt, o["wp5_mono"]) - r2_pm, 5),
                        "delta_weft_pair_bonf_mono": round(r2_score(yt, o["wpb_mono"]) - r2_pm, 5),
                        "random5_20draws_mean_delta_mono": round(float(np.mean(rand_md)), 5) if rand_md else None,
                    },
                },
            }
        out_loci[lname] = locus_out
        print(f"  [T2B Wong {lname} VAL_DEV done ({time.perf_counter() - t0:.1f}s)]")

    # Cross-context concordance across all 3 pairs (E2.4)
    cross_corr = {}
    for l1, l2 in [("BRCA2", "SMN1"), ("BRCA2", "IKBKAP"), ("IKBKAP", "SMN1")]:
        rho, p_rho = spearmanr(real_g2_vecs[l1], real_g2_vecs[l2])
        rp, p_r = pearsonr(real_g2_vecs[l1], real_g2_vecs[l2])
        cross_corr[f"{l1}_vs_{l2}"] = {
            "spearman_rho": round(float(rho), 4),
            "spearman_p": float(f"{p_rho:.3e}"),
            "pearson_r": round(float(rp), 4),
            "pearson_p": float(f"{p_r:.3e}"),
        }

    # Evaluate exact pre-registered primary endpoints E2.1..E2.4
    null_counts = [
        out_loci[l][nk]["n_bonf_sig_chi2_and_jeffreys"]
        for l in ["BRCA2", "IKBKAP", "SMN1"]
        for nk in ["null_pairwise_isotonic", "null_pairwise_logistic"]
    ]
    e21_pass = (
        out_loci["BRCA2"]["real_val_dev"]["n_bonf_sig_chi2_and_jeffreys"] >= 4
        and out_loci["SMN1"]["real_val_dev"]["n_bonf_sig_chi2_and_jeffreys"] >= 6
        and (sum(null_counts) / 6.0) <= 0.5
        and max(null_counts) <= 1
    )
    sm_r = out_loci["SMN1"]["real_val_dev"]["nested_cv_r2_tuned_alpha"]["monotone_link_scale"]
    sm_ni = out_loci["SMN1"]["null_pairwise_isotonic"]["nested_cv_r2_tuned_alpha"]["monotone_link_scale"]
    sm_nl = out_loci["SMN1"]["null_pairwise_logistic"]["nested_cv_r2_tuned_alpha"]["monotone_link_scale"]
    e22_pass = (
        sm_r["delta_weft_pair5_mono"] > 0.015
        and sm_r["delta_weft_pair5_mono"] > sm_r["delta_all35_mono"]
        and (sm_r["delta_weft_pair5_mono"] - sm_r["random5_20draws_mean_delta_mono"]) >= 0.015
        and max(sm_ni["delta_weft_pair5_mono"], sm_nl["delta_weft_pair5_mono"]) <= 0.005
    )
    br_r = out_loci["BRCA2"]["real_val_dev"]["nested_cv_r2_tuned_alpha"]["monotone_link_scale"]
    br_ni = out_loci["BRCA2"]["null_pairwise_isotonic"]["nested_cv_r2_tuned_alpha"]["monotone_link_scale"]
    br_nl = out_loci["BRCA2"]["null_pairwise_logistic"]["nested_cv_r2_tuned_alpha"]["monotone_link_scale"]
    e23_pass = (
        br_r["delta_weft_pair5_mono"] >= 0.015
        and (br_r["delta_weft_pair5_mono"] - br_r["random5_20draws_mean_delta_mono"]) >= 0.015
        and (br_r["delta_weft_pair5_mono"] - max(br_ni["delta_weft_pair5_mono"], br_nl["delta_weft_pair5_mono"])) >= 0.015
    )
    e24_pass = cross_corr["BRCA2_vs_SMN1"]["spearman_rho"] >= 0.50

    return {
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "loci": out_loci,
        "cross_context_35triplet_d3_corr": cross_corr,
        "primary_endpoints": {
            "E2_1_anti_mirage_d3_replication": bool(e21_pass),
            "E2_2_smn1_weft5_beats_all35_and_nulls": bool(e22_pass),
            "E2_3_brca2_weft5_beats_random_and_nulls": bool(e23_pass),
            "E2_4_brca2_smn1_cross_context_concordance": bool(e24_pass),
            "T2B_CONFIRMED": bool(e21_pass and e22_pass and e23_pass and e24_pass),
        },
    }


# ---------------------------------------------------------------------------
# Target 3 — PCAWG APOBEC3A (`VAL_DEV`: even autosomes + chrX)
# ---------------------------------------------------------------------------

def load_pcawg_val_dev_only(path_gz: Path) -> tuple[np.ndarray, np.ndarray]:
    seqs, ys = [], []
    with gzip.open(path_gz, "rt", encoding="ascii") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            chrom = parts[2].split("_", 1)[0]
            # FIRST-LINE VAL_DEV GUARD: strictly even autosomes + chrX ONLY!
            if chrom not in VAL_DEV_CHROMS:
                continue
            s30 = parts[0]
            if len(s30) != 30:
                continue
            w14 = s30[WIN_SLICE]
            if any(ch not in "ACGT" for ch in w14):
                continue
            seqs.append(w14)
            ys.append(int(parts[1]))
    raw = np.frombuffer("".join(seqs).encode("ascii"), dtype=np.uint8).reshape(len(seqs), 14)
    return BASE_LUT[raw].astype(np.int64), np.asarray(ys, dtype=np.int64)


def _analyze_t3_cohort_val_dev(name: str, path_gz: Path, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    seqs, y = load_pcawg_val_dev_only(path_gz)
    n_tot = seqs.shape[0]
    n_case = int(np.sum(y == 1))
    n_ctrl = int(np.sum(y == 0))
    t_m1_case = float(np.mean(seqs[y == 1, POS_TO_IDX[-1]] == 3))
    if t_m1_case < 0.90:
        raise RuntimeError(f"{name}: pos -1 T-frac {t_m1_case:.3f} < 0.90")

    pairs_91 = [(i, j) for i in range(14) for j in range(i + 1, 14)]
    tabs_p = np.zeros((len(pairs_91), 2, 4, 4, 1), dtype=np.float64)
    y_shift = y << 4
    for idx_p, (i, j) in enumerate(pairs_91):
        tabs_p[idx_p, :, :, :, 0] = np.bincount(y_shift | (seqs[:, i] << 2) | seqs[:, j], minlength=32).reshape(2, 4, 4)
    p_tabs = tabs_p / float(n_tot)
    q_add = fit_q0_twosample(p_tabs, tol=1e-13, max_iter=500, exact_facial_lp=False)
    g2_p = 2.0 * n_tot * np.sum(xlogy_safe(p_tabs, q_add), axis=(-4, -3, -2, -1))
    g2_mat = np.zeros((14, 14), dtype=np.float64)
    for (i, j), g2v in zip(pairs_91, g2_p):
        g2_mat[i, j] = g2_mat[j, i] = float(g2v)
    alpha_p = 0.05 / 91.0

    stem_audit = {}
    surv_map: dict[tuple[int, int], bool] = {}
    for gname, plist in [("stem_4nt_loop", T3_RUNG_4NT), ("stem_3nt_loop", T3_RUNG_3NT), ("off_diagonal_shadows", T3_OFF_DIAG_SHADOWS)]:
        rows = []
        for pa, pb in plist:
            ia, ib = POS_TO_IDX[pa], POS_TO_IDX[pb]
            ks = [k for k in range(14) if k != ia and k != ib]
            tabs_k = np.stack([count_twosample_triplet(y, seqs[:, ia], seqs[:, ib], seqs[:, k]) for k in ks], axis=0)
            dec_k = twosample_pythagorean_decompose(tabs_k, tol=1e-13, max_iter=600, exact_facial_lp=False)
            g2_d2 = 2.0 * n_tot * dec_k["delta2_y"]
            min_idx = int(np.argmin(g2_d2))
            min_d2 = float(g2_d2[min_idx])
            p_min_d2 = float(chi2.sf(min_d2, df=9))
            surv = bool(p_min_d2 <= alpha_p)
            surv_map[(pa, pb)] = surv
            g2_u = float(g2_mat[ia, ib])

            best_tab = tabs_k[min_idx]
            bt_ret = rng.multinomial(n_tot, np.maximum(best_tab.ravel(), 0.0) / float(n_tot), size=100).reshape(100, 2, 4, 4, 4).astype(np.float64)
            bt_dec = twosample_pythagorean_decompose(bt_ret, tol=1e-10, max_iter=250, exact_facial_lp=False)
            bt_2d = bt_ret.sum(axis=-1, keepdims=True) / float(n_tot)
            bt_q2d = fit_q0_twosample(bt_2d, tol=1e-10, max_iter=250, exact_facial_lp=False)
            bt_u = 2.0 * n_tot * np.sum(xlogy_safe(bt_2d, bt_q2d), axis=(-4, -3, -2, -1))
            bt_ratio = (2.0 * n_tot * bt_dec["delta2_y"]) / np.maximum(bt_u, 1e-12)
            rows.append({
                "pair": f"({pa:+d},{pb:+d})",
                "g2_uncond": round(g2_u, 2),
                "best_s1_k": POS_14[ks[min_idx]],
                "min_delta2_y_g2": round(min_d2, 2),
                "p_min_delta2_y": float(f"{p_min_d2:.3e}"),
                "retention_frac": round(min_d2 / max(g2_u, 1e-12), 4),
                "retention_frac_ci95_fixed_k_boot100": [round(float(np.quantile(bt_ratio, 0.025)), 4), round(float(np.quantile(bt_ratio, 0.975)), 4)],
                "survives_bonf_s1": surv,
            })
        stem_audit[gname] = rows

    cases = seqs[y == 1]
    tri_audit = []
    tri_tables_2s = {}
    for p1, p2, p3 in T3_CAND_TRIS:
        i1, i2, i3 = POS_TO_IDX[p1], POS_TO_IDX[p2], POS_TO_IDX[p3]
        tab2s = count_twosample_triplet(y, seqs[:, i1], seqs[:, i2], seqs[:, i3])
        tri_tables_2s[(p1, p2, p3)] = tab2s
        cal2s = calibrate_twosample_triplet(tab2s, n_boot=200, rng=rng, jeffreys_alpha=0.5)
        p_2s = float(chi2.sf(2.0 * n_tot * cal2s["d3_y"], df=27))
        twosample_sig = (p_2s <= 0.05 / len(T3_CAND_TRIS)) and (cal2s["p_d3_y"] <= 0.05)

        tab1s = count_triplet_table(cases[:, i1], cases[:, i2], cases[:, i3])
        dec1s = pythagorean_decompose(tab1s, tol=1e-14, max_iter=1000)
        p_case_d3 = float(chi2.sf(2.0 * n_case * float(dec1s["d3"]), df=27))
        sec1s = calibrate_weft_secant(tab1s, rank=2, n_boot=100, n_restarts_obs=20, n_restarts_boot=8, rng=rng)
        fit_qp1s = fit_ntf_kl(dec1s["q_pair"], rank=2, n_restarts=20, max_iter=250, rng=rng)
        if not twosample_sig:
            verdict = "twosample_d3_y_bonf7_null_gated_out"
        elif p_case_d3 > 0.05:
            verdict = "no_case_d3_signal_pairwise_rank_gt2" if sec1s["p_secant"] <= 0.05 else "no_case_d3_signal"
        else:
            verdict = "d3_not_K2_mixture" if sec1s["p_secant"] <= 0.05 else "explained_by_K2_mixture"
        tri_audit.append({
            "triplet": [p1, p2, p3],
            "hypothesis_provenance": "Track-03-informed" if (p1, p2, p3) == (2, 3, 4) else "Track-01-hairpin-register",
            "twosample_d3_y_g2": round(2.0 * n_tot * cal2s["d3_y"], 2),
            "p_d3_y_chi2_27": float(f"{p_2s:.3e}"),
            "p_d3_y_boot200": round(cal2s["p_d3_y"], 4),
            "bonf7_sig": bool(twosample_sig),
            "case_secant_ntf2_kl": round(sec1s["ntf_kl_residual"], 6),
            "case_secant_ntf2_kl_qpair": round(float(fit_qp1s["kl_residual"]), 6),
            "case_secant_p": round(sec1s["p_secant"], 4),
            "secant_verdict": verdict,
        })

    n_core_surv = sum(1 for p in T3_CORE_STEM_RUNGS if surv_map[p])
    n_shadow_surv = sum(1 for p in T3_OFF_DIAG_SHADOWS if surv_map[p])
    return {
        "cohort": name,
        "n_val_dev_total": n_tot,
        "n_cases": n_case,
        "n_controls": n_ctrl,
        "n_core_stem_rungs_surviving_of_4": n_core_surv,
        "n_off_diag_shadows_surviving_of_6": n_shadow_surv,
        "stem_vs_shadow_2sample": stem_audit,
        "hairpin_triplets_d3_and_secant": tri_audit,
        "_tri_tables_2s": tri_tables_2s,
    }


def _analyze_t3_ctrl_pseudolabel_val_dev(name: str, path_gz: Path) -> dict:
    """Control-vs-control pseudo-label calibration on VAL_DEV chroms (T01-S18 accurate naming)."""
    seqs, y = load_pcawg_val_dev_only(path_gz)
    n_tot = seqs.shape[0]
    pairs_91 = [(i, j) for i in range(14) for j in range(i + 1, 14)]
    tabs_p = np.zeros((len(pairs_91), 2, 4, 4, 1), dtype=np.float64)
    y_shift = y << 4
    for idx_p, (i, j) in enumerate(pairs_91):
        tabs_p[idx_p, :, :, :, 0] = np.bincount(y_shift | (seqs[:, i] << 2) | seqs[:, j], minlength=32).reshape(2, 4, 4)
    p_tabs = tabs_p / float(n_tot)
    q_add = fit_q0_twosample(p_tabs, tol=1e-13, max_iter=500, exact_facial_lp=False)
    g2_p = 2.0 * n_tot * np.sum(xlogy_safe(p_tabs, q_add), axis=(-4, -3, -2, -1))
    tabs_t = np.stack([
        count_twosample_triplet(y, seqs[:, POS_TO_IDX[a]], seqs[:, POS_TO_IDX[b]], seqs[:, POS_TO_IDX[c]])
        for a, b, c in T3_CAND_TRIS
    ], axis=0)
    dec_t = twosample_pythagorean_decompose(tabs_t, tol=1e-13, max_iter=600, exact_facial_lp=False)
    g2_d3 = 2.0 * n_tot * dec_t["d3_y"]
    return {
        "cohort_calibration": name,
        "n_val_dev_total": n_tot,
        "n_bonf_sig_pairs_of_91": int(np.sum(chi2.sf(g2_p, df=9) <= (0.05 / 91.0))),
        "max_pair_g2": round(float(np.max(g2_p)), 2),
        "n_bonf_sig_cand_triplets_of_7": int(np.sum(chi2.sf(g2_d3, df=27) <= (0.05 / 7.0))),
        "max_cand_d3_y_g2": round(float(np.max(g2_d3)), 2),
    }


def run_t3_apobec_val_dev() -> dict:
    t0 = time.perf_counter()
    res_s2 = _analyze_t3_cohort_val_dev("SBS2_VAL_DEV", SBS2_DISC, seed=SEED_SBS2)
    res_s13 = _analyze_t3_cohort_val_dev("SBS13_VAL_DEV", SBS13_DISC, seed=SEED_SBS13)
    het = test_sbs2_vs_sbs13_heterogeneity(
        res_s2.pop("_tri_tables_2s"), res_s13.pop("_tri_tables_2s"), n_boot=200, seed=SEED_HET
    )
    cal_s2 = _analyze_t3_ctrl_pseudolabel_val_dev("SBS2_CTRL_PSEUDOLABEL_VAL_DEV", SBS2_NULL)
    cal_s13 = _analyze_t3_ctrl_pseudolabel_val_dev("SBS13_CTRL_PSEUDOLABEL_VAL_DEV", SBS13_NULL)

    e31_pass = (
        cal_s2["n_bonf_sig_pairs_of_91"] <= 1
        and cal_s13["n_bonf_sig_pairs_of_91"] <= 1
        and cal_s2["n_bonf_sig_cand_triplets_of_7"] == 0
        and cal_s13["n_bonf_sig_cand_triplets_of_7"] == 0
    )
    e32_pass = (
        res_s2["n_core_stem_rungs_surviving_of_4"] == 4
        and res_s13["n_core_stem_rungs_surviving_of_4"] == 4
        and res_s2["n_off_diag_shadows_surviving_of_6"] <= 1
        and res_s13["n_off_diag_shadows_surviving_of_6"] <= 1
    )
    sbs2_m4_1_2 = res_s2["hairpin_triplets_d3_and_secant"][0]
    e33_pass = bool(sbs2_m4_1_2["bonf7_sig"])
    return {
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "disclosures": {
            "shared_donors_across_odd_even_chroms": True,
            "val_dev_includes_chrX": True,
            "control_matching": "upstream chromosome x trinucleotide only",
            "pseudolabel_calibration_note": "control-vs-control pseudo-label calibration validates statistical calibration only (cannot detect case-control confounding)",
            "retention_ci_note": "bootstrap CIs condition on fixed best_k",
        },
        "sbs2_val_dev": res_s2,
        "sbs13_val_dev": res_s13,
        "sbs2_vs_sbs13_heterogeneity": het,
        "ctrl_pseudolabel_calibration_val_dev": {"sbs2": cal_s2, "sbs13": cal_s13},
        "primary_endpoints": {
            "E3_1_ctrl_pseudolabel_calibration": bool(e31_pass),
            "E3_2_core_rungs_4of4_and_shadows_le1of6": bool(e32_pass),
            "E3_3_sbs2_m4_1_2_d3_y_bonf7_and_boot": bool(e33_pass),
            "T3_CONFIRMED": bool(e31_pass and e32_pass and e33_pass),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Track 01 Frozen One-Shot VAL_DEV Confirmatory Runner")
    parser.add_argument(
        "--confirm-audit1-go",
        action="store_true",
        help="Required explicit safety flag after Claude Fable issues AUDIT 1 GO on VAL_DEV unsealing.",
    )
    parser.add_argument(
        "--dry-run-check",
        action="store_true",
        help="Verify imports, provenance metadata, and locked constants WITHOUT opening any VAL_DEV file.",
    )
    args = parser.parse_args()

    if args.dry_run_check:
        prov = collect_provenance()
        print("=== v06_val_dev_confirmatory.py DRY-RUN CHECK (ZERO VAL_DEV FILES OPENED) ===")
        print(json.dumps(prov, indent=2))
        return

    if not args.confirm_audit1_go:
        print("REFUSED: --confirm-audit1-go is required to unseal VAL_DEV (T01-S14).", file=sys.stderr)
        sys.exit(2)

    if OUT_PATH.exists():
        print(f"REFUSED: {OUT_PATH} already exists (one-shot execution seal, T01-S14).", file=sys.stderr)
        sys.exit(3)

    t0 = time.perf_counter()
    prov = collect_provenance()
    input_digests = verify_locked_inputs()
    print("=== Track 01 (WEFT-Skeleton) ONE-SHOT VAL_DEV CONFIRMATORY EXECUTION ===")

    t2b = run_t2b_wong_val_dev()
    t3 = run_t3_apobec_val_dev()
    t1 = run_t1_harpe_val_dev()

    out = {
        "version": "v0.6_val_dev_confirmatory",
        "split": "VAL_DEV_ONLY (VAULT_FINAL strictly sealed)",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "provenance": prov,
        "verified_input_sha256": input_digests,
        "confirmatory_verdicts": {
            "T1_HARPE_DPR": t1["primary_endpoints"],
            "T2B_WONG_2018": t2b["primary_endpoints"],
            "T3_APOBEC3A": t3["primary_endpoints"],
        },
        "T1_harpe_dpr_val_dev": t1,
        "T2B_wong2018_val_dev": t2b,
        "T3_apobec3a_val_dev": t3,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Saved one-shot VAL_DEV confirmatory artifact: {OUT_PATH} ({out['elapsed_seconds']}s)")
    print(json.dumps(out["confirmatory_verdicts"], indent=2))


if __name__ == "__main__":
    main()
