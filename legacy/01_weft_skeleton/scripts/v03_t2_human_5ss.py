"""Track 01 (WEFT-Skeleton) v0.3 — Target 2: Human Canonical 5'SS (GENCODE v46) +
Wong 2018 BRCA2 MPSA (DEV Only).

STRICT VAULT GUARDS (AGENTS.md §2.6 & splits/SPLIT_PROTOCOL.md):
  - GENCODE v46 / hg38: FIRST-LINE parser guard `if chrom not in DEV_CHROMS: continue`
    (odd autosomes chr1,3,5,7,9,11,13,15,17,19,21 ONLY; even autosomes & sex chroms sealed!).
  - Wong 2018 psi_9nt.txt: FIRST-LINE parser guard `if hash_bucket >= 50: continue`
    (SHA256("weft_skeleton_wong2018_v1:" + ss) % 100 < 50 ONLY; buckets 50..99 sealed!).

Biological Questions Tested on DEV:
  1. GENCODE v46 Human 5'SS (canonical GT donors & all donors, positions [-3,-2,-1,+1,+2,+3,+4,+5,+6]):
     - Exact Pythagorean decomposition across all triplets (max_pyth_res < 1e-12).
     - De-hairballing +3..+6 indirect stacking shadows (|S|=1 and |S|=2 vs Marginal WEFT & plmDCA).
     - Testing the classic (-1, +5) exon/intron compensatory seesaw: direct edge vs unshielded
       collider vs mediated interaction, including sign/odds-ratio of (G at -1, G at +5).
     - Ranking 3-body synergies D_3(i,j,k) and testing with WEFT-Secant (Rank-2 & Rank-3 KL-NTF)
       to separate hidden K=2 subtype mixtures (e.g., GT/GC or U2/U12) from non-K2 3-body structure
       (descriptive DEV illustration only per T01-S5; withdrawn from confirmatory set).
  2. Wong 2018 BRCA2 MPSA (DEV N ~ 16,384, zero phylogeny, experimental PSI):
     - Cross-fitted Order-1 + monotone Isotonic link + composition cubic baseline.
     - Two-Sample 2x4^3 WEFT-Skeleton Dual on residualized splicing Y_res across the 7 variable
       5'SS positions {-3, -2, -1, +3, +4, +5, +6} + 5-fold DEV CV Delta-R^2 verification.

Outputs:
  workspaces/01_weft_skeleton/results/v03_t2_human_5ss_dev.json
"""

from __future__ import annotations

import gzip
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import chi2
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

from v01_skeleton_synthetic import fit_plmdca_scores, pairwise_mi_matrix
from weft_skeleton import (
    cmi_only,
    count_all_triplets,
    count_triplet_table,
    permute_within_k_tables,
    pythagorean_decompose,
    xlogy_safe,
)
from weft_skeleton_v2 import (
    calibrate_twosample_triplet,
    calibrate_weft_secant,
    cmi_only_3way,
    count_quadruplet_table,
    count_twosample_triplet,
    fit_ntf_kl,
    fit_q0_twosample,
    permute_within_s_tables,
    pythagorean_decompose_3way,
    stratum_diagnostics,
    twosample_pythagorean_decompose,
)

GENCODE_GTF = Path("/home/oliver/code/WEFT/data/gencode/gencode.v46.basic.annotation.gtf.gz")
HG38_FA_GZ = Path("/home/oliver/data/weft_shared/hg38.fa.gz")
WONG_PSI = Path("/home/oliver/data/weft_shared/wong2018_loci/psi_9nt.txt")

DEV_CHROMS = {f"chr{c}" for c in range(1, 22, 2)}  # chr1, chr3, ..., chr21 (11 odd autosomes)
WONG_SALT = "weft_skeleton_wong2018_v1"

POS_LABELS_9 = ["-3", "-2", "-1", "+1", "+2", "+3", "+4", "+5", "+6"]
VAR_IDX_7 = [0, 1, 2, 5, 6, 7, 8]  # {-3, -2, -1, +3, +4, +5, +6}
VAR_LABELS_7 = [POS_LABELS_9[i] for i in VAR_IDX_7]

COMP_TRANS = str.maketrans("ACGTacgtNn", "TGCAtgcaNn")
BASE_LUT = np.full(256, -1, dtype=np.int8)
BASE_LUT[ord("A")] = 0
BASE_LUT[ord("C")] = 1
BASE_LUT[ord("G")] = 2
BASE_LUT[ord("T")] = 3
BASE_LUT[ord("U")] = 3


def revcomp(s: str) -> str:
    return s.translate(COMP_TRANS)[::-1]


def extract_gencode_dev_5ss() -> tuple[np.ndarray, dict]:
    """Stream GENCODE v46 + hg38.fa.gz strictly on DEV_CHROMS to extract unique 9-nt 5'SS [-3..+6]."""
    # Step 1: Parse protein-coding exons strictly on DEV_CHROMS (tracking gene_id for T01-S5 cluster diagnostic)
    tx_exons: dict[tuple[str, str, str, str], list[tuple[int, int]]] = defaultdict(list)
    with gzip.open(GENCODE_GTF, "rt", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            parts = line.split("\t", 9)
            if len(parts) < 9:
                continue
            chrom = parts[0]
            # FIRST-LINE VAULT EXCLUSION GUARD (strictly DEV odd autosomes only!)
            if chrom not in DEV_CHROMS:
                continue
            if parts[2] != "exon":
                continue
            attrs = parts[8]
            if 'gene_type "protein_coding"' not in attrs:
                continue
            # Extract transcript_id and gene_id
            ti = attrs.find('transcript_id "')
            gi = attrs.find('gene_id "')
            if ti < 0 or gi < 0:
                continue
            ti += 15
            tj = attrs.find('"', ti)
            tx_id = attrs[ti:tj]
            gi += 9
            gj = attrs.find('"', gi)
            gene_id = attrs[gi:gj]
            start = int(parts[3])  # 1-based inclusive
            end = int(parts[4])    # 1-based inclusive
            strand = parts[6]
            tx_exons[(chrom, strand, tx_id, gene_id)].append((start, end))

    # Build unique genomic donor sites per chrom: (strand, coord) -> deterministic first gene_id
    donors_by_chrom: dict[str, dict[tuple[str, int], str]] = defaultdict(dict)
    for (chrom, strand, _tx, gene_id), exons in tx_exons.items():
        if len(exons) < 2:
            continue
        if strand == "+":
            exons.sort(key=lambda x: x[0])
            for idx in range(len(exons) - 1):
                key = ("+", exons[idx][1])
                if key not in donors_by_chrom[chrom] or gene_id < donors_by_chrom[chrom][key]:
                    donors_by_chrom[chrom][key] = gene_id
        elif strand == "-":
            exons.sort(key=lambda x: x[0], reverse=True)
            for idx in range(len(exons) - 1):
                key = ("-", exons[idx][0])
                if key not in donors_by_chrom[chrom] or gene_id < donors_by_chrom[chrom][key]:
                    donors_by_chrom[chrom][key] = gene_id

    # Step 2: Stream hg38.fa.gz one chromosome at a time (skipping non-DEV chroms completely!)
    seqs_all = []
    gene_ids_all = []
    plus_gt, plus_tot = 0, 0
    minus_gt, minus_tot = 0, 0

    cur_chrom: str | None = None
    cur_chunks: list[str] = []

    def _flush_chrom(chrom_name: str, chunks: list[str]) -> None:
        nonlocal plus_gt, plus_tot, minus_gt, minus_tot
        if chrom_name not in donors_by_chrom:
            return
        seq_str = "".join(chunks).upper()
        n_len = len(seq_str)
        for (strand, coord), gid in sorted(donors_by_chrom[chrom_name].items()):
            if strand == "+":
                lo, hi = coord - 3, coord + 6
                if lo < 0 or hi > n_len:
                    continue
                s9 = seq_str[lo:hi]
            else:
                lo, hi = coord - 7, coord + 2
                if lo < 0 or hi > n_len:
                    continue
                s9 = revcomp(seq_str[lo:hi])
            if len(s9) != 9 or any(ch not in "ACGT" for ch in s9):
                continue
            if strand == "+":
                plus_tot += 1
                if s9[3:5] == "GT":
                    plus_gt += 1
            else:
                minus_tot += 1
                if s9[3:5] == "GT":
                    minus_gt += 1
            seqs_all.append(s9)
            gene_ids_all.append(gid)

    with gzip.open(HG38_FA_GZ, "rt", encoding="ascii") as fh:
        for line in fh:
            if line.startswith(">"):
                if cur_chrom is not None and cur_chrom in DEV_CHROMS:
                    _flush_chrom(cur_chrom, cur_chunks)
                cur_chrom = line[1:].strip().split()[0]
                cur_chunks = []
            else:
                # FIRST-LINE VAULT GUARD in FASTA stream: don't even buffer sealed chroms!
                if cur_chrom in DEV_CHROMS:
                    cur_chunks.append(line.strip())
        if cur_chrom is not None and cur_chrom in DEV_CHROMS:
            _flush_chrom(cur_chrom, cur_chunks)

    plus_gt_frac = plus_gt / max(plus_tot, 1)
    minus_gt_frac = minus_gt / max(minus_tot, 1)
    if plus_gt_frac < 0.95 or minus_gt_frac < 0.95:
        raise RuntimeError(
            f"5'SS coordinate sanity failure! +strand GT={plus_gt_frac:.4f}, -strand GT={minus_gt_frac:.4f}"
        )

    raw = np.frombuffer("".join(seqs_all).encode("ascii"), dtype=np.uint8).reshape(len(seqs_all), 9)
    enc = BASE_LUT[raw].astype(np.int64)
    uniq_genes = sorted(set(gene_ids_all))
    g_map = {g: i for i, g in enumerate(uniq_genes)}
    gene_idx = np.array([g_map[g] for g in gene_ids_all], dtype=np.int64)
    g_counts = np.bincount(gene_idx)
    kish_n_genes = float((g_counts.sum() ** 2) / np.sum(g_counts.astype(np.float64) ** 2))
    qc = {
        "n_unique_dev_donors": len(seqs_all),
        "n_unique_dev_genes": len(uniq_genes),
        "kish_gene_effective_n": round(kish_n_genes, 1),
        "plus_strand_n": plus_tot,
        "plus_strand_gt_frac": round(plus_gt_frac, 4),
        "minus_strand_n": minus_tot,
        "minus_strand_gt_frac": round(minus_gt_frac, 4),
        "gt_total": int(np.sum((enc[:, 3] == 2) & (enc[:, 4] == 3))),
        "gc_total": int(np.sum((enc[:, 3] == 2) & (enc[:, 4] == 1))),
        "other_dinuc_total": int(np.sum(~((enc[:, 3] == 2) & ((enc[:, 4] == 3) | (enc[:, 4] == 1))))),
    }
    return enc, gene_idx, qc


def analyze_gencode_5ss(enc_all: np.ndarray, gene_idx_all: np.ndarray, seed: int = 302) -> dict:
    """Run WEFT-Skeleton (|S|=1, |S|=2, plmDCA, WEFT-Secant) on GENCODE DEV 5'SS.

    STATUS (T01-S5 Option b): Descriptive DEV illustration ONLY (withdrawn from confirmatory
    VAL_DEV claims). Includes an explicit additive-PWM Berkson threshold-selection diagnostic
    and gene-clustered bootstrap to quantify selection-induced -1/+5 seesaw and D_3!
    """
    rng = np.random.default_rng(seed)
    # Canonical GT-only donors on the 7 variable positions {-3, -2, -1, +3, +4, +5, +6}
    gt_mask = (enc_all[:, 3] == 2) & (enc_all[:, 4] == 3)
    enc_gt = enc_all[gt_mask]
    gene_gt = gene_idx_all[gt_mask]
    s7 = enc_gt[:, VAR_IDX_7]
    n_gt = s7.shape[0]

    # 1. Exact Pythagorean decomposition across all ordered triplets of the 7 variable positions
    tabs, trips = count_all_triplets(s7)
    dec = pythagorean_decompose(tabs, tol=1e-15, max_iter=2000, exact_facial_lp=True)
    max_pyth_res = float(np.max(dec["pyth_res"]))
    t_idx = {t: idx for idx, t in enumerate(trips)}

    mi_mat = pairwise_mi_matrix(s7)
    plm_mat = fit_plmdca_scores(s7, reg_lambda=0.001)

    # 2. Pair-by-pair pruning profile across all C(7, 2) = 21 pairs:
    #    Compare Marginal MI vs min_|S|=1 Delta^(2) vs min_|S|=2 Delta^(2) vs plmDCA!
    pairs_21 = [(i, j) for i in range(7) for j in range(i + 1, 7)]
    pair_rows = []
    max_pyth_s2 = 0.0
    for i, j in pairs_21:
        mi_val = float(mi_mat[i, j])
        g2_mi = 2.0 * n_gt * mi_val

        # Best |S|=1 conditioner k
        ks = [k for k in range(7) if k != i and k != j]
        d2_s1 = [(float(dec["delta2"][t_idx[(i, j, k)]]), float(dec["cmi"][t_idx[(i, j, k)]]), k) for k in ks]
        min_d2_s1, cmi_at_best_k, best_k = min(d2_s1, key=lambda x: x[0])

        # Best |S|=2 conditioner (k1, k2)
        s2_cands = [(ks[a], ks[b]) for a in range(len(ks)) for b in range(a + 1, len(ks))]
        tabs_s2 = np.stack([count_quadruplet_table(s7[:, i], s7[:, j], s7[:, k1], s7[:, k2]) for k1, k2 in s2_cands], axis=0)
        dec_s2 = pythagorean_decompose_3way(tabs_s2, tol=1e-14, max_iter=1500, exact_facial_lp=True)
        max_pyth_s2 = max(max_pyth_s2, float(np.max(dec_s2["pyth_res"])))
        best_s2_idx = int(np.argmin(dec_s2["delta2"]))
        min_d2_s2 = float(dec_s2["delta2"][best_s2_idx])
        best_s2 = s2_cands[best_s2_idx]
        sd_s2 = stratum_diagnostics(tabs_s2[best_s2_idx])

        # Exact within-S permutation p-value for CMI at best |S|=2
        pt_s2 = permute_within_s_tables(tabs_s2[best_s2_idx], 300, rng)
        p_cmi_s2 = float((1 + np.sum(cmi_only_3way(pt_s2) >= float(dec_s2["cmi"][best_s2_idx]) - 1e-15)) / 301.0)

        pair_rows.append({
            "pair": f"{VAR_LABELS_7[i]}/{VAR_LABELS_7[j]}",
            "mi_nats": round(mi_val, 6),
            "g2_mi": round(g2_mi, 1),
            "best_s1_k": VAR_LABELS_7[best_k],
            "min_delta2_s1_nats": round(min_d2_s1, 6),
            "s1_retention_frac": round(min_d2_s1 / max(mi_val, 1e-12), 4),
            "best_s2": f"{VAR_LABELS_7[best_s2[0]]},{VAR_LABELS_7[best_s2[1]]}",
            "min_delta2_s2_nats": round(min_d2_s2, 6),
            "s2_retention_frac": round(min_d2_s2 / max(mi_val, 1e-12), 4),
            "p_cmi_s2_perm": round(p_cmi_s2, 4),
            "s2_eff_stratum_n": sd_s2["eff_stratum_n"],
            "s2_kish_n_strata": sd_s2["kish_n_strata"],
            "plmdca_score": round(float(plm_mat[i, j]), 4),
        })

    pair_rows.sort(key=lambda r: -r["g2_mi"])

    # 3. Specific Deep-Dive on (-1, +5) Compensatory Seesaw (indices 2 and 5 in s7!)
    #    Check contingency odds ratio of (G at -1, G at +5) and conditioning on EVERY other site k!
    g_m1 = (s7[:, 2] == 2)  # -1 is G
    g_p5 = (s7[:, 5] == 2)  # +5 is G
    n11 = int(np.sum(g_m1 & g_p5))
    n10 = int(np.sum(g_m1 & (~g_p5)))
    n01 = int(np.sum((~g_m1) & g_p5))
    n00 = int(np.sum((~g_m1) & (~g_p5)))
    odds_ratio_m1_p5 = (n11 * n00) / max(n10 * n01, 1)

    m1_p5_by_k = []
    for k in range(7):
        if k in (2, 5):
            continue
        idx = t_idx[(2, 5, k)]
        m1_p5_by_k.append({
            "k": VAR_LABELS_7[k],
            "mi_m1_p5": round(float(dec["mi_ij"][idx]), 6),
            "cmi": round(float(dec["cmi"][idx]), 6),
            "delta2": round(float(dec["delta2"][idx]), 6),
            "d3": round(float(dec["d3"][idx]), 6),
            "ratio_delta2_over_mi": round(float(dec["delta2"][idx]) / max(float(dec["mi_ij"][idx]), 1e-12), 4),
        })

    # 4. Top 3-Body Synergies D_3(i, j, k) + WEFT-Secant (Rank-2 & Rank-3 NTF!) on GT-only AND All-Donors
    unord_d3 = []
    for i in range(7):
        for j in range(i + 1, 7):
            for k in range(j + 1, 7):
                idx = t_idx[(i, j, k)]
                unord_d3.append((float(dec["d3"][idx]), (i, j, k), idx))
    unord_d3.sort(reverse=True)

    top_d3_gt = []
    for d3_val, (i, j, k), idx in unord_d3[:8]:
        tab = tabs[idx]
        sec2 = calibrate_weft_secant(tab, rank=2, n_boot=100, n_restarts_obs=20, n_restarts_boot=8, rng=rng)
        fit3 = fit_ntf_kl(tab, rank=3, n_restarts=20, max_iter=250, rng=rng)
        fit_qp2 = fit_ntf_kl(dec["q_pair"][idx], rank=2, n_restarts=20, max_iter=250, rng=rng)
        # Also parametric Q_pair bootstrap p-value for D_3 itself
        q_flat = np.maximum(dec["q_pair"][idx].ravel(), 0.0)
        q_flat /= q_flat.sum()
        bt = rng.multinomial(n_gt, q_flat, size=100).reshape(100, 4, 4, 4).astype(np.float64)
        bd = pythagorean_decompose(bt, tol=1e-11, max_iter=300, exact_facial_lp=False)
        p_d3_boot = float((1 + np.sum(bd["d3"] >= d3_val - 1e-15)) / 101.0)
        if p_d3_boot > 0.05:
            verdict = "no_d3_signal_pairwise_rank_gt2" if sec2["p_secant"] <= 0.05 else "no_d3_signal"
        else:
            verdict = "d3_not_K2_mixture" if sec2["p_secant"] <= 0.05 else "explained_by_K2_mixture"
        top_d3_gt.append({
            "triplet": [VAR_LABELS_7[i], VAR_LABELS_7[j], VAR_LABELS_7[k]],
            "d3_nats": round(d3_val, 6),
            "d3_g2": round(2.0 * n_gt * d3_val, 1),
            "p_d3_boot100": round(p_d3_boot, 4),
            "ntf2_kl": round(sec2["ntf_kl_residual"], 6),
            "ntf2_kl_qpair": round(float(fit_qp2["kl_residual"]), 6),
            "ntf2_g2": round(2.0 * n_gt * sec2["ntf_kl_residual"], 1),
            "p_secant_k2": round(sec2["p_secant"], 4),
            "ntf3_kl": round(float(fit3["kl_residual"]), 6),
            "max_sigma3": round(sec2["max_sigma3"], 5),
            "verdict": verdict,
        })

    # Also test GT+GC all donors including +2 (e.g., (-1, +2, +5) where +2 switches T vs C!)
    # Does WEFT-Secant recognize (+2, -1, +5) or (+2, +4, +5) when GC donors are included?
    t_gc = count_triplet_table(enc_all[:, 2], enc_all[:, 4], enc_all[:, 7])  # (-1, +2, +5)
    dec_gc = pythagorean_decompose(t_gc, tol=1e-15, max_iter=2000, exact_facial_lp=True)
    sec_gc = calibrate_weft_secant(t_gc, rank=2, n_boot=100, n_restarts_obs=20, n_restarts_boot=8, rng=rng)
    fit_qp_gc = fit_ntf_kl(dec_gc["q_pair"], rank=2, n_restarts=20, max_iter=250, rng=rng)
    gc_subtype_test = {
        "triplet": ["-1", "+2", "+5"],
        "n_all_donors": int(enc_all.shape[0]),
        "d3_g2": round(2.0 * enc_all.shape[0] * float(dec_gc["d3"]), 1),
        "delta2_g2": round(2.0 * enc_all.shape[0] * float(dec_gc["delta2"]), 1),
        "ntf2_kl": round(sec_gc["ntf_kl_residual"], 6),
        "ntf2_kl_qpair": round(float(fit_qp_gc["kl_residual"]), 6),
        "p_secant_k2": round(sec_gc["p_secant"], 4),
        "max_sigma3": round(sec_gc["max_sigma3"], 5),
    }

    # 5. T01-S5 Berkson Threshold-Selection Diagnostic (Purely Additive PWM + Selection)
    #    & Gene-Clustered Bootstrap on (-1,+5) OR and [-1,+4,+5] D_3!
    p_bg = np.array([0.29, 0.21, 0.21, 0.29], dtype=np.float64)  # hg38 ~42% GC
    pwm = np.zeros((7, 4), dtype=np.float64)
    for col in range(7):
        p_obs = (np.bincount(s7[:, col], minlength=4) + 1.0) / (n_gt + 4.0)
        pwm[col] = np.log(p_obs / p_bg)
    # Sample M = 1,000,000 independent background 7-mers and select top n_gt by additive PWM score
    # (exact 100% additive score threshold reproducing a canonical splicing-strength selection trap!)
    n_pool = 1_000_000
    pool = rng.choice(4, size=(n_pool, 7), p=p_bg)
    scores_pool = np.zeros(n_pool, dtype=np.float64)
    for col in range(7):
        scores_pool += pwm[col, pool[:, col]]
    # Add realistic noise (sigma=0.6 nats) so threshold selection is soft-sigmoid matching observed marginals
    scores_noisy = scores_pool + rng.normal(0.0, 0.6, size=n_pool)
    sel_idx = np.argpartition(scores_noisy, n_pool - n_gt)[n_pool - n_gt :]
    s7_berk = pool[sel_idx]
    b_gm1 = s7_berk[:, 2] == 2
    b_gp5 = s7_berk[:, 5] == 2
    bn11, bn10 = int(np.sum(b_gm1 & b_gp5)), int(np.sum(b_gm1 & (~b_gp5)))
    bn01, bn00 = int(np.sum((~b_gm1) & b_gp5)), int(np.sum((~b_gm1) & (~b_gp5)))
    berk_or = (bn11 * bn00) / max(bn10 * bn01, 1)
    tab_berk_tri = count_triplet_table(s7_berk[:, 2], s7_berk[:, 4], s7_berk[:, 5])  # [-1, +4, +5]
    dec_berk_tri = pythagorean_decompose(tab_berk_tri, tol=1e-14, max_iter=1500, exact_facial_lp=True)

    # Gene-clustered bootstrap (100 draws resampling whole genes!) for [-1/+5] OR and [-1,+4,+5] D_3
    # Build per-gene 4x4x4 counts for [-1, +4, +5] (indices 2, 4, 5 in s7)
    uniq_g_gt, inv_g = np.unique(gene_gt, return_inverse=True)
    n_genes_gt = len(uniq_g_gt)
    tri_code = (s7[:, 2] << 4) | (s7[:, 4] << 2) | s7[:, 5]
    gene_tri_counts = np.zeros((n_genes_gt, 64), dtype=np.int64)
    np.add.at(gene_tri_counts, (inv_g, tri_code), 1)
    boot_ors = []
    boot_d3_g2s = []
    for _ in range(100):
        gw = rng.multinomial(n_genes_gt, np.full(n_genes_gt, 1.0 / n_genes_gt))
        btab = (gw @ gene_tri_counts).reshape(4, 4, 4).astype(np.float64)
        bn_tot = float(btab.sum())
        bdec = pythagorean_decompose(btab, tol=1e-11, max_iter=300, exact_facial_lp=False)
        boot_d3_g2s.append(2.0 * bn_tot * float(bdec["d3"]))
        bm1p5 = btab.sum(axis=1)  # (4, 4) for (-1, +5)
        c11 = bm1p5[2, 2]
        c10 = bm1p5[2, :].sum() - c11
        c01 = bm1p5[:, 2].sum() - c11
        c00 = bn_tot - c11 - c10 - c01
        boot_ors.append((c11 * c00) / max(c10 * c01, 1.0))

    berkson_diag = {
        "status": "EXPLORATORY_DESCRIPTIVE_DEV_ONLY (T01-S5 option b: withdrawn from confirmatory set)",
        "additive_pwm_selection_null": {
            "n_pool": n_pool,
            "n_selected": n_gt,
            "berkson_null_odds_ratio_GG_m1_p5": round(float(berk_or), 4),
            "observed_odds_ratio_GG_m1_p5": round(float(odds_ratio_m1_p5), 4),
            "berkson_null_m1_p4_p5_d3_g2": round(2.0 * n_gt * float(dec_berk_tri["d3"]), 1),
            "observed_m1_p4_p5_d3_g2": round(2.0 * n_gt * float(dec["d3"][t_idx[(2, 4, 5)]]), 1),
        },
        "gene_clustered_bootstrap_100": {
            "n_unique_gt_genes": n_genes_gt,
            "or_GG_m1_p5_ci95": [round(float(np.quantile(boot_ors, 0.025)), 4), round(float(np.quantile(boot_ors, 0.975)), 4)],
            "m1_p4_p5_d3_g2_ci95": [round(float(np.quantile(boot_d3_g2s, 0.025)), 1), round(float(np.quantile(boot_d3_g2s, 0.975)), 1)],
        },
    }

    return {
        "confirmatory_status": "EXPLORATORY_DESCRIPTIVE_DEV_ONLY (withdrawn from confirmatory VAL_DEV set per T01-S5)",
        "n_gt_donors": n_gt,
        "max_pyth_res_s1": max_pyth_res,
        "max_pyth_res_s2": max_pyth_s2,
        "all_21_pairs": pair_rows,
        "seesaw_m1_p5": {
            "counts_G_m1_x_G_p5": {"GG": n11, "G_nonG": n10, "nonG_G": n01, "nonG_nonG": n00},
            "odds_ratio_GG": round(odds_ratio_m1_p5, 4),
            "conditioning_by_k": m1_p5_by_k,
        },
        "top8_d3_gt_only": top_d3_gt,
        "all_donors_gt_gc_subtype_check": gc_subtype_test,
        "t01_s5_berkson_and_gene_cluster_diagnostic": berkson_diag,
    }


def analyze_wong2018_brca2_dev(seed: int = 303) -> dict:
    """Analyze Wong 2018 BRCA2 MPSA (DEV 50% SHA256 split, zero phylogeny, experimental PSI)."""
    seqs_str = []
    psi_vals = []
    with WONG_PSI.open("r", encoding="utf-8") as fh:
        header = fh.readline()
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            ss = parts[0].strip().upper().replace("U", "T")
            # FIRST-LINE VAULT EXCLUSION GUARD (strictly DEV buckets 0..49 ONLY!)
            bucket = int(hashlib.sha256(f"{WONG_SALT}:{ss}".encode("ascii")).hexdigest()[:8], 16) % 100
            if bucket >= 50:
                continue
            if len(ss) != 9 or any(ch not in "ACGT" for ch in ss):
                continue
            try:
                val = float(parts[1])
            except ValueError:
                continue
            if not np.isfinite(val):
                continue
            seqs_str.append(ss)
            psi_vals.append(val)

    raw = np.frombuffer("".join(seqs_str).encode("ascii"), dtype=np.uint8).reshape(len(seqs_str), 9)
    enc = BASE_LUT[raw].astype(np.int64)
    y = np.asarray(psi_vals, dtype=np.float64)
    # Focus on canonical GT variants (pos +1=G, +2=T) for clean 7-site epistasis ([-3,-2,-1,+3,+4,+5,+6])
    # Wait: check what +1/+2 symbols exist in Wong 2018 psi_9nt!
    dinuc_counts = {
        "GT": int(np.sum((enc[:, 3] == 2) & (enc[:, 4] == 3))),
        "GC": int(np.sum((enc[:, 3] == 2) & (enc[:, 4] == 1))),
        "other": int(np.sum(~((enc[:, 3] == 2) & ((enc[:, 4] == 3) | (enc[:, 4] == 1))))),
    }
    gt_mask = (enc[:, 3] == 2) & (enc[:, 4] == 3)
    s7 = enc[gt_mask][:, VAR_IDX_7]
    y_gt = y[gt_mask]
    n_seq = s7.shape[0]

    # Cross-fitted Order-1 + monotone Isotonic link + GC/G/A cubic baseline on BRCA2 PSI
    x_o1 = np.zeros((n_seq, 7 * 3), dtype=np.float64)
    for pos in range(7):
        for b in range(3):
            x_o1[:, pos * 3 + b] = (s7[:, pos] == b).astype(np.float64)
    gc = np.mean((s7 == 1) | (s7 == 2), axis=1)
    gf = np.mean(s7 == 2, axis=1)
    af = np.mean(s7 == 0, axis=1)
    # Fixed deterministic centering constants (zero cross-fold mean leakage)
    x_comp = np.column_stack([(v - c0) ** p for (v, c0) in ((gc, 0.5), (gf, 0.25), (af, 0.25)) for p in (1, 2, 3)])
    x_base = np.hstack([x_o1, x_comp])

    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    oof_lin = np.zeros_like(y_gt)
    oof_mono = np.zeros_like(y_gt)
    for tr, va in kf.split(s7):
        m = Ridge(alpha=1.0).fit(x_base[tr], y_gt[tr])
        ptr, pva = m.predict(x_base[tr]), m.predict(x_base[va])
        oof_lin[va] = pva
        iso = IsotonicRegression(out_of_bounds="clip").fit(ptr, y_gt[tr])
        oof_mono[va] = iso.predict(pva)

    res = y_gt - oof_mono
    y_res = (res > np.median(res)).astype(np.int64)

    # Scan all 21 pairs via exact 2x4x4 IPF
    pairs_21 = [(i, j) for i in range(7) for j in range(i + 1, 7)]
    tabs_p = np.zeros((21, 2, 4, 4, 1), dtype=np.float64)
    for idx_p, (i, j) in enumerate(pairs_21):
        code = (y_res << 4) | (s7[:, i] << 2) | s7[:, j]
        tabs_p[idx_p, :, :, :, 0] = np.bincount(code, minlength=32).reshape(2, 4, 4)
    p_tabs = tabs_p / float(n_seq)
    q_add = fit_q0_twosample(p_tabs, tol=1e-13, max_iter=500, exact_facial_lp=False)
    g2_p = 2.0 * n_seq * np.sum(xlogy_safe(p_tabs, q_add), axis=(-4, -3, -2, -1))
    alpha_p = 0.05 / 21.0

    sig_pairs = []
    pair_table = []
    for (i, j), g2v in zip(pairs_21, g2_p):
        pv = float(chi2.sf(float(g2v), df=9))
        if pv <= alpha_p:
            sig_pairs.append((i, j))
        pair_table.append({
            "pair": f"{VAR_LABELS_7[i]}/{VAR_LABELS_7[j]}",
            "g2_y_res": round(float(g2v), 2),
            "p_chi2_9": float(f"{pv:.3e}"),
            "bonf_sig": bool(pv <= alpha_p),
        })
    pair_table.sort(key=lambda r: -r["g2_y_res"])

    # Scan all C(7, 3) = 35 unordered triplets with Two-Sample 2x4^3 Pythagorean Dual!
    rng = np.random.default_rng(seed)
    triplets_35 = [(i, j, k) for i in range(7) for j in range(i + 1, 7) for k in range(j + 1, 7)]
    tabs_35 = np.stack([count_twosample_triplet(y_res, s7[:, i], s7[:, j], s7[:, k]) for i, j, k in triplets_35], axis=0)
    dec_35 = twosample_pythagorean_decompose(tabs_35, tol=1e-14, max_iter=1500, exact_facial_lp=True)
    max_pyth_wong = float(np.max(dec_35["pyth_res"]))
    alpha_t = 0.05 / 35.0

    tri_rows = []
    sig_tris = []
    for idx_t, (i, j, k) in enumerate(triplets_35):
        g3 = float(2.0 * n_seq * dec_35["d3_y"][idx_t])
        g2d = float(2.0 * n_seq * dec_35["delta2_y"][idx_t])
        p3 = float(chi2.sf(g3, df=27))
        tri_rows.append((g3, (i, j, k), idx_t, g2d, p3))
    tri_rows.sort(reverse=True)

    top_tris_cal = []
    for g3, (i, j, k), idx_t, g2d, p3 in tri_rows[:8]:
        cal = calibrate_twosample_triplet(tabs_35[idx_t], n_boot=200, rng=rng, jeffreys_alpha=0.5)
        is_sig = (p3 <= alpha_t) and (cal["p_d3_y"] <= 0.05)
        if is_sig:
            sig_tris.append((i, j, k))
        top_tris_cal.append({
            "triplet": [VAR_LABELS_7[i], VAR_LABELS_7[j], VAR_LABELS_7[k]],
            "d3_y_g2": round(g3, 2),
            "delta2_y_g2": round(g2d, 2),
            "p_chi2_27": float(f"{p3:.3e}"),
            "p_boot200": round(cal["p_d3_y"], 4),
            "bonf_sig": bool(is_sig),
        })

    # Strictly leak-free 5-fold DEV CV R^2 verification on BRCA2 PSI:
    # IsotonicRegression is fit STRICTLY inside each outer training fold `tr` (using inner 3-fold OOF
    # for `mono_tr` and full `tr` -> `va` for `mono_va` -> zero outer-fold leakage!).
    def _cv_r2(p_list, t_list=None):
        inter_blocks = []
        if p_list:
            pf = np.zeros((n_seq, len(p_list) * 9), dtype=np.float64)
            for idx_p, (i, j) in enumerate(p_list):
                col = idx_p * 9
                for a in range(3):
                    for b in range(3):
                        pf[:, col] = ((s7[:, i] == a) & (s7[:, j] == b)).astype(np.float64)
                        col += 1
            inter_blocks.append(pf)
        if t_list:
            tf = np.zeros((n_seq, len(t_list) * 27), dtype=np.float64)
            for idx_t, (i, j, k) in enumerate(t_list):
                col = idx_t * 27
                for a in range(3):
                    for b in range(3):
                        for c in range(3):
                            tf[:, col] = ((s7[:, i] == a) & (s7[:, j] == b) & (s7[:, k] == c)).astype(np.float64)
                            col += 1
            inter_blocks.append(tf)
        x_int = np.hstack(inter_blocks) if inter_blocks else None
        oof = np.zeros_like(y_gt)
        for tr, va in kf.split(s7):
            kf_in = KFold(n_splits=3, shuffle=True, random_state=seed)
            mono_tr = np.zeros(len(tr), dtype=np.float64)
            for itr, iva in kf_in.split(tr):
                idx_itr, idx_iva = tr[itr], tr[iva]
                m_in = Ridge(alpha=1.0).fit(x_base[idx_itr], y_gt[idx_itr])
                iso_in = IsotonicRegression(out_of_bounds="clip").fit(m_in.predict(x_base[idx_itr]), y_gt[idx_itr])
                mono_tr[iva] = iso_in.predict(m_in.predict(x_base[idx_iva]))
            m_tr = Ridge(alpha=1.0).fit(x_base[tr], y_gt[tr])
            iso_tr = IsotonicRegression(out_of_bounds="clip").fit(m_tr.predict(x_base[tr]), y_gt[tr])
            mono_va = iso_tr.predict(m_tr.predict(x_base[va]))
            if x_int is None:
                xtr = np.hstack([x_base[tr], mono_tr[:, None]])
                xva = np.hstack([x_base[va], mono_va[:, None]])
            else:
                xtr = np.hstack([x_base[tr], mono_tr[:, None], x_int[tr]])
                xva = np.hstack([x_base[va], mono_va[:, None], x_int[va]])
            oof[va] = Ridge(alpha=5.0).fit(xtr, y_gt[tr]).predict(xva)
        return 1.0 - float(np.sum((y_gt - oof) ** 2)) / float(np.sum((y_gt - y_gt.mean()) ** 2))

    r2_base = _cv_r2([])
    r2_pairs = _cv_r2(sig_pairs)
    r2_tris = _cv_r2(sig_pairs, sig_tris[:5])
    r2_all21 = _cv_r2(pairs_21)
    r2_all21_tris = _cv_r2(pairs_21, sig_tris[:5])

    return {
        "n_dev_total": len(seqs_str),
        "dinuc_counts": dinuc_counts,
        "n_gt_dev": n_seq,
        "max_pyth_res": max_pyth_wong,
        "n_bonf_sig_pairs": len(sig_pairs),
        "top10_pairs": pair_table[:10],
        "n_bonf_sig_d3_triplets": len(sig_tris),
        "top8_d3_y_triplets": top_tris_cal,
        "dev_5fold_cv_r2": {
            "order1_monotone_plus_comp": round(r2_base, 5),
            "plus_sig_pairs": round(r2_pairs, 5),
            "delta_r2_pairs": round(r2_pairs - r2_base, 5),
            "plus_sig_pairs_and_top_d3": round(r2_tris, 5),
            "delta_r2_d3_above_pairs": round(r2_tris - r2_pairs, 5),
            "plus_all_21_pairs": round(r2_all21, 5),
            "plus_all_21_pairs_and_top_d3": round(r2_all21_tris, 5),
            "delta_r2_d3_above_all_21_pairs": round(r2_all21_tris - r2_all21, 5),
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=== WEFT-Skeleton v0.3 — Target 2: Human 5'SS (GENCODE v46) + Wong 2018 BRCA2 (DEV) ===")

    t1 = time.perf_counter()
    enc_all, gene_idx_all, qc = extract_gencode_dev_5ss()
    print(f"[GENCODE v46 DEV Extraction ({time.perf_counter() - t1:.1f}s)] "
          f"N={qc['n_unique_dev_donors']:,} (genes={qc['n_unique_dev_genes']:,}, Kish N_eff={qc['kish_gene_effective_n']}, "
          f"+GT={qc['plus_strand_gt_frac']:.4f}, -GT={qc['minus_strand_gt_frac']:.4f}; "
          f"GT={qc['gt_total']:,}, GC={qc['gc_total']:,}, other={qc['other_dinuc_total']:,})")

    gencode_res = analyze_gencode_5ss(enc_all, gene_idx_all, seed=302)
    print(f"[GENCODE GT-only N={gencode_res['n_gt_donors']:,}] max_pyth_s1={gencode_res['max_pyth_res_s1']:.2e}, max_pyth_s2={gencode_res['max_pyth_res_s2']:.2e}")
    print("  Top 10 pairs (MI vs |S|=1 vs |S|=2 retention vs plmDCA):")
    for r in gencode_res["all_21_pairs"][:10]:
        print(f"    {r['pair']:6s}: G2_MI={r['g2_mi']:8.1f} | best |S|=1({r['best_s1_k']:2s}) ret={r['s1_retention_frac']:.3f} | "
              f"best |S|=2({r['best_s2']:5s}) ret={r['s2_retention_frac']:.3f} (p={r['p_cmi_s2_perm']:.3f}) | plm={r['plmdca_score']:.3f}")
    ss = gencode_res["seesaw_m1_p5"]
    print(f"  [-1/+5 Seesaw] OR(G@-1 & G@+5) = {ss['odds_ratio_GG']}  counts={ss['counts_G_m1_x_G_p5']}")
    for krow in ss["conditioning_by_k"]:
        print(f"    given k={krow['k']:2s}: MI={krow['mi_m1_p5']:.5f} -> Delta2={krow['delta2']:.5f} (ratio={krow['ratio_delta2_over_mi']:.3f}), D3={krow['d3']:.5f}")
    print("  Top 5 3-body D_3 triplets (GT-only) + WEFT-Secant:")
    for t in gencode_res["top8_d3_gt_only"][:5]:
        print(f"    {t['triplet']}: D3_G2={t['d3_g2']:7.1f} (boot_p={t['p_d3_boot100']}) | NTF2_G2={t['ntf2_g2']:7.1f} (p_secant={t['p_secant_k2']}) -> {t['verdict']}")
    gc_c = gencode_res["all_donors_gt_gc_subtype_check"]
    print(f"  [All Donors GT+GC Subtype Check] {gc_c['triplet']}: D3_G2={gc_c['d3_g2']}, NTF2_KL={gc_c['ntf2_kl']}, p_secant={gc_c['p_secant_k2']}")

    wong_res = analyze_wong2018_brca2_dev(seed=303)
    print(f"[Wong 2018 BRCA2 MPSA DEV N_GT={wong_res['n_gt_dev']:,}] max_pyth={wong_res['max_pyth_res']:.2e}")
    print(f"  Bonf-sig pairs: {wong_res['n_bonf_sig_pairs']}/21 | Bonf-sig 3-body D3_Y triplets: {wong_res['n_bonf_sig_d3_triplets']}/35")
    for p in wong_res["top10_pairs"][:6]:
        print(f"    pair {p['pair']:6s}: G2_Yres={p['g2_y_res']:7.2f} (p={p['p_chi2_9']})")
    for t in wong_res["top8_d3_y_triplets"][:5]:
        print(f"    tri  {t['triplet']}: D3_Y_G2={t['d3_y_g2']:6.2f}, Delta2_Y_G2={t['delta2_y_g2']:6.2f}, p_chi2={t['p_chi2_27']}, boot_p={t['p_boot200']}")
    cv = wong_res["dev_5fold_cv_r2"]
    print(f"  BRCA2 5-fold DEV CV R^2: base={cv['order1_monotone_plus_comp']} -> +pairs={cv['plus_sig_pairs']} (Delta={cv['delta_r2_pairs']:+.5f}) "
          f"-> +top_D3={cv['plus_sig_pairs_and_top_d3']} (Delta_D3={cv['delta_r2_d3_above_pairs']:+.5f})")

    elapsed = round(time.perf_counter() - t0, 2)
    out = {
        "target": "v0.3_T2_HUMAN_5SS_AND_WONG2018_DEV",
        "split": "DEV_ONLY (GENCODE odd autosomes; Wong 2018 SHA256 buckets 0..49)",
        "elapsed_seconds": elapsed,
        "gencode_qc": qc,
        "gencode_5ss_dev": gencode_res,
        "wong2018_brca2_dev": wong_res,
    }
    out_path = Path(__file__).resolve().parent.parent / "results" / "v03_t2_human_5ss_dev.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved: {out_path} ({elapsed}s)")


if __name__ == "__main__":
    main()
