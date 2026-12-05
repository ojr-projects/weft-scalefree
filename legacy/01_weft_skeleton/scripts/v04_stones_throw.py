"""Track 01 (WEFT-Skeleton) v0.4 — Stone's-Throw Polish:
  1. Pairwise-baselined WEFT-Secant Excess (Delta_secant = D_secant^(2)(P) - D_secant^(2)(Q_pair))
     with Intersection-Union calibration (p_iut = max(p_d3_pair, p_secant_mix2)), proved on
     5 synthetic regimes (incl. rank-4 WC stem Oracle-Fail & mixed WC stem + 3-body base triple)
     plus real tRNA crystal triples (DEV).
  2. Cross-Locus Experimental Replication across ALL THREE Wong 2018 human exon loci
     (BRCA2, IKBKAP, SMN1 — strictly DEV SHA256 buckets 0..49, leak-free nested CV).
  3. Head-to-Head AUROC & AUPRC Shootout (WEFT-Skeleton |S|=1 & |S|=2 vs Marginal WEFT vs
     plmDCA reg=0.01/0.001) on Rfam tRNA (RF00005) & SAM-I (RF00162) stems, pseudoknots,
     stacking shadows, and Sprinzl 13-22-46 base-triple ranking (strictly DEV buckets 0..59).

STRICT VAULT GUARDS (splits/SPLIT_PROTOCOL.md):
  - Wong 2018: FIRST-LINE guard `bucket >= 50: continue` (U->T normalized, salt `weft_skeleton_wong2018_v1`).
  - Rfam: FIRST-LINE guard `bucket >= 60: continue` (salt `weft_skeleton_rfam_v1`).
  - VAL_DEV and VAULT_FINAL remain 100% untouched.

Outputs:
  workspaces/01_weft_skeleton/results/v04_stones_throw_dev.json
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import beta as beta_dist, chi2, pearsonr, spearmanr
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import KFold

from v01_skeleton_synthetic import fit_plmdca_scores
from v02_skeleton_gates import _gen_binary_xor_synergy_table, _gen_k2_pwm_mixture, _gen_z4_synergy_table
from v03_t2_human_5ss import BASE_LUT, VAR_IDX_7, VAR_LABELS_7, WONG_PSI, WONG_SALT
from v03_t4_rfam_triples import (
    RFAM_DIR,
    compute_phylo_weights,
    parse_ss_pairs,
    parse_stockholm_dev_only,
    weighted_triplet_table,
)
from weft_skeleton import (
    count_triplet_table,
    pythagorean_decompose,
    xlogy_safe,
)
from weft_skeleton_v2 import (
    calibrate_twosample_triplet,
    calibrate_weft_secant,
    calibrate_weft_secant_excess,
    count_quadruplet_table,
    count_twosample_triplet,
    fit_q0_twosample,
    pythagorean_decompose_3way,
    twosample_pythagorean_decompose,
)


# ===========================================================================
# Part 1: Pairwise-Baselined WEFT-Secant Excess (Synthetic Proof + Real tRNA)
# ===========================================================================

def _gen_rank4_wc_stem(n: int, rng: np.random.Generator, beta_wc: float = 2.8) -> np.ndarray:
    """Pure 2-body 4-state WC stem (A-U, U-A, G-C, C-G) on (i, j) + independent k.
    Exact population D_3 = 0, YET matrix/NTF2 rank = 4 > 2 (Oracle-Fail for raw WEFT-Secant!).
    """
    a, b, c = np.meshgrid(np.arange(4), np.arange(4), np.arange(4), indexing="ij")
    logits = beta_wc * ((a + b) == 3).astype(float)
    p = np.exp(logits - logits.max()).ravel()
    p /= p.sum()
    return rng.multinomial(n, p).reshape(4, 4, 4).astype(np.float64)


def _gen_mixed_wc_stem_plus_triple(
    n: int,
    rng: np.random.Generator,
    beta_wc: float = 2.2,
    gamma_tri: float = 1.6,
) -> np.ndarray:
    """Rank-4 WC stem on (i, j) PLUS genuine 3-body base-triple lock (like tRNA 13-22-46:
    C:G-G, U:A-A, G:C-C, A:U-U isosteric triple!). Both ntf2_kl(Q_pair)>0 AND Delta_secant>0!
    """
    a, b, c = np.meshgrid(np.arange(4), np.arange(4), np.arange(4), indexing="ij")
    is_wc = ((a + b) == 3).astype(float)
    # 3-body isosteric lock: when (a,b) is WC, third base c must match b (4 distinct triples: A-T-T, C-G-G, G-C-C, T-A-A)
    is_triple = (((a + b) == 3) & (c == b)).astype(float)
    logits = beta_wc * is_wc + gamma_tri * is_triple
    p = np.exp(logits - logits.max()).ravel()
    p /= p.sum()
    return rng.multinomial(n, p).reshape(4, 4, 4).astype(np.float64)


def _clopper_pearson_ci95(k: int, n: int) -> list[float]:
    lo = 0.0 if k == 0 else float(beta_dist.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(0.975, k + 1, n - k))
    return [round(lo, 4), round(hi, 4)]


def run_part1_secant_excess(seed: int = 401, n_seq: int = 5000, n_reps: int = 25) -> dict:
    """Verify Berger IUT (p_iut = max(p_d3_pair, p_secant_mix2)) + pairwise-baselined
    Delta_secant excess diagnostic across 5 synthetic regimes (T01-S7: note that the
    rank-4 WC-stem fix is driven by the p_d3_pair gate inside p_iut; Delta_secant is
    an interpretable excess diagnostic and does not enter the decision rule).
    """
    rng = np.random.default_rng(seed)
    regimes = [
        ("rank4_wc_stem_null", False, lambda r: _gen_rank4_wc_stem(n_seq, r)),
        ("mix2_90_10_null", False, lambda r: _gen_k2_pwm_mixture(n_seq, r, pi1=0.90)),
        ("synergy_z4", True, lambda r: _gen_z4_synergy_table(n_seq, r, gamma=1.4)),
        ("synergy_bin_xor", True, lambda r: _gen_binary_xor_synergy_table(n_seq, r, gamma=1.4)),
        ("mixed_wc_stem_plus_triple", True, lambda r: _gen_mixed_wc_stem_plus_triple(n_seq, r)),
    ]
    summary = {}
    tp, fp, fn = 0, 0, 0
    for name, is_true_3body, gen_fn in regimes:
        raw_sec_rej = 0
        iut_rej = 0
        dsec_vals, kl_p_vals, kl_qp_vals, d3_vals = [], [], [], []
        for _ in range(n_reps):
            tab = gen_fn(rng)
            raw = calibrate_weft_secant(tab, rank=2, n_boot=80, n_restarts_obs=20, n_restarts_boot=8, rng=rng)
            if raw["p_secant"] <= 0.05:
                raw_sec_rej += 1
            exc = calibrate_weft_secant_excess(tab, rank=2, n_boot=80, n_restarts_obs=20, n_restarts_boot=8, rng=rng)
            called = exc["p_iut"] <= 0.05
            if called:
                iut_rej += 1
            dsec_vals.append(exc["delta_secant"])
            kl_p_vals.append(exc["ntf_kl_p"])
            kl_qp_vals.append(exc["ntf_kl_qpair"])
            d3_vals.append(exc["d3"])
            if is_true_3body:
                if called:
                    tp += 1
                else:
                    fn += 1
            else:
                if called:
                    fp += 1

        summary[name] = {
            "is_true_d3_not_K2_mixture": is_true_3body,
            "n_reps": n_reps,
            "oracle_fail_raw_secant_rate": round(raw_sec_rej / n_reps, 4),
            "oracle_fail_raw_secant_ci95": _clopper_pearson_ci95(raw_sec_rej, n_reps),
            "iut_secant_excess_rate": round(iut_rej / n_reps, 4),
            "iut_secant_excess_ci95": _clopper_pearson_ci95(iut_rej, n_reps),
            "mean_d3": round(float(np.mean(d3_vals)), 5),
            "mean_ntf2_kl_p": round(float(np.mean(kl_p_vals)), 5),
            "mean_ntf2_kl_qpair": round(float(np.mean(kl_qp_vals)), 5),
            "mean_delta_secant": round(float(np.mean(dsec_vals)), 5),
        }

    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {
        "n_seq": n_seq,
        "n_reps_per_regime": n_reps,
        "regimes": summary,
        "overall_iut": {"tp": tp, "fp": fp, "fn": fn, "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)},
    }


# ===========================================================================
# Part 2: Cross-Locus Experimental Replication on Wong 2018 (BRCA2, IKBKAP, SMN1)
# ===========================================================================

def _analyze_wong_single_locus(s7: np.ndarray, y_gt: np.ndarray, seed: int) -> dict:
    """Leak-free nested 5-fold CV + Two-Sample 2x4^3 WEFT-Skeleton on one Wong 2018 locus (DEV)."""
    n_seq = s7.shape[0]
    x_o1 = np.zeros((n_seq, 7 * 3), dtype=np.float64)
    for pos in range(7):
        for b in range(3):
            x_o1[:, pos * 3 + b] = (s7[:, pos] == b).astype(np.float64)
    gc = np.mean((s7 == 1) | (s7 == 2), axis=1) - 0.5
    gf = np.mean(s7 == 2, axis=1) - 0.25
    af = np.mean(s7 == 0, axis=1) - 0.25
    x_comp = np.column_stack([v ** p for v in (gc, gf, af) for p in (1, 2, 3)])
    x_base = np.hstack([x_o1, x_comp])

    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    oof_mono = np.zeros_like(y_gt)
    for tr, va in kf.split(s7):
        m = Ridge(alpha=1.0).fit(x_base[tr], y_gt[tr])
        iso = IsotonicRegression(out_of_bounds="clip").fit(m.predict(x_base[tr]), y_gt[tr])
        oof_mono[va] = iso.predict(m.predict(x_base[va]))
    res = y_gt - oof_mono
    y_res = (res > np.median(res)).astype(np.int64)

    # All 21 pairs via 2x4x4 IPF
    pairs_21 = [(i, j) for i in range(7) for j in range(i + 1, 7)]
    tabs_p = np.zeros((21, 2, 4, 4, 1), dtype=np.float64)
    for idx_p, (i, j) in enumerate(pairs_21):
        code = (y_res << 4) | (s7[:, i] << 2) | s7[:, j]
        tabs_p[idx_p, :, :, :, 0] = np.bincount(code, minlength=32).reshape(2, 4, 4)
    p_tabs = tabs_p / float(n_seq)
    q_add = fit_q0_twosample(p_tabs, tol=1e-13, max_iter=500, exact_facial_lp=False)
    g2_p = 2.0 * n_seq * np.sum(xlogy_safe(p_tabs, q_add), axis=(-4, -3, -2, -1))
    alpha_p = 0.05 / 21.0
    sig_pairs = [pairs_21[idx] for idx in range(21) if float(chi2.sf(float(g2_p[idx]), df=9)) <= alpha_p]

    # All 35 unordered triplets via exact 2x4^3 Pythagorean Dual
    rng = np.random.default_rng(seed)
    triplets_35 = [(i, j, k) for i in range(7) for j in range(i + 1, 7) for k in range(j + 1, 7)]
    tabs_35 = np.stack([count_twosample_triplet(y_res, s7[:, i], s7[:, j], s7[:, k]) for i, j, k in triplets_35], axis=0)
    dec_35 = twosample_pythagorean_decompose(tabs_35, tol=1e-14, max_iter=1500, exact_facial_lp=True)
    g2_d3_vec = 2.0 * n_seq * dec_35["d3_y"]
    g2_d2_vec = 2.0 * n_seq * dec_35["delta2_y"]
    alpha_t = 0.05 / 35.0

    tri_order = np.argsort(g2_d3_vec)[::-1]
    sig_tris = []
    top_tris = []
    # Calibrate ALL chi2-Bonferroni-significant triplets (plus at least top 8 for reporting)
    for rank_pos, idx_t in enumerate(tri_order):
        idx_t = int(idx_t)
        i, j, k = triplets_35[idx_t]
        g3 = float(g2_d3_vec[idx_t])
        p3 = float(chi2.sf(g3, df=27))
        if rank_pos >= 8 and p3 > alpha_t:
            break
        cal = calibrate_twosample_triplet(tabs_35[idx_t], n_boot=200, rng=rng, jeffreys_alpha=0.5)
        is_sig = (p3 <= alpha_t) and (cal["p_d3_y"] <= 0.05)
        if is_sig:
            sig_tris.append((i, j, k))
        if rank_pos < 8:
            top_tris.append({
                "triplet": [VAR_LABELS_7[i], VAR_LABELS_7[j], VAR_LABELS_7[k]],
                "d3_y_g2": round(g3, 2),
                "delta2_y_g2": round(float(g2_d2_vec[idx_t]), 2),
                "p_chi2_27": float(f"{p3:.3e}"),
                "p_boot200": round(cal["p_d3_y"], 4),
                "bonf_sig": bool(is_sig),
            })

    # Strictly leak-free nested 5-fold CV R^2:
    # - Inner 3-fold OOF isotonic inside each outer tr fold (zero va leakage)
    # - When select_d3_in_fold=True, selects top-5 Bonferroni-sig D_3^Y triplets
    #   STRICTLY inside each outer tr fold (zero outer-fold feature-selection leakage!)
    def _encode_triplets(s7_arr: np.ndarray, t_list: list[tuple[int, int, int]]) -> np.ndarray:
        tf = np.zeros((s7_arr.shape[0], len(t_list) * 27), dtype=np.float64)
        for idx_t, (i, j, k) in enumerate(t_list):
            col = idx_t * 27
            for a in range(3):
                for b in range(3):
                    for c in range(3):
                        tf[:, col] = ((s7_arr[:, i] == a) & (s7_arr[:, j] == b) & (s7_arr[:, k] == c)).astype(np.float64)
                        col += 1
        return tf

    def _nested_cv_r2(p_list, select_d3_in_fold: bool = False, max_d3_tris: int = 5) -> float:
        pf = None
        if p_list:
            pf = np.zeros((n_seq, len(p_list) * 9), dtype=np.float64)
            for idx_p, (i, j) in enumerate(p_list):
                col = idx_p * 9
                for a in range(3):
                    for b in range(3):
                        pf[:, col] = ((s7[:, i] == a) & (s7[:, j] == b)).astype(np.float64)
                        col += 1

        oof = np.zeros_like(y_gt)
        for fold_idx, (tr, va) in enumerate(kf.split(s7)):
            xb_tr, xb_va = x_base[tr], x_base[va]
            y_tr = y_gt[tr]
            mono_tr = np.zeros(len(tr), dtype=np.float64)
            ikf = KFold(n_splits=3, shuffle=True, random_state=seed + 100 + fold_idx)
            for itr, iva in ikf.split(xb_tr):
                mi = Ridge(alpha=1.0).fit(xb_tr[itr], y_tr[itr])
                isoi = IsotonicRegression(out_of_bounds="clip").fit(mi.predict(xb_tr[itr]), y_tr[itr])
                mono_tr[iva] = isoi.predict(mi.predict(xb_tr[iva]))
            mf = Ridge(alpha=1.0).fit(xb_tr, y_tr)
            isof = IsotonicRegression(out_of_bounds="clip").fit(mf.predict(xb_tr), y_tr)
            mono_va = isof.predict(mf.predict(xb_va))

            tr_blocks = [xb_tr, mono_tr[:, None]]
            va_blocks = [xb_va, mono_va[:, None]]
            if pf is not None:
                tr_blocks.append(pf[tr])
                va_blocks.append(pf[va])
            if select_d3_in_fold:
                res_tr = y_tr - mono_tr
                yres_tr = (res_tr > np.median(res_tr)).astype(np.int64)
                s7_tr = s7[tr]
                tabs_in = np.stack(
                    [count_twosample_triplet(yres_tr, s7_tr[:, i], s7_tr[:, j], s7_tr[:, k]) for i, j, k in triplets_35],
                    axis=0,
                )
                dec_in = twosample_pythagorean_decompose(tabs_in, tol=1e-12, max_iter=500, exact_facial_lp=False)
                g2_in = 2.0 * len(tr) * dec_in["d3_y"]
                ord_in = np.argsort(g2_in)[::-1]
                sel_tris = [
                    triplets_35[int(idx_t)]
                    for idx_t in ord_in
                    if float(chi2.sf(float(g2_in[idx_t]), df=27)) <= alpha_t
                ][:max_d3_tris]
                if sel_tris:
                    tr_blocks.append(_encode_triplets(s7[tr], sel_tris))
                    va_blocks.append(_encode_triplets(s7[va], sel_tris))
            x_tr_all = np.hstack(tr_blocks)
            x_va_all = np.hstack(va_blocks)
            oof[va] = Ridge(alpha=5.0).fit(x_tr_all, y_tr).predict(x_va_all)
        return 1.0 - float(np.sum((y_gt - oof) ** 2)) / float(np.sum((y_gt - y_gt.mean()) ** 2))

    r2_base = _nested_cv_r2([])
    r2_all21 = _nested_cv_r2(pairs_21)
    r2_all21_plus_d3 = _nested_cv_r2(pairs_21, select_d3_in_fold=True, max_d3_tris=5)

    return {
        "n_gt_dev": n_seq,
        "max_pyth_res": float(np.max(dec_35["pyth_res"])),
        "n_bonf_sig_pairs": len(sig_pairs),
        "n_bonf_sig_d3_triplets": len(sig_tris),
        "sig_d3_triplets": [[VAR_LABELS_7[i], VAR_LABELS_7[j], VAR_LABELS_7[k]] for i, j, k in sig_tris],
        "top6_d3_y": top_tris[:6],
        "g2_d3_all35": [float(x) for x in g2_d3_vec],
        "nested_cv_r2": {
            "order1_monotone_plus_comp": round(r2_base, 5),
            "plus_all_21_pairs": round(r2_all21, 5),
            "delta_r2_all21_pairs": round(r2_all21 - r2_base, 5),
            "plus_all_21_pairs_and_sig_d3": round(r2_all21_plus_d3, 5),
            "delta_r2_d3_above_all21_pairs": round(r2_all21_plus_d3 - r2_all21, 5),
        },
    }


def run_part2_wong_3loci(seed: int = 402) -> dict:
    """Cross-context concordance of Wong 2018 5'SS 3-body D_3^Y across BRCA2, IKBKAP, and SMN1 (DEV ONLY).
    Note (T01-S11): all three loci share the identical DEV 5'SS sequence library; this measures
    cross-context concordance (not independent sequence replication), and 35-triplet correlation
    p-values treat position-overlapping triplets as independent.
    """
    # Column map in psi_9nt.txt: 0=ss, 1=brca2_9nt, 3=ikbkap_9nt, 5=smn1_9nt
    loci_cols = {"BRCA2": 1, "IKBKAP": 3, "SMN1": 5}
    locus_seqs: dict[str, list[str]] = {k: [] for k in loci_cols}
    locus_vals: dict[str, list[float]] = {k: [] for k in loci_cols}

    with WONG_PSI.open("r", encoding="utf-8") as fh:
        header = fh.readline()
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 6:
                continue
            ss = parts[0].strip().upper().replace("U", "T")
            # FIRST-LINE VAULT EXCLUSION GUARD: strictly DEV buckets 0..49 ONLY!
            bucket = int(hashlib.sha256(f"{WONG_SALT}:{ss}".encode("ascii")).hexdigest()[:8], 16) % 100
            if bucket >= 50:
                continue
            if len(ss) != 9 or ss[3:5] != "GT" or any(ch not in "ACGT" for ch in ss):
                continue
            for lname, col_idx in loci_cols.items():
                try:
                    val = float(parts[col_idx])
                except ValueError:
                    continue
                if np.isfinite(val):
                    locus_seqs[lname].append(ss)
                    locus_vals[lname].append(val)

    locus_results = {}
    for idx_l, lname in enumerate(["BRCA2", "IKBKAP", "SMN1"]):
        raw = np.frombuffer("".join(locus_seqs[lname]).encode("ascii"), dtype=np.uint8).reshape(len(locus_seqs[lname]), 9)
        enc = BASE_LUT[raw].astype(np.int64)
        s7 = enc[:, VAR_IDX_7]
        y_gt = np.asarray(locus_vals[lname], dtype=np.float64)
        locus_results[lname] = _analyze_wong_single_locus(s7, y_gt, seed=seed + idx_l * 10)

    # Cross-locus correlation of the 35-triplet D_3^Y G^2 vector
    cross_corr = {}
    pairs_loci = [("BRCA2", "IKBKAP"), ("BRCA2", "SMN1"), ("IKBKAP", "SMN1")]
    for l1, l2 in pairs_loci:
        v1 = np.asarray(locus_results[l1]["g2_d3_all35"])
        v2 = np.asarray(locus_results[l2]["g2_d3_all35"])
        rho, p_rho = spearmanr(v1, v2)
        r_p, p_r = pearsonr(v1, v2)
        cross_corr[f"{l1}_vs_{l2}"] = {
            "spearman_rho": round(float(rho), 4),
            "spearman_p": float(f"{p_rho:.3e}"),
            "pearson_r": round(float(r_p), 4),
            "pearson_p": float(f"{p_r:.3e}"),
        }

    # Triplets Bonferroni-significant in >= 2 or all 3 loci
    sig_sets = {l: {tuple(t) for t in locus_results[l]["sig_d3_triplets"]} for l in ["BRCA2", "IKBKAP", "SMN1"]}
    all_sig_union = sorted(sig_sets["BRCA2"] | sig_sets["IKBKAP"] | sig_sets["SMN1"])
    replicated_all3 = [list(t) for t in all_sig_union if sum(t in sig_sets[l] for l in sig_sets) == 3]
    replicated_ge2 = [list(t) for t in all_sig_union if sum(t in sig_sets[l] for l in sig_sets) >= 2]

    # Strip verbose 35-element raw arrays before saving JSON
    clean_loci = {}
    for lname, d in locus_results.items():
        clean_loci[lname] = {k: v for k, v in d.items() if k != "g2_d3_all35"}

    return {
        "caveat": "Shared DEV variant library (cross-context concordance, not independent replication); 35-triplet correlation p-values treat overlapping triplets as independent; >=2-loci overlap uses full-DEV selection.",
        "loci": clean_loci,
        "cross_locus_35triplet_d3_corr": cross_corr,
        "concordant_in_all_3_loci": replicated_all3,
        "concordant_in_ge_2_loci": replicated_ge2,
        "replicated_in_all_3_loci": replicated_all3,
        "replicated_in_ge_2_loci": replicated_ge2,
    }


# ===========================================================================
# Part 3: Rfam tRNA & SAM-I Stem/Shadow AUROC/AUPRC + Base-Triple Shootout
# ===========================================================================

def _rfam_auroc_shootout(sto_name: str, named_triples: dict[str, tuple[int, int, int]], seed: int) -> dict:
    """Head-to-head AUROC/AUPRC comparison of Marginal MI, WEFT-Skeleton |S|=1 & |S|=2,
    and plmDCA (reg=0.01 & 0.001) on stems+PK vs off-diagonal shadows & all non-contacts,
    plus pairwise-baselined WEFT-Secant Excess on crystal base triples (DEV ONLY).
    """
    rng = np.random.default_rng(seed)
    data = parse_stockholm_dev_only(RFAM_DIR / sto_name)
    msa = data["msa"]
    n_seq, n_col = msa.shape
    weights, m_eff = compute_phylo_weights(msa, id_thresh=0.80)
    canon_pairs, pk_pairs = parse_ss_pairs(data["ss_rf"])
    true_contacts = set(canon_pairs) | set(pk_pairs)
    canon_set = set(canon_pairs)

    # Identify adjacent off-diagonal stacking shadows
    shadows = set()
    for i, j in canon_pairs:
        if (i + 1, j - 1) in canon_set:
            if (i, j - 1) not in true_contacts:
                shadows.add((min(i, j - 1), max(i, j - 1)))
            if (i + 1, j) not in true_contacts:
                shadows.add((min(i + 1, j), max(i + 1, j)))

    # Mode-filled MSA for global plmDCA
    msa_filled = msa.copy()
    for c in range(n_col):
        val = msa[:, c] >= 0
        if np.any(val):
            msa_filled[~val, c] = int(np.bincount(msa[val, c], minlength=4).argmax())
        else:
            msa_filled[:, c] = 0
    plm_01 = fit_plmdca_scores(msa_filled.astype(np.int64), reg_lambda=0.01)
    plm_001 = fit_plmdca_scores(msa_filled.astype(np.int64), reg_lambda=0.001)

    # Compute exact MI, min |S|=1 Delta2 (over sequence-adjacent neighbors i+-1, j+-1 + top MI hub),
    # and min |S|=2 Delta2 (for hard stem-vs-shadow benchmark!)
    occ = np.mean(msa >= 0, axis=0)
    all_pairs = [(i, j) for i in range(n_col) for j in range(i + 1, n_col) if occ[i] >= 0.5 and occ[j] >= 0.5]
    mi_map = {}
    for i, j in all_pairs:
        m2 = (msa[:, i] >= 0) & (msa[:, j] >= 0)
        n2 = int(np.sum(m2))
        if n2 < 20:
            mi_map[(i, j)] = 0.0
            continue
        pij = np.bincount((msa[m2, i].astype(np.int64) << 2) | msa[m2, j].astype(np.int64), minlength=16).reshape(4, 4) / n2
        pi, pj = pij.sum(axis=1), pij.sum(axis=0)
        mi_map[(i, j)] = float(np.sum(xlogy_safe(pij, pi[:, None] * pj[None, :])))

    # Top-2 highest-MI partner per column (structural neighbors discovered blindly from MI!)
    top_nbrs = {}
    for u in range(n_col):
        sc = []
        for v in range(n_col):
            if v == u:
                continue
            p = (min(u, v), max(u, v))
            if p in mi_map:
                sc.append((mi_map[p], v))
        sc.sort(reverse=True)
        top_nbrs[u] = [v for _, v in sc[:2]]

    def _blind_min_delta2_s1_s2(i: int, j: int, do_s2: bool = True) -> tuple[float, float]:
        """BLIND |S|=1 and |S|=2 pruning using ONLY sequence-adjacent & top-MI hubs (zero SS prior!)."""
        mi_ij = mi_map[(i, j)]
        # Candidate separators: sequence-adjacent neighbors + top MI partners of i and j
        cand_k = sorted({
            x for x in ([i - 1, i + 1, j - 1, j + 1] + top_nbrs.get(i, []) + top_nbrs.get(j, []))
            if 0 <= x < n_col and x != i and x != j and occ[x] >= 0.5
        })
        m2 = (msa[:, i] >= 0) & (msa[:, j] >= 0)
        best_s1 = mi_ij
        s1_scores = []
        for k in cand_k:
            m3 = m2 & (msa[:, k] >= 0)
            if int(np.sum(m3)) < 20:
                continue
            tab = count_triplet_table(msa[m3, i], msa[m3, j], msa[m3, k])
            d2 = float(pythagorean_decompose(tab, tol=1e-11, max_iter=300, exact_facial_lp=False)["delta2"])
            s1_scores.append((d2, k))
            if d2 < best_s1:
                best_s1 = d2
        best_s2 = best_s1
        if do_s2 and len(s1_scores) >= 2:
            s1_scores.sort()
            # Test top-3 best |S|=1 separators pairwise in |S|=2
            top_ks = [k for _, k in s1_scores[:3]]
            for a_i in range(len(top_ks)):
                for b_i in range(a_i + 1, len(top_ks)):
                    k1, k2 = top_ks[a_i], top_ks[b_i]
                    m4 = m2 & (msa[:, k1] >= 0) & (msa[:, k2] >= 0)
                    if int(np.sum(m4)) < 20:
                        continue
                    tab4 = count_quadruplet_table(msa[m4, i], msa[m4, j], msa[m4, k1], msa[m4, k2])
                    d2_s2 = float(pythagorean_decompose_3way(tab4, tol=1e-11, max_iter=250, exact_facial_lp=False)["delta2"])
                    if d2_s2 < best_s2:
                        best_s2 = d2_s2
        return best_s1, best_s2

    # Evaluate on:
    #   (A) Hard Stem+PK vs Off-Diagonal Stacking Shadows (exact test of diagonal-shadow pruning!)
    hard_pairs = sorted((true_contacts | shadows) & set(all_pairs))
    y_hard = np.array([1 if p in true_contacts else 0 for p in hard_pairs], dtype=np.int64)
    sc_hard_mi = np.array([mi_map[p] for p in hard_pairs])
    sc_hard_s1, sc_hard_s2 = [], []
    for p in hard_pairs:
        s1, s2 = _blind_min_delta2_s1_s2(p[0], p[1], do_s2=True)
        sc_hard_s1.append(s1)
        sc_hard_s2.append(s2)
    sc_hard_s1 = np.asarray(sc_hard_s1)
    sc_hard_s2 = np.asarray(sc_hard_s2)
    sc_hard_plm01 = np.array([plm_01[p[0], p[1]] for p in hard_pairs])
    sc_hard_plm001 = np.array([plm_001[p[0], p[1]] for p in hard_pairs])

    #   (B) All-Pairs Long-Range (|i - j| >= 4) Contact Prediction (standard DCA benchmark!)
    lr_pairs = [p for p in all_pairs if (p[1] - p[0]) >= 4]
    y_lr = np.array([1 if p in true_contacts else 0 for p in lr_pairs], dtype=np.int64)
    sc_lr_mi = np.array([mi_map[p] for p in lr_pairs])
    # Fast blind |S|=1 on top-600 MI pairs (others keep MI which is already ~0)
    top_lr_set = set(sorted(lr_pairs, key=lambda p: -mi_map[p])[:600])
    sc_lr_s1 = np.array([
        _blind_min_delta2_s1_s2(p[0], p[1], do_s2=False)[0] if p in top_lr_set else mi_map[p]
        for p in lr_pairs
    ])
    sc_lr_plm01 = np.array([plm_01[p[0], p[1]] for p in lr_pairs])
    sc_lr_plm001 = np.array([plm_001[p[0], p[1]] for p in lr_pairs])

    def _metrics(yt, sc):
        return {
            "auroc": round(float(roc_auc_score(yt, sc)), 4),
            "auprc": round(float(average_precision_score(yt, sc)), 4),
        }

    # (C) Base-Triple Spotlight: Pairwise-Baselined WEFT-Secant Excess (K=2, plus K=3 & K=4 sweep per T01-S7)
    #     + plmDCA triangle-min rank (builder-constructed heuristic)
    triple_spotlight = []
    if named_triples:
        # Structural SS_cons/RF assertion verifying Sprinzl -> RF00005 map (T01-S10)
        if sto_name == "RF00005.sto":
            ss_rf = data["ss_rf"]
            rf_cons = data["rf_cons"]
            assert (9, 23) in canon_set and (11, 21) in canon_set and (12, 20) in canon_set, (
                "RF00005 SS_cons failed Sprinzl D-stem assertion (10-25, 12-23, 13-22)!"
            )
            assert rf_cons[7].upper() == "U" and rf_cons[13].upper() == "A" and rf_cons[19].upper() == "A"
            assert ss_rf[43] == "," and ss_rf[44] == "," and rf_cons[44].lower() == "g"

        # Build all rung+base candidate triples for rank comparison against plmDCA triangle-min
        hi_cols = [c for c in range(n_col) if occ[c] >= 0.70]
        cand_set = set()
        for i, j in (canon_pairs + pk_pairs):
            if occ[i] < 0.70 or occ[j] < 0.70:
                continue
            for k in hi_cols:
                if k != i and k != j:
                    cand_set.add(tuple(sorted((i, j, k))))
        for tri in named_triples.values():
            cand_set.add(tuple(sorted(tri)))
        cand_list = sorted(cand_set)
        plm_tri_min = np.array([min(plm_01[i, j], plm_01[j, k], plm_01[i, k]) for i, j, k in cand_list])
        plm_order = np.argsort(plm_tri_min)[::-1]
        plm_rank_map = {cand_list[int(idx)]: int(r + 1) for r, idx in enumerate(plm_order)}

        for lbl, tri in named_triples.items():
            _u, wtab, nv, mv = weighted_triplet_table(msa, weights, tri[0], tri[1], tri[2])
            exc = calibrate_weft_secant_excess(wtab, rank=2, n_boot=200, n_restarts_obs=20, n_restarts_boot=8, rng=rng)
            sec_k3 = calibrate_weft_secant(wtab, rank=3, n_boot=100, n_restarts_obs=20, n_restarts_boot=8, rng=rng)
            sec_k4 = calibrate_weft_secant(wtab, rank=4, n_boot=100, n_restarts_obs=20, n_restarts_boot=8, rng=rng)
            triple_spotlight.append({
                "label": lbl,
                "rf_pos_1based": [x + 1 for x in tri],
                "m_eff_valid": round(mv, 1),
                "meff_d3": round(exc["d3"], 5),
                "ntf2_kl_p": round(exc["ntf_kl_p"], 5),
                "ntf2_kl_qpair": round(exc["ntf_kl_qpair"], 5),
                "delta_secant": round(exc["delta_secant"], 5),
                "p_d3_pair": round(exc["p_d3_pair"], 4),
                "p_delta_secant_pair": round(exc["p_delta_secant_pair"], 4),
                "p_secant_mix2": round(exc["p_secant_mix2"], 4),
                "p_iut": round(exc["p_iut"], 4),
                "verdict": exc["verdict"],
                "secant_k3_kl": round(sec_k3["ntf_kl_residual"], 5),
                "secant_k3_p": round(sec_k3["p_secant"], 4),
                "secant_k4_kl": round(sec_k4["ntf_kl_residual"], 5),
                "secant_k4_p": round(sec_k4["p_secant"], 4),
                "plmdca_tri_min_rank": plm_rank_map[tuple(sorted(tri))],
                "n_candidates": len(cand_list),
            })

    return {
        "n_dev": n_seq,
        "m_eff_80": round(m_eff, 1),
        "n_true_contacts": int(np.sum(y_hard == 1)),
        "n_off_diag_shadows": int(np.sum(y_hard == 0)),
        "hard_stem_vs_shadow": {
            "marginal_weft_mi": _metrics(y_hard, sc_hard_mi),
            "weft_skeleton_s1": _metrics(y_hard, sc_hard_s1),
            "weft_skeleton_s2": _metrics(y_hard, sc_hard_s2),
            "plmdca_reg0.01": _metrics(y_hard, sc_hard_plm01),
            "plmdca_reg0.001": _metrics(y_hard, sc_hard_plm001),
        },
        "all_longrange_contacts_sep4": {
            "n_pairs": len(lr_pairs),
            "n_pos": int(np.sum(y_lr == 1)),
            "marginal_weft_mi": _metrics(y_lr, sc_lr_mi),
            "weft_skeleton_s1": _metrics(y_lr, sc_lr_s1),
            "plmdca_reg0.01": _metrics(y_lr, sc_lr_plm01),
            "plmdca_reg0.001": _metrics(y_lr, sc_lr_plm001),
        },
        "crystal_triple_secant_excess": triple_spotlight,
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=== WEFT-Skeleton v0.4 — Stone's-Throw Polish ===")

    t1 = time.perf_counter()
    p1 = run_part1_secant_excess(seed=401, n_seq=5000, n_reps=25)
    print(f"\n[Part 1] Pairwise-Baselined WEFT-Secant Excess ({time.perf_counter() - t1:.1f}s):")
    for name, r in p1["regimes"].items():
        print(f"  {name:26s}: raw_sec={r['oracle_fail_raw_secant_rate']:.2f} -> IUT_excess={r['iut_secant_excess_rate']:.2f} "
              f"| D3={r['mean_d3']:.4f}, KL_P={r['mean_ntf2_kl_p']:.4f}, KL_Qpair={r['mean_ntf2_kl_qpair']:.4f}, Delta_sec={r['mean_delta_secant']:+.4f}")
    print(f"  Overall IUT F1 = {p1['overall_iut']['f1']} (TP={p1['overall_iut']['tp']}, FP={p1['overall_iut']['fp']}, FN={p1['overall_iut']['fn']})")

    t2 = time.perf_counter()
    p2 = run_part2_wong_3loci(seed=402)
    print(f"\n[Part 2] Wong 2018 3-Locus Cross-Context Replication (DEV Only, {time.perf_counter() - t2:.1f}s):")
    for lname in ["BRCA2", "IKBKAP", "SMN1"]:
        d = p2["loci"][lname]
        cv = d["nested_cv_r2"]
        print(f"  {lname:6s} (N={d['n_gt_dev']:,}): sig_pairs={d['n_bonf_sig_pairs']}/21, sig_D3={d['n_bonf_sig_d3_triplets']}/35 {d['sig_d3_triplets']}")
        print(f"         Nested CV R^2: base={cv['order1_monotone_plus_comp']} -> +all21={cv['plus_all_21_pairs']} "
              f"(+{cv['delta_r2_all21_pairs']:.5f}) -> +D3={cv['plus_all_21_pairs_and_sig_d3']} (+{cv['delta_r2_d3_above_all21_pairs']:.5f} above ALL 21 pairs!)")
    print("  Cross-locus 35-triplet D3_Y correlations:")
    for k, v in p2["cross_locus_35triplet_d3_corr"].items():
        print(f"    {k:18s}: Spearman rho={v['spearman_rho']} (p={v['spearman_p']}), Pearson r={v['pearson_r']} (p={v['pearson_p']})")
    print(f"  Replicated Bonf-sig in ALL 3 loci: {p2['replicated_in_all_3_loci']}")
    print(f"  Replicated Bonf-sig in >=2 loci  : {p2['replicated_in_ge_2_loci']}")

    t3 = time.perf_counter()
    trna_named = {
        "Sprinzl_13-22-46": (12, 20, 44),
        "Sprinzl_10-25-45": (9, 23, 43),
        "Sprinzl_8-14-21": (7, 13, 19),
        "Sprinzl_9-12-23": (8, 11, 21),
    }
    p3_trna = _rfam_auroc_shootout("RF00005.sto", trna_named, seed=403)
    p3_sami = _rfam_auroc_shootout("RF00162.sto", {}, seed=404)
    print(f"\n[Part 3] Rfam tRNA & SAM-I AUROC/AUPRC Shootout ({time.perf_counter() - t3:.1f}s):")
    for lbl, r in [("tRNA RF00005", p3_trna), ("SAM-I RF00162", p3_sami)]:
        print(f"  [{lbl}] N={r['n_dev']}, M_eff={r['m_eff_80']}, contacts={r['n_true_contacts']}, shadows={r['n_off_diag_shadows']}")
        for mname, mv in r["hard_stem_vs_shadow"].items():
            print(f"    Stem-vs-Shadow  {mname:18s}: AUROC={mv['auroc']:.4f}, AUPRC={mv['auprc']:.4f}")
        for mname, mv in r["all_longrange_contacts_sep4"].items():
            if isinstance(mv, dict):
                print(f"    All-LR(|i-j|>=4) {mname:17s}: AUROC={mv['auroc']:.4f}, AUPRC={mv['auprc']:.4f}")
    print("  tRNA Crystal Triples (Pairwise-Baselined WEFT-Secant Excess vs plmDCA tri-min rank):")
    for t in p3_trna["crystal_triple_secant_excess"]:
        print(f"    {t['label']:17s}: D3={t['meff_d3']:.4f}, KL_P={t['ntf2_kl_p']:.4f}, KL_Qpair={t['ntf2_kl_qpair']:.4f}, "
              f"Delta_sec={t['delta_secant']:+.4f}, p_iut={t['p_iut']} -> {t['verdict']} | plmDCA_tri_rank={t['plmdca_tri_min_rank']}/{t['n_candidates']}")

    elapsed = round(time.perf_counter() - t0, 2)
    out = {
        "version": "v0.4_stones_throw",
        "elapsed_seconds": elapsed,
        "part1_secant_excess": p1,
        "part2_wong_3loci_dev": p2,
        "part3_rfam_shootout_dev": {
            "trna_rf00005": p3_trna,
            "sami_rf00162": p3_sami,
        },
    }
    out_path = Path(__file__).resolve().parent.parent / "results" / "v04_stones_throw_dev.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved: {out_path} ({elapsed}s)")


if __name__ == "__main__":
    main()
