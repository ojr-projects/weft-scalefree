"""Track 01 (WEFT-Skeleton) v0.3 — Target 3: APOBEC3A Somatic Hairpin Windows
(PCAWG SBS2 & SBS13, DEV Odd Autosomes Only).

STRICT VAULT GUARDS (AGENTS.md §2.6 & splits/SPLIT_PROTOCOL.md):
  - ONLY reads `~/data/weft_shared/pcawg/cohorts/discovery/SBS2.tsv.gz`, `SBS13.tsv.gz`,
    and the real-genome null panel `~/data/weft_shared/pcawg/cohorts/null/SBS{2,13}_ctrl_null.tsv.gz`.
  - `~/data/weft_shared/pcawg/cohorts/validation/` (VAULT_FINAL) is NEVER parsed or measured
    (read once on 2026-12-04 11:10:45 solely for SHA256 hashing).
  - FIRST-LINE parser guard `if chrom not in DEV_CHROMS: continue` keeps strictly
    odd autosomes (chr1,3,5,7,9,11,13,15,17,19,21); even autosomes + chrX (VAL_DEV)
    are skipped before parsing sequence or label! (`chrY` is unassigned.)

PROVENANCE & LIMITATIONS (T01-S1, T01-S12):
  - Within-track chromosome split shares donors across DEV and VAL_DEV (donor-level APOBEC3A
    activity creates cross-split dependence; upstream TSV lacks donor IDs).
  - Upstream controls are matched on chromosome x trinucleotide only (no mappability/repeat
    matching).
  - Candidate triad `(2, 3, 4)` is explicitly labelled Track-03-informed (hypothesis provenance).

Coordinate Mapping (verified directly from SBS2.tsv.gz):
  The 30-nt flank string omits the central mutated C (pos 0):
    indices  0..14 -> genomic positions -15..-1  (idx=14 is -1, ~99% T in TCW)
    indices 15..29 -> genomic positions  +1..+15 (idx=15 is +1, ~90% A/T = W)
  We analyze the 14-position window [-7..-1, +1..+7] (indices 8..21).

Biological Questions Tested on DEV:
  1. Two-Sample 2x4^2 vs 2x4^3 WEFT-Skeleton Dual (Case y=1 vs Control y=0):
     - Verify retention of true 4-nt-loop WC stem rungs (-4,+1), (-5,+2), (-6,+3), (-7,+4)
       and 3-nt-loop WC stem rungs (-3,+1), (-4,+2), (-5,+3), (-6,+4) vs pruning of
       non-rung off-diagonals (-5,+1), (-6,+2), (-3,+2), (-4,+3).
     - Quantify Watson-Crick complementarity fraction & odds ratio in cases vs controls.
     - Verify exact Two-Sample Pythagorean residual < 1e-12 across all triplets.
  2. One-Sample Case-Only (y=1) Skeleton vs Marginal WEFT vs plmDCA:
     - Measure off-diagonal shadow pruning by |S|=1 and |S|=2 on the hairpin stem.
  3. 3-Body Hairpin Synergies D_3^Y & WEFT-Secant:
     - Identify strongest 3-body D_3^Y triplets (e.g., overlapping 3-nt/4-nt loop registers
       and stem-stacking triples) and test with WEFT-Secant.

Outputs:
  workspaces/01_weft_skeleton/results/v03_t3_apobec3a_dev.json
"""

from __future__ import annotations

import gzip
import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import chi2

from v01_skeleton_synthetic import fit_plmdca_scores, pairwise_mi_matrix
from weft_skeleton import (
    count_triplet_table,
    pythagorean_decompose,
    xlogy_safe,
)
from weft_skeleton_v2 import (
    calibrate_twosample_triplet,
    calibrate_weft_secant,
    count_quadruplet_table,
    count_twosample_triplet,
    fit_ntf_kl,
    fit_q0_twosample,
    pythagorean_decompose_3way,
    stratum_diagnostics,
    twosample_pythagorean_decompose,
)

SBS2_DISC = Path("/home/oliver/data/weft_shared/pcawg/cohorts/discovery/SBS2.tsv.gz")
SBS13_DISC = Path("/home/oliver/data/weft_shared/pcawg/cohorts/discovery/SBS13.tsv.gz")
SBS2_NULL = Path("/home/oliver/data/weft_shared/pcawg/cohorts/null/SBS2_ctrl_null.tsv.gz")
SBS13_NULL = Path("/home/oliver/data/weft_shared/pcawg/cohorts/null/SBS13_ctrl_null.tsv.gz")
DEV_CHROMS = {f"chr{c}" for c in range(1, 22, 2)}

# Window indices 8..21 -> positions -7..-1 (7 bases) and +1..+7 (7 bases)
WIN_SLICE = slice(8, 22)
POS_14 = [-7, -6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6, 7]
POS_TO_IDX = {p: i for i, p in enumerate(POS_14)}

BASE_LUT = np.full(256, -1, dtype=np.int8)
BASE_LUT[ord("A")] = 0
BASE_LUT[ord("C")] = 1
BASE_LUT[ord("G")] = 2
BASE_LUT[ord("T")] = 3


def load_pcawg_dev_only(path_gz: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load 14-nt window [-7..-1, +1..+7] and binary label y strictly on DEV_CHROMS."""
    seqs = []
    ys = []
    with gzip.open(path_gz, "rt", encoding="ascii") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            chrom = parts[2].split("_", 1)[0]
            # FIRST-LINE VAULT EXCLUSION GUARD: skip VAL_DEV (even chroms + chrX) immediately!
            if chrom not in DEV_CHROMS:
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
    enc = BASE_LUT[raw].astype(np.int64)
    y = np.asarray(ys, dtype=np.int64)
    return enc, y


def analyze_apobec_cohort(name: str, path_gz: Path, seed: int = 304) -> dict:
    rng = np.random.default_rng(seed)
    seqs, y = load_pcawg_dev_only(path_gz)
    n_tot = seqs.shape[0]
    n_case = int(np.sum(y == 1))
    n_ctrl = int(np.sum(y == 0))

    # Sanity check: position -1 (idx 6) must be >95% T (symbol 3) in cases!
    t_m1_case = float(np.mean(seqs[y == 1, POS_TO_IDX[-1]] == 3))
    if t_m1_case < 0.90:
        raise RuntimeError(f"{name}: pos -1 T-fraction in cases is {t_m1_case:.3f} < 0.90 (coordinate mismatch!)")

    # 1. All 91 pairs Two-Sample 2x4^2 WEFT scan + WC complementarity enrichment
    pairs_91 = [(i, j) for i in range(14) for j in range(i + 1, 14)]
    tabs_p = np.zeros((len(pairs_91), 2, 4, 4, 1), dtype=np.float64)
    y_shift = y << 4
    for idx_p, (i, j) in enumerate(pairs_91):
        code = y_shift | (seqs[:, i] << 2) | seqs[:, j]
        tabs_p[idx_p, :, :, :, 0] = np.bincount(code, minlength=32).reshape(2, 4, 4)
    p_tabs = tabs_p / float(n_tot)
    q_add = fit_q0_twosample(p_tabs, tol=1e-13, max_iter=500, exact_facial_lp=False)
    g2_p = 2.0 * n_tot * np.sum(xlogy_safe(p_tabs, q_add), axis=(-4, -3, -2, -1))
    g2_mat = np.zeros((14, 14), dtype=np.float64)
    for (i, j), g2v in zip(pairs_91, g2_p):
        g2_mat[i, j] = g2_mat[j, i] = float(g2v)

    alpha_p = 0.05 / 91.0

    # Key APOBEC3A hairpin rungs vs off-diagonal stacking shadows:
    # 4-nt loop stem rungs: (-4,+1), (-5,+2), (-6,+3), (-7,+4)  [sum of pos = -3]
    # 3-nt loop stem rungs: (-3,+1), (-4,+2), (-5,+3), (-6,+4)  [sum of pos = -2]
    # Non-rung off-diagonals (stacking shadows): (-5,+1), (-6,+2), (-3,+2), (-4,+3), (-6,+1), (-5,+4)
    rung_4nt = [(-4, 1), (-5, 2), (-6, 3), (-7, 4)]
    rung_3nt = [(-3, 1), (-4, 2), (-5, 3), (-6, 4)]
    off_diag = [(-5, 1), (-6, 2), (-3, 2), (-4, 3), (-6, 1), (-5, 4)]

    def _wc_rate(pos_a: int, pos_b: int, mask: np.ndarray) -> float:
        ia, ib = POS_TO_IDX[pos_a], POS_TO_IDX[pos_b]
        return float(np.mean((seqs[mask, ia] + seqs[mask, ib]) == 3))

    # 2. Exact Two-Sample 2x4^3 conditioning for every hairpin rung & off-diagonal pair!
    max_pyth_2s = 0.0
    stem_audit = {}
    for group_name, pair_list in [("stem_4nt_loop", rung_4nt), ("stem_3nt_loop", rung_3nt), ("off_diagonal_shadows", off_diag)]:
        rows = []
        for pa, pb in pair_list:
            ia, ib = POS_TO_IDX[pa], POS_TO_IDX[pb]
            ks = [k for k in range(14) if k != ia and k != ib]
            tabs_k = np.stack([count_twosample_triplet(y, seqs[:, ia], seqs[:, ib], seqs[:, k]) for k in ks], axis=0)
            dec_k = twosample_pythagorean_decompose(tabs_k, tol=1e-13, max_iter=600, exact_facial_lp=False)
            max_pyth_2s = max(max_pyth_2s, float(np.max(dec_k["pyth_res"])))
            g2_d2 = 2.0 * n_tot * dec_k["delta2_y"]
            g2_d3 = 2.0 * n_tot * dec_k["d3_y"]

            min_idx = int(np.argmin(g2_d2))
            min_d2 = float(g2_d2[min_idx])
            best_k_pos = POS_14[ks[min_idx]]
            p_min_d2 = float(chi2.sf(min_d2, df=9))

            max_d3_idx = int(np.argmax(g2_d3))
            max_d3 = float(g2_d3[max_d3_idx])
            max_d3_k_pos = POS_14[ks[max_d3_idx]]

            g2_u = float(g2_mat[ia, ib])
            wc_case = _wc_rate(pa, pb, y == 1)
            wc_ctrl = _wc_rate(pa, pb, y == 0)

            # Bootstrap 95% CI on retention_frac = Delta2_Y(i,j | best_k) / G2_uncond(i,j) (T01-S12)
            best_tab = tabs_k[min_idx]
            p_flat = np.maximum(best_tab.ravel(), 0.0) / float(n_tot)
            bt_ret = rng.multinomial(n_tot, p_flat, size=100).reshape(100, 2, 4, 4, 4).astype(np.float64)
            bt_dec = twosample_pythagorean_decompose(bt_ret, tol=1e-10, max_iter=250, exact_facial_lp=False)
            bt_d2_g2 = 2.0 * n_tot * bt_dec["delta2_y"]
            bt_2d = bt_ret.sum(axis=-1, keepdims=True) / float(n_tot)
            bt_q2d = fit_q0_twosample(bt_2d, tol=1e-10, max_iter=250, exact_facial_lp=False)
            bt_u_g2 = 2.0 * n_tot * np.sum(xlogy_safe(bt_2d, bt_q2d), axis=(-4, -3, -2, -1))
            bt_ratio = bt_d2_g2 / np.maximum(bt_u_g2, 1e-12)
            ret_ci95 = [round(float(np.quantile(bt_ratio, 0.025)), 4), round(float(np.quantile(bt_ratio, 0.975)), 4)]

            rows.append({
                "pair": f"({pa:+d},{pb:+d})",
                "g2_uncond": round(g2_u, 2),
                "p_uncond": float(f"{chi2.sf(g2_u, df=9):.3e}"),
                "best_s1_k": best_k_pos,
                "min_delta2_y_g2": round(min_d2, 2),
                "p_min_delta2_y": float(f"{p_min_d2:.3e}"),
                "retention_frac": round(min_d2 / max(g2_u, 1e-12), 4),
                "retention_frac_ci95_boot100": ret_ci95,
                "survives_bonf_s1": bool(p_min_d2 <= alpha_p),
                "max_d3_y_g2": round(max_d3, 2),
                "max_d3_y_k": max_d3_k_pos,
                "wc_case": round(wc_case, 4),
                "wc_ctrl": round(wc_ctrl, 4),
                "wc_enrichment": round(wc_case / max(wc_ctrl, 1e-6), 4),
            })
        stem_audit[group_name] = rows

    # 3. Also compare One-Sample Case-Only (y=1) vs plmDCA on the exact same 14-nt window!
    cases = seqs[y == 1]
    mi_case = pairwise_mi_matrix(cases)
    plm_case = fit_plmdca_scores(cases, reg_lambda=0.001)
    case_vs_plm = []
    for pa, pb in rung_4nt[:3] + rung_3nt[:3] + off_diag[:4]:
        ia, ib = POS_TO_IDX[pa], POS_TO_IDX[pb]
        ks = [k for k in range(14) if k != ia and k != ib]
        t_k = np.stack([count_triplet_table(cases[:, ia], cases[:, ib], cases[:, k]) for k in ks], axis=0)
        d_k = pythagorean_decompose(t_k, tol=1e-14, max_iter=1000, exact_facial_lp=False)
        min_d2 = float(np.min(d_k["delta2"]))
        best_k = POS_14[ks[int(np.argmin(d_k["delta2"]))]]
        case_vs_plm.append({
            "pair": f"({pa:+d},{pb:+d})",
            "case_g2_mi": round(2.0 * n_case * float(mi_case[ia, ib]), 1),
            "case_min_delta2_g2": round(2.0 * n_case * min_d2, 1),
            "case_best_k": best_k,
            "case_ret_frac": round(min_d2 / max(float(mi_case[ia, ib]), 1e-12), 4),
            "case_plmdca": round(float(plm_case[ia, ib]), 4),
        })

    # 4. Calibrate top 3-body hairpin triplets D_3^Y + WEFT-Secant on cases (testing 3-nt vs 4-nt register mixtures!)
    cand_tris = [
        (-4, 1, 2),   # -4 pairs with +1 (4-nt loop) OR +2 (3-nt loop)!
        (-5, 1, 2),   # -5 pairs with +2 (4-nt) + -4/+1 stack
        (-4, -5, 2),  # adjacent stem stacking + pairing
        (-5, 2, 3),   # -5 pairs with +2 (4-nt loop) OR +3 (3-nt loop)!
        (-3, -4, 1),  # +1 pairs with -3 (3-nt loop) OR -4 (4-nt loop)!
        (-6, 2, 3),   # -6 pairs with +3 (4-nt) + stack
        (2, 3, 4),    # Track-03-informed downstream +2/+3/+4 triad (T01-S1 provenance label)
    ]
    tri_audit = []
    tri_tables_2s = {}
    for p1, p2, p3 in cand_tris:
        i1, i2, i3 = POS_TO_IDX[p1], POS_TO_IDX[p2], POS_TO_IDX[p3]
        tab2s = count_twosample_triplet(y, seqs[:, i1], seqs[:, i2], seqs[:, i3])
        tri_tables_2s[(p1, p2, p3)] = tab2s
        cal2s = calibrate_twosample_triplet(tab2s, n_boot=200, rng=rng, jeffreys_alpha=0.5)
        max_pyth_2s = max(max_pyth_2s, cal2s["pyth_res"])
        sd = stratum_diagnostics(tab2s[0] + tab2s[1])
        p_2s_d3_chi2 = float(chi2.sf(2.0 * n_tot * cal2s["d3_y"], df=27))
        twosample_d3_sig = (p_2s_d3_chi2 <= 0.05) and (cal2s["p_d3_y"] <= 0.05)

        tab1s = count_triplet_table(cases[:, i1], cases[:, i2], cases[:, i3])
        dec1s = pythagorean_decompose(tab1s, tol=1e-14, max_iter=1000)
        case_d3_g2 = 2.0 * n_case * float(dec1s["d3"])
        p_case_d3 = float(chi2.sf(case_d3_g2, df=27))
        sec1s = calibrate_weft_secant(tab1s, rank=2, n_boot=100, n_restarts_obs=20, n_restarts_boot=8, rng=rng)
        fit_qp1s = fit_ntf_kl(dec1s["q_pair"], rank=2, n_restarts=20, max_iter=250, rng=rng)
        # Gate case-only WEFT-Secant strictly on BOTH two-sample D_3^Y AND case-only D_3 (T01-S12 & T01-S7)!
        if not twosample_d3_sig:
            sec_verdict = "twosample_d3_y_null_gated_out"
        elif p_case_d3 > 0.05:
            sec_verdict = "no_case_d3_signal_pairwise_rank_gt2" if sec1s["p_secant"] <= 0.05 else "no_case_d3_signal"
        else:
            sec_verdict = "d3_not_K2_mixture" if sec1s["p_secant"] <= 0.05 else "explained_by_K2_mixture"
        tri_audit.append({
            "triplet": [p1, p2, p3],
            "hypothesis_provenance": "Track-03-informed" if (p1, p2, p3) == (2, 3, 4) else "Track-01-hairpin-register",
            "twosample_d3_y_g2": round(2.0 * n_tot * cal2s["d3_y"], 2),
            "twosample_delta2_y_g2": round(2.0 * n_tot * cal2s["delta2_y"], 2),
            "p_d3_y_chi2_27": float(f"{p_2s_d3_chi2:.3e}"),
            "p_d3_y_boot200": round(cal2s["p_d3_y"], 4),
            "eff_stratum_n": sd["eff_stratum_n"],
            "case_d3_g2": round(case_d3_g2, 2),
            "p_case_d3_chi2_27": float(f"{p_case_d3:.3e}"),
            "case_secant_ntf2_kl": round(sec1s["ntf_kl_residual"], 6),
            "case_secant_ntf2_kl_qpair": round(float(fit_qp1s["kl_residual"]), 6),
            "case_secant_p": round(sec1s["p_secant"], 4),
            "secant_verdict": sec_verdict,
        })

    # Overall top 10 pairs across all 91 pairs (to see what dominates SBS2 vs SBS13!)
    top_all = sorted(
        [(float(g2_mat[i, j]), POS_14[i], POS_14[j]) for i, j in pairs_91],
        reverse=True,
    )[:12]

    return {
        "cohort": name,
        "n_dev_total": n_tot,
        "n_cases": n_case,
        "n_controls": n_ctrl,
        "pos_m1_T_frac_cases": round(t_m1_case, 4),
        "max_pyth_res_2x4x4x4": max_pyth_2s,
        "top12_uncond_pairs": [
            {"pair": f"({a:+d},{b:+d})", "g2": round(g, 1)} for g, a, b in top_all
        ],
        "stem_vs_shadow_2sample": stem_audit,
        "case_only_vs_plmdca": case_vs_plm,
        "hairpin_triplets_d3_and_secant": tri_audit,
        "_tri_tables_2s": tri_tables_2s,
    }


def analyze_real_genome_null(name: str, path_gz: Path) -> dict:
    """Evaluate real-genome null panel (ctrl vs ctrl) strictly on DEV_CHROMS odd autosomes (T01-S12)."""
    seqs, y = load_pcawg_dev_only(path_gz)
    n_tot = seqs.shape[0]
    pairs_91 = [(i, j) for i in range(14) for j in range(i + 1, 14)]
    tabs_p = np.zeros((len(pairs_91), 2, 4, 4, 1), dtype=np.float64)
    y_shift = y << 4
    for idx_p, (i, j) in enumerate(pairs_91):
        code = y_shift | (seqs[:, i] << 2) | seqs[:, j]
        tabs_p[idx_p, :, :, :, 0] = np.bincount(code, minlength=32).reshape(2, 4, 4)
    p_tabs = tabs_p / float(n_tot)
    q_add = fit_q0_twosample(p_tabs, tol=1e-13, max_iter=500, exact_facial_lp=False)
    g2_p = 2.0 * n_tot * np.sum(xlogy_safe(p_tabs, q_add), axis=(-4, -3, -2, -1))
    alpha_p = 0.05 / 91.0

    cand_tris = [(-4, 1, 2), (-5, 1, 2), (-4, -5, 2), (-5, 2, 3), (-3, -4, 1), (-6, 2, 3), (2, 3, 4)]
    tabs_t = np.stack([
        count_twosample_triplet(y, seqs[:, POS_TO_IDX[a]], seqs[:, POS_TO_IDX[b]], seqs[:, POS_TO_IDX[c]])
        for a, b, c in cand_tris
    ], axis=0)
    dec_t = twosample_pythagorean_decompose(tabs_t, tol=1e-13, max_iter=600, exact_facial_lp=False)
    g2_d3 = 2.0 * n_tot * dec_t["d3_y"]
    p_d3 = chi2.sf(g2_d3, df=27)
    alpha_t = 0.05 / len(cand_tris)
    return {
        "cohort_null": name,
        "n_dev_total": n_tot,
        "n_bonf_sig_pairs_of_91": int(np.sum(chi2.sf(g2_p, df=9) <= alpha_p)),
        "max_pair_g2": round(float(np.max(g2_p)), 2),
        "n_bonf_sig_cand_triplets_of_7": int(np.sum(p_d3 <= alpha_t)),
        "max_cand_d3_y_g2": round(float(np.max(g2_d3)), 2),
        "cand_d3_y_g2": {str(list(t)): round(float(g), 2) for t, g in zip(cand_tris, g2_d3)},
    }


def test_sbs2_vs_sbs13_heterogeneity(
    tabs_sbs2: dict[tuple[int, int, int], np.ndarray],
    tabs_sbs13: dict[tuple[int, int, int], np.ndarray],
    n_boot: int = 200,
    seed: int = 306,
) -> list[dict]:
    """Formal SBS2 vs SBS13 cohort heterogeneity test on D_3^Y (T01-S12):
      1. Paired multinomial bootstrap 95% CI on Delta_D3 = D_3^Y(SBS2) - D_3^Y(SBS13) (nats).
      2. Conditional-binomial homogeneity null test: draw SBS2 & SBS13 tables sharing the exact
         pooled P(Y=1 | X_i, X_j, X_k) (with Jeffreys 0.5 smoothing) at each cohort's observed
         N_ijk margins, and compute p_het for |D_3^Y(SBS2) - D_3^Y(SBS13)| and excess G2_het!
    """
    rng = np.random.default_rng(seed)
    rows = []
    for tri in tabs_sbs2:
        t2 = tabs_sbs2[tri]
        t13 = tabs_sbs13[tri]
        n2, n13 = int(np.rint(t2.sum())), int(np.rint(t13.sum()))
        d2 = float(twosample_pythagorean_decompose(t2, tol=1e-13, max_iter=600, exact_facial_lp=False)["d3_y"])
        d13 = float(twosample_pythagorean_decompose(t13, tol=1e-13, max_iter=600, exact_facial_lp=False)["d3_y"])
        diff_obs = d2 - d13

        # 1) Unconstrained multinomial bootstrap CI for diff_obs
        b2 = rng.multinomial(n2, t2.ravel() / n2, size=n_boot).reshape(n_boot, 2, 4, 4, 4).astype(np.float64)
        b13 = rng.multinomial(n13, t13.ravel() / n13, size=n_boot).reshape(n_boot, 2, 4, 4, 4).astype(np.float64)
        bd2 = twosample_pythagorean_decompose(b2, tol=1e-10, max_iter=250, exact_facial_lp=False)["d3_y"]
        bd13 = twosample_pythagorean_decompose(b13, tol=1e-10, max_iter=250, exact_facial_lp=False)["d3_y"]
        bdiff = bd2 - bd13

        # 2) Shared-conditional-law homogeneity null: P(Y=1 | i,j,k) pooled across SBS2 + SBS13
        n_ijk_2 = np.rint(t2[0] + t2[1]).astype(np.int64)
        n_ijk_13 = np.rint(t13[0] + t13[1]).astype(np.int64)
        p_pool = (t2[1] + t13[1] + 0.5) / (n_ijk_2 + n_ijk_13 + 1.0)
        h2 = np.zeros((n_boot, 2, 4, 4, 4), dtype=np.float64)
        h13 = np.zeros((n_boot, 2, 4, 4, 4), dtype=np.float64)
        y1_2 = rng.binomial(n_ijk_2[None, :, :, :], p_pool[None, :, :, :], size=(n_boot, 4, 4, 4))
        y1_13 = rng.binomial(n_ijk_13[None, :, :, :], p_pool[None, :, :, :], size=(n_boot, 4, 4, 4))
        h2[:, 1], h2[:, 0] = y1_2, n_ijk_2[None, :, :, :] - y1_2
        h13[:, 1], h13[:, 0] = y1_13, n_ijk_13[None, :, :, :] - y1_13
        hd2 = twosample_pythagorean_decompose(h2, tol=1e-10, max_iter=250, exact_facial_lp=False)["d3_y"]
        hd13 = twosample_pythagorean_decompose(h13, tol=1e-10, max_iter=250, exact_facial_lp=False)["d3_y"]
        hdiff = np.abs(hd2 - hd13)
        p_het_two_sided = float((1 + np.sum(hdiff >= abs(diff_obs) - 1e-15)) / (n_boot + 1))

        rows.append({
            "triplet": list(tri),
            "sbs2_d3_y_nats": round(d2, 6),
            "sbs13_d3_y_nats": round(d13, 6),
            "diff_d3_y_nats": round(diff_obs, 6),
            "diff_ci95_boot200": [round(float(np.quantile(bdiff, 0.025)), 6), round(float(np.quantile(bdiff, 0.975)), 6)],
            "p_homogeneity_boot200": round(p_het_two_sided, 4),
        })
    return rows


def main() -> None:
    t0 = time.perf_counter()
    print("=== WEFT-Skeleton v0.3 — Target 3: APOBEC3A Hairpins (PCAWG SBS2 & SBS13 DEV) ===")

    res_sbs2 = analyze_apobec_cohort("SBS2_DEV", SBS2_DISC, seed=304)
    res_sbs13 = analyze_apobec_cohort("SBS13_DEV", SBS13_DISC, seed=305)
    het_sbs2_vs_13 = test_sbs2_vs_sbs13_heterogeneity(
        res_sbs2.pop("_tri_tables_2s"), res_sbs13.pop("_tri_tables_2s"), n_boot=200, seed=306
    )
    null_sbs2 = analyze_real_genome_null("SBS2_CTRL_NULL_DEV", SBS2_NULL)
    null_sbs13 = analyze_real_genome_null("SBS13_CTRL_NULL_DEV", SBS13_NULL)

    for res in [res_sbs2, res_sbs13]:
        print(f"\n[{res['cohort']}] N={res['n_dev_total']:,} (cases={res['n_cases']:,}, ctrl={res['n_controls']:,}, "
              f"-1 T={res['pos_m1_T_frac_cases']:.4f}, max_pyth={res['max_pyth_res_2x4x4x4']:.2e})")
        print("  Top 8 unconditioned pairs:", [(x["pair"], x["g2"]) for x in res["top12_uncond_pairs"][:8]])
        for grp in ["stem_4nt_loop", "stem_3nt_loop", "off_diagonal_shadows"]:
            print(f"  {grp}:")
            for r in res["stem_vs_shadow_2sample"][grp]:
                print(f"    {r['pair']:8s}: G2_u={r['g2_uncond']:6.1f} -> min_D2_Y={r['min_delta2_y_g2']:6.1f} (k={r['best_s1_k']:+d}, "
                      f"ret={r['retention_frac']:.2f}, sig={str(r['survives_bonf_s1']):5s}) | WC={r['wc_case']:.3f} vs {r['wc_ctrl']:.3f} ({r['wc_enrichment']:.2f}x)")
        print("  Hairpin 3-body D3_Y & WEFT-Secant:")
        for t in res["hairpin_triplets_d3_and_secant"]:
            print(f"    {str(t['triplet']):14s}: D3_Y G2={t['twosample_d3_y_g2']:6.1f} (p={t['p_d3_y_chi2_27']}, boot={t['p_d3_y_boot200']}) | "
                  f"case D3={t['case_d3_g2']:5.1f}, secant_p={t['case_secant_p']} -> {t['secant_verdict']}")

    print("\n[SBS2 vs SBS13 Formal Cohort Heterogeneity on D_3^Y]")
    for h in het_sbs2_vs_13:
        print(f"  {str(h['triplet']):14s}: SBS2={h['sbs2_d3_y_nats']:.6f}, SBS13={h['sbs13_d3_y_nats']:.6f}, "
              f"diff={h['diff_d3_y_nats']:+.6f} CI95={h['diff_ci95_boot200']}, p_het={h['p_homogeneity_boot200']}")
    print("\n[Real-Genome Null Panel (DEV Odd Autosomes Only)]")
    for nr in [null_sbs2, null_sbs13]:
        print(f"  {nr['cohort_null']}: N={nr['n_dev_total']:,}, sig_pairs={nr['n_bonf_sig_pairs_of_91']}/91 "
              f"(max G2={nr['max_pair_g2']}), sig_cand_tris={nr['n_bonf_sig_cand_triplets_of_7']}/7 (max D3 G2={nr['max_cand_d3_y_g2']})")

    elapsed = round(time.perf_counter() - t0, 2)
    out = {
        "target": "v0.3_T3_APOBEC3A_HAIRPINS_DEV",
        "split": "DEV_ONLY (PCAWG discovery/ & null/ odd autosomes; validation/ VAULT_FINAL sealed)",
        "provenance_disclosures": {
            "shared_donors_across_chrom_splits": True,
            "control_matching": "upstream chromosome x trinucleotide only (no mappability/repeat matching)",
            "track03_informed_triads": [[2, 3, 4]],
        },
        "elapsed_seconds": elapsed,
        "sbs2_dev": res_sbs2,
        "sbs13_dev": res_sbs13,
        "sbs2_vs_sbs13_heterogeneity": het_sbs2_vs_13,
        "real_genome_null_dev": {
            "sbs2_ctrl_null": null_sbs2,
            "sbs13_ctrl_null": null_sbs13,
        },
    }
    out_path = Path(__file__).resolve().parent.parent / "results" / "v03_t3_apobec3a_dev.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved: {out_path} ({elapsed}s)")


if __name__ == "__main__":
    main()
