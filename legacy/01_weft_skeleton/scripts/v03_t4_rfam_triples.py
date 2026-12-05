"""Track 01 (WEFT-Skeleton) v0.3 — Stretch Target 4: Rfam tRNA (RF00005) &
SAM-I Riboswitch (RF00162) Crystal-Structure Base Triples (DEV 60% Split Only).

STRICT VAULT GUARD (AGENTS.md §2.6 & splits/SPLIT_PROTOCOL.md):
  - FIRST-LINE parser guard `if hash_bucket >= 60: continue`
    (SHA256("weft_skeleton_rfam_v1:" + seq_id) % 100 < 60 ONLY; buckets 60..99 sealed!).
  - Explicit Phylogenetic Caution (tracks/01_weft_skeleton.md §2.4 & §3.1):
    Computes exact 80%-identity phylogenetic sequence weights w_m and M_eff = sum(1/w_m),
    reporting BOTH unweighted and M_eff-reweighted Pythagorean decompositions alongside
    WEFT-Secant (separating clade/K=2 mixtures from non-K2 3-body base triples)
    and plmDCA pairwise comparators.

Outputs:
  workspaces/01_weft_skeleton/results/v03_t4_rfam_triples_dev.json
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from v01_skeleton_synthetic import fit_plmdca_scores, pairwise_mi_matrix
from weft_skeleton import (
    cmi_only,
    count_triplet_table,
    permute_within_k_tables,
    pythagorean_decompose,
)
from weft_skeleton_v2 import (
    calibrate_weft_secant,
    count_quadruplet_table,
    fit_ntf_kl,
    pythagorean_decompose_3way,
    stratum_diagnostics,
)

RFAM_DIR = Path("/home/oliver/code/weft-hillclimb/scratch/01_weft_skeleton/rfam")
RFAM_SALT = "weft_skeleton_rfam_v1"

CHAR_MAP = {"A": 0, "C": 1, "G": 2, "U": 3, "T": 3}


def parse_stockholm_dev_only(sto_path: Path) -> dict:
    """Parse Stockholm MSA (handles interleaved blocks) keeping ONLY DEV buckets 0..59."""
    seq_chunks: dict[str, list[str]] = defaultdict(list)
    ss_chunks: list[str] = []
    rf_chunks: list[str] = []

    for raw_line in sto_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line == "//":
            continue
        if line.startswith("#=GC SS_cons"):
            ss_chunks.append(line.split()[-1])
            continue
        if line.startswith("#=GC RF"):
            rf_chunks.append(line.split()[-1])
            continue
        if line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        seq_id = parts[0]
        # FIRST-LINE VAULT EXCLUSION GUARD: strictly DEV buckets 0..59 ONLY!
        bucket = int(hashlib.sha256(f"{RFAM_SALT}:{seq_id}".encode("utf-8")).hexdigest()[:8], 16) % 100
        if bucket >= 60:
            continue
        seq_chunks[seq_id].append(parts[1])

    ss_full = "".join(ss_chunks)
    rf_full = "".join(rf_chunks)
    rf_cols = [i for i, ch in enumerate(rf_full) if ch not in ".-"]
    ss_rf = "".join(ss_full[i] for i in rf_cols)
    rf_cons = "".join(rf_full[i] for i in rf_cols)

    seq_ids = sorted(seq_chunks.keys())
    n_seq = len(seq_ids)
    n_col = len(rf_cols)
    msa = np.full((n_seq, n_col), -1, dtype=np.int8)  # -1 = gap or ambiguous IUPAC
    for row_idx, sid in enumerate(seq_ids):
        s_full = "".join(seq_chunks[sid]).upper()
        for col_idx, aln_c in enumerate(rf_cols):
            ch = s_full[aln_c]
            if ch in CHAR_MAP:
                msa[row_idx, col_idx] = CHAR_MAP[ch]

    return {
        "seq_ids": seq_ids,
        "msa": msa,
        "ss_rf": ss_rf,
        "rf_cons": rf_cons,
    }


def compute_phylo_weights(msa: np.ndarray, id_thresh: float = 0.80) -> tuple[np.ndarray, float]:
    """Compute standard DCA 80%-identity phylogenetic sequence weights w_m = 1 / n_neighbors."""
    n_seq, n_col = msa.shape
    # Pairwise identity over all positions (matching gaps excluded from denominator or full length)
    # Standard plmDCA definition: fraction of identical positions across full L columns
    neighbors = np.ones(n_seq, dtype=np.float64)
    # Vectorized blockwise comparison (N ~ 550 => 550x550 is instant!)
    valid = msa >= 0
    for i in range(n_seq):
        both = valid[i][None, :] & valid
        denom = np.maximum(both.sum(axis=1), 1)
        ident = ((msa[i][None, :] == msa) & both).sum(axis=1) / denom
        neighbors[i] = max(float(np.sum(ident >= id_thresh)), 1.0)
    weights = 1.0 / neighbors
    m_eff = float(np.sum(weights))
    return weights, m_eff


def parse_ss_pairs(ss_rf: str) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Parse nested canonical base pairs `()<>[]` and pseudoknot pairs `Aa/Bb` from SS_cons."""
    canon_pairs = []
    pk_pairs = []
    stacks = {"(": [], "<": [], "[": [], "{": []}
    close_map = {")": "(", ">": "<", "]": "[", "}": "{"}
    pk_stacks: dict[str, list[int]] = defaultdict(list)

    for idx, ch in enumerate(ss_rf):
        if ch in stacks:
            stacks[ch].append(idx)
        elif ch in close_map:
            op = close_map[ch]
            if stacks[op]:
                i = stacks[op].pop()
                canon_pairs.append((i, idx))
        elif ch.isupper():
            pk_stacks[ch].append(idx)
        elif ch.islower():
            up = ch.upper()
            if pk_stacks[up]:
                i = pk_stacks[up].pop()
                pk_pairs.append((i, idx))

    canon_pairs.sort()
    pk_pairs.sort()
    return canon_pairs, pk_pairs


def weighted_triplet_table(
    msa: np.ndarray,
    weights: np.ndarray,
    i: int,
    j: int,
    k: int,
) -> tuple[np.ndarray, np.ndarray, int, float]:
    """Return (unweighted_tab, weighted_tab, n_valid, m_eff_valid) over non-gap rows for (i, j, k)."""
    mask = (msa[:, i] >= 0) & (msa[:, j] >= 0) & (msa[:, k] >= 0)
    n_val = int(np.sum(mask))
    if n_val == 0:
        z = np.zeros((4, 4, 4), dtype=np.float64)
        return z, z, 0, 0.0
    xi = msa[mask, i].astype(np.int64)
    xj = msa[mask, j].astype(np.int64)
    xk = msa[mask, k].astype(np.int64)
    idx = (xi << 4) | (xj << 2) | xk
    unw = np.bincount(idx, minlength=64).reshape(4, 4, 4).astype(np.float64)
    w_sub = weights[mask]
    wtab = np.bincount(idx, weights=w_sub, minlength=64).reshape(4, 4, 4).astype(np.float64)
    return unw, wtab, n_val, float(w_sub.sum())


def audit_stem_vs_shadow(
    msa: np.ndarray,
    canon_pairs: list[tuple[int, int]],
    pk_pairs: list[tuple[int, int]],
    rng: np.random.Generator,
) -> dict:
    """Compare stem WC pairs + PK pairs vs adjacent stacking off-diagonals under Marginal MI,
    WEFT-Skeleton (|S|=1 pruning), and plmDCA!
    """
    n_seq, n_col = msa.shape
    # Replace gaps with mode base ONLY for global plmDCA matrix (standard 4-state approx; we also note gap rate)
    msa_filled = msa.copy()
    for c in range(n_col):
        valid = msa[:, c] >= 0
        if np.any(valid):
            mode_b = int(np.bincount(msa[valid, c], minlength=4).argmax())
            msa_filled[~valid, c] = mode_b
        else:
            msa_filled[:, c] = 0
    plm_mat = fit_plmdca_scores(msa_filled.astype(np.int64), reg_lambda=0.01)

    # Identify adjacent stacked rungs (i, j) & (i+1, j-1) => off-diagonal shadows (i, j-1) and (i+1, j)!
    canon_set = set(canon_pairs)
    off_diags = []
    for i, j in canon_pairs:
        if (i + 1, j - 1) in canon_set:
            if (i, j - 1) not in canon_set:
                off_diags.append(((i, j - 1), i + 1, j))  # mediated by i+1 or j
            if (i + 1, j) not in canon_set:
                off_diags.append(((i + 1, j), i, j - 1))  # mediated by i or j-1

    def _pair_stats(pair: tuple[int, int], mediators: list[int]) -> dict:
        i, j = pair
        # Marginal MI on non-gap rows for (i, j)
        m2 = (msa[:, i] >= 0) & (msa[:, j] >= 0)
        n2 = int(np.sum(m2))
        if n2 < 20:
            return {"valid": False}
        xi, xj = msa[m2, i].astype(np.int64), msa[m2, j].astype(np.int64)
        pij = np.bincount((xi << 2) | xj, minlength=16).reshape(4, 4) / n2
        pi, pj = pij.sum(axis=1), pij.sum(axis=0)
        mi = float(np.sum(np.where(pij > 0, pij * np.log(np.maximum(pij, 1e-300) / np.maximum(pi[:, None] * pj[None, :], 1e-300)), 0.0)))

        # Min Delta2 over provided mediators (initialize to +inf so amplified pairs with Delta2 >= MI
        # still get evaluated and calibrated instead of staying at best_p = 1.0!)
        best_d2, best_p, best_k = float("inf"), 1.0, -1
        for k in mediators:
            m3 = m2 & (msa[:, k] >= 0)
            if int(np.sum(m3)) < 20:
                continue
            tab = count_triplet_table(msa[m3, i], msa[m3, j], msa[m3, k])
            dec = pythagorean_decompose(tab, tol=1e-14, max_iter=1000, exact_facial_lp=True)
            d2 = float(dec["delta2"])
            if d2 < best_d2:
                best_d2 = d2
                best_k = k
                pt = permute_within_k_tables(tab, 200, rng)
                best_p = float((1 + np.sum(cmi_only(pt) >= float(dec["cmi"]) - 1e-15)) / 201.0)
        if best_k < 0:
            best_d2 = mi
            best_p = 1.0
        return {
            "valid": True,
            "pair_1based": [i + 1, j + 1],
            "mi": round(mi, 4),
            "min_delta2_s1": round(best_d2, 4),
            "ret_frac": round(best_d2 / max(mi, 1e-12), 4),
            "p_cmi_s1": round(best_p, 4),
            "plmdca": round(float(plm_mat[i, j]), 4),
        }

    # Evaluate canonical rungs (conditioned on adjacent stem partners), PK rungs, and off-diagonals
    rung_rows = []
    for i, j in canon_pairs:
        meds = [x for x in [i - 1, i + 1, j - 1, j + 1] if 0 <= x < n_col and x != i and x != j]
        st = _pair_stats((i, j), meds)
        if st.get("valid"):
            rung_rows.append(st)

    pk_rows = []
    for i, j in pk_pairs:
        meds = [x for x in [i - 1, i + 1, j - 1, j + 1] if 0 <= x < n_col and x != i and x != j]
        st = _pair_stats((i, j), meds)
        if st.get("valid"):
            pk_rows.append(st)

    shadow_rows = []
    for pair, k1, k2 in off_diags:
        st = _pair_stats(pair, [k1, k2])
        if st.get("valid"):
            shadow_rows.append(st)

    return {
        "n_canon_rungs": len(rung_rows),
        "canon_mean_mi": round(float(np.mean([r["mi"] for r in rung_rows])), 4) if rung_rows else 0.0,
        "canon_mean_delta2": round(float(np.mean([r["min_delta2_s1"] for r in rung_rows])), 4) if rung_rows else 0.0,
        "canon_mean_retention": round(float(np.mean([r["ret_frac"] for r in rung_rows])), 4) if rung_rows else 0.0,
        "canon_sig_frac_p01": round(float(np.mean([r["p_cmi_s1"] <= 0.01 for r in rung_rows])), 4) if rung_rows else 0.0,
        "canon_mean_plmdca": round(float(np.mean([r["plmdca"] for r in rung_rows])), 4) if rung_rows else 0.0,
        "n_pk_rungs": len(pk_rows),
        "pk_rungs": pk_rows,
        "n_off_diag_shadows": len(shadow_rows),
        "shadow_mean_mi": round(float(np.mean([r["mi"] for r in shadow_rows])), 4) if shadow_rows else 0.0,
        "shadow_mean_delta2": round(float(np.mean([r["min_delta2_s1"] for r in shadow_rows])), 4) if shadow_rows else 0.0,
        "shadow_mean_retention": round(float(np.mean([r["ret_frac"] for r in shadow_rows])), 4) if shadow_rows else 0.0,
        "shadow_pruned_frac_p01": round(float(np.mean([r["p_cmi_s1"] > 0.01 for r in shadow_rows])), 4) if shadow_rows else 0.0,
        "shadow_mean_plmdca": round(float(np.mean([r["plmdca"] for r in shadow_rows])), 4) if shadow_rows else 0.0,
    }


def scan_stem_base_triples(
    msa: np.ndarray,
    weights: np.ndarray,
    canon_pairs: list[tuple[int, int]],
    pk_pairs: list[tuple[int, int]],
    named_triples: dict[str, tuple[int, int, int]],
    rng: np.random.Generator,
) -> dict:
    """Scan ALL candidate base triples (canonical/PK stem rung (i,j) + any 3rd high-occupancy base k)
    for pure 3-body synergy D_3(i, j, k), ranking crystal-structure base triples genome/molecule-wide!
    """
    n_seq, n_col = msa.shape
    occ = np.mean(msa >= 0, axis=0)
    hi_cols = [c for c in range(n_col) if occ[c] >= 0.70]
    all_rungs = canon_pairs + pk_pairs

    # Build all unique unordered candidate triples (rung (i,j) + 3rd column k)
    cand_set = set()
    for i, j in all_rungs:
        if occ[i] < 0.70 or occ[j] < 0.70:
            continue
        for k in hi_cols:
            if k == i or k == j:
                continue
            cand_set.add(tuple(sorted((i, j, k))))
    # Ensure all named crystal triples are included
    for tri in named_triples.values():
        cand_set.add(tuple(sorted(tri)))

    cand_list = sorted(cand_set)
    # Fast batched evaluation of D_3 (both unweighted and M_eff-weighted!)
    unw_tabs = np.zeros((len(cand_list), 4, 4, 4), dtype=np.float64)
    w_tabs = np.zeros((len(cand_list), 4, 4, 4), dtype=np.float64)
    n_valids = np.zeros(len(cand_list), dtype=np.int64)
    meff_valids = np.zeros(len(cand_list), dtype=np.float64)

    for idx_t, (i, j, k) in enumerate(cand_list):
        u, w, nv, mv = weighted_triplet_table(msa, weights, i, j, k)
        unw_tabs[idx_t] = u
        w_tabs[idx_t] = w
        n_valids[idx_t] = nv
        meff_valids[idx_t] = mv

    # Batch IPF on both unweighted and M_eff-weighted tables
    dec_u = pythagorean_decompose(unw_tabs, tol=1e-13, max_iter=500, exact_facial_lp=False)
    dec_w = pythagorean_decompose(w_tabs, tol=1e-13, max_iter=500, exact_facial_lp=False)

    # Rank by M_eff-weighted D_3 (phylogenetically corrected!) AND unweighted D_3
    order_w = np.argsort(dec_w["d3"])[::-1]
    order_u = np.argsort(dec_u["d3"])[::-1]
    rank_w_map = {cand_list[idx]: int(rank + 1) for rank, idx in enumerate(order_w)}
    rank_u_map = {cand_list[idx]: int(rank + 1) for rank, idx in enumerate(order_u)}
    cand_to_idx = {t: idx for idx, t in enumerate(cand_list)}

    def _deep_audit_triple(tri: tuple[int, int, int], label: str) -> dict:
        idx = cand_to_idx[tuple(sorted(tri))]
        u_tab = unw_tabs[idx]
        w_tab = w_tabs[idx]
        nv = int(n_valids[idx])
        mv = float(meff_valids[idx])
        # Exact LP facial-reduced decomposition
        du = pythagorean_decompose(u_tab, tol=1e-15, max_iter=2000, exact_facial_lp=True)
        dw = pythagorean_decompose(w_tab, tol=1e-15, max_iter=2000, exact_facial_lp=True)
        # Parametric Q_pair bootstrap on M_eff-scaled table (honest phylogenetic effective N!)
        n_boot_eff = max(int(round(mv)), 10)
        q_w = np.maximum(dw["q_pair"].ravel(), 0.0)
        q_w /= max(q_w.sum(), 1e-300)
        bt_w = rng.multinomial(n_boot_eff, q_w, size=200).reshape(200, 4, 4, 4).astype(np.float64)
        bd_w = pythagorean_decompose(bt_w, tol=1e-11, max_iter=300, exact_facial_lp=False)
        p_d3_meff = float((1 + np.sum(bd_w["d3"] >= float(dw["d3"]) - 1e-15)) / 201.0)

        # WEFT-Secant on M_eff-weighted table w_tab (honest phylogenetic sample size M_eff!)
        # PLUS compute NTF-2 residual on pure-pairwise Q_pair to expose rank-4 WC-stem floor!
        sec_w = calibrate_weft_secant(w_tab, rank=2, n_boot=100, n_restarts_obs=20, n_restarts_boot=8, rng=rng)
        fit_qp = fit_ntf_kl(dw["q_pair"], rank=2, n_restarts=20, max_iter=250, rng=rng)
        # Gate WEFT-Secant verdict strictly on D_3 significance: a pure 2-body 4-state WC stem pair
        # has matrix rank 4 and rejects Rank-2 NTF even when D_3 = 0 identically!
        if p_d3_meff > 0.05:
            sec_verdict = "no_d3_signal_pairwise_rank_gt2" if sec_w["p_secant"] <= 0.05 else "no_d3_signal"
        else:
            sec_verdict = "d3_not_K2_mixture" if sec_w["p_secant"] <= 0.05 else "explained_by_K2_mixture"
        sd = stratum_diagnostics(u_tab)
        return {
            "label": label,
            "rf_pos_1based": [x + 1 for x in tri],
            "n_valid": nv,
            "m_eff_valid": round(mv, 1),
            "rank_weighted_d3": rank_w_map[tuple(sorted(tri))],
            "rank_unweighted_d3": rank_u_map[tuple(sorted(tri))],
            "n_candidates_scanned": len(cand_list),
            "unw_d3_nats": round(float(du["d3"]), 5),
            "meff_d3_nats": round(float(dw["d3"]), 5),
            "meff_delta2_nats": round(float(dw["delta2"]), 5),
            "meff_d3_boot_p": round(p_d3_meff, 4),
            "pyth_res_exact": float(max(du["pyth_res"], dw["pyth_res"])),
            "secant_ntf2_kl": round(sec_w["ntf_kl_residual"], 5),
            "secant_ntf2_kl_qpair": round(float(fit_qp["kl_residual"]), 5),
            "secant_p_k2": round(sec_w["p_secant"], 4),
            "secant_max_sigma3": round(sec_w["max_sigma3"], 5),
            "secant_verdict": sec_verdict,
            "eff_stratum_n": sd["eff_stratum_n"],
        }

    named_results = []
    for lbl, tri in named_triples.items():
        named_results.append(_deep_audit_triple(tri, lbl))

    top10_weighted = []
    for idx in order_w[:10]:
        tri = cand_list[int(idx)]
        top10_weighted.append(_deep_audit_triple(tri, f"rank{rank_w_map[tri]}"))

    return {
        "n_candidates_scanned": len(cand_list),
        "named_crystal_triples": named_results,
        "top10_by_meff_d3": top10_weighted,
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=== WEFT-Skeleton v0.3 — Stretch Target 4: Rfam tRNA (RF00005) & SAM-I (RF00162) (DEV) ===")
    rng = np.random.default_rng(306)

    # 1. tRNA (RF00005)
    trna = parse_stockholm_dev_only(RFAM_DIR / "RF00005.sto")
    w_trna, meff_trna = compute_phylo_weights(trna["msa"], id_thresh=0.80)
    canon_t, pk_t = parse_ss_pairs(trna["ss_rf"])
    stem_t = audit_stem_vs_shadow(trna["msa"], canon_t, pk_t, rng)
    # Canonical Sprinzl crystal base triples mapped to 0-based RF00005 rf columns:
    #   9-12-23 -> rf (9, 12, 22) -> 0-based (8, 11, 21)
    #   13-22-46 -> rf (13, 21, 45) -> 0-based (12, 20, 44)
    #   10-25-45 -> rf (10, 24, 44) -> 0-based (9, 23, 43)
    #   8-14-21 -> rf (8, 14, 20) -> 0-based (7, 13, 19)
    # Hard-coded SS_cons & RF consensus assertion verifying Sprinzl -> RF00005 column map (T01-S10):
    canon_t_set = set(canon_t)
    ss_t = trna["ss_rf"]
    rf_t = trna["rf_cons"]
    assert (9, 23) in canon_t_set, f"Sprinzl 10-25 (0-based 9,23) missing from RF00005 SS_cons canon_pairs!"
    assert (11, 21) in canon_t_set, f"Sprinzl 12-23 (0-based 11,21) missing from RF00005 SS_cons canon_pairs!"
    assert (12, 20) in canon_t_set, f"Sprinzl 13-22 (0-based 12,20) missing from RF00005 SS_cons canon_pairs!"
    assert rf_t[7].upper() == "U" and rf_t[13].upper() == "A" and rf_t[19].upper() == "A", (
        f"Unexpected conserved U8/A14/A21 bases in RF00005 RF: {rf_t[7]},{rf_t[13]},{rf_t[19]}"
    )
    assert ss_t[43] == "," and ss_t[44] == "," and rf_t[44].lower() == "g", (
        f"Unexpected variable-loop 45/46 annotation in RF00005: ss={ss_t[43:45]}, rf={rf_t[43:45]}"
    )
    trna_named = {
        "Sprinzl_9-12-23": (8, 11, 21),
        "Sprinzl_13-22-46": (12, 20, 44),
        "Sprinzl_10-25-45": (9, 23, 43),
        "Sprinzl_8-14-21": (7, 13, 19),
    }
    tri_t = scan_stem_base_triples(trna["msa"], w_trna, canon_t, pk_t, trna_named, rng)

    print(f"\n[tRNA RF00005 DEV] N={trna['msa'].shape[0]}, M_eff(80%)={meff_trna:.1f}, L_rf={trna['msa'].shape[1]}, canon_rungs={len(canon_t)}")
    print(f"  Stems vs Shadows: canon mean MI={stem_t['canon_mean_mi']} -> Delta2={stem_t['canon_mean_delta2']} (ret={stem_t['canon_mean_retention']}, sig={stem_t['canon_sig_frac_p01']}) | "
          f"shadows mean MI={stem_t['shadow_mean_mi']} -> Delta2={stem_t['shadow_mean_delta2']} (ret={stem_t['shadow_mean_retention']}, pruned={stem_t['shadow_pruned_frac_p01']})")
    print(f"  Named Crystal Base Triples (out of {tri_t['n_candidates_scanned']} scanned rung+base triples):")
    for r in tri_t["named_crystal_triples"]:
        print(f"    {r['label']:17s} rf={r['rf_pos_1based']}: rank_w={r['rank_weighted_d3']:4d}/{r['n_candidates_scanned']} "
              f"(rank_u={r['rank_unweighted_d3']:4d}), meff_D3={r['meff_d3_nats']:.4f} (boot_p={r['meff_d3_boot_p']}), "
              f"secant_p={r['secant_p_k2']} -> {r['secant_verdict']} (pyth={r['pyth_res_exact']:.1e})")
    print("  Top 5 tRNA triples by M_eff-weighted D_3:")
    for r in tri_t["top10_by_meff_d3"][:5]:
        print(f"    {r['label']:6s} rf={r['rf_pos_1based']}: meff_D3={r['meff_d3_nats']:.4f} (boot_p={r['meff_d3_boot_p']}), "
              f"secant_p={r['secant_p_k2']} -> {r['secant_verdict']}")

    # 2. SAM-I Riboswitch (RF00162)
    sami = parse_stockholm_dev_only(RFAM_DIR / "RF00162.sto")
    w_sami, meff_sami = compute_phylo_weights(sami["msa"], id_thresh=0.80)
    canon_s, pk_s = parse_ss_pairs(sami["ss_rf"])
    stem_s = audit_stem_vs_shadow(sami["msa"], canon_s, pk_s, rng)
    tri_s = scan_stem_base_triples(sami["msa"], w_sami, canon_s, pk_s, {}, rng)

    print(f"\n[SAM-I RF00162 DEV] N={sami['msa'].shape[0]}, M_eff(80%)={meff_sami:.1f}, L_rf={sami['msa'].shape[1]}, canon_rungs={len(canon_s)}, PK_rungs={len(pk_s)}")
    print(f"  Stems vs Shadows: canon mean MI={stem_s['canon_mean_mi']} -> Delta2={stem_s['canon_mean_delta2']} (ret={stem_s['canon_mean_retention']}, sig={stem_s['canon_sig_frac_p01']}) | "
          f"shadows mean MI={stem_s['shadow_mean_mi']} -> Delta2={stem_s['shadow_mean_delta2']} (ret={stem_s['shadow_mean_retention']}, pruned={stem_s['shadow_pruned_frac_p01']})")
    print(f"  SAM-I Pseudoknot rungs ({len(pk_s)}):", [(r["pair_1based"], r["min_delta2_s1"], r["p_cmi_s1"], r["plmdca"]) for r in stem_s["pk_rungs"]])
    print(f"  Top 5 SAM-I triples by M_eff-weighted D_3 (out of {tri_s['n_candidates_scanned']} scanned):")
    for r in tri_s["top10_by_meff_d3"][:5]:
        print(f"    {r['label']:6s} rf={r['rf_pos_1based']}: meff_D3={r['meff_d3_nats']:.4f} (boot_p={r['meff_d3_boot_p']}), "
              f"secant_p={r['secant_p_k2']} -> {r['secant_verdict']}")

    elapsed = round(time.perf_counter() - t0, 2)
    out = {
        "target": "v0.3_T4_RFAM_TRNA_AND_SAMI_DEV",
        "split": "DEV_ONLY (SHA256 buckets 0..59; buckets 60..99 sealed)",
        "phylogenetic_caution": "Includes 80%-identity M_eff weighting and WEFT-Secant clade-mixture diagnostics; evolutionary MSAs retain residual tree correlation.",
        "elapsed_seconds": elapsed,
        "trna_rf00005_dev": {
            "n_dev": int(trna["msa"].shape[0]),
            "m_eff_80": round(meff_trna, 2),
            "l_rf": int(trna["msa"].shape[1]),
            "stem_vs_shadow": stem_t,
            "base_triples": tri_t,
        },
        "sami_rf00162_dev": {
            "n_dev": int(sami["msa"].shape[0]),
            "m_eff_80": round(meff_sami, 2),
            "l_rf": int(sami["msa"].shape[1]),
            "stem_vs_shadow": stem_s,
            "base_triples": tri_s,
        },
    }
    out_path = Path(__file__).resolve().parent.parent / "results" / "v03_t4_rfam_triples_dev.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved: {out_path} ({elapsed}s)")


if __name__ == "__main__":
    main()
