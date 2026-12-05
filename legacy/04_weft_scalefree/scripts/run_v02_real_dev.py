#!/usr/bin/env python3
"""WEFT-ScaleFree (Track 04) v0.2 Real-Data DEV Climb:
  1. Full HARPE DPR (+17..+35, N_dev = 213,416, raw skewed score, ZERO manual log()):
     - Order-2 head-to-head (171 pairs): WEFT_ANOVA_raw, Log_ANOVA, Carlson_2x2
       (unbalanced & WEFT-balanced), GE-WEFT (1-pass & Forward-Stagewise Step-Down),
       ACM-L2 (plugin / gms / envelope with WEFT LD-balancing & cell-SE GMS).
     - Held-out 5-fold DEV CV R^2 ladder (Trivial GC/dinuc -> Linear O1 -> SIM O1
       -> SIM + ACM-L2 -> SIM + GE-WEFT Step-Down -> SIM + Order-3).
     - Order-3 (4^3) discovery on local/candidate triads (~3,335 seqs/cell!):
       Sequential phi^(2) GE-WEFT-3way Step-Down + 37-var Scott LP ACM-3way(pair)
       vs naive phi^(1)-only oracle-fail + 12-var Scott LP ACM-3way(add).
     - Shuffled-label negative control on full HARPE DEV.
  2. Wong 2018 5'SS MPSA (DEV split, all 3 contexts: brca2_9nt, ikbkap_9nt, smn1_9nt):
     - Canonical GU 5'SS (N_dev ~ 8,192, L = 7 sites [-3,-2,-1,+3,+4,+5,+6]):
       Exhaustive 21-pair Order-2 partition + cross-context conservation check +
       Exhaustive 35-triad 4^3 Order-3 discovery (GE-WEFT-3way + 37-var Scott LP ACM-3way(pair))
       + active-cell rank / dead-floor reporting + held-out DEV CV R^2 + shuffled null.
     - Full GU+GC 5'SS (N_dev ~ 16,384, Z_extra = I(+2==U)) extreme dead-floor check on ikbkap & brca2.
  3. Arm-1B Psph_WGA_Dorado (DEV only) zeroing re-check with v0.2 Step-Down + IRLS.

STRICT VAULT GUARDS (splits/SPLIT_PROTOCOL.md):
  - HARPE DPR: first-line guard skips harpe_bucket(seq) >= 2 (VAL_DEV & VAULT_FINAL).
  - Wong 2018: first-line guard skips wong_bucket(ss) >= 2 (VAL_DEV & VAULT_FINAL).
  - Arm-1B: first-line guard aborts on DC3000/BC/kp/NC_004578.

Writes:
  workspaces/04_weft_scalefree/results/v02_real_dev_climb.json
"""

from __future__ import annotations

import argparse
import csv
import gc
import gzip
import hashlib
import json
import sys
import time
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from acm_cone import ACM4x4Projector
from acm_cone_3way import ACM3WayProjector, run_acm_3way
from run_v01_real_arm1b import (
    ARM1B_FORBIDDEN,
    BASE_MAP,
    HARPE_DIR,
    SCRATCH_ARM1B,
    harpe_bucket,
    load_arm1b_psph_dev,
    load_harpe_dev,
)
from scalefree_engine import (
    _pair_interaction_cols,
    _triad_interaction_cols,
    compute_pair_cell_stats,
    encode_additive_design,
    fit_oof_generic_sim,
    fit_oof_sim,
    run_acm_l2,
    run_carlson_rank_inversion,
    run_ge_weft,
    run_ge_weft_3way_stepdown,
    run_ge_weft_stepdown,
    run_weft_anova,
)

WONG_PATH = Path("/home/oliver/data/weft_shared/wong2018_loci/psi_9nt.txt")
RESULTS_DIR = SCRIPT_DIR.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RNA_MAP = {"A": 0, "C": 1, "G": 2, "U": 3}
WONG_VAR_IDXS = [0, 1, 2, 5, 6, 7, 8]
WONG_BIO_POS = [-3, -2, -1, 3, 4, 5, 6]


def wong_bucket(ss: str) -> int:
    h = hashlib.sha256(f"weft_scalefree_wong2018_v1:{ss}".encode("utf-8")).hexdigest()[:8]
    return int(h, 16) % 4


def load_wong_dev(locus: str = "brca2_9nt", gu_only: bool = True) -> Dict:
    """Load strictly DEV split (wong_bucket(ss) in {0, 1}) of Wong 2018 5'SS MPSA."""
    seqs_x = []
    pos2_u = []
    ys = []
    n_total = 0
    n_vault = 0
    n_nan = 0
    with WONG_PATH.open("rt", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            n_total += 1
            ss = row["ss"].strip().upper()
            # FIRST-LINE VAULT EXCLUSION GUARD (splits/SPLIT_PROTOCOL.md)
            if wong_bucket(ss) >= 2:
                n_vault += 1
                continue
            if len(ss) != 9 or ss[3] != "G" or ss[4] not in ("U", "C"):
                continue
            if gu_only and ss[4] != "U":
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
            pos2_u.append(1.0 if ss[4] == "U" else 0.0)
            ys.append(val)

    X = np.asarray(seqs_x, dtype=np.int32)
    y = np.asarray(ys, dtype=np.float64)
    z_extra = None if gu_only else np.asarray(pos2_u, dtype=np.float64)[:, None]
    return {
        "X": X,
        "y": y,
        "Z_extra": z_extra,
        "n_total_file": n_total,
        "n_vault_skipped": n_vault,
        "n_nan_skipped": n_nan,
        "n_dev": len(y),
        "frac_floor_005": float(np.mean(y <= 0.05)),
        "frac_ceil_095": float(np.mean(y >= 0.95)),
    }


# =============================================================================
# 1. Held-Out 5-Fold DEV CV R^2 Ladder (Anti-Mirage Discipline, AGENTS.md 2.7)
# =============================================================================

def _oof_linear_r2(Z: np.ndarray, y: np.ndarray, fold_id: np.ndarray, ridge: float = 1.0) -> float:
    N = len(y)
    Zc = Z - Z.mean(axis=0, keepdims=True)
    yhat = np.empty(N, dtype=np.float64)
    n_folds = int(np.max(fold_id)) + 1
    eye_p = ridge * np.eye(Zc.shape[1], dtype=np.float64)
    for k in range(n_folds):
        tr = fold_id != k
        va = fold_id == k
        ym = float(y[tr].mean())
        Zt = Zc[tr]
        beta = np.linalg.solve(Zt.T @ Zt + eye_p, Zt.T @ (y[tr] - ym))
        yhat[va] = ym + Zc[va] @ beta
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - float(y.mean())) ** 2))
    return float(1.0 - ss_res / max(ss_tot, 1e-15))


def _oof_r2_from_preds(y: np.ndarray, yhat: np.ndarray) -> float:
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - float(y.mean())) ** 2))
    return float(1.0 - ss_res / max(ss_tot, 1e-15))


def _trivial_composition_features(X: np.ndarray) -> np.ndarray:
    """1-line trivial sequence complexity baseline: base counts, GC/GC^2/GC^3, and 16 adjacent dinuc counts."""
    N, L = X.shape
    c0 = np.mean(X == 0, axis=1)
    c1 = np.mean(X == 1, axis=1)
    c2 = np.mean(X == 2, axis=1)
    gc = c1 + c2
    feats = [c0, c1, c2, gc, gc * gc, gc * gc * gc]
    # 16 adjacent dinucleotide frequencies (position-agnostic!)
    if L >= 2:
        dinuc = X[:, :-1] * 4 + X[:, 1:]  # (N, L-1)
        for d in range(15):
            feats.append(np.mean(dinuc == d, axis=1))
    return np.column_stack(feats)


def _pair_active_cell_summary(X: np.ndarray, y: np.ndarray, pairs: Sequence[Tuple[int, int]]) -> Dict:
    """Fatal-Flaw Fence #2: report active-cell rank across pairs (cells strictly off floor/ceiling)."""
    y_min, y_max = float(np.min(y)), float(np.max(y))
    span = max(y_max - y_min, 1e-12)
    # Count cells with mean strictly inside (y_min + 0.02*span, y_max - 0.02*span) and n_c >= 5
    act_counts = []
    min_cell_n = 10**9
    for i, j in pairs:
        codes = X[:, i] * 4 + X[:, j]
        cnts = np.bincount(codes, minlength=16)
        min_cell_n = min(min_cell_n, int(np.min(cnts)))
        sums = np.bincount(codes, weights=y, minlength=16)
        means = sums / np.maximum(cnts, 1)
        active = (cnts >= 5) & (means > y_min + 0.02 * span) & (means < y_max - 0.02 * span)
        act_counts.append(int(np.sum(active)))
    return {
        "min_cell_n": int(min_cell_n),
        "median_interior_active_cells_of_16": float(np.median(act_counts)),
        "min_interior_active_cells_of_16": int(np.min(act_counts)),
    }


# =============================================================================
# 2. Part 1: Full HARPE DPR (N_dev = 213,416) Order-2 + Order-3 Climb
# =============================================================================

def run_harpe_full_dev(
    proj_2way: ACM4x4Projector,
    proj_3add: ACM3WayProjector,
    proj_3pair: ACM3WayProjector,
    max_n: int = 0,
    n_boot: int = 300,
) -> Dict:
    print("\n" + "=" * 78)
    print("PART 1: FULL HARPE DPR (+17..+35) DEV CLIMB (RAW SKEWED SCORE, ZERO MANUAL LOG!)")
    print("=" * 78)
    t0 = time.time()
    d = load_harpe_dev(max_n=max_n, seed=42)
    X, y = d["X"], d["y_raw"]
    N, L = X.shape
    print(f"  Loaded HARPE DEV: N={N} / N_dev_full={d['n_dev_full']} (vault skipped={d['n_rep1_vault_skipped']}), L={L}, y in [{y.min():.3f}, {y.max():.3f}]")

    xi = np.random.default_rng(777).choice(np.array([-1, 1], dtype=np.int8), size=(N, n_boot))

    t1 = time.time()
    r_anova = run_weft_anova(X, y, n_boot=n_boot, seed=42, log_transform=False, xi=xi)
    r_log = run_weft_anova(X, y, n_boot=n_boot, seed=42, log_transform=True, xi=xi)
    r_carl_raw = run_carlson_rank_inversion(X, y, use_ld_balancing=False)
    print(f"  Baselines done in {time.time()-t1:.1f}s: ANOVA={int(np.sum(r_anova['p_fwer']<=0.05))}, Log-ANOVA={int(np.sum(r_log['p_fwer']<=0.05))}, Carlson(raw)={int(np.sum(r_carl_raw['p_fwer']<=0.05))}")

    # Tier-2 GE-WEFT Forward-Stagewise Step-Down (absorb top-35 dominant cascade-driving pairs
    # into the SIM to keep peak RAM < 1.3 GB on N=213k, then evaluate all remaining pairs!)
    t2 = time.time()
    r_ge_sd = run_ge_weft_stepdown(
        X, y, alpha=0.05, max_steps=10, batch_top_k=15, max_absorbed_pairs=35,
        n_boot=n_boot, n_folds=5, ridge_init=2.0, seed=42, xi=xi, verbose=True,
    )
    oof1 = r_ge_sd["oof_step0"]
    oof2 = r_ge_sd["oof_final"]
    r_carl_bal = run_carlson_rank_inversion(X, y, oof=oof1, use_ld_balancing=True)
    print(
        f"  GE-WEFT Step-Down done in {time.time()-t2:.1f}s (converged={r_ge_sd['converged']}, steps={len(r_ge_sd['step_history'])}): "
        f"1-pass={int(np.sum(r_ge_sd['p_fwer_1pass']<=0.05))} -> Step-Down={int(np.sum(r_ge_sd['p_fwer']<=0.05))} | "
        f"Carlson(WEFT-bal)={int(np.sum(r_carl_bal['p_fwer']<=0.05))}"
    )

    # Tier-1 ACM-L2 (exact 4x4 cone projection across all 171 pairs with WEFT LD-balancing)
    t3 = time.time()
    r_acm = run_acm_l2(
        X, y, projector=proj_2way, oof=oof1, use_ld_balancing=True,
        n_boot=n_boot, seed=42, xi=xi, calibrators=("plugin", "gms", "envelope"),
        fast_max_only=False,
    )
    print(
        f"  ACM-L2 (171 pairs, full exact p-vec) done in {time.time()-t3:.1f}s: "
        f"plugin={int(np.sum(r_acm['calibrators']['plugin']['p_fwer']<=0.05))}, "
        f"gms={int(np.sum(r_acm['calibrators']['gms']['p_fwer']<=0.05))}, "
        f"envelope={int(np.sum(r_acm['calibrators']['envelope']['p_fwer']<=0.05))}"
    )

    pairs = r_ge_sd["pairs"]
    p_an = r_anova["p_fwer"] <= 0.05
    p_lg = r_log["p_fwer"] <= 0.05
    p_ca = r_carl_raw["p_fwer"] <= 0.05
    p_cb = r_carl_bal["p_fwer"] <= 0.05
    p_g1 = r_ge_sd["p_fwer_1pass"] <= 0.05
    p_gs = r_ge_sd["p_fwer"] <= 0.05
    p_ac = r_acm["calibrators"]["envelope"]["p_fwer"] <= 0.05

    part = {
        "removable_global_curvature_only": int(np.sum(p_an & (~p_gs) & (~p_ac))),
        "shared_link_order_preserving_only": int(np.sum(p_gs & (~p_ac))),
        "certified_non_removable_acm": int(np.sum(p_ac)),
        "acm_only_not_ge": int(np.sum(p_ac & (~p_gs))),
        "ge_1pass_dropped_by_stepdown": int(np.sum(p_g1 & (~p_gs))),
        "ge_stepdown_gained_over_1pass": int(np.sum(p_gs & (~p_g1))),
    }
    print("  3-Way Order-2 Partition (171 pairs):", json.dumps(part))

    # Top certified non-removable ACM-L2 pairs
    top_acm = [
        {
            "dpr_pos": [int(pairs[k][0] + 17), int(pairs[k][1] + 17)],
            "sep": int(pairs[k][1] - pairs[k][0]),
            "T_acm": round(float(r_acm["t_obs"][k]), 2),
            "p_acm_env": round(float(r_acm["calibrators"]["envelope"]["p_fwer"][k]), 4),
            "T_ge_sd": round(float(r_ge_sd["t_obs"][k]), 2),
            "p_ge_sd": round(float(r_ge_sd["p_fwer"][k]), 4),
            "carlson_raw_sig": bool(p_ca[k]),
            "carlson_bal_sig": bool(p_cb[k]),
        }
        for k in np.argsort(-r_acm["t_obs"])[:15]
    ]
    print("  Top 8 Certified Non-Removable HARPE DPR pairs:", [(x["dpr_pos"], x["T_acm"], x["p_acm_env"], x["carlson_raw_sig"]) for x in top_acm[:8]])

    # Held-out 5-fold DEV CV R^2 ladder (using exact same fold_id as oof1!)
    fold_id = oof1["fold_id"]
    r2_triv = _oof_linear_r2(_trivial_composition_features(X), y, fold_id, ridge=1.0)
    r2_lin1 = _oof_linear_r2(oof1["Z"], y, fold_id, ridge=1.0)
    r2_sim1 = _oof_r2_from_preds(y, oof1["yhat_oof"])
    r2_sim2_ge = _oof_r2_from_preds(y, oof2["yhat_oof"])

    # Fit SIM + ACM-L2 certified pairs only to measure their CV R^2 share
    acm_pairs = [pairs[k] for k in range(len(pairs)) if p_ac[k]]
    if acm_pairs:
        Z_acm = np.column_stack([oof1["Z"]] + [_pair_interaction_cols(X, i, j) for i, j in acm_pairs])
        oof_acm = fit_oof_generic_sim(Z_acm, y, fold_id=fold_id, ridge_init=2.0, seed=42, max_iter=15)
        r2_sim2_acm = _oof_r2_from_preds(y, oof_acm["yhat_oof"])
    else:
        r2_sim2_acm = r2_sim1

    # Order-3 (4^3) Discovery on Local Triads (k - i <= 4: 94 local triads, ~3,335 seqs/cell!)
    print("\n  --- HARPE DPR 4^3 Three-Way Epistasis Climb (Local Triads k-i <= 4) ---")
    t4 = time.time()
    local_triads = [(i, j, k) for i, j, k in combinations(range(L), 3) if (k - i) <= 4]
    # Also add any non-local triangle whose all 3 pairs are in top-25 GE-WEFT Step-Down
    top_ge_set = set(r_ge_sd["selected"][:25])
    extra_triads = [
        (i, j, k) for i, j, k in combinations(range(L), 3)
        if (k - i) > 4 and ((i, j) in top_ge_set and (i, k) in top_ge_set and (j, k) in top_ge_set)
    ]
    cand_triads = local_triads + extra_triads[:35]
    print(f"  Scanning {len(cand_triads)} candidate 4^3 triads ({len(local_triads)} local span<=4 + {len(cand_triads)-len(local_triads)} top-O2 triangles)")

    # Oracle-fail: phi^(1)-only GE-WEFT-3way (1-pass)
    r_ge3_bad = run_ge_weft_3way_stepdown(
        X, y, Z_order2_nuis=oof1["Z"], candidate_triads=cand_triads,
        max_steps=1, n_boot=n_boot, seed=142, xi=xi, oof_order2_init=oof1,
    )
    # Sequential phi^(2) Step-Down GE-WEFT-3way (cap at 5 absorbed 27-df triads on N=213k to keep RAM < 1.5 GB)
    r_ge3_sd = run_ge_weft_3way_stepdown(
        X, y, Z_order2_nuis=r_ge_sd["Z_final"], candidate_triads=cand_triads,
        alpha=0.05, max_steps=5, n_boot=n_boot, seed=142, xi=xi,
        oof_order2_init=oof2, verbose=True,
    )
    r2_sim3_ge = _oof_r2_from_preds(y, r_ge3_sd["oof_final"]["yhat_oof"])
    n_ge3_sig_total = int(np.sum(r_ge3_sd["p_fwer"] <= 0.05))

    # Tier-1 4^3 ACM-3way(pair) [37-var Scott LP + PAVA] on all 17 contiguous 3-mers + any GE3 hits
    contig_triads = [(i, i + 1, i + 2) for i in range(L - 2)]
    acm3_triads = list(dict.fromkeys(contig_triads + r_ge3_sd["selected"]))
    r_acm3_add = run_acm_3way(
        X, y, projector=proj_3add, candidate_triads=acm3_triads,
        oof=oof1, use_ld_balancing=True, n_boot=200, seed=142, xi=xi[:, :200], fast_max_only=False,
    )
    # Pass ONLY the pairs actually absorbed into Z_final to ACM-3way(pair)
    absorbed_pairs = [
        (a["pair"][0], a["pair"][1])
        for st_h in r_ge_sd["step_history"]
        for a in st_h["added"]
    ]
    r_acm3_pair = run_acm_3way(
        X, y, projector=proj_3pair, candidate_triads=acm3_triads,
        oof=oof2, pair_list_in_oof=absorbed_pairs, use_ld_balancing=True,
        n_boot=200, seed=142, xi=xi[:, :200], fast_max_only=False,
    )
    top_triads_3way = [
        {
            "dpr_pos": [int(t[0] + 17), int(t[1] + 17), int(t[2] + 17)],
            "T_acm3_pair": round(float(r_acm3_pair["t_obs"][idx]), 2),
            "p_acm3_pair_env": round(float(r_acm3_pair["p_fwer_envelope"][idx]), 4),
            "T_acm3_add": round(float(r_acm3_add["t_obs"][idx]), 2),
            "p_acm3_add_env": round(float(r_acm3_add["p_fwer_envelope"][idx]), 4),
            "ge3_selected": bool(t in r_ge3_sd["selected"]),
        }
        for idx, t in enumerate(acm3_triads)
    ]
    top_triads_3way.sort(key=lambda x: -x["T_acm3_pair"])
    print(
        f"  HARPE 4^3 Order-3 done in {time.time()-t4:.1f}s: "
        f"oracle phi1-GE3={int(np.sum(r_ge3_bad['p_fwer_1pass']<=0.05))}/{len(cand_triads)} | "
        f"seq-phi2 GE3_SD={n_ge3_sig_total}/{len(cand_triads)} (absorbed={len(r_ge3_sd['selected'])}, conv={r_ge3_sd['converged']}) | "
        f"ACM3_add(12-LP)={int(np.sum(r_acm3_add['p_fwer_envelope']<=0.05))}/{len(acm3_triads)}, "
        f"ACM3_pair(37-LP)={int(np.sum(r_acm3_pair['p_fwer_envelope']<=0.05))}/{len(acm3_triads)} "
        f"(min_active_cells={r_acm3_pair['min_active_cells']}/64)"
    )
    print("  Top 6 4^3 HARPE Triads (ACM3_pair 37-LP):", [(x["dpr_pos"], x["T_acm3_pair"], x["p_acm3_pair_env"], x["ge3_selected"]) for x in top_triads_3way[:6]])

    # Shuffled-label negative control on full HARPE DEV (Order-2)
    rng_s = np.random.default_rng(999)
    y_shuf = rng_s.permutation(y)
    oof_s = fit_oof_sim(X, y_shuf, n_folds=5, seed=999)
    r_ge_s = run_ge_weft(X, y_shuf, oof=oof_s, n_boot=n_boot, seed=999, xi=xi)
    r_acm_s = run_acm_l2(
        X, y_shuf, projector=proj_2way, oof=oof_s, use_ld_balancing=True,
        n_boot=200, seed=999, xi=xi[:, :200], calibrators=("envelope",), fast_max_only=True,
    )
    print(f"  HARPE Shuffled Null (N={N}): GE min_p={r_ge_s['min_p_fwer']:.3f}, ACM-L2(env) min_p={r_acm_s['calibrators']['envelope']['min_p_fwer']:.3f}")

    cv_r2 = {
        "M0_trivial_GC_dinuc": round(r2_triv, 5),
        "M1_linear_O1": round(r2_lin1, 5),
        "M2_SIM_O1_global_link": round(r2_sim1, 5),
        "M3_SIM_plus_ACM_O2": round(r2_sim2_acm, 5),
        "M4_SIM_plus_GE_SD_O2": round(r2_sim2_ge, 5),
        "M5_SIM_plus_O2_plus_GE3_O3": round(r2_sim3_ge, 5),
        "delta_R2_O2_above_SIM_O1": round(r2_sim2_ge - r2_sim1, 5),
        "delta_R2_O3_above_SIM_O2": round(r2_sim3_ge - r2_sim2_ge, 5),
    }
    print("  HARPE 5-Fold DEV CV R^2 Ladder:", json.dumps(cv_r2))

    return {
        "n_used": N,
        "n_dev_full": d["n_dev_full"],
        "active_cell_summary": _pair_active_cell_summary(X, y, pairs),
        "hits_order2_fwer_005": {
            "WEFT_ANOVA_raw": int(p_an.sum()),
            "Log_ANOVA": int(p_lg.sum()),
            "Carlson_2x2_raw": int(p_ca.sum()),
            "Carlson_2x2_weft_bal": int(p_cb.sum()),
            "GE_WEFT_1pass": int(p_g1.sum()),
            "GE_WEFT_stepdown": int(p_gs.sum()),
            "ACM_L2_plugin": int(np.sum(r_acm["calibrators"]["plugin"]["p_fwer"] <= 0.05)),
            "ACM_L2_gms": int(np.sum(r_acm["calibrators"]["gms"]["p_fwer"] <= 0.05)),
            "ACM_L2_envelope": int(p_ac.sum()),
        },
        "partition_171_pairs": part,
        "top_acm_certified_order2": top_acm,
        "order3_4x4x4": {
            "n_candidate_triads": len(cand_triads),
            "oracle_phi1_GE3_hits": int(np.sum(r_ge3_bad["p_fwer_1pass"] <= 0.05)),
            "seq_phi2_GE3_1pass_hits": int(np.sum(r_ge3_sd["p_fwer_1pass"] <= 0.05)),
            "seq_phi2_GE3_stepdown_hits": n_ge3_sig_total,
            "seq_phi2_GE3_absorbed_top5_dpr_pos": [[int(t[0]+17), int(t[1]+17), int(t[2]+17)] for t in r_ge3_sd["selected"]],
            "acm3_tested_triads": len(acm3_triads),
            "acm3_min_active_cells": r_acm3_pair["min_active_cells"],
            "acm3_add_12LP_hits": int(np.sum(r_acm3_add["p_fwer_envelope"] <= 0.05)),
            "acm3_pair_37LP_hits": int(np.sum(r_acm3_pair["p_fwer_envelope"] <= 0.05)),
            "acm3_pair_scott_feasible": r_acm3_pair["scott_feasible_count"],
            "top_triads": top_triads_3way[:12],
        },
        "cv_r2_ladder": cv_r2,
        "shuffled_null": {
            "ge_min_p": float(r_ge_s["min_p_fwer"]),
            "acm_env_min_p": float(r_acm_s["calibrators"]["envelope"]["min_p_fwer"]),
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }


# =============================================================================
# 3. Part 2: Wong 2018 5'SS MPSA (DEV Split, 3 Contexts: brca2, ikbkap, smn1)
# =============================================================================

def run_wong_single_context(
    locus: str,
    gu_only: bool,
    proj_2way: ACM4x4Projector,
    proj_3add: ACM3WayProjector,
    proj_3pair: ACM3WayProjector,
    n_boot: int = 300,
    run_3way: bool = True,
) -> Dict:
    t0 = time.time()
    d = load_wong_dev(locus=locus, gu_only=gu_only)
    X, y, Z_extra = d["X"], d["y"], d["Z_extra"]
    N, L = X.shape
    tag = f"{locus} ({'GU-only' if gu_only else 'GU+GC'})"
    print(
        f"\n  --- Wong 2018 {tag}: N_dev={N} (vault_skip={d['n_vault_skipped']}), "
        f"floor<=0.05: {d['frac_floor_005']*100:.1f}%, ceil>=0.95: {d['frac_ceil_095']*100:.1f}% ---"
    )
    tag_seed = 2018 + (int(hashlib.sha256(tag.encode("utf-8")).hexdigest()[:8], 16) % 10000)
    xi = np.random.default_rng(tag_seed).choice(np.array([-1, 1], dtype=np.int8), size=(N, n_boot))

    r_anova = run_weft_anova(X, y, n_boot=n_boot, seed=42, log_transform=False, xi=xi, Z_extra=Z_extra)
    r_log = run_weft_anova(X, y, n_boot=n_boot, seed=42, log_transform=True, xi=xi, Z_extra=Z_extra)
    r_carl_raw = run_carlson_rank_inversion(X, y, use_ld_balancing=False)

    # Exact 1-by-1 Step-Down GE-WEFT (only 21 pairs!)
    r_ge_sd = run_ge_weft_stepdown(
        X, y, alpha=0.05, max_steps=21, batch_top_k=1, n_boot=n_boot, n_folds=5,
        ridge_init=2.0, seed=42, xi=xi, Z_extra=Z_extra, verbose=False,
    )
    oof1 = r_ge_sd["oof_step0"]
    r_carl_bal = run_carlson_rank_inversion(X, y, oof=oof1, use_ld_balancing=True)
    r_acm = run_acm_l2(
        X, y, projector=proj_2way, oof=oof1, use_ld_balancing=True,
        n_boot=n_boot, seed=42, xi=xi, calibrators=("plugin", "gms", "envelope"),
        fast_max_only=False,
    )

    pairs = r_ge_sd["pairs"]
    p_an = r_anova["p_fwer"] <= 0.05
    p_lg = r_log["p_fwer"] <= 0.05
    p_ca = r_carl_raw["p_fwer"] <= 0.05
    p_cb = r_carl_bal["p_fwer"] <= 0.05
    p_g1 = r_ge_sd["p_fwer_1pass"] <= 0.05
    p_gs = r_ge_sd["p_fwer"] <= 0.05
    p_ac = r_acm["calibrators"]["envelope"]["p_fwer"] <= 0.05

    part = {
        "removable_global_curvature_only": int(np.sum(p_an & (~p_gs) & (~p_ac))),
        "shared_link_order_preserving_only": int(np.sum(p_gs & (~p_ac))),
        "certified_non_removable_acm": int(np.sum(p_ac)),
        "ge_1pass_dropped_by_stepdown": int(np.sum(p_g1 & (~p_gs))),
    }
    act_sum = _pair_active_cell_summary(X, y, pairs)
    print(
        f"    Order-2 (21 pairs): ANOVA={int(p_an.sum())}, Log={int(p_lg.sum())}, Carl(raw/bal)={int(p_ca.sum())}/{int(p_cb.sum())} | "
        f"GE(1p->SD)={int(p_g1.sum())}->{int(p_gs.sum())}, ACM-L2(env)={int(p_ac.sum())} | "
        f"active_cells(med/min)={act_sum['median_interior_active_cells_of_16']:.1f}/{act_sum['min_interior_active_cells_of_16']}"
    )
    print("    3-Way Partition:", json.dumps(part))

    acm_pairs_bio = [[WONG_BIO_POS[pairs[k][0]], WONG_BIO_POS[pairs[k][1]]] for k in np.argsort(-r_acm["t_obs"]) if p_ac[k]]
    ge_pairs_bio = [[WONG_BIO_POS[p[0]], WONG_BIO_POS[p[1]]] for p in r_ge_sd["selected"]]
    print("    ACM-L2 certified pairs (5'SS pos):", acm_pairs_bio)

    # 5-Fold DEV CV R^2 ladder
    fold_id = oof1["fold_id"]
    r2_triv = _oof_linear_r2(_trivial_composition_features(X), y, fold_id, ridge=1.0)
    r2_lin1 = _oof_linear_r2(oof1["Z"], y, fold_id, ridge=1.0)
    r2_sim1 = _oof_r2_from_preds(y, oof1["yhat_oof"])
    r2_sim2_ge = _oof_r2_from_preds(y, r_ge_sd["oof_final"]["yhat_oof"])

    order3_res = {}
    r2_sim3_ge = r2_sim2_ge
    r2_sim2_ref = r2_sim2_ge
    if run_3way:
        # Exhaustive ALL 35 triads conditioned on ALL 21 Order-2 pairs (clean zero-leakage Order-2 SIM!)
        all_triads = list(combinations(range(L), 3))
        Z12_full = np.column_stack([oof1["Z"]] + [_pair_interaction_cols(X, i, j) for i, j in pairs])
        oof2_full = fit_oof_generic_sim(Z12_full, y, fold_id=fold_id, ridge_init=5.0, seed=42, use_irls=True)
        r2_sim2_all21 = _oof_r2_from_preds(y, oof2_full["yhat_oof"])
        r2_sim2_ref = r2_sim2_all21

        r_ge3_bad = run_ge_weft_3way_stepdown(
            X, y, Z_order2_nuis=oof1["Z"], candidate_triads=all_triads,
            max_steps=1, n_boot=n_boot, seed=242, xi=xi, oof_order2_init=oof1,
        )
        r_ge3_sd = run_ge_weft_3way_stepdown(
            X, y, Z_order2_nuis=Z12_full, candidate_triads=all_triads,
            alpha=0.05, max_steps=10, n_boot=n_boot, seed=242, xi=xi,
            oof_order2_init=oof2_full, verbose=False,
        )
        r2_sim3_ge = _oof_r2_from_preds(y, r_ge3_sd["oof_final"]["yhat_oof"])

        r_acm3_add = run_acm_3way(
            X, y, projector=proj_3add, candidate_triads=all_triads,
            oof=oof1, use_ld_balancing=True, n_boot=200, seed=242, xi=xi[:, :200], fast_max_only=False,
        )
        r_acm3_pair = run_acm_3way(
            X, y, projector=proj_3pair, candidate_triads=all_triads,
            oof=oof2_full, pair_list_in_oof=pairs, use_ld_balancing=True,
            n_boot=200, seed=242, xi=xi[:, :200], fast_max_only=False,
        )
        top_t3 = [
            {
                "ss_pos": [WONG_BIO_POS[t[0]], WONG_BIO_POS[t[1]], WONG_BIO_POS[t[2]]],
                "T_acm3_pair": round(float(r_acm3_pair["t_obs"][idx]), 2),
                "p_acm3_pair_env": round(float(r_acm3_pair["p_fwer_envelope"][idx]), 4),
                "T_acm3_add": round(float(r_acm3_add["t_obs"][idx]), 2),
                "p_acm3_add_env": round(float(r_acm3_add["p_fwer_envelope"][idx]), 4),
                "T_ge3_sd": round(float(r_ge3_sd["t_obs"][idx]), 2),
                "p_ge3_sd": round(float(r_ge3_sd["p_fwer"][idx]), 4),
            }
            for idx, t in enumerate(all_triads)
        ]
        top_t3.sort(key=lambda x: (-int(x["p_acm3_pair_env"] <= 0.05), -x["T_acm3_pair"]))
        n_ge3_sig = int(np.sum(r_ge3_sd["p_fwer"] <= 0.05))
        print(
            f"    Order-3 (ALL 35 triads): oracle phi1-GE3={int(np.sum(r_ge3_bad['p_fwer_1pass']<=0.05))}/35 | "
            f"seq-phi2 GE3_SD={n_ge3_sig}/35 (absorbed={len(r_ge3_sd['selected'])}, conv={r_ge3_sd['converged']}) | "
            f"ACM3_add(12-LP)={int(np.sum(r_acm3_add['p_fwer_envelope']<=0.05))}/35, "
            f"ACM3_pair(37-LP)={int(np.sum(r_acm3_pair['p_fwer_envelope']<=0.05))}/35 "
            f"(min_active={r_acm3_pair['min_active_cells']}/64)"
        )
        order3_res = {
            "oracle_phi1_GE3_hits": int(np.sum(r_ge3_bad["p_fwer_1pass"] <= 0.05)),
            "seq_phi2_GE3_1pass_hits": int(np.sum(r_ge3_sd["p_fwer_1pass"] <= 0.05)),
            "seq_phi2_GE3_stepdown_hits": n_ge3_sig,
            "seq_phi2_GE3_converged": bool(r_ge3_sd["converged"]),
            "seq_phi2_GE3_selected_pos": [[WONG_BIO_POS[t[0]], WONG_BIO_POS[t[1]], WONG_BIO_POS[t[2]]] for t in r_ge3_sd["selected"]],
            "acm3_add_12LP_hits": int(np.sum(r_acm3_add["p_fwer_envelope"] <= 0.05)),
            "acm3_pair_37LP_hits": int(np.sum(r_acm3_pair["p_fwer_envelope"] <= 0.05)),
            "acm3_pair_scott_feasible": r_acm3_pair["scott_feasible_count"],
            "acm3_min_active_cells": r_acm3_pair["min_active_cells"],
            "r2_sim2_all21": round(r2_sim2_all21, 5),
            "top_triads": top_t3[:10],
        }

    # Shuffled-label negative control
    y_shuf = np.random.default_rng(7777).permutation(y)
    oof_s = fit_oof_sim(X, y_shuf, n_folds=5, seed=7777, Z_extra=Z_extra)
    r_ge_s = run_ge_weft(X, y_shuf, oof=oof_s, n_boot=n_boot, seed=7777, xi=xi)
    r_acm_s = run_acm_l2(
        X, y_shuf, projector=proj_2way, oof=oof_s, use_ld_balancing=True,
        n_boot=200, seed=7777, xi=xi[:, :200], calibrators=("envelope",), fast_max_only=True,
    )

    cv_r2 = {
        "M0_trivial_GC_dinuc": round(r2_triv, 5),
        "M1_linear_O1": round(r2_lin1, 5),
        "M2_SIM_O1_global_link": round(r2_sim1, 5),
        "M4_SIM_plus_GE_SD_O2": round(r2_sim2_ge, 5),
        "M5_SIM_plus_O2_plus_GE3_O3": round(r2_sim3_ge, 5),
        "delta_R2_O2_above_SIM_O1": round(r2_sim2_ge - r2_sim1, 5),
        "delta_R2_O3_above_SIM_O2": round(r2_sim3_ge - r2_sim2_ref, 5),
    }

    return {
        "locus": locus,
        "gu_only": gu_only,
        "n_dev": N,
        "frac_floor_005": round(d["frac_floor_005"], 4),
        "frac_ceil_095": round(d["frac_ceil_095"], 4),
        "active_cell_summary": act_sum,
        "hits_order2_fwer_005": {
            "WEFT_ANOVA_raw": int(p_an.sum()),
            "Log_ANOVA": int(p_lg.sum()),
            "Carlson_2x2_raw": int(p_ca.sum()),
            "Carlson_2x2_weft_bal": int(p_cb.sum()),
            "GE_WEFT_1pass": int(p_g1.sum()),
            "GE_WEFT_stepdown": int(p_gs.sum()),
            "ACM_L2_plugin": int(np.sum(r_acm["calibrators"]["plugin"]["p_fwer"] <= 0.05)),
            "ACM_L2_gms": int(np.sum(r_acm["calibrators"]["gms"]["p_fwer"] <= 0.05)),
            "ACM_L2_envelope": int(p_ac.sum()),
        },
        "partition_21_pairs": part,
        "acm_certified_pairs_pos": acm_pairs_bio,
        "ge_stepdown_pairs_pos": ge_pairs_bio,
        "order3_4x4x4": order3_res,
        "cv_r2_ladder": cv_r2,
        "shuffled_null": {
            "ge_min_p": float(r_ge_s["min_p_fwer"]),
            "acm_env_min_p": float(r_acm_s["calibrators"]["envelope"]["min_p_fwer"]),
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }


def run_wong_all_contexts(
    proj_2way: ACM4x4Projector,
    proj_3add: ACM3WayProjector,
    proj_3pair: ACM3WayProjector,
    n_boot: int = 300,
) -> Dict:
    print("\n" + "=" * 78)
    print("PART 2: WONG 2018 5'SS MPSA (DEV SPLIT, BOUNDED SATURATED PSI IN [0,1])")
    print("=" * 78)
    out = {}
    for locus in ("brca2_9nt", "smn1_9nt", "ikbkap_9nt"):
        out[f"{locus}_GU"] = run_wong_single_context(
            locus, gu_only=True, proj_2way=proj_2way, proj_3add=proj_3add, proj_3pair=proj_3pair,
            n_boot=n_boot, run_3way=True,
        )
    # Also run full GU+GC on ikbkap (63% floor!) and brca2 (Order-2 only for crisp ceiling/floor check)
    for locus in ("brca2_9nt", "ikbkap_9nt"):
        out[f"{locus}_GUGC"] = run_wong_single_context(
            locus, gu_only=False, proj_2way=proj_2way, proj_3add=proj_3add, proj_3pair=proj_3pair,
            n_boot=n_boot, run_3way=False,
        )

    # Cross-context conservation summary across the 3 GU contexts
    acm_sets = {loc: set(tuple(p) for p in out[f"{loc}_GU"]["acm_certified_pairs_pos"]) for loc in ("brca2_9nt", "smn1_9nt", "ikbkap_9nt")}
    ge_sets = {loc: set(tuple(p) for p in out[f"{loc}_GU"]["ge_stepdown_pairs_pos"]) for loc in ("brca2_9nt", "smn1_9nt", "ikbkap_9nt")}
    acm_all3 = sorted(acm_sets["brca2_9nt"] & acm_sets["smn1_9nt"] & acm_sets["ikbkap_9nt"])
    acm_brca_smn = sorted(acm_sets["brca2_9nt"] & acm_sets["smn1_9nt"])
    ge_all3 = sorted(ge_sets["brca2_9nt"] & ge_sets["smn1_9nt"] & ge_sets["ikbkap_9nt"])
    out["cross_context_summary_GU"] = {
        "acm_conserved_all3": [list(p) for p in acm_all3],
        "acm_conserved_brca2_smn1": [list(p) for p in acm_brca_smn],
        "ge_sd_conserved_all3": [list(p) for p in ge_all3],
        "n_acm_all3": len(acm_all3),
        "n_ge_sd_all3": len(ge_all3),
    }
    print("\n  Cross-Context GU Conservation:", json.dumps(out["cross_context_summary_GU"]))
    return out


# =============================================================================
# 4. Part 3: Arm-1B Zeroing Re-Check with v0.2 IRLS + Step-Down + Cell-SE GMS
# =============================================================================

def run_arm1b_recheck(proj_2way: ACM4x4Projector, max_n: int = 15000, n_boot: int = 250) -> Dict:
    print("\n" + "=" * 78)
    print("PART 3: ARM-1B PSPH WGA DORADO (DEV ONLY) v0.2 ZEROING RE-CHECK")
    print("=" * 78)
    bed_path = SCRATCH_ARM1B / "Psph_WGA_Dorado.bed"
    fna_path = SCRATCH_ARM1B / "Psph.fna.gz"
    if not bed_path.exists():
        part_path = SCRATCH_ARM1B / "Psph_WGA_Dorado.bed.part"
        if part_path.exists() and part_path.stat().st_size >= 20_000_000:
            bed_path = part_path
        else:
            return {"status": "not_staged"}

    t0 = time.time()
    d = load_arm1b_psph_dev(bed_path, fna_path, d_thin=100, max_n=max_n)
    X, y = d["X"], d["y_raw"]
    N, L = X.shape
    xi = np.random.default_rng(1448).choice(np.array([-1, 1], dtype=np.int8), size=(N, n_boot))

    r_anova = run_weft_anova(X, y, n_boot=n_boot, seed=1448, log_transform=False, xi=xi)
    r_log = run_weft_anova(X, y, n_boot=n_boot, seed=1448, log_transform=True, xi=xi)
    r_ge_sd = run_ge_weft_stepdown(
        X, y, alpha=0.05, max_steps=10, batch_top_k=1, n_boot=n_boot, seed=1448, xi=xi,
    )
    r_acm = run_acm_l2(
        X, y, projector=proj_2way, oof=r_ge_sd["oof_step0"], use_ld_balancing=True,
        n_boot=n_boot, seed=1448, xi=xi, calibrators=("gms", "envelope"), fast_max_only=False,
    )
    hits = {
        "WEFT_ANOVA_raw": int(np.sum(r_anova["p_fwer"] <= 0.05)),
        "Log_ANOVA": int(np.sum(r_log["p_fwer"] <= 0.05)),
        "GE_WEFT_1pass": int(np.sum(r_ge_sd["p_fwer_1pass"] <= 0.05)),
        "GE_WEFT_stepdown": int(np.sum(r_ge_sd["p_fwer"] <= 0.05)),
        "ACM_L2_gms": int(np.sum(r_acm["calibrators"]["gms"]["p_fwer"] <= 0.05)),
        "ACM_L2_envelope": int(np.sum(r_acm["calibrators"]["envelope"]["p_fwer"] <= 0.05)),
    }
    outer_offsets = d["outer_offsets"]
    pairs = r_ge_sd["pairs"]
    ge_hits_detail = [
        {
            "offsets": [int(outer_offsets[pairs[k][0]]), int(outer_offsets[pairs[k][1]])],
            "sep": int(outer_offsets[pairs[k][1]] - outer_offsets[pairs[k][0]]),
            "T_ge_sd": round(float(r_ge_sd["t_obs"][k]), 2),
            "p_ge_sd": round(float(r_ge_sd["p_fwer"][k]), 4),
            "T_acm": round(float(r_acm["t_obs"][k]), 2),
            "p_acm_env": round(float(r_acm["calibrators"]["envelope"]["p_fwer"][k]), 4),
        }
        for k in np.argsort(-r_ge_sd["t_obs"])[:6]
    ]
    print(f"  [Arm-1B Psph WGA DEV, 231 pairs] ({time.time()-t0:.1f}s) {json.dumps(hits)}")
    print("  [Arm-1B Top GE-WEFT pairs]:", [(x["offsets"], x["sep"], x["T_ge_sd"], x["p_ge_sd"], x["p_acm_env"]) for x in ge_hits_detail])
    return {
        "n_used": N,
        "n_pairs": 231,
        "hits_fwer_005": hits,
        "top_ge_pairs": ge_hits_detail,
        "elapsed_sec": round(time.time() - t0, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--harpe-max-n", type=int, default=0, help="0 = full HARPE DEV (213,416)")
    parser.add_argument("--n-boot", type=int, default=300)
    parser.add_argument("--skip-harpe", action="store_true")
    parser.add_argument("--skip-wong", action="store_true")
    parser.add_argument("--skip-arm1b", action="store_true")
    args = parser.parse_args()

    t_start = time.time()
    proj_2way = ACM4x4Projector(use_c=True)
    proj_3add = ACM3WayProjector(mode="additive")
    proj_3pair = ACM3WayProjector(mode="pairwise")

    res = {"config": vars(args)}
    if not args.skip_wong:
        res["wong2018_dev"] = run_wong_all_contexts(proj_2way, proj_3add, proj_3pair, n_boot=args.n_boot)
        gc.collect()
    if not args.skip_harpe:
        res["harpe_dpr_full_dev"] = run_harpe_full_dev(
            proj_2way, proj_3add, proj_3pair, max_n=args.harpe_max_n, n_boot=args.n_boot
        )
        gc.collect()
    if not args.skip_arm1b:
        res["arm1b_psph_wga_dev"] = run_arm1b_recheck(proj_2way, max_n=15000, n_boot=250)

    res["total_elapsed_sec"] = round(time.time() - t_start, 1)
    out_path = RESULTS_DIR / "v02_real_dev_climb.json"
    out_path.write_text(json.dumps(res, indent=2))
    print(f"\nSaved {out_path} in {res['total_elapsed_sec']}s")


if __name__ == "__main__":
    main()
