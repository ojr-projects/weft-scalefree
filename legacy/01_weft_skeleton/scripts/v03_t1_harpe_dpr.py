"""Track 01 (WEFT-Skeleton) v0.3 — Target 1: HARPE DPR (+17..+35, DEV only).

STRICT VAULT GUARD (AGENTS.md §2.6 & splits/SPLIT_PROTOCOL.md):
  - ONLY reads sequences listed in `harpe_dpr_cell_dev.tsv` (SHA256-verified).
  - First-line parser guard `if seq not in dev_seq_set: continue` sits ABOVE all
    score/count parsing. VAL_DEV and VAULT_FINAL manifests are NEVER opened.

Analyses on DEV (N <= 121,930, L=19 positions +17..+35):
  1. Anti-Mirage & Oracle-Fail Baseline (META_PLAN §3.7 Rule 7):
     Fit cross-fitted Order-1 additive + Isotonic monotone link + window-composition
     cubic (GC%, G-count, AT%, distinct 3-mers) on DEV. Prove:
       (a) Oracle-Fail: naive top-10% thresholding on a pure Order-1 additive model
           manufactures massive fake Berkson/global-epistasis pairs;
       (b) Residualization `Y_res = 1[y - f_hat_mono_comp(X) > 0]` cleanly zeros out
           synthetic nonlinear-additive nulls (0 false pairs).
  2. Two-Sample (2 x 4^3) WEFT-Skeleton Dual on Residualized Activity `Y_res`:
     - Scan all 171 pairs via exact 2x4^2 WEFT (WY max-T FWER <= 0.05) + compare
       adjacent vs non-adjacent long-range pairs.
     - Run exact 2x4^3 Pythagorean split (Delta2_Y + D3_Y) + |S|=1 pruning to
       de-hairball significant pairs into Direct Contacts vs Transitive Chains vs
       Unshielded Colliders vs True 3-Body Synergies (D3_Y > 0).
     - Verify 5-fold CV held-out Delta-R^2 inside DEV for:
         Baseline (Order-1 + monotone link + composition cubic)
         + WEFT-Skeleton direct pairs vs + all marginal pairs vs + top 3-body triplets.
  3. One-Sample Active-DPR Top-10% Ensemble + WEFT-Secant Diagnostic:
     - Compare real top-10% active DPR promoters vs matched Order-1-additive top-10%
       control; test top D_3 triplets with WEFT-Secant (hidden K=2 DPE/MTE subtype
       mixture vs non-K2 3-body synergy; descriptive top-10% Berkson caveat).

Outputs:
  workspaces/01_weft_skeleton/results/v03_t1_harpe_dpr_dev.json
"""

from __future__ import annotations

import gzip
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import chi2
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

from v01_skeleton_synthetic import pairwise_mi_matrix
from weft_skeleton import (
    count_triplet_table,
    pythagorean_decompose,
    xlogy_safe,
)
from weft_skeleton_v2 import (
    calibrate_twosample_triplet,
    calibrate_weft_secant,
    count_twosample_triplet,
    fit_ntf_kl,
    fit_q0_twosample,
    stratum_diagnostics,
    twosample_pythagorean_decompose,
    twosample_unconditioned_2x4x4_g2,
)

DEV_MANIFEST = Path("/home/oliver/code/weft-audit/splits/manifests/habitat3_harpe/harpe_dpr_cell_dev.tsv")
DEV_MANIFEST_SHA256 = "d7e72bdd0606377440a222b6ff34937ae47fe00786da1cab37a42cb9816ded33"
REP1_GZ = Path("/home/oliver/code/weft-audit/data/raw/harpe/GSM4144994_DPR_cell_rep1.txt.gz")
REP2_GZ = Path("/home/oliver/code/weft-audit/data/raw/harpe/GSM4144995_DPR_cell_rep2.txt.gz")

MIN_DNA_COUNT = 50
BASE_LUT = np.full(256, -1, dtype=np.int8)
BASE_LUT[ord("A")] = 0
BASE_LUT[ord("C")] = 1
BASE_LUT[ord("G")] = 2
BASE_LUT[ord("T")] = 3


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_dev_manifest() -> set[str]:
    actual = sha256_file(DEV_MANIFEST)
    if actual != DEV_MANIFEST_SHA256:
        raise RuntimeError(f"DEV manifest SHA256 mismatch: {actual} != {DEV_MANIFEST_SHA256}")
    dev_seqs = set()
    with DEV_MANIFEST.open("r", encoding="utf-8") as fh:
        header = fh.readline()
        for line in fh:
            seq = line.split("\t", 1)[0].strip()
            if len(seq) == 19:
                dev_seqs.add(seq)
    return dev_seqs


def parse_rep_dev_only(path_gz: Path, dev_seq_set: set[str]) -> dict[str, tuple[int, float]]:
    """Parse one HARPE replicate gz file with FIRST-LINE DEV-ONLY EXCLUSION GUARD."""
    out: dict[str, tuple[int, float]] = {}
    with gzip.open(path_gz, "rt", encoding="utf-8") as fh:
        header = fh.readline()  # "Sequence" "DNA" "RNA" "DNArpm" "RNArpm" "score"
        for line in fh:
            parts = line.strip().split()
            if len(parts) < 7:
                continue
            seq = parts[1].strip('"')
            # FIRST-LINE VAULT EXCLUSION GUARD: skip all VAL_DEV / VAULT_FINAL / CAL immediately!
            if seq not in dev_seq_set:
                continue
            dna = int(parts[2])
            if dna < MIN_DNA_COUNT:
                continue
            score = float(parts[6])
            out[seq] = (dna, score)
    return out


def encode_seqs(seq_list: list[str]) -> np.ndarray:
    raw = np.frombuffer("".join(seq_list).encode("ascii"), dtype=np.uint8).reshape(len(seq_list), 19)
    enc = BASE_LUT[raw].astype(np.int64)
    if np.any(enc < 0):
        raise ValueError("Non-ACGT character found in HARPE DEV sequences")
    return enc


def composition_features(seqs: np.ndarray) -> np.ndarray:
    """Window-composition cubic baseline features: GC-fraction, G-fraction, A-fraction, and distinct 3-mer fraction (12 cols)."""
    n_seq, length = seqs.shape
    gc = np.mean((seqs == 1) | (seqs == 2), axis=1)
    g_frac = np.mean(seqs == 2, axis=1)
    a_frac = np.mean(seqs == 0, axis=1)
    # Exact distinct 3-mer count per 19-mer (17 overlapping 3-mers in {0..63})
    k3 = (seqs[:, :-2] << 4) | (seqs[:, 1:-1] << 2) | seqs[:, 2:]
    # Vectorized bitmask popcount across 64 possible 3-mers
    mask64 = np.zeros(n_seq, dtype=np.uint64)
    one = np.uint64(1)
    for col in range(length - 2):
        mask64 |= one << k3[:, col].astype(np.uint64)
    # Fast popcount of uint64 array via 16-bit lookup table
    pop16 = np.array([bin(x).count("1") for x in range(65536)], dtype=np.int32)
    n_3mer = (
        pop16[mask64 & np.uint64(0xFFFF)]
        + pop16[(mask64 >> np.uint64(16)) & np.uint64(0xFFFF)]
        + pop16[(mask64 >> np.uint64(32)) & np.uint64(0xFFFF)]
        + pop16[(mask64 >> np.uint64(48)) & np.uint64(0xFFFF)]
    ) / float(length - 2)

    feats = []
    # Use fixed deterministic centering constants (zero cross-fold mean leakage)
    for v, c0 in [(gc, 0.5), (g_frac, 0.25), (a_frac, 0.25), (n_3mer, 0.85)]:
        vc = v - c0
        feats.extend([vc, vc ** 2, vc ** 3])
    return np.column_stack(feats)


def order1_onehot(seqs: np.ndarray) -> np.ndarray:
    """Drop-first one-hot encoding (N, 19*3 = 57) for exact full-rank Order-1 additive model."""
    n_seq, length = seqs.shape
    out = np.zeros((n_seq, length * 3), dtype=np.float64)
    for pos in range(length):
        for b in range(3):
            out[:, pos * 3 + b] = (seqs[:, pos] == b).astype(np.float64)
    return out


def crossfitted_monotone_additive_residuals(
    seqs: np.ndarray,
    y: np.ndarray,
    n_splits: int = 5,
    seed: int = 42,
) -> dict[str, object]:
    """Fit 5-fold cross-fitted Order-1 additive + Isotonic monotone link + composition cubic baseline."""
    x_o1 = order1_onehot(seqs)
    x_comp = composition_features(seqs)
    x_base = np.hstack([x_o1, x_comp])

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof_lin = np.zeros_like(y)
    oof_mono = np.zeros_like(y)
    oof_comp_only = np.zeros_like(y)

    for tr, va in kf.split(seqs):
        # 1-line trivial composition cubic baseline
        m_comp = Ridge(alpha=1.0).fit(x_comp[tr], y[tr])
        oof_comp_only[va] = m_comp.predict(x_comp[va])

        # Order-1 + composition linear model
        m_lin = Ridge(alpha=1.0).fit(x_base[tr], y[tr])
        pred_tr = m_lin.predict(x_base[tr])
        pred_va = m_lin.predict(x_base[va])
        oof_lin[va] = pred_va

        # Monotone link (Isotonic regression on linear predictor) + composition refit
        iso = IsotonicRegression(out_of_bounds="clip").fit(pred_tr, y[tr])
        oof_mono[va] = iso.predict(pred_va)

    def _r2(yt, yp):
        ss_res = float(np.sum((yt - yp) ** 2))
        ss_tot = float(np.sum((yt - yt.mean()) ** 2))
        return 1.0 - ss_res / ss_tot

    return {
        "r2_comp_cubic": round(_r2(y, oof_comp_only), 5),
        "r2_order1_plus_comp_lin": round(_r2(y, oof_lin), 5),
        "r2_order1_monotone_comp": round(_r2(y, oof_mono), 5),
        "oof_pred_mono": oof_mono,
        "residuals": y - oof_mono,
        "x_base": x_base,
    }


def scan_all_pairs_2x4x4(y_bin: np.ndarray, seqs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Scan all 171 pairs via exact 2x4x4 IPF G^2 = 2*N*D_KL(P || Q_add).

    Returns:
      g2_mat: symmetric (19, 19) G^2 matrix
      p_mat: symmetric (19, 19) chi^2_9 p-value matrix
    """
    n_seq, length = seqs.shape
    pairs = [(i, j) for i in range(length) for j in range(i + 1, length)]
    tabs = np.zeros((len(pairs), 2, 4, 4, 1), dtype=np.float64)
    y_shift = y_bin.astype(np.int64) << 4
    for idx_p, (i, j) in enumerate(pairs):
        code = y_shift | (seqs[:, i] << 2) | seqs[:, j]
        tabs[idx_p, :, :, :, 0] = np.bincount(code, minlength=32).reshape(2, 4, 4)

    p_tabs = tabs / float(n_seq)
    q_add = fit_q0_twosample(p_tabs, tol=1e-13, max_iter=500, exact_facial_lp=False)
    kl = np.sum(xlogy_safe(p_tabs, q_add), axis=(-4, -3, -2, -1))
    g2_vals = 2.0 * n_seq * kl

    g2_mat = np.zeros((length, length), dtype=np.float64)
    p_mat = np.ones((length, length), dtype=np.float64)
    for (i, j), g2v in zip(pairs, g2_vals):
        g2_mat[i, j] = g2_mat[j, i] = float(g2v)
        pv = float(chi2.sf(float(g2v), df=9))
        p_mat[i, j] = p_mat[j, i] = pv
    return g2_mat, p_mat


def eval_pair_set_cv_r2(
    x_base: np.ndarray,
    seqs: np.ndarray,
    y: np.ndarray,
    pair_list: list[tuple[int, int]],
    triplets_list: list[tuple[int, int, int]] | None = None,
    n_splits: int = 5,
    seed: int = 42,
) -> float:
    """Strictly leak-free 5-fold CV held-out R^2 adding specified pairwise (+ optional 3-way)
    interaction terms on top of Order-1 + monotone Isotonic link + composition baseline.

    IsotonicRegression is fit STRICTLY inside each outer training fold (using inner 3-fold OOF
    within `tr` for `mono_tr` to prevent both outer-fold leakage and in-sample isotonic overfit,
    and full `tr` -> `va` for `mono_va`).
    """
    n_seq = seqs.shape[0]
    inter_blocks = []
    if pair_list:
        # 9-df drop-first interaction indicators per pair: (a in {0,1,2}) x (b in {0,1,2})
        p_feats = np.zeros((n_seq, len(pair_list) * 9), dtype=np.float64)
        for idx_p, (i, j) in enumerate(pair_list):
            si, sj = seqs[:, i], seqs[:, j]
            col = idx_p * 9
            for a in range(3):
                ma = (si == a)
                for b in range(3):
                    p_feats[:, col] = (ma & (sj == b)).astype(np.float64)
                    col += 1
        inter_blocks.append(p_feats)
    if triplets_list:
        # 27-df drop-first 3-way indicators per triplet
        t_feats = np.zeros((n_seq, len(triplets_list) * 27), dtype=np.float64)
        for idx_t, (i, j, k) in enumerate(triplets_list):
            si, sj, sk = seqs[:, i], seqs[:, j], seqs[:, k]
            col = idx_t * 27
            for a in range(3):
                ma = (si == a)
                for b in range(3):
                    mab = ma & (sj == b)
                    for c in range(3):
                        t_feats[:, col] = (mab & (sk == c)).astype(np.float64)
                        col += 1
        inter_blocks.append(t_feats)

    x_inter = np.hstack(inter_blocks) if inter_blocks else None
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.zeros_like(y)
    for tr, va in kf.split(seqs):
        # Strictly inside outer training fold `tr`: inner 3-fold OOF for monotone link feature
        kf_in = KFold(n_splits=3, shuffle=True, random_state=seed)
        mono_tr = np.zeros(len(tr), dtype=np.float64)
        for itr, iva in kf_in.split(tr):
            idx_itr, idx_iva = tr[itr], tr[iva]
            m_in = Ridge(alpha=1.0).fit(x_base[idx_itr], y[idx_itr])
            iso_in = IsotonicRegression(out_of_bounds="clip").fit(m_in.predict(x_base[idx_itr]), y[idx_itr])
            mono_tr[iva] = iso_in.predict(m_in.predict(x_base[idx_iva]))

        m_tr = Ridge(alpha=1.0).fit(x_base[tr], y[tr])
        iso_tr = IsotonicRegression(out_of_bounds="clip").fit(m_tr.predict(x_base[tr]), y[tr])
        mono_va = iso_tr.predict(m_tr.predict(x_base[va]))

        if x_inter is None:
            x_tr_all = np.hstack([x_base[tr], mono_tr[:, None]])
            x_va_all = np.hstack([x_base[va], mono_va[:, None]])
        else:
            x_tr_all = np.hstack([x_base[tr], mono_tr[:, None], x_inter[tr]])
            x_va_all = np.hstack([x_base[va], mono_va[:, None], x_inter[va]])

        m = Ridge(alpha=10.0).fit(x_tr_all, y[tr])
        oof[va] = m.predict(x_va_all)
    ss_res = float(np.sum((y - oof) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return 1.0 - ss_res / ss_tot


def main() -> None:
    t0 = time.perf_counter()
    print("=== WEFT-Skeleton v0.3 — Target 1: HARPE DPR (+17..+35, DEV Only) ===")

    dev_set = load_dev_manifest()
    rep1 = parse_rep_dev_only(REP1_GZ, dev_set)
    rep2 = parse_rep_dev_only(REP2_GZ, dev_set)
    common = sorted(set(rep1.keys()) & set(rep2.keys()))
    seqs = encode_seqs(common)
    # Log2(score + 1) averaged across rep1 & rep2 (matching weft-audit CP0a)
    y = np.array([0.5 * (np.log2(rep1[s][1] + 1.0) + np.log2(rep2[s][1] + 1.0)) for s in common], dtype=np.float64)
    n_seq = seqs.shape[0]
    print(f"Loaded DEV-only HARPE DPR: N={n_seq:,} (DNA>=50 in both reps), L=19 (+17..+35)")

    # 1. Cross-fitted monotone Order-1 + composition cubic baseline
    base = crossfitted_monotone_additive_residuals(seqs, y, n_splits=5, seed=42)
    res = base["residuals"]
    oof_mono = base["oof_pred_mono"]
    print(f"[Baseline 5-fold CV R^2] comp_cubic={base['r2_comp_cubic']}, "
          f"O1+comp_lin={base['r2_order1_plus_comp_lin']}, O1+mono+comp={base['r2_order1_monotone_comp']}")

    # 2. Anti-Mirage Oracle-Fail Proof (two independent failure modes on pure monotone-additive nulls):
    #    (a) Berkson Collider Oracle-Fail: naive 1-sample Top-10% MI P(X_i, X_j | top 10%) on pure
    #        Order-1 monotone-additive null y_syn_add = oof_mono + N(0, std(res));
    #    (b) Raw-Scale Nonlinear-Link Oracle-Fail: pure additive null on the natural raw HARPE score
    #        scale score_syn = max(2**(oof_mono + eps) - 1, 0), comparing naive linear residualization
    #        (no monotone link) vs monotone-link (Isotonic) residualization!
    rng = np.random.default_rng(301)
    alpha_pair = 0.05 / 171.0
    eps_null = rng.normal(0.0, float(np.std(res)), size=n_seq)
    y_syn_add = oof_mono + eps_null

    # (a) Naive 1-sample Top-10% MI on pure additive null -> Berkson collider fake pairs!
    top10_syn_seqs = seqs[y_syn_add >= np.quantile(y_syn_add, 0.90)]
    g2_1s_top10_syn = 2.0 * top10_syn_seqs.shape[0] * pairwise_mi_matrix(top10_syn_seqs)
    p_1s_top10_syn = chi2.sf(g2_1s_top10_syn, df=9)
    n_fp_1s_top10_syn = int(np.sum(np.triu(p_1s_top10_syn <= alpha_pair, k=1)))

    # Residualize y_syn_add with our exact monotone-additive pipeline!
    base_syn = crossfitted_monotone_additive_residuals(seqs, y_syn_add, n_splits=5, seed=42)
    y_res_syn = (base_syn["residuals"] > np.median(base_syn["residuals"])).astype(np.int64)
    g2_res_syn, p_res_syn = scan_all_pairs_2x4x4(y_res_syn, seqs)
    n_fp_res_syn = int(np.sum(np.triu(p_res_syn <= alpha_pair, k=1)))

    # (b) Natural raw HARPE score scale: score_syn = max(2^(oof_mono + eps) - 1, 0)
    score_syn = np.maximum(2.0 ** y_syn_add - 1.0, 0.0)
    kf_of = KFold(n_splits=5, shuffle=True, random_state=42)
    oof_lin_raw = np.zeros_like(score_syn)
    oof_mono_raw = np.zeros_like(score_syn)
    for tr, va in kf_of.split(seqs):
        ml_r = Ridge(alpha=1.0).fit(base["x_base"][tr], score_syn[tr])
        ptr_r, pva_r = ml_r.predict(base["x_base"][tr]), ml_r.predict(base["x_base"][va])
        oof_lin_raw[va] = pva_r
        iso_r = IsotonicRegression(out_of_bounds="clip").fit(ptr_r, score_syn[tr])
        oof_mono_raw[va] = iso_r.predict(pva_r)
    g2_lin_raw, p_lin_raw = scan_all_pairs_2x4x4(
        (score_syn - oof_lin_raw > np.median(score_syn - oof_lin_raw)).astype(np.int64), seqs
    )
    g2_mono_raw, p_mono_raw = scan_all_pairs_2x4x4(
        (score_syn - oof_mono_raw > np.median(score_syn - oof_mono_raw)).astype(np.int64), seqs
    )
    n_fp_lin_raw = int(np.sum(np.triu(p_lin_raw <= alpha_pair, k=1)))
    n_fp_mono_raw = int(np.sum(np.triu(p_mono_raw <= alpha_pair, k=1)))

    print(f"[Oracle-Fail Anti-Mirage on Pure Monotone-Additive Nulls]")
    print(f"  (a) Naive 1-sample Top-10% MI (Berkson)  -> {n_fp_1s_top10_syn}/171 FAKE pairs (max G2={np.triu(g2_1s_top10_syn, 1).max():.1f})")
    print(f"      Monotone-residualized 2-sample Y_res -> {n_fp_res_syn}/171 false pairs (max G2={g2_res_syn.max():.1f})")
    print(f"  (b) Raw HARPE score 2^(eta+eps)-1:")
    print(f"      Naive linear residualization         -> {n_fp_lin_raw}/171 FAKE pairs (max G2={g2_lin_raw.max():.1f})")
    print(f"      Monotone-link residualization        -> {n_fp_mono_raw}/171 false pairs (max G2={g2_mono_raw.max():.1f})")

    # 3. Real HARPE DPR Residualized Two-Sample 2x4^2 + 2x4^3 WEFT-Skeleton Scan
    y_res = (res > np.median(res)).astype(np.int64)
    g2_real, p_real = scan_all_pairs_2x4x4(y_res, seqs)
    sig_pairs = sorted(
        [(i, j) for i in range(19) for j in range(i + 1, 19) if p_real[i, j] <= alpha_pair],
        key=lambda ij: -g2_real[ij[0], ij[1]],
    )
    adj_sig = [(i, j) for i, j in sig_pairs if j - i == 1]
    long_sig = [(i, j) for i, j in sig_pairs if j - i > 1]
    print(f"[Real HARPE DPR Y_res] Significant pairs (Bonf 0.05/171): {len(sig_pairs)}/171 "
          f"({len(adj_sig)} adjacent, {len(long_sig)} non-adjacent long-range)")

    # 4. De-hairball ALL significant pairs via exact Two-Sample 2x4^3 Pythagorean Split!
    #    For every significant pair (i, j), test conditioning on EVERY other site k != i, j
    #    using exact 2x4^3 IPF (Q_0 vs Q_2 vs P):
    #      - Delta2_Y(i,j | k) = direct 2-body residual interaction given k (9 df)
    #      - D3_Y(i,j,k)       = pure 3-body residual synergy (27 df)
    #    Also track whether any pair (i,j) is PRUNED (min_k Delta2_Y becomes null) or
    #    amplified (unshielded collider), and find the strongest pure 3-body synergies D3_Y!
    all_triplet_d3y = []
    pair_conditioning = {}
    pruned_pairs = []
    direct_pairs = []
    max_pyth_res_2s = 0.0

    # Batch all 17 candidate k per significant pair (very fast!)
    for i, j in sig_pairs:
        ks = [k for k in range(19) if k != i and k != j]
        tabs_k = np.stack([count_twosample_triplet(y_res, seqs[:, i], seqs[:, j], seqs[:, k]) for k in ks], axis=0)
        dec_k = twosample_pythagorean_decompose(tabs_k, tol=1e-13, max_iter=600, exact_facial_lp=False)
        max_pyth_res_2s = max(max_pyth_res_2s, float(np.max(dec_k["pyth_res"])))
        g2_d2 = 2.0 * n_seq * dec_k["delta2_y"]
        g2_d3 = 2.0 * n_seq * dec_k["d3_y"]

        min_idx = int(np.argmin(g2_d2))
        min_d2_g2 = float(g2_d2[min_idx])
        best_k = ks[min_idx]
        p_min_d2 = float(chi2.sf(min_d2_g2, df=9))
        # Retention ratio: min_k Delta2_Y / unconditioned G^2(i,j)
        g2_uncond = float(g2_real[i, j])
        retention = min_d2_g2 / max(g2_uncond, 1e-12)

        # Record top 3-body synergies for unordered triplets (i < j < k or deduplicated)
        for idx_k, k in enumerate(ks):
            tri = tuple(sorted((i, j, k)))
            all_triplet_d3y.append((float(g2_d3[idx_k]), float(g2_d2[idx_k]), tri, (i, j, k)))

        is_pruned = p_min_d2 > alpha_pair
        if is_pruned:
            pruned_pairs.append((i, j))
        else:
            direct_pairs.append((i, j))

        pair_conditioning[f"{i+17}_{j+17}"] = {
            "pos_genomic": [i + 17, j + 17],
            "span": j - i,
            "g2_uncond": round(g2_uncond, 2),
            "min_k_genomic": best_k + 17,
            "min_delta2_y_g2": round(min_d2_g2, 2),
            "p_min_delta2_y": float(f"{p_min_d2:.3e}"),
            "retention_ratio": round(retention, 4),
            "max_d3_y_g2": round(float(np.max(g2_d3)), 2),
            "max_d3_y_k_genomic": ks[int(np.argmax(g2_d3))] + 17,
            "pruned_by_s1": bool(is_pruned),
        }

    # Check non-significant marginal pairs for Unshielded Colliders (marginal null, conditional Delta2_Y > 0)!
    # Focus on pairs whose neighbors in `direct_pairs` share a common hub k
    direct_set = set(direct_pairs)
    def _has_dir(u, v):
        return (min(u, v), max(u, v)) in direct_set

    collider_candidates = []
    for k in range(19):
        nbrs = [u for u in range(19) if u != k and _has_dir(u, k)]
        for a_i in range(len(nbrs)):
            for b_i in range(a_i + 1, len(nbrs)):
                u, v = min(nbrs[a_i], nbrs[b_i]), max(nbrs[a_i], nbrs[b_i])
                if p_real[u, v] > 0.05:  # truly marginally null!
                    collider_candidates.append((u, v, k))

    detected_colliders = []
    if collider_candidates:
        c_tabs = np.stack([count_twosample_triplet(y_res, seqs[:, u], seqs[:, v], seqs[:, k]) for u, v, k in collider_candidates], axis=0)
        c_dec = twosample_pythagorean_decompose(c_tabs, tol=1e-13, max_iter=600, exact_facial_lp=False)
        alpha_col = 0.05 / len(collider_candidates)
        for idx_c, (u, v, k) in enumerate(collider_candidates):
            g2_d2 = float(2.0 * n_seq * c_dec["delta2_y"][idx_c])
            p_d2 = float(chi2.sf(g2_d2, df=9))
            if p_d2 <= alpha_col:
                detected_colliders.append({
                    "triplet_genomic": [u + 17, v + 17, k + 17],
                    "g2_uncond": round(float(g2_real[u, v]), 2),
                    "delta2_y_g2": round(g2_d2, 2),
                    "d3_y_g2": round(float(2.0 * n_seq * c_dec["d3_y"][idx_c]), 2),
                    "p_delta2_y": float(f"{p_d2:.3e}"),
                })

    # Deduplicate unordered triplets and calibrate top 15 by D_3^Y with exact Jeffreys conditional-binomial bootstrap!
    best_by_tri = {}
    for g3, g2d, tri, _ord in all_triplet_d3y:
        if tri not in best_by_tri or g3 > best_by_tri[tri]:
            best_by_tri[tri] = g3
    top_d3_tris = sorted(best_by_tri.items(), key=lambda kv: -kv[1])[:15]
    alpha_tri = 0.05 / 969.0  # C(19, 3) = 969 unordered triplets

    top_synergies_calibrated = []
    sig_d3_triplets = []
    for tri, g3_approx in top_d3_tris:
        i, j, k = tri
        tab = count_twosample_triplet(y_res, seqs[:, i], seqs[:, j], seqs[:, k])
        cal = calibrate_twosample_triplet(tab, n_boot=200, rng=rng, jeffreys_alpha=0.5)
        p_chi2_27 = float(chi2.sf(2.0 * n_seq * cal["d3_y"], df=27))
        sd = stratum_diagnostics(tab[0] + tab[1])
        is_sig = (p_chi2_27 <= alpha_tri) and (cal["p_d3_y"] <= 0.01)
        if is_sig:
            sig_d3_triplets.append(tri)
        top_synergies_calibrated.append({
            "triplet_genomic": [i + 17, j + 17, k + 17],
            "d3_y_g2": round(2.0 * n_seq * cal["d3_y"], 2),
            "delta2_y_g2": round(2.0 * n_seq * cal["delta2_y"], 2),
            "p_d3_y_chi2_27": float(f"{p_chi2_27:.3e}"),
            "p_d3_y_boot200": round(cal["p_d3_y"], 4),
            "pyth_res": cal["pyth_res"],
            "eff_stratum_n": sd["eff_stratum_n"],
            "kish_n_strata": sd["kish_n_strata"],
            "bonf_sig": bool(is_sig),
        })

    # 5. One-Sample Active-DPR Top-10% WEFT-Secant Check on Top 3-Body Triplets
    #    Descriptive top-10% (Berkson-caveated) check of K=2 mixture vs non-K2 3-body structure:
    #    3-body interaction or a hidden K=2 DPE/MTE subtype mixture!
    top10_mask = y >= np.quantile(y, 0.90)
    seqs_top10 = seqs[top10_mask]
    secant_results = []
    for item in top_synergies_calibrated[:5]:
        i, j, k = [p - 17 for p in item["triplet_genomic"]]
        tab10 = count_triplet_table(seqs_top10[:, i], seqs_top10[:, j], seqs_top10[:, k])
        dec10 = pythagorean_decompose(tab10, tol=1e-14, max_iter=1000)
        top10_d3_g2 = 2.0 * seqs_top10.shape[0] * float(dec10["d3"])
        p_top10_d3 = float(chi2.sf(top10_d3_g2, df=27))
        sec10 = calibrate_weft_secant(tab10, rank=2, n_boot=100, n_restarts_obs=20, n_restarts_boot=8, rng=rng)
        fit_qp10 = fit_ntf_kl(dec10["q_pair"], rank=2, n_restarts=20, max_iter=250, rng=rng)
        if p_top10_d3 > 0.05:
            verdict10 = "no_d3_signal_pairwise_rank_gt2" if sec10["p_secant"] <= 0.05 else "no_d3_signal"
        else:
            verdict10 = "d3_not_K2_mixture" if sec10["p_secant"] <= 0.05 else "explained_by_K2_mixture"
        secant_results.append({
            "triplet_genomic": item["triplet_genomic"],
            "berkson_caveat": "descriptive_only_top10_threshold_selected_ensemble",
            "top10_N": int(seqs_top10.shape[0]),
            "top10_d3_g2": round(top10_d3_g2, 2),
            "top10_d3_p_chi2_27": float(f"{p_top10_d3:.3e}"),
            "top10_delta2_g2": round(2.0 * seqs_top10.shape[0] * float(dec10["delta2"]), 2),
            "secant_ntf2_kl": round(sec10["ntf_kl_residual"], 6),
            "secant_ntf2_kl_qpair": round(float(fit_qp10["kl_residual"]), 6),
            "secant_p_value": round(sec10["p_secant"], 4),
            "secant_max_sigma3": round(sec10["max_sigma3"], 5),
            "verdict": verdict10,
        })

    # 6. DEV 5-fold CV R^2 Verification (Isotonic fit strictly in-fold; note pair/triplet lists here
    #    are selected on full DEV — strictly nested in-fold selection + tuned alpha + 17-contig 3-mer
    #    baselines are evaluated in scripts/v05_s2_s3_stress.py!).
    r2_base_ridge = eval_pair_set_cv_r2(base["x_base"], seqs, y, [])
    r2_direct_pairs = eval_pair_set_cv_r2(base["x_base"], seqs, y, direct_pairs)
    r2_all_sig_pairs = eval_pair_set_cv_r2(base["x_base"], seqs, y, sig_pairs)
    r2_direct_plus_d3 = eval_pair_set_cv_r2(base["x_base"], seqs, y, direct_pairs, sig_d3_triplets[:10])
    r2_all_171_pairs = eval_pair_set_cv_r2(
        base["x_base"], seqs, y, [(i, j) for i in range(19) for j in range(i + 1, 19)]
    )
    r2_all_171_plus_d3 = eval_pair_set_cv_r2(
        base["x_base"], seqs, y, [(i, j) for i in range(19) for j in range(i + 1, 19)], sig_d3_triplets[:10]
    )

    cv_r2 = {
        "comp_cubic_only": base["r2_comp_cubic"],
        "order1_plus_comp_lin": base["r2_order1_plus_comp_lin"],
        "order1_monotone_plus_comp": round(r2_base_ridge, 5),
        "plus_weft_skeleton_direct_pairs": round(r2_direct_pairs, 5),
        "delta_r2_direct_pairs": round(r2_direct_pairs - r2_base_ridge, 5),
        "plus_all_sig_pairs": round(r2_all_sig_pairs, 5),
        "plus_all_171_pairs": round(r2_all_171_pairs, 5),
        "plus_direct_pairs_and_top_d3_triplets": round(r2_direct_plus_d3, 5),
        "delta_r2_d3_above_direct_pairs": round(r2_direct_plus_d3 - r2_direct_pairs, 5),
        "plus_all_171_pairs_and_top_d3_triplets": round(r2_all_171_plus_d3, 5),
        "delta_r2_d3_above_all_171_pairs": round(r2_all_171_plus_d3 - r2_all_171_pairs, 5),
    }

    print(f"[De-hairballing Summary] max_pyth_res={max_pyth_res_2s:.2e}")
    print(f"  Marginal sig pairs: {len(sig_pairs)} -> Direct (|S|=1 surviving): {len(direct_pairs)}, Pruned: {len(pruned_pairs)}")
    print(f"  Unshielded colliders detected: {len(detected_colliders)} | Bonf-sig 3-body D3_Y triplets: {len(sig_d3_triplets)}")
    print(f"  Top 5 3-body D3_Y triplets:")
    for item in top_synergies_calibrated[:5]:
        print(f"    {item['triplet_genomic']}: D3_Y G2={item['d3_y_g2']}, Delta2_Y G2={item['delta2_y_g2']}, p_chi2={item['p_d3_y_chi2_27']}, boot_p={item['p_d3_y_boot200']}")
    print(f"  WEFT-Secant on Top-10% Active DPR:")
    for s in secant_results:
        print(f"    {s['triplet_genomic']}: top10 D3 G2={s['top10_d3_g2']}, NTF2_KL={s['secant_ntf2_kl']}, p_secant={s['secant_p_value']} -> {s['verdict']}")
    print(f"  5-fold DEV CV R^2: base={cv_r2['order1_monotone_plus_comp']} -> +direct({len(direct_pairs)})={cv_r2['plus_weft_skeleton_direct_pairs']} "
          f"(Delta={cv_r2['delta_r2_direct_pairs']:+.5f}) -> +top_D3({len(sig_d3_triplets[:10])})={cv_r2['plus_direct_pairs_and_top_d3_triplets']} "
          f"(Delta_D3={cv_r2['delta_r2_d3_above_direct_pairs']:+.5f})")

    elapsed = round(time.perf_counter() - t0, 2)
    out = {
        "target": "v0.3_T1_HARPE_DPR_DEV",
        "split": "DEV_ONLY (harpe_dpr_cell_dev.tsv SHA256 verified)",
        "n_seq": n_seq,
        "elapsed_seconds": elapsed,
        "oracle_fail_anti_mirage": {
            "naive_1sample_top10_mi_berkson_fake_pairs": n_fp_1s_top10_syn,
            "naive_1sample_top10_mi_max_g2": round(float(np.triu(g2_1s_top10_syn, 1).max()), 2),
            "monotone_residualized_null_fake_pairs": n_fp_res_syn,
            "monotone_residualized_max_g2": round(float(g2_res_syn.max()), 2),
            "raw_score_naive_linear_resid_fake_pairs": n_fp_lin_raw,
            "raw_score_naive_linear_resid_max_g2": round(float(g2_lin_raw.max()), 2),
            "raw_score_monotone_resid_fake_pairs": n_fp_mono_raw,
            "raw_score_monotone_resid_max_g2": round(float(g2_mono_raw.max()), 2),
        },
        "residual_pair_summary": {
            "n_sig_pairs": len(sig_pairs),
            "n_adjacent_sig": len(adj_sig),
            "n_longrange_sig": len(long_sig),
            "n_direct_surviving_s1": len(direct_pairs),
            "n_pruned_by_s1": len(pruned_pairs),
            "pruned_pairs_genomic": [[i + 17, j + 17] for i, j in pruned_pairs],
            "top15_pairs": [pair_conditioning[f"{i+17}_{j+17}"] for i, j in sig_pairs[:15]],
            "max_pyth_res_2x4x4x4": max_pyth_res_2s,
        },
        "detected_colliders": detected_colliders,
        "top15_d3_y_synergies": top_synergies_calibrated,
        "n_bonf_sig_d3_y": len(sig_d3_triplets),
        "top10_active_weft_secant": secant_results,
        "dev_5fold_cv_r2_fulldev_selected_fixed_alpha10": cv_r2,
        "dev_5fold_cv_r2": cv_r2,
    }
    out_path = Path(__file__).resolve().parent.parent / "results" / "v03_t1_harpe_dpr_dev.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved: {out_path} ({elapsed}s)")


if __name__ == "__main__":
    main()
