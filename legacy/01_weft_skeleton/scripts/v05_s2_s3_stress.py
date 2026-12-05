"""Track 01 (WEFT-Skeleton) AUDIT 1 Pass-2 Resolution: T01-S2 & T01-S3 Stress Tests
on Wong 2018 3-Loci (BRCA2, IKBKAP, SMN1 — DEV ONLY) and HARPE DPR (DEV N=121,930).

Directly addresses Claude Fable's [BLOCKING] steers T01-S2 and T01-S3:
  1. [T01-S2] Order-3 Anti-Mirage Null (Pairwise-Only Truth Through Nonlinear Links):
     - Fit Order-1 + ALL pairs (171 for HARPE, 21 for Wong) on DEV.
     - Simulate y from THAT pairwise-only predictor through:
         (a) Fitted Isotonic monotone link + replicate-matched heteroscedastic noise;
         (b) Saturating logistic link (bounded [0, max_PSI] for Wong; saturating score
             for HARPE) + replicate-matched heteroscedastic noise (using Wong *_stderr
             and HARPE |rep1 - rep2| empirical variance).
     - Run the IDENTICAL pipeline on BOTH synthetic pairwise-only nulls AND real DEV:
         (i)  Original additive-residualized `Y_res_add` -> Bonf-sig D_3^Y count
         (ii) Upgraded pairwise+monotone-residualized `Y_res_pair` -> Bonf-sig D_3^Y count!
     - Also runs a non-tautological Order-2 null (additive weights fitted on half-A of DEV,
       simulated + tested independently on half-B of DEV).
  2. [T01-S3] Trivial Higher-Order Baselines with Inner-CV-Tuned Ridge alpha for EVERY Arm:
     - Bit-exact Block-Schur Complement Cholesky inner-3-fold CV across
       ALPHA_GRID = [0.1, 1, 5, 20, 80, 300, 1000] with sparse CSR triplet matrices.
     - Processes ONE outer fold at a time (peak RAM < 1.2 GB) and explicitly shuffles
       `tr` inside each outer fold before inner 3-fold splitting (avoiding lexicographic
       sequence-order stratification!).
     - Evaluates BOTH:
         * Linear-link arms (O1 + all_pairs + triplets, tuned alpha) AND
         * Global-epistasis latent-scale arms: Isotonic(Ridge(O1 + all_pairs + triplets))
           vs Isotonic(Ridge(O1 + all_pairs)) (apples-to-apples monotone link wrapping 3-body terms!).

STRICT VAULT GUARDS (splits/SPLIT_PROTOCOL.md):
  - HARPE: first-line `if seq not in dev_seq_set: continue` (SHA256-verified DEV manifest).
  - Wong 2018: first-line `if bucket >= 50: continue` (`U->T` normalized, salt `weft_skeleton_wong2018_v1`).

Outputs:
  workspaces/01_weft_skeleton/results/v05_s2_s3_stress_dev.json
"""

from __future__ import annotations

import gc
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.sparse import csr_matrix, hstack as sp_hstack
from scipy.stats import chi2
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import KFold

from v03_t1_harpe_dpr import (
    REP1_GZ,
    REP2_GZ,
    composition_features,
    encode_seqs,
    load_dev_manifest,
    order1_onehot,
    parse_rep_dev_only,
    scan_all_pairs_2x4x4,
)
from v03_t2_human_5ss import BASE_LUT, VAR_IDX_7, VAR_LABELS_7, WONG_PSI, WONG_SALT
from weft_skeleton_v2 import (
    count_twosample_triplet,
    twosample_pythagorean_decompose,
)

ALPHA_GRID = np.array([0.1, 1.0, 5.0, 20.0, 80.0, 300.0, 1000.0], dtype=np.float64)


# ---------------------------------------------------------------------------
# Fast Memory-Safe Bit-Exact Block-Schur Complement Cholesky RidgeCV
# ---------------------------------------------------------------------------

def build_pair_features(seqs: np.ndarray, pairs: list[tuple[int, int]]) -> np.ndarray:
    n_seq = seqs.shape[0]
    out = np.zeros((n_seq, len(pairs) * 9), dtype=np.float32)
    for idx_p, (i, j) in enumerate(pairs):
        si, sj = seqs[:, i], seqs[:, j]
        col = idx_p * 9
        for a in range(3):
            ma = si == a
            for b in range(3):
                out[:, col] = (ma & (sj == b)).astype(np.float32)
                col += 1
    return out


def build_triplet_sparse(seqs: np.ndarray, triplets: list[tuple[int, int, int]]) -> csr_matrix:
    """Build exact 27-df drop-first triplet indicators as CSR matrix."""
    n_seq = seqs.shape[0]
    n_tri = len(triplets)
    if n_tri == 0:
        return csr_matrix((n_seq, 0), dtype=np.float64)
    rows_list = []
    cols_list = []
    row_arange = np.arange(n_seq, dtype=np.int32)
    for idx_t, (i, j, k) in enumerate(triplets):
        si, sj, sk = seqs[:, i], seqs[:, j], seqs[:, k]
        mask = (si < 3) & (sj < 3) & (sk < 3)
        r = row_arange[mask]
        c = idx_t * 27 + si[mask].astype(np.int32) * 9 + sj[mask].astype(np.int32) * 3 + sk[mask].astype(np.int32)
        rows_list.append(r)
        cols_list.append(c)
    rows = np.concatenate(rows_list)
    cols = np.concatenate(cols_list)
    data = np.ones(len(rows), dtype=np.float64)
    return csr_matrix((data, (rows, cols)), shape=(n_seq, n_tri * 27), dtype=np.float64)


def _chunked_xtx(x: np.ndarray, chunk: int = 16384) -> tuple[np.ndarray, np.ndarray]:
    n, p = x.shape
    xtx = np.zeros((p, p), dtype=np.float64)
    sx = np.zeros(p, dtype=np.float64)
    for lo in range(0, n, chunk):
        xb = np.asarray(x[lo : lo + chunk], dtype=np.float64)
        xtx += xb.T @ xb
        sx += xb.sum(axis=0)
    return xtx, sx


def _chunked_xty(x: np.ndarray, y: np.ndarray, chunk: int = 16384) -> np.ndarray:
    n, p = x.shape
    out = np.zeros(p, dtype=np.float64)
    for lo in range(0, n, chunk):
        out += np.asarray(x[lo : lo + chunk], dtype=np.float64).T @ y[lo : lo + chunk]
    return out


def _chunked_predict(x: np.ndarray, w: np.ndarray, bias: float, chunk: int = 32768) -> np.ndarray:
    n = x.shape[0]
    out = np.empty(n, dtype=np.float64)
    for lo in range(0, n, chunk):
        out[lo : lo + chunk] = np.asarray(x[lo : lo + chunk], dtype=np.float64) @ w + bias
    return out


def _dense_times_sparse_btz(x_dense: np.ndarray, z_sp: csr_matrix, chunk: int = 32768) -> np.ndarray:
    n, pb = x_dense.shape
    pz = z_sp.shape[1]
    out = np.zeros((pb + 1, pz), dtype=np.float64)
    for lo in range(0, n, chunk):
        hi = min(lo + chunk, n)
        zb = z_sp[lo:hi]
        xb = np.asarray(x_dense[lo:hi], dtype=np.float64)
        out[:pb, :] += (zb.T @ xb).T
    out[pb, :] = np.asarray(z_sp.sum(axis=0)).ravel()
    return out


class SchurFoldGram:
    """Single-fold bit-exact Block-Schur Cholesky RidgeCV.
    NOTE: Caller MUST pass randomly-ordered rows `x_tr` (not lexicographically sorted!) so
    contiguous 3-way subfolds are i.i.d.!
    """

    def __init__(self, x_tr: np.ndarray):
        self.x_tr = x_tr
        self.n_tr, self.p_b = x_tr.shape
        pb1 = self.p_b + 1
        f = self.n_tr // 3
        self.bounds = [(0, f), (f, 2 * f), (2 * f, self.n_tr)]

        sub_bb = []
        for lo, hi in self.bounds:
            g, s = _chunked_xtx(x_tr[lo:hi])
            m = np.zeros((pb1, pb1), dtype=np.float64)
            m[: self.p_b, : self.p_b] = g
            m[: self.p_b, self.p_b] = s
            m[self.p_b, : self.p_b] = s
            m[self.p_b, self.p_b] = float(hi - lo)
            sub_bb.append(m)
        tot_bb = sub_bb[0] + sub_bb[1] + sub_bb[2]

        idx_pen = np.arange(self.p_b)
        self.cf_sub: list[list[tuple[np.ndarray, bool]]] = []
        self.cf_full: list[tuple[np.ndarray, bool]] = []
        for alpha in ALPHA_GRID:
            row_cf = []
            for f_i in range(3):
                a_mat = tot_bb - sub_bb[f_i]
                a_mat[idx_pen, idx_pen] += float(alpha)
                a_mat[self.p_b, self.p_b] += 1e-8
                row_cf.append(cho_factor(a_mat, lower=True, check_finite=False))
            self.cf_sub.append(row_cf)
            a_full = tot_bb.copy()
            a_full[idx_pen, idx_pen] += float(alpha)
            a_full[self.p_b, self.p_b] += 1e-8
            self.cf_full.append(cho_factor(a_full, lower=True, check_finite=False))

    def _rhs_b(self, y_tr: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
        pb = self.p_b
        sub_rb = []
        for lo, hi in self.bounds:
            yb = y_tr[lo:hi]
            v = np.empty(pb + 1, dtype=np.float64)
            v[:pb] = _chunked_xty(self.x_tr[lo:hi], yb)
            v[pb] = float(yb.sum())
            sub_rb.append(v)
        tot_rb = sub_rb[0] + sub_rb[1] + sub_rb[2]
        return sub_rb, tot_rb

    def _schur_solve(
        self,
        cf_bb: tuple[np.ndarray, bool],
        rb: np.ndarray,
        gbz: np.ndarray | None,
        gzz: np.ndarray | None,
        rz: np.ndarray | None,
        alpha: float,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        u_b = cho_solve(cf_bb, rb, check_finite=False)
        if gbz is None or gzz is None or rz is None or gzz.shape[0] == 0:
            return u_b, None
        u_mat = cho_solve(cf_bb, gbz, check_finite=False)
        s_mat = gzz - gbz.T @ u_mat
        s_mat[np.arange(s_mat.shape[0]), np.arange(s_mat.shape[0])] += alpha
        s_mat = 0.5 * (s_mat + s_mat.T)
        cf_s = cho_factor(s_mat, lower=True, check_finite=False)
        w_z = cho_solve(cf_s, rz - gbz.T @ u_b, check_finite=False)
        w_b = u_b - u_mat @ w_z
        return w_b, w_z

    def fit_predict_sparse(
        self,
        y_tr: np.ndarray,
        x_va: np.ndarray,
        z_tr: csr_matrix | None = None,
        z_va: csr_matrix | None = None,
        apply_isotonic: bool = False,
    ) -> dict[str, object]:
        pb = self.p_b
        sub_rb, tot_rb = self._rhs_b(y_tr)
        has_z = (z_tr is not None) and (z_tr.shape[1] > 0)

        if has_z:
            sub_gbz, sub_gzz, sub_rz = [], [], []
            for lo, hi in self.bounds:
                zb = z_tr[lo:hi]
                sub_gbz.append(_dense_times_sparse_btz(self.x_tr[lo:hi], zb))
                sub_gzz.append((zb.T @ zb).toarray())
                sub_rz.append(np.asarray(zb.T @ y_tr[lo:hi]).ravel())
            tot_gbz = sub_gbz[0] + sub_gbz[1] + sub_gbz[2]
            tot_gzz = sub_gzz[0] + sub_gzz[1] + sub_gzz[2]
            tot_rz = sub_rz[0] + sub_rz[1] + sub_rz[2]
        else:
            sub_gbz = sub_gzz = sub_rz = [None, None, None]
            tot_gbz = tot_gzz = tot_rz = None

        best_a_idx = 0
        best_mse = float("inf")
        best_sub_ws = None
        for a_idx, alpha in enumerate(ALPHA_GRID):
            sq = 0.0
            sub_ws = []
            for f_i, (lo, hi) in enumerate(self.bounds):
                gbz = None if not has_z else (tot_gbz - sub_gbz[f_i])
                gzz = None if not has_z else (tot_gzz - sub_gzz[f_i])
                rz = None if not has_z else (tot_rz - sub_rz[f_i])
                wb, wz = self._schur_solve(self.cf_sub[a_idx][f_i], tot_rb - sub_rb[f_i], gbz, gzz, rz, float(alpha))
                sub_ws.append((wb, wz))
                pred = _chunked_predict(self.x_tr[lo:hi], wb[:pb], float(wb[pb]))
                if has_z and wz is not None:
                    pred += z_tr[lo:hi] @ wz
                diff = y_tr[lo:hi] - pred
                sq += float(diff @ diff)
            if sq < best_mse:
                best_mse = sq
                best_a_idx = a_idx
                best_sub_ws = sub_ws

        best_alpha = float(ALPHA_GRID[best_a_idx])
        wb_f, wz_f = self._schur_solve(self.cf_full[best_a_idx], tot_rb, tot_gbz, tot_gzz, tot_rz, best_alpha)
        lin_va = _chunked_predict(x_va, wb_f[:pb], float(wb_f[pb]))
        if has_z and wz_f is not None and z_va is not None:
            lin_va += z_va @ wz_f

        out: dict[str, object] = {"pred_lin_va": lin_va, "best_alpha": best_alpha}
        if apply_isotonic:
            lin_oof_tr = np.empty(self.n_tr, dtype=np.float64)
            mono_oof_tr = np.empty(self.n_tr, dtype=np.float64)
            for f_i, (lo, hi) in enumerate(self.bounds):
                wb, wz = best_sub_ws[f_i]
                p_va_sub = _chunked_predict(self.x_tr[lo:hi], wb[:pb], float(wb[pb]))
                if has_z and wz is not None:
                    p_va_sub += z_tr[lo:hi] @ wz
                lin_oof_tr[lo:hi] = p_va_sub
                tr_ps, tr_ys = [], []
                for fj, (lo2, hi2) in enumerate(self.bounds):
                    if fj != f_i:
                        p2 = _chunked_predict(self.x_tr[lo2:hi2], wb[:pb], float(wb[pb]))
                        if has_z and wz is not None:
                            p2 += z_tr[lo2:hi2] @ wz
                        tr_ps.append(p2)
                        tr_ys.append(y_tr[lo2:hi2])
                iso_sub = IsotonicRegression(out_of_bounds="clip").fit(np.concatenate(tr_ps), np.concatenate(tr_ys))
                mono_oof_tr[lo:hi] = iso_sub.predict(p_va_sub)

            iso_full = IsotonicRegression(out_of_bounds="clip").fit(lin_oof_tr, y_tr)
            out["pred_mono_va"] = iso_full.predict(lin_va)
            out["mono_oof_tr"] = mono_oof_tr
        return out


def fast_scan_d3y_all_triplets(
    y_bin: np.ndarray,
    seqs: np.ndarray,
    triplets: list[tuple[int, int, int]],
) -> np.ndarray:
    n_seq = seqs.shape[0]
    tabs = np.stack([count_twosample_triplet(y_bin, seqs[:, i], seqs[:, j], seqs[:, k]) for i, j, k in triplets], axis=0)
    dec = twosample_pythagorean_decompose(tabs, tol=1e-10, max_iter=250, exact_facial_lp=False)
    return 2.0 * float(n_seq) * dec["d3_y"]


def fit_saturating_logistic_link(eta: np.ndarray, y: np.ndarray, y_lo: float, y_hi: float) -> tuple[np.ndarray, dict]:
    span = max(y_hi - y_lo, 1e-6)
    eta_std = (eta - eta.mean()) / max(eta.std(), 1e-6)

    def _loss(params):
        a, b = params
        z = np.clip(a * eta_std + b, -30.0, 30.0)
        pred = y_lo + span / (1.0 + np.exp(-z))
        return float(np.mean((y - pred) ** 2))

    res = minimize(_loss, x0=np.array([1.5, 0.0]), method="Nelder-Mead")
    a_hat, b_hat = float(res.x[0]), float(res.x[1])
    z = np.clip(a_hat * eta_std + b_hat, -30.0, 30.0)
    pred = y_lo + span / (1.0 + np.exp(-z))
    return pred, {"a": round(a_hat, 4), "b": round(b_hat, 4), "y_lo": round(y_lo, 4), "y_hi": round(y_hi, 4)}


def r2_score(yt: np.ndarray, yp: np.ndarray) -> float:
    return 1.0 - float(np.sum((yt - yp) ** 2)) / float(np.sum((yt - yt.mean()) ** 2))


def shuffled_kfold_splits(n_seq: int, n_splits: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return 5-fold (tr, va) splits where `tr` is EXPLICITLY SHUFFLED (not ascending!)
    so contiguous inner-CV 3-fold slices are strictly i.i.d. even on lexicographically sorted files!
    """
    rng_s = np.random.default_rng(seed)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    out = []
    for tr, va in kf.split(np.arange(n_seq)):
        out.append((rng_s.permutation(tr), va))
    return out


# ---------------------------------------------------------------------------
# Part A: Wong 2018 3 Loci (BRCA2, IKBKAP, SMN1 — DEV ONLY)
# ---------------------------------------------------------------------------

def run_wong_s2_s3(seed: int = 502) -> dict:
    t0 = time.perf_counter()
    loci_cols = {"BRCA2": (1, 2), "IKBKAP": (3, 4), "SMN1": (5, 6)}
    data = {k: ([], [], []) for k in loci_cols}

    with WONG_PSI.open("r", encoding="utf-8") as fh:
        header = fh.readline()
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 7:
                continue
            ss = parts[0].strip().upper().replace("U", "T")
            # FIRST-LINE VAULT EXCLUSION GUARD: strictly DEV buckets 0..49 ONLY!
            bucket = int(hashlib.sha256(f"{WONG_SALT}:{ss}".encode("ascii")).hexdigest()[:8], 16) % 100
            if bucket >= 50:
                continue
            if len(ss) != 9 or ss[3:5] != "GT" or any(ch not in "ACGT" for ch in ss):
                continue
            for lname, (c_psi, c_se) in loci_cols.items():
                try:
                    v_psi = float(parts[c_psi])
                    v_se = float(parts[c_se])
                except ValueError:
                    continue
                if np.isfinite(v_psi):
                    se_clean = v_se if (np.isfinite(v_se) and v_se > 0.0) else np.nan
                    data[lname][0].append(ss)
                    data[lname][1].append(v_psi)
                    data[lname][2].append(se_clean)

    all_21_pairs = [(i, j) for i in range(7) for j in range(i + 1, 7)]
    all_35_tris = [(i, j, k) for i in range(7) for j in range(i + 1, 7) for k in range(j + 1, 7)]
    alpha_tri_35 = 0.05 / 35.0
    out_loci = {}

    for idx_l, lname in enumerate(["BRCA2", "IKBKAP", "SMN1"]):
        rng = np.random.default_rng(seed + idx_l * 17)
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
        gc = np.mean((s7 == 1) | (s7 == 2), axis=1) - 0.5
        gf = np.mean(s7 == 2, axis=1) - 0.25
        af = np.mean(s7 == 0, axis=1) - 0.25
        x_comp = np.column_stack([v ** p for v in (gc, gf, af) for p in (1, 2, 3)]).astype(np.float32)
        x_base = np.hstack([x_o1, x_comp])
        x_o1_pairs = np.hstack([x_base, build_pair_features(s7, all_21_pairs)])
        z_all35 = build_triplet_sparse(s7, all_35_tris)

        # Pairwise-only truth through (a) fitted Isotonic link and (b) PSI-bounded saturating logistic link
        # Shuffle full index before fitting SchurFoldGram so inner 3-fold CV is strictly i.i.d.!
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
        y_hi_psi = float(np.quantile(y, 0.995))
        mu_log, log_params = fit_saturating_logistic_link(eta_pair, y, y_lo=0.0, y_hi=y_hi_psi)
        het_sd_log = het_sd * (float(np.std(y - mu_log)) / max(float(np.std(res_pair)), 1e-6))
        y_null_log = np.clip(mu_log + rng.normal(0.0, het_sd_log), 0.0, float(np.max(y)))

        splits = shuffled_kfold_splits(n_seq, n_splits=5, seed=seed + idx_l * 17)
        targets = {"real_dev": y, "null_pairwise_isotonic": y_null_iso, "null_pairwise_logistic": y_null_log}
        rand_draws = [[all_35_tris[int(i)] for i in rng.choice(35, size=5, replace=False)] for _ in range(20)]
        z_rand_draws = [build_triplet_sparse(s7, ch) for ch in rand_draws]

        oofs = {
            tk: {
                k: np.zeros(n_seq, dtype=np.float64)
                for k in ["a_mono", "p_lin", "p_mono", "all35_lin", "all35_mono", "wa5_lin", "wa5_mono", "wp5_lin", "wp5_mono"]
            }
            for tk in targets
        }
        oof_rand_lin = [np.zeros(n_seq, dtype=np.float64) for _ in range(20)]
        oof_rand_mono = [np.zeros(n_seq, dtype=np.float64) for _ in range(20)]

        # Outer-fold-first loop: ONE SchurFoldGram in RAM at a time!
        for f_idx, (tr, va) in enumerate(splits):
            bg = SchurFoldGram(x_base[tr])
            pg = SchurFoldGram(x_o1_pairs[tr])
            for tk, y_t in targets.items():
                rb = bg.fit_predict_sparse(y_t[tr], x_base[va], apply_isotonic=True)
                oofs[tk]["a_mono"][va] = rb["pred_mono_va"]
                m_tr_a = rb["mono_oof_tr"]

                rp = pg.fit_predict_sparse(y_t[tr], x_o1_pairs[va], apply_isotonic=True)
                oofs[tk]["p_lin"][va] = rp["pred_lin_va"]
                oofs[tk]["p_mono"][va] = rp["pred_mono_va"]
                m_tr_p = rp["mono_oof_tr"]

                r35 = pg.fit_predict_sparse(y_t[tr], x_o1_pairs[va], z_all35[tr], z_all35[va], apply_isotonic=True)
                oofs[tk]["all35_lin"][va] = r35["pred_lin_va"]
                oofs[tk]["all35_mono"][va] = r35["pred_mono_va"]

                yb_tr_a = ((y_t[tr] - m_tr_a) > np.median(y_t[tr] - m_tr_a)).astype(np.int64)
                top5_a = [all_35_tris[int(i)] for i in np.argsort(fast_scan_d3y_all_triplets(yb_tr_a, s7[tr], all_35_tris))[::-1][:5]]
                za_tr, za_va = build_triplet_sparse(s7[tr], top5_a), build_triplet_sparse(s7[va], top5_a)
                rwa5 = pg.fit_predict_sparse(y_t[tr], x_o1_pairs[va], za_tr, za_va, apply_isotonic=True)
                oofs[tk]["wa5_lin"][va] = rwa5["pred_lin_va"]
                oofs[tk]["wa5_mono"][va] = rwa5["pred_mono_va"]

                yb_tr_p = ((y_t[tr] - m_tr_p) > np.median(y_t[tr] - m_tr_p)).astype(np.int64)
                top5_p = [all_35_tris[int(i)] for i in np.argsort(fast_scan_d3y_all_triplets(yb_tr_p, s7[tr], all_35_tris))[::-1][:5]]
                zp_tr, zp_va = build_triplet_sparse(s7[tr], top5_p), build_triplet_sparse(s7[va], top5_p)
                rwp5 = pg.fit_predict_sparse(y_t[tr], x_o1_pairs[va], zp_tr, zp_va, apply_isotonic=True)
                oofs[tk]["wp5_lin"][va] = rwp5["pred_lin_va"]
                oofs[tk]["wp5_mono"][va] = rwp5["pred_mono_va"]

                if tk == "real_dev":
                    for d_i, zr in enumerate(z_rand_draws):
                        rr = pg.fit_predict_sparse(y_t[tr], x_o1_pairs[va], zr[tr], zr[va], apply_isotonic=True)
                        oof_rand_lin[d_i][va] = rr["pred_lin_va"]
                        oof_rand_mono[d_i][va] = rr["pred_mono_va"]
            del bg, pg

        locus_out = {"n_gt_dev": n_seq, "logistic_link_params": log_params}
        for tk, y_t in targets.items():
            o = oofs[tk]
            yb_a = ((y_t - o["a_mono"]) > np.median(y_t - o["a_mono"])).astype(np.int64)
            yb_p = ((y_t - o["p_mono"]) > np.median(y_t - o["p_mono"])).astype(np.int64)
            g2_a35 = fast_scan_d3y_all_triplets(yb_a, s7, all_35_tris)
            g2_p35 = fast_scan_d3y_all_triplets(yb_p, s7, all_35_tris)

            r2_bm = r2_score(y_t, o["a_mono"])
            r2_pl, r2_pm = r2_score(y_t, o["p_lin"]), r2_score(y_t, o["p_mono"])
            r2_35l, r2_35m = r2_score(y_t, o["all35_lin"]), r2_score(y_t, o["all35_mono"])
            r2_wa5l, r2_wa5m = r2_score(y_t, o["wa5_lin"]), r2_score(y_t, o["wa5_mono"])
            r2_wp5l, r2_wp5m = r2_score(y_t, o["wp5_lin"]), r2_score(y_t, o["wp5_mono"])

            rand_ld = [r2_score(y_t, oof_rand_lin[d_i]) - r2_pl for d_i in range(20)] if tk == "real_dev" else []
            rand_md = [r2_score(y_t, oof_rand_mono[d_i]) - r2_pm for d_i in range(20)] if tk == "real_dev" else []

            top5_p_lbl = [
                {"triplet": [VAR_LABELS_7[all_35_tris[int(i)][0]], VAR_LABELS_7[all_35_tris[int(i)][1]], VAR_LABELS_7[all_35_tris[int(i)][2]]],
                 "g2_pair_res": round(float(g2_p35[int(i)]), 2),
                 "g2_add_res": round(float(g2_a35[int(i)]), 2)}
                for i in np.argsort(g2_p35)[::-1][:5]
            ]
            locus_out[tk] = {
                "n_bonf_sig_add_res": int(np.sum(chi2.sf(g2_a35, df=27) <= alpha_tri_35)),
                "max_g2_add_res": round(float(np.max(g2_a35)), 2),
                "n_bonf_sig_pair_res": int(np.sum(chi2.sf(g2_p35, df=27) <= alpha_tri_35)),
                "max_g2_pair_res": round(float(np.max(g2_p35)), 2),
                "top5_pair_res": top5_p_lbl,
                "nested_cv_r2_tuned_alpha": {
                    "base_O1_mono": round(r2_bm, 5),
                    "linear_scale": {
                        "all_21_pairs": round(r2_pl, 5),
                        "plus_all_35_triplets": round(r2_35l, 5),
                        "delta_all35": round(r2_35l - r2_pl, 5),
                        "plus_infold_weft_add5": round(r2_wa5l, 5),
                        "delta_weft_add5": round(r2_wa5l - r2_pl, 5),
                        "plus_infold_weft_pair5": round(r2_wp5l, 5),
                        "delta_weft_pair5": round(r2_wp5l - r2_pl, 5),
                        "random5_20draws_mean_delta": round(float(np.mean(rand_ld)), 5) if rand_ld else None,
                        "random5_20draws_max_delta": round(float(np.max(rand_ld)), 5) if rand_ld else None,
                    },
                    "monotone_link_scale": {
                        "all_21_pairs_mono": round(r2_pm, 5),
                        "plus_all_35_triplets_mono": round(r2_35m, 5),
                        "delta_all35_mono": round(r2_35m - r2_pm, 5),
                        "plus_infold_weft_add5_mono": round(r2_wa5m, 5),
                        "delta_weft_add5_mono": round(r2_wa5m - r2_pm, 5),
                        "plus_infold_weft_pair5_mono": round(r2_wp5m, 5),
                        "delta_weft_pair5_mono": round(r2_wp5m - r2_pm, 5),
                        "random5_20draws_mean_delta_mono": round(float(np.mean(rand_md)), 5) if rand_md else None,
                        "random5_20draws_max_delta_mono": round(float(np.max(rand_md)), 5) if rand_md else None,
                    },
                },
            }
        out_loci[lname] = locus_out
        print(f"  [Wong {lname} done ({time.perf_counter() - t0:.1f}s)]")
        for tk in ["real_dev", "null_pairwise_isotonic", "null_pairwise_logistic"]:
            d = locus_out[tk]
            ml = d["nested_cv_r2_tuned_alpha"]["monotone_link_scale"]
            ll = d["nested_cv_r2_tuned_alpha"]["linear_scale"]
            print(f"    {tk:22s}: Bonf(add)={d['n_bonf_sig_add_res']:2d} (max={d['max_g2_add_res']:5.1f}), "
                  f"Bonf(pair)={d['n_bonf_sig_pair_res']:2d} (max={d['max_g2_pair_res']:5.1f}) | "
                  f"MONO: 21={ml['all_21_pairs_mono']:.5f}, +35={ml['delta_all35_mono']:+.5f}, +Wp5={ml['delta_weft_pair5_mono']:+.5f}, rand5={ml['random5_20draws_mean_delta_mono']} | "
                  f"LIN: 21={ll['all_21_pairs']:.5f}, +35={ll['delta_all35']:+.5f}, +Wp5={ll['delta_weft_pair5']:+.5f}")

    return {"elapsed_seconds": round(time.perf_counter() - t0, 2), "loci": out_loci}


# ---------------------------------------------------------------------------
# Part B: HARPE DPR (DEV N = 121,930) — Single-Fold-At-A-Time (< 1.2 GB RAM!)
# ---------------------------------------------------------------------------

def run_harpe_s2_s3(seed: int = 501) -> dict:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    dev_set = load_dev_manifest()
    rep1 = parse_rep_dev_only(REP1_GZ, dev_set)
    rep2 = parse_rep_dev_only(REP2_GZ, dev_set)
    common = sorted(set(rep1.keys()) & set(rep2.keys()))
    seqs = encode_seqs(common)
    y1 = np.array([np.log2(rep1[s][1] + 1.0) for s in common], dtype=np.float64)
    y2 = np.array([np.log2(rep2[s][1] + 1.0) for s in common], dtype=np.float64)
    y = 0.5 * (y1 + y2)
    emp_rep_sd = np.abs(y1 - y2) / 2.0
    n_seq = seqs.shape[0]

    x_base = np.hstack([order1_onehot(seqs), composition_features(seqs)]).astype(np.float32)
    all_171_pairs = [(i, j) for i in range(19) for j in range(i + 1, 19)]
    x_o1_pairs = np.hstack([x_base, build_pair_features(seqs, all_171_pairs)])

    all_969_tris = [(i, j, k) for i in range(19) for j in range(i + 1, 19) for k in range(j + 1, 19)]
    contig_17_tris = [(i, i + 1, i + 2) for i in range(17)]
    z_contig17 = build_triplet_sparse(seqs, contig_17_tris)
    alpha_tri_969 = 0.05 / 969.0

    # 1. Non-tautological Independent-Half Order-2 Null (fit on h1, simulate + test strictly on h2)
    perm_idx = rng.permutation(n_seq)
    h1, h2 = perm_idx[: n_seq // 2], perm_idx[n_seq // 2 :]
    g_h1 = SchurFoldGram(x_base[h1])
    r_h1 = g_h1.fit_predict_sparse(y[h1], x_base[h2], apply_isotonic=True)
    res_sd_h1 = float(np.std(y[h1] - r_h1["mono_oof_tr"]))
    y_h2_null = r_h1["pred_mono_va"] + rng.normal(0.0, res_sd_h1, size=len(h2))
    del g_h1

    oof_h2 = np.zeros(len(h2), dtype=np.float64)
    for tr_h2, va_h2 in shuffled_kfold_splits(len(h2), n_splits=5, seed=seed):
        oof_h2[va_h2] = SchurFoldGram(x_base[h2[tr_h2]]).fit_predict_sparse(
            y_h2_null[tr_h2], x_base[h2[va_h2]], apply_isotonic=True
        )["pred_mono_va"]
    y_res_h2 = ((y_h2_null - oof_h2) > np.median(y_h2_null - oof_h2)).astype(np.int64)
    g2_h2, p_h2 = scan_all_pairs_2x4x4(y_res_h2, seqs[h2])
    n_fp_o2_indep = int(np.sum(np.triu(p_h2 <= (0.05 / 171.0), k=1)))
    print(f"  [HARPE indep-half O2 null ({time.perf_counter() - t0:.1f}s)] {n_fp_o2_indep}/171 fake pairs (max G2={float(np.max(g2_h2)):.2f})")

    # 2. Fit pairwise-only truth through (a) Isotonic and (b) saturating logistic links (then free full_pg!)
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
    y_null_logistic = mu_log + rng.normal(0.0, het_sd_log)
    print(f"  [HARPE pairwise-only null truths built ({time.perf_counter() - t0:.1f}s)]")

    # 3. Outer-fold-first 5-fold nested CV across real + 2 pairwise nulls + 20 random-10 draws!
    splits = shuffled_kfold_splits(n_seq, n_splits=5, seed=seed)
    targets = {
        "real_dev": y,
        "null_pairwise_isotonic": y_null_iso,
        "null_pairwise_logistic": y_null_logistic,
    }
    rand_draws = [[all_969_tris[int(i)] for i in rng.choice(len(all_969_tris), size=10, replace=False)] for _ in range(20)]
    z_rand_draws = [build_triplet_sparse(seqs, ch) for ch in rand_draws]

    arm_keys = [
        "a_mono", "p_lin", "p_mono",
        "c17_lin", "c17_mono",
        "wa10_lin", "wa10_mono",
        "wp10_lin", "wp10_mono",
        "wp17_lin", "wp17_mono",
        "c17nc10_lin", "c17nc10_mono",
    ]
    oofs = {tk: {k: np.zeros(n_seq, dtype=np.float64) for k in arm_keys} for tk in targets}
    oof_rand_lin = [np.zeros(n_seq, dtype=np.float64) for _ in range(20)]
    oof_rand_mono = [np.zeros(n_seq, dtype=np.float64) for _ in range(20)]
    alphas_log = {tk: {k: [] for k in ["all171", "contig17", "weft_pair10", "weft_pair17", "c17_nc10"]} for tk in targets}
    infold_pair10_f0 = {tk: [] for tk in targets}

    for f_idx, (tr, va) in enumerate(splits):
        t_f = time.perf_counter()
        bg = SchurFoldGram(x_base[tr])
        pg = SchurFoldGram(x_o1_pairs[tr])
        for tk, y_target in targets.items():
            rb = bg.fit_predict_sparse(y_target[tr], x_base[va], apply_isotonic=True)
            oofs[tk]["a_mono"][va] = rb["pred_mono_va"]
            m_tr_a = rb["mono_oof_tr"]

            rp = pg.fit_predict_sparse(y_target[tr], x_o1_pairs[va], apply_isotonic=True)
            oofs[tk]["p_lin"][va] = rp["pred_lin_va"]
            oofs[tk]["p_mono"][va] = rp["pred_mono_va"]
            m_tr_p = rp["mono_oof_tr"]
            alphas_log[tk]["all171"].append(rp["best_alpha"])

            rc17 = pg.fit_predict_sparse(y_target[tr], x_o1_pairs[va], z_contig17[tr], z_contig17[va], apply_isotonic=True)
            oofs[tk]["c17_lin"][va], oofs[tk]["c17_mono"][va] = rc17["pred_lin_va"], rc17["pred_mono_va"]
            alphas_log[tk]["contig17"].append(rc17["best_alpha"])

            yb_tr_a = ((y_target[tr] - m_tr_a) > np.median(y_target[tr] - m_tr_a)).astype(np.int64)
            top10_a = [all_969_tris[int(i)] for i in np.argsort(fast_scan_d3y_all_triplets(yb_tr_a, seqs[tr], all_969_tris))[::-1][:10]]
            za_tr, za_va = build_triplet_sparse(seqs[tr], top10_a), build_triplet_sparse(seqs[va], top10_a)
            rwa10 = pg.fit_predict_sparse(y_target[tr], x_o1_pairs[va], za_tr, za_va, apply_isotonic=True)
            oofs[tk]["wa10_lin"][va], oofs[tk]["wa10_mono"][va] = rwa10["pred_lin_va"], rwa10["pred_mono_va"]

            yb_tr_p = ((y_target[tr] - m_tr_p) > np.median(y_target[tr] - m_tr_p)).astype(np.int64)
            ord_p = np.argsort(fast_scan_d3y_all_triplets(yb_tr_p, seqs[tr], all_969_tris))[::-1]
            top10_p = [all_969_tris[int(i)] for i in ord_p[:10]]
            top17_p = [all_969_tris[int(i)] for i in ord_p[:17]]
            if f_idx == 0:
                infold_pair10_f0[tk] = [[t[0] + 17, t[1] + 17, t[2] + 17] for t in top10_p]

            zp10_tr, zp10_va = build_triplet_sparse(seqs[tr], top10_p), build_triplet_sparse(seqs[va], top10_p)
            rwp10 = pg.fit_predict_sparse(y_target[tr], x_o1_pairs[va], zp10_tr, zp10_va, apply_isotonic=True)
            oofs[tk]["wp10_lin"][va], oofs[tk]["wp10_mono"][va] = rwp10["pred_lin_va"], rwp10["pred_mono_va"]
            alphas_log[tk]["weft_pair10"].append(rwp10["best_alpha"])

            zp17_tr, zp17_va = build_triplet_sparse(seqs[tr], top17_p), build_triplet_sparse(seqs[va], top17_p)
            rwp17 = pg.fit_predict_sparse(y_target[tr], x_o1_pairs[va], zp17_tr, zp17_va, apply_isotonic=True)
            oofs[tk]["wp17_lin"][va], oofs[tk]["wp17_mono"][va] = rwp17["pred_lin_va"], rwp17["pred_mono_va"]
            alphas_log[tk]["weft_pair17"].append(rwp17["best_alpha"])

            nc_idx = [
                int(i) for i in ord_p
                if not (all_969_tris[int(i)][1] == all_969_tris[int(i)][0] + 1 and all_969_tris[int(i)][2] == all_969_tris[int(i)][1] + 1)
            ][:10]
            top10_nc = [all_969_tris[i] for i in nc_idx]
            znc_tr = sp_hstack([z_contig17[tr], build_triplet_sparse(seqs[tr], top10_nc)], format="csr")
            znc_va = sp_hstack([z_contig17[va], build_triplet_sparse(seqs[va], top10_nc)], format="csr")
            rc17nc = pg.fit_predict_sparse(y_target[tr], x_o1_pairs[va], znc_tr, znc_va, apply_isotonic=True)
            oofs[tk]["c17nc10_lin"][va], oofs[tk]["c17nc10_mono"][va] = rc17nc["pred_lin_va"], rc17nc["pred_mono_va"]
            alphas_log[tk]["c17_nc10"].append(rc17nc["best_alpha"])

            if tk == "real_dev":
                for d_i, zr in enumerate(z_rand_draws):
                    rr = pg.fit_predict_sparse(y_target[tr], x_o1_pairs[va], zr[tr], zr[va], apply_isotonic=True)
                    oof_rand_lin[d_i][va], oof_rand_mono[d_i][va] = rr["pred_lin_va"], rr["pred_mono_va"]
        del bg, pg
        gc.collect()
        print(f"  [HARPE fold {f_idx + 1}/5 done ({time.perf_counter() - t_f:.1f}s)]")

    out_harpe = {
        "n_seq": n_seq,
        "independent_half_o2_null": {
            "n_test_half": len(h2),
            "n_bonf_fake_pairs": n_fp_o2_indep,
            "max_g2": round(float(np.max(g2_h2)), 2),
        },
        "logistic_link_params": log_params,
    }
    for tk, y_target in targets.items():
        o = oofs[tk]
        yb_a = ((y_target - o["a_mono"]) > np.median(y_target - o["a_mono"])).astype(np.int64)
        yb_p = ((y_target - o["p_mono"]) > np.median(y_target - o["p_mono"])).astype(np.int64)
        g2_a969 = fast_scan_d3y_all_triplets(yb_a, seqs, all_969_tris)
        g2_p969 = fast_scan_d3y_all_triplets(yb_p, seqs, all_969_tris)
        p_a969 = chi2.sf(g2_a969, df=27)
        p_p969 = chi2.sf(g2_p969, df=27)

        sig_p_idx = np.where(p_p969 <= alpha_tri_969)[0]
        sig_p_tris = [all_969_tris[int(idx)] for idx in sig_p_idx[np.argsort(g2_p969[sig_p_idx])[::-1]]]
        n_sig_c = sum(1 for t in sig_p_tris if t[1] == t[0] + 1 and t[2] == t[1] + 1)
        n_sig_nc = len(sig_p_tris) - n_sig_c
        top_nc = [
            {"triplet_genomic": [t[0] + 17, t[1] + 17, t[2] + 17],
             "d3_y_pair_res_g2": round(float(g2_p969[all_969_tris.index(t)]), 2)}
            for t in sig_p_tris if not (t[1] == t[0] + 1 and t[2] == t[1] + 1)
        ][:10]

        r2_bm = r2_score(y_target, o["a_mono"])
        r2_pl, r2_pm = r2_score(y_target, o["p_lin"]), r2_score(y_target, o["p_mono"])
        r2_c17l, r2_c17m = r2_score(y_target, o["c17_lin"]), r2_score(y_target, o["c17_mono"])
        r2_wa10l, r2_wa10m = r2_score(y_target, o["wa10_lin"]), r2_score(y_target, o["wa10_mono"])
        r2_wp10l, r2_wp10m = r2_score(y_target, o["wp10_lin"]), r2_score(y_target, o["wp10_mono"])
        r2_wp17l, r2_wp17m = r2_score(y_target, o["wp17_lin"]), r2_score(y_target, o["wp17_mono"])
        r2_nc_l, r2_nc_m = r2_score(y_target, o["c17nc10_lin"]), r2_score(y_target, o["c17nc10_mono"])

        rand_ld = [r2_score(y_target, oof_rand_lin[d_i]) - r2_pl for d_i in range(20)] if tk == "real_dev" else []
        rand_md = [r2_score(y_target, oof_rand_mono[d_i]) - r2_pm for d_i in range(20)] if tk == "real_dev" else []

        ev = {
            "d3_scan_all969": {
                "n_bonf_sig_additive_res": int(np.sum(p_a969 <= alpha_tri_969)),
                "max_g2_additive_res": round(float(np.max(g2_a969)), 2),
                "n_bonf_sig_pairwise_res": int(np.sum(p_p969 <= alpha_tri_969)),
                "max_g2_pairwise_res": round(float(np.max(g2_p969)), 2),
                "n_sig_contiguous_pair_res": n_sig_c,
                "n_sig_noncontiguous_pair_res": n_sig_nc,
                "top10_sig_noncontiguous_pair_res": top_nc,
                "top10_pair_res": [
                    {"triplet_genomic": [all_969_tris[int(i)][0] + 17, all_969_tris[int(i)][1] + 17, all_969_tris[int(i)][2] + 17],
                     "g2": round(float(g2_p969[int(i)]), 2)}
                    for i in np.argsort(g2_p969)[::-1][:10]
                ],
            },
            "nested_cv_r2_tuned_alpha": {
                "base_O1_mono": round(r2_bm, 5),
                "linear_scale": {
                    "all_171_pairs": round(r2_pl, 5),
                    "plus_17_contiguous_3mers": round(r2_c17l, 5),
                    "delta_17_contig": round(r2_c17l - r2_pl, 5),
                    "plus_infold_weft_add10": round(r2_wa10l, 5),
                    "delta_weft_add10": round(r2_wa10l - r2_pl, 5),
                    "plus_infold_weft_pair10": round(r2_wp10l, 5),
                    "delta_weft_pair10": round(r2_wp10l - r2_pl, 5),
                    "plus_infold_weft_pair17": round(r2_wp17l, 5),
                    "delta_weft_pair17": round(r2_wp17l - r2_pl, 5),
                    "plus_17_contig_and_top10_noncontig": round(r2_nc_l, 5),
                    "delta_noncontig10_above_17_contig": round(r2_nc_l - r2_c17l, 5),
                    "random10_20draws_mean_delta": round(float(np.mean(rand_ld)), 5) if rand_ld else None,
                    "random10_20draws_max_delta": round(float(np.max(rand_ld)), 5) if rand_ld else None,
                },
                "monotone_link_scale": {
                    "all_171_pairs_mono": round(r2_pm, 5),
                    "plus_17_contiguous_3mers_mono": round(r2_c17m, 5),
                    "delta_17_contig_mono": round(r2_c17m - r2_pm, 5),
                    "plus_infold_weft_add10_mono": round(r2_wa10m, 5),
                    "delta_weft_add10_mono": round(r2_wa10m - r2_pm, 5),
                    "plus_infold_weft_pair10_mono": round(r2_wp10m, 5),
                    "delta_weft_pair10_mono": round(r2_wp10m - r2_pm, 5),
                    "plus_infold_weft_pair17_mono": round(r2_wp17m, 5),
                    "delta_weft_pair17_mono": round(r2_wp17m - r2_pm, 5),
                    "plus_17_contig_and_top10_noncontig_mono": round(r2_nc_m, 5),
                    "delta_noncontig10_above_17_contig_mono": round(r2_nc_m - r2_c17m, 5),
                    "random10_20draws_mean_delta_mono": round(float(np.mean(rand_md)), 5) if rand_md else None,
                    "random10_20draws_max_delta_mono": round(float(np.max(rand_md)), 5) if rand_md else None,
                },
            },
            "tuned_alphas": alphas_log[tk],
            "infold_pair10_fold0": infold_pair10_f0[tk],
        }
        out_harpe[tk] = ev
        sc = ev["d3_scan_all969"]
        ml = ev["nested_cv_r2_tuned_alpha"]["monotone_link_scale"]
        ll = ev["nested_cv_r2_tuned_alpha"]["linear_scale"]
        print(f"  [HARPE {tk:22s}] Bonf(add)={sc['n_bonf_sig_additive_res']:2d} (max={sc['max_g2_additive_res']:6.1f}), "
              f"Bonf(pair)={sc['n_bonf_sig_pairwise_res']:2d} (max={sc['max_g2_pairwise_res']:6.1f}, c={n_sig_c}, nc={n_sig_nc})")
        print(f"    MONO: 171={ml['all_171_pairs_mono']:.5f} | +17c={ml['delta_17_contig_mono']:+.5f} "
              f"| +Wp10={ml['delta_weft_pair10_mono']:+.5f} | +Wp17={ml['delta_weft_pair17_mono']:+.5f} "
              f"| +17c+10nc(over 17c)={ml['delta_noncontig10_above_17_contig_mono']:+.5f} | rand10={ml['random10_20draws_mean_delta_mono']}")
        print(f"    LIN : 171={ll['all_171_pairs']:.5f} | +17c={ll['delta_17_contig']:+.5f} "
              f"| +Wp10={ll['delta_weft_pair10']:+.5f} | +Wp17={ll['delta_weft_pair17']:+.5f} "
              f"| +17c+10nc(over 17c)={ll['delta_noncontig10_above_17_contig']:+.5f} | rand10={ll['random10_20draws_mean_delta']}")

    out_harpe["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
    return out_harpe


def main() -> None:
    t0 = time.perf_counter()
    print("=== AUDIT 1 Pass-2 Stress Tests: T01-S2 (Order-3 Anti-Mirage) & T01-S3 (3-mer / All-Triplet Baselines) ===")
    print("\n--- Part A: Wong 2018 3-Loci (DEV Only) ---")
    wong = run_wong_s2_s3(seed=502)
    print("\n--- Part B: HARPE DPR (DEV N=121,930) ---")
    harpe = run_harpe_s2_s3(seed=501)

    out = {
        "version": "v0.5_s2_s3_stress",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "wong2018_3loci_dev": wong,
        "harpe_dpr_dev": harpe,
    }
    out_path = Path(__file__).resolve().parent.parent / "results" / "v05_s2_s3_stress_dev.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved: {out_path} ({out['elapsed_seconds']}s)")


if __name__ == "__main__":
    main()
