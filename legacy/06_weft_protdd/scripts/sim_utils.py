#!/usr/bin/env python3
"""Self-contained Monotone I-Spline SIM & Sandwich Wald Utilities for WEFT-ProtDD (Track 06).

Snapshotted from workspaces/04_weft_scalefree/scripts/scalefree_engine.py (post-review
commit b0ab040) per AGENTS.md §1 so Chat 6 (`06_weft_protdd`) is 100% decoupled from
concurrent refactors in Chat 5 (`04_weft_scalefree`).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import scipy
import scipy.linalg
import scipy.stats
from scipy.optimize import nnls


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    """Exact two-sided Clopper-Pearson (1 - alpha) binomial confidence interval."""
    if n <= 0:
        return (0.0, 1.0)
    lo = 0.0 if k <= 0 else float(scipy.stats.beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k >= n else float(scipy.stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return (round(lo, 4), round(hi, 4))


def rate_with_ci(k: int, n: int, alpha: float = 0.05) -> Dict:
    """Return rate k/n alongside exact counts and Clopper-Pearson 95% CI."""
    lo, hi = clopper_pearson_ci(int(k), int(n), alpha=alpha)
    return {"k": int(k), "n": int(n), "rate": round(float(k) / max(int(n), 1), 4), "ci95": [lo, hi]}


def get_run_metadata(script_name: str, extra_config: Dict | None = None) -> Dict:
    """Return git commit SHA, Python/library versions, and explicit config for provenance (T06-S3/S28)."""
    repo_root = Path(__file__).resolve().parents[3]
    try:
        sha = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "-C", str(repo_root), "status", "--porcelain", "--", "workspaces/06_weft_protdd/scripts/"],
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
        )
    except Exception:
        sha, dirty = "unknown", True
    meta = {
        "script": script_name,
        "git_sha": sha,
        "scripts_dirty": dirty,
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
    }
    if extra_config is not None:
        meta["config"] = extra_config
    return meta


def fast_qr_orth(A: np.ndarray, rcond: float = 1e-8) -> np.ndarray:
    """Rank-revealing QR orthonormal basis without forming A^T A (scale-invariant relative guard; T06-S56)."""
    if A.ndim != 2 or A.shape[1] == 0:
        return np.zeros((A.shape[0], 0), dtype=np.float64)
    if float(np.max(np.abs(A))) == 0.0:
        return np.zeros((A.shape[0], 0), dtype=np.float64)
    Q, R, _ = scipy.linalg.qr(A, mode="economic", pivoting=True)
    diag = np.abs(np.diag(R))
    if len(diag) == 0 or float(diag[0]) == 0.0:
        return np.zeros((A.shape[0], 0), dtype=np.float64)
    rk = int(np.sum(diag > rcond * float(diag[0])))
    return Q[:, :rk]


def make_cv_folds(N: int, n_folds: int = 5, seed: int = 0) -> np.ndarray:
    """Deterministic shared K-fold partition matching all CV routines."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(N)
    fold_id = np.empty(N, dtype=np.int32)
    for k in range(n_folds):
        fold_id[perm[k::n_folds]] = k
    return fold_id


def per_fold_r2(y: np.ndarray, yhat_oof: np.ndarray, fold_id: np.ndarray, n_folds: int = 5) -> list:
    """Return per-fold OOF R^2 list on shared fold partition."""
    out = []
    for k in range(n_folds):
        va = fold_id == k
        yk = y[va]
        den = float(np.sum((yk - yk.mean()) ** 2))
        r2k = float(1.0 - np.sum((yk - yhat_oof[va]) ** 2) / max(den, 1e-12))
        out.append(round(r2k, 5))
    return out


def paired_fold_r2_diff(
    y: np.ndarray,
    yhat_a: np.ndarray,
    yhat_b: np.ndarray,
    fold_id: np.ndarray,
    n_folds: int = 5,
) -> Dict:
    """Compute paired fold-level Delta-R^2 = R^2(a) - R^2(b), paired SE, and paired t(K-1)."""
    r2a = np.array(per_fold_r2(y, yhat_a, fold_id, n_folds), dtype=np.float64)
    r2b = np.array(per_fold_r2(y, yhat_b, fold_id, n_folds), dtype=np.float64)
    diffs = r2a - r2b
    mean_d = float(np.mean(diffs))
    se_d = float(np.std(diffs, ddof=1) / np.sqrt(n_folds)) if n_folds > 1 else 0.0
    t_stat = float(mean_d / se_d) if se_d > 1e-12 else 0.0
    p_two = float(2.0 * scipy.stats.t.sf(abs(t_stat), df=max(n_folds - 1, 1))) if se_d > 1e-12 else 1.0
    pooled_a = float(1.0 - np.sum((y - yhat_a) ** 2) / np.sum((y - y.mean()) ** 2))
    pooled_b = float(1.0 - np.sum((y - yhat_b) ** 2) / np.sum((y - y.mean()) ** 2))
    return {
        "pooled_delta_r2": round(pooled_a - pooled_b, 5),
        "fold_mean_delta_r2": round(mean_d, 5),
        "paired_se": round(se_d, 5),
        "paired_t_fold_stability": round(t_stat, 2),
        "paired_p_fold_two_sided": float(f"{p_two:.3e}"),
        "n_folds_positive": int(np.sum(diffs > 0)),
        "min_fold_delta": round(float(np.min(diffs)), 5),
        "fold_deltas": [round(float(x), 5) for x in diffs],
        "per_obs_paired_se_test": per_obs_paired_se_test(y, yhat_a, yhat_b),
    }


def per_obs_paired_se_test(y: np.ndarray, yhat_a: np.ndarray, yhat_b: np.ndarray) -> Dict:
    """Paired per-observation squared-error test on disjoint OOF residuals: d_i = (y_i - b_i)^2 - (y_i - a_i)^2 > 0
    means model A has strictly lower squared error than model B (T06-S54).
    """
    d_sq = (y - yhat_b) ** 2 - (y - yhat_a) ** 2
    n = len(d_sq)
    mean_d = float(np.mean(d_sq))
    se_d = float(np.std(d_sq, ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    z_stat = float(mean_d / se_d) if se_d > 1e-15 else 0.0
    p_two = float(2.0 * scipy.stats.norm.sf(abs(z_stat))) if se_d > 1e-15 else 1.0
    var_y = float(np.var(y))
    return {
        "n_obs": int(n),
        "mean_mse_reduction": float(f"{mean_d:.4e}"),
        "delta_r2_equiv": round(mean_d / max(var_y, 1e-12), 5),
        "z_stat": round(z_stat, 2),
        "p_two_sided": float(f"{p_two:.3e}"),
    }


def compute_wald_mde80(se_vec: np.ndarray, n_tests: int, alpha: float = 0.05) -> Dict:
    """Compute median & IQR minimum detectable effect at 80% power under FWER Bonferroni alpha/n_tests (T06-S15)."""
    se = np.asarray(se_vec, dtype=np.float64)
    se = se[np.isfinite(se) & (se > 0)]
    if len(se) == 0:
        return {"n_tests": int(n_tests), "z_crit": 0.0, "mde80_median": float("nan"), "mde80_iqr": [float("nan"), float("nan")]}
    z_a = float(scipy.stats.norm.ppf(1.0 - alpha / (2.0 * max(int(n_tests), 1))))
    z_b = float(scipy.stats.norm.ppf(0.80))
    mde = (z_a + z_b) * se
    return {
        "n_tests": int(n_tests),
        "z_crit_bonf": round(z_a, 3),
        "mde80_median": round(float(np.median(mde)), 5),
        "mde80_iqr": [round(float(np.quantile(mde, 0.25)), 5), round(float(np.quantile(mde, 0.75)), 5)],
    }


def eval_ispline_basis(x: np.ndarray, knots: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate C^1 piecewise-quadratic I-splines I_k(x) and exact derivatives M_k(x) >= 0."""
    x = np.asarray(x, dtype=np.float64)
    t = np.asarray(knots, dtype=np.float64)
    n = len(x)
    K = len(t)
    assert K >= 3 and np.all(np.diff(t) > 0), "Need >= 3 strictly increasing knots"

    I_mat = np.zeros((n, K), dtype=np.float64)
    M_mat = np.zeros((n, K), dtype=np.float64)

    h0 = t[1] - t[0]
    slope0 = 2.0 / h0
    m_lo = x < t[0]
    m_mid = (x >= t[0]) & (x < t[1])
    m_hi = x >= t[1]
    I_mat[m_lo, 0] = (x[m_lo] - t[0]) * slope0
    M_mat[m_lo, 0] = slope0
    u = (t[1] - x[m_mid]) / h0
    I_mat[m_mid, 0] = 1.0 - u * u
    M_mat[m_mid, 0] = slope0 * u
    I_mat[m_hi, 0] = 1.0
    M_mat[m_hi, 0] = 0.0

    for k in range(1, K - 1):
        a, b, c = t[k - 1], t[k], t[k + 1]
        span = c - a
        hl = b - a
        hr = c - b
        ml = (x > a) & (x <= b)
        mr = (x > b) & (x < c)
        mge = x >= c
        if np.any(ml):
            dx = x[ml] - a
            I_mat[ml, k] = (dx * dx) / (span * hl)
            M_mat[ml, k] = (2.0 * dx) / (span * hl)
        if np.any(mr):
            dx = c - x[mr]
            I_mat[mr, k] = 1.0 - (dx * dx) / (span * hr)
            M_mat[mr, k] = (2.0 * dx) / (span * hr)
        I_mat[mge, k] = 1.0

    h1 = t[-1] - t[-2]
    slope1 = 2.0 / h1
    m_mid = (x > t[-2]) & (x <= t[-1])
    m_hi = x > t[-1]
    u = (x[m_mid] - t[-2]) / h1
    I_mat[m_mid, K - 1] = u * u
    M_mat[m_mid, K - 1] = slope1 * u
    I_mat[m_hi, K - 1] = 1.0 + (x[m_hi] - t[-1]) * slope1
    M_mat[m_hi, K - 1] = slope1

    return I_mat, M_mat


def eval_hinge_basis(x: np.ndarray, knots: np.ndarray) -> np.ndarray:
    """Piecewise-linear monotone hinge basis for sharp kinks/plateaus in nuisance projection."""
    x = np.asarray(x, dtype=np.float64)
    t = np.asarray(knots, dtype=np.float64)
    K = len(t) - 1
    H = np.zeros((len(x), K), dtype=np.float64)
    for k in range(K):
        h = max(t[k + 1] - t[k], 1e-12)
        H[:, k] = np.clip((x - t[k]) / h, 0.0, 1.0)
    return H


def make_quantile_knots(phi: np.ndarray, n_knots: int = 22) -> np.ndarray:
    """Build strictly increasing quantile knots spanning phi with small padding."""
    qs = np.linspace(0.0, 1.0, n_knots)
    raw = np.quantile(phi, qs)
    uniq = [float(raw[0])]
    span = max(float(raw[-1] - raw[0]), 1e-6)
    min_gap = span * 1e-4
    for v in raw[1:]:
        if float(v) > uniq[-1] + min_gap:
            uniq.append(float(v))
    if len(uniq) < 3:
        lo, hi = float(np.min(phi)), float(np.max(phi))
        if hi <= lo + 1e-6:
            lo, hi = lo - 1.0, hi + 1.0
        uniq = np.linspace(lo, hi, 5).tolist()
    pad = 0.02 * (uniq[-1] - uniq[0])
    uniq[0] -= pad
    uniq[-1] += pad
    return np.array(uniq, dtype=np.float64)


def fit_monotone_sim(
    Z: np.ndarray,
    y: np.ndarray,
    n_knots: int = 24,
    max_iter: int = 20,
    ridge_init: float = 1.0,
) -> Dict:
    """Fit monotone Single-Index Model y = g(Z @ beta) + eps via alternating I-spline NNLS
    and damped Gauss-Newton updates.
    """
    N, P = Z.shape
    y = np.asarray(y, dtype=np.float64)
    y_mean = float(y.mean())
    y_c = y - y_mean

    ZtZ = Z.T @ Z
    beta = np.linalg.solve(ZtZ + ridge_init * np.eye(P), Z.T @ y_c)
    if np.linalg.norm(beta) < 1e-12:
        ranks = np.argsort(np.argsort(y)).astype(np.float64)
        ranks = (ranks - ranks.mean()) / (ranks.std() + 1e-8)
        beta = np.linalg.solve(ZtZ + ridge_init * np.eye(P), Z.T @ ranks)

    def fit_g_given_beta(b: np.ndarray):
        phi_raw = Z @ b
        mu_p = float(phi_raw.mean())
        sd_p = float(phi_raw.std())
        if sd_p < 1e-10:
            sd_p = 1.0
        phi = (phi_raw - mu_p) / sd_p
        knots = make_quantile_knots(phi, n_knots=n_knots)
        I_mat, M_mat = eval_ispline_basis(phi, knots)
        I_mean = I_mat.mean(axis=0)
        I_c = I_mat - I_mean
        coef, _ = nnls(I_c, y_c)
        c0 = y_mean - float(I_mean @ coef)
        yhat = c0 + I_mat @ coef
        deriv = M_mat @ coef
        mse = float(np.mean((y - yhat) ** 2))
        return phi, mu_p, sd_p, knots, c0, coef, yhat, deriv, mse

    phi_0 = Z @ beta
    if np.corrcoef(phi_0, y)[0, 1] < 0 if np.std(phi_0) > 1e-10 and np.std(y) > 1e-10 else False:
        beta = -beta

    phi, mu_p, sd_p, knots, c0, coef, yhat, deriv, mse = fit_g_given_beta(beta)
    beta = beta / sd_p
    mu_p = float((Z @ beta).mean())
    sd_p = 1.0

    for _ in range(max_iter):
        r = y - yhat
        d_cap = np.minimum(deriv, np.quantile(deriv, 0.99) + 1e-8)
        J = d_cap[:, None] * Z
        JtJ = J.T @ J
        diag_scale = float(np.trace(JtJ)) / max(P, 1)
        if diag_scale < 1e-14:
            break
        Jtr = J.T @ r
        improved = False
        for damp in (1e-2, 1e-1, 1.0):
            try:
                step = np.linalg.solve(JtJ + (damp * diag_scale + 1e-6) * np.eye(P), Jtr)
            except np.linalg.LinAlgError:
                continue
            for alpha in (1.0, 0.5, 0.25):
                b_try = beta + alpha * step
                res_try = fit_g_given_beta(b_try)
                if res_try[8] < mse * (1.0 - 1e-6):
                    phi, mu_p, sd_p, knots, c0, coef, yhat, deriv, mse = res_try
                    beta = b_try / sd_p
                    mu_p = float((Z @ beta).mean())
                    sd_p = 1.0
                    improved = True
                    break
            if improved:
                break
        if not improved:
            break

    r2 = (y - yhat) ** 2
    var_knots = make_quantile_knots(phi, n_knots=10)
    H_var = eval_hinge_basis(phi, var_knots)
    H_var = np.column_stack([np.ones(N), H_var])
    med_r2 = float(np.median(r2)) + 1e-10
    log_r2 = np.log(r2 + 0.05 * med_r2)
    reg = np.eye(H_var.shape[1]) * 5.0
    reg[0, 0] = 0.0
    var_coef = np.linalg.solve(H_var.T @ H_var + reg, H_var.T @ log_r2)
    pred_s2 = np.exp(np.clip(H_var @ var_coef, -20.0, 20.0))
    ratio_s2 = r2 / np.maximum(pred_s2, 1e-12)
    scale = float(np.median(ratio_s2))
    if not np.isfinite(scale) or scale <= 1e-12:
        q99_r = float(np.quantile(ratio_s2, 0.99))
        scale = float(np.mean(np.minimum(ratio_s2, max(q99_r, 1e-12))))
    if not np.isfinite(scale) or scale <= 1e-12:
        scale = 1.0

    return {
        "beta": beta,
        "mu_p": mu_p,
        "knots": knots,
        "c0": c0,
        "coef": coef,
        "var_knots": var_knots,
        "var_coef": var_coef,
        "var_scale": scale,
        "y_var": float(np.var(y)),
    }


def predict_monotone_sim(model: Dict, Z: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Predict (phi, yhat, deriv, sigma_hat) on new Z."""
    phi = Z @ model["beta"] - model["mu_p"]
    I_mat, M_mat = eval_ispline_basis(phi, model["knots"])
    yhat = model["c0"] + I_mat @ model["coef"]
    deriv = M_mat @ model["coef"]
    H_var = np.column_stack([np.ones(len(phi)), eval_hinge_basis(phi, model["var_knots"])])
    s2 = model["var_scale"] * np.exp(np.clip(H_var @ model["var_coef"], -20.0, 20.0))
    s2_floor = max(1e-3 * model["y_var"], 1e-10)
    sigma_hat = np.sqrt(np.maximum(s2, s2_floor))
    return phi, yhat, deriv, sigma_hat


def _sandwich_wald_and_boot(
    W_orth: np.ndarray,
    e: np.ndarray,
    e_boot: np.ndarray,
    rcond: float = 1e-4,
) -> Tuple[float, np.ndarray]:
    """Compute HC sandwich Wald statistic s^T V^+ s and exact matching wild-bootstrap vector."""
    We = W_orth * e[:, None]
    V = We.T @ We
    eigvals, eigvecs = np.linalg.eigh(V)
    max_ev = float(eigvals[-1]) if len(eigvals) > 0 else 0.0
    if max_ev <= 1e-14:
        return 0.0, np.zeros(e_boot.shape[1], dtype=np.float64)
    keep = eigvals > rcond * max_ev
    inv_sqrt = np.zeros_like(eigvals)
    inv_sqrt[keep] = 1.0 / np.sqrt(eigvals[keep])
    A = eigvecs[:, keep] * inv_sqrt[keep][None, :]

    s_obs = W_orth.T @ e
    z_obs = A.T @ s_obs
    t_obs = float(z_obs @ z_obs)

    S_boot = W_orth.T @ e_boot
    Z_boot = A.T @ S_boot
    t_boot = np.sum(Z_boot * Z_boot, axis=0)
    return t_obs, t_boot
