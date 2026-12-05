"""Sequential Neyman-Orthogonal Higher-Order SIM, GE-WEFT, and Biophysical Harmonic + B^perp SKAT.

Unifies:
  - Track 04 (`04_weft_scalefree`): C^1 quadratic I-spline SIM, Gram-reduced NNLS, optional
    right-tail-only IRLS, chunked low-RAM Neyman-orthogonal frame, HC2 sandwich Wald, and
    Forward-Stagewise Step-Down SIM (`run_ge_weft`, `run_ge_weft_stepdown`, `run_ge_weft_3way_stepdown`).
  - Track 06 (`06_weft_protdd`): Scale-invariant `fast_qr_orth` (`T06-S56`), Adaptive-Ridge
    phi^(k-1) SIM (`k = 2, 3, 4`), 20-AA Orthogonal Biophysical Harmonic (r=4) (+) 1-df
    `B^perp SKAT` with smooth `v_loc(phi)` studentization, LOO cross-split confirmation,
    paired fold/observation CV tests, MDE_80%, and programmatic dynamic JSON note builders (`T06-S59`).
  - Strictly fenced `[EXPLORATORY — NOT FWER-CALIBRATED]` Matched-Fisher primitive (`T06-S60`),
    excluded from confirmatory `__all__`.
"""

from __future__ import annotations

from itertools import combinations
from typing import Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import scipy.linalg
import scipy.stats
from scipy.optimize import nnls


# =============================================================================
# 1. Statistical & Dynamic Note Helpers (`T06-S59` Closed)
# =============================================================================

def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    """Exact two-sided Clopper-Pearson (1 - alpha) binomial confidence interval."""
    if n <= 0:
        return (0.0, 1.0)
    lo = 0.0 if k <= 0 else float(scipy.stats.beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k >= n else float(scipy.stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return (round(lo, 4), round(hi, 4))


def rate_with_ci(k: int, n: int, alpha: float = 0.05) -> Dict[str, object]:
    """Return rate k/n alongside exact counts and Clopper-Pearson 95% CI."""
    lo, hi = clopper_pearson_ci(int(k), int(n), alpha=alpha)
    return {
        "k": int(k),
        "n": int(n),
        "rate": round(float(k) / max(int(n), 1), 4),
        "ci95": [lo, hi],
    }


def make_cv_folds(n_obs: int, n_folds: int = 5, seed: int = 0) -> np.ndarray:
    """Deterministic shared K-fold partition matching all CV routines."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_obs)
    fold_id = np.empty(n_obs, dtype=np.int32)
    for k in range(n_folds):
        fold_id[perm[k::n_folds]] = k
    return fold_id


def per_obs_paired_se_test(y: np.ndarray, yhat_a: np.ndarray, yhat_b: np.ndarray) -> Dict[str, object]:
    """Paired per-observation squared-error test on OOF residuals:
    d_i = (y_i - b_i)^2 - (y_i - a_i)^2 > 0 implies model A has strictly lower MSE than model B.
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


def per_fold_r2(y: np.ndarray, yhat_oof: np.ndarray, fold_id: np.ndarray, n_folds: int = 5) -> List[float]:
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
) -> Dict[str, object]:
    """Compute paired fold-level Delta-R^2 = R^2(a) - R^2(b), fold SE, and per-obs SE test."""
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


def compute_wald_mde80(se_vec: np.ndarray, n_tests: int, alpha: float = 0.05) -> Dict[str, object]:
    """Compute median & IQR minimum detectable effect at 80% power under Bonferroni alpha/n_tests."""
    se = np.asarray(se_vec, dtype=np.float64)
    se = se[np.isfinite(se) & (se > 0)]
    if len(se) == 0:
        return {
            "n_tests": int(n_tests),
            "z_crit_bonf": 0.0,
            "mde80_median": float("nan"),
            "mde80_iqr": [float("nan"), float("nan")],
        }
    z_a = float(scipy.stats.norm.ppf(1.0 - alpha / (2.0 * max(int(n_tests), 1))))
    z_b = float(scipy.stats.norm.ppf(0.80))
    mde = (z_a + z_b) * se
    return {
        "n_tests": int(n_tests),
        "z_crit_bonf": round(z_a, 3),
        "mde80_median": round(float(np.median(mde)), 5),
        "mde80_iqr": [round(float(np.quantile(mde, 0.25)), 5), round(float(np.quantile(mde, 0.75)), 5)],
    }


def build_dynamic_scope_note(template: str, metrics: Mapping[str, object]) -> str:
    """Format a JSON `scope_note` strictly from computed metric values (closing `T06-S59`)."""
    return template.format(**dict(metrics))


def build_dynamic_fairness_note(metrics: Mapping[str, object]) -> str:
    """Construct a standardized programmatic fairness disclosure from computed metrics (`T06-S59`)."""
    parts = [f"{k}={v}" for k, v in metrics.items()]
    return "Computed fairness/scope metrics: " + "; ".join(parts) + "."


# =============================================================================
# 2. Scale-Invariant Orthonormalization (`T06-S56`) & Basis Functions
# =============================================================================

def fast_qr_orth(A: np.ndarray, rcond: float = 1e-8) -> np.ndarray:
    """Rank-revealing pivoted QR orthonormal basis without squaring A^T A (T06-S56).

    Uses scale-invariant relative guard `diag > rcond * max_diag` so arbitrary rescaling
    of columns or weights leaves rank and column space invariant.
    """
    A_arr = np.asarray(A, dtype=np.float64)
    if A_arr.ndim != 2 or A_arr.shape[1] == 0 or A_arr.shape[0] == 0:
        return np.zeros((A_arr.shape[0] if A_arr.ndim >= 1 else 0, 0), dtype=np.float64)
    if not bool(np.all(np.isfinite(A_arr))):
        raise ValueError("fast_qr_orth requires a finite matrix (no NaN or Inf)")
    if float(np.max(np.abs(A_arr))) == 0.0:
        return np.zeros((A_arr.shape[0], 0), dtype=np.float64)
    Q, R, _ = scipy.linalg.qr(A_arr, mode="economic", pivoting=True)
    diag = np.abs(np.diag(R))
    if len(diag) == 0 or float(diag[0]) == 0.0:
        return np.zeros((A_arr.shape[0], 0), dtype=np.float64)
    rk = int(np.sum(diag > rcond * float(diag[0])))
    return Q[:, :rk]


def _fast_orthonormal_basis(Uw: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    """Memory-safe orthonormal basis Q for tall matrix Uw (N x D) with N >= D.

    For N <= 25000 or D > 1500 uses `fast_qr_orth` (scale-invariant rank-revealing QR);
    for larger N (e.g. HARPE N=213k) uses chunked Gram accumulation + Cholesky
    re-orthogonalization (<200 MB RAM, ||Q^T Q - I|| < 1e-13).
    """
    N, D = Uw.shape
    if N <= 25000 or D > 1500:
        return fast_qr_orth(Uw, rcond=tol)

    max_abs = float(np.max(np.abs(Uw)))
    if not np.isfinite(max_abs):
        raise ValueError("_fast_orthonormal_basis requires a finite matrix (no NaN or Inf)")
    if max_abs == 0.0:
        return np.zeros((N, 0), dtype=np.float64)

    inv_scale = 1.0 / max_abs
    G = np.zeros((D, D), dtype=np.float64)
    chunk = 32768
    for s0 in range(0, N, chunk):
        blk = Uw[s0 : s0 + chunk] * inv_scale
        G += blk.T @ blk
    G = 0.5 * (G + G.T)
    evals, evecs = np.linalg.eigh(G)
    max_ev = float(evals[-1]) if len(evals) > 0 else 0.0
    if max_ev <= 0.0:
        return np.zeros((N, 0), dtype=np.float64)
    ev_tol = max(tol * tol, 1e-12) * max_ev
    keep = evals > ev_tol
    if not np.any(keep):
        return np.zeros((N, 0), dtype=np.float64)
    V = evecs[:, keep]
    inv_sqrt = inv_scale / np.sqrt(evals[keep])
    P = V * inv_sqrt[None, :]
    Q = Uw @ P

    G2 = np.zeros((Q.shape[1], Q.shape[1]), dtype=np.float64)
    for s0 in range(0, N, chunk):
        blk = Q[s0 : s0 + chunk]
        G2 += blk.T @ blk
    G2 = 0.5 * (G2 + G2.T)
    try:
        L_chol = np.linalg.cholesky(G2)
        L_inv_T = scipy.linalg.solve_triangular(L_chol, np.eye(Q.shape[1]), lower=True).T
        Q = Q @ L_inv_T
    except np.linalg.LinAlgError:
        evals2, evecs2 = np.linalg.eigh(G2)
        k2 = evals2 > 1e-12 * max(float(evals2[-1]), 1e-15)
        Q = Q @ (evecs2[:, k2] / np.sqrt(evals2[k2])[None, :])
    return Q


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


# =============================================================================
# 3. Sequence Design Encoding & Cross-Fitted Monotone Single-Index Model (SIM)
# =============================================================================

def encode_additive_design(X: np.ndarray) -> np.ndarray:
    """Encode X in {0,1,2,3}^{N x L} as centered one-hot design Z in R^{N x 3L}."""
    N, L = X.shape
    Z = np.zeros((N, 3 * L), dtype=np.float64)
    for j in range(L):
        xj = X[:, j]
        Z[:, 3 * j] = (xj == 1).astype(np.float64)
        Z[:, 3 * j + 1] = (xj == 2).astype(np.float64)
        Z[:, 3 * j + 2] = (xj == 3).astype(np.float64)
    Z -= Z.mean(axis=0, keepdims=True)
    return Z


def _gram_nnls(
    I_mat: np.ndarray,
    y: np.ndarray,
    weights: Optional[np.ndarray] = None,
) -> Tuple[float, np.ndarray]:
    """Condition-number-preserving weighted NNLS for y ~ c0 + I_mat @ coef with coef >= 0."""
    if weights is None:
        I_mean = I_mat.mean(axis=0)
        y_mean = float(y.mean())
        A = I_mat - I_mean
        b = y - y_mean
    else:
        w = np.maximum(np.asarray(weights, dtype=np.float64), 0.0)
        w_sum = float(np.sum(w))
        if w_sum <= 0.0:
            return float(np.mean(y)), np.zeros(I_mat.shape[1], dtype=np.float64)
        wn = w / w_sum
        I_mean = wn @ I_mat
        y_mean = float(wn @ y)
        sw = np.sqrt(wn)
        A = (I_mat - I_mean) * sw[:, None]
        b = (y - y_mean) * sw

    if A.shape[0] <= 4096:
        coef, _ = nnls(A, b)
    else:
        Q, R = np.linalg.qr(A, mode="reduced")
        coef, _ = nnls(R, Q.T @ b)
    c0 = y_mean - float(I_mean @ coef)
    return c0, coef


def fit_monotone_sim(
    Z: np.ndarray,
    y: np.ndarray,
    n_knots: int = 24,
    max_iter: int = 20,
    ridge_init: float = 1.0,
    beta_init: Optional[np.ndarray] = None,
    use_irls: bool = True,
) -> Dict:
    """Fit monotone Single-Index Model y = g(Z @ beta) + eps via alternating
    Gram-reduced I-spline NNLS and damped Gauss-Newton updates, with optional
    1-round right-tail-only IRLS inside the training fold.
    """
    N, P = Z.shape
    y = np.asarray(y, dtype=np.float64)
    y_mean = float(y.mean())
    y_c = y - y_mean

    if beta_init is not None and len(beta_init) == P and float(np.linalg.norm(beta_init)) > 1e-12:
        beta = np.asarray(beta_init, dtype=np.float64).copy()
    else:
        ZtZ = Z.T @ Z
        beta = np.linalg.solve(ZtZ + ridge_init * np.eye(P), Z.T @ y_c)
        if np.linalg.norm(beta) < 1e-12:
            ranks = np.argsort(np.argsort(y)).astype(np.float64)
            ranks = (ranks - ranks.mean()) / (ranks.std() + 1e-8)
            beta = np.linalg.solve(ZtZ + ridge_init * np.eye(P), Z.T @ ranks)

    def fit_g_given_beta(b: np.ndarray, obs_w: Optional[np.ndarray] = None):
        phi_raw = Z @ b
        mu_p = float(phi_raw.mean())
        sd_p = float(phi_raw.std())
        if sd_p < 1e-10:
            sd_p = 1.0
        phi = (phi_raw - mu_p) / sd_p
        knots = make_quantile_knots(phi, n_knots=n_knots)
        I_mat, M_mat = eval_ispline_basis(phi, knots)
        c0, coef = _gram_nnls(I_mat, y, weights=obs_w)
        yhat = c0 + I_mat @ coef
        deriv = M_mat @ coef
        diff = y - yhat
        if obs_w is None:
            mse = float(np.mean(diff * diff))
        else:
            mse = float(np.sum(obs_w * diff * diff) / max(float(np.sum(obs_w)), 1e-15))
        return phi, mu_p, sd_p, knots, c0, coef, yhat, deriv, mse

    phi_0 = Z @ beta
    if (np.std(phi_0) > 1e-10 and np.std(y) > 1e-10 and float(np.corrcoef(phi_0, y)[0, 1]) < 0.0):
        beta = -beta

    def run_gn_loop(beta_cur, obs_w, n_iters):
        phi, mu_p, sd_p, knots, c0, coef, yhat, deriv, mse = fit_g_given_beta(beta_cur, obs_w=obs_w)
        beta_cur = beta_cur / sd_p
        mu_p = float((Z @ beta_cur).mean())
        for _ in range(n_iters):
            r = y - yhat
            d_cap = np.minimum(deriv, np.quantile(deriv, 0.99) + 1e-8)
            w_scale = d_cap if obs_w is None else (np.sqrt(obs_w) * d_cap)
            r_scale = r if obs_w is None else (np.sqrt(obs_w) * r)
            if N * P <= 10_000_000:
                J = w_scale[:, None] * Z
                JtJ = J.T @ J
                Jtr = J.T @ r_scale
            else:
                JtJ = np.zeros((P, P), dtype=np.float64)
                Jtr = np.zeros(P, dtype=np.float64)
                chunk = 32768
                for s0 in range(0, N, chunk):
                    s1 = min(N, s0 + chunk)
                    Jb = w_scale[s0:s1, None] * Z[s0:s1]
                    JtJ += Jb.T @ Jb
                    Jtr += Jb.T @ r_scale[s0:s1]
            diag_scale = float(np.trace(JtJ)) / max(P, 1)
            if diag_scale < 1e-14:
                break
            improved = False
            for damp in (1e-2, 1e-1, 1.0):
                try:
                    step = np.linalg.solve(JtJ + (damp * diag_scale + 1e-6) * np.eye(P), Jtr)
                except np.linalg.LinAlgError:
                    continue
                for alpha in (1.0, 0.5, 0.25):
                    b_try = beta_cur + alpha * step
                    res_try = fit_g_given_beta(b_try, obs_w=obs_w)
                    if res_try[8] < mse * (1.0 - 1e-6):
                        phi, mu_p, sd_p, knots, c0, coef, yhat, deriv, mse = res_try
                        beta_cur = b_try / sd_p
                        mu_p = float((Z @ beta_cur).mean())
                        improved = True
                        break
                if improved:
                    break
            if not improved:
                break
        return beta_cur, phi, mu_p, knots, c0, coef, yhat, deriv, mse

    def fit_var_model(phi_v: np.ndarray, yhat_v: np.ndarray):
        r2 = (y - yhat_v) ** 2
        var_knots = make_quantile_knots(phi_v, n_knots=10)
        H_var = np.column_stack([np.ones(N), eval_hinge_basis(phi_v, var_knots)])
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
        return var_knots, var_coef, scale, scale * pred_s2

    beta, phi, mu_p, knots, c0, coef, yhat, deriv, mse = run_gn_loop(beta, obs_w=None, n_iters=max_iter)
    var_knots, var_coef, scale, s2_hat = fit_var_model(phi, yhat)

    y_var = float(np.var(y))
    if use_irls and y_var > 1e-12:
        s2_floor = max(1e-3 * y_var, 1e-10)
        s2_safe = np.maximum(s2_hat, s2_floor)
        med_s2 = max(float(np.median(s2_safe)), s2_floor)
        tail_ratio = float(np.quantile(s2_safe, 0.95) / med_s2)
        if tail_ratio > 10.0:
            obs_w = np.clip(med_s2 / s2_safe, 1e-3, 1.0)
            beta, phi, mu_p, knots, c0, coef, yhat, deriv, mse = run_gn_loop(
                beta, obs_w=obs_w, n_iters=min(8, max_iter)
            )
            var_knots, var_coef, scale, _ = fit_var_model(phi, yhat)

    return {
        "beta": beta,
        "mu_p": mu_p,
        "knots": knots,
        "c0": c0,
        "coef": coef,
        "var_knots": var_knots,
        "var_coef": var_coef,
        "var_scale": scale,
        "y_var": y_var,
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


def fit_oof_sim(
    X: np.ndarray,
    y: np.ndarray,
    n_folds: int = 5,
    n_knots: int = 24,
    seed: int = 0,
    Z_extra: Optional[np.ndarray] = None,
    use_irls: bool = True,
) -> Dict:
    """K-fold cross-fitted monotone SIM producing OOF phi, yhat, deriv, sigma_hat, and site_betas_folds."""
    N, L = X.shape
    Z_add = encode_additive_design(X)
    if Z_extra is not None and Z_extra.shape[1] > 0:
        Ze = np.asarray(Z_extra, dtype=np.float64)
        Ze = Ze - Ze.mean(axis=0, keepdims=True)
        Z = np.column_stack([Z_add, Ze])
    else:
        Z = Z_add
    fold_id = make_cv_folds(N, n_folds=n_folds, seed=seed)

    phi_oof = np.empty(N, dtype=np.float64)
    yhat_oof = np.empty(N, dtype=np.float64)
    deriv_oof = np.empty(N, dtype=np.float64)
    sigma_oof = np.empty(N, dtype=np.float64)
    site_betas_folds = np.zeros((n_folds, L, 4), dtype=np.float64)
    models = []

    p_freqs = np.zeros((L, 4), dtype=np.float64)
    for l in range(L):
        xl = X[:, l]
        for a in range(4):
            p_freqs[l, a] = float(np.mean(xl == a))

    for k in range(n_folds):
        tr = fold_id != k
        va = fold_id == k
        m = fit_monotone_sim(Z[tr], y[tr], n_knots=n_knots, use_irls=use_irls)
        models.append(m)
        p, yh, d, sig = predict_monotone_sim(m, Z[va])
        phi_oof[va] = p
        yhat_oof[va] = yh
        deriv_oof[va] = d
        sigma_oof[va] = sig
        b_mat = m["beta"][: 3 * L].reshape(L, 3)
        b_full = np.zeros((L, 4), dtype=np.float64)
        b_full[:, 1:4] = b_mat
        b_full -= np.sum(b_full * p_freqs, axis=1, keepdims=True)
        site_betas_folds[k] = b_full

    knots_bar = make_quantile_knots(phi_oof, n_knots=n_knots)
    I_bar, _ = eval_ispline_basis(phi_oof, knots_bar)
    c0_bar, coef_bar = _gram_nnls(I_bar, y, weights=None)

    return {
        "Z": Z,
        "Zc": Z,
        "fold_id": fold_id,
        "phi_oof": phi_oof,
        "yhat_oof": yhat_oof,
        "deriv_oof": deriv_oof,
        "sigma_oof": sigma_oof,
        "site_betas_folds": site_betas_folds,
        "n_folds": n_folds,
        "models": models,
        "g_bar": {"knots": knots_bar, "c0": c0_bar, "coef": coef_bar},
    }


def fit_oof_generic_sim(
    Z_design: np.ndarray,
    y: np.ndarray,
    n_folds: int = 5,
    n_knots: int = 24,
    ridge_init: float = 2.0,
    seed: int = 0,
    fold_id: Optional[np.ndarray] = None,
    warm_models: Optional[List[Dict]] = None,
    max_iter: int = 20,
    use_irls: bool = True,
) -> Dict:
    """K-fold cross-fitted monotone SIM on an arbitrary design matrix Z_design."""
    N, P = Z_design.shape
    Zc = Z_design - Z_design.mean(axis=0, keepdims=True)
    if fold_id is None:
        fold_id = make_cv_folds(N, n_folds=n_folds, seed=seed)
    else:
        fold_id = np.asarray(fold_id, dtype=np.int32)
        n_folds = int(np.max(fold_id)) + 1

    phi_oof = np.empty(N, dtype=np.float64)
    yhat_oof = np.empty(N, dtype=np.float64)
    deriv_oof = np.empty(N, dtype=np.float64)
    sigma_oof = np.empty(N, dtype=np.float64)
    models = []

    for k in range(n_folds):
        tr = fold_id != k
        va = fold_id == k
        b_init = None
        if warm_models is not None and k < len(warm_models):
            b_prev = warm_models[k]["beta"]
            if len(b_prev) <= P:
                b_init = np.zeros(P, dtype=np.float64)
                b_init[: len(b_prev)] = b_prev
        m = fit_monotone_sim(
            Zc[tr],
            y[tr],
            n_knots=n_knots,
            max_iter=max_iter,
            ridge_init=ridge_init,
            beta_init=b_init,
            use_irls=use_irls,
        )
        models.append(m)
        p, yh, d, sig = predict_monotone_sim(m, Zc[va])
        phi_oof[va] = p
        yhat_oof[va] = yh
        deriv_oof[va] = d
        sigma_oof[va] = sig

    knots_bar = make_quantile_knots(phi_oof, n_knots=n_knots)
    I_bar, _ = eval_ispline_basis(phi_oof, knots_bar)
    c0_bar, coef_bar = _gram_nnls(I_bar, y, weights=None)

    return {
        "Z": Zc,
        "Zc": Zc,
        "fold_id": fold_id,
        "phi_oof": phi_oof,
        "yhat_oof": yhat_oof,
        "deriv_oof": deriv_oof,
        "sigma_oof": sigma_oof,
        "n_folds": n_folds,
        "models": models,
        "g_bar": {"knots": knots_bar, "c0": c0_bar, "coef": coef_bar},
    }


def fit_oof_sim_cfg(
    Z_design: np.ndarray,
    y: np.ndarray,
    n_folds: int = 5,
    n_knots: int = 20,
    max_iter: int = 8,
    ridge_init: float = 10.0,
    seed: int = 0,
    use_irls: bool = False,
) -> Dict:
    """K-fold cross-fitted monotone SIM centering Z per training fold (Track 06 Gate 3)."""
    N = len(y)
    Zc = Z_design - Z_design.mean(axis=0, keepdims=True)
    fold_id = make_cv_folds(N, n_folds=n_folds, seed=seed)

    phi_oof = np.empty(N, dtype=np.float64)
    yhat_oof = np.empty(N, dtype=np.float64)
    deriv_oof = np.empty(N, dtype=np.float64)
    sigma_oof = np.empty(N, dtype=np.float64)

    for k in range(n_folds):
        tr, va = fold_id != k, fold_id == k
        mu_tr = Z_design[tr].mean(axis=0, keepdims=True)
        Z_tr_c = Z_design[tr] - mu_tr
        Z_va_c = Z_design[va] - mu_tr
        m = fit_monotone_sim(
            Z_tr_c, y[tr], n_knots=n_knots, max_iter=max_iter, ridge_init=ridge_init, use_irls=use_irls
        )
        p, yh, d, sig = predict_monotone_sim(m, Z_va_c)
        phi_oof[va], yhat_oof[va], deriv_oof[va], sigma_oof[va] = p, yh, d, sig

    return {
        "Z": Zc,
        "Zc": Zc,
        "fold_id": fold_id,
        "n_folds": n_folds,
        "phi_oof": phi_oof,
        "yhat_oof": yhat_oof,
        "deriv_oof": deriv_oof,
        "sigma_oof": sigma_oof,
    }


def fit_monotone_sim_block_ridge(
    Z: np.ndarray,
    y: np.ndarray,
    ridge_vec: np.ndarray,
    n_knots: int = 22,
    max_iter: int = 20,
) -> Dict:
    """Monotone SIM with exact per-parameter L2 penalty 0.5 * sum_j ridge_vec[j] * beta_j^2."""
    N, P = Z.shape
    y = np.asarray(y, dtype=np.float64)
    y_mean = float(y.mean())
    y_c = y - y_mean
    R_diag = np.asarray(ridge_vec, dtype=np.float64)

    ZtZ = Z.T @ Z
    beta = np.linalg.solve(ZtZ + np.diag(np.maximum(R_diag, 1.0)), Z.T @ y_c)
    if np.std(Z @ beta) > 1e-10 and np.std(y) > 1e-10 and np.corrcoef(Z @ beta, y)[0, 1] < 0:
        beta = -beta

    def fit_g(b: np.ndarray):
        phi_raw = Z @ b
        mu_p = float(phi_raw.mean())
        sd_p = max(float(phi_raw.std()), 1e-10)
        phi = (phi_raw - mu_p) / sd_p
        knots = make_quantile_knots(phi, n_knots=n_knots)
        I_mat, M_mat = eval_ispline_basis(phi, knots)
        c0, coef = _gram_nnls(I_mat, y, weights=None)
        yhat = c0 + I_mat @ coef
        deriv = M_mat @ coef
        b_norm = b / sd_p
        obj = 0.5 * float(np.sum((y - yhat) ** 2)) + 0.5 * float(np.sum(R_diag * (b_norm * b_norm)))
        return phi, mu_p, sd_p, knots, c0, coef, yhat, deriv, obj

    phi, mu_p, sd_p, knots, c0, coef, yhat, deriv, obj = fit_g(beta)
    beta = beta / sd_p
    mu_p = float((Z @ beta).mean())

    for _ in range(max_iter):
        r = y - yhat
        d_cap = np.minimum(deriv, np.quantile(deriv, 0.99) + 1e-8)
        J = d_cap[:, None] * Z
        JtJ = J.T @ J
        diag_scale = float(np.trace(JtJ)) / max(P, 1)
        if diag_scale < 1e-14:
            break
        grad = J.T @ r - R_diag * beta
        improved = False
        for damp in (1e-2, 1e-1, 1.0):
            H = JtJ + np.diag(R_diag + damp * diag_scale + 1e-6)
            try:
                step = np.linalg.solve(H, grad)
            except np.linalg.LinAlgError:
                continue
            for alpha in (1.0, 0.5, 0.25):
                b_try = beta + alpha * step
                res_try = fit_g(b_try)
                if res_try[8] < obj * (1.0 - 1e-6):
                    phi, mu_p, sd_p, knots, c0, coef, yhat, deriv, obj = res_try
                    beta = b_try / sd_p
                    mu_p = float((Z @ beta).mean())
                    improved = True
                    break
            if improved:
                break
        if not improved:
            break

    r2 = (y - yhat) ** 2
    var_knots = make_quantile_knots(phi, n_knots=10)
    H_var = np.column_stack([np.ones(N), eval_hinge_basis(phi, var_knots)])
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


def fit_oof_adaptive_k3_sim(
    X: np.ndarray,
    y: np.ndarray,
    Z12: np.ndarray,
    Z3_all: np.ndarray,
    n_folds: int = 5,
    ridge_k3_init: float = 40.0,
    tau_adapt: float = 0.03,
    active_thresh: float = 0.035,
    max_active_k3: int = 80,
    seed: int = 0,
) -> Dict:
    """Cross-fitted 2-Pass Adaptive-Ridge phi^(3) SIM for sequential k=4 testing."""
    N = X.shape[0]
    p12 = Z12.shape[1]
    p3 = Z3_all.shape[1]
    Z12c = Z12 - Z12.mean(axis=0, keepdims=True)
    Z3c = Z3_all - Z3_all.mean(axis=0, keepdims=True)
    Z_all = np.column_stack([Z12c, Z3c])
    fold_id = make_cv_folds(N, n_folds=n_folds, seed=seed)

    phi_oof = np.empty(N, dtype=np.float64)
    yhat_oof = np.empty(N, dtype=np.float64)
    deriv_oof = np.empty(N, dtype=np.float64)
    sigma_oof = np.empty(N, dtype=np.float64)
    beta3_avg = np.zeros(p3, dtype=np.float64)

    n_scale = max(float(N) / 6000.0, 1.0)
    r3_p1 = ridge_k3_init * n_scale

    for k in range(n_folds):
        tr, va = fold_id != k, fold_id == k
        r1 = np.concatenate([np.full(p12, 1.0 * n_scale), np.full(p3, r3_p1)])
        m1 = fit_monotone_sim_block_ridge(Z_all[tr], y[tr], r1, n_knots=20, max_iter=14)
        b3 = m1["beta"][p12:]
        r3_ad = np.maximum((0.5 * n_scale) / np.maximum(b3 * b3, tau_adapt * tau_adapt), 0.5 * n_scale)
        r2 = np.concatenate([np.full(p12, 0.5 * n_scale), r3_ad])
        m2 = fit_monotone_sim_block_ridge(Z_all[tr], y[tr], r2, n_knots=22, max_iter=18)
        beta3_avg += np.abs(m2["beta"][p12:]) / float(n_folds)
        p, yh, d, sig = predict_monotone_sim(m2, Z_all[va])
        phi_oof[va], yhat_oof[va], deriv_oof[va], sigma_oof[va] = p, yh, d, sig

    act = np.flatnonzero(beta3_avg > active_thresh)
    if len(act) > max_active_k3:
        act = act[np.argsort(-beta3_avg[act])[:max_active_k3]]
    Z_nuis = np.column_stack([Z12c, Z3c[:, act]]) if len(act) > 0 else Z12c
    return {
        "Z": Z_nuis,
        "Zc": Z_nuis,
        "fold_id": fold_id,
        "n_folds": n_folds,
        "phi_oof": phi_oof,
        "yhat_oof": yhat_oof,
        "deriv_oof": deriv_oof,
        "sigma_oof": sigma_oof,
        "n_k3_selected": int(len(act)),
        "selected_k3_indices": act.tolist(),
    }


# =============================================================================
# 4. Neyman-Orthogonal Frame & HC2 Sandwich Wild-Bootstrap Wald
# =============================================================================

def _pair_interaction_cols(X: np.ndarray, i: int, j: int) -> np.ndarray:
    """9 centered interaction indicator columns for pair (i, j) on alphabet {0,1,2,3}."""
    xi = X[:, i]
    xj = X[:, j]
    Ai = np.column_stack([(xi == 1), (xi == 2), (xi == 3)]).astype(np.float64)
    Bj = np.column_stack([(xj == 1), (xj == 2), (xj == 3)]).astype(np.float64)
    Ai -= Ai.mean(axis=0, keepdims=True)
    Bj -= Bj.mean(axis=0, keepdims=True)
    W = (Ai[:, :, None] * Bj[:, None, :]).reshape(len(X), 9)
    W -= W.mean(axis=0, keepdims=True)
    return W


def _triad_interaction_cols(X: np.ndarray, i: int, j: int, k: int) -> np.ndarray:
    """27 centered 3-way interaction columns for triad (i, j, k) on alphabet {0,1,2,3}."""
    xi, xj, xk = X[:, i], X[:, j], X[:, k]
    Ai = np.column_stack([(xi == 1), (xi == 2), (xi == 3)]).astype(np.float64)
    Bj = np.column_stack([(xj == 1), (xj == 2), (xj == 3)]).astype(np.float64)
    Ck = np.column_stack([(xk == 1), (xk == 2), (xk == 3)]).astype(np.float64)
    Ai -= Ai.mean(axis=0, keepdims=True)
    Bj -= Bj.mean(axis=0, keepdims=True)
    Ck -= Ck.mean(axis=0, keepdims=True)
    W = (Ai[:, :, None, None] * Bj[:, None, :, None] * Ck[:, None, None, :]).reshape(len(X), 27)
    W -= W.mean(axis=0, keepdims=True)
    return W


def build_neyman_orthogonal_frame(
    y: np.ndarray,
    oof: Dict,
    n_hinges: int = 28,
    psi_clip: Tuple[float, float] = (1e-3, 25.0),
    orth_tol: float = 1e-9,
    include_neyman_grad: bool = True,
    include_fold_dummies: bool = True,
    include_hinge: bool = True,
    use_raw_y: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build inverse-SD weights psi, orthonormal Neyman-orthogonal nuisance basis Q,
    and HC2 residual e_orth.
    """
    N = len(y)
    Z = oof["Z"] if "Z" in oof else oof["Zc"]
    phi = oof["phi_oof"]
    yhat = oof["yhat_oof"]
    deriv = oof["deriv_oof"]
    sigma = oof["sigma_oof"]
    fold_id = oof["fold_id"]

    inv_sig = 1.0 / sigma
    med_w = float(np.median(inv_sig))
    psi = np.clip(inv_sig, psi_clip[0] * med_w, psi_clip[1] * med_w)

    d_cap = np.minimum(deriv, np.quantile(deriv, 0.99) + 1e-8)
    blocks = [np.ones((N, 1), dtype=np.float64)]
    if include_fold_dummies and oof["n_folds"] > 1:
        fold_dummies = np.column_stack(
            [(fold_id == k).astype(np.float64) for k in range(1, oof["n_folds"])]
        )
        blocks.append(fold_dummies)
    if include_neyman_grad:
        blocks.append(d_cap[:, None] * Z)
    if include_hinge:
        hinge_knots = make_quantile_knots(phi, n_knots=n_hinges)
        blocks.append(eval_hinge_basis(phi, hinge_knots))
    U = np.column_stack(blocks)
    Uw = psi[:, None] * U
    Q = _fast_orthonormal_basis(Uw, tol=orth_tol)

    h_lev = np.sum(Q * Q, axis=1)
    hc2 = 1.0 / np.sqrt(np.maximum(1.0 - h_lev, 0.25))
    r_raw = y if use_raw_y else (y - yhat)
    e_w = psi * r_raw
    e_orth = (e_w - Q @ (Q.T @ e_w)) * hc2
    return psi, Q, e_orth


def build_neyman_frame_fast(
    y: np.ndarray,
    oof: Dict,
    n_strata_hinges: int = 28,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Track 06 Neyman-orthogonal frame using `fast_qr_orth` (`T06-S56`)."""
    return build_neyman_orthogonal_frame(
        y, oof, n_hinges=n_strata_hinges, psi_clip=(0.02, 50.0), orth_tol=1e-7
    )


def _sandwich_wald_and_boot(
    W_orth: np.ndarray,
    e: np.ndarray,
    e_boot: Optional[np.ndarray] = None,
    rcond: float = 1e-4,
    xi: Optional[np.ndarray] = None,
) -> Tuple[float, np.ndarray]:
    """Compute HC sandwich Wald statistic s^T V^+ s and exact matching wild-bootstrap vector."""
    We = W_orth * e[:, None]
    V = We.T @ We
    B = xi.shape[1] if xi is not None else e_boot.shape[1]
    eigvals, eigvecs = np.linalg.eigh(V)
    max_ev = float(eigvals[-1]) if len(eigvals) > 0 else 0.0
    if max_ev <= 1e-14:
        return 0.0, np.zeros(B, dtype=np.float64)
    keep = eigvals > rcond * max_ev
    inv_sqrt = np.zeros_like(eigvals)
    inv_sqrt[keep] = 1.0 / np.sqrt(eigvals[keep])
    A = eigvecs[:, keep] * inv_sqrt[keep][None, :]

    s_obs = W_orth.T @ e
    z_obs = A.T @ s_obs
    t_obs = float(z_obs @ z_obs)

    if xi is not None:
        WeA = We @ A
        N = WeA.shape[0]
        if N * B <= 8_000_000:
            Z_boot = WeA.T @ xi.astype(np.float64, copy=False)
            t_boot = np.sum(Z_boot * Z_boot, axis=0)
        else:
            t_boot = np.empty(B, dtype=np.float64)
            chunk_b = max(32, 8_000_000 // max(N, 1))
            for b0 in range(0, B, chunk_b):
                b1 = min(B, b0 + chunk_b)
                Z_blk = WeA.T @ xi[:, b0:b1].astype(np.float64)
                t_boot[b0:b1] = np.sum(Z_blk * Z_blk, axis=0)
    else:
        S_boot = W_orth.T @ e_boot
        Z_boot = A.T @ S_boot
        t_boot = np.sum(Z_boot * Z_boot, axis=0)
    return t_obs, t_boot


# =============================================================================
# 5. Tier-2 4-Letter GE-WEFT (Pairwise, Step-Down & Order-3 Step-Down)
# =============================================================================

def run_ge_weft(
    X: np.ndarray,
    y: np.ndarray,
    oof: Optional[Dict] = None,
    n_boot: int = 400,
    n_folds: int = 5,
    seed: int = 0,
    xi: Optional[np.ndarray] = None,
    candidate_pairs: Optional[Sequence[Tuple[int, int]]] = None,
    Z_extra: Optional[np.ndarray] = None,
) -> Dict:
    """Run Tier-2 GE-WEFT across candidate pairs with Westfall-Young max-T FWER."""
    N, L = X.shape
    if oof is None:
        oof = fit_oof_sim(X, y, n_folds=n_folds, seed=seed, Z_extra=Z_extra)

    psi, Q, e_orth = build_neyman_orthogonal_frame(y, oof)
    if xi is None:
        rng = np.random.default_rng(seed + 10007)
        xi = rng.choice(np.array([-1, 1], dtype=np.int8), size=(N, n_boot))
    B = xi.shape[1]

    pairs = list(candidate_pairs) if candidate_pairs is not None else [
        (i, j) for i in range(L) for j in range(i + 1, L)
    ]
    P = len(pairs)
    t_obs = np.zeros(P, dtype=np.float64)
    max_boot = np.zeros(B, dtype=np.float64)

    for idx, (i, j) in enumerate(pairs):
        W = _pair_interaction_cols(X, i, j)
        Ww = psi[:, None] * W
        W_orth = Ww - Q @ (Q.T @ Ww)
        to, tb = _sandwich_wald_and_boot(W_orth, e_orth, xi=xi)
        t_obs[idx] = to
        max_boot = np.maximum(max_boot, tb)

    p_fwer = (1.0 + np.sum(max_boot[None, :] >= t_obs[:, None], axis=1)) / (B + 1.0)
    return {
        "pairs": pairs,
        "t_obs": t_obs,
        "p_fwer": p_fwer,
        "min_p_fwer": float(np.min(p_fwer)) if P > 0 else 1.0,
        "max_t_obs": float(np.max(t_obs)) if P > 0 else 0.0,
        "oof": oof,
    }


def run_ge_weft_stepdown(
    X: np.ndarray,
    y: np.ndarray,
    alpha: float = 0.05,
    max_steps: int = 20,
    batch_top_k: int = 1,
    max_absorbed_pairs: Optional[int] = None,
    n_boot: int = 400,
    n_folds: int = 5,
    n_knots: int = 24,
    ridge_init: float = 2.0,
    seed: int = 0,
    xi: Optional[np.ndarray] = None,
    oof_init: Optional[Dict] = None,
    Z_extra: Optional[np.ndarray] = None,
    candidate_pairs: Optional[Sequence[Tuple[int, int]]] = None,
    verbose: bool = False,
) -> Dict:
    """Forward-Stagewise Step-Down SIM + Neyman-Orthogonal GE-WEFT."""
    N, L = X.shape
    pairs = list(candidate_pairs) if candidate_pairs is not None else [
        (i, j) for i in range(L) for j in range(i + 1, L)
    ]
    P = len(pairs)
    pair_to_idx = {p: idx for idx, p in enumerate(pairs)}

    if xi is None:
        rng = np.random.default_rng(seed + 10007)
        xi = rng.choice(np.array([-1, 1], dtype=np.int8), size=(N, n_boot))

    oof_cur = (
        fit_oof_sim(X, y, n_folds=n_folds, n_knots=n_knots, seed=seed, Z_extra=Z_extra)
        if oof_init is None
        else oof_init
    )
    oof_step0 = oof_cur
    Z_cur = oof_cur["Z"].copy()
    fold_id = oof_cur["fold_id"]

    selected: List[Tuple[int, int]] = []
    absorbed: List[Tuple[int, int]] = []
    selected_set: Set[Tuple[int, int]] = set()
    p_stepdown = np.ones(P, dtype=np.float64)
    t_stepdown = np.zeros(P, dtype=np.float64)
    t_step0 = np.zeros(P, dtype=np.float64)
    p_step0 = np.ones(P, dtype=np.float64)
    step_history: List[Dict] = []
    running_p_floor = 0.0
    converged = False
    capped = False

    for step in range(max_steps):
        rem_pairs = [p for p in pairs if p not in selected_set]
        if not rem_pairs:
            converged = True
            break

        if step > 0:
            oof_cur = fit_oof_generic_sim(
                Z_cur,
                y,
                n_folds=n_folds,
                n_knots=n_knots,
                ridge_init=ridge_init,
                seed=seed + 37 * step,
                fold_id=fold_id,
                warm_models=oof_cur.get("models"),
                max_iter=6 if Z_cur.shape[1] > 150 else 12,
                use_irls=True,
            )

        res = run_ge_weft(
            X, y, oof=oof_cur, n_boot=n_boot, n_folds=n_folds, seed=seed, xi=xi,
            candidate_pairs=rem_pairs,
        )
        if step == 0:
            t_step0 = res["t_obs"].copy()
            p_step0 = res["p_fwer"].copy()

        sig_local = [idx for idx, pv in enumerate(res["p_fwer"]) if pv <= alpha]
        if not sig_local:
            for loc_idx, p_tup in enumerate(rem_pairs):
                g_idx = pair_to_idx[p_tup]
                p_stepdown[g_idx] = max(running_p_floor, float(res["p_fwer"][loc_idx]))
                t_stepdown[g_idx] = float(res["t_obs"][loc_idx])
            converged = True
            break

        sig_local.sort(key=lambda loc_idx: -float(res["t_obs"][loc_idx]))
        if max_absorbed_pairs is not None and len(absorbed) >= max_absorbed_pairs:
            for loc_idx, p_tup in enumerate(rem_pairs):
                g_idx = pair_to_idx[p_tup]
                pv = max(running_p_floor, float(res["p_fwer"][loc_idx]))
                p_stepdown[g_idx] = pv
                t_stepdown[g_idx] = float(res["t_obs"][loc_idx])
                if pv <= alpha:
                    selected.append(p_tup)
                    selected_set.add(p_tup)
            capped = True
            converged = False
            break

        if batch_top_k <= 1:
            chosen_local = [sig_local[0]]
        else:
            t_max_step = float(res["t_obs"][sig_local[0]])
            cap_k = batch_top_k
            if max_absorbed_pairs is not None:
                cap_k = min(cap_k, max(1, max_absorbed_pairs - len(absorbed)))
            chosen_local = [
                loc_idx for loc_idx in sig_local[:cap_k]
                if float(res["t_obs"][loc_idx]) >= 0.5 * t_max_step
            ]
            if not chosen_local:
                chosen_local = [sig_local[0]]

        added_this_step = []
        new_cols = []
        for loc_idx in chosen_local:
            p_tup = rem_pairs[loc_idx]
            g_idx = pair_to_idx[p_tup]
            pv = max(running_p_floor, float(res["p_fwer"][loc_idx]))
            running_p_floor = max(running_p_floor, pv)
            p_stepdown[g_idx] = pv
            t_stepdown[g_idx] = float(res["t_obs"][loc_idx])
            selected.append(p_tup)
            absorbed.append(p_tup)
            selected_set.add(p_tup)
            added_this_step.append(
                {"pair": [int(p_tup[0]), int(p_tup[1])], "t_obs": float(res["t_obs"][loc_idx]), "p_fwer": pv}
            )
            new_cols.append(_pair_interaction_cols(X, p_tup[0], p_tup[1]))

        Z_cur = np.column_stack([Z_cur] + new_cols)
        step_history.append({"step": step, "n_sig_rem": len(sig_local), "added": added_this_step})
        if verbose:
            print(f"    [GE-WEFT Step-Down step {step}] n_sig_rem={len(sig_local)}")

    if not converged and not capped:
        rem_pairs = [p for p in pairs if p not in selected_set]
        if rem_pairs:
            oof_cur = fit_oof_generic_sim(
                Z_cur, y, n_folds=n_folds, n_knots=n_knots, ridge_init=ridge_init,
                seed=seed + 37 * max_steps, fold_id=fold_id,
                warm_models=oof_cur.get("models"), max_iter=15, use_irls=True,
            )
            res = run_ge_weft(
                X, y, oof=oof_cur, n_boot=n_boot, n_folds=n_folds, seed=seed, xi=xi,
                candidate_pairs=rem_pairs,
            )
            for loc_idx, p_tup in enumerate(rem_pairs):
                g_idx = pair_to_idx[p_tup]
                p_stepdown[g_idx] = max(running_p_floor, float(res["p_fwer"][loc_idx]))
                t_stepdown[g_idx] = float(res["t_obs"][loc_idx])

    return {
        "pairs": pairs,
        "selected": selected,
        "absorbed": absorbed,
        "n_absorbed": len(absorbed),
        "n_cap_scan_extra": int(np.sum(p_stepdown <= alpha)) - len(absorbed),
        "p_fwer": p_stepdown,
        "t_obs": t_stepdown,
        "p_fwer_1pass": p_step0,
        "t_obs_1pass": t_step0,
        "min_p_fwer": float(np.min(p_stepdown)) if P > 0 else 1.0,
        "max_t_obs": float(np.max(t_stepdown)) if P > 0 else 0.0,
        "oof_step0": oof_step0,
        "oof_final": oof_cur,
        "Z_final": Z_cur,
        "step_history": step_history,
        "converged": converged,
        "capped": capped,
    }


def run_ge_weft_3way_stepdown(
    X: np.ndarray,
    y: np.ndarray,
    Z_order2_nuis: np.ndarray,
    candidate_triads: Optional[Sequence[Tuple[int, int, int]]] = None,
    alpha: float = 0.05,
    max_steps: int = 8,
    n_boot: int = 300,
    n_folds: int = 5,
    n_knots: int = 24,
    ridge_init: float = 5.0,
    seed: int = 0,
    xi: Optional[np.ndarray] = None,
    oof_order2_init: Optional[Dict] = None,
    oof_cv_guard: bool = True,
    verbose: bool = False,
) -> Dict:
    """Tier-2 Sequential phi^(2)-Conditioned Forward-Stagewise Step-Down GE-WEFT for 4^3 Triads."""
    N, L = X.shape
    triads = list(candidate_triads) if candidate_triads is not None else list(combinations(range(L), 3))
    M = len(triads)
    triad_to_idx = {t: idx for idx, t in enumerate(triads)}

    if xi is None:
        rng = np.random.default_rng(seed + 50021)
        xi = rng.choice(np.array([-1, 1], dtype=np.int8), size=(N, n_boot))
    B = xi.shape[1]

    Z_cur = Z_order2_nuis.copy()
    if oof_order2_init is not None:
        oof_cur = oof_order2_init
        fold_id = oof_cur["fold_id"]
    else:
        oof_cur = fit_oof_generic_sim(
            Z_cur, y, n_folds=n_folds, n_knots=n_knots, ridge_init=ridge_init, seed=seed, use_irls=True
        )
        fold_id = oof_cur["fold_id"]

    mse_cur = float(np.mean((y - oof_cur["yhat_oof"]) ** 2))
    selected: List[Tuple[int, int, int]] = []
    selected_set: Set[Tuple[int, int, int]] = set()
    p_sd = np.ones(M, dtype=np.float64)
    t_sd = np.zeros(M, dtype=np.float64)
    p_1pass = np.ones(M, dtype=np.float64)
    t_1pass = np.zeros(M, dtype=np.float64)
    step_history: List[Dict] = []
    running_p_floor = 0.0
    converged = False
    stopped_by_oof_guard = False

    for step in range(max_steps):
        rem_triads = [t for t in triads if t not in selected_set]
        if not rem_triads:
            converged = True
            break

        psi, Q, e_orth = build_neyman_orthogonal_frame(y, oof_cur)
        t_obs = np.zeros(len(rem_triads), dtype=np.float64)
        max_boot = np.zeros(B, dtype=np.float64)
        for loc_idx, (i, j, k) in enumerate(rem_triads):
            W = _triad_interaction_cols(X, i, j, k)
            Ww = psi[:, None] * W
            W_orth = Ww - Q @ (Q.T @ Ww)
            to, tb = _sandwich_wald_and_boot(W_orth, e_orth, rcond=1e-3, xi=xi)
            t_obs[loc_idx] = to
            max_boot = np.maximum(max_boot, tb)

        p_fwer = (1.0 + np.sum(max_boot[None, :] >= t_obs[:, None], axis=1)) / (B + 1.0)
        if step == 0:
            t_1pass = t_obs.copy()
            p_1pass = p_fwer.copy()

        sig_local = [loc_idx for loc_idx, pv in enumerate(p_fwer) if pv <= alpha]
        if not sig_local:
            for loc_idx, t_tup in enumerate(rem_triads):
                g_idx = triad_to_idx[t_tup]
                p_sd[g_idx] = max(running_p_floor, float(p_fwer[loc_idx]))
                t_sd[g_idx] = float(t_obs[loc_idx])
            converged = True
            break

        sig_local.sort(key=lambda loc_idx: -float(t_obs[loc_idx]))
        best_loc = sig_local[0]
        best_tup = rem_triads[best_loc]
        g_idx = triad_to_idx[best_tup]
        pv = max(running_p_floor, float(p_fwer[best_loc]))
        running_p_floor = max(running_p_floor, pv)
        p_sd[g_idx] = pv
        t_sd[g_idx] = float(t_obs[best_loc])

        if max_steps == 1:
            selected.append(best_tup)
            selected_set.add(best_tup)
            for loc_idx, t_tup in enumerate(rem_triads):
                if t_tup == best_tup:
                    continue
                gi = triad_to_idx[t_tup]
                p_sd[gi] = max(running_p_floor, float(p_fwer[loc_idx]))
                t_sd[gi] = float(t_obs[loc_idx])
            break

        Z_try = np.column_stack([Z_cur, _triad_interaction_cols(X, best_tup[0], best_tup[1], best_tup[2])])
        ridge_eff = max(ridge_init, 0.05 * float(Z_try.shape[1]))
        oof_try = fit_oof_generic_sim(
            Z_try, y, n_folds=n_folds, n_knots=n_knots, ridge_init=ridge_eff,
            seed=seed + 53 * (step + 1), fold_id=fold_id,
            warm_models=oof_cur.get("models"),
            max_iter=6 if Z_try.shape[1] > 150 else 12,
            use_irls=True,
        )
        mse_try = float(np.mean((y - oof_try["yhat_oof"]) ** 2))

        if oof_cv_guard and mse_try > mse_cur:
            stopped_by_oof_guard = True
            selected.append(best_tup)
            selected_set.add(best_tup)
            step_history.append({
                "step": step, "n_sig_rem": len(sig_local), "triad": list(best_tup),
                "t_obs": float(t_obs[best_loc]), "p_fwer": pv, "oof_guard_halted": True,
            })
            for loc_idx, t_tup in enumerate(rem_triads):
                if t_tup == best_tup:
                    continue
                gi = triad_to_idx[t_tup]
                p_sd[gi] = max(running_p_floor, float(p_fwer[loc_idx]))
                t_sd[gi] = float(t_obs[loc_idx])
            if verbose:
                print(f"    [GE-WEFT-3way step {step}] OOF-CV guard halted at {best_tup}")
            break

        Z_cur = Z_try
        oof_cur = oof_try
        mse_cur = mse_try
        selected.append(best_tup)
        selected_set.add(best_tup)
        step_history.append({
            "step": step, "n_sig_rem": len(sig_local), "triad": list(best_tup),
            "t_obs": float(t_obs[best_loc]), "p_fwer": pv,
        })

    if not converged and not stopped_by_oof_guard and max_steps > 1 and len(selected) > 0:
        rem_triads = [t for t in triads if t not in selected_set]
        if rem_triads:
            psi, Q, e_orth = build_neyman_orthogonal_frame(y, oof_cur)
            t_obs = np.zeros(len(rem_triads), dtype=np.float64)
            max_boot = np.zeros(B, dtype=np.float64)
            for loc_idx, (i, j, k) in enumerate(rem_triads):
                W = _triad_interaction_cols(X, i, j, k)
                Ww = psi[:, None] * W
                W_orth = Ww - Q @ (Q.T @ Ww)
                to, tb = _sandwich_wald_and_boot(W_orth, e_orth, rcond=1e-3, xi=xi)
                t_obs[loc_idx] = to
                max_boot = np.maximum(max_boot, tb)
            p_fwer = (1.0 + np.sum(max_boot[None, :] >= t_obs[:, None], axis=1)) / (B + 1.0)
            for loc_idx, t_tup in enumerate(rem_triads):
                g_idx = triad_to_idx[t_tup]
                p_sd[g_idx] = max(running_p_floor, float(p_fwer[loc_idx]))
                t_sd[g_idx] = float(t_obs[loc_idx])
            if not np.any(p_fwer <= alpha):
                converged = True

    return {
        "triads": triads,
        "selected": selected,
        "p_fwer": p_sd,
        "t_obs": t_sd,
        "p_fwer_1pass": p_1pass,
        "t_obs_1pass": t_1pass,
        "min_p_fwer": float(np.min(p_sd)) if M > 0 else 1.0,
        "step_history": step_history,
        "converged": converged,
        "stopped_by_oof_guard": stopped_by_oof_guard,
        "oof_final": oof_cur,
        "Z_final": Z_cur,
    }


# =============================================================================
# 6. Binary {0,1}^L Sequential Higher-Order SIM (k = 2, 3, 4)
# =============================================================================

def run_binary_order_k_scan(
    X: np.ndarray,
    y: np.ndarray,
    order: int,
    Z_nuis: Optional[np.ndarray] = None,
    stratified_sim: bool = True,
    n_boot: int = 400,
    seed: int = 0,
    oof_precomputed: Optional[Dict] = None,
    include_neyman_grad: bool = True,
    include_fold_dummies: bool = True,
    include_hinge: bool = True,
    use_raw_y: bool = False,
) -> Dict:
    """Vectorized Neyman-orthogonal scan of all order-k (k=2 or k=3) interactions on {0,1}^L."""
    N, L = X.shape
    Xs = 2.0 * X.astype(np.float64) - 1.0
    if Z_nuis is None:
        Z_nuis = Xs

    if stratified_sim:
        oof = (
            oof_precomputed
            if oof_precomputed is not None
            else fit_oof_generic_sim(Z_nuis, y, n_folds=5, n_knots=22, seed=seed, use_irls=False)
        )
        psi, Q, e_orth = build_neyman_orthogonal_frame(
            y,
            oof,
            n_hinges=28,
            psi_clip=(0.02, 50.0),
            orth_tol=1e-9,
            include_neyman_grad=include_neyman_grad,
            include_fold_dummies=include_fold_dummies,
            include_hinge=include_hinge,
            use_raw_y=use_raw_y,
        )
    else:
        psi = np.ones(N, dtype=np.float64)
        U = np.column_stack([np.ones(N), Z_nuis])
        Q = fast_qr_orth(U, rcond=1e-9)
        h_lev = np.sum(Q * Q, axis=1)
        hc2 = 1.0 / np.sqrt(np.maximum(1.0 - h_lev, 0.25))
        e_orth = (y - Q @ (Q.T @ y)) * hc2

    tuples = list(combinations(range(L), order))
    M = len(tuples)
    W_all = np.empty((N, M), dtype=np.float64)
    if order == 2:
        for idx, (i, j) in enumerate(tuples):
            W_all[:, idx] = Xs[:, i] * Xs[:, j]
    elif order == 3:
        for idx, (i, j, k) in enumerate(tuples):
            W_all[:, idx] = Xs[:, i] * Xs[:, j] * Xs[:, k]
    else:
        raise ValueError("order must be 2 or 3 (use run_binary_order_4_scan_chunked for k=4)")

    Ww = psi[:, None] * W_all
    W_orth = Ww - Q @ (Q.T @ Ww)
    s_obs = W_orth.T @ e_orth
    v_diag = np.maximum(np.sum((W_orth * e_orth[:, None]) ** 2, axis=0), 1e-12)
    t_obs = (s_obs * s_obs) / v_diag

    rng = np.random.default_rng(seed + 40009)
    xi = rng.choice(np.array([-1.0, 1.0]), size=(N, n_boot))
    e_boot = e_orth[:, None] * xi
    S_boot = W_orth.T @ e_boot
    T_boot = (S_boot * S_boot) / v_diag[:, None]
    max_boot = np.max(T_boot, axis=0)
    p_fwer = (1.0 + np.sum(max_boot[None, :] >= t_obs[:, None], axis=1)) / (n_boot + 1.0)
    return {"tuples": tuples, "t_obs": t_obs, "p_fwer": p_fwer, "min_p_fwer": float(np.min(p_fwer))}


def run_stepdown_binary_order_k_scan(
    X: np.ndarray,
    y: np.ndarray,
    order: int,
    Z_nuis_init: Optional[np.ndarray] = None,
    alpha: float = 0.05,
    max_steps: int = 5,
    n_boot: int = 400,
    seed: int = 0,
    ridge_init: float = 5.0,
) -> Dict:
    """Forward-Stagewise Step-Down SIM + Neyman-orthogonal order-k scan on {0,1}^L."""
    _, L = X.shape
    Xs = 2.0 * X.astype(np.float64) - 1.0
    Z_cur = Xs.copy() if Z_nuis_init is None else Z_nuis_init.copy()
    tuples = list(combinations(range(L), order))
    selected = []
    selected_set: Set[int] = set()

    for step in range(max_steps):
        oof = fit_oof_generic_sim(
            Z_cur, y, n_folds=5, n_knots=22, ridge_init=ridge_init, seed=seed + 37 * step, use_irls=False
        )
        res = run_binary_order_k_scan(
            X, y, order=order, Z_nuis=Z_cur, stratified_sim=True,
            n_boot=n_boot, seed=seed + 37 * step, oof_precomputed=oof,
        )
        p_vec = res["p_fwer"].copy()
        t_vec = res["t_obs"].copy()
        for s_idx in selected_set:
            p_vec[s_idx] = 2.0
            t_vec[s_idx] = -1.0
        best_idx = int(min(range(len(tuples)), key=lambda idx: (float(p_vec[idx]), -float(t_vec[idx]))))
        if p_vec[best_idx] > alpha:
            break
        selected.append(tuples[best_idx])
        selected_set.add(best_idx)
        tup = tuples[best_idx]
        col = Xs[:, tup[0]] * Xs[:, tup[1]] if order == 2 else Xs[:, tup[0]] * Xs[:, tup[1]] * Xs[:, tup[2]]
        Z_cur = np.column_stack([Z_cur, col])

    return {"tuples": tuples, "selected": selected}


def run_binary_order_4_scan_chunked(
    X: np.ndarray,
    y: np.ndarray,
    Z_nuis: np.ndarray,
    oof_precomputed: Optional[Dict] = None,
    n_boot: int = 300,
    ridge_init: float = 10.0,
    chunk_size: int = 364,
    seed: int = 0,
) -> Dict:
    """Memory-safe (<400 MB) vectorized Neyman-orthogonal order-4 scan across all C(L,4) 4-tuples."""
    N, L = X.shape
    Xs = 2.0 * X.astype(np.float64) - 1.0
    oof = (
        oof_precomputed
        if oof_precomputed is not None
        else fit_oof_sim_cfg(Z_nuis, y, n_folds=5, n_knots=22, max_iter=20, ridge_init=ridge_init, seed=seed)
    )
    psi, Q, e_orth = build_neyman_frame_fast(y, oof, n_strata_hinges=28)

    tuples = list(combinations(range(L), 4))
    M = len(tuples)
    rng = np.random.default_rng(seed + 44009)
    xi = rng.choice(np.array([-1.0, 1.0]), size=(N, n_boot))
    e_boot = e_orth[:, None] * xi

    t_obs = np.empty(M, dtype=np.float64)
    max_boot = np.zeros(n_boot, dtype=np.float64)

    for start in range(0, M, chunk_size):
        end = min(start + chunk_size, M)
        sub = tuples[start:end]
        m_sub = len(sub)
        W_sub = np.empty((N, m_sub), dtype=np.float64)
        for idx, (a, b, c, d) in enumerate(sub):
            W_sub[:, idx] = Xs[:, a] * Xs[:, b] * Xs[:, c] * Xs[:, d]
        Ww = psi[:, None] * W_sub
        W_orth = Ww - Q @ (Q.T @ Ww)
        s_obs = W_orth.T @ e_orth
        v_diag = np.maximum(np.sum((W_orth * e_orth[:, None]) ** 2, axis=0), 1e-12)
        t_obs[start:end] = (s_obs * s_obs) / v_diag

        S_boot = W_orth.T @ e_boot
        T_boot = (S_boot * S_boot) / v_diag[:, None]
        max_boot = np.maximum(max_boot, np.max(T_boot, axis=0))

    p_fwer = (1.0 + np.sum(max_boot[None, :] >= t_obs[:, None], axis=1)) / (n_boot + 1.0)
    return {"tuples": tuples, "t_obs": t_obs, "p_fwer": p_fwer, "min_p_fwer": float(np.min(p_fwer))}


# =============================================================================
# 7. 20-AA Orthogonal Biophysical Harmonic (+) 1-df B^perp SKAT
# =============================================================================

AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {a: i for i, a in enumerate(AA_ALPHABET)}
IDX_C = AA_TO_IDX["C"]

_RAW_AA_FEATS = {
    "A": (1.8, 88.6, 0.0, 0.0),
    "C": (2.5, 108.5, 0.0, 0.0),
    "D": (-3.5, 111.1, -1.0, 0.0),
    "E": (-3.5, 138.4, -1.0, 0.0),
    "F": (2.8, 189.9, 0.0, 1.0),
    "G": (-0.4, 60.1, 0.0, 0.0),
    "H": (-3.2, 153.2, 0.1, 0.4),
    "I": (4.5, 166.7, 0.0, 0.0),
    "K": (-3.9, 168.6, 1.0, 0.0),
    "L": (3.8, 166.7, 0.0, 0.0),
    "M": (1.9, 162.9, 0.0, 0.0),
    "N": (-3.5, 114.1, 0.0, 0.0),
    "P": (-1.6, 112.7, 0.0, 0.0),
    "Q": (-3.5, 143.8, 0.0, 0.0),
    "R": (-4.5, 173.4, 1.0, 0.0),
    "S": (-0.8, 89.0, 0.0, 0.0),
    "T": (-0.7, 116.1, 0.0, 0.0),
    "V": (4.2, 140.0, 0.0, 0.0),
    "W": (-0.9, 227.8, 0.0, 1.0),
    "Y": (-1.3, 193.6, 0.0, 1.0),
}
AA_FEAT_TABLE = np.array([_RAW_AA_FEATS[a] for a in AA_ALPHABET], dtype=np.float64)
AA_FEAT_TABLE = (AA_FEAT_TABLE - AA_FEAT_TABLE.mean(axis=0)) / AA_FEAT_TABLE.std(axis=0)


def encode_aa_additive_design(X: np.ndarray) -> np.ndarray:
    """Encode X in {0..19}^{N x L} as centered full additive one-hot design (dropping WT ref/site)."""
    _, L = X.shape
    cols = []
    for j in range(L):
        xj = X[:, j]
        ref = int(np.bincount(xj, minlength=20).argmax())
        for a in range(20):
            if a == ref:
                continue
            c = (xj == a).astype(np.float64)
            if c.sum() >= 2:
                cols.append(c - c.mean())
    return np.column_stack(cols)


def build_site_harmonic_bases(X: np.ndarray) -> List[np.ndarray]:
    """For each site j, construct L^2(q_j)-orthonormal r=4 biophysical contrast basis B_j (N x r_j)."""
    N, L = X.shape
    bases = []
    for j in range(L):
        F = AA_FEAT_TABLE[X[:, j]]
        Fc = F - F.mean(axis=0, keepdims=True)
        u, s, _ = np.linalg.svd(Fc, full_matrices=False)
        thresh = max(1e-8 * (float(s[0]) if len(s) > 0 else 1.0), 1e-10)
        keep = s > thresh
        bases.append(u[:, keep] * np.sqrt(N))
    return bases


def estimate_smooth_local_var(phi: np.ndarray, e_orth: np.ndarray, n_knots: int = 10) -> np.ndarray:
    """Smooth phi-conditional null variance v_loc(n) = E[e_orth^2 | phi_n]."""
    N = len(phi)
    e2 = e_orth * e_orth
    sig2_glob = float(np.mean(e2)) + 1e-12
    knots = make_quantile_knots(phi, n_knots=n_knots)
    H = np.column_stack([np.ones(N), eval_hinge_basis(phi, knots)])
    reg = np.eye(H.shape[1], dtype=np.float64) * 10.0
    reg[0, 0] = 0.0
    coef = np.linalg.solve(H.T @ H + reg, H.T @ e2)
    v_loc = np.clip(H @ coef, 0.20 * sig2_glob, 5.0 * sig2_glob)
    v_loc *= sig2_glob / (float(np.mean(v_loc)) + 1e-12)
    return v_loc


def eval_pair_harmonic_and_skat(
    X: np.ndarray,
    i: int,
    j: int,
    Bi: np.ndarray,
    Bj: np.ndarray,
    psi: np.ndarray,
    Q: np.ndarray,
    e_orth: np.ndarray,
    e_boot: np.ndarray,
    xi: np.ndarray,
    v_loc: np.ndarray,
    excluded_cells: Optional[Set[int]] = None,
    min_cell_n: int = 3,
    compute_harm: bool = True,
    compute_skat: bool = True,
) -> Dict:
    """Evaluate 16-df Biophysical Harmonic Wald and 1-df B^perp SKAT with `v_loc(phi)` studentization."""
    N = X.shape[0]
    n_boot = xi.shape[1]
    t_harm = 0.0
    tb_harm = np.zeros(n_boot, dtype=np.float64)
    Qh = np.zeros((N, 0), dtype=np.float64)

    if Bi.shape[1] > 0 and Bj.shape[1] > 0 and (compute_harm or compute_skat):
        H_ij = (Bi[:, :, None] * Bj[:, None, :]).reshape(N, Bi.shape[1] * Bj.shape[1])
        Hw = psi[:, None] * H_ij
        H_orth = Hw - Q @ (Q.T @ Hw)
        if compute_harm:
            t_harm, tb_harm = _sandwich_wald_and_boot(H_orth, e_orth, e_boot)
        if compute_skat and float(np.sum(H_orth * H_orth)) > 1e-10:
            Qh = fast_qr_orth(H_orth, rcond=1e-7)

    t_skat = 0.0
    tb_skat = np.zeros(n_boot, dtype=np.float64)
    top_cells: List[Tuple[int, float]] = []

    if compute_skat:
        if Qh.shape[1] > 0:
            e_perp = e_orth - Qh @ (Qh.T @ e_orth)
            eb_raw = e_perp[:, None] * xi
            eb_perp = eb_raw - Qh @ (Qh.T @ eb_raw)
        else:
            e_perp = e_orth
            eb_perp = e_perp[:, None] * xi

        codes = X[:, i] * 20 + X[:, j]
        cnts = np.bincount(codes, minlength=400)
        active_cells = np.flatnonzero(cnts >= min_cell_n)
        if excluded_cells:
            active_cells = np.array([c for c in active_cells if int(c) not in excluded_cells], dtype=np.int64)

        if len(active_cells) > 0:
            sig2_orth = float(np.mean(e_orth * e_orth)) + 1e-12
            sig2_perp = float(np.mean(e_perp * e_perp)) + 1e-12
            v_loc_p = v_loc * (sig2_perp / sig2_orth)
            u_obs = np.bincount(codes, weights=e_perp, minlength=400)[active_cells]
            v_cell = np.bincount(codes, weights=v_loc_p, minlength=400)[active_cells]
            denom = v_cell + sig2_perp
            z2_obs = (u_obs * u_obs) / denom
            t_skat = float(np.sum(np.maximum(0.0, z2_obs - 2.0) ** 2))

            order_c = np.argsort(-z2_obs)
            for oc in order_c[:3]:
                if z2_obs[oc] > 2.0:
                    top_cells.append((int(active_cells[oc]), float(z2_obs[oc])))

            remap = np.full(400, -1, dtype=np.int32)
            remap[active_cells] = np.arange(len(active_cells), dtype=np.int32)
            cid = remap[codes]
            keep_n = cid >= 0
            U_boot = np.zeros((len(active_cells), n_boot), dtype=np.float64)
            np.add.at(U_boot, cid[keep_n], eb_perp[keep_n])
            Z2_boot = (U_boot * U_boot) / denom[:, None]
            tb_skat = np.sum(np.maximum(0.0, Z2_boot - 2.0) ** 2, axis=0)

    return {
        "t_harm": t_harm,
        "tb_harm": tb_harm,
        "t_skat": t_skat,
        "tb_skat": tb_skat,
        "top_cells": top_cells,
    }


def _build_aa_absorption_cols(
    X: np.ndarray,
    bases: List[np.ndarray],
    pair: Tuple[int, int],
    mode: str,
    cells: List[int],
) -> np.ndarray:
    """Build centered nuisance columns to absorb a winning Harmonic pair or B^perp spike cell(s)."""
    N = X.shape[0]
    i, j = pair
    if mode == "harm":
        Bi, Bj = bases[i], bases[j]
        H_ij = (Bi[:, :, None] * Bj[:, None, :]).reshape(N, Bi.shape[1] * Bj.shape[1])
        H_ij = H_ij - H_ij.mean(axis=0, keepdims=True)
        return fast_qr_orth(H_ij, rcond=1e-6) * np.sqrt(N)
    codes = X[:, i] * 20 + X[:, j]
    cols = []
    for c in cells:
        col = (codes == c).astype(np.float64)
        col -= col.mean()
        sd = float(np.std(col))
        if sd > 1e-10:
            cols.append(col / sd)
    if not cols:
        return np.zeros((N, 0), dtype=np.float64)
    return np.column_stack(cols)


def _scan_all_pairs_aa(
    X: np.ndarray,
    y: np.ndarray,
    Z_cur: np.ndarray,
    bases: List[np.ndarray],
    pairs: List[Tuple[int, int]],
    harm_done: Set[int],
    skat_absorbed_cells: Dict[int, Set[int]],
    n_boot: int = 200,
    n_folds: int = 5,
    max_iter: int = 8,
    ridge_init: float = 10.0,
    min_cell_n: int = 3,
    seed: int = 0,
    n_strata_hinges: int = 22,
) -> Dict:
    N = X.shape[0]
    P = len(pairs)
    oof = fit_oof_sim_cfg(
        Z_cur, y, n_folds=n_folds, n_knots=20, max_iter=max_iter, ridge_init=ridge_init, seed=seed
    )
    psi, Q, e_orth = build_neyman_frame_fast(y, oof, n_strata_hinges=n_strata_hinges)
    v_loc = estimate_smooth_local_var(oof["phi_oof"], e_orth, n_knots=10)

    xi = np.random.default_rng(seed + 17001).choice(np.array([-1.0, 1.0]), size=(N, n_boot))
    e_boot = e_orth[:, None] * xi

    t_harm = np.zeros(P, dtype=np.float64)
    max_b_harm = np.zeros(n_boot, dtype=np.float64)
    t_skat = np.zeros(P, dtype=np.float64)
    max_b_skat = np.zeros(n_boot, dtype=np.float64)
    top_cells_map: Dict[int, List[Tuple[int, float]]] = {}

    for idx, (i, j) in enumerate(pairs):
        do_h = idx not in harm_done
        excl = skat_absorbed_cells.get(idx, set())
        out = eval_pair_harmonic_and_skat(
            X, i, j, bases[i], bases[j], psi, Q, e_orth, e_boot, xi, v_loc,
            excluded_cells=excl, min_cell_n=min_cell_n,
            compute_harm=do_h, compute_skat=True,
        )
        if do_h:
            t_harm[idx] = out["t_harm"]
            max_b_harm = np.maximum(max_b_harm, out["tb_harm"])
        t_skat[idx] = out["t_skat"]
        max_b_skat = np.maximum(max_b_skat, out["tb_skat"])
        top_cells_map[idx] = out["top_cells"]

    p_harm = np.ones(P, dtype=np.float64)
    for idx in range(P):
        if idx not in harm_done:
            p_harm[idx] = (1.0 + np.sum(max_b_harm >= t_harm[idx])) / (n_boot + 1.0)
    p_skat = (1.0 + np.sum(max_b_skat[None, :] >= t_skat[:, None], axis=1)) / (n_boot + 1.0)
    p_unif = np.minimum(1.0, 2.0 * np.minimum(p_harm, p_skat))

    return {
        "t_harm": t_harm,
        "p_harm": p_harm,
        "t_skat": t_skat,
        "p_skat": p_skat,
        "p_unif": p_unif,
        "q95_boot_harm": max(float(np.quantile(max_b_harm, 0.95)), 1e-12),
        "q95_boot_skat": max(float(np.quantile(max_b_skat, 0.95)), 1e-12),
        "top_cells_map": top_cells_map,
    }


def run_stepdown_aa_harmonic_skat(
    X: np.ndarray,
    y: np.ndarray,
    alpha: float = 0.05,
    max_steps: int = 5,
    n_boot: int = 200,
    n_folds: int = 5,
    max_iter: int = 8,
    ridge_init: float = 10.0,
    min_cell_n: int = 3,
    seed: int = 0,
) -> Dict:
    """Mode-Aware Forward-Stagewise Step-Down Harmonic (r=4) + B^perp SKAT on Sigma_20^L."""
    pairs = list(combinations(range(X.shape[1]), 2))
    bases = build_site_harmonic_bases(X)
    Z_cur = encode_aa_additive_design(X)

    harm_done: Set[int] = set()
    skat_absorbed_cells: Dict[int, Set[int]] = {}
    selected: List[Dict] = []
    step0_scan: Optional[Dict] = None

    for step in range(max_steps):
        sc = _scan_all_pairs_aa(
            X, y, Z_cur, bases, pairs, harm_done, skat_absorbed_cells,
            n_boot=n_boot, n_folds=n_folds, max_iter=max_iter,
            ridge_init=ridge_init, min_cell_n=min_cell_n, seed=seed + 53 * step,
        )
        if step == 0:
            step0_scan = sc

        q95_h = sc["q95_boot_harm"]
        q95_s = sc["q95_boot_skat"]
        exc_h = np.array([
            (float(sc["t_harm"][idx]) / q95_h) if (idx not in harm_done) else -1.0
            for idx in range(len(pairs))
        ], dtype=np.float64)
        exc_s = sc["t_skat"] / q95_s
        exc_ratio = np.where(
            sc["p_harm"] < sc["p_skat"],
            exc_h,
            np.where(sc["p_skat"] < sc["p_harm"], exc_s, np.maximum(exc_h, exc_s)),
        )
        best_idx = int(min(range(len(pairs)), key=lambda idx: (float(sc["p_unif"][idx]), -float(exc_ratio[idx]))))
        best_p = float(sc["p_unif"][best_idx])
        if best_p > alpha:
            break

        ph = float(sc["p_harm"][best_idx])
        ps = float(sc["p_skat"][best_idx])
        if ph < ps or (ph == ps and (best_idx not in harm_done) and float(exc_h[best_idx]) >= float(exc_s[best_idx])):
            mode = "harm"
            cells_to_absorb: List[int] = []
            harm_done.add(best_idx)
        else:
            mode = "skat"
            tc = sc["top_cells_map"].get(best_idx, [])
            if not tc:
                break
            cells_to_absorb = [tc[0][0]]
            if len(tc) >= 2 and tc[1][1] > 6.0:
                cells_to_absorb.append(tc[1][0])
            skat_absorbed_cells.setdefault(best_idx, set()).update(cells_to_absorb)

        new_cols = _build_aa_absorption_cols(X, bases, pairs[best_idx], mode, cells_to_absorb)
        if new_cols.shape[1] == 0:
            break
        Z_cur = np.column_stack([Z_cur, new_cols])
        selected.append({
            "step": step,
            "pair_idx": best_idx,
            "pair": pairs[best_idx],
            "mode": mode,
            "cells": cells_to_absorb,
            "p_unif": best_p,
            "p_harm": ph,
            "p_skat": ps,
            "t_harm": float(sc["t_harm"][best_idx]),
            "t_skat": float(sc["t_skat"][best_idx]),
        })

    return {"pairs": pairs, "selected": selected, "step0_scan": step0_scan}


def _confirm_candidates_loo_on_holdout(
    X_ho: np.ndarray,
    y_ho: np.ndarray,
    candidates: List[Dict],
    alpha_half: float = 0.025,
    n_boot: int = 300,
    n_folds: int = 3,
    max_iter: int = 8,
    ridge_init: float = 10.0,
    min_cell_n: int = 3,
    seed: int = 0,
) -> List[Dict]:
    if not candidates:
        return []
    N_ho = X_ho.shape[0]
    Z1_ho = encode_aa_additive_design(X_ho)
    bases_ho = build_site_harmonic_bases(X_ho)
    cand_cols = [
        _build_aa_absorption_cols(X_ho, bases_ho, c["pair"], c["mode"], c["cells"])
        for c in candidates
    ]

    m = len(candidates)
    thresh = alpha_half / float(m)
    confirmed: List[Dict] = []

    for k, cand in enumerate(candidates):
        other_blocks = [cand_cols[q] for q in range(m) if q != k and cand_cols[q].shape[1] > 0]
        Z_minus_k = np.column_stack([Z1_ho] + other_blocks) if other_blocks else Z1_ho
        oof = fit_oof_sim_cfg(
            Z_minus_k, y_ho, n_folds=n_folds, n_knots=18, max_iter=max_iter, ridge_init=ridge_init, seed=seed + 31 * k
        )
        psi, Q, e_orth = build_neyman_frame_fast(y_ho, oof, n_strata_hinges=18)
        v_loc = estimate_smooth_local_var(oof["phi_oof"], e_orth, n_knots=8)

        xi = np.random.default_rng(seed + 91001 + 31 * k).choice(np.array([-1.0, 1.0]), size=(N_ho, n_boot))
        e_boot = e_orth[:, None] * xi

        i, j = cand["pair"]
        out = eval_pair_harmonic_and_skat(
            X_ho, i, j, bases_ho[i], bases_ho[j], psi, Q, e_orth, e_boot, xi, v_loc,
            excluded_cells=None, min_cell_n=min_cell_n,
            compute_harm=(cand["mode"] == "harm"),
            compute_skat=(cand["mode"] == "skat"),
        )
        t_o, tb = (out["t_harm"], out["tb_harm"]) if cand["mode"] == "harm" else (out["t_skat"], out["tb_skat"])
        p_ho = float((1.0 + np.sum(tb >= t_o)) / (n_boot + 1.0))
        if p_ho <= thresh:
            c_copy = dict(cand)
            c_copy["p_ho"] = p_ho
            c_copy["p_ho_adj"] = min(1.0, p_ho * 2.0 * m)
            confirmed.append(c_copy)
    return confirmed


def run_cross_split_stepdown_aa(
    X: np.ndarray,
    y: np.ndarray,
    alpha: float = 0.05,
    alpha_screen: float = 0.10,
    max_steps: int = 5,
    n_boot_screen: int = 150,
    n_boot_confirm: int = 250,
    ridge_init: float = 10.0,
    min_cell_n: int = 3,
    seed: int = 0,
) -> Dict:
    """Two-Fold Leave-One-Out Cross-Split Selective-Inference Step-Down (LOO-CS)."""
    N = X.shape[0]
    rng = np.random.default_rng(seed + 5555)
    perm = rng.permutation(N)
    half = N // 2
    idx_a, idx_b = perm[:half], perm[half:]

    res_a = run_stepdown_aa_harmonic_skat(
        X[idx_a], y[idx_a], alpha=alpha_screen, max_steps=max_steps,
        n_boot=n_boot_screen, n_folds=3, max_iter=6, ridge_init=ridge_init, min_cell_n=min_cell_n, seed=seed + 101,
    )
    res_b = run_stepdown_aa_harmonic_skat(
        X[idx_b], y[idx_b], alpha=alpha_screen, max_steps=max_steps,
        n_boot=n_boot_screen, n_folds=3, max_iter=6, ridge_init=ridge_init, min_cell_n=min_cell_n, seed=seed + 202,
    )

    conf_ab = _confirm_candidates_loo_on_holdout(
        X[idx_b], y[idx_b], res_a["selected"], alpha_half=alpha / 2.0,
        n_boot=n_boot_confirm, n_folds=3, max_iter=6, ridge_init=ridge_init, min_cell_n=min_cell_n, seed=seed + 303,
    )
    conf_ba = _confirm_candidates_loo_on_holdout(
        X[idx_a], y[idx_a], res_b["selected"], alpha_half=alpha / 2.0,
        n_boot=n_boot_confirm, n_folds=3, max_iter=6, ridge_init=ridge_init, min_cell_n=min_cell_n, seed=seed + 404,
    )

    best_by_key: Dict[Tuple[Tuple[int, int], str], Dict] = {}
    for c in conf_ab + conf_ba:
        key = (c["pair"], c["mode"])
        if key not in best_by_key or c["p_ho_adj"] < best_by_key[key]["p_ho_adj"]:
            best_by_key[key] = c

    return {
        "confirmed": list(best_by_key.values()),
        "n_screen_a": len(res_a["selected"]),
        "n_screen_b": len(res_b["selected"]),
        "n_confirmed": len(best_by_key),
    }


# =============================================================================
# 8. Strictly Fenced Exploratory Appendix (`[EXPLORATORY — NOT FWER-CALIBRATED]`)
# =============================================================================

def _nnls_qr(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Exact NNLS via thin QR reduction of [A, b]."""
    n, k = A.shape
    if n <= k + 1:
        coef, _ = nnls(A, b)
        return coef
    R_ab = np.linalg.qr(np.column_stack([A, b]), mode="r")
    coef, _ = nnls(R_ab[:k, :k], R_ab[:k, k])
    return coef


def _fit_weighted_monotone_sim(
    Z: np.ndarray,
    y: np.ndarray,
    w_obs: np.ndarray,
    beta_init: Optional[np.ndarray] = None,
    n_knots: int = 28,
    max_iter: int = 25,
    ridge_init: float = 1.0,
) -> Dict:
    N, P = Z.shape
    w = np.asarray(w_obs, dtype=np.float64)
    w_max = float(np.max(w)) if N > 0 else 0.0
    if w_max <= 0.0:
        w = np.ones(N, dtype=np.float64)
        active = np.ones(N, dtype=bool)
    else:
        active = w > 1e-8 * w_max
        if not np.any(active):
            w = np.ones(N, dtype=np.float64)
            active = np.ones(N, dtype=bool)
        else:
            w = w / float(np.mean(w[active]))
    w_sum = max(float(np.sum(w)), 1e-12)
    sw = np.sqrt(w)
    y = np.asarray(y, dtype=np.float64)
    y_mean = float(np.sum(w * y) / w_sum)
    yc_w = sw * (y - y_mean)
    z_wmean = (w @ Z) / w_sum
    Zc = Z - z_wmean[None, :]
    Zw = sw[:, None] * Zc

    beta = (
        np.asarray(beta_init, dtype=np.float64).copy()
        if beta_init is not None
        else np.linalg.solve(Zw.T @ Zw + ridge_init * np.eye(P), Zw.T @ yc_w)
    )
    phi0 = Zc @ beta
    if np.std(phi0[active]) > 1e-10 and np.std(y[active]) > 1e-10 and np.corrcoef(phi0[active], y[active])[0, 1] < 0:
        beta = -beta

    def fit_g(b: np.ndarray):
        phi_raw = Zc @ b
        mu_p = float(np.sum(w * phi_raw) / w_sum)
        var_p = float(np.sum(w * (phi_raw - mu_p) ** 2) / w_sum)
        sd_p = max(float(np.sqrt(max(var_p, 0.0))), 1e-10)
        phi = (phi_raw - mu_p) / sd_p
        knots = make_quantile_knots(phi[active], n_knots=n_knots)
        I_mat, M_mat = eval_ispline_basis(phi, knots)
        I_wmean = (w @ I_mat) / w_sum
        coef = _nnls_qr(sw[:, None] * (I_mat - I_wmean[None, :]), yc_w)
        c0 = y_mean - float(I_wmean @ coef)
        yhat = c0 + I_mat @ coef
        deriv = M_mat @ coef
        mse_w = float(np.sum(w * (y - yhat) ** 2) / w_sum)
        return phi, mu_p, sd_p, knots, c0, coef, yhat, deriv, mse_w

    phi, _, sd_p, _, _, _, yhat, deriv, mse_w = fit_g(beta)
    beta = beta / sd_p

    for _ in range(max_iter):
        r = y - yhat
        d_cap = np.minimum(deriv, np.quantile(deriv[active], 0.99) + 1e-8)
        J = (sw * d_cap)[:, None] * Zc
        JtJ = J.T @ J
        ds = float(np.trace(JtJ)) / max(P, 1)
        if ds < 1e-14:
            break
        Jtr = J.T @ (sw * r)
        improved = False
        for damp in (1e-2, 1e-1, 1.0):
            try:
                step = np.linalg.solve(JtJ + (damp * ds + 1e-6) * np.eye(P), Jtr)
            except np.linalg.LinAlgError:
                continue
            for alpha in (1.0, 0.5, 0.25):
                b_try = beta + alpha * step
                res_try = fit_g(b_try)
                if res_try[8] < mse_w * (1.0 - 1e-7):
                    phi, _, sd_p, _, _, _, yhat, deriv, mse_w = res_try
                    beta = b_try / sd_p
                    improved = True
                    break
            if improved:
                break
        if not improved:
            break

    return {"beta": beta, "z_wmean": z_wmean, "phi": phi, "yhat": yhat, "deriv": deriv}


def _solve_alpha_eiv_huber_vec(
    e1: np.ndarray,
    e2: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    c12: np.ndarray,
    delta_h: float = 2.0,
    n_irls: int = 12,
    clip_bound: float = 10.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    is_1d = e1.ndim == 1
    if is_1d:
        e1 = e1[:, None]
        e2 = e2[:, None]
    _, B = e1.shape
    v1_c, v2_c, c12_c = v1[:, None], v2[:, None], c12[:, None]
    den0 = np.sum(e1 * e1 - v1_c, axis=0)
    num0 = np.sum(e1 * e2 - c12_c, axis=0)
    a = np.where(den0 > 1e-8, num0 / np.maximum(den0, 1e-8), 1.0)
    strong = np.abs(e1) > 2.5 * np.sqrt(np.maximum(v1_c, 1e-12))
    for b in range(B):
        if int(np.sum(strong[:, b])) >= 2:
            a[b] = float(np.median(e2[strong[:, b], b] / e1[strong[:, b], b]))
    a = np.clip(a, -clip_bound, clip_bound)

    converged = np.zeros(B, dtype=bool)
    for _ in range(n_irls):
        r = e2 - a[None, :] * e1
        va = np.maximum(v2_c + (a[None, :] ** 2) * v1_c - 2.0 * a[None, :] * c12_c, 1e-12)
        z = np.abs(r) / np.sqrt(va)
        h_w = np.where(z <= delta_h, 1.0, delta_h / np.maximum(z, 1e-12))
        w = h_w / va
        num = np.sum(w * (e1 * e2 - c12_c), axis=0)
        den = np.sum(w * (e1 * e1 - v1_c), axis=0)
        valid = den > 1e-6
        a_new = np.where(valid, np.clip(num / np.where(valid, den, 1.0), -clip_bound, clip_bound), a)
        converged |= np.abs(a_new - a) < 1e-6
        a = a_new
        if np.all(converged):
            break
    clipped = np.abs(a) >= (clip_bound - 1e-6)
    if is_1d:
        return float(a[0]), bool(converged[0]), bool(clipped[0])
    return a, converged, clipped


def exploratory_matched_fisher_dd(
    X: np.ndarray,
    y1: np.ndarray,
    y2: np.ndarray,
    n_boot: int = 400,
    sv_rel_thresh: float = 0.15,
    w_cap_mult: float = 10.0,
    seed: int = 0,
) -> Dict:
    """[EXPLORATORY — NOT FWER-CALIBRATED] First-order Matched-Fisher Projection + Boot-Alpha dd.

    Explicitly NOT FWER-calibrated at low alpha_hat or under shared k>=3 (T06-S29..S34, T06-S60).
    Excluded from confirmatory `__all__`; outputs are exploratory rankings only.
    """
    N, L = X.shape
    Xs = 2.0 * X.astype(np.float64) - 1.0
    pairs = list(combinations(range(L), 2))
    P = len(pairs)
    Z12 = np.column_stack([Xs] + [Xs[:, i] * Xs[:, j] for i, j in pairs])
    Z12c0 = Z12 - Z12.mean(axis=0, keepdims=True)

    m1_p = fit_monotone_sim(Z12c0, y1, n_knots=24, max_iter=25, ridge_init=1.0, use_irls=False)
    m2_p = fit_monotone_sim(Z12c0, y2, n_knots=24, max_iter=25, ridge_init=1.0, use_irls=False)
    _, _, d1_p, sig1_p = predict_monotone_sim(m1_p, Z12c0)
    _, _, d2_p, sig2_p = predict_monotone_sim(m2_p, Z12c0)

    d1_c = np.minimum(d1_p, np.quantile(d1_p, 0.99) + 1e-8)
    d2_c = np.minimum(d2_p, np.quantile(d2_p, 0.99) + 1e-8)
    w1_p = (d1_c / np.maximum(sig1_p, 1e-8)) ** 2
    w2_p = (d2_c / np.maximum(sig2_p, 1e-8)) ** 2
    w1_p /= float(np.mean(w1_p)) + 1e-12
    w2_p /= float(np.mean(w2_p)) + 1e-12
    w_sh0 = (2.0 * w1_p * w2_p) / (w1_p + w2_p + 1e-12)
    pos_med = float(np.median(w_sh0[w_sh0 > 1e-6])) if np.any(w_sh0 > 1e-6) else 1.0
    active = w_sh0 >= 0.03 * pos_med
    if int(np.sum(active)) < max(L + P + 20, 50):
        active = np.ones(N, dtype=bool)

    Z_act_c = Z12[active] - Z12[active].mean(axis=0, keepdims=True)
    _, S_z, Vt_z = np.linalg.svd(Z_act_c, full_matrices=False)
    rk_z = max(int(np.sum(S_z > sv_rel_thresh * S_z[0])), 2)
    B_id = Vt_z[:rk_z].T
    pair_ident = np.sum(B_id * B_id, axis=1)[L:] > 0.90
    Z_red = Z12 @ B_id

    wm1 = np.where(active, (1.0 / np.maximum(sig1_p, 1e-8)) ** 2 * (w2_p / (w1_p + w2_p + 1e-12)), 0.0)
    wm2 = np.where(active, (1.0 / np.maximum(sig2_p, 1e-8)) ** 2 * (w1_p / (w1_p + w2_p + 1e-12)), 0.0)
    wm1 = np.minimum(wm1, w_cap_mult * float(np.median(wm1[active])) + 1e-12)
    wm2 = np.minimum(wm2, w_cap_mult * float(np.median(wm2[active])) + 1e-12)

    m1 = _fit_weighted_monotone_sim(Z_red, y1, wm1, beta_init=B_id.T @ m1_p["beta"], n_knots=28, max_iter=25)
    m2 = _fit_weighted_monotone_sim(Z_red, y2, wm2, beta_init=B_id.T @ m2_p["beta"], n_knots=28, max_iter=25)

    def _local_sig(phi: np.ndarray, r: np.ndarray) -> np.ndarray:
        r2 = r * r
        kn = make_quantile_knots(phi[active], n_knots=10)
        H = np.column_stack([np.ones(N), eval_hinge_basis(phi, kn)])
        Ha = H[active]
        med = float(np.median(r2[active])) + 1e-10
        reg = np.eye(Ha.shape[1], dtype=np.float64) * 5.0
        reg[0, 0] = 0.0
        coef = np.linalg.solve(Ha.T @ Ha + reg, Ha.T @ np.log(r2[active] + 0.05 * med))
        s2 = np.exp(np.clip(H @ coef, -20.0, 20.0))
        scale = float(np.median(r2[active] / np.maximum(s2[active], 1e-12)))
        if not np.isfinite(scale) or scale <= 1e-12:
            scale = 1.0
        return np.sqrt(np.maximum(scale * s2, 1e-3 * float(np.var(r[active])) + 1e-10))

    sig1 = _local_sig(m1["phi"], y1 - m1["yhat"])
    sig2 = _local_sig(m2["phi"], y2 - m2["yhat"])
    d1 = np.minimum(m1["deriv"], np.quantile(m1["deriv"][active], 0.99) + 1e-8)
    d2 = np.minimum(m2["deriv"], np.quantile(m2["deriv"][active], 0.99) + 1e-8)

    w1 = np.where(active, (d1 / sig1) ** 2, 0.0)
    w2 = np.where(active, (d2 / sig2) ** 2, 0.0)
    w1n = w1 / (float(np.mean(w1[active])) + 1e-12)
    w2n = w2 / (float(np.mean(w2[active])) + 1e-12)
    denom_w = w1n + w2n + 1e-12
    w_sh = np.where(active, (w1n * w2n) / denom_w, 0.0)
    mult1 = np.where(active, (1.0 / sig1) * np.sqrt(w2n / denom_w), 0.0)
    mult2 = np.where(active, (1.0 / sig2) * np.sqrt(w1n / denom_w), 0.0)

    def _matched_inf(m: Dict, y: np.ndarray, mult: np.ndarray, d: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        w_sum = max(float(np.sum(w_sh)), 1e-12)
        Zc = Z_red - ((w_sh @ Z_red) / w_sum)[None, :]
        J_param = (mult * d)[:, None] * Zc
        kn = make_quantile_knots(m["phi"][active], n_knots=28)
        J_nuis = mult[:, None] * np.column_stack([np.ones(N), eval_hinge_basis(m["phi"], kn)])
        Qn = fast_qr_orth(J_nuis, rcond=1e-8)

        J_orth = J_param - Qn @ (Qn.T @ J_param)
        e_raw = mult * (y - m["yhat"])
        e_orth = e_raw - Qn @ (Qn.T @ e_raw)

        c_vec = (Zc.T @ (w_sh * (Zc @ m["beta"]))) / w_sum
        c_norm = float(np.linalg.norm(c_vec))
        if c_norm > 1e-12:
            _, _, vt = np.linalg.svd((c_vec / c_norm)[None, :], full_matrices=True)
            Q_T = vt[1:].T
        else:
            Q_T = np.eye(Zc.shape[1], dtype=np.float64)

        J_T = J_orth @ Q_T
        H_T = J_T.T @ J_T
        reg = 1e-6 * float(np.trace(H_T)) / max(H_T.shape[0], 1)
        H_T_inv = np.linalg.inv(H_T + reg * np.eye(H_T.shape[0]))
        JH_T = J_T @ H_T_inv
        hc3 = 1.0 / np.maximum(1.0 - (np.sum(Qn * Qn, axis=1) + np.sum(JH_T * J_T, axis=1)), 0.25)

        beta_red = m["beta"] + Q_T @ (H_T_inv @ (J_T.T @ e_orth))
        sd_b = float(np.sqrt(max(float(np.sum(w_sh * (Zc @ beta_red) ** 2) / w_sum), 0.0)))
        beta_red = beta_red / max(sd_b, 1e-12)
        eta_pairs = B_id[L:, :] @ beta_red
        Psi_pairs = ((JH_T @ Q_T.T) * (e_orth * hc3)[:, None] / max(sd_b, 1e-12)) @ B_id[L:, :].T
        return eta_pairs, Psi_pairs

    eta1, Psi1 = _matched_inf(m1, y1, mult1, d1)
    eta2, Psi2 = _matched_inf(m2, y2, mult2, d2)

    id_idx = np.flatnonzero(pair_ident)
    if len(id_idx) == 0:
        return {
            "status": "[EXPLORATORY — NOT FWER-CALIBRATED]",
            "confirmatory_fwer_calibrated": False,
            "pairs": pairs,
            "ident_mask": pair_ident,
            "n_ident": 0,
            "t_obs": np.zeros(P),
            "p_fwer": np.ones(P),
            "min_p_fwer": 1.0,
        }

    e1, e2 = eta1[id_idx], eta2[id_idx]
    P1, P2 = Psi1[:, id_idx], Psi2[:, id_idx]
    v1 = np.sum(P1 * P1, axis=0)
    v2 = np.sum(P2 * P2, axis=0)
    c12 = np.sum(P1 * P2, axis=0)

    a_hat, _, _ = _solve_alpha_eiv_huber_vec(e1, e2, v1, v2, c12)
    a_hat = float(a_hat)
    r_obs = e2 - a_hat * e1
    Psi_r = P2 - a_hat * P1
    v_obs = np.maximum(np.sum(Psi_r * Psi_r, axis=0), 1e-12)
    t_id = (r_obs * r_obs) / v_obs

    xi = np.random.default_rng(seed + 77003).choice(np.array([-1.0, 1.0]), size=(N, n_boot))
    Z1_b = P1.T @ xi
    Z2_b = P2.T @ xi
    e1_b = e1[:, None] + Z1_b
    e2_b = (a_hat * e1)[:, None] + Z2_b
    a_b, _, _ = _solve_alpha_eiv_huber_vec(e1_b, e2_b, v1, v2, c12)

    r_b = e2_b - a_b[None, :] * e1_b
    # Note: approximate variance v_boot = v2 + a_b^2*v1 - 2*a_b*c12 omits IF of a_b (exploratory!)
    v_b = np.maximum(v2[:, None] + (a_b[None, :] ** 2) * v1[:, None] - 2.0 * a_b[None, :] * c12[:, None], 1e-12)
    max_b = np.max((r_b * r_b) / v_b, axis=0)
    p_id = (1.0 + np.sum(max_b[None, :] >= t_id[:, None], axis=1)) / (n_boot + 1.0)

    t_obs = np.zeros(P, dtype=np.float64)
    p_fwer = np.ones(P, dtype=np.float64)
    t_obs[id_idx] = t_id
    p_fwer[id_idx] = p_id
    return {
        "status": "[EXPLORATORY — NOT FWER-CALIBRATED]",
        "confirmatory_fwer_calibrated": False,
        "pairs": pairs,
        "ident_mask": pair_ident,
        "n_ident": int(len(id_idx)),
        "rk_z": int(rk_z),
        "alpha_hat": a_hat,
        "t_obs": t_obs,
        "p_fwer": p_fwer,
        "min_p_fwer": float(np.min(p_id)),
    }


__all__ = [
    "AA_ALPHABET",
    "AA_FEAT_TABLE",
    "AA_TO_IDX",
    "IDX_C",
    "_fast_orthonormal_basis",
    "_pair_interaction_cols",
    "_sandwich_wald_and_boot",
    "_triad_interaction_cols",
    "build_dynamic_fairness_note",
    "build_dynamic_scope_note",
    "build_neyman_frame_fast",
    "build_neyman_orthogonal_frame",
    "build_site_harmonic_bases",
    "clopper_pearson_ci",
    "compute_wald_mde80",
    "encode_aa_additive_design",
    "encode_additive_design",
    "estimate_smooth_local_var",
    "eval_hinge_basis",
    "eval_ispline_basis",
    "eval_pair_harmonic_and_skat",
    "fast_qr_orth",
    "fit_monotone_sim",
    "fit_monotone_sim_block_ridge",
    "fit_oof_adaptive_k3_sim",
    "fit_oof_generic_sim",
    "fit_oof_sim",
    "fit_oof_sim_cfg",
    "make_cv_folds",
    "make_quantile_knots",
    "paired_fold_r2_diff",
    "per_fold_r2",
    "per_obs_paired_se_test",
    "predict_monotone_sim",
    "rate_with_ci",
    "run_binary_order_4_scan_chunked",
    "run_binary_order_k_scan",
    "run_cross_split_stepdown_aa",
    "run_ge_weft",
    "run_ge_weft_3way_stepdown",
    "run_ge_weft_stepdown",
    "run_stepdown_aa_harmonic_skat",
    "run_stepdown_binary_order_k_scan",
]
