"""Unified Fair Incumbent Baselines Across DNA, RNA & Protein Domains.

Consolidates:
  - Track 04 (`04_weft_scalefree`): `run_weft_anova` (raw & Log-ANOVA), `run_carlson_rank_inversion`
    (raw & WEFT LD-balanced 2x2 rank-inversion test).
  - Track 06 (`06_weft_protdd`): Exact FWHT-CG `vcregression` (`fit_vcregression`, `cv_vcregression_r2`),
    2-state & joint 3-state thermodynamic `MoCHI` (`fit_mochi_2state`, `cv_mochi_2state`,
    `fit_mochi_3state_joint`, `run_mochi_3state_joint_dd`), and `verify_incumbent_exactness`.
  - Track 01 (`01_weft_skeleton`): `fit_plmdca_scores` and `fit_plmdca_triplet_edges` (zero-sum gauge
    L2-pseudolikelihood + APC).
  - Strictly fenced `[EXPLORATORY — NOT FWER-CALIBRATED]` Omicron mAb epitope MWU helper
    (`exploratory_epitope_rank_concentration`, excluded from confirmatory `__all__`).
"""

from __future__ import annotations

import math
from itertools import combinations
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from scipy.optimize import minimize, nnls
from scipy.special import comb, expit
from scipy.stats import hypergeom, mannwhitneyu, norm
from sklearn.linear_model import LogisticRegression

from weft_scalefree.conjoint import compute_pair_cell_stats
from weft_scalefree.sim_ho import (
    _fast_orthonormal_basis,
    _pair_interaction_cols,
    _sandwich_wald_and_boot,
    encode_additive_design,
)


# =============================================================================
# 1. Track 04 Baselines: WEFT ANOVA (Raw / Log) & Carlson 2x2 Rank-Inversion
# =============================================================================

def run_weft_anova(
    X: np.ndarray,
    y: np.ndarray,
    n_boot: int = 400,
    seed: int = 0,
    log_transform: bool = False,
    xi: Optional[np.ndarray] = None,
    Z_extra: Optional[np.ndarray] = None,
) -> Dict:
    """Standard WEFT raw-scale (or log-scale) Order-2 Wald + wild bootstrap baseline."""
    N, L = X.shape
    y_use = np.asarray(y, dtype=np.float64)
    if log_transform:
        ymin = float(np.min(y_use))
        shift = (1e-3 * max(float(np.std(y_use)), 1.0) - ymin) if ymin <= 0 else 0.0
        y_use = np.log(y_use + shift)

    Z = encode_additive_design(X)
    if Z_extra is not None and Z_extra.shape[1] > 0:
        Ze = np.asarray(Z_extra, dtype=np.float64)
        Ze = Ze - Ze.mean(axis=0, keepdims=True)
        Z = np.column_stack([Z, Ze])
    U = np.column_stack([np.ones(N), Z])
    Q = _fast_orthonormal_basis(U, tol=1e-9)
    h_lev = np.sum(Q * Q, axis=1)
    hc2 = 1.0 / np.sqrt(np.maximum(1.0 - h_lev, 0.25))
    e_orth = (y_use - Q @ (Q.T @ y_use)) * hc2

    if xi is None:
        rng = np.random.default_rng(seed + 30013)
        xi = rng.choice(np.array([-1, 1], dtype=np.int8), size=(N, n_boot))
    B = xi.shape[1]

    pairs = [(i, j) for i in range(L) for j in range(i + 1, L)]
    P = len(pairs)
    t_obs = np.zeros(P, dtype=np.float64)
    max_boot = np.zeros(B, dtype=np.float64)

    for idx, (i, j) in enumerate(pairs):
        W = _pair_interaction_cols(X, i, j)
        W_orth = W - Q @ (Q.T @ W)
        to, tb = _sandwich_wald_and_boot(W_orth, e_orth, xi=xi)
        t_obs[idx] = to
        max_boot = np.maximum(max_boot, tb)

    p_fwer = (1.0 + np.sum(max_boot[None, :] >= t_obs[:, None], axis=1)) / (B + 1.0)
    return {
        "pairs": pairs,
        "t_obs": t_obs,
        "p_fwer": p_fwer,
        "min_p_fwer": float(np.min(p_fwer)),
    }


def _carlson_2x2_stat(mu: np.ndarray, var: np.ndarray) -> float:
    """Carlson-style 2x2 rank-inversion statistic across all 36 2x2 submatrices."""
    best = 0.0
    for a1 in range(4):
        for a2 in range(a1 + 1, 4):
            for b1 in range(4):
                for b2 in range(b1 + 1, 4):
                    m11, m12 = mu[a1, b1], mu[a1, b2]
                    m21, m22 = mu[a2, b1], mu[a2, b2]
                    v11, v12 = var[a1, b1], var[a1, b2]
                    v21, v22 = var[a2, b1], var[a2, b2]
                    zr1 = (m11 - m12) / np.sqrt(v11 + v12)
                    zr2 = (m22 - m21) / np.sqrt(v22 + v21)
                    s_r = max(min(zr1, zr2), min(-zr1, -zr2))
                    zc1 = (m11 - m21) / np.sqrt(v11 + v21)
                    zc2 = (m22 - m12) / np.sqrt(v22 + v12)
                    s_c = max(min(zc1, zc2), min(-zc1, -zc2))
                    val = max(s_r, s_c)
                    if val > best:
                        best = val
    return float(best)


def run_carlson_rank_inversion(
    X: np.ndarray,
    y: np.ndarray,
    oof: Optional[Dict] = None,
    use_ld_balancing: bool = False,
) -> Dict:
    """Carlson-style 2x2 rank-inversion FWER test (Bonferroni over P * 36 * 4 events)."""
    _, L = X.shape
    pairs = [(i, j) for i in range(L) for j in range(i + 1, L)]
    P = len(pairs)
    t_obs = np.zeros(P, dtype=np.float64)
    for idx, (i, j) in enumerate(pairs):
        mu, var, _, _, _ = compute_pair_cell_stats(
            X, y, i, j, oof=oof, use_ld_balancing=use_ld_balancing
        )
        t_obs[idx] = _carlson_2x2_stat(mu, var)

    p_raw = norm.sf(t_obs)
    p_fwer = np.minimum(1.0, p_raw * (P * 36 * 4))
    return {
        "pairs": pairs,
        "t_obs": t_obs,
        "p_fwer": p_fwer,
        "min_p_fwer": float(np.min(p_fwer)),
    }


# =============================================================================
# 2. Exact Fast Walsh-Hadamard Transform (FWHT) & Krawtchouk Variance Components
# =============================================================================

def fwht_inplace(a: np.ndarray) -> np.ndarray:
    """In-place unnormalized Fast Walsh-Hadamard Transform on length 2^L float64 array."""
    n = len(a)
    h = 1
    while h < n:
        v = a.reshape(-1, 2, h)
        x = v[:, 0, :].copy()
        y = v[:, 1, :]
        v[:, 0, :] = x + y
        v[:, 1, :] = x - y
        h <<= 1
    return a


def fwht(a: np.ndarray) -> np.ndarray:
    return fwht_inplace(np.array(a, dtype=np.float64, copy=True))


def genotypes_to_bitmask(X: np.ndarray) -> np.ndarray:
    """Convert binary genotype matrix X (N, L) in {0,1} to integer indices in [0, 2^L - 1]."""
    _, L = X.shape
    weights = 1 << np.arange(L, dtype=np.int64)
    return (X.astype(np.int64) * weights[None, :]).sum(axis=1)


def popcount_table(L: int) -> np.ndarray:
    """Return popcount[u] for all u in 0 .. 2^L - 1."""
    M = 1 << L
    pc = np.zeros(M, dtype=np.int32)
    for b in range(L):
        pc += (np.arange(M, dtype=np.int32) >> b) & 1
    return pc


def krawtchouk_matrix(L: int) -> np.ndarray:
    """Build (L+1, L+1) normalized Krawtchouk matrix K_norm[d, k] = K_k(d; L) / C(L, k)."""
    K = np.zeros((L + 1, L + 1), dtype=np.float64)
    for d in range(L + 1):
        for k in range(L + 1):
            val = 0.0
            for j in range(max(0, k - (L - d)), min(k, d) + 1):
                val += ((-1.0) ** j) * comb(d, j) * comb(L - d, k - j)
            K[d, k] = val / comb(L, k)
    return K


def fit_vcregression(
    X: np.ndarray,
    y: np.ndarray,
    max_cg_iter: int = 1000,
    cg_tol: float = 1e-6,
    noise_var_override: Optional[float] = None,
    require_converged: bool = True,
) -> Dict:
    """Fit exact Zhou & McCandlish (Nat Commun 2020) Variance-Component Regression on {0,1}^L."""
    N, L = X.shape
    M = 1 << L
    idx = genotypes_to_bitmask(X)
    if len(np.unique(idx)) != N:
        raise ValueError("fit_vcregression requires unique binary genotypes per row; aggregate replicates first.")
    y = np.asarray(y, dtype=np.float64)
    y_mean = float(y.mean())
    yc = y - y_mean

    obs_mask = np.zeros(M, dtype=np.float64)
    obs_mask[idx] = 1.0
    y_pad = np.zeros(M, dtype=np.float64)
    y_pad[idx] = yc

    m_hat = fwht(obs_mask)
    y_hat = fwht(y_pad)
    pair_cnt_full = fwht(m_hat * m_hat) / float(M)
    prod_sum_full = fwht(y_hat * y_hat) / float(M)

    pc = popcount_table(L)
    N_d = np.bincount(pc, weights=pair_cnt_full, minlength=L + 1)
    S_d = np.bincount(pc, weights=prod_sum_full, minlength=L + 1)

    valid = N_d > 0.5
    rho = np.zeros(L + 1, dtype=np.float64)
    rho[valid] = S_d[valid] / N_d[valid]
    var_y = float(rho[0])

    K_mat = krawtchouk_matrix(L)
    A_full = np.zeros((L + 1, L + 1), dtype=np.float64)
    A_full[:, :L] = K_mat[:, 1:]
    A_full[0, L] = 1.0

    w_d = np.sqrt(np.minimum(N_d, float(N) * 10.0))
    w_d /= max(float(w_d.max()), 1e-12)
    w_d[0] = 2.0
    w_d[N_d < 5.0] = 0.0

    reg_mat = np.zeros((L, L + 1), dtype=np.float64)
    for k in range(L):
        reg_mat[k, k] = 1e-3 * float(k + 1)

    A_aug = np.vstack([A_full * w_d[:, None], reg_mat])
    b_aug = np.concatenate([rho * w_d, np.zeros(L, dtype=np.float64)])
    sol, _ = nnls(A_aug, b_aug)
    lam = sol[:L]
    sigma2_fit = float(sol[L])

    sum_lam = float(np.sum(lam))
    if noise_var_override is not None:
        sigma2_e = float(max(noise_var_override, 1e-6 * var_y))
    else:
        if sum_lam >= 0.995 * var_y and sum_lam > 0:
            lam *= (0.985 * var_y) / sum_lam
        sigma2_e = max(sigma2_fit, var_y - float(np.sum(lam)), 0.005 * var_y, 1e-8)

    d_spec = np.zeros(M, dtype=np.float64)
    for k in range(1, L + 1):
        if lam[k - 1] > 0:
            d_spec[pc == k] = (float(M) * lam[k - 1]) / comb(L, k)

    def matvec_K(v_full: np.ndarray) -> np.ndarray:
        return fwht(d_spec * fwht(v_full)) / float(M)

    def matvec_A(alpha_obs: np.ndarray) -> np.ndarray:
        v_full = np.zeros(M, dtype=np.float64)
        v_full[idx] = alpha_obs
        return matvec_K(v_full)[idx] + sigma2_e * alpha_obs

    alpha = np.zeros(N, dtype=np.float64)
    r = yc.copy()
    p = r.copy()
    rs_old = float(r @ r)
    b_norm = math.sqrt(max(rs_old, 1e-24))
    cg_iters = 0
    cg_converged = rs_old <= (cg_tol * b_norm) ** 2
    cg_rel_res = math.sqrt(max(rs_old, 0.0)) / b_norm if rs_old > 0.0 else 0.0
    if not cg_converged:
        for it in range(max_cg_iter):
            cg_iters = it + 1
            Ap = matvec_A(p)
            pAp = float(p @ Ap)
            if pAp <= 1e-20:
                cg_rel_res = math.sqrt(max(rs_old, 0.0)) / b_norm
                cg_converged = bool(cg_rel_res <= cg_tol)
                break
            step = rs_old / pAp
            alpha += step * p
            r -= step * Ap
            rs_new = float(r @ r)
            cg_rel_res = math.sqrt(max(rs_new, 0.0)) / b_norm
            if cg_rel_res <= cg_tol:
                cg_converged = True
                break
            p = r + (rs_new / rs_old) * p
            rs_old = rs_new
    if require_converged and not cg_converged:
        raise RuntimeError(
            f"fit_vcregression CG did not converge: iters={cg_iters}/{max_cg_iter}, "
            f"rel_res={cg_rel_res:.3e} > tol={cg_tol:.3e}"
        )

    alpha_full = np.zeros(M, dtype=np.float64)
    alpha_full[idx] = alpha
    beta_wh = (d_spec * fwht(alpha_full)) / float(M)
    f_hat_full = y_mean + fwht(beta_wh)
    beta_xs = beta_wh * np.where((pc & 1) == 1, -1.0, 1.0)

    post_var_by_order = [float(np.sum(beta_xs[pc == k] ** 2)) for k in range(1, L + 1)]
    lam_frac = (lam / max(var_y, 1e-12)).tolist()

    return {
        "L": L,
        "y_mean": y_mean,
        "var_y": var_y,
        "lambdas": lam.tolist(),
        "lambda_frac": lam_frac,
        "sigma2_e": float(sigma2_e),
        "noise_frac": float(sigma2_e / max(var_y, 1e-12)),
        "cg_iters": cg_iters,
        "cg_max_iter": max_cg_iter,
        "cg_tol": cg_tol,
        "cg_rel_res": float(cg_rel_res),
        "cg_converged": bool(cg_converged),
        "f_hat_full": f_hat_full,
        "beta_xs": beta_xs,
        "post_var_by_order": post_var_by_order,
    }


def extract_vc_order_k_coefs(vc_res: Dict, order: int) -> Tuple[List[Tuple[int, ...]], np.ndarray]:
    """Extract posterior vcregression Walsh-Hadamard coefficients for all C(L, order) tuples."""
    L = vc_res["L"]
    beta_xs = vc_res["beta_xs"]
    tuples = list(combinations(range(L), order))
    coefs = np.empty(len(tuples), dtype=np.float64)
    for idx_t, tup in enumerate(tuples):
        mask = 0
        for s in tup:
            mask |= 1 << s
        coefs[idx_t] = beta_xs[mask]
    return tuples, coefs


def cv_vcregression_r2(
    X: np.ndarray,
    y: np.ndarray,
    n_folds: int = 5,
    seed: int = 0,
    max_cg_iter: int = 1000,
    cg_tol: float = 1e-6,
    require_converged: bool = True,
) -> Dict:
    """5-fold cross-validated OOF R^2 for exact vcregression with explicit CG convergence checks."""
    N = len(y)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(N)
    fold_id = np.empty(N, dtype=np.int32)
    for k in range(n_folds):
        fold_id[perm[k::n_folds]] = k

    idx_all = genotypes_to_bitmask(X)
    yhat_oof = np.empty(N, dtype=np.float64)
    fold_cg_iters: List[int] = []
    fold_rel_res: List[float] = []
    all_conv = True
    for k in range(n_folds):
        tr, va = fold_id != k, fold_id == k
        res_k = fit_vcregression(
            X[tr], y[tr], max_cg_iter=max_cg_iter, cg_tol=cg_tol, require_converged=require_converged
        )
        yhat_oof[va] = res_k["f_hat_full"][idx_all[va]]
        fold_cg_iters.append(int(res_k["cg_iters"]))
        fold_rel_res.append(float(res_k["cg_rel_res"]))
        all_conv = all_conv and bool(res_k["cg_converged"])

    ss_tot = max(float(np.sum((y - y.mean()) ** 2)), 1e-12)
    r2 = float(1.0 - np.sum((y - yhat_oof) ** 2) / ss_tot)
    rmse = float(np.sqrt(np.mean((y - yhat_oof) ** 2)))
    return {
        "oof_r2": r2,
        "oof_rmse": rmse,
        "yhat_oof": yhat_oof,
        "fold_cg_iters": fold_cg_iters,
        "max_cg_iters": max(fold_cg_iters) if fold_cg_iters else 0,
        "max_cg_rel_res": max(fold_rel_res) if fold_rel_res else 0.0,
        "cg_tol": cg_tol,
        "all_folds_converged": bool(all_conv),
    }


# =============================================================================
# 3. Exact MoCHI Thermodynamic Global Epistasis (2-State & 3-State Joint)
# =============================================================================

def fit_mochi_2state(
    Z: np.ndarray,
    y: np.ndarray,
    l2_reg: float = 1e-3,
    max_iter: int = 1500,
    ftol: float = 1e-10,
    gtol: float = 1e-6,
    require_converged: bool = True,
) -> Dict:
    """Fit MoCHI 2-state Boltzmann Global Epistasis model: y = a + b * sigmoid(c + Z @ theta)."""
    N, P = Z.shape
    y = np.asarray(y, dtype=np.float64)
    Zc = Z - Z.mean(axis=0, keepdims=True)
    y_min, y_max = float(np.min(y)), float(np.max(y))
    y_span = max(y_max - y_min, 1e-3)

    theta0 = np.linalg.solve(Zc.T @ Zc + max(l2_reg * N, 1.0) * np.eye(P), Zc.T @ (y - y.mean()))
    sd0 = float(np.std(Zc @ theta0))
    if sd0 > 1e-8:
        theta0 = theta0 / sd0
    x0 = np.concatenate([[y_min, y_span, 0.0], theta0])

    def loss_and_grad(params: np.ndarray) -> Tuple[float, np.ndarray]:
        a, b, c = params[0], params[1], params[2]
        th = params[3:]
        u = np.clip(c + Zc @ th, -30.0, 30.0)
        s = expit(u)
        yhat = a + b * s
        r = yhat - y
        mse = 0.5 * float(np.mean(r * r))
        loss = mse + 0.5 * l2_reg * float(th @ th)

        dr = r / float(N)
        ds = dr * b * s * (1.0 - s)
        return loss, np.concatenate([[float(np.sum(dr)), float(np.sum(dr * s)), float(np.sum(ds))], Zc.T @ ds + l2_reg * th])

    opt = minimize(
        loss_and_grad, x0, method="L-BFGS-B", jac=True,
        options={"maxiter": max_iter, "maxfun": max(15000, 10 * max_iter), "ftol": ftol, "gtol": gtol},
    )
    converged = bool(opt.success and int(opt.nit) < max_iter)
    if require_converged and not converged:
        raise RuntimeError(
            f"fit_mochi_2state L-BFGS-B did not converge: nit={opt.nit}/{max_iter}, "
            f"status={opt.status}, msg={opt.message}"
        )
    p_opt = opt.x
    a, b, c, th = float(p_opt[0]), float(p_opt[1]), float(p_opt[2]), p_opt[3:]
    if b < 0:
        a, b, c, th = a + b, -b, -c, -th
    u = np.clip(c + Zc @ th, -30.0, 30.0)
    yhat = a + b * expit(u)
    r = y - yhat
    ss_tot = max(float(np.sum((y - y.mean()) ** 2)), 1e-12)
    return {
        "a": a, "b": b, "c": c, "theta": th,
        "z_mean": Z.mean(axis=0),
        "yhat": yhat,
        "r2_in": float(1.0 - np.sum(r * r) / ss_tot),
        "l2_reg": l2_reg,
        "nit": int(opt.nit),
        "max_iter": max_iter,
        "converged": converged,
        "status": int(opt.status),
    }


def predict_mochi_2state(m: Dict, Z: np.ndarray) -> np.ndarray:
    Zc = Z - m["z_mean"][None, :]
    u = np.clip(m["c"] + Zc @ m["theta"], -30.0, 30.0)
    return m["a"] + m["b"] * expit(u)


def mochi_2state_sandwich_se(m: Dict, Z: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact Gauss-Newton HC3 genotype-level influence function Psi (N, P) and SEs."""
    N, P = Z.shape
    Zc = Z - m["z_mean"][None, :]
    u = np.clip(m["c"] + Zc @ m["theta"], -30.0, 30.0)
    s = expit(u)
    ds = m["b"] * s * (1.0 - s)
    r = y - (m["a"] + m["b"] * s)

    J = np.column_stack([np.ones(N), s, ds, ds[:, None] * Zc])
    H = J.T @ J
    pen = np.zeros(P + 3, dtype=np.float64)
    pen[3:] = max(m["l2_reg"] * N, 1e-6 * float(np.trace(H)) / (P + 3))
    pen[:3] = 1e-6 * float(np.trace(H)) / (P + 3)
    H_inv = np.linalg.inv(H + np.diag(pen))
    JH = J @ H_inv
    h_lev = np.sum(JH * J, axis=1)
    hc3 = 1.0 / np.maximum(1.0 - h_lev, 0.25)
    Psi_theta = JH[:, 3:] * (r * hc3)[:, None]
    se_theta = np.sqrt(np.maximum(np.sum(Psi_theta * Psi_theta, axis=0), 1e-14))
    return se_theta, Psi_theta


def cv_mochi_2state(
    Z: np.ndarray,
    y: np.ndarray,
    l2_grid: Tuple[float, ...] = (1e-4, 1e-3, 1e-2),
    n_folds: int = 5,
    seed: int = 0,
    max_iter: int = 1500,
    ftol: float = 1e-10,
    gtol: float = 1e-6,
    require_converged: bool = True,
) -> Dict:
    """5-fold CV-tuned MoCHI 2-state Boltzmann Global Epistasis with convergence telemetry."""
    N = len(y)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(N)
    fold_id = np.empty(N, dtype=np.int32)
    for k in range(n_folds):
        fold_id[perm[k::n_folds]] = k

    best_l2, best_r2, best_oof, best_nits, best_conv = l2_grid[0], -1e9, None, [], True
    for l2 in l2_grid:
        yhat_oof = np.empty(N, dtype=np.float64)
        nits_l2: List[int] = []
        conv_l2 = True
        for k in range(n_folds):
            tr, va = fold_id != k, fold_id == k
            mk = fit_mochi_2state(
                Z[tr], y[tr], l2_reg=l2, max_iter=max_iter, ftol=ftol, gtol=gtol,
                require_converged=require_converged,
            )
            yhat_oof[va] = predict_mochi_2state(mk, Z[va])
            nits_l2.append(int(mk["nit"]))
            conv_l2 = conv_l2 and bool(mk["converged"])
        ss_tot = max(float(np.sum((y - y.mean()) ** 2)), 1e-12)
        r2 = float(1.0 - np.sum((y - yhat_oof) ** 2) / ss_tot)
        if r2 > best_r2:
            best_r2, best_l2, best_oof, best_nits, best_conv = r2, l2, yhat_oof, nits_l2, conv_l2

    m_full = fit_mochi_2state(
        Z, y, l2_reg=best_l2, max_iter=max_iter, ftol=ftol, gtol=gtol,
        require_converged=require_converged,
    )
    return {
        "best_l2": best_l2,
        "oof_r2": best_r2,
        "oof_rmse": float(np.sqrt(np.mean((y - best_oof) ** 2))),
        "yhat_oof": best_oof,
        "fold_nits": best_nits,
        "max_nit": max(best_nits + [int(m_full["nit"])]),
        "all_folds_converged": bool(best_conv and m_full["converged"]),
        "model_full": m_full,
    }


def fit_mochi_3state_joint(
    Z: np.ndarray,
    y1: np.ndarray,
    y2: np.ndarray,
    l2_reg: float = 1e-3,
    max_iter: int = 3000,
    ftol: float = 1e-10,
    gtol: float = 1e-6,
    require_converged: bool = True,
) -> Dict:
    """Fit Joint 2-Trait 3-State Thermodynamic MoCHI (shared folding dG_f + binding dG_b1, dG_b2)."""
    N, P = Z.shape
    Zc = Z - Z.mean(axis=0, keepdims=True)
    y1 = np.asarray(y1, dtype=np.float64)
    y2 = np.asarray(y2, dtype=np.float64)
    s1 = float(np.std(y1)) + 1e-8
    s2 = float(np.std(y2)) + 1e-8

    m1 = fit_mochi_2state(Zc, y1, l2_reg=l2_reg, max_iter=500, require_converged=False)
    m2 = fit_mochi_2state(Zc, y2, l2_reg=l2_reg, max_iter=500, require_converged=False)
    th_f0 = -0.5 * (m1["theta"] + m2["theta"])
    th_b10 = -m1["theta"] - 0.5 * th_f0
    th_b20 = -m2["theta"] - 0.5 * th_f0
    x0 = np.concatenate([[m1["a"], m1["b"], m2["a"], m2["b"], 0.0, -m1["c"], -m2["c"]], th_f0, th_b10, th_b20])

    def loss_and_grad(params: np.ndarray) -> Tuple[float, np.ndarray]:
        a1, b1, a2, b2, cf, cb1, cb2 = params[:7]
        th_f = params[7 : 7 + P]
        th_b1 = params[7 + P : 7 + 2 * P]
        th_b2 = params[7 + 2 * P : 7 + 3 * P]

        gf = np.clip(cf + Zc @ th_f, -20.0, 20.0)
        gb1 = np.clip(cb1 + Zc @ th_b1, -20.0, 20.0)
        gb2 = np.clip(cb2 + Zc @ th_b2, -20.0, 20.0)
        ef, eb1, eb2 = np.exp(gf), np.exp(gb1), np.exp(gb2)
        one_p_ef = 1.0 + ef
        f1 = 1.0 / (1.0 + eb1 * one_p_ef)
        f2 = 1.0 / (1.0 + eb2 * one_p_ef)

        r1 = (a1 + b1 * f1 - y1) / s1
        r2 = (a2 + b2 * f2 - y2) / s2
        loss = 0.5 * (float(np.mean(r1 * r1)) + float(np.mean(r2 * r2)))
        loss += 0.5 * l2_reg * float(th_f @ th_f + th_b1 @ th_b1 + th_b2 @ th_b2)

        dr1, dr2 = r1 / (float(N) * s1), r2 / (float(N) * s2)
        pf = ef / one_p_ef
        dgb1 = -(dr1 * b1) * f1 * (1.0 - f1)
        dgb2 = -(dr2 * b2) * f2 * (1.0 - f2)
        dgf = (dgb1 + dgb2) * pf
        g_scalars = np.array([
            float(np.sum(dr1)), float(np.sum(dr1 * f1)),
            float(np.sum(dr2)), float(np.sum(dr2 * f2)),
            float(np.sum(dgf)), float(np.sum(dgb1)), float(np.sum(dgb2)),
        ])
        return loss, np.concatenate([
            g_scalars,
            Zc.T @ dgf + l2_reg * th_f,
            Zc.T @ dgb1 + l2_reg * th_b1,
            Zc.T @ dgb2 + l2_reg * th_b2,
        ])

    opt = minimize(
        loss_and_grad, x0, method="L-BFGS-B", jac=True,
        options={"maxiter": max_iter, "maxfun": max(25000, 10 * max_iter), "ftol": ftol, "gtol": gtol},
    )
    converged = bool(opt.success and int(opt.nit) < max_iter)
    if require_converged and not converged:
        raise RuntimeError(
            f"fit_mochi_3state_joint L-BFGS-B did not converge: nit={opt.nit}/{max_iter}, "
            f"status={opt.status}, msg={opt.message}"
        )
    p = opt.x
    a1, b1, a2, b2, cf, cb1, cb2 = p[:7]
    th_f, th_b1, th_b2 = p[7 : 7 + P], p[7 + P : 7 + 2 * P], p[7 + 2 * P : 7 + 3 * P]
    gf = np.clip(cf + Zc @ th_f, -20.0, 20.0)
    gb1 = np.clip(cb1 + Zc @ th_b1, -20.0, 20.0)
    gb2 = np.clip(cb2 + Zc @ th_b2, -20.0, 20.0)
    yh1 = a1 + b1 / (1.0 + np.exp(gb1) * (1.0 + np.exp(gf)))
    yh2 = a2 + b2 / (1.0 + np.exp(gb2) * (1.0 + np.exp(gf)))
    ss_tot1 = max(float(np.sum((y1 - y1.mean()) ** 2)), 1e-12)
    ss_tot2 = max(float(np.sum((y2 - y2.mean()) ** 2)), 1e-12)
    return {
        "params": p, "z_mean": Z.mean(axis=0),
        "theta_f": th_f, "theta_b1": th_b1, "theta_b2": th_b2,
        "r2_1": float(1.0 - np.sum((y1 - yh1) ** 2) / ss_tot1),
        "r2_2": float(1.0 - np.sum((y2 - yh2) ** 2) / ss_tot2),
        "nit": int(opt.nit),
        "max_iter": max_iter,
        "converged": converged,
        "status": int(opt.status),
    }


def predict_mochi_3state_joint(m: Dict, Z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    Zc = Z - m["z_mean"][None, :]
    P = Z.shape[1]
    p = m["params"]
    a1, b1, a2, b2, cf, cb1, cb2 = p[:7]
    th_f, th_b1, th_b2 = p[7 : 7 + P], p[7 + P : 7 + 2 * P], p[7 + 2 * P : 7 + 3 * P]
    gf = np.clip(cf + Zc @ th_f, -20.0, 20.0)
    gb1 = np.clip(cb1 + Zc @ th_b1, -20.0, 20.0)
    gb2 = np.clip(cb2 + Zc @ th_b2, -20.0, 20.0)
    yh1 = a1 + b1 / (1.0 + np.exp(gb1) * (1.0 + np.exp(gf)))
    yh2 = a2 + b2 / (1.0 + np.exp(gb2) * (1.0 + np.exp(gf)))
    return yh1, yh2


def run_mochi_3state_joint_dd(
    X: np.ndarray,
    y1: np.ndarray,
    y2: np.ndarray,
    l2_reg: float = 1e-4,
    n_boot: int = 300,
    seed: int = 0,
    max_iter: int = 200,
) -> Dict:
    """Faithful Joint 3-State Thermodynamic MoCHI dd test."""
    N, L = X.shape
    Xs = 2.0 * X.astype(np.float64) - 1.0
    pairs = list(combinations(range(L), 2))
    Z12 = np.column_stack([Xs] + [Xs[:, i] * Xs[:, j] for i, j in pairs])
    P = Z12.shape[1]

    m = fit_mochi_3state_joint(Z12, y1, y2, l2_reg=l2_reg, max_iter=max_iter)
    Zc = Z12 - m["z_mean"][None, :]
    p = m["params"]
    a1, b1, a2, b2, cf, cb1, cb2 = p[:7]
    th_f, th_b1, th_b2 = p[7 : 7 + P], p[7 + P : 7 + 2 * P], p[7 + 2 * P : 7 + 3 * P]
    s1, s2 = max(float(np.std(y1)), 1e-8), max(float(np.std(y2)), 1e-8)

    gf = np.clip(cf + Zc @ th_f, -20.0, 20.0)
    gb1 = np.clip(cb1 + Zc @ th_b1, -20.0, 20.0)
    gb2 = np.clip(cb2 + Zc @ th_b2, -20.0, 20.0)
    ef, eb1, eb2 = np.exp(gf), np.exp(gb1), np.exp(gb2)
    one_p_ef = 1.0 + ef
    f1, f2 = 1.0 / (1.0 + eb1 * one_p_ef), 1.0 / (1.0 + eb2 * one_p_ef)
    pf = ef / one_p_ef
    r1, r2 = (y1 - (a1 + b1 * f1)) / s1, (y2 - (a2 + b2 * f2)) / s2

    n_par = 7 + 3 * P
    d1_b1 = -(b1 / s1) * f1 * (1.0 - f1)
    d1_f = d1_b1 * pf
    d2_b2 = -(b2 / s2) * f2 * (1.0 - f2)
    d2_f = d2_b2 * pf

    J1 = np.zeros((N, n_par), dtype=np.float64)
    J1[:, 0], J1[:, 1], J1[:, 4], J1[:, 5] = 1.0 / s1, f1 / s1, d1_f, d1_b1
    J1[:, 7 : 7 + P] = d1_f[:, None] * Zc
    J1[:, 7 + P : 7 + 2 * P] = d1_b1[:, None] * Zc

    J2 = np.zeros((N, n_par), dtype=np.float64)
    J2[:, 2], J2[:, 3], J2[:, 4], J2[:, 6] = 1.0 / s2, f2 / s2, d2_f, d2_b2
    J2[:, 7 : 7 + P] = d2_f[:, None] * Zc
    J2[:, 7 + 2 * P : 7 + 3 * P] = d2_b2[:, None] * Zc

    H = J1.T @ J1 + J2.T @ J2
    pen = np.full(n_par, 1e-6 * float(np.trace(H)) / n_par, dtype=np.float64)
    pen[7:] = np.maximum(pen[7:], l2_reg * float(N))
    H_inv = np.linalg.inv(H + np.diag(pen))

    n_pairs = len(pairs)
    C_diff = np.zeros((n_par, n_pairs), dtype=np.float64)
    for k in range(n_pairs):
        C_diff[7 + 2 * P + L + k, k] = 1.0
        C_diff[7 + P + L + k, k] = -1.0

    A_diff = H_inv @ C_diff
    Psi_diff = (J1 @ A_diff) * r1[:, None] + (J2 @ A_diff) * r2[:, None]
    diff_hat = th_b2[L:] - th_b1[L:]
    v_diff = np.maximum(np.sum(Psi_diff * Psi_diff, axis=0), 1e-12)
    t_obs = (diff_hat * diff_hat) / v_diff

    xi = np.random.default_rng(seed + 81109).choice(np.array([-1.0, 1.0]), size=(N, n_boot))
    Db = Psi_diff.T @ xi
    max_b = np.max((Db * Db) / v_diff[:, None], axis=0)
    p_fwer = (1.0 + np.sum(max_b[None, :] >= t_obs[:, None], axis=1)) / (n_boot + 1.0)
    return {
        "pairs": pairs,
        "diff_hat": diff_hat,
        "t_obs": t_obs,
        "p_fwer": p_fwer,
        "n_sig": int(np.sum(p_fwer <= 0.05)),
        "min_p_fwer": float(np.min(p_fwer)),
    }


def verify_incumbent_exactness() -> Dict[str, float]:
    """Self-test harness: FWHT-CG vs dense GP solve + MoCHI analytic vs FD gradients."""
    rng = np.random.default_rng(777)
    L_vc = 8
    N_all = 1 << L_vc
    bits = ((np.arange(N_all)[:, None] >> np.arange(L_vc)[None, :]) & 1).astype(np.int32)
    obs_idx = np.sort(rng.choice(N_all, size=160, replace=False))
    X_obs = bits[obs_idx]
    y_obs = rng.normal(0.0, 1.0, size=len(obs_idx))

    vc_fit = fit_vcregression(X_obs, y_obs, max_cg_iter=400, cg_tol=1e-15, require_converged=False)
    lam_fit = np.asarray(vc_fit["lambdas"], dtype=np.float64)
    sig2 = vc_fit["sigma2_e"]
    f_fwht = vc_fit["f_hat_full"]

    K_poly = krawtchouk_matrix(L_vc)
    lam_full = np.concatenate([[0.0], lam_fit])
    k_by_d = K_poly @ lam_full
    ham_all = np.sum(bits[:, None, :] != bits[None, :, :], axis=2)
    K_dense = k_by_d[ham_all]
    K_oo = K_dense[np.ix_(obs_idx, obs_idx)]
    alpha_dense = np.linalg.solve(K_oo + sig2 * np.eye(len(obs_idx)), y_obs - y_obs.mean())
    f_dense = y_obs.mean() + K_dense[:, obs_idx] @ alpha_dense
    fwht_max_err = float(np.max(np.abs(f_fwht - f_dense)))

    N_m, P_m = 60, 8
    Z_m = rng.normal(0.0, 1.0, size=(N_m, P_m))
    Zc_m = Z_m - Z_m.mean(axis=0, keepdims=True)
    y1_m = rng.normal(0.0, 1.0, size=N_m)
    y2_m = rng.normal(0.0, 1.0, size=N_m)
    l2_t, eps_fd = 1e-2, 1e-6

    p2 = rng.normal(0.0, 0.3, size=3 + P_m)

    def lg2(params):
        a0, b0, c0, th = params[0], params[1], params[2], params[3:]
        g = np.clip(c0 + Zc_m @ th, -25.0, 25.0)
        f = 1.0 / (1.0 + np.exp(g))
        r = a0 + b0 * f - y1_m
        loss = 0.5 * float(np.mean(r * r)) + 0.5 * l2_t * float(th @ th)
        dr = r / float(N_m)
        dg = -(dr * b0) * f * (1.0 - f)
        return loss, np.concatenate([[float(np.sum(dr)), float(np.sum(dr * f)), float(np.sum(dg))], Zc_m.T @ dg + l2_t * th])

    _, g2_an = lg2(p2)
    g2_fd = np.zeros_like(p2)
    for k in range(len(p2)):
        dp = np.zeros_like(p2)
        dp[k] = eps_fd
        g2_fd[k] = (lg2(p2 + dp)[0] - lg2(p2 - dp)[0]) / (2.0 * eps_fd)
    mochi2_grad_err = float(np.max(np.abs(g2_an - g2_fd)))

    p3 = rng.normal(0.0, 0.3, size=7 + 3 * P_m)
    s1_m, s2_m = float(np.std(y1_m)), float(np.std(y2_m))

    def lg3(params):
        a1, b1, a2, b2, cf, cb1, cb2 = params[:7]
        th_f, th_b1, th_b2 = params[7 : 7 + P_m], params[7 + P_m : 7 + 2 * P_m], params[7 + 2 * P_m : 7 + 3 * P_m]
        gf = np.clip(cf + Zc_m @ th_f, -20.0, 20.0)
        gb1 = np.clip(cb1 + Zc_m @ th_b1, -20.0, 20.0)
        gb2 = np.clip(cb2 + Zc_m @ th_b2, -20.0, 20.0)
        ef, eb1, eb2 = np.exp(gf), np.exp(gb1), np.exp(gb2)
        one_p_ef = 1.0 + ef
        f1, f2 = 1.0 / (1.0 + eb1 * one_p_ef), 1.0 / (1.0 + eb2 * one_p_ef)
        r1, r2 = (a1 + b1 * f1 - y1_m) / s1_m, (a2 + b2 * f2 - y2_m) / s2_m
        loss = 0.5 * (float(np.mean(r1 * r1)) + float(np.mean(r2 * r2)))
        loss += 0.5 * l2_t * float(th_f @ th_f + th_b1 @ th_b1 + th_b2 @ th_b2)
        dr1, dr2 = r1 / (float(N_m) * s1_m), r2 / (float(N_m) * s2_m)
        pf = ef / one_p_ef
        dgb1 = -(dr1 * b1) * f1 * (1.0 - f1)
        dgb2 = -(dr2 * b2) * f2 * (1.0 - f2)
        dgf = (dgb1 + dgb2) * pf
        g_sc = np.array([
            float(np.sum(dr1)), float(np.sum(dr1 * f1)),
            float(np.sum(dr2)), float(np.sum(dr2 * f2)),
            float(np.sum(dgf)), float(np.sum(dgb1)), float(np.sum(dgb2)),
        ])
        return loss, np.concatenate([g_sc, Zc_m.T @ dgf + l2_t * th_f, Zc_m.T @ dgb1 + l2_t * th_b1, Zc_m.T @ dgb2 + l2_t * th_b2])

    _, g3_an = lg3(p3)
    g3_fd = np.zeros_like(p3)
    for k in range(len(p3)):
        dp = np.zeros_like(p3)
        dp[k] = eps_fd
        g3_fd[k] = (lg3(p3 + dp)[0] - lg3(p3 - dp)[0]) / (2.0 * eps_fd)
    mochi3_grad_err = float(np.max(np.abs(g3_an - g3_fd)))

    assert fwht_max_err < 1e-10
    assert mochi2_grad_err < 1e-8
    assert mochi3_grad_err < 1e-8
    return {
        "fwht_vs_dense_gp_max_err": fwht_max_err,
        "mochi2_analytic_vs_fd_max_err": mochi2_grad_err,
        "mochi3_analytic_vs_fd_max_err": mochi3_grad_err,
    }


# =============================================================================
# 4. Track 01 Baseline: plmDCA (L2-Pseudolikelihood + Zero-Sum Gauge + APC)
# =============================================================================

def fit_plmdca_scores(seqs: np.ndarray, reg_lambda: float = 0.01, max_iter: int = 500) -> np.ndarray:
    """Standard plmDCA (Ekeberg et al. 2013): L2-regularized multinomial pseudolikelihood + APC."""
    n_seq, length = seqs.shape
    onehot = np.eye(4, dtype=np.float64)[seqs]
    j_asym = np.zeros((length, length, 4, 4), dtype=np.float64)
    c_val = 1.0 / (2.0 * reg_lambda * n_seq)

    for i in range(length):
        y = seqs[:, i]
        present = np.unique(y)
        if present.size < 2:
            continue
        other_idx = [j for j in range(length) if j != i]
        x_other = onehot[:, other_idx, :].reshape(n_seq, -1)
        clf = LogisticRegression(C=c_val, solver="lbfgs", max_iter=max_iter)
        clf.fit(x_other, y)
        coef_full = np.zeros((4, 4 * (length - 1)), dtype=np.float64)
        if present.size == 2:
            coef_full[present[1]] = 0.5 * clf.coef_[0]
            coef_full[present[0]] = -0.5 * clf.coef_[0]
        else:
            for idx_c, cls in enumerate(clf.classes_):
                coef_full[cls] = clf.coef_[idx_c]
        coef_reshaped = coef_full.reshape(4, length - 1, 4)
        for pos_other, j in enumerate(other_idx):
            j_asym[i, j] = coef_reshaped[:, pos_other, :]

    frob = np.zeros((length, length), dtype=np.float64)
    for i in range(length):
        for j in range(i + 1, length):
            j_sym = 0.5 * (j_asym[i, j] + j_asym[j, i].T)
            j_gauge = (
                j_sym
                - j_sym.mean(axis=1, keepdims=True)
                - j_sym.mean(axis=0, keepdims=True)
                + j_sym.mean()
            )
            val = float(np.sqrt(np.sum(j_gauge * j_gauge)))
            frob[i, j] = val
            frob[j, i] = val

    if length > 2:
        row_mean = frob.sum(axis=1) / (length - 1)
        grand_mean = frob.sum() / (length * (length - 1))
        if grand_mean > 0:
            apc = frob - np.outer(row_mean, row_mean) / grand_mean
            np.fill_diagonal(apc, 0.0)
            return apc
    return frob


def fit_plmdca_triplet_edges(triplet_seq: np.ndarray, reg_lambda: float = 0.01) -> Tuple[float, float, float]:
    """Compute symmetrized zero-sum gauge Frobenius norms (F_ij, F_ik, F_jk) on a 3-site system."""
    n_seq = triplet_seq.shape[0]
    onehot = np.eye(4, dtype=np.float64)[triplet_seq]
    j_asym = np.zeros((3, 3, 4, 4), dtype=np.float64)
    c_val = 1.0 / (2.0 * reg_lambda * n_seq)
    for i in range(3):
        y = triplet_seq[:, i]
        present = np.unique(y)
        if present.size < 2:
            continue
        other = [j for j in range(3) if j != i]
        x_other = onehot[:, other, :].reshape(n_seq, -1)
        clf = LogisticRegression(C=c_val, solver="lbfgs", max_iter=200)
        clf.fit(x_other, y)
        coef_full = np.zeros((4, 8), dtype=np.float64)
        if present.size == 2:
            coef_full[present[1]] = 0.5 * clf.coef_[0]
            coef_full[present[0]] = -0.5 * clf.coef_[0]
        else:
            for idx_c, cls in enumerate(clf.classes_):
                coef_full[cls] = clf.coef_[idx_c]
        coef_r = coef_full.reshape(4, 2, 4)
        for pos, j in enumerate(other):
            j_asym[i, j] = coef_r[:, pos, :]

    def _fn(a: int, b: int) -> float:
        js = 0.5 * (j_asym[a, b] + j_asym[b, a].T)
        jg = js - js.mean(axis=1, keepdims=True) - js.mean(axis=0, keepdims=True) + js.mean()
        return float(np.sqrt(np.sum(jg * jg)))

    return _fn(0, 1), _fn(0, 2), _fn(1, 2)


# =============================================================================
# 5. Strictly Fenced Exploratory Helper (`[EXPLORATORY — NOT FWER-CALIBRATED]`)
# =============================================================================

OMICRON_MUTS = [
    "G339D", "S371L", "S373P", "S375F", "K417N",
    "N440K", "G446S", "S477N", "T478K", "E484A",
    "Q493R", "G496S", "Q498R", "N501Y", "Y505H",
]
# Canonical epitope contact sets from Moulana et al. (eLife 2023)
MAB_PUBLISHED_EPITOPES = {
    "CB6": {"K417N", "Q493R", "N501Y", "Y505H"},
    "CoV555": {"S477N", "T478K", "E484A", "Q493R"},
    "REGN10987": {"N440K", "G446S", "Q498R", "N501Y"},
    "S309": {"G339D", "S371L", "S373P", "S375F"},
}


def exploratory_epitope_rank_concentration(
    pairs: List[Tuple[int, int]],
    t_scores: np.ndarray,
    X_m: np.ndarray,
    y_m: np.ndarray,
    contact_set: Set[str],
    ident_mask: Optional[np.ndarray] = None,
    n_mabs_bonf: int = 4,
) -> Dict:
    """[EXPLORATORY — NOT FWER-CALIBRATED] Published-epitope rank concentration vs |b_i * b_j|.

    Excluded from confirmatory `__all__` (`T06-S38..S40`, `T06-S60`, `T06-S61d`). Always computes
    both the candidate score MWU and the trivial additive `|b_i * b_j|` baseline with Bonferroni-4.
    """
    mask = np.ones(len(pairs), dtype=bool) if ident_mask is None else np.asarray(ident_mask, dtype=bool)
    idx_eval = np.flatnonzero(mask)
    sc = t_scores[idx_eval]
    both_ep = np.array(
        [OMICRON_MUTS[pairs[k][0]] in contact_set and OMICRON_MUTS[pairs[k][1]] in contact_set for k in idx_eval]
    )
    touch_ep = np.array(
        [OMICRON_MUTS[pairs[k][0]] in contact_set or OMICRON_MUTS[pairs[k][1]] in contact_set for k in idx_eval]
    )

    mwu_both_p = (
        float(mannwhitneyu(sc[both_ep], sc[~both_ep], alternative="greater").pvalue)
        if np.any(both_ep) and np.any(~both_ep)
        else 1.0
    )
    mwu_touch_p = (
        float(mannwhitneyu(sc[touch_ep], sc[~touch_ep], alternative="greater").pvalue)
        if np.any(touch_ep) and np.any(~touch_ep)
        else 1.0
    )

    Xs_m = 2.0 * X_m.astype(np.float64) - 1.0
    c_add, _, _, _ = np.linalg.lstsq(np.column_stack([np.ones(len(y_m)), Xs_m]), y_m, rcond=None)
    abs_add = np.abs(c_add[1:])
    trivial_bibj = np.array([float(abs_add[pairs[k][0]] * abs_add[pairs[k][1]]) for k in idx_eval])
    mwu_bibj_both_p = (
        float(mannwhitneyu(trivial_bibj[both_ep], trivial_bibj[~both_ep], alternative="greater").pvalue)
        if np.any(both_ep) and np.any(~both_ep)
        else 1.0
    )

    order = np.argsort(-sc)
    M_tot = len(idx_eval)
    K_both = int(np.sum(both_ep))
    k5 = min(5, M_tot)
    k4 = min(4, M_tot)
    top5_both = int(np.sum(both_ep[order[:k5]]))
    top4_both = int(np.sum(both_ep[order[:k4]]))
    hg_top5_p = float(hypergeom.sf(top5_both - 1, M_tot, K_both, k5)) if top5_both > 0 and K_both > 0 else 1.0
    hg_top4_p = float(hypergeom.sf(top4_both - 1, M_tot, K_both, k4)) if top4_both > 0 and K_both > 0 else 1.0

    add_rank_order = np.argsort(-abs_add)
    add_rank_map = {int(s): int(rk + 1) for rk, s in enumerate(add_rank_order)}
    top1_pair = pairs[int(idx_eval[order[0]])]
    return {
        "status": "[EXPLORATORY — NOT FWER-CALIBRATED]",
        "confirmatory_fwer_calibrated": False,
        "epitope_provenance": "Moulana et al. (eLife 2023) published contact sets",
        "n_pairs_tested": int(M_tot),
        "n_within_epitope_pairs": K_both,
        "n_touching_epitope_pairs": int(np.sum(touch_ep)),
        "top4_within_epitope": top4_both,
        "top4_hypergeom_p": float(f"{hg_top4_p:.3e}"),
        "top5_within_epitope": top5_both,
        "top5_hypergeom_p": float(f"{hg_top5_p:.3e}"),
        "mwu_within_vs_rest_p": float(f"{mwu_both_p:.3e}"),
        "mwu_within_vs_rest_bonf4_p": float(f"{min(1.0, mwu_both_p * n_mabs_bonf):.3e}"),
        "mwu_touching_vs_off_p": float(f"{mwu_touch_p:.3e}"),
        "trivial_abs_bi_bj_mwu_within_p": float(f"{mwu_bibj_both_p:.3e}"),
        "trivial_abs_bi_bj_mwu_bonf4_p": float(f"{min(1.0, mwu_bibj_both_p * n_mabs_bonf):.3e}"),
        "top1_pair": [OMICRON_MUTS[top1_pair[0]], OMICRON_MUTS[top1_pair[1]]],
        "top1_pair_additive_ranks": [add_rank_map[top1_pair[0]], add_rank_map[top1_pair[1]]],
    }


__all__ = [
    "cv_mochi_2state",
    "cv_vcregression_r2",
    "extract_vc_order_k_coefs",
    "fit_mochi_2state",
    "fit_mochi_3state_joint",
    "fit_plmdca_scores",
    "fit_plmdca_triplet_edges",
    "fit_vcregression",
    "fwht",
    "fwht_inplace",
    "genotypes_to_bitmask",
    "krawtchouk_matrix",
    "mochi_2state_sandwich_se",
    "popcount_table",
    "predict_mochi_2state",
    "predict_mochi_3state_joint",
    "run_carlson_rank_inversion",
    "run_mochi_3state_joint_dd",
    "run_weft_anova",
    "verify_incumbent_exactness",
]
