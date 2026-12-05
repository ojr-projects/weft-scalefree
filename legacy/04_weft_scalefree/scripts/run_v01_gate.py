#!/usr/bin/env python3
"""WEFT-ScaleFree (Track 04) 48h v0.1 Kill-Gate Shootout.

Evaluates:
  1. Unit verification (I-spline analytical derivatives + exact lower-abort parity).
  2. Adversarial Cone-Boundary Calibration Stress Suite (4 worst-case boundaries of M_add):
     compares 'plugin', 'gms', and 'envelope' single-bootstrap calibrators (zero double bootstrap).
  3. 10 Nasty Monotonic Null Distortions (L=20, P=190 pairs, N=3000, incl. strong LD Null #10)
     comparing:
       - WEFT_ANOVA (oracle-fail baseline)
       - Log_ANOVA (partial baseline)
       - Carlson_2x2 (rank-inversion baseline)
       - ACM_noLD (ablation proving LD breaks marginalization on Null #10)
       - ACM_L2 (plugin / gms / envelope + WEFT LD-balancing)
       - GE_WEFT (Tier-2 cross-fitted Neyman-orthogonal monotone-spline WEFT)
       - Unified_ScaleFree (Bonferroni alpha/2 on ACM-L2 + alpha/2 on GE-WEFT)
  4. 3 Planted Alternatives inside a curved sigmoid link:
       - Alt1: Crossover Watson-Crick pairing
       - Alt2: Non-crossover double-cancellation violation (strictly row/col monotone!)
       - Alt3: Smooth order-preserving positive-factor bilinear synergy

Writes:
  workspaces/04_weft_scalefree/results/v01_toy_gate.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Callable, Dict, Tuple

import numpy as np
from scipy.special import expit
from scipy.stats import norm

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from acm_cone import ACM4x4Projector, scott_lp_is_additive
from scalefree_engine import (
    _carlson_2x2_stat,
    _gms_snap_projection,
    _marginal_boundary_centers,
    eval_ispline_basis,
    fit_oof_sim,
    make_quantile_knots,
    run_acm_l2,
    run_carlson_rank_inversion,
    run_ge_weft,
    run_weft_anova,
)

RESULTS_DIR = SCRIPT_DIR.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================================
# 1. Unit Sanity Checks
# =============================================================================

def run_unit_checks(projector: ACM4x4Projector) -> Dict:
    rng = np.random.default_rng(7)
    # 1a. I-spline analytical derivative check
    x = np.linspace(-3.5, 3.5, 400)
    knots = make_quantile_knots(rng.normal(size=1000), n_knots=18)
    eps = 1e-6
    Ip, _ = eval_ispline_basis(x + eps, knots)
    Im, _ = eval_ispline_basis(x - eps, knots)
    _, M = eval_ispline_basis(x, knots)
    num_d = (Ip - Im) / (2 * eps)
    max_deriv_err = float(np.max(np.abs(num_d - M)))
    assert max_deriv_err < 1e-5, f"I-spline derivative mismatch: {max_deriv_err}"

    # 1b. Exact lower-abort parity check
    Yb = rng.normal(size=(200, 16))
    W = rng.uniform(0.5, 3.0, size=16)
    exact = projector.project_batch(Yb, W)
    tau = float(np.quantile(exact, 0.75))
    aborted = projector.project_batch_lower_abort(Yb, W, lower_abort=tau, hint_state=(0, 0, 0))
    mismatches = int(np.sum((exact >= tau) != (aborted >= tau)))
    assert mismatches == 0, f"Lower-abort parity mismatch: {mismatches}"

    # 1c. Verify Alt2 non-crossover double-cancellation matrix has 0 Carlson stat & >0 ACM-L2
    M_dc = build_noncrossover_dc_matrix()
    carl = _carlson_2x2_stat(M_dc, np.ones((4, 4)) * 0.01)
    sse_dc, _ = projector.project(M_dc, np.ones((4, 4)), return_proj=False)
    is_add = scott_lp_is_additive(M_dc)
    assert carl <= 1e-12, f"Alt2 matrix should have 0 crossover inversions, got {carl}"
    assert (not is_add) and sse_dc > 0.1, f"Alt2 matrix must violate M_add, got sse={sse_dc}"

    return {
        "ispline_max_deriv_err": max_deriv_err,
        "lower_abort_mismatches": mismatches,
        "alt2_carlson_stat": carl,
        "alt2_acm_sse_unit_w": sse_dc,
        "alt2_scott_additive": is_add,
    }


def build_noncrossover_dc_matrix() -> np.ndarray:
    """Strictly row-increasing and column-increasing 4x4 matrix violating double cancellation!
    Every row is strictly increasing, every column is strictly increasing (so ZERO 2x2
    crossover/rank inversions -> Carlson 2x2 has 0 signal!), yet additivity is strongly violated:
      M[0,1] > M[1,0] (b1-b0 > a1-a0)
      M[1,2] > M[2,1] (b2-b1 > a2-a1)
      M[2,3] > M[3,2] (b3-b2 > a3-a2)
      BUT M[0,3] < M[3,0] and M[0,2] < M[2,0] and M[1,3] < M[3,1]!
    """
    M = np.array([
        [0.0,  3.5,  3.6,  3.7],
        [0.1,  3.8,  7.5,  7.6],
        [3.9,  4.0,  7.7, 11.5],
        [7.8,  7.9,  8.0, 11.6],
    ], dtype=np.float64)
    # Verify strict row & col monotonicity
    assert np.all(np.diff(M, axis=1) > 0), "Rows not strictly increasing"
    assert np.all(np.diff(M, axis=0) > 0), "Cols not strictly increasing"
    # Center & scale to unit std
    M = (M - M.mean()) / M.std()
    return M


# =============================================================================
# 2. Adversarial Cone-Boundary Single-Bootstrap Calibration Suite
# =============================================================================

def run_cone_boundary_suite(projector: ACM4x4Projector, n_reps: int = 80, n_boot: int = 250) -> Dict:
    """Direct stress test of single-bootstrap calibration at the 4 nastiest non-convex
    cone boundaries of M_add(4x4) (single 4x4 table, heteroscedastic cell variances).
    """
    rng = np.random.default_rng(2026)
    boundaries = {
        "B1_flat_apex": np.zeros((4, 4)),
        "B2_row_cliff_flat_col": np.array([0.0, 20.0, 40.0, 60.0])[:, None] + np.zeros((1, 4)),
        "B3_equal_grid_ties": np.array([0.0, 8.0, 16.0, 24.0])[:, None] + np.array([0.0, 8.0, 16.0, 24.0])[None, :],
        "B4_70pct_dead_floor": np.maximum(0.0, np.array([0.0, 4.0, 10.0, 18.0])[:, None] + np.array([0.0, 4.0, 10.0, 18.0])[None, :] - 20.0),
    }
    # Verify all 4 true centers are strictly in M_add!
    for name, M0 in boundaries.items():
        s0, _ = projector.project(M0, np.ones((4, 4)), return_proj=False)
        assert s0 < 1e-10, f"Boundary {name} not in M_add: {s0}"

    out = {}
    kappa = 2.8  # ~ sqrt(log(2500))
    for name, M0 in boundaries.items():
        rej = {"plugin": 0, "gms": 0, "envelope": 0}
        for _ in range(n_reps):
            # Heteroscedastic cell variances (except B4 where dead floor has tiny variance)
            if name == "B4_70pct_dead_floor":
                true_v = np.where(M0 <= 0.0, 0.02, 1.0)
            else:
                true_v = rng.uniform(0.5, 2.0, size=(4, 4))
            # Observed noisy table (with estimated cell variance from n_c = 150)
            n_c = 150
            eps = rng.normal(0.0, np.sqrt(true_v))
            mu_hat = M0 + eps
            # Chi-square variance estimate
            v_hat = true_v * rng.chisquare(n_c - 1, size=(4, 4)) / (n_c - 1)
            W = 1.0 / np.maximum(v_hat, 1e-3 * float(np.median(v_hat)))

            t_obs, proj, st = projector.project_with_state(mu_hat, W)
            lower_abort = t_obs * (1.0 - 1e-12) if t_obs > 1e-9 else 0.0

            # Parametric heteroscedastic bootstrap noise matching cell variances
            eps_b = rng.normal(0.0, 1.0, size=(n_boot, 16)) * np.sqrt(v_hat.ravel())[None, :]

            sse_plug = projector.project_batch_lower_abort(
                proj.ravel()[None, :] + eps_b, W, lower_abort=lower_abort, hint_state=st
            )
            gms_c = _gms_snap_projection(proj, W, st, projector, kappa=kappa)
            sse_gms = projector.project_batch_lower_abort(
                gms_c.ravel()[None, :] + eps_b, W, lower_abort=lower_abort, hint_state=st
            )
            row_c, col_c = _marginal_boundary_centers(mu_hat, W)
            sse_row = projector.project_batch_lower_abort(
                row_c.ravel()[None, :] + eps_b, W, lower_abort=lower_abort, hint_state=st
            )
            sse_col = projector.project_batch_lower_abort(
                col_c.ravel()[None, :] + eps_b, W, lower_abort=lower_abort, hint_state=st
            )
            sse_env = np.maximum(np.maximum(sse_plug, sse_gms), np.maximum(sse_row, sse_col))

            for cname, sb in (("plugin", sse_plug), ("gms", sse_gms), ("envelope", sse_env)):
                p = (1.0 + float(np.sum(sb >= t_obs))) / (n_boot + 1.0)
                if p <= 0.05:
                    rej[cname] += 1

        out[name] = {k: v / n_reps for k, v in rej.items()}
        print(
            f"  [Boundary {name:24s}] type-I @ 0.05: "
            f"plugin={out[name]['plugin']:.3f}, gms={out[name]['gms']:.3f}, envelope={out[name]['envelope']:.3f}"
        )
    return out


# =============================================================================
# 3. Sequence Generators & 10 Nasty Monotonic Null Distortions + 3 Alternatives
# =============================================================================

def sample_sequences(rng: np.random.Generator, N: int, L: int, strong_ld: bool = False) -> np.ndarray:
    if not strong_ld:
        return rng.integers(0, 4, size=(N, L), dtype=np.int32)
    # Realistic haplotype-block LD + adjacent Markov stickiness:
    # Two major multi-locus haplotypes create nonlinear conditional shifts in S_{-ij} | (X_i, X_j)
    # so unbalanced marginal cell means violate M_add even under 0 epistasis (Marginalization Theorem)!
    X = np.empty((N, L), dtype=np.int32)
    X[:, 0] = rng.integers(0, 4, size=N)
    for j in range(1, L):
        stay = rng.random(N) < 0.72
        rand_b = rng.integers(0, 4, size=N)
        X[:, j] = np.where(stay, X[:, j - 1], rand_b)
    # Add realistic 2-clade LD block: clade C in {0,1} couples (X_0, X_1) non-additively to sites 2..9!
    # Specifically, when X_0 and X_1 match (0,0) or (3,3) -> enriched for clade 1 (high S_{-01});
    # when mismatched (0,3) or (3,0) -> enriched for clade 0 (low S_{-01}), STILL keeping full support in all 16 cells!
    x0 = rng.integers(0, 4, size=N)
    x1 = rng.integers(0, 4, size=N)
    X[:, 0] = x0
    X[:, 1] = x1
    # Haplotype match probability depends on (x0, x1) (e.g., recombination between 2 ancestral haplotypes)
    p_hap = np.where(((x0 == 0) & (x1 == 0)) | ((x0 == 3) & (x1 == 3)), 0.85,
            np.where(((x0 == 0) & (x1 == 3)) | ((x0 == 3) & (x1 == 0)), 0.15, 0.50))
    clade = (rng.random(N) < p_hap).astype(np.int32)
    for j in range(2, min(10, L)):
        # Clade 1 prefers base 3; clade 0 prefers base 0 (with 70% linkage)
        linked = rng.random(N) < 0.70
        X[:, j] = np.where(linked, np.where(clade == 1, 3, 0), rng.integers(0, 4, size=N))
    return X


def build_additive_index(rng: np.random.Generator, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Generate standardized additive latent index z = sum_k beta_k(X_k) with strong main effects."""
    N, L = X.shape
    beta_true = rng.normal(0.0, 1.0, size=(L, 4))
    beta_true -= beta_true.mean(axis=1, keepdims=True)
    # Give first 8 sites slightly stronger effects (realistic motif core + flank)
    weights = np.ones(L)
    weights[: min(8, L)] = 1.6
    beta_true *= weights[:, None]
    z = np.zeros(N, dtype=np.float64)
    for k in range(L):
        z += beta_true[k, X[:, k]]
    z = (z - z.mean()) / (z.std() + 1e-12)
    return z, beta_true


def generate_null_dataset(
    null_name: str, rng: np.random.Generator, N: int = 3000, L: int = 20
) -> Tuple[np.ndarray, np.ndarray]:
    strong_ld = (null_name == "N10_emp_cdf_strong_LD")
    X = sample_sequences(rng, N, L, strong_ld=strong_ld)
    z, beta_true = build_additive_index(rng, X)
    if strong_ld:
        # Ensure strong positive additive effect along the linked clade alleles (sites 2..9: base 3 > base 0)
        # Still 100% strictly additive (0 interactions!) so any unbalanced test fails via LD marginalization!
        z_ld = np.zeros(N, dtype=np.float64)
        for j in range(2, min(10, L)):
            z_ld += 0.65 * (X[:, j] == 3).astype(np.float64) - 0.65 * (X[:, j] == 0).astype(np.float64)
        z = z + z_ld
        z = (z - z.mean()) / (z.std() + 1e-12)
    eps = rng.normal(0.0, 1.0, size=N)

    if null_name == "N01_exp3z":
        y = np.exp(1.6 * z) + 0.5 * eps
    elif null_name == "N02_relu_cube":
        y = np.maximum(0.0, z + 0.3) ** 3 + 0.4 * eps
    elif null_name == "N03_sigmoid":
        y = expit(4.0 * z - 2.0) + 0.08 * eps
    elif null_name == "N04_hill6":
        u = np.exp(z)
        u6 = u ** 6
        y = u6 / (1.0 + u6) + 0.08 * eps
    elif null_name == "N05_hard_clip":
        y = np.clip(z + 0.4 * eps, -1.0, 1.0)
    elif null_name == "N06_binom_probit":
        p = np.clip(norm.cdf(1.5 * z), 1e-5, 1.0 - 1e-5)
        y = rng.binomial(25, p) / 25.0
    elif null_name == "N07_mult_lognorm":
        y = np.exp(1.1 * z + 0.4 * eps)
    elif null_name == "N08_staircase":
        y = np.where(z < -0.7, 0.0, np.where(z < 0.7, 1.0, 2.5)) + 0.25 * eps
    elif null_name == "N09_boxcox_neg05":
        u = np.log1p(np.exp(1.5 * z)) + 0.25
        y = ((u ** -0.5) - 1.0) / (-0.5) + 0.15 * eps
    elif null_name == "N10_emp_cdf_strong_LD":
        # Empirical-CDF warp + steep nonlinear tail under strong LD!
        # Wait: ensure monotone in z (population CDF warp of z = rank/N + exp tail)
        y = norm.cdf(2.2 * z) + 0.35 * np.exp(1.2 * z) + 0.25 * eps
    else:
        raise ValueError(f"Unknown null: {null_name}")
    return X, y


def generate_alt_dataset(
    alt_name: str, rng: np.random.Generator, N: int = 3000, L: int = 20
) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int]]:
    """Plant 1 interaction on pair (2, 7) inside a curved sigmoid link y = sigmoid(2.5 * phi) + eps."""
    X = sample_sequences(rng, N, L, strong_ld=False)
    z, beta_true = build_additive_index(rng, X)
    target = (2, 7)
    xi, xj = X[:, target[0]], X[:, target[1]]

    # Build z_minus strictly from sites k not in target, THEN standardize!
    z_minus = np.zeros(N, dtype=np.float64)
    for k in range(L):
        if k not in target:
            z_minus += beta_true[k, X[:, k]]
    z_minus = (z_minus - z_minus.mean()) / (z_minus.std() + 1e-12)

    if alt_name == "Alt1_crossover_WC":
        M_wc = np.zeros((4, 4))
        M_wc[0, 3] = M_wc[3, 0] = M_wc[1, 2] = M_wc[2, 1] = 1.0
        M_wc -= M_wc.mean()
        M_wc /= M_wc.std()
        phi = z + 0.55 * M_wc[xi, xj]
    elif alt_name == "Alt2_noncrossover_DC":
        # Strictly row- and column-monotone double-cancellation violation (0 crossover inversions!)
        M_dc = build_noncrossover_dc_matrix()
        phi = 0.65 * z_minus + 1.1 * M_dc[xi, xj]
    elif alt_name == "Alt3_order_preserving_bilinear":
        # Exact positive-factor bilinear synergy on (2, 7): a + b + lam * a * b in M_add!
        # Strictly order-preserving -> ACM-L2 & Carlson have exact zero power, GE-WEFT catches it!
        a_vec = np.array([0.1, 0.5, 1.0, 1.8])
        b_vec = np.array([0.1, 0.5, 1.0, 1.8])
        ai = a_vec[xi]
        bj = b_vec[xj]
        inter = ai + bj + 1.4 * ai * bj
        inter = (inter - inter.mean()) / inter.std()
        phi = 0.7 * z_minus + 0.9 * inter
    else:
        raise ValueError(f"Unknown alt: {alt_name}")

    phi = (phi - phi.mean()) / (phi.std() + 1e-12)
    y = expit(2.5 * phi) + rng.normal(0.0, 0.08, size=N)
    return X, y, target


# =============================================================================
# 4. Main Shootout Runner
# =============================================================================

NULL_LIST = [
    "N01_exp3z",
    "N02_relu_cube",
    "N03_sigmoid",
    "N04_hill6",
    "N05_hard_clip",
    "N06_binom_probit",
    "N07_mult_lognorm",
    "N08_staircase",
    "N09_boxcox_neg05",
    "N10_emp_cdf_strong_LD",
]

ALT_LIST = [
    "Alt1_crossover_WC",
    "Alt2_noncrossover_DC",
    "Alt3_order_preserving_bilinear",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reps", type=int, default=30, help="MC reps per null/alt")
    parser.add_argument("--boundary-reps", type=int, default=80, help="MC reps per cone boundary")
    parser.add_argument("--n", type=int, default=3000, help="Sample size N")
    parser.add_argument("--L", type=int, default=20, help="Sequence length L")
    parser.add_argument("--n-boot", type=int, default=250, help="Wild bootstrap replicates")
    parser.add_argument("--fast", action="store_true", help="Quick smoke mode (10 reps)")
    parser.add_argument("--profile", action="store_true", help="Time 1 replicate breakdown")
    parser.add_argument("--only-nulls", type=str, default="", help="Comma-separated subset of nulls")
    parser.add_argument("--skip-boundaries", action="store_true")
    args = parser.parse_args()

    if args.profile:
        projector = ACM4x4Projector(use_c=True)
        rng = np.random.default_rng(10001)
        X, y = generate_null_dataset("N01_exp3z", rng, N=args.n, L=args.L)
        xi = np.random.default_rng(555).choice(np.array([-1.0, 1.0]), size=(args.n, 200))
        t0 = time.time(); oof = fit_oof_sim(X, y, n_folds=5, seed=1); print(f"fit_oof_sim: {time.time()-t0:.2f}s")
        t0 = time.time(); r_ge = run_ge_weft(X, y, oof=oof, n_boot=200, seed=1, xi=xi); print(f"run_ge_weft: {time.time()-t0:.2f}s (min_p={r_ge['min_p_fwer']:.3f})")
        t0 = time.time(); r_an = run_weft_anova(X, y, n_boot=200, seed=1, xi=xi); print(f"run_weft_anova: {time.time()-t0:.2f}s (min_p={r_an['min_p_fwer']:.3f})")
        t0 = time.time(); r_p = run_acm_l2(X, y, projector, oof=oof, n_boot=200, seed=1, xi=xi, calibrators=("plugin",)); print(f"ACM plugin: {time.time()-t0:.2f}s (max_t={r_p['max_t_obs']:.2f}, min_p={r_p['calibrators']['plugin']['min_p_fwer']:.3f})")
        t0 = time.time(); r_g = run_acm_l2(X, y, projector, oof=oof, n_boot=200, seed=1, xi=xi, calibrators=("gms",)); print(f"ACM gms: {time.time()-t0:.2f}s (min_p={r_g['calibrators']['gms']['min_p_fwer']:.3f})")
        t0 = time.time(); r_e = run_acm_l2(X, y, projector, oof=oof, n_boot=200, seed=1, xi=xi, calibrators=("envelope",)); print(f"ACM envelope: {time.time()-t0:.2f}s (min_p={r_e['calibrators']['envelope']['min_p_fwer']:.3f})")
        return

    if args.fast:
        args.reps = 10
        args.boundary_reps = 30
        args.n_boot = 200

    t_start = time.time()
    projector = ACM4x4Projector(use_c=True)

    print("=== 1. Unit Sanity Checks ===")
    unit_res = run_unit_checks(projector)
    print("  Unit checks PASS:", json.dumps(unit_res))

    if not args.skip_boundaries:
        print(f"\n=== 2. Adversarial Cone-Boundary Calibration ({args.boundary_reps} reps) ===")
        boundary_res = run_cone_boundary_suite(projector, n_reps=args.boundary_reps, n_boot=args.n_boot)
    else:
        boundary_res = {}

    nulls_to_run = [x.strip() for x in args.only_nulls.split(",") if x.strip()] if args.only_nulls else NULL_LIST
    print(f"\n=== 3. {len(nulls_to_run)} Nasty Monotonic Null Distortions (N={args.n}, L={args.L}, {args.reps} reps) ===")
    null_res = {}
    for n_idx, null_name in enumerate(nulls_to_run):
        t0 = time.time()
        counts = {
            "WEFT_ANOVA": 0,
            "Log_ANOVA": 0,
            "Carlson_2x2": 0,
            "GE_WEFT": 0,
            "ACM_plugin": 0,
            "ACM_gms": 0,
            "ACM_envelope": 0,
            "Unified_env": 0,
        }
        if null_name == "N10_emp_cdf_strong_LD":
            counts["ACM_noLD_env"] = 0

        for r in range(args.reps):
            seed = 10000 * (n_idx + 1) + r
            rng = np.random.default_rng(seed)
            X, y = generate_null_dataset(null_name, rng, N=args.n, L=args.L)
            # Shared wild multipliers for fair comparison
            xi = np.random.default_rng(seed + 555).choice(np.array([-1.0, 1.0]), size=(args.n, args.n_boot))

            # Baselines
            res_anova = run_weft_anova(X, y, n_boot=args.n_boot, seed=seed, log_transform=False, xi=xi)
            res_log = run_weft_anova(X, y, n_boot=args.n_boot, seed=seed, log_transform=True, xi=xi)
            res_carl = run_carlson_rank_inversion(X, y)

            # Tier 2: GE-WEFT (also yields OOF SIM for WEFT LD-balancing!)
            oof = fit_oof_sim(X, y, n_folds=5, seed=seed)
            res_ge = run_ge_weft(X, y, oof=oof, n_boot=args.n_boot, seed=seed, xi=xi)

            # Tier 1: ACM-L2 + WEFT LD-balancing
            res_acm = run_acm_l2(
                X, y, projector=projector, oof=oof, use_ld_balancing=True,
                n_boot=args.n_boot, seed=seed, xi=xi,
                calibrators=("plugin", "gms", "envelope"), fast_max_only=True,
            )

            if res_anova["min_p_fwer"] <= 0.05: counts["WEFT_ANOVA"] += 1
            if res_log["min_p_fwer"] <= 0.05: counts["Log_ANOVA"] += 1
            if res_carl["min_p_fwer"] <= 0.05: counts["Carlson_2x2"] += 1
            if res_ge["min_p_fwer"] <= 0.05: counts["GE_WEFT"] += 1
            if res_acm["calibrators"]["plugin"]["min_p_fwer"] <= 0.05: counts["ACM_plugin"] += 1
            if res_acm["calibrators"]["gms"]["min_p_fwer"] <= 0.05: counts["ACM_gms"] += 1
            if res_acm["calibrators"]["envelope"]["min_p_fwer"] <= 0.05: counts["ACM_envelope"] += 1
            # Unified Two-Tier Bonferroni split (alpha/2 = 0.025 each)
            if (res_ge["min_p_fwer"] <= 0.025) or (res_acm["calibrators"]["envelope"]["min_p_fwer"] <= 0.025):
                counts["Unified_env"] += 1

            # Oracle-fail ablation on LD Null #10
            if null_name == "N10_emp_cdf_strong_LD":
                res_nold = run_acm_l2(
                    X, y, projector=projector, oof=None, use_ld_balancing=False,
                    n_boot=args.n_boot, seed=seed, xi=xi,
                    calibrators=("envelope",), fast_max_only=True,
                )
                if res_nold["calibrators"]["envelope"]["min_p_fwer"] <= 0.05:
                    counts["ACM_noLD_env"] += 1

        fwer = {k: v / args.reps for k, v in counts.items()}
        null_res[null_name] = fwer
        extra = f", ACM_noLD={fwer['ACM_noLD_env']:.2f}" if "ACM_noLD_env" in fwer else ""
        print(
            f"  [{null_name:22s}] ({time.time()-t0:4.1f}s) "
            f"ANOVA={fwer['WEFT_ANOVA']:.2f}, Log={fwer['Log_ANOVA']:.2f}, Carl={fwer['Carlson_2x2']:.2f} | "
            f"GE={fwer['GE_WEFT']:.2f}, ACM(plg/gms/env)={fwer['ACM_plugin']:.2f}/{fwer['ACM_gms']:.2f}/{fwer['ACM_envelope']:.2f}, "
            f"Unif={fwer['Unified_env']:.2f}{extra}"
        )

    print(f"\n=== 4. 3 Planted Alternatives inside Curved Sigmoid (N={args.n}, L={args.L}, {args.reps} reps) ===")
    alt_res = {}
    for a_idx, alt_name in enumerate(ALT_LIST):
        t0 = time.time()
        power = {
            "Carlson_2x2": 0,
            "GE_WEFT": 0,
            "ACM_plugin": 0,
            "ACM_gms": 0,
            "ACM_envelope": 0,
            "Unified_env": 0,
        }
        fp_offtarget = {k: 0 for k in power}
        for r in range(args.reps):
            seed = 50000 * (a_idx + 1) + r
            rng = np.random.default_rng(seed)
            X, y, target = generate_alt_dataset(alt_name, rng, N=args.n, L=args.L)
            xi = np.random.default_rng(seed + 777).choice(np.array([-1.0, 1.0]), size=(args.n, args.n_boot))

            res_carl = run_carlson_rank_inversion(X, y)
            oof = fit_oof_sim(X, y, n_folds=5, seed=seed)
            res_ge = run_ge_weft(X, y, oof=oof, n_boot=args.n_boot, seed=seed, xi=xi)
            t_idx = res_ge["pairs"].index(target)
            res_acm = run_acm_l2(
                X, y, projector=projector, oof=oof, use_ld_balancing=True,
                n_boot=args.n_boot, seed=seed, xi=xi,
                calibrators=("plugin", "gms", "envelope"), fast_max_only=True,
                target_pair_idx=t_idx,
            )

            def score_method(p_vec: np.ndarray, key: str, alpha: float = 0.05):
                if p_vec[t_idx] <= alpha:
                    power[key] += 1
                other = np.delete(p_vec, t_idx)
                if np.any(other <= alpha):
                    fp_offtarget[key] += 1

            score_method(res_carl["p_fwer"], "Carlson_2x2")
            score_method(res_ge["p_fwer"], "GE_WEFT")
            score_method(res_acm["calibrators"]["plugin"]["p_fwer"], "ACM_plugin")
            score_method(res_acm["calibrators"]["gms"]["p_fwer"], "ACM_gms")
            score_method(res_acm["calibrators"]["envelope"]["p_fwer"], "ACM_envelope")
            p_unif = np.minimum(res_ge["p_fwer"], res_acm["calibrators"]["envelope"]["p_fwer"]) * 2.0
            score_method(p_unif, "Unified_env")

        alt_res[alt_name] = {
            "power": {k: v / args.reps for k, v in power.items()},
            "offtarget_fwer": {k: v / args.reps for k, v in fp_offtarget.items()},
        }
        p_d = alt_res[alt_name]["power"]
        fp_d = alt_res[alt_name]["offtarget_fwer"]
        print(
            f"  [{alt_name:30s}] ({time.time()-t0:4.1f}s) "
            f"Power: Carl={p_d['Carlson_2x2']:.2f}, GE={p_d['GE_WEFT']:.2f}, "
            f"ACM(plg/gms/env)={p_d['ACM_plugin']:.2f}/{p_d['ACM_gms']:.2f}/{p_d['ACM_envelope']:.2f}, "
            f"Unif={p_d['Unified_env']:.2f} | Off-target FWER(Unif)={fp_d['Unified_env']:.2f}"
        )

    payload = {
        "config": vars(args),
        "elapsed_sec": time.time() - t_start,
        "unit_checks": unit_res,
        "cone_boundaries": boundary_res,
        "nulls": null_res,
        "alternatives": alt_res,
    }
    out_path = RESULTS_DIR / "v01_toy_gate.json"
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved {out_path} in {payload['elapsed_sec']:.1f}s")


if __name__ == "__main__":
    main()
