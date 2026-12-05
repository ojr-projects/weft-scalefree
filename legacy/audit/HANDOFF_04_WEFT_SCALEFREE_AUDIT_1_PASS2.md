# Audit Handoff — Track 04 (`WEFT-ScaleFree`) — `AUDIT 1`, Pass 2 (`DEV` Freeze Verification)

- **Track:** `04_weft_scalefree` (`tracks/04_weft_scalefree.md`)
- **Candidate Version:** `v0.4` (all `v04_*.json` artifacts freshly regenerated on the frozen `v0.4` engine; commit provenance embedded in JSONs).
- **Vault Status:** `VAL_DEV` and `VAULT_FINAL` remain **STRICTLY SEALED** across Arm-1B, HARPE DPR, and Wong 2018 (`workspaces/04_weft_scalefree/splits/SPLIT_PROTOCOL.md`, now with raw input file SHA256 checksums, expected `DEV` counts, partial-BED disclosure, and operational `VAL_DEV` pre-registration `H1`–`H4`).
- **O.J.R. Scoped Partial Compute Waivers (2026-12-04, approved by O.J.R.; to be entered in root `AUDIT_STATE.md`):**
  1. `T04-S2`: `R = 100` reps across all 10 two-way nulls (`0/100` proves CP95 upper `0.036 < 0.05`) + `R = 50` reps on `Alt1`–`Alt3` and 3-way scenarios (`Null3A/3B`, `Alt3A/3B`), instead of `R = 200` everywhere.
  2. `T04-S3`: `R = 500` on deployed 2-way `B4`, `R = 200` on deployed $4^3$ dead-floor, and outside-site-pair null at `N = 20,000` (`R = 25`), instead of `N = 213k`.
  3. `T04-S5`: `20` random-triad draws per fold on Wong (`N = 8k`) and `5` random-triad draws per fold on HARPE (`N = 213k`) in nested CV.

---

## 1. Disposition of All `AUDIT 1` Pass-1 Steers (`T04-S1` – `T04-S13`)

| Steer | Tag | Resolution in `v0.4` |
|---|---|---|
| **T04-S1** | `[BLOCKING]` | **FIXED:** Freshly regenerated `results/v04_synthetic_audit.json` and `results/v04_real_dev_climb.json` on one frozen engine with embedded `git_commit`, `engine_version`, raw file SHA256s, and per-stage timings. Committed real parser-based parity verifier `scripts/verify_audit1_pass2_parity.py`. Prior `v0.1`/`v0.2`/`v0.3` claims marked `SUPERSEDED` in `LAB_NOTEBOOK.md` Entry 004. |
| **T04-S2** | `[BLOCKING]` | **FIXED (within O.J.R. waiver):** Re-ran all 10 two-way nulls (`R = 100` each) + `Alt1`–`Alt3` (`R = 50`) + `Null3A/3B` & `Alt3A/3B` (`R = 50`) with naive `WEFT_ANOVA` / `OLS3` oracle-fails in every panel and exact Clopper-Pearson 95% CIs (never pooled-only). Explicitly scoped strict `FWER <= 0.05` certification to **Tier-1 `ACM-L2` / `ACM3_pair`** (`0/100` on all 10 nulls, CP95 upper `0.036`); framed Tier-2 `GE-WEFT` / `GE3_SD` honestly as an empirically calibrated discovery tier (`0.02–0.13` 2-way, `0.14–0.18` 3-way). |
| **T04-S3** | `[BLOCKING]` | **FIXED (within O.J.R. waiver):** Fresh pre-declared seed `20260401` running the **actual deployed** `run_acm_l2` / `run_acm_3way` paths (observation-level wild bootstrap + deployed $\kappa$): `B1`–`B3` (`R=150`), `B4` (`R=500`, `env = 0.038 [0.023, 0.059]` vs `plugin = 0.094`), new $4^3$ dead-floor (`R=200`, 80% floor, `env = 0.030 [0.011, 0.064]` vs `plugin = 0.065`), and outside-site-pair null (`N=20k, R=25`: `ACM2_env = 0.080`, `ACM3_pair_env = 0.000`). |
| **T04-S4** | `[BLOCKING]` | **FIXED:** Added `capped`, `absorbed`, and `n_cap_scan_extra` to `run_ge_weft_stepdown`; HARPE now reports `35` absorbed + `84` cap-scan (`capped=True, converged=False`). Replaced "exact Romano-Wolf strong FWER" with "empirically calibrated forward-stagewise step-down". |
| **T04-S5** | `[BLOCKING]` | **FIXED (within O.J.R. waiver):** Replaced non-nested CV with true nested 5-fold CV (all selection, OOF guard, and inner-CV ridge tuning strictly inside outer `tr`) + saturated all-pairs O2, position-agnostic 3-mer counts, all candidate triads, and random-triad controls (`20` draws Wong, `5` draws HARPE), reporting mean $R^2$ and $\Delta R^2 \pm$ fold SE. Withdrew claim that sparse WEFT O3 selection beats all-contiguous-3-mers in $R^2$. |
| **T04-S6** | `[BLOCKING]` | **FIXED:** Saturated all-171-pair O2 nested-CV baseline (`0.30820 ± 0.00283`) replaces unsaturated 35-pair `M4`; full comparator ladder reported transparently below. |
| **T04-S7** | `[BLOCKING]` | **FIXED:** Ran `ACM3_add` and `ACM3_pair` on **identical `(mu, W)`** with `ACM3_pair` warm-started from `ACM3_add` (`max_nesting_diff <= 0`), fixed global draw-index seeding (`draw_id_invariance_max_diff = 0.0`), reported interior-active $4^3$ rank (`n_interior_active_64`), and re-scored all candidate triads with `200` starts & `B = 1,000`. On HARPE's pre-specified 17 contiguous 3-mers, `4/17` clear `plugin <= 0.05` while **`0/17` clear `envelope <= 0.05`** (`p = 0.1399–0.4436`) — demoted to exploratory! `ikbkap [-1,3,5]` (`9/64` interior-active, `p_env_B1000 = 0.013`) explicitly demoted to exploratory. |
| **T04-S8** | `[BLOCKING]` | **FIXED:** Relabeled `removable_global_curvature_only` → `anova_only_unresolved` in code, JSON, and prose. |
| **T04-S9** | `[BLOCKING]` | **FIXED:** Added raw file SHA256 checksums, expected `DEV` counts, and operational `H1`–`H4` `VAL_DEV` pre-registration plan (with explicit exploratory list) to `splits/SPLIT_PROTOCOL.md`. |
| **T04-S10**–**S13** | `[WORDING]` | **FIXED:** Disclosed `Psph_WGA_Dorado.bed.part` (112 MB, 44% partial prefix) and dropped post-hoc Arm-1B biology prose (criterion #3 met by Tier-1 `ACM-L2 = 0/231` only); reported both raw & WEFT-balanced Carlson everywhere; updated Scott LP tolerances (`1e-8 * span`, margin `1e-6`), GMS/envelope empirical-calibration prose, and `run_v01_gate.py` docstring; harmonized 2-way `n_c < 2` masking (`single_obs_cell_masked = True`). |

---

## 2. Regenerated Claims-to-Artifact Ledger (`v0.4` Frozen JSONs)

### 2A. Synthetic & Deployed-Boundary Verification (`results/v04_synthetic_audit.json`)
- **Unit & Parity:** `gram_nnls_max_err = 2.11e-14`, `fast_basis_orth_err = 1.11e-15`, `lower_abort_mismatches = 0`, `nested_3way_t_pair = 9.7998 <= nested_3way_t_add = 10.1637`, `draw_id_invariance_max_diff = 0.0`, `single_obs_cell_masked = true`.
- **Deployed Fresh-Seed Cone Boundaries (`seed = 20260401`):**
  - `B1_flat_apex (R=150)`: `plugin = 0.013`, `gms = 0.027`, **`env = 0.007`** (`[0.000, 0.037]`)
  - `B2_row_cliff_flat_col (R=150)`: `plugin = 0.033`, `gms = 0.067`, **`env = 0.027`** (`[0.007, 0.067]`)
  - `B3_equal_grid_ties (R=150)`: `plugin = 0.000`, `gms = 0.033`, **`env = 0.000`** (`[0.000, 0.024]`)
  - **`B4_70pct_dead_floor (R=500)`**: `plugin = 0.094`, `gms = 0.042`, **`env = 0.038`** (`[0.023, 0.059]`)
  - **`B4_3way_dead_floor (R=200, floor=0.80)`**: `plugin = 0.065`, **`env = 0.030`** (`[0.011, 0.064]`)
  - **Outside-Site-Pair Null (`N=20,000, R=25`)**: `ACM2_env = 0.080` (`2/25`), **`ACM3_pair_env = 0.000`** (`0/25`)
- **All 10 Two-Way Monotonic Nulls (`R = 100` each = `1,000` reps):**
  - **Tier-1 `ACM_env`:** **`0.00` (`0/100`, CP95 `[0.000, 0.036]`) on ALL 10 nulls** (`N01`–`N10`), while `WEFT_ANOVA` hits `0.23–1.00` (`1.00` on `N01`/`N02`/`N03`/`N07`/`N10`) and `Carlson_raw = 1.00`, `ACM_noLD_env = 1.00` on `N10`.
  - **Tier-2 `GE_SD` / `Unified_SD` (empirically calibrated discovery tier):** `N01` `0.04/0.01`, `N02` `0.10/0.05`, `N03` `0.06/0.04`, `N04` `0.13/0.09`, `N05` `0.08/0.06`, `N06` `0.07/0.05`, `N07` `0.08/0.06`, `N08` `0.04/0.01`, `N09` `0.08/0.02`, `N10` `0.02/0.00`.
- **3 Planted 2-Way Alternatives (`R = 50` each):** `Alt1` Pow `1.00`, Off `Unif_SD = 0.02`; `Alt2` Pow `Carl=0.00, ACM=1.00, GE_SD=1.00`, Off `1p=0.70 → SD=0.12 / Unif=0.08`; `Alt3` Pow `Carl=0.00, ACM=0.00, GE_SD=1.00`, Off `1p=0.88 → SD=0.06 / Unif=0.04`.
- **$4^3$ Three-Way Gate (`R = 50` each, `L=8`, 56 triads):**
  - `Null3A`: `OLS3 = 1.00`, `ACM3_pair = 0.00 [0.071]`, `GE3_SD = 0.14 [0.267]`.
  - `Null3B`: `OLS3 = 1.00`, `phi1_GE3 = 1.00`, **`ACM3_pair = 0.00 [0.071]`**, `GE3_SD = 0.18 [0.314]`.
  - `Alt3A` (3-way XOR): Pow `ACM3_pair = 1.00`, `GE3_SD = 1.00`; Off `ACM3_pair = 0.00`, `GE3 1p=0.58 → SD=0.16`.
  - `Alt3B` (order-preserving): Pow `ACM3_pair = 0.26`, `GE3_SD = 1.00`; Off `ACM3_pair = 0.00`, `GE3 1p=0.68 → SD=0.12`.

### 2B. Real-Data `DEV` Climb (`results/v04_real_dev_climb.json`)
- **Full HARPE DPR (`N_dev = 213,416`, raw skewed score, zero `log()`):**
  - **Order-2 (171 pairs):** `WEFT_ANOVA_raw = 137`, `Log_ANOVA = 105`, `Carlson(raw/bal) = 35/41`, `GE_SD = 119` (`35` absorbed + `84` cap-scan, `capped=True, converged=False`), **`ACM-L2(env) = 49`** (`31.5s`, `0` `acm_only_not_ge`), `anova_only_unresolved = 22`. Shuffled null: `GE = 0.7276`, `ACM_env = 0.7313`.
  - **Nested 5-Fold CV:** `M0_GC_dinuc = 0.15286`, `M1_lin_O1 = 0.19210`, `M2_SIM_O1 = 0.19778`, **`M3_all_171_O2 = 0.30820`** (`+0.11043 ± 0.00135` vs `M2`), `M4_3mer_counts = 0.31916 (+0.01095)`, `M6_rand5 = 0.30952 (+0.00131)`, `M7_infold_top5_GE3 = 0.32185 (+0.01365 ± 0.00108)`, `M5_all_17_contig_O3 = 0.33234 (+0.02413 ± 0.00153)`.
  - **Order-3 (Pre-specified 17 contiguous 3-mers, identical `(mu, W)`, strong 200-start `B=1000`):** `ACM3_add = 17/17`, `ACM3_pair` `4/17` `plugin <= 0.05` (`[17,18,19]` `p=0.006`, `[18,19,20]` `p=0.013`, `[19,20,21]` `p=0.024`, `[26,27,28]` `p=0.044`), **`0/17` `envelope <= 0.05`** (`p = 0.1399–0.4436`, exploratory).
- **Wong 2018 5'SS MPSA (`DEV`, 3 canonical `GU` contexts):**
  - `brca2_9nt_GU` (`N=8,093`): `ACM-L2(env) = 1/21` (`[-1,3]`) vs `Carlson(raw/bal) = 0/0`, `GE_SD = 7` (`10` pairs lose sig after conditioning); nested CV `M2_SIM_O1 = 0.72267`, `M3_all_21_O2 = 0.82297`, `M4_3mer = +0.00717`, `M6_rand = -0.00248`, `M7_infold_WEFT_GE3 = +0.00425`, `M5_all_35 = +0.02252`; `ACM3_pair = 0/35`.
  - `smn1_9nt_GU` (`N=7,827`): **`ACM-L2(env) = 6/21`** (`[3,4],[-2,-1],[5,6],[-3,-1],[-3,3],[-3,-2]`) vs `Carlson(raw/bal) = 1/5`; nested CV `M2_SIM_O1 = 0.64026`, `M3_all_21_O2 = 0.76187`, `M4_3mer = +0.00997`, `M6_rand = -0.00571`, `M7_infold_WEFT_GE3 = +0.01826`, `M5_all_35 = +0.02349`; `ACM3_pair = 0/35`.
  - `ikbkap_9nt_GU` (`N=8,066`, `63.5%` floor): `ACM-L2(env) = 0/21` (`2.0/16` interior-active); nested CV `M3_all_21_O2 = 0.68856`, `M7_infold_WEFT_GE3 = -0.00214`; `ACM3_pair` `[-1,3,5]` (`9/64` interior-active, `p_env_B1000 = 0.0130`) explicitly **exploratory**.
- **Arm-1B (`Psph_WGA_Dorado.bed.part`, 112 MB 44% partial prefix, `N=15,000`):** `WEFT_ANOVA_raw = 63/231`, `Log_ANOVA = 5/231` → **Tier-1 `ACM-L2(gms/env) = 0/231`** (criterion #3 met by Tier-1 only; `GE_SD = 3/231`, exploratory).

---

## 3. Copy-Paste Prompt for Claude Fable (`AUDIT 1`, Pass 2)

```text
Perform AUDIT 1, Pass 2 (DEV Freeze Verification, read-only) on Track 04 (`WEFT-ScaleFree` v0.4) in `~/code/weft-hillclimb`.
Read `docs/audit/HANDOFF_04_WEFT_SCALEFREE_AUDIT_1_PASS2.md`, `workspaces/04_weft_scalefree/splits/SPLIT_PROTOCOL.md`, `workspaces/04_weft_scalefree/STATUS.md`, `workspaces/04_weft_scalefree/LAB_NOTEBOOK.md` (Entry 004), and verify resolution of Pass-1 steers `T04-S1`–`T04-S13` (honoring O.J.R.'s 3 scoped compute waivers on `S2`/`S3`/`S5`) across `scripts/{scalefree_engine.py,acm_cone_3way.py,run_v04_synthetic_audit.py,run_v04_real_dev.py,verify_audit1_pass2_parity.py}` and `results/{v04_synthetic_audit.json,v04_real_dev_climb.json}`.
Confirm whether Track 04 is now GO to unseal `VAL_DEV` under the pre-registered `H1`–`H4` plan in `splits/SPLIT_PROTOCOL.md`. Log Pass 2 in `docs/audit/AUDIT_LOG.md`.
```
