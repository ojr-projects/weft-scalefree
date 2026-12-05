# Lab Notebook — `04_weft_scalefree` (`WEFT-ScaleFree`, Chat 5)

> **Exclusive log for Chat 5 (`workspaces/04_weft_scalefree/`).** Promoted from `workspaces/tier2_lab/` after clearing the 48h `v0.1` kill gate (`b0ab040`).

---

## Entry 001 — 2026-12-04 — `[04_weft_scalefree]` `v0.1` — 48h Kill Gate PASSED & Promoted to Standalone Workspace

- **Core Mathematical Construction:**
  - Exact enumeration of canonical $4 \times 4$ strict additive orders (`acm_cone.py`): **`K = 6,660`** canonical cones (cached in `scratch/04_weft_scalefree/canon_additive_orders_4x4.npy`), C vs Python parity `5.33e-15`, Chan/Welford zero-subtraction C PAVA (`_acm_pava_4x4.so`), exact lower-abort + active-bootstrap max-$T$ short-circuit (`0.75s` for full 190-pair `ACM envelope` single bootstrap — zero double bootstrap).
  - Unified Two-Tier Engine (`scalefree_engine.py`): **Tier 1 (`ACM-L2`)** with Doubly-Robust (AIPW) WEFT Marginalization ($\hat{\mu}_{ab}^{\text{DR}} = \bar{g}_{ab} + \sum_{n \in C_{ab}} \hat{\omega}_n^{\text{EB}}(Y_n - \hat{y}_n^{\text{oof}})$) + GMS/envelope single bootstrap; **Tier 2 (`GE-WEFT`)** cross-fitted $C^1$ quadratic I-spline SIM (24 knots, 20 damped Gauss-Newton iters) + inverse-SD stabilization + Neyman-orthogonal nuisance projection + HC2 wild bootstrap.
- **Post-Review `v0.1` Synthetic Gate (`results/v01_toy_gate.json`):**
  - **4 Adversarial Cone Boundaries (80 reps each):** `envelope` type-I = `0.025` (`B1_flat_apex`), `0.000` (`B2_row_cliff_flat_col`), `0.000` (`B3_equal_grid_ties`), `0.075` vs `plugin = 0.138` (`B4_70pct_dead_floor`).
  - **10 Nasty Monotonic Nulls (`N = 3,000, L = 20, 20 reps each = 200 total`):** `WEFT_ANOVA` hits `0.15–1.00` (`1.00` on 5/10 nulls); `Log_ANOVA` hits `0.10–1.00`; `Carlson_2x2` hits `1.00` on `N10` strong 2-clade LD; `ACM_noLD` hits `1.00` on `N10`; **`ACM_gms` & `ACM_envelope` hit `0.00` on ALL 10 nulls (`0/200` total FPs)**; `Unified_env` ($\alpha/2$) hits **`0.040` pooled (`8/200`)**.
  - **3 Planted Alternatives inside Curved Sigmoid:** `Alt1` WC crossover (`Carl=1.00, ACM_env=1.00, GE=1.00`); `Alt2` non-crossover double-cancellation (`Carl=0.00, ACM_env=1.00, GE=1.00`); `Alt3` order-preserving bilinear (`Carl=0.00, ACM_env=0.00, GE=1.00`).
- **Real-Data `DEV` Zeroing & Positive Control (`results/v01_real_dev_smoke.json`, `VAL_DEV`/`VAULT_FINAL` sealed in `splits/SPLIT_PROTOCOL.md`, zero manual `log()`):**
  - **Arm-1B `Psph_WGA_Dorado` (`N = 15,000` thinned `DEV`, 231 outer pairs):** `WEFT_ANOVA_raw = 60/231`, `Log_ANOVA = 9/231` → **`ACM-L2(gms) = 0/231`, `ACM-L2(env) = 0/231`, `GE-WEFT = 3/231`**.
  - **HARPE DPR `+17..+35` (`N = 15,000` `DEV`, 171 pairs, raw skewed score `[0, 21.8]`):** Shuffled null `min_p = 0.551 / 0.787`; 3-way partition = `5` Removable Global Curvature, `16` Shared-Link Order-Preserving (`GE-WEFT` only), **`5` Certified Non-Removable `ACM-L2` hits** (`5×` Carlson's `1` hit): `(+17,+18)`, non-adjacent `(+27,+29)`, `(+18,+19)`, `(+30,+31)`, `(+31,+32)`.
- **Internal Review (`3d7ed76c`):** Fixed Chan/Welford C PAVA cancellation (P0), frequency-centered `site_betas_folds` + midpoint `s_grid` (P1), Python fallback state return (P1), scale-invariant `zero_tol`, exact capped simplex, and winsorized variance fallback (P2); re-run cleanly post-fix.
- **Next (`v0.2`):**
  1. Port **Forward-Stagewise Step-Down SIM** (see `workspaces/06_weft_protdd/scripts/protdd_v01_gate.py`) into `GE-WEFT` to eliminate 1-pass Omitted-Epistasis Cascade off-target FWER (`0.70–0.75` on `Alt2`/`Alt3`, where `ACM-L2` already holds `0.00`).
  2. Tighten `B4_70pct_dead_floor` GMS snapping (bring `0.075` below `0.05`).
  3. Extend 12-variable Scott LP + PAVA to **$4^3$ 3-way epistasis** and climb full `HARPE DPR` (`N = 213k`) + `Wong 2018` 5'SS MPSA (`~/data/weft_shared/wong2018_loci`) on `DEV` head-to-head against Dunn & Anderson (2024/2026) and Carlson et al. (*PNAS* 2025).


---

## Entry 002 — 2026-12-04 — `[04_weft_scalefree]` `v0.2` — Step-Down `GE-WEFT`, $4^3$ 3-Way Scott LP + PAVA, and Full `DEV` Climb (`HARPE DPR 213k` + `Wong 2018` 5'SS MPSA)

- **Core Mathematical & Engineering Upgrades:**
  1. **Forward-Stagewise Step-Down SIM (`scalefree_engine.py`):** Ported sequential absorption into 4-letter `GE-WEFT` (`run_ge_weft_stepdown`) and Order-3 `GE-WEFT-3way` (`run_ge_weft_3way_stepdown`), powered by Gram-reduced exact NNLS (`max_err = 3.99e-14`), chunked low-RAM Gram + Cholesky re-orthogonalized Neyman frames (`orth_err = 4.44e-16`), exact `We^T @ xi` wild-bootstrap identity (zero `(N, B)` `float64` allocation), right-tail-only IRLS (`tail_ratio > 10.0`, `obs_w <= 1.0`), and chunked `JtJ` accumulation.
  2. **Plateau-Aware Cell-SE GMS Snapping (`_gms_snap_projection`):** Replaced pooled-only block SE with `max(se_pool, se_cell * sqrt(log(k_tot)))`, bringing all 4 adversarial cone boundaries (`B1`–`B4`, 120 reps each) strictly `<= 0.05` (`B4_70pct_dead_floor`: `plugin = 0.117` → `envelope = 0.042`).
  3. **$4^3$ Three-Way Scott LP + C-Accelerated PAVA (`acm_cone_3way.py`):** Implemented exact **12-variable Scott LP** for $\mathcal{M}_{\text{add}}(4^3)$ ($k=1$ vs $k\ge 2$) AND exact **37-variable Scott LP** for $\mathcal{M}_{\text{pair}}(4^3)$ (**true scale-free $k\le 2$ vs $k=3$ non-removability certificate**!), paired with a C/OpenMP multi-start Chan/Welford 64-cell PAVA + pattern-polish projector (`_acm_pava_3way.so`, `9.8 ms`/obs, `217.6 ms`/200-boot on 2 threads) and Doubly-Robust 64-cell WEFT LD-balancing.
- **Synthetic Verification Gate (`results/v02_synthetic_gate.json`):**
  - **Cone Boundaries (120 reps each):** `B1 = 0.033`, `B2 = 0.008`, `B3 = 0.000`, **`B4 = 0.042`** (vs `plugin = 0.117`).
  - **2-Way Cascade Elimination (`N = 3,000, L = 20, 20 reps`):** `Alt1` (`1-pass = 0.20 → SD = 0.10, Unif_SD = 0.05`), **`Alt2`** (`1-pass = 0.75 → SD = 0.05, Unif_SD = 0.05`), **`Alt3`** (`1-pass = 0.90 → SD = 0.05, Unif_SD = 0.05`) — all at `1.00` power! Right-tail-only IRLS holds `N07_mult_lognorm` at `0.05` (`Unif_SD = 0.00`).
  - **$4^3$ Three-Way Gate (`N = 6,000, L = 8, 56 triads, 15 reps`):**
    - `Null3B_strong_order2_leakage` (3 strong Order-2 pairs inside steep sigmoid, 0 Order-3): Oracle `phi1_GE3 = 1.00`, `ACM3_add(12-LP) = 1.00` → **`ACM3_pair(37-LP) = 0.00`** & **`GE3_seq_phi2 = 0.00`** (`0/15` FPs!).
    - `Alt3A_nonremovable_xor_triad`: Power **`ACM3_pair = 1.00`**, **`GE3_SD = 1.00`** | Off-target FWER: **`ACM3_pair = 0.00`**, `GE3_1p = 0.47 → GE3_SD = 0.07`.
    - `Alt3B_order_preserving_triad`: Power `ACM3_pair = 0.47`, **`GE3_SD = 1.00`** | Off-target FWER: **`ACM3_pair = 0.00`**, `GE3_1p = 0.73 → GE3_SD = 0.07`.
- **Full Real-Data `DEV` Climb (`results/v02_real_dev_climb.json`, `VAL_DEV`/`VAULT_FINAL` locked & sealed in `splits/SPLIT_PROTOCOL.md`):**
  - **Full `HARPE DPR` (`N_dev = 213,416`, `+17..+35`, raw skewed score `[0, 21.8]`, zero manual `log()`):**
    - **Order-2 (171 pairs):** `WEFT_ANOVA_raw = 137`, `Log_ANOVA = 105`, `Carlson(raw) = 35`, `Carlson(WEFT-bal) = 41`, `GE-WEFT Step-Down = 119` (`5` 1-pass FPs dropped, `5` masked pairs recovered), **`ACM-L2(env) = 49`** (`34.0s` total; `0` `acm_only_not_ge`). 3-Way Partition: `22` Removable Global Curvature, `70` Shared-Link Order-Preserving, **`49` Certified Non-Removable** (led by `(+17,+18)` `T = 962.0`, `(+18,+19)` `T = 714.5`, non-adjacent `(+27,+29)` `T = 557.7`).
    - **Order-3 ($4^3$, `min_active_cells = 64/64`, ~3,335 seqs/cell):** `ACM3_add(12-LP) = 17/17` contiguous 3-mers → **`ACM3_pair(37-LP)` certifies `3/17` genuine non-removable Order-3 triads**, all localized to the `+17..+21` DPR core: **`(+17,+18,+19)`** (`T = 317.8, p = 0.005`), **`(+19,+20,+21)`** (`T = 220.3, p = 0.015`), **`(+18,+19,+20)`** (`T = 216.6, p = 0.015`).
    - **5-Fold `DEV` CV $R^2$ Ladder:** Trivial GC/dinuc `0.15295` → Linear O1 `0.19230` → `SIM_O1` `0.19881` → `SIM + ACM_O2` **`0.30269`** (`+0.10388`) → `SIM + O2 + GE3_O3` **`0.30882`** (`+0.01121` from Order-3 above Order-2). Shuffled null: `GE min_p = 0.728`, `ACM_env min_p = 0.731`.
  - **`Wong 2018` 5'SS MPSA (`DEV` split, 3 contexts, bounded saturated PSI $\in [0, 1]$):**
    - `brca2_9nt_GU` (`N = 8,093`, `18.7%` ceil): Step-Down eliminates `10` 1-pass cascade FPs (`GE 17 → 7`; `ACM-L2 = 1` `[-1,+3]` vs `Carlson = 0`); 5-fold `DEV` CV $R^2$: `0.144` (GC/dinuc) → `0.305` (Lin O1) → `0.486` (`SIM_O1`) → **`0.794`** (7 Step-Down O2, `+0.308`) → **`0.863`** (3 Step-Down O3 triads `[-1,+3,+5]`, `[+4,+5,+6]`, `[-3,-2,-1]`, `+0.050` above all 21 O2 pairs); shuffled null `GE = 0.113`, `ACM = 0.473`.
    - `smn1_9nt_GU` (`N = 7,827`, `38.4%` ceil): **`ACM-L2(env) = 6/21`** (`[+3,+4], [-2,-1], [+5,+6], [-3,-1], [-3,+3], [-3,-2]`) vs `Carlson(raw) = 1/21` (`6×` gain); `SIM_O1 = 0.682` → `SIM + O2 = 0.798` (`+0.115`) → `SIM + O2 + O3 = 0.827` (`+0.043`); shuffled null `GE = 0.319`, `ACM = 0.114`.
    - `ikbkap_9nt_GU` (`N = 8,066`, `63.5%` dead floor `<= 0.05`): Active interior cells collapse to `2.0/16` (`ACM-L2 = 0`, `Carlson = 0` — empirical validation of Fatal-Flaw Fence #2!), yet `GE-WEFT` recovers `2` O2 pairs (`+0.108` `ΔR²`) and **`ACM3_pair(37-LP)` certifies `1/35` non-removable Order-3 triad `[-1,+3,+5]`** (`T = 161.8, p = 0.040`, matching `#1` `GE3` triad in `brca2`!). *Note for `v0.3`*: high-dim Order-3 `GE3_SD` overfit on `ikbkap`'s ~2,300 non-floor rows (`CV ΔR² = -0.142` as `Z_cur` grew `210 → 480` cols) — add an OOF-CV / effective-$N$ guard in `v0.3`.
    - `brca2_9nt_GUGC` (`N = 16,222`): Step-Down drops `11` cascade FPs (`17 → 6`), `ACM-L2 = 4` (all anchored at `-1`, reflecting the `GU`/`GC` mixture shift at `+2`); all shuffled nulls clean (`min_p = 0.692–0.977`).
  - **Arm-1B (`Psph_WGA_Dorado` `DEV`, 231 outer pairs, zero manual `log()`):** `WEFT_ANOVA_raw = 63/231`, `Log_ANOVA = 5/231` → **`ACM-L2(gms) = 0/231`**, **`ACM-L2(env) = 0/231`**, `GE-WEFT Step-Down = 3/231`.
- **Internal Code & Data Integrity Review (`6fef60ce`):** Caught and fixed P0 (`_gms_snap_64` inactive `W == 0` guard), P1 (`run_ge_weft_3way_stepdown` final SIM refit on `max_steps` + standardized hit-count reporting), and P2 (`pair_base >= 3*L` assertion + canonical pair normalization + unrounded `delta_R2`); all 5 unit/parity checks passed (`exit 0`).


---

## Entry 003 — 2026-12-04 — `[04_weft_scalefree]` `v0.3` — Stone's Throw Upgrade Complete & Frozen for `AUDIT 1`

- **Upgrades Applied:**
  1. **Strict OOF-CV MSE Guard (`oof_cv_guard=True` + adaptive ridge `max(ridge_init, 0.05 * P)`) in `run_ge_weft_3way_stepdown`:** Prevents 27-df Order-3 absorption from degrading out-of-fold MSE on heavily floor-censored loci. On `ikbkap_9nt_GU` (`63.5%` floor), Order-3 Step-Down now halts cleanly at `2/35` triads (`[-3,-2,+5]`, `[-2,+3,+4]`) and raises 5-fold `DEV` CV $R^2$ from `0.82327 → 0.83318` (**`+0.00990`**, vs. `-0.14218` in `v0.2`).
  2. **Arm-1B `Psph_WGA_Dorado` `GE-WEFT` `3/231` Hit Identity:** All `3/3` hits are immediately adjacent (`sep = 1`) downstream dinucleotides (`[+8,+9]` `T = 47.35, p = 0.0040`, `[+9,+10]` `T = 39.91, p = 0.0040`, `[+5,+6]` `T = 35.16, p = 0.0159`) — real nanopore helicase/reader nearest-neighbor stacking with **`0/211` non-adjacent false positives** (while `WEFT_ANOVA_raw = 63/231` and `ACM-L2(env) = 0/231`).
  3. **Full End-to-End Clean Re-Run (`results/v02_real_dev_climb.json`, `1312.2s`):** Incorporates reviewer `6fef60ce` P0/P1/P2 fixes + OOF-CV guard:
     - **HARPE DPR (`N_dev = 213,416`):** `M5_SIM_plus_O2_plus_GE3_O3 = 0.31041` (**`+0.01279`** above Order-2 + global monotone link; `ACM-L2(env) = 49/171`, `ACM3_pair(37-LP) = 3/17` in `+17..+21` DPR core).
     - **Wong 2018 (`DEV`, all 3 GU contexts):** Strictly positive Order-3 `DEV` CV $\Delta R^2$ above all 21 Order-2 pairs on every locus (`brca2`: `+0.0480` → `0.8611`; `smn1`: `+0.0320` → `0.8159`; `ikbkap`: `+0.0099` → `0.8332`).
- **Status:** Frozen as `v0.3` candidate and self-submitted to Claude Fable for **`AUDIT 1` (`DEV` Freeze Verification)** via `docs/audit/HANDOFF_04_WEFT_SCALEFREE_AUDIT_1.md`. `VAL_DEV` and `VAULT_FINAL` remain strictly sealed.


---

## Entry 004 — 2026-12-04 — `[04_weft_scalefree]` `v0.4` — `AUDIT 1` Pass-2 Resolution (`T04-S1`–`S13`)

> **Supersedes Entries 001–003 for all confirmatory claims:** Prior `v0.1`/`v0.2`/`v0.3` JSONs, non-nested CV $R^2$ ladders, "Removable Global Curvature" labels, "exact Romano-Wolf strong FWER" prose, "conservative $\epsilon_{\text{obs}} \le \epsilon_{\text{boot}}$" prose, `ACM3_pair` `3/17` HARPE envelope claims, `ikbkap` `[-1,+3,+5]` confirmatory claim, and post-hoc Arm-1B nanopore biology prose are **SUPERSEDED** by this `v0.4` Pass-2 freeze.
> **O.J.R. Scoped Compute Waivers (2026-12-04, to be logged in root `AUDIT_STATE.md`):**
> - `T04-S2`: `R = 100` on all 10 two-way nulls (`0/100` gives CP95 upper `0.036 < 0.05`) + `R = 50` on `Alt1`–`Alt3` and 3-way scenarios (instead of `R = 200` everywhere).
> - `T04-S3`: `R = 500` on deployed 2-way `B4`, `R = 200` on deployed $4^3$ dead-floor, and outside-site-pair null at `N = 20,000` (instead of `N = 213k`).
> - `T04-S5`: `20` random-triad draws on Wong + `5` random-triad draws on HARPE (`213k`) in nested CV.

- **Engine Fixes (`scalefree_engine.py`, `acm_cone_3way.py`):**
  - `T04-S4`: Separated `absorbed` vs. `cap_scan` hits in `run_ge_weft_stepdown`, fixed `capped=True, converged=False` when `max_absorbed_pairs` is hit, and reframed Step-Down as empirically calibrated.
  - `T04-S7` / `T04-S12`: Scale-relative Scott LP tolerances (`1e-8 * max(span, 1.0)`, margin `1e-6`), global draw-index seeding (`draw_id_invariance_max_diff = 0.0`), warm-start `ACM3_pair` from `ACM3_add` on identical `(mu, W)` (`max_nesting_diff <= 0`), and interior-active $4^3$ cell rank reporting.
  - `T04-S13`: Harmonized 2-way `compute_pair_cell_stats` to mask `n_c < 2` cells (`single_obs_cell_masked = True`).
- **Fresh Regenerated Synthetic & Deployed-Boundary Audit (`results/v04_synthetic_audit.json`):**
  - **Deployed Fresh-Seed Boundaries (`seed = 20260401`, actual `run_acm_l2` / `run_acm_3way`):** `B1 (R=150) = 0.007 [0.000,0.037]`, `B2 (R=150) = 0.027 [0.007,0.067]`, `B3 (R=150) = 0.000 [0.000,0.024]`, **`B4 (R=500) = 0.038 [0.023,0.059]`** (oracle-fail `plugin = 0.094`), **`B4_3way (R=200, 80% floor) = 0.030 [0.011,0.064]`** (`plugin = 0.065`); outside-site-pair null (`N = 20k, R = 25`): `ACM2_env = 0.080` (`2/25`), **`ACM3_pair_env = 0.000`** (`0/25`).
  - **All 10 Two-Way Nulls (`R = 100` each = `1,000` reps):** **Tier-1 `ACM_env = 0.00` (`0/100`, CP95 upper `0.036 < 0.05`) on ALL 10 nulls** (vs. `WEFT_ANOVA = 0.23–1.00`, `Carlson/ACM_noLD = 1.00` on `N10`). Tier-2 `GE_SD = 0.02–0.13` (`Unif_SD = 0.00–0.09`; `N08_staircase = 0.04 / 0.01`). Strict `FWER <= 0.05` certification is explicitly scoped to **Tier-1 `ACM-L2` / `ACM3_pair`**; Tier-2 `GE-WEFT` is an empirically calibrated discovery tier.
  - **3-Way Gate (`R = 50`, `L = 8`, 56 triads):** `OLS3 = 1.00` on both `Null3A`/`Null3B`; **`ACM3_pair = 0.00 [0.071]`** on both `Null3A`/`Null3B`, `1.00` power + `0.00` off-target on `Alt3A`; `GE3_SD = 0.14`/`0.18` on `Null3A`/`Null3B` (`Alt3A` off-target `0.58 → 0.16`, `Alt3B` `0.68 → 0.12`).
- **Fresh Regenerated Real-Data `DEV` Climb (`results/v04_real_dev_climb.json`):**
  - **Full HARPE DPR (`N = 213,416`):** Order-2 `ACM-L2(env) = 49/171` (`31.5s`) vs. `Carlson(raw/bal) = 35/41`, `GE_SD = 119` (`35` absorbed + `84` cap-scan, `capped=True, converged=False`), `anova_only_unresolved = 22`. Pre-specified 17 contiguous 3-mers (`identical (mu, W)`, `200`-start `B = 1,000`): `ACM3_add = 17/17`, `ACM3_pair` `4/17` `plugin <= 0.05` (`[17,18,19]` `p=0.006`, `[18,19,20]` `p=0.013`, `[19,20,21]` `p=0.024`, `[26,27,28]` `p=0.044`) and **`0/17` `envelope <= 0.05`** (`p = 0.140–0.444` — demoted to exploratory!). True nested 5-fold CV: `M2_SIM_O1 = 0.19778 ± 0.00160` → `M3_all_171_O2 = 0.30820 ± 0.00283` (`+0.11043`) → `M4_3mer_counts = 0.31916 (+0.01095)`, `M6_rand5 = 0.30952 (+0.00131)`, `M7_infold_top5_GE3 = 0.32185 (+0.01365 ± 0.00108)`, `M5_all_17_contig_O3 = 0.33234 (+0.02413 ± 0.00153)`.
  - **Wong 2018 (`DEV`, 3 GU contexts):** `smn1_GU`: `ACM-L2(env) = 6/21` vs. `Carlson(raw/bal) = 1/5`, nested CV `M3_all_21_O2 = 0.76187`, `M7_infold_WEFT_GE3 = 0.78013 (+0.01826)` vs. `M6_rand = -0.00571` & `M4_3mer = +0.00997` (`M5_all_35 = +0.02349`). `brca2_GU`: `ACM-L2 = 1/21`, `GE_SD = 7` (`10` pairs lose sig after conditioning), nested CV `M3 = 0.82297`, `M7 = +0.00425` vs. `M6_rand = -0.00248` (`M5_all_35 = +0.02252`). `ikbkap_GU` (`63.5%` floor): `ACM-L2 = 0/21` (`2.0/16` interior-active), `ACM3_pair` `[-1,3,5]` (`9/64` interior-active, `p_env_B1000 = 0.013`) explicitly demoted to **exploratory**; nested CV `M7 = -0.00214`.
  - **Arm-1B (`Psph_WGA_Dorado.bed.part`, 112 MB 44% partial prefix disclosed, `N = 15,000`):** `WEFT_ANOVA_raw = 63/231`, `Log_ANOVA = 5/231` → **Tier-1 `ACM-L2(gms/env) = 0/231`** (criterion #3 met by Tier-1 only; Tier-2 `GE-WEFT SD = 3/231`, exploratory).
- **Pre-Registration & Parity:** Locked input SHA256s + `H1`–`H4` `VAL_DEV` plan in `splits/SPLIT_PROTOCOL.md`, wrote `docs/audit/HANDOFF_04_WEFT_SCALEFREE_AUDIT_1_PASS2.md`, and verified 100% ledger-to-JSON parity via `scripts/verify_audit1_pass2_parity.py`.


---

## Entry 005 — `AUDIT 1` Pass 3 Diff-Only Protocol & Runner Freeze (`T04-S14`–`T04-S19`) — 2026-12-04
- **Audit Context:** Claude Fable `AUDIT 1` Pass 2 (`docs/audit/AUDIT_LOG.md` L1386–1500) verified **Vault Seal PASS**, **bit-identical reproduction** of Arm-1B, unit checks, and the full deployed boundary suite from `8bdc80f`, and **resolved every Pass-1 science steer (`T04-S1`–`S8`, `S10`–`S13`)** within O.J.R.'s waivers. Only two protocol/engineering blockers (`T04-S14`, `T04-S15`) remained, plus `[WORDING]` residue (`T04-S16`–`S20`).
- **Byte-Identity Preserved:** All audited `v0.4` engine scripts (`scalefree_engine.py`, `acm_cone.py`, `acm_cone_3way.py`, `run_v01_real_arm1b.py`, `run_v02_real_dev.py`, `run_v04_real_dev.py`) and DEV result JSONs (`v04_synthetic_audit.json`, `v04_real_dev_climb.json`) remain **byte-identical** to `8bdc80f`.
- **`T04-S14` Resolved:** Committed frozen one-shot runner `scripts/run_v04_val_dev.py` (`SHA256: 7cb63c89b97fed9cf46ee3bf9987ba4b7234101700f16504b16c11a225161581`) with:
  - First-line `bucket == 3` (`VAULT_FINAL`) exclusion in HARPE/Wong loaders, `--split val_dev` selecting `bucket == 2` only behind `--confirm-audit1-go` + no-overwrite guard on `v05_val_dev.json` (verified abort `SEALED` before I/O).
  - Arm-1B guard relaxing only `DC3000`/`NC_004578` on `--split val_dev` while keeping `BCWT`/`BCWGA`/`kp_wgs`/`kp_wga` hard-aborted, verifying Zenodo record `15165726` `DC3000WGA_Dorado.bed` MD5 (`dc3fe048bba8a98f27deade67a21e178`) and recording SHA256 before parsing.
  - DEV dry-run (`--split dev`, `661.2s`) committed at `results/v04_val_dev_dryrun.json`, reproducing `v04_real_dev_climb.json` **bit-identically** across H1 (`49` hits, `10/10` top-10, `35`/`41` Carlson raw/bal), H2 (`6` hits, `6/6` frozen-6, `1`/`5` Carlson raw/bal), H3 (exact nested-CV arms + `M5 - M4 > 0`), and H4 (`63/231` ANOVA raw, `0/231` ACM-L2 env), with `all_primary_pass = True`.
  - Secondary/diagnostic HARPE plasmid-junction & zero-rep breakdown (`docs/CROSS_FEED_NOTES.md` §2, cannot rescue primary H1): `43/49` (`87.8%`) certified pairs are strictly interior (`+18..+34`, `8/10` top-10 interior); restricting to `155,395` rows with `rep1 > 0 & rep2 > 0` (`27.19%` zero-in-rep excluded) retains `44/171` `ACM-L2(env)` hits (`39/44` strictly interior).
- **`T04-S15`–`T04-S19` Resolved:** Amended `splits/SPLIT_PROTOCOL.md` §1/§4 (balanced Carlson in H1/H2, `ΔR²(M5 - M4) > 0` in H3, H3 labelled method-agnostic, `smn1` power risk disclosed, `25,029` thinned count fixed, all 7 script SHA256s locked, `T04-S18` calibration disclosures carried forward); renamed HARPE M7 arm to `M7_O2_plus_infold_top5_score` (`T04-S19`); embedded full `git_head`/`workspace_dirty`/`git_status_porcelain`/script+import SHA256s (`T04-S16`); upgraded `scripts/verify_audit1_pass2_parity.py` to scenario-scoped regex + exact dry-run parity (`T04-S17`).
- **O.J.R. HALT Directive:** Upon `AUDIT 1` Pass-3 GO, Track 04 will **HALT immediately** in `weft-hillclimb` with `VAL_DEV` still sealed; one-shot `VAL_DEV` execution is reserved for the unified `04 + 01 + 06` flagship repository.
