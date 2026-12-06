# `SANDBOX` Lab Notebook (`LAB_NOTEBOOK.md`) — `weft-scalefree`

> **Purpose (`AGENTS.md` §3):** Chronological record of every unification step, synthetic calibration gate, `DEV` benchmark iteration, fresh internal code/data integrity review fix, and "Stone's Throw" check.
> **`VAL_DEV` and `VAULT_FINAL` remain strictly sealed throughout `SANDBOX`.** All upstream legacy logs live read-only in `legacy/{01_weft_skeleton,04_weft_scalefree,06_weft_protdd}/LAB_NOTEBOOK.md` and `legacy/audit/`.

---

## Entry 000 — 2026-12-04 — Unified Repository Scaffolded (`v0.0`, `695db51`)
- Created standalone flagship methods repo `weft-scalefree` under Two-Speed `SANDBOX` governance + mandatory continuous push rule (`39b7156`).

---

## Entry 001 — 2026-12-05 — Complete Upstream `AUDIT 1` Intake & Verbatim Legacy Migration (`v0.0-intake`)
- **Upstream Snapshot:** `ojr-projects/weft-hillclimb @ 91939fe79556debe8d5bcb290dccd198180c9c0a`.
- **All Three Upstream Tracks Cleared `AUDIT 1` (`GO`) With `VAL_DEV` & `VAULT_FINAL` 100% Sealed:**
  1. `01_weft_skeleton` (`6fe0f1a` / `4ee71fc` / `a5d50ba`) — Claude Fable Pass 3 **GO** (`0` `[BLOCKING]`, carry-forwards `T01-S19..S20`).
  2. `04_weft_scalefree` (`8bdc80f` / `beb4baa` / `f2c506a`) — Claude Fable Pass 3 **GO** (`0` `[BLOCKING]`, carry-forwards `T04-S21..S22`, waivers `S2/S3/S5`).
  3. `06_weft_protdd` (`93051e9` / `90d3a61` / `1358070` / `91939fe`) — Pass 3 **GO** under O.J.R.-authorized independent auditor exception (`0` `[BLOCKING]`, carry-forwards `T06-S59..S61`, waivers `S10/S19/S27/S41/S51`; all 4 Core Claims verified: `CR9114 H3` SIM win `+0.00754`, sequential $k=2\to 3\to 4$, `Harmonic ⊕ B^perp SKAT` with matched `v_loc(phi)` studentization, and `PSERM` fair-`l2_add` `+0.01211` / `HarmPerp` `+0.0137..0.0148`; `Matched-Fisher dd` & `Omicron` mAb MWU cleanly demoted to `[EXPLORATORY]`).
- **Migrated Artifacts (`legacy/`, strictly read-only):** `97` files (`2.06 MB`), SHA256-locked in [`legacy/SHA256SUMS.txt`](legacy/SHA256SUMS.txt) and indexed in [`legacy/PROVENANCE.md`](legacy/PROVENANCE.md), including all 3 workspaces (`scripts/`, `results/`, `splits/`, `LAB_NOTEBOOK.md`, `STATUS.md`), all 9 handoffs, Pass-3 exception report, verbatim extracted `AUDIT_LOG` slices (`01`, `04`, `06`), and track briefs.
- **Outward Plan Locked:** Committed [`ROADMAP.md`](ROADMAP.md) and updated [`docs/SCIENTIFIC_BLUEPRINT.md`](docs/SCIENTIFIC_BLUEPRINT.md) and [`AUDIT_STATE.md`](AUDIT_STATE.md) (`Mode A — SANDBOX ACTIVE`).
- **Next Concrete Action (`v0.1`):** Lock unified intersection splits (`splits/SPLIT_PROTOCOL.md`, fixing the `01` vs `04` hash-salt overlap on `HARPE` & `Wong 2018`!) + build `src/weft_scalefree/vault_guard.py` (with pre-read `VAL_DEV_OPENED.lock` sentinel) + port and unify `src/weft_scalefree/{layer0_ipf,conjoint,skeleton,sim_ho,incumbents}.py` with bit-exact parity against `legacy/`.

---

## Entry 002 — 2026-12-05 — Milestone `v0.1` Completed: Unified Strict-Intersection Splits, Hardened Vault Guard, & Core Engines Parity-Verified
- **Unified Strict-Intersection Splits Locked (`splits/SPLIT_PROTOCOL.md`, `splits/SHA256SUMS`, `splits/SHA256SUMS_PROTDD.txt`):**
  - Constructed purely from upstream protocols and SHA256 digests (`legacy/{01,04,06}`) without opening, parsing, or touching any sealed `VAL_DEV` or `VAULT_FINAL` file (`33/33` `protdd_data` + `Arm-1B` + `HARPE` + `Wong 2018` + `APOBEC3A` verified).
  - Enforces exact set-intersection splits on `HARPE DPR` (`VAL_DEV_unified = VAL_DEV_01 ∩ {b04 >= 2}`, `VAULT_FINAL_unified = VF_01 ∩ VF_04`) and `Wong 2018` (`DEV_unified = (b01 < 50) | (b04 < 2)`, `VAULT_FINAL_unified = (b01 >= 75) & (b04 == 3)`), plus exact 1-to-1 inheritance on `Arm-1B`, `APOBEC3A`, `CR9114`, `Omicron BA.1 RBD`, and `Emibetuzumab PSERM`.
- **Hardened Vault Guard (`src/weft_scalefree/vault_guard.py`):**
  - Implemented first-line vault guards for `HARPE`, `Wong 2018`, `Arm-1B` (case-insensitive strain/contig exclusion), `PCAWG`/`APOBEC3A`, `CR9114`, `Omicron`, and `PSERM`; `enforce_clean_tree`; `verify_runtime_hashes`; `verify_legacy_immutability`; and atomic `O_CREAT | O_EXCL` (`+ O_NOFOLLOW`) `VAL_DEV_OPENED.lock` / `VAULT_FINAL_OPENED.lock` pre-read sentinels (`T01-S19`, `T04-S21`) requiring explicit `expected_hashes` coverage by default.
- **Unified Core Mathematical Engines (`src/weft_scalefree/{__init__,layer0_ipf,skeleton,conjoint,sim_ho,incumbents}.py`):**
  - `layer0_ipf.py`: Batched `4x4x4`, `4x4xK`, and `2x4x4x4` IPF + SQUAREM + HiGHS LP facial reduction + O(1) hypergeometric null samplers (`0.00e+00` diff vs `legacy/01` & `legacy/04`).
  - `skeleton.py`: 5-regime calibration/classification, conditional-binomial Jeffreys calibration, `WEFT-Secant` + IUT excess (`0.00e+00` diff vs `legacy/01`), plus `M_chain(4^3)` `BASIS_CHAIN_3WAY` & `scott_lp_3way_chain` (`M_add ⊂ M_chain ⊂ M_pair`).
  - `conjoint.py`: `ACM4x4Projector` (`K = 6,660`, C/OpenMP PAVA), `ACM3WayProjector`, DR AIPW `run_acm_l2` & `run_acm_3way`, and exact $2^3$ binary conjoint engine (`binary_3way_is_pairwise_exact` Catalan rank-dominance with `0/1000` LP mismatches + exact 56-face `Binary3WayConjointProjector` matching brute-force over all `24,192` feasible strict orders to `2.22e-16` in `40.35 us/table` + `run_acm_binary_3way`).
  - `sim_ho.py`: Scale-invariant pivoted QR `fast_qr_orth` (`T06-S56`, `7.63e-17` diff across `1e±12` scaling), condition-number-preserving `_gram_nnls` (`N <= 4096` direct `nnls`, `N > 4096` reduced QR `nnls`, `1.55e-15` max diff vs direct `nnls`), OOF monotone SIM + Adaptive-Ridge `k=3->4` + `20`-AA `Harmonic ⊕ B^perp SKAT`, dynamic JSON scope/fairness note builders (`T06-S59`), and strictly fenced `exploratory_matched_fisher_dd`.
  - `incumbents.py`: Exact `FWHT-CG` VC-regression (`2.07e-11` vs dense GP), exact `MoCHI` 2S/3S analytical gradients (`<= 2.71e-10` vs finite diff), `plmDCA` (`0.00e+00` diff), and strictly fenced `exploratory_epitope_rank_concentration` (`not in __all__`, `[EXPLORATORY — NOT FWER-CALIBRATED]`).
- **Fresh Internal Code & Data Integrity Review + Fixes:**
  - Spawned clean-context `research` subagent (`Code & Vault Integrity Reviewer`). Fixed 1 `[BLOCKING]` checksum typo (`emi_reps.csv` `0bc5897... -> 0bc5e87...` in `splits/SHA256SUMS_PROTDD.txt` & `splits/SHA256SUMS`), 4 `[MAJOR]` issues (`Binary3WayConjointProjector.project` tie-block ordering `A` before `Bsub`; tiny-scale invariance on `2^3` `Y`/`W`; `acquire_vault_unseal_lock` full `expected_hashes` enforcement/coverage + `O_NOFOLLOW`; `fast_qr_orth` NaN guard & `_fast_orthonormal_basis` `N > 25000` scale-invariant normalization), and `[MINOR]` hardening across `vault_guard.py`, `conjoint.py`, `sim_ho.py`, and `incumbents.py`.
  - Re-ran [`scripts/verify_v01_parity.py`](scripts/verify_v01_parity.py) (`ALL PARITY CHECKS PASSED` in `26.53s` -> [`results/v01_parity_verification.json`](results/v01_parity_verification.json)) and `sha256sum -c legacy/SHA256SUMS.txt` (`97/97` intact) + `splits/` manifests (`OK`).
- **Next Concrete Action (`v0.2`):** Build `ScaleFree-Skeleton` + unified `HARPE` junction-vs-interior & `Wong 2018` `DEV` benchmarks (`DEV` ONLY).

---

## Entry 003 — 2026-12-06 — Milestone `v0.2` Completed: All 3 Cross-Pillar Integrations (`ScaleFree-Skeleton`, $2^3$ Binary Conjoint, & Unified `DEV` Suite)
- **Engine Extensions (`src/weft_scalefree/{__init__,conjoint,skeleton}.py`):**
  - Added `M_chain(4^3)` (`BASIS_CHAIN_3WAY`, `scott_lp_3way_chain`, `ACM3WayProjector("chain")`), 2-LP statistical-gap Scott warm-starts (`scott_lp_3way_warmstart_multi`) ignoring noise-floor plateau ties, exact permutation-mapped `parent_fallbacks` in `run_acm_3way` enforcing `T_pair <= min(T_chain) <= T_add` bit-exact hierarchy monotonicity, and `ScaleFree-Skeleton` (`permute_triad_cell_stats`, `fixed_link_chain_anova_test`, `classify_scalefree_regime`, `run_scalefree_skeleton_triads`).
  - Added full DR-AIPW propensity-balanced cell means & finite-sample residual rescaling in `compute_binary_triad_cell_stats` + `run_acm_binary_3way`.
- **Integration A (`scripts/run_v02_integration_a_scalefree_skeleton.py` -> `results/v02_scalefree_skeleton.json`, `732.49s`):**
  - **5-Regime Synthetic Gate (`30` reps × `{exp, censored}`):** `0/30` Type-I error on `R0_additive`, `R2_chain_fork` (`ij|k`), and `R3_pairwise_triangle` (`pair`) across both warps (`exp` power `R1=29/30`, `R2=29/30`, `R3=28/30`, `R4=30/30`; `censored` power `R1=29/30`, `R2=25/30`, `R4=22/30` with `pair=0/30` on `R0..R3` and `hierarchy_violations=0` across all `300` runs). Both `R2` oracle-fails blew up (`FixedLink ANOVA=30/30`, `Berkson top-25% CMI=30/30`).
  - **HARPE DPR Unified `DEV` (`weft-audit` Steer 31):** `all_rows_arm` (`N=25,000`): `ACM_L2_envelope=9` pairs (`2` junction `+17/+35` + `7` strictly interior `+18..+34`); `17` contiguous 3-mers = `6 R0, 2 R1, 6 R2, 3 R3, 0 R4` (`Int15`: `6 R0, 2 R1, 5 R2, 2 R3, 0 R4`). `strict_score_gt_0_sensitivity_arm` (`N=24,116`): `ACM_L2_envelope=9` (`2` junc + `7` int); `Int15`: `6 R0, 3 R1, 6 R2, 0 R3, 0 R4`.
  - **Wong 2018 5'SS Unified `DEV`:** `BRCA2` (`N=12,196`), `SMN1` (`N=11,805`), and `IKBKAP` (`N=12,144`) all classified `35/35` triads as `R0_additive` (`ij|k`: `FixedLink=31/35, 33/35, 30/35` vs `ScaleFree=0/35, 0/35, 0/35`).
- **Integration B (`scripts/run_v02_integration_b_binary_conjoint.py` -> `results/v02_binary_2cube_conjoint.json`, `277.83s`):**
  - **Synthetic $2^3$ Gate (`40` reps):** `59.7%`-censored null FWER `ACM=1/40` vs `Linear ANOVA k=3=40/40`; Block-LD `rho=0.5` null `raw=0/40`, `DR-AIPW=0/40`; non-removable $k=3$ synergy power `40/40`.
  - **Real `DEV` (`B=1,000`):** `CR9114 H1` (`N=32,613`) certified `1/560` (`raw/DR=1/1`, `perm_min_p=0.7012`), `CR9114 H3` `0/560` (`perm_min_p=0.4741`), `Omicron ACE2` (`N=16,482`) `0/455` (`perm_min_p=0.8486`).
- **Integration C (`scripts/run_v02_integration_c_unified_dev.py` -> `results/v02_unified_dev_benchmarks.json`, `261.13s`):**
  - **Arm-1B (`N=20,000`):** `WEFT_ANOVA_raw=90/231 -> ACM_L2_envelope=0/231` (`35.01s`).
  - **APOBEC3A `DEV`:** `SBS2` (`N=99,188`, `max_pyth=4.33e-14`), `SBS13` (`N=77,480`), `real_genome_null_dev=0/91 & 0/91`.
  - **CR9114 H3 OOF $R^2$ (`DEV`):** `MoCHI-3S=0.97210`, `VC=0.96173`, `SIM-k2=0.97827` (`dR2=+0.00617`, `5/5+` folds).
  - **Emibetuzumab PSERM Rep 2 (`N=5,018`, `20` random splits):** `null_proj=+0.00002`, `Harm28=+0.01211+/-0.00139 (20/20+, med_SE=0.00185)`, `HarmPerp=+0.01391`.
  - **Gate 3 20-AA (`15` reps) & Exploratory Fence:** `indep_null` `onepass=0/15`, `stepdown=0/15`; `indep_alt` `salt=12/15`, `hydro=8/15`, `cc_skat=8/15`, `stepdown_offtarget=1/15`; `T06-S61a` soft-threshold `(z^2 - 2)_+^2` note & `T06-S60` exploratory fence verified.
- **Fresh Clean-Context Internal Review & Parity Verification (`research` subagent `4cb766f2`):**
  - Fixed `conjoint.py:870, 1904` unit-scaling weight clamping (`w_max` vs `max(w_max, 1.0)`), added `vault_guard.assert_sandbox_dev_only`, dynamically formatted `n_triads`/`n_boot` in Integration B (`T06-S59`), refined `T06-S61a` wording in Integration C, aligned `splits/SPLIT_PROTOCOL.md` notes (+ updated its SHA256 in `splits/SHA256SUMS`), tightened `scripts/verify_v02_parity.py`, and regenerated Integration B (`277.83s`) & Integration C (`261.13s`).
  - Re-ran [`scripts/verify_v02_parity.py`](scripts/verify_v02_parity.py) (`ALL v0.2 PARITY CHECKS PASSED` in `0.86s` -> [`results/v02_parity_verification.json`](results/v02_parity_verification.json)) and [`scripts/verify_v01_parity.py`](scripts/verify_v01_parity.py) (`ALL PARITY CHECKS PASSED` in `19.85s` -> [`results/v01_parity_verification.json`](results/v01_parity_verification.json)).
- **Next Concrete Action (`v0.3`):** Hardening, full carry-forward `[WORDING]` steer closure sweep (`T01-S19..S20`, `T04-S21..S22`, `T06-S59..S61`), build locked one-shot `VAL_DEV` & `VAULT_FINAL` confirmatory runners, run "Stone's Throw" pause (`docs/DEV_INSIGHTS.md` §3.8), and prepare `AUDIT 1` handoff (`DEV` freeze).

---

## Entry 004 — 2026-12-06 — Milestone `v0.3` Completed: Stone's Throw Pause, Pre-Registered `VAL_DEV` Plan, Locked One-Shot Runner, & `AUDIT 1` (`DEV` Freeze) Submission
- **Stone's Throw Pause (`scripts/run_v03_stones_throw.py` -> `results/v03_stones_throw.json`, `49.86s`):**
  - **Correlated-Background $2^3$ Confounding Rescue (`40` reps, `N=2500`, `L=8`):** On a strictly pairwise/additive null DGP where outside background site `x3` tracks the 3-way parity of `(x0,x1,x2)` at `P=0.85` under an exponential warp, unadjusted $2^3$ ACM suffered `40/40 (1.000 [0.9119, 1.0])` oracle-fail FWER inflation while DR-AIPW LD-balanced $2^3$ ACM (`fit_oof_generic_sim` over all `L=8` + pairs) held **`0/40 (0.000 [0.0, 0.0881])`** (`raw_median_min_p=0.0040`, `dr_median_min_p=0.8825`).
  - **C/OpenMP Runtime Cost-Benefit (`ROADMAP.md` `v0.3`):** `ScaleFree-Skeleton` benchmarked at `0.32s` (1 triad) and `6.18s` (17 triads) locally; recorded decision deferring Rust/PyO3 port to Phase 3 (Release Trio) so `AUDIT 1` evaluates the battle-tested C/OpenMP core.
- **Unified Pre-Registration & Locked One-Shot Confirmatory Runner (`splits/VAL_DEV_PREREGISTRATION.md`, `splits/VAL_DEV_RUNNER_SHA256SUMS.txt`, `scripts/run_val_dev_confirmatory.py`):**
  - Locked all `7` pre-registered confirmatory families (`F1` Arm-1B `DC3000`, `F2` HARPE `Steer 31` + frozen `7` interior pairs + shuffled null + `Skel17`, `F3` Wong `BRCA2/SMN1/IKBKAP`, `F4` PCAWG `APOBEC3A`, `F5` `CR9114` `H3 OOF R^2` + $2^3$ `H1/H3`, `F6` `Omicron ACE2`, `F7` `PSERM` Rep 2) with exact pass/fail thresholds, full closure of carry-forward steers (`T01-S19..S20`, `T04-S21..S22`, `T06-S59..S61a–d`, Steer 31), and atomic pre-read `VAL_DEV_OPENED.lock` + `8/8` SHA256 enforcement (`runner_sha256 = 3827a3a54e26796cde30214c62aaa5838f2fe42038375eb5143dc4a46130f454`).
  - **Live Seal Refusal Test:** `run_val_dev_confirmatory.py --split val_dev` without `--confirm-audit1-go` aborted immediately with `VaultSealError` (`0` lockfiles created).
  - **`--split dev` Dry-Run (`results/v03_val_dev_dryrun.json`, `504.06s` under `OMP_NUM_THREADS=8`):** **`all_primary_pass = True` (`7/7` families PASS):** `F1` (`90 -> 0`), `F2` (`frozen7=7/7`, `pos_int=7`, `shuf_min_p=0.2724`, `0` hierarchy viols), `F3` (`FL=[31,33,30]`, `SF=[0,0,0]`, `R4=[0,0,0]`), `F4` (`null=(0/91,0/91)`, `core4=(4,4)`, `shadow6=(1,0)`, `SBS2 [-4,1,2] p_boot=0.0066, p_chi2=3.101e-5`), `F5` (`H3 dR2=+0.00623, z=13.17`, `H1 [5,8,9] p_dr=0.001`), `F6` (`min_active=8`, `perm=0.8486`), `F7` (`null=+0.00002`, `Harm28=+0.01211`, `20/20+`, `z=6.51`, `HarmPerp=+0.01391`).
- **Master Parity Suite (`scripts/verify_parity.py` -> `results/v03_parity_verification.json`):** Verified `97/97` legacy integrity, `splits/SHA256SUMS`, `8/8` `VAL_DEV_RUNNER_SHA256SUMS.txt`, `verify_v01_parity.py`, `verify_v02_parity.py`, `v03_stones_throw.json`, `v03_val_dev_dryrun.json`, live refusal guard, and document/steer consistency.
- **Status (`AUDIT 1` Freeze):** Both `VAL_DEV` and `VAULT_FINAL` remain **100% SEALED** (`0` lockfiles). Submitted [`docs/audit/HANDOFF_AUDIT_1.md`](docs/audit/HANDOFF_AUDIT_1.md) to Claude Fable for unified `AUDIT 1`.
