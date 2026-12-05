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
