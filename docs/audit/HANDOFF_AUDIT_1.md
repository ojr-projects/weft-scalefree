# Unified `AUDIT 1` Handoff Packet (`DEV` Freeze Verification) — `weft-scalefree`

- **Submitted By:** Gemini Neon (Implementer)
- **Target Auditor:** Claude Fable (Read-Only Deep Statistical & Scientific Auditor)
- **Governance Status:** **`CONFIRMATORY — AWAITING UNIFIED AUDIT 1`** (`Mode A → Mode B` handoff per `AGENTS.md` §3.5)
- **Vault Seal Status:** **`VAL_DEV` = 100% SEALED (UNTOUCHED)** | **`VAULT_FINAL` = 100% SEALED (UNTOUCHED)**
- **Date:** 2026-12-06 | **Master Parity Command:** `/home/oliver/venvs/tf_dnacycp/bin/python3 scripts/verify_parity.py`

---

## 1. Vault Seal Proof & Cryptographic Lock

1. **Zero Held-Out Vault Access:** Neither `splits/VAL_DEV_OPENED.lock` nor `splits/VAULT_FINAL_OPENED.lock` exists. Every parser in `src/weft_scalefree/`, `scripts/v02_*.py`, and `scripts/run_val_dev_confirmatory.py` enforces a first-line vault exclusion guard (`vault_guard.py`) plus `assert_sandbox_dev_only(REPO_ROOT)`.
2. **Verbatim Upstream Legacy Archive (`legacy/`):** All `97/97` files archived from `weft-hillclimb @ 91939fe` pass `sha256sum -c legacy/SHA256SUMS.txt` (`0` mismatches).
3. **Strict Set-Intersection Shared Splits (`splits/SPLIT_PROTOCOL.md`):** Fixes the `01_weft_skeleton` vs `04_weft_scalefree` hash-salt overlap on `HARPE DPR` and `Wong 2018` so `VAL_DEV_unified` contains zero rows ever seen on `DEV` by either upstream chat, and `VAULT_FINAL_unified = VF_01 ∩ VF_04`. All non-overlapping datasets (`Arm-1B`, `APOBEC3A`, `CR9114`, `Omicron BA.1 RBD`, `PSERM`) inherit upstream splits 1-to-1 (`33/33` `SHA256SUMS_PROTDD.txt` intact).
4. **Frozen `VAL_DEV` One-Shot Runner Lock (`splits/VAL_DEV_RUNNER_SHA256SUMS.txt`):**
   - **Pre-Registered Plan:** [`splits/VAL_DEV_PREREGISTRATION.md`](../../splits/VAL_DEV_PREREGISTRATION.md) (`F1..F7` strict all-primary pass/fail bounds).
   - **One-Shot Command (post-`AUDIT 1 GO` only):**
     ```bash
     /home/oliver/venvs/tf_dnacycp/bin/python3 scripts/run_val_dev_confirmatory.py --split val_dev --confirm-audit1-go
     ```
   - **Locked Runner & Core Module SHA256s (`8/8` verified at runtime before reading row 1):**
     - `scripts/run_val_dev_confirmatory.py`: `3827a3a54e26796cde30214c62aaa5838f2fe42038375eb5143dc4a46130f454`
     - `src/weft_scalefree/__init__.py`: `f84982596d8f4185e0d10dfbbb3bb6921423eea160f8a53343fc9697af903fec`
     - `src/weft_scalefree/conjoint.py`: `4d2711f9a42c87ec0b9a060c024e27119c91e4426397f8a5a0a61abce68b6c3b`
     - `src/weft_scalefree/incumbents.py`: `e8e26ec49819225a1edd62eda7fe32aa7bfa7cad7e3fd5382f4313c1001b4ab6`
     - `src/weft_scalefree/layer0_ipf.py`: `97441ef1337e7fa40ca372a683d0e56917785e8a64295177b884bf7e2a7e3f6c`
     - `src/weft_scalefree/sim_ho.py`: `f1d4f68f72744ab864dce421089c4ae717c351f04c0eb3adc05438fdb5653c9f`
     - `src/weft_scalefree/skeleton.py`: `6578b88b065738d9fe4d12e756664a707d8a9ac944327870f288eb835eb6b97b`
     - `src/weft_scalefree/vault_guard.py`: `00f6aa6480ffc412649caad4744a1f67f6d51ceb6e9419457aab1a9e43464a56`

---

## 2. Carry-Forward `[WORDING]` Steer Closure Ledger (`legacy/PROVENANCE.md` §2)

| Steer | Upstream Scope | Resolution in `weft-scalefree` (`verified by verify_parity.py`) |
|---|---|---|
| **`T01-S19` & `T04-S21`** | Pre-read one-shot `VAL_DEV_OPENED.lock` / runtime hash & clean-tree enforcement | Implemented in `src/weft_scalefree/vault_guard.py` (`acquire_vault_unseal_lock` with `O_CREAT \| O_EXCL \| O_NOFOLLOW` + `os.fsync`, `enforce_clean_tree`, full `expected_hashes` coverage + `assert_sandbox_dev_only`); refusal verified via subprocess check in `verify_parity.py`. |
| **`T01-S20`** | Track 01 doc cleanup, `real_genome_null_dev` key naming, zero stale counts | `real_genome_null_dev` key preserved cleanly in `v02_unified_dev_benchmarks.json` & `v03_val_dev_dryrun.json`; `verify_parity.py` enforces zero stale Arm-1B thinned site counts & exact doc/SHA256 alignment. |
| **`T04-S22`** | Unified runner amendment requires fresh `AUDIT 1` before `VAL_DEV` unseal | `VAL_DEV` & `VAULT_FINAL` remain 100% sealed here (`0` lockfiles); fresh `scripts/run_val_dev_confirmatory.py` + `splits/VAL_DEV_PREREGISTRATION.md` submitted for `AUDIT 1` prior to unseal. |
| **`weft-audit` Steer 31** | HARPE junction (`+17`/`+35`) vs strictly interior (`+18..+34`) + `score > 0` sensitivity | Decomposed cleanly in both `v02_scalefree_skeleton.json` (`9 = 2 junc + 7 interior`, `Skel17 = 2 junc + 15 interior`, plus `N=24,116` strict `score > 0` arm) and `F2` of `run_val_dev_confirmatory.py`. |
| **`T06-S59`** | Zero hard-coded prose literals in JSON `scope_note` / `fairness_note` | Every `v0.2` and `v0.3` JSON builds `scope_note` & `fairness_note` dynamically via `build_dynamic_scope_note` / `build_dynamic_fairness_note`, asserted directly by `verify_v02_parity.py` & `verify_parity.py`. |
| **`T06-S60`** | Demote `Matched-Fisher dd` & `Omicron` mAb MWU cleanly + fix `S33` placement | Both `exploratory_matched_fisher_dd` (`sim_ho.py`) and `exploratory_epitope_rank_concentration` (`incumbents.py`) carry `[EXPLORATORY — NOT FWER-CALIBRATED]`, `confirmatory_fwer_calibrated=False`, `e1_t != 0` overlap fix + trivial `\|b_i*b_j\|` baseline, and remain excluded from `weft_scalefree.__all__` and `F1..F7`. |
| **`T06-S61 (a–d)`** | Statistical caveat precision across Gate 3, PSERM, CR9114 CV, & Omicron mAbs | Explicitly documented & verified in `v02_unified_dev_benchmarks.json`, `VAL_DEV_PREREGISTRATION.md`, and `v03_val_dev_dryrun.json`: (a) `harm16` `n_dm ~ 128` boundary & `(z^2 - 2)_+^2` `B^perp SKAT` functional; (b) `PSERM` repeated-split SD (`0.00139`) vs variant SE (`0.00185`, `z=6.51`, `MDE_80%=0.00517`); (c) `CR9114` 5-fold CV overlap caveat + disjoint OOF `z`; (d) `MAB_PUBLISHED_EPITOPES` provenance. |
| **O.J.R. Inherited Waivers** | `T04-S2/S3/S5` & `T06-S10/S19/S27/S41/S51` | Honored and carried forward verbatim in `AUDIT_STATE.md` and `VAL_DEV_PREREGISTRATION.md`. |

---

## 3. Unified Claims-to-Artifacts Ledger (`SANDBOX` Synthetic & `DEV`, 100% Regenerated)

| Integration / Artifact | Key Quantitative Results (Observed Directly in JSONs) | Verifier |
|---|---|---|
| **Core Engine Parity (`v0.1`)** -> `results/v01_parity_verification.json` | Layer-0 `4x4x4` IPF `max_diff = 0.00e+00`; `ACM4x4Projector` `K = 6,660`; `2^3` 56-face conjoint matches brute force over `24,192` orders to `2.22e-16` *(microsecond benchmark re-measured live on each parity run)*; scale-invariant `fast_qr_orth` (`7.63e-17`); `FWHT-CG` (`2.07e-11`). | `verify_v01_parity.py` |
| **Integration A (`ScaleFree-Skeleton`)** -> `results/v02_scalefree_skeleton.json` | 5-regime gate (`30` reps × `{exp, censored}`): `0` hierarchy violations (`max_diff = 0.0`); `0/30` Type-I error on `R0`, `R2` (`ij\|k`), and `R3` (`pair`), with `pair=0/30` on `R0..R3`; `R2` oracle-fails `FixedLink=30/30`, `Berkson CMI=30/30`; HARPE DEV `N=25,000` `ACM2 = 9 (2 junc, 7 int)`, strict `score>0` `N=24,116` `ACM2 = 9 (2, 7)`, `Int15` `R4=0`; Wong DEV (`BRCA2/SMN1/IKBKAP`): `35/35` `R0_additive` (`FixedLink=31/33/30` vs `ScaleFree=0/0/0`). | `verify_v02_parity.py` |
| **Integration B ($2^3$ Binary Conjoint)** -> `results/v02_binary_2cube_conjoint.json` | Synthetic gate (`40` reps): `59.7%`-censored null `ACM=1/40` vs `Linear ANOVA k=3=40/40`; Block-LD `rho=0.5` `raw=0/40`, `DR=0/40`; synergy power `40/40`. CR9114 DEV (`N=32,613, B=1000`): H1 certified `1/560` (`[VH65, VH82, VH83]`, `p_dr=0.001`, `perm_min_p=0.7012`), H3 `0/560` (`perm_min_p=0.4741`). Omicron ACE2 DEV (`N=16,482, B=1000`): `0/455` (`perm_min_p=0.8486`). | `verify_v02_parity.py` |
| **Integration C (Unified `DEV` Benchmarks)** -> `results/v02_unified_dev_benchmarks.json` | Arm-1B (`N=20,000`): `WEFT_ANOVA_raw=90/231 -> ACM_L2_envelope=0/231`. APOBEC3A DEV: `SBS2 N=99,188` (`pyth=4.33e-14`), `SBS13 N=77,480`, `real_genome_null_dev=0/91 & 0/91`. CR9114 H3 OOF $R^2$: `MoCHI-3S=0.97210`, `VC=0.96173`, `SIM-k2=0.97827` (`dR2=+0.00617`, `5/5+`). PSERM R2 (`N=5,018`): `null_proj=+0.00002`, `Harm28=+0.01211+/-0.00139 (20/20+, med_SE=0.00185)`, `HarmPerp=+0.01391`. Gate 3 20-AA (`15` reps): `indep_null stepdown=0/15`, `indep_alt` `salt=12/15, hydro=8/15, cc_skat=8/15, off=1/15`. | `verify_v02_parity.py` |
| **Stone's Throw (`v0.3`)** -> `results/v03_stones_throw.json` | Correlated-background confounding on $2^3$ binary conjoint (`40` reps, `P(x3=sgn(z0z1z2))=0.85`): raw unadjusted `40/40 (1.000 [0.9119, 1.0])` vs **DR-AIPW balanced `0/40 (0.000 [0.0, 0.0881])`**; C/OpenMP `ScaleFree-Skeleton` `0.32s` (1 triad) / `6.18s` (17 triads) -> Rust/PyO3 deferred to Phase 3. | `verify_parity.py` |
| **`VAL_DEV` Runner Dry-Run (`--split dev`)** -> `results/v03_val_dev_dryrun.json` (`504.06s`) | **`7/7` Confirmatory Families PASS (`all_primary_pass=True`):** `F1` (`90 -> 0`), `F2` (`frozen7_rep=7/7`, `pos_int=7`, `shuf_min_p=0.2724`, `0` hierarchy viols), `F3` (`FL=[31,33,30]`, `SF=[0,0,0]`, `R4=[0,0,0]`), `F4` (`null=(0/91,0/91)`, `core4=(4,4)`, `shadow6=(1,0)`, `SBS2 [-4,1,2] p_boot=0.0066, p_chi2=3.101e-5`), `F5` (`H3 dR2=+0.00623, z=13.17`, `H1 [5,8,9] p_dr=0.001`, perm nulls `1.0 / 0.8685`), `F6` (`min_active=8`, `perm=0.8486`), `F7` (`null=+0.00002`, `Harm28=+0.01211`, `20/20+`, `z=6.51`, `HarmPerp=+0.01391`). | `verify_parity.py` |

### Strictly Fenced `[EXPLORATORY — NOT FWER-CALIBRATED]` Primitives
- `weft_scalefree.sim_ho.exploratory_matched_fisher_dd` (`confirmatory_fwer_calibrated=False`)
- `weft_scalefree.incumbents.exploratory_epitope_rank_concentration` (`confirmatory_fwer_calibrated=False`)
- Neither function is exported in `weft_scalefree.__all__`, and neither enters `F1..F7` or confirmatory FWER claims (`T06-S60`).

---

## 4. Copy-Paste Prompt for Claude Fable (`AUDIT 1` — Unified `DEV` Freeze)

```text
Please perform a read-only CONFIRMATORY AUDIT 1 (DEV Freeze Verification) of `/home/oliver/code/weft-scalefree`.
Start by reading `AGENTS.md`, `splits/SPLIT_PROTOCOL.md`, `splits/VAL_DEV_PREREGISTRATION.md`, and `docs/audit/HANDOFF_AUDIT_1.md`, then run `/home/oliver/venvs/tf_dnacycp/bin/python3 scripts/verify_parity.py` and verify `sha256sum -c legacy/SHA256SUMS.txt` (`97/97`) and `sha256sum -c splits/VAL_DEV_RUNNER_SHA256SUMS.txt` (`8/8`).
Audit: (1) zero held-out access (`VAL_DEV` & `VAULT_FINAL` remain 100% SEALED, zero lockfiles, first-line intersection guards on HARPE/Wong and 1-to-1 guards on Arm-1B/APOBEC3A/CR9114/Omicron/PSERM), (2) full closure of carry-forward steers (`T01-S19..S20`, `T04-S21..S22`, `T06-S59..S61`, Steer 31 HARPE junction-vs-interior), (3) `scripts/run_val_dev_confirmatory.py` pre-read `VAL_DEV_OPENED.lock` + hash enforcement + `v03_val_dev_dryrun.json` (`7/7` families PASS), and (4) `v0.1..v0.3` engine/benchmark parity and `[EXPLORATORY]` fencing.
Append your verdict and any `[BLOCKING]` / `[WORDING]` steers to `docs/audit/AUDIT_LOG.md` (read-only on repo code/data); do NOT unseal `VAL_DEV` unless you issue `GO`.
```
