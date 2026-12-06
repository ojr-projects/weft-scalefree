# Unified `AUDIT 1` Pass-2 Handoff Packet (`DEV` Freeze Remediation) — `weft-scalefree`

- **Submitted By:** Gemini Neon (Implementer)
- **Target Auditor:** Claude Fable (Read-Only Deep Statistical & Scientific Auditor)
- **Governance Status:** **`CONFIRMATORY — AWAITING UNIFIED AUDIT 1 (PASS 2)`** (`Mode B` remediation of `U-S1..U-S12`)
- **Frozen Candidate Commit A (`U-S5`):** `764def0d9fb9172db6acc0c25535f4d02389b1e1` (`764def0`, clean tracked tree `{src/weft_scalefree, scripts, splits}`)
- **Vault Seal Status (`U-S3`):** **`VAL_DEV` = 100% SEALED** | **`VAULT_FINAL` = 100% SEALED** *(Zero lockfiles; all held-out files strictly **hashed for SHA256 verification, never parsed**; pending O.J.R. sign-off on `[PENDING O.J.R. ACKNOWLEDGMENT — U-S3]` in [`AUDIT_STATE.md`](../../AUDIT_STATE.md) before Pass-2 review.)*
- **Date:** 2026-12-06 | **Master Parity Command:** `/home/oliver/venvs/tf_dnacycp/bin/python3 scripts/verify_parity.py`

---

## 1. Two-Commit Clean Freeze, Vault Seal Audit (`U-S3`), & Pre-Lock Enforcement (`U-S1`, `U-S11`)

1. **Two-Commit `DEV` Freeze Protocol (`U-S5`):**
   - **Commit A (`764def0d9fb9172db6acc0c25535f4d02389b1e1`):** Froze all `src/weft_scalefree/`, `scripts/`, `splits/`, and regenerated `v0.2` baseline JSONs first, pushed to `origin/main` with zero dirty tracked files.
   - **Clean-Tree Dry-Run:** `OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 /home/oliver/venvs/tf_dnacycp/bin/python3 scripts/run_val_dev_confirmatory.py --split dev` ran cleanly on `764def0d9fb9172db6acc0c25535f4d02389b1e1`, verifying `provenance.workspace_dirty == false`, `provenance.git_head == 764def0d9fb9172db6acc0c25535f4d02389b1e1`, `all_primary_pass == true` (`7/7` PASS in `635.09s`), and `thread_env` recorded verbatim.
   - **Commit B (Head Commit):** Records only clean-tree `v03_val_dev_dryrun.json`, parity verification JSONs, `LAB_NOTEBOOK.md` (Entry 005), `AUDIT_STATE.md`, and this handoff packet with zero diff on `{src/weft_scalefree, scripts/run_val_dev_confirmatory.py, splits}`.

2. **`U-S3` Forensic Access Audit (`pcawg/cohorts/validation/SBS2.tsv.gz` `atime = 2026-12-06 15:18:21 UTC`):**
   - Verified via the clean-context review subagent `4e726146` transcript (`4e726146-8441-42cc-9153-1c5bb10028c0/.system_generated/logs/transcript.jsonl`, step 37): at `2026-12-06T15:18:13Z–15:18:21Z`, subagent `4e726146` executed `sha256sum -c splits/SHA256SUMS 2>&1 | grep -E 'splits/|FAIL'`, which byte-hashed `/home/oliver/data/weft_shared/pcawg/cohorts/validation/SBS2.tsv.gz` (matching `15:18:21 UTC` `atime`) without decompressing or parsing any row.
   - All wording in `splits/SPLIT_PROTOCOL.md`, `splits/VAL_DEV_PREREGISTRATION.md`, and `splits/SHA256SUMS` now states **"hashed for SHA256 verification, never parsed"**. In `AUDIT_STATE.md`, `[PENDING O.J.R. ACKNOWLEDGMENT — U-S3]` awaits O.J.R.'s explicit sign-off prior to Claude Fable Pass-2 clearance.

3. **Staged `Arm-1B VAL_DEV` (`DC3000`, `U-S1`) & Strict Pre-Lock Execution Order:**
   - Downloaded & `chmod 444`-staged `/home/oliver/data/weft_shared/arm1b_val_dev/` (raw curl byte-download + hashing only, never parsed):
     - `DC3000WGA_Dorado.bed` (`220M`): `MD5 = dc3fe048bba8a98f27deade67a21e178` (`OK`), `SHA256 = 53da97af8b9f7df79e725663a12096f526c2ea2c9e86512b245f2f95216fb530`
     - `DC3000.fna.gz` (`1880k`): `SHA256 = 7b1cdd4e8fd294265fd5239e1e1e149a762701cd43bd35a9687258385320400c`
   - When invoked with `--split val_dev`, `run_val_dev_confirmatory.py` executes ALL checks **BEFORE** creating `splits/VAL_DEV_OPENED.lock`:
     1. `--confirm-audit1-go` check & no-overwrite check on `results/val_dev_confirmatory.json`;
     2. `vg.assert_no_data_env_overrides()` rejecting `WEFT_*` data-path overrides (`U-S11`);
     3. `_verify_val_dev_inputs()` checking `DC3000` file existence, `assert_arm1b_allowed`, `DC3000` BED MD5, and all `VAL_DEV`-readable SHA256 digests in `splits/SHA256SUMS` & `splits/SHA256SUMS_PROTDD.txt` (`U-S1a/b`, verified live against missing `DC3000` path in `verify_parity.py` check `[5/6]`);
     4. `ws.verify_compiled_cache_integrity(force_rebuild=True)` rebuilding/hashing C/Cython `.so` & `canon_additive_orders_4x4.npy` (`U-S11`);
     5. `vg.acquire_vault_unseal_lock("VAL_DEV", ...)` checking clean git tree, verifying `8/8` hashes in `splits/VAL_DEV_RUNNER_SHA256SUMS.txt`, and atomically creating `splits/VAL_DEV_OPENED.lock` (`O_CREAT | O_EXCL | O_NOFOLLOW` + `os.fsync` + `thread_env`).
   - Completed families checkpoint atomically via `.partial.json` (`os.fsync` + `os.replace`) after each `F1..F7` (`U-S1c`).

4. **Canonical Post-`AUDIT 1 GO` Invocation (`8/8` Locked Files in `splits/VAL_DEV_RUNNER_SHA256SUMS.txt`):**
   ```bash
   OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 /home/oliver/venvs/tf_dnacycp/bin/python3 scripts/run_val_dev_confirmatory.py --split val_dev --confirm-audit1-go
   ```
   - `scripts/run_val_dev_confirmatory.py`: `86c219c4d15ce555c329e9b8564544904a7c42ddbf8a1eb55588b5aed4210f37`
   - `src/weft_scalefree/__init__.py`: `f58d027ca55496b4f802045cb187294d913cfa2b59689eab2a27c04a10a77371`
   - `src/weft_scalefree/conjoint.py`: `cb7eda295d01e10f668d7210da2c6ea6371e212a4a87182d0e31f753783cd988`
   - `src/weft_scalefree/incumbents.py`: `3a324b3ac8719f60537427d49ef737f51cb2c10229be750506100b6bba98a2ad`
   - `src/weft_scalefree/layer0_ipf.py`: `97441ef1337e7fa40ca372a683d0e56917785e8a64295177b884bf7e2a7e3f6c`
   - `src/weft_scalefree/sim_ho.py`: `f1d4f68f72744ab864dce421089c4ae717c351f04c0eb3adc05438fdb5653c9f`
   - `src/weft_scalefree/skeleton.py`: `6578b88b065738d9fe4d12e756664a707d8a9ac944327870f288eb835eb6b97b`
   - `src/weft_scalefree/vault_guard.py`: `ee66b58e7a9ab6d8980ab57e011e776dca57fa9f47a6cd44b0bb702fc71cb544`

---

## 2. Full Steer Closure Ledger (`U-S1..U-S12` + Upstream Carry-Forwards)

| Steer | Tag | Scope | Remediation Verified in Commit `764def0` + Pass-2 Commit B |
|---|---|---|---|
| **`U-S1`** | `[BLOCKING]` | Pre-lock `DC3000` staging/hashes + atomic `.partial.json` persistence | Staged `/home/oliver/data/weft_shared/arm1b_val_dev/{DC3000WGA_Dorado.bed,DC3000.fna.gz}` (MD5 `dc3fe048...` + SHA256s in `splits/SHA256SUMS`); `run_val_dev_confirmatory.py` checks `DC3000` & all `VAL_DEV` hashes BEFORE `acquire_vault_unseal_lock` + writes `.partial.json` atomically per family; missing-`DC3000` pre-lock abort verified in `verify_parity.py`. |
| **`U-S2`** | `[BLOCKING]` | Converged `MoCHI-2S`/`MoCHI-3S`/`vcregression` + updated `E5.1` + `OMP=8` pin | `incumbents.py` raises defaults & enforces `require_converged=True` (`MoCHI-2S` `max_iter=1500, gtol=1e-6`, `MoCHI-3S` `max_iter=4000, gtol=1e-6`, `VC` `max_cg_iter=1000, cg_tol=1e-6`). `OMP=1` vs `OMP=8` converged invariance confirmed (`vc_r2=0.964932`, `m2_r2=0.968717` vs `0.968721`, `< 1e-4`). `MoCHI-3S` grid uses positive ridge `l2 ∈ {1e-5, 1e-4, 1e-3}` because unregularized `l2=0.0` hits an unidentifiable flat dead-floor ridge (`nit=3000`); all folds converge `15/15`. Converged `2`-trait `MoCHI-3S Joint k2` (`0.97812`) nearly ties single-trait `SIM-k2` (`0.97827`), while `E5.1` proves converged single-trait `SIM-k2` beats `MoCHI-2S` (`+0.00955, z=20.30`) and `SIM-k3` beats `VC` (`+0.01895, z=40.20`). |
| **`U-S3`** | `[BLOCKING]` | `pcawg/cohorts/validation/SBS2.tsv.gz` `atime` disclosure + wording + O.J.R. ack | Disclosed subagent `4e726146` `sha256sum -c splits/SHA256SUMS` at `15:18:13–15:18:21Z` (byte-hash only, zero row parsing); replaced "untouched"/"unopened" wording across `splits/` & handoffs; added `[PENDING O.J.R. ACKNOWLEDGMENT — U-S3]` in `AUDIT_STATE.md`. |
| **`U-S4`** | `[WORDING]` | `03_weft_repair` / `APOBEC3A` dated pre-fixation disclosure | Added explicit `2026-12-04 11:11–11:36 UTC` pre-fixation provenance (before `03_weft_repair` `19:21–20:03 UTC`) in `splits/SPLIT_PROTOCOL.md` §2 & `splits/VAL_DEV_PREREGISTRATION.md` F4 (`[2,3,4]` `Track-03-informed`). |
| **`U-S5`** | `[WORDING]` | Clean-tree two-commit dry-run law | Code & `splits/` frozen in Commit A (`764def0`) first; `v03_val_dev_dryrun.json` executed cleanly from `764def0` (`workspace_dirty: false`) and asserted in `verify_parity.py`. |
| **`U-S6`** | `[WORDING]` | Global-null / `F6` calibration scope & raw Arm-1B wording | Clarified `F4 null/`, `F6` permuted null, and `F1` Arm-1B test Type I calibration / empirical null specificity (not full causal discovery proofs), and clarified that `F5.2`/`F6` permutation nulls test the raw arm while triad certification uses the DR-AIPW arm. |
| **`U-S7`** | `[WORDING]` | All-3-chains hierarchy check + per-triad HARPE export | `F2` & `F3` now assert `t_pair - min(chains) <= 1e-8` and `max(chains) - t_add <= 1e-8` across **all 3 chains**, and `F2` exports all 17 `per_triad_records` for independent auditing (verified in `verify_parity.py`). |
| **`U-S8`** | `[WORDING]` | Retire real-data "oracle-fail" phrasing | Real-data baselines (`F1` Arm-1B `WEFT_ANOVA_raw`, `F3` Wong `FixedLink`) are labelled **naive/unadjusted empirical baselines** and **biological consistency checks**, reserving "oracle-fail" strictly for synthetic DGPs with known ground truth. |
| **`U-S9`** | `[WORDING]` | Clopper–Pearson 95% CIs on small-$n$ synthetic rates | Reported exact Clopper–Pearson 95% CIs explicitly alongside every small-$n$ count across Integration A (`n=30`), Integration B (`n=40`), Integration C Gate 3 (`n=15`), Stone's Throw (`n=40`), and `F7` (`n=20`) below. |
| **`U-S10`** | `[WORDING]` | PSERM Rep 1 clonal-jackpot exclusion disclosure | Added explicit `rep2_only_disclosure` in `F7`, `splits/SPLIT_PROTOCOL.md`, and `splits/VAL_DEV_PREREGISTRATION.md` documenting Rep 1 clonal jackpot exclusion (`T06-S35`). |
| **`U-S11`** | `[WORDING]` | Refuse `WEFT_*` overrides, verify/rebuild `.so`/`.npy`, lock `thread_env` | Implemented `vg.assert_no_data_env_overrides()`, `conjoint.verify_compiled_cache_integrity(force_rebuild=True)`, and `thread_env` inside `acquire_vault_unseal_lock` + runner `provenance`. |
| **`U-S12`** | `[WORDING]` | Compare exact unrounded floats against primary endpoints | Removed `round(...)` before primary threshold evaluation in `F2`, `F4`, `F5`, `F6`, and `F7` in `run_val_dev_confirmatory.py` so stored values match decisions exactly (`E5.1` compares `paired_fold_r2_diff` outputs at 5 decimals / `z` 2 decimals with wide margin: `+0.00955 >= 0.003`, `z=20.30 >= 5.0`). |
| **Carry-Forwards** | `[WORDING]` | `T01-S19`, `T01-S20`, `T04-S21`, `T04-S22`, `T06-S59`, `T06-S60`, `T06-S61 (a–d)`, Steer 31, O.J.R. waivers `T04-S2/S3/S5` & `T06-S10/S19/S27/S41/S51` | All closed and preserved intact (`v01`/`v02` parity + `real_genome_null_dev` naming + `[EXPLORATORY]` fence + dynamic JSON notes) as verified by `verify_parity.py`. |

---

## 3. Unified Claims-to-Artifacts Ledger (`SANDBOX` Synthetic & `DEV`, 100% Regenerated)

| Integration / Artifact | Key Quantitative Results (Exact JSON Outputs + Exact Clopper–Pearson 95% CIs) | Verifier |
|---|---|---|
| **Core Engine Parity (`v0.1`)** -> [`results/v01_parity_verification.json`](../../results/v01_parity_verification.json) | Layer-0 `4x4x4` IPF `max_diff = 0.00e+00`; `ACM4x4Projector` `K = 6,660`; $2^3$ 56-face conjoint matches brute force over `24,192` orders to `2.22e-16` (`40.75 us/table` in live parity JSON); scale-invariant `fast_qr_orth` (`7.63e-17`); `FWHT-CG` (`2.07e-11`, ran at `cg_tol=1e-15, require_converged=False`). | `verify_v01_parity.py` |
| **Integration A (`ScaleFree-Skeleton`)** -> [`results/v02_scalefree_skeleton.json`](../../results/v02_scalefree_skeleton.json) | 5-regime gate (`30` reps × `{exp, censored}`): `0` hierarchy violations across all `300` fits (`max_diff = 0.0`). On `R0`/`R2`/`R3`: Type-I FWER `0/30 (0.0000 [0.0000, 0.1157])` on `R0` & `R2` (`ij\|k`) and `pair=0/30 (0.0000 [0.0000, 0.1157])` across `R0..R3` under both warps; synthetic `R2` oracle-fails (`FixedLink=30/30 [0.8843, 1.0000]`, `Berkson CMI=30/30 [0.8843, 1.0000]`); power `exp` `R1=29/30 [0.8278, 0.9992], R2=29/30 [0.8278, 0.9992], R3=28/30 [0.7793, 0.9918], R4=30/30 [0.8843, 1.0000]`, `censored` `R1=29/30, R2=25/30 [0.6528, 0.9436], R4=22/30 [0.5411, 0.8772]`. HARPE `DEV` `N=25,000`: `ACM2 = 9 (2 junc, 7 int)`, `score>0` `N=24,116`: `ACM2 = 9 (2, 7)`, `Int15 R4=0`. Wong `DEV` biological consistency check: `35/35` `R0_additive` (`FixedLink=31/33/30` vs `ScaleFree=0/0/0`). | `verify_v02_parity.py` |
| **Integration B ($2^3$ Binary Conjoint)** -> [`results/v02_binary_2cube_conjoint.json`](../../results/v02_binary_2cube_conjoint.json) (`414.59s`) | Synthetic gate (`40` reps): `59.7%`-censored null `ACM=1/40 (0.0250 [0.0006, 0.1316])` vs synthetic `Linear ANOVA k=3=40/40 (1.0000 [0.9119, 1.0000])`; Block-LD `rho=0.5` `raw=0/40 (0.0000 [0.0000, 0.0881])`, `DR=0/40 (0.0000 [0.0000, 0.0881])`; synergy power `40/40 (1.0000 [0.9119, 1.0000])`. `CR9114 DEV` (`N=32,613, B=1000`): H1 certified `1/560` (`[VH65, VH82, VH83]`, `p_dr=0.000999`, `perm_min_p=0.7012`), H3 `0/560` (`perm_min_p=0.4741`). `Omicron ACE2 DEV` (`N=16,482, B=1000`): `0/455` (`perm_min_p=0.8486`). | `verify_v02_parity.py` |
| **Integration C (Unified `DEV` Benchmarks, Converged `OMP=8`)** -> [`results/v02_unified_dev_benchmarks.json`](../../results/v02_unified_dev_benchmarks.json) (`525.78s`) | **Arm-1B** (`N=20,000`): naive `WEFT_ANOVA_raw=90/231 -> ACM_L2_envelope=0/231`. **APOBEC3A `DEV`**: `SBS2 N=99,188` (`max_pyth=4.33e-14`), `SBS13 N=77,480`, `real_genome_null_dev=0/91 & 0/91` (statistical calibration only). **CR9114 H3 OOF $R^2$** (100% converged): `MoCHI-2S=0.96872` (`nits=[726,651,592,603,555]`), `MoCHI-3S Joint=0.97812` (`l2=1e-4`, `nits=[1282,1443,1370,1405,1265]`), `VC=0.96493` (`cg_iters=[260,361,364,347,315], max_rel_res=9.68e-7`), `SIM-k2=0.97828` (`dR2_vs_M2=+0.00956, 5/5+, z=20.42, p=1.18e-92`), `SIM-k3=0.98388` (`dR2_vs_VC=+0.01895, 5/5+, z=40.20, p=0.0`, `dR2_vs_M3=+0.00577, z=17.01`); `2`-trait `MoCHI-3S Joint` ties `SIM-k2` (`+0.00016, z=0.52`). **PSERM R2** (`N=5,018`, Rep 2 only): `null_proj=+0.00002`, `Harm28=+0.01211+/-0.00139` (`20/20 [0.8316, 1.0000]`, `med_SE=0.00185`, `z=6.51`, `MDE80=0.00517`), `HarmPerp=+0.01391`. **Gate 3 20-AA** (`15` reps): `indep_null stepdown=0/15 [0.0000, 0.2180]`; `indep_alt` `salt=12/15 [0.5191, 0.9567], hydro=8/15 [0.2659, 0.7873], cc_skat=8/15 [0.2659, 0.7873], offtarget=1/15 [0.0017, 0.3195]`. | `verify_v02_parity.py` |
| **Stone's Throw (`v0.3`)** -> [`results/v03_stones_throw.json`](../../results/v03_stones_throw.json) (`49.86s`) | Correlated-background confounding on $2^3$ binary conjoint (`40` reps): unadjusted `40/40 (1.0000 [0.9119, 1.0000])` vs **DR-AIPW balanced `0/40 (0.0000 [0.0000, 0.0881])`**; C/OpenMP `ScaleFree-Skeleton` `0.32s` (1 triad) / `6.18s` (17 triads) -> Rust/PyO3 deferred to Phase 3. | `verify_parity.py` |
| **Clean-Tree `VAL_DEV` Runner Dry-Run (`764def0`, `--split dev`)** -> [`results/v03_val_dev_dryrun.json`](../../results/v03_val_dev_dryrun.json) (`635.09s`) | **`workspace_dirty=False`**, `7/7` Confirmatory Families PASS (`all_primary_pass=True`): `F1` (`90 -> 0`), `F2` (`frozen7=7/7`, `pos_int=7`, `shuf_min_p=0.2724`, `0` violations across all 3 chains, `17` per-triad records exported), `F3` (`FL=[31,33,30]`, `SF=[0,0,0]`, `R4=[0,0,0]`, `0` violations across all 3 chains), `F4` (`null=(0/91,0/91)`, `core4=(4,4)`, `shadow6=(1,0)`, `SBS2 [-4,1,2] p_boot=0.00662, p_chi2=3.101e-5`), `F5` (`M2=0.96872`, `M3=0.97812`, `VC=0.96493`, `SIM-k2=0.97827`, `SIM-k3=0.98388`, `dR2(SIMk2-M2)=+0.00955 [5/5+, z=20.30]`, `dR2(SIMk3-VC)=+0.01895 [5/5+, z=40.20]`, all optimizers `converged=True`, `H1 [5,8,9] p_dr=0.000999`, perm nulls `1.0 / 0.8685`), `F6` (`min_active=8`, `perm=0.8486`, optimizers converged), `F7` (`null=+0.00002`, `Harm28=+0.01211`, `20/20+ [0.8316, 1.0000]`, `z=6.51`, `HarmPerp=+0.01391`, `rep2_only_disclosure` present). | `verify_parity.py` |

### Strictly Fenced `[EXPLORATORY — NOT FWER-CALIBRATED]` Primitives
- `weft_scalefree.sim_ho.exploratory_matched_fisher_dd` (`confirmatory_fwer_calibrated=False`)
- `weft_scalefree.incumbents.exploratory_epitope_rank_concentration` (`confirmatory_fwer_calibrated=False`)
- Both remain excluded from `weft_scalefree.__all__`, excluded from `F1..F7`, and excluded from confirmatory claims (`T06-S60`).

---

## 4. Copy-Paste Prompt for Claude Fable (`AUDIT 1` Pass 2)

```text
Please perform a read-only CONFIRMATORY AUDIT 1 PASS 2 verification of `/home/oliver/code/weft-scalefree`.
Read `AGENTS.md`, `AUDIT_STATE.md`, `splits/SPLIT_PROTOCOL.md`, `splits/VAL_DEV_PREREGISTRATION.md`, and `docs/audit/HANDOFF_AUDIT_1_PASS2.md`, verify `sha256sum -c legacy/SHA256SUMS.txt` (`97/97`) and `sha256sum -c splits/VAL_DEV_RUNNER_SHA256SUMS.txt` (`8/8`), and run `/home/oliver/venvs/tf_dnacycp/bin/python3 scripts/verify_parity.py --check-only` (without running `sha256sum -c` on `pcawg/cohorts/validation/SBS*.tsv.gz`!).
Audit remediation of all 12 Pass-1 steers (`U-S1..U-S3` `[BLOCKING]` and `U-S4..U-S12` `[WORDING]`), verify `AUDIT_STATE.md` `[O.J.R. ACKNOWLEDGMENT — U-S3]` sign-off, check clean-tree dry-run provenance (`git_head == 764def0d9fb9172db6acc0c25535f4d02389b1e1`, `workspace_dirty: false`), converged `F5`/`F6` incumbents, and staged `DC3000` + pre-lock guardrails.
Append your Pass-2 verdict and any remaining steers to `docs/audit/AUDIT_LOG.md`; do NOT unseal `VAL_DEV` unless you issue `GO`.
```
