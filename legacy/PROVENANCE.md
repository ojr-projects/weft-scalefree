# Upstream Legacy Provenance & Traceability Manifest (`legacy/PROVENANCE.md`)

> **IMMUTABILITY RULE:** Everything inside `legacy/` is a **strictly read-only verbatim archive** of the three `AUDIT 1`-cleared upstream tracks migrated from `ojr-projects/weft-hillclimb` at commit `91939fe79556debe8d5bcb290dccd198180c9c0a` (2026-12-05). **Never edit any file inside `legacy/`** — build all unified package code cleanly in `src/weft_scalefree/`, `scripts/`, `splits/`, and `results/`.
> **Cryptographic Integrity:** All `97` migrated files (`2.06 MB` total) are SHA256-locked in [`legacy/SHA256SUMS.txt`](SHA256SUMS.txt) (`sha256sum -c legacy/SHA256SUMS.txt`).

---

## 1. Upstream Track Freeze & `AUDIT 1` Clearance Record

| Upstream Track | Frozen Code / Artifact / Handoff Commits (`weft-hillclimb`) | Final `AUDIT 1` Verdict | Vault Seal Status at Intake | Full Legacy Archive & Audit Trail |
|---|---|---|---|---|
| **`01_weft_skeleton`** (`WEFT-Skeleton`) | Code & 8 JSONs: `6fe0f1a`; Pass-3 Pre-Reg & Frozen Runner: `4ee71fc`; Halt Status: `a5d50ba` | **Pass 3 `GO`** (Claude Fable, `0` `[BLOCKING]`, `2` carry-forward `[WORDING]`: `T01-S19`, `T01-S20`) | **`VAL_DEV` & `VAULT_FINAL` 100% SEALED** *(Entry 008 zero-output aborted launch transparently disclosed)* | `legacy/01_weft_skeleton/`, `legacy/audit/HANDOFF_01_*.md`, `legacy/audit/AUDIT_LOG_01_WEFT_SKELETON.md` |
| **`04_weft_scalefree`** (`WEFT-ScaleFree`) | Code & JSONs: `8bdc80f`; Pass-3 Pre-Reg & Frozen Runner: `beb4baa`; Halt Status: `f2c506a` | **Pass 3 `GO`** (Claude Fable, `0` `[BLOCKING]`, `2` carry-forward `[WORDING]`: `T04-S21`, `T04-S22`; O.J.R. waivers `S2`/`S3`/`S5`) | **`VAL_DEV` & `VAULT_FINAL` 100% SEALED** | `legacy/04_weft_scalefree/`, `legacy/audit/HANDOFF_04_*.md`, `legacy/audit/AUDIT_LOG_04_WEFT_SCALEFREE.md` |
| **`06_weft_protdd`** (`WEFT-ProtDD`) | Code: `93051e9`; 6 JSONs: `90d3a61`; Pass-3 Handoff & 76/76 Verifier: `1358070`; Halt Status: `91939fe` | **Pass 3 `GO`** (O.J.R.-authorized independent auditor exception after Fable safety-guard false positive, `0` `[BLOCKING]`, `3` carry-forward `[WORDING]`: `T06-S59..S61`; O.J.R. waivers `S10`/`S19`/`S27`/`S41`/`S51`) | **`VAL_DEV` & `VAULT_FINAL` 100% SEALED** (`33/33` upstream `SHA256SUMS` PASS) | `legacy/06_weft_protdd/`, `legacy/audit/HANDOFF_06_*.md`, `legacy/audit/AUDIT_LOG_06_WEFT_PROTDD.md`, `legacy/audit/AUDIT_06_WEFT_PROTDD_PASS3_OJR_EXCEPTION.md` |

---

## 2. Carry-Forward Non-Blocking `[WORDING]` Steers Binding `weft-scalefree`

Every carry-forward steer from upstream `AUDIT 1` clearances is tracked explicitly here and MUST be resolved cleanly in the unified `weft-scalefree` codebase prior to unified `AUDIT 1`:
1. **`T01-S19` & `T04-S21` — Pre-Read One-Shot Lock Sentinel:** Write a committed/append-only `splits/VAL_DEV_OPENED.lock` (timestamp, `git_head`, runner + import SHA256s) **before the very first `VAL_DEV` row is read**, refuse on `workspace_dirty`, and verify runner/import hashes at runtime!
2. **`T01-S20` — Track 01 Doc Residues:** Ensure parity verifiers check all quoted documents cleanly, retire superseded Berkson phrasing, and note `real_genome_null_dev` key naming cleanly.
3. **`T04-S22` — Re-Audited Unified Amendment:** Any merged runner or modified import path/split requires a fresh unified `AUDIT 1` clearance BEFORE `VAL_DEV` is opened here.
4. **`T06-S59` — Zero Hard-Coded Prose Literals in JSON Notes:** Generate all `scope_note` / `fairness_note` numbers programmatically from computed results (never hand-written literals!).
5. **`T06-S60` — Exploratory `S33` Placement Fix:** If exploratory `Matched-Fisher dd` is included in an exploratory appendix, place alternatives on overlapping `e1_t != 0` indices and align prose with computed metrics; keep `Matched-Fisher dd` and `Omicron` mAb MWU strictly tagged `[EXPLORATORY — NOT FWER-CALIBRATED]`.
6. **`T06-S61 (a–d)` — Statistical Caveat Precision:** (a) State Gate 3 `harm16` `n_dm ~ 128` finite-sample boundary (`7/45 = 0.156`) and soft-threshold functional distinction vs `B^perp SKAT` honestly; (b) distinguish `PSERM` repeated-split SD (`±0.00139`) from single-split held-out variant SE (`0.00184`, `z = 6.51`, `MDE_80% = 0.00518`); (c) note CV-overlap variance caveat alongside `5/5` folds positive on `CR9114 H3`; (d) document `MAB_PUBLISHED_EPITOPES` provenance and Bonferroni-on-max-T MDE wording if carried.

---

## 3. Upstream Foundation Reference (`WEFT v1.0.0`, Read-Only)
- Frozen `WEFT v1.0.0` repository: `/home/oliver/code/WEFT` (binary at `/home/oliver/data/weft_shared/weft_v1_bin`) — provides Layer-0 exact discrete $q^k$ IPF/Möbius foundation (`weft-scalefree` Paper 1 absorbs Layer-0 math while Paper 2 absorbs `WEFT v1` + `03_weft_repair` mutagenesis biology).
