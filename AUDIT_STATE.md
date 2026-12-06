# Audit State & Mode Ledger (`AUDIT_STATE.md`) — `weft-scalefree`

> **Governance Mode:** Two-Speed `SANDBOX` → Builder-Submitted `CONFIRMATORY` (`AGENTS.md` §3 — Zero Mechanical `500-LOC` `AUDIT_DEBT` Halts).
> **Last Updated:** 2026-12-06 (`AUDIT 1` Pass 1 steers `U-S1..U-S12` remediated; Commit A frozen at `764def0`; clean-tree DEV dry-run `7/7` PASS; `legacy/` `97/97` intact; `VAL_DEV` & `VAULT_FINAL` 100% SEALED — **hashed for SHA256 verification, never parsed**)

---

## Current Status
- **Project:** `weft-scalefree` — Unified Scale-Free, Calibrated Higher-Order Sequence Epistasis & Causal Interaction Graphs (`WEFT v1` core + `04_weft_scalefree` + `01_weft_skeleton` + `06_weft_protdd`)
- **Active Governance Mode:** **`Mode B — CONFIRMATORY (SUBMITTED FOR UNIFIED AUDIT 1 PASS 2; PENDING O.J.R. U-S3 ACK)`** *(Do NOT open `VAL_DEV` until O.J.R. signs `[PENDING O.J.R. ACKNOWLEDGMENT — U-S3]` AND Claude Fable issues `GO` on `AUDIT 1`.)*
- **Current Version:** `v0.3` Pass-2 Freeze (`764def0d9fb9172db6acc0c25535f4d02389b1e1` + Pass-2 handoff Commit B — Stone's Throw rescue `40/40 -> 0/40`, converged `F1..F7`, locked `scripts/run_val_dev_confirmatory.py` `7/7` clean-tree dry-run PASS, `scripts/verify_parity.py` verified, `docs/audit/HANDOFF_AUDIT_1_PASS2.md` ready)
- **Held-Out Vaults:** **`VAL_DEV` = 100% SEALED (hashed for SHA256 verification, never parsed)** | **`VAULT_FINAL` = 100% SEALED (hashed for SHA256 verification, never parsed)** *(Zero `*_OPENED.lock` files; `[PENDING O.J.R. ACKNOWLEDGMENT — U-S3]` below.)*
- **Compute Target:** Local WSL2 (`<= 12T × 1h`, `< 10 GB` VRAM, `< 12 GB` RAM, `< 15 GB` raw scratch); AWS EC2 Spot (`~/.ssh/motif-claude.pem`, untracked) only if needed after unified `AUDIT 1` clears.
- **Open Unified Claude Fable Steers:** **`U-S3` O.J.R. sign-off (`[PENDING O.J.R. ACKNOWLEDGMENT — U-S3]`) + Pass-2 Audit Review** *(All technical changes for `U-S1..U-S12` implemented & verified on Commit `764def0` + Pass-2 Commit B.)*

---

## O.J.R. Gate Before Pass-2 Review (`U-S3`)
- **`[PENDING O.J.R. ACKNOWLEDGMENT — U-S3]`:** Clean-context review subagent `4e726146` ran `sha256sum -c splits/SHA256SUMS` on `2026-12-06T15:18:13Z–15:18:21Z`, byte-hashing `/home/oliver/data/weft_shared/pcawg/cohorts/validation/SBS2.tsv.gz` (`atime = 15:18:21 UTC`) without decompressing or parsing any row (`4e726146` `transcript.jsonl` step 37). O.J.R. sign-off required here before Claude Fable clears Pass 2: replace tag with `[ACKNOWLEDGED — O.J.R.]` when reviewed.

---

## Upstream `weft-hillclimb` Intake Status (ALL 3 CLEARED & MIGRATED!)

| Upstream Pillar | Frozen Commits (`weft-hillclimb`) | Upstream `AUDIT 1` Verdict | Migrated Archive (`legacy/`) | Carry-Forward `[WORDING]` Steers |
|---|---|---|---|---|
| **Pillar 1 (`04_weft_scalefree`)** | `8bdc80f` / `beb4baa` / `f2c506a` | **`GO — CLEARED (Pass 3)`** | `legacy/04_weft_scalefree/` + `legacy/audit/AUDIT_LOG_04_*.md` | `T04-S21` (`VAL_DEV_OPENED.lock`), `T04-S22` (re-audit unified runner); O.J.R. waivers `S2/S3/S5` |
| **Pillar 2 (`01_weft_skeleton`)** | `6fe0f1a` / `4ee71fc` / `a5d50ba` | **`GO — CLEARED (Pass 3)`** | `legacy/01_weft_skeleton/` + `legacy/audit/AUDIT_LOG_01_*.md` | `T01-S19` (enforce hashes/clean tree/lock sentinel), `T01-S20` (doc cleanup) |
| **Pillar 3 (`06_weft_protdd`)** | `93051e9` / `90d3a61` / `1358070` / `91939fe` | **`GO — CLEARED (Pass 3, O.J.R. exception)`** | `legacy/06_weft_protdd/` + `legacy/audit/AUDIT_LOG_06_*.md` + `AUDIT_06_*_PASS3_*.md` | `T06-S59` (dynamic notes), `T06-S60` (exploratory `S33`), `T06-S61a–d` (statistical caveats); O.J.R. waivers `S10/S19/S27/S41/S51` |

---

## Confirmatory Audit Progress (Unified `weft-scalefree` Repo)

| Gate | Scope (`ROADMAP.md`) | Status | Commit | Handoff |
|---|---|---|---|---|
| **`v0.1` (`SANDBOX`)** | Unified intersection splits + `vault_guard.py` + unified `src/weft_scalefree/` + $M_{\text{chain}}(4^3)$ + exact $2^3$ 56-face conjoint + parity verifier + fresh internal review | **`DONE — VERIFIED`** | `4f6ce7a` | [Entry 002](LAB_NOTEBOOK.md) |
| **`v0.2` (`SANDBOX`)** | All 3 Cross-Pillar Integrations (`ScaleFree-Skeleton` HARPE/Wong, $2^3$ Binary Conjoint `CR9114`/`Omicron`, Unified `DEV` benchmarks) + parity verifiers + fresh internal review | **`DONE — VERIFIED`** | `8a5c8d4` | [Entry 003](LAB_NOTEBOOK.md) |
| **`v0.3` (`SANDBOX`)** | Stone's Throw rescue (`40/40 -> 0/40`) + `VAL_DEV` pre-reg (`F1..F7`) + locked one-shot runner (`7/7` dry-run) + carry-forward steer closure + fresh internal review | **`DONE — FROZEN`** | `764def0` | [Entry 005](LAB_NOTEBOOK.md) |
| **`AUDIT 1` (`CONFIRMATORY`)** | Unified `DEV` Freeze Verification (`Pass 1` -> `Pass 2` remediating `U-S1..U-S12`, pending `O.J.R.` `U-S3` sign-off) | **`PASS 2 SUBMITTED — AWAITING O.J.R. U-S3 ACK & CLAUDE FABLE`** | `764def0` + Commit B | [HANDOFF_AUDIT_1_PASS2.md](docs/audit/HANDOFF_AUDIT_1_PASS2.md) |
| **`AUDIT 2` (`CONFIRMATORY`)** | Single-Shot Unified `VAL_DEV` Replication (`VAL_DEV_OPENED.lock` sentinel) | `LOCKED` | — | — |
| **`AUDIT 3` (`CONFIRMATORY`)** | Single-Shot Unified `VAULT_FINAL` Confirmation + Sense & Equation Audit + Release Trio | `LOCKED` | — | — |

---

## Active & Historical Steer Triage (Unified Repo)
| Steer # | Pass | Triage Tag | Summary | Status | Verified Commit |
|---:|---:|---|---|---|---|
| **`U-S1`** | 1 | `[BLOCKING]` | Pre-lock `DC3000` staging/MD5/SHA256 verification before `VAL_DEV_OPENED.lock` + atomic `.partial.json` checkpoints | `REMEDIATED (READY FOR PASS 2)` | `764def0` |
| **`U-S2`** | 1 | `[BLOCKING]` | Converged `MoCHI-2S`/`MoCHI-3S`/`vcregression` (`require_converged=True`), positive `MoCHI-3S` ridge `{1e-5,1e-4,1e-3}`, `OMP=1/8` invariance & updated `E5.1` | `REMEDIATED (READY FOR PASS 2)` | `764def0` |
| **`U-S3`** | 1 | `[BLOCKING]` | `pcawg/cohorts/validation/SBS2.tsv.gz` `atime` disclosure (`4e726146` byte-hash only, never parsed), wording fix, & O.J.R. sign-off | `[PENDING O.J.R. ACKNOWLEDGMENT — U-S3]` | Commit B |
| **`U-S4`** | 1 | `[WORDING]` | Dated `2026-12-04 11:11–11:36 UTC` pre-`03_weft_repair` APOBEC3A record (`Track-03-informed` `[2,3,4]`) | `CLOSED` | `764def0` |
| **`U-S5`** | 1 | `[WORDING]` | Clean-tree two-commit dry-run law (`workspace_dirty: false`, `git_head == 764def0`) | `CLOSED` | `764def0` + Commit B |
| **`U-S6`** | 1 | `[WORDING]` | Global-null (`F4`), `F6` permuted-null, & `F1` Arm-1B Type I calibration vs empirical specificity framing | `CLOSED` | `764def0` + Commit B |
| **`U-S7`** | 1 | `[WORDING]` | All-3-chains hierarchy invariant (`F2`/`F3`) + per-triad 17-triad HARPE `per_triad_records` export | `CLOSED` | `764def0` |
| **`U-S8`** | 1 | `[WORDING]` | Retire real-data "oracle-fail" phrasing on `F1`/`F3` in favor of naive/biological baseline framing | `CLOSED` | `764def0` + Commit B |
| **`U-S9`** | 1 | `[WORDING]` | Explicit Clopper–Pearson 95% CIs on small-$n$ synthetic rates (`n=15, 20, 30, 40`) | `CLOSED` | Commit B |
| **`U-S10`** | 1 | `[WORDING]` | Explicit Rep-2-only `PSERM` disclosure (`Rep 1` clonal jackpots excluded per `T06-S35`) | `CLOSED` | `764def0` + Commit B |
| **`U-S11`** | 1 | `[WORDING]` | Refuse `WEFT_*` data env overrides, hash/rebuild `.so`/`.npy`, & log `thread_env` | `CLOSED` | `764def0` |
| **`U-S12`** | 1 | `[WORDING]` | Evaluate primary pass/fail bounds on exact unrounded floats (`F2`, `F4`, `F5`, `F6`, `F7`) | `CLOSED` | `764def0` |
| **`T01-S19..S20`, `T04-S21..S22`, `T06-S59..S61`** | Pre | `[WORDING]` | Upstream carry-forward steers + O.J.R. waivers `T04-S2/S3/S5` & `T06-S10/S19/S27/S41/S51` | `CLOSED / HONORED` | `764def0` |
