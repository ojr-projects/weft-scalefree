# Audit State & Mode Ledger (`AUDIT_STATE.md`) — `weft-scalefree`

> **Governance Mode:** Two-Speed `SANDBOX` → Builder-Submitted `CONFIRMATORY` (`AGENTS.md` §3 — Zero Mechanical `500-LOC` `AUDIT_DEBT` Halts).
> **Last Updated:** 2026-12-06 (Milestone `v0.3` frozen & parity-verified; `AUDIT 1` submitted to Claude Fable; `legacy/` `97/97` intact; `VAL_DEV` & `VAULT_FINAL` remain 100% SEALED)

---

## Current Status
- **Project:** `weft-scalefree` — Unified Scale-Free, Calibrated Higher-Order Sequence Epistasis & Causal Interaction Graphs (`WEFT v1` core + `04_weft_scalefree` + `01_weft_skeleton` + `06_weft_protdd`)
- **Active Governance Mode:** **`Mode B — CONFIRMATORY (AWAITING UNIFIED AUDIT 1)`** *(Do NOT open `VAL_DEV` until Claude Fable issues `GO` on `AUDIT 1`.)*
- **Current Version:** `v0.3` (`DEV` Freeze Candidate — Stone's Throw rescue `40/40 -> 0/40`, pre-registered `F1..F7`, locked `scripts/run_val_dev_confirmatory.py` `7/7` dry-run PASS, `scripts/verify_parity.py` verified, `docs/audit/HANDOFF_AUDIT_1.md` ready)
- **Held-Out Vaults:** **`VAL_DEV` = 100% SEALED (UNTOUCHED)** | **`VAULT_FINAL` = 100% SEALED (UNTOUCHED)** *(Unified intersection `splits/SPLIT_PROTOCOL.md` + `VAL_DEV_OPENED.lock` / `VAULT_FINAL_OPENED.lock` pre-read sentinels locked and verified in `v0.1`.)*
- **Compute Target:** Local WSL2 (`<= 12T × 1h`, `< 10 GB` VRAM, `< 12 GB` RAM, `< 15 GB` raw scratch); AWS EC2 Spot (`~/.ssh/motif-claude.pem`, untracked) only if needed after unified `AUDIT 1` clears.
- **Open Unified Claude Fable Steers:** `NONE` *(Carry-forward upstream `[WORDING]` steers tracked cleanly below!)*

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
| **`v0.3` (`SANDBOX`)** | Stone's Throw rescue (`40/40 -> 0/40`) + `VAL_DEV` pre-reg (`F1..F7`) + locked one-shot runner (`7/7` dry-run) + carry-forward steer closure + fresh internal review | **`DONE — FROZEN`** | *this commit* | [Entry 004](LAB_NOTEBOOK.md) |
| **`AUDIT 1` (`CONFIRMATORY`)** | Unified `DEV` Freeze Verification + Locked One-Shot `VAL_DEV` Runner (`T04-S22`) | **`SUBMITTED — AWAITING CLAUDE FABLE`** | *this commit* | [HANDOFF_AUDIT_1.md](docs/audit/HANDOFF_AUDIT_1.md) |
| **`AUDIT 2` (`CONFIRMATORY`)** | Single-Shot Unified `VAL_DEV` Replication (`VAL_DEV_OPENED.lock` sentinel) | `LOCKED` | — | — |
| **`AUDIT 3` (`CONFIRMATORY`)** | Single-Shot Unified `VAULT_FINAL` Confirmation + Sense & Equation Audit + Release Trio | `LOCKED` | — | — |

---

## Active & Historical Steer Triage (Unified Repo)
| Steer # | Pass | Triage Tag | Summary | Status | Verified Commit |
|---:|---:|---|---|---|---|
| — | — | — | *No unified confirmatory audits submitted yet. Upstream carry-forward `[WORDING]` steers (`T01-S19..S20`, `T04-S21..S22`, `T06-S59..S61`) are logged in `legacy/PROVENANCE.md` §2 and will be closed cleanly in `v0.1–v0.3`.* | — | — |
