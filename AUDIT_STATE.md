# Audit State & Mode Ledger (`AUDIT_STATE.md`) — `weft-scalefree`

> **Governance Mode:** Two-Speed `SANDBOX` → Builder-Submitted `CONFIRMATORY` (`AGENTS.md` §3 — Zero Mechanical `500-LOC` `AUDIT_DEBT` Halts).
> **Last Updated:** 2026-12-04 (Repo scaffolded; staged to receive `AUDIT 1`-cleared modules from `weft-hillclimb` Tracks `01`, `04`, and `06`.)

---

## Current Status
- **Project:** `weft-scalefree` — Unified Scale-Free, Calibrated Higher-Order Sequence Epistasis & Causal Interaction Graphs (`04_weft_scalefree` + `01_weft_skeleton` + `06_weft_protdd`)
- **Active Governance Mode:** **`PRE-INTAKE (WAITING ON WEFT-HILLCLIMB AUDIT 1 CLEARANCE FOR TRACKS 01, 04, 06)`**
- **Current Version:** `v0.0` (Scaffold & Blueprint)
- **Held-Out Vaults:** **`VAL_DEV` = SEALED (UNTOUCHED)** | **`VAULT_FINAL` = SEALED (UNTOUCHED)** *(Will inherit exact SHA256-locked manifests verbatim from `weft-hillclimb/workspaces/{01,04,06}/splits/SPLIT_PROTOCOL.md` upon intake.)*
- **Compute Target:** Local WSL2 (`<= 12T × 1h`, `< 10 GB` VRAM, `< 12 GB` RAM, `< 15 GB` raw scratch); AWS EC2 Spot (`~/.ssh/motif-claude.pem`, untracked) for heavier sweeps only after `AUDIT 1` clears.
- **Open Claude Fable Steers:** `NONE`

---

## Upstream `weft-hillclimb` Intake Checklist

| Upstream Pillar | Source Workspace | Required Intake Condition | Status |
|---|---|---|---|
| **Pillar 1 (`04_weft_scalefree`)** | `weft-hillclimb/workspaces/04_weft_scalefree/` | `AUDIT 1` Cleared + SHA256 `SPLIT_PROTOCOL.md` locked | `AWAITING AUDIT 1` |
| **Pillar 2 (`01_weft_skeleton`)** | `weft-hillclimb/workspaces/01_weft_skeleton/` | `AUDIT 1` Cleared + SHA256 `SPLIT_PROTOCOL.md` locked | `AWAITING AUDIT 1` |
| **Pillar 3 & 4 (`06_weft_protdd`)** | `weft-hillclimb/workspaces/06_weft_protdd/` | `AUDIT 1` Cleared + SHA256 `SPLIT_PROTOCOL.md` locked | `AWAITING AUDIT 1` |

---

## Confirmatory Audit Progress (Unified Repo)

| Gate | Scope | Status | Commit | Handoff |
|---|---|---|---|---|
| **`AUDIT 1`** | Unified `DEV` Freeze Verification (`ScaleFree-Skeleton`, exact $2^3$ conjoint LP on `CR9114`/`Omicron`, Matched-Fisher `dd` on `Wong 2018`, HARPE junction vs. interior split) | `PENDING INTAKE` | — | — |
| **`AUDIT 2`** | Single-Shot `VAL_DEV` Replication across all inherited splits | `LOCKED` | — | — |
| **`AUDIT 3`** | Single-Shot `VAULT_FINAL` Confirmation + Sense & Equation Audit + Release Trio | `LOCKED` | — | — |

---

## Active & Historical Steer Triage
| Steer # | Pass | Triage Tag | Summary | Status | Verified Commit |
|---:|---:|---|---|---|---|
| — | — | — | *No confirmatory audits submitted yet.* | — | — |
