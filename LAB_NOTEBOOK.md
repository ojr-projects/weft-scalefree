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
