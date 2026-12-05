# Workspace 06 — `WEFT-ProtDD` (Chat 6 Exclusive Write Space)

- **Owner:** Chat 6 — Promoted Tier-1 Track (`tracks/06_weft_protdd.md`, promoted from `tier2_lab` after passing the 48h `v0.1` kill gate at commit `b0ab040`).
- **Write Scope:** **ONLY** edit/create files inside `workspaces/06_weft_protdd/` (plus `docs/audit/HANDOFF_06_WEFT_PROTDD_AUDIT_<N>.md` when self-submitting to Claude Fable). Scratch files go in `scratch/06_weft_protdd/` (gitignored).
- **Read Scope:** Freely read `tracks/`, `TRIAGE.md`, and sibling workspaces (`01_weft_skeleton/`, `02_weft_fiber/`, `03_weft_repair/`, `04_weft_scalefree/`, `tier2_lab/`) — **never edit sibling workspaces or shared root docs during concurrent runs**. Note: `scripts/sim_utils.py` is a self-contained snapshot so this workspace is 100% decoupled from `04_weft_scalefree`.
- **6-Chat Workstation Courtesy Cap (`AGENTS.md` §4):** Cap processes to **`<= 2` CPU threads** (`OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2`), **`< 2 GB` RAM**, and serialize all git writes with `flock -w 60 /tmp/weft-hillclimb-git.lock` staging **only** explicit `workspaces/06_weft_protdd/` paths.
- **Directory Map:**
  - `STATUS.md` — Live mode, version, vault status, and next `v0.2` action.
  - `LAB_NOTEBOOK.md` — Exclusive iteration log (`v0.1 → v0.2 → ...`).
  - `scripts/` — `sim_utils.py` (self-contained I-spline SIM + HC sandwich Wald), `protdd_v01_gate.py`, `run_v01_real_smoke.py`.
  - `results/` — Post-review `v01_protdd_gate.json` and `v01_real_dev_smoke.json`.
  - `splits/SPLIT_PROTOCOL.md` — Locked `DEV / VAL_DEV / VAULT_FINAL` vault seals (`VAL_DEV` & `VAULT_FINAL` remain strictly sealed throughout `SANDBOX`).
