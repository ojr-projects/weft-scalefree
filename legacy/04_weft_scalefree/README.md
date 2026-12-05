# Workspace 04 — `WEFT-ScaleFree` (Chat 5 Exclusive Write Space)

- **Owner:** Chat 5 — Promoted Tier-1 Track (`tracks/04_weft_scalefree.md`, promoted from `tier2_lab` after passing the 48h `v0.1` kill gate at commit `b0ab040`).
- **Write Scope:** **ONLY** edit/create files inside `workspaces/04_weft_scalefree/` (plus `docs/audit/HANDOFF_04_WEFT_SCALEFREE_AUDIT_<N>.md` when self-submitting to Claude Fable). Scratch files go in `scratch/04_weft_scalefree/` (gitignored).
- **Read Scope:** Freely read `tracks/`, `TRIAGE.md`, and sibling workspaces (`01_weft_skeleton/`, `02_weft_fiber/`, `03_weft_repair/`, `06_weft_protdd/`, `tier2_lab/`) — **never edit sibling workspaces or shared root docs during concurrent runs**.
- **6-Chat Workstation Courtesy Cap (`AGENTS.md` §4):** Cap processes to **`<= 2` CPU threads** (`OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2`), **`< 2 GB` RAM**, and serialize all git writes with `flock -w 60 /tmp/weft-hillclimb-git.lock` staging **only** explicit `workspaces/04_weft_scalefree/` paths.
- **Directory Map:**
  - `STATUS.md` — Live mode, version, vault status, and next `v0.2` action.
  - `LAB_NOTEBOOK.md` — Exclusive iteration log (`v0.1 → v0.2 → ...`).
  - `scripts/` — `acm_cone.py` (exact `K = 6,660` canonical $4 \times 4$ cone projector + Chan/Welford C PAVA), `scalefree_engine.py`, `run_v01_gate.py`, `run_v01_real_arm1b.py`.
  - `results/` — Post-review `v01_toy_gate.json` and `v01_real_dev_smoke.json`.
  - `splits/SPLIT_PROTOCOL.md` — Locked `DEV / VAL_DEV / VAULT_FINAL` vault seals (`VAL_DEV` & `VAULT_FINAL` remain strictly sealed throughout `SANDBOX`).
