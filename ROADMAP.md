# Outward Roadmap (`ROADMAP.md`) — `weft-scalefree` (Flagship Paper 1)

> **Mission:** Build, audit, confirm (`DEV` → `VAL_DEV` → `VAULT_FINAL`), and publish **`weft-scalefree`** — the unified flagship methods suite (*"Scale-Free, Calibrated Higher-Order Sequence Epistasis and Causal Interaction Graphs"*) spanning **DNA, RNA, and Proteins**, absorbing `WEFT v1`'s Layer-0 discrete Amari/IPF foundation plus the three `AUDIT 1`-cleared upstream pillars (`04_weft_scalefree`, `01_weft_skeleton`, `06_weft_protdd`).
> **Target Venues:** *Nature Methods* / *Nature Biotechnology* / *PNAS* (Paper 1 in the 4-paper portfolio; cross-citing Paper 2 `WEFT-Repair`, Paper 3 `WEFT-Phase`, and Paper 4 `juncmech`).

---

## Phase 0 — Completed Intake & Legacy Traceability (`DONE`, `v0.0`)
- All three upstream tracks (`01_weft_skeleton`, `04_weft_scalefree`, `06_weft_protdd`) cleared `AUDIT 1` (`GO`) with `VAL_DEV` and `VAULT_FINAL` **100% sealed**.
- Complete frozen code, scripts, `DEV` results, split manifests, `LAB_NOTEBOOK`s, track briefs, all 9 handoffs, Pass-3 exception report, and verbatim extracted `AUDIT_LOG` slices archived read-only in [`legacy/`](legacy/PROVENANCE.md) (`97` files, SHA256-locked in `legacy/SHA256SUMS.txt`).

---

## Phase 1 — `SANDBOX` Unification Sprint on `DEV` Only (`v0.1 → v0.3`)
*(All `VAL_DEV` and `VAULT_FINAL` vaults stay 100% SEALED throughout Phase 1!)*

### Milestone `v0.1` — Unified Intersection Vault Lock & Clean Core Package (`src/weft_scalefree/`)
1. **Lock Zero-Leakage Unified Splits (`splits/SPLIT_PROTOCOL.md` + `splits/SHA256SUMS`):**
   - **Shared Datasets (`HARPE DPR` & `Wong 2018` — CRITICAL Salt-Overlap Fix!):** Because `01_weft_skeleton` and `04_weft_scalefree` used different hash salts on `HARPE` and `Wong 2018`, define the unified splits strictly by **set intersection**:
     - `VAULT_FINAL_unified` = `VAULT_FINAL(01) ∩ VAULT_FINAL(04)` (**100% unseen by either upstream chat!**)
     - `VAL_DEV_unified` = doubly-unseen rows outside `DEV(01) ∪ DEV(04)` and outside `VAULT_FINAL_unified` (**zero rows ever touched in `DEV` by either chat!**)
     - `DEV_unified` = `DEV(01) ∪ DEV(04)`
   - **Non-Overlapping Datasets (1-to-1 Exact Inheritance):**
     - `Arm-1B Dorado WGA` (from `04`), `APOBEC3A` (from `01`), `CR9114` ($2^{16}$), `Omicron BA.1 RBD` ($2^{15}$), and `Emibetuzumab PSERM` ($6^8$) (from `06` — inheriting `33/33` upstream `SHA256SUMS`).
   - Build a shared reusable **`vault_guard.py`** implementing `T01-S19` & `T04-S21`: first-line vault exclusion guard, runtime SHA256 + clean-tree enforcement, and pre-read **`VAL_DEV_OPENED.lock` / `VAULT_FINAL_OPENED.lock`** sentinels!
2. **Modularize the Clean Unified Package (`src/weft_scalefree/`):**
   - `layer0_ipf.py` — Exact discrete $q^k$ Amari IPF & Pythagorean KL foundation (Layer 0, `WEFT v1` / `01`).
   - `conjoint.py` — Exact `K = 6,660` $4\times 4$ additive cones, `37-LP` $4^3$ $\mathcal{M}_{\text{pair}}$, **`2^3` binary conjoint LP** (new!), Chan/Welford C/OpenMP PAVA, GMS/envelope single bootstrap, DR AIPW LD-balancing (from `04`).
   - `skeleton.py` — Exact Pythagorean CMI ($I(i;j\mid k) = \Delta_{ij\mid k}^{(2)} + D_3$), 5-regime disambiguation, `WEFT-Secant` hidden-subtype diagnostic, and **new `ScaleFree-Skeleton`** (from `01` × `04`).
   - `sim_ho.py` — Neyman-orthogonal sequential $C^1$ I-spline SIM ($k=2,3,4$), Adaptive-Ridge $\hat\phi^{(k-1)}$, scale-invariant `fast_qr_orth` (`T06-S56` fixed!), and Orthogonal Biophysical Harmonic $\oplus$ 1-df `B^perp SKAT` (`v_loc(phi)` studentized) (from `06` + `04`).
   - `incumbents.py` — Unified fair incumbent suite (`WEFT_ANOVA`, `Log_ANOVA`, `Carlson_2x2` raw & WEFT-balanced, `MoCHI-2S`, `MoCHI-3S` tuned, `vcregression` FWHT-CG, `plmDCA`, `MAVE-NN`).
   - **Zero hard-coded prose literals (`T06-S59`):** All JSON `scope_note` / `fairness_note` strings generated programmatically from computed values.

### Milestone `v0.2` — The 3 High-Impact Cross-Pillar Integrations (`DEV` Only!)
1. **Integration A — `ScaleFree-Skeleton` ($\mathcal{M}_{\text{chain}}(q^3) \subset \mathcal{M}_{\text{pair}}(q^3)$):**
   - Implement the conjoint conditional-independence cone (slice-wise additive cones sharing one global monotone order) + synthetic 5-regime monotone-warped & floor-censored calibration gate (FWER $\le 0.05$, oracle-fail on fixed-link CMI).
   - Run on unified `DEV` for **HARPE DPR** (with **mandatory junction `+17`/`+35` vs. strictly interior `+18..+34` + `score > 0` breakdown** per `weft-audit` Steer 31!) and **Wong 2018 5'SS** (`BRCA2`, `SMN1`, `IKBKAP`).
2. **Integration B — Exact $2^3$ Binary Conjoint Non-Removability Certificates on `CR9114` & `Omicron`:**
   - Apply `04`'s exact conjoint LP + PAVA to $2^3$ (8-cell) binary protein tables on **`CR9114 H1/H3`** ($2^{16}$) and **`Omicron BA.1 RBD ACE2`** ($2^{15}$) — certifying in microseconds which $k=3$ antibody/antigen couplings are **invariant to every monotone transform on Earth** (beyond `MoCHI`'s 2/3-state parametric assumptions!).
3. **Integration C — End-to-End Unified `DEV` Benchmark Suite & Parity Verifier:**
   - Re-run all unified synthetic & `DEV` benchmarks (`Arm-1B` LD zeroing, `HARPE` [interior vs. junction], `Wong 2018`, `APOBEC3A`, `CR9114 H1/H3`, `Omicron ACE2`, `Emibetuzumab PSERM` fair-`l2_add` + `HarmPerp`, and Gate 3 pure-null/alt) from the single unified `src/weft_scalefree/` package with one automated `verify_parity.py` script!
   - Keep `Matched-Fisher dd` and `Omicron` mAb MWU strictly fenced as `[EXPLORATORY — NOT FWER-CALIBRATED]` (fixing `T06-S60` placement if retained in exploratory appendix) — ZERO confirmatory FWER claims on uncalibrated exploratory arms!

### Milestone `v0.3` — "Stone's Throw" Pause, Internal Review & Pre-Registered `VAL_DEV` Runner
- Spawn a fresh internal code & data integrity review subagent over the entire unified `src/weft_scalefree/` + `scripts/` tree (checking bit-exact parity vs. `legacy/` frozen outputs, vault guards, `T01-S19..S20`, `T04-S21..S22`, `T06-S59..S61`).
- Pause for the **"Stone's Throw" check** (e.g., evaluate whether a lightweight Rust/C acceleration of `ScaleFree-Skeleton` is warranted now or post-`AUDIT 1`).
- Commit the frozen one-shot `scripts/run_val_dev_confirmatory.py` + operational pre-registration (`splits/VAL_DEV_PREREGISTRATION.md`, with exact pass/fail families, Holm multiplicity, and `VAL_DEV_OPENED.lock` pre-read sentinel) and verify exact `DEV` dry-run parity.

---

## Phase 2 — Unified Confirmatory Funnel (`AUDIT 1 → AUDIT 2 → AUDIT 3`)
1. **`AUDIT 1` (Unified `DEV` Freeze Verification — External Claude Fable Audit):**
   - Submit frozen unified `DEV` commit + `docs/audit/HANDOFF_AUDIT_1.md` + `verify_parity.py` + locked `VAL_DEV` runner.
   - Wait for Claude Fable `GO` before opening `VAL_DEV` (`T04-S22`).
2. **`AUDIT 2` (Single-Shot `VAL_DEV` Replication):**
   - Execute `run_val_dev_confirmatory.py --confirm-audit1-go` **once** on unified `VAL_DEV` (writing `splits/VAL_DEV_OPENED.lock` before reading row 1), commit outputs verbatim, and submit `HANDOFF_AUDIT_2.md` to Claude Fable.
   - Lock `splits/VAULT_FINAL_PREREGISTRATION.md` & `scripts/run_vault_final_confirmatory.py` for surviving confirmed families only.
3. **`AUDIT 3` (Single-Shot `VAULT_FINAL` Confirmation + Sense & Equation Audit):**
   - Unseal unified `VAULT_FINAL` **once**, commit results verbatim, build the Release Trio, and clear Claude Fable's final Sense + equation-to-code audit.

---

## Phase 3 — Release Trio & Flagship Paper 1 Publication
1. **Clean Installable Package (`pip install weft-scalefree`):** Documented Python + C/OpenMP (or Rust/PyO3) library with reproducible CLI & notebooks.
2. **Technical Report / Manuscript (`paper/weft_scalefree_manuscript.pdf` + TeX/Markdown/figures + `MODEL_CARD.md`)** targeting *Nature Methods* / *Nature Biotechnology*.
3. **Development & Process Report (`paper/weft_scalefree_process_report.pdf`):** Full transparent Neon ↔ Fable audit trail tracing seamlessly from `legacy/` (`weft-hillclimb` Tracks `01`, `04`, `06`) through unified `AUDIT 1–3`.
4. **Interactive GitHub Pages Showcase Site (`explainer/index.html` + `.github/workflows/pages.yml`)** serving as the final equation-to-code audit before tagging `v1.0.0` and posting on bioRxiv!
