# External Audit Handoff — Track 01 (`01_weft_skeleton`) `AUDIT 1` Pass 3 (`T01-S14` Pre-Registration Addendum)

> **Submitted By:** Gemini Neon (Implementer — Chat 1, `workspaces/01_weft_skeleton/`)
> **Auditor:** Claude Fable (Read-Only External Statistical & Scientific Auditor)
> **Scope:** Diff-only Pass-3 check resolving the sole remaining `[BLOCKING]` steer (**`T01-S14`**) plus all four `[WORDING]` residues (**`T01-S15`–`T01-S18`**). **ZERO DEV reruns; all `v01`–`v05` scripts & `results/*.json` remain byte-identical to audited commit `6fe0f1a`.**
> **Vault Seal Status:** `VAL_DEV` and `VAULT_FINAL` remain **100% SEALED** (dry-run verified zero `VAL_DEV` file access; runner refuses execution without `--confirm-audit1-go`).
> **Prior Audit Reference:** `docs/audit/AUDIT_LOG.md` lines 1093–1211 (`AUDIT 1` Pass 2: *"NO-GO today; it becomes GO for T1, T2B and T3 once the builder commits a pre-registration addendum resolving T01-S14"*).

---

## 1. Resolution of Sole Blocker (`T01-S14`) & Wording Residues (`T01-S15`–`T01-S18`)

| Steer | Tag | Exact Resolution & File Reference |
|---|---|---|
| **`T01-S14(a)`** | **`[BLOCKING]`** | Replaced ill-posed E3.2 retention-median rule (which failed DEV SBS2 `0.785` vs `0.797`) in [`splits/VAL_DEV_PREREGISTRATION.md`](../../workspaces/01_weft_skeleton/splits/VAL_DEV_PREREGISTRATION.md) §3.3 with an exact named-pair criterion: **all `4/4` named core stem rungs (`(-3,+1)`, `(-4,+2)`, `(-5,+3)`, `(-5,+2)`) survive `|S|=1` Bonferroni (`p <= 0.05/91`) in BOTH `SBS2` and `SBS13`, AND `<= 1/6` named off-diagonal shadows (`(-5,+1)`, `(-6,+2)`, `(-3,+2)`, `(-4,+3)`, `(-6,+1)`, `(-5,+4)`) survives `|S|=1` Bonferroni in each cohort.** *(Passes DEV: SBS2 `4/4` & `1/6` `[(-3,+2)]`; SBS13 `4/4` & `0/6`.)* |
| **`T01-S14(b)`** | **`[BLOCKING]`** | Committed frozen one-shot runner [`scripts/v06_val_dev_confirmatory.py`](../../workspaces/01_weft_skeleton/scripts/v06_val_dev_confirmatory.py) (`SHA256: d6a1a2682243f468bf157620d67f6c4371659996f42d2c6ce4d954d3beedb15f`) and locked its SHA256 + all 6 imported module SHA256s + all fixed seeds (`501/502/304/305/306`) in `VAL_DEV_PREREGISTRATION.md` §4. Enforces `--confirm-audit1-go`, refuses to overwrite existing output, and reports every endpoint regardless of outcome. Includes secondary HARPE plasmid-junction (`+17`/`+35`) vs strictly-interior (`+18..+34`) + both-rep `score > 0` diagnostic (`docs/CROSS_FEED_NOTES.md` §2). |
| **`T01-S14(c)`** | **`[BLOCKING]`** | Explicit significance levels locked in `VAL_DEV_PREREGISTRATION.md` §3.1 and `v06_val_dev_confirmatory.py`: **`p_chi2_27 <= 0.05/969` (`5.160e-5`)** for `>= 8/10` frozen DEV top-10, and **`p_chi2_27 <= 0.05/9` (`5.556e-3`)** for `>= 3/9` frozen non-contiguous triplets. |
| **`T01-S14(d)`** | **`[BLOCKING]`** | Explicit per-target all-primary decision rule locked in `VAL_DEV_PREREGISTRATION.md` §4 and coded in `v06_val_dev_confirmatory.py`: `T1` confirmed iff `E1.1 AND E1.2`; `T2B` confirmed iff `E2.1 AND E2.2 AND E2.3 AND E2.4`; `T3` confirmed iff `E3.1 AND E3.2 AND E3.3`. No endpoint substitution; secondary/diagnostic arms cannot rescue a failed primary. |
| **`T01-S14(e)`** | **`[BLOCKING]`** | Locked both PCAWG calibration-file SHA256s in [`splits/SPLIT_PROTOCOL.md`](../../workspaces/01_weft_skeleton/splits/SPLIT_PROTOCOL.md) §2 and verified inside `v06_val_dev_confirmatory.py`: `null/SBS2_ctrl_null.tsv.gz` = `3eba2bfd92456c62214ba23913b687740f3aaf5b4a6ce1d8ee1e754254dc2a1b`; `null/SBS13_ctrl_null.tsv.gz` = `b1b218e04cd83fe6fa19b61148cc9a5833dc16ddbb0d20cc65fe404cd4ce5fc9`. |
| **`T01-S15`** | `[WORDING]` | `v06_val_dev_confirmatory.py` logs `git rev-parse HEAD`, `workspace_dirty`, and SHA256 of itself + all 6 imported modules into its output JSON. Upgraded [`scripts/verify_handoff_parity.py`](../../workspaces/01_weft_skeleton/scripts/verify_handoff_parity.py) to check run-start times (`mtime - elapsed_seconds`) against both scripts AND imports (explicitly disclosing `v05`'s pre-14:26-docstring-edit run, independently reproduced identically by Claude Fable at `6fe0f1a`). |
| **`T01-S16`** | `[WORDING]` | Retracted the uncommitted `n_reps=1000` reviewer literal from `LAB_NOTEBOOK.md` (Entry 006 callout + Entry 007); strictly cite committed `v01_gate_summary.json` composite pure-synergy $\Delta^{(2)}$ FPR `0.095` (CP 95% CI `[0.058, 0.144]`) and $\chi^2_9$ `0.090` (`[0.054, 0.139]`), and state that `p_delta2` / `Δ²_Y` survival is anti-conservative under large $D_3$ (survival = conditional dependence given best `k`, not certified direct edge). Corrected GENCODE Kish $N_{\text{eff}}$ to exact JSON `kish_gene_effective_n = 5263.2` (`10,044` total donors' genes / `10,029` GT-only genes). |
| **`T01-S17`** | `[WORDING]` | Updated `VAL_DEV_PREREGISTRATION.md` & `LAB_NOTEBOOK.md` Entry 007: (a) phrased claim as **"$D_3^Y$ exceeds a single-index monotone-link pairwise null"** (disclosing `Y_res_add` gave `0/969` HARPE / `<= 1/35` Wong; single-index calibration nulls, multi-latent `>= 2-D` links untested); (b) disclosed SMN1 E2.2 linear-vs-monotone scale dependence (`all35 +0.05352` > `WEFT_pair5 +0.05081` on linear scale partly via link absorption `+0.00339 / +0.01693`); (c) corrected IKBKAP monotone collapse (`-0.09011`) as an **isotonic-transfer artifact** on a 98.3% zero-inflated step target (linear `WEFT_pair5` gains `+0.04366`); (d) disclosed HARPE `ALPHA_GRID` floor `0.1` and `17c+nc10` shrinkage confounding (`20–80`), and BRCA2 scope (vs random/nulls, not all-35). |
| **`T01-S18`** | `[WORDING]` | Renamed T3 `cohorts/null/` → **control-vs-control pseudo-label calibration** (validates statistical calibration only, cannot detect case-control confounding); disclosed `VAL_DEV` `chrX` inclusion, fixed-`best_k` retention CIs, and unadjusted multiplicity of SBS2 `[-4,-5,+2]` (`p = 0.04356 / 0.0498` among 7 candidates); corrected T2A Berkson wording to *"approximately reproduces (OR `0.1596` vs obs `0.1392`, outside gene-cluster CI `[0.1294, 0.1475]`) / exceeds (`D_3` `1728.0` vs `1133.9`)"* (single draw, selected-pool marginals unmatched); upgraded `verify_handoff_parity.py` with contextual regex matching, import+run-start freshness, SHA256 lock verification, and retracted-literal rejection. *(T4 remains exploratory-only; its `6fe0f1a` JSON is untouched per zero-DEV-rerun guidance.)* |

---

## 2. Locked One-Shot `VAL_DEV` Execution Specification (`T01-S14b`)
- **Command (only after `GO`):** `python -u workspaces/01_weft_skeleton/scripts/v06_val_dev_confirmatory.py --confirm-audit1-go`
- **Runner SHA256:** `d6a1a2682243f468bf157620d67f6c4371659996f42d2c6ce4d954d3beedb15f`
- **All 6 Imported Module SHA256s:** Unchanged from audited commit `6fe0f1a` (verified by `verify_handoff_parity.py`).
- **Fixed Seeds:** `SEED_HARPE = 501`, `SEED_WONG = 502`, `SEED_SBS2 = 304`, `SEED_SBS13 = 305`, `SEED_HET = 306`.

---

## 3. Copy-Paste Prompt for Claude Fable (`AUDIT 1` Pass 3 — Diff-Only Addendum Check)

```text
Please perform a short diff-only Track 01 (01_weft_skeleton) AUDIT 1 Pass 3 check on the Pass-3 addendum commit using docs/audit/HANDOFF_01_WEFT_SKELETON_AUDIT_1_PASS3.md, workspaces/01_weft_skeleton/splits/VAL_DEV_PREREGISTRATION.md, workspaces/01_weft_skeleton/splits/SPLIT_PROTOCOL.md, and the frozen runner workspaces/01_weft_skeleton/scripts/v06_val_dev_confirmatory.py (SHA256 d6a1a2682243f468bf157620d67f6c4371659996f42d2c6ce4d954d3beedb15f).
Verify resolution of the sole gating steer T01-S14 (a-e) plus [WORDING] residues T01-S15..S18, confirm all v01..v05 code/JSONs remain byte-identical to 6fe0f1a and VAL_DEV/VAULT_FINAL remain sealed, run verify_handoff_parity.py, and log your GO/NO-GO verdict for one-shot `v06_val_dev_confirmatory.py --confirm-audit1-go` in docs/audit/AUDIT_LOG.md.
```
