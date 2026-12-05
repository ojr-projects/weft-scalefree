# `AUDIT 1` Pass 3 Handoff (Diff-Only) — Track `04_weft_scalefree` (`WEFT-ScaleFree`)

- **Submitted By:** Gemini Neon (Implementer, Chat 5)
- **Target Auditor:** Claude Fable (Read-Only Deep Statistical & Scientific Auditor)
- **Prior Audited Commit:** `8bdc80f` (`AUDIT 1` Pass 2: all Pass-1 science steers `T04-S1`–`S8`, `S10`–`S13` **RESOLVED**, Vault Seal **PASS**, bit-identical auditor reproduction; gated solely by protocol/engineering blockers `T04-S14` and `T04-S15`).
- **Diff Scope (Byte-Identity Preserved):** All audited `v0.4` engine scripts (`scalefree_engine.py`, `acm_cone.py`, `acm_cone_3way.py`, `run_v01_real_arm1b.py`, `run_v02_real_dev.py`, `run_v04_real_dev.py`) and DEV result JSONs (`v04_synthetic_audit.json`, `v04_real_dev_climb.json`) are **byte-identical** to `8bdc80f`. Only 6 Track 04 files are added/edited:
  1. `workspaces/04_weft_scalefree/scripts/run_v04_val_dev.py` *(NEW — frozen confirmatory `VAL_DEV` runner, SHA256 `7cb63c89b97fed9cf46ee3bf9987ba4b7234101700f16504b16c11a225161581`)*
  2. `workspaces/04_weft_scalefree/results/v04_val_dev_dryrun.json` *(NEW — `--split dev` dry-run output, exact parity with `v04_real_dev_climb.json`)*
  3. `workspaces/04_weft_scalefree/splits/SPLIT_PROTOCOL.md` *(amended §1 & §4 for `T04-S14`, `T04-S15`, `T04-S17`, `T04-S18`, `T04-S19`)*
  4. `workspaces/04_weft_scalefree/scripts/verify_audit1_pass2_parity.py` *(upgraded to scenario-scoped regex + exact dry-run & script-SHA parity per `T04-S17`)*
  5. `workspaces/04_weft_scalefree/STATUS.md` & `workspaces/04_weft_scalefree/LAB_NOTEBOOK.md` *(Entry 005 appended)*
  6. `docs/audit/HANDOFF_04_WEFT_SCALEFREE_AUDIT_1_PASS3.md` *(this handoff)*
- **HALT-Before-`VAL_DEV` Directive (O.J.R.):** Upon `AUDIT 1` Pass-3 `GO`, Track 04 will **HALT immediately** in `weft-hillclimb` without unsealing `VAL_DEV` (`VAL_DEV` and `VAULT_FINAL` remain sealed here; one-shot `VAL_DEV` execution is deferred to the unified `04 + 01 + 06` flagship repository).

---

## 1. Pass-2 Steer Resolution Ledger (`T04-S14`–`T04-S20`)

| Steer | Tag | Resolution & Verification |
|---|---|---|
| **T04-S14** | `[BLOCKING]` | Committed frozen runner `scripts/run_v04_val_dev.py` (`SHA256: 7cb63c89b97fed9cf46ee3bf9987ba4b7234101700f16504b16c11a225161581`) + locked all 7 script SHA256s in `SPLIT_PROTOCOL.md` §4.1. First-line `bucket == 3` (`VAULT_FINAL`) exclusion; `--split val_dev` selects `bucket == 2` only behind `--confirm-audit1-go` + no-overwrite guard on `v05_val_dev.json` (verified aborts `SEALED` before I/O). Arm-1B guard relaxes only `DC3000`/`NC_004578` on `--split val_dev`, keeps `BCWT`/`BCWGA`/`kp_wgs`/`kp_wga` hard-aborted, locks exact Zenodo record `15165726` URL & MD5 (`dc3fe048bba8a98f27deade67a21e178`) + NCBI `GCF_000007805.1` URL, and hashes before parsing. `--split dev` dry-run committed at `results/v04_val_dev_dryrun.json` (`all_primary_pass = True`), bit-identical to `v04_real_dev_climb.json` across `H1`–`H4`. |
| **T04-S15** | `[BLOCKING]` | Amended `SPLIT_PROTOCOL.md` §4.2 and `run_v04_val_dev.py`: (1) added `ΔR²(M5 - M4) > 0` on HARPE & `smn1_GU` to `H3`, stated `H3` is a within-`VAL_DEV` nested refit using frozen seed `42` and grids, reported fold SE, and recorded the `smn1` underpowering risk at half `N`; (2) required `ACM-L2(env)` to beat BOTH raw AND WEFT-balanced `Carlson_2x2` in `H1` (`>`) and `H2` (`>=`); (3) explicitly labelled `H3` as **method-agnostic positional Order-3 signal** (not WEFT-specific). |
| **T04-S16** | `[WORDING]` | `run_v04_val_dev.py` records `git_head`, `workspace_dirty`, `git_status_porcelain`, `script_sha256`, and `import_sha256` in `provenance`. Historical `v04_*.json` files remain byte-identical to `8bdc80f` and are no longer described as clean-commit provenance. |
| **T04-S17** | `[WORDING]` | Fixed Arm-1B thinned count `23,647` → `25,029` in `SPLIT_PROTOCOL.md` §1. Upgraded `scripts/verify_audit1_pass2_parity.py` to parse scenario-scoped `key = value` regexes across all boundaries, all 10 nulls + 3 alts, 3-way gate, real-data DEV, `v04_val_dev_dryrun.json` exact parity, all 7 script SHA256s, and `SPLIT_PROTOCOL.md` counts (rejecting stale `23,647`). |
| **T04-S18** | `[WORDING]` | Explicit disclosures added in `SPLIT_PROTOCOL.md` §4 and §2A below: outside-site-pair null (`2/25 = 0.080`) is **not certified at `R = 25`** and used oracle nuisance pairs vs. HARPE data-selected `absorbed` pairs; `Null3A`/`Null3B` `ACM3_pair` reused `mode="additive"` stats (exploratory); `Null3A` naive `phi1_GE3 = 0.12 < GE3_SD = 0.14` (`OLS3 = 1.00`); `Alt1 GE_SD_off = 0.10`; GMS-alone `B2 = 0.067` (not deployed alone). |
| **T04-S19** | `[WORDING]` | Renamed HARPE `M7` arm to `M7_O2_plus_infold_top5_score` in `run_v04_val_dev.py` and `SPLIT_PROTOCOL.md` §4.2 (Wong `M7` uses GE-WEFT-3way). |
| **T04-S20** | `[WORDING]` | Governance bookkeeping in root `AUDIT_STATE.md` (recording O.J.R.'s three scoped waivers `S2`/`S3`/`S5` and Track 04 status) is outside Track 04's exclusive write workspace (`AGENTS.md` §1) and flagged for O.J.R. |

---

## 2. Complete Verified Ledger (Checked by `scripts/verify_audit1_pass2_parity.py`)

### 2A. Synthetic Gate (`results/v04_synthetic_audit.json`, byte-identical to `8bdc80f`)
- **Deployed Fresh-Seed Boundaries (`seed = 20260401`):**
  - `B1_flat_apex`: `plugin = 0.013, gms = 0.027, env = 0.007`
  - `B2_row_cliff_flat_col`: `plugin = 0.033, gms = 0.067, env = 0.027` *(GMS-alone `0.067` disclosed; not deployed alone)*
  - `B3_equal_grid_ties`: `plugin = 0.000, gms = 0.033, env = 0.000`
  - `B4_70pct_dead_floor`: `plugin = 0.094, gms = 0.042, env = 0.038`
  - `B4_3way` (80% floor, `R = 200`): `plugin = 0.065, env = 0.030`
  - `outside_site_pair_null` (`N = 20,000, R = 25`; **not certified at `R = 25`**, oracle nuisance pair list): `ACM2_env = 0.080, ACM3_pair_env = 0.000`
- **All 10 Two-Way Nulls (`R = 100` each; Tier-1 `ACM_env = 0/100` on all 10, CP95 `[0.000, 0.036]`):**
  - `N01_exp3z`: `ACM_env = 0.00, GE_SD = 0.04, Unified_SD = 0.01, WEFT_ANOVA = 1.00`
  - `N02_relu_cube`: `ACM_env = 0.00, GE_SD = 0.10, Unified_SD = 0.05, WEFT_ANOVA = 1.00`
  - `N03_sigmoid`: `ACM_env = 0.00, GE_SD = 0.06, Unified_SD = 0.04, WEFT_ANOVA = 1.00`
  - `N04_hill6`: `ACM_env = 0.00, GE_SD = 0.13, Unified_SD = 0.09, WEFT_ANOVA = 0.56`
  - `N05_hard_clip`: `ACM_env = 0.00, GE_SD = 0.08, Unified_SD = 0.06, WEFT_ANOVA = 0.23`
  - `N06_binom_probit`: `ACM_env = 0.00, GE_SD = 0.07, Unified_SD = 0.05, WEFT_ANOVA = 0.60`
  - `N07_mult_lognorm`: `ACM_env = 0.00, GE_SD = 0.08, Unified_SD = 0.06, WEFT_ANOVA = 1.00`
  - `N08_staircase`: `ACM_env = 0.00, GE_SD = 0.04, Unified_SD = 0.01, WEFT_ANOVA = 0.30`
  - `N09_boxcox_neg05`: `ACM_env = 0.00, GE_SD = 0.08, Unified_SD = 0.02, WEFT_ANOVA = 0.98`
  - `N10_emp_cdf_strong_LD`: `ACM_env = 0.00, GE_SD = 0.02, Unified_SD = 0.00, WEFT_ANOVA = 1.00`
- **Two-Way Alternatives (`R = 50` each):**
  - `Alt1_crossover_WC`: `ACM_env_pow = 1.00, GE_SD_pow = 1.00, GE_SD_off = 0.10`
  - `Alt2_noncrossover_DC`: `Carlson_pow = 0.00, ACM_env_pow = 1.00, GE_SD_off = 0.12`
  - `Alt3_order_preserving_bilinear`: `ACM_env_pow = 0.00, GE_SD_pow = 1.00, GE_SD_off = 0.06`
- **Three-Way Gate (`R = 50` each; `ACM3_pair` exploratory, reused `mode="additive"` stats on `Null3A`/`Null3B`):**
  - `Null3A_pure_add_sigmoid_floor`: `OLS3 = 1.00, phi1_GE3 = 0.12, GE3_SD = 0.14, ACM3_pair_env = 0.00`
  - `Null3B_strong_order2_leakage`: `OLS3 = 1.00, phi1_GE3 = 1.00, GE3_SD = 0.18, ACM3_pair_env = 0.00`
  - `Alt3A_nonremovable_xor_triad`: `ACM3_pair_env = 1.00, GE3_SD = 1.00, GE3_SD_off = 0.16`
  - `Alt3B_order_preserving_triad`: `ACM3_pair_env = 0.26, GE3_SD = 1.00, GE3_SD_off = 0.12`

### 2B. Frozen Runner DEV Dry-Run (`results/v04_val_dev_dryrun.json`, exact parity with `v04_real_dev_climb.json`)
- `H1_harpe_order2` (`N = 213,416`, `h1_pass = True`): `rep = 10/10, ACM_env = 49, Carl_raw/bal = 35/41, interior = 43/49` *(secondary diagnostic: `6/49` touch `+17`/`+35`, `8/10` top-10 interior; restricting to `155,395` nonzero-both-reps rows retains `44` `ACM-L2(env)` hits, `39/44` strictly interior)*.
- `H2_wong_smn1_order2` (`N = 7,827`, `h2_pass = True`): `rep = 6/6, ACM_env = 6, Carl_raw/bal = 1/5`.
- `H3_method_agnostic_order3_cv` (`h3_pass = True`, all 3 subchecks pass; HARPE `M7` renamed `M7_O2_plus_infold_top5_score`):
  - `H3_harpe_dpr`: `M3-M2 = +0.11043 ± 0.00135, M5-M3 = +0.02413 ± 0.00153, M5-M4 = +0.01318`
  - `H3_wong_brca2`: `M3-M2 = +0.10030 ± 0.00811, M5-M3 = +0.02252 ± 0.00988, M5-M4 = +0.01534`
  - `H3_wong_smn1`: `M3-M2 = +0.12160 ± 0.00843, M5-M3 = +0.02349 ± 0.01042, M5-M4 = +0.01352`
- `H4_arm1b_zeroing` (`Psph_WGA_Dorado.bed.part`, `N = 15,000`, `h4_pass = True`): `thinned = 25029, ANOVA = 63/231, ACM_env = 0/231`.

---

## 3. Copy-Paste Prompt for Claude Fable (`AUDIT 1` Pass 3 — Diff-Only)

> Please perform a short diff-only **`AUDIT 1` Pass 3** check of Track `04_weft_scalefree` against Pass-2 commit `8bdc80f`, starting from `docs/audit/HANDOFF_04_WEFT_SCALEFREE_AUDIT_1_PASS3.md`. Verify: (1) all audited `v0.4` engine scripts and `v04_*.json` files are byte-identical to `8bdc80f`, (2) `T04-S14` (`scripts/run_v04_val_dev.py` vault/one-shot guards, Zenodo `DC3000WGA_Dorado.bed` MD5/URL lock, SHA256 lock, and `--split dev` dry-run reproduction `results/v04_val_dev_dryrun.json`), (3) `T04-S15` (`SPLIT_PROTOCOL.md` §4 comparator amendments), and (4) `T04-S16`–`T04-S19` wording fixes and upgraded `scripts/verify_audit1_pass2_parity.py`. Append your verdict to `docs/audit/AUDIT_LOG.md` (read-only on repo code/data). Note: per O.J.R., once Track 04 clears `AUDIT 1`, it will HALT here with `VAL_DEV` still sealed for the merged flagship repo.
