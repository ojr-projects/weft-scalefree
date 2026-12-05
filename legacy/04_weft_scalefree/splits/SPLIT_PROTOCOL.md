# Split, Data Seals & `VAL_DEV` Pre-Registration Protocol (`04_weft_scalefree` — `WEFT-ScaleFree`)

> **Provenance & Dated Amendments (`AUDIT 1` `T04-S9`, `T04-S12`):**
> - **2026-12-04 (`b0ab040`):** Initial Arm-1B (`Psph` vs `DC3000`/`BC`/`kp`) and HARPE DPR (`salt = "weft_scalefree_harpe_v1"`) salted-hash split rules committed alongside `v0.1` smoke results.
> - **2026-12-04 (`ddfe5ab`):** Wong 2018 5'SS MPSA (`salt = "weft_scalefree_wong2018_v1"`) salted-hash split rule committed alongside `v0.2` results.
> - **2026-12-04 (Pass-2 Amendment, `v0.4`):** Added exact raw input file SHA256 checksums, expected `DEV` row counts, partial-BED disclosure for Arm-1B, and the operational pre-registered `VAL_DEV` analysis plan (`§4`) prior to any `VAL_DEV` unsealing.
> - **2026-12-04 (Pass-3 Amendment, `T04-S14`–`T04-S19`):** Locked frozen confirmatory runner `scripts/run_v04_val_dev.py` (`SHA256: 7cb63c89b97fed9cf46ee3bf9987ba4b7234101700f16504b16c11a225161581`) and all 6 import SHA256s; specified exact Zenodo record `15165726` URL & MD5 for `DC3000WGA_Dorado.bed` and NCBI `GCF_000007805.1` URL for `DC3000.fna.gz`; amended `H1`–`H3` comparators per `T04-S15` (balanced Carlson in `H1`/`H2`, `ΔR²(M5 - M4) > 0` in `H3`, `H3` labelled method-agnostic, `smn1` power risk disclosed); fixed Arm-1B thinned count (`25,029`, `T04-S17`); added `T04-S18`/`T04-S19` calibration and arm-label disclosures.
> - `VAL_DEV` and `VAULT_FINAL` remain **physically and code-sealed** throughout `SANDBOX` and `AUDIT 1`. Every parser script enforces a **first-line vault exclusion guard**. Per O.J.R. directive, once `AUDIT 1` clears, Track 04 **HALTS** in `weft-hillclimb` with `VAL_DEV` still sealed for execution in the unified `04 + 01 + 06` flagship repository.

---

## 1. Dataset A — `weft-microbe` Arm 1B (`Dorado WGA` Unmethylated DNA Negative Control)
Inherits strain-level vault boundaries from `weft-microbe/KILL_REPORT.md`:
- **`DEV` (Open in `SANDBOX`):** *P. syringae* 1448A `Psph` (`NC_005773.3`, `+`-strand A-sites, thinned at $d_{\text{thin}} = 100\text{ bp}$, subsampled to `N = 15,000`).
  - **Partial-BED Disclosure (`T04-S10`, `T04-S17`):** The staged `DEV` file is the 112 MB partial download `scratch/04_weft_scalefree/arm1b/Psph_WGA_Dorado.bed.part` (covering `NC_005773.3:1..2,603,920`, ~44% of the chromosome, `25,029` thinned sites, `15,000` used).
  - `Psph_WGA_Dorado.bed.part` SHA256: `166cabd18369f00dba5aa7a8b92cd4b7fe1c7c363650c6e82f95d80ccaa93894`
  - `Psph.fna.gz` SHA256: `d29a8266d2ff393761afd48fb8f4bf599374b4f5dd86e37a7a8836427d8385e4`
- **`VAL_DEV` (SEALED):** *P. syringae* pv. *tomato* `DC3000` (`NC_004578.1`, 6,397,126 bp) — **not downloaded or opened in `SANDBOX` / `AUDIT 1`**. Exact upstream sources locked prior to unsealing (`T04-S14`):
  - `DC3000WGA_Dorado.bed`: Zenodo record `15165726`, URL `https://zenodo.org/api/records/15165726/files/DC3000WGA_Dorado.bed/content`, size `231,338,735` bytes, official Zenodo MD5 `dc3fe048bba8a98f27deade67a21e178`. (`run_v04_val_dev.py` verifies this exact MD5 and records the file's SHA256 before parsing a single row.)
  - `DC3000.fna.gz`: NCBI RefSeq `GCF_000007805.1_ASM780v1`, URL `https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/007/805/GCF_000007805.1_ASM780v1/GCF_000007805.1_ASM780v1_genomic.fna.gz`. (`run_v04_val_dev.py` records its SHA256 before parsing.)
- **`VAULT_FINAL` (SEALED):** `BC` and `kp` strains (`BCWT`, `BCWGA`, `kp_wgs`, `kp_wga`) — **not downloaded or opened**.
- **First-Line Parser Guard:** `DEV` scripts abort immediately if any input path or chromosome token matches `("DC3000", "BCWT", "BCWGA", "kp_wgs", "kp_wga", "NC_004578")`. In `run_v04_val_dev.py --split val_dev --confirm-audit1-go`, only `("DC3000", "NC_004578")` are relaxed while `("BCWT", "BCWGA", "kp_wgs", "kp_wga")` remain hard-aborted.

---

## 2. Dataset B — `HARPE DPR` (`+17..+35` Randomized Synthetic Promoters)
Read-only raw files at `/home/oliver/code/weft-audit/data/raw/harpe/`:
- `GSM4144994_DPR_cell_rep1.txt.gz` SHA256: `6e6c1cd8656f51d49c4cb26c379e09c0398472bb6f9379efd69ab60ca93bc02d`
- `GSM4144995_DPR_cell_rep2.txt.gz` SHA256: `5ec2c9358e31ff668cd04a6c53b829e0ee92eb601ff004bfd1811d977ec02964`
- **Deterministic Salted-Hash Split (`salt = "weft_scalefree_harpe_v1"` — independent of `weft-audit`'s `121,930` split):**
  `bucket = int(sha256(f"{salt}:{seq}".encode("utf-8")).hexdigest()[:8], 16) % 4`
  - **`DEV` (`bucket in {0, 1}`):** `N_dev = 213,416` paired rep1+rep2 sequences (`252,858` rep1 vault rows skipped).
  - **`VAL_DEV` (`bucket == 2`):** **SEALED** (`if bucket >= 2: continue` on line 1 of both rep1/rep2 loops).
  - **`VAULT_FINAL` (`bucket == 3`):** **SEALED** (`if bucket >= 2: continue`).

---

## 3. Dataset C — `Wong 2018` 5'SS MPSA (`psi_9nt.txt`, Bounded Saturated PSI $\in [0, 1]$)
Read-only raw file at `/home/oliver/data/weft_shared/wong2018_loci/psi_9nt.txt`:
- `psi_9nt.txt` SHA256: `c86059ef2d89179f04a604b5a730751c3f55fbb7e918c33593427245350f3984`
- **Deterministic Salted-Hash Split (`salt = "weft_scalefree_wong2018_v1"`):**
  `bucket = int(sha256(f"{salt}:{ss}".encode("utf-8")).hexdigest()[:8], 16) % 4`
  - **`DEV` (`bucket in {0, 1}`):** `16,397` vault rows skipped; canonical `GU` finite `DEV` counts: `brca2_9nt_GU = 8,093`, `smn1_9nt_GU = 7,827`, `ikbkap_9nt_GU = 8,066`.
  - **`VAL_DEV` (`bucket == 2`):** **SEALED** (`if bucket >= 2: continue` on line 1).
  - **`VAULT_FINAL` (`bucket == 3`):** **SEALED** (`if bucket >= 2: continue`).

---

## 4. Operational Pre-Registered `VAL_DEV` Replication Plan (`AUDIT 2`, `T04-S9`, `T04-S14`, `T04-S15`)
Executed **only once after `AUDIT 1` clears** via the frozen runner `scripts/run_v04_val_dev.py --split val_dev --confirm-audit1-go` (writing `results/v05_val_dev.json` with a no-overwrite guard; `VAULT_FINAL` remains strictly sealed). Per O.J.R. directive, Track 04 will **HALT** upon `AUDIT 1` GO without unsealing `VAL_DEV` in `weft-hillclimb`, reserving the one-shot `VAL_DEV` run for the unified `04 + 01 + 06` flagship repo.

### 4.1 Frozen Runner & Import SHA256 Lock (`T04-S14`)
- `scripts/run_v04_val_dev.py`: `7cb63c89b97fed9cf46ee3bf9987ba4b7234101700f16504b16c11a225161581`
- `scripts/scalefree_engine.py`: `54ec83a9da576b4df2f46ec7e45ccb84cb03af2bc41328804e35507594f96acd`
- `scripts/acm_cone.py`: `d7b1f4d948ffa0fc804966092c97d949a65d3d2d84eb49e00b8b8a0797254dbc`
- `scripts/acm_cone_3way.py`: `34e28bf32de126ee725c711c8e4d84a8c74320df8b1e1796521ba398de27c3c1`
- `scripts/run_v01_real_arm1b.py`: `1fdfd0e681290aa87f259b155001249f9dd63afd684821cb3a70882ea38bf94a`
- `scripts/run_v02_real_dev.py`: `089e45718212b73b38357f0ad98184abbc491bac13af60e731409317a9f8a3b7`
- `scripts/run_v04_real_dev.py`: `5f1352d47917bfaf7b526bddad31920c83f883d21d3149ba42291600b18aaaaf`

### 4.2 Pre-Registered Primary Endpoints (`H1`–`H4`, Amended per `T04-S15`)

| ID | Claim Scope | Dataset (`VAL_DEV`) | Primary Confirmatory Endpoint & Frozen Settings | Pre-Registered Success Criterion |
|---|---|---|---|---|
| **H1** | **WEFT-ScaleFree Tier-1 (`ACM-L2`)** | **HARPE DPR** (`bucket == 2`, raw score, zero `log()`) | Exact $4\times 4$ `ACM-L2(env)` (`B = 300`, `seed = 42`, `xi_seed = 777`, WEFT LD-balanced) across all 171 pairs, testing replication of frozen top-10 `DEV`-certified pairs `[[17,18],[18,19],[27,29],[29,30],[30,31],[26,27],[19,20],[34,35],[31,32],[32,33]]` vs. raw AND WEFT-balanced `Carlson_2x2`. | `>= 8/10` frozen top-10 pairs replicate at `ACM-L2(env) FWER <= 0.05`, AND total `ACM-L2(env)` hits `>` raw `Carlson_2x2` hits, AND total `ACM-L2(env)` hits `>` WEFT-balanced `Carlson_2x2` hits. |
| **H2** | **WEFT-ScaleFree Tier-1 (`ACM-L2`)** | **Wong 2018 `smn1_9nt_GU`** (`bucket == 2`) | Exact $4\times 4$ `ACM-L2(env)` (`B = 300`, `seed = 42`, `tag_seed` from `sha256("smn1_9nt_GU")`, WEFT LD-balanced) across all 21 pairs, testing replication of frozen 6 `DEV`-certified pairs `[[3,4],[-2,-1],[5,6],[-3,-1],[-3,3],[-3,-2]]` vs. raw AND WEFT-balanced `Carlson_2x2`. | `>= 3/6` frozen pairs replicate at `ACM-L2(env) FWER <= 0.05` (accounting for ~2× smaller `VAL_DEV` $N \approx 3,900$), AND total `ACM-L2(env)` hits `>=` raw `Carlson_2x2` hits, AND total `ACM-L2(env)` hits `>=` WEFT-balanced `Carlson_2x2` hits. |
| **H3** | **Method-Agnostic Positional Order-3 Signal** *(not WEFT-specific; `T04-S15.3`)* | **HARPE DPR & Wong `brca2_GU` / `smn1_GU`** (`bucket == 2`) | Within-`VAL_DEV` nested 5-fold CV (`seed = 42`, inner 3-fold ridge grid + monotone I-spline via frozen `run_nested_cv_harpe`/`run_nested_cv_wong`; `5` rand draws/fold on HARPE, `20` on Wong; HARPE M7 arm renamed `M7_O2_plus_infold_top5_score` per `T04-S19`), reporting mean ± fold SE on all contrasts. | `ΔR²(M3_all_O2 - M2_SIM_O1) > 0.05` on all 3 contexts, AND `ΔR²(M5_all_cand_O3 - M3_all_O2) > 0.01` on HARPE & `smn1_GU`, AND `ΔR²(M5_all_cand_O3 - M4_3mer_counts) > 0.0` on HARPE & `smn1_GU`. *(Recorded builder risk: `smn1` DEV `M5 - M3 = +0.0235 ± 0.0104`, so `H3` is underpowered on `smn1` at ~half `N`.)* |
| **H4** | **WEFT-ScaleFree Tier-1 (`ACM-L2`)** | **Arm-1B `DC3000WGA_Dorado`** (`VAL_DEV` strain `NC_004578.1`, 231 outer offsets, `N = 15,000`, `d_thin = 100`, `B = 250`, `seed = 1448`, zero `log()`) | Tier-1 `ACM-L2(env)` (WEFT LD-balanced) vs. oracle-fail `WEFT_ANOVA_raw`. | Oracle-fail `WEFT_ANOVA_raw >= 10/231` while Tier-1 **`ACM-L2(env) == 0/231`** (`FWER <= 0.05`). |

- **Decision Rule & Multiplicity Across `H1`–`H4`:** Single execution (`--split val_dev --confirm-audit1-go`), reporting every endpoint verbatim regardless of outcome. All 4 primary hypotheses (`H1`–`H4`) must pass for full `AUDIT 2` confirmation; secondary/diagnostic metrics (including HARPE plasmid-junction `+17/+35` vs. strictly interior `+18..+34` counts and `rep1 > 0 & rep2 > 0` sensitivity per `docs/CROSS_FEED_NOTES.md` §2) cannot rescue a failed primary.
- **Explicitly Exploratory (Non-Confirmatory on `VAL_DEV`):** HARPE 17-contiguous `ACM3_pair` (`plugin`-only on `DEV`), `ikbkap_9nt_GU` Order-3 `[-1,+3,+5]` (`9/64` interior-active cells on `63.5%` floor), HARPE `GE-WEFT` cap-scan pairs beyond the 35 absorbed pairs, and Arm-1B Tier-2 `GE-WEFT` hits.
- **Calibration Disclosures Carried Forward (`T04-S18`):**
  - Outside-site-pair null (`N = 20,000, R = 25`): `ACM2_env = 2/25 = 0.080` (CP95 `[0.010, 0.260]`) is **not certified at `R = 25`**, and the 3-way arm received the oracle nuisance pair list whereas HARPE uses data-selected `absorbed` pairs.
  - `Null3A`/`Null3B` `ACM3_pair` synthetic runs reused `mode="additive"` stats rather than `mode="pairwise"` (exploratory only, non-gating).
  - On `Null3A`, naive `phi1_GE3 = 0.12` is below `GE3_SD = 0.14` (while `OLS3 = 1.00` fails); on `Alt1`, `GE_SD_off = 0.10` (`5/50`); GMS-alone `B2 = 0.067` (not deployed alone; deployed Tier-1 uses `envelope`).
