# Unified Strict-Intersection Split & Vault Protocol (`splits/SPLIT_PROTOCOL.md`) — `weft-scalefree`

> **Governance Mode:** Two-Speed `SANDBOX` (`DEV` & synthetic only) $\to$ Builder-Submitted `CONFIRMATORY` (`AUDIT 1` on `DEV` $\to$ `AUDIT 2` single-shot `VAL_DEV` $\to$ `AUDIT 3` single-shot `VAULT_FINAL`).
> **Zero-Leakage Mandate (`AGENTS.md` §2.4):** All held-out vaults (`VAL_DEV` and `VAULT_FINAL`) remain **100% physically sealed** throughout `SANDBOX` and `AUDIT 1`. Every parser MUST enforce a **first-line vault exclusion guard** via `weft_scalefree.vault_guard` and pre-read `splits/VAL_DEV_OPENED.lock` / `splits/VAULT_FINAL_OPENED.lock` sentinels (`T01-S19`, `T04-S21`).
> **Legacy & Seal Traceability (`U-S3`):** Upstream split rules and `VAULT_FINAL` digests are inherited from [`legacy/PROVENANCE.md`](../legacy/PROVENANCE.md); sealed held-out files in `/home/oliver/data/weft_shared/` are **hashed for SHA256 verification, never parsed** during `SANDBOX` and `AUDIT 1` (see §2 disclosure `U-S3`).

---

## 1. Strict Set-Intersection Splits on Shared Datasets (`HARPE DPR` & `Wong 2018`)

Because upstream tracks `01_weft_skeleton` and `04_weft_scalefree` used independent salts on `HARPE DPR` and `Wong 2018`, unified splits are defined strictly by **set intersection** so that `VAL_DEV_unified` and `VAULT_FINAL_unified` contain **zero sequences ever touched on `DEV` by either upstream track**.

| Dataset | Upstream Definitions (`01` & `04`) | `DEV_unified` (`SANDBOX` Allowed) | `VAL_DEV_unified` (**SEALED**) | `VAULT_FINAL_unified` (**SEALED**) | First-Line `DEV` Parser Guard |
|---|---|---|---|---|---|
| **1. HARPE DPR** (`+17..+35` synthetic promoters, `GSM4144994` / `GSM4144995`) | **Track 01:** Manifests `harpe_dpr_cell_{dev,val_dev,vault_final}.tsv` (plus excluded `cal`).<br>**Track 04:** `b04(seq) = int(sha256("weft_scalefree_harpe_v1:" + seq.upper())[:8], 16) % 4` (`DEV`: `0,1`; `VAL_DEV`: `2`; `VF`: `3`). | `{seq : (seq in DEV_01) or (b04(seq) in {0, 1})}` (`= DEV_01 ∪ DEV_04`). **Requires opening ONLY `harpe_dpr_cell_dev.tsv` + raw `.txt.gz` during `SANDBOX`!** | `{seq : (seq in VAL_DEV_01) and (b04(seq) in {2, 3})}` (~50% of `VAL_DEV_01`, ~30,332 seqs; **100% doubly unseen**; `VF_01` manifest NOT opened during `AUDIT 2`!). | `{seq : (seq in VF_01) and (b04(seq) == 3)}` (`= VF_01 ∩ VF_04`, ~25% of `VF_01`, ~22,669 seqs; **100% doubly unseen**). | `if (seq not in dev_01_set) and (harpe_bucket_04(seq) >= 2): continue` |
| **2. `Wong 2018` 5'SS MPSA** (`psi_9nt.txt`, `32,768` 9-nt variants: `BRCA2`, `IKBKAP`, `SMN1`) | **Track 01:** `ss_dna = ss.strip().upper().replace("U", "T")`; `b01(ss) = int(sha256("weft_skeleton_wong2018_v1:" + ss_dna)[:8], 16) % 100` (`DEV`: `0..49`; `VAL_DEV`: `50..74`; `VF`: `75..99`).<br>**Track 04:** `ss_rna = ss.strip().upper().replace("T", "U")`; `b04(ss) = int(sha256("weft_scalefree_wong2018_v1:" + ss_rna)[:8], 16) % 4` (`DEV`: `0,1`; `VAL_DEV`: `2`; `VF`: `3`). | `(b01 < 50) or (b04 < 2)` (`= DEV_01 ∪ DEV_04`, ~75% of all rows). | `(b01 >= 50) and (b04 >= 2) and not ((b01 >= 75) and (b04 == 3))` (~18.75% of all rows; **100% doubly unseen** and strictly disjoint from `VAULT_FINAL_unified`). | `(b01 >= 75) and (b04 == 3)` (`= VF_01 ∩ VF_04`, ~6.25% of all rows; **100% doubly unseen**). | `if (b01 >= 50) and (b04 >= 2): continue` |

### Shared-Dataset Notes & Mandatory Guardrails
1. **HARPE Quarantine Partition:** Sequences in `(VF_01 ∩ {b04 == 2}) ∪ (cal_01 ∩ {b04 in {2, 3}})` are permanently quarantined out of both `VAL_DEV_unified` and `VAULT_FINAL_unified` so that `harpe_dpr_cell_vault_final.tsv` never needs to be opened during `AUDIT 2`.
2. **Legacy Subset Parity:** Inside `SANDBOX`, `vault_guard.py` also permits selecting strict subsets `legacy_01_dev` (`seq in dev_01_set` / `b01 < 50`) and `legacy_04_dev` (`b04 < 2`) exclusively for automated bit-exact parity verification against `legacy/`. Both are strict subsets of `DEV_unified`.
3. **Mandatory HARPE Junction Guard (`weft-audit` Steer 31):** Every HARPE DPR analysis MUST decompose detected pairs and triplets into **junction-touching (`+17` or `+35`)** vs. **strictly interior (`+18..+34`)** and report sensitivity on strictly positive mean-score (`score > 0`, i.e., `0.5 * (rep1 + rep2) > 0`) rows (`AGENTS.md` §2.5).

---

## 2. Exact 1-to-1 Inherited Splits on Non-Overlapping Datasets

| Dataset | Upstream Source | `DEV_unified` (`SANDBOX` Allowed) | `VAL_DEV_unified` (**SEALED**) | `VAULT_FINAL_unified` (**SEALED**) | First-Line `DEV` Parser Guard |
|---|---|---|---|---|---|
| **3. Arm-1B `Dorado WGA`** (Genomic LD Control) | `04_weft_scalefree` | *P. syringae* 1448A `Psph` (`NC_005773.3`, `+`-strand A-sites, `d_thin = 100 bp`, `N = 15,000` Track-04 baseline / up to `20,000` thinned sites unified `DEV` from `Psph_WGA_Dorado.bed.part`). | *P. syringae* `DC3000` (`NC_004578.1`, staged `/home/oliver/data/weft_shared/arm1b_val_dev/`: Zenodo `15165726` MD5 `dc3fe048bba8a98f27deade67a21e178` / SHA256 `53da97af...` + NCBI `GCF_000007805.1` SHA256 `7b1cdd4e...`, **byte-downloaded & hashed only, never parsed**). | `BC` & `kp` strains (`BCWT`, `BCWGA`, `kp_wgs`, `kp_wga`). | `assert_arm1b_allowed(token, "dev")` — aborts on `DC3000`, `NC_004578`, `BCWT`, `BCWGA`, `kp_wgs`, `kp_wga`. |
| **4. PCAWG `APOBEC3A`** (`SBS2` & `SBS13` + `null/`) | `01_weft_skeleton` | `discovery/` & `null/` odd autosomes (`chr1,3,5,7,9,11,13,15,17,19,21`). | `discovery/` & `null/` even autosomes + `chrX` (`chr2,4,...,22,chrX`). | `/home/oliver/data/weft_shared/pcawg/cohorts/validation/` (`SBS2.tsv.gz`, `SBS13.tsv.gz`). | `if chrom not in PCAWG_DEV_CHROMS: continue` (never open `validation/`). |
| **5. Phillips `CR9114`** ($2^{16} = 65{,}536$) | `06_weft_protdd` | `bucket in {0, 1}` with `sha256("weft_protdd_cr9114_v1:" + geno16)[:8] % 4`. | `bucket == 2` (~25%, ~16,384 variants). | `bucket == 3` (~25%, ~16,384 variants). | `if cr9114_bucket(geno) >= 2: continue` |
| **6. Moulana `Omicron BA.1 RBD`** ($2^{15} = 32{,}768$) | `06_weft_protdd` | `bucket in {0, 1}` with `sha256("weft_protdd_omicron_rbd_v1:" + geno15)[:8] % 4`. | `bucket == 2` (~25%, ~8,192 variants). | `bucket == 3` (~25%, ~8,192 variants). | `if omicron_bucket(geno) >= 2: continue` |
| **7. Makowski / Smith `Emibetuzumab PSERM`** ($6^8$) | `06_weft_protdd` | `bucket in {0, 1}` with `sha256("weft_protdd_emi_v1:" + vh115)[:8] % 4` (reconstructing 115-aa VH from `cdr8` via canonical WT backbone). | `bucket == 2` (~25%). | `bucket == 3` (~25%). | `if emibetuzumab_bucket(vh115) >= 2: continue` |

### Inherited Dataset Disclosures & Scope Boundaries
1. **Arm-1B Partial-BED Disclosure (`T04-S10`, `T04-S17`):** `Psph_WGA_Dorado.bed.part` is a 112 MB partial chromosome prefix (`NC_005773.3:1..2,603,920`, ~44% of chromosome, `25,029` thinned sites; `15,000` subsampled Track-04 baseline, up to `20,000` thinned sites unified `DEV`).
2. **PCAWG `APOBEC3A` Disclosures (`T01-S1`, `T01-S9`, `T01-S14e`, `T01-S18`, `U-S4`):** `chrY` is unassigned; `VAL_DEV` includes hemizygous `chrX`; odd/even chromosome splitting shares cancer donors across splits; upstream control matching is `chromosome x trinucleotide` only; `cohorts/null/SBS{2,13}_ctrl_null.tsv.gz` is control-vs-control pseudo-label calibration (validates Type I statistical calibration only, cannot detect case-control confounding); triad `(2, 3, 4)` is explicitly labelled `Track-03-informed` secondary. **Dated Pre-Fixation Record (`U-S4`):** `legacy/01_weft_skeleton/splits/SPLIT_PROTOCOL.md` and the initial APOBEC3A `DEV` run were created `2026-12-04 11:11–11:36 UTC`, prior to `03_weft_repair` accessing `cohorts/validation/` (`2026-12-04 19:21–20:03 UTC`).
3. **`VAULT_FINAL` Byte-Hash Disclosure (`U-S3`):** During `SANDBOX` (`2026-12-06T15:18:13Z–15:18:21Z`), clean-context review subagent `4e726146` ran `sha256sum -c splits/SHA256SUMS`, byte-hashing `/home/oliver/data/weft_shared/pcawg/cohorts/validation/SBS{2,13}.tsv.gz` without decompressing or parsing any row (matching `validation/SBS2.tsv.gz` `atime = 15:18:21 UTC`). All held-out files are strictly **hashed for SHA256 verification, never parsed**.
4. **Excluded Targets & Rep-1 Disclosure (`U-S10`):** `GENCODE v46` 5'SS (`T01-S5` Berkson selection) and `Rfam` tRNA/SAM-I (`T01-S9/S10` alignment provenance) are excluded from the confirmatory funnel. `Emibetuzumab PSERM` (`F7`) evaluates **Rep 2 only** (`Ag1_P` vs `Ova_P`); Rep 1 contains severe clonal jackpot outliers (`T06-S35`) and is excluded by protocol.
5. **Strictly Fenced `[EXPLORATORY — NOT FWER-CALIBRATED]` Modules:** `exploratory_matched_fisher_dd` and `Omicron` mAb epitope MWU rankings (`exploratory_epitope_rank_concentration`) carry mandatory non-confirmatory tags (`T06-S60`) and are excluded from confirmatory claims.

---

## 3. Pre-Read Lock Sentinels & Runtime Enforcement (`T01-S19`, `T04-S21`, `T04-S22`)

1. Any `VAL_DEV` or `VAULT_FINAL` confirmatory execution MUST pass all pre-lock integrity checks (`assert_no_data_env_overrides`, staged input & `DC3000` MD5/SHA256 verification, `verify_compiled_cache_integrity(force_rebuild=True)`) and invoke `vault_guard.acquire_vault_unseal_lock(...)` **before reading row 1** of any held-out file (`U-S1`, `U-S11`).
2. `acquire_vault_unseal_lock` enforces:
   - explicit CLI authorization (`--confirm-audit1-go` for `VAL_DEV`, `--confirm-audit2-go` for `VAULT_FINAL`);
   - clean tracked git tree (`enforce_clean_tree`) across `src/weft_scalefree`, `scripts`, and `splits`;
   - exact runtime SHA256 match of the frozen runner and all imported `src/weft_scalefree` modules (`verify_runtime_hashes`);
   - refusal of `WEFT_*` data-path override env vars (`assert_no_data_env_overrides`) and atomic `O_CREAT | O_EXCL` creation + `os.fsync` of `splits/VAL_DEV_OPENED.lock` (or `splits/VAULT_FINAL_OPENED.lock`) recording `opened_utc`, `git_head`, `runner_sha256`, `import_sha256`, and `thread_env` (so repeat executions fail immediately with `VaultAlreadyOpenedError`).

---

## 4. Locked Input SHA256 Checksums (Sealed Vaults Hashed for SHA256 Verification Only, Never Parsed)

| Dataset | File Path | Vault Role | SHA256 |
|---|---|---|---|
| HARPE DPR | `/home/oliver/code/weft-audit/splits/manifests/habitat3_harpe/harpe_dpr_cell_dev.tsv` | Track 01 `DEV` manifest | `d7e72bdd0606377440a222b6ff34937ae47fe00786da1cab37a42cb9816ded33` |
| HARPE DPR | `/home/oliver/code/weft-audit/splits/manifests/habitat3_harpe/harpe_dpr_cell_val_dev.tsv` | Track 01 `VAL_DEV` (**SEALED**) | `6f820cd5e06d8f956559afd87ec9ced68a20e76b2e9ca064f90caaa8e176d9d6` |
| HARPE DPR | `/home/oliver/code/weft-audit/splits/manifests/habitat3_harpe/harpe_dpr_cell_vault_final.tsv` | Track 01 `VAULT_FINAL` (**SEALED**) | `bae8c23c3631e6fd8b354e1b235bea1ed5d433df860b7cd580de7d999219962e` |
| HARPE DPR | `/home/oliver/code/weft-audit/data/raw/harpe/GSM4144994_DPR_cell_rep1.txt.gz` | Raw rep1 | `6e6c1cd8656f51d49c4cb26c379e09c0398472bb6f9379efd69ab60ca93bc02d` |
| HARPE DPR | `/home/oliver/code/weft-audit/data/raw/harpe/GSM4144995_DPR_cell_rep2.txt.gz` | Raw rep2 | `5ec2c9358e31ff668cd04a6c53b829e0ee92eb601ff004bfd1811d977ec02964` |
| Wong 2018 | `/home/oliver/data/weft_shared/wong2018_loci/psi_9nt.txt` | Raw MPSA (`DEV`+sealed vaults) | `c86059ef2d89179f04a604b5a730751c3f55fbb7e918c33593427245350f3984` |
| Arm-1B `DEV` | `/home/oliver/code/weft-hillclimb/scratch/04_weft_scalefree/arm1b/Psph_WGA_Dorado.bed.part` | `DEV` partial BED | `166cabd18369f00dba5aa7a8b92cd4b7fe1c7c363650c6e82f95d80ccaa93894` |
| Arm-1B `DEV` | `/home/oliver/code/weft-hillclimb/scratch/04_weft_scalefree/arm1b/Psph.fna.gz` | `DEV` reference | `d29a8266d2ff393761afd48fb8f4bf599374b4f5dd86e37a7a8836427d8385e4` |
| Arm-1B `VAL_DEV` | `/home/oliver/data/weft_shared/arm1b_val_dev/DC3000WGA_Dorado.bed` | `VAL_DEV` BED (**SEALED**, MD5 `dc3fe048bba8a98f27deade67a21e178`) | `53da97af8b9f7df79e725663a12096f526c2ea2c9e86512b245f2f95216fb530` |
| Arm-1B `VAL_DEV` | `/home/oliver/data/weft_shared/arm1b_val_dev/DC3000.fna.gz` | `VAL_DEV` reference (**SEALED**) | `7b1cdd4e8fd294265fd5239e1e1e149a762701cd43bd35a9687258385320400c` |
| PCAWG `APOBEC3A` | `/home/oliver/data/weft_shared/pcawg/cohorts/discovery/SBS2.tsv.gz` | `DEV` (odd) + `VAL_DEV` (even+X, **SEALED**) | `765ba9ed3151288ed8a6777ef07b274f5802553e0650970dc7d39be431439975` |
| PCAWG `APOBEC3A` | `/home/oliver/data/weft_shared/pcawg/cohorts/discovery/SBS13.tsv.gz` | `DEV` (odd) + `VAL_DEV` (even+X, **SEALED**) | `cd05cd39e86c89f587c33a61ddb7ecaae7e59c4e1422265dff61d3a74c8f267e` |
| PCAWG `APOBEC3A` | `/home/oliver/data/weft_shared/pcawg/cohorts/null/SBS2_ctrl_null.tsv.gz` | Control-vs-control null (`DEV` odd) | `3eba2bfd92456c62214ba23913b687740f3aaf5b4a6ce1d8ee1e754254dc2a1b` |
| PCAWG `APOBEC3A` | `/home/oliver/data/weft_shared/pcawg/cohorts/null/SBS13_ctrl_null.tsv.gz` | Control-vs-control null (`DEV` odd) | `b1b218e04cd83fe6fa19b61148cc9a5833dc16ddbb0d20cc65fe404cd4ce5fc9` |
| PCAWG `APOBEC3A` | `/home/oliver/data/weft_shared/pcawg/cohorts/validation/SBS2.tsv.gz` | `VAULT_FINAL` (**SEALED**) | `8183cf369e930446888436d56c0e827522ae30e85f54f01dba5693a0bf97e06c` |
| PCAWG `APOBEC3A` | `/home/oliver/data/weft_shared/pcawg/cohorts/validation/SBS13.tsv.gz` | `VAULT_FINAL` (**SEALED**) | `5249b64bf191dd986a681198adcd6591db32c924066ec816505e5b010a444fe64` |
| `CR9114` / `Omicron` / `PSERM` | `splits/SHA256SUMS_PROTDD.txt` (33 files under `protdd_data/`) | `DEV`+`VAL_DEV`+`VAULT_FINAL` by genotype/VH hash | `33/33` exact matches inherited from `legacy/06_weft_protdd/splits/SHA256SUMS` |
