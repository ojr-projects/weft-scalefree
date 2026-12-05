# SHA256-Locked Split Protocol (`SPLIT_PROTOCOL.md`) — Track 01 (`01_weft_skeleton`)

> **Initial Draft Created:** 2026-12-04 11:11:12 UTC; updated at 11:36:46 UTC with `DEV` QC counts and first committed at `d785243` alongside `v0.3` results (see §4 Provenance & Limitations below).
> **Governance:** Two-Speed `SANDBOX` (`DEV` only) $\to$ Builder-Submitted `CONFIRMATORY` (`AUDIT 1` on `DEV` $\to$ `AUDIT 2` on `VAL_DEV` $\to$ `AUDIT 3` single-shot unseal of `VAULT_FINAL`).
> **Hard Vault Rule (`AGENTS.md` §2.6):** During `SANDBOX`, **ONLY `DEV`** may be parsed or measured. Every parser script MUST place the `DEV`-only exclusion guard as its **very first filter statement** inside the read loop and MUST NEVER parse or measure `VAL_DEV` or `VAULT_FINAL` records.

---

## 1. Per-Target Disjoint Split Definitions

| Target | Dataset | `DEV` (`SANDBOX` Allowed) | `VAL_DEV` (**SEALED**) | `VAULT_FINAL` (**SEALED**) | First-Line Parser Guard |
|---|---|---|---|---|---|
| **1. HARPE DPR** | Randomized `+17..+35` synthetic promoters (`GSM4144994` / `GSM4144995`) | Exact upstream `weft-audit` manifest `harpe_dpr_cell_dev.tsv` (`N = 121,930` seqs; upstream `cal` split excluded) | `harpe_dpr_cell_val_dev.tsv` (`N = 60,664`) — **UNPARSED** | `harpe_dpr_cell_vault_final.tsv` (`N = 90,676`) — **UNPARSED** | `if seq not in dev_seq_set: continue` |
| **2A. Human 5'SS** | `GENCODE v46` canonical `hg38` protein-coding introns (`[-3..+6]` + flanks) *(Exploratory / descriptive `DEV` illustration only)* | Odd autosomes: `chr1,3,5,7,9,11,13,15,17,19,21` (~50%) | Even autosomes A: `chr2,4,6,8,10,12` (~25%) | Even autosomes B + sex: `chr14,16,18,20,22,chrX,chrY` (~25%) | `if chrom not in DEV_CHROMS: continue` |
| **2B. `Wong 2018` MPSA** | `psi_9nt.txt` (`32,768` 9-nt 5'SS variants in `BRCA2`, `IKBKAP`, `SMN1`) | `sha256("weft_skeleton_wong2018_v1:" + ss_dna)[:8] % 100 < 50` (normalized `U->T`, ~50%, `16,209` finite; `8,074` canonical GT) | Bucket `50..74` (25%) | Bucket `75..99` (25%) | `if bucket >= 50: continue` |
| **3. APOBEC3A Hairpins** | `PCAWG` `SBS2.tsv.gz` & `SBS13.tsv.gz` (`30`-nt anchored windows, `y in {0,1}`) | `discovery/` odd autosomes (`chr1,3,5,7,9,11,13,15,17,19,21`, ~50% of `discovery/`; `chrY` unassigned) | `discovery/` even autosomes + `chrX` | `~/data/weft_shared/pcawg/cohorts/validation/` — **UNPARSED** *(read once 11:10:45 for SHA256 hashing only)* | `if chrom not in DEV_CHROMS: continue` |
| **4. Stretch: Rfam Base Triples** | `RF00005` (tRNA, `954` seqs) & `RF00162` (SAM-I riboswitch, `457` unique seqs interleaved across 914 lines) *(Exploratory only)* | `sha256("weft_skeleton_rfam_v1:" + seq_id)[:8] % 100 < 60` (60%: `600` tRNA, `267` SAM-I) | Bucket `60..79` (20%) | Bucket `80..99` (20%) | `if bucket >= 60: continue` |

---

## 2. Locked Input & Manifest SHA256 Checksums

| File Path | Role | SHA256 |
|---|---|---|
| `/home/oliver/code/weft-audit/splits/manifests/habitat3_harpe/harpe_dpr_cell_dev.tsv` | Target 1 `DEV` manifest | `d7e72bdd0606377440a222b6ff34937ae47fe00786da1cab37a42cb9816ded33` |
| `/home/oliver/code/weft-audit/splits/manifests/habitat3_harpe/harpe_dpr_cell_val_dev.tsv` | Target 1 `VAL_DEV` (**SEALED**) | `6f820cd5e06d8f956559afd87ec9ced68a20e76b2e9ca064f90caaa8e176d9d6` |
| `/home/oliver/code/weft-audit/splits/manifests/habitat3_harpe/harpe_dpr_cell_vault_final.tsv` | Target 1 `VAULT_FINAL` (**SEALED**) | `bae8c23c3631e6fd8b354e1b235bea1ed5d433df860b7cd580de7d999219962e` |
| `/home/oliver/code/weft-audit/data/raw/harpe/GSM4144994_DPR_cell_rep1.txt.gz` | Target 1 raw rep1 | `6e6c1cd8656f51d49c4cb26c379e09c0398472bb6f9379efd69ab60ca93bc02d` |
| `/home/oliver/code/weft-audit/data/raw/harpe/GSM4144995_DPR_cell_rep2.txt.gz` | Target 1 raw rep2 | `5ec2c9358e31ff668cd04a6c53b829e0ee92eb601ff004bfd1811d977ec02964` |
| `/home/oliver/code/WEFT/data/gencode/gencode.v46.basic.annotation.gtf.gz` | Target 2A GTF | `d620d548ad23dad6c2d67486b7679d12f00f02f66dd5787183d8e6678dceb9b4` |
| `/home/oliver/data/weft_shared/wong2018_loci/psi_9nt.txt` | Target 2B `Wong 2018` MPSA | `c86059ef2d89179f04a604b5a730751c3f55fbb7e918c33593427245350f3984` |
| `/home/oliver/data/weft_shared/pcawg/cohorts/discovery/SBS2.tsv.gz` | Target 3 `SBS2` (`DEV`+`VAL_DEV` split by chrom) | `765ba9ed3151288ed8a6777ef07b274f5802553e0650970dc7d39be431439975` |
| `/home/oliver/data/weft_shared/pcawg/cohorts/discovery/SBS13.tsv.gz` | Target 3 `SBS13` (`DEV`+`VAL_DEV` split by chrom) | `cd05cd39e86c89f587c33a61ddb7ecaae7e59c4e1422265dff61d3a74c8f267e` |
| `/home/oliver/data/weft_shared/pcawg/cohorts/null/SBS2_ctrl_null.tsv.gz` | Target 3 `SBS2` control-vs-control pseudo-label calibration (`DEV`+`VAL_DEV` by chrom; locked per `T01-S14e`) | `3eba2bfd92456c62214ba23913b687740f3aaf5b4a6ce1d8ee1e754254dc2a1b` |
| `/home/oliver/data/weft_shared/pcawg/cohorts/null/SBS13_ctrl_null.tsv.gz` | Target 3 `SBS13` control-vs-control pseudo-label calibration (`DEV`+`VAL_DEV` by chrom; locked per `T01-S14e`) | `b1b218e04cd83fe6fa19b61148cc9a5833dc16ddbb0d20cc65fe404cd4ce5fc9` |
| `/home/oliver/data/weft_shared/pcawg/cohorts/validation/SBS2.tsv.gz` | Target 3 `VAULT_FINAL` (**SEALED**) | `8183cf369e930446888436d56c0e827522ae30e85f54f01dba5693a0bf97e06c` |
| `/home/oliver/data/weft_shared/pcawg/cohorts/validation/SBS13.tsv.gz` | Target 3 `VAULT_FINAL` (**SEALED**) | `5249b64bf191dd986a681198adcd6591db32c924066ec816505e5b010a444fe64` |
| `scratch/01_weft_skeleton/rfam/RF00005.sto` | Target 4 Rfam tRNA seed (`954` seqs) | `d1a66517066e6d4fbad3bd382934406df3018ff9bdaf72f22732f4c9740c9505` |
| `scratch/01_weft_skeleton/rfam/RF00162.sto` | Target 4 Rfam SAM-I seed (`914` seqs) | `5e11139e9d0befb1b4529a9d113fc9fedff8fc85eb93145c5059c73799f21535` |

---

## 3. Verification Checksum of This Protocol
- Sealed splits (`VAL_DEV` and `VAULT_FINAL`) remain untouched until `AUDIT 1` and `AUDIT 2` clear respectively.
- Any modification to split definitions requires explicit documentation and resets confirmatory eligibility.

---

## 4. Provenance, Disclosures & Known Split Limitations (`T01-S1`, `T01-S9`)
1. **SHA256 Hashing Read of `validation/SBS2|SBS13.tsv.gz`:** Both PCAWG validation `.tsv.gz` files were read once at `2026-12-04 11:10:45 UTC` (27 seconds before this file was first created at `11:11:12 UTC`) strictly to compute their Table §2 SHA256 digests (`sha256sum`); neither file was decompressed, parsed, or measured.
2. **Protocol Creation vs. Commit Timestamp:** This protocol was drafted at `11:11:12 UTC` prior to running `v0.3`, updated at `11:36:46 UTC` to record observed `DEV` QC row counts (`121,930`, `16,209`, `600`, `267`), and first committed alongside `v0.3` results at `d785243`. Going forward, all pre-registration files (`VAL_DEV_PREREGISTRATION.md`) are committed prior to any unseal run.
3. **HARPE DPR Upstream `cal` Split:** The upstream `weft-audit` partition also contains a `harpe_dpr_cell_cal.tsv` calibration manifest; it is excluded from Track 01 `DEV` by the exact `if seq not in dev_seq_set: continue` guard.
4. **Target 3 (`PCAWG` APOBEC3A) Disclosures (`T01-S1`, `T01-S9`, `T01-S14e`, `T01-S18`):**
   - `chrY` is unassigned (omitted from both `DEV` and `VAL_DEV`).
   - `VAL_DEV` includes `chrX` (hemizygous in males, distinct replication-timing context from autosomes).
   - Within-track chromosome splitting (`DEV` odd autosomes vs `VAL_DEV` even autosomes + `chrX`) shares cancer donors across splits, so donor-level APOBEC3A activity creates cross-split dependence (note: the upstream `.tsv.gz` schema stores `flank`, `y`, `chrom_bin` without donor IDs).
   - Upstream control matching is on `chromosome x trinucleotide` only (no mappability or repeat-masking stratification).
   - `cohorts/null/SBS{2,13}_ctrl_null.tsv.gz` consists of discovery controls assigned random pseudo-labels (**control-vs-control pseudo-label calibration**); it validates statistical calibration only and cannot detect case-control confounding.
   - The candidate triad `(2, 3, 4)` in `v03_t3_apobec3a_hairpins.py` is explicitly labelled **Track-03-informed** (hypothesis provenance).
5. **Target 4 (`Rfam`) Disclosures (`T01-S9` & `T01-S10`):**
   - Bucketing is keyed on `seq_id`, so near-duplicate homologous sequences can straddle `DEV`/`VAL_DEV`/`VAULT_FINAL`, and the consensus `#=GC SS_cons` and `#=GC RF` annotations derive from the full Rfam seed alignment. Target 4 is therefore classified **exploratory only** (excluded from confirmatory `VAL_DEV` claims).
6. **Target 2A (`GENCODE v46` 5'SS) Status (`T01-S5`):**
   - Classified **exploratory / descriptive `DEV` illustration only** (excluded from confirmatory `VAL_DEV` claims due to one-sample Berkson threshold selection on splicing strength and paralog/shared-gene pseudo-replication).
7. **Within-Track Holdout Scope (O.J.R. Ruling, `AUDIT_LOG.md`):** Held-out splits are defined within-track only; independent use of shared local datasets by parent WEFT v1 or sibling tracks does not burn Track 01's `VAL_DEV` or `VAULT_FINAL`.
