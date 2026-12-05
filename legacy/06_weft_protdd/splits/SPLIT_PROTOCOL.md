# Split & Vault Protocol (`06_weft_protdd` — `WEFT-ProtDD`)

> **Locked BEFORE touching any real biological dataset (`AGENTS.md` §2.6).**
> `VAL_DEV` and `VAULT_FINAL` remain **physically sealed** throughout `SANDBOX` (`v0.1`–`v0.5`). Every parser script enforces a **first-line vault exclusion guard**.
> **Input Provenance Manifest:** All 33 verbatim upstream files staged in `scratch/06_weft_protdd/protdd_data/` are pinned by SHA256 in [`SHA256SUMS`](SHA256SUMS) and verifiable via `python3 workspaces/06_weft_protdd/scripts/stage_datasets.py --verify-only`.

---

## 1. Dataset A — `Phillips et al. (eLife 2021)` `CR9114` Combinatorial Library ($2^{16} = 65,536$)
Traits: H1 (`H1_mean`), H3 (`H3_mean`), FluB (`FluB_mean`) binding affinities (`-log10 Kd`) measured across the 16-mutation somatic-to-germline library.
- **Deterministic Genotype-Hash Split (`salt = "weft_protdd_cr9114_v1"`):**
  For each 16-bit genotype string `geno` (e.g. `"010011..."`), compute `bucket = int(sha256(f"{salt}:{geno}".encode()).hexdigest()[:8], 16) % 4`:
  - **`DEV` (`bucket in {0, 1}`, ~50%, ~32,768 variants):** Open for `SANDBOX` discovery & calibration.
  - **`VAL_DEV` (`bucket == 2`, ~25%, ~16,384 variants):** **SEALED** — excluded on line 1 of every parser loop (`if bucket >= 2: continue`).
  - **`VAULT_FINAL` (`bucket == 3`, ~25%, ~16,384 variants):** **SEALED** — excluded on line 1 of every parser loop (`if bucket >= 2: continue`).

## 2. Dataset B — `Makowski et al. (Nat Commun 2022)` & `Smith et al. (PSERM)` `Emibetuzumab` Combinatorial Library ($6^8$)
Traits: Antigen binding affinity (`ANT` / `Ag1_P`, `Ag01_P`) vs. non-specific binding / polyreactivity (`OVA` / `Ova_P`, `Ova_N`, `PSR_P`, `PSR_N`) across 8 mutated VH CDR positions (1-based `[33, 50, 55, 56, 57, 99, 101, 104]`; 0-based `[32, 49, 54, 55, 56, 98, 100, 103]`).
- **Canonical Emibetuzumab WT VH Backbone (115 aa):**
  `QVQLVQSGAEVKKPGASVKVSCKASGYTFTDYYMHWVRQAPGQGLEWMGRVNPNRRGTTYNQKFEGRVTMTTDTSTSTAYMELRSLRSDDTAVYYCARANWLDYWGQGTTVTVSS`
- **Deterministic Variant-Hash Split (`salt = "weft_protdd_emi_v1"`):**
  - For `emi_binding.csv` (full VH sequences), hash `seq = VH Sequence`.
  - For full NGS `PSERM` Project 1 (`Mutation_*.csv`, 8-residue mutated CDR strings `cdr8`), reconstruct the exact canonical 115-aa VH sequence by substituting `cdr8` into `EMI_WT_VH` at 0-based `[32, 49, 54, 55, 56, 98, 100, 103]`, then hash `seq` with the **identical salt `weft_protdd_emi_v1`** so every `VAL_DEV` and `VAULT_FINAL` variant stays 100% sealed across both datasets!
  - Compute `bucket = int(sha256(f"{salt}:{seq}".encode()).hexdigest()[:8], 16) % 4`:
    - **`DEV` (`bucket in {0, 1}`, ~50%):** Open for `SANDBOX` discovery & calibration.
    - **`VAL_DEV` (`bucket == 2`, ~25%):** **SEALED** — excluded on line 1 of every parser loop (`if bucket >= 2: continue`).
    - **`VAULT_FINAL` (`bucket == 3`, ~25%):** **SEALED** — excluded on line 1 of every parser loop (`if bucket >= 2: continue`).

## 3. Dataset C — `Moulana et al. (Nat Commun 2022 / eLife 2023)` `Omicron BA.1 RBD` Combinatorial Library ($2^{15} = 32,768$)
Traits: ACE2 binding affinity (`log10Kd` / `log10Kd_pinned`, 3 replicates `a, b, x`), yeast surface expression (`expression_norm`), and 4 therapeutic monoclonal antibodies (`CB6 / LY-CoV016`, `CoV555`, `REGN10987`, `S309`) measured across all $2^{15}$ combinations of the 15 Wuhan-Hu-1 → Omicron BA.1 RBD mutations (`G339D, S371L, S373P, S375F, K417N, N440K, G446S, S477N, T478K, E484A, Q493R, G496S, Q498R, N501Y, Y505H`).
- **Deterministic Genotype-Hash Split (`salt = "weft_protdd_omicron_rbd_v1"`):**
  For each 15-bit genotype string `geno` (e.g. `"010011001010110"`), compute `bucket = int(sha256(f"{salt}:{geno}".encode()).hexdigest()[:8], 16) % 4`:
  - **`DEV` (`bucket in {0, 1}`, ~50%, ~16,384 variants):** Open for `SANDBOX` discovery & calibration.
  - **`VAL_DEV` (`bucket == 2`, ~25%, ~8,192 variants):** **SEALED** — excluded on line 1 of every parser loop (`if bucket >= 2: continue`).
  - **`VAULT_FINAL` (`bucket == 3`, ~25%, ~8,192 variants):** **SEALED** — excluded on line 1 of every parser loop (`if bucket >= 2: continue`).
