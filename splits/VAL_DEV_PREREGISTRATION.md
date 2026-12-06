# Pre-Registered Unified `VAL_DEV` Analysis Plan (`splits/VAL_DEV_PREREGISTRATION.md`) — `weft-scalefree`

> **Governance & Freeze Status:** COMMITTED & FROZEN BEFORE UNSEALING `VAL_DEV` (`Mode A → AUDIT 1 DEV Freeze`).
> **Physical Vault Seal (`T01-S19`, `T04-S21`, `T04-S22`):** Both `VAL_DEV` and `VAULT_FINAL` remain **100% SEALED** until Claude Fable issues a **`GO`** verdict on unified `AUDIT 1`. `VAL_DEV` may be executed **ONCE ONLY** via `scripts/run_val_dev_confirmatory.py --split val_dev --confirm-audit1-go` after `AUDIT 1 GO`, which atomically creates `splits/VAL_DEV_OPENED.lock` **before reading row 1**.
> **Split Law & Checksum Manifests:** [`splits/SPLIT_PROTOCOL.md`](SPLIT_PROTOCOL.md) | [`splits/SHA256SUMS`](SHA256SUMS) | [`splits/VAL_DEV_RUNNER_SHA256SUMS.txt`](VAL_DEV_RUNNER_SHA256SUMS.txt)
> **Locked One-Shot Runner:** [`scripts/run_val_dev_confirmatory.py`](../scripts/run_val_dev_confirmatory.py) (`SHA256: 3827a3a54e26796cde30214c62aaa5838f2fe42038375eb5143dc4a46130f454`)

---

## 1. Decision Rule, Carry-Forward Steer Closures & Anti-Mirage Invariants

1. **Strict Per-Family All-Primary Decision Rule (Zero Substitution / Zero Rescue):**
   - Each confirmatory family `F1..F7` is evaluated independently at its frozen seed, hyperparameter grid, and pre-registered primary pass/fail bounds.
   - A family passes **iff every primary endpoint** in that family passes (`all_primary_pass`).
   - Secondary, diagnostic, exploratory, and linear-scale arms **cannot rescue** a failed primary endpoint. All endpoints are logged verbatim regardless of outcome.
2. **Exploratory Fence (`T06-S60`):**
   - `exploratory_matched_fisher_dd` (`weft_scalefree.sim_ho`) and `exploratory_epitope_rank_concentration` (`weft_scalefree.incumbents`) remain strictly fenced outside `weft_scalefree.__all__` and excluded from `F1..F7` with `[EXPLORATORY — NOT FWER-CALIBRATED]`.
3. **Zero Hard-Coded Prose (`T06-S59`) & Statistical Disclosures (`T01-S20`, `T06-S61a–d`):**
   - All output JSON `scope_note` / `fairness_note` strings are populated programmatically via `build_dynamic_scope_note` / `build_dynamic_fairness_note`.
   - **`T06-S61a`:** Gate 3 `harm16` finite-sample boundary (`n_dm ~ 128`) and soft-threshold functional `(z^2 - 2)_+^2` vs quadratic Wald are explicitly disclosed; no Gate 3 synthetic re-testing occurs on `VAL_DEV`.
   - **`T06-S61b`:** PSERM (`F7`) explicitly reports BOTH repeated-split `sd_across_splits` and single-split held-out variant-level paired `SE`, `z`, and `MDE_80%`.
   - **`T06-S61c`:** CR9114 H3 5-fold CV (`E5.1`) explicitly reports paired fold-stability `t` alongside the CV-overlap variance caveat AND per-observation disjoint OOF paired SE test (`z`, `p_two_sided`).
   - **`T06-S61d`:** `MAB_PUBLISHED_EPITOPES` provenance and Bonferroni-on-max-T MDE wording are preserved in `incumbents.py` and excluded from confirmatory claims.
   - **Carry-Forward O.J.R. Waivers (`legacy/PROVENANCE.md`):** Upstream waivers `T04-S2/S3/S5` and `T06-S10/S19/S27/S41/S51` remain honored as inherited baseline rulings.
4. **`VAULT_FINAL` Staging:** `VAULT_FINAL` remains **100% SEALED** throughout `AUDIT 1` and `AUDIT 2`. `splits/VAULT_FINAL_PREREGISTRATION.md` and `scripts/run_vault_final_confirmatory.py` will be locked **only after `AUDIT 2` clears**, strictly for surviving confirmed families.

---

## 2. The 7 Pre-Registered Confirmatory Families (`F1..F7`)

| Family | Dataset (`VAL_DEV` Split) | Frozen `DEV` Anchor / Seeds | Primary Pass/Fail Endpoints & Bounds |
|---|---|---|---|
| **F1** | **Arm-1B `Dorado WGA`** (`DC3000`, `NC_004578.1`, Zenodo `15165726` MD5 `dc3fe048bba8a98f27deade67a21e178` + NCBI `GCF_000007805.1`; hard-aborts on `BCWT`/`BCWGA`/`kp_wgs`/`kp_wga`) | `d_thin=100`, `max_n=20000`, `n_boot=250`, `seed=1448`; `DEV`: `ANOVA=90/231 -> ACM=0/231` | **`E1`:** `WEFT_ANOVA_raw >= 30` (`231` pairs, oracle-fail) **AND** `ACM_L2_envelope <= 1` (`<= 0.05` FWER). |
| **F2** | **HARPE DPR** Unified `VAL_DEV` (`VAL_DEV_01 ∩ {b04 >= 2}`, `harpe_dpr_cell_val_dev.tsv` + raw rep1/rep2) | Frozen `7` strictly-interior `DEV` pairs: `[[18,19], [26,27], [27,29], [28,29], [30,31], [31,32], [32,33]]`; `max_n=25000`, `n_boot_2way=300`, `n_boot_3way=200`, `seed=42`, null seed `4242` | **`E2.1` (Steer 31 Order-2):** `>= 4/7` frozen interior pairs replicate (`p_env <= 0.05`), `>= 4` interior pairs survive on `strict score > 0` (`y > 0`) arm, **AND** shuffled-null `ACM_L2_envelope == 0/171` (`min_p_env > 0.05`).<br>**`E2.2` (Steer 31 Order-3):** On `15` strictly-interior contiguous 3-mers (`+18..+34`), `0` hierarchy violations **AND** `interior_scalefree_chain_ij_k_fwer_sig < interior_fixed_link_chain_ij_k_bonf_sig` (with full `+17`/`+35` vs `+18..+34` + `score > 0` reporting). |
| **F3** | **Wong 2018 5'SS** Unified `VAL_DEV` (doubly unseen: `(b01 >= 50) & (b04 >= 2) & not ((b01 >= 75) & (b04 == 3))`; `BRCA2`, `SMN1`, `IKBKAP`, `gu_only=True`) | `35` triads/locus, `n_boot=200`, `seed=2018 + 100*idx`; `DEV`: `35/35` `R0_additive`, `FixedLink=30–33/35` vs `ScaleFree=0/35` | **`E3`:** Mean `FixedLink` Bonf `ij|k` rejections `>= 10/35` across the 3 loci (oracle-fail), while `ScaleFree-Skeleton` holds `scalefree_chain_ij_k_fwer_sig <= 2` AND `R4_irreducible_3way <= 1` on every locus, with `0` hierarchy violations. |
| **F4** | **PCAWG `APOBEC3A`** `VAL_DEV` (`discovery/` & `null/` even autosomes + `chrX`; donor-sharing across odd/even chroms, `chrX` hemizygosity, `chrY` unassigned, & `chrom x tri` control matching disclosed per `T01-S1`/`T01-S18`) | Core 4 rungs: `[(-3,+1), (-4,+2), (-5,+3), (-5,+2)]`; Shadow 6 pairs: `[(-5,+1), (-6,+2), (-3,+2), (-4,+3), (-6,+1), (-5,+4)]`; `SBS2` triad `[-4,+1,+2]` (`[2,3,4]` `Track-03-informed` secondary) | **`E4.1`:** On `null/SBS{2,13}_ctrl_null.tsv.gz` (statistical calibration only), `<= 1/91` Bonferroni pairs (`p <= 0.05/91`) in BOTH cohorts.<br>**`E4.2`:** All `4/4` core stem rungs survive `|S|=1` Bonferroni in BOTH `SBS2` and `SBS13`, AND `<= 1/6` named off-diagonal shadows survives in each cohort; `max_pyth_res_2x4x4x4 < 1e-11`.<br>**`E4.3`:** Triad `[-4,+1,+2]` replicates two-sample $D_3^Y$ in `SBS2` (`p_boot150 <= 0.05` and `p_chi2_27 <= 0.05/7`). |
| **F5** | **Phillips `CR9114`** (`bucket == 2`, `H1` & `H3`) | Frozen `DEV` certified `H1` triad `[VH65, VH82, VH83]` (`triad_idx=[5,8,9]`); `560` triads, `B=1000`, 5-fold CV `seed=21` | **`E5.1` (`H3` OOF $R^2$):** `WEFT-SIM k2` beats `MoCHI-3S Joint k2` on `136` matched-order features (`pooled_delta_r2 >= +0.003`, `5/5` folds positive, per-obs disjoint OOF `z >= 5.0`), AND `WEFT-SIM adaptive k3` beats `vcregression` (`pooled_delta_r2 >= +0.010`). *(CV-overlap variance caveat disclosed per `T06-S61c`.)*<br>**`E5.2` ($2^3$ Binary Conjoint):** Sequence-permuted null `min_p_raw > 0.05` on BOTH `H1` and `H3`, AND frozen `H1` triad `[5, 8, 9]` replicates DR-AIPW certification (`p_dr <= 0.05`). |
| **F6** | **Moulana `Omicron BA.1 RBD` `ACE2`** (`bucket == 2`, `455` triads) | `B=1000`, `seed=31501` (`Omicron` mAb MWU excluded `[EXPLORATORY]`) | **`E6`:** Sequence-permuted null holds `min_p_raw > 0.05` AND `min_active_cells == 8`, with full cross-tab vs Order-3 `SIM`, `MoCHI-2S`, and `vcregression`. |
| **F7** | **Emibetuzumab `PSERM` Rep 2** (`bucket == 2`, `min_tot >= 10`) | `20` random 50/50 splits, inner-CV `l2_add` matched across `additive`, `null_add_proj`, `harm28`, `harm_perp`, `full28` | **`E7`:** `|mean(null_add_proj - additive)| < 0.002`, `Harm28 - additive` `mean ΔLL >= +0.006` (`>= 18/20` positive, median held-out variant `z >= 3.0`), **AND** `HarmPerp - additive` `mean ΔLL >= +0.006` (`sd_across_splits`, `median_variant_se`, `median_variant_mde80` all reported per `T06-S61b`). |

---

## 3. One-Shot Confirmatory Invocation & Runtime Hash Lock (`T01-S19`, `T04-S21`)

Post-`AUDIT 1 GO` execution command (strictly single-shot):

```bash
/home/oliver/venvs/tf_dnacycp/bin/python3 scripts/run_val_dev_confirmatory.py --split val_dev --confirm-audit1-go
```

- **Pre-Read Checks Executed Before Row 1:**
  1. `acquire_vault_unseal_lock("VAL_DEV", ...)` verifies `--confirm-audit1-go`, clean tracked git tree across `{src/weft_scalefree, scripts, splits}`, and exact SHA256 match of all `8` files listed in `splits/VAL_DEV_RUNNER_SHA256SUMS.txt` (`run_val_dev_confirmatory.py` + `7` `src/weft_scalefree/*.py` modules).
  2. Creates `splits/VAL_DEV_OPENED.lock` atomically (`O_CREAT | O_EXCL | O_NOFOLLOW` + `os.fsync`), refusing any duplicate execution.
  3. Verifies `VAL_DEV` input SHA256 digests from `splits/SHA256SUMS` (never opening any `VAULT_FINAL` manifest or file) and checks `DC3000WGA_Dorado.bed` MD5 `dc3fe048bba8a98f27deade67a21e178`.
- **Dry-Run Parity Benchmark (`DEV`):** Verified on `DEV` via `scripts/run_val_dev_confirmatory.py --split dev` → `results/v03_val_dev_dryrun.json` (`all_primary_pass = True`).
