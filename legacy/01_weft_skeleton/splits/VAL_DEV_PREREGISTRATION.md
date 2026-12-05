# Pre-Registered `VAL_DEV` Analysis Plan (`VAL_DEV_PREREGISTRATION.md`) — Track 01 (`01_weft_skeleton`)

> **Status:** COMMITTED & FROZEN BEFORE UNSEALING `VAL_DEV` (`AUDIT 1` Pass 2 `[T01-S6]` + Pass-3 Amendment `[T01-S14]` dated 2026-12-04).
> **Vault Seal:** `VAL_DEV` and `VAULT_FINAL` remain 100% sealed until Claude Fable issues a **GO** verdict on `AUDIT 1` Pass 3.
> **Split Protocol Reference:** [`splits/SPLIT_PROTOCOL.md`](SPLIT_PROTOCOL.md) (including locked `cohorts/null/SBS{2,13}_ctrl_null.tsv.gz` SHA256s per `T01-S14e`).
> **Frozen One-Shot Runner (`T01-S14b`):** [`scripts/v06_val_dev_confirmatory.py`](../scripts/v06_val_dev_confirmatory.py) (`SHA256: d6a1a2682243f468bf157620d67f6c4371659996f42d2c6ce4d954d3beedb15f`). Single execution only (`--confirm-audit1-go`; refuses to overwrite existing output JSON; every endpoint reported regardless of outcome).

---

## 1. Scope: Confirmatory vs. Exploratory Targets on `VAL_DEV`

| Target | `VAL_DEV` Split (Sealed) | `VAL_DEV` Status | Rationale |
|---|---|---|---|
| **T1. HARPE DPR** (`+17..+35`) | `harpe_dpr_cell_val_dev.tsv` (`N = 60,664`) | **CONFIRMATORY** ($D_3^Y$ Exceeding Single-Index Monotone-Link Pairwise Null & Blind Selection vs Random/Null) | Clean randomized library, zero phylogeny; `DEV` showed `24/969` `Y_res_pair` Bonf-sig triplets vs `0/969` on single-index pairwise+link calibration nulls. **Note (`T01-S3`):** beating the 17-contiguous-3-mer baseline is **NOT** claimed (tied on `DEV`). |
| **T2B. Wong 2018 MPSA** (`BRCA2`, `IKBKAP`, `SMN1`) | `psi_9nt.txt` SHA256 buckets `50..74` (`~4,000` GT variants/locus) | **CONFIRMATORY** ($D_3^Y$ Exceeding Single-Index Pairwise Null, Cross-Context Concordance & SMN1 Parsimonious Selection) | Experimental PSI, zero phylogeny; `DEV` showed `0/35` false Bonf-sig triplets across all 6 single-index pairwise+link nulls, and SMN1 in-fold `WEFT_pair5` beats all-35 triplets on the monotone-link scale (`+0.04327` vs `+0.02919`; on linear scale all-35 leads `+0.05352` vs `+0.05081` partly via link absorption, `T01-S17`). `BRCA2` claim is vs random/nulls (not all-35); `IKBKAP` is secondary (isotonic transfer artifact on 98.3% zero-inflated step target, `T01-S17`). |
| **T3. PCAWG APOBEC3A** (`SBS2`, `SBS13` + `null/`) | `discovery/` & `null/` even autosomes + `chrX` | **CONFIRMATORY (with donor-sharing & `chrX` caveats per O.J.R. ruling `T01-S1` & `T01-S18`)** | Control-vs-control pseudo-label calibration (`cohorts/null/`) passes `0/91` pairs & `0/7` triplets on `DEV` (validates statistical calibration only, not case-control confounding). Shared donors across odd/even chroms, `chrX` hemizygosity, and upstream `chrom x tri` matching are disclosed as structural caveats. |
| **T2A. GENCODE v46 5'SS** | Even autosomes A (`chr2..12`) | **EXPLORATORY / WITHDRAWN FROM CONFIRMATORY SET (`T01-S5` Option b)** | One-sample threshold-selected genomic ensemble; single-draw additive-PWM Berkson selection null approximately reproduces OR (`0.1596` vs obs `0.1392`, outside gene-cluster CI `[0.1294, 0.1475]`) and exceeds observed `[-1,+4,+5]` `D_3` (`1728.0` vs `1133.9`, `T01-S18`). |
| **T4. Rfam tRNA & SAM-I** | Buckets `60..79` | **EXPLORATORY ONLY (`T01-S9`, `T01-S10`)** | `seq_id` bucketing allows near-duplicates across splits; `SS_cons`/`RF` derive from full seed; residual phylogenetic correlation; `plmDCA` beats WEFT on SAM-I pairwise contact AUROC/AUPRC. |

---

## 2. Shared Modeling, Ridge $\alpha$-Selection & Anti-Mirage Rules (`T01-S2`, `T01-S3`)

1. **Ridge Hyperparameter Tuning (`ALPHA_GRID`):**
   - For **every** predictive arm in T1 and T2B, tune Ridge penalty $\alpha$ strictly inside each outer training fold via bit-exact **inner 3-fold CV** over the fixed grid:
     $$\alpha \in \{0.1,\; 1.0,\; 5.0,\; 20.0,\; 80.0,\; 300.0,\; 1000.0\}$$
     using `SchurFoldGram` (unpenalized intercept with $10^{-8}$ jitter) after **explicitly shuffling** outer training indices (`shuffled_kfold_splits`) so inner subfolds are strictly i.i.d. (never lexicographically stratified).
2. **Dual Predictive Scales (Reported for Every Arm):**
   - **Primary Scale (`monotone_link_scale` / global epistasis):** Fit `IsotonicRegression(out_of_bounds="clip")` strictly on the inner-CV OOF linear predictor $\hat{\eta}_{\text{oof}}$ of the **full arm** (including triplets), then evaluate on outer validation fold $\hat{y}_{\text{va}} = \hat{g}(\hat{\eta}_{\text{va}})$. This ensures apples-to-apples comparison between `Isotonic(Ridge(O1 + all_pairs))` and `Isotonic(Ridge(O1 + all_pairs + triplets))`.
   - **Secondary Scale (`linear_scale`):** Raw tuned-$\alpha$ linear Ridge predictions on `[x_base, all_pairs, triplets]` (reported alongside for full transparency and to reproduce the `T01-S2` raw-scale nonlinearity Oracle-Fail).
3. **Pairwise-Only + Nonlinear-Link Semi-Synthetic Nulls (`T01-S2`, Run on `VAL_DEV` Sequences):**
   - Fit `O1 + composition_cubic + all_pairs` (`171` for HARPE, `21` for Wong) on `VAL_DEV` sequences.
   - Simulate two pairwise-only null targets using replicate-matched heteroscedastic noise (`|rep1 - rep2|/2` for HARPE; `*_stderr` for Wong):
     - **`null_pairwise_isotonic`:** Fitted `IsotonicRegression` link + heteroscedastic noise.
     - **`null_pairwise_logistic`:** Fitted saturating logistic link (PSI-bounded `[0, q99.5]` for Wong; `[0, q99.9]` for HARPE) + heteroscedastic noise.
   - Execute the **exact identical** residualization (`Y_res_pair` from pairwise+monotone OOF residuals, plus `Y_res_add` for comparison), $D_3^Y$ scan, and nested 5-fold CV pipeline on both null targets.

---

## 3. Target-Specific Frozen Lists, Procedures & Quantitative Success Thresholds

### 3.1 Target 1 — HARPE DPR (`VAL_DEV`: `harpe_dpr_cell_val_dev.tsv`, `N <= 60,664`)

- **Frozen `DEV`-Selected Triplet Lists (for Out-of-Sample Frozen-List Transfer Evaluation on `VAL_DEV`):**
  - **Frozen Top-10 `Y_res_pair` $D_3^Y$ Triplets (genomic coords `+17..+35`):**
    `[17,18,19]`, `[27,28,29]`, `[18,19,20]`, `[19,20,21]`, `[33,34,35]`, `[28,29,30]`, `[26,27,28]`, `[25,26,27]`, `[29,30,31]`, `[20,21,22]`.
  - **Frozen All-9 Bonferroni-Significant Non-Contiguous `Y_res_pair` $D_3^Y$ Triplets (`p <= 0.05/969` on `DEV`):**
    `[18,20,21]`, `[17,19,20]`, `[17,18,20]`, `[32,34,35]`, `[28,29,31]`, `[32,33,35]`, `[27,28,31]`, `[23,28,29]`, `[20,22,23]`.
  - **Frozen Original `v03_t1` Top-10 `Y_res_add` Triplets (backward-compatibility audit):**
    `[17,18,19]`, `[18,19,20]`, `[27,28,29]`, `[19,20,21]`, `[26,27,28]`, `[28,29,30]`, `[33,34,35]`, `[25,26,27]`, `[20,21,22]`, `[29,30,31]`.
- **Mandatory `VAL_DEV` Arms (5-Fold Nested CV + Independent `DEV -> VAL_DEV` Frozen-Model Evaluation):**
  1. `base_O1_mono` (`O1 + composition_cubic + Isotonic`)
  2. `all_171_pairs` (linear & monotone-link)
  3. `+ 17 contiguous 3-mers` (trivial positional 3-mer baseline, 27-df each)
  4. `+ 10 random triplets` (20 draws, mean & max $\Delta R^2$)
  5. `+ frozen DEV top-10 Y_res_pair` AND `+ in-fold WEFT top-10 Y_res_pair`
  6. `+ in-fold WEFT top-17 Y_res_pair` (df-matched to 17 contiguous 3-mers)
  7. `+ 17 contiguous 3-mers + frozen 9 non-contiguous` AND `+ 17 contiguous + in-fold top-10 non-contiguous`
  8. Identical arms evaluated on `null_pairwise_isotonic` and `null_pairwise_logistic` + independent-half Order-2 null.
- **Primary Confirmatory Endpoints & Success Thresholds (T1):**
  - **E1.1 ($D_3^Y$ Discovery Exceeding Single-Index Monotone-Link Pairwise Nulls — exact levels per `T01-S14c`):** On `VAL_DEV`, `Y_res_pair` yields `>= 10` Bonferroni-significant triplets (`p_chi2_27 <= 0.05/969 = 5.160e-5`), including **`>= 8/10` of the frozen `DEV` top-10 list at `p_chi2_27 <= 0.05/969`** AND **`>= 3/9` of the frozen non-contiguous list at `p_chi2_27 <= 0.05/9` (`5.556e-3`)**, while BOTH `null_pairwise_isotonic` and `null_pairwise_logistic` yield `<= 1` Bonferroni-significant triplet out of 969 (`max G^2_null < 0.25 * max G^2_real`).
  - **E1.2 (Blind Selection vs. Random & Pairwise Nulls):** In-fold `WEFT_pair10` monotone-link $\Delta R^2$ above `all_171_pairs_mono` satisfies `Delta >= +0.010`, exceeds the 20-draw random-10 mean by `>= +0.010`, and exceeds both `null_pairwise_isotonic` and `null_pairwise_logistic` by `>= +0.010`.
  - **E1.3 (Explicit Non-Claim & Secondary Diagnostics — cannot rescue E1.1/E1.2):** Per `DEV` `T01-S3`, we do **NOT** claim that WEFT-selection beats the 17 contiguous 3-mers on HARPE DPR; we pre-register as **secondary/diagnostic** reporting (a) gap between `WEFT_pair17` and `17_contig`, (b) incremental $\Delta R^2$ of `+17_contig + noncontig` above `+17_contig` (noting `ALPHA_GRID` floor `0.1` on real arms vs `20–80` shrinkage confounding on `17c+nc10`, `T01-S17`), and (c) **plasmid-junction (`+17`/`+35`) vs strictly-interior (`+18..+34`) + strictly-positive (`score > 0` in both reps) sensitivity** per `docs/CROSS_FEED_NOTES.md` §2 (`weft-audit` Steer 31).

---

### 3.2 Target 2B — Wong 2018 5'SS MPSA (`VAL_DEV`: SHA256 Buckets `50..74`, `BRCA2`, `IKBKAP`, `SMN1`)

- **Frozen In-Fold Procedure:**
  - Parse `psi_9nt.txt` with exact `VAL_DEV` guard `50 <= bucket < 75` (`U->T` normalized, salt `weft_skeleton_wong2018_v1`), canonical `GT` variants (`N_GT ~ 4,000` per locus).
  - Run 5-fold nested CV (`shuffled_kfold_splits`) with `SchurFoldGram` inner-3-fold $\alpha$-tuning over `ALPHA_GRID`.
  - Inside each outer training fold `tr`: compute pairwise+monotone residual `Y_res_pair = 1[y_tr - mono_oof_pair > median]`, scan all 35 triplets by 2-sample $2\times 4^3$ IPF $D_3^Y$, select top-5 (`WEFT_pair5`) AND a Bonferroni-gated set (`p_chi2_27 <= 0.05/35`, fallback to empty if none pass — reported as secondary arm!).
- **Mandatory `VAL_DEV` Arms (per locus: `BRCA2`, `IKBKAP`, `SMN1`):**
  1. `base_O1_mono`
  2. `all_21_pairs` (linear & monotone-link)
  3. `+ all_35_triplets` (trivial all-triplet baseline, linear & monotone-link)
  4. `+ 5 random triplets` (20 draws, linear & monotone-link)
  5. `+ in-fold WEFT_pair5` (and `+ in-fold WEFT_add5` + secondary Bonferroni-gated `WEFT_pair_bonf`)
  6. Identical arms on `null_pairwise_isotonic` and `null_pairwise_logistic` (with locus-specific `*_stderr` heteroscedastic noise).
- **Primary Confirmatory Endpoints & Success Thresholds (T2B):**
  - **E2.1 (Anti-Mirage $D_3^Y$ Replication):** Under `Y_res_pair`, `VAL_DEV` yields `>= 4` Bonf-sig triplets in `BRCA2` and `>= 6` in `SMN1` (`p_chi2_27 <= 0.05/35` and Jeffreys `p_boot200 <= 0.05`), while across all 6 pairwise+link null runs (`3 loci x 2 links`), false Bonf-sig triplets average `<= 0.5/35` (`max <= 1/35` per null).
  - **E2.2 (SMN1 Parsimonious Selection Beats All-35 Triplets):** On `SMN1` (`monotone_link_scale`), in-fold `WEFT_pair5` achieves $\Delta R^2 > +0.015$ above `all_21_pairs_mono`, beats **both** `all_35_triplets_mono` (`Delta_WEFT5 > Delta_all35`) AND 20-draw `random5` mean by `>= +0.015`, while both SMN1 pairwise+link nulls yield `Delta_WEFT5 <= +0.005`.
  - **E2.3 (BRCA2 Selection vs. Random & Pairwise Nulls):** On `BRCA2` (`monotone_link_scale`), in-fold `WEFT_pair5` achieves $\Delta R^2 \ge +0.015$ above `all_21_pairs_mono`, beats 20-draw `random5` mean by `>= +0.015`, and beats both BRCA2 pairwise+link nulls by `>= +0.015` (with `all_35_triplets_mono` reported alongside transparently).
  - **E2.4 (Cross-Context Concordance):** Report ALL THREE pairwise Spearman/Pearson correlations of the 35-triplet `Y_res_pair` $D_3^Y$ vector (`BRCA2–SMN1`, `BRCA2–IKBKAP`, `IKBKAP–SMN1`), explicitly labelling this cross-context concordance (shared `VAL_DEV` variant library; non-independent overlapping triplets). Success threshold: `BRCA2–SMN1` Spearman $\rho \ge 0.50$. (`IKBKAP` monotone-link CV reported transparently as steep-step secondary context.)

---

### 3.3 Target 3 — PCAWG APOBEC3A Hairpins (`VAL_DEV`: `discovery/` & `null/` Even Autosomes + `chrX`)

- **Frozen Procedure & Disclosures (`T01-S1`, `T01-S12`):**
  - Exact parser guard: `if chrom not in VAL_DEV_CHROMS: continue` (`chr2,4,6,8,10,12,14,16,18,20,22,chrX`; `chrY` unassigned; `validation/` VAULT_FINAL remains sealed).
  - Disclose within-track donor sharing across odd/even chroms and upstream `chrom x trinucleotide` control matching.
  - Evaluate BOTH `discovery/SBS{2,13}.tsv.gz` AND `null/SBS{2,13}_ctrl_null.tsv.gz` through the identical `v03_t3_apobec3a_hairpins.py` pipeline (with 100-draw retention-ratio bootstrap CIs, two-sample-gated Secant verdicts, and 200-draw `SBS2 vs SBS13` heterogeneity tests).
- **Primary Confirmatory Endpoints & Success Thresholds (T3 — Amended per `T01-S14a`, `T01-S18`):**
  - **E3.1 (Control-vs-Control Pseudo-Label Calibration):** On `VAL_DEV` `null/SBS2_ctrl_null.tsv.gz` and `null/SBS13_ctrl_null.tsv.gz` (SHA256-locked in `SPLIT_PROTOCOL.md` §2; validates statistical calibration only, not case-control confounding), `<= 1/91` Bonferroni-significant pairs (`p <= 0.05/91`) and `0/7` Bonferroni-significant candidate triplets (`p <= 0.05/7`).
  - **E3.2 (Exact Named Core Stem Rung vs. Off-Diagonal Shadow Conditional Survival — Replaces Ill-Posed Retention Median per `T01-S14a`):**
    - *Named core stem rungs (4 pairs):* `(-3,+1)`, `(-4,+2)`, `(-5,+3)` (3-nt loop) and `(-5,+2)` (4-nt loop).
    - *Named off-diagonal shadows (6 pairs):* `(-5,+1)`, `(-6,+2)`, `(-3,+2)`, `(-4,+3)`, `(-6,+1)`, `(-5,+4)`.
    - *Success Rule:* **All 4/4 named core stem rungs** survive `|S|=1` Bonferroni (`p_min_delta2_y <= 0.05/91`) in **both** `SBS2` and `SBS13`, **AND at most 1/6 named off-diagonal shadows** survives `|S|=1` Bonferroni in each cohort (`<= 1/6` in SBS2 and `<= 1/6` in SBS13). *(Verified on DEV: SBS2 `4/4` core & `1/6` shadow `[(-3,+2)]`; SBS13 `4/4` core & `0/6` shadows. Per `T01-S16`, survival means conditional dependence given the best single `k`, not certified direct edge; fixed-`best_k` retention bootstrap CIs are reported as secondary diagnostics only.)*
  - **E3.3 (3-Body Register-Switch $D_3^Y$):** Candidate triad `[-4, +1, +2]` replicates two-sample $D_3^Y$ in SBS2 (`p_chi2_27 <= 0.05/7` and Jeffreys `p_boot200 <= 0.05`). Formal `SBS2 vs SBS13` cohort heterogeneity is pre-registered as **secondary** (was null on `DEV`, `p = 0.1493`).

---

## 4. Strict Confirmatory Decision Rule & Frozen Execution Lock (`T01-S14b`, `T01-S14d`, `T01-S15`)

1. **Per-Target All-Primary Decision Rule (`T01-S14d`):**
   - **T1 (HARPE DPR):** CONFIRMED iff **`E1.1 AND E1.2`** both pass.
   - **T2B (Wong 2018):** CONFIRMED iff **`E2.1 AND E2.2 AND E2.3 AND E2.4`** all pass.
   - **T3 (PCAWG APOBEC3A):** CONFIRMED iff **`E3.1 AND E3.2 AND E3.3`** all pass.
   - **No Substitution / No Rescue:** No primary endpoint may be substituted post-hoc, and secondary/diagnostic arms (E1.3, HARPE junction/interior/+pos split, IKBKAP, linear scale, frozen-model transfer, `WEFT_pair_bonf`, `SBS2 vs SBS13` heterogeneity, `(2,3,4)`, case-only Secant) **cannot rescue a failed primary endpoint**.
2. **Frozen Runner, Module Hashes & Fixed Seeds (`T01-S14b`, `T01-S15`):**
   - **One-Shot Command (post-`AUDIT 1` GO only):**
     `python -u workspaces/01_weft_skeleton/scripts/v06_val_dev_confirmatory.py --confirm-audit1-go`
   - **Single Execution Guarantee:** Script refuses to run without `--confirm-audit1-go`, refuses to overwrite an existing `results/v06_val_dev_confirmatory.json`, verifies all 8 locked input SHA256s, and logs `git HEAD`, `workspace_dirty`, and all script/import SHA256s in the output JSON. Every endpoint is reported regardless of outcome.
   - **Locked Runner & Import SHA256s:**
     - `scripts/v06_val_dev_confirmatory.py`: `d6a1a2682243f468bf157620d67f6c4371659996f42d2c6ce4d954d3beedb15f`
     - `scripts/weft_skeleton.py`: `fcef5017f6daafc5dc48337dda60b9b5d63984c730ff3ed6bf71da3158e0b733`
     - `scripts/weft_skeleton_v2.py`: `dfa6a8a6ab63d2bf5f4d31a8b9b4e4b172d084ba6c9d8a9fa96284dd314ec5f2`
     - `scripts/v03_t1_harpe_dpr.py`: `c03806e8d6acf24e149b76d968a612db1f531cde012e04490dd58de5546a3e3b`
     - `scripts/v03_t2_human_5ss.py`: `629787a2e02da95b98e623b753021bf21291b29e0161d1fca40a0e82cd38088d`
     - `scripts/v03_t3_apobec3a_hairpins.py`: `1d64df8e7e99f2e22f3d47480fd349acffdcf5a818074c12f504d2ae4088ff84`
     - `scripts/v05_s2_s3_stress.py`: `c50e8b0bc7e3c1d01fc146300fbf8a0d32603f9ebf8d5e7c63a66c5f7640685b`
   - **Locked Fixed Seeds:** `SEED_HARPE = 501`, `SEED_WONG = 502` (per-locus `502 + 17*idx_l`, Jeffreys `+1000`), `SEED_SBS2 = 304`, `SEED_SBS13 = 305`, `SEED_HET = 306`.

---

## 5. Explicit List of Exploratory / Non-Confirmatory Items (Never Claimed as `VAL_DEV` Wins)
1. **Target 2A (`GENCODE v46` 5'SS):** Descriptive `DEV` Berkson-selection illustration only (`T01-S5` Option b).
2. **Target 4 (`Rfam` tRNA `RF00005` & SAM-I `RF00162`):** Exploratory only (`T01-S9`, `T01-S10`).
3. **Target 1 HARPE top-10% one-sample WEFT-Secant:** Descriptive Berkson-caveated diagnostic only (`T01-S8`).
4. **Target 1 HARPE `|S|=1` pair pruning predictive $R^2$ (`68` vs `171` pairs):** Descriptive only (`T01-S8`).
5. **Target 3 candidate triad `(2, 3, 4)`:** Exploratory `Track-03-informed` hypothesis (`T01-S1`).
6. **Target 3 case-only WEFT-Secant:** Strictly gated on two-sample $D_3^Y$ significance and exploratory only (`T01-S12`, `T01-S7`: tests only $H_0: K \le 2$ order-1 mixture).
