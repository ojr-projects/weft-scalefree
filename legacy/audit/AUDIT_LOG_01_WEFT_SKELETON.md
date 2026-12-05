# Verbatim Upstream Audit Log Excerpt — Track 01

> Extracted verbatim from weft-hillclimb/docs/audit/AUDIT_LOG.md at commit 91939fe79556debe8d5bcb290dccd198180c9c0a.
> Original 1-based line ranges preserved below.

---

<!-- upstream weft-hillclimb/docs/audit/AUDIT_LOG.md L182..L388 -->
## Track 01 (`01_weft_skeleton`) — `AUDIT 1`, Pass 1 — 2026-12-04 — Verdict: **NO-GO on unsealing `VAL_DEV`**

- **Audited:** frozen `7dad4c6`. `git diff 7dad4c6 bbd0153` touches only `LAB_NOTEBOOK.md`, `STATUS.md` and the handoff. Handoff: `HANDOFF_01_WEFT_SKELETON_AUDIT_1.md`. Prior steers: none (first pass). Waivers in `AUDIT_STATE.md`: none.
- **Read in full:**
  - `weft_skeleton.py`, `weft_skeleton_v2.py`;
  - `v03_t1_harpe_dpr.py`, `v03_t2_human_5ss.py`, `v03_t3_apobec3a_hairpins.py`, `v04_stones_throw.py`;
  - `SPLIT_PROTOCOL.md`, `LAB_NOTEBOOK.md`, the handoff, `META_PLAN.md`.
- **Read in part:**
  - `v03_t4_rfam_triples.py` (L1-260; parse/weights/stem-shadow);
  - `v01_skeleton_synthetic.py` (plmDCA and MI functions, gate-3 baselines);
  - all 7 result JSONs (parsed key blocks; every §2-4 handoff number checked);
  - Track 03 `v01_pcawg_sbs2_vs_sbs13_dev.py` (L70-140) and `SPLIT_PROTOCOL.md` (§A, §4);
  - PCAWG discovery SBS2/SBS13 (DEV odd-autosome rows only, behind the script's own chromosome guard);
  - `#=GC` lines of `RF00005.sto`.
- **Not read:**
  - `v02_skeleton_gates.py` body;
  - the rest of `v03_t4_rfam_triples.py` (L260-480);
  - `docs/DEV_INSIGHTS.md`, `AGENTS.md`, `tracks/01_weft_skeleton.md`;
  - RF00162 `SS_cons`;
  - the weft-audit HARPE manifest builder (DEV-manifest cleanliness is assumed from upstream).
- **Literature claims** about tRNA tertiary interactions (8-14-21, 9-12-23, 10-25-45, isotype variation at 13-22-46), Wong 2018 library design and PSI saturation are recalled from memory = **inference**.
- **No sealed file contents were opened** by the auditor. Only `stat` and the locked checksums were used.

### Vault Seal
- **Code guards: PASS on all four targets.**
  - Every DEV guard is the first substantive filter, before any parsing, counting or normalisation:
    - HARPE `v03_t1:111`;
    - GENCODE GTF `v03_t2:103` and FASTA `:186`;
    - Wong `v03_t2:384-386` and `v04:336-338`;
    - PCAWG `v03_t3:89`;
    - Rfam `v03_t4:71-73`.
  - No global statistic is computed over held-out rows (M_eff, mode-fill and occupancy are DEV-MSA only).
  - All 9 locked DEV-side SHA256s match. Each script exists in only one committed version.
- **Physical / epistemic: compromised for T3, and the documentation overstates the seal** (see T01-S1 and T01-S9).

### Mathematical Verification (No Steer)
- **Pythagorean identities are theorems, so they are exact whenever Q_pair matches all three 2-way margins:**
  - CMI = Δ² + D₃ holds because Q_chain ∈ E_[ij][jk][ik].
  - The multi-information chain rule holds.
  - The two-sample D(P‖Q₀) = Δ²_Y + D₃^Y holds because Q₀ = [ijk][Yik][Yjk] ⊂ Q₂ = [ijk][Yij][Yik][Yjk].
  - The reported 1e-14 to 1e-16 residuals therefore certify **IPF convergence**, not any empirical property.
- **Log-space SQUAREM** extrapolates affinely in log-coordinates of iterates that lie in the log-linear family, so it stays e-flat (modulo the ≤1e-300 underflow mask). Steps are accepted only if they do not increase the marginal error.
- **Fréchet bounds** are valid outer bounds, with a `p>0` guard. The HiGHS LP facial reduction is exact, after Fienberg & Rinaldo.
- **`sample_4x4_fixed_margins`** is the exact sequential multivariate-hypergeometric law of within-stratum permutation, and its edge cases are correct.
- **Conditional-binomial bootstrap** holds N_ijk fixed and is the correct resampling scheme for a response Y.
- **Berger IUT:** `p_iut = max(p_d3_pair, p_secant_mix2)` is level-α for the union null.

### Steers
- **[T01-S1] [BLOCKING] T3 (APOBEC3A) held-out splits are epistemically burned. T3 cannot serve as confirmatory `VAL_DEV`/`VAULT_FINAL` evidence as specified.**
  - Track 03's loader keeps **every** row of the same `discovery/SBS2|SBS13.tsv.gz` (identical SHA256s) and uses the chromosome only as a CV-fold ID:
    - `workspaces/03_weft_repair/scripts/v01_pcawg_sbs2_vs_sbs13_dev.py:113-136`;
    - `FORBIDDEN_TOKENS` at L75 screens paths only.
  - Track 01's T3 `VAL_DEV` (even autosomes + chrX) was therefore already analysed for hairpin stem statistics in Track 03 commits that predate Track 01 v0.3.
  - Track 01 T3 imports a Track-03-derived hypothesis: `v03_t3:219` `(2, 3, 4) # ... connects to Track 03!`.
  - Parent WEFT v1 already evaluated `SBS2_vs_SBS13` hairpin and stem dissections on PCAWG `validation` (T03-S1; Track 03 `SPLIT_PROTOCOL.md` §4).
  - Chromosome-split DEV/VAL_DEV also share donors (shared donor APOBEC activity).
  - **Required:**
    1. a T3 burned-claims ledger;
    2. an O.J.R. ruling on T3 eligibility.
  - The default is to report T3 as a non-confirmatory DEV demonstration, and the `(2,3,4)` triad must be labelled Track-03-informed.

- **[T01-S2] [BLOCKING] There is no order-3 anti-mirage null. The headline D₃^Y "3-body synergies" (T1 HARPE, Wong ×3) are not shown to survive a pairwise-only truth seen through a nonlinear link.**
  - The T1 Oracle-Fail (`v03_t1:347-382`) tests only **order-2** pair false positives.
  - Its null `y_syn_add = oof_mono + N(0, sd)` is generated *from the baseline's own fitted predictor*, so "0/171" is close to tautological.
  - Both T1 and Wong dichotomise residuals from an **additive-only** single-index fit (`res > median`).
  - A pairwise latent model passed through a saturating link manufactures Y×i×j×k structure that Q₂ cannot absorb. This is the Post-Microbe raw-scale-nonlinearity trap one order up.
  - Wong PSI is bounded in [0,1] and strongly saturated near the extremes, which is the classic source of apparent higher-order epistasis (inference).
  - Positive held-out ΔR² from triplet terms is *also* expected under this alternative, so ΔR² does not discriminate.
  - **Required (semi-synthetic, on the exact DEV sequences, per target):**
    1. Fit O1 + all-pairs (171 for T1, 21 for Wong) on DEV.
    2. Simulate y through (a) the fitted isotonic link of the pairwise predictor and (b) a saturating logistic, PSI-bounded for Wong, with heteroscedastic noise matched to replicate variance (Wong `*_stderr` columns).
    3. Rerun the identical pipeline: residualise, median-split, run the top-15 / all-35 D₃^Y calibration with Bonferroni, then nested-CV ΔR² above all pairs.
  - Report the number of false Bonferroni D₃^Y triplets and the null ΔR². The headline claims stand only if real DEV clearly exceeds this null.
  - Also report the order-2 null with y generated independently of `oof_mono` (for example, true additive weights refit on a held-out half).

- **[T01-S3] [BLOCKING] A trivial higher-order baseline is missing (positional 3-mer / unselected-triplet controls).**
  - In T1, **10/10** top `D₃^Y` triplets used in the ΔR² model, and 13/15 Bonferroni-significant triplets, are **contiguous positional trinucleotides** (`v03_t1_harpe_dpr_dev.json` `top15_d3_y_synergies`). A positional-3-mer model reproduces this without WEFT.
  - In Wong, there is no all-35-triplet or random-triplet control. Ridge α is fixed and untuned (10 in T1, 5 in Wong).
  - **Required, under the identical nested CV:**
    - T1:
      - (a) +all 171 pairs +all 17 contiguous 3-mers (27-df each);
      - (b) +all 171 pairs + 10 random triplets (≥20 draws);
      - (c) in-fold D₃^Y selection (as v04 does for Wong).
    - Wong: +all 21 pairs +all 35 triplets, and + 5 random triplets.
    - Tune α by inner CV for every arm.
  - The WEFT-selection value claim holds only if WEFT-selected terms beat (a) and the all-triplet arm. These arms must be pre-registered for VAL_DEV (T01-S6).

- **[T01-S4] [BLOCKING] Stale artifacts break Rule 6, and the claim "100% Regenerated by Committed Scripts" is false.**
  - `results/v01_gate_summary.json` was last written at `442fe14`. The frozen `v01_skeleton_synthetic.py` changed `fit_plmdca_scores` `max_iter` 200→500 in `7dad4c6`.
  - The headline plmDCA comparators (0.828 / 0.923 / 0.960; collider 1.1112 > 0.9123) are therefore not reproducible from frozen code.
  - The plmDCA columns in the T2/T3/T4 JSONs are stale for the same reason.
  - **Required:** regenerate every JSON at a single frozen commit, and commit an automated handoff-number ↔ JSON parity check.

- **[T01-S5] [BLOCKING] T2A GENCODE "irreducible 3-body" and seesaw claims are made on a threshold-selected one-sample set, which is the Berkson design the track's own T1 Oracle-Fail condemns.**
  - Annotated donors are selected on splicing strength. Threshold selection on additive strength induces pairwise and higher-order dependence among the contributing positions.
  - The `-1/+5` negative association (OR 0.139) and the D₃ values (`[-1,+4,+5]` G²=1,133.9, etc.) are expected under a purely additive PWM plus selection.
  - No selection-matched null exists.
  - Donors from paralogs and shared genes are pseudo-replicated, and no gene-block effective N exists (Rule 8).
  - All p-values sit at bootstrap/permutation floors (B=100 / 300).
  - The Secant verdicts there are therefore uninterpretable as mechanism.
  - **Required (choose one):**
    - (a) A selection-matched null: fit an additive (and a pairwise) PWM, sample sequences from a matched background, select at the threshold reproducing the observed per-position marginals, and compute the D₃ / Secant / seesaw distribution. Add a gene-clustered bootstrap.
    - (b) Withdraw T2A D₃, "irreducible" and seesaw-mechanism claims from the confirmatory set, keeping T2A as a descriptive `DEV` illustration.

- **[T01-S6] [BLOCKING] Commit a pre-registered `VAL_DEV` analysis plan before unsealing.**
  - It must contain:
    - the frozen T1 triplet list (handoff §4.2);
    - the Wong in-fold procedure;
    - all baseline arms from S2/S3;
    - Ridge / α selection rules;
    - primary endpoints (ΔR² above all pairs AND above the positional-3-mer / all-triplet arm);
    - success thresholds;
    - and the explicit list of exploratory (non-confirmatory) items.
  - T3 is per S1. T4 is exploratory only (see S10).

- **[T01-S7] [WORDING] "Irreducible 3-body" means only "not explained by a K=2 order-1 mixture". Rename the verdicts.**
  - `calibrate_weft_secant*` tests H₀: non-negative rank ≤ 2 only. tRNA RF00005 pools ~20 isotypes plus bacterial, archaeal and organellar lineages, so K>2 latent subtype mixtures are the natural confounder at 13-22-46 (inference).
  - Rename the verdicts `irreducible_3body*` → `d3_not_K2_mixture*` in code and prose.
  - Recommended: a K=3/4 sweep for the tRNA crystal triples.
  - Fix the `calibrate_weft_secant_excess` docstring (v2:1134): "Δ²=0 ⇒ Q_pair rank-1" is false when I(i;k) or I(j;k) > 0.
  - **v04 F1 = 0.9934:** the decision is `p_iut ≤ 0.05` (v04:120), and Δ_secant does **not** enter it.
    - The rank-4-stem "fix" is the D₃ gate already present in v0.3 (`v03_t2:322-325`), and the mix2 arm was already 0.04 under raw Secant.
    - Attribute the fix correctly. With R=25 per regime, report Clopper-Pearson CIs (for example, FPR 0/25 has an upper 95% bound of 0.14).

- **[T01-S8] [WORDING] Claim discipline in T1 HARPE.**
  - "Leak-free nested CV" must not label the `+0.01793`: its triplets were selected on all of DEV.
  - "15 Bonf-sig" → "≥15 (only the top 15 by G² were calibrated)".
  - Disclose that |S|=1 pruned only 3/71 pairs, and that the WEFT-pruned 68-pair set predicts *worse* than all 171 pairs (0.33383 vs 0.33817).
  - Drop or relabel the top-10% one-sample Secant verdicts (`top10_active_weft_secant`). They are computed on a Berkson-selected sample.
  - The Rule-7 docstring says "AT%" but computes A-fraction.

- **[T01-S9] [WORDING] Vault documentation overstates the seal.**
  - `validation/SBS2|SBS13.tsv.gz` were read at 2026-12-04 11:10:45, 27 s before `SPLIT_PROTOCOL.md` was created (11:11:12); all other validation files keep atime 2026-12-02.
    - This was most likely hashing. It is not a measurement, but it contradicts "NEVER OPENED" (`SPLIT_PROTOCOL.md:5,18`; `v03_t3:6`; handoff L19).
  - `SPLIT_PROTOCOL.md` was modified at 11:36:46, after the v0.3 runs, and first committed *together with* the v0.3 results (`d785243`). It contains outcome-derived counts.
    - "SHA256-locked before any v0.3 run" is therefore unverifiable. Future protocols must be committed before the first real-data run.
  - Disclose:
    - the HARPE `cal` split;
    - the T3 chrY assignment (none);
    - Rfam buckets keyed on `seq_id`, so near-duplicate sequences straddle splits and `SS_cons`/`RF` come from the full seed;
    - that Track 04 (own salts) has used ~half of the Track 01 HARPE/Wong held-out rows as its DEV.

- **[T01-S10] [WORDING] SAM-I / tRNA / plmDCA domain boundary and baseline fairness.**
  - plmDCA has:
    - no sequence reweighting;
    - mode-imputed gaps (q=4, no gap state);
    - two fixed λ values.
  - WEFT's `top_lr_set` was DEV-tuned 250→600 after seeing AUPRC (gain over Marginal +0.070 → +0.087).
  - The AUROC/AUPRC shootout is **unweighted**, so the "M_eff-weighted" label applies only to the crystal-triple tests.
  - On SAM-I, plmDCA also wins **stem-vs-shadow** (AUPRC 0.944 vs WEFT |S|=2 0.909). This contradicts "WEFT-Skeleton owns calibrated pruning" (LAB_NOTEBOOK:158). Restate the boundary as "collider non-moralisation + 3-body (D₃) only".
  - tRNA is saturated for all methods.
  - plmDCA triangle-min also ranks 13-22-46 #2/1,450, and the plmDCA "triangle-min" is a builder-constructed heuristic.
  - 10-25-45, 9-12-23 and 8-14-21 are genuine crystal tertiary contacts (inference). WEFT's `pairwise_only` / `K2_mixture` calls there are misses or uninformative, not successes.
  - `SS_cons` truth is partly covariation-derived (circular), and the PK `p=0.005` values are floors of unweighted permutations.
  - Hard-code a `SS_cons` assertion for the Sprinzl→RF column map. The map was checked against RF00005 `SS_cons` and looks correct, but nothing in the code verifies it.

- **[T01-S11] [WORDING] Wong "3-locus replication".**
  - No triplet is significant in all 3 loci (`replicated_in_all_3_loci: []`).
  - IKBKAP's landscape does not correlate with the others (ρ = 0.067 vs BRCA2, 0.252 vs SMN1, both NS). Report all three correlations, not only BRCA2–SMN1.
  - The ρ p-value treats 35 position-overlapping triplets as independent.
  - The three loci share one DEV variant library. Call it "cross-context concordance", not independent replication.
  - "6 replicate" uses full-DEV (not in-fold) selection.

- **[T01-S12] [WORDING] T3 claim discipline (applies even as non-confirmatory).**
  - `(-4,+1)` is coded as a **4-nt-loop rung** (`v03_t3:138`) but is called a "shadow pruned" in the handoff. That is post-hoc relabelling.
  - The shadow `(-3,+2)` *survives* in SBS2 (45.6, p=7e-7) and is omitted.
  - "Pruned" = non-rejection of min_k Δ²_Y near the Bonferroni threshold, which is a power loss, not evidence of shadowing. Report retention ratios with bootstrap CIs.
  - Case-only Secant verdicts label triplets `irreducible_3body` even when their two-sample D₃^Y is null (e.g. SBS13 `[-3,-4,1]` p=0.63). Gate them on the two-sample test or drop them.
  - "Fires in SBS2, null in SBS13" is a difference in significance. Test the cohort heterogeneity formally.
  - Controls are matched on chromosome × trinucleotide only (upstream). Disclose this, since there is no mappability or repeat matching (Rule 2).
  - The available `cohorts/null/*_ctrl_null` real-genome null panel was not used.

- **[T01-S13] [WORDING] Synthetic-baseline reporting (v01/v02).**
  - The handoff compares plmDCA reg=0.01 *calibrated* with reg=0.001 *oracle*. It omits reg=0.01 oracle-threshold F1 = 1.000 and reg=0.001 calibrated = 0.923.
  - `plmdca_moralizes_collider` uses a lenient 0.5×min_true rule. At reg=0.01 the collider ranks below every true edge.
  - The 5-regime Marginal/plmDCA classifiers are hand-written rules. Disclose the supervised-RF ceilings (0.756 / 0.775).
  - The v02 Jeffreys "FPR 0.02-0.06" omits the pure-3-body Δ² FPR of 0.08-0.10 at N=2-5k.
  - `p_delta2` is calibrated by within-X_k permutation, so it tests conditional independence, not the composite Δ²=0. Add a pure-synergy null row for Δ² FPR.
  - All reported p=0.005 / 0.0099 are resampling floors (B=200 / 100). State this.

### Scope Drift
- None detected: no model auditing, no nucleosome phasing, no CRISPR.

### Go / No-Go
**NO-GO on unsealing `VAL_DEV`.**
- **Clear AUDIT 1 by:** fixing S2-S6 and rerunning on `DEV` only, with S1 ruled on by O.J.R.
- **Expected not to change:** the engines are mathematically sound and the code guards are clean, so neither should need rework.
- **What remains unproven:**
  - that the headline 3-body findings exceed a pairwise-plus-link null and a trivial positional-3-mer baseline;
  - that the T2A / T3 claims escape selection artifacts and burned splits.


### Track 01 `AUDIT 1` Pass 1 — Addendum: O.J.R. Ruling on Holdout Scope (2026-12-04)
- **O.J.R. ruling:** held-out splits are defined **within-track only**. Use of the same files by parent WEFT v1 or by other tracks (Track 03, Track 04) does not burn Track 01's `VAL_DEV`/`VAULT_FINAL`.
- **[T01-S1] re-tagged by the auditor: [BLOCKING] → [WORDING], reduced to within-track disclosure:**
  - (a) T3's chromosome split shares donors between `DEV` and `VAL_DEV`, so donor-level APOBEC activity creates dependence across splits;
  - (b) label the `(2,3,4)` candidate triad (`v03_t3:219`) as Track-03-informed, as hypothesis provenance.
  - The cross-track and v1 burn findings are withdrawn. T3 stays eligible for `VAL_DEV`.
- **[T01-S9] trimmed:** the Track 04 overlap disclosure is withdrawn. The remaining items are unchanged:
  - the validation-file read versus "never opened";
  - the protocol edited after results;
  - HARPE `cal`, chrY, and Rfam `seq_id` buckets.
- **Verdict unchanged: NO-GO on unsealing `VAL_DEV`** until T01-S2 to S6 are fixed and re-verified on `DEV`.


---

---

<!-- upstream weft-hillclimb/docs/audit/AUDIT_LOG.md L1093..L1215 -->
## Track 01 (`01_weft_skeleton`) — `AUDIT 1`, Pass 2 — 2026-12-04 — Verdict: **NO-GO today; it becomes GO for T1, T2B and T3 once the builder commits a pre-registration addendum resolving T01-S14** (documentation only; no DEV rerun)

- **Audited:** frozen `6fe0f1a` with handoff `HANDOFF_01_WEFT_SKELETON_AUDIT_1_PASS2.md` (committed `85787d7`; `git diff 6fe0f1a 85787d7` on the track touches only `LAB_NOTEBOOK.md`, `STATUS.md` and the new `verify_handoff_parity.py`). Prior steers: Pass 1 T01-S1..S13 plus the O.J.R. holdout-scope addendum. Waivers in `AUDIT_STATE.md`: none for Track 01.
- **Read in full:**
  - `v05_s2_s3_stress.py`, `verify_handoff_parity.py`, `VAL_DEV_PREREGISTRATION.md`, the Pass-2 handoff;
  - the `7dad4c6..6fe0f1a` diffs of `v01`, `v02`, `v03_t1..t4`, `v04`, `weft_skeleton_v2.py` and `SPLIT_PROTOCOL.md`;
  - the `LAB_NOTEBOOK.md` / `STATUS.md` diffs.
- **Read in part:** all 8 result JSONs (every handoff §1–§3 number checked against them); `v01_skeleton_synthetic.py` (`gen_synergy_triplet`).
- **Not read:** unchanged parts of `v01`–`v04` (audited in Pass 1); `v02_skeleton_gates.py` body; `docs/DEV_INSIGHTS.md`; `tracks/01_weft_skeleton.md`; the builder's internal-review transcript (subagent `b4d57b5d`).
- **Auditor actions (all read-only with respect to the repo):**
  - ran `verify_handoff_parity.py`: 68/68 PASS;
  - `stat` on sealed files; `sha256sum` on DEV-side and null-panel files only;
  - a DEV-row-only inspection of the PCAWG null panel behind the script's own chromosome guard;
  - timing forensics on JSON run windows;
  - **independent DEV-only rerun of the committed `v05_s2_s3_stress.py`** (SHA256 `c50e8b0b…`, identical to `6fe0f1a`). The module was imported unmodified, `PYTHONDONTWRITEBYTECODE=1`, and output went to the auditor scratchpad only. It reproduced `results/v05_s2_s3_stress_dev.json` **exactly** (0 differing values excluding `elapsed_seconds`).
- **Inference:** the claim that pseudo-label versus real-control calibration cannot detect case-control confounding is standard reasoning. The p≈0.01 incompatibility in T01-S16 is my own computation.

### Vault Seal: **PASS (code and artifact level)**
- **No Track 01 script references a sealed path.** The `harpe_dpr_cell_val_dev|vault_final|cal`, `cohorts/validation` and `VAL_DEV` chromosome/bucket ranges are only ever *excluded*.
- **Every loader keeps its first-line DEV guard.** This includes the new null-panel loader (`v03_t3:100`, which reuses `load_pcawg_dev_only`) and v05's HARPE (`dev_seq_set`) and Wong (`bucket >= 50`) guards.
- **No JSON contains VAL_DEV or VAULT_FINAL measurements.** All four DEV-side SHA256s match `SPLIT_PROTOCOL.md` §2.
- **atime:**
  - `validation/SBS2|SBS13` are still at 11:10:45 (the disclosed hashing read); all other `validation/*` files are at 2026-12-02.
  - The HARPE `val_dev`/`vault_final`/`cal` manifests are at 2026-12-04 09:05:48, before Pass 1 and from an upstream or cross-track read (out of scope per the O.J.R. ruling).
  - `null/SBS2|SBS13_ctrl_null` were read at 14:32:05, which is Track 01's T3 run. That is DEV rows only by code, but the file physically holds VAL_DEV rows, like `discovery/`.
  - **Caveat:** on a `relatime` mount, atime cannot reveal reads within 24 h of the last update, so the seal rests on code review.

### Verification of Pass-1 Steers
| Steer | Tag | Pass-2 status |
|---|---|---|
| T01-S1 | WORDING (O.J.R.) | **Resolved.** Donor-sharing and control-matching disclosures in `SPLIT_PROTOCOL` §4.4, the pre-registration §1/§3.3, the `v03_t3` docstring and the JSON `provenance_disclosures`. `(2,3,4)` is tagged `Track-03-informed` in code and JSON. |
| T01-S2 | BLOCKING | **Resolved in substance.** Under `Y_res_pair`: real HARPE has 24/969 Bonferroni-significant triplets (max G² 560.5, threshold 65.27) against 0/969 under the isotonic and logistic pairwise+link nulls (max 56.3 / 55.6, about the expected χ²₂₇ maximum over 969 tests). Wong: BRCA2 10, IKBKAP 1, SMN1 17 out of 35, against 0/35 in all 6 nulls (max 44.5–53.2; threshold 54.22). The independent-half order-2 null gives 0/171 (max 26.8). The raw-scale oracle-fail fires on the predictive side (IKBKAP null all-35 linear ΔR² +0.253 → monotone −0.006). Residue: see T01-S17. |
| T01-S3 | BLOCKING | **Resolved by narrowing the claims.** All required arms are present with inner-3-fold-tuned α: 17 contiguous 3-mers, 20×random-10/5, in-fold selection, and Wong all-35. HARPE: WEFT-pair17 (+0.02066) ties 17-contig (+0.02113), and the "beats 3-mers" claim is withdrawn, which is correct. "WEFT selection beats the trivial all-triplet arm" now holds **only for SMN1** on the monotone scale (+0.04327 vs +0.02919). BRCA2 all-35 wins (+0.0416 vs +0.0317), and so does IKBKAP. The pre-registration scopes E2.2/E2.3 accordingly. Residue: T01-S17. |
| T01-S4 | BLOCKING | **Resolved.** Seven JSONs were regenerated after their own scripts *and* imported modules last changed (run start = mtime − `elapsed_seconds`). `v05_s2_s3_stress_dev.json` was not: its run started before its own last save (T01-S15). The auditor's independent rerun of the committed code nevertheless reproduces it exactly. Parity 68/68 PASS, but the checker is weak (T01-S18). |
| T01-S5 | BLOCKING | **Resolved (Option b).** T2A is withdrawn from confirmatory use in the JSON (`confirmatory_status`), `SPLIT_PROTOCOL`, and the pre-registration §1/§4. The Berkson-selection diagnostic and gene-clustered bootstrap were added. Their wording is overstated (T01-S18). |
| T01-S6 | BLOCKING | **Partially resolved.** The plan is committed in `6fe0f1a` with no VAL_DEV read. It has the frozen T1 lists (they match `v05` `top10_pair_res` and all 9 non-contiguous triplets exactly), the Wong in-fold procedure, all arms, `ALPHA_GRID`, dual scales, thresholds and an exploratory list. **Gaps remain:** T01-S14. |
| T01-S7 | WORDING | **Resolved.** There are no `irreducible_3body` strings in any script or JSON. The v2 docstring is fixed; the F1 is attributed to the D₃ gate; Clopper-Pearson CIs are given (0/25 → [0, 0.137]). In the K=3/4 sweep, 13-22-46 rejects K=3 (p=0.0099, the B=100 floor) and K=4 (p=0.0297). |
| T01-S8 | WORDING | **Resolved.** CV relabelled (`..._fulldev_selected_fixed_alpha10`), top-10% Berkson tag, docstring fixed, 3/71 pruning and 0.33383 < 0.33817 disclosed. |
| T01-S9 | WORDING | **Resolved.** "NEVER OPENED" is replaced by "UNPARSED" plus the 11:10:45 hashing disclosure, the 11:36:46 edit / `d785243` commit timing, and the HARPE `cal`, chrY and Rfam `seq_id` disclosures. |
| T01-S10 | WORDING | **Resolved.** `SS_cons`/`RF` assertions in `v03_t4` and `v04`; T4 is exploratory; boundary restated; plmDCA wins on SAM-I stem-vs-shadow (0.9443 vs 0.9091) and all-long-range (0.823 vs 0.7843) are disclosed. Minor: the T4 JSON itself carries no exploratory flag. |
| T01-S11 | WORDING | **Resolved.** "Cross-context concordance" caveat in code and JSON; all three ρ reported (0.791 / 0.2518 / 0.0672); 0 triplets in all 3 loci. |
| T01-S12 | WORDING | **Resolved, with residue (T01-S18).** Covered: null panel, retention CIs, `(-3,+2)` reported (G² 45.61, p 7.1e-7), two-sample gating (SBS13 `[-3,-4,1]` gated out), heterogeneity p = 0.1493, and the matching disclosure. |
| T01-S13 | WORDING | **Resolved as disclosure, but the new row exposes a finding:** T01-S16. |

### Mathematical / Code Verification of New Machinery (No Steer)
- **`SchurFoldGram`** is an exact block-Schur solve of the ridge normal equations with an unpenalised intercept; the 1e-8 jitter is negligible.
- **Inner folds:** each takes contiguous thirds of an explicitly permuted `tr`, so there is no outer-fold leakage.
- **Isotonic stages** are fit on training-side predictions only, and the in-fold D₃ selection uses `s7[tr]`/`seqs[tr]` and inner-OOF residuals only.
- **The 27-column triplet block** (products of drop-first dummies) is exactly the 3×3×3 interaction contrast; together with the 9-column pair blocks the parameterisation is correct.
- **T3 heterogeneity null:** the pooled conditional law at each cohort's own N_ijk is a valid calibration for |ΔD₃^Y|.

### New Steers
- **[T01-S14] [BLOCKING] Complete `VAL_DEV_PREREGISTRATION.md` with a committed addendum before any `VAL_DEV` byte is parsed.** This is a documentation fix only.
  - **(a) E3.2 is ill-posed, and as written it already fails on `DEV`.**
    - The retention ratio min_k Δ²_Y / G²_uncond sits near 0.8–0.9 for noise-level pairs by construction, so comparing "median stem retention > median shadow retention" pits strong rungs against noise.
    - DEV SBS2: the stem median is 0.785 (all 8 rungs) or 0.789 (the 4 named core rungs), against a shadow median of 0.797, so the endpoint fails. SBS13 passes (0.837 / 0.864 vs 0.798).
    - The endpoint does not say which rungs and shadows enter the medians.
    - **Replace it** with a well-posed criterion that names exact pair lists. For example: the 4 named rungs survive |S|=1 Bonferroni in both cohorts AND at most k of the 6 named shadows do. Or a rung-vs-shadow contrast restricted to pairs with Bonferroni-significant G²_uncond.
  - **(b) Freeze execution.**
    - Name the `VAL_DEV` runner script(s) and commit them, or their SHA256, before unsealing.
    - Fix every seed: outer CV splits, random-triplet draws, null simulation, Jeffreys/heterogeneity/retention bootstraps. For example, reuse DEV seeds 501/502/304–306.
    - Declare a single execution, with every endpoint reported whatever its outcome.
  - **(c) E1.1:** state the significance level for "≥ 8/10 of the frozen DEV top-10". Bonferroni 0.05/969 is recommended. Naive power at the halved N is ≥ 0.81 for each of the 10, before winner's-curse shrinkage.
  - **(d) Decision rule:** a target counts as confirmed only if all of its primary endpoints pass. No endpoint may be substituted, and secondary or diagnostic arms (E1.3, IKBKAP, linear scale, frozen-model transfer) cannot rescue a failed primary.
  - **(e) Lock the null-panel inputs used by E3.1** in `SPLIT_PROTOCOL.md` §2:
    - `null/SBS2_ctrl_null.tsv.gz` `3eba2bfd92456c62214ba23913b687740f3aaf5b4a6ce1d8ee1e754254dc2a1b`;
    - `null/SBS13_ctrl_null.tsv.gz` `b1b218e04cd83fe6fa19b61148cc9a5833dc16ddbb0d20cc65fe404cd4ce5fc9`.

- **[T01-S15] [WORDING] Provenance of `v05`: cleared by the auditor's reproduction, but the freshness check is blind to it.**
  - Run-start forensics (JSON mtime − `elapsed_seconds`) show the run that wrote `v05_s2_s3_stress_dev.json` began ≤ 14:09:37, *before* `v05_s2_s3_stress.py` was last saved (14:10:12). It also predates the 14:26:35 docstring/verdict-string edits to its imports.
  - The auditor's rerun reproduces the JSON exactly, so this is not a Rule-6 violation. However, "freshly regenerated from this exact commit" was not literally true and was unverifiable from the builder's own checks.
  - **Required:** record `git rev-parse HEAD`, the dirty-tree flag and the SHA256 of each script and imported module inside every result JSON. Make the parity checker compare run *start* time against script **and** import mtimes.

- **[T01-S16] [WORDING] The composite pure-synergy Δ² null shows anti-conservatism, and the handoff cites literals no committed script produces.**
  - Committed `v01` (Z₄ parity, N = 2000, 200 reps): within-X_k permutation FPR 0.095 (Clopper-Pearson 95% [0.058, 0.144]) and χ²₉ 0.090 [0.054, 0.139]. Both CIs exclude 0.05.
  - The handoff and `LAB_NOTEBOOK` Entry 006 cite an "independent n_reps=1000 check 0.047, mean 2NΔ = 9.000". That check is produced by no committed script or JSON. It is statistically incompatible with the committed 19/200 (two-sample p ≈ 0.01, auditor computation). A 3-decimal mean of exactly 9.000 is implausible as a Monte Carlo estimate (SE ≈ 0.13).
  - **Required:**
    - Remove those literals, or commit the code and JSON that produce them.
    - State that `p_delta2` / Δ²_Y Bonferroni survival is anti-conservative when D₃ is large. T3 rung "survival" and T1 |S|=1 retention mean "conditional dependence given the best single k", not "direct edge".
  - Also: the handoff's "Kish N_eff = 5,500" matches no JSON. JSON `kish_gene_effective_n = 5263.2` is computed over all 108,855 donors (10,044 genes), while the GT-only bootstrap uses 10,029 genes.

- **[T01-S17] [WORDING] S2/S3 claim discipline.**
  - **The D₃-scan oracle-fail never fired.** Under the old `Y_res_add` residualiser the pairwise+link nulls also give 0/969 on HARPE (max 63.11 < 65.27) and ≤ 1/35 on Wong. At the fitted link strengths the hypothesised mirage is absent rather than "removed" by `Y_res_pair`.
  - **The nulls belong to the residualiser's own model class**, Isotonic∘Ridge(O1 + pairs), so `Y_res_pair` 0/969 is a calibration check rather than a stress test. Each link has a single null draw. Multi-latent (≥ 2-D) nonlinear links are untested.
  - **Claim wording:** "D₃^Y exceeds a single-index monotone-link pairwise null". Do not say "irreducible" or "mirage-free".
  - **E2.2 is scale-dependent.** On the linear scale SMN1 all-35 (+0.0535) beats WEFT-pair5 (+0.0508). The linear all-35 gain is partly link absorption (null gains +0.003 / +0.017), which justifies the monotone primary. Disclose it.
  - **The IKBKAP monotone collapse is not Ridge overfit.**
    - On the linear scale WEFT-pair5 gains +0.044 and random-5 gains +0.022.
    - On the monotone scale they fall to −0.090 and −0.043, below the O1-only base (0.650).
    - This is an artifact of the isotonic transfer: the isotonic map is fit on inner-OOF sub-model predictions and applied to full-refit predictions, which breaks on a step-like target. Caveat the monotone scale wherever the target is zero-inflated.
  - **HARPE α:** the tuned α hits the grid floor (0.1) on every real arm. The 17c+nc10 arm picks α = 20–80, so its "+0.0002 above 17-contig" confounds the non-contiguous terms with stronger shrinkage under the shared penalty.
  - **BRCA2:** all-35 beats WEFT-pair5 (+0.0416 vs +0.0317). The BRCA2 claim is "beats random and pairwise nulls", not the trivial baseline.

- **[T01-S18] [WORDING] Residual T3, T2A and parity-checker items.**
  - **T3 "real-genome null panel" is mislabelled.** The DEV null panel is exactly the discovery controls with random pseudo-labels: N = `n_controls` (SBS2 74,391; SBS13 58,110), every row is found among the discovery controls, and label 1 equals the case count. E3.1 validates statistical calibration only and cannot detect case-control confounding (Rule 2). Rename it "control-vs-control pseudo-label calibration".
  - **Retention CIs** bootstrap only the observed best-k table (k is not re-selected), so they are optimistic.
  - **SBS2 `[-4,-5,+2]`** is labelled `d3_not_K2_mixture` at unadjusted p = 0.044 / 0.0498 among 7 candidates. Flag the multiplicity.
  - **VAL_DEV includes chrX** (hemizygous in males, different replication context). Disclose it.
  - **T2A Berkson diagnostic:** the null OR 0.1596 lies *outside* the observed gene-cluster CI [0.1294, 0.1475], so the observed −1/+5 seesaw is stronger than additive selection alone. The null D₃ (1728) exceeds the observed value. It is a single null draw, and the selected-pool marginals are not shown to match. Replace "reproduces" with "approximately reproduces (OR) / exceeds (D₃)".
  - **The parity checker is too weak:**
    - substring matching lets short tokens such as `1.0` pass trivially;
    - it checks JSON → handoff only;
    - it misses uncommitted literals (the S16 items);
    - freshness ignores imports and run-start time (S15).
  - **T4:** add an `exploratory` flag to `v03_t4_rfam_triples_dev.json`.

### Scope Drift
- None.

### Go / No-Go
**NO-GO on unsealing `VAL_DEV` until T01-S14 is committed; then GO for confirmatory targets T1 (HARPE), T2B (Wong 2018 BRCA2/SMN1, with IKBKAP secondary) and T3 (PCAWG APOBEC3A, carrying the O.J.R. donor-sharing caveat).**
- **Blockers since Pass 1:** all five are resolved in substance.
  - The anti-mirage, trivial-baseline, T2A-withdrawal and regeneration work holds up. The regeneration is confirmed by exact independent reproduction of `v05`.
  - The claims have been honestly narrowed: HARPE no longer claims to beat positional 3-mers, and "beats all-triplets" is claimed for SMN1 only.
- **What blocks now:** only the pre-registration, which must be unambiguous and execution-frozen before any held-out row is read (T01-S14).
  - This needs no new DEV computation.
  - A short Pass-3 document check of the addendum commit, or O.J.R. sign-off, suffices.
- **[WORDING] items:** T01-S15 to S18 should be fixed in the same commit, but they do not gate unsealing.
- **`VAULT_FINAL`:** remains sealed and is out of scope until `AUDIT 2`.


---

---

<!-- upstream weft-hillclimb/docs/audit/AUDIT_LOG.md L1216..L1321 -->
## Track 01 (`01_weft_skeleton`) — `AUDIT 1`, Pass 3 (diff-only) — 2026-12-04 — Verdict: **GO for the single execution of `v06_val_dev_confirmatory.py --confirm-audit1-go` (T1, T2B, T3), subject to the run conditions below**

- **Audited:** commit `4ee71fc`, with handoff `HANDOFF_01_WEFT_SKELETON_AUDIT_1_PASS3.md`. This is a diff-only check against `6fe0f1a`. On Track 01, `git diff 6fe0f1a 4ee71fc` touches only:
  - `LAB_NOTEBOOK.md` and `STATUS.md`;
  - `splits/SPLIT_PROTOCOL.md` and `splits/VAL_DEV_PREREGISTRATION.md`;
  - the new `scripts/v06_val_dev_confirmatory.py`;
  - `scripts/verify_handoff_parity.py`.

  Prior steer under test: T01-S14 [BLOCKING]. Residues under test: T01-S15..S18 [WORDING]. `AUDIT_STATE.md` has no Track 01 waivers.
- **Read in full:**
  - `v06_val_dev_confirmatory.py` (1,019 lines);
  - `verify_handoff_parity.py`;
  - the Pass-3 handoff;
  - the `6fe0f1a..4ee71fc` diffs of `VAL_DEV_PREREGISTRATION.md`, `SPLIT_PROTOCOL.md`, `LAB_NOTEBOOK.md` and `STATUS.md`.
- **Read in part:**
  - `v03_t1_harpe_dpr.py` (DEV manifest and replicate loaders, `y` definition);
  - `v03_t3_apobec3a_hairpins.py` (DEV loader, survival, null-panel and Bonferroni-7 code by grep);
  - `v05_s2_s3_stress.py` (Wong loader and seeding);
  - the `v05` and `v03_t3` DEV JSONs (frozen lists, stem/shadow survival, null-panel counts).
- **Not read:**
  - the bodies of the 6 imported modules beyond the parts above (they are byte-identical to `6fe0f1a`, audited in Pass 2);
  - `docs/CROSS_FEED_NOTES.md`;
  - the non-Track-01 files in the commit (Tracks 03/04/05/06/07/09/10 and `tier2_lab`);
  - `docs/DEV_INSIGHTS.md`.
- **Auditor actions (read-only with respect to the repo):**
  - `git diff`/`git show` blob-identity checks and `sha256sum` of the runner, its imports and the null panels;
  - `stat` on sealed files;
  - ran `verify_handoff_parity.py` (`python -B`);
  - one DEV-bucket-only scan of `psi_9nt.txt` behind a `bucket >= 50: continue` first-line guard, to test the loader difference below.
  - Nothing was written to the repo except this entry, and no bytecode was written.

### Byte-identity and seal: **PASS**
- **v01..v05 code and JSONs are unchanged.**
  - `git diff 6fe0f1a HEAD` is empty for `v01`–`v05` scripts, `weft_skeleton*.py` and `results/`. Every `results/*.json` has the same blob hash at `6fe0f1a`, at `HEAD` and on disk.
  - The Track 01 working tree is clean.
  - The on-disk SHA256 of the runner and of all 6 imports equals both the committed blobs and the values locked in pre-registration §4. The import hashes also equal their `6fe0f1a` blobs.
- **Locked inputs match.** Both null-panel SHA256s on disk match `SPLIT_PROTOCOL.md` §2. The HARPE `val_dev` manifest and rep1/rep2 hashes in `LOCKED_INPUT_SHA256` match §2.
- **VAL_DEV is not read except by `v06` after the flag.**
  - `v06` reads `VAL_DEV` only after `--confirm-audit1-go` and the existing-output check.
  - `--dry-run-check` calls only `collect_provenance()` (git plus script hashes), so no data file is opened.
  - The imported modules have no import-time I/O (all are guarded by `__main__`).
  - No `results/v06_*.json` exists.
- **VAULT_FINAL stays sealed.**
  - No path to it, or to HARPE `cal`/`vault_final` or `cohorts/validation/`, is opened.
  - Every loader's first data statement is the VAL_DEV inclusion guard: HARPE `seq not in val_dev_set`, Wong `not (50 <= bucket < 75)`, and PCAWG `chrom not in {even autosomes, chrX}`.
- **atime:** unchanged since Pass 2 (`validation/SBS2|13` 11:10:45; HARPE manifests 09:05:48; null panels 14:32:05). The same `relatime` caveat applies: the seal rests on code review plus the absence of output.

### T01-S14 [BLOCKING] — **RESOLVED**
| Item | Verification |
|---|---|
| (a) E3.2 | **Resolved, and well-posed.** E3.2 now names 4 core rungs and 6 shadows. The rule is all 4/4 core rungs at `p_min_delta2_y <= 0.05/91` in both cohorts, AND at most 1/6 shadows in each. The code matches (`T3_CORE_STEM_RUNGS`/`T3_OFF_DIAG_SHADOWS`; `e32_pass` at `v06:930`). The survival statistic is the DEV one (min over k of Δ²_Y, χ²₉, α = 0.05/91; `v03_t3:143,174,205`). DEV claim checked against `v03_t3_apobec3a_dev.json`: SBS2 core p = 2.99e-25 / 4.13e-60 / 1.64e-4 / 5.12e-10 (4/4), with shadows surviving only `(-3,+2)` (7.1e-7), so 1/6; SBS13 core 4/4 and shadows 0/6. The "≤ 1/6" allowance is DEV-informed, which is legitimate tuning on DEV. |
| (b) Frozen execution | **Resolved.** The runner is committed and SHA-locked, together with its 6 import hashes. Seeds are fixed: 501; 502 + 17·locus, with Jeffreys at +1000; 304/305/306. These match the DEV seeding in `v05:389,430`. There is a single invocation behind a flag and a refusal to overwrite. Every endpoint is written whatever the outcome. **Equivalence with DEV:** the HARPE loader matches `v03_t1:86–118` (manifest `len==19`, `parts[1]`, DNA ≥ 50, `parts[6]`, mean of `log2(score+1)`). The PCAWG loader matches `v03_t3:89–111` apart from the chromosome set. The Wong loader differs from `v05` in one respect: it keeps rows whose SE fails to parse and imputes the median. The auditor's DEV-only scan found zero such rows (N 8,074 / 8,036 / 7,806 under both loaders), so the difference is immaterial. |
| (c) E1.1 levels | **Resolved.** The pre-registration and the code agree: ≥ 10 at 0.05/969; ≥ 8/10 of the frozen top-10 at 0.05/969; ≥ 3/9 of the frozen non-contiguous triplets at 0.05/9; nulls ≤ 1 and max G²_null < 0.25·max G²_real. The frozen lists in `v06:141–148` equal `v05` `top10_pair_res` and `top10_sig_noncontiguous_pair_res` exactly. The offsets (genomic − 17) and the junction test (offset 0 or 18) are correct. |
| (d) Decision rule | **Resolved.** The rules are T1 = E1.1 ∧ E1.2; T2B = E2.1 ∧ E2.2 ∧ E2.3 ∧ E2.4; T3 = E3.1 ∧ E3.2 ∧ E3.3. The no-rescue list is explicit. Each `eXX_pass` expression was checked line by line against the pre-registration text for E1.1–E3.3, and all agree, including E2.1 (χ² ∧ Jeffreys; null mean ≤ 0.5 and max ≤ 1), E2.2/E2.3 margins, E2.4 ρ ≥ 0.50, E3.1 (≤ 1/91 pairs at χ²₉ and 0/7 triplets at χ²₂₇) and E3.3 (SBS2 `[-4,+1,+2]`, 0.05/7 ∧ boot p ≤ 0.05). |
| (e) Null-panel lock | **Resolved.** Both SHA256s are in `SPLIT_PROTOCOL.md` §2, match disk, and are re-verified at runtime by `verify_locked_inputs()`. |

### T01-S15..S18 [WORDING] — **Resolved, with minor residue (T01-S20)**
- **S15: resolved.**
  - `v06` writes `git_head`, `workspace_dirty` and 7 SHA256s.
  - The checker now uses run start time against both scripts and imports for `v01`–`v04`. `v05` is explicitly exempted with a note citing the auditor's reproduction.
- **S16: resolved.**
  - The pre-registration and handoff cite the committed composite Δ² FPR of 0.095 [0.058, 0.144] and the χ²₉ FPR of 0.090 [0.054, 0.139], with the anti-conservatism caveat.
  - Kish is given as 5263.2.
  - Entry 006 keeps the old literals, but only inside an explicit "SUPERSEDED" note.
- **S17: resolved** in the pre-registration §1 table and E1.3. That covers single-index wording, E2.2 scale dependence, the IKBKAP isotonic-transfer artifact, the α floor and confounding, and BRCA2 scope.
- **S18: resolved**, except that the T4 JSON flag was declined to preserve byte-identity. That is acceptable, because T4 is marked exploratory in the pre-registration §5 and in `SPLIT_PROTOCOL` §4.5.
  - The pseudo-label rename is applied in `SPLIT_PROTOCOL`, the pre-registration and the `v06` key names.
  - chrX, fixed-k CIs and `[-4,-5,+2]` multiplicity are disclosed.
  - The Berkson wording is corrected.
  - The checker now uses contextual regexes.
- **Parity checker:** 26/26 PASS (exit 0).

### New Steers
- **[T01-S19] [WORDING] One-shot execution hygiene.** The runner *records* provenance but does not *enforce* it.
  - It never compares its own hash or the import hashes against the locked values, and it never refuses on `workspace_dirty`.
  - The overwrite seal only takes effect once output has been written successfully. A crash mid-run leaves no output and allows a re-run.
  - Changing the code now would change the locked SHA, so no code change is asked for. The two points are handled as run conditions instead, listed under Go / No-Go below.
- **[T01-S20] [WORDING] Documentation residue.**
  - (i) LAB_NOTEBOOK Entry 007 and the checker docstring say retracted literals are checked "across … `LAB_NOTEBOOK.md`". The code scans only the Pass-3 handoff and the pre-registration.
  - (ii) Entry 006 line 191 still says the Berkson null is "reproducing observed", and that phrase is not in its superseded list.
  - (iii) The DEV JSON key `real_genome_null_dev` keeps the old name, an accepted byte-identity trade-off. Note the rename in the AUDIT 2 handoff.
  - Fix these in the post-run commit; they do not gate.
- **Power note (auditor inference, not a steer):** several primaries sit close to their thresholds on DEV. The builder should expect real failure risk, which the strict rule correctly does not soften.
  - SBS2 `(-5,+3)` p = 1.6e-4 and SBS13 `(-5,+2)` p = 8.5e-5, against α = 5.5e-4. SBS2 shadow `(-4,+3)` p = 1.4e-3 could push the shadow count to 2/6.
  - The weakest frozen HARPE top-10 entries had a naive power of about 0.81 at the VAL_DEV N (Pass-2 computation, before winner's-curse shrinkage).

### Scope Drift
- None. The `docs/CROSS_FEED_NOTES.md` §2 junction/interior diagnostic is secondary only and cannot rescue a primary.

### Go / No-Go
**GO: execute `python -u workspaces/01_weft_skeleton/scripts/v06_val_dev_confirmatory.py --confirm-audit1-go` exactly once, for confirmatory targets T1 (HARPE), T2B (Wong 2018; IKBKAP secondary) and T3 (PCAWG APOBEC3A, with the O.J.R. donor-sharing and chrX caveats).** Binding run conditions (T01-S19):
1. **Before the run:**
   - run it from a checkout whose Track 01 tree is clean;
   - run `verify_handoff_parity.py` immediately beforehand, and it must pass 26/26;
   - the output JSON must then show `workspace_dirty: false`, the 7 locked SHA256s and `git_head`.
   - A run whose provenance does not meet these conditions is reported as a protocol deviation. It is not silently re-run.
2. **If an attempt aborts:** log any aborted or crashed attempt in `LAB_NOTEBOOK.md`, with its stdout and the reason. A re-run is allowed only with byte-identical code, seeds and inputs; the pipeline is deterministic, as the Pass-2 exact reproduction of `v05` showed. Any code change after an abort needs a new auditor pass before re-execution.
3. **After the run:**
   - commit the output JSON unedited;
   - report every endpoint verbatim under the all-primary rule, including failures;
   - make no post-hoc endpoint substitution or added analysis claimed as confirmatory.
4. **`VAULT_FINAL`** stays sealed and out of scope until `AUDIT 2`.


---

---

