# Lab Notebook — `01_weft_skeleton` (`WEFT-Skeleton`)

> **Exclusive log for Chat 1 (`workspaces/01_weft_skeleton/`).** Sibling chats may read this freely; only Chat 1 writes here.
> Log every iteration (`v0.1`, `v0.2`, ...), Pythagorean exactness residual, null/oracle-fail result, fresh internal code-review fix, and "Stone's Throw" check.

---

## Entry 000 — 2026-12-04 — Workspace Initialized
- Ready to build `v0.1` 5-regime synthetic gate (`workspaces/01_weft_skeleton/scripts/v01_skeleton_synthetic.py`).
- Flagship zero-phylogeny `v0.3` `DEV` testbeds already identified: local **HARPE DPR** (`DEV 121,930`, `60–68` FWER long-range pairs), Human 5'SS (`[-3..+6]` + `Wong 2018`), and APOBEC3A hairpins (`~/data/weft_shared/pcawg/`).


---

## Entry 001 — 2026-12-04 — `[01_weft_skeleton]` `v0.1` — Synthetic 5-Regime Exactness, Calibration & Baseline Gate (`ALL GATES PASS`)

- **Core Implementation:**
  - [`scripts/weft_skeleton.py`](scripts/weft_skeleton.py): Vectorized $4\times 4\times 4$ exact Pythagorean CMI decomposition ($I(X_i; X_j \mid X_k) = \Delta_{ij\mid k}^{(2)} + D_3(i,j,k)$ and total multi-information identity), exact $e$-flat log-space SQUAREM IPF + Fréchet/LP facial reduction (Fienberg & Rinaldo 2012), $O(1)$-in-$N$ exact Fisher–Yates within-$X_k$ stratified permutation sampler (`sample_4x4_fixed_margins` / `permute_within_k_tables`), parametric $Q_{\text{pair}}$ bootstrap for $H_0: D_3 = 0$, and 5-regime (+ null) classifier.
  - [`scripts/v01_skeleton_synthetic.py`](scripts/v01_skeleton_synthetic.py) $\to$ [`results/v01_gate_summary.json`](results/v01_gate_summary.json) (68.0s total wall time).

- **Two Crucial Algorithmic & Mathematical Discoveries During `v0.1` Hillclimb:**
  1. **Exact $e$-Flat Log-Space Acceleration:** Naive probability-space SQUAREM left the log-linear submanifold $\mathcal{E}_{[ij][jk][ik]}$ and introduced a $5.6 \times 10^{-12}$ 3-body residual. Moving SQUAREM into log-space (with an overflow-safe `u_min > -500` guard) keeps every iterate identically on the affine $e$-flat manifold $\mathcal{E}_{[ij][jk][ik]}$, collapsing worst-case $L=20$ residual to **`6.10e-14`**.
  2. **Polytope Zero-Face Facial Reduction for 95%-Conserved Tables:** Across 500 random 95%-conserved skewed tables at $N=500$, **74% (`371/500`)** fell onto non-trivial zero-faces of the 2-way marginal polytope (all three 2-way marginals $>0$, yet forced to $0$ by marginal conservation), stalling standard IPF at $O(1/t)$ (`pyth_res = 3.55e-4`). Adding vectorized Fréchet bound tightening + exact HiGHS LP facial reduction collapsed worst-case residual across all 2,000 skewed tables to **`2.23e-15`** (11 orders of magnitude improvement!).
  3. **Exact $O(1)$-in-$N$ Within-$X_k$ Permutation:** Sequential vectorized `rng.hypergeometric` draws sample the exact Fisher–Yates fixed-margin distribution identically to length-$N$ array permutation in $O(1)$ independent of $N$ (~1,000× speedup).
  4. **Boltzmann Additive-Logit OR-Gate Collider:** $\text{logit}\,P(X_k \in \text{Pur} \mid a,b) = -\frac{\beta}{2} + \beta\mathbf{1}[a\in\text{Pur}] + \beta\mathbf{1}[b\in\text{Pur}]$ gives exact population $I(i;j)=0$, exact $D_3=0$ (normalization $-\log Z(a,b)$ is purely 2-way!), and strong $\Delta_{ij\mid k}^{(2)} = 0.0589$ nats — cleanly distinguishing additive-logit colliders ($D_3=0$) from hard Boolean OR-gates ($D_3 > 0$).

- **Gate Results (`results/v01_gate_summary.json`, post-review re-run):**
  - **Gate (i) — Exactness & $L=20, N=5{,}000$ Simultaneous Graph Recovery (`3,420` ordered triplets):**
    - `max |CMI - (Delta2 + D3)| = 6.101e-14` (`< 1e-12` PASS); `max |Multi - Sum| = 6.095e-14` (`< 1e-12` PASS).
    - `WEFT-Skeleton` direct edges: **`F1 = 1.0000`** (`TP=12, FP=0, FN=0`), colliders: **`[(9, 10, 11)]`**, synergies: **`[(15, 16, 17)]`** (exact Bonferroni $B=25{,}000$ $Q_{\text{pair}}$ bootstrap).
    - `Marginal WEFT` direct edges: `F1 = 0.7273` (`FP = 9` indirect chain & hairpin diagonal shadows; blind to collider & synergy).
    - `plmDCA` (`reg=0.01`, 19-perm calibrated): `F1 = 0.8276` (`FP = 5`, including `(9,10)` moralized collider & `(16,18)` conserved noise); `plmDCA` (`reg=0.001`, low-reg): calibrated `F1 = 0.9231` (`FP = 2`: `(9,10)` & `(18,19)`), and even **oracle-threshold** `F1 = 0.9600` (`FP = 1`: `(9,10)`) because moralized collider score **`1.1112 > 0.9123`** (weakest true edge)! Blind to synergy `[15,16,17]` (`max score = 0.0698`).
  - **Gate (ii) — Exact Within-$X_k$ FWER Calibration & Oracle-Fail Proofs ($R=200$, $M=5$ family):**
    - `skewed_N500` (95%-conserved, structural zero at `T`): `max_pyth_res = 2.23e-15`; `WY-CMI FWER = 0.055`, `WY-Delta2 FWER = 0.045` vs. Oracle-Fail `Pearson(active-df) = 0.205`, `unstratified perm = 1.000`.
    - `skewed_N5000`: `max_pyth_res = 2.23e-15`; `WY-CMI FWER = 0.050`, `WY-Delta2 FWER = 0.025` vs. Oracle-Fail `Pearson(active-df) = 0.270`, `unstratified perm = 1.000`.
    - `sparse_N100` (Koehler–Larntz sparse $G^2$ regime, $E[n]=1.56$): `WY-CMI FWER = 0.025` vs. Oracle-Fail `G2(active-df) = 0.245`, `G2(df=36) = 0.245` (~10× inflation!).
  - **Gate (iii) — 5-Regime (+ Null) Confusion Matrix ($300$ independent $N=5{,}000$ triplets, randomized coupling strengths):**
    - **`WEFT-Skeleton`:** 5-regime macro-F1 = **`0.9880`**, all-6 macro-F1 = **`0.9900`** (`297/300`, only 3 errors = expected $\alpha=0.01$ type-I errors!).
    - `Marginal WEFT`: unsupervised 5-regime F1 = `0.3000` (supervised RF ceiling = `0.7561`).
    - `plmDCA` (low-$\lambda=10^{-4}$): unsupervised 5-regime F1 = `0.2337` (supervised RF ceiling = `0.7753`).

- **Fresh Internal Code & Math Integrity Review (Subagent `298846e5-750b-4092-8bf6-5863719e283f`):**
  - Analytically & numerically verified Fisher–Yates fixed-margin exactness, `_A_MARG` incidence alignment (`1.39e-17`), and exact analytical population truths of all 7 generators.
  - Found & fixed **5 P1 + 4 P2 issues**: (1) `np.ascontiguousarray` on `permute_within_k_tables` fixing 1-ULP summation-order KS drift (`p=7.3e-145 -> 0.3134`); (2) `| (p_flat > 0.0)` guard on `_frechet_support`; (3) strict exchangeability in `calibrate_triplet` (`obs_ex` matching perm/boot IPF settings); (4) exact Bonferroni $B=25{,}000$ $Q_{\text{pair}}$ bootstrap replacing ad-hoc `3x max` synergy rule; (5) 19-perm FWER `0.05` + low-reg `0.001` `plmDCA` sensitivity; (6) complete LP facial reduction with witness skipping; (7) `u_min > -500` SQUAREM e-flat guard; (8) `sig_ik and sig_jk` requirement in `classify_regime`; (9) exact WY marginal p-value & Bonferroni collider check in Gate 1.
  - Full re-run of `v01_skeleton_synthetic.py` confirmed **`ALL GATES PASS: True`**.

- **Decision:** `v0.1` cleared decisively. Advance immediately to **`v0.2`** (`|S|=2` diamond-graph pruning, Two-Sample $2\times 4^3$ case-vs-control dual, `WEFT-Secant` rank-2 NTF mixture-vs-synergy diagnostic, and `eff_stratum_n` sparsity check).


---

## Entry 002 — 2026-12-04 — `[01_weft_skeleton]` `v0.2` — Order-2 (`|S|=2`) Diamond Pruning, Two-Sample $2\times 4^3$ Dual & `WEFT-Secant` (`ALL GATES PASS`)

- **Core Implementation:**
  - [`scripts/weft_skeleton_v2.py`](scripts/weft_skeleton_v2.py):
    1. Generalized $(4, 4, K)$ exact Pythagorean engine ($|S|=2 \implies K=16$ strata, 256 cells), $O(1)$-in-$N$ exact within-$S$ permutation (`permute_within_s_tables`), and `stratum_diagnostics` (`eff_stratum_n`, `kish_n_strata`, `n_informative_strata`, `n_per_active_df`).
    2. Exact Two-Sample ($2\times 4^3 = 128$-cell) case-control dual: $D_{\text{KL}}(P\|Q_0) = \Delta_{Y;\,ij\mid k}^{(2)} + D_3^Y(i,j,k)$, where $Q_0 = \hat{P}_{[ijk][Yik][Yjk]}$ decouples across $X_k$ into 4 independent $2\times 4^2$ IPF slices (with per-slice normalization + exact Hall-cut LP facial reduction) and $Q_2 = \hat{P}_{[ijk][Yij][Yik][Yjk]}$ uses 4-marginal $e$-flat IPF + LP facial reduction, calibrated via conditional-binomial bootstrap preserving $N_{ijk}$ identically with Jeffreys `0.5` null-generator smoothing.
    3. `WEFT-Secant`: $4\times 16$ mode-$m$ flattening SVD spectra + batched vectorized multi-start exact latent-class EM for Rank-$K$ KL-NTF (`fit_ntf_kl` / `fit_ntf_kl_batch`) + exchangeable $\hat{Q}_{\text{NTF2}}$ parametric bootstrap (`calibrate_weft_secant`).
  - [`scripts/v02_skeleton_gates.py`](scripts/v02_skeleton_gates.py) $\to$ [`results/v02_gate_summary.json`](results/v02_gate_summary.json) (123.6s total wall time).

- **Key Mathematical & Statistical Findings During `v0.2`:**
  1. **Zero-Friction $|S|=2$ Pythagorean Lift:** Treating composite $S=(X_{k_1}, X_{k_2})$ as a 16-state variable keeps the exact 3-marginal Pythagorean theorem $I(i;j\mid S) = \Delta_{ij\mid S}^{(2)} + D_{3+}(i,j;S)$ and $O(1)$-in-$N$ exact Fisher–Yates permutation intact to machine epsilon (`2.23e-15`–`2.89e-15`).
  2. **Sparse-Cell Separation Fix in Two-Sample Bootstrap:** Raw unregularized plug-in conditional-binomial bootstrap from $\hat{Q}_0/\hat{Q}_2$ suffered mild anti-conservative optimism (`FPR = 0.10–0.17`) at small $N$ (`500–2,000`) due to sparse-cell separation locking $\hat p_1 \in \{0, 1\}$. Principled Jeffreys (`0.5` pseudo-count) smoothing strictly on the plug-in bootstrap generator fixed calibration cleanly to `0.02–0.06` across ALL $N \in [500, 50\text{k}]$ with zero power loss (`1.000 -> 1.000`).
  3. **Non-Negative Rank-2 KL-NTF Beats Matrix Flattening SVD on Adversarial Binary XOR:** Binary purine/pyrimidine 3-body XOR has exact algebraic flattening rank `2` (`pop_max_sigma3 = 0.0000`, fooling SVD completely), yet non-negative tensor rank `4 > 2` — so `WEFT-Secant` KL-NTF catches it at `1.000` (`40/40`) while holding `0.025` FPR on both 50/50 and 90/10 (U2/U12-like) hidden $K=2$ PWM mixtures!
  4. **Hidden Hall-Cut Boundary Face in $2\times 4\times 4$ `Q_0` (Caught by Review Subagent):** A $2\times 4\times 4$ slice is a capacitated transportation polytope where 2×2 Hall cuts create non-Fréchet zero-faces; worse, `pyth_res` stayed `< 1e-16` even with unconverged `q0` (masking `g_cond`/`delta2_y` bias). Adding per-slice unit scaling + `_lp_facial_reduce_2x4x4` dropped sparse `max_q0_merr` across 500 adversarial tables from `1.59e-5` to `5.27e-16`.

- **Gate Results (`results/v02_gate_summary.json`, post-review re-run):**
  - **Gate 1 (`|S|=2` Diamond Pruning & 95%-Conserved Sparsity, 4.97s):**
    - `max_pyth_res`: diamond = `2.89e-15`, skewed 95%-conserved = `2.23e-15`.
    - 4-cycle double-stacked RNA hairpin diamond ($R=25, N=5\text{k}$): **`|S|=2` `F1 = 1.000`** (`diag FP = 0/50`) vs. Oracle-Fail **`|S|=1` `F1 = 0.800`** (`diag FP = 50/50`).
    - 95%-conserved diamond (`maj = 0.942`, $R=200$ each): `null_FPR = 0.050–0.075` across $N \in [500, 20\text{k}]$, `true_pwr` rises `0.495 -> 0.905 -> 1.000 -> 1.000` tracking `eff_stratum_n = 138 -> 339 -> 715 -> 2,288` (`kish_n_strata ~ 1.25` vs `16.0` uniform).
  - **Gate 2 (Two-Sample $2\times 4^3$ Dual, 52.72s):**
    - `max_pyth_res = 3.77e-15`.
    - Mediator-Leakage Null ($N=5\text{k}, R=200$): `G_cond FPR = 0.065`, `Delta2_Y FPR = 0.045`, `D3_Y FPR = 0.060` vs. Oracle-Fail unconditioned $2\times 4^2$ WEFT **`FPR = 1.000`**.
    - Power & orthogonality curve ($N = 500 \to 50\text{k}, R=50$): pure 2-body `pwr_D2` rises `0.46 -> 0.80 -> 1.00` (from $N=2\text{k}$) with orthogonal `fpr_D3 = 0.02–0.06`; pure 3-body `pwr_D3` rises `0.82 -> 0.98 -> 1.00` (from $N=2\text{k}$) with orthogonal `fpr_D2 = 0.02–0.10`.
  - **Gate 3 (`WEFT-Secant` Mixture vs. Synergy, 65.88s, $N=5\text{k}, R=40$ each):**
    - `mix2_balanced` (50/50): naive `D_3 = 1.000` $\to$ `WEFT-Secant = 0.025` (`KL = 0.00441`).
    - `mix2_90_10` (90/10 U2/U12 ratio): naive `D_3 = 1.000` $\to$ `WEFT-Secant = 0.025` (`KL = 0.00425`).
    - `synergy_z4`: naive `D_3 = 1.000` $\to$ `WEFT-Secant = 1.000` (`KL = 0.21458`).
    - `synergy_bin_xor` (`pop_s3 = 0.0000`, SVD blind!): naive `D_3 = 1.000` $\to$ `WEFT-Secant = 1.000` (`KL = 0.15247`).
    - Overall **`WEFT-Secant F1 = 0.9877`** (`TP=80, FP=2, FN=0`).

- **Fresh Internal Code & Math Review (Subagent `9bc10f86-14ca-4734-9dad-28ddbca442e6`):**
  - Verified bit-packing, `_get_3way_marginal_matrix(16)` & `_A_TWOSAMPLE_Q2` (`1.39e-17`), `permute_within_s_tables` (`KS p=0.9211`), exact population truths of all diamond/two-sample/mixture generators, and EM monotonicity (`KL = 0.0` exact recovery on asymmetric $K=2$ mixtures).
  - Found & fixed **2 P1 + 2 P2 issues**: (1) `fit_q0_twosample` Hall-cut LP facial reduction + per-slice scale invariance; (2) empty-table `ValueError` in `calibrate_weft_secant` & partial keys in `fit_ntf_kl`; (3) empty-table divide warning in `calibrate_twosample_triplet`; (4) `kish_n_strata` added to `stratum_diagnostics`. Full re-run verified `ALL v0.2 GATES PASS: True`.

- **Decision:** `v0.2` cleared decisively (Python runtime is fast enough — 5s for `|S|=2`, 53s for 900 full two-sample bootstraps — that we should hit real `DEV` biology in `v0.3` first before porting any hot loop to Rust). Next: SHA256-lock `splits/SPLIT_PROTOCOL.md` and run **`v0.3`** on local **HARPE DPR (`DEV 121,930`)**, Human 5'SS (`[-3..+6]` + `Wong 2018`), and `APOBEC3A` hairpins!


---

## Entry 003 — 2026-12-04 — `[01_weft_skeleton]` `v0.3` — Real Biological `DEV` Targets 1–4 (`HARPE DPR`, Human `5'SS` + `Wong 2018`, `APOBEC3A`, Rfam `tRNA`/`SAM-I`)

- **Vault Seal (`splits/SPLIT_PROTOCOL.md`):** SHA256-locked BEFORE measuring any real biological signal; first-line `DEV`-only parser guards verified across all four scripts; `VAL_DEV` and `VAULT_FINAL` 100% untouched.

- **Target 1 — HARPE DPR (`+17..+35`, `DEV N = 121,930`, [`v03_t1_harpe_dpr.py`](scripts/v03_t1_harpe_dpr.py) $\to$ [`v03_t1_harpe_dpr_dev.json`](results/v03_t1_harpe_dpr_dev.json), 89.1s):**
  - **Dual Anti-Mirage Oracle-Fail (Pure Monotone-Additive Nulls):**
    - Naive 1-sample Top-10% MI (Berkson collider): **`12 / 171` FAKE pairs** (`max G² = 329.9`) vs. monotone-residualized 2-sample `Y_res`: **`0 / 171`** (`max G² = 26.5`).
    - Raw HARPE score $2^{\eta+\epsilon}-1$ linear residualization: **`19 / 171` FAKE pairs** (`max G² = 80.3`) vs. monotone-link (`IsotonicRegression`) residualization: **`0 / 171`** (`max G² = 26.1`).
  - **Real Signal (`max_pyth_res = 1.49e-14`):** `71 / 171` Bonferroni-sig residual pairs (`18` adjacent, `53` long-range), `68 / 71` surviving $|S|=1$ as direct 2-body contacts (expected in a uniform i.i.d. library with zero background LD), plus **`15` Bonferroni-significant 3-body $D_3^Y$ synergies** led by canonical **MTE (`[+17,+18,+19]`, $G^2 = 445.0, p = 3.2\times 10^{-77}$)** and **DPE (`[+27,+28,+29]`, $G^2 = 251.2, p = 3.2\times 10^{-38}$, >2× its 2-body $\Delta_2 = 116.5$!)**. All top 5 reject Rank-2 mixtures under `WEFT-Secant` (`p = 0.0099`).
  - **Leak-Free Nested 5-Fold `DEV` CV `ΔR²`:**
    - `comp_cubic = 0.14259`, `O1 + comp_lin = 0.23613`, `O1 + monotone + comp = 0.24026`
    - `+ 68 direct pairs = 0.33383` (`+0.09357`); `+ all 171 pairs = 0.33817` (`+0.09791`)
    - **`+ top 10 WEFT-Skeleton D_3^Y triplets = 0.35610`** (**`ΔR² = +0.01793` strictly above ALL 171 pairs!**).

- **Target 2 — Human Canonical 5'SS (`GENCODE v46`, `DEV N_GT = 107,395`) + `Wong 2018` `BRCA2` MPSA (`DEV N_GT = 8,074`) ([`v03_t2_human_5ss.py`](scripts/v03_t2_human_5ss.py) $\to$ [`v03_t2_human_5ss_dev.json`](results/v03_t2_human_5ss_dev.json), 30s):**
  - **GENCODE v46 (`+GT = 98.64%`, `-GT = 98.68%`; `max_pyth_s1 = 8.47e-16, s2 = 1.60e-14`):**
    - Confirmed classic **`-1 / +5` compensatory seesaw**: `OR(G@-1 & G@+5) = 0.1392` (`nonG-nonG = 937` vs `GG = 64,638`); conditioning on `+3` **amplifies** $\Delta_{-1,+5\mid +3}^{(2)} / I(-1;+5) = 1.127\times$!
    - Conditioning (`|S|=2`) shrinks indirect pairs (`-2/+6` by `52.4%`, `-1/+5` by `47.8%`), while honestly revealing global splicing-threshold selection creates a dense 7-site clique (validating Fatal-Flaw Fence #1!).
    - Massive irreducible 3-body synergies in `GT`-only donors (`[-1,+4,+5]` $D_3\;G^2 = 1{,}133.9$, `[-1,+5,+6]` $G^2 = 1{,}033.4$, `[-1,+3,+5]` $G^2 = 634.4$, `[+4,+5,+6]` $G^2 = 601.8$; all `WEFT-Secant p = 0.0099`).
  - **`Wong 2018` `BRCA2` MPSA (Zero Phylogeny, `DEV N_GT = 8,074`, `max_pyth = 1.37e-15`):**
    - `9 / 21` Bonferroni-sig pairs (`+5/+6` $G^2 = 164.4$, `-1/+3` $G^2 = 75.6$) and **`4 / 35` Bonferroni-sig 3-body $D_3^Y$ synergies** (`[-1,+3,+4]` $G^2 = 110.3$, `[+3,+5,+6]`, `[+3,+4,+5]`, `[-3,-2,-1]`).
    - **Leak-Free Nested 5-Fold `DEV` CV `ΔR²`:** `O1 + monotone + comp = 0.74057` $\to$ `+ all 21 pairs = 0.78226 (+0.04169)` $\to$ **`+ top 4 WEFT-Skeleton D_3^Y triplets = 0.81029` (`ΔR² = +0.02803` strictly above ALL 21 pairs!!)**.

- **Target 3 — APOBEC3A Somatic Hairpins (`PCAWG` `SBS2` `DEV N = 99,188` & `SBS13` `DEV N = 77,480`, [`v03_t3_apobec3a_hairpins.py`](scripts/v03_t3_apobec3a_hairpins.py) $\to$ [`v03_t3_apobec3a_dev.json`](results/v03_t3_apobec3a_dev.json), 10.8s):**
  - Exact Pythagorean residuals `4.33e-14` (`SBS2`) / `2.60e-14` (`SBS13`).
  - **Dominant 3-nt-loop WC stem rungs retained:** `(-4,+2)` (`SBS2` `341.4 → 303.8`, `89%` ret, `1.19×` WC; `SBS13` `226.6 → 210.1`, `93%` ret, `1.23×` WC), `(-3,+1)` (`92–96%` ret, `1.11×` WC), `(-5,+3)` all survive Bonferroni $|S|=1$; secondary 4-nt rung `(-5,+2)` also survives (`1.09–1.14×` WC).
  - **Off-diagonal stacking shadows pruned cleanly:** Naive Bonferroni hits `(-4,+3)` (`47.0 → 26.9` given `+2`, `sig=False`) and `(-4,+1)` (`31.5 → 19.3` given `-3`, `WC=1.00×`, `sig=False`) are pruned as transitive shadows!
  - **3-body loop-closing synergy:** `[-4, +1, +2]` fires in `SBS2` ($D_3^Y\;G^2 = 66.9, p = 3.1\times 10^{-5}$, boot `p = 0.005`) and is null in `SBS13` ($G^2 = 26.0, p = 0.52$).

- **Stretch Target 4 — Rfam tRNA (`RF00005`, `DEV N = 600, M_eff = 347.4`) & SAM-I Riboswitch (`RF00162`, `DEV N = 267, M_eff = 112.0`) ([`v03_t4_rfam_triples.py`](scripts/v03_t4_rfam_triples.py) $\to$ [`v03_t4_rfam_triples_dev.json`](results/v03_t4_rfam_triples_dev.json), 17.0s):**
  - **tRNA (`RF00005`):** `100%` (`21/21`) canonical WC stem rungs survive (`92.6%` retention) while `79.4%` of off-diagonal shadows are pruned (`29.8%` retention). Across all **`1,450`** scanned rung+base triples, textbook crystal-structure covarying base triple **`Sprinzl 13–22–46` (`C13:G22–m7G46`) ranked `#1 / 1,450` unweighted and `#2 / 1,450` $M_{\text{eff}}$-weighted** (`meff_D3 = 0.0718`, `boot_p = 0.005`, `WEFT-Secant p = 0.0099 -> irreducible_3body`, `pyth = 5.6e-16`)! Conserved `8-14-21` is cleanly flagged as `explained_by_K2_mixture` (`secant_p = 0.1782`), and invariant `10-25-45` / `9-12-23` as `no_d3_signal_pairwise_rank_gt2`.
  - **SAM-I (`RF00162`):** `84.9%` canonical stem recall (`90.0%` shadow pruning!), **`4/4` pseudoknot rungs recovered (`p = 0.005`)**, and top $D_3$ hits `[53, 61, 64]` (`boot_p = 0.005`, `secant_p = 0.0099`) & `[53, 61, 91]` (`boot_p = 0.0299`, `secant_p = 0.0099`) separated cleanly from noise (`rank3–5` `no_d3_signal`).

- **Fresh Internal Code & Data Integrity Review (Subagent `5291b7fe-7bf1-415a-bc8b-09d5979455a5`):**
  - Verified all first-line vault guards, SHA256 hashes, strand coordinates (`chr21` `±1` shift test: `97.9%/99.1% GT` vs `0.00%`), `SBS2` 30-nt anchor, and Sprinzl tRNA base-triple alignments (`C-G-G / U-A-A / U-G-G` at `13-22-46`).
  - Caught & fixed **2 P0 + 2 P1 + 1 P2 bugs**: (1) P0 nested leak-free CV `R^2` in T1 & T2 (confirmed `+0.01793` above all 171 HARPE pairs and `+0.02803` above all 21 `BRCA2` pairs hold cleanly!); (2) P0 gating `WEFT-Secant` verdicts strictly on $D_3$ significance + adding `ntf2_kl_qpair` + $M_{\text{eff}}$-weighted Secant in T4; (3) P1 working dual Oracle-Fail in T1 (`12/171` Berkson & `19/171` raw-scale linear vs `0/171`); (4) P1 `best_d2 = inf` fix in T4 (recovered 4 amplified SAM-I rungs); (5) P2 zero-division guard in `compute_phylo_weights`. All 4 scripts re-run and verified cleanly.

- **Stone's Throw Pause (`AGENTS.md` §3 Mode A #4):**
  - `WEFT-Skeleton` now has machine-precision synthetic proofs (`v0.1`/`v0.2`) AND compelling, leak-free real biological discoveries across 4 distinct domains (`v0.3` `DEV` — including `+0.0179` / `+0.0280` held-out `ΔR²` from pure 3-body $D_3^Y$ strictly above *all* pairwise interactions, APOBEC3A shadow pruning, and blind `#1/#2 of 1,450` recovery of tRNA crystal base triple `13-22-46`).
  - **One clean Stone's-Throw question before `AUDIT 1` freeze:** Notice our review uncovered a subtle geometric upgrade for `WEFT-Secant` — on tables with strong rank-4 pairwise stems ($Q_{\text{pair}}$ already has `ntf2_kl_qpair > 0`), comparing $D_{\text{secant}}^{(2)}(P)$ directly against $D_{\text{secant}}^{(2)}(Q_{\text{pair}})$ cleanly isolates *3-body* non-mixture excess! Worth deciding with O.J.R. whether to do a quick `v0.4` polish (+ `Wong 2018` `IKBKAP`/`SMN1` cross-locus replication on `DEV`) or freeze now for Claude Fable `AUDIT 1`.


---

## Entry 004 — 2026-12-04 — `[01_weft_skeleton]` `v0.4` — Stone's-Throw Polish (Pairwise-Baselined `WEFT-Secant` IUT, 3-Locus `Wong 2018` Replication & Rfam AUROC/AUPRC Shootout)

- **Scripts & Artifacts:**
  - Added `calibrate_weft_secant_excess` (CRN-paired pairwise-baselined $\Delta_{\text{secant}}^{(2)} = D_{\text{secant}}^{(2)}(P) - D_{\text{secant}}^{(2)}(Q_{\text{pair}})$ + Berger Intersection-Union Test `p_iut = max(p_d3_pair, p_secant_mix2)`) to [`scripts/weft_skeleton_v2.py`](scripts/weft_skeleton_v2.py).
  - [`scripts/v04_stones_throw.py`](scripts/v04_stones_throw.py) $\to$ [`results/v04_stones_throw_dev.json`](results/v04_stones_throw_dev.json) (185.9s, 0 warnings).

- **Part 1 — Pairwise-Baselined `WEFT-Secant` Excess + IUT (`N = 5,000, R = 25` per regime):**
  - `rank4_wc_stem_null` (**Oracle-Fail**): raw `WEFT-Secant` falsely rejected **`1.00`** (`KL_P = 0.4251`); IUT dropped it cleanly to **`0.00`** (`0/25`, `Delta_sec = +0.0027`).
  - `mix2_90_10_null`: **`IUT = 0.04`** (`1/25`, nominal 5%).
  - `synergy_z4` (`1.00`, `Delta_sec = +0.2154`), `synergy_bin_xor` (`1.00`, `Delta_sec = +0.1537`), `mixed_wc_stem_plus_triple` (`1.00`, `KL_P = 0.5991` vs `KL_Qpair = 0.5861`, `Delta_sec = +0.0131`).
  - **Overall IUT `F1 = 0.9934`** (`TP=75, FP=1, FN=0`).

- **Part 2 — Cross-Locus Experimental Replication (`Wong 2018` `BRCA2`, `IKBKAP`, `SMN1` — Strictly `DEV` Buckets `0..49`, Strictly In-Fold Nested 5-Fold CV):**
  - **`BRCA2` (`N = 8,074`):** `11/21` pairs, `6/35` Bonf-sig $D_3^Y$ triplets; in-fold nested CV $R^2$: `0.73885 → +all21 0.78007 (+0.04123) → +in-fold D3 0.80497` (**`+0.02490` strictly above ALL 21 pairs!**).
  - **`SMN1` (`N = 7,806`):** `12/21` pairs, `12/35` Bonf-sig $D_3^Y$ triplets; in-fold nested CV $R^2$: `0.65215 → +all21 0.71757 (+0.06541) → +in-fold D3 0.74263` (**`+0.02506` strictly above ALL 21 pairs!**).
  - **`IKBKAP` (`N = 8,036`):** `1/21` pairs, `1/35` Bonf-sig $D_3^Y$ triplet (`[-2,-1,+3]`); in-fold nested CV $R^2$: `0.67602 → +all21 0.68694 (+0.01092) → +in-fold D3 0.69475` (**`+0.00780` strictly above ALL 21 pairs!**).
  - **Cross-Locus Landscape Correlation:** `BRCA2 vs SMN1` 35-triplet $D_3^Y$ Spearman $\rho = \mathbf{0.7910}$ (`p = 1.55e-8`), Pearson $r = \mathbf{0.6819}$ (`p = 6.46e-6`). **6 Bonferroni-significant 3-body U1-bulge triplets replicate across $\ge 2$ loci:** `['+3','+4','+5']`, `['+3','+5','+6']`, `['-1','+3','+4']`, `['-1','+3','+5']`, `['-2','-1','+3']`, `['-3','-2','-1']`.

- **Part 3 — Rfam `tRNA` (`RF00005`) & `SAM-I` (`RF00162`) AUROC/AUPRC Shootout & Crystal-Triple Excess (`DEV`):**
  - **tRNA (`RF00005`):** All methods saturate (`Stem-vs-Shadow AUROC/AUPRC = 1.0000`, `All-LR AUPRC = 0.9877–0.9956`).
  - **SAM-I (`RF00162`, $L=108, M_{\text{eff}}=112$):**
    - `Stem-vs-Shadow`: `Marginal MI (0.8430 / 0.8655) → WEFT-Skeleton |S|=1 (0.8665 / 0.9050) → |S|=2 (0.8803 / 0.9091)` vs `plmDCA reg=0.001 (0.9362 / 0.9443)`.
    - `All-LR (|i-j|>=4)`: `Marginal MI (0.8842 / 0.6970) → WEFT-Skeleton |S|=1 (0.8904 / 0.7843, +0.0873 AUPRC!)` vs `plmDCA (0.9638 / 0.8230)`. Cleanly defines our domain boundary (Fence #1): global Potts wins pairwise ranking on long phylogenetic MSAs, whereas `WEFT-Skeleton` owns calibrated pruning/colliders, 3-body $D_3$, and `WEFT-Secant` excess.
  - **Real tRNA Crystal Triples (`M_eff`-weighted IUT vs `plmDCA` tri-min rank):**
    - `Sprinzl_13-22-46`: `D3=0.0718`, `KL_P=0.1597`, `KL_Qpair=0.1064`, **`Delta_sec=+0.0534`, `p_iut=0.005` $\to$ `irreducible_3body_excess`** (`plmDCA` rank `2/1450`).
    - `Sprinzl_10-25-45`: `D3=0.0000`, `Delta_sec=+0.0000`, `p_iut=1.0` $\to$ `pairwise_only_no_d3` (`plmDCA` rank `766/1450`).
    - `Sprinzl_8-14-21`: `p_iut=0.194` $\to$ `explained_by_K2_mixture` (`plmDCA` rank `3/1450`).
    - `Sprinzl_9-12-23`: `D3=0.0055`, `p_iut=0.0846` $\to$ `pairwise_only_no_d3` (`plmDCA` rank `1/1450` — showing `plmDCA` cannot distinguish a pairwise triangle from an irreducible 3-body triple!).

- **Fresh Internal Code & Math Review (Subagent `09bd0acd-a9a0-48c7-b67e-2d7d4d730823`):**
  - Verified Berger IUT level-$\alpha$ validity, zero-SS-prior blindness, vault guards, and BRCA2 seed stability.
  - Caught & fixed **3 P1 + 3 P2 issues**: (1) SMN1 `tri_order[:8]` truncation (recovered `12/35` sig triplets & added `['-2','-1','+3']` to 6 cross-locus hits); (2) strictly in-fold $D_3^Y$ feature selection inside `_nested_cv_r2` (zero selection leakage!); (3) CRN-paired EM starts in `calibrate_weft_secant_excess` (`Sprinzl_10-25-45` `p_dsec = 0.965`); (4) `verdict` edge-case label; (5) `plmDCA max_iter=500` (`0` warnings); (6) SAM-I `top_lr_set 250 -> 600` (`AUPRC 0.7669 -> 0.7843`) + `n_boot=200` on crystal triples. Full post-fix re-run verified cleanly.

- **Decision:** Stone's-Throw polish complete and spotless. Ready to freeze and write `docs/audit/HANDOFF_01_WEFT_SKELETON_AUDIT_1.md` for Claude Fable **`AUDIT 1`** whenever O.J.R. gives the word!


---

## Entry 005 — 2026-12-04 — `[01_weft_skeleton]` `AUDIT 1` Freeze & Builder Self-Submission (`7dad4c6`)
- **Action:** Frozen code & regenerated JSON artifacts at commit **`7dad4c6`** (`7dad4c6280c065b9cc6d67c54ab7c13f0f19ecd2`), verified clean workspace status and exact JSON line mappings across all 7 artifacts, flipped `STATUS.md` to `CONFIRMATORY — AWAITING AUDIT 1`, and wrote 1-page handoff packet [`docs/audit/HANDOFF_01_WEFT_SKELETON_AUDIT_1.md`](../../docs/audit/HANDOFF_01_WEFT_SKELETON_AUDIT_1.md).
- **Vault Status:** `VAL_DEV` and `VAULT_FINAL` remain 100% physically sealed per `splits/SPLIT_PROTOCOL.md`. Awaiting Claude Fable `AUDIT 1` verdict before unsealing `VAL_DEV`.


---

## Entry 006 — 2026-12-04 — `[01_weft_skeleton]` `AUDIT 1` Pass-2 Resolution (`T01-S1`–`T01-S13`, Frozen at `6fe0f1a`)
- **Context:** Claude Fable returned `AUDIT 1` Pass 1 (`NO-GO` on unsealing `VAL_DEV`, `docs/audit/AUDIT_LOG.md:182–384`) with 5 `[BLOCKING]` steers (`T01-S2`–`T01-S6`) and 8 `[WORDING]` steers (`T01-S1` re-tagged by O.J.R.'s within-track holdout ruling + `T01-S7`–`T01-S13`), while confirming the core Pythagorean/$e$-flat/facial-LP/permutation/bootstrap/IUT math and vault guards are sound.
- **`T01-S2` & `T01-S3` Stress Tests ([`scripts/v05_s2_s3_stress.py`](scripts/v05_s2_s3_stress.py) $\to$ [`results/v05_s2_s3_stress_dev.json`](results/v05_s2_s3_stress_dev.json)):**
  - Built bit-exact Block-Schur inner-3-fold CV tuned Ridge ($\alpha \in \{0.1,1,5,20,80,300,1000\}$) with explicitly shuffled `tr` subfolds (catching & fixing a lexicographic sequence-order stratification trap during development!) and dual predictive scales (`linear_scale` vs apples-to-apples global-epistasis `monotone_link_scale`).
  - **Order-3 Anti-Mirage (`T01-S2`):** Upgraded residualization from `Y_res_add` to pairwise+monotone `Y_res_pair`. Across ALL pairwise+Isotonic and pairwise+saturating-logistic nulls (with replicate-matched heteroscedastic noise): **`0/969`** false Bonf-sig triplets on HARPE (`max 56.31`/`55.62`) vs **`24/969`** real (`15` contiguous + `9` non-contiguous, `max 560.51`), and **`0/35` across all 6 Wong nulls (`0/210` total!)** vs **`10/35`** BRCA2 (`max 214.14`), **`1/35`** IKBKAP (`max 74.45`), **`17/35`** SMN1 (`max 455.07`). Independent-half HARPE Order-2 null: **`0/171`** (`max 26.77`). Also reproduced the exact raw-scale nonlinearity Oracle-Fail (`+0.25307` fake linear `+all35` gain on IKBKAP pairwise+Isotonic null collapsing to `-0.00599` on `monotone_link_scale`).
  - **Trivial Higher-Order Baselines (`T01-S3`, Honest Scoping):**
    - *HARPE DPR:* `WEFT_pair17` (`+0.02066` mono) virtually ties 17 contiguous 3-mers (`+0.02113` mono; `+17c+10nc` adds only `+0.00020` mono / `+0.00100` lin), while crushing 20 random-10 draws (`-0.00290`) and pairwise nulls (`-0.00462`/`-0.00504`). Withdrew any claim that WEFT beats positional 3-mers on HARPE.
    - *Wong SMN1:* In-fold `WEFT_pair5` (`+0.04327` mono, 5 triplets) **beats all-35 triplets (`+0.02919` mono) by `+0.01408`** and 20 random-5 draws (`-0.00217`) while both nulls are negative (`-0.00423`, `-0.00609`).
    - *Wong BRCA2:* `WEFT_pair5` (`+0.03169` mono) crushes random-5 (`-0.00401`) and nulls (`+0.00254`, `-0.00413`); `all35` gets `+0.04160` (10 Bonf-sig triplets).
    - *Wong IKBKAP:* 98.3% zero-inflated (`1/35` sig); forcing 5 triplets overfits linear-tuned Ridge (`-0.09011`, matching `-0.08381`/`-0.13066` on nulls).
- **`T01-S5` (GENCODE 5'SS):** Adopted Option (b) — withdrew T2A from confirmatory set (descriptive `DEV` illustration only) + added additive-PWM Berkson selection null (approximately reproducing OR `0.1596` vs obs `0.1392` [outside gene CI `0.1294–0.1475`] and exceeding observed `D_3` `1728.0` vs `1133.9`, corrected per `T01-S18`/`T01-S20`) and gene-clustered bootstrap (`10,029` GT genes; `kish_gene_effective_n = 5263.2` over all `10,044` genes).
- **`T01-S1` & `T01-S7`–`T01-S13`:** Renamed all `irreducible_3body*` verdicts $\to$ `d3_not_K2_mixture*`; added Clopper–Pearson 95% CIs & tRNA $K=3,4$ Secant sweep (`13-22-46` rejects $K=3,4$ at `p=0.0099, 0.0297`); hard-coded `RF00005` `SS_cons`/`RF` assertions & restated Rfam domain boundary as collider non-moralization + 3-body ($D_3$) only; ran PCAWG control-vs-control pseudo-label calibration (`0/91` pairs, `0/7` triplets in both `SBS2`/`SBS13`), added fixed-`best_k` retention bootstrap CIs, two-sample Secant gating, and formal `SBS2 vs SBS13` heterogeneity (`p=0.1493` NS); added `v01` composite pure-synergy $\Delta^{(2)}$ null row (`0.095` perm, CP CI `[0.058, 0.144]` / `0.090` $\chi^2_9$, CP CI `[0.054, 0.139]` at `n_reps=200` — noting anti-conservatism when $D_3$ is large; see Entry 007); updated `SPLIT_PROTOCOL.md` §4 disclosures and committed `VAL_DEV_PREREGISTRATION.md` (`T01-S6`).
- **`T01-S4` & Fresh Internal Review (Subagent `b4d57b5d`):** Regenerated `v01`–`v04` JSONs at frozen commit **`6fe0f1a`** (`v05` independently reproduced identically by Claude Fable in Pass 2), passed fresh internal review (**0 P0, 0 P1**), and submitted [`docs/audit/HANDOFF_01_WEFT_SKELETON_AUDIT_1_PASS2.md`](../../docs/audit/HANDOFF_01_WEFT_SKELETON_AUDIT_1_PASS2.md). *(Note: Entry 006's earlier uncommitted `n_reps=1000 / 0.047 / 9.000` reviewer check, `Kish N_eff = 5,500`, IKBKAP Ridge-overfit wording, and "real-genome null panel" wording are SUPERSEDED / CORRECTED in Entry 007 per `T01-S15`–`T01-S18`.)*

---

## Entry 007 — 2026-12-04 — `[01_weft_skeleton]` `AUDIT 1` Pass-3 Addendum (`T01-S14`–`T01-S18`, Zero DEV Reruns)
- **Audit Pass-2 Outcome (`docs/audit/AUDIT_LOG.md:1093–1211`):** Claude Fable verified all 5 Pass-1 blockers (`T01-S2`–`T01-S6`) resolved in substance and independently reproduced `results/v05_s2_s3_stress_dev.json` **exactly** (0 differing values). Verdict: **NO-GO today → becomes GO for T1, T2B, and T3 once a pre-registration addendum resolves `T01-S14`** (documentation + execution freeze only; zero DEV rerun).
- **`[T01-S14]` (Sole Blocker — Resolved):**
  - **(a) Fixed E3.2:** Replaced ill-posed retention median (which failed DEV SBS2 `0.785` vs `0.797`) with exact named-pair criterion: **4/4 named core stem rungs (`(-3,+1)`, `(-4,+2)`, `(-5,+3)`, `(-5,+2)`) survive `|S|=1` Bonferroni (`p <= 0.05/91`) in BOTH SBS2 and SBS13, AND `<= 1/6` named off-diagonal shadows survives in each cohort** (passes DEV: SBS2 `4/4` & `1/6`; SBS13 `4/4` & `0/6`).
  - **(b) Frozen One-Shot `VAL_DEV` Runner:** Committed [`scripts/v06_val_dev_confirmatory.py`](scripts/v06_val_dev_confirmatory.py) (`SHA256: d6a1a2682243f468bf157620d67f6c4371659996f42d2c6ce4d954d3beedb15f`) with `--confirm-audit1-go` gate, non-overwriting output seal, full `git HEAD`/SHA256 provenance (`T01-S15`), fixed seeds (`501/502/304/305/306`), and secondary HARPE plasmid-junction (`+17`/`+35`) vs strictly-interior (`+18..+34`) + both-rep `score > 0` diagnostic (`docs/CROSS_FEED_NOTES.md` §2). Dry-run verified zero `VAL_DEV` file access.
  - **(c) E1.1 Exact Thresholds:** `p_chi2_27 <= 0.05/969` for `>= 8/10` frozen DEV top-10; `p_chi2_27 <= 0.05/9` for `>= 3/9` frozen non-contiguous triplets.
  - **(d) Strict All-Primary Decision Rule:** Each target confirmed iff ALL its primary endpoints pass; secondary/diagnostic arms cannot rescue a failed primary.
  - **(e) Locked Null-Panel SHA256s:** Added `null/SBS2_ctrl_null.tsv.gz` (`3eba2bfd...`) and `null/SBS13_ctrl_null.tsv.gz` (`b1b218e0...`) to [`splits/SPLIT_PROTOCOL.md`](splits/SPLIT_PROTOCOL.md) §2.
- **`[T01-S15]`–`[T01-S18]` (`[WORDING]` Residues — All Corrected):**
  - Removed uncommitted `n_reps=1000 / 0.047 / 9.000` literal; report strictly committed `v01` composite pure-synergy $\Delta^{(2)}$ FPR `0.095` `[0.058, 0.144]` / `0.090` `[0.054, 0.139]` and caveat `p_delta2` anti-conservatism under large $D_3$ (survival = conditional dependence given best `k`, not certified direct edge).
  - Corrected GENCODE Kish $N_{\text{eff}}$ to exact JSON `5263.2` (`10,044` total / `10,029` GT genes) and T2A Berkson wording ("approximately reproduces OR `0.1596` vs obs `0.1392` [outside gene CI `0.1294–0.1475`] / exceeds `D_3` `1728.0` vs `1133.9`"; single null draw, selected-pool marginals unmatched).
  - Tightened `S2`/`S3` claim wording: "$D_3^Y$ exceeds a single-index monotone-link pairwise null" (disclosing `Y_res_add` gave `0/969` HARPE / `<= 1/35` Wong; single-index calibration nulls, multi-latent links untested; E2.2 linear-vs-monotone scale dependence on SMN1; IKBKAP monotone collapse as an isotonic-transfer artifact on a 98.3% zero-inflated step target; HARPE $\alpha = 0.1$ floor & `17c+nc10` shrinkage confounding; BRCA2 scope vs random/nulls).
  - Renamed T3 `cohorts/null/` to **control-vs-control pseudo-label calibration**; disclosed `VAL_DEV` `chrX` inclusion, fixed-`best_k` retention CIs, and unadjusted multiplicity of SBS2 `[-4,-5,+2]` (`p = 0.04356 / 0.0498` among 7 candidates).
  - Upgraded [`scripts/verify_handoff_parity.py`](scripts/verify_handoff_parity.py) to check contextual key-value patterns (no trivial `1.0` substrings), run-start freshness against scripts + imports (noting auditor-reproduced `v05`), and absence of retracted uncommitted literals across the Pass-3 handoff and `VAL_DEV_PREREGISTRATION.md` (corrected per `T01-S20(i)`).

---

## Entry 008 — 2026-12-04 — `[01_weft_skeleton]` `AUDIT 1` Pass-3 **GO** Cleared — `VAL_DEV` Held Sealed for `~/code/weft-scalefree` Unification
- **Audit Pass-3 Verdict (`docs/audit/AUDIT_LOG.md:1216–1317`):** Claude Fable logged **`GO`** for Track 01 (`01_weft_skeleton`) at commit `4ee71fc` (all 5 Pass-1 blockers + `T01-S14` resolved; `v01`–`v05` byte-identical to `6fe0f1a`; `verify_handoff_parity.py` `26/26 PASS`).
- **O.J.R. Post-`AUDIT 1` Unification Hold (`VAL_DEV` & `VAULT_FINAL` Kept Sealed):**
  - Because Tracks `01_weft_skeleton`, `04_weft_scalefree`, and `06_weft_protdd` are unifying into `~/code/weft-scalefree` after `AUDIT 1` clears (and Tracks 01 & 04 used different hash salts on HARPE and Wong 2018), O.J.R. directed **NOT** to run standalone `v06_val_dev_confirmatory.py` so all three tracks can lock a clean **intersection split** and run one unified `VAL_DEV -> VAULT_FINAL` confirmation in `~/code/weft-scalefree`.
- **Transparent Aborted-Launch Disclosure (`T01-S19` item 2):**
  - Immediately upon seeing Claude Fable's `GO` verdict (19:11 UTC), `v06_val_dev_confirmatory.py --confirm-audit1-go` was launched (`task-644`, after clean-tree check + `verify_handoff_parity.py 26/26 PASS`) and **canceled by O.J.R. at 19:12:45 UTC** before completing.
  - Exact stdout prior to cancellation:
    ```text
    === Track 01 (WEFT-Skeleton) ONE-SHOT VAL_DEV CONFIRMATORY EXECUTION ===
      [T2B Wong BRCA2 VAL_DEV done (22.8s)]
      [T2B Wong IKBKAP VAL_DEV done (48.6s)]
      [T2B Wong SMN1 VAL_DEV done (75.5s)]
    ```
  - **Epistemic impact: ZERO.** Zero metrics, p-values, or endpoint outcomes were printed to stdout or written to disk (`results/v06_val_dev_confirmatory.json` does NOT exist; `NO_V06_PROCESS` verified). T3 PCAWG `VAL_DEV` and T1 HARPE `val_dev` were never reached or opened; `psi_9nt.txt` was read in memory by the canceled process with zero information exposed.
- **`T01-S20` Wording Cleanup:** Fixed Entry 006 Berkson wording, Entry 007 / `verify_handoff_parity.py` docstring scope (Pass-3 handoff + `VAL_DEV_PREREGISTRATION.md`), and noted that `v03_t3_apobec3a_dev.json` retains key name `real_genome_null_dev` for `6fe0f1a` byte-identity (renamed to `ctrl_pseudolabel_calibration` in `v06` and all downstream unification docs).


