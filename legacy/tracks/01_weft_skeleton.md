# Track 01 — `WEFT-Skeleton`: Exact Pythagorean CMI Decomposition & 5-Regime Graphical Disambiguation

- **Triage Verdict:** **TIER 1 — `CLIMB NOW`**
- **Scores:** Climbability **9.0 / 10** | Upside **8.5 / 10**
- **Origin:** Fresh Wild-Card Pure-Stats Theory (Hill 8 Champion)
- **Strict Scope:** Strictly non-audit; zero CRISPR; pure statistical primitive & biological sequence discovery.

---

## 1. Core Mathematical Breakthrough (Built Directly on WEFT's $4^3$ PEXT + IPF Engine)

Every $4 \times 4 \times 4$ triplet table $P_{ijk}$ ($64$ cells) is counted in nanoseconds by WEFT's BMI2 `_pext_u64` core. Consider the nested $e$-flat log-linear submanifolds on $(i, j, k)$:
$$\mathcal{E}_{[i][j][k]} \;\subset\; \mathcal{E}_{[ik][jk]} \;\subset\; \mathcal{E}_{[ij][jk][ik]} \;\subset\; \mathcal{E}_{[ijk]}$$
Let $Q_{\text{chain}}(a,b,c) = \frac{P_{ik}(a,c)P_{jk}(b,c)}{P_k(c)}$ be the **closed-form** MLE of conditional independence $X_i \perp X_j \mid X_k$, and let $Q_{\text{pair}} = \hat{P}_{[ij][jk][ik]}$ be the all-2-way pairwise Potts MLE (**WEFT's existing $4^3$ IPF I-projection**). Because $Q_{\text{pair}}$ and $P_{ijk}$ share exact $(ij), (jk), (ik)$ marginals and $\log(Q_{\text{pair}}/Q_{\text{chain}}) \in \mathcal{E}_{[ij][jk][ik]}$, the cross-term vanishes identically, yielding an **exact, strictly non-negative Pythagorean decomposition of Conditional Mutual Information (CMI)**:
$$I(X_i; X_j \mid X_k) \;=\; D_{\text{KL}}\!\left(P_{ijk} \,\|\, Q_{\text{chain}}\right) \;=\; \underbrace{D_{\text{KL}}\!\left(Q_{\text{pair}} \,\|\, Q_{\text{chain}}\right)}_{\Delta_{ij \mid k}^{(2)} \;\ge\; 0 \;\text{(pure direct 2-body edge)}} \;+\; \underbrace{D_{\text{KL}}\!\left(P_{ijk} \,\|\, Q_{\text{pair}}\right)}_{D_3(i,j,k) \;\ge\; 0 \;\text{(pure 3-body synergy)}}$$
and of total multi-information:
$$D_{\text{KL}}\!\left(P_{ijk} \,\|\, P_i P_j P_k\right) \;=\; I(X_i; X_k) + I(X_j; X_k) + \Delta_{ij \mid k}^{(2)} + D_3(i,j,k).$$

### Exact 5-Regime Triplet Taxonomy
From $(I(i;j),\; \Delta_{ij \mid k}^{(2)},\; D_3)$:
1. **Transitive Chain** ($i - k - j$): $I(i;j) > 0,\; \Delta_{ij \mid k}^{(2)} = 0,\; D_3 = 0 \implies$ **prune indirect edge $(i,j)$**.
2. **Pure 3-Body Synergy** ($[ijk]$): $\Delta_{ij \mid k}^{(2)} = 0,\; D_3 > 0 \implies$ **irreducible ternary contact** (standard CMI falsely inserts a direct edge $(i,j)$; Potts cannot represent it).
3. **Unshielded Collider / Compensatory Switch** ($i \to k \leftarrow j$): $I(i;j) \approx 0,\; \Delta_{ij \mid k}^{(2)} > 0 \implies$ **explaining-away OR-gate missed by all marginal scanners and moralized into fake edges by Potts**.
4. **Direct Pairwise Triangle** ($[ij][jk][ik]$): all three $\Delta^{(2)} > 0,\; D_3 = 0$.
5. **Mixed Triangle + Ternary**: $\Delta^{(2)} > 0$ and $D_3 > 0$.

### Finite-Sample Exact Calibration & Two-Sample Dual
- **One-Sample Exact Null:** Under $H_0: X_i \perp X_j \mid X_k$, **stratified permutation of $X_i$ within each $X_k \in \{A,C,G,T\}$** preserves $N_{ik}, N_{jk}, N_k$ identically, yielding exact finite-sample Westfall–Young max-$T$ FWER valid even under 95% base conservation and structural zeros.
- **Two-Sample ($2 \times 4^3$) Case-vs-Control Dual:** For label $Y \in \{0,1\}$, the conditional no-direct-edge log-odds model $[ijk][Yik][Yjk]$ decouples across $X_k$ into **4 independent $2 \times 4^2$ IPF problems** (WEFT's existing $S=4$ stratified IPF), giving the exact Pythagorean split $\Delta_{Y; ij\mid k}^{(2)} + D_3^Y(i,j,k)$ (calibrated via fitted-null parametric bootstrap on the 128-cell table).

### Companion Diagnostic: `WEFT-Secant` (Hidden $K$-State Mixture vs. Irreducible 3-Body Synergy)
Whenever $D_3(i,j,k) > 0$, test whether it arises from a Simpson's-paradox mixture of $K=2$ independent (order-1 PWM) subtypes (e.g., U2/U12 introns, TATA/TATA-less promoters) via **$4 \times 16$ matrix flattening rank & rank-2 Non-Negative Tensor Factorization (`NTF`) KL-residual** (by Segre secant / Kruskal's theorem, order-1 $K=2$ mixtures have flattening rank $\le 2$ and zero rank-2 NTF KL-residual; irreducible 3-body synergies have rank $3\text{–}4$ and strictly positive residual).

---

## 2. Hillclimb Trajectory (`v0.1 → v0.3`)

- **`v0.1` — Synthetic 5-Regime Exactness & Calibration Gate (`workspaces/01_weft_skeleton/scripts/`, `< 150` lines Python, `< 5 s`):**
  - Simulate $N = 5{,}000$, $L = 20$ sequences planting simultaneously: (1) 5-site Markov chain + stacked WC hairpin (indirect diagonal shadows), (2) unshielded OR-gate collider with exact $I(i;j)=0$, (3) pure pairwise Potts triangle, (4) pure 3-body parity/base-triple gadget, (5) 95%-conserved sites with structural zeros.
  - **Hard Gates:** (i) Pythagorean identity residual $< 10^{-12}$ everywhere; (ii) within-$X_k$ permutation FWER $\le 0.05$ on chains/skewed tables where asymptotic $\chi^2$ explodes; (iii) 5-regime confusion matrix F1 $> 0.95$, strictly beating marginal WEFT and `plmDCA`.
- **`v0.2` — Order-2 Conditioning ($|S|=2$, 16 Strata) + Two-Sample $2\times 4^3$ + `WEFT-Secant` Diagnostic:**
  - Extend exact Pythagorean pruning to $|S|=2$ ($4^4=256$ cells, $16$ strata) to break diamond graphs ($i - k_1 - j$ & $i - k_2 - j$).
  - Benchmark two-sample $\Delta_{Y;ij\mid k}^{(2)} + D_3^Y$ power vs. $N \in [500, 50\text{k}]$ and add an `eff_stratum_n` sparsity diagnostic.
  - Port inner loop to Rust (`_pext_u64` + IPF) only once Python gates pass cleanly.
- **`v0.3` — Real `DEV` Zero-Phylogeny Biological Targets:**
  1. **HARPE DPR (`+17..+35` Randomized Synthetic Promoters, `DEV 121,930`, ALREADY STAGED LOCALLY via `weft-audit`!):** Zero phylogeny, zero genomic GC drift, and `weft-audit` `CP1-T1` just proved **78–86 / 171 pairs are FWER-significant above Order-1** (including **60–68 non-adjacent long-range pairs**, adding `+0.034–0.039` held-out `ΔR²`)! Ideal flagship showcase to de-hairball 60+ long-range pairs into direct physical contacts vs. transitive chains vs. unshielded colliders vs. true 3-body synergies! *(Note: reuse `weft-audit`'s audited block-local Hoeffding centering + Order-1 Gram orthogonalization when porting to continuous readouts.)*
  2. **Human Canonical 5' Splice Sites (`GENCODE` `[-3..+6]` + flanks, $N \approx 200\text{k}$, + `Wong 2018` `BRCA2` MPSA):** Prune `+3..+6` indirect stacking shadows, test whether `-1/+5` compensatory seesaw is an **unshielded collider**, and separate true U1-bulge 3-body synergies ($D_3$) from pairwise triangles & U2/U12 subtype mixtures (`WEFT-Secant`).
  3. **APOBEC3A Somatic Hairpin Windows (`~/data/weft_shared/pcawg/`):** Verify retention of true WC stem rungs `(-4,+1), (-5,+2), (-6,+3)` while pruning stacking off-diagonals `(-4,+2), (-5,+1)`.
  4. **Stretch:** Bacterial tRNA / SAM-I riboswitch crystal-structure base triples (`9-12-23`, `13-22-46`) vs. `R-scape` + `plmDCA` (with explicit phylogenetic caution).

---

## 3. Fatal-Flaw Fences
1. **Multi-path & Global Latent Confounding Wall:** $|S| \in \{1,2\}$ only d-separates local paths (treewidth $\le 2$). Global phylogeny, isochore GC drift, or subtype mixtures leak through. *Fence:* Restrict primary claims to anchored zero-phylogeny cis-regulatory/mutational/experimental windows + pair with GC strata and `WEFT-Secant`.
2. **Sparsity Power Loss at $|S|=2$:** At 95%-conserved sites, 16 strata starve minority cells (conservative failure to prune). *Fence:* Mandatory `eff_stratum_n` reporting.
3. **Post-Selection Sequential Pruning FWER:** Calibrate simultaneously via Westfall–Young max-$T$ over all candidate $(i,j,k)$ ($\binom{L}{3}=4{,}060$ at $L=30$) or split-sample confirmation.
