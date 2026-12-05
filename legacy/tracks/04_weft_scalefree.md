# Track 04 — `WEFT-ScaleFree`: Two-Tier Scale-Free Epistasis (`ACM-L2` + `GE-WEFT` + WEFT LD-Balancing)

- **Triage Verdict:** **TIER 2 — `EXPLORE TOY THEORY FIRST` (Strict 48-Hour Synthetic + Arm-1B Kill Gate)**
- **Scores:** Climbability **7.5 / 10** | Upside **7.5 / 10** *(**8.5 / 10** for unified Two-Tier primitive; **5.0 / 10** if local `ACM-L2` alone)*
- **Origin:** Fresh Pure Theory motivated by `weft-microbe` Arm 1B (`222/249` raw-scale false order-2 hits) and `weft-epidemiology` censoring/link blowups (Hill 4)
- **Strict Scope:** Strictly non-audit; zero CRISPR; pure statistical primitive.

---

## 1. Core Mathematical Architecture & Three Mandatory Theorem Corrections

Standard WEFT fixes one parametric link (`identity` in $\eta$ or `log` in $\theta$). Under $Y = g(\phi(x)) + \varepsilon$ with an unknown monotone link $g \in \mathcal{G}_\uparrow$, link curvature projects directly onto order-2 interactions. Replace the additive linear subspace with its monotone orbit:
$$\mathcal{M}_{\text{add}}(4 \times 4) = \left\{ M \in \mathbb{R}^{4 \times 4} : \exists\, g \in \mathcal{G}_\uparrow,\; \alpha, \beta \in \mathbb{R}^4 \text{ s.t. } M_{ab} = g(\alpha_a + \beta_b) \right\} = \bigcup_{\pi \in \mathcal{A}_{4\times 4}} \mathcal{C}_\pi.$$

### Three Mathematical Corrections (Read Before Writing Line 1!)
1. **Double cancellation is NOT sufficient on $4 \times 4$:** By Scott (1964) & Fishburn (1997/2001), **triple cancellation** can fail on $4 \times 4$ even when single & double cancellation hold on all sixteen $3\times 3$ submatrices. *Fix:* Never hard-code axioms—use **Scott's Theorem / 8-variable LP feasibility** (microseconds, exact for any $4\times 4$ or $4^3$!).
2. **Exact Zero-Power Theorem for Local `ACM-L2`:** Every positive-factor bilinear interaction satisfies:
   $$\alpha_a + \beta_b + \lambda \alpha_a \beta_b = \frac{1}{\lambda}\Big(\exp\big(\log(1+\lambda\alpha_a) + \log(1+\lambda\beta_b)\big) - 1\Big) \in \mathcal{M}_{\text{add}}!$$
   No per-pair link-invariant test on Earth has power $> \alpha$ against order-preserving magnitude epistasis! Therefore we **MUST** build a **Two-Tier Unified Engine**:
   - **Tier 1 (`ACM-L2` — Local Conjoint Non-Removability Certificate):** Cell-precision-weighted $L^2$ projection onto $\mathcal{M}_{\text{add}}$ (certifies interactions that *no* monotone transform on Earth can remove).
   - **Tier 2 (`GE-WEFT` — Cross-Fitted Shared-Link Monotone-Spline WEFT):** Fits one shared global monotone I-spline/isotonic $\hat g$ + additive $\hat\phi(x) = \sum_k \hat\beta_k(x_k)$ out-of-fold, then tests $4\times 4$ residual interactions via HC3/sandwich Wald + max-$T$ heteroscedastic wild bootstrap (recovers order-preserving specific epistasis!).
3. **Naive Permutations Fail & LD Breaks Marginalization:**
   - Under $H_0$, permuting $Y$ within $A$ destroys $\beta_B$; residual permutation fails under heteroscedasticity. Must use **cell-level heteroscedastic wild/parametric bootstrap centered at $\hat\mu^{\text{proj}} \in \mathcal{M}_{\text{add}}$**.
   - **Hidden WEFT Synergy (Marginalization Theorem):** Under global additive $Y = g(\sum_k \beta_k(X_k)) + \varepsilon$, if sites have LD, $S_{-ij} \mid (X_i, X_j)$ shifts across cells and **breaks** $\bar\mu \in \mathcal{M}_{\text{add}}$! **WEFT IPF / entropy-balancing weights** matching marginal $P^*(S_{-ij})$ across all 16 cells **restore** $\bar\mu^* \in \mathcal{M}_{\text{add}}$ identically!

---

## 2. 48-Hour `v0.1` Kill Gate (Must Pass Before Promoting to Tier 1)

- **Benchmark `ACM-L2` + `GE-WEFT` against Standard WEFT ANOVA, Log-IPF, and Carlson-style $2\times 2$ rank inversion across:**
  - **10 Nasty Monotonic Null Distortions** ($0$ planted interactions, $L=20$, i.i.d. + LD + heteroscedasticity + censoring): $\exp(3z)$, $(z_+)^3$, $\sigma(4z-2)$, steep Hill $z^6/(1+z^6)$, hard clip $\mathrm{clip}(z,-1,1)$, binomial-probit $\mathrm{Bin}(N,\Phi(z))/N$, multiplicative log-normal $\exp(\phi+\varepsilon)$, two-plateau staircase, Box-Cox ($\lambda=-0.5$), and empirical-CDF warp **with strong LD**.
  - **3 Planted Alternatives:** (Alt-1) crossover/WC pairing; (Alt-2) non-crossover double/triple-cancellation violation; (Alt-3) smooth order-preserving bilinear synergy.
- **Hard Pass Criteria:**
  1. Empirical FWER $\le 0.05$ across **all 10 nulls** (including LD Null #10 via WEFT balancing, while standard ANOVA/IPF hits $\approx 1.00$);
  2. Solve the **non-convex cone-boundary calibration problem** *without* prohibitive $500\times$ double-bootstrap overhead (test studentized / least-favorable / outer-envelope bootstrap);
  3. On `weft-microbe` Arm 1B (`Dorado WGA`), automatically crush the `222/249` raw-scale false order-2 hits down to **0 (FWER $\le 0.05$)** with zero manual `log()` transform!

---

## 3. `v0.2 → v0.3` Real `DEV` Climb (Only If `v0.1` Clears)
- **`v0.2`:** Fast branch-and-bound / canonical-cone projection (`< 0.5 ms`/pair) + extension of 12-variable Scott LP + PAVA to **$4^3$ three-way epistasis**.
- **`v0.3`:** Real `DEV` discovery on:
  1. **HARPE DPR (`DEV 121,930`, `+17..+35` randomized synthetic promoters, ALREADY STAGED LOCALLY via `weft-audit`!):** Massive clean Order-2 epistasis (`78–86/171` FWER pairs, `+0.034–0.039` held-out `ΔR²` above Order-1) with zero LD/genomic drift — ideal showcase separating removable global transcription nonlinearity from shared-link `GE-WEFT` and certified non-removable `ACM-L2` epistasis! *(Reuse `weft-audit`'s audited block-local Hoeffding + Order-1 Gram orthogonalization idiom.)*
  2. **Wong 2018 5'SS MPSA** (bounded PSI $\in [0,1]$ with severe floor/ceiling saturation) and **GB1 / avGFP DMS**, cleanly partitioning every pair into: (1) removable global curvature, (2) shared-link order-preserving specific epistasis, and (3) certified non-removable epistasis—head-to-head against Dunn & Anderson (*Psych Methods* 2024/2026) and Carlson, Andrews & Simons (*PNAS* Sept 2025).

---

## 4. Fatal-Flaw Fences
- **Crowded Narrative:** Standalone `ACM-L2` is sandwiched by Dunn & Anderson (2024/2026) and Carlson et al. (*PNAS* 2025). Only the **unified Two-Tier (`ACM-L2` + `GE-WEFT` + WEFT LD-balancing) genomic FWER engine** clears the novelty bar.
- **Censored Floor Collapse:** When 70–85% of genotypes sit on a dead floor, active subtables shrink to $2\times 2$ or $2\times 3$ and `ACM-L2` power collapses (must report active-cell rank explicitly).
- **Non-Convex Boundary FWER:** If single-bootstrap calibration fails near flat cone apexes and requires unworkably slow double bootstrap at $p \le 10^{-4}$ FWER tails, **DROP**.
