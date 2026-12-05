# Track 06 — `WEFT-ProtDD`: Dual-Trait `dd` Protein Specificity-Decoupling + Sequential SIM-Stratified $k=2,3,4$ + Biophysical Harmonic/SKAT

- **Triage Verdict:** **TIER 2 — `EXPLORE TOY THEORY FIRST` (Strict 48-Hour Synthetic 4-Gate + 1-Day `Makowski`/`CR9114` Smoke)**
- **Scores:** Climbability **7.0 / 10** | Upside **7.5 / 10** *(drops to **4.0 / 10** if diluted into single-trait $k=2$ DMS, where `MoCHI` + Carlson–Andrews 2025 already dominate!)*
- **Origin:** Fresh Reimagining of WEFT Möbius Inversion on Protein Sequences ($\Sigma = 20$) (Hill 2)
- **Strict Scope:** Strictly non-audit (`ESM`/`ProGen` auditing stays in `weft-audit`); zero CRISPR; anchored specifically on **Dual-Trait `dd` Specificity-Decoupling**, **Combinatorial $k=2,3,4$**, and **Biophysical Harmonic + $\mathcal{B}^\perp$ SKAT**.

---

## 1. Core Mathematical Breakthrough (3 New Primitives + 2 Dead Ends Killed Up Front)

**Killed Up Front (Never Build):** (1) `SPRIGHT` / coding-theoretic peeling on observational DMS (requires active coset queries); (2) naive 20-AA $\to \{0,1\}^L$ mutation binarization (destroys sign-canceling salt bridges like `(D,K)` vs `(D,D)`—reserve $\{0,1\}^L$ strictly for genuinely biallelic combinatorial libraries like `CR9114` $2^{16}$ and `Omicron RBD` $2^{15}$).

### Primitive 1 — Biophysical Harmonic Tensor + $\mathcal{B}^\perp$ SKAT Score Split (for $\Sigma = 20$)
Split the 19-dimensional $L^2(q_j)$-centered AA contrast space orthogonally:
$$V_j = \underbrace{\mathcal{B}_j}_{\dim r \in \{3,4\}: \text{ hydrophobicity, volume, charge, aromaticity}} \;\oplus_{L^2(q_j)}\; \underbrace{\mathcal{B}_j^\perp}_{\dim (19-r): \text{ idiosyncratic chemistry}}.$$
- Replace sparse $20^k$ cell tables with the dense $r^k \times r^k$ weighted Gram matrix ($9\times 9$ or $16\times 16$ for $k=2$; $27\times 27$ for $k=3$) — zero empty-cell blowup even at 5–10% AA-pair coverage and $19\times$ SNR boost on smooth physical chemistry!
- **Critical Rescue:** Pair the $r^k$-df harmonic Wald test with a **1-df Empirical-Bayes / SKAT variance-component score test on $\mathcal{B}_S^\perp$** to catch non-smooth structural spikes (`C-C` disulfides, `P`/`G` backbone kinks, stereospecific H-bonds) without paying $361 - r^2$ df!

### Primitive 2 — Sequential Cross-Fitted Latent-Index Stratification ($k = 2, 3, 4$)
Under $H_0^{(1)}: y = g(\phi^{(1)}(x)) + \varepsilon$ (arbitrary unknown monotone link $g$, including steep folding cliffs & assay-floor left-censoring!), fit a fast CPU cross-fitted monotone Single-Index Model (alternating PAVA/I-spline $\hat g$ + ridge $\hat\beta$), stratify into narrow $\hat\phi^{(1)}$-quantile bins (mirroring WEFT's 64 $\hat p$-strata), weight strata by local slope / Fisher information (so dead assay-floor strata don't dilute power), and run stratified Westfall–Young max-$T$.
- **Critical $k=3,4$ Catch:** True $k=2$ couplings passed through $g(\phi^{(1)} + \phi^{(2)})$ leak massive fake $k=3$ terms under $\hat\phi^{(1)}$-only stratification. Pure $k=3$ requires **sequential stratification on $\hat\phi^{(2)}(x)$** (and $\hat\phi^{(k-1)}$ for order $k$)!

### Primitive 3 — Exact Dual-Trait Factorial `dd` Epistasis (The Flagship Differentiating Wedge!)
On paired traits measured on the same combinatorial library (e.g., FACS-sorted High/Low Affinity vs. High/Low Polyreactivity in **Makowski 2022 Emibetuzumab $6^8$**, or **H1 vs. H3 vs. FluB in Phillips CR9114 $2^{16}$**, or **ACE2 vs. mAb escape in Moulana Omicron RBD $2^{15}$**), WEFT's exact $2 \times 2 \times q^k$ IPF `dd` (or continuous joint-SIM-stratified harmonic `dd`) **cancels shared expression/display bias, synthesis skew, and shared global folding epistasis identically** with zero Boltzmann ansatz—isolating **Pareto-frontier-breaking specificity-decoupling couplings**!

---

## 2. 48-Hour `v0.1` Synthetic 4-Gate + 1-Day Real Smoke

- **Synthetic 4-Gate Harness (`workspaces/tier2_lab/06_weft_protdd/scripts/`, `< 200` lines Python, CPU):**
  Simulate $\{0,1\}^{16}$ and $\Sigma_{20}^{20}$ (sparse $10\%$ coverage + $6^8$) through a **steep folding sigmoid + 30% hard left-censoring floor**, planting 1 salt bridge ($q_i q_j$), 1 hydrophobic contact ($h_i h_j$), 1 idiosyncratic `C-C` disulfide ($\in \mathcal{B}^\perp$), and 1 $k=3$ triad:
  1. *Gate 1 (Sigmoid + 30% Floor Null):* Unstratified WHT fails (FWER $\approx 1.0$); cross-fitted SIM-stratified WEFT holds FWER $\le 0.05$.
  2. *Gate 2 ($k=2 \to 3$ Leakage Null):* $\hat\phi^{(1)}$-only leaks fake $k=3$; sequential $\hat\phi^{(2)}$-stratification restores $k=3$ FWER $\le 0.05$ with $>80\%$ power when $\phi^{(3)} \neq 0$.
  3. *Gate 3 (Sparse Harmonic + $\mathcal{B}^\perp$ SKAT):* At 10% AA-pair sparsity, $r=4$ harmonic hits $>80\%$ power where 361-df $20^2$ gets $<10\%$, AND $\mathcal{B}^\perp$ SKAT recovers `C-C`.
  4. *Gate 4 (Dual-Trait `dd` Mismatched-Slope Null & Power):* Two traits sharing strong folding cliff + expression bias + *mismatched* sigmoid slopes + 2 specificity-decoupling couplings $\implies$ `dd` holds FWER $\le 0.05$ on shared couplings and $>85\%$ power on decoupling couplings.
- **1-Day Real `DEV` Smoke:** Quick prototype on **Makowski Emibetuzumab ($6^8$ Affinity vs Polyreactivity `dd`)** and **Phillips CR9114 ($2^{16}$ H1/H3/FluB)**—promote to Tier 1 only if FWER holds near cliffs AND `dd` surfaces Pareto-breaking couplings neither `MoCHI` nor `vcregression` produces out of the box!

---

## 3. Fatal-Flaw Fences
1. **Single-Trait $k=2$ Dominance by Incumbents:** Never pitch this as single-trait $k=2$ contact prediction on GB1 (`MoCHI` + Carlson–Andrews *PNAS* 2025 already own that).
2. **Sample Starvation at $k \ge 3$ in Random-PCR 20-AA DMS:** Expected count per triple in Sarkisyan avGFP is $0.20$ variants! Restrict position-resolved $k \ge 3$ strictly to **combinatorial libraries** ($L \approx 4\text{–}16$, high per-site rate $p \ge 0.25$).
3. **Estimation-Error Leakage Near Steep Folding Cliffs:** If $\hat\phi$ error $\delta\phi$ leaks FWER via $-g'(\phi)\delta\phi$ near steep cliffs without massive $N$, **DROP** cleanly at `v0.1`!
4. **Continuous Dual-Trait Slope Mismatch:** For continuous traits $(y^{(1)}, y^{(2)})$, naive $y^{(1)} - y^{(2)}$ leaks curvature if slopes differ; use discrete FACS $2\times 2\times q^k$ IPF or joint $(\hat\phi^{(1)}, \hat\phi^{(2)})$ / SIM-inverted calibration.
