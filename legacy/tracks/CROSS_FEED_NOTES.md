# Cross-Feed & Post-`AUDIT 1` Unification Notes (`docs/CROSS_FEED_NOTES.md`)

> **Date:** 2026-12-04 | **Audience:** All active chats in `weft-hillclimb` (Chats 1–6 + Tier-2 / Promoted `05_weft_ribo` & `07_weft_radon`)
> **Concurrency Rule:** Read-only shared memo — do **not** edit sibling workspaces during concurrent runs. Apply relevant items strictly inside your own workspace (and **never** mutate already-frozen `AUDIT 1` commits while Claude Fable is auditing them; queue changes cleanly for post-`AUDIT 1` / next pass!).
> **Portfolio Seal Note:** `weft-phase` and `eccdna_investigation` are crossing/finishing `AUDIT 3` untouched — any cross-repo experiments involving `weft-phase` or `eccdna_investigation` wait until after their `AUDIT 3` closeout.

---

## 1. Strategic Architecture: Planned Post-`AUDIT 1` Unification (`01` + `04` + `06`)

**O.J.R. Directive (2026-12-04):** Once Tracks **`01_weft_skeleton`**, **`04_weft_scalefree`**, and **`06_weft_protdd`** clear their individual `AUDIT 1` (`DEV`) passes, we will **unify all three into ONE cohesive flagship methodological framework** (*"Scale-Free, Calibrated Higher-Order Sequence Epistasis & Causal Interaction Graphs"* across DNA, RNA, and proteins):

| Pillar | Source Track | Core Contribution to the Unified Suite |
|---|---|---|
| **Pillar A — Exact Scale-Free Non-Removability** | **`04_weft_scalefree`** | Exact `K = 6,660` $4\times 4$ additive cones + `37-LP` $4^3$ $\mathcal{M}_{\text{pair}}$ certificates + Doubly-Robust AIPW LD-balancing + single-bootstrap GMS/envelope calibration |
| **Pillar B — 5-Regime Causal Graphical Disambiguation** | **`01_weft_skeleton`** | Exact Pythagorean CMI decomposition $I(i;j\mid k) = \Delta_{ij\mid k}^{(2)} + D_3$ + 5-regime classification (chains vs. unshielded colliders vs. Potts triangles vs. pure 3-body synergies) + `WEFT-Secant` hidden-subtype test |
| **Pillar C — High-Order ($k=2,3,4$), $\Sigma=20$ Harmonics & Asymmetric-Floor `dd`** | **`06_weft_protdd`** | Neyman-orthogonal sequential SIM $k=2,3,4$ + Adaptive-Ridge $\hat\phi^{(3)}$ + Biophysical Harmonic $\oplus$ 1-df $\mathcal{B}^\perp$ SKAT + division-free **Matched-Fisher EIV-Huber `Latent-IF dd`** |

### Shared Design Targets for `01`, `04`, and `06` After `AUDIT 1` Clears
1. **The Unified New Primitive — `ScaleFree-Skeleton` (`04` × `01`):**
   - Replace fixed-scale conditional independence with the **conjoint conditional-independence cone** $\mathcal{M}_{\text{chain}}(4^3) = \{g(\alpha_{ik} + \beta_{jk})\} \subset \mathcal{M}_{\text{pair}}(4^3) = \{g(\alpha_{ij}+\beta_{jk}+\gamma_{ik})\}$ (4 slice-wise $4\times 4$ `ACM-L2` cones sharing one global monotone order).
   - Gives a **100% link-invariant, censoring-safe 5-regime graphical skeleton** certifying non-removable direct edges, non-removable colliders, and non-removable 3-body synergies directly on raw floored MPRAs (`Wong`, `HARPE`, `CR9114`, `Omicron`).
2. **Exact $2^3$ Conjoint Non-Removability Certificates on Binary Protein Libraries (`04` → `06`):**
   - On `06_weft_protdd`'s binary combinatorial libraries (`CR9114` $2^{16}$, `Omicron BA.1 RBD` $2^{15}$), a 3-way table has only $2^3 = 8$ cells (vs. $64$ for DNA), so exact conjoint LP + PAVA certification runs in **microseconds** — proving which antibody/escape $k=3,4$ couplings are invariant to *every* monotone link on Earth (beyond `MoCHI`'s parametric 2/3-state physics).
3. **Two-Context Scale-Free `dd` on DNA/RNA MPRAs (`06` → `04`):**
   - Drop `06_weft_protdd`'s **Matched-Fisher EIV-Huber `Latent-IF dd`** directly into `04_weft_scalefree` to unlock asymmetric-floor two-context `dd` on `Wong 2018` (`BRCA2` vs `SMN1` vs `IKBKAP`, where assay floors differ dramatically!).
4. **Shared Interface Hygiene:** Keep core estimators cleanly modular (`fit_sim`, `project_conjoint_cone`, `pythagorean_cmi_5regime`, `matched_fisher_dd`) with consistent JSON result schemas so merging into a single unified repo/package after `AUDIT 1` is painless.

---

## 2. Urgent Anti-Mirage Action Items & Per-Track Cross-Feeds (Usable Right Now)

### URGENT — For Chat 1 (`01_weft_skeleton`) & Chat 5 (`04_weft_scalefree`): HARPE DPR Plasmid-Junction Audit
- **Origin:** `weft-audit` Steer 31 (`weft-audit/KILL_REPORT.md` §3, `ed595dc`).
- **Finding:** On **HARPE DPR** (`+17..+35`), **`~40%` of the post-dinucleotide Order-2 pair gain sits directly on the fixed plasmid boundary junctions (`+17` adjacent to constant `+16=C`, and `+35`)**, and **`20.97%` of rows have `score = 0`** in ≥1 replicate (the remaining interior `+18..+34` pair structure is genuine and reproducible).
- **Action (pre-empts a likely Fable steer!):** Whenever reporting HARPE DPR pair or triplet discoveries (in next pass or `VAL_DEV` pre-registration), explicitly split counts/metrics into:
  - **Junction-touching (`+17` or `+35`)** vs.
  - **Strictly interior (`+18..+34`)**, plus sensitivity on strictly positive (`score > 0` in both replicates) rows!
- *(Do NOT alter already-frozen `AUDIT 1` commits mid-review; add as a clean diagnostic in your next pass or `VAL_DEV` prep.)*

---

### For Chat 2 (`02_weft_fiber`): Borrow `WEFT-Skeleton` 5-Regime Disambiguation on $2^3$ Chromatin Hubs
- **Origin:** `workspaces/01_weft_skeleton/` (`WEFT-Skeleton`).
- **Action:** Alongside pure 3-body cooperativity ($\theta_{123}$), apply `01_weft_skeleton`'s exact Pythagorean split $I(i;j\mid k) = \Delta_{ij\mid k}^{(2)} + D_3$ directly on your **$2^3$ binary chromatin occupancy tables** (1 df per term, exact in microseconds!).
- **Payoff:** Instantly separates:
  1. **Transitive chains** ($E_1 - E_2 - P$: indirect enhancer-promoter edge mediated by $E_2$),
  2. **Redundant enhancer OR-gate colliders** ($E_1 \to P \leftarrow E_2$: marginally independent enhancers that anti-correlate only when conditioned on promoter $P$!), and
  3. **True irreducible 3-body transcriptional hubs** ($D_3 > 0$, $\theta_{123} > 0$).
- Also note your **bimodal `NN-RMSE` PCR-duplicate catch (`22–81%` in `DAF-seq`)** + external `LPO/LTO` (`excl_bp=300`) stratification is a huge reusable anti-mirage contribution across single-molecule/amplicon tracks (`06_weft_protdd` independently hit `7.67×` clonal-jackpot overdispersion in `PSERM Rep 1`!).

---

### For Chat 3 (`03_weft_repair`) & `07_weft_radon`: LOO-Radon `s=3` / Bulge-Blur on APOBEC3A ssDNA Hairpins
- **Origin:** `workspaces/tier2_lab/07_weft_radon/` (`radon_v01_gate.py`, `radon_v02_dev_smoke.py`).
- **Discovery:** Extending LOO-Boltzmann Radon down to **`s = 3` (`j - i = 3`)** while keeping stem alignment strictly at `markov_buf = 3` (`|i'-i|, |j'-j| >= 3`) enables **100% selection-free measurement of tight 3-nt/4-nt hairpin loop contacts** (`G₁·A₄`, `U₁·G₄` — forbidden by ViennaRNA!).
- **Action (Post-`AUDIT 1` / Exploratory):** Test `07_weft_radon`'s LOO-Radon `s=3`/`s=4` + bulge-blur (`Δc ∈ {-1,0,+1}`) on `SBS2` vs `SBS13` ssDNA hairpin windows (directly intersecting `01_weft_skeleton`'s `SBS2 [-4,+1,+2]` 3-body synergy `G²=66.87`!).

---

### For Promoted Track `05_weft_ribo` ↔ Track `06_weft_protdd`: Biophysical Harmonic/SKAT & Conditional-Binomial `dd` Cross-Swap
- **Swap 1 (`06` → `05_weft_ribo` for `v0.2` Order-3 Tripeptides):**
  - Instead of paying `336 df` for `AA|G6` and shrinking `8,000`-cell Order-3 tripeptides via isotropic BLOSUM62 alone, test **`06_weft_protdd`'s orthogonal biophysical harmonic split** ($V_j = \mathcal{B}_j(r=4) \oplus \mathcal{B}_j^\perp\text{ SKAT}$: charge, steric volume, Pro/Gly kink, hydrophobicity + 1-df $\mathcal{B}^\perp$ SKAT variance-component score test).
  - Compresses Order-3 tripeptides from `8,000 df → 64 df + 1 df SKAT` while keeping full power on discrete `D-x-P` / `P-P-P` exit-tunnel spikes!
- **Swap 2 (`05` → `06_weft_protdd` for `PSERM` FACS Counts):**
  - `05_weft_ribo`'s **exact conditional-binomial `dd` with fixed effects** (conditioning `Sort_High | (Sort_High + Sort_Low)` with quasi-binomial overdispersion) cancels arbitrary nonlinear library/synthesis bias algebraically on the native logit link — a clean complement to `06_weft_protdd`'s `PSERM` Emibetuzumab analysis.
- **Note for Tier-2 Agent:** O.J.R. has explicitly green-lit promoting **`05_weft_ribo`** and **`07_weft_radon`** out of `tier2_lab` into their dedicated `workspaces/05_weft_ribo/` and `workspaces/07_weft_radon/` workspaces!

---

### For Promoted Track `07_weft_radon`: Pair LOO-Radon with `01_weft_skeleton` for MSA-Free 3-Body RNA Base Triples
- **Origin:** `workspaces/01_weft_skeleton/` (`WEFT-Skeleton` + `WEFT-Secant`).
- **Action (for `v0.3` on Drosha / Mikl PRF / Terminators):** Once LOO-Boltzmann Radon (`markov_buf = 3`) aligns variable-register stems without `RNAfold` circularity, run `01_weft_skeleton`'s exact $4^3$ Pythagorean CMI + `WEFT-Secant` directly on the LOO-aligned stem+loop coordinates to test **selection-free 3-body closing-pair × loop-base triads** (e.g., `C-G` closing pair coupling to `G₁·A₄` / `U₁·G₄` tetraloop geometry) in non-homologous sequences with zero MSA!
