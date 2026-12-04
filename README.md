# `weft-scalefree` — Scale-Free, Calibrated Higher-Order Sequence Epistasis & Causal Interaction Graphs

> **Unified Flagship Methods Repository** combining the three `weft-hillclimb` methodological breakthroughs once each clears `AUDIT 1`:
> 1. **`04_weft_scalefree`** — Exact Conjoint Non-Removability (`K = 6,660` $4\times 4$ additive cones + `37-LP` $4^3$ $\mathcal{M}_{\text{pair}}$ + Doubly-Robust AIPW LD-balancing + single-bootstrap GMS/envelope FWER),
> 2. **`01_weft_skeleton`** — Exact Pythagorean CMI Decomposition ($I(i;j\mid k) = \Delta_{ij\mid k}^{(2)} + D_3$) + 5-Regime Graphical Disambiguation + `WEFT-Secant` hidden-subtype diagnostic, and
> 3. **`06_weft_protdd`** — Neyman-Orthogonal Sequential SIM ($k=2,3,4$) + Biophysical Harmonic $\oplus$ 1-df $\mathcal{B}^\perp$ SKAT + Division-Free **Matched-Fisher EIV-Huber `Latent-IF dd`**.

---

## Core Scientific Premise

Across DNA, RNA, and protein combinatorial assays (MPRAs, DMS, splicing libraries, antibody maturation pools, and natural genomes), standard interaction tests break along three orthogonal axes:
1. **Link/Scale Distortion & Censoring Floors:** Unknown monotonic transfer functions $Y = g(\phi(x)) + \varepsilon$ (steep folding cliffs, dead assay floors, skewed counts) project additive curvature directly onto order-2/3/4 interactions and fake differential epistasis (`dd`) when two traits have asymmetric censoring floors.
2. **Marginal Hairballs & Subtype Mixtures:** Marginal pairwise/triplet scanners cannot separate direct physical contacts from transitive chains, unshielded colliders, or Simpson's-paradox subtype mixtures.
3. **Alphabet Explosion ($\Sigma = 20$) & LD Confounding:** $20^k$ contingency tables starve at $k \ge 2$, while genomic LD breaks marginal link-invariance unless background scores are balanced.

`weft-scalefree` unifies all three axes into a single calibrated, CPU-fast statistical engine — featuring the emergent **`ScaleFree-Skeleton`** primitive (link-invariant, censoring-safe 5-regime graphical disambiguation) alongside exact conjoint non-removability certificates and asymmetric-floor `dd`.

---

## Documentation & Governance
- **[`docs/SCIENTIFIC_BLUEPRINT.md`](docs/SCIENTIFIC_BLUEPRINT.md)** — Unified mathematical architecture, cross-pillar integrations, benchmark suite (`DEV` / `VAL_DEV` / `VAULT_FINAL`), and HARPE junction-guard requirements.
- **[`AGENTS.md`](AGENTS.md)** & **[`CLAUDE.md`](CLAUDE.md)** — Two-Speed `SANDBOX` → Builder-Submitted `CONFIRMATORY` governance + AWS EC2 Spot access rules (`~/.ssh/motif-claude.pem`, untracked).
- **[`AUDIT_STATE.md`](AUDIT_STATE.md)** & **[`LAB_NOTEBOOK.md`](LAB_NOTEBOOK.md)** — Live unification intake gate, vault seals, and iteration ledger.
- **Activation Gate:** Staged cleanly to receive frozen `AUDIT 1`-cleared modules from `~/code/weft-hillclimb/workspaces/{01_weft_skeleton,04_weft_scalefree,06_weft_protdd}/` **strictly after all three clear `AUDIT 1`**, preserving every `VAL_DEV` and `VAULT_FINAL` vault seal verbatim!
