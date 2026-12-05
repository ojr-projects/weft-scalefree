# `weft-scalefree` — Scale-Free, Calibrated Higher-Order Sequence Epistasis & Causal Interaction Graphs

> **Flagship Paper 1 Methods Repository** — Active `SANDBOX` unification of `WEFT v1`'s Layer-0 discrete Amari/IPF foundation with three **`AUDIT 1`-cleared** `weft-hillclimb` pillars (full verbatim upstream code, results, notebooks, and audit trails archived read-only in [`legacy/`](legacy/PROVENANCE.md)):
> 1. **`04_weft_scalefree`** (`AUDIT 1 Pass 3 GO`, `beb4baa`) — Exact `K = 6,660` $4\times 4$ additive cones + `37-LP` $4^3$ $\mathcal{M}_{\text{pair}}$ + Doubly-Robust AIPW LD-balancing + single-bootstrap GMS/envelope FWER,
> 2. **`01_weft_skeleton`** (`AUDIT 1 Pass 3 GO`, `4ee71fc`) — Exact Pythagorean CMI Decomposition ($I(i;j\mid k) = \Delta_{ij\mid k}^{(2)} + D_3$) + 5-Regime Graphical Disambiguation + `WEFT-Secant` hidden-subtype diagnostic, and
> 3. **`06_weft_protdd`** (`AUDIT 1 Pass 3 GO`, `93051e9`) — Neyman-Orthogonal Sequential SIM ($k=2,3,4$, beating tuned `MoCHI-3S` on heavy-floor `CR9114 H3`) + Orthogonal Biophysical Harmonic $\oplus$ 1-df $\mathcal{B}^\perp$ SKAT + fair-`l2_add` `PSERM` Emibetuzumab (`ΔLL = +0.01211`, `null_add_proj = +0.00002`).

---

## Core Scientific Premise

Across DNA, RNA, and protein combinatorial assays (MPRAs, DMS, splicing libraries, antibody maturation pools, and natural genomes), standard interaction tests fail along three orthogonal axes:
1. **Link/Scale Distortion & Censoring Floors:** Unknown monotonic transfer functions $Y = g(\phi(x)) + \varepsilon$ (steep folding cliffs, dead assay floors, skewed counts) project additive and lower-order curvature directly onto higher-order interactions.
2. **Marginal Hairballs & Subtype Mixtures:** Marginal pairwise/triplet scanners cannot separate direct physical contacts from transitive chains, unshielded colliders, or Simpson's-paradox subtype mixtures.
3. **Alphabet Explosion ($\Sigma = 20$) & LD Confounding:** $20^k$ contingency tables starve at $k \ge 2$, while genomic LD breaks marginal link-invariance unless background scores are balanced.

`weft-scalefree` unifies all three axes into a single calibrated, CPU-fast statistical engine — featuring the emergent **`ScaleFree-Skeleton`** primitive ($\mathcal{M}_{\text{chain}}(q^3) \subset \mathcal{M}_{\text{pair}}(q^3)$), exact $4\times 4$/$4^3$/$2^3$ conjoint non-removability certificates, DR AIPW LD-balancing, and sequential $k=2,3,4$ + Biophysical Harmonic $\oplus$ SKAT.

---

## Navigation & Traceability
- **[`ROADMAP.md`](ROADMAP.md)** — Full outward roadmap from `v0.1` unification through `AUDIT 1 → AUDIT 2 (VAL_DEV) → AUDIT 3 (VAULT_FINAL)` and Release Trio.
- **[`docs/SCIENTIFIC_BLUEPRINT.md`](docs/SCIENTIFIC_BLUEPRINT.md)** — Unified mathematical formulation, cross-pillar integrations, benchmark suite, and strict intersection vault law.
- **[`AGENTS.md`](AGENTS.md)** & **[`CLAUDE.md`](CLAUDE.md)** — Two-Speed `SANDBOX` → Builder-Submitted `CONFIRMATORY` governance + continuous push rule + untracked AWS EC2 Spot access (`~/.ssh/motif-claude.pem`).
- **[`AUDIT_STATE.md`](AUDIT_STATE.md)** & **[`LAB_NOTEBOOK.md`](LAB_NOTEBOOK.md)** — Live unification status, vault seals, and iteration ledger.
- **[`legacy/PROVENANCE.md`](legacy/PROVENANCE.md)** & **[`legacy/SHA256SUMS.txt`](legacy/SHA256SUMS.txt)** — Complete, immutable read-only archive (`97` files, `2.06 MB`) of all 3 upstream `AUDIT 1`-cleared tracks, dev notebooks, handoffs, and verbatim audit logs.
