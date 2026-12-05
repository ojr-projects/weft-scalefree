#!/usr/bin/env python3
"""Reproducible upstream dataset staging and SHA256 verification for Track 06 (WEFT-ProtDD).

Downloads verbatim upstream files from Phillips et al. (eLife 2021), Makowski et al.
(Nat Commun 2022) / Tessier Lab PSERM_paper, and Moulana et al. (Nat Commun 2022 / eLife 2023)
into gitignored `scratch/06_weft_protdd/protdd_data/` and verifies every file against
`workspaces/06_weft_protdd/splits/SHA256SUMS`.

Usage:
  python3 stage_datasets.py --verify-only   # verify existing staged files against SHA256SUMS
  python3 stage_datasets.py                 # download missing files and verify SHA256SUMS
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = SCRIPT_DIR.parent
REPO_ROOT = WORKSPACE_DIR.parent.parent
DATA_DIR = REPO_ROOT / "scratch" / "06_weft_protdd" / "protdd_data"
SHA_MANIFEST = WORKSPACE_DIR / "splits" / "SHA256SUMS"

UPSTREAM_URLS = {
    # Phillips et al. (eLife 2021) CR9114 (2^16)
    "cr9114_merged.csv": "https://raw.githubusercontent.com/klawrence26/bnab-landscapes/main/CR9114/Kd_meanbin/kd_processed/20210427_HA_unadj_fil_merg.csv",
    "cr9114_mutation_info.py": "https://raw.githubusercontent.com/klawrence26/bnab-landscapes/main/CR9114/Epistasis_linear_models/mutation_info.py",
    "cr9114_h1_adj.csv": "https://raw.githubusercontent.com/klawrence26/bnab-landscapes/main/CR9114/Kd_meanbin/kd_processed/20210323_h1_avg_adj_f.csv",
    "cr9114_h3_adj.csv": "https://raw.githubusercontent.com/klawrence26/bnab-landscapes/main/CR9114/Kd_meanbin/kd_processed/20210323_h3_avg_adj_f.csv",
    "cr9114_exp.csv": "https://raw.githubusercontent.com/klawrence26/bnab-landscapes/main/CR9114/Expression_meanbin/expression_analysis/exp_meanbin_merged.csv",
    # Makowski et al. (Nat Commun 2022) Emibetuzumab 4,000-row binary subset
    "emi_binding.csv": "https://raw.githubusercontent.com/Tessier-Lab-UMich/Emi_Pareto_Opt_ML/main/emi_binding_data.csv",
    "emi_reps.csv": "https://raw.githubusercontent.com/Tessier-Lab-UMich/Emi_Pareto_Opt_ML/main/emi_rep_data.csv",
    # Moulana et al. (Nat Commun 2022 / eLife 2023) Omicron BA.1 RBD (2^15)
    "omicron_ace2.tsv": "https://raw.githubusercontent.com/desai-lab/omicron_ab_landscape/main/data/cleaned_Kds_RBD_ACE2_low_filter.tsv",
    "omicron_ace2_orig.tsv": "https://raw.githubusercontent.com/desai-lab/compensatory_epistasis_omicron/main/Titeseq/results/Kds/cleaned_Kds_RBD_ACE2.tsv",
    "omicron_exp.tsv": "https://raw.githubusercontent.com/desai-lab/compensatory_epistasis_omicron/main/Titeseq/results/Kds/cleaned_expression_RBD.tsv",
    "omicron_cb6.csv": "https://raw.githubusercontent.com/desai-lab/omicron_ab_landscape/main/data/cleaned_Kds_RBD_CB6_proper.csv",
    "omicron_cov555.csv": "https://raw.githubusercontent.com/desai-lab/omicron_ab_landscape/main/data/cleaned_Kds_RBD_CoV555_proper.csv",
    "omicron_regn10987.csv": "https://raw.githubusercontent.com/desai-lab/omicron_ab_landscape/main/data/cleaned_Kds_RBD_REGN10987_proper.csv",
    "omicron_s309.csv": "https://raw.githubusercontent.com/desai-lab/omicron_ab_landscape/main/data/cleaned_Kds_RBD_S309_proper.csv",
    "omicron_readme.md": "https://raw.githubusercontent.com/desai-lab/omicron_ab_landscape/main/README.md",
    # Tessier Lab PSERM_paper Project 1 (Emibetuzumab 6^8 full NGS counts)
    "pserm_readme.md": "https://raw.githubusercontent.com/Tessier-Lab-UMich/PSERM_paper/main/README.md",
    "pserm_table_s2.xlsx": "https://raw.githubusercontent.com/Tessier-Lab-UMich/PSERM_paper/main/1_Overview/Table%20S2%20Sorting%20conditions.xlsx",
    "pserm_p1_rep1_counts.csv": "https://raw.githubusercontent.com/Tessier-Lab-UMich/PSERM_paper/main/Input_Datasets/Project_1/Rep_1/R3/R3_sort_counts.csv",
    "pserm_p1_rep2_counts.csv": "https://raw.githubusercontent.com/Tessier-Lab-UMich/PSERM_paper/main/Input_Datasets/Project_1/Rep_2/R3/R3_sort_counts.csv",
    "pserm_p1/r1_Input.csv": "https://raw.githubusercontent.com/Tessier-Lab-UMich/PSERM_paper/main/Input_Datasets/Project_1/Rep_1/R3/Mutation_139624.csv",
    "pserm_p1/r1_Ag1_P.csv": "https://raw.githubusercontent.com/Tessier-Lab-UMich/PSERM_paper/main/Input_Datasets/Project_1/Rep_1/R3/Mutation_139625.csv",
    "pserm_p1/r1_Ag01_P.csv": "https://raw.githubusercontent.com/Tessier-Lab-UMich/PSERM_paper/main/Input_Datasets/Project_1/Rep_1/R3/Mutation_139626.csv",
    "pserm_p1/r1_PSR_P.csv": "https://raw.githubusercontent.com/Tessier-Lab-UMich/PSERM_paper/main/Input_Datasets/Project_1/Rep_1/R3/Mutation_139628.csv",
    "pserm_p1/r1_PSR_N.csv": "https://raw.githubusercontent.com/Tessier-Lab-UMich/PSERM_paper/main/Input_Datasets/Project_1/Rep_1/R3/Mutation_139629.csv",
    "pserm_p1/r1_Ova_P.csv": "https://raw.githubusercontent.com/Tessier-Lab-UMich/PSERM_paper/main/Input_Datasets/Project_1/Rep_1/R3/Mutation_139632.csv",
    "pserm_p1/r1_Ova_N.csv": "https://raw.githubusercontent.com/Tessier-Lab-UMich/PSERM_paper/main/Input_Datasets/Project_1/Rep_1/R3/Mutation_139633.csv",
    "pserm_p1/r2_Input.csv": "https://raw.githubusercontent.com/Tessier-Lab-UMich/PSERM_paper/main/Input_Datasets/Project_1/Rep_2/R3/Mutation_140403.csv",
    "pserm_p1/r2_Ag1_P.csv": "https://raw.githubusercontent.com/Tessier-Lab-UMich/PSERM_paper/main/Input_Datasets/Project_1/Rep_2/R3/Mutation_140404.csv",
    "pserm_p1/r2_Ag01_P.csv": "https://raw.githubusercontent.com/Tessier-Lab-UMich/PSERM_paper/main/Input_Datasets/Project_1/Rep_2/R3/Mutation_140405.csv",
    "pserm_p1/r2_PSR_P.csv": "https://raw.githubusercontent.com/Tessier-Lab-UMich/PSERM_paper/main/Input_Datasets/Project_1/Rep_2/R3/Mutation_140407.csv",
    "pserm_p1/r2_PSR_N.csv": "https://raw.githubusercontent.com/Tessier-Lab-UMich/PSERM_paper/main/Input_Datasets/Project_1/Rep_2/R3/Mutation_140408.csv",
    "pserm_p1/r2_Ova_P.csv": "https://raw.githubusercontent.com/Tessier-Lab-UMich/PSERM_paper/main/Input_Datasets/Project_1/Rep_2/R3/Mutation_140413.csv",
    "pserm_p1/r2_Ova_N.csv": "https://raw.githubusercontent.com/Tessier-Lab-UMich/PSERM_paper/main/Input_Datasets/Project_1/Rep_2/R3/Mutation_140414.csv",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_missing() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for rel, url in UPSTREAM_URLS.items():
        out = DATA_DIR / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists() and out.stat().st_size > 0:
            continue
        ok = False
        last_err = None
        for branch_url in (url, url.replace("/main/", "/master/")):
            try:
                req = urllib.request.Request(branch_url, headers={"User-Agent": "weft-protdd"})
                with urllib.request.urlopen(req, timeout=40) as resp:
                    out.write_bytes(resp.read())
                print(f"[GET] {rel} ({out.stat().st_size:,} bytes)", flush=True)
                ok = True
                break
            except Exception as exc:
                last_err = exc
        if not ok:
            raise RuntimeError(f"Failed to download {rel}: {last_err}")


def verify_manifest() -> int:
    if not SHA_MANIFEST.exists():
        raise FileNotFoundError(f"Missing manifest: {SHA_MANIFEST}")
    n_ok, n_fail = 0, 0
    for line in SHA_MANIFEST.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        expected, rel = line.split(None, 1)
        rel = rel.lstrip("*").strip()
        p = DATA_DIR / rel
        if not p.exists():
            print(f"[MISSING] {rel}", file=sys.stderr)
            n_fail += 1
            continue
        actual = sha256_file(p)
        if actual != expected:
            print(f"[MISMATCH] {rel}: expected={expected} actual={actual}", file=sys.stderr)
            n_fail += 1
        else:
            n_ok += 1
    print(f"SHA256 verification: {n_ok}/{n_ok + n_fail} PASS", flush=True)
    return 0 if n_fail == 0 else 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()
    if not args.verify_only:
        download_missing()
    sys.exit(verify_manifest())


if __name__ == "__main__":
    main()
