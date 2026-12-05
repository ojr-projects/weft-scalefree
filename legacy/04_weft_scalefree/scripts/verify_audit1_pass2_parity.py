#!/usr/bin/env python3
"""Automated Scenario-Scoped Ledger-to-JSON Parity Verifier for Track 04 (AUDIT 1 Pass 3).

Upgraded per T04-S17 to:
  1. Verify all raw-input SHA256s, all 7 frozen script SHA256s against disk, and all
     DEV row/thinned counts in splits/SPLIT_PROTOCOL.md (rejecting stale literals).
  2. Verify exact numerical parity between results/v04_val_dev_dryrun.json and
     results/v04_real_dev_climb.json across H1, H2, H3 (all arms, including renamed
     HARPE M7_O2_plus_infold_top5_score), and H4, plus runner provenance hashes.
  3. Parse scenario-scoped key=value lines in HANDOFF_04_WEFT_SCALEFREE_AUDIT_1_PASS3.md
     covering deployed boundaries (plugin/gms/env), all 10 nulls + 3 alts (incl. Alt1
     GE_SD_off), outside-site-pair null, 3-way gate (Null3A/3B & Alt3A/3B), and all
     real-data DEV + dry-run H1-H4 numbers.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
WS_DIR = SCRIPT_DIR.parent
REPO_ROOT = WS_DIR.parents[1]

SYN_PATH = WS_DIR / "results" / "v04_synthetic_audit.json"
REAL_PATH = WS_DIR / "results" / "v04_real_dev_climb.json"
DRYRUN_PATH = WS_DIR / "results" / "v04_val_dev_dryrun.json"
SPLIT_PATH = WS_DIR / "splits" / "SPLIT_PROTOCOL.md"
HANDOFF_PATH = REPO_ROOT / "docs" / "audit" / "HANDOFF_04_WEFT_SCALEFREE_AUDIT_1_PASS3.md"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    syn = json.loads(SYN_PATH.read_text(encoding="utf-8"))
    real = json.loads(REAL_PATH.read_text(encoding="utf-8"))
    dry = json.loads(DRYRUN_PATH.read_text(encoding="utf-8"))
    split_txt = SPLIT_PATH.read_text(encoding="utf-8")
    handoff_txt = HANDOFF_PATH.read_text(encoding="utf-8")
    handoff_lines = handoff_txt.splitlines()

    checks: List[Tuple[str, bool, str]] = []

    def record(label: str, ok: bool, detail: str) -> None:
        checks.append((label, ok, detail))
        if not ok:
            print(f"FAIL [{label}]: {detail}")

    def check_line_regex(label: str, anchor: str, pattern: str) -> None:
        matched_lines = [ln for ln in handoff_lines if anchor in ln]
        ok = any(re.search(pattern, ln) is not None for ln in matched_lines)
        record(label, ok, f"anchor='{anchor}' pattern='{pattern}' (matched_lines={len(matched_lines)})")

    # -------------------------------------------------------------------------
    # 1. SPLIT_PROTOCOL.md: input SHA256s, script SHA256s, exact DEV counts
    # -------------------------------------------------------------------------
    for k, h in real["input_sha256"].items():
        record(f"split_input_sha_{k}", h in split_txt, h)
    record("split_input_sha_arm1b_bed", real["arm1b_psph_wga_dev"]["bed_sha256"] in split_txt, "arm1b bed sha")
    record("split_input_sha_arm1b_fna", real["arm1b_psph_wga_dev"]["fna_sha256"] in split_txt, "arm1b fna sha")

    locked_scripts = [
        "run_v04_val_dev.py",
        "scalefree_engine.py",
        "acm_cone.py",
        "acm_cone_3way.py",
        "run_v01_real_arm1b.py",
        "run_v02_real_dev.py",
        "run_v04_real_dev.py",
    ]
    for fname in locked_scripts:
        disk_h = sha256_file(SCRIPT_DIR / fname)
        record(f"split_script_sha_{fname}", disk_h in split_txt, f"{fname}={disk_h[:12]}...")

    # Exact protocol counts & stale-literal rejection (T04-S17)
    hd = real["harpe_dpr_full_dev"]
    ab = real["arm1b_psph_wga_dev"]
    wd_b = real["wong2018_dev"]["brca2_9nt_GU"]
    wd_s = real["wong2018_dev"]["smn1_9nt_GU"]
    wd_i = real["wong2018_dev"]["ikbkap_9nt_GU"]
    for lbl, token in [
        ("split_harpe_ndev", f"{hd['n_dev']:,}"),
        ("split_harpe_vskip", f"{hd['n_rep1_vault_skipped']:,}"),
        ("split_wong_vskip", f"{wd_b['n_vault_skipped']:,}"),
        ("split_wong_brca2_n", f"{wd_b['n_dev']:,}"),
        ("split_wong_smn1_n", f"{wd_s['n_dev']:,}"),
        ("split_wong_ikbkap_n", f"{wd_i['n_dev']:,}"),
        ("split_arm1b_thinned", f"{ab['n_thinned']:,}"),
        ("split_arm1b_used", f"{ab['n_used']:,}"),
    ]:
        record(lbl, token in split_txt, f"expected '{token}' in SPLIT_PROTOCOL.md")
    record("split_no_stale_23647", "23,647" not in split_txt, "stale 23,647 must not appear")

    # -------------------------------------------------------------------------
    # 2. Exact Parity: v04_val_dev_dryrun.json vs v04_real_dev_climb.json
    # -------------------------------------------------------------------------
    record("dryrun_split_dev", dry["split"] == "dev", f"split={dry['split']}")
    record("dryrun_script_sha_matches_disk", dry["provenance"]["script_sha256"] == sha256_file(SCRIPT_DIR / "run_v04_val_dev.py"), "script_sha256")
    for fname, h in dry["provenance"]["import_sha256"].items():
        record(f"dryrun_import_sha_{fname}", h == sha256_file(SCRIPT_DIR / fname), fname)

    # H1 parity
    h1 = dry["H1_harpe_order2"]
    ho2 = hd["hits_order2_fwer_005"]
    record("dryrun_h1_n", h1["n_used"] == hd["n_dev"], f"{h1['n_used']} vs {hd['n_dev']}")
    for k in ("ACM_L2_plugin", "ACM_L2_gms", "ACM_L2_envelope", "Carlson_2x2_raw", "Carlson_2x2_weft_bal"):
        record(f"dryrun_h1_{k}", h1["hits_fwer_005"][k] == ho2[k], f"{h1['hits_fwer_005'][k]} vs {ho2[k]}")
    record("dryrun_h1_pairs_exact", h1["acm_certified_order2_dpr_pos"] == hd["acm_certified_order2_dpr_pos"], "exact 49-pair list")
    record("dryrun_h1_pass", h1["h1_pass"] is True and h1["n_top10_replicated"] == 10, f"pass={h1['h1_pass']}, rep={h1['n_top10_replicated']}")

    # H2 parity
    h2 = dry["H2_wong_smn1_order2"]
    so2 = wd_s["hits_order2_fwer_005"]
    record("dryrun_h2_n", h2["n_used"] == wd_s["n_dev"], f"{h2['n_used']} vs {wd_s['n_dev']}")
    for k in ("ACM_L2_plugin", "ACM_L2_gms", "ACM_L2_envelope", "Carlson_2x2_raw", "Carlson_2x2_weft_bal"):
        record(f"dryrun_h2_{k}", h2["hits_fwer_005"][k] == so2[k], f"{h2['hits_fwer_005'][k]} vs {so2[k]}")
    record("dryrun_h2_pairs_exact", h2["acm_certified_pairs_pos"] == wd_s["acm_certified_pairs_pos"], "exact 6-pair list")
    record("dryrun_h2_pass", h2["h2_pass"] is True and h2["n_frozen6_replicated"] == 6, f"pass={h2['h2_pass']}, rep={h2['n_frozen6_replicated']}")

    # H3 parity (including T04-S19 rename check)
    h3 = dry["H3_method_agnostic_order3_cv"]
    h3_harpe_arms = h3["harpe_dpr"]["nested_cv_5fold"]["arms"]
    real_harpe_arms = hd["nested_cv_5fold"]["arms"]
    record("dryrun_h3_harpe_m7_renamed", "M7_O2_plus_infold_top5_score" in h3_harpe_arms and "M7_O2_plus_infold_top5_GE3" not in h3_harpe_arms, "T04-S19 rename")
    for k, v in real_harpe_arms.items():
        dk = "M7_O2_plus_infold_top5_score" if k == "M7_O2_plus_infold_top5_GE3" else k
        record(f"dryrun_h3_harpe_{dk}", h3_harpe_arms[dk] == v, f"{h3_harpe_arms[dk]} vs {v}")
    record("dryrun_h3_brca2_exact", h3["wong_brca2_9nt_GU"]["nested_cv_5fold"]["arms"] == wd_b["nested_cv_5fold"]["arms"], "brca2 CV exact")
    record("dryrun_h3_smn1_exact", h3["wong_smn1_9nt_GU"]["nested_cv_5fold"]["arms"] == wd_s["nested_cv_5fold"]["arms"], "smn1 CV exact")
    record("dryrun_h3_pass", h3["h3_pass"] is True, f"h3_pass={h3['h3_pass']}")

    # H4 parity
    h4 = dry["H4_arm1b_zeroing"]
    abo = ab["hits_fwer_005"]
    record("dryrun_h4_counts", h4["n_used"] == ab["n_used"] and h4["n_thinned"] == ab["n_thinned"], f"{h4['n_used']}/{h4['n_thinned']}")
    for k in ("WEFT_ANOVA_raw", "Log_ANOVA", "ACM_L2_gms", "ACM_L2_envelope"):
        record(f"dryrun_h4_{k}", h4["hits_fwer_005"][k] == abo[k], f"{h4['hits_fwer_005'][k]} vs {abo[k]}")
    record("dryrun_h4_pass", h4["h4_pass"] is True, f"h4_pass={h4['h4_pass']}")
    record("dryrun_all_primary_pass", dry["summary"]["all_primary_pass"] is True, "all_primary_pass")

    # -------------------------------------------------------------------------
    # 3. Scenario-Scoped Regex Parity Against HANDOFF_04_WEFT_SCALEFREE_AUDIT_1_PASS3.md
    # -------------------------------------------------------------------------
    b2 = syn["deployed_boundaries"]["two_way_deployed"]
    for bname in ("B1_flat_apex", "B2_row_cliff_flat_col", "B3_equal_grid_ties", "B4_70pct_dead_floor"):
        bv = b2[bname]
        check_line_regex(
            f"handoff_{bname}",
            bname,
            rf"plugin\s*=\s*{bv['plugin']['rate']:.3f}.*gms\s*=\s*{bv['gms']['rate']:.3f}.*env\s*=\s*{bv['envelope']['rate']:.3f}",
        )
    b3 = syn["deployed_boundaries"]["three_way_b4_deployed"]
    check_line_regex(
        "handoff_B4_3way",
        "B4_3way",
        rf"plugin\s*=\s*{b3['plugin']['rate']:.3f}.*env\s*=\s*{b3['envelope']['rate']:.3f}",
    )
    osp = syn["deployed_boundaries"]["outside_site_pair_null"]
    check_line_regex(
        "handoff_outside_site_pair",
        "outside_site_pair_null",
        rf"ACM2_env\s*=\s*{osp['acm2_env_target_pair']['rate']:.3f}.*ACM3_pair_env\s*=\s*{osp['acm3_pair_env_target_triad']['rate']:.3f}",
    )

    # All 10 two-way nulls & 3 alternatives
    for nm, vals in syn["two_way_nulls_and_alts"]["nulls"].items():
        assert vals["ACM_env"]["k"] == 0 and vals["ACM_env"]["n"] == 100
        check_line_regex(
            f"handoff_null_{nm}",
            nm,
            rf"ACM_env\s*=\s*{vals['ACM_env']['rate']:.2f}.*GE_SD\s*=\s*{vals['GE_SD']['rate']:.2f}.*Unified_SD\s*=\s*{vals['Unified_SD']['rate']:.2f}.*WEFT_ANOVA\s*=\s*{vals['WEFT_ANOVA']['rate']:.2f}",
        )
    alts = syn["two_way_nulls_and_alts"]["alternatives"]
    check_line_regex(
        "handoff_Alt1",
        "Alt1_crossover_WC",
        rf"ACM_env_pow\s*=\s*{alts['Alt1_crossover_WC']['ACM_env_pow']['rate']:.2f}.*GE_SD_pow\s*=\s*{alts['Alt1_crossover_WC']['GE_SD_pow']['rate']:.2f}.*GE_SD_off\s*=\s*{alts['Alt1_crossover_WC']['GE_SD_off']['rate']:.2f}",
    )
    check_line_regex(
        "handoff_Alt2",
        "Alt2_noncrossover_DC",
        rf"Carlson_pow\s*=\s*{alts['Alt2_noncrossover_DC']['Carlson_pow']['rate']:.2f}.*ACM_env_pow\s*=\s*{alts['Alt2_noncrossover_DC']['ACM_env_pow']['rate']:.2f}.*GE_SD_off\s*=\s*{alts['Alt2_noncrossover_DC']['GE_SD_off']['rate']:.2f}",
    )
    check_line_regex(
        "handoff_Alt3",
        "Alt3_order_preserving_bilinear",
        rf"ACM_env_pow\s*=\s*{alts['Alt3_order_preserving_bilinear']['ACM_env_pow']['rate']:.2f}.*GE_SD_pow\s*=\s*{alts['Alt3_order_preserving_bilinear']['GE_SD_pow']['rate']:.2f}.*GE_SD_off\s*=\s*{alts['Alt3_order_preserving_bilinear']['GE_SD_off']['rate']:.2f}",
    )

    # 3-way gate
    g3 = syn["three_way_gate"]
    for nm in ("Null3A_pure_add_sigmoid_floor", "Null3B_strong_order2_leakage"):
        v = g3[nm]
        check_line_regex(
            f"handoff_{nm}",
            nm,
            rf"OLS3\s*=\s*{v['oracle_ols_3way']['rate']:.2f}.*phi1_GE3\s*=\s*{v['oracle_phi1_GE3']['rate']:.2f}.*GE3_SD\s*=\s*{v['GE3_SD']['rate']:.2f}.*ACM3_pair_env\s*=\s*{v['ACM3_pair_env']['rate']:.2f}",
        )
    for nm in ("Alt3A_nonremovable_xor_triad", "Alt3B_order_preserving_triad"):
        v = g3[nm]
        check_line_regex(
            f"handoff_{nm}",
            nm,
            rf"ACM3_pair_env\s*=\s*{v['ACM3_pair_env']['rate']:.2f}.*GE3_SD\s*=\s*{v['GE3_SD']['rate']:.2f}.*GE3_SD_off\s*=\s*{v['GE3_SD_off']['rate']:.2f}",
        )

    # Real-data DEV & dry-run H1-H4 in HANDOFF
    sec = h1["secondary_diagnostic_junction_and_zero_rep"]
    check_line_regex(
        "handoff_H1_dryrun",
        "H1_harpe_order2",
        rf"rep\s*=\s*{h1['n_top10_replicated']}/10.*ACM_env\s*=\s*{ho2['ACM_L2_envelope']}.*Carl_raw/bal\s*=\s*{ho2['Carlson_2x2_raw']}/{ho2['Carlson_2x2_weft_bal']}.*interior\s*=\s*{sec['n_certified_strictly_interior_18_34']}/{ho2['ACM_L2_envelope']}",
    )
    check_line_regex(
        "handoff_H2_dryrun",
        "H2_wong_smn1_order2",
        rf"rep\s*=\s*{h2['n_frozen6_replicated']}/6.*ACM_env\s*=\s*{so2['ACM_L2_envelope']}.*Carl_raw/bal\s*=\s*{so2['Carlson_2x2_raw']}/{so2['Carlson_2x2_weft_bal']}",
    )
    check_line_regex(
        "handoff_H3_harpe",
        "H3_harpe_dpr",
        rf"M5-M3\s*=\s*\+{h3['harpe_dpr']['contrasts']['delta_M5_minus_M3']:.5f}.*M5-M4\s*=\s*\+{h3['harpe_dpr']['contrasts']['delta_M5_minus_M4']:.5f}",
    )
    check_line_regex(
        "handoff_H3_smn1",
        "H3_wong_smn1",
        rf"M5-M3\s*=\s*\+{h3['wong_smn1_9nt_GU']['contrasts']['delta_M5_minus_M3']:.5f}.*M5-M4\s*=\s*\+{h3['wong_smn1_9nt_GU']['contrasts']['delta_M5_minus_M4']:.5f}",
    )
    check_line_regex(
        "handoff_H4_dryrun",
        "H4_arm1b_zeroing",
        rf"thinned\s*=\s*{ab['n_thinned']}.*ANOVA\s*=\s*{abo['WEFT_ANOVA_raw']}/231.*ACM_env\s*=\s*{abo['ACM_L2_envelope']}/231",
    )

    n_pass = sum(1 for _, ok, _ in checks if ok)
    print(f"Pass-3 Parity Verifier: {n_pass}/{len(checks)} checks PASSED")
    if n_pass != len(checks):
        sys.exit(1)


if __name__ == "__main__":
    main()
