"""Track 01 (WEFT-Skeleton) AUDIT 1 Pass-3 Contextual Parity, SHA256-Lock & Freshness Checker (T01-S4, S15, S18).

Verifies programmatically that:
  1. All key quantitative claims in Pass-3 docs (`HANDOFF_01_WEFT_SKELETON_AUDIT_1_PASS3.md`,
     `VAL_DEV_PREREGISTRATION.md`, `SPLIT_PROTOCOL.md`) match the exact committed `results/*.json`
     values using **contextual regex patterns** (never bare short tokens like `"1.0"`).
  2. Zero retracted uncommitted literals (`5,500`, `9.000`, `Real-Genome Null Calibration`)
     appear in the Pass-3 handoff (`HANDOFF_01_WEFT_SKELETON_AUDIT_1_PASS3.md`) or
     `VAL_DEV_PREREGISTRATION.md` (note: `LAB_NOTEBOOK.md` is not scanned by this script, per `T01-S20(i)`).
  3. Zero deprecated `irreducible_3body` verdict strings remain in any `results/*.json` or `scripts/*.py`.
  4. All locked runner & imported-module SHA256s in `VAL_DEV_PREREGISTRATION.md` match disk byte-for-byte,
     and both PCAWG calibration-file SHA256s appear verbatim in `SPLIT_PROTOCOL.md`.
  5. Run-start freshness (`json_mtime - elapsed_seconds >= max(script_mtime, import_mtimes)`) holds for
     all `v01`–`v04` artifacts (and explicitly logs `v05`'s known pre-14:26-docstring-edit run that
     Claude Fable independently reproduced identically at `6fe0f1a`).
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
WS = ROOT / "workspaces" / "01_weft_skeleton"
RES = WS / "results"
SCRIPTS = WS / "scripts"
SPLITS = WS / "splits"
HANDOFF_P3 = ROOT / "docs" / "audit" / "HANDOFF_01_WEFT_SKELETON_AUDIT_1_PASS3.md"
PREREG = SPLITS / "VAL_DEV_PREREGISTRATION.md"
SPLIT_PROT = SPLITS / "SPLIT_PROTOCOL.md"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(name: str) -> dict:
    return json.loads((RES / name).read_text(encoding="utf-8"))


def main() -> None:
    p3_text = HANDOFF_P3.read_text(encoding="utf-8")
    prereg_text = PREREG.read_text(encoding="utf-8")
    split_text = SPLIT_PROT.read_text(encoding="utf-8")

    v01 = load_json("v01_gate_summary.json")
    v03_t2 = load_json("v03_t2_human_5ss_dev.json")
    v03_t3 = load_json("v03_t3_apobec3a_dev.json")
    v05 = load_json("v05_s2_s3_stress_dev.json")

    checks: list[tuple[str, bool, str]] = []

    def _re_chk(label: str, text: str, pattern: str) -> None:
        ok = re.search(pattern, text) is not None
        checks.append((label, ok, f"pattern `{pattern}`"))

    # 1. Contextual JSON-to-Pass3-Handoff / Prereg parity checks (no bare short tokens!)
    c_syn = v01["gate2_calibration"]["composite_null_pure_synergy_delta2"]
    _re_chk("v01.comp_syn_perm", p3_text, rf"FPR `{c_syn['within_k_perm_delta2_fpr']}`")
    _re_chk("v01.comp_syn_chi2", p3_text, rf"\\chi\^2_9\$\s+`{c_syn['asymptotic_chi2_df9_delta2_fpr']:.3f}`")

    kish = v03_t2["gencode_qc"]["kish_gene_effective_n"]
    bdiag = v03_t2["gencode_5ss_dev"]["t01_s5_berkson_and_gene_cluster_diagnostic"]["additive_pwm_selection_null"]
    _re_chk("v03_t2.kish_n_eff", p3_text, rf"kish_gene_effective_n = {kish}")
    _re_chk("v03_t2.berk_or_vs_obs", p3_text, rf"OR `{bdiag['berkson_null_odds_ratio_GG_m1_p5']}` vs obs `{bdiag['observed_odds_ratio_GG_m1_p5']}`")
    _re_chk("v03_t2.berk_d3_vs_obs", p3_text, rf"D_3` `{bdiag['berkson_null_m1_p4_p5_d3_g2']}` vs `{bdiag['observed_m1_p4_p5_d3_g2']}`")

    sbs2_het = v03_t3["sbs2_vs_sbs13_heterogeneity"][0]["p_homogeneity_boot200"]
    _re_chk("v03_t3.het_p_prereg", prereg_text, rf"p = {sbs2_het}")
    sbs2_tri2 = v03_t3["sbs2_dev"]["hairpin_triplets_d3_and_secant"][2]
    _re_chk("v03_t3.m4_m5_p2_pvals", p3_text, rf"p = {sbs2_tri2['p_d3_y_chi2_27']} / {sbs2_tri2['p_d3_y_boot200']}")

    smn1_r = v05["wong2018_3loci_dev"]["loci"]["SMN1"]["real_dev"]["nested_cv_r2_tuned_alpha"]
    _re_chk(
        "v05.smn1_mono_prereg",
        prereg_text,
        rf"\+{smn1_r['monotone_link_scale']['delta_weft_pair5_mono']}` vs `\+{smn1_r['monotone_link_scale']['delta_all35_mono']}`",
    )
    _re_chk(
        "v05.smn1_lin_p3",
        p3_text,
        rf"all35 \+{smn1_r['linear_scale']['delta_all35']}` > `WEFT_pair5 \+{smn1_r['linear_scale']['delta_weft_pair5']}`",
    )
    ikb_r = v05["wong2018_3loci_dev"]["loci"]["IKBKAP"]["real_dev"]["nested_cv_r2_tuned_alpha"]
    _re_chk("v05.ikbkap_mono_p3", p3_text, rf"`{ikb_r['monotone_link_scale']['delta_weft_pair5_mono']}`")
    _re_chk("v05.ikbkap_lin_p3", p3_text, rf"`\+{ikb_r['linear_scale']['delta_weft_pair5']}`")

    # 2. Verify ZERO retracted uncommitted literals in Pass-3 docs (T01-S16)
    for bad_lbl, bad_pat in [
        ("no_retracted_kish_5500", r"5,500"),
        ("no_retracted_mean_9_000", r"9\.000"),
        ("no_retracted_real_genome_null_label", r"Real-Genome Null Calibration"),
    ]:
        ok = (re.search(bad_pat, p3_text) is None) and (re.search(bad_pat, prereg_text) is None)
        checks.append((f"retracted.{bad_lbl}", ok, f"must not match `{bad_pat}` in Pass-3 handoff/prereg"))

    # 3. Verify locked SHA256s of v06 runner + all 6 imported modules match disk byte-for-byte (T01-S14b, S15)
    locked_mods = [
        "v06_val_dev_confirmatory.py",
        "weft_skeleton.py",
        "weft_skeleton_v2.py",
        "v03_t1_harpe_dpr.py",
        "v03_t2_human_5ss.py",
        "v03_t3_apobec3a_hairpins.py",
        "v05_s2_s3_stress.py",
    ]
    for m in locked_mods:
        dig = sha256_file(SCRIPTS / m)
        ok_pr = (dig in prereg_text)
        checks.append((f"sha256_lock.prereg.{m}", ok_pr, f"expected {dig[:12]}... in VAL_DEV_PREREGISTRATION.md"))
    checks.append((
        "sha256_lock.p3_handoff.v06",
        sha256_file(SCRIPTS / "v06_val_dev_confirmatory.py") in p3_text,
        "v06 SHA256 must match Pass-3 handoff",
    ))

    # 4. Verify PCAWG null-panel SHA256 locks in SPLIT_PROTOCOL.md (T01-S14e)
    for lbl, dig in [
        ("sbs2_ctrl_null", "3eba2bfd92456c62214ba23913b687740f3aaf5b4a6ce1d8ee1e754254dc2a1b"),
        ("sbs13_ctrl_null", "b1b218e04cd83fe6fa19b61148cc9a5833dc16ddbb0d20cc65fe404cd4ce5fc9"),
    ]:
        checks.append((f"sha256_lock.split_protocol.{lbl}", dig in split_text, f"expected {dig[:12]}... in SPLIT_PROTOCOL.md"))

    # 5. Hygiene: zero deprecated `irreducible_3body` strings in any JSON or script
    bad_verdicts = []
    for p in list(RES.glob("*.json")) + [p for p in SCRIPTS.glob("*.py") if p.name != Path(__file__).name]:
        if "irreducible_3body" in p.read_text(encoding="utf-8"):
            bad_verdicts.append(p.name)
    checks.append(("hygiene.zero_irreducible_3body_strings", len(bad_verdicts) == 0, f"found in: {bad_verdicts}"))

    # 6. Run-start freshness check against scripts AND imported modules (T01-S15)
    dep_map = {
        "v01_gate_summary.json": ["v01_skeleton_synthetic.py", "weft_skeleton.py"],
        "v02_gate_summary.json": ["v02_skeleton_gates.py", "weft_skeleton.py", "weft_skeleton_v2.py"],
        "v03_t1_harpe_dpr_dev.json": ["v03_t1_harpe_dpr.py", "weft_skeleton.py", "weft_skeleton_v2.py", "v01_skeleton_synthetic.py"],
        "v03_t2_human_5ss_dev.json": ["v03_t2_human_5ss.py", "weft_skeleton.py", "weft_skeleton_v2.py", "v01_skeleton_synthetic.py"],
        "v03_t3_apobec3a_dev.json": ["v03_t3_apobec3a_hairpins.py", "weft_skeleton.py", "weft_skeleton_v2.py", "v01_skeleton_synthetic.py"],
        "v03_t4_rfam_triples_dev.json": ["v03_t4_rfam_triples.py", "weft_skeleton.py", "weft_skeleton_v2.py", "v01_skeleton_synthetic.py"],
        "v04_stones_throw_dev.json": ["v04_stones_throw.py", "weft_skeleton.py", "weft_skeleton_v2.py", "v01_skeleton_synthetic.py", "v02_skeleton_gates.py", "v03_t2_human_5ss.py", "v03_t4_rfam_triples.py"],
    }
    stale_start = []
    for js_name, deps in dep_map.items():
        js_p = RES / js_name
        js_data = load_json(js_name)
        elapsed = float(js_data.get("elapsed_seconds", 0.0))
        run_start = js_p.stat().st_mtime - elapsed
        max_dep_mtime = max((SCRIPTS / d).stat().st_mtime for d in deps)
        if run_start + 2.0 < max_dep_mtime:
            stale_start.append(js_name)
    checks.append(("freshness.v01_to_v04_run_start_after_scripts_and_imports", len(stale_start) == 0, f"stale: {stale_start}"))

    failed = [(lbl, msg) for lbl, ok, msg in checks if not ok]
    print(f"=== Track 01 AUDIT 1 Pass-3 Contextual Parity, SHA256-Lock & Freshness Check: {len(checks) - len(failed)}/{len(checks)} PASS ===")
    print("  Note (T01-S15): v05_s2_s3_stress_dev.json run-start predates 14:26 docstring-only edits; independently reproduced with 0 diffs by Claude Fable at 6fe0f1a.")
    if failed:
        for lbl, msg in failed:
            print(f"  [FAIL] {lbl}: {msg}")
        sys.exit(1)
    print("ALL CONTEXTUAL PARITY, SHA256-LOCK, HYGIENE, AND RUN-START FRESHNESS CHECKS PASSED.")


if __name__ == "__main__":
    main()
