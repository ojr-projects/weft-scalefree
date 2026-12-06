#!/usr/bin/env python3
"""Unified Master Parity & AUDIT-1 Freeze Verification Suite (`scripts/verify_parity.py`).

Checks end-to-end integrity before `AUDIT 1` DEV-freeze submission:
  1. Legacy immutability (`97/97` in `legacy/SHA256SUMS.txt`), `splits/SHA256SUMS`,
     `splits/VAL_DEV_RUNNER_SHA256SUMS.txt` (`8/8` runner+modules), and ZERO open vault locks.
  2. Executes `scripts/verify_v01_parity.py` and `scripts/verify_v02_parity.py`.
  3. Verifies `results/v03_stones_throw.json` (correlated-background DR-AIPW confounding
     rescue + C/OpenMP timing decision) & dynamic `T06-S59` notes.
  4. Verifies `results/v03_val_dev_dryrun.json` (`--split dev` dry-run reproduces `v0.2` DEV
     baselines across all 7 confirmatory families `F1..F7`, `all_primary_pass is True`,
     `runner_sha256` matches `VAL_DEV_RUNNER_SHA256SUMS.txt`).
  5. Refusal test via subprocess: `run_val_dev_confirmatory.py --split val_dev` without
     `--confirm-audit1-go` fails with `VaultSealError` and creates ZERO lockfiles.
  6. Document consistency & `T01-S20` audit across `splits/VAL_DEV_PREREGISTRATION.md`,
     `splits/SPLIT_PROTOCOL.md`, `docs/audit/HANDOFF_AUDIT_1.md` (when present), and root logs.

Writes:
  results/v03_parity_verification.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
SPLITS_DIR = REPO_ROOT / "splits"
RESULTS_DIR = REPO_ROOT / "results"
sys.path.insert(0, str(SRC_DIR))

from weft_scalefree import vault_guard as vg
from weft_scalefree.sim_ho import build_dynamic_fairness_note, build_dynamic_scope_note


def _read_sums(path: Path, prefix: str = "") -> Dict[str, str]:
    out: Dict[str, str] = {}
    for ln in path.read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        dig, pth = s.split(None, 1)
        pth = pth.strip()
        if prefix and not pth.startswith(prefix):
            continue
        out[pth] = dig.lower()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified Master Parity & AUDIT-1 Freeze Verification Suite.")
    parser.add_argument("--check-only", action="store_true", help="Verify without rewriting output JSONs.")
    args = parser.parse_args()

    t0 = time.perf_counter()
    print("=== weft-scalefree v0.3 Master Parity & AUDIT-1 Integrity Verification ===")

    # 1. Legacy immutability, splits/ checksums, frozen runner checksums, & SEALED vaults
    vg.assert_sandbox_dev_only(REPO_ROOT)
    leg = vg.verify_legacy_immutability(REPO_ROOT)
    assert leg["ok"] and leg["checked"] == 97 and leg["mismatches"] == 0

    split_sums = _read_sums(SPLITS_DIR / "SHA256SUMS", prefix="splits/")
    assert len(split_sums) >= 4
    vg.verify_runtime_hashes(split_sums, base_dir=REPO_ROOT)

    runner_sums = _read_sums(SPLITS_DIR / "VAL_DEV_RUNNER_SHA256SUMS.txt")
    assert len(runner_sums) == 8, f"Expected 8 files in VAL_DEV_RUNNER_SHA256SUMS.txt, got {len(runner_sums)}"
    vg.verify_runtime_hashes(runner_sums, base_dir=REPO_ROOT)
    expected_runner_sha = runner_sums["scripts/run_val_dev_confirmatory.py"]
    print(f"  [1/6] Legacy (97/97), splits/ & VAL_DEV_RUNNER_SHA256SUMS (8/8), & SEALED vaults OK")

    # 2. Sub-verifiers v0.1 & v0.2
    sub_args = ["--check-only"] if args.check_only else []
    for sub_script in ("verify_v01_parity.py", "verify_v02_parity.py"):
        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / sub_script), *sub_args],
            cwd=str(REPO_ROOT), capture_output=True, text=True, check=False,
        )
        if proc.returncode != 0:
            raise AssertionError(f"{sub_script} failed ({proc.returncode}):\n{proc.stdout}\n{proc.stderr}")
    print("  [2/6] Sub-verifiers verify_v01_parity.py & verify_v02_parity.py PASSED")

    # 3. Stone's Throw stress test
    st = json.loads((RESULTS_DIR / "v03_stones_throw.json").read_text(encoding="utf-8"))
    bg = st["correlated_background_rescue"]
    assert bg["oracle_fail_raw_binary_acm_fwer"]["rate"] >= 0.80
    assert bg["dr_aipw_balanced_binary_acm_fwer"]["rate"] <= 0.10
    assert st["runtime_cost_benefit"]["contig_17_triads_sec"] > 0.0
    assert "DEFER" in st["runtime_cost_benefit"]["decision"]
    assert f"raw={bg['oracle_fail_raw_binary_acm_fwer']['k']}/{bg['n_reps']}" in st["scope_note"]
    assert f"DR-AIPW={bg['dr_aipw_balanced_binary_acm_fwer']['k']}/{bg['n_reps']}" in st["scope_note"]
    print("  [3/6] Stone's Throw correlated-background DR-AIPW rescue & C/OpenMP benchmark OK")

    # 4. VAL_DEV runner dry-run parity vs v0.2
    dr = json.loads((RESULTS_DIR / "v03_val_dev_dryrun.json").read_text(encoding="utf-8"))
    v02_a = json.loads((RESULTS_DIR / "v02_scalefree_skeleton.json").read_text(encoding="utf-8"))
    v02_b = json.loads((RESULTS_DIR / "v02_binary_2cube_conjoint.json").read_text(encoding="utf-8"))
    v02_c = json.loads((RESULTS_DIR / "v02_unified_dev_benchmarks.json").read_text(encoding="utf-8"))

    assert dr["split"] == "dev" and dr["val_dev_lock_path"] is None
    assert dr["all_primary_pass"] is True
    assert dr["provenance"]["workspace_dirty"] is False, "Expected clean-tree dry-run (U-S5)"
    assert "thread_env" in dr["provenance"], "Expected thread_env provenance (U-S11)"
    assert dr["provenance"]["runner_sha256"] == expected_runner_sha
    imp_hashes = dr["provenance"]["import_sha256"]
    assert len(imp_hashes) == 7
    for k_imp, h_imp in imp_hashes.items():
        assert runner_sums.get(k_imp) == h_imp, f"Import hash mismatch for {k_imp}"
    fams = dr["families"]
    assert len(fams) == 7 and all(v["family_pass"] is True for v in fams.values())
    assert fams["F1_arm1b"]["hits_fwer_005"]["ACM_L2_envelope"] == v02_c["arm1b_dorado_dev"]["hits_fwer_005"]["ACM_L2_envelope"] == 0
    f2_all = fams["F2_harpe"]["all_rows_arm"]
    f2_pos = fams["F2_harpe"]["strict_score_gt_0_sensitivity_arm"]
    assert f2_all["frozen_dev_7_interior_replicated"] == 7
    assert f2_pos["order2_steer31_decomposition"]["ACM_L2_envelope"]["strictly_interior_18_to_34"] >= 4
    for arm_f2 in (f2_all, f2_pos):
        acm_d = arm_f2["order2_steer31_decomposition"]["ACM_L2_envelope"]
        assert acm_d["total"] == acm_d["junction_touching_17_or_35"] + acm_d["strictly_interior_18_to_34"]
        sk_arm = arm_f2["order3_17_contig_scalefree_skeleton"]
        assert sk_arm["hierarchy_violations"] == 0
        recs_arm = sk_arm.get("per_triad_records", [])
        assert len(recs_arm) == 17, f"Expected 17 per-triad HARPE skeleton records (U-S7), got {len(recs_arm)}"
        for tr_r in recs_arm:
            ch3 = (float(tr_r["t_chain_ij_k"]), float(tr_r["t_chain_ik_j"]), float(tr_r["t_chain_jk_i"]))
            assert max(float(tr_r["t_pair"]) - min(ch3), max(ch3) - float(tr_r["t_add"])) <= 1e-8
    assert fams["F2_harpe"]["shuffled_null_order2"]["hits_fwer_005"] == 0
    for loc in ("brca2_9nt", "smn1_9nt", "ikbkap_9nt"):
        assert fams["F3_wong"]["loci"][loc]["regime_counts"]["R4_irreducible_3way"] == 0
    f4 = fams["F4_apobec3a"]
    assert f4["SBS2"]["n_core4_surviving"] == 4 and f4["SBS2"]["n_shadow6_surviving"] <= 1
    assert f4["SBS13"]["n_core4_surviving"] == 4 and f4["SBS13"]["n_shadow6_surviving"] <= 1
    assert f4["real_genome_null_dev"]["sbs2_ctrl_vs_ctrl"]["n_bonf_sig_pairs_of_91"] == 0
    assert f4["real_genome_null_dev"]["sbs13_ctrl_vs_ctrl"]["n_bonf_sig_pairs_of_91"] == 0
    assert f4["endpoints"]["E4_3_pass"] is True
    assert len(fams["F5_cr9114"]["cv_overlap_caveat_T06_S61c"]) > 10
    h3_oof = fams["F5_cr9114"]["H3_oof_r2"]
    assert h3_oof["mochi_2state_convergence"]["all_folds_converged"] is True
    assert h3_oof["mochi_3state_convergence"]["all_folds_converged"] is True
    assert h3_oof["vcregression_convergence"]["all_folds_converged"] is True
    assert abs(
        h3_oof["sim_k2_minus_mochi2_k2_single_trait"]["pooled_delta_r2"]
        - v02_c["cr9114_oof_benchmark_dev"]["H3"]["sim_k2_minus_mochi2_k2_single_trait"]["pooled_delta_r2"]
    ) < 5e-4
    assert abs(
        h3_oof["sim_k3_minus_vc"]["pooled_delta_r2"]
        - v02_c["cr9114_oof_benchmark_dev"]["H3"]["sim_k3_minus_vc"]["pooled_delta_r2"]
    ) < 5e-4
    assert fams["F5_cr9114"]["frozen_dev_h1_triad_VH65_VH82_VH83"]["p_2cube_dr"] <= 0.05
    assert fams["F6_omicron_ace2"]["Omicron_ACE2"]["min_active_cells"] == 8
    assert fams["F6_omicron_ace2"]["Omicron_ACE2"]["permuted_null_raw_min_p"] > 0.05
    f7 = fams["F7_pserm"]
    assert "Rep 1" in f7["rep2_only_disclosure"] and "Rep 2" in f7["rep2_only_disclosure"]
    assert abs(f7["null_add_proj_minus_add"]["mean"]) < 0.002
    assert f7["harm_perp_minus_add"]["mean"] >= 0.006
    assert abs(
        f7["harm28_minus_add"]["mean"]
        - v02_c["pserm_emibetuzumab_dev"]["harm28_minus_add"]["mean"]
    ) < 1e-5
    se_s = f7["heldout_variant_se_summary_T06_S61b"]
    assert se_s["median_variant_se"] > 0.0 and se_s["median_variant_z"] >= 3.0 and se_s["median_variant_mde80"] > 0.0
    assert expected_runner_sha in dr["fairness_note"]
    assert "7/7 families PASS" in dr["scope_note"]
    print("  [4/6] Confirmatory VAL_DEV runner --split dev dry-run (7/7 PASS & v0.2 parity) OK")

    # 5. Live sealed-vault & pre-lock DC3000 refusal checks via subprocess (zero locks created)
    ref = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "run_val_dev_confirmatory.py"), "--split", "val_dev"],
        cwd=str(REPO_ROOT), capture_output=True, text=True, check=False,
    )
    assert ref.returncode != 0, "Expected non-zero exit when invoking --split val_dev without --confirm-audit1-go!"
    combined = ref.stdout + "\n" + ref.stderr
    assert "VaultSealError" in combined or "REFUSED" in combined

    ref_dc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "run_val_dev_confirmatory.py"),
            "--split",
            "val_dev",
            "--confirm-audit1-go",
            "--arm1b-val-dev-bed",
            "/tmp/nonexistent_DC3000WGA_Dorado.bed",
            "--arm1b-val-dev-fna",
            "/tmp/nonexistent_DC3000.fna.gz",
        ],
        cwd=str(REPO_ROOT), capture_output=True, text=True, check=False,
    )
    assert ref_dc.returncode != 0, "Expected non-zero exit on missing DC3000 inputs before lock creation (U-S1)!"
    assert "Missing Arm-1B VAL_DEV files" in (ref_dc.stdout + "\n" + ref_dc.stderr)
    vg.assert_sandbox_dev_only(REPO_ROOT)
    print("  [5/6] Live one-shot refusal & pre-lock DC3000 failure guard (0 locks created) OK")

    # 6. Document consistency & T01-S20 / carry-forward steer references
    prereg_text = (SPLITS_DIR / "VAL_DEV_PREREGISTRATION.md").read_text(encoding="utf-8")
    assert expected_runner_sha in prereg_text, "Runner SHA256 missing in splits/VAL_DEV_PREREGISTRATION.md"
    assert "VAL_DEV_RUNNER_SHA256SUMS.txt" in prereg_text
    assert "53da97af8b9f7df79e725663a12096f526c2ea2c9e86512b245f2f95216fb530" in prereg_text
    assert "7b1cdd4e8fd294265fd5239e1e1e149a762701cd43bd35a9687258385320400c" in prereg_text
    for doc in (SPLITS_DIR / "VAL_DEV_PREREGISTRATION.md", SPLITS_DIR / "SPLIT_PROTOCOL.md"):
        doc_t = doc.read_text(encoding="utf-8")
        assert "23,647" not in doc_t, f"Stale 23,647 found in {doc}"
        assert "hashed for SHA256 verification, never parsed" in doc_t, f"Missing U-S3 wording in {doc}"

    pass2_handoff = REPO_ROOT / "docs" / "audit" / "HANDOFF_AUDIT_1_PASS2.md"
    handoff = pass2_handoff if pass2_handoff.exists() else (REPO_ROOT / "docs" / "audit" / "HANDOFF_AUDIT_1.md")
    if handoff.exists():
        ht = handoff.read_text(encoding="utf-8")
        assert expected_runner_sha in ht, f"Runner SHA256 missing in {handoff.name}"
        assert "23,647" not in ht
        for sid in ("T01-S19", "T01-S20", "T04-S21", "T04-S22", "T06-S59", "T06-S60", "T06-S61"):
            assert sid in ht, f"Missing carry-forward steer {sid} in {handoff.name}"
    print("  [6/6] Document consistency, SHA256 lock refs, & steer-closure checks OK")

    elapsed = round(time.perf_counter() - t0, 2)
    scope_note = build_dynamic_scope_note(
        "Unified AUDIT-1 parity verification PASSED: {n_leg}/97 legacy intact; {n_run}/8 runner+module SHA256s locked; "
        "Stone's Throw DR rescue {st_raw}->{st_dr}; VAL_DEV dry-run {n_fam}/7 PASS; refusal guard OK; elapsed={el}s.",
        {
            "n_leg": leg["checked"],
            "n_run": len(runner_sums),
            "st_raw": f"{bg['oracle_fail_raw_binary_acm_fwer']['k']}/{bg['n_reps']}",
            "st_dr": f"{bg['dr_aipw_balanced_binary_acm_fwer']['k']}/{bg['n_reps']}",
            "n_fam": sum(1 for v in fams.values() if v["family_pass"]),
            "el": elapsed,
        },
    )
    out = {
        "version": "v0.3_parity_verification",
        "all_checks_passed": True,
        "runner_sha256": expected_runner_sha,
        "elapsed_seconds": elapsed,
        "scope_note": scope_note,
        "fairness_note": build_dynamic_fairness_note({
            "vaults_sealed": "VAL_DEV & VAULT_FINAL 100% SEALED",
            "legacy_intact": f"{leg['checked']}/97",
            "runner_lock_count": f"{len(runner_sums)}/8",
        }),
    }
    if not args.check_only:
        (RESULTS_DIR / "v03_parity_verification.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nALL UNIFIED PARITY & AUDIT-1 CHECKS PASSED in {elapsed}s -> {RESULTS_DIR / 'v03_parity_verification.json'}")


if __name__ == "__main__":
    main()
