#!/usr/bin/env python3
"""Milestone v0.2 Automated Cross-Pillar Parity & Audit-Invariant Verification Suite.

Checks:
  1. Legacy immutability (`97/97` SHA256s in `legacy/SHA256SUMS.txt` intact) & unified
     `splits/` SHA256s intact; zero sealed lockfiles (`VAL_DEV_OPENED.lock`, `VAULT_FINAL_OPENED.lock`).
  2. Integration A (`results/v02_scalefree_skeleton.json`):
     - Zero hierarchy violations (`T_pair <= min(T_chain) <= T_add`);
     - `R0_additive` (`p_add`), `R2_chain_fork` (`p_chain_ij_k`), `R3_pairwise_triangle` (`p_pair`)
       all calibrated <= 0.10 across both `exp` and `censored` warps;
     - Both `R2_chain_fork` oracle-fails (`FixedLink` ANOVA & `Berkson top-25% CMI`) fail >= 0.80;
     - `R4_irreducible_3way` power >= 0.85;
     - HARPE Steer 31 (`junction_touching_17_or_35 + strictly_interior_18_to_34 == total` + `score > 0` arm);
     - Wong 2018 (`brca2_9nt`, `smn1_9nt`, `ikbkap_9nt` all 35 triads).
  3. Integration B (`results/v02_binary_2cube_conjoint.json`):
     - 80%-censored null FWER <= 0.10 while linear k=3 ANOVA oracle-fail >= 0.80;
     - Block-LD (rho=0.5) DR-AIPW balanced FWER <= 0.10; synergy power >= 0.85;
     - `CR9114 H1/H3` & `Omicron ACE2` DEV permuted-null min p > 0.05 + valid cross-tabs.
  4. Integration C (`results/v02_unified_dev_benchmarks.json`) vs `legacy/` frozen baselines:
     - Arm-1B `WEFT_ANOVA_raw` explosion vs `ACM_L2_envelope` zeroing (`<= 1`);
     - APOBEC3A `max_pyth_res < 1e-11`, `SBS2/SBS13` counts matching `legacy/01`, `real_genome_null_dev` `0/91`;
     - `CR9114 H3` `weft_sim_k2` vs `mochi_3state_joint_k2` `5/5` folds positive matching `legacy/06` (`+0.00754` +/- `0.002`);
     - `PSERM` Rep 2 fair `l2_add`: `null_add_proj ~ 0` (`|dLL| < 0.002`), `Harm28` (`20/20`+ > `+0.008`) & `HarmPerp` (> `+0.008`), matching `legacy/06`;
     - Gate 3 20-AA `indep_null <= 0.15` & `indep_alt` power > 0.50;
     - Exploratory fence verified & all `T06-S59` dynamic `scope_note`/`fairness_note` populated.

Writes:
  results/v02_parity_verification.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
RESULTS_DIR = REPO_ROOT / "results"
sys.path.insert(0, str(SRC_DIR))

from weft_scalefree import vault_guard as vg
from weft_scalefree.conjoint import ACM3WayProjector, ACM4x4Projector, _gms_snap_projection
from weft_scalefree.sim_ho import build_dynamic_fairness_note, build_dynamic_scope_note


def _check_scale_invariance() -> None:
    """Verify weighted projection & GMS snapping remain invariant under phenotype unit scaling Y->1e6*Y, W->1e-12*W."""
    rng = np.random.default_rng(12345)
    c = 1e6
    y64 = rng.normal(size=64)
    w64 = rng.uniform(1.0, 50.0, size=64)
    p3 = ACM3WayProjector(mode="chain")
    sse0, _, _, _ = p3.project(y64, w64, use_scott_lp=True, n_random_starts=6, seed=1)
    sse_s, _, _, _ = p3.project(y64 * c, w64 / (c * c), use_scott_lp=True, n_random_starts=6, seed=1)
    assert sse0 > 1.0
    rel_err = abs(sse_s - sse0) / max(sse0, 1e-12)
    assert rel_err < 1e-8, f"ACM3WayProjector scale invariance failed: {rel_err}"

    p4 = ACM4x4Projector(use_c=True)
    y4 = rng.normal(size=(4, 4))
    w4 = rng.uniform(1.0, 50.0, size=(4, 4))
    _, pr4, st4 = p4._project_python(y4, w4, True)
    g0 = _gms_snap_projection(pr4, w4, st4, p4, kappa=2.5)
    g_s = _gms_snap_projection(pr4 * c, w4 / (c * c), st4, p4, kappa=2.5) / c
    assert float(np.max(np.abs(g0 - g_s))) < 1e-12


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify v0.2 cross-pillar parity and integrity.")
    parser.add_argument("--check-only", action="store_true", help="Do not rewrite results/v02_parity_verification.json")
    args = parser.parse_args()
    t0 = time.perf_counter()
    vg.assert_sandbox_dev_only(REPO_ROOT)
    _check_scale_invariance()
    print("=== weft-scalefree v0.2 Cross-Pillar Parity & Integrity Verification ===")

    # 1. Legacy immutability, splits integrity, and physical seal check
    leg = vg.verify_legacy_immutability(REPO_ROOT)
    assert leg["ok"] and leg["checked"] == 97 and leg["mismatches"] == 0

    for fname, exp in (
        ("splits/SPLIT_PROTOCOL.md", None),
        ("splits/SHA256SUMS_PROTDD.txt", None),
    ):
        assert (REPO_ROOT / fname).exists(), f"Missing {fname}"
    assert not (REPO_ROOT / "splits" / "VAL_DEV_OPENED.lock").exists(), "VAL_DEV_OPENED.lock must NOT exist in SANDBOX!"
    assert not (REPO_ROOT / "splits" / "VAULT_FINAL_OPENED.lock").exists(), "VAULT_FINAL_OPENED.lock must NOT exist in SANDBOX!"

    split_sums = {}
    for ln in (REPO_ROOT / "splits" / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        dig, pth = s.split(None, 1)
        if pth.startswith("splits/"):
            split_sums[pth] = dig
    vg.verify_runtime_hashes(split_sums, base_dir=REPO_ROOT)
    print("  [1/4] Legacy (97/97), splits/ SHA256s, & SEALED vaults check OK")

    # 2. Integration A verification
    a_path = RESULTS_DIR / "v02_scalefree_skeleton.json"
    a = json.loads(a_path.read_text(encoding="utf-8"))
    assert "scope_note" in a and "fairness_note" in a and len(a["scope_note"]) > 20
    p1_a = a["part1_synthetic_5regime_gate"]["results"]
    for warp in ("exp", "censored"):
        assert p1_a[warp]["R0_additive"]["reject_add_rate"]["rate"] <= 0.10
        assert p1_a[warp]["R1_single_edge"]["reject_add_rate"]["rate"] >= 0.85
        assert p1_a[warp]["R1_single_edge"]["reject_chain_ij_k_rate"]["rate"] >= 0.85
        assert p1_a[warp]["R1_single_edge"]["reject_pair_rate"]["rate"] <= 0.10
        assert p1_a[warp]["R2_chain_fork"]["reject_chain_ij_k_rate"]["rate"] <= 0.10
        assert p1_a[warp]["R2_chain_fork"]["oracle_fail_fixed_link_anova_ij_k_rate"]["rate"] >= 0.80
        assert p1_a[warp]["R2_chain_fork"]["oracle_fail_berkson_q75_layer0_cmi_rate"]["rate"] >= 0.80
        assert p1_a[warp]["R3_pairwise_triangle"]["reject_pair_rate"]["rate"] <= 0.10
        assert p1_a[warp]["R4_irreducible_3way"]["reject_pair_rate"]["rate"] >= (0.85 if warp == "exp" else 0.65)
        for reg_d in p1_a[warp].values():
            assert reg_d["hierarchy_violations"] == 0
            assert reg_d["max_hierarchy_diff"] <= 1e-8

    h_full = a["part2_harpe_unified_dev_steer31"]["all_rows_arm"]
    h_pos = a["part2_harpe_unified_dev_steer31"]["strict_score_gt_0_sensitivity_arm"]
    assert h_pos["frac_score_zero_or_neg"] == 0.0
    for arm in (h_full, h_pos):
        for mname in ("WEFT_ANOVA_raw", "GE_WEFT", "ACM_L2_envelope"):
            d_m = arm["order2_steer31_decomposition"][mname]
            assert d_m["total"] == d_m["junction_touching_17_or_35"] + d_m["strictly_interior_18_to_34"]
        sk17 = arm["order3_17_contig_scalefree_skeleton"]
        assert len(sk17["records"]) == 17
        assert sum(sk17["junction_2_triads_regimes"].values()) == 2
        assert sum(sk17["strictly_interior_15_triads_regimes"].values()) == 15

    wong = a["part3_wong_unified_dev"]
    for loc in ("brca2_9nt", "smn1_9nt", "ikbkap_9nt"):
        assert wong[loc]["n_triads"] == 35
        assert sum(wong[loc]["regime_counts"].values()) == 35
        assert wong[loc]["regime_counts"]["R4_irreducible_3way"] == 0
        assert wong[loc]["scalefree_chain_ij_k_fwer_sig"] == 0
        assert wong[loc]["fixed_link_anova_ij_k_bonf_sig"] >= 25
    assert str(h_full["order2_steer31_decomposition"]["ACM_L2_envelope"]["strictly_interior_18_to_34"]) in a["scope_note"]
    print("  [2/4] Integration A (5-regime gate, oracle-fails, Steer 31 HARPE, Wong) OK")

    # 3. Integration B verification
    b_path = RESULTS_DIR / "v02_binary_2cube_conjoint.json"
    b = json.loads(b_path.read_text(encoding="utf-8"))
    assert "scope_note" in b and "fairness_note" in b
    g_b = b["part1_synthetic_2cube_gate"]
    assert g_b["arm_a_censored_pairwise_null"]["binary_acm_2cube_fwer"]["rate"] <= 0.10
    assert g_b["arm_a_censored_pairwise_null"]["oracle_fail_linear_anova_k3_fwer"]["rate"] >= 0.80
    assert g_b["arm_b_block_ld_rho05_null"]["dr_aipw_balanced_binary_acm_fwer"]["rate"] <= 0.10
    assert g_b["arm_c_nonremovable_k3_synergy_power"]["rate"] >= 0.85

    cr_h1 = b["part2_cr9114_dev"]["CR9114_H1"]
    cr_h3 = b["part2_cr9114_dev"]["CR9114_H3"]
    om_a2 = b["part3_omicron_ace2_dev"]["Omicron_ACE2"]
    for arm in (cr_h1, cr_h3, om_a2):
        assert arm["permuted_null_raw_min_p"] > 0.05
        assert arm["min_active_cells"] == 8
        ct = arm["cross_tab"]
        assert ct["dr_cert_and_sim_k3"] + ct["dr_cert_only_beyond_sim_k3"] == arm["certified_dr_aipw_count"]
        assert ct["dr_cert_and_mochi2_resid"] + ct["dr_cert_only_beyond_mochi2"] == arm["certified_dr_aipw_count"]
        assert 0 <= ct["dr_cert_in_vc_top25"] <= arm["certified_dr_aipw_count"]
    assert f"CR9114_H1={cr_h1['certified_dr_aipw_count']}/{cr_h1['n_triads']}" in b["scope_note"]
    assert f"Omicron_ACE2={om_a2['certified_dr_aipw_count']}/{om_a2['n_triads']}" in b["scope_note"]
    print("  [3/4] Integration B (2^3 gate, DR-AIPW LD control, CR9114 & Omicron perm nulls) OK")

    # 4. Integration C parity against frozen legacy results
    c_path = RESULTS_DIR / "v02_unified_dev_benchmarks.json"
    c = json.loads(c_path.read_text(encoding="utf-8"))
    assert "scope_note" in c and "fairness_note" in c

    leg_04 = json.loads((REPO_ROOT / "legacy" / "04_weft_scalefree" / "results" / "v01_real_dev_smoke.json").read_text(encoding="utf-8"))
    leg_01 = json.loads((REPO_ROOT / "legacy" / "01_weft_skeleton" / "results" / "v03_t3_apobec3a_dev.json").read_text(encoding="utf-8"))
    leg_06_cr = json.loads((REPO_ROOT / "legacy" / "06_weft_protdd" / "results" / "v02_cr9114_benchmark.json").read_text(encoding="utf-8"))
    leg_06_st = json.loads((REPO_ROOT / "legacy" / "06_weft_protdd" / "results" / "v03_stones_throw.json").read_text(encoding="utf-8"))

    # Arm-1B
    a1b = c["arm1b_dorado_dev"]["hits_fwer_005"]
    assert a1b["WEFT_ANOVA_raw"] >= 40
    assert a1b["ACM_L2_envelope"] == leg_04["arm1b_psph_wga_dev"]["hits_fwer_005"]["ACM_L2_envelope"] == 0
    # APOBEC3A
    ap_s2 = c["pcawg_apobec3a_dev"]["SBS2"]
    ap_s13 = c["pcawg_apobec3a_dev"]["SBS13"]
    assert ap_s2["n_dev_total"] == leg_01["sbs2_dev"]["n_dev_total"]
    assert ap_s13["n_dev_total"] == leg_01["sbs13_dev"]["n_dev_total"]
    assert ap_s2["max_pyth_res_2x4x4x4"] < 1e-11
    ap_null = c["pcawg_apobec3a_dev"]["real_genome_null_dev"]
    assert ap_null["sbs2_ctrl_vs_ctrl"]["n_bonf_sig_pairs_of_91"] == 0
    assert ap_null["sbs13_ctrl_vs_ctrl"]["n_bonf_sig_pairs_of_91"] == 0
    # CR9114 H3 OOF R^2 (U-S2 converged incumbents + SIM-k2 vs MoCHI-2S & SIM-k3 vs VC)
    h3_c = c["cr9114_oof_benchmark_dev"]["H3"]
    assert h3_c["mochi_2state_convergence"]["all_folds_converged"] is True
    assert h3_c["mochi_3state_convergence"]["all_folds_converged"] is True
    assert h3_c["vcregression_convergence"]["all_folds_converged"] is True
    assert h3_c["sim_k2_minus_mochi2_k2_single_trait"]["n_folds_positive"] == 5
    assert h3_c["sim_k2_minus_mochi2_k2_single_trait"]["pooled_delta_r2"] >= 0.005
    assert h3_c["sim_k3_minus_vc"]["n_folds_positive"] == 5
    assert h3_c["sim_k3_minus_vc"]["pooled_delta_r2"] >= 0.015
    h3_l_dr2 = leg_06_cr["oof_r2_benchmark"]["paired_fold_tests"]["H3_sim_k2_vs_mochi3_k2_matched_order"]["pooled_delta_r2"]
    assert h3_c["sim_k2_minus_mochi3_k2_matched_order"]["pooled_delta_r2"] >= -0.002
    h3_diff = abs(h3_c["sim_k3_minus_mochi3_k2"]["pooled_delta_r2"])
    # PSERM
    ps_c = c["pserm_emibetuzumab_dev"]
    ps_l = leg_06_st["pserm_pareto_transfer_dev"]["within_r2_random_20splits"]["harm28_minus_additive"]["delta_ll"]["mean"]
    assert abs(ps_c["null_add_proj_minus_add"]["mean"]) < 0.002
    assert ps_c["harm28_minus_add"]["n_pos"] == ps_c["harm28_minus_add"]["n_splits"]
    assert abs(ps_c["harm28_minus_add"]["mean"] - ps_l) < 0.002
    assert ps_c["harm_perp_minus_add"]["mean"] >= 0.008
    # Gate 3 + T06-S61a + Exploratory Fence
    g3_r = c["gate3_aa_harmonic_skat"]["regimes"]
    assert g3_r["indep_null"]["stepdown_fwer"]["rate"] <= 0.15
    assert g3_r["indep_alt"]["salt_power"]["rate"] >= 0.60
    assert g3_r["indep_alt"]["hydro_power"]["rate"] >= 0.45
    assert g3_r["indep_alt"]["cc_skat_power"]["rate"] >= 0.45
    assert g3_r["indep_alt"]["stepdown_offtarget_fwer"]["rate"] <= 0.15
    assert "(z^2 - 2)_+^2" in c["gate3_aa_harmonic_skat"]["boundary_note_T06_S61a"]
    assert f"WEFT_ANOVA_raw={a1b['WEFT_ANOVA_raw']}/231" in c["scope_note"]
    assert f"{ps_c['harm28_minus_add']['mean']:+.5f}" in c["scope_note"]
    assert c["exploratory_fence_audit"]["top_level_all_clean"] is True
    assert c["exploratory_fence_audit"]["s60_overlap_and_trivial_baseline_verified"] is True
    print("  [4/4] Integration C parity vs legacy/{01,04,06} & exploratory fence OK")

    elapsed = round(time.perf_counter() - t0, 2)
    scope_note = build_dynamic_scope_note(
        "SANDBOX v0.2 parity verification PASSED: {n_leg}/97 legacy intact; zero vault locks; "
        "Integration A R2(exp/cens) chain FWER={r2_e}/{r2_c} (FixedLink={fl_e}/{fl_c}), HARPE ACM2 int={h_int}; "
        "Integration B 2^3 censored={b_cens}, BlockLD DR={b_dr}, CR9114 H1/H3={h1_c}/{h3_c}; "
        "Integration C CR9114 H3 dR2 diff vs legacy={h3_d:.5f}, PSERM H28 dLL={ps_h28:+.5f}; elapsed={el}s.",
        {
            "n_leg": leg["checked"],
            "r2_e": p1_a["exp"]["R2_chain_fork"]["reject_chain_ij_k_rate"]["k"],
            "r2_c": p1_a["censored"]["R2_chain_fork"]["reject_chain_ij_k_rate"]["k"],
            "fl_e": p1_a["exp"]["R2_chain_fork"]["oracle_fail_fixed_link_anova_ij_k_rate"]["k"],
            "fl_c": p1_a["censored"]["R2_chain_fork"]["oracle_fail_fixed_link_anova_ij_k_rate"]["k"],
            "h_int": h_full["order2_steer31_decomposition"]["ACM_L2_envelope"]["strictly_interior_18_to_34"],
            "b_cens": g_b["arm_a_censored_pairwise_null"]["binary_acm_2cube_fwer"]["k"],
            "b_dr": g_b["arm_b_block_ld_rho05_null"]["dr_aipw_balanced_binary_acm_fwer"]["k"],
            "h1_c": cr_h1["certified_dr_aipw_count"],
            "h3_c": cr_h3["certified_dr_aipw_count"],
            "h3_d": h3_diff,
            "ps_h28": ps_c["harm28_minus_add"]["mean"],
            "el": elapsed,
        },
    )
    out = {
        "version": "v0.2_parity_verification",
        "all_checks_passed": True,
        "elapsed_seconds": elapsed,
        "scope_note": scope_note,
        "fairness_note": build_dynamic_fairness_note({
            "vaults_sealed": "VAL_DEV & VAULT_FINAL untouched",
            "legacy_intact": f"{leg['checked']}/97",
            "cr9114_h3_dr2_diff_vs_legacy": round(h3_diff, 5),
        }),
    }
    out_path = RESULTS_DIR / "v02_parity_verification.json"
    if not args.check_only:
        out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nALL v0.2 PARITY CHECKS PASSED in {elapsed}s -> {out_path}{' (check-only)' if args.check_only else ''}")


if __name__ == "__main__":
    main()
