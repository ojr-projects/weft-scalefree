#!/usr/bin/env python3
"""Automated Handoff <-> JSON Parity & Provenance Verifier for Track 06 AUDIT 1 Pass 2 (T06-S3/S20).

Verifies:
  1. All 6 committed JSON artifacts exist, carry `scripts_dirty == false`, and match frozen code commit `f4f82ef`.
  2. All 33 upstream input files pass `splits/SHA256SUMS` verification (`33/33 PASS`).
  3. `incumbents_mochi_vc.py` exactness self-test passes (`FWHT-CG < 1e-10`, `MoCHI grads < 1e-8`).
  4. Every headline numeric claim in `docs/audit/HANDOFF_06_WEFT_PROTDD_AUDIT_1_PASS2.md` matches
     the committed JSON artifacts with zero transcription drift.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
WS_DIR = SCRIPT_DIR.parent
REPO_ROOT = WS_DIR.parents[1]
RES_DIR = WS_DIR / "results"
HANDOFF_PATH = REPO_ROOT / "docs" / "audit" / "HANDOFF_06_WEFT_PROTDD_AUDIT_1_PASS2.md"

sys.path.insert(0, str(SCRIPT_DIR))
from incumbents_mochi_vc import verify_incumbent_exactness
from stage_datasets import verify_manifest


def _load(name: str) -> dict:
    p = RES_DIR / name
    assert p.exists(), f"Missing artifact: {p}"
    return json.loads(p.read_text())


def _check(checks: list, label: str, cond: bool, detail: str = "") -> None:
    checks.append((label, bool(cond), detail))
    if not cond:
        print(f"  [FAIL] {label}: {detail}", file=sys.stderr)


def main() -> None:
    checks = []

    # 1. Input SHA256SUMS + Incumbent Exactness Harness
    rc_sha = verify_manifest()
    _check(checks, "sha256_manifest_33_of_33", rc_sha == 0, f"rc={rc_sha}")
    ex = verify_incumbent_exactness()
    _check(checks, "fwht_cg_exactness", ex["fwht_vs_dense_gp_max_err"] < 1e-10, f"{ex['fwht_vs_dense_gp_max_err']:.3e}")
    _check(checks, "mochi2_grad_exactness", ex["mochi2_analytic_vs_fd_max_err"] < 1e-8, f"{ex['mochi2_analytic_vs_fd_max_err']:.3e}")
    _check(checks, "mochi3_grad_exactness", ex["mochi3_analytic_vs_fd_max_err"] < 1e-8, f"{ex['mochi3_analytic_vs_fd_max_err']:.3e}")

    # 2. All 6 JSONs carry scripts_dirty == False and zero code diff from f4f82ef for core scripts
    core_scripts = [
        "sim_utils.py", "incumbents_mochi_vc.py", "protdd_v01_gate.py",
        "protdd_v02_gate3_stepdown.py", "run_v01_real_smoke.py",
        "run_v02_cr9114_benchmark.py", "run_v02_omicron_and_pserm.py",
        "run_v03_stones_throw.py", "stage_datasets.py",
    ]
    diff_out = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "diff", "f4f82ef", "--"] + [f"workspaces/06_weft_protdd/scripts/{s}" for s in core_scripts],
        text=True,
    ).strip()
    _check(checks, "zero_core_script_diff_since_f4f82ef", diff_out == "", f"diff len={len(diff_out)}")

    j_g1 = _load("v01_protdd_gate.json")
    j_s1 = _load("v01_real_dev_smoke.json")
    j_g2 = _load("v02_gate3_stepdown.json")
    j_cr = _load("v02_cr9114_benchmark.json")
    j_om = _load("v02_omicron_and_pserm.json")
    j_v3 = _load("v03_stones_throw.json")

    for name, j in [
        ("v01_protdd_gate.json", j_g1), ("v01_real_dev_smoke.json", j_s1),
        ("v02_gate3_stepdown.json", j_g2), ("v02_cr9114_benchmark.json", j_cr),
        ("v02_omicron_and_pserm.json", j_om), ("v03_stones_throw.json", j_v3),
    ]:
        _check(checks, f"clean_metadata_{name}", j.get("metadata", {}).get("scripts_dirty") is False, str(j.get("metadata")))

    # 3. Handoff text parity checks against JSON values
    txt = HANDOFF_PATH.read_text()

    def _in_handoff(label: str, token: str, val_ok: bool) -> None:
        _check(checks, label, val_ok and (token in txt), f"token={token!r}, val_ok={val_ok}, in_txt={token in txt}")

    # Headline 1: CR9114 H3 matched-order win & conceded H1
    h3_tab = j_cr["oof_r2_benchmark"]["H3"]
    h1_tab = j_cr["oof_r2_benchmark"]["H1"]
    p_h3 = j_cr["oof_r2_benchmark"]["paired_fold_tests"]["H3_sim_k2_vs_mochi3_k2_matched_order"]
    p_h1 = j_cr["oof_r2_benchmark"]["paired_fold_tests"]["H1_sim_k2_vs_mochi3_k2_matched_order"]
    _in_handoff("cr9114_h3_sim_k2", "0.97830", math.isclose(h3_tab["weft_sim_k2"], 0.97830, abs_tol=1e-5))
    _in_handoff("cr9114_h3_mochi3_k2", "0.97053", math.isclose(h3_tab["mochi_3state_joint_k2"], 0.97053, abs_tol=1e-5))
    _in_handoff("cr9114_h3_paired_t", "+12.77", math.isclose(p_h3["paired_t"], 12.77, abs_tol=1e-2))
    _in_handoff("cr9114_h3_sim_k3", "0.98395", math.isclose(h3_tab["weft_sim_adaptive_k3"], 0.98395, abs_tol=1e-5))
    _in_handoff("cr9114_h1_mochi3_k2", "0.96620", math.isclose(h1_tab["mochi_3state_joint_k2"], 0.96620, abs_tol=1e-5))
    _in_handoff("cr9114_h1_paired_t", "-37.35", math.isclose(p_h1["paired_t"], -37.35, abs_tol=1e-2))
    _in_handoff("cr9114_link_warped_walsh", "0.0883", j_cr["higher_order_k3_k4"]["link_warped_k2_only_null"]["true_link_induced_k3_plus_walsh_frac"] == 0.0883)
    _in_handoff("cr9114_link_warped_ratio", "1.985", j_cr["higher_order_k3_k4"]["link_warped_k2_only_null"]["vc_overattribution_ratio"] == 1.985)
    _in_handoff("cr9114_raw_adj_hits", "22/120", j_cr["replicate_null_calibration"]["raw_adj_latent_if_dd_hits"] == 22)
    _in_handoff("cr9114_top15_h3req_weft", "0.533", j_cr["h1_vs_h3_dd_benchmark"]["top15_H3_required_enrichment"]["weft_latent_if_dd"] == 0.533)

    # Headline 2 & 3: Gates 1, 2, 2b, 3, 4
    g12 = j_g1["gate1_gate2"]
    g3 = j_g1["gate3"]["rates"]
    g4 = j_g1["gate4"]["rates"]
    _in_handoff("g1_sim_fwer", "0.04", g12["gate1_null_fwer"]["SIM_Neyman_k2"] == 0.04)
    _in_handoff("g1_power", "0.98", g12["gate1_power"]["SIM_Neyman_k2_power"] == 0.98)
    _in_handoff("g2_fwer", "0.06", g12["gate2_null_fwer"]["seq_phi2_k3"] == 0.06)
    _in_handoff("g2_power", "0.90", g12["gate2_power"]["seq_phi2_k3_power"] == 0.90)
    _in_handoff("g3_full_score_cc", "0.36", g3["full361_score_cc"] == 0.36)
    _in_handoff("g3_harm_salt", "0.76", g3["harm16_salt"] == 0.76)
    _in_handoff("g3_harm_hydro", "0.68", g3["harm16_hydro"] == 0.68)
    _in_handoff("g3_harm_off", "0.16", g3["harm16_offtarget"] == 0.16)
    _in_handoff("g3_skat_cc", "0.44", g3["skat_cc"] == 0.44)
    _in_handoff("g4_shared", "0.00", g4["dd_shared_fwer"] == 0.0)
    _in_handoff("g2b_exact2", "19/20", j_g2["gate2b_k3_to_k4"]["exact_2_triad_recovery_rate"]["k"] == 19)
    _in_handoff("g3v2_ld_skat", "0.00", j_g2["gate3_stepdown"]["ld_null"]["rates"]["onepass_skat_offtarget"] == 0.0)

    # Headline 4: Boot-Alpha MC, Gate 4b, Real 20-draw Swaps, Omicron Epitopes
    mc = j_v3["boot_alpha_mc_calibration"]["regimes"]
    _in_handoff("mc_ratio_nsig6", "1.115", mc["nsig6_alpha1.0"]["boot_to_emp_var_ratio"] == 1.115)
    _in_handoff("mc_ratio_nsig2", "1.967", mc["nsig2_alpha1.0"]["boot_to_emp_var_ratio"] == 1.967)
    _in_handoff("mc_ratio_a02", "0.911", mc["nsig6_alpha0.2"]["boot_to_emp_var_ratio"] == 0.911)

    g4b_p = j_v3["gate4b_suite"]["regimes"]["pure_null_k3"]["methods"]
    _in_handoff("g4b_pure_mochi3", "1.000", g4b_p["mochi_3s_joint"]["all_null"]["rate"] == 1.0)
    _in_handoff("g4b_pure_mf_k3", "0.100", g4b_p["matched_fisher_dd"]["k3_sub"]["rate"] == 0.1)
    _in_handoff("g4b_pure_mf_all", "0.133", g4b_p["matched_fisher_dd"]["all_null"]["rate"] == 0.1333)
    _in_handoff("g4b_alt_pow", "0.933", j_v3["gate4b_suite"]["regimes"]["alt_k3"]["methods"]["matched_fisher_dd"]["pow_both"]["rate"] == 0.9333)
    _in_handoff("g4b_low_alpha", "0.400", j_v3["gate4b_suite"]["regimes"]["low_alpha_null_k3"]["methods"]["matched_fisher_dd"]["all_null"]["rate"] == 0.4)

    rmf = j_v3["real_matched_fisher_dev"]
    _in_handoff("om_unwarped_20", "1/20", rmf["omicron_swap_nulls_20draws"]["unwarped_fwer"]["k"] == 1)
    _in_handoff("cr_unwarped_20", "4/20", rmf["cr9114_swap_nulls_20draws"]["unwarped_fwer"]["k"] == 4)
    _in_handoff("cr_warped_mean", "1.70", rmf["cr9114_swap_nulls_20draws"]["warped_mean_hits"] == 1.7)
    _in_handoff("om_warped_mean", "0.85", rmf["omicron_swap_nulls_20draws"]["warped_mean_hits"] == 0.85)
    _in_handoff("s309_mwu", "7.77e-08", math.isclose(rmf["omicron_mabs_conditional_active"]["S309"]["epitope_rank_concentration"]["mwu_within_vs_rest_p"], 7.767e-8, rel_tol=1e-2))
    _in_handoff("cov555_mwu", "0.00222", math.isclose(rmf["omicron_mabs_conditional_active"]["CoV555"]["epitope_rank_concentration"]["mwu_within_vs_rest_p"], 0.002221, rel_tol=1e-2))
    _in_handoff("regn_mwu", "0.0164", math.isclose(rmf["omicron_mabs_conditional_active"]["REGN10987"]["epitope_rank_concentration"]["mwu_within_vs_rest_p"], 0.0164, rel_tol=1e-2))
    _in_handoff("cb6_mwu", "0.0350", math.isclose(rmf["omicron_mabs_conditional_active"]["CB6"]["epitope_rank_concentration"]["mwu_within_vs_rest_p"], 0.03497, rel_tol=1e-2))

    # Omicron ACE2 null paired t
    _in_handoff("om_ace2_t", "+0.36", j_om["omicron_rbd_dev"]["ace2_higher_order"]["paired_fold_tests"]["sim_k3_vs_vcreg"]["paired_t"] == 0.36)

    # Headline 5: PSERM repeated & clone-blocked
    ps = j_v3["pserm_pareto_transfer_dev"]
    r2_dl = ps["within_r2_random_20splits"]["harm28_minus_additive"]["delta_ll"]
    r2_df = ps["within_r2_random_20splits"]["harm28_minus_full28"]["delta_ll"]
    _in_handoff("pserm_r2_rand_dll", "+0.00910", math.isclose(r2_dl["mean"], 0.00910, abs_tol=1e-5))
    _in_handoff("pserm_r2_rand_npos", "20/20", r2_dl["n_pos"] == 20)
    _in_handoff("pserm_r2_harm_vs_full", "-0.00613", math.isclose(r2_df["mean"], -0.00613, abs_tol=1e-5))
    _in_handoff("pserm_add_r", "0.7657", ps["r1_vs_r2_beta_concordance"]["additive_beta_pearson_r"] == 0.7657)
    _in_handoff("pserm_neff_r1", "1.8", ps["clone_cluster_summary"]["r1_kish_n_eff"] == 1.8)
    _in_handoff("pserm_neff_r2", "1.5", ps["clone_cluster_summary"]["r2_kish_n_eff"] == 1.5)

    n_pass = sum(1 for _, ok, _ in checks if ok)
    print(f"\nAUDIT 1 Pass 2 Parity Check: {n_pass}/{len(checks)} PASS")
    if n_pass != len(checks):
        sys.exit(1)


if __name__ == "__main__":
    main()
