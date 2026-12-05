#!/usr/bin/env python3
"""Automated Handoff <-> JSON Parity & Provenance Verifier for Track 06 AUDIT 1 Pass 3 (T06-S57).

Verifies:
  1. All 33 upstream input files pass `splits/SHA256SUMS` verification (`33/33 PASS`).
  2. `incumbents_mochi_vc.py` exactness self-test passes (`FWHT-CG < 1e-10`, `MoCHI grads < 1e-8`).
  3. All 6 committed JSON artifacts carry `scripts_dirty == false`, ZERO core script diff since
     `93051e9`, AND per-artifact `git diff <metadata.git_sha> HEAD -- <generator_script> == ""` (S57).
  4. Every headline numeric claim in `docs/audit/HANDOFF_06_WEFT_PROTDD_AUDIT_1_PASS3.md` matches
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
HANDOFF_PATH = REPO_ROOT / "docs" / "audit" / "HANDOFF_06_WEFT_PROTDD_AUDIT_1_PASS3.md"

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

    # 2. Zero core script diff since frozen Pass 3 code commit 93051e9
    core_scripts = [
        "sim_utils.py", "incumbents_mochi_vc.py", "protdd_v01_gate.py",
        "protdd_v02_gate3_stepdown.py", "run_v01_real_smoke.py",
        "run_v02_cr9114_benchmark.py", "run_v02_omicron_and_pserm.py",
        "run_v03_stones_throw.py", "stage_datasets.py",
    ]
    diff_out = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "diff", "93051e9", "--"] + [f"workspaces/06_weft_protdd/scripts/{s}" for s in core_scripts],
        text=True,
    ).strip()
    _check(checks, "zero_core_script_diff_since_93051e9", diff_out == "", f"diff len={len(diff_out)}")

    j_g1 = _load("v01_protdd_gate.json")
    j_s1 = _load("v01_real_dev_smoke.json")
    j_g2 = _load("v02_gate3_stepdown.json")
    j_cr = _load("v02_cr9114_benchmark.json")
    j_om = _load("v02_omicron_and_pserm.json")
    j_v3 = _load("v03_stones_throw.json")

    # Per-artifact clean metadata AND zero generator-script diff since each JSON's own metadata.git_sha (T06-S57)
    for name, j in [
        ("v01_protdd_gate.json", j_g1), ("v01_real_dev_smoke.json", j_s1),
        ("v02_gate3_stepdown.json", j_g2), ("v02_cr9114_benchmark.json", j_cr),
        ("v02_omicron_and_pserm.json", j_om), ("v03_stones_throw.json", j_v3),
    ]:
        meta = j.get("metadata", {})
        _check(checks, f"clean_metadata_{name}", meta.get("scripts_dirty") is False, str(meta))
        sha = meta.get("git_sha", "")
        gen_script = meta.get("script", "")
        d_gen = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "diff", sha, "HEAD", "--", f"workspaces/06_weft_protdd/scripts/{gen_script}"],
            text=True,
        ).strip()
        _check(checks, f"s57_zero_gen_diff_{name}", d_gen == "", f"sha={sha}, script={gen_script}, diff_len={len(d_gen)}")

    # 3. Handoff text parity checks against JSON values
    txt = HANDOFF_PATH.read_text()

    def _in_handoff(label: str, token: str, val_ok: bool) -> None:
        _check(checks, label, val_ok and (token in txt), f"token={token!r}, val_ok={val_ok}, in_txt={token in txt}")

    # Core Claim 1: CR9114 H3 matched-feature-order win & conceded H1 + S43/S54
    h3_tab = j_cr["oof_r2_benchmark"]["H3"]
    h1_tab = j_cr["oof_r2_benchmark"]["H1"]
    p_h3 = j_cr["oof_r2_benchmark"]["paired_fold_tests"]["H3_sim_k2_vs_mochi3_k2_matched_order"]
    p_h1 = j_cr["oof_r2_benchmark"]["paired_fold_tests"]["H1_sim_k2_vs_mochi3_k2_matched_order"]
    _in_handoff("cr9114_h3_sim_k2", "0.97830", math.isclose(h3_tab["weft_sim_k2"], 0.97830, abs_tol=1e-5))
    _in_handoff("cr9114_h3_mochi3_k2", "0.97076", math.isclose(h3_tab["mochi_3state_joint_k2"], 0.97076, abs_tol=1e-5))
    _in_handoff("cr9114_h3_delta_r2", "+0.00754", math.isclose(p_h3["pooled_delta_r2"], 0.00754, abs_tol=1e-5))
    _in_handoff("cr9114_h3_fold_t", "+12.28", math.isclose(p_h3["paired_t_fold_stability"], 12.28, abs_tol=1e-2))
    _in_handoff("cr9114_h3_min_fold", "+0.00573", math.isclose(p_h3["min_fold_delta"], 0.00573, abs_tol=1e-5))
    _in_handoff("cr9114_h3_per_obs_z", "17.04", math.isclose(p_h3["per_obs_paired_se_test"]["z_stat"], 17.04, abs_tol=1e-2))
    _in_handoff("cr9114_h3_per_obs_p", "4.162e-65", math.isclose(p_h3["per_obs_paired_se_test"]["p_two_sided"], 4.162e-65, rel_tol=1e-2))
    _in_handoff("cr9114_h3_sim_k3", "0.98395", math.isclose(h3_tab["weft_sim_adaptive_k3"], 0.98395, abs_tol=1e-5))
    _in_handoff("cr9114_h1_mochi3_k2", "0.96619", math.isclose(h1_tab["mochi_3state_joint_k2"], 0.96619, abs_tol=1e-5))
    _in_handoff("cr9114_h1_per_obs_z", "-28.53", math.isclose(p_h1["per_obs_paired_se_test"]["z_stat"], -28.53, abs_tol=1e-2))
    _in_handoff("cr9114_link_warped_walsh", "0.0883", j_cr["higher_order_k3_k4"]["link_warped_k2_only_null"]["true_link_induced_k3_plus_walsh_frac"] == 0.0883)
    _in_handoff("cr9114_link_warped_ratio", "1.985", j_cr["higher_order_k3_k4"]["link_warped_k2_only_null"]["vc_overattribution_ratio"] == 1.985)
    t15 = j_cr["h1_vs_h3_dd_benchmark"]["top15_H3_required_enrichment"]
    _in_handoff("cr9114_top15_mochi3_s43", "0.867", t15["mochi_3state_joint"] == 0.867)
    _in_handoff("cr9114_top15_add_only_s54e", "1.000", t15["additive_only_h3_main_effects"] == 1.0)
    _in_handoff("cr9114_top15_weft", "0.533", t15["weft_latent_if_dd"] == 0.533)

    # Core Claims 2 & 3: Gates 1, 2, 2b, 3 (alt + pure null + unif), 4
    g12 = j_g1["gate1_gate2"]
    g3 = j_g1["gate3"]["rates"]
    g3n = j_g1["gate3_indep_null"]["rates"]
    g4 = j_g1["gate4"]["rates"]
    _in_handoff("g1_sim_fwer", "0.04", g12["gate1_null_fwer"]["SIM_Neyman_k2"] == 0.04)
    _in_handoff("g1_oof_no_hinge", "0.06", g12["gate1_null_fwer"]["oof_no_hinge"] == 0.06)
    _in_handoff("g1_hinge_only_rawy", "0.04", g12["gate1_null_fwer"]["hinge_only_rawy"] == 0.04)
    _in_handoff("g1_power", "0.98", g12["gate1_power"]["SIM_Neyman_k2_power"] == 0.98)
    _in_handoff("g2_fwer", "0.06", g12["gate2_null_fwer"]["seq_phi2_k3"] == 0.06)
    _in_handoff("g2_power", "0.90", g12["gate2_power"]["seq_phi2_k3_power"] == 0.90)
    _in_handoff("g3_full_score_vloc_cc", "0.36", g3["full_cell_score_vloc_cc"] == 0.36)
    _in_handoff("g3_harm_salt", "0.76", g3["harm16_salt"] == 0.76)
    _in_handoff("g3_harm_hydro", "0.68", g3["harm16_hydro"] == 0.68)
    _in_handoff("g3_skat_cc", "0.48", g3["skat_cc"] == 0.48)
    _in_handoff("g3_skat_off", "0.04", g3["skat_offtarget"] == 0.04)
    _in_handoff("g3_unif_salt_s50", "0.72", g3["unif_salt"] == 0.72)
    _in_handoff("g3_unif_hydro_s50", "0.52", g3["unif_hydro"] == 0.52)
    _in_handoff("g3_unif_cc_s50", "0.40", g3["unif_cc"] == 0.40)
    _in_handoff("g3_null_skat_s48", "0.00", g3n["skat_offtarget"] == 0.0)
    _in_handoff("g3_null_unif_s48", "0.12", g3n["unif_offtarget"] == 0.12)
    _in_handoff("g3_null_harm_s48", "0.16", g3n["harm16_offtarget"] == 0.16)
    _in_handoff("g4_shared", "0.00", g4["dd_shared_fwer"] == 0.0)
    _in_handoff("g2b_exact2", "19/20", j_g2["gate2b_k3_to_k4"]["exact_2_triad_recovery_rate"]["k"] == 19)
    _in_handoff("g3v2_ld_skat", "0.00", j_g2["gate3_stepdown"]["ld_null"]["rates"]["onepass_skat_offtarget"] == 0.0)

    # Core Claim 4: PSERM Fair-l2_add + null_add_proj (S35 refutation) + percolation (S37)
    ps = j_v3["pserm_pareto_transfer_dev"]
    r2_dl = ps["within_r2_random_20splits"]["harm28_minus_additive"]["delta_ll"]
    r2_dn = ps["within_r2_random_20splits"]["null_add_proj_minus_additive"]["delta_ll"]
    r2_df = ps["within_r2_random_20splits"]["harm28_minus_full28"]["delta_ll"]
    r2_vp = ps["within_r2_random_20splits"]["variant_paired_dll_summary"]
    _in_handoff("pserm_null_proj_dll_s35", "+0.00002", math.isclose(r2_dn["mean"], 0.00002, abs_tol=1e-5))
    _in_handoff("pserm_r2_fair_dll_s35", "+0.01211", math.isclose(r2_dl["mean"], 0.01211, abs_tol=1e-5))
    _in_handoff("pserm_r2_npos", "20/20", r2_dl["n_pos"] == 20)
    _in_handoff("pserm_r2_variant_z", "6.51", math.isclose(r2_vp["median_z_dll"], 6.51, abs_tol=1e-2))
    _in_handoff("pserm_r2_mde80", "0.00518", math.isclose(r2_vp["median_mde80_dll"], 0.00518, abs_tol=1e-5))
    _in_handoff("pserm_r2_harm_vs_full", "-0.00054", math.isclose(r2_df["mean"], -0.00054, abs_tol=1e-5))
    _in_handoff("pserm_add_r", "0.7404", ps["r1_vs_r2_beta_concordance"]["additive_beta_pearson_r"] == 0.7404)
    _in_handoff("pserm_perc_r1_s37", "75.17%", math.isclose(ps["clone_cluster_percolation_diagnostic"]["r1_largest_hamming1_frac"], 0.7517, abs_tol=1e-4))
    _in_handoff("pserm_perc_r2_s37", "81.57%", math.isclose(ps["clone_cluster_percolation_diagnostic"]["r2_largest_hamming1_frac"], 0.8157, abs_tol=1e-4))

    # Exploratory Tier: Boot-Alpha on-path MC, Gate 4b pooled n=60, Real swaps, S53 ablation, Omicron trivial |bi*bj|
    mc = j_v3["boot_alpha_mc_calibration"]["regimes"]
    _in_handoff("mc_onpath_nsig6", "1.022", mc["nsig6_alpha1.0"]["on_path_null_vboot_to_emp_rvar_median"] == 1.022)
    _in_handoff("mc_onpath_nsig2_act", "1.582", mc["nsig2_alpha1.0"]["on_path_active_e1_null_vboot_to_emp_rvar_median"] == 1.582)
    _in_handoff("mc_onpath_highalt", "0.999", mc["high_alt_nsig35_nalt10_alpha0.13"]["on_path_active_e1_null_vboot_to_emp_rvar_median"] == 0.999)

    g4b_pool = j_v3["gate4b_suite"]["pure_null_k3_pooled_n60"]["matched_fisher_dd"]
    _in_handoff("g4b_pool_k3_s29", "0.150", g4b_pool["k3_sub"]["rate"] == 0.15)
    _in_handoff("g4b_pool_all_s29", "0.250", g4b_pool["all_null"]["rate"] == 0.25)
    _in_handoff("g4b_fresh_90000_s29", "0.367", j_v3["gate4b_suite"]["regimes"]["pure_null_k3_fresh_seed90000"]["methods"]["matched_fisher_dd"]["all_null"]["rate"] == 0.3667)
    _in_handoff("g4b_low_alpha_nok3_s31", "0.400", j_v3["gate4b_suite"]["regimes"]["low_alpha_null_nok3"]["methods"]["matched_fisher_dd"]["all_null"]["rate"] == 0.4)

    rmf = j_v3["real_matched_fisher_dev"]
    _in_handoff("cr_unwarped_20", "4/20", rmf["cr9114_swap_nulls_20draws"]["unwarped_fwer"]["k"] == 4)
    _in_handoff("cr_unwarped_binom_p", "0.0159", math.isclose(rmf["cr9114_swap_nulls_20draws"]["unwarped_binom_p_gt_0p05"], 0.015902, abs_tol=1e-4))
    _in_handoff("cr_warped_varmean", "2.48", rmf["cr9114_swap_nulls_20draws"]["warped_hits_var_to_mean"] == 2.48)
    _in_handoff("om_unwarped_20", "1/20", rmf["omicron_swap_nulls_20draws"]["unwarped_fwer"]["k"] == 1)
    _in_handoff("s53_mochi3_act", "35", rmf["cr9114_warped_ablation_s8"]["mochi_3state_joint_active_only_hits"] == 35)
    _in_handoff("s38_cb6_bonf4", "0.1399", math.isclose(rmf["omicron_mabs_conditional_active"]["CB6"]["weft_mwu_bonferroni_4mabs_p"], 0.13988, abs_tol=1e-4))
    _in_handoff("s38_s309_triv", "6.21e-10", math.isclose(rmf["omicron_mabs_conditional_active"]["S309"]["trivial_additive_pair_mwu_within_vs_rest_p"], 6.214e-10, rel_tol=1e-2))

    # Omicron ACE2 fold stability t
    _in_handoff("om_ace2_t", "+0.36", j_om["omicron_rbd_dev"]["ace2_higher_order"]["paired_fold_tests"]["sim_k3_vs_vcreg"]["paired_t_fold_stability"] == 0.36)

    n_pass = sum(1 for _, ok, _ in checks if ok)
    print(f"\nAUDIT 1 Pass 3 Parity Check: {n_pass}/{len(checks)} PASS")
    if n_pass != len(checks):
        sys.exit(1)


if __name__ == "__main__":
    main()
