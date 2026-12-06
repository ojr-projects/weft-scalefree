#!/usr/bin/env python3
"""Automated `v0.1` Parity, Vault-Guard & Mathematical Exactness Verification Suite.

Verifies every module in `src/weft_scalefree/` against read-only `legacy/` reference scripts
(`01_weft_skeleton`, `04_weft_scalefree`, `06_weft_protdd`) using synthetic & deterministic
fixtures ONLY (`VAL_DEV` and `VAULT_FINAL` remain 100% sealed and unopened).

Writes:
  results/v01_parity_verification.json
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import tempfile
import time
from itertools import permutations
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
RESULTS_DIR = REPO_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(SRC_DIR))

import weft_scalefree as ws
from weft_scalefree import conjoint as ws_conjoint
from weft_scalefree import incumbents as ws_inc
from weft_scalefree import layer0_ipf as ws_l0
from weft_scalefree import sim_ho as ws_sim
from weft_scalefree import skeleton as ws_skel
from weft_scalefree import vault_guard as ws_vg


def _load_legacy_module(mod_name: str, rel_path: str, extra_sys_path: Path | None = None):
    if extra_sys_path is not None and str(extra_sys_path) not in sys.path:
        sys.path.insert(0, str(extra_sys_path))
    full_path = REPO_ROOT / "legacy" / rel_path
    spec = importlib.util.spec_from_file_location(mod_name, str(full_path))
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_legacy_immutability() -> dict:
    res = ws_vg.verify_legacy_immutability(REPO_ROOT)
    assert res["ok"] and res["mismatches"] == 0 and res["checked"] == 97
    return res


def test_splits_and_vault_guard() -> dict:
    rng = np.random.default_rng(2026)
    bases_dna = np.array(["A", "C", "G", "T"])
    bases_rna = np.array(["A", "C", "G", "U"])

    # 1. Wong 2018: 10,000 synthetic 9-nt sequences (mixed U/T)
    wong_seqs = ["".join(rng.choice(bases_rna if i % 2 == 0 else bases_dna, size=9)) for i in range(10000)]
    counts_wong = {"dev": 0, "val_dev": 0, "vault_final": 0}
    b01_diffs = 0
    b04_diffs = 0
    for s in wong_seqs:
        ss_dna = s.strip().upper().replace("U", "T")
        ss_rna = s.strip().upper().replace("T", "U")
        exp_b01 = int(hashlib.sha256(f"weft_skeleton_wong2018_v1:{ss_dna}".encode("ascii")).hexdigest()[:8], 16) % 100
        exp_b04 = int(hashlib.sha256(f"weft_scalefree_wong2018_v1:{ss_rna}".encode("utf-8")).hexdigest()[:8], 16) % 4
        b01 = ws_vg.wong_bucket_01(s)
        b04 = ws_vg.wong_bucket_04(s)
        if b01 != exp_b01:
            b01_diffs += 1
        if b04 != exp_b04:
            b04_diffs += 1
        sp = ws_vg.wong_split_unified(s)
        counts_wong[sp] += 1
        # Verify strict disjointness and exact intersection laws
        memberships = [ws_vg.wong_in_split(s, k) for k in ("dev", "val_dev", "vault_final")]
        assert sum(memberships) == 1
        if sp == "vault_final":
            assert (b01 >= 75) and (b04 == 3)
        elif sp == "val_dev":
            assert (b01 >= 50) and (b04 >= 2) and not ((b01 >= 75) and (b04 == 3))
        else:
            assert (b01 < 50) or (b04 < 2)
    assert b01_diffs == 0 and b04_diffs == 0

    # 2. HARPE DPR: 10,000 synthetic 19-nt sequences + synthetic manifests
    harpe_seqs = ["".join(rng.choice(bases_dna, size=19)) for _ in range(10000)]
    h_dev_01 = set(harpe_seqs[:4500])
    h_val_01 = set(harpe_seqs[4500:7000])
    h_vf_01 = set(harpe_seqs[7000:9500])
    # remaining 500 simulate cal_01
    h_counts = {"dev": 0, "val_dev": 0, "vault_final": 0, "quarantined": 0}
    for s in harpe_seqs:
        b04 = ws_vg.harpe_bucket_04(s)
        exp_b04 = int(hashlib.sha256(f"weft_scalefree_harpe_v1:{s}".encode("utf-8")).hexdigest()[:8], 16) % 4
        assert b04 == exp_b04
        in_d = ws_vg.harpe_in_split(s, "dev", dev_01_set=h_dev_01)
        in_vd = ws_vg.harpe_in_split(s, "val_dev", val_dev_01_set=h_val_01)
        in_vf = ws_vg.harpe_in_split(s, "vault_final", vf_01_set=h_vf_01)
        assert (in_d + in_vd + in_vf) <= 1
        if in_d:
            h_counts["dev"] += 1
        elif in_vd:
            h_counts["val_dev"] += 1
            assert (s in h_val_01) and (s not in h_dev_01) and (b04 >= 2)
        elif in_vf:
            h_counts["vault_final"] += 1
            assert (s in h_vf_01) and (s not in h_dev_01) and (b04 == 3)
        else:
            h_counts["quarantined"] += 1

    # 3. Sealed manifest access refusal without confirm flag
    seal_refusals = 0
    for sealed in ("val_dev", "vault_final"):
        try:
            ws_vg.load_harpe_manifest_set(sealed)
        except ws_vg.VaultSealError:
            seal_refusals += 1
    assert seal_refusals == 2

    # 4. Arm-1B guard checks
    arm1b_refusals = 0
    for tok in ("DC3000", "dc3000", "NC_004578", "nc_004578", "BCWT", "bcwt", "BCWGA", "kp_wgs", "kp_wga"):
        try:
            ws_vg.assert_arm1b_allowed(tok, "dev")
        except ws_vg.VaultSealError:
            arm1b_refusals += 1
    assert arm1b_refusals == 9
    ws_vg.assert_arm1b_allowed("DC3000WGA_Dorado.bed", "val_dev")
    try:
        ws_vg.assert_arm1b_allowed("BCWT.bed", "val_dev")
        raise AssertionError("BCWT should fail in val_dev")
    except ws_vg.VaultSealError:
        pass

    # 5. Atomic one-shot sentinel lock test in temporary directory
    with tempfile.TemporaryDirectory() as tmpd:
        tmp_path = Path(tmpd)
        runner_p = REPO_ROOT / "src" / "weft_scalefree" / "vault_guard.py"
        layer0_p = REPO_ROOT / "src" / "weft_scalefree" / "layer0_ipf.py"
        full_hashes = {
            "src/weft_scalefree/vault_guard.py": ws_vg.sha256_file(runner_p),
            "src/weft_scalefree/layer0_ipf.py": ws_vg.sha256_file(layer0_p),
        }
        # (a) Refuse without confirm_flag
        try:
            ws_vg.acquire_vault_unseal_lock(
                "VAL_DEV", confirm_flag=False, runner_path=runner_p,
                import_paths=[], lock_dir=tmp_path, require_clean_tree=False,
            )
            raise AssertionError("Should refuse confirm_flag=False")
        except ws_vg.VaultSealError:
            pass
        # (a2) Refuse missing expected_hashes when require_expected_hashes=True
        try:
            ws_vg.acquire_vault_unseal_lock(
                "VAL_DEV", confirm_flag=True, runner_path=runner_p,
                import_paths=[layer0_p], lock_dir=tmp_path, require_clean_tree=False,
            )
            raise AssertionError("Should refuse expected_hashes=None by default")
        except ws_vg.VaultIntegrityError:
            pass
        # (b) Refuse on bad expected hash or incomplete coverage
        try:
            ws_vg.acquire_vault_unseal_lock(
                "VAL_DEV", confirm_flag=True, runner_path=runner_p,
                import_paths=[], expected_hashes={"src/weft_scalefree/vault_guard.py": "0" * 64},
                lock_dir=tmp_path, require_clean_tree=False,
            )
            raise AssertionError("Should refuse hash mismatch")
        except ws_vg.VaultIntegrityError:
            pass
        try:
            ws_vg.acquire_vault_unseal_lock(
                "VAL_DEV", confirm_flag=True, runner_path=runner_p,
                import_paths=[layer0_p],
                expected_hashes={"src/weft_scalefree/vault_guard.py": full_hashes["src/weft_scalefree/vault_guard.py"]},
                lock_dir=tmp_path, require_clean_tree=False,
            )
            raise AssertionError("Should refuse incomplete expected_hashes coverage")
        except ws_vg.VaultIntegrityError:
            pass
        # (c) First creation succeeds with complete expected_hashes
        lock_file = ws_vg.acquire_vault_unseal_lock(
            "VAL_DEV", confirm_flag=True, runner_path=runner_p,
            import_paths=[layer0_p], expected_hashes=full_hashes,
            lock_dir=tmp_path, require_clean_tree=False,
        )
        assert lock_file.exists()
        lock_payload = json.loads(lock_file.read_text(encoding="utf-8"))
        assert lock_payload["vault_name"] == "VAL_DEV"
        # (d) Second invocation fails with VaultAlreadyOpenedError
        try:
            ws_vg.acquire_vault_unseal_lock(
                "VAL_DEV", confirm_flag=True, runner_path=runner_p,
                import_paths=[layer0_p], expected_hashes=full_hashes,
                lock_dir=tmp_path, require_clean_tree=False,
            )
            raise AssertionError("Should refuse second lock acquisition")
        except ws_vg.VaultAlreadyOpenedError:
            pass

    return {
        "wong_10k_partition": counts_wong,
        "harpe_10k_partition": h_counts,
        "sealed_manifest_refusals": seal_refusals,
        "arm1b_guard_refusals": arm1b_refusals,
        "sentinel_lock_one_shot_verified": True,
    }


def test_layer0_and_skeleton_parity() -> dict:
    leg_dir = REPO_ROOT / "legacy" / "01_weft_skeleton" / "scripts"
    leg_ws = _load_legacy_module("leg_weft_skeleton", "01_weft_skeleton/scripts/weft_skeleton.py", leg_dir)
    leg_ws2 = _load_legacy_module("leg_weft_skeleton_v2", "01_weft_skeleton/scripts/weft_skeleton_v2.py", leg_dir)
    leg_syn = _load_legacy_module("leg_v01_syn", "01_weft_skeleton/scripts/v01_skeleton_synthetic.py", leg_dir)

    rng = np.random.default_rng(42)
    # 1. 4x4x4 Pythagorean parity (interior + boundary zero-face tables)
    tabs_444 = rng.integers(0, 25, size=(12, 4, 4, 4)).astype(np.float64)
    tabs_444[0, 0, :, :] = 0.0  # boundary zero face
    tabs_444[1, :, 1, 2] = 0.0  # structural zero line
    d_new = ws_l0.pythagorean_decompose(tabs_444, tol=1e-15, exact_facial_lp=True)
    d_leg = leg_ws.pythagorean_decompose(tabs_444, tol=1e-15, exact_facial_lp=True)
    err_444 = max(
        float(np.max(np.abs(d_new[k] - d_leg[k])))
        for k in ("mi_ij", "cmi", "delta2", "d3", "multi_info", "q_pair", "q_chain")
    )
    assert err_444 < 1e-14 and float(np.max(d_new["pyth_res"])) < 1e-13

    # 2. 4x4x16 (|S|=2) Pythagorean parity
    tabs_4416 = rng.integers(0, 10, size=(4, 4, 4, 16)).astype(np.float64)
    d3_new = ws_l0.pythagorean_decompose_3way(tabs_4416, tol=1e-14, exact_facial_lp=True)
    d3_leg = leg_ws2.pythagorean_decompose_3way(tabs_4416, tol=1e-14, exact_facial_lp=True)
    err_4416 = max(float(np.max(np.abs(d3_new[k] - d3_leg[k]))) for k in ("cmi", "delta2", "d3_plus", "q_pair"))
    assert err_4416 < 1e-14

    # 3. Two-sample 2x4x4x4 Pythagorean parity
    tabs_2444 = rng.integers(0, 12, size=(5, 2, 4, 4, 4)).astype(np.float64)
    d2s_new = ws_l0.twosample_pythagorean_decompose(tabs_2444, tol=1e-15, exact_facial_lp=True)
    d2s_leg = leg_ws2.twosample_pythagorean_decompose(tabs_2444, tol=1e-15, exact_facial_lp=True)
    err_2444 = max(float(np.max(np.abs(d2s_new[k] - d2s_leg[k]))) for k in ("g_cond", "delta2_y", "d3_y", "q0", "q2"))
    assert err_2444 < 1e-14

    # 4. calibrate_triplet & calibrate_twosample_triplet & WEFT-Secant parity with identical RNG seed
    seqs = rng.integers(0, 4, size=(400, 5))
    cal_new = ws_skel.calibrate_triplet(seqs[:, 0], seqs[:, 1], seqs[:, 2], n_perm=50, rng=np.random.default_rng(9))
    cal_leg = leg_ws.calibrate_triplet(seqs[:, 0], seqs[:, 1], seqs[:, 2], n_perm=50, rng=np.random.default_rng(9))
    err_cal = max(abs(cal_new[k] - cal_leg[k]) for k in cal_new)
    assert err_cal < 1e-14
    assert ws_skel.classify_regime(cal_new) == leg_ws.classify_regime(cal_leg)

    tab2s = ws_l0.count_twosample_triplet(rng.integers(0, 2, size=400), seqs[:, 0], seqs[:, 1], seqs[:, 2])
    c2s_new = ws_skel.calibrate_twosample_triplet(tab2s, n_boot=40, rng=np.random.default_rng(11))
    c2s_leg = leg_ws2.calibrate_twosample_triplet(tab2s, n_boot=40, rng=np.random.default_rng(11))
    err_c2s = max(abs(c2s_new[k] - c2s_leg[k]) for k in c2s_new)
    assert err_c2s < 1e-14

    sec_new = ws_skel.calibrate_weft_secant_excess(tabs_444[2], n_boot=25, n_restarts_obs=8, n_restarts_boot=4, rng=np.random.default_rng(13))
    sec_leg = leg_ws2.calibrate_weft_secant_excess(tabs_444[2], n_boot=25, n_restarts_obs=8, n_restarts_boot=4, rng=np.random.default_rng(13))
    err_sec = max(abs(float(sec_new[k]) - float(sec_leg[k])) for k in ("d3", "ntf_kl_p", "delta_secant", "p_iut"))
    assert err_sec < 1e-14 and sec_new["verdict"] == sec_leg["verdict"]

    # 5. plmDCA parity
    plm_new = ws_inc.fit_plmdca_scores(seqs, reg_lambda=0.01)
    plm_leg = leg_syn.fit_plmdca_scores(seqs, reg_lambda=0.01)
    err_plm = float(np.max(np.abs(plm_new - plm_leg)))
    assert err_plm < 1e-14

    # 6. ScaleFree-Skeleton M_add(4^3) subset M_chain(4^3) subset M_pair(4^3) hierarchy check
    a_v = np.array([0.0, 0.3, 0.7, 1.2])
    b_v = np.array([0.0, 0.2, 0.8, 1.1])
    c_v = np.array([0.0, 0.4, 0.9, 1.5])
    m_add = np.exp(a_v[:, None, None] + b_v[None, :, None] + c_v[None, None, :])
    alpha_ik = rng.normal(size=(4, 4))
    beta_jk = rng.normal(size=(4, 4))
    m_chain = np.tanh(alpha_ik[:, None, :] + beta_jk[None, :, :])
    phi_ij = rng.normal(size=(4, 4))
    m_pair = np.maximum(0.0, phi_ij[:, :, None] + alpha_ik[:, None, :] + beta_jk[None, :, :])
    aa, bb, cc = np.meshgrid(np.arange(4), np.arange(4), np.arange(4), indexing="ij")
    m_z4 = (((aa + bb + cc) % 4) == 0).astype(np.float64)

    hier = {
        "m_add": (ws_conjoint.scott_lp_3way_additive(m_add)[0], ws_skel.scott_lp_3way_chain(m_add)[0], ws_conjoint.scott_lp_3way_pairwise(m_add)[0]),
        "m_chain": (ws_conjoint.scott_lp_3way_additive(m_chain)[0], ws_skel.scott_lp_3way_chain(m_chain)[0], ws_conjoint.scott_lp_3way_pairwise(m_chain)[0]),
        "m_pair": (ws_conjoint.scott_lp_3way_additive(m_pair)[0], ws_skel.scott_lp_3way_chain(m_pair)[0], ws_conjoint.scott_lp_3way_pairwise(m_pair)[0]),
        "m_z4_synergy": (ws_conjoint.scott_lp_3way_additive(m_z4)[0], ws_skel.scott_lp_3way_chain(m_z4)[0], ws_conjoint.scott_lp_3way_pairwise(m_z4)[0]),
    }
    assert hier["m_add"] == (True, True, True)
    assert hier["m_chain"] == (False, True, True)
    assert hier["m_pair"] == (False, False, True)
    assert hier["m_z4_synergy"] == (False, False, False)

    return {
        "max_diff_4x4x4": err_444,
        "max_diff_4x4x16": err_4416,
        "max_diff_2x4x4x4": err_2444,
        "max_diff_calibrate_triplet": err_cal,
        "max_diff_calibrate_twosample": err_c2s,
        "max_diff_weft_secant_excess": err_sec,
        "max_diff_plmdca": err_plm,
        "m_chain_hierarchy": {k: list(v) for k, v in hier.items()},
    }


def test_conjoint_and_binary_2cube_parity() -> dict:
    leg_dir = REPO_ROOT / "legacy" / "04_weft_scalefree" / "scripts"
    leg_acm = _load_legacy_module("leg_acm_cone", "04_weft_scalefree/scripts/acm_cone.py", leg_dir)
    leg_eng = _load_legacy_module("leg_sf_engine", "04_weft_scalefree/scripts/scalefree_engine.py", leg_dir)
    leg_acm3 = _load_legacy_module("leg_acm_3way", "04_weft_scalefree/scripts/acm_cone_3way.py", leg_dir)

    # 1. Exact K = 6,660 canonical 4x4 orders & ACM4x4Projector C vs Python vs legacy
    ords = ws_conjoint.enumerate_canonical_4x4_orders()
    assert ords.shape == (6660, 16)
    p_new_c = ws_conjoint.ACM4x4Projector(use_c=True)
    p_new_py = ws_conjoint.ACM4x4Projector(use_c=False)
    p_leg_c = leg_acm.ACM4x4Projector(use_c=True)

    rng = np.random.default_rng(101)
    max_acm2_diff = 0.0
    for _ in range(8):
        Y = rng.normal(size=(4, 4))
        W = rng.uniform(0.3, 4.0, size=(4, 4))
        sc, mc = p_new_c.project(Y, W)
        spy, mpy = p_new_py.project(Y, W)
        sl, ml = p_leg_c.project(Y, W)
        max_acm2_diff = max(max_acm2_diff, abs(sc - spy), abs(sc - sl), float(np.max(np.abs(mc - mpy))), float(np.max(np.abs(mc - ml))))
    assert max_acm2_diff < 1e-13

    # 2. run_acm_l2, run_ge_weft, run_weft_anova, run_carlson_rank_inversion parity vs legacy/04
    X4 = rng.integers(0, 4, size=(600, 5), dtype=np.int32)
    z_lin = 0.6 * (X4[:, 0] == 1) - 0.5 * (X4[:, 1] == 2) + 0.4 * (X4[:, 2] == 3)
    y4 = np.exp(z_lin + 0.5 * ((X4[:, 0] == 2) & (X4[:, 3] == 2))) + rng.normal(0.0, 0.2, size=600)

    r_acm_new = ws_conjoint.run_acm_l2(X4, y4, p_new_c, n_boot=60, seed=7, fast_max_only=False)
    r_acm_leg = leg_eng.run_acm_l2(X4, y4, p_leg_c, n_boot=60, seed=7, fast_max_only=False)
    err_acm_p_fwer = float(np.max(np.abs(r_acm_new["calibrators"]["envelope"]["p_fwer"] - r_acm_leg["calibrators"]["envelope"]["p_fwer"])))
    err_acm_l2 = max(
        float(np.max(np.abs(r_acm_new["t_obs"] - r_acm_leg["t_obs"]))),
        err_acm_p_fwer,
    )
    assert err_acm_p_fwer == 0.0 and err_acm_l2 < 1e-10

    r_ge_new = ws_sim.run_ge_weft(X4, y4, n_boot=60, seed=7)
    r_ge_leg = leg_eng.run_ge_weft(X4, y4, n_boot=60, seed=7)
    err_ge_p_fwer = float(np.max(np.abs(r_ge_new["p_fwer"] - r_ge_leg["p_fwer"])))
    err_ge = max(
        float(np.max(np.abs(r_ge_new["t_obs"] - r_ge_leg["t_obs"]))),
        err_ge_p_fwer,
    )
    assert err_ge_p_fwer == 0.0 and err_ge < 1e-9

    r_an_new = ws_inc.run_weft_anova(X4, y4, n_boot=60, seed=7)
    r_an_leg = leg_eng.run_weft_anova(X4, y4, n_boot=60, seed=7)
    err_anova = float(np.max(np.abs(r_an_new["t_obs"] - r_an_leg["t_obs"])))
    assert err_anova < 1e-12

    r_ca_new = ws_inc.run_carlson_rank_inversion(X4, y4, use_ld_balancing=False)
    r_ca_leg = leg_eng.run_carlson_rank_inversion(X4, y4, use_ld_balancing=False)
    err_carl = float(np.max(np.abs(r_ca_new["t_obs"] - r_ca_leg["t_obs"])))
    assert err_carl < 1e-14

    # 3. ACM3WayProjector parity vs legacy/04
    p3_new = ws_conjoint.ACM3WayProjector(mode="pairwise")
    p3_leg = leg_acm3.ACM3WayProjector(mode="pairwise")
    Y64 = rng.normal(size=64)
    W64 = rng.uniform(0.5, 3.0, size=64)
    s3_new, _, _, _ = p3_new.project(Y64, W64, use_scott_lp=True, seed=5)
    s3_leg, _, _, _ = p3_leg.project(Y64, W64, use_scott_lp=True, seed=5)
    err_3way = abs(s3_new - s3_leg)
    assert err_3way < 1e-12

    # 4. NEW 2^3 Binary Conjoint Theorem + 56-Face Projector Exactness
    n_2cube_lp_mismatches = 0
    for t in range(1000):
        if t < 500:
            M8 = rng.normal(size=8)
        elif t < 750:
            M8 = np.maximum(rng.normal(size=8), 0.0)
        else:
            M8 = rng.integers(0, 4, size=8).astype(np.float64)
        cf_ok = ws_conjoint.binary_3way_is_pairwise_exact(M8)
        lp_ok, _, _ = ws_conjoint.scott_lp_binary_3way_pairwise(M8)
        if cf_ok != lp_ok:
            n_2cube_lp_mismatches += 1
    assert n_2cube_lp_mismatches == 0

    # Brute-force verify Binary3WayConjointProjector against all 24,192 genuinely feasible strict 8-orders
    e_set = set(int(x) for x in ws_conjoint.BINARY_3WAY_EVEN_IDX)
    feas_perms = []
    for perm in permutations(range(8)):
        re = [i for i, x in enumerate(perm) if x in e_set]
        ro = [i for i, x in enumerate(perm) if x not in e_set]
        if all(re[k] > ro[k] for k in range(4)) or all(ro[k] > re[k] for k in range(4)):
            continue
        feas_perms.append(list(perm))

    proj2 = ws_conjoint.Binary3WayConjointProjector()
    max_bf_err = 0.0
    max_batch_err = 0.0
    n_lp_ok_proj = 0
    n_ord_strict_ok = 0
    checked_nonpair = 0
    t_checks = 0
    while checked_nonpair < 50:
        t_checks += 1
        Y8 = rng.normal(size=8)
        if ws_conjoint.binary_3way_is_pairwise_exact(Y8):
            continue
        checked_nonpair += 1
        W8 = rng.uniform(0.2, 5.0, size=8)
        sse_fast, M_proj, ord8 = proj2.project(Y8, W8)
        sse_batch = float(proj2.project_batch(Y8[None, :], W8)[0])
        max_batch_err = max(max_batch_err, abs(sse_fast - sse_batch))
        if ws_conjoint.scott_lp_binary_3way_pairwise(M_proj)[0]:
            n_lp_ok_proj += 1
        # Verify ord8 strictly respects M_pair tie-block orientation (A before Bsub)
        strict_eps = np.zeros(8, dtype=np.float64)
        strict_eps[ord8] = np.arange(8, dtype=np.float64) * 1e-11
        if np.all(np.diff(M_proj[ord8]) >= -1e-12) and ws_conjoint.scott_lp_binary_3way_pairwise(M_proj + strict_eps)[0]:
            n_ord_strict_ok += 1
        best_bf = min(ws_conjoint.pava_1d_weighted(Y8[p], W8[p])[1] for p in feas_perms)
        max_bf_err = max(max_bf_err, abs(sse_fast - best_bf))
    assert n_lp_ok_proj == 50 and n_ord_strict_ok == 50 and max_bf_err < 1e-12 and max_batch_err < 1e-14

    # Scale invariance on tiny Y (1e-12) and tiny W (1e-15) for M_pair(2^3)
    Y_nonpair = np.array([10.0, 0.1, 0.2, 11.0, 0.3, 12.0, 13.0, 0.4], dtype=np.float64)
    assert not ws_conjoint.binary_3way_is_pairwise_exact(Y_nonpair * 1e-12)
    sse_u1, _, _ = proj2.project(Y_nonpair, np.ones(8))
    sse_tiny_y, _, _ = proj2.project(Y_nonpair * 1e-12, np.ones(8))
    sse_tiny_w, _, _ = proj2.project(Y_nonpair, np.full(8, 1e-15))
    sse_tiny_yb = float(proj2.project_batch((Y_nonpair * 1e-12)[None, :], np.full(8, 1e-15))[0])
    assert sse_tiny_y > 0.0 and abs(sse_tiny_y - sse_u1 * 1e-24) < 1e-34
    assert sse_tiny_w > 0.0 and abs(sse_tiny_w - sse_u1 * 1e-15) < 1e-25
    assert abs(sse_tiny_yb - sse_u1 * 1e-39) < 1e-49

    # Zero distance on monotone-warped & floor-censored 2^3 pairwise table + speed check
    a0, a1, a2 = np.meshgrid([0, 1], [0, 1], [0, 1], indexing="ij")
    raw_pair8 = (0.4 * a0 + 0.5 * a1 - 0.3 * a2 + 0.8 * a0 * a1 - 0.7 * a1 * a2).ravel()
    warped_floor8 = np.maximum(np.exp(2.0 * raw_pair8) - 1.5, 0.0)
    sse_warp, _, _ = proj2.project(warped_floor8, np.ones(8))
    assert sse_warp == 0.0

    Yb_bench = rng.normal(size=(1000, 8))
    t0 = time.perf_counter()
    _ = proj2.project_batch(Yb_bench, np.ones(8))
    us_per_table = (time.perf_counter() - t0) * 1e6 / 1000.0

    return {
        "canonical_4x4_orders_k": int(ords.shape[0]),
        "max_diff_acm4x4": max_acm2_diff,
        "max_diff_run_acm_l2": err_acm_l2,
        "max_diff_run_ge_weft": err_ge,
        "max_diff_weft_anova": err_anova,
        "max_diff_carlson_2x2": err_carl,
        "max_diff_acm3way": err_3way,
        "binary_2cube_lp_vs_catalan_mismatches_of_1000": n_2cube_lp_mismatches,
        "binary_2cube_proj_vs_24192_bf_max_err": max_bf_err,
        "binary_2cube_proj_batch_max_err": max_batch_err,
        "binary_2cube_proj_scott_lp_feasible": f"{n_lp_ok_proj}/50",
        "binary_2cube_warped_floor_sse": sse_warp,
        "binary_2cube_us_per_table": round(us_per_table, 2),
    }


def test_sim_ho_and_incumbents_parity() -> dict:
    leg_dir = REPO_ROOT / "legacy" / "06_weft_protdd" / "scripts"
    leg_su = _load_legacy_module("leg_sim_utils", "06_weft_protdd/scripts/sim_utils.py", leg_dir)
    leg_g1 = _load_legacy_module("leg_protdd_g1", "06_weft_protdd/scripts/protdd_v01_gate.py", leg_dir)
    leg_g3 = _load_legacy_module("leg_protdd_g3", "06_weft_protdd/scripts/protdd_v02_gate3_stepdown.py", leg_dir)

    # 1. Scale-invariant fast_qr_orth (`T06-S56`)
    rng = np.random.default_rng(314)
    U = rng.normal(size=(200, 12))
    U[:, 11] = U[:, 0] + 0.5 * U[:, 1]  # exact rank-11 matrix
    Q1 = ws_sim.fast_qr_orth(U)
    Q_lo = ws_sim.fast_qr_orth(U * 1e-12)
    Q_hi = ws_sim.fast_qr_orth(U * 1e+12)
    assert Q1.shape[1] == 11 and Q_lo.shape[1] == 11 and Q_hi.shape[1] == 11
    orth_res = float(np.max(np.abs(Q1.T @ Q1 - np.eye(11))))
    proj_diff_lo = float(np.max(np.abs(Q1 @ Q1.T - Q_lo @ Q_lo.T)))
    proj_diff_hi = float(np.max(np.abs(Q1 @ Q1.T - Q_hi @ Q_hi.T)))
    assert orth_res < 1e-13 and proj_diff_lo < 1e-13 and proj_diff_hi < 1e-13
    # Non-finite input guard + N > 25000 chunked Gram scale invariance (1e-9 scaling)
    try:
        ws_sim.fast_qr_orth(np.array([[np.nan, 1.0], [0.0, 1.0]]))
        raise AssertionError("fast_qr_orth should reject NaN")
    except ValueError:
        pass
    U_big = np.random.default_rng(31401).normal(size=(26000, 10))
    U_big[:, 9] = U_big[:, 0] - 0.3 * U_big[:, 1]
    Qb1 = ws_sim._fast_orthonormal_basis(U_big, tol=1e-9)
    Qb2 = ws_sim._fast_orthonormal_basis(U_big * 1e-9, tol=1e-9)
    assert Qb1.shape == (26000, 9) and Qb2.shape == (26000, 9)
    assert float(np.max(np.abs(Qb1.T @ Qb1 - Qb2.T @ Qb2))) < 1e-13
    assert float(np.max(np.abs(Qb1[:200] @ Qb1[:200].T - Qb2[:200] @ Qb2[:200].T))) < 1e-12

    # 1b. Condition-preserving _gram_nnls QR branch (N=4500 > 4096) vs direct nnls
    from scipy.optimize import nnls as _sp_nnls
    I_qr = rng.uniform(0.0, 1.0, size=(4500, 24))
    beta_true_qr = rng.uniform(0.0, 1.0, size=24)
    y_qr = 0.5 + I_qr @ beta_true_qr + rng.normal(0.0, 0.2, size=4500)
    c0_qr, coef_qr = ws_sim._gram_nnls(I_qr, y_qr, weights=None)
    I_m_qr = I_qr.mean(axis=0)
    coef_ref, _ = _sp_nnls(I_qr - I_m_qr, y_qr - float(y_qr.mean()))
    c0_ref = float(y_qr.mean()) - float(I_m_qr @ coef_ref)
    err_qr_nnls = max(abs(c0_qr - c0_ref), float(np.max(np.abs(coef_qr - coef_ref))))
    assert err_qr_nnls < 1e-12

    w_qr = rng.uniform(0.2, 3.0, size=4500)
    c0_wqr, coef_wqr = ws_sim._gram_nnls(I_qr, y_qr, weights=w_qr)
    wn_qr = w_qr / float(np.sum(w_qr))
    Iw_m = wn_qr @ I_qr
    yw_m = float(wn_qr @ y_qr)
    sw_qr = np.sqrt(wn_qr)
    coef_wref, _ = _sp_nnls((I_qr - Iw_m) * sw_qr[:, None], (y_qr - yw_m) * sw_qr)
    c0_wref = yw_m - float(Iw_m @ coef_wref)
    err_wqr_nnls = max(abs(c0_wqr - c0_wref), float(np.max(np.abs(coef_wqr - coef_wref))))
    assert err_wqr_nnls < 1e-12

    # 2. Incumbent exactness (FWHT-CG vs dense GP + MoCHI 2S/3S gradients)
    inc_exact = ws_inc.verify_incumbent_exactness()

    # 3. Monotone SIM & Adaptive-Ridge k=3 -> k=4 parity vs legacy/06
    X_bin = rng.integers(0, 2, size=(500, 8), dtype=np.int32)
    Xs = 2.0 * X_bin.astype(np.float64) - 1.0
    phi = Xs @ rng.normal(size=8) + 0.4 * (Xs[:, 0] * Xs[:, 1])
    y_bin = np.maximum(1.0 / (1.0 + np.exp(-3.0 * phi)) + rng.normal(0.0, 0.05, size=500), 0.3)
    Zc = Xs - Xs.mean(axis=0, keepdims=True)
    m_new = ws_sim.fit_monotone_sim(Zc, y_bin, n_knots=20, max_iter=15, use_irls=False)
    m_leg = leg_su.fit_monotone_sim(Zc, y_bin, n_knots=20, max_iter=15)
    err_sim = float(np.max(np.abs(m_new["beta"] - m_leg["beta"])))
    assert err_sim < 1e-12

    r_scan_new = ws_sim.run_binary_order_k_scan(X_bin, y_bin, order=2, n_boot=50, seed=19)
    r_scan_leg = leg_g1.run_binary_order_k_scan(X_bin, y_bin, order=2, n_boot=50, seed=19)
    err_bscan = float(np.max(np.abs(r_scan_new["t_obs"] - r_scan_leg["t_obs"])))
    assert err_bscan < 1e-11

    # 4. 20-AA Harmonic + B^perp SKAT + Adaptive-Ridge k=3 -> k=4 parity vs legacy/06
    X_aa, _ = leg_g1.sample_sparse_dms_sequences(np.random.default_rng(77), N=400, L=14)
    y_aa = rng.normal(size=400)
    b_new = ws_sim.build_site_harmonic_bases(X_aa)
    b_leg = leg_g1.build_site_harmonic_bases(X_aa)
    err_harm_b = max(float(np.max(np.abs(a - b))) for a, b in zip(b_new, b_leg))
    assert err_harm_b < 1e-13

    Z1_aa = ws_sim.encode_aa_additive_design(X_aa)
    oof_new = ws_sim.fit_oof_sim_cfg(Z1_aa, y_aa, n_folds=3, max_iter=6, seed=5, use_irls=False)
    oof_leg = leg_g3.fit_oof_sim_cfg(Z1_aa, y_aa, n_folds=3, max_iter=6, seed=5)
    psi_n, Q_n, e_n = ws_sim.build_neyman_frame_fast(y_aa, oof_new, n_strata_hinges=16)
    psi_l, Q_l, e_l = leg_g3.build_neyman_frame_fast(y_aa, oof_leg, n_strata_hinges=16)
    err_phi = float(np.max(np.abs(oof_new["phi_oof"] - oof_leg["phi_oof"])))
    err_psi = float(np.max(np.abs(psi_n - psi_l)))
    err_qproj = float(np.max(np.abs(Q_n @ Q_n.T - Q_l @ Q_l.T)))
    err_neyman = max(err_psi, float(np.max(np.abs(e_n - e_l))), err_qproj)
    assert err_phi < 1e-13 and err_psi < 1e-13 and err_qproj < 1e-11 and err_neyman < 1e-10

    v_loc_n = ws_sim.estimate_smooth_local_var(oof_new["phi_oof"], e_n, n_knots=8)
    v_loc_l = leg_g3.estimate_smooth_local_var(oof_leg["phi_oof"], e_l, n_knots=8)
    xi_aa = np.random.default_rng(91).choice(np.array([-1.0, 1.0]), size=(400, 40))
    hs_n = ws_sim.eval_pair_harmonic_and_skat(
        X_aa, 1, 5, b_new[1], b_new[5], psi_n, Q_n, e_n, e_n[:, None] * xi_aa, xi_aa, v_loc_n
    )
    hs_l = leg_g3._eval_pair_harmonic_and_skat(
        X_aa, 1, 5, b_leg[1], b_leg[5], psi_l, Q_l, e_l, e_l[:, None] * xi_aa, xi_aa, v_loc_l
    )
    err_harm_skat = max(
        abs(hs_n["t_harm"] - hs_l["t_harm"]),
        abs(hs_n["t_skat"] - hs_l["t_skat"]),
        float(np.max(np.abs(hs_n["tb_harm"] - hs_l["tb_harm"]))),
        float(np.max(np.abs(hs_n["tb_skat"] - hs_l["tb_skat"]))),
    )
    assert err_harm_skat < 1e-9

    # Adaptive-Ridge k=3 -> k=4 parity
    Z12_b = np.column_stack([Xs] + [Xs[:, a] * Xs[:, b] for a, b in [(i, j) for i in range(8) for j in range(i + 1, 8)]])
    Z3_b = np.column_stack([Xs[:, a] * Xs[:, b] * Xs[:, c] for a in range(8) for b in range(a + 1, 8) for c in range(b + 1, 8)])
    oof3_n = ws_sim.fit_oof_adaptive_k3_sim(X_bin, y_bin, Z12_b, Z3_b, n_folds=3, seed=21)
    oof3_l = leg_g3.fit_oof_adaptive_k3_sim(X_bin, y_bin, Z12_b, Z3_b, n_folds=3, seed=21)
    err_ad3 = max(
        float(np.max(np.abs(oof3_n["phi_oof"] - oof3_l["phi_oof"]))),
        float(np.max(np.abs(oof3_n["yhat_oof"] - oof3_l["yhat_oof"]))),
    )
    assert err_ad3 < 1e-11 and oof3_n["selected_k3_indices"] == oof3_l["selected_k3_indices"]

    # 5. Exploratory fence check
    assert "exploratory_matched_fisher_dd" not in ws.__all__
    assert "exploratory_epitope_rank_concentration" not in ws.__all__
    assert "exploratory_matched_fisher_dd" not in ws_sim.__all__
    assert "exploratory_epitope_rank_concentration" not in ws_inc.__all__

    exp_ep = ws_inc.exploratory_epitope_rank_concentration(
        [(i, j) for i in range(15) for j in range(i + 1, 15)],
        np.linspace(1.0, 0.0, 105),
        rng.integers(0, 2, size=(120, 15)),
        rng.normal(size=120),
        ws_inc.MAB_PUBLISHED_EPITOPES["CB6"],
    )
    assert exp_ep["status"] == "[EXPLORATORY — NOT FWER-CALIBRATED]"
    assert exp_ep["confirmatory_fwer_calibrated"] is False
    assert "trivial_abs_bi_bj_mwu_bonf4_p" in exp_ep

    return {
        "fast_qr_orth_res": orth_res,
        "fast_qr_scale_invariance_1e_pm12": max(proj_diff_lo, proj_diff_hi),
        "gram_nnls_qr_branch_max_err": max(err_qr_nnls, err_wqr_nnls),
        "incumbent_exactness": inc_exact,
        "max_diff_fit_monotone_sim_beta": err_sim,
        "max_diff_binary_order2_scan_tobs": err_bscan,
        "max_diff_aa_harmonic_bases": err_harm_b,
        "max_diff_aa_neyman_frame": err_neyman,
        "max_diff_aa_harm_skat": err_harm_skat,
        "max_diff_adaptive_k3_sim": err_ad3,
        "exploratory_fence_verified": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify v0.1 parity and integrity.")
    parser.add_argument("--check-only", action="store_true", help="Do not rewrite results/v01_parity_verification.json")
    args = parser.parse_args()
    t0 = time.perf_counter()
    print("=== weft-scalefree v0.1 Automated Parity & Vault-Guard Verification ===")
    leg = test_legacy_immutability()
    print(f"  [1/4] Legacy immutability OK ({leg['checked']}/97 files SHA256-verified)")
    vg = test_splits_and_vault_guard()
    print(f"  [2/4] Strict-intersection splits & vault_guard OK (Wong={vg['wong_10k_partition']}, HARPE={vg['harpe_10k_partition']})")
    l0 = test_layer0_and_skeleton_parity()
    print(f"  [3/4] Layer-0 IPF, Skeleton & M_chain parity OK (max_diff_4x4x4={l0['max_diff_4x4x4']:.2e})")
    cj = test_conjoint_and_binary_2cube_parity()
    print(f"  [4/4] Conjoint 4x4/4^3/2^3 parity OK (K={cj['canonical_4x4_orders_k']}, 2^3_bf_err={cj['binary_2cube_proj_vs_24192_bf_max_err']:.2e}, {cj['binary_2cube_us_per_table']} us/table)")
    sh = test_sim_ho_and_incumbents_parity()
    print(f"        SIM-HO & Incumbents parity OK (fast_qr_scale_err={sh['fast_qr_scale_invariance_1e_pm12']:.2e}, fwht_err={sh['incumbent_exactness']['fwht_vs_dense_gp_max_err']:.2e})")

    elapsed = round(time.perf_counter() - t0, 2)
    note_metrics = {
        "n_legacy": leg["checked"],
        "k_orders": cj["canonical_4x4_orders_k"],
        "err_444": f"{l0['max_diff_4x4x4']:.2e}",
        "err_acm4": f"{cj['max_diff_acm4x4']:.2e}",
        "err_2cube_bf": f"{cj['binary_2cube_proj_vs_24192_bf_max_err']:.2e}",
        "us_2cube": cj["binary_2cube_us_per_table"],
        "qr_scale_err": f"{sh['fast_qr_scale_invariance_1e_pm12']:.2e}",
        "fwht_err": f"{sh['incumbent_exactness']['fwht_vs_dense_gp_max_err']:.2e}",
        "elapsed": elapsed,
    }
    scope_note = ws_sim.build_dynamic_scope_note(
        "SANDBOX v0.1 parity verification on synthetic/mocked fixtures only (VAL_DEV & VAULT_FINAL 100% sealed): "
        "{n_legacy} legacy files intact; K={k_orders} 4x4 cones (diff={err_acm4}); 4x4x4 IPF diff={err_444}; "
        "2^3 exact 56-face projector vs 24,192 cones max_err={err_2cube_bf} ({us_2cube} us/table); "
        "fast_qr_orth 1e+-12 scale-invariance diff={qr_scale_err}; FWHT-CG vs dense GP err={fwht_err}; elapsed={elapsed}s.",
        note_metrics,
    )
    fairness_note = ws_sim.build_dynamic_fairness_note({
        "vaults_sealed": "VAL_DEV & VAULT_FINAL untouched",
        "exploratory_fenced": sh["exploratory_fence_verified"],
        "wong_10k_counts": vg["wong_10k_partition"],
    })

    payload = {
        "version": "v0.1_parity_verification",
        "elapsed_seconds": elapsed,
        "all_checks_passed": True,
        "scope_note": scope_note,
        "fairness_note": fairness_note,
        "legacy_immutability": leg,
        "splits_and_vault_guard": vg,
        "layer0_and_skeleton": l0,
        "conjoint_and_binary_2cube": cj,
        "sim_ho_and_incumbents": sh,
    }
    out_path = RESULTS_DIR / "v01_parity_verification.json"
    if not args.check_only:
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nALL PARITY CHECKS PASSED in {elapsed}s -> {out_path}{' (check-only)' if args.check_only else ''}")


if __name__ == "__main__":
    main()
