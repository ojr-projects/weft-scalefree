"""Unified Vault Guards, Strict-Intersection Split Classifiers & Lock Sentinels (`T01-S19`, `T04-S21`).

Enforces:
  1. Strict set-intersection splits for shared datasets (`HARPE DPR`, `Wong 2018`) so
     `VAL_DEV_unified` and `VAULT_FINAL_unified` contain ZERO rows seen on `DEV` by either
     upstream track (`01_weft_skeleton` or `04_weft_scalefree`).
  2. Exact 1-to-1 inherited splits for `Arm-1B`, `PCAWG APOBEC3A`, `CR9114`, `Omicron BA.1 RBD`,
     and `Emibetuzumab PSERM`.
  3. First-line vault exclusion guards in every parser loop.
  4. Runtime git clean-tree checks, script/import SHA256 verification, legacy immutability check,
     and atomic pre-read `VAL_DEV_OPENED.lock` / `VAULT_FINAL_OPENED.lock` sentinels.
"""

from __future__ import annotations

import hashlib
import os
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Set

import numpy as np
import scipy


class VaultSealError(RuntimeError):
    """Raised when an operation attempts to access a sealed vault without authorization."""


class VaultAlreadyOpenedError(VaultSealError):
    """Raised when a one-shot vault sentinel lock file already exists."""


class VaultIntegrityError(VaultSealError):
    """Raised when runtime SHA256, clean-tree, or legacy immutability checks fail."""


REPO_ROOT = Path(__file__).resolve().parents[2]
SPLITS_DIR = REPO_ROOT / "splits"

# Canonical data roots (overridable via environment variables for portability)
def get_data_paths() -> Dict[str, Path]:
    """Return read-only local data directories honoring optional environment overrides."""
    shared = Path(os.environ.get("WEFT_SHARED_DATA", "/home/oliver/data/weft_shared"))
    protdd = Path(
        os.environ.get(
            "WEFT_PROTDD_DATA",
            "/home/oliver/code/weft-hillclimb/scratch/06_weft_protdd/protdd_data",
        )
    )
    arm1b = Path(
        os.environ.get(
            "WEFT_ARM1B_DATA",
            "/home/oliver/code/weft-hillclimb/scratch/04_weft_scalefree/arm1b",
        )
    )
    arm1b_val_dev = Path(
        os.environ.get(
            "WEFT_ARM1B_VAL_DEV_DATA",
            str(shared / "arm1b_val_dev"),
        )
    )
    harpe_raw = Path(
        os.environ.get(
            "WEFT_HARPE_DATA",
            "/home/oliver/code/weft-audit/data/raw/harpe",
        )
    )
    harpe_manifests = Path(
        os.environ.get(
            "WEFT_HARPE_MANIFEST_DIR",
            "/home/oliver/code/weft-audit/splits/manifests/habitat3_harpe",
        )
    )
    return {
        "shared": shared,
        "wong_psi": shared / "wong2018_loci" / "psi_9nt.txt",
        "pcawg_discovery": shared / "pcawg" / "cohorts" / "discovery",
        "pcawg_null": shared / "pcawg" / "cohorts" / "null",
        "pcawg_validation": shared / "pcawg" / "cohorts" / "validation",
        "protdd_data": protdd,
        "arm1b": arm1b,
        "arm1b_val_dev": arm1b_val_dev,
        "harpe_raw": harpe_raw,
        "harpe_manifests": harpe_manifests,
    }


DATA_OVERRIDE_ENV_VARS = (
    "WEFT_SHARED_DATA",
    "WEFT_PROTDD_DATA",
    "WEFT_ARM1B_DATA",
    "WEFT_ARM1B_VAL_DEV_DATA",
    "WEFT_HARPE_DATA",
    "WEFT_HARPE_MANIFEST_DIR",
)


def assert_no_data_env_overrides() -> None:
    """Refuse WEFT_* path override env vars during locked confirmatory VAL_DEV/VAULT_FINAL runs (U-S11)."""
    present = {k: os.environ[k] for k in DATA_OVERRIDE_ENV_VARS if k in os.environ and os.environ[k].strip()}
    if present:
        raise VaultIntegrityError(
            f"CONFIRMATORY ENV GUARD: Data path env overrides must be unset during vault runs: {sorted(present)}"
        )


# =============================================================================
# 1. Cryptographic Hashing & Git / Legacy Governance Checks
# =============================================================================

def sha256_file(path: Path) -> str:
    """Compute hex SHA256 digest of a file in 1 MiB streaming chunks."""
    p = Path(path)
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def md5_file(path: Path) -> str:
    """Compute hex MD5 digest of a file in 1 MiB streaming chunks."""
    p = Path(path)
    h = hashlib.md5()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_git_provenance(
    repo_root: Optional[Path] = None,
    tracked_paths: Sequence[str] = ("src/weft_scalefree", "scripts", "splits"),
) -> Dict[str, object]:
    """Collect git HEAD SHA, porcelain dirty status on tracked paths, and Python/SciPy versions."""
    root = REPO_ROOT if repo_root is None else Path(repo_root)
    try:
        git_head = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(root), stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        git_head = "unknown"

    cmd = ["git", "status", "--porcelain", "--", *tracked_paths]
    try:
        porcelain = subprocess.check_output(
            cmd, cwd=str(root), stderr=subprocess.DEVNULL, text=True
        ).splitlines()
        dirty = len(porcelain) > 0
    except Exception:
        porcelain = ["<git status unavailable>"]
        dirty = True

    return {
        "git_head": git_head,
        "workspace_dirty": bool(dirty),
        "git_status_porcelain": porcelain,
        "tracked_paths": list(tracked_paths),
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
    }


def enforce_clean_tree(
    repo_root: Optional[Path] = None,
    tracked_paths: Sequence[str] = ("src/weft_scalefree", "scripts", "splits"),
) -> Dict[str, object]:
    """Refuse execution if tracked repository paths have uncommitted modifications."""
    prov = collect_git_provenance(repo_root=repo_root, tracked_paths=tracked_paths)
    if prov["git_head"] == "unknown" or prov["workspace_dirty"]:
        raise VaultIntegrityError(
            f"CLEAN TREE REQUIRED: git_head={prov['git_head']}, "
            f"dirty={prov['workspace_dirty']}, porcelain={prov['git_status_porcelain']}"
        )
    return prov


def verify_runtime_hashes(
    expected_hashes: Mapping[str, str],
    base_dir: Optional[Path] = None,
) -> Dict[str, str]:
    """Verify exact SHA256 digests of runner scripts and imported modules at runtime."""
    root = REPO_ROOT if base_dir is None else Path(base_dir)
    actuals: Dict[str, str] = {}
    for rel_or_abs, expected in expected_hashes.items():
        p = Path(rel_or_abs)
        target = p if p.is_absolute() else (root / p)
        if not target.exists():
            raise VaultIntegrityError(f"Runtime SHA256 check failed: missing file {target}")
        actual = sha256_file(target)
        if actual != expected:
            raise VaultIntegrityError(
                f"Runtime SHA256 mismatch for {rel_or_abs}: got {actual}, expected {expected}"
            )
        actuals[str(rel_or_abs)] = actual
    return actuals


def verify_legacy_immutability(repo_root: Optional[Path] = None) -> Dict[str, object]:
    """Verify all files listed in `legacy/SHA256SUMS.txt` remain unmodified on disk."""
    root = REPO_ROOT if repo_root is None else Path(repo_root)
    sums_path = root / "legacy" / "SHA256SUMS.txt"
    if not sums_path.exists():
        raise VaultIntegrityError(f"Missing legacy checksum manifest: {sums_path}")
    checked = 0
    mismatches = []
    for raw_line in sums_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        expected, rel_path = line.split(None, 1)
        rel_path = rel_path.strip()
        # Support paths either relative to legacy/ or relative to repo_root
        candidate = root / rel_path
        if not candidate.exists():
            candidate = root / "legacy" / rel_path
        if not candidate.exists():
            mismatches.append({"path": rel_path, "reason": "missing"})
            continue
        actual = sha256_file(candidate)
        checked += 1
        if actual != expected:
            mismatches.append({"path": rel_path, "expected": expected, "actual": actual})
    if mismatches:
        raise VaultIntegrityError(f"Legacy immutability check failed: {mismatches[:5]}")
    return {"checked": checked, "mismatches": 0, "ok": True}


def acquire_vault_unseal_lock(
    vault_name: str,
    *,
    confirm_flag: bool,
    runner_path: Path,
    import_paths: Sequence[Path],
    expected_hashes: Optional[Mapping[str, str]] = None,
    lock_dir: Optional[Path] = None,
    require_clean_tree: bool = True,
    require_expected_hashes: bool = True,
    repo_root: Optional[Path] = None,
    tracked_paths: Sequence[str] = ("src/weft_scalefree", "scripts", "splits"),
) -> Path:
    """Atomically create `VAL_DEV_OPENED.lock` or `VAULT_FINAL_OPENED.lock` BEFORE reading row 1.

    Implements `T01-S19` and `T04-S21`:
      1. Requires explicit CLI confirmation flag.
      2. Enforces clean git working tree on tracked paths (when `require_clean_tree=True`).
      3. Verifies complete runner + import SHA256 digests at runtime.
      4. Uses `O_CREAT | O_EXCL` (+ `O_NOFOLLOW` when available) so a second invocation fails
         immediately with `VaultAlreadyOpenedError`, and `fsync`s the JSON sentinel before returning.
    """
    if vault_name not in ("VAL_DEV", "VAULT_FINAL"):
        raise ValueError(f"vault_name must be 'VAL_DEV' or 'VAULT_FINAL', got {vault_name!r}")
    if not confirm_flag:
        raise VaultSealError(
            f"REFUSED: {vault_name} is sealed and requires explicit confirmation flag."
        )

    root = REPO_ROOT if repo_root is None else Path(repo_root)
    prov = (
        enforce_clean_tree(repo_root=root, tracked_paths=tracked_paths)
        if require_clean_tree
        else collect_git_provenance(repo_root=root, tracked_paths=tracked_paths)
    )

    runner_p = Path(runner_path).resolve()
    if not runner_p.exists():
        raise VaultIntegrityError(f"Runner path does not exist: {runner_p}")

    def _rel_key(p: Path) -> str:
        resolved = p.resolve()
        try:
            return str(resolved.relative_to(root.resolve())).replace("\\", "/")
        except ValueError:
            return str(resolved).replace("\\", "/")

    computed_hashes: Dict[str, str] = {_rel_key(runner_p): sha256_file(runner_p)}
    for imp in import_paths:
        ip = Path(imp).resolve()
        if not ip.exists():
            raise VaultIntegrityError(f"Import path does not exist: {ip}")
        computed_hashes[_rel_key(ip)] = sha256_file(ip)

    if require_expected_hashes and expected_hashes is None:
        raise VaultIntegrityError(
            "expected_hashes is required unless require_expected_hashes=False is explicitly passed."
        )

    if expected_hashes is not None:
        norm_expected: Dict[str, str] = {}
        for key, exp in expected_hashes.items():
            kp = Path(key)
            target = kp if kp.is_absolute() else (root / kp)
            norm_expected[_rel_key(target)] = str(exp).lower()
        missing = sorted(set(computed_hashes.keys()) - set(norm_expected.keys()))
        if missing:
            raise VaultIntegrityError(
                f"expected_hashes missing coverage for runner/imports: {missing}"
            )
        verify_runtime_hashes(norm_expected, base_dir=root)
        for norm_key, actual in computed_hashes.items():
            if actual != norm_expected[norm_key]:
                raise VaultIntegrityError(
                    f"Hash mismatch for {norm_key}: {actual} != {norm_expected[norm_key]}"
                )

    dest_dir = (root / "splits") if lock_dir is None else Path(lock_dir)
    if dest_dir.is_symlink():
        raise VaultIntegrityError(f"Lock directory must not be a symlink: {dest_dir}")
    dest_dir.mkdir(parents=True, exist_ok=True)
    lock_path = dest_dir / f"{vault_name}_OPENED.lock"
    if lock_path.is_symlink():
        raise VaultIntegrityError(f"Lock path must not be a symlink: {lock_path}")

    import json

    payload = {
        "vault_name": vault_name,
        "opened_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_head": prov["git_head"],
        "workspace_dirty": prov["workspace_dirty"],
        "runner_path": _rel_key(runner_p),
        "runner_sha256": computed_hashes[_rel_key(runner_p)],
        "import_sha256": computed_hashes,
        "thread_env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
        "pid": os.getpid(),
        "hostname": socket.gethostname(),
    }
    encoded = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")

    try:
        o_flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(str(lock_path), o_flags, 0o444)
    except FileExistsError as exc:
        raise VaultAlreadyOpenedError(
            f"ONE-SHOT SEAL: {lock_path} already exists; refusing to reopen {vault_name}."
        ) from exc

    try:
        view = memoryview(encoded)
        written = 0
        while written < len(encoded):
            written += os.write(fd, view[written:])
        os.fsync(fd)
    finally:
        os.close(fd)

    return lock_path


# =============================================================================
# 2. Shared Datasets: Strict Set-Intersection Guards (HARPE DPR & Wong 2018)
# =============================================================================

HARPE_SALT_04 = "weft_scalefree_harpe_v1"
HARPE_MANIFEST_SHA256 = {
    "dev": "d7e72bdd0606377440a222b6ff34937ae47fe00786da1cab37a42cb9816ded33",
    "val_dev": "6f820cd5e06d8f956559afd87ec9ced68a20e76b2e9ca064f90caaa8e176d9d6",
    "vault_final": "bae8c23c3631e6fd8b354e1b235bea1ed5d433df860b7cd580de7d999219962e",
}


def harpe_bucket_04(seq: str) -> int:
    """Deterministic Track 04 HARPE DPR hash bucket in {0, 1, 2, 3}."""
    s = seq.strip().upper()
    h = hashlib.sha256(f"{HARPE_SALT_04}:{s}".encode("utf-8")).hexdigest()[:8]
    return int(h, 16) % 4


def load_harpe_manifest_set(
    split: str,
    manifest_dir: Optional[Path] = None,
    *,
    confirm_val_dev: bool = False,
    confirm_vault_final: bool = False,
    verify_sha256: bool = True,
) -> Set[str]:
    """Load Track 01 HARPE manifest sequence set, refusing sealed manifests unless confirmed."""
    if split not in ("dev", "val_dev", "vault_final"):
        raise ValueError(f"Unknown HARPE manifest split: {split!r}")
    if split == "val_dev" and not confirm_val_dev:
        raise VaultSealError("SEALED: harpe_dpr_cell_val_dev.tsv requires confirm_val_dev=True.")
    if split == "vault_final" and not confirm_vault_final:
        raise VaultSealError("SEALED: harpe_dpr_cell_vault_final.tsv requires confirm_vault_final=True.")

    mdir = get_data_paths()["harpe_manifests"] if manifest_dir is None else Path(manifest_dir)
    path = mdir / f"harpe_dpr_cell_{split}.tsv"
    if not path.exists():
        raise FileNotFoundError(f"Missing HARPE manifest: {path}")
    if verify_sha256:
        actual = sha256_file(path)
        expected = HARPE_MANIFEST_SHA256[split]
        if actual != expected:
            raise VaultIntegrityError(
                f"HARPE {split} manifest SHA256 mismatch: {actual} != {expected}"
            )

    seqs: Set[str] = set()
    with path.open("r", encoding="utf-8") as fh:
        _hdr = fh.readline()
        for line in fh:
            seq = line.split("\t", 1)[0].strip().upper()
            if len(seq) == 19:
                seqs.add(seq)
    return seqs


def harpe_in_split(
    seq: str,
    target_split: str,
    *,
    dev_01_set: Optional[Set[str]] = None,
    val_dev_01_set: Optional[Set[str]] = None,
    vf_01_set: Optional[Set[str]] = None,
) -> bool:
    """First-line HARPE DPR split membership test enforcing strict set-intersection vaults.

    Unified partition:
      - `dev`         : `(seq in dev_01_set) or (harpe_bucket_04(seq) in {0, 1})`
      - `val_dev`     : `(seq in val_dev_01_set) and (harpe_bucket_04(seq) in {2, 3})`
      - `vault_final` : `(seq in vf_01_set) and (harpe_bucket_04(seq) == 3)`
      - `legacy_01_dev` / `legacy_04_dev`: strict DEV subsets for legacy parity verification only.
    """
    s = seq.strip().upper()
    b04 = harpe_bucket_04(s)
    if target_split == "dev":
        if dev_01_set is None:
            raise ValueError("dev_01_set is required for unified HARPE 'dev' split.")
        return (s in dev_01_set) or (b04 < 2)
    if target_split == "legacy_01_dev":
        if dev_01_set is None:
            raise ValueError("dev_01_set is required for 'legacy_01_dev'.")
        return s in dev_01_set
    if target_split == "legacy_04_dev":
        return b04 < 2
    if target_split == "val_dev":
        if val_dev_01_set is None:
            raise ValueError("val_dev_01_set is required for unified HARPE 'val_dev' split.")
        return (s in val_dev_01_set) and (b04 >= 2)
    if target_split == "vault_final":
        if vf_01_set is None:
            raise ValueError("vf_01_set is required for unified HARPE 'vault_final' split.")
        return (s in vf_01_set) and (b04 == 3)
    raise ValueError(f"Unknown HARPE target_split: {target_split!r}")


WONG_SALT_01 = "weft_skeleton_wong2018_v1"
WONG_SALT_04 = "weft_scalefree_wong2018_v1"
WONG_PSI_SHA256 = "c86059ef2d89179f04a604b5a730751c3f55fbb7e918c33593427245350f3984"


def wong_bucket_01(ss: str) -> int:
    """Track 01 Wong 2018 bucket in 0..99 (DNA U->T normalized, ASCII)."""
    ss_dna = ss.strip().upper().replace("U", "T")
    h = hashlib.sha256(f"{WONG_SALT_01}:{ss_dna}".encode("ascii")).hexdigest()[:8]
    return int(h, 16) % 100


def wong_bucket_04(ss: str) -> int:
    """Track 04 Wong 2018 bucket in {0, 1, 2, 3} (RNA T->U normalized, UTF-8)."""
    ss_rna = ss.strip().upper().replace("T", "U")
    h = hashlib.sha256(f"{WONG_SALT_04}:{ss_rna}".encode("utf-8")).hexdigest()[:8]
    return int(h, 16) % 4


def wong_split_unified(ss: str) -> str:
    """Classify a 9-nt Wong 2018 sequence into {'dev', 'val_dev', 'vault_final'} by strict intersection."""
    b01 = wong_bucket_01(ss)
    b04 = wong_bucket_04(ss)
    if b01 < 50 or b04 < 2:
        return "dev"
    if b01 >= 75 and b04 == 3:
        return "vault_final"
    return "val_dev"


def wong_in_split(ss: str, target_split: str) -> bool:
    """First-line Wong 2018 guard supporting unified splits and legacy DEV parity subsets."""
    if target_split in ("dev", "val_dev", "vault_final"):
        return wong_split_unified(ss) == target_split
    if target_split == "legacy_01_dev":
        return wong_bucket_01(ss) < 50
    if target_split == "legacy_04_dev":
        return wong_bucket_04(ss) < 2
    raise ValueError(f"Unknown Wong target_split: {target_split!r}")


# =============================================================================
# 3. Non-Overlapping Datasets: 1-to-1 Inherited Vault Guards
# =============================================================================

CR9114_SALT = "weft_protdd_cr9114_v1"
OMICRON_SALT = "weft_protdd_omicron_rbd_v1"
EMI_SALT = "weft_protdd_emi_v1"
EMI_WT_VH = (
    "QVQLVQSGAEVKKPGASVKVSCKASGYTFTDYYMHWVRQAPGQGLEWMGRVNPNRRGTTYNQKFEGRVTMTTDTSTSTAYMELRSLRSDDTAVYYCARANWLDYWGQGTTVTVSS"
)
EMI_CDR8_IDX0 = (32, 49, 54, 55, 56, 98, 100, 103)


def _bucket_mod4(salt: str, key: str) -> int:
    h = hashlib.sha256(f"{salt}:{key}".encode("utf-8")).hexdigest()[:8]
    return int(h, 16) % 4


def _split_from_bucket4(bucket: int) -> str:
    if bucket < 2:
        return "dev"
    if bucket == 2:
        return "val_dev"
    return "vault_final"


def cr9114_bucket(geno: str) -> int:
    return _bucket_mod4(CR9114_SALT, geno.strip())


def cr9114_split(geno: str) -> str:
    return _split_from_bucket4(cr9114_bucket(geno))


def omicron_bucket(geno: str) -> int:
    return _bucket_mod4(OMICRON_SALT, geno.strip())


def omicron_split(geno: str) -> str:
    return _split_from_bucket4(omicron_bucket(geno))


def emibetuzumab_vh_from_cdr8(cdr8: str) -> str:
    """Reconstruct exact 115-aa Emibetuzumab VH sequence from 8-residue CDR string."""
    s = cdr8.strip().upper()
    if len(s) != 8:
        raise ValueError(f"Expected 8-aa cdr8 string, got {cdr8!r}")
    chars = list(EMI_WT_VH)
    for aa, pos in zip(s, EMI_CDR8_IDX0):
        chars[pos] = aa
    return "".join(chars)


def emibetuzumab_bucket(vh_seq: str) -> int:
    return _bucket_mod4(EMI_SALT, vh_seq.strip().upper())


def emibetuzumab_split(vh_seq: str) -> str:
    return _split_from_bucket4(emibetuzumab_bucket(vh_seq))


PCAWG_DEV_CHROMS: frozenset[str] = frozenset(f"chr{c}" for c in range(1, 22, 2))
PCAWG_VAL_DEV_CHROMS: frozenset[str] = frozenset(f"chr{c}" for c in range(2, 23, 2)) | frozenset({"chrX"})


def pcawg_apobec_split(chrom: str, cohort_dir: str = "discovery") -> str:
    """Return {'dev', 'val_dev', 'vault_final', 'unassigned'} for PCAWG APOBEC3A."""
    if cohort_dir == "validation":
        return "vault_final"
    c = chrom.split("_", 1)[0].strip()
    if c in PCAWG_DEV_CHROMS:
        return "dev"
    if c in PCAWG_VAL_DEV_CHROMS:
        return "val_dev"
    return "unassigned"


ARM1B_VAULT_FINAL_TOKENS = ("BCWT", "BCWGA", "kp_wgs", "kp_wga")
ARM1B_VAL_DEV_TOKENS = ("DC3000", "NC_004578")


def assert_arm1b_allowed(token_or_path: str, allowed_split: str = "dev") -> None:
    """First-line Arm-1B vault guard aborting immediately on sealed strains/contigs (case-insensitive)."""
    s = str(token_or_path)
    s_low = s.lower()
    for bad in ARM1B_VAULT_FINAL_TOKENS:
        if bad.lower() in s_low:
            raise VaultSealError(f"ARM1B VAULT_FINAL GUARD TRIGGERED ({allowed_split}) on {s!r}")
    if allowed_split == "dev":
        for bad in ARM1B_VAL_DEV_TOKENS:
            if bad.lower() in s_low:
                raise VaultSealError(f"ARM1B VAL_DEV GUARD TRIGGERED (dev) on {s!r}")
    elif allowed_split != "val_dev":
        raise ValueError(f"allowed_split must be 'dev' or 'val_dev', got {allowed_split!r}")


def assert_sandbox_dev_only(repo_root: Optional[Path] = None) -> None:
    """Assert Mode A SANDBOX state: neither VAL_DEV nor VAULT_FINAL lock sentinel exists."""
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    splits_dir = root / "splits"
    for lock_name in ("VAL_DEV_OPENED.lock", "VAULT_FINAL_OPENED.lock"):
        lock_path = splits_dir / lock_name
        if lock_path.exists():
            raise VaultAlreadyOpenedError(
                f"SANDBOX guard triggered: {lock_path} exists; held-out vault is no longer sealed."
            )


__all__ = [
    "ARM1B_VAL_DEV_TOKENS",
    "ARM1B_VAULT_FINAL_TOKENS",
    "CR9114_SALT",
    "DATA_OVERRIDE_ENV_VARS",
    "EMI_CDR8_IDX0",
    "EMI_SALT",
    "EMI_WT_VH",
    "HARPE_MANIFEST_SHA256",
    "HARPE_SALT_04",
    "OMICRON_SALT",
    "PCAWG_DEV_CHROMS",
    "PCAWG_VAL_DEV_CHROMS",
    "VaultAlreadyOpenedError",
    "VaultIntegrityError",
    "VaultSealError",
    "WONG_PSI_SHA256",
    "WONG_SALT_01",
    "WONG_SALT_04",
    "acquire_vault_unseal_lock",
    "assert_arm1b_allowed",
    "assert_no_data_env_overrides",
    "assert_sandbox_dev_only",
    "collect_git_provenance",
    "cr9114_bucket",
    "cr9114_split",
    "emibetuzumab_bucket",
    "emibetuzumab_split",
    "emibetuzumab_vh_from_cdr8",
    "enforce_clean_tree",
    "get_data_paths",
    "harpe_bucket_04",
    "harpe_in_split",
    "load_harpe_manifest_set",
    "md5_file",
    "omicron_bucket",
    "omicron_split",
    "pcawg_apobec_split",
    "sha256_file",
    "verify_legacy_immutability",
    "verify_runtime_hashes",
    "wong_bucket_01",
    "wong_bucket_04",
    "wong_in_split",
    "wong_split_unified",
]
