"""
Shared manifest validation, artifact path confinement, interprocess-locked
review-override persistence, and export-eligibility resolution for PrismClean OSS.

Design guarantees:
- Non-destructive: original manifest.json and audio artifacts are never mutated.
- Canonical artifact resolution: shared strictly between Studio and all exporters,
  rejecting symlinked cleaned/ or quarantine/ directories that escape run_dir.
- Fingerprint-bound: review_overrides.json stores schema_version and manifest_sha256
  so stale overrides from an older run can never silently transfer to a new run.
- Interprocess + thread concurrency-safe: combines a process-wide per-path lock
  with an OS file lock (fcntl.flock / msvcrt) spanning read, manifest SHA check,
  optimistic revision check, and atomic temp-file replacement.
- Technical safety preserved: a human "keep" override changes eligibility only;
  it never bypasses downstream audio/format/phase validation.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
import threading
import unicodedata
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple

try:
    import fcntl  # type: ignore[attr-defined]
except ImportError:  # pragma: no cover (Windows fallback)
    fcntl = None  # type: ignore[assignment]

try:
    import msvcrt  # type: ignore[import-not-found]
except ImportError:
    msvcrt = None  # type: ignore[assignment]


REVIEW_SCHEMA_VERSION = 1
OVERRIDES_FILENAME = "review_overrides.json"
LOCK_FILENAME = ".prismclean_review.lock"
VALID_OVERRIDE_DECISIONS = ("keep", "quarantine")
VALID_ORIGINAL_STATUSES = ("clean", "repaired", "quarantine")

_PROCESS_LOCKS_GUARD = threading.Lock()
_PROCESS_LOCKS: Dict[str, threading.Lock] = {}


class ManifestError(ValueError):
    """Raised when a PrismClean manifest.json is malformed or inconsistent."""


class ReviewOverrideError(ValueError):
    """Raised when review_overrides.json is corrupt, stale, or incompatible."""


class ReviewConflictError(ReviewOverrideError):
    """Raised on optimistic concurrency revision mismatch during concurrent writes."""

    def __init__(self, expected_revision: int, current_revision: int):
        super().__init__(
            f"Review override revision conflict: expected {expected_revision}, "
            f"current is {current_revision}. Reload latest state and retry."
        )
        self.expected_revision = expected_revision
        self.current_revision = current_revision


@dataclass
class ValidatedManifest:
    manifest_path: str
    run_dir: str
    manifest_sha256: str
    raw: Dict[str, Any]
    records: List[Dict[str, Any]]
    records_by_id: Dict[str, Dict[str, Any]]


@dataclass
class EffectiveRecordDecision:
    record_id: str
    record: Dict[str, Any]
    original_status: str
    override_decision: Optional[str]  # None | "keep" | "quarantine"
    override_note: str
    effective_status: str  # "keep" | "quarantine"
    promoted_from_quarantine: bool
    rejected_from_clean: bool
    artifact_path: Optional[str]
    artifact_status: str = "ok"  # "ok" | "unavailable" | "disallowed"
    original_reasons: List[str] = field(default_factory=list)


def _fs_key(text: str) -> str:
    return unicodedata.normalize("NFD", text.casefold())


def compute_file_sha256(path: str) -> str:
    """Stream-compute hex SHA-256 of a file without loading large files into RAM."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def is_path_within(child_path: str, allowed_root: str) -> bool:
    """Return True iff realpath(child_path) is strictly inside or equal to realpath(allowed_root)."""
    try:
        child_real = os.path.realpath(child_path)
        root_real = os.path.realpath(allowed_root)
        return os.path.commonpath([child_real, root_real]) == root_real
    except (ValueError, OSError):
        return False


def assert_non_destructive_output_file(
    dest_path: str,
    protected_file_keys: Set[str],
    protected_inodes: Set[Tuple[int, int]],
) -> None:
    """
    Refuse if dest_path is a directory, a symlink, or collides by canonical path
    or (st_dev, st_ino) hardlink with any protected source file.
    """
    abs_dest = os.path.abspath(dest_path)
    if os.path.islink(abs_dest):
        raise ValueError(f"Refusing to overwrite symlinked output path: {abs_dest}")
    if os.path.isdir(abs_dest):
        raise ValueError(f"Refusing to overwrite directory at output file path: {abs_dest}")
    real_dest = os.path.realpath(abs_dest)
    if _fs_key(real_dest) in protected_file_keys:
        raise ValueError(f"Refusing to overwrite protected source file: {real_dest}")
    if os.path.exists(real_dest):
        st = os.stat(real_dest)
        if (st.st_dev, st.st_ino) in protected_inodes:
            raise ValueError(
                f"Refusing to overwrite hardlink/same-inode target of source file: {real_dest}"
            )


def _validated_artifact_subdir(run_dir: str, subdir_name: str) -> Optional[str]:
    """
    Return the realpath of <run_dir>/<subdir_name> ONLY if it is NOT a symlink
    and resolves strictly inside realpath(run_dir). Returns None if escaped/symlinked.
    """
    run_real = os.path.realpath(run_dir)
    sub_path = os.path.join(run_dir, subdir_name)
    if os.path.islink(sub_path):
        return None
    sub_real = os.path.realpath(sub_path)
    if not is_path_within(sub_real, run_real):
        return None
    return sub_real


def resolve_record_artifact_path(
    record: Dict[str, Any],
    run_dir: str,
) -> Tuple[str, Optional[str]]:
    """
    Shared validated artifact resolver used identically by Studio and all Exporters.

    Returns (status, real_path) where status is 'ok' | 'unavailable' | 'disallowed'.
    Enforces:
      - cleaned/ and quarantine/ must not be symlinks escaping run_dir.
      - Resolved artifact must be a regular .wav file strictly inside run_dir/cleaned
        or run_dir/quarantine (defeating .. traversal and symlink escapes).
      - Handles canonical artifact_relpath ('cleaned/<id>.wav'), absolute output_path,
        relocated run dirs, and legacy relative paths produced by `--out ./outputs/run_01`.
    """
    run_abs = os.path.abspath(run_dir)
    run_real = os.path.realpath(run_abs)
    clean_real = _validated_artifact_subdir(run_abs, "cleaned")
    quar_real = _validated_artifact_subdir(run_abs, "quarantine")
    allowed_subdirs = [d for d in (clean_real, quar_real) if d is not None]

    # If the expected subdir itself is a symlink escaping run_dir, refuse immediately
    expected_sub = "quarantine" if record.get("status") == "quarantine" else "cleaned"
    expected_sub_path = os.path.join(run_abs, expected_sub)
    if os.path.islink(expected_sub_path):
        return "disallowed", None

    def _check_candidate(cand: str) -> Tuple[str, Optional[str]]:
        if os.path.islink(cand):
            real_c = os.path.realpath(cand)
            if not allowed_subdirs or not any(is_path_within(real_c, d) for d in allowed_subdirs):
                return "disallowed", None
        real_c = os.path.realpath(cand)
        if not is_path_within(real_c, run_real):
            return "disallowed", None
        if not allowed_subdirs or not any(is_path_within(real_c, d) for d in allowed_subdirs):
            return "disallowed", None
        if os.path.splitext(real_c)[1].lower() != ".wav":
            return "disallowed", None
        if not os.path.isfile(real_c):
            return "unavailable", None
        return "ok", real_c

    # 1. Prefer canonical run-relative artifact_relpath if present
    rel = record.get("artifact_relpath")
    if isinstance(rel, str) and rel.strip():
        rel_clean = rel.strip().replace("\\", "/")
        if os.path.isabs(rel_clean) or ".." in Path(rel_clean).parts:
            return "disallowed", None
        return _check_candidate(os.path.join(run_abs, rel_clean))

    # 2. Fall back to output_path (supporting absolute, run-relative, legacy --out ./rel, or relocated runs)
    raw_out = record.get("output_path")
    if not isinstance(raw_out, str) or not raw_out.strip():
        return "unavailable", None

    raw_norm = raw_out.strip()
    if os.path.isabs(raw_norm):
        if os.path.lexists(raw_norm):
            return _check_candidate(raw_norm)
        # Relocated run fallback: only if basename exists in expected run_dir subdir
        alt = os.path.join(run_abs, expected_sub, os.path.basename(raw_norm))
        if os.path.lexists(alt):
            return _check_candidate(alt)
        # Check if the nonexistent path itself attempted to point outside run_dir
        return _check_candidate(raw_norm)

    # Relative output_path:
    # Reject explicit parent traversal before joining
    parts = Path(raw_norm.replace("\\", "/")).parts
    if ".." in parts:
        return "disallowed", None

    direct = os.path.join(run_abs, raw_norm)
    if os.path.lexists(direct):
        return _check_candidate(direct)

    # Legacy relative `--out ./outputs/run_01` recorded `./outputs/run_01/cleaned/<id>.wav`:
    # Accept ONLY if the last two path components are literally (<expected_sub>, <basename>)
    if len(parts) >= 2 and parts[-2] in ("cleaned", "quarantine"):
        sub_name = parts[-2]
        if os.path.islink(os.path.join(run_abs, sub_name)):
            return "disallowed", None
        alt_rel = os.path.join(run_abs, sub_name, parts[-1])
        if os.path.lexists(alt_rel):
            return _check_candidate(alt_rel)

    return "unavailable", None


def load_and_validate_manifest(manifest_or_dir: str) -> ValidatedManifest:
    """
    Load and validate a PrismClean manifest.json (accepts either a manifest file path
    or a run directory containing manifest.json).
    """
    path = os.path.abspath(manifest_or_dir)
    if os.path.isdir(path):
        manifest_path = os.path.join(path, "manifest.json")
    else:
        manifest_path = path

    if not os.path.isfile(manifest_path):
        raise ManifestError(f"Manifest file not found: {manifest_path}")

    try:
        with open(manifest_path, "rb") as f:
            raw_bytes = f.read()
    except OSError as exc:
        raise ManifestError(f"Failed to read manifest {manifest_path}: {exc}") from exc

    manifest_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    try:
        data = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ManifestError(f"Malformed JSON in manifest {manifest_path}: {exc}") from exc

    if not isinstance(data, dict):
        raise ManifestError("Manifest root must be a JSON object.")

    records = data.get("records")
    if not isinstance(records, list):
        raise ManifestError("Manifest must contain a 'records' list.")

    run_dir = os.path.dirname(os.path.abspath(manifest_path))
    records_by_id: Dict[str, Dict[str, Any]] = {}
    validated_records: List[Dict[str, Any]] = []

    for idx, rec in enumerate(records):
        if not isinstance(rec, dict):
            raise ManifestError(f"Manifest record at index {idx} must be an object.")
        rec_id = rec.get("id")
        if not isinstance(rec_id, str) or not rec_id.strip():
            raise ManifestError(f"Manifest record at index {idx} has missing or invalid 'id'.")
        if "/" in rec_id or "\\" in rec_id or "\x00" in rec_id or rec_id in (".", ".."):
            raise ManifestError(f"Manifest record id contains unsafe path characters: {rec_id!r}")
        if rec_id in records_by_id:
            raise ManifestError(f"Duplicate record id in manifest: {rec_id!r}")

        status = rec.get("status")
        if status not in VALID_ORIGINAL_STATUSES:
            raise ManifestError(
                f"Manifest record {rec_id!r} has invalid status {status!r}; "
                f"expected one of {VALID_ORIGINAL_STATUSES}."
            )

        meta = rec.get("metadata")
        if not isinstance(meta, dict):
            raise ManifestError(f"Manifest record {rec_id!r} must have a dict 'metadata'.")

        records_by_id[rec_id] = rec
        validated_records.append(rec)

    return ValidatedManifest(
        manifest_path=manifest_path,
        run_dir=run_dir,
        manifest_sha256=manifest_sha256,
        raw=data,
        records=validated_records,
        records_by_id=records_by_id,
    )


def default_overrides_path(run_dir: str) -> str:
    return os.path.join(os.path.abspath(run_dir), OVERRIDES_FILENAME)


def empty_overrides_payload(manifest: ValidatedManifest) -> Dict[str, Any]:
    return {
        "schema_version": REVIEW_SCHEMA_VERSION,
        "manifest_sha256": manifest.manifest_sha256,
        "revision": 0,
        "updated_at": None,
        "overrides": {},
    }


def load_review_overrides(
    manifest: ValidatedManifest,
    overrides_path: Optional[str] = None,
    *,
    strict_fingerprint: bool = True,
) -> Dict[str, Any]:
    """
    Load and validate review_overrides.json against the given manifest fingerprint.
    Returns an empty payload (revision=0) if no overrides file exists yet.
    """
    path = overrides_path or default_overrides_path(manifest.run_dir)
    if not os.path.exists(path):
        return empty_overrides_payload(manifest)

    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ReviewOverrideError(f"Failed to parse review overrides file {path}: {exc}") from exc

    if not isinstance(data, dict):
        raise ReviewOverrideError(f"Review overrides file {path} must contain a JSON object.")

    schema_ver = data.get("schema_version")
    if schema_ver != REVIEW_SCHEMA_VERSION:
        raise ReviewOverrideError(
            f"Unsupported review_overrides schema_version {schema_ver!r} "
            f"(expected {REVIEW_SCHEMA_VERSION})."
        )

    stored_sha = data.get("manifest_sha256")
    if not isinstance(stored_sha, str) or not stored_sha:
        raise ReviewOverrideError(f"Review overrides file {path} is missing 'manifest_sha256'.")

    if strict_fingerprint and stored_sha != manifest.manifest_sha256:
        raise ReviewOverrideError(
            f"Stale review overrides detected ({path}): overrides were created for manifest "
            f"SHA-256 {stored_sha[:12]}..., but current manifest is {manifest.manifest_sha256[:12]}.... "
            "Refusing to silently transfer overrides across different runs."
        )

    revision = data.get("revision")
    if isinstance(revision, bool) or not isinstance(revision, int) or revision < 0:
        raise ReviewOverrideError(f"Invalid revision in {path}: {revision!r}")

    overrides = data.get("overrides")
    if not isinstance(overrides, dict):
        raise ReviewOverrideError(f"'overrides' in {path} must be a JSON object.")

    validated_entries: Dict[str, Dict[str, Any]] = {}
    for rec_id, entry in overrides.items():
        if rec_id not in manifest.records_by_id:
            raise ReviewOverrideError(
                f"Review override references unknown record_id {rec_id!r} not present in manifest."
            )
        if not isinstance(entry, dict):
            raise ReviewOverrideError(f"Override entry for {rec_id!r} must be an object.")
        decision = entry.get("decision")
        if decision not in VALID_OVERRIDE_DECISIONS:
            raise ReviewOverrideError(
                f"Override entry for {rec_id!r} has invalid decision {decision!r}; "
                f"expected one of {VALID_OVERRIDE_DECISIONS}."
            )
        note = entry.get("note", "")
        if not isinstance(note, str):
            raise ReviewOverrideError(f"Override note for {rec_id!r} must be a string.")
        validated_entries[rec_id] = {
            "decision": decision,
            "note": note,
            "updated_at": entry.get("updated_at"),
        }

    return {
        "schema_version": REVIEW_SCHEMA_VERSION,
        "manifest_sha256": stored_sha,
        "revision": revision,
        "updated_at": data.get("updated_at"),
        "overrides": validated_entries,
    }


def _atomic_write_json(path: str, payload: Dict[str, Any]) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=parent, prefix=".prismclean_rev_", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise


def _get_process_lock(lock_key: str) -> threading.Lock:
    with _PROCESS_LOCKS_GUARD:
        lk = _PROCESS_LOCKS.get(lock_key)
        if lk is None:
            lk = threading.Lock()
            _PROCESS_LOCKS[lock_key] = lk
        return lk


@contextmanager
def _exclusive_override_lock(overrides_path: str) -> Iterator[None]:
    """
    Acquire BOTH a process-wide per-path threading.Lock AND an OS-level exclusive
    file lock (fcntl.flock / msvcrt) so independent ReviewOverrideStore instances
    and separate Studio processes serialize read-modify-write transactions strictly.
    """
    parent = os.path.realpath(os.path.dirname(os.path.abspath(overrides_path)))
    os.makedirs(parent, exist_ok=True)
    lock_file = os.path.join(parent, LOCK_FILENAME)
    if os.path.islink(lock_file):
        raise ReviewOverrideError(f"Refusing to use symlinked review lock file: {lock_file}")
    proc_lock = _get_process_lock(_fs_key(lock_file))
    with proc_lock:
        fd = os.open(lock_file, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            if fcntl is not None:
                fcntl.flock(fd, fcntl.LOCK_EX)
            elif msvcrt is not None:  # pragma: no cover
                msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
            yield
        finally:
            try:
                if fcntl is not None:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                elif msvcrt is not None:  # pragma: no cover
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            finally:
                os.close(fd)


class ReviewOverrideStore:
    """Interprocess- and thread-safe, atomic store for review_overrides.json."""

    def __init__(self, manifest: ValidatedManifest, overrides_path: Optional[str] = None):
        self.manifest = manifest
        self.overrides_path = overrides_path or default_overrides_path(manifest.run_dir)

    def load(self) -> Dict[str, Any]:
        with _exclusive_override_lock(self.overrides_path):
            if not os.path.isfile(self.manifest.manifest_path):
                raise ManifestError(f"Manifest file disappeared: {self.manifest.manifest_path}")
            live_sha = compute_file_sha256(self.manifest.manifest_path)
            if live_sha != self.manifest.manifest_sha256:
                raise ReviewOverrideError(
                    "Manifest file on disk changed since loading; "
                    "refusing to read overrides against a stale manifest."
                )
            return load_review_overrides(
                self.manifest, self.overrides_path, strict_fingerprint=True
            )

    def update(
        self,
        record_id: str,
        decision: Optional[str],
        *,
        note: str = "",
        expected_revision: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Atomically set or clear (decision=None / 'reset') a human override for record_id.
        Enforces interprocess serialization and optimistic revision check when
        expected_revision is provided.
        """
        if record_id not in self.manifest.records_by_id:
            raise KeyError(f"Unknown record_id: {record_id!r}")
        if decision in ("reset", ""):
            decision = None
        if decision is not None and decision not in VALID_OVERRIDE_DECISIONS:
            raise ValueError(
                f"Invalid override decision {decision!r}; expected 'keep', 'quarantine', or 'reset'."
            )
        if not isinstance(note, str):
            raise ValueError("Override note must be a string.")
        if len(note) > 1000:
            raise ValueError("Override note must be <= 1000 characters.")

        with _exclusive_override_lock(self.overrides_path):
            if os.path.islink(self.overrides_path):
                raise ReviewOverrideError(
                    f"Refusing to write through symlinked overrides path: {self.overrides_path}"
                )
            if not os.path.isfile(self.manifest.manifest_path):
                raise ManifestError(f"Manifest file disappeared: {self.manifest.manifest_path}")
            live_sha = compute_file_sha256(self.manifest.manifest_path)
            if live_sha != self.manifest.manifest_sha256:
                raise ReviewOverrideError(
                    "Manifest file on disk changed since Studio loaded it; "
                    "refusing to write overrides against a stale manifest."
                )
            state = load_review_overrides(
                self.manifest, self.overrides_path, strict_fingerprint=True
            )
            cur_rev = int(state["revision"])
            if expected_revision is not None and expected_revision != cur_rev:
                raise ReviewConflictError(expected_revision, cur_rev)

            now = datetime.now(timezone.utc).isoformat()
            overrides = dict(state["overrides"])
            if decision is None:
                overrides.pop(record_id, None)
            else:
                overrides[record_id] = {
                    "decision": decision,
                    "note": note.strip(),
                    "updated_at": now,
                }

            new_state = {
                "schema_version": REVIEW_SCHEMA_VERSION,
                "manifest_sha256": self.manifest.manifest_sha256,
                "revision": cur_rev + 1,
                "updated_at": now,
                "overrides": overrides,
            }
            _atomic_write_json(self.overrides_path, new_state)
            return new_state


def resolve_effective_decisions(
    manifest: ValidatedManifest,
    *,
    use_overrides: bool = True,
    overrides_path: Optional[str] = None,
) -> Tuple[List[EffectiveRecordDecision], Dict[str, Any]]:
    """
    Combine manifest records with optional review_overrides.json into effective
    eligibility decisions used identically by Studio and all Framework Exporters.
    """
    if use_overrides:
        ov_state = load_review_overrides(
            manifest, overrides_path=overrides_path, strict_fingerprint=True
        )
    else:
        ov_state = empty_overrides_payload(manifest)

    ov_map = ov_state["overrides"]
    results: List[EffectiveRecordDecision] = []

    for rec in manifest.records:
        rec_id = rec["id"]
        orig_status = rec["status"]
        ov = ov_map.get(rec_id)
        ov_dec = ov["decision"] if ov else None
        ov_note = ov.get("note", "") if ov else ""

        if ov_dec == "keep":
            eff = "keep"
        elif ov_dec == "quarantine":
            eff = "quarantine"
        else:
            eff = "quarantine" if orig_status == "quarantine" else "keep"

        art_status, art_path = resolve_record_artifact_path(rec, manifest.run_dir)
        results.append(
            EffectiveRecordDecision(
                record_id=rec_id,
                record=rec,
                original_status=orig_status,
                override_decision=ov_dec,
                override_note=ov_note,
                effective_status=eff,
                promoted_from_quarantine=(orig_status == "quarantine" and eff == "keep"),
                rejected_from_clean=(orig_status != "quarantine" and eff == "quarantine"),
                artifact_path=art_path,
                artifact_status=art_status,
                original_reasons=list(rec.get("reasons", [])),
            )
        )

    return results, ov_state
