"""Schema validation for bridge-local output artifacts.

IMPLEMENTED: jsonschema validation for bridge_field_frame and bridge_signature_stream.
"""

import hashlib
import hmac
import json
from functools import cache
from importlib import resources
from pathlib import Path
from typing import Any

from topobridge.io.provenance import compute_file_sha256

try:
    import jsonschema

    _JSONSCHEMA_AVAILABLE = True
    _VALIDATION_ERRORS: tuple[type[Exception], ...] = (
        OSError,
        ValueError,
        TypeError,
        ImportError,
        jsonschema.ValidationError,
        jsonschema.SchemaError,
    )
except ImportError:
    _JSONSCHEMA_AVAILABLE = False
    _VALIDATION_ERRORS = (OSError, ValueError, TypeError, ImportError)


# Packaged schema directory loaded via importlib.resources (overridable in tests)
_PACKAGED_SCHEMA_DIR = resources.files("topobridge").joinpath("schemas")
_DEFAULT_SCHEMA_DIR = Path(str(_PACKAGED_SCHEMA_DIR)).resolve()
_SCHEMA_DIR: Path = _DEFAULT_SCHEMA_DIR

# Artifacts that must be present and hash-verified in manifest["files"]
_REQUIRED_MANIFEST_FILES = (
    "field_contract.json",
    "signatures.jsonl",
    "summary.json",
)


def _load_schema(schema_name: str) -> dict:
    """Load a bridge-local schema by filename (without .schema.json extension)."""
    filename = f"{schema_name}.schema.json"
    schema_dir = Path(_SCHEMA_DIR)
    if schema_dir.resolve() == _DEFAULT_SCHEMA_DIR:
        schema_resource = _PACKAGED_SCHEMA_DIR.joinpath(filename)
        if not schema_resource.is_file():
            raise FileNotFoundError(
                f"Schema not found: {schema_resource}\nExpected in: {_SCHEMA_DIR}"
            )
        with schema_resource.open("r", encoding="utf-8") as f:
            return json.load(f)

    schema_path = schema_dir / filename
    if not schema_path.exists():
        raise FileNotFoundError(
            f"Schema not found: {schema_path}\nExpected in: {_SCHEMA_DIR}"
        )
    with open(schema_path, encoding="utf-8") as f:
        return json.load(f)


@cache
def _build_validator(schema_path: Path) -> Any:
    """Load, meta-validate, and compile a JSON schema validator once per schema path."""
    schema_name = schema_path.name.removesuffix(".schema.json")
    schema = _load_schema(schema_name)
    validator_cls = jsonschema.validators.validator_for(schema)
    validator_cls.check_schema(schema)
    return validator_cls(schema)


def _get_validator(schema_name: str) -> Any:
    """Return a cached compiled validator for the named bridge schema."""
    schema_path = Path(_SCHEMA_DIR) / f"{schema_name}.schema.json"
    return _build_validator(schema_path)


def _validate_against_schema(record: dict, schema_name: str) -> None:
    """Validate a record against a named bridge-local schema."""
    if not _JSONSCHEMA_AVAILABLE:
        raise ImportError(
            "jsonschema is required for schema validation. "
            "Install with: pip install jsonschema"
        )
    validator = _get_validator(schema_name)
    validator.validate(record)


def validate_field_frame(record: dict) -> None:
    """Validate a field_contract.json record against bridge_field_frame.schema.json.

    Args:
        record: Dict loaded from field_contract.json.

    Raises:
        jsonschema.ValidationError: If validation fails.
        ImportError: If jsonschema is not installed.
        FileNotFoundError: If schema file not found.
    """
    _validate_against_schema(record, "bridge_field_frame")


def validate_signature_record(record: dict) -> None:
    """Validate one signatures.jsonl record against bridge_signature_stream schema.

    Args:
        record: Dict representing one JSONL line.

    Raises:
        jsonschema.ValidationError: If validation fails.
    """
    _validate_against_schema(record, "bridge_signature_stream")


def _is_safe_bundle_filename(fname: Any, bundle_dir: Path) -> bool:
    """Return True if fname is a plain filename that stays inside bundle_dir."""
    if not isinstance(fname, str) or not fname:
        return False
    if fname in (".", "..") or "/" in fname or "\\" in fname or ".." in fname:
        return False
    if Path(fname).name != fname:
        return False
    resolved_dir = bundle_dir.resolve()
    resolved_target = (bundle_dir / fname).resolve()
    return resolved_target.parent == resolved_dir


def _verify_manifest_integrity(manifest: dict, bundle_dir: Path) -> list[str]:
    """Verify manifest['files'] digests and manifest['bridge_run_sha256'].

    Returns a list of error strings (empty if all integrity checks pass).
    """
    errors: list[str] = []

    manifest_files = manifest.get("files")
    if not isinstance(manifest_files, dict):
        errors.append(
            f"Manifest 'files' must be a dict, got {type(manifest_files).__name__}"
        )
        return errors

    missing_required = [
        fname for fname in _REQUIRED_MANIFEST_FILES if fname not in manifest_files
    ]
    if missing_required:
        errors.append(
            f"Manifest 'files' missing required artifact entries: {missing_required}"
        )

    actual_file_hashes: dict[str, str] = {}
    all_files_hashed = True

    for fname, expected_digest in manifest_files.items():
        if not _is_safe_bundle_filename(fname, bundle_dir):
            errors.append(f"Unsafe filename in manifest 'files': {fname!r}")
            all_files_hashed = False
            continue

        fpath = bundle_dir / fname
        if not fpath.is_file():
            errors.append(f"Manifest listed file not found: {fname}")
            all_files_hashed = False
            continue

        actual_digest = compute_file_sha256(fpath)
        actual_file_hashes[fname] = actual_digest

        if not isinstance(expected_digest, str):
            errors.append(
                f"Invalid SHA-256 digest type for {fname}: "
                f"{type(expected_digest).__name__}"
            )
            continue

        if not hmac.compare_digest(actual_digest, expected_digest):
            errors.append(
                f"SHA-256 mismatch for {fname}: "
                f"expected {expected_digest}, got {actual_digest}"
            )

    expected_run_sha = manifest.get("bridge_run_sha256")
    if not isinstance(expected_run_sha, str):
        errors.append(
            f"Invalid bridge_run_sha256 type: {type(expected_run_sha).__name__}"
        )
    elif all_files_hashed:
        h = hashlib.sha256()
        for fname in sorted(actual_file_hashes.keys()):
            h.update(f"{fname}:{actual_file_hashes[fname]}".encode())
        actual_run_sha = h.hexdigest()
        if not hmac.compare_digest(actual_run_sha, expected_run_sha):
            errors.append(
                f"bridge_run_sha256 mismatch: "
                f"expected {expected_run_sha}, got {actual_run_sha}"
            )

    return errors


def validate_manifest(manifest_path: str | Path) -> dict:
    """Load and validate a manifest.json artifact bundle including SHA-256 digests.

    Checks required top-level keys, validates manifest['files'] entries and
    recomputes SHA-256 digests for all listed artifacts, and verifies
    bridge_run_sha256.

    Args:
        manifest_path: Path to manifest.json.

    Returns:
        Loaded manifest dict.

    Raises:
        ValueError: If required keys are missing or integrity checks fail.
        FileNotFoundError: If file not found.
    """
    manifest_path = Path(manifest_path)
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    with open(manifest_path, encoding="utf-8") as f:
        manifest = json.load(f)

    if not isinstance(manifest, dict):
        raise ValueError(
            f"Manifest must be a JSON object, got {type(manifest).__name__}"
        )

    required_keys = [
        "schema_version",
        "bridge_run_sha256",
        "input_sha256",
        "files",
        "bridge_git_sha",
    ]
    missing = [k for k in required_keys if k not in manifest]
    if missing:
        raise ValueError(
            f"Manifest missing required keys: {missing}\n"
            f"Available keys: {list(manifest.keys())}"
        )

    integrity_errors = _verify_manifest_integrity(manifest, manifest_path.parent)
    if integrity_errors:
        raise ValueError("; ".join(integrity_errors))

    return manifest


def validate_bundle_dir(output_dir: str | Path) -> dict:
    """Validate a complete bridge output artifact bundle directory.

    Checks:
    - All expected files exist
    - field_contract.json validates against bridge_field_frame schema
    - Every non-empty record in signatures.jsonl validates against
      bridge_signature_stream schema
    - summary.json parses as a valid JSON object
    - manifest.json has required keys and all file SHA-256 digests plus
      bridge_run_sha256 match

    Args:
        output_dir: Path to bridge run output directory.

    Returns:
        Dict with validation results.

    Raises:
        FileNotFoundError: If output_dir or required files are missing.
    """
    output_dir = Path(output_dir)
    results = {
        "valid": False,
        "errors": [],
        "warnings": [],
        "files_checked": [],
    }

    required_files = [
        "field_contract.json",
        "signatures.jsonl",
        "summary.json",
        "manifest.json",
    ]

    # Check files exist
    for fname in required_files:
        fpath = output_dir / fname
        if not fpath.exists():
            results["errors"].append(f"Missing required file: {fname}")
        else:
            results["files_checked"].append(fname)

    if results["errors"]:
        return results

    # Validate field_contract.json schema
    try:
        with open(output_dir / "field_contract.json", encoding="utf-8") as f:
            fc = json.load(f)
        validate_field_frame(fc)
    except _VALIDATION_ERRORS as e:
        results["errors"].append(f"field_contract.json validation failed: {e}")

    # Validate all records in signatures.jsonl
    try:
        if not _JSONSCHEMA_AVAILABLE:
            raise ImportError(
                "jsonschema is required for schema validation. "
                "Install with: pip install jsonschema"
            )
        sig_validator = _get_validator("bridge_signature_stream")
        with open(output_dir / "signatures.jsonl", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                stripped = line.strip()
                if stripped:
                    try:
                        rec = json.loads(stripped)
                        sig_validator.validate(rec)
                    except _VALIDATION_ERRORS as e:
                        raise ValueError(f"line {line_no}: {e}") from e
    except _VALIDATION_ERRORS as e:
        results["errors"].append(f"signatures.jsonl validation failed: {e}")

    # Validate summary.json is a valid JSON object
    try:
        with open(output_dir / "summary.json", encoding="utf-8") as f:
            summary = json.load(f)
        if not isinstance(summary, dict):
            raise ValueError(
                f"summary.json must be a JSON object, got {type(summary).__name__}"
            )
    except _VALIDATION_ERRORS as e:
        results["errors"].append(f"summary.json validation failed: {e}")

    # Validate manifest structure, file SHA-256 digests, and bridge_run_sha256
    try:
        validate_manifest(output_dir / "manifest.json")
    except _VALIDATION_ERRORS as e:
        results["errors"].append(f"manifest.json validation failed: {e}")

    results["valid"] = len(results["errors"]) == 0
    return results
