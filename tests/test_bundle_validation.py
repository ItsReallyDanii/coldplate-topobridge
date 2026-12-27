"""Regression tests for bundle integrity and full stream validation.

Covers:
- SHA-256 verification of all manifest-listed artifacts and bridge_run_sha256
- Full-stream validation of signatures.jsonl beyond line 3
- Parsing and JSON-object validation of summary.json
- Edge cases in manifest["files"] (non-dict, missing required entries, path traversal)
- CLI `python -m topobridge.cli validate` exit codes on valid and tampered bundles
"""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from topobridge.cli import cmd_run, make_parser
from topobridge.io.provenance import compute_file_sha256
from topobridge.io.schema_validate import validate_bundle_dir, validate_manifest


def _generate_valid_bundle(tmp_path: Path, ny: int = 4, nx: int = 4) -> Path:
    """Create a synthetic .npz + .meta.json and run `topobridge run` for a bundle."""
    u = np.ones((ny, nx), dtype=np.float64)
    v = np.zeros((ny, nx), dtype=np.float64)
    solid_mask = np.zeros((ny, nx), dtype=np.uint8)

    npz_path = tmp_path / "synthetic_field.npz"
    np.savez(str(npz_path), u=u, v=v, solid_mask=solid_mask)

    meta = {
        "schema_version": "1.0.0",
        "source_repo": "test_repo",
        "source_stage": "stage1_test",
        "source_artifact": "synthetic_field.npz",
        "source_commit": None,
        "preprocessing": [],
        "grid_nx": nx,
        "grid_ny": ny,
        "grid_dx": None,
        "grid_dy": None,
        "field_frozen_at": "2026-03-10T17:00:00Z",
    }
    meta_path = tmp_path / "synthetic_field.meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")

    bundle_dir = tmp_path / "bundle"
    parser = make_parser()
    args = parser.parse_args(["run", str(npz_path), "--output", str(bundle_dir)])
    rc = cmd_run(args)
    assert rc == 0, "cmd_run failed to generate baseline bundle"
    return bundle_dir


def _recompute_manifest_hashes(bundle_dir: Path) -> None:
    """Recompute manifest['files'] digests and bridge_run_sha256 for test isolation."""
    manifest_path = bundle_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    new_files = {}
    for fname in manifest["files"]:
        new_files[fname] = compute_file_sha256(bundle_dir / fname)
    h = hashlib.sha256()
    for fname in sorted(new_files.keys()):
        h.update(f"{fname}:{new_files[fname]}".encode())
    manifest["files"] = new_files
    manifest["bridge_run_sha256"] = h.hexdigest()
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )


def _run_cli_validate(target: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "topobridge.cli", "validate", str(target)],
        capture_output=True,
        text=True,
        check=False,
    )


class TestValidBundlePasses:
    def test_untouched_bundle_passes_api_and_cli(self, tmp_path):
        bundle_dir = _generate_valid_bundle(tmp_path)

        # Direct API checks
        manifest = validate_manifest(bundle_dir / "manifest.json")
        assert isinstance(manifest, dict)
        results = validate_bundle_dir(bundle_dir)
        assert results["valid"], (
            f"Expected valid bundle, got errors: {results['errors']}"
        )

        # CLI checks (both directory and manifest.json path)
        proc_dir = _run_cli_validate(bundle_dir)
        assert proc_dir.returncode == 0, proc_dir.stderr
        assert "PASS" in proc_dir.stdout

        proc_manifest = _run_cli_validate(bundle_dir / "manifest.json")
        assert proc_manifest.returncode == 0, proc_manifest.stderr
        assert "PASS" in proc_manifest.stdout


class TestManifestIntegrityVerification:
    def test_tampered_summary_json_fails(self, tmp_path):
        bundle_dir = _generate_valid_bundle(tmp_path)
        summary_path = bundle_dir / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["tampered_canary"] = True
        summary_path.write_text(
            json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
        )

        results = validate_bundle_dir(bundle_dir)
        assert not results["valid"]
        assert any(
            "summary.json" in err and "SHA-256" in err for err in results["errors"]
        )

        with pytest.raises(ValueError, match=r"SHA-256 mismatch for summary\.json"):
            validate_manifest(bundle_dir / "manifest.json")

        proc = _run_cli_validate(bundle_dir)
        assert proc.returncode != 0
        assert "FAIL" in proc.stderr

    def test_mismatched_file_hash_in_manifest_fails(self, tmp_path):
        bundle_dir = _generate_valid_bundle(tmp_path)
        manifest_path = bundle_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["files"]["field_contract.json"] = "0" * 64
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
        )

        results = validate_bundle_dir(bundle_dir)
        assert not results["valid"]
        assert any("field_contract.json" in err for err in results["errors"])

    def test_mismatched_bridge_run_sha256_fails(self, tmp_path):
        bundle_dir = _generate_valid_bundle(tmp_path)
        manifest_path = bundle_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["bridge_run_sha256"] = "f" * 64
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
        )

        results = validate_bundle_dir(bundle_dir)
        assert not results["valid"]
        assert any("bridge_run_sha256 mismatch" in err for err in results["errors"])

        proc = _run_cli_validate(bundle_dir)
        assert proc.returncode != 0

    def test_tampered_file_with_updated_file_hash_but_stale_run_sha_fails(
        self, tmp_path
    ):
        bundle_dir = _generate_valid_bundle(tmp_path)
        summary_path = bundle_dir / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["tampered"] = 1
        summary_path.write_text(
            json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
        )

        manifest_path = bundle_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["files"]["summary.json"] = compute_file_sha256(summary_path)
        # Intentionally leave bridge_run_sha256 unchanged
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
        )

        results = validate_bundle_dir(bundle_dir)
        assert not results["valid"]
        assert any("bridge_run_sha256 mismatch" in err for err in results["errors"])

    @pytest.mark.parametrize(
        "bad_files", [["field_contract.json"], None, "not-a-dict", 42]
    )
    def test_non_dict_manifest_files_rejected(self, tmp_path, bad_files):
        bundle_dir = _generate_valid_bundle(tmp_path)
        manifest_path = bundle_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["files"] = bad_files
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

        results = validate_bundle_dir(bundle_dir)
        assert not results["valid"]
        assert any("must be a dict" in err for err in results["errors"])

    @pytest.mark.parametrize(
        "omitted_file",
        ["field_contract.json", "signatures.jsonl", "summary.json"],
    )
    def test_missing_required_artifact_in_manifest_files_rejected(
        self, tmp_path, omitted_file
    ):
        bundle_dir = _generate_valid_bundle(tmp_path)
        manifest_path = bundle_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        del manifest["files"][omitted_file]
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

        results = validate_bundle_dir(bundle_dir)
        assert not results["valid"]
        assert any(
            "missing required artifact entries" in err for err in results["errors"]
        )

    @pytest.mark.parametrize(
        "unsafe_name",
        ["../outside.txt", "subdir/file.json", "subdir\\file.json", "..", "."],
    )
    def test_path_traversal_in_manifest_files_rejected(self, tmp_path, unsafe_name):
        bundle_dir = _generate_valid_bundle(tmp_path)
        outside_file = tmp_path / "outside.txt"
        outside_file.write_text("secret", encoding="utf-8")

        manifest_path = bundle_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["files"][unsafe_name] = compute_file_sha256(outside_file)
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

        results = validate_bundle_dir(bundle_dir)
        assert not results["valid"]
        assert any("Unsafe filename" in err for err in results["errors"])

    def test_symlink_escaping_bundle_dir_rejected(self, tmp_path):
        bundle_dir = _generate_valid_bundle(tmp_path)
        outside_file = tmp_path / "outside.txt"
        outside_file.write_text("secret", encoding="utf-8")
        link_path = bundle_dir / "escape.txt"
        link_path.symlink_to(outside_file)

        manifest_path = bundle_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["files"]["escape.txt"] = compute_file_sha256(outside_file)
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

        results = validate_bundle_dir(bundle_dir)
        assert not results["valid"]
        assert any("Unsafe filename" in err for err in results["errors"])


class TestFullStreamAndSummaryValidation:
    def test_invalid_record_after_line_3_fails_even_with_matching_hashes(
        self, tmp_path
    ):
        bundle_dir = _generate_valid_bundle(tmp_path, ny=4, nx=4)
        sig_path = bundle_dir / "signatures.jsonl"
        with sig_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"invalid": "canary_record"}) + "\n")
        # Update manifest hashes so failure comes from full signatures.jsonl validation
        _recompute_manifest_hashes(bundle_dir)

        results = validate_bundle_dir(bundle_dir)
        assert not results["valid"]
        assert any(
            "signatures.jsonl validation failed" in err for err in results["errors"]
        )

        proc = _run_cli_validate(bundle_dir)
        assert proc.returncode != 0
        assert "FAIL" in proc.stderr

    def test_malformed_json_after_line_3_fails(self, tmp_path):
        bundle_dir = _generate_valid_bundle(tmp_path, ny=4, nx=4)
        sig_path = bundle_dir / "signatures.jsonl"
        with sig_path.open("a", encoding="utf-8") as f:
            f.write("{not valid json\n")
        _recompute_manifest_hashes(bundle_dir)

        results = validate_bundle_dir(bundle_dir)
        assert not results["valid"]
        assert any(
            "signatures.jsonl validation failed" in err for err in results["errors"]
        )

    def test_summary_json_invalid_syntax_fails_even_with_matching_hashes(
        self, tmp_path
    ):
        bundle_dir = _generate_valid_bundle(tmp_path)
        (bundle_dir / "summary.json").write_text("{broken json", encoding="utf-8")
        _recompute_manifest_hashes(bundle_dir)

        results = validate_bundle_dir(bundle_dir)
        assert not results["valid"]
        assert any("summary.json validation failed" in err for err in results["errors"])

    def test_summary_json_non_object_fails_even_with_matching_hashes(self, tmp_path):
        bundle_dir = _generate_valid_bundle(tmp_path)
        (bundle_dir / "summary.json").write_text("[1, 2, 3]", encoding="utf-8")
        _recompute_manifest_hashes(bundle_dir)

        results = validate_bundle_dir(bundle_dir)
        assert not results["valid"]
        assert any(
            "summary.json must be a JSON object" in err for err in results["errors"]
        )

    def test_combined_tamper_proof_cli_exits_nonzero(self, tmp_path):
        """End-to-end proof: tamper summary.json and append invalid 4th+ JSONL line."""
        bundle_dir = _generate_valid_bundle(tmp_path, ny=2, nx=2)

        # Tamper summary.json
        s = json.loads((bundle_dir / "summary.json").read_text(encoding="utf-8"))
        s["tampered_canary"] = True
        (bundle_dir / "summary.json").write_text(
            json.dumps(s, indent=2, sort_keys=True), encoding="utf-8"
        )

        # Append invalid record after line 3
        with (bundle_dir / "signatures.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"invalid": "canary_record"}) + "\n")

        results = validate_bundle_dir(bundle_dir)
        assert not results["valid"]
        assert any(
            "signatures.jsonl validation failed" in err for err in results["errors"]
        )
        assert any(
            "manifest.json validation failed" in err for err in results["errors"]
        )

        proc = _run_cli_validate(bundle_dir)
        assert proc.returncode != 0
        assert "FAIL" in proc.stderr
