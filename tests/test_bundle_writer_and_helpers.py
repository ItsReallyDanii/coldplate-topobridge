"""Tests for shared io bundle_writer and consolidated provenance/schema helpers."""

import dataclasses
import hashlib
import json
import subprocess
from pathlib import Path
from unittest.mock import MagicMock, patch

import jsonschema
import numpy as np
import pytest
from _field_test_helpers import write_field_fixture

from topobridge.adapters import coldplate_field_loader, stage4_velocity_adapter
from topobridge.adapters.coldplate_field_loader import load_field_bundle
from topobridge.cli import cmd_run, cmd_stage4, make_parser
from topobridge.encode import field_to_signature
from topobridge.encode.field_to_signature import SignatureRecord, field_to_signatures
from topobridge.io import provenance, schema_validate
from topobridge.io.bundle_writer import (
    _SIGNATURES_CHUNK_SIZE,
    write_artifact_bundle,
    write_signatures_jsonl,
)
from topobridge.io.schema_validate import (
    validate_bundle_dir,
    validate_field_frame,
    validate_signature_record,
)


def _write_2d_field(tmp_path: Path, solid_all: bool = False) -> Path:
    ny, nx = 8, 8
    rng = np.random.RandomState(7)
    u = rng.randn(ny, nx).astype(np.float64)
    v = rng.randn(ny, nx).astype(np.float64)
    if solid_all:
        solid_mask = np.ones((ny, nx), dtype=np.uint8)
    else:
        solid_mask = np.zeros((ny, nx), dtype=np.uint8)
        solid_mask[0, :] = 1

    return write_field_fixture(
        tmp_path,
        u,
        v,
        solid_mask,
        stem="sample",
        source_repo="test_repo",
        source_stage="unit_test",
        source_artifact="sample.npz",
        source_commit="abc1234",
        preprocessing=[],
        field_frozen_at="2026-03-10T17:00:00Z",
    )


def _write_stage4_field(tmp_path: Path) -> tuple[Path, Path]:
    rng = np.random.RandomState(11)
    vx = rng.randn(6, 6, 6).astype(np.float64)
    vy = rng.randn(6, 6, 6).astype(np.float64)
    vz = np.ones((6, 6, 6), dtype=np.float64)
    vx[0, :, :] = 0.0
    vy[0, :, :] = 0.0
    vz[0, :, :] = 0.0

    vel_path = tmp_path / "velocity_field.npz"
    np.savez(str(vel_path), vx=vx, vy=vy, vz=vz)
    prov_path = tmp_path / "provenance.json"
    prov_path.write_text(
        json.dumps(
            {
                "git_sha": "deadbeef",
                "timestamp": "2026-03-10T17:00:00Z",
                "candidate_id": "cand_unit",
                "stage": "stage4_sim",
                "simulation": {"grid": {"voxel_size_mm": 0.5}},
            }
        ),
        encoding="utf-8",
    )
    return vel_path, prov_path


class TestBundleWriter:
    def test_write_artifact_bundle_produces_valid_bundle(self, tmp_path):
        npz_path = _write_2d_field(tmp_path)
        bundle = load_field_bundle(str(npz_path))
        encoder_output = field_to_signatures(bundle)

        out_dir = tmp_path / "out_bundle"
        manifest = write_artifact_bundle(out_dir, bundle, encoder_output)

        assert manifest["bridge_schema_id"] == "bridge_manifest"
        assert set(manifest["files"].keys()) == {
            "field_contract.json",
            "signatures.jsonl",
            "summary.json",
        }
        fc = json.loads((out_dir / "field_contract.json").read_text(encoding="utf-8"))
        assert fc["input_file"] == bundle.input_path
        assert fc["magnitude_stats"]["max"] > 0.0

        validation = validate_bundle_dir(out_dir)
        assert validation["valid"], validation["errors"]

    def test_write_artifact_bundle_all_solid_zero_mag_stats(self, tmp_path):
        npz_path = _write_2d_field(tmp_path, solid_all=True)
        bundle = load_field_bundle(str(npz_path))
        encoder_output = field_to_signatures(bundle)

        out_dir = tmp_path / "all_solid_bundle"
        write_artifact_bundle(out_dir, bundle, encoder_output, input_file=npz_path)

        fc = json.loads((out_dir / "field_contract.json").read_text(encoding="utf-8"))
        assert fc["magnitude_stats"] == {
            "mean": 0.0,
            "std": 0.0,
            "min": 0.0,
            "max": 0.0,
        }
        validation = validate_bundle_dir(out_dir)
        assert validation["valid"], validation["errors"]

    def test_cli_run_and_stage4_emit_valid_deterministic_bundles(
        self, tmp_path, capsys
    ):
        run_in = tmp_path / "run_in"
        run_in.mkdir(exist_ok=True)
        npz_path = _write_2d_field(run_in)
        parser = make_parser()

        run_out_1 = tmp_path / "run_out_1"
        run_out_2 = tmp_path / "run_out_2"
        rc1 = cmd_run(
            parser.parse_args(["run", str(npz_path), "--output", str(run_out_1)])
        )
        out_text = capsys.readouterr().out
        assert rc1 == 0
        assert "[bridge:run] Artifact bundle written to:" in out_text
        assert "[bridge:run] Run SHA256:" in out_text

        rc2 = cmd_run(
            parser.parse_args(["run", str(npz_path), "--output", str(run_out_2)])
        )
        assert rc2 == 0
        for fname in ("field_contract.json", "signatures.jsonl", "summary.json"):
            assert (run_out_1 / fname).read_bytes() == (run_out_2 / fname).read_bytes()
        m1 = json.loads((run_out_1 / "manifest.json").read_text(encoding="utf-8"))
        m2 = json.loads((run_out_2 / "manifest.json").read_text(encoding="utf-8"))
        assert m1["bridge_run_sha256"] == m2["bridge_run_sha256"]
        assert validate_bundle_dir(run_out_1)["valid"]

        s4_in = tmp_path / "s4_in"
        s4_in.mkdir()
        vel_path, prov_path = _write_stage4_field(s4_in)
        s4_out_1 = tmp_path / "s4_out_1"
        s4_out_2 = tmp_path / "s4_out_2"
        rc3 = cmd_stage4(
            parser.parse_args(
                ["stage4", str(vel_path), str(prov_path), "--output", str(s4_out_1)]
            )
        )
        s4_text = capsys.readouterr().out
        assert rc3 == 0
        assert "[bridge:stage4] Artifact bundle written to:" in s4_text
        assert "[bridge:stage4] Run SHA256:" in s4_text

        rc4 = cmd_stage4(
            parser.parse_args(
                ["stage4", str(vel_path), str(prov_path), "--output", str(s4_out_2)]
            )
        )
        assert rc4 == 0
        for fname in ("field_contract.json", "signatures.jsonl", "summary.json"):
            assert (s4_out_1 / fname).read_bytes() == (s4_out_2 / fname).read_bytes()
        sm1 = json.loads((s4_out_1 / "manifest.json").read_text(encoding="utf-8"))
        sm2 = json.loads((s4_out_2 / "manifest.json").read_text(encoding="utf-8"))
        assert sm1["bridge_run_sha256"] == sm2["bridge_run_sha256"]
        assert validate_bundle_dir(s4_out_1)["valid"]


class TestDirectJsonlSerialization:
    @pytest.mark.parametrize(
        "record",
        [
            pytest.param(
                SignatureRecord(
                    schema_version="1.0.0",
                    bridge_schema_id="bridge_signature_stream",
                    record_id="0123456789abcdef",
                    i=12,
                    j=34,
                    is_solid=False,
                    is_low_signal=False,
                    theta_bridge=1.2345678901234567,
                    magnitude=2.5,
                    scalar=9.87654321,
                ),
                id="standard",
            ),
            pytest.param(
                SignatureRecord(
                    schema_version="1.0.0",
                    bridge_schema_id="bridge_signature_stream",
                    record_id="abcdef0123456789",
                    i=0,
                    j=0,
                    is_solid=True,
                    is_low_signal=True,
                    theta_bridge=None,
                    magnitude=0.0,
                    scalar=None,
                ),
                id="none_fields",
            ),
            pytest.param(
                SignatureRecord(
                    schema_version="1.0.0",
                    bridge_schema_id="bridge_signature_stream",
                    record_id="negzero000000000",
                    i=1,
                    j=2,
                    is_solid=False,
                    is_low_signal=False,
                    theta_bridge=-0.0,
                    magnitude=-0.0,
                    scalar=-0.0,
                ),
                id="negative_zero",
            ),
            pytest.param(
                SignatureRecord(
                    schema_version="1.0.0",
                    bridge_schema_id="bridge_signature_stream",
                    record_id="scinot0000000000",
                    i=3,
                    j=4,
                    is_solid=False,
                    is_low_signal=False,
                    theta_bridge=1.23456789e25,
                    magnitude=1e-12,
                    scalar=-3.5e-8,
                ),
                id="scientific_notation",
            ),
            pytest.param(
                SignatureRecord(
                    schema_version='1.0"0\\',
                    bridge_schema_id='bridge_"quote"\\stream',
                    record_id='ab"cd\\ef\n\t\x00',
                    i=5,
                    j=6,
                    is_solid=False,
                    is_low_signal=False,
                    theta_bridge=0.25,
                    magnitude=1.0,
                    scalar=None,
                ),
                id="quotes_backslashes_controls",
            ),
            pytest.param(
                SignatureRecord(
                    schema_version="1.0.0",
                    bridge_schema_id="bridge_signature_stream",
                    record_id="café-λ-🚀",
                    i=7,
                    j=8,
                    is_solid=False,
                    is_low_signal=False,
                    theta_bridge=0.5,
                    magnitude=1.5,
                    scalar=2.5,
                ),
                id="unicode",
            ),
            pytest.param(
                SignatureRecord(
                    schema_version="1.0.0",
                    bridge_schema_id="bridge_signature_stream",
                    record_id="nan_inf_record",
                    i=9,
                    j=10,
                    is_solid=False,
                    is_low_signal=False,
                    theta_bridge=float("inf"),
                    magnitude=float("nan"),
                    scalar=float("-inf"),
                ),
                id="nan_and_inf",
            ),
            pytest.param(
                SignatureRecord(
                    schema_version="1.0.0",
                    bridge_schema_id="bridge_signature_stream",
                    record_id="bool_in_numeric",
                    i=True,  # type: ignore[arg-type]
                    j=False,  # type: ignore[arg-type]
                    is_solid=False,
                    is_low_signal=True,
                    theta_bridge=True,  # type: ignore[arg-type]
                    magnitude=False,  # type: ignore[arg-type]
                    scalar=True,  # type: ignore[arg-type]
                ),
                id="bool_in_numeric_fields",
            ),
            pytest.param(
                SignatureRecord(
                    schema_version="1.0.0",
                    bridge_schema_id="bridge_signature_stream",
                    record_id="int_in_float_fields",
                    i=2,
                    j=3,
                    is_solid=False,
                    is_low_signal=False,
                    theta_bridge=0,
                    magnitude=1,
                    scalar=-5,
                ),
                id="int_in_float_fields",
            ),
        ],
    )
    def test_to_json_line_matches_json_dumps_byte_for_byte(self, record):
        expected = json.dumps(record.to_dict(), sort_keys=True)
        actual = record.to_json_line()
        assert actual == expected
        assert actual.encode("utf-8") == expected.encode("utf-8")

    def test_to_dict_avoids_dataclasses_asdict(self, monkeypatch):
        assert not hasattr(field_to_signature, "asdict")

        def _forbid_asdict(*_args, **_kwargs):
            raise AssertionError("dataclasses.asdict should not be called")

        monkeypatch.setattr(dataclasses, "asdict", _forbid_asdict)

        record = SignatureRecord(
            schema_version="1.0.0",
            bridge_schema_id="bridge_signature_stream",
            record_id="0123456789abcdef",
            i=1,
            j=2,
            is_solid=False,
            is_low_signal=True,
            theta_bridge=None,
            magnitude=0.125,
            scalar=3.5,
        )
        as_dict = record.to_dict()
        assert list(as_dict.keys()) == sorted(as_dict.keys())
        assert as_dict == {
            "bridge_schema_id": "bridge_signature_stream",
            "i": 1,
            "is_low_signal": True,
            "is_solid": False,
            "j": 2,
            "magnitude": 0.125,
            "record_id": "0123456789abcdef",
            "scalar": 3.5,
            "schema_version": "1.0.0",
            "theta_bridge": None,
        }

    def test_write_signatures_jsonl_chunk_boundaries_and_empty(self, tmp_path):
        empty_path = tmp_path / "empty.jsonl"
        write_signatures_jsonl(empty_path, [])
        assert empty_path.read_bytes() == b""

        sample_records = [
            SignatureRecord(
                schema_version="1.0.0",
                bridge_schema_id="bridge_signature_stream",
                record_id=f"rec_{idx:012d}",
                i=idx // 3,
                j=idx % 3,
                is_solid=(idx % 4 == 0),
                is_low_signal=(idx % 5 == 0),
                theta_bridge=None if idx % 4 == 0 else float(idx) * 0.1,
                magnitude=float(idx) * 0.25,
                scalar=None if idx % 2 == 0 else -0.0,
            )
            for idx in range(7)
        ]
        expected_bytes = "".join(
            json.dumps(rec.to_dict(), sort_keys=True) + "\n" for rec in sample_records
        ).encode("utf-8")

        for chunk_size in (1, 2, 7, 16):
            out_path = tmp_path / f"chunk_{chunk_size}.jsonl"
            write_signatures_jsonl(out_path, sample_records, chunk_size=chunk_size)
            assert out_path.read_bytes() == expected_bytes

        with pytest.raises(ValueError, match="chunk_size must be positive"):
            write_signatures_jsonl(tmp_path / "bad.jsonl", sample_records, chunk_size=0)

    def test_write_artifact_bundle_multi_chunk_sha256_parity(self, tmp_path):
        ny, nx = 70, 70  # 4,900 pixels > 4,096 chunk size
        assert ny * nx > _SIGNATURES_CHUNK_SIZE
        rng = np.random.default_rng(123)
        u = rng.standard_normal((ny, nx)).astype(np.float64)
        v = rng.standard_normal((ny, nx)).astype(np.float64)
        solid_mask = np.zeros((ny, nx), dtype=np.uint8)
        solid_mask[:2, :] = 1
        scalar = rng.standard_normal((ny, nx)).astype(np.float64)

        npz_path = tmp_path / "multi_chunk.npz"
        np.savez(str(npz_path), u=u, v=v, solid_mask=solid_mask, scalar=scalar)
        (tmp_path / "multi_chunk.meta.json").write_text(
            json.dumps(
                {
                    "schema_version": "1.0.0",
                    "source_repo": "test_repo",
                    "source_stage": "unit_test",
                    "source_artifact": "multi_chunk.npz",
                    "source_commit": "abc1234",
                    "preprocessing": [],
                    "grid_nx": nx,
                    "grid_ny": ny,
                    "grid_dx": None,
                    "grid_dy": None,
                    "field_frozen_at": "2026-03-10T17:00:00Z",
                }
            ),
            encoding="utf-8",
        )

        bundle = load_field_bundle(str(npz_path))
        encoder_output = field_to_signatures(bundle)

        out_dir = tmp_path / "multi_chunk_bundle"
        manifest = write_artifact_bundle(out_dir, bundle, encoder_output)

        actual_bytes = (out_dir / "signatures.jsonl").read_bytes()
        expected_bytes = "".join(
            json.dumps(rec.to_dict(), sort_keys=True) + "\n"
            for rec in encoder_output.records
        ).encode("utf-8")

        assert actual_bytes == expected_bytes
        expected_sha = hashlib.sha256(expected_bytes).hexdigest()
        assert manifest["files"]["signatures.jsonl"] == expected_sha
        validation = validate_bundle_dir(out_dir)
        assert validation["valid"], validation["errors"]


class TestConsolidatedHelpers:
    def test_compute_bridge_run_sha256_is_order_independent_and_canonical(self):
        hashes_a = {
            "summary.json": "3" * 64,
            "field_contract.json": "1" * 64,
            "signatures.jsonl": "2" * 64,
        }
        hashes_b = {
            "field_contract.json": "1" * 64,
            "signatures.jsonl": "2" * 64,
            "summary.json": "3" * 64,
        }
        hashes_c = {
            "signatures.jsonl": "2" * 64,
            "summary.json": "3" * 64,
            "field_contract.json": "1" * 64,
        }

        expected_h = hashlib.sha256()
        for fname in ("field_contract.json", "signatures.jsonl", "summary.json"):
            expected_h.update(f"{fname}:{hashes_a[fname]}".encode())
        expected = expected_h.hexdigest()

        assert provenance.compute_bridge_run_sha256(hashes_a) == expected
        assert provenance.compute_bridge_run_sha256(hashes_b) == expected
        assert provenance.compute_bridge_run_sha256(hashes_c) == expected
        assert provenance.compute_bridge_run_sha256({}) == hashlib.sha256().hexdigest()

    def test_adapters_do_not_define_duplicate_sha256_file(self):
        assert not hasattr(coldplate_field_loader, "_sha256_file")
        assert not hasattr(stage4_velocity_adapter, "_sha256_file")

    def test_provenance_git_helpers_handle_success_and_failure(self):
        ok_sha = MagicMock(returncode=0, stdout="abc123\n")
        with patch.object(provenance.subprocess, "run", return_value=ok_sha):
            assert provenance.get_bridge_git_sha() == "abc123"

        ok_clean = MagicMock(returncode=0, stdout="\n")
        with patch.object(provenance.subprocess, "run", return_value=ok_clean):
            assert provenance.get_bridge_git_status() == "clean"

        ok_dirty = MagicMock(returncode=0, stdout=" M src/topobridge/cli.py\n")
        with patch.object(provenance.subprocess, "run", return_value=ok_dirty):
            assert provenance.get_bridge_git_status() == "dirty"

        fail = MagicMock(returncode=128, stdout="")
        with patch.object(provenance.subprocess, "run", return_value=fail):
            assert provenance.get_bridge_git_sha() is None
            assert provenance.get_bridge_git_status() is None

        with patch.object(
            provenance.subprocess,
            "run",
            side_effect=subprocess.TimeoutExpired("git", 5),
        ):
            assert provenance.get_bridge_git_sha() is None
            assert provenance.get_bridge_git_status() is None

    def test_schema_validate_raises_expected_errors(self, monkeypatch, tmp_path):
        with pytest.raises(jsonschema.ValidationError):
            validate_field_frame({"invalid": True})
        with pytest.raises(jsonschema.ValidationError):
            validate_signature_record({"invalid": True})

        monkeypatch.setattr(schema_validate, "_SCHEMA_DIR", tmp_path)
        with pytest.raises(FileNotFoundError):
            validate_field_frame({})
        with pytest.raises(FileNotFoundError):
            validate_signature_record({})

        monkeypatch.setattr(schema_validate, "_JSONSCHEMA_AVAILABLE", False)
        with pytest.raises(ImportError, match="jsonschema is required"):
            validate_field_frame({})
        with pytest.raises(ImportError, match="jsonschema is required"):
            validate_signature_record({})
