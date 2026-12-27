"""Tests for shared io bundle_writer and consolidated provenance/schema helpers."""

import json
import subprocess
from pathlib import Path
from unittest.mock import MagicMock, patch

import jsonschema
import numpy as np
import pytest

from topobridge.adapters import coldplate_field_loader, stage4_velocity_adapter
from topobridge.adapters.coldplate_field_loader import load_field_bundle
from topobridge.cli import cmd_run, cmd_stage4, make_parser
from topobridge.encode.field_to_signature import field_to_signatures
from topobridge.io import provenance, schema_validate
from topobridge.io.bundle_writer import write_artifact_bundle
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

    npz_path = tmp_path / "sample.npz"
    np.savez(str(npz_path), u=u, v=v, solid_mask=solid_mask)
    meta_path = tmp_path / "sample.meta.json"
    meta_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0.0",
                "source_repo": "test_repo",
                "source_stage": "unit_test",
                "source_artifact": "sample.npz",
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
    return npz_path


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


class TestConsolidatedHelpers:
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
