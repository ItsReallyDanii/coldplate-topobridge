"""Parity and regression tests for scripts/slice_sweep.py."""

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from topobridge.adapters import stage4_velocity_adapter
from topobridge.adapters.stage4_velocity_adapter import (
    Stage4SliceConfig,
    load_stage4_field_bundle,
)
from topobridge.encode.field_to_signature import field_to_signatures

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPT_PATH = _REPO_ROOT / "scripts" / "slice_sweep.py"


def _load_slice_sweep_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("slice_sweep_script", _SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_synthetic_stage4_volume(
    tmp_path: Path, shape: tuple[int, int, int] = (12, 10, 8)
) -> tuple[Path, Path]:
    rng = np.random.default_rng(12345)
    vx = rng.normal(0.0, 0.25, size=shape).astype(np.float64)
    vy = rng.normal(0.0, 0.25, size=shape).astype(np.float64)
    vz = np.full(shape, 1.0, dtype=np.float64)

    # Inject a deterministic solid block so n_solid > 0 on every slice.
    vx[:2, :2, :] = 0.0
    vy[:2, :2, :] = 0.0
    vz[:2, :2, :] = 0.0

    vel_path = tmp_path / "velocity_field.npz"
    prov_path = tmp_path / "provenance.json"
    np.savez(vel_path, vx=vx, vy=vy, vz=vz)
    prov_path.write_text(
        json.dumps(
            {
                "candidate_id": "synthetic_test_candidate",
                "stage": "stage4_sim",
                "git_sha": "0123456789abcdef",
                "timestamp": "2026-01-01T00:00:00Z",
                "simulation": {"grid": {"voxel_size_mm": 0.1}},
            }
        ),
        encoding="utf-8",
    )
    return vel_path, prov_path


def _reference_run_sweep(
    slice_sweep: ModuleType, vel_path: Path, prov_path: Path, slices: list[int]
) -> dict[int, dict[str, object]]:
    expected: dict[int, dict[str, object]] = {}
    for sidx in slices:
        cfg = Stage4SliceConfig(
            velocity_field_path=str(vel_path),
            provenance_path=str(prov_path),
            slice_axis="z",
            slice_index=sidx,
            solid_threshold_fraction=slice_sweep.SOLID_THRESHOLD,
            include_axial_as_scalar=True,
        )
        bundle = load_stage4_field_bundle(cfg)
        output = field_to_signatures(bundle, include_records=True)
        expected[sidx] = slice_sweep.extract_metrics(output.summary)
    return expected


class TestSliceSweep:
    """Verify metric parity, edge cases, and single-load / no-record behavior."""

    def test_exact_metric_parity_with_reference_bundle_loop(self, tmp_path: Path):
        slice_sweep = _load_slice_sweep_module()
        vel_path, prov_path = _write_synthetic_stage4_volume(tmp_path)
        slices = [1, 3, 5, 7]

        actual = slice_sweep.run_sweep("syn_parity", vel_path, prov_path, slices)
        expected = _reference_run_sweep(slice_sweep, vel_path, prov_path, slices)

        assert actual == expected
        assert list(actual.keys()) == slices

    def test_empty_slices_returns_empty_without_loading_volume(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        slice_sweep = _load_slice_sweep_module()
        vel_path, prov_path = _write_synthetic_stage4_volume(tmp_path)

        called = False

        def _fail_if_called(*args, **kwargs):
            nonlocal called
            called = True
            raise AssertionError("load_stage4_field_stack should not be called")

        monkeypatch.setattr(slice_sweep, "load_stage4_field_stack", _fail_if_called)

        result = slice_sweep.run_sweep("empty_case", vel_path, prov_path, [])

        assert result == {}
        assert called is False

    def test_unsorted_and_duplicate_slices_preserve_caller_order(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ):
        slice_sweep = _load_slice_sweep_module()
        vel_path, prov_path = _write_synthetic_stage4_volume(tmp_path)
        slices = [6, 2, 6, 4]

        actual = slice_sweep.run_sweep("order_case", vel_path, prov_path, slices)
        captured = capsys.readouterr().out
        expected = _reference_run_sweep(slice_sweep, vel_path, prov_path, slices)

        assert actual == expected
        assert list(actual.keys()) == [6, 2, 4]

        printed_slice_lines = [
            line.strip() for line in captured.splitlines() if "z=" in line
        ]
        assert [line.split(":", 1)[0] for line in printed_slice_lines] == [
            "z= 6",
            "z= 2",
            "z= 6",
            "z= 4",
        ]

    def test_loads_volume_once_and_skips_signature_records(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        slice_sweep = _load_slice_sweep_module()
        vel_path, prov_path = _write_synthetic_stage4_volume(tmp_path)
        slices = [1, 2, 4, 6]

        volume_loads = 0
        orig_load_bundles = stage4_velocity_adapter._load_stage4_field_bundles

        def _counting_load_bundles(*args, **kwargs):
            nonlocal volume_loads
            volume_loads += 1
            return orig_load_bundles(*args, **kwargs)

        include_records_flags: list[bool] = []
        orig_encode = slice_sweep.field_to_signatures

        def _spying_encode(bundle, *args, **kwargs):
            include_records_flags.append(kwargs.get("include_records", True))
            return orig_encode(bundle, *args, **kwargs)

        monkeypatch.setattr(
            stage4_velocity_adapter,
            "_load_stage4_field_bundles",
            _counting_load_bundles,
        )
        monkeypatch.setattr(slice_sweep, "field_to_signatures", _spying_encode)

        actual = slice_sweep.run_sweep("perf_case", vel_path, prov_path, slices)

        assert list(actual.keys()) == slices
        assert volume_loads == 1
        assert include_records_flags == [False] * len(slices)
