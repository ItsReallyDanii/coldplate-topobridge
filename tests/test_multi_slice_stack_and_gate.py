"""Tests for multi-slice stack aggregation, primary physical selection, LOFO benchmark
harness, Navier-Stokes CHT promotion gate, and CLI subcommands.
"""

from __future__ import annotations

import gc
import json
import subprocess
import sys
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from _field_test_helpers import write_field_fixture

from topobridge.adapters import stage4_velocity_adapter
from topobridge.adapters.coldplate_field_loader import load_field_bundle
from topobridge.adapters.stage4_velocity_adapter import (
    Stage4SliceConfig,
    load_stage4_field_bundle,
    load_stage4_field_stack,
    resolve_axial_slice_indices,
)
from topobridge.encode.field_to_signature import (
    EncoderOutput,
    encode_field_stack,
    field_to_signatures,
)
from topobridge.ranking import (
    ALIASING_FLOW_ANGLE_FEATURE,
    BASELINE_3F_PLUS_D_H_FEATURES,
    BASELINE_3F_PLUS_PE_WALL_FEATURES,
    COMBINED_FEATURES,
    PRIMARY_FEATURES,
    TOPOBRIDGE_STACK_FEATURES,
    WETTED_AREA_ONLY_FEATURES,
    WITHIN_FAMILY_FEATURE_PRESETS,
    SingleSliceRankingBlockedError,
    StandaloneTopoBridgeBlockedError,
    evaluate_lofo_model,
    evaluate_promotion_gate,
    fit_predict_ridge,
    resolve_feature_preset,
    run_lofo_benchmark,
    select_candidates,
    should_encode_topobridge_stack,
    spearman_rho,
    verify_gate_artifact,
)
from topobridge.ranking.lofo_benchmark import _average_ranks

REPO_ROOT = Path(__file__).resolve().parent.parent

_SLICE_META: dict[str, Any] = {
    "source_repo": "test_stack",
    "source_stage": "synthetic",
    "source_commit": "deadbeef",
    "preprocessing": ["synthetic_slice"],
    "grid_dx": 0.1,
    "grid_dy": 0.1,
    "field_frozen_at": "2026-03-10T17:00:00Z",
}


def _make_synthetic_lofo_dataset(
    *,
    tb_helpful: bool = True,
    high_tpms_snr: bool = True,
    include_tb: bool = True,
) -> list[dict[str, Any]]:
    """Build a deterministic 4-family x 4-candidate = 16-candidate dataset.

    When `tb_helpful=True`, hotspot_temp_k depends on wetted_area_cm2, porosity,
    log10_r_h, AND a genuine physical multi-slice flow mixing term captured by
    `tb_stack_theta_std_mean` and `tb_stack_grad_mean` that differentiates
    candidates with nearly equal wetted area inside each family.
    """
    families = [
        ("straight_channel", False, 0.0),
        ("pin_fin", False, 1.0),
        ("diamond_tpms", True, 2.0),
        ("gyroid_tpms", True, 3.0),
    ]
    rows: list[dict[str, Any]] = []
    for fam_name, is_tpms, fam_offset in families:
        # 4 candidates per family: c2 looks best on geometry/hydraulics alone
        # (highest wetted_area, highest porosity, lowest log10_r_h), while c1 has
        # strong multi-slice flow mixing that lowers hotspot temp when tb_helpful=True.
        configs = [
            (17.5 + fam_offset * 2.5, 0.46, -0.35, 0.30, 0.15, 0.04),
            (18.0 + fam_offset * 2.5, 0.50, -0.42, 1.85, 0.95, 0.35),
            (18.8 + fam_offset * 2.5, 0.58, -0.52, 0.25, 0.12, 0.03),
            (18.2 + fam_offset * 2.5, 0.52, -0.45, 0.90, 0.45, 0.14),
        ]
        for idx, (area, por, log_rh, tb_theta, tb_grad, tb_trans) in enumerate(configs):
            # Base thermal physics: higher wetted area -> lower hotspot temperature
            base_temp = 135.0 - 2.2 * area - 4.0 * por + 3.0 * log_rh
            if tb_helpful:
                # Strong mixing lowers hotspot temp by ~8 K
                hotspot_temp = (
                    base_temp - 5.5 * tb_theta - 3.5 * tb_grad - 2.0 * tb_trans
                )
            else:
                # Purely geometric temperature (TopoBridge adds pure noise)
                hotspot_temp = base_temp + (0.2 if idx % 2 == 0 else -0.2)

            row: dict[str, Any] = {
                "candidate_id": f"{fam_name}_c{idx}",
                "family": fam_name,
                "is_tpms": is_tpms,
                "wetted_area_cm2": area,
                "porosity": por,
                "log10_r_h": log_rh,
                "hotspot_temp_k": float(hotspot_temp),
            }
            if include_tb:
                row["tb_stack_theta_std_mean"] = tb_theta
                row["tb_stack_grad_mean"] = tb_grad
                row["tb_stack_trans_ratio_mean"] = tb_trans
                noise_scale = 0.05 if high_tpms_snr else 0.85
                row["slice_metrics"] = [
                    {
                        "slice_index": s,
                        "theta_std": tb_theta + noise_scale * ((s - 2) * 0.5),
                        "grad_mean": tb_grad + noise_scale * ((s - 2) * 0.3),
                    }
                    for s in range(5)
                ]
            rows.append(row)
    return rows


class TestMultiSliceStackAggregation:
    def test_stack_encoder_is_deterministic_and_order_invariant(self, tmp_path):
        ny, nx = 16, 16
        y_idx, x_idx = np.mgrid[:ny, :nx]
        bundles = []
        for k in range(3):
            cx, cy = nx / 2 + k - 1, ny / 2
            dx = (x_idx - cx).astype(np.float64)
            dy = (y_idx - cy).astype(np.float64)
            mag = np.sqrt(dx**2 + dy**2) + 1e-8
            u = -dy / mag
            v = dx / mag
            solid = np.zeros((ny, nx), dtype=np.uint8)
            scalar = np.full((ny, nx), 10.0, dtype=np.float64)
            p = write_field_fixture(
                tmp_path, u, v, solid, stem=f"slice_{k}", scalar=scalar, **_SLICE_META
            )
            bundles.append(load_field_bundle(str(p)))

        out1 = encode_field_stack(bundles, slice_indices=[10, 20, 30], slice_axis="z")
        # Pass in reversed order — output and SHA must be identical
        out2 = encode_field_stack(
            list(reversed(bundles)), slice_indices=[30, 20, 10], slice_axis="z"
        )

        assert out1.stack_sha256 == out2.stack_sha256
        assert out1.slice_indices == [10, 20, 30]
        desc = out1.summary["stack_descriptors"]
        assert desc["tb_stack_theta_std_mean"] > 0.5
        assert desc["tb_stack_grad_mean"] > 0.0
        assert desc["tb_stack_trans_ratio_mean"] is not None
        assert desc["tb_stack_trans_ratio_mean"] > 1e-5
        assert (
            out1.summary["transverse_validity"]["all_slices_valid_transverse"] is True
        )
        assert (
            out1.summary["ranking_policy"]["single_slice_tpms_ranking_allowed"] is False
        )
        assert (
            out1.summary["ranking_policy"]["standalone_topobridge_ranking_allowed"]
            is False
        )
        assert out1.summary["ranking_policy"]["secondary_ranking_default"] == "disabled"
        # Guardrail: no TopoStream vortex/charge fields
        summary_str = json.dumps(out1.summary)
        assert "token_type" not in summary_str

    def test_zero_transverse_flow_retains_transverse_max_ratio_validity_check(
        self, tmp_path
    ):
        ny, nx = 16, 16
        bundles = []
        for k in range(3):
            u = np.full((ny, nx), 1e-10, dtype=np.float64)
            v = np.full((ny, nx), 1e-10, dtype=np.float64)
            solid = np.zeros((ny, nx), dtype=np.uint8)
            scalar = np.full((ny, nx), 100.0, dtype=np.float64)
            p = write_field_fixture(
                tmp_path,
                u,
                v,
                solid,
                stem=f"zero_trans_{k}",
                scalar=scalar,
                **_SLICE_META,
            )
            bundles.append(load_field_bundle(str(p)))

        out = encode_field_stack(bundles, slice_indices=[5, 15, 25], slice_axis="z")
        desc = out.summary["stack_descriptors"]
        validity = out.summary["transverse_validity"]

        assert desc["tb_stack_theta_std_mean"] == 0.0
        assert desc["tb_stack_grad_mean"] == 0.0
        assert desc["tb_stack_trans_ratio_mean"] is not None
        assert desc["tb_stack_trans_ratio_mean"] < 1e-5
        assert validity["zero_transverse_flow_detected"] is True
        assert validity["all_slices_valid_transverse"] is False
        assert validity["zero_transverse_slices"] == [5, 15, 25]

    def test_real_stage4_velocity_artifacts_multi_slice_stack(self):
        diamond_vel = REPO_ROOT / "01_diamond_velocity_field.npz"
        diamond_prov = REPO_ROOT / "candidate01_provenance.json"
        uniform_vel = REPO_ROOT / "baseline_candidtate_velocity_field.npz"
        uniform_prov = REPO_ROOT / "unifrom_baseline_channel_provenance.json"

        if not (diamond_vel.exists() and diamond_prov.exists()):
            pytest.skip("Real Stage 4 velocity artifacts not present in repo root.")

        bundles_d, idx_d = load_stage4_field_stack(
            str(diamond_vel),
            str(diamond_prov),
            slice_axis="z",
            slice_indices=[10, 20, 30, 40],
        )
        out_d1 = encode_field_stack(bundles_d, slice_indices=idx_d, slice_axis="z")
        out_d2 = encode_field_stack(bundles_d, slice_indices=idx_d, slice_axis="z")

        assert out_d1.stack_sha256 == out_d2.stack_sha256
        assert out_d1.summary["n_slices"] == 4
        assert out_d1.summary["stack_descriptors"]["tb_stack_theta_std_mean"] > 1.0
        assert out_d1.summary["stack_descriptors"]["tb_stack_grad_mean"] > 0.5
        assert (
            out_d1.summary["transverse_validity"]["all_slices_valid_transverse"] is True
        )

        if uniform_vel.exists() and uniform_prov.exists():
            bundles_u, idx_u = load_stage4_field_stack(
                str(uniform_vel),
                str(uniform_prov),
                slice_axis="z",
                slice_indices=[10, 25, 40],
            )
            out_u = encode_field_stack(bundles_u, slice_indices=idx_u, slice_axis="z")
            assert (
                out_u.summary["transverse_validity"]["zero_transverse_flow_detected"]
                is True
            )
            assert (
                out_u.summary["stack_descriptors"]["tb_stack_trans_ratio_mean"] < 1e-5
            )

    def test_resolve_axial_slice_indices_deterministic(self):
        assert resolve_axial_slice_indices(50, n_slices=5) == [5, 15, 24, 34, 44]
        assert resolve_axial_slice_indices(50, slice_indices=[30, 10, 20]) == [
            10,
            20,
            30,
        ]

    def test_field_to_signatures_include_records_false_matches_true(self, tmp_path):
        ny, nx = 16, 16
        y_idx, x_idx = np.mgrid[:ny, :nx]
        dx = (x_idx - nx / 2).astype(np.float64)
        dy = (y_idx - ny / 2).astype(np.float64)
        mag = np.sqrt(dx**2 + dy**2) + 1e-8
        u = -dy / mag
        v = dx / mag
        solid = np.zeros((ny, nx), dtype=np.uint8)
        solid[:2, :2] = 1
        scalar = np.full((ny, nx), 12.5, dtype=np.float64)

        p = write_field_fixture(
            tmp_path,
            u,
            v,
            solid,
            stem="include_records_cmp",
            scalar=scalar,
            **_SLICE_META,
        )
        bundle = load_field_bundle(str(p))

        out_with = field_to_signatures(bundle, include_records=True)
        out_without = field_to_signatures(bundle, include_records=False)

        assert len(out_with.records) == ny * nx
        assert out_without.records == []
        assert out_without.summary == out_with.summary
        assert out_without.low_signal_threshold == out_with.low_signal_threshold
        assert np.array_equal(
            out_without.theta_field, out_with.theta_field, equal_nan=True
        )
        assert np.array_equal(out_without.low_signal_mask, out_with.low_signal_mask)
        assert np.array_equal(out_without.magnitude_field, out_with.magnitude_field)

    @pytest.mark.parametrize(
        "scalar_kind",
        ["none", "zeros", "all_nan"],
    )
    def test_transverse_max_ratio_none_edge_cases(self, tmp_path, scalar_kind):
        ny, nx = 8, 8
        u = np.ones((ny, nx), dtype=np.float64)
        v = np.full((ny, nx), 0.5, dtype=np.float64)
        solid = np.zeros((ny, nx), dtype=np.uint8)
        if scalar_kind == "none":
            scalar = None
        elif scalar_kind == "zeros":
            scalar = np.zeros((ny, nx), dtype=np.float64)
        else:
            scalar = np.full((ny, nx), np.nan, dtype=np.float64)

        p = write_field_fixture(
            tmp_path,
            u,
            v,
            solid,
            stem=f"scalar_{scalar_kind}",
            scalar=scalar,
            **_SLICE_META,
        )
        bundle = load_field_bundle(str(p))

        out_true = field_to_signatures(bundle, include_records=True)
        out_false = field_to_signatures(bundle, include_records=False)
        assert out_true.summary["transverse_max_ratio"] is None
        assert out_false.summary["transverse_max_ratio"] is None
        assert out_false.summary == out_true.summary

    def test_encode_field_stack_skips_record_hashing_with_identical_output(
        self, tmp_path, monkeypatch
    ):
        import topobridge.encode.field_to_signature as fts

        ny, nx = 16, 16
        y_idx, x_idx = np.mgrid[:ny, :nx]
        bundles = []
        for k in range(3):
            dx = (x_idx - (nx / 2 + k - 1)).astype(np.float64)
            dy = (y_idx - ny / 2).astype(np.float64)
            mag = np.sqrt(dx**2 + dy**2) + 1e-8
            u = -dy / mag
            v = dx / mag
            solid = np.zeros((ny, nx), dtype=np.uint8)
            scalar = np.full((ny, nx), 10.0 + k, dtype=np.float64)
            p = write_field_fixture(
                tmp_path,
                u,
                v,
                solid,
                stem=f"no_hash_slice_{k}",
                scalar=scalar,
                **_SLICE_META,
            )
            bundles.append(load_field_bundle(str(p)))

        # Compute reference per-slice summaries with full record generation enabled.
        ref_summaries = [
            field_to_signatures(b, include_records=True).summary for b in bundles
        ]

        sha256_calls = 0
        orig_sha256 = fts.hashlib.sha256

        def _counting_sha256(*args, **kwargs):
            nonlocal sha256_calls
            sha256_calls += 1
            return orig_sha256(*args, **kwargs)

        monkeypatch.setattr(fts.hashlib, "sha256", _counting_sha256)

        out = encode_field_stack(bundles, slice_indices=[10, 20, 30], slice_axis="z")

        # Only stack_sha256 should invoke hashlib.sha256 when include_records=False.
        assert sha256_calls == 1
        assert len(out.slice_outputs) == len(bundles)
        for enc, ref_summary in zip(out.slice_outputs, ref_summaries, strict=True):
            assert isinstance(enc, EncoderOutput)
            assert enc.records == []
            assert enc.summary == ref_summary

        # Verify stack_sha256 and summary are bit-identical to full-record encoding.
        orig_fts = fts.field_to_signatures

        def _force_records_fts(
            bundle,
            low_signal_threshold_fraction=fts._DEFAULT_LOW_SIGNAL_FRACTION,
            include_records=True,
        ):
            return orig_fts(
                bundle,
                low_signal_threshold_fraction=low_signal_threshold_fraction,
                include_records=True,
            )

        monkeypatch.setattr(fts, "field_to_signatures", _force_records_fts)
        sha256_calls = 0
        expected_out = encode_field_stack(
            bundles, slice_indices=[10, 20, 30], slice_axis="z"
        )
        assert sha256_calls == 1 + len(bundles)
        assert out.stack_sha256 == expected_out.stack_sha256
        assert out.summary == expected_out.summary

    def test_stage4_stack_loads_npz_hashes_and_parses_provenance_once(
        self, tmp_path, monkeypatch
    ):
        rng = np.random.default_rng(123)
        vx = rng.standard_normal((8, 10, 12), dtype=np.float64)
        vy = rng.standard_normal((8, 10, 12), dtype=np.float64)
        vz = rng.standard_normal((8, 10, 12), dtype=np.float64)
        # Include exact zero-velocity solid cells
        vx[:2, :2, :] = 0.0
        vy[:2, :2, :] = 0.0
        vz[:2, :2, :] = 0.0

        vel_path = tmp_path / "velocity_field.npz"
        prov_path = tmp_path / "provenance.json"
        np.savez_compressed(str(vel_path), vx=vx, vy=vy, vz=vz)
        prov_path.write_text(
            json.dumps(
                {
                    "candidate_id": "synthetic_cand",
                    "stage": "stage4_sim",
                    "git_sha": "deadbeef1234",
                    "timestamp": "2026-03-10T17:00:00Z",
                    "simulation": {"grid": {"voxel_size_mm": 0.25}},
                }
            ),
            encoding="utf-8",
        )

        orig_np_load = stage4_velocity_adapter.np.load
        orig_sha256 = stage4_velocity_adapter.compute_file_sha256
        orig_json_load = stage4_velocity_adapter.json.load

        for axis, indices in (("x", [1, 3, 6]), ("y", [1, 4, 8]), ("z", [1, 5, 10])):
            opened_handles = []
            counts = {"np_load": 0, "sha256": 0, "json_load": 0}

            def _counting_np_load(
                *args,
                _counts=counts,
                _opened_handles=opened_handles,
                **kwargs,
            ):
                _counts["np_load"] += 1
                handle = orig_np_load(*args, **kwargs)
                _opened_handles.append(handle)
                return handle

            def _counting_sha256(*args, _counts=counts, **kwargs):
                _counts["sha256"] += 1
                return orig_sha256(*args, **kwargs)

            def _counting_json_load(*args, _counts=counts, **kwargs):
                _counts["json_load"] += 1
                return orig_json_load(*args, **kwargs)

            monkeypatch.setattr(stage4_velocity_adapter.np, "load", _counting_np_load)
            monkeypatch.setattr(
                stage4_velocity_adapter, "compute_file_sha256", _counting_sha256
            )
            monkeypatch.setattr(
                stage4_velocity_adapter.json, "load", _counting_json_load
            )

            stack_bundles, resolved = load_stage4_field_stack(
                str(vel_path),
                str(prov_path),
                slice_axis=axis,
                slice_indices=indices,
            )

            assert resolved == indices
            assert counts == {"np_load": 1, "sha256": 1, "json_load": 1}
            assert len(opened_handles) == 1
            assert opened_handles[0].fid is None

            # Restore originals before comparing against single-slice loader
            monkeypatch.setattr(stage4_velocity_adapter.np, "load", orig_np_load)
            monkeypatch.setattr(
                stage4_velocity_adapter, "compute_file_sha256", orig_sha256
            )
            monkeypatch.setattr(stage4_velocity_adapter.json, "load", orig_json_load)

            for sidx, bundle in zip(indices, stack_bundles, strict=True):
                single = load_stage4_field_bundle(
                    Stage4SliceConfig(
                        velocity_field_path=str(vel_path),
                        provenance_path=str(prov_path),
                        slice_axis=axis,
                        slice_index=sidx,
                    )
                )
                assert np.array_equal(bundle.u, single.u)
                assert np.array_equal(bundle.v, single.v)
                assert np.array_equal(bundle.solid_mask, single.solid_mask)
                assert bundle.scalar is not None and single.scalar is not None
                assert np.array_equal(bundle.scalar, single.scalar)
                assert bundle.provenance.to_dict() == single.provenance.to_dict()
                assert bundle.input_path == single.input_path
                assert bundle.input_sha256 == single.input_sha256
                # Sliced arrays must be independent copies (no shared 3D base)
                assert bundle.u.base is None
                assert bundle.v.base is None
                assert bundle.scalar.base is None

            # Mutating one slice's preprocessing list must not affect other slices
            stack_bundles[0].provenance.preprocessing.append("mutated")
            assert "mutated" not in stack_bundles[1].provenance.preprocessing

    def test_stage4_loaders_close_npz_handle_on_success_and_validation_errors(
        self, tmp_path, monkeypatch
    ):
        prov_path = tmp_path / "provenance.json"
        prov_path.write_text(json.dumps({"candidate_id": "err_test"}), encoding="utf-8")

        orig_np_load = stage4_velocity_adapter.np.load
        opened_handles = []

        def _tracking_np_load(*args, **kwargs):
            handle = orig_np_load(*args, **kwargs)
            opened_handles.append(handle)
            return handle

        monkeypatch.setattr(stage4_velocity_adapter.np, "load", _tracking_np_load)

        # 1. Valid single-slice bundle closes handle
        valid_vel = tmp_path / "valid.npz"
        arr = np.ones((4, 4, 4), dtype=np.float64)
        np.savez_compressed(str(valid_vel), vx=arr, vy=arr, vz=arr)
        load_stage4_field_bundle(
            Stage4SliceConfig(
                velocity_field_path=str(valid_vel),
                provenance_path=str(prov_path),
            )
        )
        assert len(opened_handles) == 1
        assert opened_handles[-1].fid is None

        # 2. Missing required key closes handle
        missing_key_vel = tmp_path / "missing_key.npz"
        np.savez_compressed(str(missing_key_vel), vx=arr, vy=arr)
        with pytest.raises(ValueError, match="missing key 'vz'"):
            load_stage4_field_stack(str(missing_key_vel), str(prov_path))
        assert opened_handles[-1].fid is None

        # 3. Non-3D array closes handle
        bad_ndim_vel = tmp_path / "bad_ndim.npz"
        arr_2d = np.ones((4, 4), dtype=np.float64)
        np.savez_compressed(str(bad_ndim_vel), vx=arr_2d, vy=arr_2d, vz=arr_2d)
        with pytest.raises(ValueError, match="Expected 3D arrays"):
            load_stage4_field_stack(str(bad_ndim_vel), str(prov_path))
        assert opened_handles[-1].fid is None

        # 4. Mismatched shapes closes handle
        bad_shape_vel = tmp_path / "bad_shape.npz"
        np.savez_compressed(
            str(bad_shape_vel),
            vx=arr,
            vy=np.ones((4, 4, 3), dtype=np.float64),
            vz=arr,
        )
        with pytest.raises(ValueError, match="must all have the same shape"):
            load_stage4_field_stack(str(bad_shape_vel), str(prov_path))
        assert opened_handles[-1].fid is None

        # 5. Out-of-range slice_indices in resolve_axial_slice_indices closes handle
        with pytest.raises(ValueError, match="out of range"):
            load_stage4_field_stack(
                str(valid_vel),
                str(prov_path),
                slice_indices=[99],
            )
        assert opened_handles[-1].fid is None

        # 6. NaN in sliced u/v raises ValueError and closes handle
        nan_vel = tmp_path / "nan_vel.npz"
        nan_vx = arr.copy()
        nan_vx[1, 1, 2] = np.nan
        np.savez_compressed(str(nan_vel), vx=nan_vx, vy=arr, vz=arr)
        with pytest.raises(ValueError, match="NaN found in sliced velocity field"):
            load_stage4_field_bundle(
                Stage4SliceConfig(
                    velocity_field_path=str(nan_vel),
                    provenance_path=str(prov_path),
                    slice_axis="z",
                    slice_index=2,
                )
            )
        assert opened_handles[-1].fid is None

        # 7. Mismatched axial component shape still raises when scalar is disabled
        bad_vz_vel = tmp_path / "bad_vz_shape.npz"
        np.savez_compressed(
            str(bad_vz_vel),
            vx=arr,
            vy=arr,
            vz=np.ones((4, 4, 3), dtype=np.float64),
        )
        with pytest.raises(ValueError, match="must all have the same shape"):
            load_stage4_field_stack(
                str(bad_vz_vel),
                str(prov_path),
                slice_axis="z",
                include_axial_as_scalar=False,
            )
        assert opened_handles[-1].fid is None

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    @pytest.mark.parametrize("compressed", [False, True])
    def test_stage4_streaming_stack_peak_memory_and_bit_identical_parity(
        self, tmp_path, dtype, compressed
    ):
        shape = (64, 68, 72)
        rng = np.random.default_rng(2026)
        vx = rng.standard_normal(shape).astype(dtype)
        vy = rng.standard_normal(shape).astype(dtype)
        vz = rng.standard_normal(shape).astype(dtype)
        # Include exact zero-velocity solid cells
        vx[:6, :6, :] = 0.0
        vy[:6, :6, :] = 0.0
        vz[:6, :6, :] = 0.0

        vel_path = tmp_path / f"vel_{dtype.__name__}_{compressed}.npz"
        prov_path = tmp_path / "provenance.json"
        saver = np.savez_compressed if compressed else np.savez
        saver(str(vel_path), vx=vx, vy=vy, vz=vz)
        prov_path.write_text(
            json.dumps(
                {
                    "candidate_id": "streaming_parity_cand",
                    "stage": "stage4_sim",
                    "git_sha": "abcdef012345",
                    "timestamp": "2026-03-10T17:00:00Z",
                    "simulation": {"grid": {"voxel_size_mm": 0.2}},
                }
            ),
            encoding="utf-8",
        )

        # Measure peak traced memory during multi-slice stack load
        gc.collect()
        tracemalloc.start()
        try:
            bundles_z, resolved_z = load_stage4_field_stack(
                str(vel_path),
                str(prov_path),
                slice_axis="z",
                n_slices=5,
            )
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        single_f64_volume_bytes = int(np.prod(shape)) * np.dtype(np.float64).itemsize
        three_f64_volumes_bytes = 3 * single_f64_volume_bytes
        # Streaming keeps peak memory well below three full 3D float64 volumes
        assert peak_bytes < three_f64_volumes_bytes * 0.65, (
            f"Peak traced memory {peak_bytes} bytes too high relative to "
            f"3x float64 volumes ({three_f64_volumes_bytes} bytes) "
            f"for dtype={dtype.__name__}, compressed={compressed}"
        )
        assert len(bundles_z) == len(resolved_z) == 5

        # Reference eager float64 volumes for bit-identical parity across x, y, z axes
        vx_f64 = vx.astype(np.float64)
        vy_f64 = vy.astype(np.float64)
        vz_f64 = vz.astype(np.float64)
        axis_indices = {"x": [5, 32, 58], "y": [4, 34, 62], "z": [6, 36, 65]}

        for axis, indices in axis_indices.items():
            for include_scalar in (True, False):
                stack_bundles, resolved = load_stage4_field_stack(
                    str(vel_path),
                    str(prov_path),
                    slice_axis=axis,
                    slice_indices=indices,
                    include_axial_as_scalar=include_scalar,
                )
                assert resolved == indices

                for sidx, bundle in zip(indices, stack_bundles, strict=True):
                    if axis == "z":
                        ref_u = vx_f64[:, :, sidx].T.copy()
                        ref_v = vy_f64[:, :, sidx].T.copy()
                        ref_scalar = (
                            vz_f64[:, :, sidx].T.copy() if include_scalar else None
                        )
                    elif axis == "y":
                        ref_u = vx_f64[:, sidx, :].T.copy()
                        ref_v = vz_f64[:, sidx, :].T.copy()
                        ref_scalar = (
                            vy_f64[:, sidx, :].T.copy() if include_scalar else None
                        )
                    else:
                        ref_u = vy_f64[sidx, :, :].T.copy()
                        ref_v = vz_f64[sidx, :, :].T.copy()
                        ref_scalar = (
                            vx_f64[sidx, :, :].T.copy() if include_scalar else None
                        )

                    ref_mag = np.sqrt(
                        ref_u**2
                        + ref_v**2
                        + (ref_scalar**2 if ref_scalar is not None else 0)
                    )
                    ref_max = ref_mag.max()
                    ref_thresh = 1e-3 * ref_max if ref_max > 0 else 0.0
                    ref_solid = (ref_mag < ref_thresh).astype(np.uint8)

                    assert bundle.u.dtype == np.float64
                    assert bundle.v.dtype == np.float64
                    assert bundle.u.base is None
                    assert bundle.v.base is None
                    assert np.array_equal(bundle.u, ref_u)
                    assert np.array_equal(bundle.v, ref_v)
                    assert np.array_equal(bundle.solid_mask, ref_solid)

                    if include_scalar:
                        assert bundle.scalar is not None
                        assert bundle.scalar.dtype == np.float64
                        assert bundle.scalar.base is None
                        assert np.array_equal(bundle.scalar, ref_scalar)
                    else:
                        assert bundle.scalar is None

                    single = load_stage4_field_bundle(
                        Stage4SliceConfig(
                            velocity_field_path=str(vel_path),
                            provenance_path=str(prov_path),
                            slice_axis=axis,
                            slice_index=sidx,
                            include_axial_as_scalar=include_scalar,
                        )
                    )
                    assert np.array_equal(single.u, bundle.u)
                    assert np.array_equal(single.v, bundle.v)
                    assert np.array_equal(single.solid_mask, bundle.solid_mask)
                    if include_scalar:
                        assert single.scalar is not None
                        assert single.scalar.base is None
                        assert np.array_equal(single.scalar, bundle.scalar)
                    else:
                        assert single.scalar is None
                    assert single.input_sha256 == bundle.input_sha256
                    assert single.provenance.to_dict() == bundle.provenance.to_dict()


class TestPrimarySelectionAndGuardrails:
    def test_primary_selection_runs_without_any_topobridge_features(self):
        candidates = _make_synthetic_lofo_dataset(include_tb=False)
        res = select_candidates(candidates)

        assert res["primary_features_used"] == list(PRIMARY_FEATURES)
        assert res["secondary_topobridge_applied"] is False
        assert res["secondary_features_used"] == []
        assert res["final_ranking"] == res["primary_ranking"]
        # Highest wetted_area_cm2 candidate should be ranked #1 in label-free screening
        best_area = max(c["wetted_area_cm2"] for c in candidates)
        assert res["final_ranking"][0]["wetted_area_cm2"] == best_area

    def test_standalone_topobridge_selection_is_blocked(self):
        candidates = _make_synthetic_lofo_dataset(include_tb=True)
        with pytest.raises(StandaloneTopoBridgeBlockedError):
            select_candidates(candidates, feature_mode="standalone_topobridge")

        with pytest.raises(StandaloneTopoBridgeBlockedError):
            select_candidates(
                candidates,
                requested_features=list(TOPOBRIDGE_STACK_FEATURES),
            )

    def test_single_slice_tpms_ranking_is_blocked(self):
        candidates = _make_synthetic_lofo_dataset(include_tb=True)
        with pytest.raises(SingleSliceRankingBlockedError):
            select_candidates(
                candidates,
                requested_features=[
                    "wetted_area_cm2",
                    "porosity",
                    "log10_r_h",
                    "theta_std",
                ],
            )
        with pytest.raises(SingleSliceRankingBlockedError):
            select_candidates(
                candidates,
                requested_features=[
                    "wetted_area_cm2",
                    "porosity",
                    "log10_r_h",
                    "grad_mean",
                ],
            )


class TestLOFOBenchmarkAndPromotionGate:
    def test_baseline_only_lofo_report_reproduces_cleanly_without_topobridge(self):
        candidates = _make_synthetic_lofo_dataset(include_tb=False)
        report = run_lofo_benchmark(candidates, solver_fidelity="navier_stokes_cht")

        assert report["models"]["wetted_area_only"]["lofo_mae_k"] >= 0.0
        assert report["models"]["baseline_3f"]["lofo_mae_k"] >= 0.0
        assert report["models"]["baseline_3f_plus_tb_stack"] is None
        assert report["gate_verdict"]["verdict"] == "FAIL"
        assert report["gate_verdict"]["secondary_ranking_enabled"] is False

    def test_surrogate_gains_never_pass_navier_stokes_cht_gate(self):
        candidates = _make_synthetic_lofo_dataset(tb_helpful=True, high_tpms_snr=True)
        report = run_lofo_benchmark(
            candidates,
            solver_fidelity="darcy_surrogate",
            include_standalone_diagnostic=True,
        )
        gv = report["gate_verdict"]

        # Even though surrogate gains are positive, the gate MUST FAIL!
        assert gv["w_without_minus_with_vs_baseline_3f_k"] > 0.0
        assert gv["w_without_minus_with_vs_wetted_area_k"] > 0.0
        assert gv["spearman_rho_delta_vs_baseline_3f"] > 0.0
        assert gv["worst_family_regression_vs_baseline_3f_k"] == 0.0
        assert gv["checks"]["solver_fidelity_is_navier_stokes_cht"] is False
        assert gv["verdict"] == "FAIL"
        assert gv["gate_passed"] is False
        assert gv["secondary_ranking_enabled"] is False
        assert (
            report["models"]["standalone_topobridge_diagnostic"][
                "blocked_for_selection"
            ]
            is True
        )

        # Selection with surrogate gate artifact must keep secondary disabled
        sel = select_candidates(
            candidates[:4],
            training_candidates=candidates[4:],
            gate_artifact=report,
            enable_secondary_topobridge=True,
        )
        assert sel["secondary_topobridge_applied"] is False
        assert sel["final_ranking"] == sel["primary_ranking"]

    def test_low_tpms_snr_blocks_gate_and_angle_descriptors(self):
        candidates = _make_synthetic_lofo_dataset(tb_helpful=True, high_tpms_snr=False)
        report = run_lofo_benchmark(candidates, solver_fidelity="navier_stokes_cht")
        gv = report["gate_verdict"]

        assert gv["tpms_slice_snr"]["min_snr"] <= 1.0
        assert gv["checks"]["tpms_slice_snr_exceeds_1"] is False
        assert gv["verdict"] == "FAIL"
        assert gv["tpms_angle_descriptors_enabled"] is False
        assert gv["secondary_ranking_enabled"] is False

    def test_navier_stokes_cht_gate_passes_and_enables_secondary_ranking(self):
        candidates = _make_synthetic_lofo_dataset(tb_helpful=True, high_tpms_snr=True)
        report = run_lofo_benchmark(candidates, solver_fidelity="navier_stokes_cht")
        gv = report["gate_verdict"]

        assert gv["verdict"] == "PASS"
        assert gv["gate_passed"] is True
        assert gv["secondary_ranking_enabled"] is True
        assert gv["tpms_angle_descriptors_enabled"] is True
        assert gv["w_without_minus_with_vs_baseline_3f_k"] > 0.0
        assert gv["w_without_minus_with_vs_wetted_area_k"] > 0.0
        assert gv["spearman_rho_delta_vs_baseline_3f"] > 0.0
        assert gv["worst_family_regression_vs_baseline_3f_k"] == 0.0
        assert gv["worst_family_regression_vs_wetted_area_k"] == 0.0
        assert gv["tpms_slice_snr"]["min_snr"] > 1.0

        # Secondary still defaults to disabled unless explicitly enabled
        sel_default = select_candidates(
            candidates[:4],
            training_candidates=candidates[4:],
            gate_artifact=report,
        )
        assert sel_default["secondary_topobridge_applied"] is False

        # With passing Navier-Stokes CHT gate + explicit opt-in, secondary activates
        sel_enabled = select_candidates(
            candidates[:4],
            training_candidates=candidates[4:],
            gate_artifact=report,
            enable_secondary_topobridge=True,
        )
        assert sel_enabled["secondary_topobridge_applied"] is True
        assert sel_enabled["secondary_features_used"] == list(TOPOBRIDGE_STACK_FEATURES)
        # Secondary selects the true lowest-hotspot candidate in the held-out family
        best_true = min(candidates[:4], key=lambda c: c["hotspot_temp_k"])[
            "candidate_id"
        ]
        assert sel_enabled["selected_top_candidate_id"] == best_true

    def test_worst_family_regression_fails_gate(self):
        # Construct reports where global W improves slightly but one family regresses
        area_rep = {
            "w_mean_family_regret_k": 2.0,
            "lofo_spearman_rho": 0.80,
            "per_family_regret": {
                "fam_a": {"regret_k": 3.0},
                "fam_b": {"regret_k": 1.0},
            },
        }
        base_rep = {
            "w_mean_family_regret_k": 2.0,
            "lofo_spearman_rho": 0.82,
            "per_family_regret": {
                "fam_a": {"regret_k": 3.0},
                "fam_b": {"regret_k": 1.0},
            },
        }
        comb_rep = {
            "w_mean_family_regret_k": 1.25,
            "lofo_spearman_rho": 0.90,
            "per_family_regret": {
                "fam_a": {"regret_k": 1.0},  # improved by 2.0 K
                "fam_b": {"regret_k": 1.5},  # regressed by 0.5 K -> must FAIL!
            },
        }
        gv = evaluate_promotion_gate(
            solver_fidelity="navier_stokes_cht",
            wetted_area_report=area_rep,
            baseline_3f_report=base_rep,
            combined_report=comb_rep,
            tpms_slice_snr={"theta_std_snr": 2.5, "grad_mean_snr": 2.1},
        )
        assert gv["worst_family_regression_vs_baseline_3f_k"] == pytest.approx(0.5)
        assert gv["checks"]["zero_worst_family_regression_vs_baseline_3f"] is False
        assert gv["verdict"] == "FAIL"
        assert gv["secondary_ranking_enabled"] is False

    def test_tampered_gate_artifact_is_rejected(self):
        tampered = {
            "verdict": "PASS",
            "gate_passed": True,
            "solver_fidelity": "surrogate",
            "w_without_minus_with_vs_baseline_3f_k": 1.1,
            "w_without_minus_with_vs_wetted_area_k": 0.5,
            "spearman_rho_delta_vs_baseline_3f": 0.1,
            "worst_family_regression_vs_baseline_3f_k": 0.0,
            "worst_family_regression_vs_wetted_area_k": 0.0,
            "tpms_slice_snr": {"theta_std_snr": 2.0, "grad_mean_snr": 2.0},
        }
        ok, reasons = verify_gate_artifact(tampered)
        assert ok is False
        assert any("solver_fidelity" in r for r in reasons)

    def test_spearman_rho_known_values(self):
        assert spearman_rho([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
        assert spearman_rho([1, 2, 3, 4], [40, 30, 20, 10]) == pytest.approx(-1.0)

    def test_exploratory_darcy_always_blocked_with_promotion_blocked_status(self):
        candidates = _make_synthetic_lofo_dataset(tb_helpful=True, high_tpms_snr=True)
        report = run_lofo_benchmark(candidates, solver_fidelity="EXPLORATORY_DARCY")
        gv = report["gate_verdict"]

        assert gv["verdict"] == "FAIL"
        assert gv["gate_passed"] is False
        assert gv["secondary_ranking_enabled"] is False
        assert gv["tpms_angle_descriptors_enabled"] is False
        assert gv["promotion_status"] == "PROMOTION_BLOCKED"
        assert gv["checks"]["solver_fidelity_is_navier_stokes_cht"] is False

    def test_tpms_snr_at_or_below_threshold_returns_promotion_blocked(self):
        candidates = _make_synthetic_lofo_dataset(tb_helpful=True, high_tpms_snr=True)
        # Boundary SNR == 1.0 and empirical Darcy SNR == 0.364 must both fail
        for snr_payload in (
            {"theta_std_snr": 1.0, "grad_mean_snr": 2.5},
            {"theta_std_snr": 0.364, "grad_mean_snr": 1.8},
            {"theta_std_snr": float("nan"), "grad_mean_snr": 2.0},
        ):
            report = run_lofo_benchmark(
                candidates,
                solver_fidelity="navier_stokes_cht",
                tpms_slice_snr=snr_payload,
            )
            gv = report["gate_verdict"]
            assert gv["verdict"] == "FAIL"
            assert gv["gate_passed"] is False
            assert gv["secondary_ranking_enabled"] is False
            assert gv["promotion_status"] == "PROMOTION_BLOCKED"
            assert gv["checks"]["tpms_slice_snr_exceeds_1"] is False

    def test_passing_navier_stokes_cht_sets_promotion_allowed(self):
        candidates = _make_synthetic_lofo_dataset(tb_helpful=True, high_tpms_snr=True)
        report = run_lofo_benchmark(candidates, solver_fidelity="navier_stokes_cht")
        gv = report["gate_verdict"]
        assert gv["verdict"] == "PASS"
        assert gv["secondary_ranking_enabled"] is True
        assert gv["promotion_status"] == "PROMOTION_ALLOWED"

    @staticmethod
    def _naive_lofo_predictions(
        candidates: list[dict[str, Any]],
        feature_names: tuple[str, ...] | list[str],
        *,
        alpha: float = 1.0,
    ) -> np.ndarray:
        families = [str(c["family"]) for c in candidates]
        X = np.asarray(
            [[float(c[f]) for f in feature_names] for c in candidates],
            dtype=np.float64,
        )
        y = np.asarray(
            [float(c["hotspot_temp_k"]) for c in candidates], dtype=np.float64
        )
        y_pred = np.empty_like(y)
        for held_out in sorted(set(families)):
            test_mask = np.array([f == held_out for f in families], dtype=bool)
            y_pred[test_mask] = fit_predict_ridge(
                X[~test_mask],
                y[~test_mask],
                X[test_mask],
                alpha=alpha,
            )
        return y_pred

    def test_lofo_sufficient_stats_matches_naive_ridge_standard_data(self):
        candidates = _make_synthetic_lofo_dataset(tb_helpful=True, high_tpms_snr=True)
        for features in (PRIMARY_FEATURES, COMBINED_FEATURES):
            for alpha in (0.1, 1.0, 5.0):
                report = evaluate_lofo_model(candidates, features, alpha=alpha)
                actual_preds = np.asarray(
                    [row["predicted_temp_k"] for row in report["predictions"]],
                    dtype=np.float64,
                )
                ref_preds = self._naive_lofo_predictions(
                    candidates, features, alpha=alpha
                )
                np.testing.assert_allclose(
                    actual_preds, ref_preds, atol=1e-12, rtol=1e-12
                )

        # Larger randomized multi-family dataset
        rng = np.random.default_rng(2026)
        rand_candidates: list[dict[str, Any]] = []
        for fam_idx in range(15):
            for c_idx in range(12):
                f0, f1, f2 = rng.normal(loc=[20.0, 0.5, -0.4], scale=[3.0, 0.1, 0.2])
                y_val = 120.0 - 1.8 * f0 - 3.2 * f1 + 2.5 * f2 + rng.normal(scale=0.3)
                rand_candidates.append(
                    {
                        "candidate_id": f"fam_{fam_idx}_c{c_idx}",
                        "family": f"fam_{fam_idx:02d}",
                        "wetted_area_cm2": float(f0),
                        "porosity": float(f1),
                        "log10_r_h": float(f2),
                        "hotspot_temp_k": float(y_val),
                    }
                )
        report = evaluate_lofo_model(rand_candidates, PRIMARY_FEATURES, alpha=1.0)
        actual_preds = np.asarray(
            [row["predicted_temp_k"] for row in report["predictions"]],
            dtype=np.float64,
        )
        ref_preds = self._naive_lofo_predictions(
            rand_candidates, PRIMARY_FEATURES, alpha=1.0
        )
        np.testing.assert_allclose(actual_preds, ref_preds, atol=1e-12, rtol=1e-12)

    def test_lofo_sufficient_stats_constant_feature_in_training_fold(self):
        rng = np.random.default_rng(7)
        candidates: list[dict[str, Any]] = []
        for fam_idx in range(6):
            for c_idx in range(5):
                # Feature f_const varies ONLY in fam_0, so when fam_0 is held out,
                # f_const is identically constant across the entire training fold.
                f_const = 42.0 + float(c_idx) * 2.5 if fam_idx == 0 else 42.0
                f1 = float(rng.normal(loc=10.0, scale=2.0))
                f2 = float(rng.normal(loc=0.5, scale=0.1))
                y_val = 110.0 - 1.5 * f1 + 4.0 * f2 + 0.3 * f_const
                candidates.append(
                    {
                        "candidate_id": f"f{fam_idx}_c{c_idx}",
                        "family": f"fam_{fam_idx}",
                        "f_const": f_const,
                        "f1": f1,
                        "f2": f2,
                        "hotspot_temp_k": y_val,
                    }
                )
        features = ("f_const", "f1", "f2")
        for alpha in (0.0, 1.0):
            report = evaluate_lofo_model(candidates, features, alpha=alpha)
            actual_preds = np.asarray(
                [row["predicted_temp_k"] for row in report["predictions"]],
                dtype=np.float64,
            )
            ref_preds = self._naive_lofo_predictions(candidates, features, alpha=alpha)
            np.testing.assert_allclose(actual_preds, ref_preds, atol=1e-12, rtol=1e-12)

    def test_lofo_sufficient_stats_collinear_features_zero_alpha(self):
        rng = np.random.default_rng(13)
        candidates: list[dict[str, Any]] = []
        for fam_idx in range(5):
            for c_idx in range(6):
                f1 = float(rng.normal(loc=5.0, scale=1.5))
                f2 = float(rng.normal(loc=-2.0, scale=0.8))
                f3 = 2.0 * f1 - 0.5 * f2 + 1.0  # exact linear combination
                y_val = 100.0 - 2.1 * f1 + 1.4 * f2 + float(rng.normal(scale=0.1))
                candidates.append(
                    {
                        "candidate_id": f"col_{fam_idx}_c{c_idx}",
                        "family": f"fam_{fam_idx}",
                        "f1": f1,
                        "f2": f2,
                        "f3": f3,
                        "hotspot_temp_k": y_val,
                    }
                )
        features = ("f1", "f2", "f3")
        report = evaluate_lofo_model(candidates, features, alpha=0.0)
        actual_preds = np.asarray(
            [row["predicted_temp_k"] for row in report["predictions"]],
            dtype=np.float64,
        )
        ref_preds = self._naive_lofo_predictions(candidates, features, alpha=0.0)
        np.testing.assert_allclose(actual_preds, ref_preds, atol=1e-12, rtol=1e-12)

    def test_lofo_sufficient_stats_large_feature_offsets(self):
        rng = np.random.default_rng(99)
        candidates: list[dict[str, Any]] = []
        for fam_idx in range(6):
            for c_idx in range(8):
                base1 = float(rng.normal(loc=0.0, scale=1.0))
                base2 = float(rng.normal(loc=0.0, scale=1.0))
                y_val = 300.0 - 2.5 * base1 + 1.7 * base2 + float(rng.normal(scale=0.2))
                candidates.append(
                    {
                        "candidate_id": f"off_{fam_idx}_c{c_idx}",
                        "family": f"fam_{fam_idx}",
                        "f1": 1e8 + base1,
                        "f2": -1e8 + base2,
                        "hotspot_temp_k": y_val,
                    }
                )
        features = ("f1", "f2")
        report = evaluate_lofo_model(candidates, features, alpha=1.0)
        actual_preds = np.asarray(
            [row["predicted_temp_k"] for row in report["predictions"]],
            dtype=np.float64,
        )
        ref_preds = self._naive_lofo_predictions(candidates, features, alpha=1.0)
        np.testing.assert_allclose(actual_preds, ref_preds, atol=1e-6, rtol=1e-9)

    def test_lofo_evaluate_rejects_negative_alpha(self):
        candidates = _make_synthetic_lofo_dataset(tb_helpful=True, high_tpms_snr=True)
        with pytest.raises(ValueError, match=r"Regularization alpha must be >= 0\.0"):
            evaluate_lofo_model(candidates, PRIMARY_FEATURES, alpha=-0.25)

    def test_average_ranks_vectorized_matches_reference_loop(self):
        def _ref_average_ranks(values: np.ndarray) -> np.ndarray:
            n = len(values)
            order = np.argsort(values, kind="mergesort")
            sorted_vals = values[order]
            ranks = np.empty(n, dtype=np.float64)
            i = 0
            while i < n:
                j = i
                while j + 1 < n and sorted_vals[j + 1] == sorted_vals[i]:
                    j += 1
                ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
                i = j + 1
            return ranks

        rng = np.random.default_rng(12345)
        cases = [
            np.array([], dtype=np.float64),
            np.array([42.5], dtype=np.float64),
            np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64),
            np.array([3.0, -1.0, 5.0, 0.0, 2.0], dtype=np.float64),
            np.array([2.0, 1.0, 2.0, 4.0, 1.0, 1.0, 3.0], dtype=np.float64),
            np.array([7.0, 7.0, 7.0, 7.0], dtype=np.float64),
            rng.integers(-5, 6, size=200).astype(np.float64),
        ]
        for arr in cases:
            actual = _average_ranks(arr)
            expected = _ref_average_ranks(arr)
            assert np.array_equal(actual, expected)
            assert actual.dtype == np.float64

    def test_lofo_tied_predictions_deterministic_argmin_fold_and_global(self):
        # All candidates share identical features so predictions tie within each fold
        # and across folds with identical training-set means.
        candidates = [
            {
                "candidate_id": "famA_z",
                "family": "famA",
                "wetted_area_cm2": 10.0,
                "porosity": 0.5,
                "log10_r_h": -0.3,
                "hotspot_temp_k": 320.0,
            },
            {
                "candidate_id": "famA_a",
                "family": "famA",
                "wetted_area_cm2": 10.0,
                "porosity": 0.5,
                "log10_r_h": -0.3,
                "hotspot_temp_k": 325.0,
            },
            {
                "candidate_id": "famA_m",
                "family": "famA",
                "wetted_area_cm2": 10.0,
                "porosity": 0.5,
                "log10_r_h": -0.3,
                "hotspot_temp_k": 315.0,
            },
            {
                "candidate_id": "famB_z",
                "family": "famB",
                "wetted_area_cm2": 10.0,
                "porosity": 0.5,
                "log10_r_h": -0.3,
                "hotspot_temp_k": 320.0,
            },
            {
                "candidate_id": "famB_b",
                "family": "famB",
                "wetted_area_cm2": 10.0,
                "porosity": 0.5,
                "log10_r_h": -0.3,
                "hotspot_temp_k": 315.0,
            },
            {
                "candidate_id": "famB_0",
                "family": "famB",
                "wetted_area_cm2": 10.0,
                "porosity": 0.5,
                "log10_r_h": -0.3,
                "hotspot_temp_k": 325.0,
            },
        ]
        report = evaluate_lofo_model(candidates, PRIMARY_FEATURES, alpha=1.0)
        assert report["per_family_regret"]["famA"]["selected_candidate_id"] == "famA_a"
        assert report["per_family_regret"]["famB"]["selected_candidate_id"] == "famB_0"
        # Both folds have identical training mean 320.0, so all 6 predictions tie
        # at 320.0; global tie-break picks lexicographically smallest candidate_id.
        assert report["global_top1_selected_id"] == "famA_a"

    @pytest.mark.parametrize(
        ("mutator", "expected_msg"),
        [
            (lambda c: c.pop("porosity"), r"missing required feature 'porosity'"),
            (
                lambda c: c.__setitem__("log10_r_h", None),
                r"missing required feature 'log10_r_h'",
            ),
            (
                lambda c: c.__setitem__("wetted_area_cm2", float("nan")),
                r"has non-finite value for 'wetted_area_cm2'",
            ),
            (
                lambda c: c.__setitem__("porosity", float("inf")),
                r"has non-finite value for 'porosity'",
            ),
        ],
    )
    def test_lofo_rejects_missing_and_non_finite_primary_features(
        self, mutator, expected_msg
    ):
        candidates = _make_synthetic_lofo_dataset(tb_helpful=True, high_tpms_snr=True)
        mutator(candidates[0])
        with pytest.raises(ValueError, match=expected_msg):
            evaluate_lofo_model(candidates, PRIMARY_FEATURES)
        with pytest.raises(ValueError, match=expected_msg):
            run_lofo_benchmark(candidates)

    @pytest.mark.parametrize(
        "mutator",
        [
            lambda c: c.pop("tb_stack_grad_mean"),
            lambda c: c.__setitem__("tb_stack_trans_ratio_mean", None),
            lambda c: c.__setitem__("tb_stack_trans_ratio_mean", float("nan")),
            lambda c: c.__setitem__("tb_stack_grad_mean", float("-inf")),
            lambda c: c.__setitem__("tb_stack_grad_mean", "not-a-float"),
        ],
    )
    def test_run_lofo_benchmark_handles_partial_and_non_finite_topobridge_features(
        self, mutator
    ):
        candidates = _make_synthetic_lofo_dataset(tb_helpful=True, high_tpms_snr=True)
        mutator(candidates[-1])
        report = run_lofo_benchmark(candidates, include_standalone_diagnostic=True)
        assert report["models"]["wetted_area_only"] is not None
        assert report["models"]["baseline_3f"] is not None
        assert report["models"]["baseline_3f_plus_tb_stack"] is None
        assert report["models"]["standalone_topobridge_diagnostic"] is None
        assert (
            report["gate_verdict"]["checks"]["multi_slice_features_available"] is False
        )

    def test_run_lofo_benchmark_full_parity_with_naive_ridge_and_spearman(self):
        candidates = _make_synthetic_lofo_dataset(tb_helpful=True, high_tpms_snr=True)
        report = run_lofo_benchmark(
            candidates,
            solver_fidelity="navier_stokes_cht",
            alpha=1.5,
            include_standalone_diagnostic=True,
        )
        y = np.asarray(
            [float(c["hotspot_temp_k"]) for c in candidates], dtype=np.float64
        )
        expected_raw_rho = spearman_rho(
            [float(c["wetted_area_cm2"]) for c in candidates],
            y,
        )
        assert report["raw_wetted_area_spearman_rho"] == pytest.approx(
            expected_raw_rho, abs=1e-12
        )

        model_features = {
            "wetted_area_only": WETTED_AREA_ONLY_FEATURES,
            "baseline_3f": PRIMARY_FEATURES,
            "baseline_3f_plus_tb_stack": COMBINED_FEATURES,
            "standalone_topobridge_diagnostic": TOPOBRIDGE_STACK_FEATURES,
        }
        for model_key, features in model_features.items():
            model_report = report["models"][model_key]
            assert model_report is not None
            actual_preds = np.asarray(
                [row["predicted_temp_k"] for row in model_report["predictions"]],
                dtype=np.float64,
            )
            ref_preds = self._naive_lofo_predictions(candidates, features, alpha=1.5)
            np.testing.assert_allclose(actual_preds, ref_preds, atol=1e-12, rtol=1e-12)
            assert model_report["lofo_mae_k"] == pytest.approx(
                float(np.mean(np.abs(y - ref_preds))), abs=1e-12
            )
            assert model_report["lofo_spearman_rho"] == pytest.approx(
                spearman_rho(y, ref_preds), abs=1e-12
            )

    @staticmethod
    def _valid_gate_verdict() -> dict[str, Any]:
        return {
            "verdict": "PASS",
            "gate_passed": True,
            "promotion_status": "PROMOTION_ALLOWED",
            "secondary_ranking_enabled": True,
            "solver_fidelity": "navier_stokes_cht",
            "w_without_minus_with_vs_baseline_3f_k": 1.2,
            "w_without_minus_with_vs_wetted_area_k": 0.8,
            "spearman_rho_delta_vs_baseline_3f": 0.15,
            "worst_family_regression_vs_baseline_3f_k": 0.0,
            "worst_family_regression_vs_wetted_area_k": 0.0,
            "tpms_slice_snr": {"theta_std_snr": 2.5, "grad_mean_snr": 2.1},
        }

    def test_verify_gate_artifact_accepts_valid_allowlisted_verdict(self):
        ok, reasons = verify_gate_artifact(self._valid_gate_verdict())
        assert ok is True
        assert reasons == []

    @pytest.mark.parametrize(
        "bad_value",
        [
            "NaN",
            float("nan"),
            "inf",
            "-inf",
            float("inf"),
            float("-inf"),
            True,
            False,
            "not-a-number",
            {"nested": 1.0},
            [1.0],
        ],
    )
    @pytest.mark.parametrize(
        "field_name",
        [
            "w_without_minus_with_vs_baseline_3f_k",
            "w_without_minus_with_vs_wetted_area_k",
            "spearman_rho_delta_vs_baseline_3f",
            "worst_family_regression_vs_baseline_3f_k",
            "worst_family_regression_vs_wetted_area_k",
        ],
    )
    def test_verify_gate_artifact_rejects_non_finite_and_invalid_numeric_fields(
        self, field_name, bad_value
    ):
        artifact = self._valid_gate_verdict()
        artifact[field_name] = bad_value
        ok, reasons = verify_gate_artifact(artifact)
        assert ok is False
        assert len(reasons) >= 1

    @pytest.mark.parametrize(
        "bad_snr",
        [
            "NaN",
            float("nan"),
            "inf",
            "-inf",
            float("inf"),
            float("-inf"),
            True,
            False,
            "high",
            [2.0],
        ],
    )
    @pytest.mark.parametrize("snr_key", ["theta_std_snr", "grad_mean_snr"])
    def test_verify_gate_artifact_rejects_non_finite_and_invalid_snr_values(
        self, snr_key, bad_snr
    ):
        artifact = self._valid_gate_verdict()
        artifact["tpms_slice_snr"][snr_key] = bad_snr
        ok, reasons = verify_gate_artifact(artifact)
        assert ok is False
        assert any("SNR" in r for r in reasons)

    @pytest.mark.parametrize(
        "bad_snr_container",
        [None, "high", 2.5, [2.5, 2.5], True],
    )
    def test_verify_gate_artifact_rejects_non_dict_tpms_slice_snr(
        self, bad_snr_container
    ):
        artifact = self._valid_gate_verdict()
        artifact["tpms_slice_snr"] = bad_snr_container
        ok, reasons = verify_gate_artifact(artifact)
        assert ok is False
        assert any("SNR" in r for r in reasons)

    @pytest.mark.parametrize("bad_artifact", ["PASS", 123, [1, 2], True])
    def test_verify_gate_artifact_rejects_non_dict_gate_artifact(self, bad_artifact):
        ok, reasons = verify_gate_artifact(bad_artifact)
        assert ok is False
        assert reasons == ["Invalid gate artifact structure."]

    def test_verify_gate_artifact_rejects_negative_regression_values(self):
        for field_name in (
            "worst_family_regression_vs_baseline_3f_k",
            "worst_family_regression_vs_wetted_area_k",
        ):
            artifact = self._valid_gate_verdict()
            artifact[field_name] = -0.5
            ok, reasons = verify_gate_artifact(artifact)
            assert ok is False
            assert any("regression" in r.lower() for r in reasons)

    def test_verify_gate_artifact_enforces_status_flag_allowlists(self):
        # Omitted promotion_status
        no_promo = self._valid_gate_verdict()
        del no_promo["promotion_status"]
        ok, reasons = verify_gate_artifact(no_promo)
        assert ok is False
        assert any("promotion_status" in r for r in reasons)

        # Unexpected promotion_status
        bad_promo = self._valid_gate_verdict()
        bad_promo["promotion_status"] = "UNKNOWN"
        ok, reasons = verify_gate_artifact(bad_promo)
        assert ok is False
        assert any("promotion_status" in r for r in reasons)

        # Omitted secondary_ranking_enabled
        no_sec = self._valid_gate_verdict()
        del no_sec["secondary_ranking_enabled"]
        ok, reasons = verify_gate_artifact(no_sec)
        assert ok is False
        assert any("secondary_ranking_enabled" in r for r in reasons)

        # Non-boolean truthy secondary_ranking_enabled
        truthy_sec = self._valid_gate_verdict()
        truthy_sec["secondary_ranking_enabled"] = "true"
        ok, reasons = verify_gate_artifact(truthy_sec)
        assert ok is False
        assert any("secondary_ranking_enabled" in r for r in reasons)

    def test_verify_gate_artifact_rejects_all_nan_bypass_payload(self):
        crafted = {
            "verdict": "PASS",
            "gate_passed": True,
            "solver_fidelity": "navier_stokes_cht",
            "w_without_minus_with_vs_baseline_3f_k": "NaN",
            "w_without_minus_with_vs_wetted_area_k": "NaN",
            "spearman_rho_delta_vs_baseline_3f": "NaN",
            "worst_family_regression_vs_baseline_3f_k": "NaN",
            "worst_family_regression_vs_wetted_area_k": "NaN",
            "tpms_slice_snr": {"theta_std_snr": "NaN", "grad_mean_snr": "NaN"},
        }
        ok, reasons = verify_gate_artifact(crafted)
        assert ok is False
        assert len(reasons) >= 8


class TestCLISubcommands:
    def _run_cli(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, "-m", "topobridge.cli", *args],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )

    def test_cli_stack_deterministic_on_real_artifact(self, tmp_path):
        vel = REPO_ROOT / "01_diamond_velocity_field.npz"
        prov = REPO_ROOT / "candidate01_provenance.json"
        if not (vel.exists() and prov.exists()):
            pytest.skip("Real Stage 4 velocity artifact not present in repo root.")

        out1 = tmp_path / "stack1"
        out2 = tmp_path / "stack2"

        r1 = self._run_cli(
            "stack",
            "--velocity-field",
            str(vel),
            "--provenance",
            str(prov),
            "--slice-indices",
            "10,25,40",
            "--output",
            str(out1),
        )
        r2 = self._run_cli(
            "stack",
            "--velocity-field",
            str(vel),
            "--provenance",
            str(prov),
            "--slice-indices",
            "10,25,40",
            "--output",
            str(out2),
        )
        assert r1.returncode == 0, r1.stderr
        assert r2.returncode == 0, r2.stderr

        m1 = json.loads((out1 / "manifest.json").read_text(encoding="utf-8"))
        m2 = json.loads((out2 / "manifest.json").read_text(encoding="utf-8"))
        assert m1["stack_sha256"] == m2["stack_sha256"]
        assert m1["bridge_run_sha256"] == m2["bridge_run_sha256"]

    def test_cli_benchmark_and_select_end_to_end(self, tmp_path):
        candidates = _make_synthetic_lofo_dataset(tb_helpful=True, high_tpms_snr=True)
        dataset_path = tmp_path / "dataset.json"
        dataset_path.write_text(
            json.dumps({"solver_fidelity": "surrogate", "candidates": candidates}),
            encoding="utf-8",
        )
        report_path = tmp_path / "report.json"

        r_bm = self._run_cli(
            "benchmark", str(dataset_path), "--output", str(report_path)
        )
        assert r_bm.returncode == 0, r_bm.stderr
        report = json.loads(report_path.read_text(encoding="utf-8"))
        assert report["gate_verdict"]["verdict"] == "FAIL"

        sel_path = tmp_path / "selection.json"
        r_sel = self._run_cli(
            "select",
            str(dataset_path),
            "--gate-artifact",
            str(report_path),
            "--enable-secondary-topobridge",
            "--output",
            str(sel_path),
        )
        assert r_sel.returncode == 0, r_sel.stderr
        sel = json.loads(sel_path.read_text(encoding="utf-8"))
        assert sel["secondary_topobridge_applied"] is False

        # Standalone TopoBridge selection must exit with code 2 (BLOCKED)
        r_block_standalone = self._run_cli(
            "select",
            str(dataset_path),
            "--feature-mode",
            "standalone_topobridge",
        )
        assert r_block_standalone.returncode == 2
        assert "BLOCKED" in r_block_standalone.stderr

        # Single-slice TPMS ranking must exit with code 2 (BLOCKED)
        r_block_single = self._run_cli(
            "select",
            str(dataset_path),
            "--features",
            "wetted_area_cm2,porosity,log10_r_h,theta_std",
        )
        assert r_block_single.returncode == 2
        assert "BLOCKED" in r_block_single.stderr

    def test_cli_select_rejects_nan_string_and_bare_json_constants_in_gate_artifact(
        self, tmp_path
    ):
        candidates = _make_synthetic_lofo_dataset(tb_helpful=True, high_tpms_snr=True)
        cand_path = tmp_path / "candidates.json"
        train_path = tmp_path / "training_candidates.json"
        cand_path.write_text(
            json.dumps({"candidates": candidates[:4]}), encoding="utf-8"
        )
        train_path.write_text(
            json.dumps({"candidates": candidates[4:]}), encoding="utf-8"
        )

        # 1. Valid JSON containing string "NaN" and omitted allowlist flags must keep
        # secondary ranking disabled.
        gate_nan_str = tmp_path / "gate_nan_str.json"
        gate_nan_str.write_text(
            json.dumps(
                {
                    "verdict": "PASS",
                    "gate_passed": True,
                    "solver_fidelity": "navier_stokes_cht",
                    "w_without_minus_with_vs_baseline_3f_k": "NaN",
                    "w_without_minus_with_vs_wetted_area_k": "NaN",
                    "spearman_rho_delta_vs_baseline_3f": "NaN",
                    "worst_family_regression_vs_baseline_3f_k": "NaN",
                    "worst_family_regression_vs_wetted_area_k": "NaN",
                    "tpms_slice_snr": {"theta_std_snr": "NaN", "grad_mean_snr": "NaN"},
                }
            ),
            encoding="utf-8",
        )
        out_path = tmp_path / "selection_nan_str.json"
        r_str = self._run_cli(
            "select",
            str(cand_path),
            "--training-candidates",
            str(train_path),
            "--gate-artifact",
            str(gate_nan_str),
            "--enable-secondary-topobridge",
            "--output",
            str(out_path),
        )
        assert r_str.returncode == 0, r_str.stderr
        sel = json.loads(out_path.read_text(encoding="utf-8"))
        assert sel["secondary_topobridge_applied"] is False
        assert len(sel["secondary_disabled_reasons"]) >= 1

        # 2. Non-standard JSON bare NaN / Infinity / -Infinity constants must be
        # rejected at parse time.
        for constant in ("NaN", "Infinity", "-Infinity"):
            gate_bare = tmp_path / f"gate_bare_{constant}.json"
            gate_bare.write_text(
                "{\n"
                '  "verdict": "PASS",\n'
                '  "gate_passed": true,\n'
                '  "promotion_status": "PROMOTION_ALLOWED",\n'
                '  "secondary_ranking_enabled": true,\n'
                '  "solver_fidelity": "navier_stokes_cht",\n'
                f'  "w_without_minus_with_vs_baseline_3f_k": {constant},\n'
                '  "w_without_minus_with_vs_wetted_area_k": 0.5,\n'
                '  "spearman_rho_delta_vs_baseline_3f": 0.1,\n'
                '  "worst_family_regression_vs_baseline_3f_k": 0.0,\n'
                '  "worst_family_regression_vs_wetted_area_k": 0.0,\n'
                '  "tpms_slice_snr": {"theta_std_snr": 2.0, "grad_mean_snr": 2.0}\n'
                "}\n",
                encoding="utf-8",
            )
            r_bare = self._run_cli(
                "select",
                str(cand_path),
                "--training-candidates",
                str(train_path),
                "--gate-artifact",
                str(gate_bare),
                "--enable-secondary-topobridge",
            )
            assert r_bare.returncode == 1
            assert "Non-standard JSON constant" in r_bare.stderr


def _make_turbulent_dw_17_dataset() -> list[dict[str, Any]]:
    """Deterministic 17-candidate turbulent_dw Darcy benchmark across 5 families.

    Models the core Experiment C aliasing structure:
      - `straight_channel` (including optimal `straight_ch_20_d50`) has zero
        transverse flow (`tb_stack_theta_std_mean == 0.0`).
      - `serpentine` (worst thermal family) has unidirectional lateral flow in
        bends (`tb_stack_theta_std_mean ~ 0.0002`), aliasing with straight
        channels when `tb_stack_theta_std_mean` is included in cross-family Ridge.
      - `log10_d_h_mm` and `log10_pe_wall` capture within-family convective
        scaling that improves LOFO MAE with 0.00 K worst-family regression.
    """
    specs = [
        # (id, family, is_tpms, area, por, log_rh, d_h, pe_wall,
        #  theta_std, grad, trans)
        (
            "straight_ch_20_d50",
            "straight_channel",
            False,
            34.0,
            0.55,
            -0.58,
            -0.35,
            3.15,
            0.0,
            0.0,
            1e-8,
        ),
        (
            "straight_ch_16_d50",
            "straight_channel",
            False,
            27.0,
            0.44,
            -0.40,
            0.15,
            2.55,
            0.0,
            0.0,
            1e-8,
        ),
        (
            "straight_ch_12_d50",
            "straight_channel",
            False,
            22.0,
            0.52,
            -0.22,
            -0.15,
            2.85,
            0.0,
            0.0,
            1e-8,
        ),
        (
            "straight_ch_08_d50",
            "straight_channel",
            False,
            18.0,
            0.38,
            -0.05,
            0.35,
            2.25,
            0.0,
            0.0,
            1e-8,
        ),
        (
            "serpentine_01",
            "serpentine",
            False,
            16.0,
            0.42,
            0.12,
            0.30,
            2.30,
            0.00015,
            0.02,
            0.002,
        ),
        (
            "serpentine_02",
            "serpentine",
            False,
            14.0,
            0.32,
            0.24,
            0.45,
            2.10,
            0.00028,
            0.02,
            0.002,
        ),
        (
            "serpentine_03",
            "serpentine",
            False,
            12.0,
            0.36,
            0.36,
            0.60,
            1.90,
            0.00045,
            0.02,
            0.002,
        ),
        (
            "pin_fin_01",
            "pin_fin",
            False,
            25.0,
            0.58,
            -0.34,
            -0.30,
            3.10,
            0.90,
            0.40,
            0.14,
        ),
        (
            "pin_fin_02",
            "pin_fin",
            False,
            21.5,
            0.43,
            -0.19,
            0.20,
            2.50,
            0.85,
            0.36,
            0.12,
        ),
        (
            "pin_fin_03",
            "pin_fin",
            False,
            18.0,
            0.50,
            -0.04,
            0.05,
            2.65,
            0.80,
            0.32,
            0.10,
        ),
        (
            "diamond_01",
            "diamond_tpms",
            True,
            26.0,
            0.52,
            -0.38,
            -0.25,
            3.05,
            1.35,
            0.72,
            0.28,
        ),
        (
            "diamond_02",
            "diamond_tpms",
            True,
            22.5,
            0.57,
            -0.23,
            0.25,
            2.45,
            1.28,
            0.66,
            0.25,
        ),
        (
            "diamond_03",
            "diamond_tpms",
            True,
            19.5,
            0.41,
            -0.08,
            -0.05,
            2.75,
            1.20,
            0.60,
            0.22,
        ),
        (
            "diamond_04",
            "diamond_tpms",
            True,
            16.5,
            0.48,
            0.07,
            0.40,
            2.15,
            1.12,
            0.54,
            0.19,
        ),
        (
            "gyroid_01",
            "gyroid_tpms",
            True,
            25.0,
            0.49,
            -0.32,
            -0.20,
            3.00,
            1.42,
            0.76,
            0.30,
        ),
        (
            "gyroid_02",
            "gyroid_tpms",
            True,
            21.5,
            0.55,
            -0.17,
            0.22,
            2.48,
            1.34,
            0.69,
            0.26,
        ),
        (
            "gyroid_03",
            "gyroid_tpms",
            True,
            18.0,
            0.40,
            -0.02,
            0.10,
            2.60,
            1.26,
            0.62,
            0.23,
        ),
    ]
    rows: list[dict[str, Any]] = []
    for (
        cid,
        fam,
        is_tpms,
        area,
        por,
        log_rh,
        d_h,
        pe_wall,
        theta_std,
        grad,
        trans,
    ) in specs:
        # True thermal physics driven by physical/hydraulic descriptors;
        # serpentine has a strong thermal penalty despite near-zero theta_std.
        fam_penalty = 14.0 if fam == "serpentine" else 0.0
        hotspot_temp = (
            122.0
            - 1.80 * area
            - 4.0 * por
            + 4.0 * log_rh
            + 10.0 * d_h
            - 8.0 * pe_wall
            + fam_penalty
        )
        rows.append(
            {
                "candidate_id": cid,
                "family": fam,
                "is_tpms": is_tpms,
                "wetted_area_cm2": area,
                "porosity": por,
                "log10_r_h": log_rh,
                "log10_d_h_mm": d_h,
                "log10_pe_wall": pe_wall,
                "tb_stack_theta_std_mean": theta_std,
                "tb_stack_grad_mean": grad,
                "tb_stack_trans_ratio_mean": trans,
                "hotspot_temp_k": float(hotspot_temp),
            }
        )
    return rows


class TestBaseline3fDarcyAdoptionAndNSCHTGate:
    def test_combined_and_stack_features_exclude_tb_stack_theta_std_mean(self):
        assert PRIMARY_FEATURES == ("wetted_area_cm2", "porosity", "log10_r_h")
        assert ALIASING_FLOW_ANGLE_FEATURE == "tb_stack_theta_std_mean"
        assert ALIASING_FLOW_ANGLE_FEATURE not in TOPOBRIDGE_STACK_FEATURES
        assert ALIASING_FLOW_ANGLE_FEATURE not in COMBINED_FEATURES
        assert (*PRIMARY_FEATURES, "log10_d_h_mm") == BASELINE_3F_PLUS_D_H_FEATURES
        assert (*PRIMARY_FEATURES, "log10_pe_wall") == BASELINE_3F_PLUS_PE_WALL_FEATURES
        assert set(WITHIN_FAMILY_FEATURE_PRESETS.keys()) == {
            "baseline_3f",
            "baseline_3f_plus_log10_d_h_mm",
            "baseline_3f_plus_log10_pe_wall",
        }
        assert resolve_feature_preset("log10_d_h_mm") == (
            "baseline_3f_plus_log10_d_h_mm",
            BASELINE_3F_PLUS_D_H_FEATURES,
        )
        assert resolve_feature_preset("baseline_3f+log10_pe_wall") == (
            "baseline_3f_plus_log10_pe_wall",
            BASELINE_3F_PLUS_PE_WALL_FEATURES,
        )
        with pytest.raises(ValueError, match="Unknown feature preset"):
            resolve_feature_preset("nonexistent_preset")

    def test_turbulent_dw_17_candidate_benchmark_uses_baseline_3f_with_zero_regret(
        self,
    ):
        candidates = _make_turbulent_dw_17_dataset()
        assert len(candidates) == 17

        report = run_lofo_benchmark(candidates, solver_fidelity="turbulent_dw")
        b3f = report["models"]["baseline_3f"]
        gv = report["gate_verdict"]

        assert report["default_selector"] == "baseline_3f"
        assert report["default_features"] == list(PRIMARY_FEATURES)
        assert report["topobridge_stack_encoding_skipped"] is True
        assert b3f["global_top1_regret_k"] == pytest.approx(0.0)
        assert b3f["global_top1_selected_id"] == "straight_ch_20_d50"
        assert b3f["lofo_spearman_rho"] >= 0.71
        assert gv["verdict"] == "FAIL"
        assert gv["promotion_status"] == "PROMOTION_BLOCKED"
        assert gv["secondary_ranking_enabled"] is False
        assert any(
            "tb_stack_theta_std_mean" in w for w in report["diagnostic_warnings"]
        )

    @pytest.mark.parametrize("alpha", [0.01, 0.1, 1.0, 10.0, 100.0])
    def test_removing_theta_std_avoids_straight_channel_aliasing_across_alphas(
        self, alpha
    ):
        candidates = _make_turbulent_dw_17_dataset()
        b3f = evaluate_lofo_model(
            candidates,
            PRIMARY_FEATURES,
            alpha=alpha,
            solver_fidelity="turbulent_dw",
        )
        with pytest.warns(UserWarning, match="tb_stack_theta_std_mean"):
            with_theta = evaluate_lofo_model(
                candidates,
                (*PRIMARY_FEATURES, ALIASING_FLOW_ANGLE_FEATURE),
                alpha=alpha,
                solver_fidelity="turbulent_dw",
            )
        assert b3f["global_top1_regret_k"] == pytest.approx(0.0)
        assert b3f["global_top1_selected_id"] == "straight_ch_20_d50"
        # Adding tb_stack_theta_std_mean biases held-out straight_channel
        # predictions upward (warmer) by aliasing them with serpentine bends.
        b3f_sc_bias = float(
            np.mean(
                [
                    p["predicted_temp_k"] - p["actual_temp_k"]
                    for p in b3f["predictions"]
                    if p["family"] == "straight_channel"
                ]
            )
        )
        theta_sc_bias = float(
            np.mean(
                [
                    p["predicted_temp_k"] - p["actual_temp_k"]
                    for p in with_theta["predictions"]
                    if p["family"] == "straight_channel"
                ]
            )
        )
        assert theta_sc_bias > b3f_sc_bias

    def test_within_family_presets_pass_with_zero_regret_and_zero_regression(self):
        candidates = _make_turbulent_dw_17_dataset()
        report = run_lofo_benchmark(
            candidates,
            solver_fidelity="turbulent_dw",
            within_family_presets=(
                "baseline_3f_plus_log10_d_h_mm",
                "baseline_3f_plus_log10_pe_wall",
            ),
        )
        b3f = report["models"]["baseline_3f"]
        wf = report["within_family_presets"]

        assert PRIMARY_FEATURES == ("wetted_area_cm2", "porosity", "log10_r_h")
        for preset_name in (
            "baseline_3f_plus_log10_d_h_mm",
            "baseline_3f_plus_log10_pe_wall",
        ):
            rep = wf[preset_name]
            assert rep["global_top1_regret_k"] == pytest.approx(0.0)
            assert rep["worst_family_regression_vs_baseline_3f_k"] == pytest.approx(0.0)
            assert rep["lofo_mae_k"] < b3f["lofo_mae_k"]

        # select_candidates supports within-family presets without changing baseline_3f
        train = [c for c in candidates if c["family"] != "straight_channel"]
        test = [c for c in candidates if c["family"] == "straight_channel"]
        for preset_name, expected_feats in (
            ("baseline_3f_plus_log10_d_h_mm", BASELINE_3F_PLUS_D_H_FEATURES),
            ("baseline_3f_plus_log10_pe_wall", BASELINE_3F_PLUS_PE_WALL_FEATURES),
        ):
            sel = select_candidates(
                test,
                training_candidates=train,
                feature_preset=preset_name,
                solver_fidelity="turbulent_dw",
            )
            assert sel["default_selector"] == "baseline_3f"
            assert sel["primary_features_used"] == list(PRIMARY_FEATURES)
            assert sel["feature_preset_used"] == preset_name
            assert sel["within_family_preset_applied"] is True
            assert sel["within_family_features_used"] == list(expected_feats)
            assert sel["selected_top_candidate_id"] == "straight_ch_20_d50"
            assert sel["topobridge_stack_encoding_skipped"] is True
            assert sel["secondary_topobridge_applied"] is False

    @pytest.mark.parametrize(
        "bad_fidelity",
        [
            "turbulent_dw",
            "darcy",
            "darcy_surrogate",
            "surrogate",
            "EXPLORATORY_DARCY",
            "Navier_Stokes_CHT",
            "",
            None,
        ],
    )
    def test_strict_navier_stokes_cht_gate_rejects_non_cht_fidelities(
        self, bad_fidelity
    ):
        assert should_encode_topobridge_stack(bad_fidelity) is False
        assert should_encode_topobridge_stack("navier_stokes_cht") is True

        candidates = _make_synthetic_lofo_dataset(tb_helpful=True, high_tpms_snr=True)
        ns_report = run_lofo_benchmark(candidates, solver_fidelity="navier_stokes_cht")
        assert ns_report["gate_verdict"]["verdict"] == "PASS"

        # evaluate_promotion_gate rejects non-CHT fidelity even with passing metrics
        gv_blocked = evaluate_promotion_gate(
            solver_fidelity=bad_fidelity,  # type: ignore[arg-type]
            wetted_area_report=ns_report["models"]["wetted_area_only"],
            baseline_3f_report=ns_report["models"]["baseline_3f"],
            combined_report=ns_report["models"]["baseline_3f_plus_tb_stack"],
            tpms_slice_snr={"theta_std_snr": 2.5, "grad_mean_snr": 2.5},
        )
        assert gv_blocked["verdict"] == "FAIL"
        assert gv_blocked["promotion_status"] == "PROMOTION_BLOCKED"
        assert gv_blocked["secondary_ranking_enabled"] is False
        assert gv_blocked["checks"]["solver_fidelity_is_navier_stokes_cht"] is False

        # select_candidates rejects non-CHT solver_fidelity even with a passing artifact
        if bad_fidelity is not None:
            sel = select_candidates(
                candidates[:4],
                training_candidates=candidates[4:],
                gate_artifact=ns_report,
                enable_secondary_topobridge=True,
                solver_fidelity=bad_fidelity,
            )
            assert sel["secondary_topobridge_applied"] is False
            assert sel["topobridge_stack_encoding_skipped"] is True
            assert any(
                "navier_stokes_cht" in r for r in sel["secondary_disabled_reasons"]
            )

    def test_verify_gate_artifact_rejects_outer_vs_inner_solver_fidelity_mismatch(
        self,
    ):
        candidates = _make_synthetic_lofo_dataset(tb_helpful=True, high_tpms_snr=True)
        ns_report = run_lofo_benchmark(candidates, solver_fidelity="navier_stokes_cht")
        tampered = dict(ns_report)
        tampered["solver_fidelity"] = "turbulent_dw"

        ok, reasons = verify_gate_artifact(tampered)
        assert ok is False
        assert any("top-level solver_fidelity" in r for r in reasons)

    def test_diagnostic_warnings_for_theta_std_on_darcy_and_surrogate_fields(self):
        candidates = _make_turbulent_dw_17_dataset()
        requested = [*PRIMARY_FEATURES, ALIASING_FLOW_ANGLE_FEATURE]

        # 1. select_candidates emits UserWarning and records diagnostic_warnings
        with pytest.warns(UserWarning, match="tb_stack_theta_std_mean"):
            sel = select_candidates(
                candidates[:4],
                training_candidates=candidates[4:],
                requested_features=requested,
                solver_fidelity="turbulent_dw",
            )
        assert len(sel["diagnostic_warnings"]) == 1
        assert "turbulent_dw" in sel["diagnostic_warnings"][0]

        # 2. run_lofo_benchmark emits UserWarning when explicitly requested on surrogate
        with pytest.warns(UserWarning, match="tb_stack_theta_std_mean"):
            report = run_lofo_benchmark(
                candidates,
                solver_fidelity="surrogate",
                requested_features=requested,
            )
        assert len(report["diagnostic_warnings"]) == 1
        assert "surrogate" in report["diagnostic_warnings"][0]

        # 3. No Darcy/surrogate warning when solver_fidelity is navier_stokes_cht
        sel_cht = select_candidates(
            candidates[:4],
            training_candidates=candidates[4:],
            requested_features=requested,
            solver_fidelity="navier_stokes_cht",
        )
        assert sel_cht["diagnostic_warnings"] == []

        # 4. Standalone tb_stack_theta_std_mean remains strictly blocked
        with pytest.raises(StandaloneTopoBridgeBlockedError):
            select_candidates(
                candidates[:4],
                requested_features=[ALIASING_FLOW_ANGLE_FEATURE],
                solver_fidelity="turbulent_dw",
            )

    def test_cli_benchmark_and_select_with_within_family_presets(self, tmp_path):
        candidates = _make_turbulent_dw_17_dataset()
        dataset_path = tmp_path / "turbulent_dw.json"
        dataset_path.write_text(
            json.dumps({"solver_fidelity": "turbulent_dw", "candidates": candidates}),
            encoding="utf-8",
        )
        report_path = tmp_path / "bm_report.json"

        r_bm = subprocess.run(
            [
                sys.executable,
                "-m",
                "topobridge.cli",
                "benchmark",
                str(dataset_path),
                "--within-family-presets",
                "baseline_3f_plus_log10_d_h_mm,baseline_3f_plus_log10_pe_wall",
                "--output",
                str(report_path),
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert r_bm.returncode == 0, r_bm.stderr
        report = json.loads(report_path.read_text(encoding="utf-8"))
        assert report["default_selector"] == "baseline_3f"
        assert report["models"]["baseline_3f"]["global_top1_regret_k"] == 0.0
        assert "baseline_3f_plus_log10_d_h_mm" in report["within_family_presets"]
        assert "baseline_3f_plus_log10_pe_wall" in report["within_family_presets"]

        train_path = tmp_path / "train.json"
        test_path = tmp_path / "test.json"
        train_path.write_text(
            json.dumps(
                {
                    "candidates": [
                        c for c in candidates if c["family"] != "straight_channel"
                    ]
                }
            ),
            encoding="utf-8",
        )
        test_path.write_text(
            json.dumps(
                {
                    "candidates": [
                        c for c in candidates if c["family"] == "straight_channel"
                    ]
                }
            ),
            encoding="utf-8",
        )
        sel_path = tmp_path / "sel_preset.json"
        r_sel = subprocess.run(
            [
                sys.executable,
                "-m",
                "topobridge.cli",
                "select",
                str(test_path),
                "--training-candidates",
                str(train_path),
                "--feature-preset",
                "baseline_3f_plus_log10_d_h_mm",
                "--solver-fidelity",
                "turbulent_dw",
                "--output",
                str(sel_path),
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert r_sel.returncode == 0, r_sel.stderr
        sel = json.loads(sel_path.read_text(encoding="utf-8"))
        assert sel["feature_preset_used"] == "baseline_3f_plus_log10_d_h_mm"
        assert sel["within_family_preset_applied"] is True
        assert sel["selected_top_candidate_id"] == "straight_ch_20_d50"
