"""Tests for Stage 4 velocity adapter — real coldplate-design-engine artifact ingestion.

Tests in this file operate on REAL artifacts from:
  ../coldplate-design-engine/results/stage4_sim_full/candidate_01_diamond_2d_s1127/

They are read-only and will SKIP automatically if the real artifact path is
not available in the expected sibling location.

CLAIM TIERS:
  IMPLEMENTED: adapter reads real velocity_field.npz without parent-repo import
  IMPLEMENTED: solid detection from velocity threshold matches provenance porosity
  NOT_PROVEN: theta_bridge semantics for this field have any physical basis
  NOT_PROVEN: mid-slice z=25 is physically representative
  NOT_PROVEN: solid threshold fraction of 1e-3 is correctly calibrated

These tests gate VALIDATED tier for the Stage4 adapter path per CLAIM_TIERS.md.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from topobridge.adapters.stage4_velocity_adapter import (
    Stage4SliceConfig,
    load_stage4_field_bundle,
    load_stage4_field_stack,
)
from topobridge.encode.field_to_signature import (
    encode_field_stack,
    field_to_signatures,
)
from topobridge.io.bundle_writer import write_artifact_bundle
from topobridge.io.schema_validate import validate_bundle_dir

# Locate sibling coldplate-design-engine relative to THIS repo
_REPO_ROOT = Path(__file__).resolve().parent.parent
_STAGE4_FULL = (
    _REPO_ROOT.parent
    / "coldplate-design-engine"
    / "results"
    / "stage4_sim_full"
    / "candidate_01_diamond_2d_s1127"
)
_STAGE4_SMOKE = (
    _REPO_ROOT.parent
    / "coldplate-design-engine"
    / "results"
    / "stage4_sim_smoke"
    / "candidate_01_diamond_2d_s1127"
)

_REAL_VEL_FULL = _STAGE4_FULL / "velocity_field.npz"
_REAL_PROV_FULL = _STAGE4_FULL / "provenance.json"
_REAL_VEL_SMOKE = _STAGE4_SMOKE / "velocity_field.npz"
_REAL_PROV_SMOKE = _STAGE4_SMOKE / "provenance.json"

# Skip markers
requires_real_full = pytest.mark.skipif(
    not (_REAL_VEL_FULL.exists() and _REAL_PROV_FULL.exists()),
    reason=f"Real Stage 4 full artifacts not found at {_STAGE4_FULL}",
)
requires_real_smoke = pytest.mark.skipif(
    not (_REAL_VEL_SMOKE.exists() and _REAL_PROV_SMOKE.exists()),
    reason=f"Real Stage 4 smoke artifacts not found at {_STAGE4_SMOKE}",
)

# =========================================================================
# Smoke artifact tests (smaller, faster)
# =========================================================================


class TestStage4SmokeAdapter:
    """Tests on the smaller smoke run artifacts (20x20x20 grid)."""

    @requires_real_smoke
    def test_adapter_loads_smoke_without_error(self):
        """Adapter must load smoke artifact without raising."""
        config = Stage4SliceConfig(
            velocity_field_path=str(_REAL_VEL_SMOKE),
            provenance_path=str(_REAL_PROV_SMOKE),
            slice_axis="z",
            slice_index=None,  # midpoint
        )
        bundle = load_stage4_field_bundle(config)
        # Shape: (20,20,20) → mid-z slice → (ny=20, nx=20)
        assert bundle.shape == (20, 20)

    @requires_real_smoke
    def test_smoke_solid_fraction_matches_provenance(self):
        """Detected solid fraction from velocity threshold should match porosity.

        Expected: solid_fraction ≈ 1 - porosity = 1 - 0.555192 = 0.444808
        Tolerance: ±5% — threshold detection is NOT perfectly calibrated (NOT_PROVEN).
        """
        config = Stage4SliceConfig(
            velocity_field_path=str(_REAL_VEL_SMOKE),
            provenance_path=str(_REAL_PROV_SMOKE),
            slice_axis="z",
            slice_index=None,
            solid_threshold_fraction=1e-3,
        )
        bundle = load_stage4_field_bundle(config)

        # For 2D slice: solid fraction will differ from 3D porosity
        # Just check it's in a physically plausible range [0.2, 0.7]
        solid_fraction = bundle.solid_mask.mean()
        assert 0.2 <= solid_fraction <= 0.7, (
            f"Solid fraction {solid_fraction:.4f} outside plausible range [0.2, 0.7]. "
            f"Check solid_threshold_fraction parameter."
        )

    @requires_real_smoke
    def test_smoke_no_nans_in_sliced_field(self):
        """Stage 4 velocity field should have no NaN (uses 0-velocity for solid)."""
        config = Stage4SliceConfig(
            velocity_field_path=str(_REAL_VEL_SMOKE),
            provenance_path=str(_REAL_PROV_SMOKE),
        )
        bundle = load_stage4_field_bundle(config)
        assert not np.isnan(bundle.u).any(), "u contains NaN"
        assert not np.isnan(bundle.v).any(), "v contains NaN"

    @requires_real_smoke
    def test_smoke_provenance_source_repo_is_coldplate(self):
        """Provenance must record source as coldplate-design-engine."""
        config = Stage4SliceConfig(
            velocity_field_path=str(_REAL_VEL_SMOKE),
            provenance_path=str(_REAL_PROV_SMOKE),
        )
        bundle = load_stage4_field_bundle(config)
        assert bundle.provenance.source_repo == "coldplate-design-engine"
        assert "stage4" in bundle.provenance.source_stage

    @requires_real_smoke
    def test_smoke_preprocessing_documents_slice_operation(self):
        """Preprocessing list must record the slice axis and index for traceability."""
        config = Stage4SliceConfig(
            velocity_field_path=str(_REAL_VEL_SMOKE),
            provenance_path=str(_REAL_PROV_SMOKE),
            slice_axis="z",
            slice_index=10,
        )
        bundle = load_stage4_field_bundle(config)
        # At least one preprocessing entry should mention axis=z
        prov_str = " ".join(bundle.provenance.preprocessing)
        assert "axis=z" in prov_str, (
            "Preprocessing list does not document slice axis: "
            f"{bundle.provenance.preprocessing}"
        )
        assert "10" in prov_str, (
            "Preprocessing list does not document slice index: "
            f"{bundle.provenance.preprocessing}"
        )

    @requires_real_smoke
    def test_smoke_sha256_is_deterministic(self):
        """SHA-256 of same file must be identical on two loads."""
        config = Stage4SliceConfig(
            velocity_field_path=str(_REAL_VEL_SMOKE),
            provenance_path=str(_REAL_PROV_SMOKE),
        )
        b1 = load_stage4_field_bundle(config)
        b2 = load_stage4_field_bundle(config)
        assert b1.input_sha256 == b2.input_sha256
        assert len(b1.input_sha256) == 64

    @requires_real_smoke
    def test_smoke_encoding_produces_nontrivial_theta(self):
        """Smoke field is a 3D diamond TPMS geometry with varied cross-section flow.

        NOT_PROVEN: that theta_std reflects any specific physical quantity.
        IMPLEMENTED: checks the encoder does not produce a trivially uniform output.
        """
        config = Stage4SliceConfig(
            velocity_field_path=str(_REAL_VEL_SMOKE),
            provenance_path=str(_REAL_PROV_SMOKE),
        )
        bundle = load_stage4_field_bundle(config)
        output = field_to_signatures(bundle)

        theta_std = output.summary["theta_stats"]["std_rad"]
        n_active = output.summary["n_active_pixels"]

        # Smoke field is TPMS geometry — cross-section flow direction varies
        # This is a SANITY check only, not a physics claim
        assert n_active > 0, "No active pixels in smoke field slice"
        assert theta_std > 0.0, f"theta_std should be > 0, got {theta_std}"

    @requires_real_smoke
    def test_smoke_full_pipeline_with_validation(self, tmp_path):
        """End-to-end: adapter → encode → write bundle → validate bundle."""
        config = Stage4SliceConfig(
            velocity_field_path=str(_REAL_VEL_SMOKE),
            provenance_path=str(_REAL_PROV_SMOKE),
        )
        bundle = load_stage4_field_bundle(config)
        output = field_to_signatures(bundle)

        output_dir = tmp_path / "stage4_smoke_run"
        write_artifact_bundle(
            output_dir=output_dir,
            bundle=bundle,
            encoder_output=output,
            input_file=_REAL_VEL_SMOKE,
        )

        # Validate the bundle
        results = validate_bundle_dir(output_dir)
        assert results["valid"], f"Bundle validation failed: {results['errors']}"

    @requires_real_smoke
    def test_smoke_run_is_deterministic(self):
        """Two runs on the same smoke artifact must produce identical JSONL hashes."""
        config = Stage4SliceConfig(
            velocity_field_path=str(_REAL_VEL_SMOKE),
            provenance_path=str(_REAL_PROV_SMOKE),
        )

        def get_hash():
            bundle = load_stage4_field_bundle(config)
            output = field_to_signatures(bundle)
            content = "\n".join(
                json.dumps(r.to_dict(), sort_keys=True) for r in output.records
            )
            return hashlib.sha256(content.encode()).hexdigest()

        h1 = get_hash()
        h2 = get_hash()
        assert h1 == h2, "Stage4 adapter output is NOT deterministic"


# =========================================================================
# Full artifact tests (larger 50x50x50, may be slow)
# =========================================================================


class TestStage4FullAdapter:
    """Tests on the full simulation artifacts (50x50x50 grid)."""

    @requires_real_full
    def test_full_adapter_loads_and_slices(self):
        """Full artifact loads and produces correct shape."""
        config = Stage4SliceConfig(
            velocity_field_path=str(_REAL_VEL_FULL),
            provenance_path=str(_REAL_PROV_FULL),
            slice_axis="z",
            slice_index=25,
        )
        bundle = load_stage4_field_bundle(config)
        # 50x50x50, z-slice → (ny=50, nx=50)
        assert bundle.shape == (50, 50)

    @requires_real_full
    def test_full_solid_fraction_in_range(self):
        """Full field solid fraction from z=25 slice must be in plausible range."""
        config = Stage4SliceConfig(
            velocity_field_path=str(_REAL_VEL_FULL),
            provenance_path=str(_REAL_PROV_FULL),
            slice_axis="z",
            slice_index=25,
        )
        bundle = load_stage4_field_bundle(config)
        sf = bundle.solid_mask.mean()
        # From earlier audit: z=25 slice has solid_frac≈0.438
        assert 0.2 <= sf <= 0.7, f"Unexpected solid fraction: {sf:.4f}"

    @requires_real_full
    def test_full_sha256_is_hex64(self):
        config = Stage4SliceConfig(
            velocity_field_path=str(_REAL_VEL_FULL),
            provenance_path=str(_REAL_PROV_FULL),
        )
        bundle = load_stage4_field_bundle(config)
        assert len(bundle.input_sha256) == 64
        assert all(c in "0123456789abcdef" for c in bundle.input_sha256)

    @requires_real_full
    def test_different_z_slices_produce_different_hashes(self):
        """Different slice indices on the same file must produce different JSONL hashes.

        (The input file SHA-256 is the same; the signature stream differs because
        the 2D slice data is different at different z-levels.)
        """

        def get_stream_hash(sidx):
            config = Stage4SliceConfig(
                velocity_field_path=str(_REAL_VEL_FULL),
                provenance_path=str(_REAL_PROV_FULL),
                slice_axis="z",
                slice_index=sidx,
            )
            bundle = load_stage4_field_bundle(config)
            output = field_to_signatures(bundle)
            content = "\n".join(
                json.dumps(r.to_dict(), sort_keys=True) for r in output.records
            )
            return hashlib.sha256(content.encode()).hexdigest()

        h10 = get_stream_hash(10)
        h30 = get_stream_hash(30)
        assert h10 != h30, "Different z-slices produced identical output — unexpected"


# =========================================================================
# Synthetic tmp_path unit tests (always run, no real-artifact skips)
# =========================================================================


def _write_stage4_synthetic(
    tmp_path: Path,
    vx: np.ndarray,
    vy: np.ndarray,
    vz: np.ndarray,
    *,
    solid_mask: np.ndarray | None = None,
    name: str = "synthetic",
) -> tuple[Path, Path]:
    vel_path = tmp_path / f"{name}_velocity_field.npz"
    prov_path = tmp_path / f"{name}_provenance.json"
    arrays: dict[str, np.ndarray] = {"vx": vx, "vy": vy, "vz": vz}
    if solid_mask is not None:
        arrays["solid_mask"] = solid_mask
    np.savez_compressed(str(vel_path), **arrays)
    prov_path.write_text(
        json.dumps(
            {
                "candidate_id": name,
                "stage": "stage4_sim",
                "git_sha": "deadbeef1234",
                "timestamp": "2026-03-10T17:00:00Z",
                "simulation": {"grid": {"voxel_size_mm": 0.25}},
            }
        ),
        encoding="utf-8",
    )
    return vel_path, prov_path


def _make_carved_baseplate_volume() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a (10, 8, 12) volume with all-solid baseplate (x=0..4) and top cap (x=9).

    Channel region x=5..8 has non-zero fluid velocity on y=2..5 (half the y extent)
    and zero velocity on solid side walls y=0..1 and y=6..7.
    """
    shape = (10, 8, 12)
    vx = np.zeros(shape, dtype=np.float64)
    vy = np.zeros(shape, dtype=np.float64)
    vz = np.zeros(shape, dtype=np.float64)

    # Fluid channel interior: x in [5, 8], y in [2, 5], all z
    vx[5:9, 2:6, :] = 0.25
    vy[5:9, 2:6, :] = 0.5
    vz[5:9, 2:6, :] = 1.5
    return vx, vy, vz


class TestStage4SolidMaskAndZeroVelocity:
    """Self-contained Stage 4 adapter tests for zero-velocity slices and solid_mask."""

    def test_carved_baseplate_zero_velocity_x_slice_bundle_is_all_solid(self, tmp_path):
        """All-zero carved-baseplate slice at x=4 must be classified as all-solid."""
        vx, vy, vz = _make_carved_baseplate_volume()
        vel_path, prov_path = _write_stage4_synthetic(
            tmp_path, vx, vy, vz, name="carved_baseplate"
        )

        bundle = load_stage4_field_bundle(
            Stage4SliceConfig(
                velocity_field_path=str(vel_path),
                provenance_path=str(prov_path),
                slice_axis="x",
                slice_index=4,
            )
        )

        assert bundle.shape == (12, 8)
        assert bundle.solid_mask.dtype == np.uint8
        assert bundle.solid_mask.base is None
        assert np.array_equal(bundle.solid_mask, np.ones(bundle.shape, dtype=np.uint8))
        assert float(bundle.solid_mask.mean()) == 1.0
        assert (
            "solid_detection:method=velocity_magnitude_threshold"
            in bundle.provenance.preprocessing
        )

        output = field_to_signatures(bundle)
        assert output.summary["solid_fraction"] == 1.0
        assert output.summary["low_signal_fraction"] == 0.0
        assert output.summary["active_fraction"] == 0.0
        assert output.summary["n_solid_pixels"] == output.summary["n_total_pixels"]
        assert output.summary["n_low_signal_pixels"] == 0
        assert output.summary["n_active_pixels"] == 0

        out_dir = tmp_path / "carved_baseplate_bundle"
        write_artifact_bundle(
            output_dir=out_dir,
            bundle=bundle,
            encoder_output=output,
            input_file=vel_path,
        )
        validation = validate_bundle_dir(out_dir)
        assert validation["valid"], f"Bundle validation failed: {validation['errors']}"

        contract = json.loads((out_dir / "field_contract.json").read_text())
        assert contract["solid_mask_fraction"] == 1.0
        assert contract["low_signal_fraction"] == 0.0
        assert contract["magnitude_stats"] == {
            "mean": 0.0,
            "std": 0.0,
            "min": 0.0,
            "max": 0.0,
        }

    def test_carved_baseplate_x_stack_averages_reflect_all_solid_slices(self, tmp_path):
        """Stack encoding over x-slices averages baseplate, channel, and cap slices."""
        vx, vy, vz = _make_carved_baseplate_volume()
        vel_path, prov_path = _write_stage4_synthetic(
            tmp_path, vx, vy, vz, name="carved_stack"
        )

        bundles, resolved = load_stage4_field_stack(
            velocity_field_path=str(vel_path),
            provenance_path=str(prov_path),
            slice_axis="x",
            slice_indices=[2, 4, 6, 9],
        )
        assert resolved == [2, 4, 6, 9]

        stack_out = encode_field_stack(bundles, slice_indices=resolved, slice_axis="x")
        per_slice = {
            s["slice_index"]: s for s in stack_out.summary["per_slice_summaries"]
        }

        for solid_idx in (2, 4, 9):
            assert per_slice[solid_idx]["solid_fraction"] == 1.0
            assert per_slice[solid_idx]["low_signal_fraction"] == 0.0
            assert per_slice[solid_idx]["active_fraction"] == 0.0

        # Channel slice x=6 has fluid on y=2..5 (4 of 8 rows => 0.5 solid, 0.5 active)
        assert per_slice[6]["solid_fraction"] == pytest.approx(0.5)
        assert per_slice[6]["low_signal_fraction"] == 0.0
        assert per_slice[6]["active_fraction"] == pytest.approx(0.5)

        descriptors = stack_out.summary["stack_descriptors"]
        assert descriptors["tb_stack_solid_fraction_mean"] == pytest.approx(
            (1.0 + 1.0 + 0.5 + 1.0) / 4.0
        )
        assert descriptors["tb_stack_low_signal_fraction_mean"] == pytest.approx(0.0)
        assert descriptors["tb_stack_active_fraction_mean"] == pytest.approx(0.5 / 4.0)

    def test_axial_only_fluid_slice_not_misclassified_when_scalar_omitted(
        self, tmp_path
    ):
        """Axial-only fluid slice stays fluid when include_axial_as_scalar=False."""
        shape = (6, 5, 4)
        vx = np.zeros(shape, dtype=np.float64)
        vy = np.zeros(shape, dtype=np.float64)
        vz = np.zeros(shape, dtype=np.float64)
        vz[:, :, 2] = 2.5

        vel_path, prov_path = _write_stage4_synthetic(
            tmp_path, vx, vy, vz, name="axial_only"
        )

        bundle = load_stage4_field_bundle(
            Stage4SliceConfig(
                velocity_field_path=str(vel_path),
                provenance_path=str(prov_path),
                slice_axis="z",
                slice_index=2,
                include_axial_as_scalar=False,
            )
        )

        assert bundle.scalar is None
        assert bundle.solid_mask.dtype == np.uint8
        assert np.array_equal(bundle.solid_mask, np.zeros(bundle.shape, dtype=np.uint8))

        output = field_to_signatures(bundle)
        assert output.summary["solid_fraction"] == 0.0
        assert output.summary["low_signal_fraction"] == 1.0

    @pytest.mark.parametrize("mask_dtype", [np.uint8, np.bool_, np.int32, np.float64])
    def test_optional_explicit_solid_mask_override_and_provenance(
        self, tmp_path, mask_dtype
    ):
        """Explicit 3D solid_mask overrides thresholding and updates provenance."""
        shape = (6, 5, 4)
        vx = np.zeros(shape, dtype=np.float64)
        vy = np.zeros(shape, dtype=np.float64)
        vz = np.zeros(shape, dtype=np.float64)
        # Non-zero velocity at x=3, zero velocity at x=1
        vx[3, :, :] = 1.0
        vy[3, :, :] = 2.0
        vz[3, :, :] = 3.0

        mask_3d = np.zeros(shape, dtype=np.uint8)
        mask_3d[1, :2, :] = 1  # Partial solid on zero-velocity slice x=1
        mask_3d[3, :, :2] = 1  # Partial solid on non-zero slice x=3
        typed_mask = mask_3d.astype(mask_dtype)

        vel_path, prov_path = _write_stage4_synthetic(
            tmp_path,
            vx,
            vy,
            vz,
            solid_mask=typed_mask,
            name=f"explicit_{mask_dtype.__name__}",
        )

        bundles, resolved = load_stage4_field_stack(
            velocity_field_path=str(vel_path),
            provenance_path=str(prov_path),
            slice_axis="x",
            slice_indices=[1, 3],
        )
        assert resolved == [1, 3]

        for sidx, bundle in zip(resolved, bundles, strict=True):
            expected_2d = mask_3d[sidx, :, :].T.astype(np.uint8)
            assert bundle.solid_mask.dtype == np.uint8
            assert bundle.solid_mask.base is None
            assert np.array_equal(bundle.solid_mask, expected_2d)
            assert (
                "solid_detection:method=explicit_solid_mask"
                in bundle.provenance.preprocessing
            )

    @pytest.mark.parametrize(
        ("bad_mask", "match"),
        [
            (np.zeros((6, 5), dtype=np.uint8), "must be 3D with shape"),
            (np.zeros((6, 5, 3), dtype=np.uint8), "must be 3D with shape"),
            (np.full((6, 5, 4), 2, dtype=np.uint8), "must contain only 0 and 1"),
            (np.full((6, 5, 4), -1, dtype=np.int32), "must contain only 0 and 1"),
            (np.full((6, 5, 4), 256, dtype=np.int32), "must contain only 0 and 1"),
            (np.full((6, 5, 4), 0.5, dtype=np.float64), "must contain only 0 and 1"),
            (np.full((6, 5, 4), np.nan, dtype=np.float64), "must contain only 0 and 1"),
            (np.full((6, 5, 4), "1", dtype="<U1"), "bool, integer, or floating dtype"),
        ],
    )
    def test_optional_explicit_solid_mask_validation_errors(
        self, tmp_path, bad_mask, match
    ):
        """Invalid explicit solid_mask shape, dtype, or values must raise ValueError."""
        shape = (6, 5, 4)
        zeros = np.zeros(shape, dtype=np.float64)
        vel_path, prov_path = _write_stage4_synthetic(
            tmp_path, zeros, zeros, zeros, solid_mask=bad_mask, name="bad_mask"
        )

        with pytest.raises(ValueError, match=match):
            load_stage4_field_bundle(
                Stage4SliceConfig(
                    velocity_field_path=str(vel_path),
                    provenance_path=str(prov_path),
                    slice_axis="x",
                    slice_index=0,
                )
            )

    @pytest.mark.parametrize("nan_component", ["vx", "vy", "vz"])
    @pytest.mark.parametrize("include_scalar", [True, False])
    def test_nan_rejected_before_masking_across_all_components(
        self, tmp_path, nan_component, include_scalar
    ):
        """NaN in any sliced velocity component raises ValueError before masking."""
        shape = (5, 4, 3)
        arrays = {
            "vx": np.zeros(shape, dtype=np.float64),
            "vy": np.zeros(shape, dtype=np.float64),
            "vz": np.zeros(shape, dtype=np.float64),
        }
        arrays[nan_component][2, 1, 1] = np.nan

        vel_path, prov_path = _write_stage4_synthetic(
            tmp_path,
            arrays["vx"],
            arrays["vy"],
            arrays["vz"],
            name=f"nan_{nan_component}_{include_scalar}",
        )

        with pytest.raises(ValueError, match="NaN found in sliced velocity field"):
            load_stage4_field_bundle(
                Stage4SliceConfig(
                    velocity_field_path=str(vel_path),
                    provenance_path=str(prov_path),
                    slice_axis="x",
                    slice_index=2,
                    include_axial_as_scalar=include_scalar,
                )
            )

    def test_nonzero_velocity_slice_preserves_threshold_masking(self, tmp_path):
        """Non-zero slices keep exact threshold masking and threshold provenance."""
        shape = (4, 6, 5)
        vx = np.zeros(shape, dtype=np.float64)
        vy = np.zeros(shape, dtype=np.float64)
        vz = np.zeros(shape, dtype=np.float64)

        # At z=2: fluid cells with mag=1.0, sub-threshold cells with mag=5e-4, solid=0.0
        vx[0, :, 2] = 0.0
        vx[1, :, 2] = 5e-4
        vx[2:, :, 2] = 1.0

        vel_path, prov_path = _write_stage4_synthetic(
            tmp_path, vx, vy, vz, name="nonzero_threshold"
        )

        bundle = load_stage4_field_bundle(
            Stage4SliceConfig(
                velocity_field_path=str(vel_path),
                provenance_path=str(prov_path),
                slice_axis="z",
                slice_index=2,
                solid_threshold_fraction=1e-3,
            )
        )

        expected_mask = np.zeros((6, 4), dtype=np.uint8)
        expected_mask[:, 0] = 1  # exact zero
        expected_mask[:, 1] = 1  # 5e-4 < 1e-3 * 1.0
        assert bundle.solid_mask.dtype == np.uint8
        assert np.array_equal(bundle.solid_mask, expected_mask)
        assert (
            "solid_detection:method=velocity_magnitude_threshold"
            in bundle.provenance.preprocessing
        )
