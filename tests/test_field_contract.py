"""Tests for bridge field contract — schema validation and loader behavior.

Tests:
- Schema validation for field_contract.json
- Schema validation for signature stream records
- Provenance sidecar loading
- Shape mismatch detection
- NaN rejection
- Invalid solid_mask values
"""

import json
from pathlib import Path

import numpy as np
import pytest

# We need jsonschema available for schema tests
try:
    import jsonschema

    JSONSCHEMA_AVAILABLE = True
except ImportError:
    JSONSCHEMA_AVAILABLE = False


from topobridge.adapters.coldplate_field_loader import load_field_bundle
from topobridge.encode.field_to_signature import field_to_signatures
from topobridge.io import schema_validate
from topobridge.io.bundle_writer import write_artifact_bundle
from topobridge.io.schema_validate import (
    validate_bundle_dir,
    validate_field_frame,
    validate_signature_record,
)

# --- Fixtures ---


def _write_npz_and_meta(
    tmp_path: Path, u, v, solid_mask, scalar=None, meta_overrides=None
):
    """Helper: write .npz + .meta.json to tmp_path, return (npz_path, meta_path)."""
    npz_path = tmp_path / "test_field.npz"
    if scalar is not None:
        np.savez(str(npz_path), u=u, v=v, solid_mask=solid_mask, scalar=scalar)
    else:
        np.savez(str(npz_path), u=u, v=v, solid_mask=solid_mask)

    ny, nx = u.shape
    meta = {
        "schema_version": "1.0.0",
        "source_repo": "test_repo",
        "source_stage": "test_stage",
        "source_artifact": "test/artifact.npy",
        "source_commit": None,
        "preprocessing": [],
        "grid_nx": nx,
        "grid_ny": ny,
        "grid_dx": None,
        "grid_dy": None,
        "field_frozen_at": "2026-03-10T17:00:00Z",
    }
    if meta_overrides:
        meta.update(meta_overrides)

    meta_path = tmp_path / "test_field.meta.json"
    with open(meta_path, "w") as f:
        json.dump(meta, f)

    return npz_path, meta_path


def _make_uniform_field(ny=8, nx=8):
    """Uniform rightward flow, no solid region."""
    u = np.ones((ny, nx), dtype=np.float64)
    v = np.zeros((ny, nx), dtype=np.float64)
    solid_mask = np.zeros((ny, nx), dtype=np.uint8)
    return u, v, solid_mask


# --- Schema validation tests ---


@pytest.mark.skipif(not JSONSCHEMA_AVAILABLE, reason="jsonschema not installed")
class TestFieldFrameSchemaValidation:
    def test_valid_record_passes(self, tmp_path):
        ny, nx = 8, 8
        u, v, solid_mask = _make_uniform_field(ny, nx)
        npz_path, _ = _write_npz_and_meta(tmp_path, u, v, solid_mask)
        bundle = load_field_bundle(str(npz_path))
        output = field_to_signatures(bundle)

        record = {
            "schema_version": "1.0.0",
            "bridge_schema_id": "bridge_field_frame",
            "input_file": str(npz_path),
            "input_sha256": bundle.input_sha256,
            "provenance": bundle.provenance.to_dict(),
            "field_shape": [ny, nx],
            "field_dtype": "float64",
            "has_scalar": False,
            "solid_mask_fraction": 0.0,
            "low_signal_fraction": 0.0,
            "low_signal_threshold": output.low_signal_threshold,
            "magnitude_stats": {"mean": 1.0, "std": 0.0, "min": 1.0, "max": 1.0},
        }
        # Should not raise
        validate_field_frame(record)

    def test_missing_required_key_fails(self):
        record = {
            "schema_version": "1.0.0",
            "bridge_schema_id": "bridge_field_frame",
            # missing input_file, input_sha256, etc.
        }
        with pytest.raises(jsonschema.ValidationError):
            validate_field_frame(record)

    def test_wrong_sha256_format_fails(self):
        record = {
            "schema_version": "1.0.0",
            "bridge_schema_id": "bridge_field_frame",
            "input_file": "foo.npz",
            "input_sha256": "not-a-valid-sha256",  # wrong format
            "provenance": {
                "schema_version": "1.0.0",
                "source_repo": "r",
                "source_stage": "s",
                "source_artifact": "a",
                "preprocessing": [],
                "grid_nx": 8,
                "grid_ny": 8,
                "field_frozen_at": "2026-03-10T17:00:00Z",
            },
            "field_shape": [8, 8],
            "field_dtype": "float64",
            "has_scalar": False,
            "solid_mask_fraction": 0.0,
            "low_signal_fraction": 0.0,
            "low_signal_threshold": 0.01,
            "magnitude_stats": {"mean": 1.0, "std": 0.0, "min": 1.0, "max": 1.0},
        }
        with pytest.raises(jsonschema.ValidationError):
            validate_field_frame(record)

    def test_valid_signature_record_passes(self, tmp_path):
        ny, nx = 4, 4
        u, v, solid_mask = _make_uniform_field(ny, nx)
        npz_path, _ = _write_npz_and_meta(tmp_path, u, v, solid_mask)
        bundle = load_field_bundle(str(npz_path))
        output = field_to_signatures(bundle)
        # Check first record
        record = output.records[0].to_dict()
        validate_signature_record(record)

    def test_signature_record_with_null_theta_passes(self):
        """Solid pixel record with null theta should pass schema."""
        record = {
            "schema_version": "1.0.0",
            "bridge_schema_id": "bridge_signature_stream",
            "record_id": "abcdef012345678",
            "i": 0,
            "j": 0,
            "is_solid": True,
            "is_low_signal": False,
            "theta_bridge": None,
            "magnitude": 0.0,
            "scalar": None,
        }
        validate_signature_record(record)

    def test_invalid_records_raise_validation_error(self):
        """Invalid field-frame and signature records raise ValidationError."""
        invalid_field_frame = {
            "schema_version": "1.0.0",
            "bridge_schema_id": "bridge_field_frame",
        }
        with pytest.raises(jsonschema.ValidationError):
            validate_field_frame(invalid_field_frame)

        invalid_signature = {
            "schema_version": "1.0.0",
            "bridge_schema_id": "bridge_signature_stream",
            "record_id": "abcdef012345678",
            "i": "not-an-int",
            "j": 0,
            "is_solid": False,
            "is_low_signal": False,
            "theta_bridge": 0.0,
            "magnitude": 1.0,
        }
        with pytest.raises(jsonschema.ValidationError):
            validate_signature_record(invalid_signature)

    def test_repeated_calls_load_each_schema_once(self, monkeypatch):
        """Repeated validations should load and compile each schema only once."""
        schema_validate._build_validator.cache_clear()
        calls = []
        original_load = schema_validate._load_schema

        def spy_load(schema_name: str) -> dict:
            calls.append(schema_name)
            return original_load(schema_name)

        monkeypatch.setattr(schema_validate, "_load_schema", spy_load)

        field_record = {
            "schema_version": "1.0.0",
            "bridge_schema_id": "bridge_field_frame",
            "input_file": "foo.npz",
            "input_sha256": "a" * 64,
            "provenance": {
                "schema_version": "1.0.0",
                "source_repo": "r",
                "source_stage": "s",
                "source_artifact": "a",
                "preprocessing": [],
                "grid_nx": 8,
                "grid_ny": 8,
                "field_frozen_at": "2026-03-10T17:00:00Z",
            },
            "field_shape": [8, 8],
            "field_dtype": "float64",
            "has_scalar": False,
            "solid_mask_fraction": 0.0,
            "low_signal_fraction": 0.0,
            "low_signal_threshold": 0.01,
            "magnitude_stats": {"mean": 1.0, "std": 0.0, "min": 1.0, "max": 1.0},
        }
        sig_record = {
            "schema_version": "1.0.0",
            "bridge_schema_id": "bridge_signature_stream",
            "record_id": "abcdef012345678",
            "i": 0,
            "j": 0,
            "is_solid": False,
            "is_low_signal": False,
            "theta_bridge": 0.5,
            "magnitude": 1.0,
            "scalar": None,
        }

        for _ in range(5):
            assert validate_field_frame(field_record) is None
            assert validate_signature_record(sig_record) is None

        assert calls == ["bridge_field_frame", "bridge_signature_stream"]

    def test_missing_schema_raises_file_not_found(self, tmp_path, monkeypatch):
        """Missing schema files raise FileNotFoundError and are not cached."""
        monkeypatch.setattr(schema_validate, "_SCHEMA_DIR", tmp_path)

        with pytest.raises(FileNotFoundError):
            validate_field_frame({})
        with pytest.raises(FileNotFoundError):
            validate_field_frame({})
        with pytest.raises(FileNotFoundError):
            validate_signature_record({})

    def test_jsonschema_unavailable_raises_import_error(self, monkeypatch):
        """When _JSONSCHEMA_AVAILABLE is False, both validators raise ImportError."""
        monkeypatch.setattr(schema_validate, "_JSONSCHEMA_AVAILABLE", False)

        with pytest.raises(ImportError, match="jsonschema"):
            validate_field_frame({})
        with pytest.raises(ImportError, match="jsonschema"):
            validate_signature_record({})

    def test_schema_dir_change_uses_new_schema(self, tmp_path, monkeypatch):
        """Changing _SCHEMA_DIR uses a new cache key and avoids stale validators."""
        sig_record = {
            "schema_version": "1.0.0",
            "bridge_schema_id": "bridge_signature_stream",
            "record_id": "abcdef012345678",
            "i": 0,
            "j": 0,
            "is_solid": True,
            "is_low_signal": False,
            "theta_bridge": None,
            "magnitude": 0.0,
            "scalar": None,
        }
        # Populate cache for the default _SCHEMA_DIR
        validate_signature_record(sig_record)

        # Point _SCHEMA_DIR to a temp dir with a stricter schema requiring a new field
        custom_schema = {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "required": ["custom_required_key"],
            "properties": {"custom_required_key": {"type": "string"}},
        }
        (tmp_path / "bridge_signature_stream.schema.json").write_text(
            json.dumps(custom_schema), encoding="utf-8"
        )
        monkeypatch.setattr(schema_validate, "_SCHEMA_DIR", tmp_path)

        with pytest.raises(jsonschema.ValidationError):
            validate_signature_record(sig_record)
        assert validate_signature_record({"custom_required_key": "ok"}) is None

    def test_signature_fast_path_parity_with_draft202012(self):
        """Fast path matches Draft202012Validator across valid and invalid records."""
        canonical_schema = schema_validate._load_schema("bridge_signature_stream")
        assert schema_validate._is_canonical_signature_schema(canonical_schema) is True
        ref_validator = jsonschema.Draft202012Validator(canonical_schema)

        base_record = {
            "schema_version": "1.0.0",
            "bridge_schema_id": "bridge_signature_stream",
            "record_id": "abcdef0123456789",
            "i": 0,
            "j": 3,
            "is_solid": False,
            "is_low_signal": False,
            "theta_bridge": 0.75,
            "magnitude": 1.25,
        }

        valid_cases = [
            dict(base_record),
            {**base_record, "scalar": None},
            {**base_record, "scalar": 2.5},
            {**base_record, "scalar": 0},
            {**base_record, "scalar": -4.25},
            {
                **base_record,
                "is_solid": True,
                "theta_bridge": None,
                "magnitude": 0.0,
            },
            {**base_record, "theta_bridge": 0, "magnitude": 0},
        ]

        for rec in valid_cases:
            assert ref_validator.is_valid(rec) is True
            assert schema_validate._is_valid_canonical_signature_record(rec) is True
            assert validate_signature_record(rec) is None

        invalid_cases = [
            [],
            "not-a-dict",
            None,
            {k: v for k, v in base_record.items() if k != "magnitude"},
            {
                **{k: v for k, v in base_record.items() if k != "magnitude"},
                "scalar": 1.0,
            },
            {**base_record, "extra": 1},
            {**base_record, "scalar": 1.0, "extra": 1},
            {**base_record, "schema_version": "2.0.0"},
            {**base_record, "bridge_schema_id": "other_schema"},
            {**base_record, "record_id": 123},
            {**base_record, "i": True},
            {**base_record, "j": False},
            {**base_record, "i": -1},
            {**base_record, "j": -2},
            {**base_record, "i": 1.5},
            {**base_record, "is_solid": 1},
            {**base_record, "is_low_signal": 0},
            {**base_record, "theta_bridge": True},
            {**base_record, "theta_bridge": "0.5"},
            {**base_record, "magnitude": False},
            {**base_record, "magnitude": -0.01},
            {**base_record, "magnitude": None},
            {**base_record, "scalar": True},
            {**base_record, "scalar": "bad"},
        ]

        for rec in invalid_cases:
            assert ref_validator.is_valid(rec) is False
            assert schema_validate._is_valid_canonical_signature_record(rec) is False
            with pytest.raises(jsonschema.ValidationError) as expected_exc:
                ref_validator.validate(rec)
            with pytest.raises(jsonschema.ValidationError) as actual_exc:
                validate_signature_record(rec)
            assert actual_exc.value.message == expected_exc.value.message
            assert actual_exc.value.validator == expected_exc.value.validator

        # NaN and Inf must bypass the fast path and fall back to jsonschema
        for field in ("theta_bridge", "magnitude", "scalar"):
            for non_finite in (float("nan"), float("inf"), float("-inf")):
                rec = {**base_record, field: non_finite}
                assert (
                    schema_validate._is_valid_canonical_signature_record(rec) is False
                )

    def test_canonical_valid_records_skip_jsonschema_validate(
        self, tmp_path, monkeypatch
    ):
        """Canonical valid records bypass validator.validate in both paths."""
        ny, nx = 4, 4
        u, v, solid_mask = _make_uniform_field(ny, nx)
        npz_path, _ = _write_npz_and_meta(tmp_path, u, v, solid_mask)
        bundle = load_field_bundle(str(npz_path))
        output = field_to_signatures(bundle)
        out_dir = tmp_path / "bundle_out"
        write_artifact_bundle(out_dir, bundle, output)

        schema_validate._build_validator.cache_clear()
        sig_validator, use_fast_path = schema_validate._get_validator_entry(
            "bridge_signature_stream"
        )
        assert use_fast_path is True

        validate_calls = 0
        validator_cls = type(sig_validator)
        original_validate = validator_cls.validate

        def spy_validate(self, instance, *args, **kwargs):
            nonlocal validate_calls
            if self is sig_validator:
                validate_calls += 1
            return original_validate(self, instance, *args, **kwargs)

        monkeypatch.setattr(validator_cls, "validate", spy_validate)

        # Single-record valid call should skip jsonschema.validate
        validate_signature_record(output.records[0].to_dict())
        assert validate_calls == 0

        # Full bundle validation should skip jsonschema.validate for all valid lines
        results = validate_bundle_dir(out_dir)
        assert results["valid"] is True
        assert validate_calls == 0

        # Invalid record must fall back to jsonschema.validate
        bad_record = {**output.records[0].to_dict(), "magnitude": -1.0}
        with pytest.raises(jsonschema.ValidationError):
            validate_signature_record(bad_record)
        assert validate_calls == 1

    def test_custom_schema_disables_fast_path_and_uses_jsonschema(
        self, tmp_path, monkeypatch
    ):
        """Any modified schema under _SCHEMA_DIR disables the fast path."""
        canonical = schema_validate._load_schema("bridge_signature_stream")

        # Subtle modification: add a maximum constraint to magnitude
        modified = json.loads(json.dumps(canonical))
        modified["properties"]["magnitude"]["maximum"] = 0.5
        assert schema_validate._is_canonical_signature_schema(modified) is False

        (tmp_path / "bridge_signature_stream.schema.json").write_text(
            json.dumps(modified), encoding="utf-8"
        )
        monkeypatch.setattr(schema_validate, "_SCHEMA_DIR", tmp_path)

        sig_validator, use_fast_path = schema_validate._get_validator_entry(
            "bridge_signature_stream"
        )
        assert use_fast_path is False

        validate_calls = 0
        validator_cls = type(sig_validator)
        original_validate = validator_cls.validate

        def spy_validate(self, instance, *args, **kwargs):
            nonlocal validate_calls
            if self is sig_validator:
                validate_calls += 1
            return original_validate(self, instance, *args, **kwargs)

        monkeypatch.setattr(validator_cls, "validate", spy_validate)

        valid_under_modified = {
            "schema_version": "1.0.0",
            "bridge_schema_id": "bridge_signature_stream",
            "record_id": "abcdef0123456789",
            "i": 0,
            "j": 0,
            "is_solid": False,
            "is_low_signal": False,
            "theta_bridge": 0.0,
            "magnitude": 0.25,
        }
        assert validate_signature_record(valid_under_modified) is None
        assert validate_calls == 1

        invalid_under_modified = {**valid_under_modified, "magnitude": 1.0}
        with pytest.raises(jsonschema.ValidationError):
            validate_signature_record(invalid_under_modified)
        assert validate_calls == 2


# --- Loader validation tests ---


class TestLoaderValidation:
    def test_shape_mismatch_raises(self, tmp_path):
        ny, nx = 8, 8
        u = np.ones((ny, nx), dtype=np.float64)
        v = np.ones((ny, nx + 1), dtype=np.float64)  # wrong shape
        solid_mask = np.zeros((ny, nx), dtype=np.uint8)
        npz_path = tmp_path / "bad.npz"
        np.savez(str(npz_path), u=u, v=v, solid_mask=solid_mask)
        meta_path = tmp_path / "bad.meta.json"
        meta = {
            "schema_version": "1.0.0",
            "source_repo": "r",
            "source_stage": "s",
            "source_artifact": "a",
            "preprocessing": [],
            "grid_nx": nx,
            "grid_ny": ny,
            "field_frozen_at": "2026-03-10T17:00:00Z",
        }
        with open(meta_path, "w") as f:
            json.dump(meta, f)
        with pytest.raises(ValueError, match="shape"):
            load_field_bundle(str(npz_path))

    def test_nan_in_u_raises(self, tmp_path):
        ny, nx = 8, 8
        u = np.ones((ny, nx), dtype=np.float64)
        u[0, 0] = np.nan
        v = np.zeros((ny, nx), dtype=np.float64)
        solid_mask = np.zeros((ny, nx), dtype=np.uint8)
        npz_path, _ = _write_npz_and_meta(tmp_path, u, v, solid_mask)
        with pytest.raises(ValueError, match="NaN"):
            load_field_bundle(str(npz_path))

    def test_invalid_solid_mask_raises(self, tmp_path):
        ny, nx = 8, 8
        u = np.ones((ny, nx), dtype=np.float64)
        v = np.zeros((ny, nx), dtype=np.float64)
        solid_mask = np.full((ny, nx), 2, dtype=np.uint8)  # invalid value 2
        npz_path, _ = _write_npz_and_meta(tmp_path, u, v, solid_mask)
        with pytest.raises(ValueError, match="solid_mask"):
            load_field_bundle(str(npz_path))

    def test_missing_provenance_raises(self, tmp_path):
        ny, nx = 8, 8
        u, v, solid_mask = _make_uniform_field(ny, nx)
        npz_path = tmp_path / "noprov.npz"
        np.savez(str(npz_path), u=u, v=v, solid_mask=solid_mask)
        # No sidecar written
        with pytest.raises(ValueError, match="Provenance"):
            load_field_bundle(str(npz_path))

    def test_missing_required_key_raises(self, tmp_path):
        ny, nx = 8, 8
        npz_path = tmp_path / "nokeys.npz"
        np.savez(str(npz_path), u=np.ones((ny, nx)))  # missing v, solid_mask
        meta_path = tmp_path / "nokeys.meta.json"
        with open(meta_path, "w") as f:
            json.dump(
                {
                    "schema_version": "1.0.0",
                    "source_repo": "r",
                    "source_stage": "s",
                    "source_artifact": "a",
                    "preprocessing": [],
                    "grid_nx": nx,
                    "grid_ny": ny,
                    "field_frozen_at": "2026-03-10T17:00:00Z",
                },
                f,
            )
        with pytest.raises(ValueError, match="'v'"):
            load_field_bundle(str(npz_path))

    def test_sha256_is_recorded(self, tmp_path):
        ny, nx = 8, 8
        u, v, solid_mask = _make_uniform_field(ny, nx)
        npz_path, _ = _write_npz_and_meta(tmp_path, u, v, solid_mask)
        bundle = load_field_bundle(str(npz_path))
        assert len(bundle.input_sha256) == 64
        assert all(c in "0123456789abcdef" for c in bundle.input_sha256)

    def test_scalar_loaded_when_present(self, tmp_path):
        ny, nx = 8, 8
        u, v, solid_mask = _make_uniform_field(ny, nx)
        scalar = np.random.default_rng(0).random((ny, nx)).astype(np.float64)
        npz_path, _ = _write_npz_and_meta(tmp_path, u, v, solid_mask, scalar=scalar)
        bundle = load_field_bundle(str(npz_path))
        assert bundle.scalar is not None
        assert bundle.scalar.shape == (ny, nx)

    def test_scalar_absent_when_not_provided(self, tmp_path):
        ny, nx = 8, 8
        u, v, solid_mask = _make_uniform_field(ny, nx)
        npz_path, _ = _write_npz_and_meta(tmp_path, u, v, solid_mask)
        bundle = load_field_bundle(str(npz_path))
        assert bundle.scalar is None
