"""Tests for circular angle descriptors and 90-degree rotational invariance.

Verifies that replacing linear angle mean/std and unwrapped np.gradient with
circular statistics and wrapped finite differences eliminates +-pi branch-cut
artifacts across uniform flows, synthetic swirl fields, and bundled 3D diamond
velocity field stacks.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from _field_test_helpers import make_uniform_field, write_field_fixture

from topobridge.adapters.coldplate_field_loader import FieldBundle, load_field_bundle
from topobridge.adapters.stage4_velocity_adapter import load_stage4_field_stack
from topobridge.encode.field_to_signature import (
    _CIRCULAR_R_EPS,
    _wrap_angle_diff,
    encode_field_stack,
    field_to_signatures,
)

REPO_ROOT = Path(__file__).resolve().parent.parent

_ROT_META: dict[str, Any] = {
    "source_repo": "test_circular_rotational_invariance",
    "source_stage": "synthetic",
    "source_commit": "deadbeef",
    "preprocessing": ["synthetic_rotation_test"],
    "grid_dx": 0.1,
    "grid_dy": 0.1,
    "field_frozen_at": "2026-03-10T17:00:00Z",
}


def _rotate_field_90(
    u: np.ndarray,
    v: np.ndarray,
    solid_mask: np.ndarray,
    k: int,
    scalar: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Apply a consistent k * 90-degree spatial and vector rotation."""
    k_mod = k % 4
    u_rot = np.rot90(u, k_mod).copy()
    v_rot = np.rot90(v, k_mod).copy()
    solid_rot = np.rot90(solid_mask, k_mod).copy()
    scalar_rot = np.rot90(scalar, k_mod).copy() if scalar is not None else None
    for _ in range(k_mod):
        u_rot, v_rot = -v_rot, u_rot
    return u_rot, v_rot, solid_rot, scalar_rot


def _rotate_bundle_90(bundle: FieldBundle, k: int) -> FieldBundle:
    """Return a FieldBundle rotated by k * 90 degrees in space and vector angle."""
    u_rot, v_rot, solid_rot, scalar_rot = _rotate_field_90(
        bundle.u,
        bundle.v,
        bundle.solid_mask,
        k,
        scalar=bundle.scalar,
    )
    return FieldBundle(
        u=u_rot,
        v=v_rot,
        solid_mask=solid_rot,
        scalar=scalar_rot,
        provenance=bundle.provenance,
        input_path=bundle.input_path,
        input_sha256=bundle.input_sha256,
    )


class TestCircularDescriptorsUniformAndBranchCut:
    """Uniform flow at any angle, including across the +-pi branch cut."""

    @pytest.mark.parametrize("angle_deg", [0.0, 45.0, 90.0, 180.0, 270.0])
    def test_uniform_flow_angles_near_zero_std_and_gradient(
        self, tmp_path: Path, angle_deg: float
    ) -> None:
        u, v, solid_mask = make_uniform_field(ny=16, nx=16, angle_deg=angle_deg)
        npz_path = write_field_fixture(
            tmp_path,
            u,
            v,
            solid_mask,
            stem=f"uniform_{int(angle_deg)}",
            **_ROT_META,
        )
        bundle = load_field_bundle(str(npz_path))
        output = field_to_signatures(bundle, include_records=False)

        theta_stats = output.summary["theta_stats"]
        grad_stats = output.summary["gradient_stats"]

        assert math.isfinite(theta_stats["mean_rad"])
        assert math.isfinite(theta_stats["std_rad"])
        assert math.isfinite(grad_stats["mean_grad_mag"])
        assert math.isfinite(grad_stats["max_grad_mag"])

        assert theta_stats["std_rad"] < 1e-10
        assert grad_stats["mean_grad_mag"] < 1e-10
        assert grad_stats["max_grad_mag"] < 1e-10

        rad = math.radians(angle_deg)
        expected_mean = math.atan2(math.sin(rad), math.cos(rad))
        diff = math.atan2(
            math.sin(theta_stats["mean_rad"] - expected_mean),
            math.cos(theta_stats["mean_rad"] - expected_mean),
        )
        assert abs(diff) < 1e-12

    def test_uniform_negative_x_flow_crossing_branch_cut(self, tmp_path: Path) -> None:
        """Flow along -x with +-1e-12 transverse jitter crosses +-pi every cell."""
        ny, nx = 16, 16
        y_idx, x_idx = np.mgrid[:ny, :nx]
        checker = np.where((y_idx + x_idx) % 2 == 0, 1.0, -1.0)
        u = np.full((ny, nx), -1.0, dtype=np.float64)
        v = 1e-12 * checker
        solid_mask = np.zeros((ny, nx), dtype=np.uint8)

        npz_path = write_field_fixture(
            tmp_path, u, v, solid_mask, stem="neg_x_jitter", **_ROT_META
        )
        bundle = load_field_bundle(str(npz_path))
        output = field_to_signatures(bundle, include_records=False)

        assert output.summary["theta_stats"]["std_rad"] < 1e-10
        assert output.summary["gradient_stats"]["mean_grad_mag"] < 1e-10
        assert abs(output.summary["theta_stats"]["mean_rad"]) == pytest.approx(
            math.pi, abs=1e-10
        )

    def test_exact_zero_resultant_length_is_finite_with_zero_mean(
        self, tmp_path: Path
    ) -> None:
        """Exact cancellation (R == 0) yields theta_mean == 0.0 and finite std_rad."""
        ny, nx = 8, 8
        u = np.ones((ny, nx), dtype=np.float64)
        u[ny // 2 :, :] = -1.0
        v = np.zeros((ny, nx), dtype=np.float64)
        solid_mask = np.zeros((ny, nx), dtype=np.uint8)

        npz_path = write_field_fixture(
            tmp_path, u, v, solid_mask, stem="zero_resultant", **_ROT_META
        )
        bundle = load_field_bundle(str(npz_path))
        output = field_to_signatures(bundle, include_records=False)

        theta_mean = output.summary["theta_stats"]["mean_rad"]
        theta_std = output.summary["theta_stats"]["std_rad"]

        assert theta_mean == 0.0
        assert math.isfinite(theta_std)
        assert theta_std == pytest.approx(
            math.sqrt(-2.0 * math.log(_CIRCULAR_R_EPS)), rel=1e-12
        )

    def test_wrap_angle_diff_parity_and_special_values(self) -> None:
        """_wrap_angle_diff matches trig wrapping within 2 eps and handles NaN/Inf."""
        eps2 = 2.0 * np.finfo(np.float64).eps  # ~4.44089e-16 (1 ULP near pi)
        rng = np.random.default_rng(12345)
        random_diffs = rng.uniform(-2.0 * np.pi, 2.0 * np.pi, size=100_000)
        wrapped = _wrap_angle_diff(random_diffs)
        expected = np.arctan2(np.sin(random_diffs), np.cos(random_diffs))
        assert float(np.max(np.abs(wrapped - expected))) <= eps2

        # Exact +-pi branch cuts and 0 / +-2pi boundaries
        branch_cuts = np.array(
            [-2.0 * np.pi, -np.pi, -0.0, 0.0, np.pi, 2.0 * np.pi], dtype=np.float64
        )
        wrapped_cuts = _wrap_angle_diff(branch_cuts)
        expected_cuts = np.arctan2(np.sin(branch_cuts), np.cos(branch_cuts))
        assert float(np.max(np.abs(wrapped_cuts - expected_cuts))) <= eps2
        assert wrapped_cuts[1] == -np.pi
        assert wrapped_cuts[4] == np.pi

        # NaN propagation and +-Inf -> NaN
        specials = np.array([np.nan, np.inf, -np.inf], dtype=np.float64)
        with np.errstate(invalid="ignore"):
            wrapped_specials = _wrap_angle_diff(specials)
        assert np.all(np.isnan(wrapped_specials))

    def test_zero_threshold_with_zero_magnitude_fluid_pixels_preserves_circular_parity(
        self, tmp_path: Path
    ) -> None:
        """Zero threshold with zero-magnitude pixels stays finite and matches trig."""
        eps2 = 2.0 * np.finfo(np.float64).eps
        ny, nx = 8, 8
        u = np.full((ny, nx), 2.0, dtype=np.float64)
        v = np.full((ny, nx), 1.5, dtype=np.float64)
        # Include both positive-zero and signed-negative-zero fluid pixels
        u[0, 0], v[0, 0] = 0.0, 0.0
        u[0, 1], v[0, 1] = -0.0, 0.0
        u[1, 0], v[1, 0] = 0.0, -0.0
        u[1, 1], v[1, 1] = -0.0, -0.0
        solid_mask = np.zeros((ny, nx), dtype=np.uint8)
        solid_mask[7, 7] = 1

        npz_path = write_field_fixture(
            tmp_path, u, v, solid_mask, stem="zero_mag_active", **_ROT_META
        )
        bundle = load_field_bundle(str(npz_path))
        with np.errstate(divide="raise", invalid="raise"):
            output = field_to_signatures(
                bundle, low_signal_threshold_fraction=0.0, include_records=False
            )

        assert output.summary["n_active_pixels"] == ny * nx - 1
        assert output.summary["n_low_signal_pixels"] == 0

        active_thetas = output.theta_field[
            (~bundle.solid_mask.astype(bool)) & (~output.low_signal_mask)
        ]
        cos_mean_ref = float(np.mean(np.cos(active_thetas)))
        sin_mean_ref = float(np.mean(np.sin(active_thetas)))
        r_ref = float(np.hypot(cos_mean_ref, sin_mean_ref))
        theta_mean_ref = (
            float(np.arctan2(sin_mean_ref, cos_mean_ref))
            if r_ref > _CIRCULAR_R_EPS
            else 0.0
        )
        r_clamped_ref = float(np.clip(r_ref, _CIRCULAR_R_EPS, 1.0))
        theta_std_ref = (
            0.0
            if r_clamped_ref >= 1.0
            else float(np.sqrt(-2.0 * np.log(r_clamped_ref)))
        )

        theta_stats = output.summary["theta_stats"]
        assert math.isfinite(theta_stats["mean_rad"])
        assert math.isfinite(theta_stats["std_rad"])
        assert abs(theta_stats["mean_rad"] - theta_mean_ref) <= eps2
        assert abs(theta_stats["std_rad"] - theta_std_ref) <= eps2


class TestCircularDescriptorsSwirlAndRotations:
    """Rotational invariance on synthetic swirl and obstructed fields."""

    def test_symmetric_swirl_is_finite_nontrivial_and_rotationally_invariant(
        self, tmp_path: Path
    ) -> None:
        ny, nx = 32, 32
        cy, cx = (ny - 1) / 2.0, (nx - 1) / 2.0
        y_idx, x_idx = np.mgrid[:ny, :nx]
        dy = (y_idx - cy).astype(np.float64)
        dx = (x_idx - cx).astype(np.float64)
        mag = np.sqrt(dx**2 + dy**2) + 1e-10
        u = -dy / mag
        v = dx / mag
        solid_mask = np.zeros((ny, nx), dtype=np.uint8)

        stds: list[float] = []
        grads: list[float] = []
        max_grads: list[float] = []
        for k in range(4):
            u_r, v_r, solid_r, _ = _rotate_field_90(u, v, solid_mask, k)
            npz_path = write_field_fixture(
                tmp_path,
                u_r,
                v_r,
                solid_r,
                stem=f"sym_swirl_rot_{k * 90}",
                **_ROT_META,
            )
            out = field_to_signatures(
                load_field_bundle(str(npz_path)), include_records=False
            )
            std_val = out.summary["theta_stats"]["std_rad"]
            grad_val = out.summary["gradient_stats"]["mean_grad_mag"]
            max_grad_val = out.summary["gradient_stats"]["max_grad_mag"]
            assert math.isfinite(std_val)
            assert math.isfinite(grad_val)
            assert math.isfinite(max_grad_val)
            assert std_val > math.pi / 4.0
            assert grad_val > 0.0
            stds.append(std_val)
            grads.append(grad_val)
            max_grads.append(max_grad_val)

        assert max(stds) - min(stds) < 1e-6
        assert max(grads) - min(grads) < 1e-6
        assert max(max_grads) - min(max_grads) < 1e-6

    def test_asymmetric_obstructed_field_is_rotationally_invariant(
        self, tmp_path: Path
    ) -> None:
        ny, nx = 24, 24
        y_idx, x_idx = np.mgrid[:ny, :nx]
        # Asymmetric flow with non-zero mean direction and solid obstacle
        u = np.cos(0.25 * x_idx) - 0.6
        v = np.sin(0.30 * y_idx) + 0.2
        solid_mask = np.zeros((ny, nx), dtype=np.uint8)
        solid_mask[4:9, 12:17] = 1
        scalar = np.full((ny, nx), 5.0, dtype=np.float64)

        stds: list[float] = []
        grads: list[float] = []
        for k in range(4):
            u_r, v_r, solid_r, scalar_r = _rotate_field_90(
                u, v, solid_mask, k, scalar=scalar
            )
            npz_path = write_field_fixture(
                tmp_path,
                u_r,
                v_r,
                solid_r,
                stem=f"asym_rot_{k * 90}",
                scalar=scalar_r,
                **_ROT_META,
            )
            out = field_to_signatures(
                load_field_bundle(str(npz_path)), include_records=False
            )
            stds.append(out.summary["theta_stats"]["std_rad"])
            grads.append(out.summary["gradient_stats"]["mean_grad_mag"])

        assert max(stds) - min(stds) < 1e-6
        assert max(grads) - min(grads) < 1e-6

    def test_single_row_grid_handles_wrapped_gradient_gracefully(
        self, tmp_path: Path
    ) -> None:
        u = np.array([[1.0, 0.0, -1.0, 0.0]], dtype=np.float64)
        v = np.array([[0.0, 1.0, 0.0, -1.0]], dtype=np.float64)
        solid_mask = np.zeros((1, 4), dtype=np.uint8)
        npz_path = write_field_fixture(
            tmp_path, u, v, solid_mask, stem="row_1x4", **_ROT_META
        )
        out = field_to_signatures(
            load_field_bundle(str(npz_path)), include_records=False
        )
        assert math.isfinite(out.summary["theta_stats"]["std_rad"])
        assert out.summary["gradient_stats"]["mean_grad_mag"] == 0.0
        assert out.summary["gradient_stats"]["max_grad_mag"] == 0.0


class TestBundledDiamondStackRotationalInvariance:
    """90-degree rotational invariance on bundled 3D diamond velocity stacks."""

    @pytest.mark.parametrize(
        ("vel_filename", "prov_filename", "slice_indices"),
        [
            (
                "01_diamond_velocity_field.npz",
                "candidate01_provenance.json",
                [10, 20, 30, 40],
            ),
            (
                "02_diamond_velocity_field.npz",
                "candidate02_provenance.json",
                [10, 20, 30, 40],
            ),
            (
                "velocity_field.npz",
                "candidate01_provenance.json",
                [10, 20, 30, 40],
            ),
        ],
    )
    def test_bundled_diamond_fixtures_rotationally_invariant(
        self,
        vel_filename: str,
        prov_filename: str,
        slice_indices: list[int],
    ) -> None:
        vel_path = REPO_ROOT / vel_filename
        prov_path = REPO_ROOT / prov_filename
        assert vel_path.exists(), f"Missing bundled fixture: {vel_path}"
        assert prov_path.exists(), f"Missing bundled provenance: {prov_path}"

        bundles, resolved_indices = load_stage4_field_stack(
            str(vel_path),
            str(prov_path),
            slice_axis="z",
            slice_indices=slice_indices,
        )

        stack_theta_stds: list[float] = []
        stack_grad_means: list[float] = []
        for k in range(4):
            rotated_bundles = [_rotate_bundle_90(b, k) for b in bundles]
            out = encode_field_stack(
                rotated_bundles, slice_indices=resolved_indices, slice_axis="z"
            )
            desc = out.summary["stack_descriptors"]
            t_std = desc["tb_stack_theta_std_mean"]
            g_mean = desc["tb_stack_grad_mean"]
            assert math.isfinite(t_std)
            assert math.isfinite(g_mean)
            stack_theta_stds.append(t_std)
            stack_grad_means.append(g_mean)

        assert max(stack_theta_stds) - min(stack_theta_stds) < 1e-6, (
            f"{vel_filename}: tb_stack_theta_std_mean drifted across 90-deg "
            f"rotations: {stack_theta_stds}"
        )
        assert max(stack_grad_means) - min(stack_grad_means) < 1e-6, (
            f"{vel_filename}: tb_stack_grad_mean drifted across 90-deg "
            f"rotations: {stack_grad_means}"
        )
