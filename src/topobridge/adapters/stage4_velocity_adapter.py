"""Stage 4 simulation adapter — reads velocity_field.npz from coldplate-design-engine.

This adapter is READ-ONLY. It does NOT import coldplate-design-engine Python modules.
It reads emitted artifact files only.

Physical setting (from solver.py audit):
  Velocity is Darcy velocity: v = -(k/μ) ∇p  (m/s)
  Flow direction: z-axis (inlet at z=0, outlet at z=nz-1)
  vx and vy are cross-sectional components (transverse to main flow)
  vz is the axial (through-plane) component

Bridge contract mapping (non-negotiable, not a physics claim):
  u = vx[:, :, slice_z]   — cross-sectional x-velocity
  v = vy[:, :, slice_z]   — cross-sectional y-velocity
  solid_mask = (magnitude < solid_threshold) & fluid_void  [NOTE below]
  scalar = vz[:, :, slice_z]  (optional — axial velocity, passed through as scalar)

NOTE — solid detection:
  Stage 4 does NOT separately emit a solid mask array. The only reliable
  way to detect solid cells from emitted artifacts alone is near-zero
  velocity magnitude. This is confirmed by:
    solid count = 55601 of 125000 = 0.444808 fraction
    porosity = 0.555192, so fluid fraction = 0.555192 — matches 69399/125000
  solid_threshold is intentionally set conservatively at 1e-3 x max_mag.
  This is documented as NOT_PROVEN for absolute accuracy.

CLAIM TIERS for this adapter:
  IMPLEMENTED: reads real artifact files, extracts 2D slice, builds FieldBundle
  NOT_PROVEN: that vx/vy slice semantics correspond to bridge signature semantics
  NOT_PROVEN: solid detection from velocity threshold is perfectly accurate
  NOT_PROVEN: z=25 (mid-slice) is the physically representative cross-section
"""

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from topobridge.adapters.coldplate_field_loader import FieldBundle, FieldProvenance
from topobridge.io.provenance import compute_file_sha256

# Sentinel for solid detection threshold fraction of max velocity magnitude
_SOLID_DETECTION_FRACTION = 1e-3


@dataclass
class Stage4SliceConfig:
    """Configuration for slicing a 3D Stage 4 field to 2D.

    Attributes:
        velocity_field_path: Path to velocity_field.npz
        provenance_path: Path to provenance.json sidecar
        slice_axis: Axis to slice along. 'z' = cross-section perpendicular to flow.
        slice_index: Index along slice_axis. None = mid-point.
        solid_threshold_fraction: Fraction of max magnitude below which pixels are
            flagged solid.
        include_axial_as_scalar: If True, vz slice is passed as optional scalar.
    """

    velocity_field_path: str
    provenance_path: str
    slice_axis: str = "z"  # 'x', 'y', or 'z'
    slice_index: int | None = None  # None = midpoint
    solid_threshold_fraction: float = _SOLID_DETECTION_FRACTION
    include_axial_as_scalar: bool = True


# Axis -> (u_key, v_key, scalar_key) mapping matching Stage 4 (nx, ny, nz) layout
_AXIS_COMPONENT_ROLES: dict[str, tuple[str, str, str]] = {
    "z": ("vx", "vy", "vz"),
    "y": ("vx", "vz", "vy"),
    "x": ("vy", "vz", "vx"),
}

_AXIS_INDEX: dict[str, int] = {"x": 0, "y": 1, "z": 2}


def _extract_2d_slices(
    arr_3d: np.ndarray,
    axis: str,
    slice_indices: list[int],
    dtype: Any = np.float64,
) -> list[np.ndarray]:
    """Extract requested 2D planes, transpose to (ny, nx), and copy."""
    slices: list[np.ndarray] = []
    if axis == "z":
        for sidx in slice_indices:
            plane = arr_3d[:, :, sidx].T
            slices.append(np.array(plane, dtype=dtype, copy=True, order="C"))
    elif axis == "y":
        for sidx in slice_indices:
            plane = arr_3d[:, sidx, :].T
            slices.append(np.array(plane, dtype=dtype, copy=True, order="C"))
    else:  # axis == "x"
        for sidx in slice_indices:
            plane = arr_3d[sidx, :, :].T
            slices.append(np.array(plane, dtype=dtype, copy=True, order="C"))
    return slices


def _validate_and_cast_solid_mask_slice(raw_mask: np.ndarray) -> np.ndarray:
    """Validate a 2D solid_mask slice contains only 0/1 values and cast to uint8."""
    if not (
        np.issubdtype(raw_mask.dtype, np.bool_)
        or np.issubdtype(raw_mask.dtype, np.integer)
        or np.issubdtype(raw_mask.dtype, np.floating)
    ):
        raise ValueError(
            "'solid_mask' must have bool, integer, or floating dtype, "
            f"got {raw_mask.dtype}"
        )
    if not ((raw_mask == 0) | (raw_mask == 1)).all():
        unique_vals = np.unique(raw_mask)
        raise ValueError(f"'solid_mask' must contain only 0 and 1. Got: {unique_vals}")
    return np.array(raw_mask, dtype=np.uint8, copy=True, order="C")


def _load_stage4_field_bundles(
    velocity_field_path: str,
    provenance_path: str,
    slice_axis: str,
    resolve_indices: Callable[[int], list[int]],
    solid_threshold_fraction: float = _SOLID_DETECTION_FRACTION,
    include_axial_as_scalar: bool = True,
) -> tuple[list[FieldBundle], list[int]]:
    """Stream one 3D velocity component at a time and build validated FieldBundles."""
    vel_path = Path(velocity_field_path).resolve()
    prov_path = Path(provenance_path).resolve()

    if not vel_path.exists():
        raise FileNotFoundError(f"velocity_field.npz not found: {vel_path}")
    if not prov_path.exists():
        raise FileNotFoundError(f"provenance.json not found: {prov_path}")

    ax = slice_axis.lower()
    if ax not in _AXIS_COMPONENT_ROLES:
        raise ValueError(f"slice_axis must be 'x', 'y', or 'z', got '{ax}'")

    # --- Hash the raw file once ---
    input_sha256 = compute_file_sha256(vel_path)

    u_key, v_key, scalar_key = _AXIS_COMPONENT_ROLES[ax]

    extracted: dict[str, list[np.ndarray]] = {}
    explicit_mask_slices: list[np.ndarray] | None = None
    resolved_indices: list[int] = []
    volume_shape: tuple[int, ...] | None = None

    # --- Stream 3D arrays sequentially (read-only, no parent-repo import) ---
    required_keys = ("vx", "vy", "vz")
    with np.load(str(vel_path), allow_pickle=False) as data:
        for k in required_keys:
            if k not in data:
                available = list(data.keys())
                raise ValueError(
                    f"velocity_field.npz missing key '{k}'. Available: {available}"
                )

        for key in required_keys:
            arr_3d = data[key]
            if volume_shape is None:
                if arr_3d.ndim != 3:
                    raise ValueError(
                        "Expected 3D arrays in velocity_field.npz, "
                        f"got shape {arr_3d.shape}"
                    )
                volume_shape = arr_3d.shape
                dim_size = volume_shape[_AXIS_INDEX[ax]]
                resolved_indices = resolve_indices(dim_size)
            elif arr_3d.shape != volume_shape:
                raise ValueError("vx, vy, vz must all have the same shape")

            # Extract all three velocity components so 3D magnitude masking and
            # NaN validation remain accurate even when include_axial_as_scalar=False.
            extracted[key] = _extract_2d_slices(arr_3d, ax, resolved_indices)

            # Release the 3D array immediately before reading the next component
            del arr_3d

        if "solid_mask" in data:
            mask_3d = data["solid_mask"]
            if mask_3d.ndim != 3 or mask_3d.shape != volume_shape:
                raise ValueError(
                    "Optional 'solid_mask' in velocity_field.npz must be 3D with "
                    f"shape {volume_shape}, got shape {mask_3d.shape}"
                )
            explicit_mask_slices = _extract_2d_slices(
                mask_3d, ax, resolved_indices, dtype=None
            )
            del mask_3d

    with open(prov_path, encoding="utf-8") as f:
        raw_provenance = json.load(f)

    u_slices = extracted[u_key]
    v_slices = extracted[v_key]
    axial_slices = extracted[scalar_key]

    bundles: list[FieldBundle] = []
    for pos, sidx in enumerate(resolved_indices):
        u_2d = u_slices[pos]
        v_2d = v_slices[pos]
        axial_2d = axial_slices[pos]
        scalar_2d = axial_2d if include_axial_as_scalar else None
        grid_ny, grid_nx = u_2d.shape

        # --- Sort out NaN from solid region (Stage 4 uses 0-velocity not NaN) ---
        # Velocity slices should have no NaN; any NaN means data corruption.
        if np.isnan(u_2d).any() or np.isnan(v_2d).any() or np.isnan(axial_2d).any():
            raise ValueError(
                "NaN found in sliced velocity field. Data may be corrupted. "
                "Stage 4 should use zero-velocity for solid cells, not NaN."
            )

        # --- Solid mask: honor explicit solid_mask if present, else threshold ---
        if explicit_mask_slices is not None:
            solid_mask = _validate_and_cast_solid_mask_slice(explicit_mask_slices[pos])
            solid_detection_method = "explicit_solid_mask"
        else:
            mag_2d = np.sqrt(u_2d**2 + v_2d**2 + axial_2d**2)
            max_mag = float(mag_2d.max())
            if max_mag <= 0.0:
                solid_mask = np.ones(mag_2d.shape, dtype=np.uint8)
            else:
                threshold = solid_threshold_fraction * max_mag
                solid_mask = (mag_2d < threshold).astype(np.uint8)
            solid_detection_method = "velocity_magnitude_threshold"

        # --- Build provenance from parsed stage4 provenance dict ---
        provenance = _build_stage4_provenance(
            raw_provenance,
            grid_nx,
            grid_ny,
            ax,
            sidx,
            solid_detection_method=solid_detection_method,
        )

        bundles.append(
            FieldBundle(
                u=u_2d,
                v=v_2d,
                solid_mask=solid_mask,
                scalar=scalar_2d,
                provenance=provenance,
                input_path=str(vel_path),
                input_sha256=input_sha256,
            )
        )

    return bundles, resolved_indices


def load_stage4_field_bundle(config: Stage4SliceConfig) -> FieldBundle:
    """Load a 2D bridge FieldBundle from a Stage 4 velocity_field.npz artifact.

    This function:
    1. Reads velocity_field.npz (keys: vx, vy, vz, optional solid_mask) — read-only
    2. Slices the 3D array at the requested z (or x/y) index
    3. Uses explicit solid_mask if present, else detects solid cells via near-zero
       velocity magnitude threshold (classifying zero-velocity slices as all-solid)
    4. Reads provenance.json to build FieldProvenance
    5. Returns a FieldBundle compatible with field_to_signatures()

    Args:
        config: Stage4SliceConfig with paths and slice parameters.

    Returns:
        FieldBundle ready for bridge encoding.

    Raises:
        FileNotFoundError: If velocity_field.npz or provenance.json not found.
        ValueError: On format mismatch or invalid slice index.
    """
    ax = config.slice_axis.lower()

    def _resolve_single(dim_size: int) -> list[int]:
        sidx = config.slice_index if config.slice_index is not None else dim_size // 2
        _check_slice_index(sidx, dim_size, ax)
        return [sidx]

    bundles, _ = _load_stage4_field_bundles(
        velocity_field_path=config.velocity_field_path,
        provenance_path=config.provenance_path,
        slice_axis=config.slice_axis,
        resolve_indices=_resolve_single,
        solid_threshold_fraction=config.solid_threshold_fraction,
        include_axial_as_scalar=config.include_axial_as_scalar,
    )
    return bundles[0]


def _build_stage4_provenance(
    raw: dict[str, Any],
    grid_nx: int,
    grid_ny: int,
    slice_axis: str,
    slice_index: int,
    solid_detection_method: str = "velocity_magnitude_threshold",
) -> FieldProvenance:
    """Build a FieldProvenance from an already-parsed Stage 4 provenance dict.

    Maps stage4 fields to bridge field contract provenance schema.
    All field name mappings are explicit — no assumptions about semantics.
    Creates a fresh preprocessing list for every slice.
    """
    git_sha = raw.get("git_sha")
    timestamp = raw.get("timestamp")
    candidate_id = raw.get("candidate_id", "unknown")
    stage = raw.get("stage", "stage4_sim")

    # Extract voxel_size_mm from simulation grid if present
    sim = raw.get("simulation", {})
    grid_info = sim.get("grid", {})
    voxel_size_mm = grid_info.get("voxel_size_mm")

    # Provenance preprocessing steps for the slicing operation (fresh list per slice)
    preprocessing = [
        f"stage4_velocity_field_slice:axis={slice_axis},index={slice_index}",
        f"solid_detection:method={solid_detection_method}",
        "axes_transpose:stage4_nx_ny_nz_to_bridge_ny_nx",
    ]

    return FieldProvenance(
        schema_version="1.0.0",
        source_repo="coldplate-design-engine",
        source_stage=stage,
        source_artifact=f"{candidate_id}/velocity_field.npz",
        source_commit=git_sha,
        preprocessing=preprocessing,
        grid_nx=grid_nx,
        grid_ny=grid_ny,
        grid_dx=voxel_size_mm,
        grid_dy=voxel_size_mm,
        field_frozen_at=timestamp,
    )


def _check_slice_index(sidx: int, dim_size: int, axis: str) -> None:
    if not (0 <= sidx < dim_size):
        raise ValueError(
            f"slice_index={sidx} out of range for axis '{axis}' with size {dim_size}. "
            f"Valid range: [0, {dim_size - 1}]"
        )


def resolve_axial_slice_indices(
    dim_size: int,
    slice_indices: list | None = None,
    n_slices: int = 5,
    margin_fraction: float = 0.1,
) -> list:
    """Deterministically resolve axial slice indices along a 3D field axis.

    If `slice_indices` is provided, validates and returns sorted unique integers.
    Otherwise selects `n_slices` evenly spaced interior slices avoiding boundary faces.
    """
    if dim_size < 1:
        raise ValueError(f"dim_size must be >= 1, got {dim_size}")

    if slice_indices is not None:
        if not slice_indices:
            raise ValueError("slice_indices must be non-empty when provided.")
        resolved = sorted({int(idx) for idx in slice_indices})
        for idx in resolved:
            _check_slice_index(idx, dim_size, "axial")
        return resolved

    if n_slices < 1:
        raise ValueError(f"n_slices must be >= 1, got {n_slices}")

    if n_slices == 1:
        return [dim_size // 2]

    margin = round(dim_size * margin_fraction)
    low = min(max(margin, 0), dim_size - 1)
    high = max(min(dim_size - 1 - margin, dim_size - 1), low)
    if high == low:
        return [low]

    raw = np.linspace(low, high, num=min(n_slices, high - low + 1))
    resolved = sorted({round(float(v)) for v in raw})
    return resolved


def load_stage4_field_stack(
    velocity_field_path: str,
    provenance_path: str,
    slice_axis: str = "z",
    slice_indices: list | None = None,
    n_slices: int = 5,
    solid_threshold_fraction: float = _SOLID_DETECTION_FRACTION,
    include_axial_as_scalar: bool = True,
) -> tuple[list, list]:
    """Load an axial stack of 2D FieldBundles from a 3D Stage 4 velocity_field.npz.

    Reads the 3D artifact once, resolves deterministic slice indices, and constructs
    one validated FieldBundle per slice with explicit slice provenance.

    Returns:
        Tuple of (bundles, resolved_slice_indices).
    """
    return _load_stage4_field_bundles(
        velocity_field_path=velocity_field_path,
        provenance_path=provenance_path,
        slice_axis=slice_axis,
        resolve_indices=lambda dim_size: resolve_axial_slice_indices(
            dim_size=dim_size,
            slice_indices=slice_indices,
            n_slices=n_slices,
        ),
        solid_threshold_fraction=solid_threshold_fraction,
        include_axial_as_scalar=include_axial_as_scalar,
    )
