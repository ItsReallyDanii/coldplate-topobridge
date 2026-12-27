"""Bridge-local encoder: field bundle → signature stream.

IMPLEMENTED: theta = atan2(v, u), low-signal mask, bridge-local descriptors.
NOT_PROVEN: any physical or topological interpretation of outputs.

DO NOT label outputs with TopoStream token_type fields.
DO NOT compute winding numbers or vortex charges.
See GUARDRAILS.md and docs/UNCERTAINTIES.md for what is and is not claimed.
"""

import hashlib
import json
import math
import re
from dataclasses import dataclass
from typing import Any

import numpy as np

from topobridge.adapters.coldplate_field_loader import FieldBundle

# Default low-signal threshold as fraction of max magnitude
_DEFAULT_LOW_SIGNAL_FRACTION = 0.01

# Fast-path guard for plain JSON strings: ASCII with no control chars, '"', or '\'.
_UNSAFE_JSON_ASCII_SEARCH = re.compile(r'[\x00-\x1f\x7f"\\]').search
_ISFINITE = math.isfinite

# Absolute floor: if max transverse magnitude is below this value, the
# angle field is undefined because atan2(~0, ~0) produces arbitrary
# sign-bit angles at floating-point machine epsilon.
# For Darcy solvers this is ~1e-9 m/s vs axial ~200 m/s — undeniably
# noise, not signal. Threshold is 1e-6 m/s (7 decades above typical
# Darcy noise, still 8 decades below any meaningful transverse flow).
_TRANSVERSE_ABSOLUTE_FLOOR = 1e-6  # m/s (or dimensionless — same field units)

# Positive floor for mean resultant length R when computing circular standard
# deviation sqrt(-2 * ln(R)) so R = 0 stays finite and R > 1 never produces NaN.
_CIRCULAR_R_EPS = 1e-12

_TWO_PI = 2.0 * np.pi
_INV_TWO_PI = 1.0 / _TWO_PI


def _wrap_angle_diff(dtheta: np.ndarray) -> np.ndarray:
    """Wrap angular differences into [-pi, pi] across the +-pi branch cut."""
    return dtheta - _TWO_PI * np.rint(dtheta * _INV_TWO_PI)


def _wrapped_gradient_2d(
    theta_field: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute 2D finite differences of an angular field with circular wrapping.

    Matches numpy.gradient (1st-order forward/backward differences at edges,
    2nd-order central differences in the interior, unit grid spacing) while
    wrapping every angular difference into [-pi, pi] before dividing by step.
    """
    ny, nx = theta_field.shape
    grad_i = np.full((ny, nx), np.nan, dtype=np.float64)
    grad_j = np.full((ny, nx), np.nan, dtype=np.float64)

    if ny >= 2:
        grad_i[0, :] = _wrap_angle_diff(theta_field[1, :] - theta_field[0, :])
        grad_i[-1, :] = _wrap_angle_diff(theta_field[-1, :] - theta_field[-2, :])
        if ny >= 3:
            grad_i[1:-1, :] = (
                _wrap_angle_diff(theta_field[2:, :] - theta_field[:-2, :]) / 2.0
            )

    if nx >= 2:
        grad_j[:, 0] = _wrap_angle_diff(theta_field[:, 1] - theta_field[:, 0])
        grad_j[:, -1] = _wrap_angle_diff(theta_field[:, -1] - theta_field[:, -2])
        if nx >= 3:
            grad_j[:, 1:-1] = (
                _wrap_angle_diff(theta_field[:, 2:] - theta_field[:, :-2]) / 2.0
            )

    return grad_i, grad_j


@dataclass(slots=True)
class SignatureRecord:
    """One spatial cell in the bridge signature stream.

    Fields correspond exactly to bridge_signature_stream.schema.json.
    """

    schema_version: str
    bridge_schema_id: str
    record_id: str
    i: int
    j: int
    is_solid: bool
    is_low_signal: bool
    theta_bridge: float | None  # None if solid or low-signal
    magnitude: float
    scalar: float | None  # None if no scalar provided

    def to_dict(self) -> dict[str, Any]:
        return {
            "bridge_schema_id": self.bridge_schema_id,
            "i": self.i,
            "is_low_signal": self.is_low_signal,
            "is_solid": self.is_solid,
            "j": self.j,
            "magnitude": self.magnitude,
            "record_id": self.record_id,
            "scalar": self.scalar,
            "schema_version": self.schema_version,
            "theta_bridge": self.theta_bridge,
        }

    def to_json_line(self) -> str:
        """Serialize to a canonical sorted-key JSON string matching json.dumps().

        Uses a guarded direct f-string fast path for plain ASCII strings and
        finite primitive numbers, falling back to ``json.dumps(self.to_dict(),
        sort_keys=True)`` for any value requiring escaping or special handling.
        """
        bridge_schema_id = self.bridge_schema_id
        record_id = self.record_id
        schema_version = self.schema_version
        i = self.i
        j = self.j
        is_low_signal = self.is_low_signal
        is_solid = self.is_solid
        magnitude = self.magnitude
        scalar = self.scalar
        theta_bridge = self.theta_bridge

        if (
            type(bridge_schema_id) is str
            and type(record_id) is str
            and type(schema_version) is str
            and bridge_schema_id.isascii()
            and record_id.isascii()
            and schema_version.isascii()
            and _UNSAFE_JSON_ASCII_SEARCH(bridge_schema_id) is None
            and _UNSAFE_JSON_ASCII_SEARCH(record_id) is None
            and _UNSAFE_JSON_ASCII_SEARCH(schema_version) is None
            and type(i) is int
            and type(j) is int
            and type(is_low_signal) is bool
            and type(is_solid) is bool
            and (
                (type(magnitude) is float and _ISFINITE(magnitude))
                or type(magnitude) is int
            )
            and (
                scalar is None
                or (type(scalar) is float and _ISFINITE(scalar))
                or type(scalar) is int
            )
            and (
                theta_bridge is None
                or (type(theta_bridge) is float and _ISFINITE(theta_bridge))
                or type(theta_bridge) is int
            )
        ):
            return (
                f'{{"bridge_schema_id": "{bridge_schema_id}", '
                f'"i": {i}, '
                f'"is_low_signal": {"true" if is_low_signal else "false"}, '
                f'"is_solid": {"true" if is_solid else "false"}, '
                f'"j": {j}, '
                f'"magnitude": {magnitude}, '
                f'"record_id": "{record_id}", '
                f'"scalar": {"null" if scalar is None else scalar}, '
                f'"schema_version": "{schema_version}", '
                f'"theta_bridge": {"null" if theta_bridge is None else theta_bridge}}}'
            )
        return json.dumps(self.to_dict(), sort_keys=True)


@dataclass
class EncoderOutput:
    """Complete output from field_to_signatures()."""

    records: list[SignatureRecord]
    theta_field: np.ndarray  # (ny, nx), nan where solid or low-signal
    low_signal_mask: np.ndarray  # (ny, nx) bool
    magnitude_field: np.ndarray  # (ny, nx) float64
    low_signal_threshold: float
    summary: dict[str, Any]


def field_to_signatures(
    bundle: FieldBundle,
    low_signal_threshold_fraction: float = _DEFAULT_LOW_SIGNAL_FRACTION,
    include_records: bool = True,
) -> EncoderOutput:
    """Encode a validated FieldBundle into a bridge-local signature stream.

    Steps:
    1. Compute vector magnitude at every pixel
    2. Determine low-signal mask: fluid pixels where magnitude < threshold
    3. Compute theta_bridge = atan2(v, u) for non-solid, non-low-signal pixels
    4. Generate deterministic per-pixel records (when include_records is True)
    5. Compute summary statistics

    Args:
        bundle: Validated FieldBundle from load_field_bundle().
        low_signal_threshold_fraction: Pixels with magnitude < this fraction of
            max magnitude are flagged as low-signal. Default 0.01 (1%).
        include_records: Whether to hash and allocate per-pixel SignatureRecord
            objects. Set to False when only summary/array outputs are needed.

    Returns:
        EncoderOutput with records, fields, and summary.

    Notes (GUARDRAILS):
    - theta_bridge is a geometric angle. It is NOT a spin orientation.
    - Records do NOT contain 'charge' or 'token_type' fields.
    - low_signal_mask has no physical interpretation beyond "small vector".
    """
    ny, nx = bundle.shape
    u = bundle.u
    v = bundle.v
    solid_mask = bundle.solid_mask.astype(bool)  # True = solid
    scalar = bundle.scalar

    # Step 1: Magnitude
    magnitude_field = np.sqrt(u**2 + v**2)

    # Step 2: Low-signal threshold
    # Primary: relative threshold = fraction of max transverse magnitude.
    # Secondary: absolute floor — if max transverse magnitude is below the
    #   absolute floor, atan2(v, u) is undefined (arbitrary sign-bit angles
    #   at machine epsilon). In that case ALL fluid pixels are low-signal.
    #   This correctly handles all-fluid Darcy fields where vx≈vy≈0.
    max_mag = magnitude_field.max()
    if max_mag == 0.0 or max_mag < _TRANSVERSE_ABSOLUTE_FLOOR:
        # Entire transverse field is at or below machine-epsilon noise.
        # Mark all non-solid pixels as low-signal.
        threshold = max_mag  # record the actual max for provenance
        low_signal_mask = ~solid_mask  # all fluid pixels
    else:
        threshold = low_signal_threshold_fraction * max_mag
        # Low-signal: fluid pixels only (solid already excluded from analysis)
        low_signal_mask = (~solid_mask) & (magnitude_field < threshold)

    # Step 3: Theta field
    # Only compute for fluid, valid-signal pixels
    active_mask = (~solid_mask) & (~low_signal_mask)
    u_active = u[active_mask]
    v_active = v[active_mask]
    active_thetas = np.arctan2(v_active, u_active)
    theta_field = np.full((ny, nx), np.nan, dtype=np.float64)
    theta_field[active_mask] = active_thetas

    # Step 4: Generate records
    # Use deterministic record IDs: sha256(input_hash + ":" + i + ":" + j)[:16]
    records: list[SignatureRecord] = []

    if include_records:
        base_hasher = hashlib.sha256(f"{bundle.input_sha256}:".encode())
        col_bytes = [str(j).encode("ascii") for j in range(nx)]
        scalar_f64 = (
            scalar.astype(np.float64, copy=False) if scalar is not None else None
        )
        make_record = SignatureRecord
        append_record = records.append

        if scalar_f64 is not None:
            for i in range(ny):
                row_hasher = base_hasher.copy()
                row_hasher.update(f"{i}:".encode("ascii"))
                row_copy = row_hasher.copy
                for j, (
                    j_bytes,
                    is_solid,
                    is_low_sig,
                    mag,
                    theta_val,
                    sc_val,
                ) in enumerate(
                    zip(
                        col_bytes,
                        solid_mask[i].tolist(),
                        low_signal_mask[i].tolist(),
                        magnitude_field[i].tolist(),
                        theta_field[i].tolist(),
                        scalar_f64[i].tolist(),
                        strict=True,
                    )
                ):
                    cell_hasher = row_copy()
                    cell_hasher.update(j_bytes)
                    append_record(
                        make_record(
                            "1.0.0",
                            "bridge_signature_stream",
                            cell_hasher.hexdigest()[:16],
                            i,
                            j,
                            is_solid,
                            is_low_sig,
                            None if is_solid or is_low_sig else theta_val,
                            mag,
                            sc_val,
                        )
                    )
        else:
            for i in range(ny):
                row_hasher = base_hasher.copy()
                row_hasher.update(f"{i}:".encode("ascii"))
                row_copy = row_hasher.copy
                for j, (
                    j_bytes,
                    is_solid,
                    is_low_sig,
                    mag,
                    theta_val,
                ) in enumerate(
                    zip(
                        col_bytes,
                        solid_mask[i].tolist(),
                        low_signal_mask[i].tolist(),
                        magnitude_field[i].tolist(),
                        theta_field[i].tolist(),
                        strict=True,
                    )
                ):
                    cell_hasher = row_copy()
                    cell_hasher.update(j_bytes)
                    append_record(
                        make_record(
                            "1.0.0",
                            "bridge_signature_stream",
                            cell_hasher.hexdigest()[:16],
                            i,
                            j,
                            is_solid,
                            is_low_sig,
                            None if is_solid or is_low_sig else theta_val,
                            mag,
                            None,
                        )
                    )

    # Step 5: Summary statistics
    # Only computed over active (non-solid, non-low-signal) pixels
    n_active = int(active_mask.sum())
    n_solid = int(solid_mask.sum())
    n_low_signal = int(low_signal_mask.sum())
    n_total = ny * nx

    if n_active > 0:
        active_mags = magnitude_field[active_mask]
        if threshold > 0.0 or bool(np.all(active_mags > 0.0)):
            cos_active = u_active / active_mags
            sin_active = v_active / active_mags
        else:
            nonzero = active_mags > 0.0
            cos_active = np.empty(active_mags.shape, dtype=np.float64)
            sin_active = np.empty(active_mags.shape, dtype=np.float64)
            if bool(np.any(nonzero)):
                cos_active[nonzero] = u_active[nonzero] / active_mags[nonzero]
                sin_active[nonzero] = v_active[nonzero] / active_mags[nonzero]
            zero = ~nonzero
            cos_active[zero] = np.cos(active_thetas[zero])
            sin_active[zero] = np.sin(active_thetas[zero])
        cos_mean = float(np.mean(cos_active))
        sin_mean = float(np.mean(sin_active))
        resultant_length = float(np.hypot(cos_mean, sin_mean))
        theta_mean = (
            float(np.arctan2(sin_mean, cos_mean))
            if resultant_length > _CIRCULAR_R_EPS
            else 0.0
        )
        r_clamped = float(np.clip(resultant_length, _CIRCULAR_R_EPS, 1.0))
        theta_std = (
            0.0 if r_clamped >= 1.0 else float(np.sqrt(-2.0 * np.log(r_clamped)))
        )
        theta_abs_mean = float(np.mean(np.abs(active_thetas)))

        mag_mean = float(np.mean(active_mags))
        mag_std = float(np.std(active_mags))

        # Circularly wrapped gradient of theta field (only over active region)
        # Signals spatial variability of flow direction. NOT a winding number.
        grad_i, grad_j = _wrapped_gradient_2d(theta_field)
        # Use non-nan gradients only
        grad_mag = np.sqrt(grad_i**2 + grad_j**2)
        valid_grad = np.isfinite(grad_mag) & active_mask
        gradient_mean = (
            float(np.mean(grad_mag[valid_grad])) if valid_grad.any() else 0.0
        )
        gradient_max = float(np.max(grad_mag[valid_grad])) if valid_grad.any() else 0.0
    else:
        theta_mean = 0.0
        theta_std = 0.0
        theta_abs_mean = 0.0
        mag_mean = 0.0
        mag_std = 0.0
        gradient_mean = 0.0
        gradient_max = 0.0

    transverse_max_ratio: float | None = None
    if scalar is not None:
        mean_abs_scalar = float(np.nanmean(np.abs(scalar)))
        if mean_abs_scalar > 0:
            transverse_max_ratio = float(max_mag / mean_abs_scalar)

    summary = {
        "schema_version": "1.0.0",
        "bridge_schema_id": "bridge_summary",
        "input_sha256": bundle.input_sha256,
        "source_repo": bundle.provenance.source_repo,
        "source_stage": bundle.provenance.source_stage,
        "grid_shape": [ny, nx],
        "n_total_pixels": n_total,
        "n_solid_pixels": n_solid,
        "n_low_signal_pixels": n_low_signal,
        "n_active_pixels": n_active,
        "solid_fraction": n_solid / n_total,
        "low_signal_fraction": n_low_signal / (n_total - n_solid)
        if (n_total - n_solid) > 0
        else 0.0,
        "active_fraction": n_active / n_total,
        "low_signal_threshold": float(threshold),
        "theta_stats": {
            "mean_rad": theta_mean,
            "std_rad": theta_std,
            "abs_mean_rad": theta_abs_mean,
        },
        "magnitude_stats": {
            "mean": mag_mean,
            "std": mag_std,
            "global_max": float(max_mag),
        },
        "gradient_stats": {
            "mean_grad_mag": gradient_mean,
            "max_grad_mag": gradient_max,
            "NOTE": (
                "Gradient of theta_bridge over active pixels only. "
                "NOT a winding number or vortex charge."
            ),
        },
        "has_scalar": bundle.scalar is not None,
        "claim_tier": "IMPLEMENTED",
        "NOT_PROVEN": [
            "Any physical interpretation of bridge signatures",
            "Correspondence between gradient_stats and flow topology",
            "Equivalence with TopoStream token semantics",
        ],
        # Transverse-to-axial ratio: present only when scalar (axial) field is
        # available. This is the correct G5 gate criterion for Darcy fields with
        # zero transverse flow.
        # Value < 1e-5 indicates the transverse field is at machine-epsilon noise level.
        # NOT a physical claim — a numerical validity check for atan2 inputs.
        "transverse_max_ratio": transverse_max_ratio,
    }

    return EncoderOutput(
        records=records,
        theta_field=theta_field,
        low_signal_mask=low_signal_mask,
        magnitude_field=magnitude_field,
        low_signal_threshold=float(threshold),
        summary=summary,
    )


# Transverse-to-axial ratio threshold below which transverse flow is treated as
# numerical noise (G5 negative control threshold).
_TRANSVERSE_VALIDITY_THRESHOLD = 1e-5


@dataclass
class StackEncoderOutput:
    """Complete output from encode_field_stack() across an axial stack of slices."""

    slice_indices: list[int]
    slice_axis: str
    slice_outputs: list[EncoderOutput]
    summary: dict[str, Any]
    stack_sha256: str


def encode_field_stack(
    bundles: list[FieldBundle],
    slice_indices: list[int] | None = None,
    slice_axis: str = "z",
    low_signal_threshold_fraction: float = _DEFAULT_LOW_SIGNAL_FRACTION,
) -> StackEncoderOutput:
    """Deterministically encode and aggregate an axial stack of 2D cross-section slices.

    Aggregates bridge-local descriptors across slices:
      - tb_stack_theta_std_mean: mean of per-slice theta_std
      - tb_stack_grad_mean: mean of per-slice gradient_mean
      - tb_stack_trans_ratio_mean: mean of per-slice transverse_max_ratio (or None)

    Retains per-slice transverse_max_ratio as a numerical validity check for
    zero-transverse-flow inputs.

    Notes (GUARDRAILS):
    - Single-slice theta_std and grad_mean must NEVER be used to rank 3D TPMS
      candidates because slice-to-slice noise exceeds inter-candidate separation.
    - Multi-slice descriptors are secondary-only and remain disabled until a
      Navier-Stokes CHT LOFO promotion gate passes.
    - Descriptors are NOT vortex charges or winding numbers.
    """
    if not bundles:
        raise ValueError("encode_field_stack requires at least one FieldBundle slice.")

    if slice_indices is None:
        resolved_indices = list(range(len(bundles)))
    else:
        if len(slice_indices) != len(bundles):
            raise ValueError(
                f"slice_indices length ({len(slice_indices)}) must match "
                f"bundles length ({len(bundles)})."
            )
        if len(set(slice_indices)) != len(slice_indices):
            raise ValueError(f"slice_indices must be unique, got {slice_indices}.")
        resolved_indices = [int(i) for i in slice_indices]

    # Sort deterministically by slice_index so aggregation is order-invariant.
    ordered_pairs = sorted(
        zip(resolved_indices, bundles, strict=True), key=lambda item: item[0]
    )
    sorted_indices = [idx for idx, _ in ordered_pairs]
    sorted_bundles = [b for _, b in ordered_pairs]

    slice_outputs: list[EncoderOutput] = []
    per_slice_summaries: list[dict[str, Any]] = []
    theta_stds: list[float] = []
    grad_means: list[float] = []
    trans_ratios: list[float] = []
    solid_fracs: list[float] = []
    active_fracs: list[float] = []
    low_sig_fracs: list[float] = []
    zero_transverse_slices: list[int] = []

    for sidx, bundle in zip(sorted_indices, sorted_bundles, strict=True):
        enc = field_to_signatures(
            bundle,
            low_signal_threshold_fraction=low_signal_threshold_fraction,
            include_records=False,
        )
        slice_outputs.append(enc)
        s = enc.summary

        t_std = float(s["theta_stats"]["std_rad"])
        g_mean = float(s["gradient_stats"]["mean_grad_mag"])
        t_ratio = s["transverse_max_ratio"]
        s_frac = float(s["solid_fraction"])
        a_frac = float(s["active_fraction"])
        ls_frac = float(s["low_signal_fraction"])

        theta_stds.append(t_std)
        grad_means.append(g_mean)
        solid_fracs.append(s_frac)
        active_fracs.append(a_frac)
        low_sig_fracs.append(ls_frac)

        is_zero_trans = False
        if t_ratio is not None:
            t_ratio_f = float(t_ratio)
            trans_ratios.append(t_ratio_f)
            if t_ratio_f < _TRANSVERSE_VALIDITY_THRESHOLD:
                is_zero_trans = True
                zero_transverse_slices.append(sidx)

        per_slice_summaries.append(
            {
                "slice_index": sidx,
                "input_sha256": s["input_sha256"],
                "grid_shape": s["grid_shape"],
                "n_active_pixels": s["n_active_pixels"],
                "n_solid_pixels": s["n_solid_pixels"],
                "n_low_signal_pixels": s["n_low_signal_pixels"],
                "solid_fraction": s_frac,
                "active_fraction": a_frac,
                "low_signal_fraction": ls_frac,
                "theta_std": t_std,
                "grad_mean": g_mean,
                "transverse_max_ratio": float(t_ratio) if t_ratio is not None else None,
                "zero_transverse_flow": is_zero_trans,
            }
        )

    tb_stack_theta_std_mean = float(np.mean(theta_stds))
    tb_stack_theta_std_std = float(np.std(theta_stds))
    tb_stack_grad_mean = float(np.mean(grad_means))
    tb_stack_grad_std = float(np.std(grad_means))
    tb_stack_trans_ratio_mean = float(np.mean(trans_ratios)) if trans_ratios else None
    tb_stack_trans_ratio_max = float(np.max(trans_ratios)) if trans_ratios else None

    canonical_payload = {
        "slice_axis": slice_axis,
        "slice_indices": sorted_indices,
        "low_signal_threshold_fraction": float(low_signal_threshold_fraction),
        "per_slice_summaries": per_slice_summaries,
    }
    stack_sha256 = hashlib.sha256(
        json.dumps(canonical_payload, sort_keys=True).encode("utf-8")
    ).hexdigest()

    first_prov = sorted_bundles[0].provenance
    summary: dict[str, Any] = {
        "schema_version": "1.0.0",
        "bridge_schema_id": "bridge_stack_summary",
        "stack_sha256": stack_sha256,
        "input_sha256s": sorted(set(b.input_sha256 for b in sorted_bundles)),
        "source_repo": first_prov.source_repo,
        "source_stage": first_prov.source_stage,
        "source_artifact": first_prov.source_artifact,
        "source_commit": first_prov.source_commit,
        "slice_axis": slice_axis,
        "slice_indices": sorted_indices,
        "n_slices": len(sorted_bundles),
        "low_signal_threshold_fraction": float(low_signal_threshold_fraction),
        "stack_descriptors": {
            "tb_stack_theta_std_mean": tb_stack_theta_std_mean,
            "tb_stack_theta_std_std": tb_stack_theta_std_std,
            "tb_stack_grad_mean": tb_stack_grad_mean,
            "tb_stack_grad_std": tb_stack_grad_std,
            "tb_stack_trans_ratio_mean": tb_stack_trans_ratio_mean,
            "tb_stack_trans_ratio_max": tb_stack_trans_ratio_max,
            "tb_stack_solid_fraction_mean": float(np.mean(solid_fracs)),
            "tb_stack_active_fraction_mean": float(np.mean(active_fracs)),
            "tb_stack_low_signal_fraction_mean": float(np.mean(low_sig_fracs)),
        },
        "transverse_validity": {
            "has_axial_scalar": len(trans_ratios) > 0,
            "threshold": _TRANSVERSE_VALIDITY_THRESHOLD,
            "zero_transverse_slices": zero_transverse_slices,
            "zero_transverse_flow_detected": len(zero_transverse_slices) > 0,
            "all_slices_valid_transverse": (
                len(trans_ratios) == len(sorted_bundles)
                and len(zero_transverse_slices) == 0
            ),
            "NOTE": (
                "transverse_max_ratio is a numerical validity check for "
                "zero-transverse-flow inputs, not a physical performance claim."
            ),
        },
        "per_slice_summaries": per_slice_summaries,
        "ranking_policy": {
            "single_slice_tpms_ranking_allowed": False,
            "standalone_topobridge_ranking_allowed": False,
            "secondary_ranking_default": "disabled",
            "promotion_gate_required": "navier_stokes_cht_lofo",
        },
        "claim_tier": "IMPLEMENTED",
        "NOT_PROVEN": [
            "Any physical interpretation of bridge signatures or stack descriptors",
            "Correspondence between gradient_stats and flow topology",
            (
                "Equivalence with TopoStream token semantics, vortex charges, "
                "or winding numbers"
            ),
            (
                "Navier-Stokes CHT predictive validity without passing the "
                "LOFO promotion gate"
            ),
        ],
    }

    return StackEncoderOutput(
        slice_indices=sorted_indices,
        slice_axis=slice_axis,
        slice_outputs=slice_outputs,
        summary=summary,
        stack_sha256=stack_sha256,
    )
