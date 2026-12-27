"""Shared helpers for EXPERIMENTAL_SANDBOX 2D and multi-slice 3D critic demos.

This module is intentionally scoped to the experimental critic sandboxes under
``experiments/``. It does NOT modify the validated Stage 1 / Stage 4 bridge
package under ``src/topobridge/``.
"""

from __future__ import annotations

import io
import json
import subprocess
import zipfile
from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np


DOMAIN_X_MIN = 0.0
DOMAIN_X_MAX = 1.0
DOMAIN_Y_MIN = -0.6
DOMAIN_Y_MAX = 0.6
STRAIGHT_CHANNEL_HEIGHT = 0.8
_ZIP_TIMESTAMP = (2026, 3, 11, 0, 0, 0)
FIXED_FROZEN_AT = "2026-03-11T00:00:00Z"


def _variable_height_channel_streamfunction(
    x: np.ndarray,
    y2d: np.ndarray,
    height: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Streamfunction-derived channel field for a slit with variable height."""
    height2d = np.broadcast_to(height[np.newaxis, :], y2d.shape)
    half_height2d = 0.5 * height2d
    fluid_mask = np.abs(y2d) <= half_height2d

    dheight_dx = np.gradient(height, x, edge_order=2)
    dheight_dx_2d = np.broadcast_to(dheight_dx[np.newaxis, :], y2d.shape)

    q_flux = 0.5 * STRAIGHT_CHANNEL_HEIGHT

    eta = np.zeros_like(y2d, dtype=np.float64)
    eta[fluid_mask] = 2.0 * y2d[fluid_mask] / height2d[fluid_mask]

    u = np.zeros_like(y2d, dtype=np.float64)
    v = np.zeros_like(y2d, dtype=np.float64)
    u[fluid_mask] = (2.0 * q_flux / height2d[fluid_mask]) * (1.0 - eta[fluid_mask] ** 2)
    v[fluid_mask] = (
        q_flux
        * eta[fluid_mask]
        * (1.0 - eta[fluid_mask] ** 2)
        * dheight_dx_2d[fluid_mask]
        / height2d[fluid_mask]
    )

    solid_mask = (~fluid_mask).astype(np.uint8)
    return u, v, solid_mask


def _make_cell_centered_grid(
    nx: int,
    ny: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    dx = (DOMAIN_X_MAX - DOMAIN_X_MIN) / nx
    dy = (DOMAIN_Y_MAX - DOMAIN_Y_MIN) / ny
    x = np.linspace(DOMAIN_X_MIN + 0.5 * dx, DOMAIN_X_MAX - 0.5 * dx, nx, dtype=np.float64)
    y = np.linspace(DOMAIN_Y_MIN + 0.5 * dy, DOMAIN_Y_MAX - 0.5 * dy, ny, dtype=np.float64)
    x2d, y2d = np.meshgrid(x, y)
    return x, y, x2d, y2d


def _circular_obstruction_channel(
    nx: int,
    ny: int,
    obstacle_cx: float,
    obstacle_cy: float,
    obstacle_radius: float,
    *,
    dipole_u_coeff: float,
    dipole_v_coeff: float,
    wake_strength: float,
    wake_x_offset_radii: float,
    wake_x_scale: float,
    wake_y_scale: float,
    gap_boost: float,
    gap_y_scale: float,
    gap_x_scale: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synthetic Poiseuille + dipole + wake + gap-boost field around one circular obstacle."""
    _, _, x2d, y2d = _make_cell_centered_grid(nx=nx, ny=ny)
    half_height = 0.5 * STRAIGHT_CHANNEL_HEIGHT
    fluid_channel = np.abs(y2d) <= half_height

    dx = x2d - obstacle_cx
    dy = y2d - obstacle_cy
    radius = np.sqrt(dx**2 + dy**2)
    theta = np.arctan2(dy, dx)
    obstacle_mask = radius <= obstacle_radius

    eta = np.zeros_like(y2d, dtype=np.float64)
    eta[fluid_channel] = y2d[fluid_channel] / half_height
    u_base = np.zeros_like(y2d, dtype=np.float64)
    u_base[fluid_channel] = 1.0 - eta[fluid_channel] ** 2

    ratio = (obstacle_radius**2) / np.maximum(radius**2, obstacle_radius**2 * 1.0001)
    u = u_base * (1.0 - dipole_u_coeff * ratio * np.cos(2.0 * theta))
    v = -dipole_v_coeff * u_base * ratio * np.sin(2.0 * theta)

    wake = 1.0 - (
        wake_strength
        * np.exp(
            -((x2d - (obstacle_cx + wake_x_offset_radii * obstacle_radius)) / wake_x_scale) ** 2
        )
        * np.exp(-((y2d - obstacle_cy) / wake_y_scale) ** 2)
        * (x2d > obstacle_cx)
    )
    gap_enhancement = 1.0 + (
        gap_boost
        * np.exp(-((np.abs(dy) - obstacle_radius) / gap_y_scale) ** 2)
        * np.exp(-(dx / gap_x_scale) ** 2)
    )

    fluid_mask = fluid_channel & (~obstacle_mask)
    u = np.clip(u * wake * gap_enhancement, 0.0, 2.0)
    v = np.clip(v * wake, -1.0, 1.0)
    u[~fluid_mask] = 0.0
    v[~fluid_mask] = 0.0
    solid_mask = (~fluid_mask).astype(np.uint8)
    return u.astype(np.float64), v.astype(np.float64), solid_mask


def _build_sidecar_meta(
    *,
    source_stage: str,
    source_artifact: str,
    git_sha: str | None,
    preprocessing: Iterable[str],
    nx: int,
    ny: int,
    experiment_label: str,
    experiment_id: str,
    case_id: str,
    geometry_case: str,
    provenance_class: str,
    description: str,
    physics_note: str,
    scope_guardrails: Iterable[str],
    geometry_parameters: dict[str, object] | None = None,
    extra_domain_bounds: dict[str, object] | None = None,
    extra_case_fields: dict[str, object] | None = None,
) -> dict[str, object]:
    """Assemble the shared sidecar metadata envelope for sandbox field artifacts."""
    domain_bounds: dict[str, object] = {
        "x_min": DOMAIN_X_MIN,
        "x_max": DOMAIN_X_MAX,
        "y_min": DOMAIN_Y_MIN,
        "y_max": DOMAIN_Y_MAX,
    }
    if extra_domain_bounds:
        domain_bounds.update(extra_domain_bounds)

    experimental_case: dict[str, object] = {
        "experiment_label": experiment_label,
        "experiment_id": experiment_id,
        "case_id": case_id,
        "geometry_case": geometry_case,
        "provenance_class": provenance_class,
        "description": description,
        "physics_note": physics_note,
        "domain_bounds": domain_bounds,
        "geometry_parameters": dict(geometry_parameters) if geometry_parameters else {},
    }
    if extra_case_fields:
        experimental_case.update(extra_case_fields)
    experimental_case["scope_guardrails"] = list(scope_guardrails)

    return {
        "schema_version": "1.0.0",
        "source_repo": "coldplate-topobridge",
        "source_stage": source_stage,
        "source_artifact": source_artifact,
        "source_commit": git_sha,
        "preprocessing": list(preprocessing),
        "grid_nx": nx,
        "grid_ny": ny,
        "grid_dx": (DOMAIN_X_MAX - DOMAIN_X_MIN) / nx,
        "grid_dy": (DOMAIN_Y_MAX - DOMAIN_Y_MIN) / ny,
        "field_frozen_at": FIXED_FROZEN_AT,
        "experimental_case": experimental_case,
    }


def _write_deterministic_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path = Path(path)
    with zipfile.ZipFile(path, mode="w", compression=zipfile.ZIP_STORED) as archive:
        for key in sorted(arrays.keys()):
            buffer = io.BytesIO()
            np.save(buffer, arrays[key], allow_pickle=False)
            info = zipfile.ZipInfo(filename=f"{key}.npy", date_time=_ZIP_TIMESTAMP)
            info.compress_type = zipfile.ZIP_STORED
            info.external_attr = 0o600 << 16
            archive.writestr(info, buffer.getvalue())


def _write_json(path: Path, payload: dict[str, object]) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def _get_repo_git_sha(output_root: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            cwd=str(Path(output_root).resolve().parents[1]),
            check=False,
        )
    except Exception:
        return None

    if result.returncode == 0:
        return result.stdout.strip()
    return None


def _build_field_contract(
    artifact_path: Path,
    bundle,
    encoder_output,
    raw_meta: dict[str, object],
) -> dict[str, object]:
    mag = encoder_output.magnitude_field
    fluid_mask = ~bundle.solid_mask.astype(bool)
    if fluid_mask.any():
        fluid_mag = mag[fluid_mask]
        magnitude_stats = {
            "mean": float(fluid_mag.mean()),
            "std": float(fluid_mag.std()),
            "min": float(fluid_mag.min()),
            "max": float(fluid_mag.max()),
        }
    else:
        magnitude_stats = {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}

    return {
        "schema_version": "1.0.0",
        "bridge_schema_id": "bridge_field_frame",
        "input_file": str(artifact_path),
        "input_sha256": bundle.input_sha256,
        "provenance": raw_meta,
        "field_shape": [int(bundle.shape[0]), int(bundle.shape[1])],
        "field_dtype": "float64",
        "has_scalar": bundle.scalar is not None,
        "solid_mask_fraction": float(bundle.solid_mask.mean()),
        "low_signal_fraction": float(encoder_output.summary["low_signal_fraction"]),
        "low_signal_threshold": float(encoder_output.low_signal_threshold),
        "magnitude_stats": magnitude_stats,
    }


def _bounded_complexity_index(
    theta_std: float,
    mean_grad: float,
    deflection_fraction: float,
    acceleration_ratio: float,
) -> float:
    theta_term = min(theta_std / 0.45, 1.0)
    grad_term = min(mean_grad / 0.20, 1.0)
    deflection_term = min(deflection_fraction / 0.30, 1.0)
    speed_term = min(max(acceleration_ratio - 1.5, 0.0) / 0.35, 1.0)
    score = 0.40 * theta_term + 0.30 * grad_term + 0.20 * deflection_term + 0.10 * speed_term
    return float(np.clip(score, 0.0, 1.0))


def _descriptor_tokens(
    case_meta: dict[str, object],
    complexity_index: float,
    deflection_fraction: float,
    acceleration_ratio: float,
    theta_std: float,
    solid_fraction: float,
    *,
    extra_prefix_tokens: Iterable[str] = (),
) -> list[str]:
    tokens = ["EXPERIMENTAL_SANDBOX"]
    tokens.extend(extra_prefix_tokens)
    tokens.extend(
        [
            f"GEOMETRY_{str(case_meta['geometry_case']).upper()}",
            f"PROVENANCE_{str(case_meta['provenance_class']).upper()}",
        ]
    )

    if theta_std < 0.03:
        tokens.append("AXIAL_VARIATION_LOW")
    elif theta_std < 0.20:
        tokens.append("AXIAL_VARIATION_MEDIUM")
    else:
        tokens.append("AXIAL_VARIATION_HIGH")

    if deflection_fraction < 0.05:
        tokens.append("DEFLECTION_LOCALIZED_NONE")
    elif deflection_fraction < 0.20:
        tokens.append("DEFLECTION_LOCALIZED_MODERATE")
    else:
        tokens.append("DEFLECTION_LOCALIZED_STRONG")

    if acceleration_ratio < 1.50:
        tokens.append("ACCELERATION_BAND_LOW")
    elif acceleration_ratio < 1.65:
        tokens.append("ACCELERATION_BAND_MEDIUM")
    else:
        tokens.append("ACCELERATION_BAND_HIGH")

    if solid_fraction < 0.34:
        tokens.append("SOLID_IMPRINT_LOW")
    elif solid_fraction < 0.42:
        tokens.append("SOLID_IMPRINT_MEDIUM")
    else:
        tokens.append("SOLID_IMPRINT_HIGH")

    if complexity_index < 0.15:
        tokens.append("CRITIC_COMPLEXITY_LOW")
    elif complexity_index < 0.45:
        tokens.append("CRITIC_COMPLEXITY_MEDIUM")
    else:
        tokens.append("CRITIC_COMPLEXITY_HIGH")

    return tokens


def _build_descriptor_summary(
    bundle,
    encoder_output,
    case_meta: dict[str, object],
    *,
    descriptor_schema_id: str,
    experimental_label: str,
    format_note: str,
    interpretation_note: str,
    extra_prefix_tokens: Iterable[str] = (),
    extra_fields: dict[str, object] | None = None,
) -> dict[str, object]:
    active_mask = (~bundle.solid_mask.astype(bool)) & (~encoder_output.low_signal_mask)
    magnitude = encoder_output.magnitude_field
    theta = encoder_output.theta_field
    u_active = bundle.u[active_mask]
    v_active = bundle.v[active_mask]
    mag_active = magnitude[active_mask]
    theta_active = theta[active_mask]

    if mag_active.size:
        mean_speed = float(mag_active.mean())
        speed_std = float(mag_active.std())
        speed_p95 = float(np.percentile(mag_active, 95))
        acceleration_ratio = float(speed_p95 / mean_speed) if mean_speed > 0.0 else 0.0
        deflection_fraction = float(np.mean(np.abs(theta_active) > 0.12))
        reverse_fraction = float(np.mean(u_active < 0.0))
        non_axiality = float(np.mean(np.abs(v_active) / np.maximum(np.abs(u_active), 1e-9)))
    else:
        mean_speed = 0.0
        speed_std = 0.0
        speed_p95 = 0.0
        acceleration_ratio = 0.0
        deflection_fraction = 0.0
        reverse_fraction = 0.0
        non_axiality = 0.0

    if np.isfinite(theta).any():
        grad_i, grad_j = np.gradient(theta)
        grad_mag = np.sqrt(grad_i**2 + grad_j**2)
        finite_grad = np.isfinite(grad_mag) & active_mask
        mean_grad = float(grad_mag[finite_grad].mean()) if finite_grad.any() else 0.0
        max_grad = float(grad_mag[finite_grad].max()) if finite_grad.any() else 0.0
    else:
        mean_grad = 0.0
        max_grad = 0.0

    complexity_index = _bounded_complexity_index(
        theta_std=float(encoder_output.summary["theta_stats"]["std_rad"]),
        mean_grad=mean_grad,
        deflection_fraction=deflection_fraction,
        acceleration_ratio=acceleration_ratio,
    )
    descriptor_tokens = _descriptor_tokens(
        case_meta=case_meta,
        complexity_index=complexity_index,
        deflection_fraction=deflection_fraction,
        acceleration_ratio=acceleration_ratio,
        theta_std=float(encoder_output.summary["theta_stats"]["std_rad"]),
        solid_fraction=float(bundle.solid_mask.mean()),
        extra_prefix_tokens=extra_prefix_tokens,
    )

    summary: dict[str, object] = {
        "schema_version": "1.0.0",
        "descriptor_schema_id": descriptor_schema_id,
        "experimental_label": experimental_label,
        "sandbox_status": "EXPERIMENTAL_SANDBOX",
        "case_id": case_meta["case_id"],
        "geometry_case": case_meta["geometry_case"],
        "provenance_class": case_meta["provenance_class"],
    }
    if extra_fields:
        summary.update(extra_fields)
    summary.update(
        {
            "format_note": format_note,
            "descriptor_stats": {
                "solid_fraction": float(bundle.solid_mask.mean()),
                "active_fraction": float(encoder_output.summary["active_fraction"]),
                "low_signal_fraction": float(encoder_output.summary["low_signal_fraction"]),
                "theta_std_rad": float(encoder_output.summary["theta_stats"]["std_rad"]),
                "theta_abs_mean_rad": float(encoder_output.summary["theta_stats"]["abs_mean_rad"]),
                "mean_speed": mean_speed,
                "speed_p95": speed_p95,
                "speed_cv": (speed_std / mean_speed) if mean_speed > 0.0 else 0.0,
                "acceleration_ratio": acceleration_ratio,
                "mean_theta_gradient": mean_grad,
                "max_theta_gradient": max_grad,
                "deflection_fraction": deflection_fraction,
                "reverse_fraction": reverse_fraction,
                "non_axiality_ratio": non_axiality,
                "bounded_complexity_index": complexity_index,
            },
            "descriptor_tokens": descriptor_tokens,
            "critic_interpretation": {
                "local_only": True,
                "note": interpretation_note,
            },
        }
    )
    return summary


def _resolve_extra_fields(
    extra_fields: dict[str, object]
    | Callable[[dict[str, object], object], dict[str, object]]
    | None,
    case_meta: dict[str, object],
    encoder_output: object,
) -> dict[str, object] | None:
    if extra_fields is None:
        return None
    if callable(extra_fields):
        return extra_fields(case_meta, encoder_output)
    return extra_fields


def _extract_field_artifact(
    artifact_path: Path,
    output_dir: Path,
    low_signal_threshold: float,
    *,
    experimental_label: str,
    descriptor_schema_id: str,
    scope_guardrail: str,
    format_note: str,
    interpretation_note: str,
    extra_prefix_tokens: Iterable[str] = (),
    extra_summary_fields: dict[str, object]
    | Callable[[dict[str, object], object], dict[str, object]]
    | None = None,
    extra_descriptor_fields: dict[str, object]
    | Callable[[dict[str, object], object], dict[str, object]]
    | None = None,
    extra_result_fields: dict[str, object]
    | Callable[[dict[str, object], object], dict[str, object]]
    | None = None,
) -> dict[str, object]:
    """Encode one sandbox field artifact, validate outputs, and write JSON/JSONL files."""
    from topobridge.adapters.coldplate_field_loader import load_field_bundle
    from topobridge.encode.field_to_signature import field_to_signatures
    from topobridge.io.bundle_writer import write_signatures_jsonl
    from topobridge.io.schema_validate import (
        validate_field_frame,
        validate_signature_record,
    )

    artifact_path = Path(artifact_path).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    sidecar_path = artifact_path.with_suffix(".meta.json")
    with open(sidecar_path, encoding="utf-8") as handle:
        raw_meta = json.load(handle)

    case_meta = raw_meta["experimental_case"]
    bundle = load_field_bundle(str(artifact_path), sidecar_path=str(sidecar_path))
    encoder_output = field_to_signatures(
        bundle,
        low_signal_threshold_fraction=low_signal_threshold,
    )

    field_contract = _build_field_contract(
        artifact_path=artifact_path,
        bundle=bundle,
        encoder_output=encoder_output,
        raw_meta=raw_meta,
    )
    validate_field_frame(field_contract)

    resolved_summary_fields = _resolve_extra_fields(
        extra_summary_fields, case_meta, encoder_output
    )
    summary = dict(encoder_output.summary)
    summary.update(
        {
            "experimental_label": experimental_label,
            "sandbox_status": "EXPERIMENTAL_SANDBOX",
            "provenance_class": case_meta["provenance_class"],
            "geometry_case": case_meta["geometry_case"],
            "scope_guardrail": scope_guardrail,
        }
    )
    if resolved_summary_fields:
        summary.update(resolved_summary_fields)

    resolved_descriptor_fields = _resolve_extra_fields(
        extra_descriptor_fields, case_meta, encoder_output
    )
    descriptor_summary = _build_descriptor_summary(
        bundle=bundle,
        encoder_output=encoder_output,
        case_meta=case_meta,
        descriptor_schema_id=descriptor_schema_id,
        experimental_label=experimental_label,
        format_note=format_note,
        interpretation_note=interpretation_note,
        extra_prefix_tokens=extra_prefix_tokens,
        extra_fields=resolved_descriptor_fields,
    )

    _write_json(output_dir / "field_contract.json", field_contract)

    def _validated_records():
        for record in encoder_output.records:
            validate_signature_record(record.to_dict())
            yield record

    write_signatures_jsonl(output_dir / "signatures.jsonl", _validated_records())
    _write_json(output_dir / "summary.json", summary)
    _write_json(output_dir / "descriptor_summary.json", descriptor_summary)

    result: dict[str, object] = {
        "case_id": case_meta["case_id"],
        "geometry_case": case_meta["geometry_case"],
        "provenance_class": case_meta["provenance_class"],
    }
    resolved_result_fields = _resolve_extra_fields(
        extra_result_fields, case_meta, encoder_output
    )
    if resolved_result_fields:
        result.update(resolved_result_fields)
    result.update(
        {
            "field_contract_path": str(output_dir / "field_contract.json"),
            "summary_path": str(output_dir / "summary.json"),
            "descriptor_summary_path": str(output_dir / "descriptor_summary.json"),
            "summary": summary,
            "descriptor_summary": descriptor_summary,
        }
    )
    return result


_DEFAULT_CASE_OBSERVATION_DETAIL = "descriptor behavior specific to this sandbox geometry"


def _render_critic_cli_summary(
    experiment_label: str,
    critic_summary: dict[str, object],
    format_case_row: Callable[[dict[str, object]], str],
) -> list[str]:
    rows = [experiment_label]
    for item in critic_summary["case_summaries"]:
        rows.append(format_case_row(item))
    rows.append(
        "ordering_low_to_high="
        + ",".join(critic_summary["bounded_critic_summary"]["ordering_low_to_high"])
    )
    rows.append(
        "recommendation=" + critic_summary["bounded_critic_summary"]["recommendation"]
    )
    return rows


def _format_case_observation(
    item: dict[str, object],
    role: str,
    case_details: dict[str, str],
    fallback_detail: str = _DEFAULT_CASE_OBSERVATION_DETAIL,
) -> str:
    case_id = str(item["case_id"])
    detail = case_details.get(case_id, fallback_detail)
    return f"{case_id} is the {role}-complexity case: {detail}."
