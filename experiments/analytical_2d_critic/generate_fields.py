"""Generate deterministic EXPERIMENTAL_SANDBOX 2D channel fields.

This module is intentionally sandboxed. It does NOT modify the validated
Stage 4 bridge pipeline and it does NOT claim physical realism beyond the
explicit provenance class attached to each case.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

EXPERIMENTS_ROOT = Path(__file__).resolve().parents[1]
if str(EXPERIMENTS_ROOT) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS_ROOT))

from _common import (
    FIXED_FROZEN_AT,
    STRAIGHT_CHANNEL_HEIGHT,
    _build_sidecar_meta,
    _circular_obstruction_channel,
    _get_repo_git_sha,
    _make_cell_centered_grid,
    _variable_height_channel_streamfunction,
    _write_deterministic_npz,
    _write_json,
)


EXPERIMENT_LABEL = "EXPERIMENTAL_SANDBOX_ANALYTICAL_2D_CRITIC"
EXPERIMENT_ID = "analytical_2d_critic_v1"
DEFAULT_NX = 96
DEFAULT_NY = 64


@dataclass(frozen=True)
class CaseArtifact:
    case_id: str
    geometry_case: str
    provenance_class: str
    description: str
    physics_note: str
    npz_path: Path
    meta_path: Path


def generate_cases(
    output_root: Path,
    nx: int = DEFAULT_NX,
    ny: int = DEFAULT_NY,
) -> list[CaseArtifact]:
    """Write all sandbox field cases to ``output_root / fields``."""
    output_root = Path(output_root)
    fields_dir = output_root / "fields"
    fields_dir.mkdir(parents=True, exist_ok=True)

    case_defs = [
        _build_straight_channel_case(nx=nx, ny=ny),
        _build_single_obstruction_case(nx=nx, ny=ny),
        _build_constricted_channel_case(nx=nx, ny=ny),
    ]

    artifacts: list[CaseArtifact] = []
    git_sha = _get_repo_git_sha(output_root)

    for case_def in case_defs:
        npz_path = fields_dir / f"{case_def['case_id']}.npz"
        meta_path = fields_dir / f"{case_def['case_id']}.meta.json"
        _write_deterministic_npz(
            npz_path,
            {
                "u": case_def["u"],
                "v": case_def["v"],
                "solid_mask": case_def["solid_mask"],
            },
        )
        _write_json(meta_path, case_def["meta"](npz_path=npz_path, git_sha=git_sha))
        artifacts.append(
            CaseArtifact(
                case_id=case_def["case_id"],
                geometry_case=case_def["geometry_case"],
                provenance_class=case_def["provenance_class"],
                description=case_def["description"],
                physics_note=case_def["physics_note"],
                npz_path=npz_path,
                meta_path=meta_path,
            )
        )

    return artifacts


def _build_straight_channel_case(nx: int, ny: int) -> dict[str, object]:
    x, _, _, y2d = _make_cell_centered_grid(nx=nx, ny=ny)
    height = np.full(nx, STRAIGHT_CHANNEL_HEIGHT, dtype=np.float64)
    u, v, solid_mask = _variable_height_channel_streamfunction(
        x=x,
        y2d=y2d,
        height=height,
    )

    def build_meta(npz_path: Path, git_sha: str | None) -> dict[str, object]:
        return _base_meta(
            case_id="straight_channel",
            geometry_case="uniform_straight_channel",
            provenance_class="EXACT_ANALYTIC",
            description=(
                "Straight 2D channel using the fully developed plane-Poiseuille "
                "profile u(y) with v=0 on a fixed-width slit."
            ),
            physics_note=(
                "Exact analytic baseline for the imposed straight-channel geometry. "
                "This is the control case for descriptor stability only."
            ),
            nx=nx,
            ny=ny,
            git_sha=git_sha,
            source_artifact=f"fields/{npz_path.name}",
        )

    return {
        "case_id": "straight_channel",
        "geometry_case": "uniform_straight_channel",
        "provenance_class": "EXACT_ANALYTIC",
        "description": (
            "Straight channel baseline with exact analytic plane-Poiseuille profile."
        ),
        "physics_note": (
            "Analytic baseline only. No claim beyond descriptor stability in a simple slit."
        ),
        "u": u,
        "v": v,
        "solid_mask": solid_mask,
        "meta": build_meta,
    }


def _build_constricted_channel_case(nx: int, ny: int) -> dict[str, object]:
    x, _, _, y2d = _make_cell_centered_grid(nx=nx, ny=ny)
    throat_depth = 0.35
    throat_sigma = 0.12
    throat_center = 0.5
    gaussian = np.exp(-((x - throat_center) ** 2) / (2.0 * throat_sigma**2))
    height = STRAIGHT_CHANNEL_HEIGHT * (1.0 - throat_depth * gaussian)
    u, v, solid_mask = _variable_height_channel_streamfunction(
        x=x,
        y2d=y2d,
        height=height,
    )

    def build_meta(npz_path: Path, git_sha: str | None) -> dict[str, object]:
        return _base_meta(
            case_id="constricted_channel",
            geometry_case="smooth_constricted_channel",
            provenance_class="QUASI_ANALYTICAL",
            description=(
                "Smoothly constricted channel from an imposed streamfunction with "
                "x-varying gap height. Produces a deterministic parabolic profile "
                "plus continuity-driven transverse component."
            ),
            physics_note=(
                "QUASI_ANALYTICAL: exact for the constructed streamfunction, but not "
                "claimed as an exact Navier-Stokes solution for a real constricted channel."
            ),
            nx=nx,
            ny=ny,
            git_sha=git_sha,
            source_artifact=f"fields/{npz_path.name}",
            geometry_parameters={
                "base_height": STRAIGHT_CHANNEL_HEIGHT,
                "throat_depth_fraction": throat_depth,
                "throat_sigma": throat_sigma,
                "throat_center_x": throat_center,
            },
        )

    return {
        "case_id": "constricted_channel",
        "geometry_case": "smooth_constricted_channel",
        "provenance_class": "QUASI_ANALYTICAL",
        "description": (
            "Constricted channel with quasi-analytical streamfunction-derived field."
        ),
        "physics_note": (
            "A deterministic continuity-consistent surrogate, not a validated CFD result."
        ),
        "u": u,
        "v": v,
        "solid_mask": solid_mask,
        "meta": build_meta,
    }


def _build_single_obstruction_case(nx: int, ny: int) -> dict[str, object]:
    obstacle_cx = 0.48
    obstacle_cy = 0.0
    obstacle_radius = 0.11
    u, v, solid_mask = _circular_obstruction_channel(
        nx=nx,
        ny=ny,
        obstacle_cx=obstacle_cx,
        obstacle_cy=obstacle_cy,
        obstacle_radius=obstacle_radius,
        dipole_u_coeff=0.55,
        dipole_v_coeff=0.65,
        wake_strength=0.35,
        wake_x_offset_radii=1.5,
        wake_x_scale=0.16,
        wake_y_scale=0.10,
        gap_boost=0.30,
        gap_y_scale=0.05,
        gap_x_scale=0.20,
    )

    def build_meta(npz_path: Path, git_sha: str | None) -> dict[str, object]:
        return _base_meta(
            case_id="single_obstruction",
            geometry_case="single_circular_obstruction_channel",
            provenance_class="SYNTHETIC",
            description=(
                "Straight channel with one circular obstruction. The field is a "
                "deterministic synthetic blend of a Poiseuille envelope, "
                "cylinder-like deflection, and wake attenuation."
            ),
            physics_note=(
                "SYNTHETIC: built to create structured directional variation around "
                "a simple obstacle. It is not a CFD solution and is not claimed as physically realistic."
            ),
            nx=nx,
            ny=ny,
            git_sha=git_sha,
            source_artifact=f"fields/{npz_path.name}",
            geometry_parameters={
                "channel_height": STRAIGHT_CHANNEL_HEIGHT,
                "obstacle_center_x": obstacle_cx,
                "obstacle_center_y": obstacle_cy,
                "obstacle_radius": obstacle_radius,
            },
        )

    return {
        "case_id": "single_obstruction",
        "geometry_case": "single_circular_obstruction_channel",
        "provenance_class": "SYNTHETIC",
        "description": (
            "Single-obstruction channel with deterministic synthetic deflection field."
        ),
        "physics_note": (
            "Structured but explicitly synthetic. No physical realism claim is attached."
        ),
        "u": u.astype(np.float64),
        "v": v.astype(np.float64),
        "solid_mask": solid_mask,
        "meta": build_meta,
    }


def _base_meta(
    case_id: str,
    geometry_case: str,
    provenance_class: str,
    description: str,
    physics_note: str,
    nx: int,
    ny: int,
    git_sha: str | None,
    source_artifact: str,
    geometry_parameters: dict[str, object] | None = None,
) -> dict[str, object]:
    return _build_sidecar_meta(
        source_stage="experimental_analytical_2d_critic",
        source_artifact=source_artifact,
        git_sha=git_sha,
        preprocessing=[
            "EXPERIMENTAL_SANDBOX",
            "analytical_2d_critic_case_generation",
        ],
        nx=nx,
        ny=ny,
        experiment_label=EXPERIMENT_LABEL,
        experiment_id=EXPERIMENT_ID,
        case_id=case_id,
        geometry_case=geometry_case,
        provenance_class=provenance_class,
        description=description,
        physics_note=physics_note,
        geometry_parameters=geometry_parameters,
        scope_guardrails=[
            "EXPERIMENTAL_SANDBOX only",
            "No TopoStream semantic integration",
            "No TPMS ranking claim",
            "No claim that descriptor structure equals real vortices",
        ],
    )


def _format_rows(artifacts: Iterable[CaseArtifact]) -> list[str]:
    rows = []
    for artifact in artifacts:
        rows.append(
            f"{artifact.case_id}: {artifact.provenance_class} | "
            f"{artifact.geometry_case} | {artifact.npz_path}"
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate deterministic EXPERIMENTAL_SANDBOX 2D field cases."
    )
    parser.add_argument(
        "--output-root",
        default=str(Path(__file__).resolve().parent / "out"),
        help="Root directory for generated sandbox fields.",
    )
    parser.add_argument("--nx", type=int, default=DEFAULT_NX, help="Grid columns.")
    parser.add_argument("--ny", type=int, default=DEFAULT_NY, help="Grid rows.")
    args = parser.parse_args()

    artifacts = generate_cases(output_root=Path(args.output_root), nx=args.nx, ny=args.ny)
    print(EXPERIMENT_LABEL)
    for row in _format_rows(artifacts):
        print(row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
