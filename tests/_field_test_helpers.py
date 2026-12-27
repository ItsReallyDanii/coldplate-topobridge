"""Shared 2D and 3D Stage 4 synthetic field and provenance sidecar helpers for tests."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def make_uniform_field(
    ny: int = 32,
    nx: int = 32,
    angle_deg: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a uniform 2D velocity field at ``angle_deg`` with an empty solid mask."""
    angle_rad = math.radians(angle_deg)
    u = np.full((ny, nx), math.cos(angle_rad), dtype=np.float64)
    v = np.full((ny, nx), math.sin(angle_rad), dtype=np.float64)
    solid_mask = np.zeros((ny, nx), dtype=np.uint8)
    return u, v, solid_mask


def write_field_fixture(
    tmp_path: Path,
    u: np.ndarray,
    v: np.ndarray,
    solid_mask: np.ndarray,
    *,
    stem: str = "test_field",
    scalar: np.ndarray | None = None,
    source_repo: str = "test_repo",
    source_stage: str = "test_stage",
    source_artifact: str | None = None,
    source_commit: str | None = None,
    preprocessing: list[str] | None = None,
    grid_dx: float | None = None,
    grid_dy: float | None = None,
    field_frozen_at: str = "2026-03-10T17:00:00Z",
    meta_overrides: dict[str, Any] | None = None,
) -> Path:
    """Write a valid 2D ``.npz`` field artifact and 11-key ``.meta.json`` sidecar."""
    ny, nx = u.shape
    npz_path = tmp_path / f"{stem}.npz"
    if scalar is not None:
        np.savez(str(npz_path), u=u, v=v, solid_mask=solid_mask, scalar=scalar)
    else:
        np.savez(str(npz_path), u=u, v=v, solid_mask=solid_mask)

    meta: dict[str, Any] = {
        "schema_version": "1.0.0",
        "source_repo": source_repo,
        "source_stage": source_stage,
        "source_artifact": (
            f"{stem}.npz" if source_artifact is None else source_artifact
        ),
        "source_commit": source_commit,
        "preprocessing": [] if preprocessing is None else list(preprocessing),
        "grid_nx": nx,
        "grid_ny": ny,
        "grid_dx": grid_dx,
        "grid_dy": grid_dy,
        "field_frozen_at": field_frozen_at,
    }
    if meta_overrides:
        meta.update(meta_overrides)

    meta_path = tmp_path / f"{stem}.meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
    return npz_path


def write_stage4_fixture(
    tmp_path: Path,
    vx: np.ndarray,
    vy: np.ndarray,
    vz: np.ndarray,
    *,
    velocity_filename: str = "velocity_field.npz",
    provenance_filename: str = "provenance.json",
    compressed: bool = False,
    candidate_id: str = "synthetic_cand",
    stage: str = "stage4_sim",
    git_sha: str | None = "deadbeef",
    timestamp: str | None = "2026-03-10T17:00:00Z",
    voxel_size_mm: float | None = 0.25,
    provenance_overrides: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Write a 3D Stage 4 ``.npz`` velocity archive and ``provenance.json`` sidecar."""
    vel_path = tmp_path / velocity_filename
    saver = np.savez_compressed if compressed else np.savez
    saver(str(vel_path), vx=vx, vy=vy, vz=vz)

    provenance: dict[str, Any] = {
        "candidate_id": candidate_id,
        "stage": stage,
        "git_sha": git_sha,
        "timestamp": timestamp,
        "simulation": {"grid": {"voxel_size_mm": voxel_size_mm}},
    }
    if provenance_overrides:
        provenance.update(provenance_overrides)

    prov_path = tmp_path / provenance_filename
    prov_path.write_text(
        json.dumps(provenance, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return vel_path, prov_path
