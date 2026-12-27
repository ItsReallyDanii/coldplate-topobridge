"""Artifact bundle writer for bridge-local outputs.

Serializes field_contract.json, signatures.jsonl, summary.json, and manifest.json
with deterministic JSON formatting (indent=2, sort_keys=True, UTF-8).
"""

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from topobridge.adapters.coldplate_field_loader import FieldBundle
from topobridge.encode.field_to_signature import EncoderOutput, SignatureRecord
from topobridge.io.provenance import build_manifest, build_run_provenance

_SIGNATURES_CHUNK_SIZE = 4096


def write_signatures_jsonl(
    path: str | Path,
    records: Iterable[SignatureRecord],
    *,
    chunk_size: int = _SIGNATURES_CHUNK_SIZE,
) -> None:
    """Write SignatureRecord entries to a UTF-8 JSONL file in chunks."""
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        chunk: list[str] = []
        for rec in records:
            chunk.append(rec.to_json_line())
            if len(chunk) >= chunk_size:
                f.write("\n".join(chunk) + "\n")
                chunk.clear()
        if chunk:
            f.write("\n".join(chunk) + "\n")


def write_artifact_bundle(
    output_dir: str | Path,
    bundle: FieldBundle,
    encoder_output: EncoderOutput,
    input_file: str | Path | None = None,
) -> dict[str, Any]:
    """Write a complete bridge artifact bundle and return the manifest dict.

    Computes fluid magnitude statistics and writes:
      - field_contract.json
      - signatures.jsonl
      - summary.json
      - manifest.json

    Args:
        output_dir: Destination directory for artifact files.
        bundle: Validated 2D FieldBundle.
        encoder_output: Output from field_to_signatures().
        input_file: Optional path string/Path recorded as ``input_file`` in
            ``field_contract.json``. Defaults to ``bundle.input_path``.

    Returns:
        Manifest dictionary written to ``manifest.json``.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    ny, nx = bundle.shape
    mag = encoder_output.magnitude_field
    fluid_mask = ~bundle.solid_mask.astype(bool)
    if fluid_mask.any():
        fluid_mags = mag[fluid_mask]
        mag_stats = {
            "mean": float(fluid_mags.mean()),
            "std": float(fluid_mags.std()),
            "min": float(fluid_mags.min()),
            "max": float(fluid_mags.max()),
        }
    else:
        mag_stats = {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}

    field_contract = {
        "schema_version": "1.0.0",
        "bridge_schema_id": "bridge_field_frame",
        "input_file": str(input_file) if input_file is not None else bundle.input_path,
        "input_sha256": bundle.input_sha256,
        "provenance": bundle.provenance.to_dict(),
        "field_shape": [ny, nx],
        "field_dtype": "float64",
        "has_scalar": bundle.scalar is not None,
        "solid_mask_fraction": float(bundle.solid_mask.mean()),
        "low_signal_fraction": encoder_output.summary["low_signal_fraction"],
        "low_signal_threshold": encoder_output.low_signal_threshold,
        "magnitude_stats": mag_stats,
    }

    with open(output_dir / "field_contract.json", "w", encoding="utf-8") as f:
        json.dump(field_contract, f, indent=2, sort_keys=True)

    write_signatures_jsonl(output_dir / "signatures.jsonl", encoder_output.records)

    with open(output_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(encoder_output.summary, f, indent=2, sort_keys=True)

    run_prov = build_run_provenance(
        input_sha256=bundle.input_sha256,
        source_repo=bundle.provenance.source_repo,
        source_stage=bundle.provenance.source_stage,
        source_artifact=bundle.provenance.source_artifact,
        source_commit=bundle.provenance.source_commit,
        preprocessing=bundle.provenance.preprocessing,
        grid_shape=bundle.shape,
        low_signal_threshold=encoder_output.low_signal_threshold,
    )
    manifest = build_manifest(output_dir, bundle.input_sha256, run_prov)
    with open(output_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)

    return manifest
