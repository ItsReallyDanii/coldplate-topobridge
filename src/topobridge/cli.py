"""CLI entrypoint for coldplate-topobridge.

Usage:
    python -m topobridge.cli run <artifact.npz> --output <dir> [options]
    python -m topobridge.cli validate <output_dir_or_manifest.json>
    python -m topobridge.cli stage4 <velocity_field.npz> <provenance.json> \
        --output <dir> [options]
    python -m topobridge.cli stack --velocity-field <vel.npz> \
        --provenance <prov.json> --output <dir> [options]
    python -m topobridge.cli benchmark <dataset.json> --output <report.json> [options]
    python -m topobridge.cli select <candidates.json> \
        --output <selection.json> [options]

IMPLEMENTED: run + validate + stage4 + stack + benchmark + select subcommands.
NOT_PROVEN: any physical interpretation of outputs.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

from topobridge.adapters.coldplate_field_loader import load_field_bundle
from topobridge.adapters.stage4_velocity_adapter import (
    Stage4SliceConfig,
    load_stage4_field_bundle,
    load_stage4_field_stack,
)
from topobridge.encode.field_to_signature import (
    encode_field_stack,
    field_to_signatures,
)
from topobridge.io.provenance import (
    build_manifest,
    build_run_provenance,
    compute_file_sha256,
)
from topobridge.io.schema_validate import validate_bundle_dir
from topobridge.ranking import (
    SingleSliceRankingBlockedError,
    StandaloneTopoBridgeBlockedError,
    run_lofo_benchmark,
    select_candidates,
)


def cmd_run(args) -> int:
    """Execute the bridge pipeline on a single field artifact.

    Returns 0 on success, 1 on error.
    """
    artifact_path = Path(args.artifact).resolve()
    output_dir = Path(args.output).resolve()
    sidecar_path = Path(args.sidecar).resolve() if args.sidecar else None
    threshold = args.low_signal_threshold

    print(f"[bridge:run] Input: {artifact_path}")
    print(f"[bridge:run] Output: {output_dir}")

    # Step 1: Load field bundle
    try:
        bundle = load_field_bundle(
            str(artifact_path),
            sidecar_path=str(sidecar_path) if sidecar_path else None,
        )
    except (FileNotFoundError, ValueError) as e:
        print(f"ESCALATE: Field loading failed: {e}", file=sys.stderr)
        return 1

    print(
        f"[bridge:run] Loaded field: shape={bundle.shape}, "
        f"sha256={bundle.input_sha256[:12]}..."
    )

    # Step 2: Encode to signature stream
    try:
        encoder_output = field_to_signatures(
            bundle, low_signal_threshold_fraction=threshold
        )
    except (ValueError, TypeError, KeyError, ArithmeticError, RuntimeError) as e:
        print(f"ESCALATE: Encoding failed: {e}", file=sys.stderr)
        return 1

    summary = encoder_output.summary
    print(
        f"[bridge:run] Encoded: "
        f"n_active={summary['n_active_pixels']}, "
        f"n_solid={summary['n_solid_pixels']}, "
        f"n_low_signal={summary['n_low_signal_pixels']}, "
        f"theta_std={summary['theta_stats']['std_rad']:.4f}"
    )

    # Step 3: Write outputs
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- field_contract.json ---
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
        "input_file": str(artifact_path),
        "input_sha256": bundle.input_sha256,
        "provenance": bundle.provenance.to_dict(),
        "field_shape": [ny, nx],
        "field_dtype": "float64",
        "has_scalar": bundle.scalar is not None,
        "solid_mask_fraction": float(bundle.solid_mask.mean()),
        "low_signal_fraction": summary["low_signal_fraction"],
        "low_signal_threshold": encoder_output.low_signal_threshold,
        "magnitude_stats": mag_stats,
    }

    with open(output_dir / "field_contract.json", "w", encoding="utf-8") as f:
        json.dump(field_contract, f, indent=2, sort_keys=True)

    # --- signatures.jsonl ---
    with open(output_dir / "signatures.jsonl", "w", encoding="utf-8") as f:
        f.writelines(
            json.dumps(rec.to_dict(), sort_keys=True) + "\n"
            for rec in encoder_output.records
        )

    # --- summary.json ---
    with open(output_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(encoder_output.summary, f, indent=2, sort_keys=True)

    # --- manifest.json ---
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

    print(f"[bridge:run] Artifact bundle written to: {output_dir}")
    print(f"[bridge:run] Run SHA256: {manifest['bridge_run_sha256'][:12]}...")
    print(f"[bridge:run] Files: {list(manifest['files'].keys())}")
    return 0


def cmd_validate(args) -> int:
    """Validate a bridge artifact bundle directory.

    Returns 0 if valid, 1 if validation fails.
    """
    target = Path(args.target).resolve()

    # Accept either a directory or manifest.json
    if target.is_file() and target.name == "manifest.json":
        output_dir = target.parent
    elif target.is_dir():
        output_dir = target
    else:
        print(f"Error: {target} is not a directory or manifest.json", file=sys.stderr)
        return 1

    print(f"[bridge:validate] Validating: {output_dir}")

    results = validate_bundle_dir(output_dir)

    if results["valid"]:
        print("[bridge:validate] PASS — all checks passed")
        for fname in results["files_checked"]:
            print(f"  ✓ {fname}")
        return 0
    else:
        print("[bridge:validate] FAIL — validation errors:", file=sys.stderr)
        for err in results["errors"]:
            print(f"  ✗ {err}", file=sys.stderr)
        return 1


def cmd_stage4(args) -> int:
    """Run bridge pipeline on a Stage 4 coldplate-design-engine velocity artifact.

    Slices a 3D velocity_field.npz to a 2D cross-section, detects solid region
    via velocity threshold, encodes to bridge-local signature stream.

    IMPLEMENTED: reads velocity_field.npz + provenance.json, slices, encodes.
    NOT_PROVEN: any physical interpretation of bridge signatures.
    NOT_PROVEN: solid detection accuracy from velocity threshold.
    Returns 0 on success, 1 on error.
    """
    vel_path = Path(args.velocity_field).resolve()
    prov_path = Path(args.provenance).resolve()
    output_dir = Path(args.output).resolve()

    print(f"[bridge:stage4] Input: {vel_path}")
    print(f"[bridge:stage4] Provenance: {prov_path}")
    print(f"[bridge:stage4] Slice: axis={args.slice_axis}, index={args.slice_index}")
    print(f"[bridge:stage4] Output: {output_dir}")

    # Step 1: Load via stage4 adapter
    try:
        config = Stage4SliceConfig(
            velocity_field_path=str(vel_path),
            provenance_path=str(prov_path),
            slice_axis=args.slice_axis,
            slice_index=args.slice_index,
            solid_threshold_fraction=args.solid_threshold,
            include_axial_as_scalar=args.include_axial_scalar,
        )
        bundle = load_stage4_field_bundle(config)
    except (FileNotFoundError, ValueError) as e:
        print(f"ESCALATE: Stage4 loading failed: {e}", file=sys.stderr)
        return 1

    print(
        f"[bridge:stage4] Loaded: shape={bundle.shape}, "
        f"sha256={bundle.input_sha256[:12]}..., "
        f"solid_fraction={bundle.solid_mask.mean():.3f}"
    )

    # Step 2: Encode
    try:
        encoder_output = field_to_signatures(
            bundle, low_signal_threshold_fraction=args.low_signal_threshold
        )
    except (ValueError, TypeError, KeyError, ArithmeticError, RuntimeError) as e:
        print(f"ESCALATE: Encoding failed: {e}", file=sys.stderr)
        return 1

    summary = encoder_output.summary
    print(
        f"[bridge:stage4] Encoded: "
        f"n_active={summary['n_active_pixels']}, "
        f"n_solid={summary['n_solid_pixels']}, "
        f"n_low_signal={summary['n_low_signal_pixels']}, "
        f"theta_std={summary['theta_stats']['std_rad']:.4f}"
    )

    # Step 3: Write outputs
    output_dir.mkdir(parents=True, exist_ok=True)

    ny, nx = bundle.shape
    mag = encoder_output.magnitude_field
    fluid_mask_arr = ~bundle.solid_mask.astype(bool)
    if fluid_mask_arr.any():
        fluid_mags = mag[fluid_mask_arr]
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
        "input_file": str(vel_path),
        "input_sha256": bundle.input_sha256,
        "provenance": bundle.provenance.to_dict(),
        "field_shape": [ny, nx],
        "field_dtype": "float64",
        "has_scalar": bundle.scalar is not None,
        "solid_mask_fraction": float(bundle.solid_mask.mean()),
        "low_signal_fraction": summary["low_signal_fraction"],
        "low_signal_threshold": encoder_output.low_signal_threshold,
        "magnitude_stats": mag_stats,
    }

    with open(output_dir / "field_contract.json", "w", encoding="utf-8") as f:
        json.dump(field_contract, f, indent=2, sort_keys=True)

    with open(output_dir / "signatures.jsonl", "w", encoding="utf-8") as f:
        f.writelines(
            json.dumps(rec.to_dict(), sort_keys=True) + "\n"
            for rec in encoder_output.records
        )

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

    print(f"[bridge:stage4] Artifact bundle written to: {output_dir}")
    print(f"[bridge:stage4] Run SHA256: {manifest['bridge_run_sha256'][:12]}...")
    print(f"[bridge:stage4] Files: {list(manifest['files'].keys())}")
    return 0


def _parse_slice_indices_arg(raw: str | None):
    if raw is None or not str(raw).strip():
        return None
    return [int(part.strip()) for part in str(raw).split(",") if part.strip()]


def cmd_stack(args) -> int:
    """Deterministically encode and aggregate an axial stack of 2D slices.

    Supports either:
      - Stage 4 3D velocity_field.npz + provenance.json
        (--velocity-field + --provenance), OR
      - Explicit list of 2D field .npz artifacts (--artifacts).

    Writes stack_summary.json, slice_summaries.json, and manifest.json with provenance.
    Returns 0 on success, 1 on error.
    """
    output_dir = Path(args.output).resolve()
    slice_indices = _parse_slice_indices_arg(args.slice_indices)

    try:
        if args.velocity_field:
            if not args.provenance:
                raise ValueError(
                    "--provenance is required when --velocity-field is provided."
                )
            bundles, resolved_indices = load_stage4_field_stack(
                velocity_field_path=args.velocity_field,
                provenance_path=args.provenance,
                slice_axis=args.slice_axis,
                slice_indices=slice_indices,
                n_slices=args.n_slices,
                solid_threshold_fraction=args.solid_threshold,
                include_axial_as_scalar=args.include_axial_scalar,
            )
        elif args.artifacts:
            bundles = [
                load_field_bundle(str(Path(p).resolve())) for p in args.artifacts
            ]
            resolved_indices = (
                slice_indices
                if slice_indices is not None
                else list(range(len(bundles)))
            )
        else:
            raise ValueError(
                "Provide either --velocity-field (+ --provenance) or --artifacts."
            )

        stack_output = encode_field_stack(
            bundles,
            slice_indices=resolved_indices,
            slice_axis=args.slice_axis,
            low_signal_threshold_fraction=args.low_signal_threshold,
        )
    except (FileNotFoundError, ValueError) as e:
        print(f"ESCALATE: Multi-slice stack encoding failed: {e}", file=sys.stderr)
        return 1

    output_dir.mkdir(parents=True, exist_ok=True)
    stack_summary_path = output_dir / "stack_summary.json"
    slice_summaries_path = output_dir / "slice_summaries.json"

    with open(stack_summary_path, "w", encoding="utf-8") as f:
        json.dump(stack_output.summary, f, indent=2, sort_keys=True)

    with open(slice_summaries_path, "w", encoding="utf-8") as f:
        json.dump(
            [enc.summary for enc in stack_output.slice_outputs],
            f,
            indent=2,
            sort_keys=True,
        )

    first_bundle = bundles[0]
    run_prov = build_run_provenance(
        input_sha256=first_bundle.input_sha256,
        source_repo=first_bundle.provenance.source_repo,
        source_stage=first_bundle.provenance.source_stage,
        source_artifact=first_bundle.provenance.source_artifact,
        source_commit=first_bundle.provenance.source_commit,
        preprocessing=[
            *first_bundle.provenance.preprocessing,
            (
                f"multi_slice_stack_aggregation:axis={stack_output.slice_axis},"
                f"indices={stack_output.slice_indices}"
            ),
        ],
        grid_shape=first_bundle.shape,
        low_signal_threshold=float(args.low_signal_threshold),
    )

    file_hashes = {
        "stack_summary.json": compute_file_sha256(stack_summary_path),
        "slice_summaries.json": compute_file_sha256(slice_summaries_path),
    }
    h = hashlib.sha256()
    for fname in sorted(file_hashes.keys()):
        h.update(f"{fname}:{file_hashes[fname]}".encode())

    manifest = {
        "schema_version": "1.0.0",
        "bridge_schema_id": "bridge_stack_manifest",
        "bridge_run_sha256": h.hexdigest(),
        "stack_sha256": stack_output.stack_sha256,
        "input_sha256": first_bundle.input_sha256,
        "bridge_git_sha": run_prov.get("bridge_git_sha"),
        "bridge_git_status": run_prov.get("bridge_git_status"),
        "run_timestamp": run_prov.get("run_timestamp"),
        "slice_axis": stack_output.slice_axis,
        "slice_indices": stack_output.slice_indices,
        "files": file_hashes,
        "provenance": run_prov,
    }
    with open(output_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)

    desc = stack_output.summary["stack_descriptors"]
    print(
        f"[bridge:stack] Encoded {stack_output.summary['n_slices']} slices "
        f"(axis={stack_output.slice_axis}, indices={stack_output.slice_indices}): "
        f"tb_stack_theta_std_mean={desc['tb_stack_theta_std_mean']:.4f}, "
        f"tb_stack_grad_mean={desc['tb_stack_grad_mean']:.4f}"
    )
    print(f"[bridge:stack] Stack SHA256: {stack_output.stack_sha256[:12]}...")
    print(f"[bridge:stack] Output written to: {output_dir}")
    return 0


def cmd_benchmark(args) -> int:
    """Run the strict LOFO benchmark harness and emit a gate verdict."""
    dataset_path = Path(args.dataset).resolve()
    if not dataset_path.exists():
        print(f"Error: dataset not found: {dataset_path}", file=sys.stderr)
        return 1

    try:
        with open(dataset_path, encoding="utf-8") as f:
            payload = json.load(f)
        if isinstance(payload, list):
            candidates = payload
            solver_fidelity = args.solver_fidelity or "surrogate"
            tpms_snr = None
        elif isinstance(payload, dict):
            candidates = payload["candidates"]
            solver_fidelity = args.solver_fidelity or payload.get(
                "solver_fidelity", "surrogate"
            )
            tpms_snr = payload.get("tpms_slice_snr")
        else:
            raise ValueError(
                "Dataset JSON must be a list of candidates or an object with "
                "'candidates'."
            )

        report = run_lofo_benchmark(
            candidates,
            solver_fidelity=solver_fidelity,
            alpha=args.alpha,
            target_key=args.target_key,
            family_key=args.family_key,
            tpms_slice_snr=tpms_snr,
            include_standalone_diagnostic=args.include_standalone_diagnostic,
        )
    except (
        OSError,
        json.JSONDecodeError,
        ValueError,
        TypeError,
        KeyError,
        ArithmeticError,
        RuntimeError,
    ) as e:
        print(f"ESCALATE: LOFO benchmark failed: {e}", file=sys.stderr)
        return 1

    text = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        out_path = Path(args.output).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text + "\n", encoding="utf-8")
        print(f"[bridge:benchmark] Report written to: {out_path}")

    gv = report["gate_verdict"]
    print(
        f"[bridge:benchmark] Gate verdict: {gv['verdict']} "
        f"(solver_fidelity={gv['solver_fidelity']}, "
        f"secondary_ranking_enabled={gv['secondary_ranking_enabled']})"
    )
    return 0


def cmd_select(args) -> int:
    """Run primary physical selection with optional gated multi-slice ranker."""
    candidates_path = Path(args.candidates).resolve()
    if not candidates_path.exists():
        print(f"Error: candidates file not found: {candidates_path}", file=sys.stderr)
        return 1

    try:
        with open(candidates_path, encoding="utf-8") as f:
            payload = json.load(f)
        candidates = payload["candidates"] if isinstance(payload, dict) else payload

        training_candidates = None
        if args.training_candidates:
            with open(Path(args.training_candidates).resolve(), encoding="utf-8") as f:
                t_payload = json.load(f)
            training_candidates = (
                t_payload["candidates"] if isinstance(t_payload, dict) else t_payload
            )

        gate_artifact = None
        if args.gate_artifact:
            with open(Path(args.gate_artifact).resolve(), encoding="utf-8") as f:
                gate_artifact = json.load(f)

        requested_features = (
            [f.strip() for f in args.features.split(",") if f.strip()]
            if args.features
            else None
        )

        result = select_candidates(
            candidates,
            gate_artifact=gate_artifact,
            enable_secondary_topobridge=args.enable_secondary_topobridge,
            feature_mode=args.feature_mode,
            requested_features=requested_features,
            training_candidates=training_candidates,
            alpha=args.alpha,
        )
    except (StandaloneTopoBridgeBlockedError, SingleSliceRankingBlockedError) as e:
        print(f"BLOCKED: {e}", file=sys.stderr)
        return 2
    except (
        OSError,
        json.JSONDecodeError,
        ValueError,
        TypeError,
        KeyError,
        ArithmeticError,
        RuntimeError,
    ) as e:
        print(f"ESCALATE: Candidate selection failed: {e}", file=sys.stderr)
        return 1

    text = json.dumps(result, indent=2, sort_keys=True)
    if args.output:
        out_path = Path(args.output).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text + "\n", encoding="utf-8")
        print(f"[bridge:select] Selection written to: {out_path}")

    print(
        f"[bridge:select] Top candidate: {result['selected_top_candidate_id']} "
        f"(secondary_topobridge_applied={result['secondary_topobridge_applied']})"
    )
    return 0


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="topobridge",
        description=(
            "coldplate-topobridge Stage 1 CLI — read-only bridge layer.\n"
            "Reads frozen 2D field artifacts, validates provenance, "
            "encodes to bridge-local signature stream, emits artifact bundle.\n\n"
            "CLAIM TIER: IMPLEMENTED. See CLAIM_TIERS.md for constraints."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # run subcommand
    run_p = sub.add_parser("run", help="Run bridge pipeline on a field artifact")
    run_p.add_argument("artifact", help="Path to .npz field artifact")
    run_p.add_argument(
        "--output", "-o", required=True, help="Output directory for artifact bundle"
    )
    run_p.add_argument(
        "--sidecar",
        default=None,
        help="Path to .meta.json provenance sidecar (default: auto-detected)",
    )
    run_p.add_argument(
        "--low-signal-threshold",
        type=float,
        default=0.01,
        dest="low_signal_threshold",
        help=(
            "Fraction of max magnitude below which pixels are flagged "
            "low-signal (default: 0.01)"
        ),
    )

    # validate subcommand
    val_p = sub.add_parser("validate", help="Validate a bridge artifact bundle")
    val_p.add_argument("target", help="Path to output directory or manifest.json")

    # stage4 subcommand
    s4_p = sub.add_parser(
        "stage4",
        help="Ingest a Stage 4 coldplate velocity artifact (read-only)",
        description=(
            "Read a Stage 4 velocity_field.npz + provenance.json from "
            "coldplate-design-engine (read-only). Slice to 2D cross-section, "
            "detect solid from velocity threshold, run bridge pipeline.\n\n"
            "CLAIM TIER: IMPLEMENTED. NOT_PROVEN: physical interpretation."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    s4_p.add_argument("velocity_field", help="Path to velocity_field.npz")
    s4_p.add_argument("provenance", help="Path to provenance.json sidecar")
    s4_p.add_argument("--output", "-o", required=True, help="Output directory")
    s4_p.add_argument(
        "--slice-axis",
        default="z",
        choices=["x", "y", "z"],
        dest="slice_axis",
        help="Axis to slice: 'z'=cross-section ⊥ flow (default), 'x'/'y'=other planes",
    )
    s4_p.add_argument(
        "--slice-index",
        type=int,
        default=None,
        dest="slice_index",
        help="Index along slice axis (default: midpoint)",
    )
    s4_p.add_argument(
        "--solid-threshold",
        type=float,
        default=1e-3,
        dest="solid_threshold",
        help=(
            "Fraction of max velocity magnitude below which pixels are flagged "
            "solid (default: 1e-3)"
        ),
    )
    s4_p.add_argument(
        "--include-axial-scalar",
        action="store_true",
        default=True,
        dest="include_axial_scalar",
        help="Include axial velocity (vz when slicing z) as optional scalar field",
    )
    s4_p.add_argument(
        "--low-signal-threshold",
        type=float,
        default=0.01,
        dest="low_signal_threshold",
        help="Bridge low-signal threshold (fraction of max magnitude, default: 0.01)",
    )

    # stack subcommand
    st_p = sub.add_parser(
        "stack",
        help="Aggregate multi-slice TopoBridge descriptors across an axial stack",
    )
    st_p.add_argument(
        "--velocity-field",
        default=None,
        dest="velocity_field",
        help="Path to 3D Stage 4 velocity_field.npz",
    )
    st_p.add_argument(
        "--provenance",
        default=None,
        help="Path to Stage 4 provenance.json sidecar",
    )
    st_p.add_argument(
        "--artifacts",
        nargs="*",
        default=None,
        help="Explicit list of 2D .npz slice artifacts",
    )
    st_p.add_argument(
        "--output",
        "-o",
        required=True,
        help="Output directory for stack bundle",
    )
    st_p.add_argument(
        "--slice-axis",
        default="z",
        choices=["x", "y", "z"],
        dest="slice_axis",
    )
    st_p.add_argument(
        "--slice-indices",
        default=None,
        dest="slice_indices",
        help="Comma-separated integer slice indices",
    )
    st_p.add_argument(
        "--n-slices",
        type=int,
        default=5,
        dest="n_slices",
        help="Number of evenly spaced interior slices (default: 5)",
    )
    st_p.add_argument(
        "--solid-threshold",
        type=float,
        default=1e-3,
        dest="solid_threshold",
    )
    st_p.add_argument(
        "--include-axial-scalar",
        action="store_true",
        default=True,
        dest="include_axial_scalar",
    )
    st_p.add_argument(
        "--low-signal-threshold",
        type=float,
        default=0.01,
        dest="low_signal_threshold",
    )

    # benchmark subcommand
    bm_p = sub.add_parser(
        "benchmark",
        help="Run strict LOFO benchmark harness and Navier-Stokes CHT promotion gate",
    )
    bm_p.add_argument("dataset", help="Path to candidate dataset JSON file")
    bm_p.add_argument(
        "--output", "-o", default=None, help="Optional output JSON report path"
    )
    bm_p.add_argument(
        "--solver-fidelity",
        default=None,
        dest="solver_fidelity",
        help="Override solver fidelity (e.g., surrogate, navier_stokes_cht)",
    )
    bm_p.add_argument(
        "--alpha",
        type=float,
        default=1.0,
        help="Matched Ridge regularization alpha (default: 1.0)",
    )
    bm_p.add_argument("--target-key", default="hotspot_temp_k", dest="target_key")
    bm_p.add_argument("--family-key", default="family", dest="family_key")
    bm_p.add_argument(
        "--include-standalone-diagnostic",
        action="store_true",
        default=False,
        dest="include_standalone_diagnostic",
    )

    # select subcommand
    sel_p = sub.add_parser(
        "select",
        help=(
            "Rank candidates with primary physical baseline and optional "
            "gated multi-slice secondary ranker"
        ),
    )
    sel_p.add_argument("candidates", help="Path to candidate JSON file")
    sel_p.add_argument("--output", "-o", default=None, help="Optional output JSON path")
    sel_p.add_argument(
        "--training-candidates",
        default=None,
        dest="training_candidates",
        help="Optional labeled training candidates JSON",
    )
    sel_p.add_argument(
        "--gate-artifact",
        default=None,
        dest="gate_artifact",
        help="Path to Navier-Stokes CHT LOFO benchmark gate JSON",
    )
    sel_p.add_argument(
        "--enable-secondary-topobridge",
        action="store_true",
        default=False,
        dest="enable_secondary_topobridge",
    )
    sel_p.add_argument(
        "--feature-mode",
        default="primary_physical",
        dest="feature_mode",
    )
    sel_p.add_argument(
        "--features",
        default=None,
        help="Optional comma-separated requested features (guardrail-checked)",
    )
    sel_p.add_argument("--alpha", type=float, default=1.0)

    return parser


def main():
    parser = make_parser()
    args = parser.parse_args()

    if args.command == "run":
        sys.exit(cmd_run(args))
    elif args.command == "validate":
        sys.exit(cmd_validate(args))
    elif args.command == "stage4":
        sys.exit(cmd_stage4(args))
    elif args.command == "stack":
        sys.exit(cmd_stack(args))
    elif args.command == "benchmark":
        sys.exit(cmd_benchmark(args))
    elif args.command == "select":
        sys.exit(cmd_select(args))
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
