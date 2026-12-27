"""Extract bridge-style descriptors for the EXPERIMENTAL_SANDBOX 2D critic demo."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
EXPERIMENTS_ROOT = Path(__file__).resolve().parents[1]
if str(EXPERIMENTS_ROOT) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS_ROOT))

from _common import (
    _bounded_complexity_index,
    _build_descriptor_summary,
    _build_field_contract,
    _descriptor_tokens,
    _write_json,
)
from topobridge.adapters.coldplate_field_loader import load_field_bundle
from topobridge.encode.field_to_signature import field_to_signatures
from topobridge.io.schema_validate import validate_field_frame, validate_signature_record


EXPERIMENT_LABEL = "EXPERIMENTAL_SANDBOX_ANALYTICAL_2D_CRITIC"
DEFAULT_LOW_SIGNAL_THRESHOLD = 0.01


def extract_case(
    artifact_path: Path,
    output_dir: Path,
    low_signal_threshold: float = DEFAULT_LOW_SIGNAL_THRESHOLD,
) -> dict[str, object]:
    """Encode one generated field and emit sandbox descriptor files."""
    artifact_path = Path(artifact_path).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    sidecar_path = artifact_path.with_suffix(".meta.json")
    with open(sidecar_path, "r", encoding="utf-8") as handle:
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

    summary = dict(encoder_output.summary)
    summary.update(
        {
            "experimental_label": EXPERIMENT_LABEL,
            "sandbox_status": "EXPERIMENTAL_SANDBOX",
            "provenance_class": case_meta["provenance_class"],
            "geometry_case": case_meta["geometry_case"],
            "scope_guardrail": (
                "Bridge-style summary only. This does NOT validate TopoStream semantics, "
                "fluid vortices, or 3D TPMS ranking."
            ),
        }
    )

    descriptor_summary = _build_descriptor_summary(
        bundle=bundle,
        encoder_output=encoder_output,
        case_meta=case_meta,
        descriptor_schema_id="experimental_2d_critic_descriptor_summary",
        experimental_label=EXPERIMENT_LABEL,
        format_note=(
            "Bridge-style descriptor summary only. Field records resemble the existing bridge "
            "format, but this is not a TopoStream semantic integration."
        ),
        interpretation_note=(
            "The bounded_complexity_index is an internal sandbox ordering aid for these three "
            "cases only. It is not a performance score and not a TPMS ranking signal."
        ),
    )

    _write_json(output_dir / "field_contract.json", field_contract)
    with open(output_dir / "signatures.jsonl", "w", encoding="utf-8", newline="\n") as handle:
        for record in encoder_output.records:
            record_dict = record.to_dict()
            validate_signature_record(record_dict)
            handle.write(json.dumps(record_dict, sort_keys=True) + "\n")
    _write_json(output_dir / "summary.json", summary)
    _write_json(output_dir / "descriptor_summary.json", descriptor_summary)

    return {
        "case_id": case_meta["case_id"],
        "geometry_case": case_meta["geometry_case"],
        "provenance_class": case_meta["provenance_class"],
        "field_contract_path": str(output_dir / "field_contract.json"),
        "summary_path": str(output_dir / "summary.json"),
        "descriptor_summary_path": str(output_dir / "descriptor_summary.json"),
        "summary": summary,
        "descriptor_summary": descriptor_summary,
    }


def _format_cli_rows(result: dict[str, object]) -> Iterable[str]:
    descriptor_stats = result["descriptor_summary"]["descriptor_stats"]
    yield (
        f"{result['case_id']}: {result['provenance_class']} | "
        f"theta_std={descriptor_stats['theta_std_rad']:.6f} | "
        f"complexity={descriptor_stats['bounded_complexity_index']:.6f}"
    )
    yield f"  tokens={result['descriptor_summary']['descriptor_tokens']}"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Extract sandbox descriptors from one generated 2D field case."
    )
    parser.add_argument("artifact", help="Path to a generated .npz field artifact.")
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory for bridge-style sandbox outputs.",
    )
    parser.add_argument(
        "--low-signal-threshold",
        type=float,
        default=DEFAULT_LOW_SIGNAL_THRESHOLD,
        help="Fraction of max magnitude below which pixels are marked low-signal.",
    )
    args = parser.parse_args()

    result = extract_case(
        artifact_path=Path(args.artifact),
        output_dir=Path(args.output_dir),
        low_signal_threshold=args.low_signal_threshold,
    )
    print(EXPERIMENT_LABEL)
    for row in _format_cli_rows(result):
        print(row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
