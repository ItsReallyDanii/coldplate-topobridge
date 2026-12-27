"""Extract bridge-style descriptors for the EXPERIMENTAL_SANDBOX 2D critic demo."""

from __future__ import annotations

import argparse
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

from _common import _extract_field_artifact


EXPERIMENT_LABEL = "EXPERIMENTAL_SANDBOX_ANALYTICAL_2D_CRITIC"
DEFAULT_LOW_SIGNAL_THRESHOLD = 0.01


def extract_case(
    artifact_path: Path,
    output_dir: Path,
    low_signal_threshold: float = DEFAULT_LOW_SIGNAL_THRESHOLD,
) -> dict[str, object]:
    """Encode one generated field and emit sandbox descriptor files."""
    return _extract_field_artifact(
        artifact_path=artifact_path,
        output_dir=output_dir,
        low_signal_threshold=low_signal_threshold,
        experimental_label=EXPERIMENT_LABEL,
        descriptor_schema_id="experimental_2d_critic_descriptor_summary",
        scope_guardrail=(
            "Bridge-style summary only. This does NOT validate TopoStream semantics, "
            "fluid vortices, or 3D TPMS ranking."
        ),
        format_note=(
            "Bridge-style descriptor summary only. Field records resemble the existing bridge "
            "format, but this is not a TopoStream semantic integration."
        ),
        interpretation_note=(
            "The bounded_complexity_index is an internal sandbox ordering aid for these three "
            "cases only. It is not a performance score and not a TPMS ranking signal."
        ),
    )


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
