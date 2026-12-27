"""Bounded robustness tests for the experimental multi-slice/simple-3D critic."""

from __future__ import annotations

from pathlib import Path

from _critic_test_helpers import load_experiment_module, load_json

_generate_stack = load_experiment_module("multi_slice_3d_critic", "generate_stack")
_run_robustness = load_experiment_module("multi_slice_3d_critic", "run_robustness")
PerturbationConfig = _generate_stack.PerturbationConfig
RobustnessVariant = _run_robustness.RobustnessVariant
run_robustness_pass = _run_robustness.run_robustness_pass


TEST_VARIANTS = [
    RobustnessVariant(
        variant_id="baseline",
        variation_family="baseline",
        description="Test baseline.",
        nx=12,
        ny=8,
        n_slices=3,
    ),
    RobustnessVariant(
        variant_id="slice_count_5",
        variation_family="slice_count",
        description="Higher slice count.",
        nx=12,
        ny=8,
        n_slices=5,
    ),
    RobustnessVariant(
        variant_id="resolution_16x10",
        variation_family="grid_resolution",
        description="Slightly finer grid.",
        nx=16,
        ny=10,
        n_slices=3,
    ),
    RobustnessVariant(
        variant_id="threshold_0p020",
        variation_family="descriptor_threshold",
        description="Higher low-signal threshold.",
        nx=12,
        ny=8,
        n_slices=3,
        low_signal_threshold=0.02,
    ),
    RobustnessVariant(
        variant_id="perturbation_0p012",
        variation_family="bounded_perturbation",
        description="Deterministic mild perturbation.",
        nx=12,
        ny=8,
        n_slices=3,
        perturbation_config=PerturbationConfig(
            mode="sinusoidal_dither",
            amplitude_fraction=0.012,
            phase_seed=7,
        ),
    ),
]


def test_multi_slice_robustness_pass_is_deterministic_and_stable(tmp_path):
    out_a = tmp_path / "run_a"
    out_b = tmp_path / "run_b"

    summary_a = run_robustness_pass(out_a, variants=TEST_VARIANTS)
    summary_b = run_robustness_pass(out_b, variants=TEST_VARIANTS)

    assert summary_a == summary_b
    assert load_json(out_a / "robustness_summary.json") == load_json(
        out_b / "robustness_summary.json"
    )

    robustness = summary_a["robustness_summary"]
    assert robustness["baseline_ordering_low_to_high"] == [
        "straight_stack",
        "obstruction_stack",
        "constriction_stack",
    ]
    assert robustness["variants_with_ordering_flips"] == []

    for row in summary_a["variant_results"]:
        assert row["matches_baseline_ordering"] is True
        assert row["ordering_flip_count"] == 0
        assert row["ordering_flips"] == []
        assert row["recommendation"] == "continue"
        assert row["documented_gap_metrics"]["documented_separation_retained"] is True


def test_multi_slice_robustness_pass_records_variant_outputs_and_flip_status(tmp_path):
    summary = run_robustness_pass(tmp_path / "run", variants=TEST_VARIANTS)

    observed_families = {row["variation_family"] for row in summary["variant_results"]}
    assert observed_families == {
        "baseline",
        "slice_count",
        "grid_resolution",
        "descriptor_threshold",
        "bounded_perturbation",
    }

    for row in summary["variant_results"]:
        critic_summary_path = tmp_path / "run" / Path(row["critic_summary_path"])
        assert critic_summary_path.exists()
        assert row["ordering_flip_count"] == len(row["ordering_flips"])
        assert row["output_root"] == str(Path("variants") / row["variant_id"])

    robustness = summary["robustness_summary"]
    assert robustness["variants_without_ordering_flips"] == [
        row["variant_id"] for row in summary["variant_results"]
    ]
    assert robustness["variants_with_ordering_flips"] == []
    assert robustness["changed_findings"][0].startswith(
        "Absolute stack_complexity_index values moved"
    )
