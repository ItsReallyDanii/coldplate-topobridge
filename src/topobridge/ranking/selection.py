"""Primary physical candidate selection and gated multi-slice secondary ranker.

Policy enforced by this module:
  1. Primary selection ALWAYS computes and ranks candidates using the 3-feature
     physical baseline (`wetted_area_cm2`, `porosity`, `log10_r_h`) before invoking
     any TopoBridge feature, with zero dependency on single-slice outputs.
  2. Standalone TopoBridge ranking is strictly blocked in all automated workflows.
  3. Single-slice `theta_std` and `grad_mean` are strictly blocked for ranking 3D
     TPMS candidates because slice-to-slice noise exceeds inter-candidate separation.
  4. Secondary multi-slice TopoBridge ranking defaults to DISABLED until a
     Navier-Stokes CHT LOFO benchmark artifact passes every gate threshold.

CLAIM TIER: IMPLEMENTED.
NOT_PROVEN: physical or topological equivalence with TopoStream vortex tokens.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from topobridge.ranking.lofo_benchmark import (
    _REGRESSION_TOLERANCE_K,
    COMBINED_FEATURES,
    PRIMARY_FEATURES,
    REQUIRED_SOLVER_FIDELITY,
    TOPOBRIDGE_STACK_FEATURES,
    TPMS_SNR_THRESHOLD,
    check_theta_std_diagnostic_warnings,
    fit_predict_ridge,
    has_all_features,
    resolve_feature_preset,
    should_encode_topobridge_stack,
)

SINGLE_SLICE_FORBIDDEN_FEATURES: tuple[str, ...] = (
    "theta_std",
    "grad_mean",
    "gradient_mean",
    "theta_mean",
    "single_slice_theta_std",
    "single_slice_grad_mean",
)


class StandaloneTopoBridgeBlockedError(ValueError):
    """Raised when automated selection attempts standalone TopoBridge ranking."""


class SingleSliceRankingBlockedError(ValueError):
    """Raised when ranking attempts to use single-slice angle/gradient metrics."""


def validate_requested_features(
    requested_features: Sequence[str],
    *,
    is_tpms_workflow: bool = True,
) -> None:
    """Enforce guardrails blocking standalone and single-slice TPMS ranking."""
    feats = list(requested_features)
    if not feats:
        raise ValueError("requested_features must be non-empty.")

    forbidden_used = [f for f in feats if f in SINGLE_SLICE_FORBIDDEN_FEATURES]
    if forbidden_used and is_tpms_workflow:
        raise SingleSliceRankingBlockedError(
            f"Single-slice TopoBridge descriptors {forbidden_used} are blocked from "
            "ranking 3D TPMS candidates because slice-to-slice noise exceeds "
            "inter-candidate separation. Use primary physical features "
            f"{list(PRIMARY_FEATURES)} and gated multi-slice stack aggregation."
        )

    has_primary = all(f in feats for f in PRIMARY_FEATURES)
    has_any_tb = any(
        f in TOPOBRIDGE_STACK_FEATURES or f.startswith("tb_") for f in feats
    )
    if has_any_tb and not has_primary:
        raise StandaloneTopoBridgeBlockedError(
            f"Standalone TopoBridge ranking with features {feats} is blocked in "
            "all automated candidate selection workflows. Primary physical baseline "
            f"{list(PRIMARY_FEATURES)} must always be computed first."
        )


def _parse_finite_float(val: Any) -> float | None:
    """Parse a finite float, rejecting None, bools, non-numerics, NaN, and +/-Inf."""
    if val is None or isinstance(val, (bool, np.bool_)):
        return None
    try:
        parsed = float(val)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(parsed):
        return None
    return parsed


def verify_gate_artifact(
    gate_artifact: dict[str, Any] | None,
) -> tuple[bool, list[str]]:
    """Independently verify a benchmark/gate artifact before enabling secondary ranking.

    Accepts either a full `run_lofo_benchmark()` report (containing `gate_verdict`)
    or a standalone `gate_verdict` dict. Never trusts `gate_passed: True` without
    verifying every underlying threshold and solver fidelity.
    """
    if gate_artifact is None:
        return False, [
            "No Navier-Stokes CHT LOFO gate artifact supplied; "
            "secondary ranking defaults to disabled."
        ]

    if not isinstance(gate_artifact, dict):
        return False, ["Invalid gate artifact structure."]

    gv = gate_artifact.get("gate_verdict", gate_artifact)
    if not isinstance(gv, dict):
        return False, ["Invalid gate artifact structure."]

    reasons: list[str] = []

    if gv.get("verdict") != "PASS" or gv.get("gate_passed") is not True:
        reasons.append("Gate artifact verdict is not PASS.")

    if gv.get("promotion_status") != "PROMOTION_ALLOWED":
        reasons.append(
            f"Gate artifact promotion_status must be 'PROMOTION_ALLOWED' "
            f"(got {gv.get('promotion_status')!r})."
        )

    if gv.get("secondary_ranking_enabled") is not True:
        reasons.append(
            f"Gate artifact secondary_ranking_enabled must be True "
            f"(got {gv.get('secondary_ranking_enabled')!r})."
        )

    fidelity = gv.get("solver_fidelity")
    if not should_encode_topobridge_stack(fidelity):
        reasons.append(
            f"Gate artifact solver_fidelity='{fidelity}' does not match required "
            f"'{REQUIRED_SOLVER_FIDELITY}'."
        )

    if "gate_verdict" in gate_artifact and "solver_fidelity" in gate_artifact:
        outer_fidelity = gate_artifact.get("solver_fidelity")
        if not should_encode_topobridge_stack(outer_fidelity):
            reasons.append(
                f"Benchmark artifact top-level solver_fidelity='{outer_fidelity}' "
                f"does not match required '{REQUIRED_SOLVER_FIDELITY}'."
            )

    checks_map = gv.get("checks")
    if (
        isinstance(checks_map, dict)
        and "solver_fidelity_is_navier_stokes_cht" in checks_map
        and checks_map["solver_fidelity_is_navier_stokes_cht"] is not True
    ):
        reasons.append(
            "Gate artifact check 'solver_fidelity_is_navier_stokes_cht' is not True."
        )

    w_vs_3f_raw = gv.get("w_without_minus_with_vs_baseline_3f_k")
    w_vs_3f = _parse_finite_float(w_vs_3f_raw)
    if w_vs_3f is None or not (w_vs_3f > 0.0):
        reasons.append(
            "W(without) - W(with) vs 3-feature baseline must be finite and "
            f"> 0.0 K (got {w_vs_3f_raw})."
        )

    w_vs_area_raw = gv.get("w_without_minus_with_vs_wetted_area_k")
    w_vs_area = _parse_finite_float(w_vs_area_raw)
    if w_vs_area is None or not (w_vs_area > 0.0):
        reasons.append(
            "W(without) - W(with) vs wetted_area_cm2 alone must be finite and "
            f"> 0.0 K (got {w_vs_area_raw})."
        )

    rho_delta_raw = gv.get("spearman_rho_delta_vs_baseline_3f")
    rho_delta = _parse_finite_float(rho_delta_raw)
    if rho_delta is None or not (rho_delta > 0.0):
        reasons.append(
            "LOFO Spearman rho improvement must be finite and > 0.0 "
            f"(got {rho_delta_raw})."
        )

    reg_3f_raw = gv.get("worst_family_regression_vs_baseline_3f_k")
    reg_3f = _parse_finite_float(reg_3f_raw)
    if reg_3f is None or not (0.0 <= reg_3f <= _REGRESSION_TOLERANCE_K):
        reasons.append(
            f"Worst-family regression vs 3-feature baseline must be finite and in "
            f"[0.0, {_REGRESSION_TOLERANCE_K}] K (got {reg_3f_raw})."
        )

    reg_area_raw = gv.get("worst_family_regression_vs_wetted_area_k")
    reg_area = _parse_finite_float(reg_area_raw)
    if reg_area is None or not (0.0 <= reg_area <= _REGRESSION_TOLERANCE_K):
        reasons.append(
            f"Worst-family regression vs wetted_area_cm2 alone must be finite and in "
            f"[0.0, {_REGRESSION_TOLERANCE_K}] K (got {reg_area_raw})."
        )

    snr_info = gv.get("tpms_slice_snr")
    if not isinstance(snr_info, dict):
        reasons.append(
            "TPMS slice-to-slice SNR must be a mapping with finite values "
            f"> {TPMS_SNR_THRESHOLD} (got {snr_info!r})."
        )
    else:
        theta_snr_raw = snr_info.get("theta_std_snr")
        grad_snr_raw = snr_info.get("grad_mean_snr")
        theta_snr = _parse_finite_float(theta_snr_raw)
        grad_snr = _parse_finite_float(grad_snr_raw)
        if (
            theta_snr is None
            or grad_snr is None
            or not (theta_snr > TPMS_SNR_THRESHOLD)
            or not (grad_snr > TPMS_SNR_THRESHOLD)
        ):
            reasons.append(
                f"TPMS slice-to-slice SNR must be finite and exceed "
                f"{TPMS_SNR_THRESHOLD} (got theta_std_snr={theta_snr_raw}, "
                f"grad_mean_snr={grad_snr_raw})."
            )

    return len(reasons) == 0, reasons


def _rank_primary_physical(
    candidates: Sequence[dict[str, Any]],
    *,
    training_candidates: Sequence[dict[str, Any]] | None = None,
    alpha: float = 1.0,
    target_key: str = "hotspot_temp_k",
    id_key: str = "candidate_id",
) -> tuple[list[dict[str, Any]], str]:
    """Rank candidates using ONLY `wetted_area_cm2`, `porosity`, and `log10_r_h`.

    Zero dependency on any TopoBridge output.
    """
    if not has_all_features(candidates, PRIMARY_FEATURES):
        raise ValueError(
            f"All candidates must provide finite primary physical features: "
            f"{list(PRIMARY_FEATURES)}"
        )

    X_cand = np.asarray(
        [[float(c[f]) for f in PRIMARY_FEATURES] for c in candidates],
        dtype=np.float64,
    )

    if training_candidates is not None and len(training_candidates) >= 2:
        X_train = np.asarray(
            [[float(c[f]) for f in PRIMARY_FEATURES] for c in training_candidates],
            dtype=np.float64,
        )
        y_train = np.asarray(
            [float(c[target_key]) for c in training_candidates],
            dtype=np.float64,
        )
        scores = fit_predict_ridge(X_train, y_train, X_cand, alpha=alpha)
        method = "ridge_primary_3f_predicted_hotspot_temp_k"
        # Lower predicted hotspot temperature is better.
        order = sorted(
            range(len(candidates)),
            key=lambda i: (
                float(scores[i]),
                str(candidates[i].get(id_key, f"cand_{i}")),
            ),
        )
        ranked = [
            {
                "rank": rank_idx + 1,
                "candidate_id": str(candidates[i].get(id_key, f"cand_{i}")),
                "family": candidates[i].get("family"),
                "score": float(scores[i]),
                "score_direction": "lower_is_better",
                "wetted_area_cm2": float(candidates[i]["wetted_area_cm2"]),
                "porosity": float(candidates[i]["porosity"]),
                "log10_r_h": float(candidates[i]["log10_r_h"]),
            }
            for rank_idx, i in enumerate(order)
        ]
        return ranked, method

    # Label-free physical baseline screening:
    # Primary physical predictor is wetted_area_cm2 (higher area -> lower hotspot T,
    # Spearman rho = -0.8989 in equal-pumping-power benchmark), with deterministic
    # tie-breaking by lower log10_r_h and higher porosity.
    method = "physical_baseline_wetted_area_primary"
    order = sorted(
        range(len(candidates)),
        key=lambda i: (
            -float(candidates[i]["wetted_area_cm2"]),
            float(candidates[i]["log10_r_h"]),
            -float(candidates[i]["porosity"]),
            str(candidates[i].get(id_key, f"cand_{i}")),
        ),
    )
    ranked = [
        {
            "rank": rank_idx + 1,
            "candidate_id": str(candidates[i].get(id_key, f"cand_{i}")),
            "family": candidates[i].get("family"),
            "score": float(candidates[i]["wetted_area_cm2"]),
            "score_direction": "higher_is_better",
            "wetted_area_cm2": float(candidates[i]["wetted_area_cm2"]),
            "porosity": float(candidates[i]["porosity"]),
            "log10_r_h": float(candidates[i]["log10_r_h"]),
        }
        for rank_idx, i in enumerate(order)
    ]
    return ranked, method


def _rank_within_family_preset(
    candidates: Sequence[dict[str, Any]],
    preset_name: str,
    preset_features: Sequence[str],
    *,
    training_candidates: Sequence[dict[str, Any]] | None = None,
    alpha: float = 1.0,
    target_key: str = "hotspot_temp_k",
    id_key: str = "candidate_id",
) -> tuple[list[dict[str, Any]] | None, str | None]:
    """Rank candidates using an optional within-family physical preset.

    Requires zero TopoBridge features. Returns `(None, None)` if no labeled
    `training_candidates` are provided (caller falls back to primary ranking).
    """
    if not has_all_features(candidates, preset_features):
        raise ValueError(
            f"All candidates must provide finite features for preset "
            f"'{preset_name}': {list(preset_features)}"
        )

    if training_candidates is None or len(training_candidates) < 2:
        return None, None

    if not has_all_features(training_candidates, preset_features):
        raise ValueError(
            f"All training_candidates must provide finite features for preset "
            f"'{preset_name}': {list(preset_features)}"
        )

    X_train = np.asarray(
        [[float(c[f]) for f in preset_features] for c in training_candidates],
        dtype=np.float64,
    )
    y_train = np.asarray(
        [float(c[target_key]) for c in training_candidates],
        dtype=np.float64,
    )
    X_cand = np.asarray(
        [[float(c[f]) for f in preset_features] for c in candidates],
        dtype=np.float64,
    )
    scores = fit_predict_ridge(X_train, y_train, X_cand, alpha=alpha)
    order = sorted(
        range(len(candidates)),
        key=lambda i: (
            float(scores[i]),
            str(candidates[i].get(id_key, f"cand_{i}")),
        ),
    )
    ranked = [
        {
            "rank": rank_idx + 1,
            "candidate_id": str(candidates[i].get(id_key, f"cand_{i}")),
            "family": candidates[i].get("family"),
            "score": float(scores[i]),
            "score_direction": "lower_is_better",
            **{feat: float(candidates[i][feat]) for feat in preset_features},
        }
        for rank_idx, i in enumerate(order)
    ]
    return ranked, f"ridge_{preset_name}_predicted_hotspot_temp_k"


def select_candidates(
    candidates: Sequence[dict[str, Any]],
    *,
    gate_artifact: dict[str, Any] | None = None,
    enable_secondary_topobridge: bool = False,
    feature_mode: str = "primary_physical",
    feature_preset: str = "baseline_3f",
    requested_features: Sequence[str] | None = None,
    training_candidates: Sequence[dict[str, Any]] | None = None,
    solver_fidelity: str | None = None,
    alpha: float = 1.0,
    target_key: str = "hotspot_temp_k",
    id_key: str = "candidate_id",
) -> dict[str, Any]:
    """Run primary physical selection and optionally apply gated multi-slice TopoBridge.

    - Always blocks standalone TopoBridge ranking
      (`feature_mode='standalone_topobridge'` or TopoBridge features without
      primary physical baseline).
    - Always blocks single-slice `theta_std` / `grad_mean` ranking.
    - Always computes primary physical ranking (`wetted_area_cm2`, `porosity`,
      `log10_r_h`) first with zero dependency on TopoBridge outputs.
    - Supports optional within-family Darcy physical presets
      (`baseline_3f_plus_log10_d_h_mm`, `baseline_3f_plus_log10_pe_wall`) without
      altering `PRIMARY_FEATURES`.
    - Secondary multi-slice TopoBridge ranking defaults to DISABLED and only activates
      when `enable_secondary_topobridge=True`, `solver_fidelity` (when specified) is
      `'navier_stokes_cht'`, AND `gate_artifact` passes every Navier-Stokes CHT LOFO
      promotion gate check.
    """
    if not candidates:
        raise ValueError("candidates must be non-empty.")

    if feature_mode == "standalone_topobridge":
        raise StandaloneTopoBridgeBlockedError(
            "Standalone TopoBridge ranking is blocked in all automated candidate "
            "selection workflows."
        )

    preset_name, preset_features = resolve_feature_preset(feature_preset)

    if requested_features is not None:
        validate_requested_features(requested_features, is_tpms_workflow=True)

    # Determine effective solver fidelity for diagnostic warning and stack-skip checks
    artifact_fidelity: str | None = None
    if isinstance(gate_artifact, dict):
        gv_raw = gate_artifact.get("gate_verdict", gate_artifact)
        if isinstance(gv_raw, dict):
            fid_val = gv_raw.get("solver_fidelity")
            if isinstance(fid_val, str):
                artifact_fidelity = fid_val
    effective_fidelity = (
        solver_fidelity if solver_fidelity is not None else artifact_fidelity
    )

    diagnostic_warnings: list[str] = []
    if requested_features is not None:
        diagnostic_warnings.extend(
            check_theta_std_diagnostic_warnings(
                requested_features,
                solver_fidelity=effective_fidelity,
                emit_warning=True,
            )
        )

    # Step 1: Mandatory primary physical selection (zero TopoBridge dependency)
    primary_ranking, primary_method = _rank_primary_physical(
        candidates,
        training_candidates=training_candidates,
        alpha=alpha,
        target_key=target_key,
        id_key=id_key,
    )

    final_ranking = list(primary_ranking)
    within_family_applied = False
    within_family_method: str | None = None
    if preset_name != "baseline_3f":
        wf_ranking, wf_method = _rank_within_family_preset(
            candidates,
            preset_name,
            preset_features,
            training_candidates=training_candidates,
            alpha=alpha,
            target_key=target_key,
            id_key=id_key,
        )
        if wf_ranking is not None:
            final_ranking = wf_ranking
            within_family_applied = True
            within_family_method = wf_method

    # Step 2: Gated secondary multi-slice TopoBridge ranking (disabled by default)
    secondary_applied = False
    secondary_disabled_reasons: list[str] = []
    secondary_method: str | None = None
    secondary_features_used: list[str] = []
    stack_encoding_skipped = not should_encode_topobridge_stack(effective_fidelity)

    if not enable_secondary_topobridge:
        secondary_disabled_reasons.append(
            "Secondary multi-slice TopoBridge ranking defaults to disabled."
        )
    elif solver_fidelity is not None and not should_encode_topobridge_stack(
        solver_fidelity
    ):
        secondary_disabled_reasons.append(
            f"Solver fidelity '{solver_fidelity}' does not satisfy required "
            f"'{REQUIRED_SOLVER_FIDELITY}' promotion gate; TopoBridge stack "
            "evaluation skipped."
        )
    else:
        gate_ok, gate_reasons = verify_gate_artifact(gate_artifact)
        if not gate_ok:
            secondary_disabled_reasons.extend(gate_reasons)
        elif not has_all_features(candidates, TOPOBRIDGE_STACK_FEATURES):
            secondary_disabled_reasons.append(
                f"Candidates missing required multi-slice stack features: "
                f"{list(TOPOBRIDGE_STACK_FEATURES)}"
            )
        elif (
            training_candidates is None
            or len(training_candidates) < 2
            or not has_all_features(training_candidates, COMBINED_FEATURES)
        ):
            secondary_disabled_reasons.append(
                "Gated secondary ranking requires labeled Navier-Stokes CHT training "
                "candidates with both primary physical and multi-slice stack features."
            )
        else:
            X_train = np.asarray(
                [[float(c[f]) for f in COMBINED_FEATURES] for c in training_candidates],
                dtype=np.float64,
            )
            y_train = np.asarray(
                [float(c[target_key]) for c in training_candidates],
                dtype=np.float64,
            )
            X_cand = np.asarray(
                [[float(c[f]) for f in COMBINED_FEATURES] for c in candidates],
                dtype=np.float64,
            )
            scores = fit_predict_ridge(X_train, y_train, X_cand, alpha=alpha)
            order = sorted(
                range(len(candidates)),
                key=lambda i: (
                    float(scores[i]),
                    str(candidates[i].get(id_key, f"cand_{i}")),
                ),
            )
            final_ranking = [
                {
                    "rank": rank_idx + 1,
                    "candidate_id": str(candidates[i].get(id_key, f"cand_{i}")),
                    "family": candidates[i].get("family"),
                    "score": float(scores[i]),
                    "score_direction": "lower_is_better",
                    **{feat: float(candidates[i][feat]) for feat in COMBINED_FEATURES},
                }
                for rank_idx, i in enumerate(order)
            ]
            secondary_applied = True
            secondary_method = "ridge_primary_3f_plus_tb_stack_predicted_hotspot_temp_k"
            secondary_features_used = list(TOPOBRIDGE_STACK_FEATURES)

    return {
        "schema_version": "1.0.0",
        "selection_schema_id": "topobridge_gated_candidate_selection",
        "default_selector": "baseline_3f",
        "feature_preset_used": preset_name,
        "within_family_preset_applied": within_family_applied,
        "within_family_ranking_method": within_family_method,
        "within_family_features_used": (
            list(preset_features) if within_family_applied else []
        ),
        "primary_features_used": list(PRIMARY_FEATURES),
        "primary_ranking_method": primary_method,
        "primary_ranking": primary_ranking,
        "topobridge_stack_encoding_skipped": stack_encoding_skipped,
        "secondary_topobridge_requested": bool(enable_secondary_topobridge),
        "secondary_topobridge_applied": secondary_applied,
        "secondary_ranking_method": secondary_method,
        "secondary_features_used": secondary_features_used,
        "secondary_disabled_reasons": secondary_disabled_reasons,
        "diagnostic_warnings": diagnostic_warnings,
        "final_ranking": final_ranking,
        "selected_top_candidate_id": final_ranking[0]["candidate_id"],
        "claim_tier": "IMPLEMENTED",
        "NOT_PROVEN": [
            (
                "Bridge descriptors are not vortex charges, winding numbers, "
                "or TopoStream tokens"
            ),
            (
                "Darcy-Weisbach or surrogate-field gains do not satisfy the "
                "3D Navier-Stokes CHT promotion gate"
            ),
        ],
    }
