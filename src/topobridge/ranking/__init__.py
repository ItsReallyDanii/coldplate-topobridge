"""Primary physical candidate selection, LOFO benchmark harness, and promotion gate."""

from topobridge.ranking.lofo_benchmark import (
    COMBINED_FEATURES,
    PRIMARY_FEATURES,
    REQUIRED_SOLVER_FIDELITY,
    TOPOBRIDGE_STACK_FEATURES,
    TPMS_SNR_THRESHOLD,
    WETTED_AREA_ONLY_FEATURES,
    compute_tpms_slice_snr,
    evaluate_lofo_model,
    evaluate_promotion_gate,
    fit_predict_ridge,
    has_all_features,
    run_lofo_benchmark,
    spearman_rho,
)
from topobridge.ranking.selection import (
    SINGLE_SLICE_FORBIDDEN_FEATURES,
    SingleSliceRankingBlockedError,
    StandaloneTopoBridgeBlockedError,
    select_candidates,
    validate_requested_features,
    verify_gate_artifact,
)

__all__ = [
    "COMBINED_FEATURES",
    "PRIMARY_FEATURES",
    "REQUIRED_SOLVER_FIDELITY",
    "SINGLE_SLICE_FORBIDDEN_FEATURES",
    "SingleSliceRankingBlockedError",
    "StandaloneTopoBridgeBlockedError",
    "TOPOBRIDGE_STACK_FEATURES",
    "TPMS_SNR_THRESHOLD",
    "WETTED_AREA_ONLY_FEATURES",
    "compute_tpms_slice_snr",
    "evaluate_lofo_model",
    "evaluate_promotion_gate",
    "fit_predict_ridge",
    "has_all_features",
    "run_lofo_benchmark",
    "select_candidates",
    "spearman_rho",
    "validate_requested_features",
    "verify_gate_artifact",
]
