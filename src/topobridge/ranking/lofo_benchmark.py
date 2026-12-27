"""Strict Leave-One-Family-Out (LOFO) benchmark harness and promotion gate.

Standardizes cross-family Darcy benchmarks on the 3-feature physical baseline
(`wetted_area_cm2`, `porosity`, `log10_r_h`), supports optional within-family
physical presets (`log10_d_h_mm`, `log10_pe_wall`), and gates multi-slice
TopoBridge descriptors (`tb_stack_grad_mean`, `tb_stack_trans_ratio_mean`)
strictly to 3D `navier_stokes_cht` velocity fields under matched regularized
Ridge regression and strict leave-one-family-out splits.

`tb_stack_theta_std_mean` is excluded from cross-family ranking because it
aliases zero-transverse straight channels with unidirectional serpentine bends
on Darcy/surrogate velocity fields.

CLAIM TIER: IMPLEMENTED.
NOT_PROVEN:
  - Darcy-Weisbach or surrogate-field results do NOT validate 3D Navier-Stokes CHT.
  - Bridge descriptors are NOT vortex charges or winding numbers.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

PRIMARY_FEATURES: tuple[str, ...] = ("wetted_area_cm2", "porosity", "log10_r_h")
WETTED_AREA_ONLY_FEATURES: tuple[str, ...] = ("wetted_area_cm2",)
BASELINE_3F_PLUS_D_H_FEATURES: tuple[str, ...] = (*PRIMARY_FEATURES, "log10_d_h_mm")
BASELINE_3F_PLUS_PE_WALL_FEATURES: tuple[str, ...] = (
    *PRIMARY_FEATURES,
    "log10_pe_wall",
)
WITHIN_FAMILY_FEATURE_PRESETS: dict[str, tuple[str, ...]] = {
    "baseline_3f": PRIMARY_FEATURES,
    "baseline_3f_plus_log10_d_h_mm": BASELINE_3F_PLUS_D_H_FEATURES,
    "baseline_3f_plus_log10_pe_wall": BASELINE_3F_PLUS_PE_WALL_FEATURES,
}
_PRESET_ALIASES: dict[str, str] = {
    "baseline_3f": "baseline_3f",
    "primary_physical": "baseline_3f",
    "baseline_3f_plus_log10_d_h_mm": "baseline_3f_plus_log10_d_h_mm",
    "baseline_3f+log10_d_h_mm": "baseline_3f_plus_log10_d_h_mm",
    "log10_d_h_mm": "baseline_3f_plus_log10_d_h_mm",
    "baseline_3f_plus_log10_pe_wall": "baseline_3f_plus_log10_pe_wall",
    "baseline_3f+log10_pe_wall": "baseline_3f_plus_log10_pe_wall",
    "log10_pe_wall": "baseline_3f_plus_log10_pe_wall",
}

ALIASING_FLOW_ANGLE_FEATURE = "tb_stack_theta_std_mean"
TOPOBRIDGE_STACK_FEATURES: tuple[str, ...] = (
    "tb_stack_grad_mean",
    "tb_stack_trans_ratio_mean",
)
COMBINED_FEATURES: tuple[str, ...] = PRIMARY_FEATURES + TOPOBRIDGE_STACK_FEATURES

REQUIRED_SOLVER_FIDELITY = "navier_stokes_cht"
TPMS_SNR_THRESHOLD = 1.0
_REGRESSION_TOLERANCE_K = 1e-12
_DEFAULT_TPMS_FAMILY_TOKENS = ("diamond", "gyroid", "primitive", "tpms")


def resolve_feature_preset(preset: str) -> tuple[str, tuple[str, ...]]:
    """Resolve a within-family physical feature preset to `(canonical_name, features)`.

    Preserves `PRIMARY_FEATURES` (`baseline_3f`) unchanged as the 3-feature baseline.
    """
    if not isinstance(preset, str):
        raise ValueError(
            f"Unknown feature preset {preset!r}. Expected one of: "
            f"{sorted(WITHIN_FAMILY_FEATURE_PRESETS.keys())}"
        )
    key = preset.strip().lower()
    canonical = _PRESET_ALIASES.get(key)
    if canonical is None:
        raise ValueError(
            f"Unknown feature preset {preset!r}. Expected one of: "
            f"{sorted(WITHIN_FAMILY_FEATURE_PRESETS.keys())}"
        )
    return canonical, WITHIN_FAMILY_FEATURE_PRESETS[canonical]


def should_encode_topobridge_stack(solver_fidelity: str | None) -> bool:
    """Return True iff `solver_fidelity` is strictly `'navier_stokes_cht'`.

    Skips multi-slice TopoBridge stack encoding overhead on Darcy/surrogate runs.
    """
    return isinstance(solver_fidelity, str) and (
        solver_fidelity == REQUIRED_SOLVER_FIDELITY
    )


def check_theta_std_diagnostic_warnings(
    requested_features: Sequence[str],
    *,
    solver_fidelity: str | None = None,
    emit_warning: bool = True,
) -> list[str]:
    """Return (and optionally emit) warnings if `tb_stack_theta_std_mean` is requested
    on Darcy or surrogate velocity fields.
    """
    if ALIASING_FLOW_ANGLE_FEATURE not in requested_features:
        return []
    if should_encode_topobridge_stack(solver_fidelity):
        return []
    fidelity_label = solver_fidelity if solver_fidelity is not None else "unspecified"
    msg = (
        f"Diagnostic warning: '{ALIASING_FLOW_ANGLE_FEATURE}' was requested with "
        f"solver_fidelity='{fidelity_label}'. On Darcy or surrogate velocity fields, "
        f"'{ALIASING_FLOW_ANGLE_FEATURE}' aliases zero-transverse straight channels "
        "with unidirectional serpentine bends and degrades cross-family ranking. "
        f"Use 'baseline_3f' ({list(PRIMARY_FEATURES)}) on Darcy benchmarks and "
        f"reserve flow-angle descriptors for '{REQUIRED_SOLVER_FIDELITY}' velocity "
        "fields."
    )
    if emit_warning:
        warnings.warn(msg, UserWarning, stacklevel=3)
    return [msg]


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """Compute 1-based average ranks with exact tie handling."""
    n = len(values)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    if n == 1:
        return np.array([1.0], dtype=np.float64)

    order = np.argsort(values, kind="mergesort")
    sorted_vals = values[order]
    ranks = np.empty(n, dtype=np.float64)

    diffs = sorted_vals[1:] != sorted_vals[:-1]
    if np.all(diffs):
        ranks[order] = np.arange(1.0, n + 1.0, dtype=np.float64)
        return ranks

    change_idx = np.flatnonzero(diffs) + 1
    starts = np.empty(len(change_idx) + 1, dtype=np.intp)
    starts[0] = 0
    starts[1:] = change_idx

    ends = np.empty_like(starts)
    ends[:-1] = change_idx
    ends[-1] = n

    counts = ends - starts
    avg_ranks = 0.5 * (starts + (ends - 1)) + 1.0
    ranks[order] = np.repeat(avg_ranks, counts)
    return ranks


def _spearman_rho_from_ranks(rx: np.ndarray, ry: np.ndarray) -> float:
    """Compute Spearman rank correlation from precomputed rank arrays."""
    rx_c = rx - rx.mean()
    ry_c = ry - ry.mean()
    denom = float(np.sqrt(np.sum(rx_c**2) * np.sum(ry_c**2)))
    if denom == 0.0:
        return 0.0
    return float(np.sum(rx_c * ry_c) / denom)


def spearman_rho(x: Sequence[float], y: Sequence[float]) -> float:
    """Compute Spearman rank correlation between two equal-length sequences."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if x_arr.shape != y_arr.shape or x_arr.ndim != 1:
        raise ValueError("spearman_rho requires two 1D sequences of equal length.")
    if len(x_arr) < 2:
        return 0.0

    return _spearman_rho_from_ranks(_average_ranks(x_arr), _average_ranks(y_arr))


def fit_predict_ridge(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    alpha: float = 1.0,
) -> np.ndarray:
    """Fit standardized Ridge regression on train fold only and predict on test fold."""
    if alpha < 0.0:
        raise ValueError(f"Regularization alpha must be >= 0.0, got {alpha}")

    X_tr = np.asarray(X_train, dtype=np.float64)
    y_tr = np.asarray(y_train, dtype=np.float64)
    X_te = np.asarray(X_test, dtype=np.float64)

    mu = X_tr.mean(axis=0)
    sd = X_tr.std(axis=0)
    sd_safe = np.where(sd > 0.0, sd, 1.0)

    Z_tr = (X_tr - mu) / sd_safe
    Z_te = (X_te - mu) / sd_safe

    y_mean = float(y_tr.mean())
    y_c = y_tr - y_mean

    n_features = Z_tr.shape[1]
    gram = Z_tr.T @ Z_tr + float(alpha) * np.eye(n_features, dtype=np.float64)
    rhs = Z_tr.T @ y_c
    try:
        weights = np.linalg.solve(gram, rhs)
    except np.linalg.LinAlgError:
        weights = np.linalg.lstsq(gram, rhs, rcond=None)[0]

    return y_mean + Z_te @ weights


def _extract_feature_matrix(
    candidates: Sequence[dict[str, Any]],
    feature_names: Sequence[str],
) -> np.ndarray:
    rows = []
    for idx, cand in enumerate(candidates):
        row = []
        for feat in feature_names:
            if feat not in cand or cand[feat] is None:
                raise ValueError(
                    f"Candidate index {idx} ({cand.get('candidate_id', 'unknown')}) "
                    f"missing required feature '{feat}'."
                )
            val = float(cand[feat])
            if not math.isfinite(val):
                raise ValueError(
                    f"Candidate index {idx} ({cand.get('candidate_id', 'unknown')}) "
                    f"has non-finite value for '{feat}': {val}"
                )
            row.append(val)
        rows.append(row)
    return np.asarray(rows, dtype=np.float64)


def has_all_features(
    candidates: Sequence[dict[str, Any]],
    feature_names: Sequence[str],
) -> bool:
    """Return True iff all candidates have finite non-None values for feature_names."""
    if not candidates:
        return False
    for cand in candidates:
        for feat in feature_names:
            val = cand.get(feat)
            if val is None:
                return False
            try:
                if not math.isfinite(float(val)):
                    return False
            except (TypeError, ValueError):
                return False
    return True


@dataclass(frozen=True)
class _PreparedLOFODataset:
    """Precomputed arrays extracted in a single pass over candidate dictionaries."""

    families: list[str]
    unique_families: list[str]
    family_indices: dict[str, np.ndarray]
    cand_ids: list[str]
    y: np.ndarray
    y_list: list[float]
    y_ranks: np.ndarray
    X_required: np.ndarray
    X_optional: np.ndarray | None


def _deterministic_argmin(
    values: np.ndarray,
    cand_ids: Sequence[str],
    indices: np.ndarray | None = None,
) -> int:
    """Return local index of minimum value, tie-breaking by smallest candidate_id."""
    min_val = np.min(values)
    tied = np.flatnonzero(values == min_val)
    if len(tied) == 1:
        return int(tied[0])
    if len(tied) == 0:
        if indices is None:
            return min(
                range(len(values)),
                key=lambda k: (float(values[k]), cand_ids[k]),
            )
        return min(
            range(len(values)),
            key=lambda k: (float(values[k]), cand_ids[int(indices[k])]),
        )
    if indices is None:
        return int(min(tied, key=lambda k: cand_ids[int(k)]))
    return int(min(tied, key=lambda k: cand_ids[int(indices[int(k)])]))


def _prepare_lofo_dataset(
    candidates: Sequence[dict[str, Any]],
    required_feature_names: Sequence[str],
    *,
    optional_feature_names: Sequence[str] | None = None,
    target_key: str = "hotspot_temp_k",
    family_key: str = "family",
    id_key: str = "candidate_id",
    alpha: float = 1.0,
) -> _PreparedLOFODataset:
    """Validate and extract candidate arrays in a single pass."""
    if alpha < 0.0:
        raise ValueError(f"Regularization alpha must be >= 0.0, got {alpha}")
    if not candidates:
        raise ValueError("candidates must be non-empty.")

    req_names = tuple(required_feature_names)
    opt_names = tuple(optional_feature_names) if optional_feature_names else ()
    has_opt = len(opt_names) > 0

    families: list[str] = []
    family_to_indices: dict[str, list[int]] = {}
    cand_ids: list[str] = []
    y_list: list[float] = []
    req_rows: list[list[float]] = []
    opt_rows: list[list[float]] = []

    for idx, cand in enumerate(candidates):
        fam = str(cand[family_key])
        families.append(fam)
        if fam in family_to_indices:
            family_to_indices[fam].append(idx)
        else:
            family_to_indices[fam] = [idx]

        req_row: list[float] = []
        for feat in req_names:
            raw = cand.get(feat)
            if raw is None:
                raise ValueError(
                    f"Candidate index {idx} ({cand.get('candidate_id', 'unknown')}) "
                    f"missing required feature '{feat}'."
                )
            val = float(raw)
            if not math.isfinite(val):
                raise ValueError(
                    f"Candidate index {idx} ({cand.get('candidate_id', 'unknown')}) "
                    f"has non-finite value for '{feat}': {val}"
                )
            req_row.append(val)
        req_rows.append(req_row)

        if has_opt:
            opt_row: list[float] = []
            for feat in opt_names:
                raw = cand.get(feat)
                if raw is None:
                    has_opt = False
                    opt_rows.clear()
                    break
                try:
                    val = float(raw)
                except (TypeError, ValueError):
                    has_opt = False
                    opt_rows.clear()
                    break
                if not math.isfinite(val):
                    has_opt = False
                    opt_rows.clear()
                    break
                opt_row.append(val)
            if has_opt:
                opt_rows.append(opt_row)

        y_list.append(float(cand[target_key]))
        cand_ids.append(str(cand.get(id_key, f"cand_{idx}")))

    unique_families = sorted(family_to_indices)
    if len(unique_families) < 2:
        raise ValueError(
            f"Strict LOFO evaluation requires at least 2 distinct families, "
            f"got {len(unique_families)}: {unique_families}"
        )

    family_indices = {
        fam: np.asarray(family_to_indices[fam], dtype=np.intp)
        for fam in unique_families
    }
    y = np.asarray(y_list, dtype=np.float64)
    X_required = np.asarray(req_rows, dtype=np.float64)
    X_optional = np.asarray(opt_rows, dtype=np.float64) if has_opt else None
    y_ranks = _average_ranks(y)

    return _PreparedLOFODataset(
        families=families,
        unique_families=unique_families,
        family_indices=family_indices,
        cand_ids=cand_ids,
        y=y,
        y_list=y_list,
        y_ranks=y_ranks,
        X_required=X_required,
        X_optional=X_optional,
    )


def _evaluate_lofo_precomputed(
    prepared: _PreparedLOFODataset,
    X: np.ndarray,
    feature_names: Sequence[str],
    *,
    alpha: float = 1.0,
    solver_fidelity: str | None = None,
) -> dict[str, Any]:
    """Evaluate a precomputed feature matrix under strict LOFO Ridge regression."""
    diagnostic_warnings = check_theta_std_diagnostic_warnings(
        feature_names,
        solver_fidelity=solver_fidelity,
        emit_warning=True,
    )
    families = prepared.families
    unique_families = prepared.unique_families
    family_indices = prepared.family_indices
    cand_ids = prepared.cand_ids
    y = prepared.y

    n_total, n_features = X.shape
    alpha_f = float(alpha)

    # Globally center X and y once before forming sufficient statistics to avoid
    # catastrophic cancellation when features have large constant offsets.
    x_global_mean = X.mean(axis=0)
    y_global_mean = float(y.mean())
    Xc = X - x_global_mean
    yc = y - y_global_mean

    sum_X = Xc.sum(axis=0)
    sum_XX = Xc.T @ Xc
    sum_y = float(yc.sum())
    sum_Xy = Xc.T @ yc

    scale_ref = np.maximum(np.diag(sum_XX) / n_total, 1.0)
    eye_d = np.eye(n_features, dtype=np.float64)

    y_pred = np.empty_like(y)
    per_family_regret: dict[str, dict[str, Any]] = {}

    for held_out in unique_families:
        test_indices = family_indices[held_out]
        n_te = len(test_indices)
        n_train = n_total - n_te

        X_te_c = Xc[test_indices]
        y_te_c = yc[test_indices]

        sum_X_te = X_te_c.sum(axis=0)
        sum_y_te = float(y_te_c.sum())
        sum_X_tr = sum_X - sum_X_te
        sum_y_tr = sum_y - sum_y_te

        mu_tr_c = sum_X_tr / n_train
        y_mean_tr_c = sum_y_tr / n_train
        y_mean_tr = y_global_mean + y_mean_tr_c

        cxx = (sum_XX - X_te_c.T @ X_te_c) - np.outer(sum_X_tr, mu_tr_c)
        cxy = (sum_Xy - X_te_c.T @ y_te_c) - sum_X_tr * y_mean_tr_c

        var_tr = np.maximum(np.diag(cxx) / n_train, 0.0)
        var_tr = np.where(var_tr <= 1e-12 * scale_ref, 0.0, var_tr)
        sd = np.sqrt(var_tr)
        sd_safe = np.where(sd > 0.0, sd, 1.0)
        inv_sd = np.where(sd > 0.0, 1.0 / sd_safe, 0.0)

        gram = (inv_sd[:, None] * cxx * inv_sd[None, :]) + alpha_f * eye_d
        rhs = inv_sd * cxy

        if alpha_f == 0.0:
            weights = np.linalg.lstsq(gram, rhs, rcond=None)[0]
        else:
            try:
                weights = np.linalg.solve(gram, rhs)
            except np.linalg.LinAlgError:
                weights = np.linalg.lstsq(gram, rhs, rcond=None)[0]

        Z_te = (X_te_c - mu_tr_c) / sd_safe
        preds = y_mean_tr + Z_te @ weights
        y_pred[test_indices] = preds

        # Deterministic argmin: tie-break by candidate_id
        best_pred_local = _deterministic_argmin(preds, cand_ids, test_indices)
        selected_idx = int(test_indices[best_pred_local])
        best_actual_temp = float(np.min(y[test_indices]))
        selected_actual_temp = float(y[selected_idx])
        regret_k = max(0.0, selected_actual_temp - best_actual_temp)

        per_family_regret[held_out] = {
            "n_candidates": n_te,
            "selected_candidate_id": cand_ids[selected_idx],
            "selected_predicted_temp_k": float(preds[best_pred_local]),
            "selected_actual_temp_k": selected_actual_temp,
            "best_actual_temp_k": best_actual_temp,
            "regret_k": float(regret_k),
        }

    abs_errors = np.abs(y - y_pred)
    lofo_mae = float(np.mean(abs_errors))
    lofo_rho = _spearman_rho_from_ranks(prepared.y_ranks, _average_ranks(y_pred))
    mean_family_regret_k = float(
        np.mean([v["regret_k"] for v in per_family_regret.values()])
    )

    global_selected_idx = _deterministic_argmin(y_pred, cand_ids)
    global_best_actual_temp = float(np.min(y))
    global_top1_regret_k = max(
        0.0, float(y[global_selected_idx]) - global_best_actual_temp
    )

    predictions = [
        {
            "candidate_id": cid,
            "family": fam,
            "actual_temp_k": actual,
            "predicted_temp_k": pred,
            "abs_error_k": err,
        }
        for cid, fam, actual, pred, err in zip(
            cand_ids,
            families,
            prepared.y_list,
            y_pred.tolist(),
            abs_errors.tolist(),
            strict=True,
        )
    ]

    return {
        "features": list(feature_names),
        "regularization_alpha": float(alpha),
        "n_candidates": n_total,
        "n_families": len(unique_families),
        "lofo_mae_k": lofo_mae,
        "lofo_spearman_rho": lofo_rho,
        "w_mean_family_regret_k": mean_family_regret_k,
        "global_top1_selected_id": cand_ids[global_selected_idx],
        "global_top1_actual_temp_k": float(y[global_selected_idx]),
        "global_best_actual_temp_k": global_best_actual_temp,
        "global_top1_regret_k": float(global_top1_regret_k),
        "per_family_regret": per_family_regret,
        "predictions": predictions,
        "diagnostic_warnings": diagnostic_warnings,
    }


def evaluate_lofo_model(
    candidates: Sequence[dict[str, Any]],
    feature_names: Sequence[str],
    *,
    target_key: str = "hotspot_temp_k",
    family_key: str = "family",
    id_key: str = "candidate_id",
    alpha: float = 1.0,
    solver_fidelity: str | None = None,
) -> dict[str, Any]:
    """Evaluate a feature set under strict Leave-One-Family-Out Ridge regression.

    Lower `target_key` (hotspot temperature in K) is better.
    """
    prepared = _prepare_lofo_dataset(
        candidates,
        feature_names,
        target_key=target_key,
        family_key=family_key,
        id_key=id_key,
        alpha=alpha,
    )
    return _evaluate_lofo_precomputed(
        prepared,
        prepared.X_required,
        feature_names,
        alpha=alpha,
        solver_fidelity=solver_fidelity,
    )


def compute_tpms_slice_snr(
    candidates: Sequence[dict[str, Any]],
    *,
    family_key: str = "family",
    tpms_family_tokens: Sequence[str] = _DEFAULT_TPMS_FAMILY_TOKENS,
) -> dict[str, Any] | None:
    """Compute TPMS slice-to-slice SNR from per-candidate slice_metrics if available.

    SNR for a metric = std(candidate_means) / rms(candidate_slice_stds).
    Returns None if fewer than 2 TPMS candidates provide per-slice metrics.
    """
    tpms_theta_means: list[float] = []
    tpms_theta_stds: list[float] = []
    tpms_grad_means: list[float] = []
    tpms_grad_stds: list[float] = []

    for cand in candidates:
        fam = str(cand.get(family_key, "")).lower()
        is_tpms = bool(cand.get("is_tpms", False)) or any(
            tok in fam for tok in tpms_family_tokens
        )
        if not is_tpms:
            continue
        slices = cand.get("slice_metrics")
        if not slices or len(slices) < 2:
            continue
        t_vals = [float(s["theta_std"]) for s in slices if "theta_std" in s]
        g_vals = [float(s["grad_mean"]) for s in slices if "grad_mean" in s]
        if len(t_vals) < 2 or len(g_vals) < 2:
            continue
        tpms_theta_means.append(float(np.mean(t_vals)))
        tpms_theta_stds.append(float(np.std(t_vals)))
        tpms_grad_means.append(float(np.mean(g_vals)))
        tpms_grad_stds.append(float(np.std(g_vals)))

    if len(tpms_theta_means) < 2:
        return None

    def _snr(means: list[float], stds: list[float]) -> float:
        signal = float(np.std(means))
        noise = float(np.sqrt(np.mean(np.square(stds))))
        if noise == 0.0:
            return float("inf") if signal > 0.0 else 0.0
        return signal / noise

    theta_snr = _snr(tpms_theta_means, tpms_theta_stds)
    grad_snr = _snr(tpms_grad_means, tpms_grad_stds)
    return {
        "tpms_candidates_evaluated": len(tpms_theta_means),
        "theta_std_snr": float(theta_snr),
        "grad_mean_snr": float(grad_snr),
        "min_snr": float(min(theta_snr, grad_snr)),
    }


def _compute_worst_family_regression(
    without_report: dict[str, Any],
    with_report: dict[str, Any],
) -> tuple[float, dict[str, float]]:
    """Compute per-family regret delta (without - with) and worst regression (K)."""
    per_family_delta: dict[str, float] = {}
    worst_regression = 0.0
    for fam, without_info in without_report["per_family_regret"].items():
        with_info = with_report["per_family_regret"][fam]
        reg_without = float(without_info["regret_k"])
        reg_with = float(with_info["regret_k"])
        delta = reg_without - reg_with  # positive = improvement
        per_family_delta[fam] = delta
        regression = max(0.0, reg_with - reg_without)
        if regression > worst_regression:
            worst_regression = regression
    return float(worst_regression), per_family_delta


def _build_promotion_verdict(
    *,
    solver_fidelity: str,
    fidelity_ok: bool,
    snr_ok: bool,
    tpms_slice_snr: dict[str, Any] | None,
    multi_slice_features_available: bool,
    w_gain_vs_3f: float | None = None,
    w_gain_vs_area: float | None = None,
    rho_delta_vs_3f: float | None = None,
    worst_reg_vs_3f: float | None = None,
    worst_reg_vs_area: float | None = None,
    family_delta_vs_3f: dict[str, float] | None = None,
    family_delta_vs_area: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Assemble the 8-key checks dictionary and 18-key promotion gate verdict."""
    checks = {
        "solver_fidelity_is_navier_stokes_cht": fidelity_ok,
        "multi_slice_features_available": multi_slice_features_available,
        "w_gain_vs_baseline_3f_positive": (
            w_gain_vs_3f is not None and w_gain_vs_3f > 0.0
        ),
        "w_gain_vs_wetted_area_positive": (
            w_gain_vs_area is not None and w_gain_vs_area > 0.0
        ),
        "spearman_rho_improved_vs_baseline_3f": (
            rho_delta_vs_3f is not None and rho_delta_vs_3f > 0.0
        ),
        "zero_worst_family_regression_vs_baseline_3f": (
            worst_reg_vs_3f is not None and worst_reg_vs_3f <= _REGRESSION_TOLERANCE_K
        ),
        "zero_worst_family_regression_vs_wetted_area": (
            worst_reg_vs_area is not None
            and worst_reg_vs_area <= _REGRESSION_TOLERANCE_K
        ),
        "tpms_slice_snr_exceeds_1": snr_ok,
    }

    if not multi_slice_features_available:
        failed_reasons = [
            (
                f"Solver fidelity '{solver_fidelity}' does not satisfy required "
                f"'{REQUIRED_SOLVER_FIDELITY}' promotion gate."
                if name == "solver_fidelity_is_navier_stokes_cht"
                else f"Check '{name}' failed."
            )
            for name, passed in checks.items()
            if not passed
        ]
    else:
        failed_reasons = []
        if not checks["solver_fidelity_is_navier_stokes_cht"]:
            failed_reasons.append(
                f"Solver fidelity '{solver_fidelity}' does not satisfy required "
                f"'{REQUIRED_SOLVER_FIDELITY}' promotion gate."
            )
        if not checks["w_gain_vs_baseline_3f_positive"]:
            failed_reasons.append(
                "W(without) - W(with) vs 3-feature baseline must be > 0.0 K, "
                f"got {w_gain_vs_3f:.6f} K."
            )
        if not checks["w_gain_vs_wetted_area_positive"]:
            failed_reasons.append(
                "W(without) - W(with) vs wetted_area_cm2 alone must be > 0.0 K, "
                f"got {w_gain_vs_area:.6f} K."
            )
        if not checks["spearman_rho_improved_vs_baseline_3f"]:
            failed_reasons.append(
                "LOFO Spearman rho must improve over 3-feature baseline, "
                f"got delta {rho_delta_vs_3f:.6f}."
            )
        if not checks["zero_worst_family_regression_vs_baseline_3f"]:
            failed_reasons.append(
                "Worst-family regression vs 3-feature baseline must be 0.0 K, "
                f"got {worst_reg_vs_3f:.6f} K."
            )
        if not checks["zero_worst_family_regression_vs_wetted_area"]:
            failed_reasons.append(
                "Worst-family regression vs wetted_area_cm2 alone must be 0.0 K, "
                f"got {worst_reg_vs_area:.6f} K."
            )
        if not checks["tpms_slice_snr_exceeds_1"]:
            snr_theta = (
                tpms_slice_snr.get("theta_std_snr")
                if tpms_slice_snr is not None
                else None
            )
            snr_grad = (
                tpms_slice_snr.get("grad_mean_snr")
                if tpms_slice_snr is not None
                else None
            )
            failed_reasons.append(
                f"TPMS slice-to-slice SNR must exceed {TPMS_SNR_THRESHOLD} for both "
                f"theta_std and grad_mean "
                f"(got theta_std_snr={snr_theta}, grad_mean_snr={snr_grad}); "
                "angle descriptors remain disabled for TPMS ranking."
            )

    gate_passed = bool(fidelity_ok and snr_ok and all(checks.values()))
    secondary_ranking_enabled = bool(gate_passed and fidelity_ok and snr_ok)
    promotion_status = "PROMOTION_ALLOWED" if gate_passed else "PROMOTION_BLOCKED"
    return {
        "schema_version": "1.0.0",
        "verdict": "PASS" if gate_passed else "FAIL",
        "promotion_status": promotion_status,
        "gate_passed": gate_passed,
        "secondary_ranking_enabled": secondary_ranking_enabled,
        "tpms_angle_descriptors_enabled": bool(gate_passed and snr_ok),
        "solver_fidelity": solver_fidelity,
        "required_solver_fidelity": REQUIRED_SOLVER_FIDELITY,
        "w_without_minus_with_vs_baseline_3f_k": w_gain_vs_3f,
        "w_without_minus_with_vs_wetted_area_k": w_gain_vs_area,
        "spearman_rho_delta_vs_baseline_3f": rho_delta_vs_3f,
        "worst_family_regression_vs_baseline_3f_k": worst_reg_vs_3f,
        "worst_family_regression_vs_wetted_area_k": worst_reg_vs_area,
        "per_family_delta_vs_baseline_3f_k": (
            {} if family_delta_vs_3f is None else family_delta_vs_3f
        ),
        "per_family_delta_vs_wetted_area_k": (
            {} if family_delta_vs_area is None else family_delta_vs_area
        ),
        "tpms_slice_snr": tpms_slice_snr,
        "checks": checks,
        "failed_reasons": failed_reasons,
    }


def evaluate_promotion_gate(
    *,
    solver_fidelity: str,
    wetted_area_report: dict[str, Any],
    baseline_3f_report: dict[str, Any],
    combined_report: dict[str, Any] | None,
    tpms_slice_snr: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate the machine-readable Navier-Stokes CHT promotion gate.

    All checks must pass to enable multi-slice TopoBridge as a secondary ranker:
      1. solver_fidelity == "navier_stokes_cht" (surrogate fields never pass)
      2. multi-slice TopoBridge benchmark report is present
      3. W(baseline_3f) - W(baseline_3f + tb_stack) > 0.0
      4. W(wetted_area_only) - W(baseline_3f + tb_stack) > 0.0
      5. LOFO Spearman rho improves over baseline_3f
      6. 0.0 K worst-family regression vs baseline_3f
      7. 0.0 K worst-family regression vs wetted_area_only
      8. TPMS slice-to-slice SNR > 1.0 after axial averaging
    """
    fidelity_ok = should_encode_topobridge_stack(solver_fidelity)

    snr_theta = None
    snr_grad = None
    snr_ok = False
    if tpms_slice_snr is not None:
        snr_theta = tpms_slice_snr.get("theta_std_snr")
        snr_grad = tpms_slice_snr.get("grad_mean_snr")
        if snr_theta is not None and snr_grad is not None:
            theta_val = float(snr_theta)
            grad_val = float(snr_grad)
            snr_ok = (
                not math.isnan(theta_val)
                and not math.isnan(grad_val)
                and theta_val > TPMS_SNR_THRESHOLD
                and grad_val > TPMS_SNR_THRESHOLD
            )

    if combined_report is None:
        return _build_promotion_verdict(
            solver_fidelity=solver_fidelity,
            fidelity_ok=fidelity_ok,
            snr_ok=snr_ok,
            tpms_slice_snr=tpms_slice_snr,
            multi_slice_features_available=False,
        )

    w_gain_vs_3f = float(
        baseline_3f_report["w_mean_family_regret_k"]
        - combined_report["w_mean_family_regret_k"]
    )
    w_gain_vs_area = float(
        wetted_area_report["w_mean_family_regret_k"]
        - combined_report["w_mean_family_regret_k"]
    )
    rho_delta_vs_3f = float(
        combined_report["lofo_spearman_rho"] - baseline_3f_report["lofo_spearman_rho"]
    )
    worst_reg_vs_3f, family_delta_vs_3f = _compute_worst_family_regression(
        baseline_3f_report, combined_report
    )
    worst_reg_vs_area, family_delta_vs_area = _compute_worst_family_regression(
        wetted_area_report, combined_report
    )

    return _build_promotion_verdict(
        solver_fidelity=solver_fidelity,
        fidelity_ok=fidelity_ok,
        snr_ok=snr_ok,
        tpms_slice_snr=tpms_slice_snr,
        multi_slice_features_available=True,
        w_gain_vs_3f=w_gain_vs_3f,
        w_gain_vs_area=w_gain_vs_area,
        rho_delta_vs_3f=rho_delta_vs_3f,
        worst_reg_vs_3f=worst_reg_vs_3f,
        worst_reg_vs_area=worst_reg_vs_area,
        family_delta_vs_3f=family_delta_vs_3f,
        family_delta_vs_area=family_delta_vs_area,
    )


def run_lofo_benchmark(
    candidates: Sequence[dict[str, Any]],
    *,
    solver_fidelity: str = "surrogate",
    alpha: float = 1.0,
    target_key: str = "hotspot_temp_k",
    family_key: str = "family",
    id_key: str = "candidate_id",
    tpms_slice_snr: dict[str, Any] | None = None,
    include_standalone_diagnostic: bool = False,
    within_family_presets: Sequence[str] | None = None,
    requested_features: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Run the full LOFO benchmark harness and emit a machine-readable gate verdict.

    Uses `baseline_3f` (`wetted_area_cm2`, `porosity`, `log10_r_h`) as the default
    cross-family selector across Darcy benchmarks, with zero dependency on
    TopoBridge slice outputs. Optional within-family Darcy presets
    (`baseline_3f_plus_log10_d_h_mm`, `baseline_3f_plus_log10_pe_wall`) can be
    evaluated without altering `PRIMARY_FEATURES`.
    """
    diagnostic_warnings: list[str] = []
    if requested_features is not None:
        diagnostic_warnings.extend(
            check_theta_std_diagnostic_warnings(
                requested_features,
                solver_fidelity=solver_fidelity,
                emit_warning=True,
            )
        )
    elif not should_encode_topobridge_stack(solver_fidelity) and any(
        ALIASING_FLOW_ANGLE_FEATURE in c for c in candidates
    ):
        diagnostic_warnings.append(
            f"Diagnostic warning: '{ALIASING_FLOW_ANGLE_FEATURE}' is present in "
            f"candidates under solver_fidelity='{solver_fidelity}' and is excluded "
            f"from cross-family ranking (COMBINED_FEATURES={list(COMBINED_FEATURES)}) "
            "due to straight-channel/serpentine flow-angle aliasing."
        )

    prepared = _prepare_lofo_dataset(
        candidates,
        PRIMARY_FEATURES,
        optional_feature_names=TOPOBRIDGE_STACK_FEATURES,
        target_key=target_key,
        family_key=family_key,
        id_key=id_key,
        alpha=alpha,
    )

    wetted_area_report = _evaluate_lofo_precomputed(
        prepared,
        prepared.X_required[:, :1],
        WETTED_AREA_ONLY_FEATURES,
        alpha=alpha,
        solver_fidelity=solver_fidelity,
    )
    baseline_3f_report = _evaluate_lofo_precomputed(
        prepared,
        prepared.X_required,
        PRIMARY_FEATURES,
        alpha=alpha,
        solver_fidelity=solver_fidelity,
    )

    within_family_reports: dict[str, dict[str, Any]] = {}
    if within_family_presets is not None:
        presets_to_run = [resolve_feature_preset(p) for p in within_family_presets]
    else:
        presets_to_run = [
            (name, feats)
            for name, feats in WITHIN_FAMILY_FEATURE_PRESETS.items()
            if name != "baseline_3f" and has_all_features(candidates, feats)
        ]

    for preset_name, preset_features in presets_to_run:
        if preset_name == "baseline_3f":
            preset_report = dict(baseline_3f_report)
        else:
            preset_report = evaluate_lofo_model(
                candidates,
                preset_features,
                target_key=target_key,
                family_key=family_key,
                id_key=id_key,
                alpha=alpha,
                solver_fidelity=solver_fidelity,
            )
        worst_reg, per_family_delta = _compute_worst_family_regression(
            baseline_3f_report, preset_report
        )
        preset_report["preset_name"] = preset_name
        preset_report["worst_family_regression_vs_baseline_3f_k"] = worst_reg
        preset_report["per_family_delta_vs_baseline_3f_k"] = per_family_delta
        preset_report["lofo_mae_delta_vs_baseline_3f_k"] = float(
            preset_report["lofo_mae_k"] - baseline_3f_report["lofo_mae_k"]
        )
        within_family_reports[preset_name] = preset_report

    combined_report: dict[str, Any] | None = None
    standalone_diagnostic: dict[str, Any] | None = None
    if prepared.X_optional is not None:
        X_combined = np.hstack((prepared.X_required, prepared.X_optional))
        combined_report = _evaluate_lofo_precomputed(
            prepared,
            X_combined,
            COMBINED_FEATURES,
            alpha=alpha,
            solver_fidelity=solver_fidelity,
        )
        if include_standalone_diagnostic:
            standalone_diagnostic = _evaluate_lofo_precomputed(
                prepared,
                prepared.X_optional,
                TOPOBRIDGE_STACK_FEATURES,
                alpha=alpha,
                solver_fidelity=solver_fidelity,
            )
            standalone_diagnostic["blocked_for_selection"] = True
            standalone_diagnostic["NOTE"] = (
                "Diagnostic only. Standalone TopoBridge ranking is blocked in "
                "all automated candidate selection workflows."
            )

    resolved_snr = (
        tpms_slice_snr
        if tpms_slice_snr is not None
        else compute_tpms_slice_snr(candidates, family_key=family_key)
    )

    gate_verdict = evaluate_promotion_gate(
        solver_fidelity=solver_fidelity,
        wetted_area_report=wetted_area_report,
        baseline_3f_report=baseline_3f_report,
        combined_report=combined_report,
        tpms_slice_snr=resolved_snr,
    )

    raw_wetted_area_rho = _spearman_rho_from_ranks(
        _average_ranks(prepared.X_required[:, 0]),
        prepared.y_ranks,
    )

    return {
        "schema_version": "1.0.0",
        "benchmark_schema_id": "topobridge_lofo_promotion_benchmark",
        "solver_fidelity": solver_fidelity,
        "default_selector": "baseline_3f",
        "default_features": list(PRIMARY_FEATURES),
        "topobridge_stack_encoding_skipped": not should_encode_topobridge_stack(
            solver_fidelity
        ),
        "regularization_alpha": float(alpha),
        "n_candidates": len(candidates),
        "raw_wetted_area_spearman_rho": raw_wetted_area_rho,
        "models": {
            "wetted_area_only": wetted_area_report,
            "baseline_3f": baseline_3f_report,
            "baseline_3f_plus_tb_stack": combined_report,
            "standalone_topobridge_diagnostic": standalone_diagnostic,
        },
        "within_family_presets": within_family_reports,
        "diagnostic_warnings": diagnostic_warnings,
        "gate_verdict": gate_verdict,
        "claim_tier": "IMPLEMENTED",
        "NOT_PROVEN": [
            (
                "Darcy-Weisbach or surrogate-field benchmark results do not "
                "validate 3D Navier-Stokes CHT performance"
            ),
            (
                "Bridge descriptors are not vortex charges, winding numbers, "
                "or TopoStream tokens"
            ),
            "Hardware or bench thermal performance is not claimed",
        ],
    }
