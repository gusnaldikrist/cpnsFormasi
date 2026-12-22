"""Deterministic pure-NumPy Residual Gradient Boosted Trees allocation model (allocation/4.0.0).

Fits a two-stage hurdle residual GBDT model with zero extra dependencies and
plain JSON tree serialization (no pickle blobs, completely auditable):
- Stage 1: Binary logistic GBDT predicting P(N_f > 0 | X_f).
- Stage 2: Log-linear conditional multinomial base + bounded GBDT residual
           fitted on positive formations (N_f > 0). The log-linear base
           preserves linear ``log_quota`` extrapolation on high-quota agencies
           (e.g. Kemenkum) while the shallow GBDT trees capture non-linear
           feature interactions.

Combined unnormalized weight:
    w_f = P(N_f > 0 | X_f) * exp(eta_linear(X_f) + clip(f_residual(X_f), -1.5, 1.5))

Normalizing within each agency guarantees exact conservation:
    sum_f point_f = N_a
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit

from .config import REPO_ROOT, iso_wib
from .hurdle import compute_classification_metrics, compute_zero_mass_leakage
from .supply import build_cross_agency_quota_table

GBDT_PRIOR_VERSION = "allocation/4.0.0"
DEFAULT_GBDT_ARTIFACT = (
    REPO_ROOT / "docs" / "measurement" / "reference" / "allocation_4.0.0.json"
)
DEFAULT_MEASURE_DB = REPO_ROOT / "data" / "cpns.duckdb"
RESIDUAL_CLIP = 1.5


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def load_national_2026_quota_context(db_path: Path | None = None) -> dict[str, Any] | None:
    """Build cross-agency 2026 national quota context matching ``estimate.py``."""
    target = DEFAULT_MEASURE_DB if db_path is None else Path(db_path)
    if not target.exists():
        return None
    con = duckdb.connect(str(target), read_only=True)
    try:
        frame = con.execute(
            """
            SELECT nama_pendidikan, jumlah
            FROM v_latest_formation
            WHERE jumlah > 0
            """
        ).df()
    finally:
        con.close()
    if frame.empty:
        return None
    return build_cross_agency_quota_table(frame)


def _compute_candidate_thresholds(matrix: np.ndarray, max_bins: int) -> list[np.ndarray]:
    """Precompute quantile-binned candidate split thresholds per feature."""
    thresholds: list[np.ndarray] = []
    quantile_grid = np.linspace(0.0, 1.0, max_bins + 2)[1:-1]
    for col_idx in range(matrix.shape[1]):
        column = matrix[:, col_idx]
        unique_values = np.unique(column)
        if len(unique_values) <= 1:
            thresholds.append(np.empty(0, dtype=float))
            continue
        if len(unique_values) <= max_bins:
            thresholds.append(0.5 * (unique_values[:-1] + unique_values[1:]))
        else:
            quantiles = np.unique(np.quantile(column, quantile_grid))
            if len(quantiles) <= 1:
                thresholds.append(np.empty(0, dtype=float))
            else:
                thresholds.append(0.5 * (quantiles[:-1] + quantiles[1:]))
    return thresholds


def _fit_tree(
    matrix: np.ndarray,
    grad: np.ndarray,
    hess: np.ndarray,
    thresholds: list[np.ndarray],
    feature_indices: np.ndarray,
    *,
    max_depth: int,
    min_samples_leaf: int,
    reg_lambda: float,
    min_gain: float = 1e-4,
    depth: int = 0,
    row_indices: np.ndarray | None = None,
) -> dict[str, Any]:
    """Fit one Newton regression tree node, returning a plain JSON dict."""
    if row_indices is None:
        row_indices = np.arange(matrix.shape[0], dtype=np.int32)
    grad_sum = float(grad[row_indices].sum())
    hess_sum = float(hess[row_indices].sum())
    leaf_value = -grad_sum / (hess_sum + reg_lambda)

    if depth >= max_depth or len(row_indices) < 2 * min_samples_leaf or hess_sum <= 1e-12:
        return {"value": round(leaf_value, 6)}

    parent_score = (grad_sum * grad_sum) / (hess_sum + reg_lambda)
    best_gain = min_gain
    best_feature = -1
    best_threshold = 0.0

    for feat_idx in feature_indices:
        candidates = thresholds[int(feat_idx)]
        if len(candidates) == 0:
            continue
        column = matrix[row_indices, int(feat_idx)]
        bins = np.searchsorted(candidates, column, side="right")
        n_bins = len(candidates) + 1
        grad_bins = np.bincount(bins, weights=grad[row_indices], minlength=n_bins)
        hess_bins = np.bincount(bins, weights=hess[row_indices], minlength=n_bins)
        count_bins = np.bincount(bins, minlength=n_bins)

        grad_left = np.cumsum(grad_bins[:-1])
        hess_left = np.cumsum(hess_bins[:-1])
        count_left = np.cumsum(count_bins[:-1])

        grad_right = grad_sum - grad_left
        hess_right = hess_sum - hess_left
        count_right = len(row_indices) - count_left

        valid = (
            (count_left >= min_samples_leaf)
            & (count_right >= min_samples_leaf)
            & (hess_left > 1e-12)
            & (hess_right > 1e-12)
        )
        if not np.any(valid):
            continue
        gains = (
            (grad_left[valid] ** 2) / (hess_left[valid] + reg_lambda)
            + (grad_right[valid] ** 2) / (hess_right[valid] + reg_lambda)
            - parent_score
        )
        best_local = int(np.argmax(gains))
        gain = float(gains[best_local])
        if gain > best_gain:
            best_gain = gain
            best_feature = int(feat_idx)
            valid_positions = np.flatnonzero(valid)
            best_threshold = float(candidates[int(valid_positions[best_local])])

    if best_feature < 0:
        return {"value": round(leaf_value, 6)}

    column = matrix[row_indices, best_feature]
    left_mask = column <= best_threshold
    left_indices = row_indices[left_mask]
    right_indices = row_indices[~left_mask]
    if len(left_indices) < min_samples_leaf or len(right_indices) < min_samples_leaf:
        return {"value": round(leaf_value, 6)}

    return {
        "feature": best_feature,
        "threshold": round(best_threshold, 6),
        "left": _fit_tree(
            matrix,
            grad,
            hess,
            thresholds,
            feature_indices,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            reg_lambda=reg_lambda,
            min_gain=min_gain,
            depth=depth + 1,
            row_indices=left_indices,
        ),
        "right": _fit_tree(
            matrix,
            grad,
            hess,
            thresholds,
            feature_indices,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            reg_lambda=reg_lambda,
            min_gain=min_gain,
            depth=depth + 1,
            row_indices=right_indices,
        ),
    }


def _predict_tree_array(
    node: dict[str, Any],
    matrix: np.ndarray,
    out: np.ndarray,
    mask: np.ndarray,
) -> None:
    if "value" in node:
        out[mask] += float(node["value"])
        return
    if "v" in node:
        out[mask] += float(node["v"])
        return
    feature_idx = int(node["feature"] if "feature" in node else node["f"])
    threshold = float(node["threshold"] if "threshold" in node else node["t"])
    left_node = node["left"] if "left" in node else node["l"]
    right_node = node["right"] if "right" in node else node["r"]
    go_left = mask & (matrix[:, feature_idx] <= threshold)
    go_right = mask & (~go_left)
    if np.any(go_left):
        _predict_tree_array(left_node, matrix, out, go_left)
    if np.any(go_right):
        _predict_tree_array(right_node, matrix, out, go_right)


def predict_gbdt_raw(matrix: np.ndarray, model: dict[str, Any]) -> np.ndarray:
    """Evaluate raw additive margin of a serialized pure-NumPy GBDT model."""
    out = np.full(matrix.shape[0], float(model["base_score"]), dtype=float)
    learning_rate = float(model["learning_rate"])
    all_mask = np.ones(matrix.shape[0], dtype=bool)
    for tree in model["trees"]:
        tree_pred = np.zeros(matrix.shape[0], dtype=float)
        _predict_tree_array(tree, matrix, tree_pred, all_mask)
        out += learning_rate * tree_pred
    return out


def predict_gbdt_dataframe(features: pd.DataFrame, model: dict[str, Any]) -> np.ndarray:
    matrix = features[model["feature_names"]].to_numpy(dtype=float)
    return predict_gbdt_raw(matrix, model)


def _predict_linear_base_logits(features: pd.DataFrame, linear_base: dict[str, Any]) -> np.ndarray:
    feature_names = linear_base["feature_names"]
    coefficients = linear_base["coefficients"]
    matrix = features[feature_names].to_numpy(dtype=float)
    beta = np.asarray([float(coefficients[name]) for name in feature_names], dtype=float)
    return matrix @ beta + float(linear_base.get("intercept", 0.0))


def fit_gbdt_binary(
    features: pd.DataFrame,
    y_binary: np.ndarray,
    *,
    feature_names: list[str],
    n_estimators: int = 80,
    learning_rate: float = 0.08,
    max_depth: int = 3,
    min_samples_leaf: int = 40,
    reg_lambda: float = 10.0,
    max_bins: int = 24,
    colsample: float = 0.85,
    seed: int = 20260101,
) -> dict[str, Any]:
    """Fit deterministic binary logistic GBDT predicting P(y > 0 | X)."""
    matrix = features[feature_names].to_numpy(dtype=float)
    target = np.asarray(y_binary, dtype=float)
    prior_prob = float(np.clip(target.mean(), 1e-4, 1.0 - 1e-4))
    base_score = float(math.log(prior_prob / (1.0 - prior_prob)))
    margin = np.full(len(target), base_score, dtype=float)

    thresholds = _compute_candidate_thresholds(matrix, max_bins)
    rng = np.random.default_rng(seed)
    n_cols = max(1, int(round(len(feature_names) * colsample)))
    trees: list[dict[str, Any]] = []

    for _ in range(n_estimators):
        probs = expit(np.clip(margin, -30.0, 30.0))
        grad = probs - target
        hess = np.clip(probs * (1.0 - probs), 1e-4, None)
        feat_idx = rng.choice(len(feature_names), size=n_cols, replace=False)
        tree = _fit_tree(
            matrix,
            grad,
            hess,
            thresholds,
            feat_idx,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            reg_lambda=reg_lambda,
        )
        step = np.zeros(len(target), dtype=float)
        _predict_tree_array(tree, matrix, step, np.ones(len(target), dtype=bool))
        margin += learning_rate * step
        trees.append(tree)

    return {
        "engine": "numpy_gbdt_v1",
        "objective": "binary_logistic",
        "feature_names": list(feature_names),
        "base_score": round(base_score, 6),
        "learning_rate": float(learning_rate),
        "n_estimators": int(n_estimators),
        "max_depth": int(max_depth),
        "min_samples_leaf": int(min_samples_leaf),
        "reg_lambda": float(reg_lambda),
        "seed": int(seed),
        "trees": trees,
    }


def fit_gbdt_log_share(
    features: pd.DataFrame,
    participants: np.ndarray,
    instansi: pd.Series,
    *,
    feature_names: list[str],
    n_estimators: int = 60,
    learning_rate: float = 0.06,
    max_depth: int = 3,
    min_samples_leaf: int = 40,
    reg_lambda: float = 25.0,
    max_bins: int = 24,
    colsample: float = 0.85,
    seed: int = 20260102,
    use_linear_base: bool = True,
    linear_ridge: float = 1.0,
) -> dict[str, Any]:
    """Fit deterministic residual GBDT on within-agency centered log-counts.

    When ``use_linear_base`` is True, fits a conditional multinomial log-linear
    base first and boosts only the bounded within-agency log-residual so linear
    ``log_quota`` extrapolation is preserved on high-quota agencies.
    """
    from .allocation import fit_calibrated_prior

    matrix = features[feature_names].to_numpy(dtype=float)
    y_counts = np.asarray(participants, dtype=float)
    agency_labels = instansi.astype(str).to_numpy()

    linear_base: dict[str, Any] | None = None
    base_logits = np.zeros(len(y_counts), dtype=float)
    if use_linear_base:
        linear_base = fit_calibrated_prior(
            features.reset_index(drop=True),
            y_counts,
            instansi.reset_index(drop=True),
            ridge=linear_ridge,
            feature_names=feature_names,
        )
        base_logits = _predict_linear_base_logits(features, linear_base)

    log_residual = np.log(np.clip(y_counts, 1.0, None)) - base_logits
    target = np.zeros_like(log_residual)
    for agency in set(agency_labels):
        mask = agency_labels == agency
        target[mask] = log_residual[mask] - float(log_residual[mask].mean())

    base_score = 0.0
    margin = np.zeros(len(y_counts), dtype=float)
    hess = np.ones(len(y_counts), dtype=float)
    thresholds = _compute_candidate_thresholds(matrix, max_bins)
    rng = np.random.default_rng(seed)
    n_cols = max(1, int(round(len(feature_names) * colsample)))
    trees: list[dict[str, Any]] = []

    for _ in range(n_estimators):
        grad = margin - target
        feat_idx = rng.choice(len(feature_names), size=n_cols, replace=False)
        tree = _fit_tree(
            matrix,
            grad,
            hess,
            thresholds,
            feat_idx,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            reg_lambda=reg_lambda,
        )
        step = np.zeros(len(y_counts), dtype=float)
        _predict_tree_array(tree, matrix, step, np.ones(len(y_counts), dtype=bool))
        margin += learning_rate * step
        trees.append(tree)

    payload: dict[str, Any] = {
        "engine": "numpy_gbdt_v1",
        "objective": "within_agency_log_residual" if use_linear_base else "within_agency_log_count",
        "feature_names": list(feature_names),
        "base_score": base_score,
        "learning_rate": float(learning_rate),
        "n_estimators": int(n_estimators),
        "max_depth": int(max_depth),
        "min_samples_leaf": int(min_samples_leaf),
        "reg_lambda": float(reg_lambda),
        "residual_clip": float(RESIDUAL_CLIP),
        "seed": int(seed),
        "trees": trees,
    }
    if linear_base is not None:
        payload["linear_base"] = linear_base
    return payload


def predict_gbdt_hurdle_weights(
    features: pd.DataFrame,
    artifact: dict[str, Any],
) -> np.ndarray:
    """Predict combined non-negative unnormalized hurdle residual-GBDT weights."""
    stage1_margin = predict_gbdt_dataframe(features, artifact["hurdle_stage1"])
    prob_positive = np.clip(expit(np.clip(stage1_margin, -30.0, 30.0)), 1e-6, 1.0 - 1e-6)
    stage2_model = artifact["model"]
    residual = predict_gbdt_dataframe(features, stage2_model)
    linear_base = stage2_model.get("linear_base")
    if isinstance(linear_base, dict):
        clip_limit = float(stage2_model.get("residual_clip", RESIDUAL_CLIP))
        stage2_margin = _predict_linear_base_logits(features, linear_base) + np.clip(
            residual, -clip_limit, clip_limit
        )
    else:
        stage2_margin = residual
    if len(stage2_margin):
        stage2_margin = stage2_margin - float(np.nanmax(stage2_margin))
    conditional_weight = np.exp(np.clip(stage2_margin, -50.0, 50.0))
    weights = np.clip(prob_positive * conditional_weight, 1e-12, None)
    weights[~np.isfinite(weights)] = 1e-12
    return weights


def compute_allocation_metrics(
    actual: np.ndarray,
    predicted: np.ndarray,
    label: str = "",
) -> dict[str, Any]:
    """Compute standardized brutally-honest allocation accuracy metrics."""
    y_true = np.asarray(actual, dtype=float)
    y_pred = np.asarray(predicted, dtype=float)
    pos = (y_true > 0.0) & (y_pred > 0.0)
    ratios = np.maximum(y_true[pos] / y_pred[pos], y_pred[pos] / y_true[pos]) if pos.any() else np.array([])
    rel_ratio = y_pred[pos] / y_true[pos] if pos.any() else np.array([])
    log_err = np.log1p(np.clip(y_pred, 0.0, None)) - np.log1p(np.clip(y_true, 0.0, None))
    rho = float(stats.spearmanr(y_true, y_pred).statistic) if len(y_true) >= 2 else float("nan")
    return {
        "label": label,
        "n_rows": int(len(y_true)),
        "n_positive": int((y_true > 0.0).sum()),
        "n_zero": int((y_true <= 0.0).sum()),
        "actual_total": float(y_true.sum()),
        "predicted_total": float(y_pred.sum()),
        "median_mult_error": float(np.median(ratios)) if pos.any() else float("nan"),
        "within_20pct": float(np.mean((rel_ratio >= 0.8) & (rel_ratio <= 1.2)) * 100.0) if pos.any() else float("nan"),
        "within_50pct": float(np.mean((rel_ratio >= 0.5) & (rel_ratio <= 1.5)) * 100.0) if pos.any() else float("nan"),
        "within_2x_pct": float(np.mean(ratios <= 2.0) * 100.0) if pos.any() else float("nan"),
        "over_3x_pct": float(np.mean(ratios > 3.0) * 100.0) if pos.any() else float("nan"),
        "over_5x_pct": float(np.mean(ratios > 5.0) * 100.0) if pos.any() else float("nan"),
        "rmsle": float(np.sqrt(np.mean(log_err ** 2))),
        "spearman": rho if math.isfinite(rho) else 0.0,
        "zero_mass_leakage": compute_zero_mass_leakage(y_true, y_pred),
    }


def compute_pustakawan_spot_checks(
    frame: pd.DataFrame,
    actual: np.ndarray,
    predicted: np.ndarray,
    mask_p44: np.ndarray,
) -> dict[str, dict[str, float]]:
    """Compute per-campus actual vs predicted spot checks for top Pustakawan PTNs."""
    spots: dict[str, dict[str, float]] = {}
    unit_col = frame["parent_unit"] if "parent_unit" in frame.columns else frame["lokasi_formasi"]
    for label, pattern in (
        ("UB", "Brawijaya"),
        ("Unhas", "Hasanuddin"),
        ("ITERA", "Institut Teknologi Sumatera"),
        ("UNESA", "Universitas Negeri Surabaya"),
        ("ITB", "Institut Teknologi Bandung"),
        ("USU", "Universitas Sumatera Utara"),
    ):
        campus_mask = mask_p44 & unit_col.astype(str).str.contains(pattern, case=False, na=False).to_numpy()
        act_sum = float(actual[campus_mask].sum())
        pred_sum = float(predicted[campus_mask].sum())
        spots[label] = {
            "n_rows": int(campus_mask.sum()),
            "actual": act_sum,
            "predicted": pred_sum,
            "ratio": float(pred_sum / max(act_sum, 1.0)),
        }
    return spots


def build_and_evaluate_gbdt_artifact(
    *,
    skd_db: Path | None = None,
    external_benchmark_path: Path | None = None,
    kemenkum_benchmark_path: Path | None = None,
    out_path: Path | None = None,
    cycle: int = 2024,
) -> dict[str, Any]:
    """Train BKN-only Residual-GBDT hurdle allocation/4.0.0 and evaluate vs v3."""
    from .allocation import (
        DEFAULT_ALLOCATION_ARTIFACT,
        calibrated_log_weights,
        extract_features,
        load_prior_artifact,
        resolve_overdispersion_quantiles,
    )
    from .calibrate_allocation import (
        DEFAULT_EXTERNAL_BENCHMARK,
        DEFAULT_KEMENKUM_BENCHMARK,
        DEFAULT_SHARE_TIER_EDGES,
        DEFAULT_SKD_DB,
        PRUNED_FEATURE_NAMES,
        _load_corpus,
        estimate_stratified_multiplicative_quantiles,
        load_external_benchmark,
        load_kemenkum_benchmark,
    )

    skd_path = DEFAULT_SKD_DB if skd_db is None else Path(skd_db)
    ext_path = DEFAULT_EXTERNAL_BENCHMARK if external_benchmark_path is None else Path(external_benchmark_path)
    kemenkum_path = DEFAULT_KEMENKUM_BENCHMARK if kemenkum_benchmark_path is None else Path(kemenkum_benchmark_path)
    target_out = DEFAULT_GBDT_ARTIFACT if out_path is None else Path(out_path)

    raw_frame, total_rows_in_db, rows_in_cycle = _load_corpus(skd_path, cycle)
    frame = raw_frame[raw_frame["kuota"] > 0].reset_index(drop=True)
    quota_ctx_2024 = build_cross_agency_quota_table(frame)
    features = extract_features(frame, quota_context=quota_ctx_2024)
    participants = frame["peserta"].to_numpy(dtype=float)
    instansi = frame["instansi"].astype(str)

    selected_features = [col for col in features.columns if col not in set(PRUNED_FEATURE_NAMES)]

    # --- LOIO 2024 ---
    eval_agencies = [
        agency
        for agency, group in frame.groupby("instansi", sort=True)
        if len(group) >= 2 and group["peserta"].sum() > 0
    ]
    loio_prob_pos = np.full(len(frame), np.nan)
    loio_share = np.full(len(frame), np.nan)
    for agency in eval_agencies:
        val_mask = (instansi == agency).to_numpy()
        train_mask = ~val_mask
        train_y = participants[train_mask]
        pos_train = train_y > 0.0
        stage1_fold = fit_gbdt_binary(
            features.loc[train_mask].reset_index(drop=True),
            (train_y > 0.0).astype(float),
            feature_names=selected_features,
        )
        stage2_fold = fit_gbdt_log_share(
            features.loc[train_mask].loc[pos_train].reset_index(drop=True),
            train_y[pos_train],
            instansi.loc[train_mask].loc[pos_train].reset_index(drop=True),
            feature_names=selected_features,
            use_linear_base=True,
        )
        val_features = features.loc[val_mask]
        fold_artifact = {"hurdle_stage1": stage1_fold, "model": stage2_fold}
        loio_prob_pos[val_mask] = np.clip(
            expit(np.clip(predict_gbdt_dataframe(val_features, stage1_fold), -30.0, 30.0)),
            1e-6,
            1.0 - 1e-6,
        )
        val_weights = predict_gbdt_hurdle_weights(val_features, fold_artifact)
        loio_share[val_mask] = val_weights / val_weights.sum()

    eval_mask = np.isfinite(loio_share)
    eval_df = frame.loc[eval_mask].reset_index(drop=True)
    y_eval = eval_df["peserta"].to_numpy(dtype=float)
    pred_share = loio_share[eval_mask]
    prob_eval = loio_prob_pos[eval_mask]
    totals_eval = eval_df.groupby("instansi")["peserta"].transform("sum").to_numpy(dtype=float)
    actual_share = y_eval / np.clip(totals_eval, 1e-12, None)
    pos_eval = y_eval > 0.0
    count_eval = totals_eval * pred_share

    overdispersion = estimate_stratified_multiplicative_quantiles(
        eval_df,
        pred_share,
        share_tier_edges=DEFAULT_SHARE_TIER_EDGES,
    )
    q_low_pos, q_high_pos = resolve_overdispersion_quantiles(overdispersion, pred_share[pos_eval])
    low_pos = np.clip(pred_share[pos_eval] * q_low_pos, 0.0, pred_share[pos_eval])
    high_pos = np.minimum(1.0, np.maximum(pred_share[pos_eval] * q_high_pos, pred_share[pos_eval]))
    cov95_pos = float(np.mean((actual_share[pos_eval] >= low_pos) & (actual_share[pos_eval] <= high_pos)))

    loio_metrics = compute_allocation_metrics(y_eval, count_eval, "LOIO 2024 Residual GBDT")
    loio_metrics["coverage95_positive"] = cov95_pos
    loio_metrics["lower_miss_rate_positive"] = float(np.mean(actual_share[pos_eval] < low_pos))
    loio_metrics["upper_miss_rate_positive"] = float(np.mean(actual_share[pos_eval] > high_pos))
    loio_metrics["stage1_classification"] = compute_classification_metrics((y_eval > 0.0).astype(int), prob_eval)

    # --- Full BKN-only fit on 2024 corpus ---
    pos_all = participants > 0.0
    stage1_full = fit_gbdt_binary(
        features,
        pos_all.astype(float),
        feature_names=selected_features,
    )
    stage2_full = fit_gbdt_log_share(
        features.loc[pos_all].reset_index(drop=True),
        participants[pos_all],
        instansi.loc[pos_all].reset_index(drop=True),
        feature_names=selected_features,
        use_linear_base=True,
    )
    full_artifact = {"hurdle_stage1": stage1_full, "model": stage2_full}

    # --- Head-to-head vs v3 baseline on 0-shot 2026 using national quota_context ---
    quota_ctx_2026 = load_national_2026_quota_context()
    v3_artifact = load_prior_artifact(DEFAULT_ALLOCATION_ARTIFACT)
    external = load_external_benchmark(ext_path)
    ext_frame = external.frame
    ext_features = extract_features(ext_frame, quota_context=quota_ctx_2026)
    y_ext = ext_frame["peserta"].to_numpy(dtype=float)
    ext_total = float(y_ext.sum())

    weights_ext_gbdt = predict_gbdt_hurdle_weights(ext_features, full_artifact)
    pred_ext_gbdt = ext_total * (weights_ext_gbdt / weights_ext_gbdt.sum())
    weights_ext_v3 = np.clip(calibrated_log_weights(ext_features, v3_artifact), 1e-12, None)
    pred_ext_v3 = ext_total * (weights_ext_v3 / weights_ext_v3.sum())

    mask_p44 = (
        ext_frame["nama_jabatan"].str.upper().str.contains("PUSTAKAWAN AHLI PERTAMA", na=False)
        & (ext_frame["jenis_formasi"].str.upper() == "UMUM")
    ).to_numpy()

    ext_gbdt_metrics = compute_allocation_metrics(y_ext, pred_ext_gbdt, "Ext 2026 Residual GBDT")
    ext_v3_metrics = compute_allocation_metrics(y_ext, pred_ext_v3, "Ext 2026 v3")
    p44_gbdt_metrics = compute_allocation_metrics(y_ext[mask_p44], pred_ext_gbdt[mask_p44], "P44 Residual GBDT")
    p44_v3_metrics = compute_allocation_metrics(y_ext[mask_p44], pred_ext_v3[mask_p44], "P44 v3")
    p44_gbdt_metrics["spot_checks"] = compute_pustakawan_spot_checks(ext_frame, y_ext, pred_ext_gbdt, mask_p44)
    p44_v3_metrics["spot_checks"] = compute_pustakawan_spot_checks(ext_frame, y_ext, pred_ext_v3, mask_p44)

    kemenkum = load_kemenkum_benchmark(kemenkum_path)
    kemenkum_features = extract_features(kemenkum.frame, quota_context=quota_ctx_2026)
    y_kemenkum = kemenkum.frame["peserta"].to_numpy(dtype=float)
    kemenkum_total = float(y_kemenkum.sum())
    weights_kmk_gbdt = predict_gbdt_hurdle_weights(kemenkum_features, full_artifact)
    pred_kmk_gbdt = kemenkum_total * (weights_kmk_gbdt / weights_kmk_gbdt.sum())
    weights_kmk_v3 = np.clip(calibrated_log_weights(kemenkum_features, v3_artifact), 1e-12, None)
    pred_kmk_v3 = kemenkum_total * (weights_kmk_v3 / weights_kmk_v3.sum())
    kemenkum_gbdt_metrics = compute_allocation_metrics(y_kemenkum, pred_kmk_gbdt, "Kemenkum 2026 Residual GBDT")
    kemenkum_v3_metrics = compute_allocation_metrics(y_kemenkum, pred_kmk_v3, "Kemenkum 2026 v3")

    gate_checks = {
        "ext_mme_improved": bool(ext_gbdt_metrics["median_mult_error"] < ext_v3_metrics["median_mult_error"]),
        "p44_rmsle_improved": bool(p44_gbdt_metrics["rmsle"] < p44_v3_metrics["rmsle"]),
        "coverage95_in_target": bool(0.90 <= cov95_pos <= 0.97),
        "kemenkum_preserved": bool(
            kemenkum_gbdt_metrics["median_mult_error"] <= kemenkum_v3_metrics["median_mult_error"] * 1.05
        ),
    }
    gate_checks["passed"] = all(gate_checks.values())
    gate_checks["promotion_status"] = "promoted" if gate_checks["passed"] else "rejected_candidate"

    artifact = _sanitize_json(
        {
            "version": GBDT_PRIOR_VERSION,
            "created_at": iso_wib(),
            "generated_by": "cpns_measure.gbdt",
            "description": (
                "Two-stage hurdle Residual GBDT allocation prior (log-linear base + "
                "bounded pure-NumPy JSON trees, 100% BKN-only, exact conservation)."
            ),
            "promotion_status": gate_checks["promotion_status"],
            "provenance": {
                "external_data_used": False,
                "zero_pii": True,
                "skd_db": str(skd_path.relative_to(REPO_ROOT) if skd_path.is_relative_to(REPO_ROOT) else skd_path),
                "cycle": int(cycle),
                "total_rows_in_db": int(total_rows_in_db),
                "rows_in_cycle": int(rows_in_cycle),
                "quota_context_2026_national": quota_ctx_2026 is not None,
            },
            "model": stage2_full,
            "hurdle_stage1": stage1_full,
            "overdispersion": overdispersion,
            "validation": {
                "loio_2024": loio_metrics,
                "external_2026_0shot_gbdt": ext_gbdt_metrics,
                "external_2026_0shot_v3": ext_v3_metrics,
                "pustakawan_44_gbdt": p44_gbdt_metrics,
                "pustakawan_44_v3": p44_v3_metrics,
                "kemenkum_2026_0shot_gbdt": kemenkum_gbdt_metrics,
                "kemenkum_2026_0shot_v3": kemenkum_v3_metrics,
                "promotion_gate": gate_checks,
            },
        }
    )
    target_out.parent.mkdir(parents=True, exist_ok=True)
    target_out.write_text(json.dumps(artifact, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return artifact


def main() -> None:
    artifact = build_and_evaluate_gbdt_artifact()
    validation = artifact["validation"]

    def _fmt(name: str, metrics: dict[str, Any]) -> str:
        return (
            f"  {name:22s}: MME={metrics['median_mult_error']:.4f} | <=2x={metrics['within_2x_pct']:5.1f}% "
            f"| >3x={metrics['over_3x_pct']:5.1f}% | RMSLE={metrics['rmsle']:.4f} | rho={metrics['spearman']:.4f} "
            f"| leak={metrics['zero_mass_leakage']['zero_applicant_mass_share']:.2%}"
        )

    print("=== LOIO 2024 (allocation/4.0.0 Residual GBDT) ===")
    print(_fmt("LOIO Residual GBDT", validation["loio_2024"]))
    print(
        f"  CI95+ cov={validation['loio_2024']['coverage95_positive']:.4f} "
        f"(low={validation['loio_2024']['lower_miss_rate_positive']:.4f}, "
        f"high={validation['loio_2024']['upper_miss_rate_positive']:.4f})"
    )
    print("=== Head-to-head 0-shot 2026 (national quota_context): v3 vs 4.0.0 Residual GBDT ===")
    print(_fmt("Ext2026 v3", validation["external_2026_0shot_v3"]))
    print(_fmt("Ext2026 Residual GBDT", validation["external_2026_0shot_gbdt"]))
    print(_fmt("P44 v3", validation["pustakawan_44_v3"]))
    print(_fmt("P44 Residual GBDT", validation["pustakawan_44_gbdt"]))
    print(_fmt("Kemenkum v3", validation["kemenkum_2026_0shot_v3"]))
    print(_fmt("Kemenkum Residual GBDT", validation["kemenkum_2026_0shot_gbdt"]))
    print("=== Promotion Gate ===")
    print(" ", validation["promotion_gate"])


if __name__ == "__main__":
    main()
