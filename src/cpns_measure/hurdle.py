"""Two-stage hurdle applicant allocation model (allocation/4.0.0-hurdle).

Stage 1: L2-regularized logistic regression estimating P(N_f > 0 | X_f).
Stage 2: Conditional multinomial log-linear share model fitted only on
         positive formations (N_f > 0), estimating conditional share weights.

Combined unnormalized allocation weight:
    w_f = P(N_f > 0 | X_f) * w_f^(cond)

Normalizing w_f within each agency preserves exact conservation:
    sum_f point_f = N_a
while reducing predicted mass leaked to structurally zero-applicant formations.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from scipy.special import expit

from .config import REPO_ROOT, iso_wib

HURDLE_PRIOR_VERSION = "allocation/4.0.0-hurdle"
DEFAULT_HURDLE_ARTIFACT = (
    REPO_ROOT / "docs" / "measurement" / "reference" / "allocation_4.0.0_hurdle.json"
)


def compute_roc_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Exact ROC-AUC via rank statistic (Mann-Whitney U), handling ties."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(y_prob, dtype=float)
    pos_mask = y == 1
    n_pos = int(pos_mask.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = stats.rankdata(p, method="average")
    rank_sum_pos = float(ranks[pos_mask].sum())
    return float((rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def compute_classification_metrics(y_true_pos: np.ndarray, p_pred: np.ndarray) -> dict[str, float]:
    """Calibration and discrimination metrics for Stage 1 P(N_f > 0)."""
    y = np.asarray(y_true_pos, dtype=float)
    p = np.clip(np.asarray(p_pred, dtype=float), 1e-6, 1.0 - 1e-6)
    brier = float(np.mean((p - y) ** 2))
    logloss = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
    auc = compute_roc_auc(y.astype(int), p)
    return {
        "n_rows": int(len(y)),
        "n_positive": int((y > 0.5).sum()),
        "n_zero": int((y <= 0.5).sum()),
        "positive_rate_actual": float(np.mean(y)),
        "positive_rate_predicted": float(np.mean(p)),
        "brier_score": brier,
        "log_loss": logloss,
        "roc_auc": auc,
    }


def compute_zero_mass_leakage(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """Measure predicted applicant mass leaked onto actual zero-applicant rows."""
    y = np.asarray(actual, dtype=float)
    pred = np.asarray(predicted, dtype=float)
    total_pred = float(pred.sum())
    zero_mask = y <= 0.0
    zero_pred = float(pred[zero_mask].sum())
    active_pred = float(pred[~zero_mask].sum())
    return {
        "predicted_total": total_pred,
        "zero_applicant_rows": int(zero_mask.sum()),
        "zero_applicant_predicted_total": zero_pred,
        "zero_applicant_mass_share": float(zero_pred / max(total_pred, 1e-12)),
        "active_predicted_total": active_pred,
    }


def fit_hurdle_classifier(
    features: pd.DataFrame,
    participants: np.ndarray | pd.Series,
    *,
    feature_names: list[str],
    ridge: float = 1.0,
) -> dict[str, Any]:
    """Fit L2-penalized logistic regression predicting P(participants > 0)."""
    if ridge < 0 or not math.isfinite(ridge):
        raise ValueError("ridge must be finite and >= 0")
    missing = [name for name in feature_names if name not in features.columns]
    if missing:
        raise ValueError(f"features DataFrame missing columns: {missing}")

    x = features[feature_names].to_numpy(dtype=float)
    y = (np.asarray(participants, dtype=float) > 0.0).astype(float)
    if len(x) != len(y) or len(x) == 0:
        raise ValueError("features and participants must be non-empty and same length")

    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-12] = 1.0
    z = (x - mean) / scale

    p0 = float(np.clip(y.mean(), 1e-4, 1.0 - 1e-4))
    init_bias = float(math.log(p0 / (1.0 - p0)))
    init = np.zeros(x.shape[1] + 1, dtype=float)
    init[0] = init_bias

    def objective(params: np.ndarray) -> tuple[float, np.ndarray]:
        bias = params[0]
        beta = params[1:]
        logits = z @ beta + bias
        probs = expit(logits)
        # Numerically stable binary cross-entropy
        nll = float(
            np.sum(np.logaddexp(0.0, logits) - y * logits)
            + ridge * float(np.dot(beta, beta))
        )
        diff = probs - y
        grad = np.empty_like(params)
        grad[0] = float(diff.sum())
        grad[1:] = z.T @ diff + 2.0 * ridge * beta
        return nll, grad

    result = minimize(
        objective,
        init,
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 500, "ftol": 1e-10},
    )
    if not result.success:
        raise RuntimeError(f"hurdle stage1 fit failed: {result.message}")

    bias_scaled = float(result.x[0])
    beta_scaled = result.x[1:]
    coefficients = beta_scaled / scale
    intercept = bias_scaled - float(np.dot(beta_scaled, mean / scale))
    return {
        "model_type": "logistic_l2",
        "feature_names": list(feature_names),
        "coefficients": {
            name: float(value) for name, value in zip(feature_names, coefficients)
        },
        "intercept": float(intercept),
        "ridge": float(ridge),
        "optimizer": {
            "method": "L-BFGS-B",
            "success": bool(result.success),
            "iterations": int(result.nit),
            "objective": float(result.fun),
        },
        "n_formations": int(len(y)),
        "n_positive": int((y > 0.5).sum()),
        "n_zero": int((y <= 0.5).sum()),
        "positive_rate": float(y.mean()),
    }


def predict_hurdle_probability(
    features: pd.DataFrame,
    stage1_model: dict[str, Any],
) -> np.ndarray:
    """Predict calibrated P(N_f > 0 | X_f) from a serialized Stage 1 model."""
    feature_names = stage1_model["feature_names"]
    coefficients = stage1_model["coefficients"]
    x = features[feature_names].to_numpy(dtype=float)
    beta = np.asarray([float(coefficients[name]) for name in feature_names], dtype=float)
    intercept = float(stage1_model.get("intercept", 0.0))
    logits = np.clip(x @ beta + intercept, -30.0, 30.0)
    probs = expit(logits)
    return np.clip(probs, 1e-6, 1.0 - 1e-6)


def fit_hurdle_allocation_model(
    features: pd.DataFrame,
    participants: np.ndarray | pd.Series,
    instansi: pd.Series,
    *,
    feature_names: list[str],
    stage1_ridge: float = 1.0,
    stage2_ridge: float = 1.0,
    agency_weighting: str = "raw",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fit Stage 1 (binary hurdle) on all rows and Stage 2 on positive rows."""
    from .allocation import fit_calibrated_prior

    y = np.asarray(participants, dtype=float)
    stage1 = fit_hurdle_classifier(
        features,
        y,
        feature_names=feature_names,
        ridge=stage1_ridge,
    )
    pos_mask = y > 0.0
    if int(pos_mask.sum()) < 2:
        raise ValueError("hurdle stage2 requires at least 2 positive formations")
    stage2 = fit_calibrated_prior(
        features.loc[pos_mask].reset_index(drop=True),
        y[pos_mask],
        instansi.loc[pos_mask].reset_index(drop=True),
        ridge=stage2_ridge,
        agency_weighting=agency_weighting,
        feature_names=feature_names,
    )
    return stage1, stage2


def predict_hurdle_weights(
    features: pd.DataFrame,
    stage1_model: dict[str, Any],
    stage2_model: dict[str, Any],
) -> np.ndarray:
    """Return combined unnormalized hurdle weights P(y>0) * w_cond."""
    from .allocation import calibrated_log_weights

    p_pos = predict_hurdle_probability(features, stage1_model)
    w_cond = calibrated_log_weights(features, {"model": stage2_model})
    weights = np.clip(p_pos * w_cond, 1e-12, None)
    weights[~np.isfinite(weights)] = 1e-12
    return weights


def _median_mult_error(actual: np.ndarray, predicted: np.ndarray) -> float:
    mask = (actual > 0) & (predicted > 0)
    if not mask.any():
        return float("nan")
    ratio = np.maximum(actual[mask] / predicted[mask], predicted[mask] / actual[mask])
    return float(np.median(ratio))


def build_and_evaluate_hurdle_artifact(
    *,
    skd_db: Path | None = None,
    external_benchmark_path: Path | None = None,
    out_path: Path | None = None,
    cycle: int = 2024,
    stage1_ridge: float = 2.0,
    stage2_ridge: float = 1.0,
    agency_weighting: str = "raw",
    use_supply_features: bool = True,
) -> dict[str, Any]:
    """Run LOIO 2024 + 0-shot 2026 hurdle calibration and write versioned JSON."""
    from .allocation import DEFAULT_ALLOCATION_ARTIFACT, extract_features, load_prior_artifact
    from .calibrate_allocation import (
        DEFAULT_EXTERNAL_BENCHMARK,
        DEFAULT_SHARE_TIER_EDGES,
        DEFAULT_SKD_DB,
        PRUNED_FEATURE_NAMES,
        SHARE_ERROR_EPSILON,
        _load_corpus,
        estimate_stratified_multiplicative_quantiles,
        load_external_benchmark,
    )

    skd_path = DEFAULT_SKD_DB if skd_db is None else Path(skd_db)
    ext_path = DEFAULT_EXTERNAL_BENCHMARK if external_benchmark_path is None else Path(external_benchmark_path)
    target_out = DEFAULT_HURDLE_ARTIFACT if out_path is None else Path(out_path)

    raw_frame, total_rows_in_db, rows_in_cycle = _load_corpus(skd_path, cycle)
    frame = raw_frame[raw_frame["kuota"] > 0].reset_index(drop=True)
    from .gbdt import load_national_2026_quota_context
    from .supply import build_cross_agency_quota_table

    quota_ctx_2024 = build_cross_agency_quota_table(frame)
    features = extract_features(frame, quota_context=quota_ctx_2024)
    participants = frame["peserta"].to_numpy(dtype=float)
    instansi = frame["instansi"].astype(str)

    excluded = set(PRUNED_FEATURE_NAMES)
    if not use_supply_features:
        excluded |= {
            "discipline_seat_scarcity",
            "province_supply_density",
            "local_library_supply",
            "has_home_discipline_prodi",
        }
    else:
        # Exclude linear-confounded local_library_supply / home_prodi unless GBDT (ticket 3)
        excluded |= {"local_library_supply", "has_home_discipline_prodi"}
    selected_features = [name for name in features.columns if name not in excluded]

    # --- LOIO 2024 evaluation ---
    eval_agencies = [
        agency
        for agency, group in frame.groupby("instansi", sort=True)
        if len(group) >= 2 and group["peserta"].sum() > 0
    ]
    loio_p_pos = np.full(len(frame), np.nan)
    loio_share = np.full(len(frame), np.nan)
    for agency in eval_agencies:
        val_mask = (instansi == agency).to_numpy()
        train_mask = ~val_mask
        s1, s2 = fit_hurdle_allocation_model(
            features.loc[train_mask].reset_index(drop=True),
            participants[train_mask],
            instansi.loc[train_mask].reset_index(drop=True),
            feature_names=selected_features,
            stage1_ridge=stage1_ridge,
            stage2_ridge=stage2_ridge,
            agency_weighting=agency_weighting,
        )
        val_feats = features.loc[val_mask]
        p_val = predict_hurdle_probability(val_feats, s1)
        w_val = predict_hurdle_weights(val_feats, s1, s2)
        loio_p_pos[val_mask] = p_val
        loio_share[val_mask] = w_val / w_val.sum()

    eval_mask = np.isfinite(loio_share)
    eval_df = frame.loc[eval_mask].reset_index(drop=True)
    y_eval = eval_df["peserta"].to_numpy(dtype=float)
    s_pred = loio_share[eval_mask]
    p_eval = loio_p_pos[eval_mask]
    totals_eval = eval_df.groupby("instansi")["peserta"].transform("sum").to_numpy(dtype=float)
    s_actual = y_eval / np.clip(totals_eval, 1e-12, None)
    pos_eval = y_eval > 0.0
    count_pred_eval = totals_eval * s_pred

    stage1_loio_metrics = compute_classification_metrics((y_eval > 0.0).astype(int), p_eval)
    leakage_loio = compute_zero_mass_leakage(y_eval, count_pred_eval)

    # Fit stratified OOF 95% multiplicative quantiles on POSITIVE LOIO rows
    overdispersion = estimate_stratified_multiplicative_quantiles(
        eval_df,
        s_pred,
        share_tier_edges=DEFAULT_SHARE_TIER_EDGES,
    )
    from .allocation import resolve_overdispersion_quantiles

    q_low_pos, q_high_pos = resolve_overdispersion_quantiles(overdispersion, s_pred[pos_eval])
    low_pos = np.clip(s_pred[pos_eval] * q_low_pos, 0.0, s_pred[pos_eval])
    high_pos = np.minimum(1.0, np.maximum(s_pred[pos_eval] * q_high_pos, s_pred[pos_eval]))
    cov_pos = float(np.mean((s_actual[pos_eval] >= low_pos) & (s_actual[pos_eval] <= high_pos)))
    miss_low_pos = float(np.mean(s_actual[pos_eval] < low_pos))
    miss_high_pos = float(np.mean(s_actual[pos_eval] > high_pos))

    loio_metrics = {
        "protocol": "leave_one_agency_out_2024",
        "n_formations": int(len(y_eval)),
        "n_positive": int(pos_eval.sum()),
        "n_zero": int((~pos_eval).sum()),
        "median_mult_error": _median_mult_error(y_eval, count_pred_eval),
        "spearman": float(stats.spearmanr(y_eval[pos_eval], count_pred_eval[pos_eval]).statistic),
        "pos_log_mae": float(
            np.mean(
                np.abs(
                    np.log(s_actual[pos_eval] + SHARE_ERROR_EPSILON)
                    - np.log(s_pred[pos_eval] + SHARE_ERROR_EPSILON)
                )
            )
        ),
        "coverage95_positive": cov_pos,
        "lower_miss_rate_positive": miss_low_pos,
        "upper_miss_rate_positive": miss_high_pos,
        "stage1_classification": stage1_loio_metrics,
        "zero_mass_leakage": leakage_loio,
    }

    # --- Full fit on 2024 corpus ---
    stage1_full, stage2_full = fit_hurdle_allocation_model(
        features,
        participants,
        instansi,
        feature_names=selected_features,
        stage1_ridge=stage1_ridge,
        stage2_ridge=stage2_ridge,
        agency_weighting=agency_weighting,
    )

    # --- 0-shot Kemendiktisaintek 2026 evaluation (hurdle vs v3 baseline, national quota_context) ---
    quota_ctx_2026 = load_national_2026_quota_context()
    ext = load_external_benchmark(ext_path)
    ext_frame = ext.frame
    ext_features = extract_features(ext_frame, quota_context=quota_ctx_2026)
    y_ext = ext_frame["peserta"].to_numpy(dtype=float)
    ext_total = float(y_ext.sum())
    pos_ext = y_ext > 0.0

    p_ext = predict_hurdle_probability(ext_features, stage1_full)
    w_ext = predict_hurdle_weights(ext_features, stage1_full, stage2_full)
    pred_ext = ext_total * (w_ext / w_ext.sum())

    mask_p44 = (
        ext_frame["nama_jabatan"].str.upper().str.contains("PUSTAKAWAN AHLI PERTAMA", na=False)
        & (ext_frame["jenis_formasi"].str.upper() == "UMUM")
    ).to_numpy()
    pos_p44 = mask_p44 & pos_ext

    # Baseline v3 comparison
    v3_artifact = load_prior_artifact(DEFAULT_ALLOCATION_ARTIFACT)
    from .allocation import calibrated_log_weights

    w_v3 = calibrated_log_weights(ext_features, v3_artifact)
    w_v3 = np.clip(w_v3, 1e-12, None)
    pred_v3 = ext_total * (w_v3 / w_v3.sum())

    def _ext_summary(pred: np.ndarray) -> dict[str, Any]:
        spots = {}
        for tag, pat in (
            ("UB", "Brawijaya"),
            ("Unhas", "Hasanuddin"),
            ("ITERA", "Institut Teknologi Sumatera"),
            ("ITB", "Institut Teknologi Bandung"),
        ):
            m = mask_p44 & ext_frame["parent_unit"].str.contains(pat, case=False, na=False).to_numpy()
            spots[tag] = {
                "actual": float(y_ext[m].sum()),
                "predicted": float(pred[m].sum()),
                "ratio": float(pred[m].sum() / max(float(y_ext[m].sum()), 1.0)),
            }
        return {
            "median_mult_error": _median_mult_error(y_ext, pred),
            "spearman": float(stats.spearmanr(y_ext, pred).statistic),
            "pos_log_mae": float(
                np.mean(
                    np.abs(
                        np.log(y_ext[pos_ext] + SHARE_ERROR_EPSILON)
                        - np.log(pred[pos_ext] + SHARE_ERROR_EPSILON)
                    )
                )
            ),
            "zero_mass_leakage": compute_zero_mass_leakage(y_ext, pred),
            "pustakawan_44": {
                "actual_total": float(y_ext[mask_p44].sum()),
                "predicted_total": float(pred[mask_p44].sum()),
                "median_mult_error": _median_mult_error(y_ext[mask_p44], pred[mask_p44]),
                "spearman": float(stats.spearmanr(y_ext[mask_p44], pred[mask_p44]).statistic),
                "pos_log_mae": float(
                    np.mean(
                        np.abs(
                            np.log(y_ext[pos_p44] + SHARE_ERROR_EPSILON)
                            - np.log(pred[pos_p44] + SHARE_ERROR_EPSILON)
                        )
                    )
                ),
                "spot_checks": spots,
            },
        }

    ext_summary_hurdle = _ext_summary(pred_ext)
    ext_summary_hurdle["stage1_classification"] = compute_classification_metrics(
        (y_ext > 0.0).astype(int), p_ext
    )
    ext_summary_v3 = _ext_summary(pred_v3)

    artifact = {
        "version": HURDLE_PRIOR_VERSION,
        "created_at": iso_wib(),
        "generated_by": "cpns_measure.hurdle",
        "description": (
            "Two-stage hurdle allocation prior: Stage 1 L2 logistic P(N_f > 0) "
            "combined with Stage 2 conditional positive multinomial share weights."
        ),
        "provenance": {
            "external_data_used": False,
            "skd_db": str(skd_path.relative_to(REPO_ROOT) if skd_path.is_relative_to(REPO_ROOT) else skd_path),
            "cycle": int(cycle),
            "total_rows_in_db": int(total_rows_in_db),
            "rows_in_cycle": int(rows_in_cycle),
            "use_supply_features": bool(use_supply_features),
        },
        "model": stage2_full,
        "hurdle_stage1": stage1_full,
        "overdispersion": overdispersion,
        "validation": {
            "loio_2024": loio_metrics,
            "external_2026_0shot_hurdle": ext_summary_hurdle,
            "external_2026_0shot_v3_baseline": ext_summary_v3,
        },
    }
    target_out.parent.mkdir(parents=True, exist_ok=True)
    target_out.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
    return artifact


def main() -> None:
    artifact = build_and_evaluate_hurdle_artifact()
    validation = artifact["validation"]
    loio_2024 = validation["loio_2024"]
    hurdle_2026 = validation["external_2026_0shot_hurdle"]
    baseline_2026 = validation["external_2026_0shot_v3_baseline"]
    print("=== LOIO 2024 (allocation/4.0.0-hurdle) ===")
    print(
        f"  Stage1: Brier={loio_2024['stage1_classification']['brier_score']:.4f} "
        f"LogLoss={loio_2024['stage1_classification']['log_loss']:.4f} "
        f"AUC={loio_2024['stage1_classification']['roc_auc']:.4f}"
    )
    print(
        f"  Alloc : MME={loio_2024['median_mult_error']:.4f} "
        f"Spearman={loio_2024['spearman']:.4f} pos_log_mae={loio_2024['pos_log_mae']:.4f}"
    )
    print(f"  Leak  : zero_mass_share={loio_2024['zero_mass_leakage']['zero_applicant_mass_share']:.4%}")
    print(
        f"  CI95+ : cov={loio_2024['coverage95_positive']:.4f} "
        f"low_miss={loio_2024['lower_miss_rate_positive']:.4f} "
        f"high_miss={loio_2024['upper_miss_rate_positive']:.4f}"
    )
    print("=== 0-shot Kemendiktisaintek 2026: v3 vs hurdle ===")
    print(
        f"  v3     : MME={baseline_2026['median_mult_error']:.4f} rho={baseline_2026['spearman']:.4f} "
        f"leak={baseline_2026['zero_mass_leakage']['zero_applicant_mass_share']:.4%}"
    )
    print(
        f"  hurdle : MME={hurdle_2026['median_mult_error']:.4f} rho={hurdle_2026['spearman']:.4f} "
        f"leak={hurdle_2026['zero_mass_leakage']['zero_applicant_mass_share']:.4%}"
    )


if __name__ == "__main__":
    main()
