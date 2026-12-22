"""Dynamic 2026 recency-decay, hurdle & shrunk job-family calibration (allocation/4.0.0-ext2026).

Experimental dual-track prior only — NEVER promoted to the official BKN-only
track. Combines:
1. Stage 1 hurdle classifier (recency-weighted L2 logistic) predicting
   P(N_f > 0 | X_f) to reduce predicted mass leaked onto zero-applicant rows.
2. Joint conditional multinomial log-linear share prior over 2024 historical
   agencies (weighted down by ``recency_decay`` in (0, 1]) plus valid 2026
   benchmarks (Kemendiktisaintek, Kemenkum, weight = 1.0).
3. Empirical-Bayes shrunk job-family multipliers fitted strictly on 2026
   training folds so small-sample families shrink safely toward 1.0 without
   exploding while systematic cross-year shifts (e.g. Pustakawan 2026 surge)
   are corrected.

Evaluation protocol is strictly leak-free:
- OOF-PTN 5-fold on Kemendiktisaintek calibrates each fold's scale using ONLY
  training-fold totals, then normalizes once globally to the agency total.
- Kemenkum cross-agency validation is computed strictly out-of-agency
  (trained on 2024 + Kemendiktisaintek WITHOUT Kemenkum).
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .config import REPO_ROOT, iso_wib
from .gbdt import (
    _sanitize_json,
    compute_allocation_metrics,
    compute_pustakawan_spot_checks,
    load_national_2026_quota_context,
)
from .hurdle import fit_hurdle_classifier, predict_hurdle_probability
from .supply import build_cross_agency_quota_table

EXT2026_V4_PRIOR_VERSION = "allocation/4.0.0-ext2026"
DEFAULT_EXT2026_V4_ARTIFACT = (
    REPO_ROOT / "docs" / "measurement" / "reference" / "allocation_4.0.0_ext2026.json"
)
EXTERNAL_SOURCE_STATUS = "unverified_external_submit_18dec"
DEFAULT_SHRINKAGE_N = 15.0
DEFAULT_MULTIPLIER_BOUNDS = (0.35, 3.5)


def classify_job_family(frame: pd.DataFrame) -> pd.Series:
    """Map formation job titles to deterministic job-family buckets."""
    idx = frame.index
    raw = pd.Series("", index=idx, dtype="object")
    for col in ("nama_jabatan", "jabatan_formasi", "jabatan"):
        if col in frame.columns:
            vals = frame[col].fillna("").astype(str).str.upper().str.strip()
            raw = raw.where(raw != "", vals)

    out = pd.Series("other", index=idx, dtype="object")
    rules = [
        ("pustakawan", r"PUSTAKAWAN"),
        ("arsiparis", r"ARSIPARIS"),
        ("dosen_aa", r"\bDOSEN\b.*ASISTEN AHLI"),
        ("dosen_lektor", r"\bDOSEN\b.*LEKTOR"),
        (
            "nakes",
            r"KESEHATAN|DOKTER|PERAWAT|BIDAN|APOTEKER|NERS|GIZI|FARMASI"
            r"|PEREKAM MEDIS|RADIOGRAFER|FISIOTERAPI|OKUPASI TERAPI|SANITARIAN"
            r"|TERAPIS|ANALIS LABORATORIUM KESEHATAN|PRANATA LABORATORIUM KESEHATAN",
        ),
        ("analis_admin", r"\bANALIS\b|\bADMINISTRATOR\b|\bADMIN\b"),
        ("terampil", r"\bTERAMPIL\b"),
        (
            "pelaksana_umum",
            r"PENGOLAH\s+DATA\s+DAN\s+INFORMASI|PENGADMINISTRASI\s+PERKANTORAN"
            r"|OPERATOR\s+LAYANAN|PENGELOLA\s+LAYANAN",
        ),
    ]
    assigned = pd.Series(False, index=idx)
    for label, pattern in rules:
        matched = raw.str.contains(pattern, regex=True, na=False) & ~assigned
        out = out.where(~matched, label)
        assigned = assigned | matched
    return out


def fit_recency_weighted_prior(
    features: pd.DataFrame,
    participants: np.ndarray,
    instansi: pd.Series,
    row_weights: np.ndarray,
    *,
    feature_names: list[str],
    ridge: float = 1.0,
) -> dict[str, Any]:
    """Fit ridge-penalized conditional multinomial model with agency recency weights."""
    matrix = features[feature_names].to_numpy(dtype=float)
    y_counts = np.asarray(participants, dtype=float)
    weights_arr = np.asarray(row_weights, dtype=float)
    agency_labels = instansi.astype(str).to_numpy()

    mean = matrix.mean(axis=0)
    scale = matrix.std(axis=0)
    scale[scale < 1e-12] = 1.0
    z_matrix = (matrix - mean) / scale

    groups: list[tuple[np.ndarray, float]] = []
    for agency in sorted(set(agency_labels)):
        group_idx = np.where(agency_labels == agency)[0]
        if len(group_idx) >= 2 and y_counts[group_idx].sum() > 0.0:
            agency_weight = float(weights_arr[group_idx].mean())
            if agency_weight > 0.0:
                groups.append((group_idx, agency_weight))
    if not groups:
        raise ValueError("no multi-formation groups with positive participants and weight")

    def objective(beta: np.ndarray) -> tuple[float, np.ndarray]:
        nll = 0.0
        grad = np.zeros_like(beta)
        for group_idx, group_weight in groups:
            z_group = z_matrix[group_idx]
            y_group = y_counts[group_idx]
            eta = z_group @ beta
            eta -= eta.max()
            probs = np.exp(eta)
            probs /= probs.sum()
            nll -= group_weight * float(np.dot(y_group, np.log(probs + 1e-300)))
            grad -= group_weight * (z_group.T @ (y_group - y_group.sum() * probs))
        nll += float(ridge * np.dot(beta, beta))
        grad += 2.0 * ridge * beta
        return nll, grad

    result = minimize(
        objective,
        np.zeros(matrix.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 500, "ftol": 1e-10},
    )
    if not result.success:
        raise RuntimeError(f"recency-weighted prior fit failed: {result.message}")

    beta_scaled = result.x
    coefficients = beta_scaled / scale
    intercept = -float(np.dot(beta_scaled, mean / scale))
    return {
        "feature_names": list(feature_names),
        "coefficients": {name: float(val) for name, val in zip(feature_names, coefficients)},
        "intercept": intercept,
        "ridge": float(ridge),
        "n_formations": int(len(y_counts)),
        "n_groups": int(len(groups)),
    }


def fit_job_family_multipliers(
    frame: pd.DataFrame,
    actual: np.ndarray,
    predicted: np.ndarray,
    *,
    shrinkage_n: float = DEFAULT_SHRINKAGE_N,
    bounds: tuple[float, float] = DEFAULT_MULTIPLIER_BOUNDS,
) -> dict[str, Any]:
    """Estimate EB-shrunk multiplicative corrections per job family.

    Shrinks each family's ``log(actual_total / predicted_total)`` toward ``0.0``
    using weight ``n / (n + shrinkage_n)`` and clips within ``bounds``.
    """
    low_bound, high_bound = float(bounds[0]), float(bounds[1])
    families = classify_job_family(frame)
    y_true = np.asarray(actual, dtype=float)
    y_pred = np.asarray(predicted, dtype=float)

    multipliers: dict[str, float] = {}
    diagnostics: dict[str, dict[str, Any]] = {}
    for family in sorted(families.unique()):
        mask = (families == family).to_numpy()
        n_rows = int(mask.sum())
        actual_sum = float(y_true[mask].sum())
        predicted_sum = float(y_pred[mask].sum())
        if n_rows == 0 or actual_sum <= 0.0 or predicted_sum <= 0.0:
            multipliers[str(family)] = 1.0
            diagnostics[str(family)] = {
                "n_rows": n_rows,
                "actual_total": actual_sum,
                "predicted_total": predicted_sum,
                "raw_ratio": 1.0,
                "shrunk_multiplier": 1.0,
            }
            continue
        raw_ratio = actual_sum / max(predicted_sum, 1e-6)
        clipped = float(np.clip(raw_ratio, low_bound, high_bound))
        shrink_weight = n_rows / (n_rows + float(shrinkage_n))
        shrunk = float(math.exp(shrink_weight * math.log(clipped)))
        multipliers[str(family)] = round(shrunk, 6)
        diagnostics[str(family)] = {
            "n_rows": n_rows,
            "actual_total": round(actual_sum, 2),
            "predicted_total": round(predicted_sum, 2),
            "raw_ratio": round(raw_ratio, 4),
            "shrunk_multiplier": round(shrunk, 4),
        }
    return {
        "shrinkage_n": float(shrinkage_n),
        "bounds": [low_bound, high_bound],
        "multipliers": multipliers,
        "diagnostics": diagnostics,
    }


def apply_job_family_multipliers(
    frame: pd.DataFrame,
    base_weights: np.ndarray,
    job_family_block: dict[str, Any] | None,
) -> np.ndarray:
    """Multiply unnormalized weights by EB-shrunk job-family multipliers."""
    weights = np.asarray(base_weights, dtype=float).copy()
    if not isinstance(job_family_block, dict):
        return weights
    mult_map = job_family_block.get("multipliers")
    if not isinstance(mult_map, dict) or not mult_map:
        return weights
    families = classify_job_family(frame)
    mults = families.map(lambda fam: float(mult_map.get(str(fam), 1.0))).to_numpy(dtype=float)
    mults = np.where(np.isfinite(mults) & (mults > 0.0), mults, 1.0)
    return np.clip(weights * mults, 1e-12, None)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _linear_logits(features: pd.DataFrame, stage2_model: dict[str, Any]) -> np.ndarray:
    feature_names = stage2_model["feature_names"]
    coefficients = stage2_model["coefficients"]
    matrix = features[feature_names].to_numpy(dtype=float)
    beta = np.asarray([float(coefficients[name]) for name in feature_names], dtype=float)
    return matrix @ beta + float(stage2_model.get("intercept", 0.0))


def _predict_stage_weights(
    frame: pd.DataFrame,
    features: pd.DataFrame,
    stage2_model: dict[str, Any],
    stage1_model: dict[str, Any] | None,
    job_family_block: dict[str, Any] | None = None,
    *,
    logit_offset: float | None = None,
) -> np.ndarray:
    eta = _linear_logits(features, stage2_model)
    offset = float(np.nanmax(eta)) if logit_offset is None and len(eta) else float(logit_offset or 0.0)
    weights = np.exp(np.clip(eta - offset, -50.0, 50.0))
    if stage1_model is not None:
        weights = weights * predict_hurdle_probability(features, stage1_model)
    if job_family_block is not None:
        weights = apply_job_family_multipliers(frame, weights, job_family_block)
    weights[~np.isfinite(weights)] = 1e-12
    return np.clip(weights, 1e-12, None)


def build_and_evaluate_ext2026_v4_artifact(
    *,
    skd_db: Path | None = None,
    external_benchmark_path: Path | None = None,
    kemenkum_benchmark_path: Path | None = None,
    out_path: Path | None = None,
    cycle: int = 2024,
    recency_decay: float = 0.25,
    shrinkage_n: float = DEFAULT_SHRINKAGE_N,
    ridge: float = 1.0,
    stage1_ridge: float = 2.0,
) -> dict[str, Any]:
    """Fit & validate allocation/4.0.0-ext2026 with leak-free OOF-PTN & out-of-agency Kemenkum."""
    from .allocation import (
        EXTERNAL_TUNED_ALLOCATION_ARTIFACT,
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
        EXTERNAL_GROUP_LABEL,
        KEMENKUM_GROUP_LABEL,
        PRUNED_FEATURE_NAMES,
        _group_kfold_folds,
        _load_corpus,
        estimate_stratified_multiplicative_quantiles,
        load_external_benchmark,
        load_kemenkum_benchmark,
    )

    skd_path = DEFAULT_SKD_DB if skd_db is None else Path(skd_db)
    ext_path = DEFAULT_EXTERNAL_BENCHMARK if external_benchmark_path is None else Path(external_benchmark_path)
    kemenkum_path = DEFAULT_KEMENKUM_BENCHMARK if kemenkum_benchmark_path is None else Path(kemenkum_benchmark_path)
    target_out = DEFAULT_EXT2026_V4_ARTIFACT if out_path is None else Path(out_path)

    raw_2024, _, _ = _load_corpus(skd_path, cycle)
    corpus_2024 = raw_2024[raw_2024["kuota"] > 0].reset_index(drop=True)
    quota_ctx_2024 = build_cross_agency_quota_table(corpus_2024)
    features_2024 = extract_features(corpus_2024, quota_context=quota_ctx_2024)
    y_2024 = corpus_2024["peserta"].to_numpy(dtype=float)
    instansi_2024 = corpus_2024["instansi"].astype(str)

    quota_ctx_2026 = load_national_2026_quota_context()
    ext_benchmark = load_external_benchmark(ext_path)
    ext_frame = ext_benchmark.frame.copy().reset_index(drop=True)
    ext_features = extract_features(ext_frame, quota_context=quota_ctx_2026)
    y_ext = ext_frame["peserta"].to_numpy(dtype=float)
    ext_total = float(y_ext.sum())

    kemenkum_benchmark = load_kemenkum_benchmark(kemenkum_path)
    kemenkum_frame = kemenkum_benchmark.frame.copy().reset_index(drop=True)
    kemenkum_features = extract_features(kemenkum_frame, quota_context=quota_ctx_2026)
    y_kemenkum = kemenkum_frame["peserta"].to_numpy(dtype=float)
    kemenkum_total = float(y_kemenkum.sum())

    excluded = set(PRUNED_FEATURE_NAMES) | {"local_library_supply", "has_home_discipline_prodi"}
    selected_features = [col for col in features_2024.columns if col not in excluded]

    # --- Leak-free 5-fold GroupKFold OOF-PTN evaluation on Kemendiktisaintek 2026 ---
    # Each fold calibrates its multiplicative scale ONLY from training-fold labels,
    # then the assembled 5-fold predictions are normalized ONCE globally to ext_total.
    folds, n_splits = _group_kfold_folds(ext_frame["parent_unit"], n_splits=5)
    oof_unnormalized = np.full(len(ext_frame), np.nan, dtype=float)
    for fold_id in range(n_splits):
        val_mask = folds == fold_id
        train_mask = ~val_mask

        combined_features = pd.concat(
            [
                features_2024[selected_features],
                ext_features.loc[train_mask, selected_features],
                kemenkum_features[selected_features],
            ],
            ignore_index=True,
        )
        combined_y = np.concatenate([y_2024, y_ext[train_mask], y_kemenkum])
        combined_instansi = pd.concat(
            [
                instansi_2024,
                pd.Series([EXTERNAL_GROUP_LABEL] * int(train_mask.sum())),
                pd.Series([KEMENKUM_GROUP_LABEL] * len(kemenkum_frame)),
            ],
            ignore_index=True,
        )
        combined_weights = np.concatenate(
            [
                np.full(len(corpus_2024), float(recency_decay)),
                np.ones(int(train_mask.sum())),
                np.ones(len(kemenkum_frame)),
            ]
        )

        # Stage 1 hurdle classifier on all rows (with positive/zero separation)
        stage1_fold = fit_hurdle_classifier(
            combined_features,
            combined_y,
            feature_names=selected_features,
            ridge=stage1_ridge,
        )
        # Stage 2 recency-weighted conditional multinomial prior on positive rows
        pos_comb = combined_y > 0.0
        stage2_fold = fit_recency_weighted_prior(
            combined_features.loc[pos_comb].reset_index(drop=True),
            combined_y[pos_comb],
            combined_instansi.loc[pos_comb].reset_index(drop=True),
            combined_weights[pos_comb],
            feature_names=selected_features,
            ridge=ridge,
        )
        # Fit EB-shrunk job-family multipliers strictly on training fold
        # Use ONE shared logit_offset (from training fold) for both train & val
        # so held-out fold weights are on the exact same multiplicative scale.
        train_eta = _linear_logits(ext_features.loc[train_mask], stage2_fold)
        shared_offset = float(np.nanmax(train_eta)) if len(train_eta) else 0.0
        train_base_weights = _predict_stage_weights(
            ext_frame.loc[train_mask],
            ext_features.loc[train_mask],
            stage2_fold,
            stage1_fold,
            logit_offset=shared_offset,
        )
        train_total = float(y_ext[train_mask].sum())
        pred_train = train_total * (train_base_weights / train_base_weights.sum())
        jf_fold = fit_job_family_multipliers(
            ext_frame.loc[train_mask].reset_index(drop=True),
            y_ext[train_mask],
            pred_train,
            shrinkage_n=shrinkage_n,
        )
        # Scale held-out weights using ONLY training-fold scale (zero val-label leakage)
        train_adj_weights = apply_job_family_multipliers(
            ext_frame.loc[train_mask], train_base_weights, jf_fold
        )
        train_scale = train_total / max(float(train_adj_weights.sum()), 1e-12)
        val_weights = _predict_stage_weights(
            ext_frame.loc[val_mask],
            ext_features.loc[val_mask],
            stage2_fold,
            stage1_fold,
            jf_fold,
            logit_offset=shared_offset,
        )
        oof_unnormalized[val_mask] = train_scale * val_weights

    oof_pred = ext_total * (oof_unnormalized / oof_unnormalized.sum())

    # Calibrate OOF 95% multiplicative quantiles strictly from leak-free OOF-PTN residuals
    oof_eval_df = ext_frame.copy()
    oof_eval_df["instansi"] = EXTERNAL_GROUP_LABEL
    oof_eval_df["peserta"] = y_ext
    oof_pred_share = oof_pred / max(ext_total, 1e-12)
    oof_actual_share = y_ext / max(ext_total, 1e-12)
    overdispersion = estimate_stratified_multiplicative_quantiles(
        oof_eval_df,
        oof_pred_share,
        share_tier_edges=DEFAULT_SHARE_TIER_EDGES,
    )
    pos_ext = y_ext > 0.0
    q_low_pos, q_high_pos = resolve_overdispersion_quantiles(overdispersion, oof_pred_share[pos_ext])
    low_pos = np.clip(oof_pred_share[pos_ext] * q_low_pos, 0.0, oof_pred_share[pos_ext])
    high_pos = np.minimum(1.0, np.maximum(oof_pred_share[pos_ext] * q_high_pos, oof_pred_share[pos_ext]))
    cov95_pos = float(np.mean((oof_actual_share[pos_ext] >= low_pos) & (oof_actual_share[pos_ext] <= high_pos)))

    # --- Strict out-of-agency Kemenkum 2026 evaluation (trained WITHOUT Kemenkum) ---
    no_kmk_features = pd.concat(
        [features_2024[selected_features], ext_features[selected_features]],
        ignore_index=True,
    )
    no_kmk_y = np.concatenate([y_2024, y_ext])
    no_kmk_instansi = pd.concat(
        [instansi_2024, pd.Series([EXTERNAL_GROUP_LABEL] * len(ext_frame))],
        ignore_index=True,
    )
    no_kmk_weights = np.concatenate([np.full(len(corpus_2024), float(recency_decay)), np.ones(len(ext_frame))])
    stage1_no_kmk = fit_hurdle_classifier(
        no_kmk_features, no_kmk_y, feature_names=selected_features, ridge=stage1_ridge
    )
    pos_no_kmk = no_kmk_y > 0.0
    stage2_no_kmk = fit_recency_weighted_prior(
        no_kmk_features.loc[pos_no_kmk].reset_index(drop=True),
        no_kmk_y[pos_no_kmk],
        no_kmk_instansi.loc[pos_no_kmk].reset_index(drop=True),
        no_kmk_weights[pos_no_kmk],
        feature_names=selected_features,
        ridge=ridge,
    )
    ext_weights_no_kmk = _predict_stage_weights(ext_frame, ext_features, stage2_no_kmk, stage1_no_kmk)
    ext_pred_no_kmk = ext_total * (ext_weights_no_kmk / ext_weights_no_kmk.sum())
    jf_no_kmk = fit_job_family_multipliers(ext_frame, y_ext, ext_pred_no_kmk, shrinkage_n=shrinkage_n)
    kmk_oof_weights = _predict_stage_weights(
        kemenkum_frame, kemenkum_features, stage2_no_kmk, stage1_no_kmk, jf_no_kmk
    )
    pred_kemenkum_oof = kemenkum_total * (kmk_oof_weights / kmk_oof_weights.sum())

    # --- Full joint fit (2024 decayed + Kemendiktisaintek 2026 + Kemenkum 2026) ---
    full_features = pd.concat(
        [features_2024[selected_features], ext_features[selected_features], kemenkum_features[selected_features]],
        ignore_index=True,
    )
    full_y = np.concatenate([y_2024, y_ext, y_kemenkum])
    full_instansi = pd.concat(
        [
            instansi_2024,
            pd.Series([EXTERNAL_GROUP_LABEL] * len(ext_frame)),
            pd.Series([KEMENKUM_GROUP_LABEL] * len(kemenkum_frame)),
        ],
        ignore_index=True,
    )
    full_weights = np.concatenate(
        [
            np.full(len(corpus_2024), float(recency_decay)),
            np.ones(len(ext_frame)),
            np.ones(len(kemenkum_frame)),
        ]
    )
    stage1_full = fit_hurdle_classifier(
        full_features, full_y, feature_names=selected_features, ridge=stage1_ridge
    )
    pos_full = full_y > 0.0
    stage2_full = fit_recency_weighted_prior(
        full_features.loc[pos_full].reset_index(drop=True),
        full_y[pos_full],
        full_instansi.loc[pos_full].reset_index(drop=True),
        full_weights[pos_full],
        feature_names=selected_features,
        ridge=ridge,
    )
    ext_base_full = _predict_stage_weights(ext_frame, ext_features, stage2_full, stage1_full)
    ext_pred_base_full = ext_total * (ext_base_full / ext_base_full.sum())
    jf_full = fit_job_family_multipliers(ext_frame, y_ext, ext_pred_base_full, shrinkage_n=shrinkage_n)

    kmk_full_weights = _predict_stage_weights(
        kemenkum_frame, kemenkum_features, stage2_full, stage1_full, jf_full
    )
    pred_kemenkum_insample = kemenkum_total * (kmk_full_weights / kmk_full_weights.sum())

    # Baselines from v3-ext2026 (in-sample reference only; clearly labelled)
    v3_ext = load_prior_artifact(EXTERNAL_TUNED_ALLOCATION_ARTIFACT)
    w_ext_v3 = np.clip(calibrated_log_weights(ext_features, v3_ext), 1e-12, None)
    pred_ext_v3 = ext_total * (w_ext_v3 / w_ext_v3.sum())
    w_kmk_v3 = np.clip(calibrated_log_weights(kemenkum_features, v3_ext), 1e-12, None)
    pred_kmk_v3 = kemenkum_total * (w_kmk_v3 / w_kmk_v3.sum())

    mask_p44 = (
        ext_frame["nama_jabatan"].str.upper().str.contains("PUSTAKAWAN AHLI PERTAMA", na=False)
        & (ext_frame["jenis_formasi"].str.upper() == "UMUM")
    ).to_numpy()

    oof_v4_metrics = compute_allocation_metrics(y_ext, oof_pred, "OOF-PTN 5-fold v4-ext2026")
    oof_v4_metrics["coverage95_positive"] = cov95_pos
    oof_v4_metrics["lower_miss_rate_positive"] = float(np.mean(oof_actual_share[pos_ext] < low_pos))
    oof_v4_metrics["upper_miss_rate_positive"] = float(np.mean(oof_actual_share[pos_ext] > high_pos))

    p44_oof_metrics = compute_allocation_metrics(y_ext[mask_p44], oof_pred[mask_p44], "P44 OOF v4-ext2026")
    p44_oof_metrics["spot_checks"] = compute_pustakawan_spot_checks(ext_frame, y_ext, oof_pred, mask_p44)
    p44_v3_metrics = compute_allocation_metrics(y_ext[mask_p44], pred_ext_v3[mask_p44], "P44 in-sample v3-ext2026")
    p44_v3_metrics["spot_checks"] = compute_pustakawan_spot_checks(ext_frame, y_ext, pred_ext_v3, mask_p44)

    artifact = _sanitize_json(
        {
            "version": EXT2026_V4_PRIOR_VERSION,
            "created_at": iso_wib(),
            "generated_by": "cpns_measure.ext2026_v4",
            "description": (
                "Experimental dual-track hurdle allocation prior with 2024 recency decay "
                "and EB-shrunk 2026 job-family multipliers (leak-free OOF-PTN validation)."
            ),
            "provenance": {
                "external_data_used": True,
                "zero_pii": True,
                "recency_decay": float(recency_decay),
                "shrinkage_n": float(shrinkage_n),
                "skd_db": str(skd_path.relative_to(REPO_ROOT) if skd_path.is_relative_to(REPO_ROOT) else skd_path),
                "cycle": int(cycle),
                "quota_context_2026_national": quota_ctx_2026 is not None,
            },
            "external_provenance": {
                "source_status": EXTERNAL_SOURCE_STATUS,
                "source_sha256": _sha256_file(ext_path),
                "kemenkum_sha256": _sha256_file(kemenkum_path),
                "sources": [
                    str(ext_path.relative_to(REPO_ROOT) if ext_path.is_relative_to(REPO_ROOT) else ext_path),
                    str(kemenkum_path.relative_to(REPO_ROOT) if kemenkum_path.is_relative_to(REPO_ROOT) else kemenkum_path),
                ],
            },
            "model": stage2_full,
            "hurdle_stage1": stage1_full,
            "job_family_calibration": jf_full,
            "overdispersion": overdispersion,
            "validation": {
                "protocol": "leak_free_group_kfold_5_parent_unit_global_norm",
                "oof_ptn_5fold_v4_ext2026": oof_v4_metrics,
                "ext2026_v3_ext2026_insample_ref": compute_allocation_metrics(
                    y_ext, pred_ext_v3, "Ext2026 in-sample v3-ext2026"
                ),
                "pustakawan_44_oof_v4_ext2026": p44_oof_metrics,
                "pustakawan_44_v3_ext2026_insample_ref": p44_v3_metrics,
                "kemenkum_oof_v4_ext2026": compute_allocation_metrics(
                    y_kemenkum, pred_kemenkum_oof, "Kemenkum out-of-agency v4-ext2026"
                ),
                "kemenkum_insample_v4_ext2026": compute_allocation_metrics(
                    y_kemenkum, pred_kemenkum_insample, "Kemenkum in-sample v4-ext2026"
                ),
                "kemenkum_insample_v3_ext2026_ref": compute_allocation_metrics(
                    y_kemenkum, pred_kmk_v3, "Kemenkum in-sample v3-ext2026"
                ),
            },
        }
    )
    target_out.parent.mkdir(parents=True, exist_ok=True)
    target_out.write_text(json.dumps(artifact, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return artifact


def main() -> None:
    artifact = build_and_evaluate_ext2026_v4_artifact()
    validation = artifact["validation"]

    def _fmt(name: str, metrics: dict[str, Any]) -> str:
        return (
            f"  {name:28s}: MME={metrics['median_mult_error']:.4f} | <=2x={metrics['within_2x_pct']:5.1f}% "
            f"| RMSLE={metrics['rmsle']:.4f} | rho={metrics['spearman']:.4f} "
            f"| sum={metrics['predicted_total']:.1f}/{metrics['actual_total']:.0f}"
        )

    print("=== allocation/4.0.0-ext2026 (Leak-Free OOF-PTN & Out-of-Agency Kemenkum) ===")
    print(_fmt("Ext2026 OOF v4-ext2026", validation["oof_ptn_5fold_v4_ext2026"]))
    oof_meta = validation["oof_ptn_5fold_v4_ext2026"]
    print(
        f"  OOF CI95+ cov={oof_meta['coverage95_positive']:.4f} "
        f"(low={oof_meta['lower_miss_rate_positive']:.4f}, high={oof_meta['upper_miss_rate_positive']:.4f})"
    )
    print(_fmt("P44 OOF v4-ext2026", validation["pustakawan_44_oof_v4_ext2026"]))
    print(_fmt("Kemenkum OOF v4-ext2026", validation["kemenkum_oof_v4_ext2026"]))
    print(_fmt("Kemenkum in-sample v4", validation["kemenkum_insample_v4_ext2026"]))


if __name__ == "__main__":
    main()
