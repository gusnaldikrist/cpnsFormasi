"""Calibration backtest suite: LOFO, LOIO, family check, tau sensitivity (ticket 04).

Strict out-of-sample protocol over competitive historical formations
($M > 3k$ among passing-grade participants): every held-out formation is
predicted from a model refit without it (LOFO) or without its whole agency
(LOIO, mirroring Tier B/C targets). Observed cutoffs retain carry-over
participants (historical rank), while training remains 2024-only hygiene.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .constants import PG_FLOOR, PG_TKP, PG_TIU, PG_TWK, SCORE_CEILING
from .fast_backtest import (
    FastBacktestContext,
    FastPooledScores,
    SufficientFoldFitter,
    simulate_backtest_row_fast,
    target_parameter_row_fast,
)
from .model_eb import (
    DEFAULT_TAU,
    aggregate_hygiene,
    fit_eb_model,
    fit_from_aggregates,
    load_training_frames,
    target_parameters,
)
from .simulate import simulate_eb_cutoffs

BRIER_THRESHOLDS = (380, 400, 420, 440)
EX_ANTE_RATIO_THRESHOLD = 8.0


def crps_empirical(samples: np.ndarray, observed: float) -> float:
    """Exact CRPS of an empirical predictive distribution at ``observed``."""
    values = np.sort(np.asarray(samples, dtype=float))
    n = len(values)
    if n == 0:
        raise ValueError("CRPS needs at least one sample")
    mean_abs = float(np.mean(np.abs(values - observed)))
    ranks = np.arange(1, n + 1, dtype=float)
    pairwise_mean = float((2.0 / (n * n)) * np.sum((2.0 * ranks - n - 1.0) * values))
    return mean_abs - 0.5 * pairwise_mean


def assess_calibration(
    loio_coverage80: float, lofo_coverage80: float | None = None
) -> dict[str, Any]:
    """Invalidation status from LOIO (primary) and LOFO 80% PI coverage."""
    reasons: list[str] = []
    status = "ok"
    if loio_coverage80 < 0.65 or loio_coverage80 > 0.95:
        status = "invalid"
        reasons.append(f"LOIO 80% PI coverage {loio_coverage80:.3f} outside [0.65, 0.95]")
    elif not (0.75 <= loio_coverage80 <= 0.85):
        status = "warning"
        reasons.append(f"LOIO 80% PI coverage {loio_coverage80:.3f} outside target [0.75, 0.85]")
    if lofo_coverage80 is not None and not (0.75 <= lofo_coverage80 <= 0.85) and status != "invalid":
        status = "warning"
        reasons.append(f"LOFO 80% PI coverage {lofo_coverage80:.3f} outside target [0.75, 0.85]")
    return {
        "status": status,
        "reasons": reasons,
        "loio_coverage80": float(loio_coverage80),
        "lofo_coverage80": float(lofo_coverage80) if lofo_coverage80 is not None else None,
    }


def observed_cutoffs(per_formation: pd.DataFrame, participants: pd.DataFrame) -> pd.DataFrame:
    """Actual historical cutoffs from all-years PG ranks (carry-over retained)."""
    scoped = participants[participants["formation_key"].isin(set(per_formation["formation_key"]))].copy()
    is_pg = (
        scoped[["twk", "tiu", "tkp", "total"]].notna().all(axis=1)
        & (scoped["twk"] >= PG_TWK)
        & (scoped["tiu"] >= PG_TIU)
        & (scoped["tkp"] >= PG_TKP)
        & (scoped["total"] >= PG_FLOOR)
    )
    pg_totals = scoped.loc[is_pg].groupby("formation_key")["total"].apply(list)
    n_input = scoped.groupby("formation_key").size()
    rows: list[dict[str, Any]] = []
    for formation in per_formation.itertuples(index=False):
        record = formation._asdict()
        key = str(record["formation_key"])
        kuota = int(record["kuota_formasi"])
        totals = np.sort(np.asarray(pg_totals.get(key, []), dtype=float))[::-1]
        m_pg = int(len(totals))
        c_obs = float(totals[3 * kuota - 1]) if m_pg > 3 * kuota else np.nan
        n_in = int(n_input.get(key, 0))
        rows.append(
            {
                "formation_key": key,
                "instansi": record["instansi"],
                "kuota": kuota,
                "n_input": n_in,
                "m_pg_all": m_pg,
                "c_obs": c_obs,
                "c_obs_uncond": float(c_obs) if m_pg > 3 * kuota else float(PG_FLOOR),
                "competitive": bool(m_pg > 3 * kuota),
                "ex_ante_competitive": bool(kuota >= 1 and n_in >= EX_ANTE_RATIO_THRESHOLD * kuota),
            }
        )
    return pd.DataFrame(rows)


def _audit_for(train_per: pd.DataFrame) -> dict[str, Any]:
    return {
        "n_formasi_train": int(len(train_per)),
        "n_participants_in_scope": int(train_per["n_peserta_2024"].sum() + train_per["n_non2024"].sum()),
        "n_excluded_tahun_non2024": int(train_per["n_non2024"].sum()),
        "n_pg_scores_2024": int(train_per["n_pg_2024"].sum()),
        "n_formasi_censored_hist": int(train_per["censored_hist"].sum()),
    }


def _baseline_predictions(
    train_per: pd.DataFrame,
    train_pg_scores: dict[str, np.ndarray],
    train_obs: pd.DataFrame,
    held: pd.Series,
) -> tuple[float, float]:
    """Naive baselines: global-median cutoff and pooled applicant-ratio point."""
    competitive_obs = train_obs.loc[train_obs["competitive"], "c_obs"].dropna()
    global_median = float(np.median(competitive_obs)) if len(competitive_obs) else float(PG_FLOOR)
    pooled_scores = (
        np.concatenate(list(train_pg_scores.values())) if train_pg_scores else np.array([], dtype=float)
    )
    peserta = float(train_per["n_peserta_2024"].sum())
    hadir = float(train_per["n_hadir_2024"].sum())
    pg = float(train_per["n_pg_2024"].sum())
    p_hadir = hadir / peserta if peserta > 0 else 0.0
    p_pg = pg / hadir if hadir > 0 else 0.0
    kuota = int(held["kuota"])
    expected_m = float(held["n_input"]) * p_hadir * p_pg
    if expected_m <= 3 * kuota or len(pooled_scores) == 0:
        ratio_pred = float(PG_FLOOR)
    else:
        uniform = (expected_m - 3 * kuota + 1) / expected_m
        ratio_pred = float(np.clip(np.quantile(pooled_scores, np.clip(uniform, 0.0, 1.0)), PG_FLOOR, SCORE_CEILING))
    return global_median, ratio_pred


def _predict_heldout(
    model: Any,
    held: pd.Series,
    obs_row: pd.Series,
    train_per: pd.DataFrame,
    train_pg_scores: dict[str, np.ndarray],
    train_obs: pd.DataFrame,
    *,
    protocol: str,
    score_family: str,
    skew_alpha: float,
    tau_year: float,
    n_iterations: int,
    seed: int,
) -> dict[str, Any]:
    key = str(held["formation_key"]) if "formation_key" in held.index else str(held.name)
    target = pd.DataFrame(
        [
            {
                "target_uuid": key,
                "instansi": held["instansi"],
                "jabatan": held["jabatan_formasi"],
                "nama_pendidikan": held["pendidikan_syarat"],
                "lokasi_formasi": held.get("lokasi_formasi", ""),
                "kota_kab_formasi": held.get("kota_kab_formasi"),
            }
        ]
    )
    params = target_parameters(model, target)
    tier = str(params.iloc[0]["evidence_tier"])
    scenario = pd.DataFrame(
        [
            {
                "target_uuid": key,
                "formation_key": key,
                "instansi": held["instansi"],
                "jabatan": held["jabatan_formasi"],
                "lokasi_formasi": held.get("lokasi_formasi", ""),
                "nama_pendidikan": held["pendidikan_syarat"],
                "kuota": int(obs_row["kuota"]),
                "scenario": "backtest",
                "evidence_tier": tier,
                "n_point": float(obs_row["n_input"]),
                "n_low": float(obs_row["n_input"]),
                "n_high": float(obs_row["n_input"]),
            }
        ]
    )
    samples: dict[str, np.ndarray] = {}
    prediction = simulate_eb_cutoffs(
        scenario,
        params,
        tau_year=tau_year,
        n_iterations=n_iterations,
        seed=seed,
        score_family=score_family,
        skew_alpha=skew_alpha,
        cutoff_samples=samples,
    ).iloc[0]
    global_median, ratio_pred = _baseline_predictions(train_per, train_pg_scores, train_obs, obs_row)
    c_obs = float(obs_row["c_obs_uncond"]) if "c_obs_uncond" in obs_row.index else float(obs_row["c_obs"])
    record: dict[str, Any] = {
        "protocol": protocol,
        "score_family": score_family,
        "formation_key": key,
        "instansi": held["instansi"],
        "job_family": str(prediction["job_family"]),
        "breadth": str(prediction["breadth"]),
        "evidence_tier": tier,
        "kuota": int(obs_row["kuota"]),
        "n_input": int(obs_row["n_input"]),
        "m_pg_all": int(obs_row["m_pg_all"]),
        "c_obs": c_obs,
        "mu": float(prediction["mu"]),
        "crps_model": crps_empirical(samples[f"{key}|backtest"], c_obs),
        "base_median_pred": global_median,
        "base_ratio_pred": ratio_pred,
        "crps_base_median": abs(c_obs - global_median),
        "crps_base_ratio": abs(c_obs - ratio_pred),
    }
    for column in (
        "cutoff_p05", "cutoff_p10", "cutoff_p50", "cutoff_p75",
        "cutoff_p80", "cutoff_p90", "cutoff_p95",
    ):
        record[column] = float(prediction[column])
    for threshold in BRIER_THRESHOLDS:
        record[f"p_lolos_{threshold}"] = float(prediction[f"p_lolos_{threshold}"])
    return record


def _predict_heldout_fast(
    model: Any,
    held: pd.Series,
    obs_row: pd.Series,
    key: str,
    context: FastBacktestContext,
    *,
    seed: int,
    removed_sorted: np.ndarray,
) -> dict[str, Any]:
    """Fast equivalent of ``_predict_heldout`` for one held-out formation."""
    param = target_parameter_row_fast(
        model,
        target_uuid=key,
        instansi=held["instansi"],
        jabatan=held["jabatan_formasi"],
        nama_pendidikan=held["pendidikan_syarat"],
        lokasi_formasi=held.get("lokasi_formasi", ""),
        kota_kab_formasi=held.get("kota_kab_formasi"),
    )
    kuota = int(obs_row["kuota"])
    result = simulate_backtest_row_fast(
        kuota=kuota,
        n_input=int(obs_row["n_input"]),
        params=param,
        tau_year=context.tau_year,
        delta_year=0.0,
        score_family=context.score_family,
        skew_alpha=context.skew_alpha,
        n_iterations=context.n_iterations,
        seed=seed,
        thresholds=BRIER_THRESHOLDS,
    )
    expected_m = float(obs_row["n_input"]) * context.p_hadir * context.p_pg
    if expected_m <= 3 * kuota or context.pooled_scores.total_n - len(removed_sorted) <= 0:
        ratio_pred = float(PG_FLOOR)
    else:
        uniform = (expected_m - 3 * kuota + 1) / expected_m
        quantile = context.pooled_scores.quantile_with_removed(float(np.clip(uniform, 0.0, 1.0)), removed_sorted)
        ratio_pred = (
            float(np.clip(quantile, PG_FLOOR, SCORE_CEILING)) if quantile is not None else float(PG_FLOOR)
        )
    c_obs = float(obs_row["c_obs_uncond"]) if "c_obs_uncond" in obs_row.index else float(obs_row["c_obs"])
    record: dict[str, Any] = {
        "protocol": context.protocol,
        "score_family": context.score_family,
        "formation_key": key,
        "instansi": held["instansi"],
        "job_family": str(param["job_family"]),
        "breadth": str(param["breadth"]),
        "evidence_tier": str(param["evidence_tier"]),
        "kuota": kuota,
        "n_input": int(obs_row["n_input"]),
        "m_pg_all": int(obs_row["m_pg_all"]),
        "c_obs": c_obs,
        "mu": float(param["mu"]),
        "crps_model": crps_empirical(result["cutoff_samples"], c_obs),
        "base_median_pred": context.global_median,
        "base_ratio_pred": ratio_pred,
        "crps_base_median": abs(c_obs - context.global_median),
        "crps_base_ratio": abs(c_obs - ratio_pred),
    }
    quantile_names = ("cutoff_p05", "cutoff_p10", "cutoff_p50", "cutoff_p75", "cutoff_p80", "cutoff_p90", "cutoff_p95")
    for name, value in zip(quantile_names, result["quantiles"]):
        record[name] = float(value)
    for threshold in BRIER_THRESHOLDS:
        record[f"p_lolos_{threshold}"] = float(result["pass_probs"][threshold])
    return record


def run_lofo_backtest(
    per_formation: pd.DataFrame,
    pg_scores: dict[str, np.ndarray],
    obs: pd.DataFrame,
    *,
    score_family: str = "normal",
    skew_alpha: float = 0.0,
    tau_year: float = 0.0,
    n_iterations: int = 2000,
    seed: int = 20261213,
    max_formations: int | None = None,
    eval_filter: str = "competitive",
    engine: str = "fast",
) -> pd.DataFrame:
    if engine not in ("fast", "reference"):
        raise ValueError("engine must be 'fast' or 'reference'")
    if eval_filter == "ex_ante":
        selected = obs.loc[obs["ex_ante_competitive"]].sort_values("formation_key")
    elif eval_filter == "all":
        selected = obs.sort_values("formation_key")
    else:
        selected = obs.loc[obs["competitive"]].sort_values("formation_key")
    if max_formations is not None:
        selected = selected.head(max_formations)
    per_by_key = per_formation.set_index("formation_key")
    obs_by_key = obs.set_index("formation_key")
    if engine == "reference":
        records: list[dict[str, Any]] = []
        for index, key in enumerate(selected["formation_key"].astype(str)):
            train_per = per_formation[per_formation["formation_key"] != key]
            train_scores = {k: v for k, v in pg_scores.items() if k != key}
            model = fit_from_aggregates(
                train_per, train_scores, _audit_for(train_per), tau_year=tau_year, estimate_skew=False
            )
            train_obs = obs_by_key.drop(index=key).reset_index()
            records.append(
                _predict_heldout(
                    model, per_by_key.loc[key], obs_by_key.loc[key], train_per, train_scores, train_obs,
                    protocol="LOFO", score_family=score_family, skew_alpha=skew_alpha,
                    tau_year=tau_year, n_iterations=n_iterations, seed=seed + index,
                )
            )
        return pd.DataFrame(records)

    fitter = SufficientFoldFitter(per_formation, pg_scores, _audit_for(per_formation))
    pooled_scores = FastPooledScores(pg_scores)
    competitive_obs = obs.loc[obs["competitive"] & obs["c_obs"].notna(), ["formation_key", "c_obs"]]
    comp_keys = competitive_obs["formation_key"].astype(str).to_numpy()
    comp_values = competitive_obs["c_obs"].astype(float).to_numpy()
    total_peserta = float(per_formation["n_peserta_2024"].sum())
    total_hadir = float(per_formation["n_hadir_2024"].sum())
    total_pg = float(per_formation["n_pg_2024"].sum())
    fast_records: list[dict[str, Any]] = []
    for index, key in enumerate(selected["formation_key"].astype(str)):
        held = per_by_key.loc[key]
        obs_row = obs_by_key.loc[key]
        model = fitter.fit([key], tau_year=tau_year, estimate_skew=False)
        comp_values_without = comp_values[comp_keys != key]
        global_median = float(np.median(comp_values_without)) if len(comp_values_without) else float(PG_FLOOR)
        peserta = total_peserta - float(held["n_peserta_2024"])
        hadir = total_hadir - float(held["n_hadir_2024"])
        pg = total_pg - float(held["n_pg_2024"])
        p_hadir = hadir / peserta if peserta > 0 else 0.0
        p_pg = pg / hadir if hadir > 0 else 0.0
        removed_sorted = pooled_scores._removed_sorted({key})
        context = FastBacktestContext(
            protocol="LOFO",
            score_family=score_family,
            skew_alpha=skew_alpha,
            tau_year=tau_year,
            n_iterations=n_iterations,
            global_median=global_median,
            p_hadir=p_hadir,
            p_pg=p_pg,
            pooled_scores=pooled_scores,
        )
        fast_records.append(
            _predict_heldout_fast(
                model, held, obs_row, key, context,
                seed=seed + index, removed_sorted=removed_sorted,
            )
        )
    return pd.DataFrame(fast_records)


def run_loio_backtest(
    per_formation: pd.DataFrame,
    pg_scores: dict[str, np.ndarray],
    obs: pd.DataFrame,
    *,
    families: tuple[str, ...] = ("normal", "skew"),
    tau_year: float = 0.0,
    n_iterations: int = 2000,
    seed: int = 20261213,
    eval_filter: str = "competitive",
    engine: str = "fast",
) -> pd.DataFrame:
    if engine not in ("fast", "reference"):
        raise ValueError("engine must be 'fast' or 'reference'")
    per_by_key = per_formation.set_index("formation_key")
    obs_by_key = obs.set_index("formation_key")
    agencies = sorted(per_formation["instansi"].astype(str).unique())
    if eval_filter == "ex_ante":
        eval_pool = obs.loc[obs["ex_ante_competitive"], "formation_key"].astype(str)
    elif eval_filter == "all":
        eval_pool = obs["formation_key"].astype(str)
    else:
        eval_pool = obs.loc[obs["competitive"], "formation_key"].astype(str)

    if engine == "reference":
        records: list[dict[str, Any]] = []
        for agency_index, agency in enumerate(agencies):
            train_per = per_formation[per_formation["instansi"].astype(str) != agency]
            train_keys = set(train_per["formation_key"].astype(str))
            train_scores = {k: v for k, v in pg_scores.items() if k in train_keys}
            train_obs = obs[obs["formation_key"].isin(train_keys)]
            held_keys = [
                key
                for key in eval_pool
                if str(per_by_key.loc[key, "instansi"]) == agency
            ]
            for family in families:
                model = fit_from_aggregates(
                    train_per, train_scores, _audit_for(train_per), tau_year=tau_year,
                    estimate_skew=(family == "skew"),
                )
                for index, key in enumerate(held_keys):
                    records.append(
                        _predict_heldout(
                            model, per_by_key.loc[key], obs_by_key.loc[key], train_per, train_scores, train_obs,
                            protocol="LOIO", score_family=family, skew_alpha=float(model.skew_alpha),
                            tau_year=tau_year, n_iterations=n_iterations,
                            seed=seed + 100_000 * agency_index + index,
                        )
                    )
        return pd.DataFrame(records)

    fitter = SufficientFoldFitter(per_formation, pg_scores, _audit_for(per_formation))
    pooled_scores = FastPooledScores(pg_scores)
    fast_records: list[dict[str, Any]] = []
    for agency_index, agency in enumerate(agencies):
        train_per = per_formation[per_formation["instansi"].astype(str) != agency]
        held_keys = [
            key for key in eval_pool if str(per_by_key.loc[key, "instansi"]) == agency
        ]
        exclude_keys = set(per_formation.loc[per_formation["instansi"].astype(str) == agency, "formation_key"].astype(str))
        train_mask = ~per_formation["formation_key"].astype(str).isin(exclude_keys)
        train_peserta = float(per_formation.loc[train_mask, "n_peserta_2024"].sum())
        train_hadir = float(per_formation.loc[train_mask, "n_hadir_2024"].sum())
        train_pg = float(per_formation.loc[train_mask, "n_pg_2024"].sum())
        p_hadir = train_hadir / train_peserta if train_peserta > 0 else 0.0
        p_pg = train_pg / train_hadir if train_hadir > 0 else 0.0
        train_obs = obs[obs["formation_key"].astype(str).isin(set(train_per["formation_key"].astype(str)))]
        competitive_obs = train_obs.loc[train_obs["competitive"], "c_obs"].dropna()
        global_median = (
            float(np.median(competitive_obs)) if len(competitive_obs) else float(PG_FLOOR)
        )
        removed_sorted = pooled_scores._removed_sorted(exclude_keys)
        for family in families:
            model = fitter.fit(
                exclude_keys, tau_year=tau_year, estimate_skew=(family == "skew")
            )
            context = FastBacktestContext(
                protocol="LOIO",
                score_family=family,
                skew_alpha=float(model.skew_alpha),
                tau_year=tau_year,
                n_iterations=n_iterations,
                global_median=global_median,
                p_hadir=p_hadir,
                p_pg=p_pg,
                pooled_scores=pooled_scores,
            )
            for index, key in enumerate(held_keys):
                fast_records.append(
                    _predict_heldout_fast(
                        model, per_by_key.loc[key], obs_by_key.loc[key], key, context,
                        seed=seed + 100_000 * agency_index + index,
                        removed_sorted=removed_sorted,
                    )
                )
    return pd.DataFrame(fast_records)


def summarize_records(records: pd.DataFrame) -> dict[str, Any]:
    """Coverage, CRPS, and Brier summaries per (protocol, family)."""
    summary: dict[str, Any] = {}
    if records.empty:
        return summary
    for (protocol, family), group in records.groupby(["protocol", "score_family"], sort=True):
        entry: dict[str, Any] = {
            "n": int(len(group)),
            "coverage80": float(np.mean((group["c_obs"] >= group["cutoff_p10"]) & (group["c_obs"] <= group["cutoff_p90"]))),
            "coverage90": float(np.mean((group["c_obs"] >= group["cutoff_p05"]) & (group["c_obs"] <= group["cutoff_p95"]))),
            "crps_model": float(group["crps_model"].mean()),
            "crps_base_median": float(group["crps_base_median"].mean()),
            "crps_base_ratio": float(group["crps_base_ratio"].mean()),
            "brier": {},
        }
        for threshold in BRIER_THRESHOLDS:
            event = (group["c_obs"] <= threshold).astype(float)
            entry["brier"][str(threshold)] = {
                "model": float(np.mean((group[f"p_lolos_{threshold}"] - event) ** 2)),
                "base_median": float(np.mean(((group["base_median_pred"] <= threshold).astype(float) - event) ** 2)),
                "base_ratio": float(np.mean(((group["base_ratio_pred"] <= threshold).astype(float) - event) ** 2)),
            }
        entry["brier_mean_model"] = float(np.mean([entry["brier"][str(t)]["model"] for t in BRIER_THRESHOLDS]))
        entry["brier_mean_base_median"] = float(
            np.mean([entry["brier"][str(t)]["base_median"] for t in BRIER_THRESHOLDS])
        )
        entry["brier_mean_base_ratio"] = float(
            np.mean([entry["brier"][str(t)]["base_ratio"] for t in BRIER_THRESHOLDS])
        )
        summary[f"{protocol}:{family}"] = entry
    return summary


def tau_sensitivity(
    scenario_rows: pd.DataFrame,
    params: pd.DataFrame,
    *,
    taus: tuple[float, ...] = (10.0, 15.0, 20.0),
    score_family: str = "normal",
    skew_alpha: float = 0.0,
    n_iterations: int = 2000,
    seed: int = 20261213,
    top_n: int = 20,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Re-simulate Base scenarios across tau; flag rank/quantile-sensitive targets."""
    frames: list[pd.DataFrame] = []
    for tau in taus:
        predictions = simulate_eb_cutoffs(
            scenario_rows, params, tau_year=float(tau), n_iterations=n_iterations, seed=seed,
            score_family=score_family, skew_alpha=skew_alpha,
        )
        predictions["tau_year"] = float(tau)
        predictions["rank_easiest"] = predictions["cutoff_p50"].rank(method="first")
        frames.append(predictions)
    long_frame = pd.concat(frames, ignore_index=True)
    flagged: list[dict[str, Any]] = []
    for uuid, group in long_frame.groupby("target_uuid", sort=True):
        p50_range = float(group["cutoff_p50"].max() - group["cutoff_p50"].min())
        in_top = (group["rank_easiest"] <= top_n).tolist()
        if p50_range >= 10.0 or len(set(in_top)) > 1:
            flagged.append(
                {
                    "target_uuid": str(uuid),
                    "instansi": str(group.iloc[0]["instansi"]),
                    "jabatan": str(group.iloc[0]["jabatan"]),
                    "p50_range": p50_range,
                    "p50_by_tau": {str(row.tau_year): float(row.cutoff_p50) for row in group.itertuples(index=False)},
                    "rank_by_tau": {str(row.tau_year): int(row.rank_easiest) for row in group.itertuples(index=False)},
                    "top_membership_varies": bool(len(set(in_top)) > 1),
                }
            )
    return long_frame, flagged


def render_report_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# SKD — Backtest Kalibrasi (LOFO/LOIO)",
        "",
        f"- Protokol evaluasi: **{report.get('eval_filter', 'ex_ante')}** (same-year `tau_year={report.get('backtest_tau_year', 0.0):.1f}`, bebas *post-outcome selection bias*)",
        f"- Status kalibrasi: **{report['calibration']['status']}**",
        f"- Alasan: {report['calibration']['reasons'] or '-'}",
        f"- Family terpilih (CRPS LOIO): **{report['family_selection']['selected']}**",
        f"- LOIO macro-average antar-instansi (bobot setara per instansi): "
        f"Cov80 = **{report.get('loio_macro', {}).get('coverage80', float('nan')):.3f}**, "
        f"CRPS = **{report.get('loio_macro', {}).get('crps_model', float('nan')):.2f}**",
        f"- Sensitivitas tau {report['sensitivity']['taus']}: {report['sensitivity']['n_sensitive']} target ter-flag "
        f"(rentang P50 ≥10 poin atau keanggotaan top-{report['sensitivity']['top_n']} berubah).",
        "",
        "| Protokol:family | n | Cov80 | Cov90 | CRPS model | CRPS median | CRPS rasio | Brier model |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, entry in sorted(report["metrics"].items()):
        lines.append(
            f"| {name} | {entry['n']} | {entry['coverage80']:.3f} | {entry['coverage90']:.3f} "
            f"| {entry['crps_model']:.2f} | {entry['crps_base_median']:.2f} | {entry['crps_base_ratio']:.2f} "
            f"| {entry['brier_mean_model']:.4f} |"
        )
    lines.append("")
    if report.get("loio_by_agency"):
        lines += [
            "## LOIO per instansi ditahan (family terpilih)",
            "",
            "| Instansi | n | Cov80 | Bias (obs-P50) | CRPS |",
            "|---|---:|---:|---:|---:|",
        ]
        for row in report["loio_by_agency"]:
            lines.append(
                f"| {row['instansi']} | {row['n']} | {row['coverage80']:.3f} | {row['bias_mean']:.1f} | {row['crps_model']:.2f} |"
            )
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    from .constants import (
        DEFAULT_ESTIMATES_CSV,
        DEFAULT_MEASURE_DB,
        DEFAULT_PREDICTIONS_2026,
        DEFAULT_PROJECTION_JSON,
        DEFAULT_SKD_DB,
        DEFAULT_TARGET_CSV,
        SCENARIO_BASE,
    )
    from .targets import (
        build_scenarios,
        load_estimates,
        load_formation_key_map,
        load_projection_factors,
        load_target_csv,
    )

    parser = argparse.ArgumentParser(description="LOFO/LOIO calibration backtest over historical SKD 2024")
    parser.add_argument("--db", type=Path, default=DEFAULT_SKD_DB)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_SKD_DB.parent)
    parser.add_argument("--n-iterations", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261213)
    parser.add_argument("--taus", default="10,15,20")
    parser.add_argument("--backtest-tau-year", type=float, default=0.0, help="same-year backtest shift sd (default 0)")
    parser.add_argument("--eval-filter", choices=("ex_ante", "all", "competitive"), default="ex_ante")
    parser.add_argument("--max-formations", type=int, default=None, help="subsample LOFO for smoke runs")
    parser.add_argument("--skip-sensitivity", action="store_true")
    args = parser.parse_args()

    formations, participants = load_training_frames(args.db)
    per_formation, pg_scores, audit = aggregate_hygiene(formations, participants)
    obs = observed_cutoffs(per_formation, participants)
    full_model = fit_eb_model(formations, participants)

    loio_records = run_loio_backtest(
        per_formation, pg_scores, obs, tau_year=args.backtest_tau_year,
        n_iterations=args.n_iterations, seed=args.seed, eval_filter=args.eval_filter,
    )
    loio_summary = summarize_records(loio_records)
    loio_crps = {
        family: loio_summary[f"LOIO:{family}"]["crps_model"]
        for family in ("normal", "skew")
        if f"LOIO:{family}" in loio_summary
    }
    selected_family = min(loio_crps, key=loio_crps.get) if loio_crps else "normal"

    lofo_records = run_lofo_backtest(
        per_formation, pg_scores, obs, score_family=selected_family,
        skew_alpha=float(full_model.skew_alpha) if selected_family == "skew" else 0.0,
        tau_year=args.backtest_tau_year, n_iterations=args.n_iterations, seed=args.seed,
        max_formations=args.max_formations, eval_filter=args.eval_filter,
    )
    all_records = pd.concat([lofo_records, loio_records], ignore_index=True)
    metrics = summarize_records(all_records)

    sensitivity_summary: dict[str, Any] = {"taus": [], "n_sensitive": 0, "flagged": []}
    sensitivity_frame = pd.DataFrame()
    if not args.skip_sensitivity:
        taus = tuple(float(part) for part in args.taus.split(",") if part.strip())
        targets, _, _ = load_target_csv(DEFAULT_TARGET_CSV)
        scenario_rows, _, _ = build_scenarios(
            targets,
            load_formation_key_map(DEFAULT_MEASURE_DB),
            load_estimates(DEFAULT_ESTIMATES_CSV),
            load_projection_factors(DEFAULT_PROJECTION_JSON)[0],
            full_model.corpus_instansi,
        )
        base_rows = scenario_rows[scenario_rows["scenario"] == SCENARIO_BASE].copy()
        params = target_parameters(full_model, targets)
        sensitivity_frame, flagged = tau_sensitivity(
            base_rows, params, taus=taus, score_family=selected_family,
            skew_alpha=float(full_model.skew_alpha) if selected_family == "skew" else 0.0,
            n_iterations=args.n_iterations, seed=args.seed,
        )
        p50_ranges = sensitivity_frame.groupby("target_uuid")["cutoff_p50"].agg(lambda values: values.max() - values.min())
        p90_ranges = sensitivity_frame.groupby("target_uuid")["cutoff_p90"].agg(lambda values: values.max() - values.min())
        sensitivity_summary = {
            "taus": list(taus),
            "top_n": 20,
            "n_targets": int(base_rows["target_uuid"].nunique()),
            "n_sensitive": int(len(flagged)),
            "flagged": flagged,
            "p50_range_median": float(p50_ranges.median()),
            "p50_range_max": float(p50_ranges.max()),
            "p90_range_median": float(p90_ranges.median()),
            "p90_range_max": float(p90_ranges.max()),
        }

    selected_loio = loio_records[loio_records["score_family"] == selected_family].copy()
    selected_loio["coverage80_hit"] = (
        (selected_loio["c_obs"] >= selected_loio["cutoff_p10"])
        & (selected_loio["c_obs"] <= selected_loio["cutoff_p90"])
    ).astype(float)
    selected_loio["bias"] = selected_loio["c_obs"] - selected_loio["cutoff_p50"]
    loio_by_agency = [
        {
            "instansi": str(name),
            "n": int(len(group)),
            "coverage80": float(group["coverage80_hit"].mean()),
            "bias_mean": float(group["bias"].mean()),
            "crps_model": float(group["crps_model"].mean()),
        }
        for name, group in selected_loio.groupby("instansi", sort=True)
    ]
    loio_macro = {
        "n_agencies": int(len(loio_by_agency)),
        "coverage80": float(np.mean([row["coverage80"] for row in loio_by_agency])) if loio_by_agency else float("nan"),
        "crps_model": float(np.mean([row["crps_model"] for row in loio_by_agency])) if loio_by_agency else float("nan"),
        "bias_mean": float(np.mean([row["bias_mean"] for row in loio_by_agency])) if loio_by_agency else float("nan"),
    }
    calibration = assess_calibration(
        loio_macro["coverage80"] if loio_by_agency else metrics[f"LOIO:{selected_family}"]["coverage80"],
        metrics.get(f"LOFO:{selected_family}", {}).get("coverage80"),
    )

    report: dict[str, Any] = {
        "n_iterations": args.n_iterations,
        "seed": args.seed,
        "tau_default": DEFAULT_TAU,
        "backtest_tau_year": float(args.backtest_tau_year),
        "eval_filter": args.eval_filter,
        "training_counts": audit,
        "n_competitive_formations": int(obs["competitive"].sum()),
        "n_ex_ante_competitive_formations": int(obs["ex_ante_competitive"].sum()),
        "loio_by_agency": loio_by_agency,
        "loio_macro": loio_macro,
        "metrics": metrics,
        "family_selection": {"selected": selected_family, "loio_crps": loio_crps, "default_family": selected_family},
        "calibration": calibration,
        "sensitivity": sensitivity_summary,
        "predictions_2026_default": str(DEFAULT_PREDICTIONS_2026),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_records.to_csv(args.out_dir / "backtest_results.csv", index=False)
    if not sensitivity_frame.empty:
        sensitivity_frame.to_csv(args.out_dir / "tau_sensitivity.csv", index=False)
    (args.out_dir / "backtest_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    (args.out_dir / "backtest_report.md").write_text(render_report_markdown(report), encoding="utf-8")
    print(
        json.dumps(
            {
                "calibration_status": calibration["status"],
                "selected_family": selected_family,
                "metrics": {name: {k: entry[k] for k in ("n", "coverage80", "coverage90", "crps_model")} for name, entry in metrics.items()},
                "n_sensitive_tau": sensitivity_summary["n_sensitive"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
