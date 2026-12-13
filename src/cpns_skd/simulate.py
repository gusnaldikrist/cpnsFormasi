"""Deterministic baseline Monte Carlo cutoff simulator (exact Beta trick).

Baseline scope (ticket 01): each observed 2024 S-1/UMUM formation is
re-simulated from its own historical counts. Attendance and passing-grade
rates are fixed point estimates from ``Rekap_Formasi``; the conditional
score distribution F_j is the empirical distribution of passing-grade
totals for that formation, falling back to the pooled distribution when a
formation has no passing-grade scores. Hierarchical shrinkage, cross-year
shift, and 2026 applicant scenarios are later tickets.

For B iterations: H ~ Binomial(N, p_hadir), M ~ Binomial(H, p_PG).
If M <= 3k the cutoff is the PG floor (311). Otherwise the (M-3k+1)-th
order statistic of M iid scores is exactly Beta(M-3k+1, 3k) in quantile
space, so C = clip(F_j^{-1}(U), 311, 550) with U from that Beta.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy import stats

from .constants import (
    BASELINE_EVIDENCE_TIER,
    BASELINE_SCENARIO,
    DEFAULT_PREDICTIONS,
    DEFAULT_SCORE_GRID,
    DEFAULT_SKD_DB,
    PG_FLOOR,
    PG_TKP,
    PG_TIU,
    PG_TWK,
    SCORE_CEILING,
)

REQUIRED_FORMATION_COLUMNS = [
    "formation_key",
    "instansi",
    "jabatan_formasi",
    "lokasi_formasi",
    "jenis_formasi",
    "jenjang_pendidikan",
    "kuota_formasi",
    "jml_peserta",
    "hadir",
    "lolos_pg_jml",
]


def _validate_formations(formations: pd.DataFrame) -> None:
    missing = [name for name in REQUIRED_FORMATION_COLUMNS if name not in formations.columns]
    if missing:
        raise ValueError(f"missing required formation columns: {missing}")
    for column in ("kuota_formasi", "jml_peserta", "hadir", "lolos_pg_jml"):
        values = pd.to_numeric(formations[column], errors="raise")
        if (values < 0).any():
            raise ValueError(f"{column} must be >= 0")
        if (values % 1 != 0).any():
            raise ValueError(f"{column} must be integer-valued")
    if (pd.to_numeric(formations["kuota_formasi"]) < 1).any():
        raise ValueError("kuota_formasi must be >= 1 for simulation; filter k < 1 before calling")


def simulate_baseline_cutoffs(
    formations: pd.DataFrame,
    pg_scores_by_formation: Mapping[str, Sequence[float] | np.ndarray],
    pooled_pg_scores: Sequence[float] | np.ndarray,
    *,
    n_iterations: int = 10_000,
    seed: int = 20261213,
    score_grid: Sequence[int] = DEFAULT_SCORE_GRID,
) -> pd.DataFrame:
    """Simulate cutoff quantiles and grid pass probabilities for each formation."""
    if n_iterations < 1:
        raise ValueError("n_iterations must be >= 1")
    _validate_formations(formations)
    pooled = np.asarray(pooled_pg_scores, dtype=float)
    pooled = pooled[np.isfinite(pooled)]
    if len(pooled) == 0:
        raise ValueError("no passing-grade scores available for the pooled fallback distribution")

    rng = np.random.default_rng(seed)
    grid = [int(score) for score in score_grid]
    rows: list[dict[str, object]] = []

    for formation in formations.itertuples(index=False):
        record = formation._asdict()
        key = str(record["formation_key"])
        kuota = int(record["kuota_formasi"])
        n_input = int(record["jml_peserta"])
        hadir = int(record["hadir"])
        lolos_pg = int(record["lolos_pg_jml"])
        p_hadir = float(np.clip(hadir / n_input, 0.0, 1.0)) if n_input > 0 else 0.0
        p_pg = float(np.clip(lolos_pg / hadir, 0.0, 1.0)) if hadir > 0 else 0.0

        own_scores = np.asarray(pg_scores_by_formation.get(key, []), dtype=float)
        own_scores = own_scores[np.isfinite(own_scores)]
        if len(own_scores) > 0:
            scores = own_scores
            score_source = "formation_empirical"
        else:
            scores = pooled
            score_source = "pooled_global_fallback"

        hadir_draws = rng.binomial(n_input, p_hadir, size=n_iterations)
        pg_draws = rng.binomial(hadir_draws, p_pg)
        cutoffs = np.full(n_iterations, float(PG_FLOOR))
        competitive = pg_draws > 3 * kuota
        if competitive.any():
            uniform_draws = rng.beta(pg_draws[competitive] - 3 * kuota + 1, 3 * kuota)
            simulated = np.quantile(scores, uniform_draws, method="linear")
            cutoffs[competitive] = np.clip(simulated, PG_FLOOR, SCORE_CEILING)

        quantiles = np.quantile(cutoffs, [0.50, 0.75, 0.80, 0.90], method="linear")
        row: dict[str, object] = {
            "formation_key": key,
            "instansi": record["instansi"],
            "jabatan_formasi": record["jabatan_formasi"],
            "lokasi_formasi": record["lokasi_formasi"],
            "jenis_formasi": record["jenis_formasi"],
            "jenjang_pendidikan": record["jenjang_pendidikan"],
            "kuota": kuota,
            "n_input": n_input,
            "p_hadir": p_hadir,
            "p_pg": p_pg,
            "n_pg_scores_hist": int(len(own_scores)),
            "score_source": score_source,
            "scenario": BASELINE_SCENARIO,
            "evidence_tier": BASELINE_EVIDENCE_TIER,
            "cutoff_p50": float(quantiles[0]),
            "cutoff_p75": float(quantiles[1]),
            "cutoff_p80": float(quantiles[2]),
            "cutoff_p90": float(quantiles[3]),
        }
        for score in grid:
            row[f"p_lolos_{score}"] = float(np.mean(cutoffs <= score))
        rows.append(row)

    return pd.DataFrame(rows)


SCENARIO_REQUIRED_COLUMNS = [
    "target_uuid",
    "formation_key",
    "instansi",
    "jabatan",
    "lokasi_formasi",
    "nama_pendidikan",
    "kuota",
    "scenario",
    "evidence_tier",
    "n_point",
    "n_low",
    "n_high",
]


def _draw_applicant_counts(
    rng: np.random.Generator, n_point: float, n_low: float, n_high: float, size: int
) -> np.ndarray:
    """Draw applicant counts matching a scenario interval.

    A degenerate interval (low == high, e.g. a FinalBKN exact count) is a
    fixed count; otherwise draws are Normal(point, (high-low)/3.92)
    clipped at zero and rounded, treating the interval as approx. 95%.
    """
    if n_high == n_low:
        return np.full(size, int(round(n_point)), dtype=int)
    sigma = (n_high - n_low) / 3.92
    draws = rng.normal(n_point, sigma, size=size)
    return np.clip(np.rint(draws), 0, None).astype(int)


def simulate_scenario_cutoffs(
    scenario_rows: pd.DataFrame,
    pooled_pg_scores: Sequence[float] | np.ndarray,
    *,
    p_hadir: float,
    p_pg: float,
    n_iterations: int = 10_000,
    seed: int = 20261213,
    score_grid: Sequence[int] = DEFAULT_SCORE_GRID,
) -> pd.DataFrame:
    """Simulate cutoffs for 2026 target x applicant-scenario rows.

    Baseline for ticket 02: pooled historical passing-grade score
    distribution and pooled attendance/PG rates for every target;
    per-stratum Empirical Bayes refinement is ticket 03.
    """
    if n_iterations < 1:
        raise ValueError("n_iterations must be >= 1")
    if not (0.0 <= p_hadir <= 1.0 and 0.0 <= p_pg <= 1.0):
        raise ValueError("p_hadir and p_pg must be within [0, 1]")
    missing = [name for name in SCENARIO_REQUIRED_COLUMNS if name not in scenario_rows.columns]
    if missing:
        raise ValueError(f"missing required scenario columns: {missing}")
    if (pd.to_numeric(scenario_rows["kuota"]) < 1).any():
        raise ValueError("kuota must be >= 1 for every scenario row")
    for column in ("n_point", "n_low", "n_high"):
        if (pd.to_numeric(scenario_rows[column]) < 0).any():
            raise ValueError(f"{column} must be >= 0")
    if (
        (scenario_rows["n_low"] > scenario_rows["n_point"]) | (scenario_rows["n_point"] > scenario_rows["n_high"])
    ).any():
        raise ValueError("scenario intervals must satisfy n_low <= n_point <= n_high")

    pooled = np.asarray(pooled_pg_scores, dtype=float)
    pooled = pooled[np.isfinite(pooled)]
    if len(pooled) == 0:
        raise ValueError("no passing-grade scores available for the pooled distribution")

    rng = np.random.default_rng(seed)
    grid = [int(score) for score in score_grid]
    rows: list[dict[str, object]] = []
    for record in scenario_rows.itertuples(index=False):
        row_in = record._asdict()
        kuota = int(row_in["kuota"])
        applicant_draws = _draw_applicant_counts(
            rng, float(row_in["n_point"]), float(row_in["n_low"]), float(row_in["n_high"]), n_iterations
        )
        hadir_draws = rng.binomial(applicant_draws, p_hadir)
        pg_draws = rng.binomial(hadir_draws, p_pg)
        cutoffs = np.full(n_iterations, float(PG_FLOOR))
        competitive = pg_draws > 3 * kuota
        if competitive.any():
            uniform_draws = rng.beta(pg_draws[competitive] - 3 * kuota + 1, 3 * kuota)
            simulated = np.quantile(pooled, uniform_draws, method="linear")
            cutoffs[competitive] = np.clip(simulated, PG_FLOOR, SCORE_CEILING)

        quantiles = np.quantile(cutoffs, [0.50, 0.75, 0.80, 0.90], method="linear")
        row: dict[str, object] = {
            "target_uuid": row_in["target_uuid"],
            "formation_key": row_in["formation_key"],
            "instansi": row_in["instansi"],
            "jabatan": row_in["jabatan"],
            "lokasi_formasi": row_in["lokasi_formasi"],
            "nama_pendidikan": row_in["nama_pendidikan"],
            "kuota": kuota,
            "scenario": row_in["scenario"],
            "evidence_tier": row_in["evidence_tier"],
            "n_point": float(row_in["n_point"]),
            "n_low": float(row_in["n_low"]),
            "n_high": float(row_in["n_high"]),
            "p_hadir": float(p_hadir),
            "p_pg": float(p_pg),
            "score_source": "pooled_s1_umum_hist2024",
            "cutoff_p50": float(quantiles[0]),
            "cutoff_p75": float(quantiles[1]),
            "cutoff_p80": float(quantiles[2]),
            "cutoff_p90": float(quantiles[3]),
        }
        for score in grid:
            row[f"p_lolos_{score}"] = float(np.mean(cutoffs <= score))
        rows.append(row)
    return pd.DataFrame(rows)


EB_REQUIRED_PARAM_COLUMNS = [
    "target_uuid",
    "job_family",
    "breadth",
    "evidence_tier",
    "mu",
    "sigma",
    "sigma_inst_extra",
    "hadir_alpha",
    "hadir_beta",
    "pg_alpha",
    "pg_beta",
]


def simulate_eb_cutoffs(
    scenario_rows: pd.DataFrame,
    target_params: pd.DataFrame,
    *,
    tau_year: float = 15.0,
    delta_year: float = 0.0,
    n_iterations: int = 10_000,
    seed: int = 20261213,
    score_grid: Sequence[int] = DEFAULT_SCORE_GRID,
    score_family: str = "normal",
    skew_alpha: float = 0.0,
    cutoff_samples: dict[str, np.ndarray] | None = None,
) -> pd.DataFrame:
    """Hierarchical EB simulation for 2026 target x scenario rows (ticket 03).

    Per iteration: p_hadir/p_PG from Beta posteriors, $N$ from the scenario
    interval, agency draw for donor/new tiers, cross-year shift
    $\\delta_t \\sim N(0, \\tau^2)$ for every tier, then the exact Beta
    order-statistic trick through $F_j$ clipped to [311, 550]. The score
    family is a truncated normal by default; ``"skew"`` uses a skew-normal
    reparameterized to the same mean/sd ($\\mu_j, \\sigma_j$) with global
    shape ``skew_alpha`` (family selection is ticket 04's backtest).
    """
    if score_family not in ("normal", "skew"):
        raise ValueError("score_family must be 'normal' or 'skew'")
    if n_iterations < 1:
        raise ValueError("n_iterations must be >= 1")
    if tau_year < 0:
        raise ValueError("tau_year must be >= 0")
    missing = [name for name in SCENARIO_REQUIRED_COLUMNS if name not in scenario_rows.columns]
    if missing:
        raise ValueError(f"missing required scenario columns: {missing}")
    missing_params = [name for name in EB_REQUIRED_PARAM_COLUMNS if name not in target_params.columns]
    if missing_params:
        raise ValueError(f"missing required EB parameter columns: {missing_params}")
    if target_params["target_uuid"].duplicated().any():
        raise ValueError("duplicate target_uuid in EB parameters")
    params = target_params.set_index("target_uuid")
    missing_uuids = sorted(set(scenario_rows["target_uuid"].astype(str)) - set(params.index.astype(str)))
    if missing_uuids:
        raise ValueError(f"missing EB parameters for targets: {missing_uuids[:5]}")
    if (pd.to_numeric(scenario_rows["kuota"]) < 1).any():
        raise ValueError("kuota must be >= 1 for every scenario row")
    if (
        (scenario_rows["n_low"] > scenario_rows["n_point"]) | (scenario_rows["n_point"] > scenario_rows["n_high"])
    ).any():
        raise ValueError("scenario intervals must satisfy n_low <= n_point <= n_high")

    rng = np.random.default_rng(seed)
    grid = [int(score) for score in score_grid]
    rows: list[dict[str, object]] = []
    for record in scenario_rows.itertuples(index=False):
        row_in = record._asdict()
        param = params.loc[str(row_in["target_uuid"])]
        kuota = int(row_in["kuota"])
        applicant_draws = _draw_applicant_counts(
            rng, float(row_in["n_point"]), float(row_in["n_low"]), float(row_in["n_high"]), n_iterations
        )
        p_hadir_draws = rng.beta(float(param["hadir_alpha"]), float(param["hadir_beta"]), size=n_iterations)
        p_pg_draws = rng.beta(float(param["pg_alpha"]), float(param["pg_beta"]), size=n_iterations)
        hadir_draws = rng.binomial(applicant_draws, p_hadir_draws)
        pg_draws = rng.binomial(hadir_draws, p_pg_draws)

        mu_draws = np.full(n_iterations, float(param["mu"]), dtype=float)
        sigma_inst_extra = float(param["sigma_inst_extra"])
        if sigma_inst_extra > 0:
            mu_draws = mu_draws + rng.normal(0.0, sigma_inst_extra, size=n_iterations)
        tau_formation = float(param.get("tau_formation", 0.0)) if "tau_formation" in param.index else 0.0
        if tau_formation > 0:
            mu_draws = mu_draws + rng.normal(0.0, tau_formation, size=n_iterations)
        if tau_year > 0 or delta_year != 0.0:
            mu_draws = mu_draws + rng.normal(delta_year, tau_year, size=n_iterations)

        cutoffs = np.full(n_iterations, float(PG_FLOOR))
        competitive = pg_draws > 3 * kuota
        if competitive.any():
            uniform_draws = rng.beta(pg_draws[competitive] - 3 * kuota + 1, 3 * kuota)
            clipped_uniform = np.clip(uniform_draws, 1e-9, 1 - 1e-9)
            if score_family == "skew" and skew_alpha != 0.0:
                delta = skew_alpha / np.sqrt(1.0 + skew_alpha**2)
                scale = float(param["sigma"]) / np.sqrt(1.0 - 2.0 * delta**2 / np.pi)
                loc = mu_draws[competitive] - scale * delta * np.sqrt(2.0 / np.pi)
                simulated = stats.skewnorm.ppf(clipped_uniform, skew_alpha, loc=loc, scale=scale)
            else:
                simulated = mu_draws[competitive] + float(param["sigma"]) * stats.norm.ppf(clipped_uniform)
            cutoffs[competitive] = np.clip(simulated, PG_FLOOR, SCORE_CEILING)

        quantiles = np.quantile(cutoffs, [0.05, 0.10, 0.50, 0.75, 0.80, 0.90, 0.95], method="linear")
        if cutoff_samples is not None:
            cutoff_samples[f"{row_in['target_uuid']}|{row_in['scenario']}"] = cutoffs.copy()
        row: dict[str, object] = {
            "target_uuid": row_in["target_uuid"],
            "formation_key": row_in["formation_key"],
            "instansi": row_in["instansi"],
            "jabatan": row_in["jabatan"],
            "lokasi_formasi": row_in["lokasi_formasi"],
            "nama_pendidikan": row_in["nama_pendidikan"],
            "kuota": kuota,
            "scenario": row_in["scenario"],
            "evidence_tier": row_in["evidence_tier"],
            "job_family": param["job_family"],
            "breadth": param["breadth"],
            "mu": float(param["mu"]),
            "sigma": float(param["sigma"]),
            "sigma_inst_extra": sigma_inst_extra,
            "tau_formation": tau_formation,
            "tau_year": float(tau_year),
            "score_family": score_family,
            "n_point": float(row_in["n_point"]),
            "n_low": float(row_in["n_low"]),
            "n_high": float(row_in["n_high"]),
            "cutoff_p05": float(quantiles[0]),
            "cutoff_p10": float(quantiles[1]),
            "cutoff_p50": float(quantiles[2]),
            "cutoff_p75": float(quantiles[3]),
            "cutoff_p80": float(quantiles[4]),
            "cutoff_p90": float(quantiles[5]),
            "cutoff_p95": float(quantiles[6]),
        }
        for score in grid:
            row[f"p_lolos_{score}"] = float(np.mean(cutoffs <= score))
        rows.append(row)
    return pd.DataFrame(rows)


def load_historical_formations(connection: duckdb.DuckDBPyConnection) -> tuple[pd.DataFrame, dict[str, np.ndarray], np.ndarray, int]:
    """Load S-1/UMUM formations and passing-grade score totals from the SKD DB."""
    formations = connection.execute(
        """
        SELECT file_sha256, formasi_id, instansi, jabatan_formasi, lokasi_formasi,
               jenis_formasi, jenjang_pendidikan, kuota_formasi,
               jml_peserta, hadir, lolos_pg_jml
        FROM skd_hist_formasi
        ORDER BY instansi, jabatan_formasi, lokasi_formasi, formasi_id, file_sha256
        """
    ).df()
    if formations.empty:
        raise ValueError("skd_hist_formasi is empty; run ingest first")

    is_umum = formations["jenis_formasi"].astype(str).str.strip().str.upper() == "UMUM"
    is_s1 = formations["jenjang_pendidikan"].astype(str).str.upper().str.contains("S-1", regex=False)
    formations = formations[is_umum & is_s1].copy()
    skipped_nonpositive_k = int((formations["kuota_formasi"] < 1).sum())
    formations = formations[formations["kuota_formasi"] >= 1].copy()
    if formations.empty:
        raise ValueError("no S-1/UMUM formations with kuota >= 1 in skd_hist_formasi")
    formations["formation_key"] = formations["file_sha256"].astype(str).str[:12] + "|" + formations["formasi_id"].astype(str)

    scores_frame = connection.execute(
        """
        SELECT file_sha256, formasi_id, total
        FROM skd_hist_peserta_anon
        WHERE twk >= ? AND tiu >= ? AND tkp >= ? AND total >= ?
        """,
        [PG_TWK, PG_TIU, PG_TKP, PG_FLOOR],
    ).df()
    pooled = scores_frame["total"].to_numpy(dtype=float) if not scores_frame.empty else np.array([], dtype=float)
    by_formation: dict[str, np.ndarray] = {}
    if not scores_frame.empty:
        scores_frame["formation_key"] = (
            scores_frame["file_sha256"].astype(str).str[:12] + "|" + scores_frame["formasi_id"].astype(str)
        )
        for key, group in scores_frame.groupby("formation_key", sort=False):
            by_formation[str(key)] = group["total"].to_numpy(dtype=float)
    return formations, by_formation, pooled, skipped_nonpositive_k


def main() -> None:
    parser = argparse.ArgumentParser(description="Baseline SKD cutoff simulation for historical S-1/UMUM formations")
    parser.add_argument("--db", type=Path, default=DEFAULT_SKD_DB)
    parser.add_argument("--out", type=Path, default=DEFAULT_PREDICTIONS)
    parser.add_argument("--n-iterations", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20261213)
    parser.add_argument("--score-grid", default=",".join(str(s) for s in DEFAULT_SCORE_GRID))
    args = parser.parse_args()
    if not args.db.exists():
        raise SystemExit(f"SKD database not found: {args.db}; run cpns_skd.ingest first")

    score_grid = tuple(int(part) for part in args.score_grid.split(",") if part.strip())
    connection = duckdb.connect(str(args.db), read_only=True)
    try:
        formations, scores_by_formation, pooled_scores, skipped = load_historical_formations(connection)
    finally:
        connection.close()

    predictions = simulate_baseline_cutoffs(
        formations,
        scores_by_formation,
        pooled_scores,
        n_iterations=args.n_iterations,
        seed=args.seed,
        score_grid=score_grid,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.out, index=False)
    print(
        json.dumps(
            {
                "out": str(args.out),
                "n_formations": int(len(predictions)),
                "n_iterations": args.n_iterations,
                "seed": args.seed,
                "skipped_kuota_nonpositive": skipped,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
