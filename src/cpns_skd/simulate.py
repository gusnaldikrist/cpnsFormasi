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
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from scipy import special, stats

from .constants import (
    BASELINE_EVIDENCE_TIER,
    BASELINE_SCENARIO,
    CARRYOVER_STRESS_RATES,
    DEFAULT_CARRYOVER_STRESS_RATE,
    DEFAULT_PREDICTIONS,
    DEFAULT_SCORE_GRID,
    DEFAULT_SKD_DB,
    PG_FLOOR,
    PG_TKP,
    PG_TIU,
    PG_TWK,
    SCORE_CEILING,
)

Z95 = 1.959963984540054
_SKEW_PPF_TABLES: dict[float, tuple[np.ndarray, np.ndarray]] = {}
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


def _skewnorm_cdf_vector(x: np.ndarray, skew_alpha: float) -> np.ndarray:
    return special.ndtr(x) - 2.0 * special.owens_t(x, skew_alpha)


def _skewnorm_pdf_vector(x: np.ndarray, skew_alpha: float) -> np.ndarray:
    return 2.0 * np.exp(-0.5 * x * x) * _INV_SQRT_2PI * special.ndtr(skew_alpha * x)


def _skewnorm_ppf_vector(probability: np.ndarray, skew_alpha: float) -> np.ndarray:
    """Vectorized standard skew-normal quantile (cached table + Newton polish)."""
    alpha = float(skew_alpha)
    values = np.asarray(probability, dtype=float)
    if abs(alpha) < 1e-12:
        return special.ndtri(values)
    table = _SKEW_PPF_TABLES.get(alpha)
    if table is None:
        grid = np.linspace(-20.0, 20.0, 4001)
        cdf = np.maximum.accumulate(np.clip(_skewnorm_cdf_vector(grid, alpha), 0.0, 1.0))
        table = (grid, cdf)
        _SKEW_PPF_TABLES[alpha] = table
    grid, cdf = table
    index = np.clip(np.searchsorted(cdf, values, side="left"), 1, len(grid) - 1)
    left_x = grid[index - 1]
    right_x = grid[index]
    left_cdf = cdf[index - 1]
    right_cdf = cdf[index]
    width = right_cdf - left_cdf
    fraction = np.divide(
        values - left_cdf, width, out=np.zeros_like(values), where=width > 1e-300
    )
    x = left_x + np.clip(fraction, 0.0, 1.0) * (right_x - left_x)
    for _ in range(2):
        residual = _skewnorm_cdf_vector(x, alpha) - values
        density = _skewnorm_pdf_vector(x, alpha)
        step = np.divide(residual, density, out=np.zeros_like(residual), where=density > 1e-300)
        x = x - step
    return x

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


def draw_applicant_counts(
    rng: np.random.Generator, n_point: float, n_low: float, n_high: float, size: int
) -> np.ndarray:
    """Draw strictly-positive right-tailed applicant counts from a LogNormal.

    The 95% interval width on the log scale sets ``sigma`` and the point
    estimate sets the median, so the mean lies above the point (surge mass in
    the upper tail). A degenerate interval (``n_low == n_high``, e.g. a
    FinalBKN exact count) collapses deterministically to the exact integer.
    """
    if size < 1:
        raise ValueError("size must be >= 1")
    if min(n_point, n_low, n_high) < 0:
        raise ValueError("applicant interval values must be >= 0")
    if n_low > n_point or n_point > n_high:
        raise ValueError("applicant interval must satisfy n_low <= n_point <= n_high")
    if n_high == n_low:
        return np.full(size, int(round(n_point)), dtype=int)
    if n_point <= 0:
        return np.zeros(size, dtype=int)
    point = float(n_point)
    high = max(float(n_high), point)
    # Match the upper tail (97.5th percentile = n_high) directly so strongly
    # asymmetric or near-zero n_low never inflates sigma beyond n_high.
    sigma = (math.log(high) - math.log(point)) / Z95 if high > point else 0.0
    if sigma <= 1e-12:
        return np.full(size, int(round(point)), dtype=int)
    draws = rng.lognormal(mean=math.log(point), sigma=sigma, size=size)
    return np.maximum(1, np.rint(draws)).astype(int)


_draw_applicant_counts = draw_applicant_counts


_CARRYOVER_SQL = """
SELECT COUNT(*),
       COALESCE(SUM(f.skd_2023), 0),
       COALESCE(SUM(f.jml_peserta), 0),
       COALESCE(SUM(f.skd_2024), 0)
FROM skd_hist_formasi f
JOIN skd_source_file s ON s.file_sha256 = f.file_sha256
WHERE s.periode_seleksi = ?
"""


def _carryover_stats(
    source: pd.DataFrame | Path | str | duckdb.DuckDBPyConnection,
    cycle: int = 2024,
) -> dict[str, Any]:
    if isinstance(source, pd.DataFrame):
        if not {"skd_2023", "jml_peserta"}.issubset(source.columns):
            raise ValueError("carry-over rate requires columns: ['skd_2023', 'jml_peserta']")
        carryover = int(pd.to_numeric(source["skd_2023"], errors="coerce").fillna(0).sum())
        total = int(pd.to_numeric(source["jml_peserta"], errors="coerce").fillna(0).sum())
        fresh = int(pd.to_numeric(source["skd_2024"], errors="coerce").fillna(0).sum()) if "skd_2024" in source.columns else total - carryover
        n_formations = int(len(source))
    else:
        if isinstance(source, duckdb.DuckDBPyConnection):
            n_formations, carryover, total, fresh = source.execute(_CARRYOVER_SQL, [cycle]).fetchone()
        else:
            db_path = Path(source)
            if not db_path.exists():
                raise ValueError(f"SKD database not found: {db_path}")
            connection = duckdb.connect(str(db_path), read_only=True)
            try:
                n_formations, carryover, total, fresh = connection.execute(
                    _CARRYOVER_SQL, [cycle]
                ).fetchone()
            finally:
                connection.close()
        n_formations, carryover, total, fresh = (
            int(n_formations),
            int(carryover),
            int(total),
            int(fresh),
        )
    if total <= 0:
        raise ValueError("total applicants must be > 0 to compute carry-over rate")
    rate = float(np.clip(carryover / total, 0.0, 1.0))
    return {
        "pi_reuse": rate,
        "empirical_carryover_rate": rate,
        "carryover_participants": carryover,
        "fresh_participants": fresh,
        "total_participants": total,
        "n_formations": n_formations,
        "cycle": int(cycle),
        "stress_rates": list(CARRYOVER_STRESS_RATES),
        "default_stress_rate": DEFAULT_CARRYOVER_STRESS_RATE,
        "method": f"sum(skd_2023) / sum(jml_peserta) over cycle {cycle} formations",
    }


def estimate_carryover_rate(
    source: pd.DataFrame | Path | str | duckdb.DuckDBPyConnection,
    *,
    cycle: int = 2024,
) -> float:
    """Return the empirical carry-over share from the 2024 SKD corpus."""
    return float(_carryover_stats(source, cycle=cycle)["pi_reuse"])


def load_carryover_rate(
    skd_db: Path | str | pd.DataFrame | duckdb.DuckDBPyConnection = DEFAULT_SKD_DB,
    *,
    cycle: int = 2024,
) -> dict[str, Any]:
    """Audited empirical carry-over summary plus configurable stress rates."""
    return _carryover_stats(skd_db, cycle=cycle)


def load_carryover_pools(skd_db: Path) -> dict[str, np.ndarray]:
    """Load empirical 2023 carry-over (in 2024 cycle) and 2024 high-tail (>=400 P/L) pools."""
    connection = duckdb.connect(str(skd_db), read_only=True)
    try:
        frame = connection.execute(
            """
            SELECT p.tahun_skd, p.total, p.keterangan
            FROM skd_hist_peserta_anon p
            JOIN skd_hist_formasi f ON f.file_sha256 = p.file_sha256 AND f.formasi_id = p.formasi_id
            JOIN skd_source_file s ON s.file_sha256 = p.file_sha256
            WHERE s.periode_seleksi = 2024
              AND UPPER(f.jenis_formasi) = 'UMUM'
              AND UPPER(f.jenjang_pendidikan) LIKE '%S-1%'
              AND p.twk >= ? AND p.tiu >= ? AND p.tkp >= ? AND p.total >= ?
            """,
            [PG_TWK, PG_TIU, PG_TKP, PG_FLOOR],
        ).df()
    finally:
        connection.close()
    co_empirical = frame.loc[frame["tahun_skd"] == 2023, "total"].to_numpy(dtype=float)
    elite_tail = frame.loc[
        (frame["tahun_skd"] == 2024)
        & frame["keterangan"].astype(str).str.contains("P/L", na=False)
        & (frame["total"] >= 400),
        "total",
    ].to_numpy(dtype=float)
    return {
        "empirical_2023": co_empirical,
        "elite_veteran_400plus": elite_tail,
    }


def _prepare_carryover_pool(carryover_scores: Sequence[float] | np.ndarray | None) -> np.ndarray:
    if carryover_scores is None:
        raise ValueError("carryover_scores are required when pi_reuse > 0")
    pool = np.asarray(carryover_scores, dtype=float)
    pool = pool[np.isfinite(pool)]
    if len(pool) == 0:
        raise ValueError("carryover_scores cannot be empty when pi_reuse > 0")
    return np.sort(np.clip(pool, PG_FLOOR, SCORE_CEILING))


def _skew_shape(skew_alpha: float, sigma: float) -> tuple[float, float]:
    delta = skew_alpha / np.sqrt(1.0 + skew_alpha**2)
    scale = sigma / np.sqrt(1.0 - 2.0 * delta**2 / np.pi)
    return float(delta), float(scale)


def _top_r_uniform_order_stats(
    rng: np.random.Generator,
    counts: np.ndarray,
    top_r: int,
) -> np.ndarray:
    """Sample the largest ``min(n, top_r)`` Uniform(0, 1) order statistics per row.

    Uses the exact Rényi/Malmquist exponential spacing representation:
    ``U_{(n-j)} = exp(-sum_{t=0}^j E_t / (n - t))`` for ``E_t ~ Exp(1)``.
    Entries with ``j >= n`` are marked ``-1.0`` so callers can mask them out.
    """
    n_rows = len(counts)
    exponentials = rng.exponential(1.0, size=(n_rows, top_r))
    ranks = np.arange(top_r, dtype=float)[None, :]
    denominators = np.maximum(counts[:, None].astype(float) - ranks, 1.0)
    cumulative = np.cumsum(exponentials / denominators, axis=1)
    uniforms = np.exp(-cumulative)
    valid = ranks < counts[:, None]
    return np.where(valid, uniforms, -1.0)


def _conditional_mixture_cutoff(
    rng: np.random.Generator,
    *,
    rank_k: int,
    n_reuse_comp: np.ndarray,
    n_fresh_comp: np.ndarray,
    carryover_pool: np.ndarray,
    fresh_quantile_fn: Any,
) -> np.ndarray:
    """Exact conditional ``rank_k``-th largest score from realized ``(n_reuse, n_fresh)``."""
    u_co = _top_r_uniform_order_stats(rng, n_reuse_comp, rank_k)
    co_indices = np.minimum(
        len(carryover_pool) - 1,
        np.maximum(0, (u_co * len(carryover_pool)).astype(int)),
    )
    co_top = np.where(u_co >= 0.0, carryover_pool[co_indices], -np.inf)

    u_fr = _top_r_uniform_order_stats(rng, n_fresh_comp, rank_k)
    u_fr_clipped = np.clip(u_fr, 1e-12, 1.0 - 1e-12)
    fresh_scores = fresh_quantile_fn(u_fr_clipped)
    fresh_top = np.where(u_fr >= 0.0, fresh_scores, -np.inf)

    merged = np.concatenate([co_top, fresh_top], axis=1)
    cutoff_col = merged.shape[1] - rank_k
    return np.partition(merged, cutoff_col, axis=1)[:, cutoff_col]


def _simulate_cutoff_draws(
    rng: np.random.Generator,
    *,
    kuota: int,
    n_reuse_draws: np.ndarray,
    pg_fresh_draws: np.ndarray,
    fresh_mu: np.ndarray,
    fresh_sigma: float,
    carryover_pool: np.ndarray | None,
    score_family: str,
    skew_alpha: float,
) -> np.ndarray:
    total_pg = n_reuse_draws + pg_fresh_draws
    n_iterations = len(total_pg)
    cutoffs = np.full(n_iterations, float(PG_FLOOR))
    rank_k = 3 * kuota
    competitive = total_pg > rank_k
    if not competitive.any():
        return cutoffs
    m_comp = total_pg[competitive]
    mu_comp = np.asarray(fresh_mu, dtype=float)[competitive]
    if carryover_pool is not None:
        def _fresh_quantiles(u_matrix: np.ndarray) -> np.ndarray:
            if score_family == "skew" and skew_alpha != 0.0:
                delta, scale = _skew_shape(skew_alpha, fresh_sigma)
                loc = mu_comp[:, None] - scale * delta * np.sqrt(2.0 / np.pi)
                return loc + scale * _skewnorm_ppf_vector(u_matrix, skew_alpha)
            return mu_comp[:, None] + fresh_sigma * stats.norm.ppf(u_matrix)

        simulated = _conditional_mixture_cutoff(
            rng,
            rank_k=rank_k,
            n_reuse_comp=n_reuse_draws[competitive],
            n_fresh_comp=pg_fresh_draws[competitive],
            carryover_pool=carryover_pool,
            fresh_quantile_fn=_fresh_quantiles,
        )
    else:
        uniform = rng.beta(m_comp - rank_k + 1, rank_k)
        clipped = np.clip(uniform, 1e-9, 1.0 - 1e-9)
        if score_family == "skew" and skew_alpha != 0.0:
            delta, scale = _skew_shape(skew_alpha, fresh_sigma)
            loc = mu_comp - scale * delta * np.sqrt(2.0 / np.pi)
            simulated = loc + scale * _skewnorm_ppf_vector(clipped, skew_alpha)
        else:
            simulated = mu_comp + fresh_sigma * stats.norm.ppf(clipped)
    cutoffs[competitive] = np.clip(simulated, PG_FLOOR, SCORE_CEILING)
    return cutoffs


@dataclass
class MixtureResult:
    n_total: int
    kuota: int
    pi_reuse: float
    cutoff_p50: float
    cutoff_p80: float
    cutoff_p90: float
    p_lolos_fixed: float
    expected_m_reuse: float
    expected_m_fresh: float


def simulate_mixture_cutoff(
    *,
    n_total: int,
    kuota: int,
    mu_fresh: float,
    sigma_fresh: float,
    p_hadir: float,
    p_pg_fresh: float,
    pi_reuse: float,
    carryover_scores: Sequence[float] | np.ndarray | None = None,
    fixed_score: float = 440.0,
    tau_year: float = 15.0,
    delta_year: float = 0.0,
    n_iterations: int = 5_000,
    seed: int = 20261213,
) -> MixtureResult:
    """Exact two-component Monte Carlo simulation (fresh + carry-over mixture).

    Carry-over veterans pass attendance and PG deterministically and keep
    their empirical score distribution (no cross-year drift); fresh
    test-takers use Binomial attendance/PG and a Normal score distribution
    shifted by ``delta_t ~ N(delta_year, tau_year^2)``. Cutoff order
    statistics are computed through the combined mixture CDF, so ``pi_reuse
    = 0`` reduces to the fresh-only normal order-statistic simulator.
    """
    if kuota < 1:
        raise ValueError("kuota must be >= 1")
    if n_total < 0:
        raise ValueError("n_total must be >= 0")
    if not 0.0 <= pi_reuse <= 1.0:
        raise ValueError("pi_reuse must be within [0, 1]")
    if not (0.0 <= p_hadir <= 1.0 and 0.0 <= p_pg_fresh <= 1.0):
        raise ValueError("p_hadir and p_pg_fresh must be within [0, 1]")
    if n_iterations < 1:
        raise ValueError("n_iterations must be >= 1")
    if tau_year < 0:
        raise ValueError("tau_year must be >= 0")
    co_pool = _prepare_carryover_pool(carryover_scores) if pi_reuse > 0 else None

    rng = np.random.default_rng(seed)
    if pi_reuse > 0:
        n_reuse_draws = rng.binomial(n_total, pi_reuse, size=n_iterations)
    else:
        n_reuse_draws = np.zeros(n_iterations, dtype=int)
    fresh_draws = n_total - n_reuse_draws
    hadir_draws = rng.binomial(fresh_draws, p_hadir)
    pg_fresh_draws = rng.binomial(hadir_draws, p_pg_fresh)
    delta_t = (
        rng.normal(delta_year, tau_year, size=n_iterations)
        if tau_year > 0
        else np.full(n_iterations, delta_year, dtype=float)
    )
    cutoffs = _simulate_cutoff_draws(
        rng,
        kuota=kuota,
        n_reuse_draws=n_reuse_draws,
        pg_fresh_draws=pg_fresh_draws,
        fresh_mu=float(mu_fresh) + delta_t,
        fresh_sigma=float(sigma_fresh),
        carryover_pool=co_pool,
        score_family="normal",
        skew_alpha=0.0,
    )
    q50, q80, q90 = np.quantile(cutoffs, [0.50, 0.80, 0.90], method="linear")
    return MixtureResult(
        n_total=int(n_total),
        kuota=int(kuota),
        pi_reuse=float(pi_reuse),
        cutoff_p50=float(q50),
        cutoff_p80=float(q80),
        cutoff_p90=float(q90),
        p_lolos_fixed=float(np.mean(cutoffs <= fixed_score)),
        expected_m_reuse=float(np.mean(n_reuse_draws)),
        expected_m_fresh=float(np.mean(pg_fresh_draws)),
    )


def simulate_scenario_cutoffs(
    scenario_rows: pd.DataFrame,
    pooled_pg_scores: Sequence[float] | np.ndarray,
    *,
    p_hadir: float,
    p_pg: float,
    pi_reuse: float = 0.0,
    carryover_scores: Sequence[float] | np.ndarray | None = None,
    n_iterations: int = 10_000,
    seed: int = 20261213,
    score_grid: Sequence[int] = DEFAULT_SCORE_GRID,
) -> pd.DataFrame:
    """Simulate cutoffs for 2026 target x applicant-scenario rows.

    Applicant counts use right-tailed LogNormal draws; optional carry-over
    mixture replaces a ``pi_reuse`` fraction with deterministic-attendance,
    deterministic-PG veterans scored from ``carryover_scores``.
    """
    if n_iterations < 1:
        raise ValueError("n_iterations must be >= 1")
    if not (0.0 <= p_hadir <= 1.0 and 0.0 <= p_pg <= 1.0):
        raise ValueError("p_hadir and p_pg must be within [0, 1]")
    if not 0.0 <= pi_reuse <= 1.0:
        raise ValueError("pi_reuse must be within [0, 1]")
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
    pooled_sorted = np.sort(np.clip(pooled, PG_FLOOR, SCORE_CEILING))
    co_pool = _prepare_carryover_pool(carryover_scores) if pi_reuse > 0 else None

    rng = np.random.default_rng(seed)
    grid = [int(score) for score in score_grid]
    rows: list[dict[str, object]] = []
    for record in scenario_rows.itertuples(index=False):
        row_in = record._asdict()
        kuota = int(row_in["kuota"])
        applicant_draws = draw_applicant_counts(
            rng, float(row_in["n_point"]), float(row_in["n_low"]), float(row_in["n_high"]), n_iterations
        )
        if pi_reuse > 0:
            n_reuse_draws = rng.binomial(applicant_draws, pi_reuse, size=n_iterations)
        else:
            n_reuse_draws = np.zeros(n_iterations, dtype=int)
        fresh_draws = applicant_draws - n_reuse_draws
        hadir_draws = rng.binomial(fresh_draws, p_hadir)
        pg_draws = rng.binomial(hadir_draws, p_pg)
        total_pg = n_reuse_draws + pg_draws
        cutoffs = np.full(n_iterations, float(PG_FLOOR))
        competitive = total_pg > 3 * kuota
        if competitive.any():
            m_comp = total_pg[competitive]
            if co_pool is not None:
                simulated = _conditional_mixture_cutoff(
                    rng,
                    rank_k=3 * kuota,
                    n_reuse_comp=n_reuse_draws[competitive],
                    n_fresh_comp=pg_draws[competitive],
                    carryover_pool=co_pool,
                    fresh_quantile_fn=lambda u: np.quantile(pooled_sorted, u, method="linear"),
                )
            else:
                uniform_draws = rng.beta(m_comp - 3 * kuota + 1, 3 * kuota)
                simulated = np.quantile(pooled_sorted, uniform_draws, method="linear")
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
            "pi_reuse": float(pi_reuse),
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
    pi_reuse: float = 0.0,
    carryover_scores: Sequence[float] | np.ndarray | None = None,
    n_iterations: int = 10_000,
    seed: int = 20261213,
    score_grid: Sequence[int] = DEFAULT_SCORE_GRID,
    score_family: str = "normal",
    skew_alpha: float = 0.0,
    cutoff_samples: dict[str, np.ndarray] | None = None,
) -> pd.DataFrame:
    """Hierarchical EB simulation for 2026 target x scenario rows.

    Per iteration: p_hadir/p_PG from Beta posteriors, $N$ from right-tailed
    LogNormal matched to the scenario interval, optional two-component
    carry-over mixture (``pi_reuse``), agency draw for donor/new tiers,
    cross-year shift $\\delta_t \\sim N(0, \\tau^2)$ for fresh test-takers,
    then the exact Beta order-statistic trick through $F_j$ clipped to
    [311, 550]. With ``pi_reuse = 0`` the carry-over branch is skipped
    entirely and output is identical to the standard fresh-only simulator.
    """
    if score_family not in ("normal", "skew"):
        raise ValueError("score_family must be 'normal' or 'skew'")
    if n_iterations < 1:
        raise ValueError("n_iterations must be >= 1")
    if tau_year < 0:
        raise ValueError("tau_year must be >= 0")
    if not 0.0 <= pi_reuse <= 1.0:
        raise ValueError("pi_reuse must be within [0, 1]")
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
    has_row_pi = "pi_reuse" in scenario_rows.columns
    if has_row_pi:
        row_pi_values = pd.to_numeric(scenario_rows["pi_reuse"], errors="coerce")
        if row_pi_values.isna().any() and not np.isfinite(pi_reuse):
            raise ValueError("scenario pi_reuse values must be finite")
        effective_row_pi = row_pi_values.fillna(float(pi_reuse))
        if ((effective_row_pi < 0.0) | (effective_row_pi > 1.0)).any():
            raise ValueError("scenario pi_reuse values must be within [0, 1]")
        any_carryover = bool((effective_row_pi > 0).any() or pi_reuse > 0)
    else:
        any_carryover = pi_reuse > 0
    co_pool = _prepare_carryover_pool(carryover_scores) if any_carryover else None

    rng = np.random.default_rng(seed)
    grid = [int(score) for score in score_grid]
    rows: list[dict[str, object]] = []
    for record in scenario_rows.itertuples(index=False):
        row_in = record._asdict()
        param = params.loc[str(row_in["target_uuid"])]
        kuota = int(row_in["kuota"])
        if has_row_pi:
            raw_pi = row_in.get("pi_reuse")
            effective_pi = float(raw_pi) if raw_pi is not None and pd.notna(raw_pi) else float(pi_reuse)
        else:
            effective_pi = float(pi_reuse)
        applicant_draws = draw_applicant_counts(
            rng, float(row_in["n_point"]), float(row_in["n_low"]), float(row_in["n_high"]), n_iterations
        )
        p_hadir_draws = rng.beta(float(param["hadir_alpha"]), float(param["hadir_beta"]), size=n_iterations)
        p_pg_draws = rng.beta(float(param["pg_alpha"]), float(param["pg_beta"]), size=n_iterations)
        if effective_pi > 0:
            n_reuse_draws = rng.binomial(applicant_draws, effective_pi, size=n_iterations)
        else:
            n_reuse_draws = np.zeros(n_iterations, dtype=int)
        fresh_applicants = applicant_draws - n_reuse_draws
        hadir_draws = rng.binomial(fresh_applicants, p_hadir_draws)
        pg_fresh_draws = rng.binomial(hadir_draws, p_pg_draws)

        mu_draws = np.full(n_iterations, float(param["mu"]), dtype=float)
        sigma_inst_extra = float(param["sigma_inst_extra"])
        if sigma_inst_extra > 0:
            mu_draws = mu_draws + rng.normal(0.0, sigma_inst_extra, size=n_iterations)
        tau_formation = float(param.get("tau_formation", 0.0)) if "tau_formation" in param.index else 0.0
        if tau_formation > 0:
            mu_draws = mu_draws + rng.normal(0.0, tau_formation, size=n_iterations)
        if tau_year > 0 or delta_year != 0.0:
            mu_draws = mu_draws + rng.normal(delta_year, tau_year, size=n_iterations)

        cutoffs = _simulate_cutoff_draws(
            rng,
            kuota=kuota,
            n_reuse_draws=n_reuse_draws,
            pg_fresh_draws=pg_fresh_draws,
            fresh_mu=mu_draws,
            fresh_sigma=float(param["sigma"]),
            carryover_pool=co_pool if effective_pi > 0 else None,
            score_family=score_family,
            skew_alpha=skew_alpha,
        )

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
            "pi_reuse": float(effective_pi),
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
