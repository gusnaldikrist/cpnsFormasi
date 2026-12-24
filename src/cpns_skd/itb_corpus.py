"""Deduplicated 2024 Pustakawan corpus loader and empirical tie-breaker stats.

Zero-PII module: queries only anonymized numeric scores (``twk``, ``tiu``,
``tkp``, ``total``, ``tahun_skd``) and formation-level aggregates from
``data/skd/skd_hist.duckdb``. Never selects participant names or IDs.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from scipy import stats

from .constants import DEFAULT_SKD_DB, PG_TKP, PG_TIU, PG_TWK

REKAP_NASIONAL_FILE = "Hasil_SKD_RekapNasional_2024.xlsx"
MAGNET_RATIO_THRESHOLD = 25.0
DEFAULT_SCORE_THRESHOLD = 440.0
DEFAULT_TARGET_SUBTESTS = (110, 145, 185)  # (TWK, TIU, TKP)
DEFAULT_TAIL_BANDWIDTH = 4.0


@dataclass(frozen=True)
class TailCurve:
    """Empirical unconditional survival curve P(Total > s) for a cohort."""

    label: str
    scores: np.ndarray
    threshold: float = DEFAULT_SCORE_THRESHOLD

    @property
    def n_scored(self) -> int:
        return int(self.scores.size)

    @property
    def n_gt_threshold(self) -> int:
        return int(np.sum(self.scores > self.threshold))

    @property
    def n_eq_threshold(self) -> int:
        return int(np.sum(self.scores == self.threshold))

    @property
    def rate_gt_threshold(self) -> float:
        return float(self.n_gt_threshold / self.n_scored) if self.n_scored else 0.0

    @property
    def rate_eq_threshold(self) -> float:
        return float(self.n_eq_threshold / self.n_scored) if self.n_scored else 0.0

    @property
    def tie_to_gt_ratio(self) -> float | None:
        return float(self.n_eq_threshold / self.n_gt_threshold) if self.n_gt_threshold else None

    def exceedance_prob(self, score: float) -> float:
        """Empirical P(Total > score)."""
        if self.n_scored == 0:
            return 0.0
        return float(np.mean(self.scores > score))

    def smoothed_exceedance_prob(
        self,
        score: float,
        *,
        bandwidth: float = DEFAULT_TAIL_BANDWIDTH,
    ) -> float:
        """Gaussian-kernel smoothed survival P(Total + N(0, h^2) > score).

        Strictly monotonically decreasing and free of step-function noise in
        small-sample tails (e.g., Magnet n=972).
        """
        if self.n_scored == 0:
            return 0.0
        if bandwidth <= 0.0:
            return self.exceedance_prob(score)
        return float(np.mean(stats.norm.sf((float(score) - self.scores) / float(bandwidth))))

    def smoothed_exceedance_batch(
        self,
        scores_query: np.ndarray,
        *,
        bandwidth: float = DEFAULT_TAIL_BANDWIDTH,
    ) -> np.ndarray:
        """Vectorized Gaussian-kernel smoothed survival for 1-D query scores."""
        q = np.asarray(scores_query, dtype=float)
        if self.n_scored == 0:
            return np.zeros_like(q, dtype=float)
        if bandwidth <= 0.0:
            s_sorted = np.sort(self.scores)
            return (float(s_sorted.size) - np.searchsorted(s_sorted, q, side="right")) / float(s_sorted.size)
        # Process in chunks to keep peak memory small for large Sobol batches.
        out = np.empty(q.shape, dtype=float)
        flat_q = q.ravel()
        flat_out = out.ravel()
        chunk = 512
        inv_h = 1.0 / float(bandwidth)
        for start in range(0, flat_q.size, chunk):
            end = min(start + chunk, flat_q.size)
            z = (flat_q[start:end, None] - self.scores[None, :]) * inv_h
            flat_out[start:end] = np.mean(stats.norm.sf(z), axis=1)
        return out

    def tie_prob(self, score: float) -> float:
        """Empirical P(Total == score)."""
        if self.n_scored == 0:
            return 0.0
        return float(np.mean(self.scores == score))

    def survival_table(self, scores: tuple[int, ...] = (400, 410, 420, 430, 435, 440, 445, 450, 460)) -> dict[int, float]:
        return {int(s): self.exceedance_prob(float(s)) for s in scores}

    def summary(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "threshold": self.threshold,
            "n_scored": self.n_scored,
            "n_gt_threshold": self.n_gt_threshold,
            "n_eq_threshold": self.n_eq_threshold,
            "rate_gt_threshold": self.rate_gt_threshold,
            "rate_eq_threshold": self.rate_eq_threshold,
            "tie_to_gt_ratio": self.tie_to_gt_ratio,
            "survival_grid": self.survival_table(),
        }


@dataclass(frozen=True)
class PgVerification:
    """Empirical check of passing-grade compliance above a total score threshold."""

    threshold: float
    n_total_gt_threshold: int
    n_pg_pass: int

    @property
    def pass_rate(self) -> float:
        return float(self.n_pg_pass / self.n_total_gt_threshold) if self.n_total_gt_threshold else 0.0

    def summary(self) -> dict[str, Any]:
        return {
            "threshold": self.threshold,
            "n_total_gt_threshold": self.n_total_gt_threshold,
            "n_pg_pass": self.n_pg_pass,
            "pass_rate": self.pass_rate,
        }


@dataclass(frozen=True)
class TieBreakerStats:
    """Empirical tie-breaker comparison (TKP -> TIU -> TWK) at fixed total."""

    target_twk: int
    target_tiu: int
    target_tkp: int
    total_score: int
    n_tied: int
    n_beats_target: int
    n_exact_tie: int
    n_loses_to_target: int
    n_pool_gt_total: int
    tkp_median: float
    tkp_pct_le_target: float
    tkp_pct_lt_target: float

    @property
    def p_strict_loss(self) -> float:
        return float(self.n_beats_target / self.n_tied) if self.n_tied else 0.0

    @property
    def p_exact_tie(self) -> float:
        return float(self.n_exact_tie / self.n_tied) if self.n_tied else 0.0

    @property
    def p_tie_loss(self) -> float:
        """Expected loss probability counting exact ties as 1/2 loss."""
        return float((self.n_beats_target + 0.5 * self.n_exact_tie) / self.n_tied) if self.n_tied else 0.0

    @property
    def pool_tie_to_gt_ratio(self) -> float | None:
        return float(self.n_tied / self.n_pool_gt_total) if self.n_pool_gt_total else None

    def summary(self) -> dict[str, Any]:
        return {
            "target_subtests": {
                "twk": self.target_twk,
                "tiu": self.target_tiu,
                "tkp": self.target_tkp,
            },
            "total_score": self.total_score,
            "n_tied": self.n_tied,
            "n_beats_target": self.n_beats_target,
            "n_exact_tie": self.n_exact_tie,
            "n_loses_to_target": self.n_loses_to_target,
            "p_strict_loss": self.p_strict_loss,
            "p_exact_tie": self.p_exact_tie,
            "p_tie_loss": self.p_tie_loss,
            "n_pool_gt_total": self.n_pool_gt_total,
            "pool_tie_to_gt_ratio": self.pool_tie_to_gt_ratio,
            "tkp_median": self.tkp_median,
            "tkp_pct_le_target": self.tkp_pct_le_target,
            "tkp_pct_lt_target": self.tkp_pct_lt_target,
        }


@dataclass(frozen=True)
class PustakawanCorpus:
    """Deduplicated 2024 Pustakawan corpus and derived tail / tie-breaker anchors."""

    n_formasi: int
    n_instansi: int
    n_dedicated_formasi: int
    n_rekap_total_formasi: int
    n_overlap_kode_lokasi: int
    n_rekap_kept_formasi: int
    n_hadir_all_2024: int
    n_hadir_umum_2024: int
    n_hadir_magnet_2024: int
    formasi_df: pd.DataFrame
    scores_all_2024: np.ndarray
    scores_umum_2024: np.ndarray
    scores_magnet_2024: np.ndarray
    full_tail: TailCurve
    magnet_tail: TailCurve
    pg_check_s1_umum_2024: PgVerification
    tie_breaker_440: TieBreakerStats
    magnet_ratio_threshold: float = MAGNET_RATIO_THRESHOLD

    def summary(self) -> dict[str, Any]:
        return {
            "n_formasi": self.n_formasi,
            "n_instansi": self.n_instansi,
            "n_dedicated_formasi": self.n_dedicated_formasi,
            "n_rekap_total_formasi": self.n_rekap_total_formasi,
            "n_overlap_kode_lokasi": self.n_overlap_kode_lokasi,
            "n_rekap_kept_formasi": self.n_rekap_kept_formasi,
            "n_hadir_all_2024": self.n_hadir_all_2024,
            "n_hadir_umum_2024": self.n_hadir_umum_2024,
            "n_hadir_magnet_2024": self.n_hadir_magnet_2024,
            "magnet_ratio_threshold": self.magnet_ratio_threshold,
            "full_tail": self.full_tail.summary(),
            "magnet_tail": self.magnet_tail.summary(),
            "pg_check_s1_umum_2024": self.pg_check_s1_umum_2024.summary(),
            "tie_breaker_440": self.tie_breaker_440.summary(),
        }


def compute_unconditional_tail_curve(
    scores: np.ndarray,
    *,
    label: str,
    threshold: float = DEFAULT_SCORE_THRESHOLD,
) -> TailCurve:
    """Wrap a 1-D array of anonymized total scores into a ``TailCurve``."""
    arr = np.asarray(scores, dtype=float)
    arr = arr[np.isfinite(arr)]
    return TailCurve(label=label, scores=arr, threshold=float(threshold))


def verify_pg_pass_above_threshold(
    con: duckdb.DuckDBPyConnection,
    *,
    threshold: float = DEFAULT_SCORE_THRESHOLD,
) -> PgVerification:
    """Verify passing-grade rate for S-1 UMUM 2024 participants scoring > threshold."""
    row = con.execute(
        """
        SELECT
            COUNT(*) AS n_total,
            COALESCE(SUM(CASE WHEN p.twk >= ? AND p.tiu >= ? AND p.tkp >= ? THEN 1 ELSE 0 END), 0) AS n_pass
        FROM skd_hist_peserta_anon p
        JOIN skd_hist_formasi f USING (file_sha256, formasi_id)
        JOIN skd_source_file s USING (file_sha256)
        WHERE s.periode_seleksi = 2024
          AND s.file_name <> ?
          AND p.tahun_skd = 2024
          AND UPPER(f.jenis_formasi) = 'UMUM'
          AND UPPER(f.jenjang_pendidikan) LIKE '%S-1%'
          AND p.total > ?
        """,
        [PG_TWK, PG_TIU, PG_TKP, REKAP_NASIONAL_FILE, float(threshold)],
    ).fetchone()
    n_total, n_pass = int(row[0]), int(row[1])
    return PgVerification(threshold=float(threshold), n_total_gt_threshold=n_total, n_pg_pass=n_pass)


def compute_tie_breaker_stats(
    con: duckdb.DuckDBPyConnection,
    *,
    total: int = int(DEFAULT_SCORE_THRESHOLD),
    twk: int = DEFAULT_TARGET_SUBTESTS[0],
    tiu: int = DEFAULT_TARGET_SUBTESTS[1],
    tkp: int = DEFAULT_TARGET_SUBTESTS[2],
) -> TieBreakerStats:
    """Compute empirical tie-loss probability using SKD order: TKP -> TIU -> TWK.

    Evaluated over 2024 UMUM participants (``periode_seleksi = 2024`` and
    ``tahun_skd = 2024``) with complete subtest scores at ``total``.
    """
    if twk + tiu + tkp != total:
        raise ValueError(f"Subtests ({twk}+{tiu}+{tkp}) must sum to total ({total})")

    tkp_rows = con.execute(
        """
        SELECT p.twk, p.tiu, p.tkp
        FROM skd_hist_peserta_anon p
        JOIN skd_hist_formasi f USING (file_sha256, formasi_id)
        JOIN skd_source_file s USING (file_sha256)
        WHERE s.periode_seleksi = 2024
          AND p.tahun_skd = 2024
          AND UPPER(f.jenis_formasi) = 'UMUM'
          AND p.total = ?
          AND p.twk IS NOT NULL
          AND p.tiu IS NOT NULL
          AND p.tkp IS NOT NULL
        """,
        [float(total)],
    ).fetchall()

    pool_gt_row = con.execute(
        """
        SELECT COUNT(*)
        FROM skd_hist_peserta_anon p
        JOIN skd_hist_formasi f USING (file_sha256, formasi_id)
        JOIN skd_source_file s USING (file_sha256)
        WHERE s.periode_seleksi = 2024
          AND p.tahun_skd = 2024
          AND UPPER(f.jenis_formasi) = 'UMUM'
          AND p.total > ?
          AND p.twk IS NOT NULL
          AND p.tiu IS NOT NULL
          AND p.tkp IS NOT NULL
        """,
        [float(total)],
    ).fetchone()
    n_pool_gt = int(pool_gt_row[0])

    if not tkp_rows:
        return TieBreakerStats(
            target_twk=int(twk),
            target_tiu=int(tiu),
            target_tkp=int(tkp),
            total_score=int(total),
            n_tied=0,
            n_beats_target=0,
            n_exact_tie=0,
            n_loses_to_target=0,
            n_pool_gt_total=n_pool_gt,
            tkp_median=float("nan"),
            tkp_pct_le_target=float("nan"),
            tkp_pct_lt_target=float("nan"),
        )

    arr = np.asarray(tkp_rows, dtype=float)
    p_twk, p_tiu, p_tkp = arr[:, 0], arr[:, 1], arr[:, 2]
    beats = (
        (p_tkp > tkp)
        | ((p_tkp == tkp) & (p_tiu > tiu))
        | ((p_tkp == tkp) & (p_tiu == tiu) & (p_twk > twk))
    )
    exact_tie = (p_tkp == tkp) & (p_tiu == tiu) & (p_twk == twk)
    loses = ~beats & ~exact_tie

    return TieBreakerStats(
        target_twk=int(twk),
        target_tiu=int(tiu),
        target_tkp=int(tkp),
        total_score=int(total),
        n_tied=int(len(arr)),
        n_beats_target=int(np.sum(beats)),
        n_exact_tie=int(np.sum(exact_tie)),
        n_loses_to_target=int(np.sum(loses)),
        n_pool_gt_total=n_pool_gt,
        tkp_median=float(np.median(p_tkp)),
        tkp_pct_le_target=float(np.mean(p_tkp <= tkp)),
        tkp_pct_lt_target=float(np.mean(p_tkp < tkp)),
    )


def load_pustakawan_corpus(
    db_path: Path = DEFAULT_SKD_DB,
    *,
    score_threshold: float = DEFAULT_SCORE_THRESHOLD,
    target_subtests: tuple[int, int, int] = DEFAULT_TARGET_SUBTESTS,
    magnet_ratio: float = MAGNET_RATIO_THRESHOLD,
) -> PustakawanCorpus:
    """Load the deduplicated 2024 Pustakawan corpus from ``skd_hist.duckdb``.

    Combines dedicated 2024 Pustakawan UMUM formations (preferred on overlap)
    with ``Hasil_SKD_RekapNasional_2024.xlsx``, dropping overlapping
    ``kode_lokasi`` entries from RekapNasional (29 overlaps -> 152 unique
    formations across 45 active agencies).
    """
    if not Path(db_path).exists():
        raise FileNotFoundError(f"SKD historical database not found: {db_path}")

    con = duckdb.connect(str(db_path), read_only=True)
    try:
        ded_cte = """
        WITH ded AS (
            SELECT
                f.file_sha256,
                f.formasi_id,
                f.kode_instansi,
                f.instansi,
                f.kode_lokasi,
                f.jenis_formasi,
                f.kuota_formasi,
                f.hadir,
                s.file_name,
                'dedicated' AS source_group
            FROM skd_hist_formasi f
            JOIN skd_source_file s USING (file_sha256)
            WHERE s.periode_seleksi = 2024
              AND s.file_name <> ?
              AND UPPER(f.jabatan_formasi) LIKE '%PUSTAKAWAN%'
              AND UPPER(f.jenis_formasi) = 'UMUM'
        ),
        rec_all AS (
            SELECT
                f.file_sha256,
                f.formasi_id,
                f.kode_instansi,
                f.instansi,
                f.kode_lokasi,
                f.jenis_formasi,
                f.kuota_formasi,
                f.hadir,
                s.file_name,
                'rekap_nasional' AS source_group
            FROM skd_hist_formasi f
            JOIN skd_source_file s USING (file_sha256)
            WHERE s.file_name = ?
        ),
        rec_kept AS (
            SELECT * FROM rec_all
            WHERE kode_lokasi NOT IN (SELECT kode_lokasi FROM ded)
        ),
        combined AS (
            SELECT * FROM ded
            UNION ALL
            SELECT * FROM rec_kept
        )
        """
        params = [REKAP_NASIONAL_FILE, REKAP_NASIONAL_FILE]

        counts = con.execute(
            ded_cte
            + """
            SELECT
                (SELECT COUNT(*) FROM ded) AS n_ded,
                (SELECT COUNT(*) FROM rec_all) AS n_rec_all,
                (SELECT COUNT(DISTINCT r.kode_lokasi) FROM rec_all r JOIN ded d ON r.kode_lokasi = d.kode_lokasi) AS n_overlap,
                (SELECT COUNT(*) FROM rec_kept) AS n_rec_kept,
                (SELECT COUNT(*) FROM combined) AS n_combined,
                (SELECT COUNT(DISTINCT kode_instansi) FROM combined) AS n_instansi
            """,
            params,
        ).fetchone()
        n_ded, n_rec_all, n_overlap, n_rec_kept, n_combined, n_instansi = (int(v) for v in counts)

        formasi_df = con.execute(
            ded_cte
            + """
            SELECT
                file_name,
                source_group,
                kode_instansi,
                instansi,
                kode_lokasi,
                jenis_formasi,
                kuota_formasi,
                hadir
            FROM combined
            ORDER BY kode_instansi, kode_lokasi, file_name
            """,
            params,
        ).df()

        score_df = con.execute(
            ded_cte
            + """
            SELECT
                c.jenis_formasi,
                c.kuota_formasi,
                c.hadir,
                p.total
            FROM combined c
            JOIN skd_hist_peserta_anon p USING (file_sha256, formasi_id)
            WHERE p.total IS NOT NULL
              AND p.tahun_skd = 2024
            """,
            params,
        ).df()

        pg_check = verify_pg_pass_above_threshold(con, threshold=score_threshold)
        tie_stats = compute_tie_breaker_stats(
            con,
            total=int(score_threshold),
            twk=int(target_subtests[0]),
            tiu=int(target_subtests[1]),
            tkp=int(target_subtests[2]),
        )
    finally:
        con.close()

    scores_all_2024 = score_df["total"].to_numpy(dtype=float)
    umum_mask = score_df["jenis_formasi"].str.upper() == "UMUM"
    scores_umum_2024 = score_df.loc[umum_mask, "total"].to_numpy(dtype=float)

    ratio = np.where(
        score_df["kuota_formasi"].to_numpy(dtype=float) > 0,
        score_df["hadir"].to_numpy(dtype=float) / score_df["kuota_formasi"].to_numpy(dtype=float),
        0.0,
    )
    magnet_mask = umum_mask & (ratio >= float(magnet_ratio))
    scores_magnet_2024 = score_df.loc[magnet_mask, "total"].to_numpy(dtype=float)

    full_tail = compute_unconditional_tail_curve(
        scores_umum_2024, label="full_pustakawan_umum_2024", threshold=score_threshold
    )
    magnet_tail = compute_unconditional_tail_curve(
        scores_magnet_2024, label=f"magnet_nk_ge_{int(magnet_ratio)}_umum_2024", threshold=score_threshold
    )

    return PustakawanCorpus(
        n_formasi=n_combined,
        n_instansi=n_instansi,
        n_dedicated_formasi=n_ded,
        n_rekap_total_formasi=n_rec_all,
        n_overlap_kode_lokasi=n_overlap,
        n_rekap_kept_formasi=n_rec_kept,
        n_hadir_all_2024=int(scores_all_2024.size),
        n_hadir_umum_2024=int(scores_umum_2024.size),
        n_hadir_magnet_2024=int(scores_magnet_2024.size),
        formasi_df=formasi_df,
        scores_all_2024=scores_all_2024,
        scores_umum_2024=scores_umum_2024,
        scores_magnet_2024=scores_magnet_2024,
        full_tail=full_tail,
        magnet_tail=magnet_tail,
        pg_check_s1_umum_2024=pg_check,
        tie_breaker_440=tie_stats,
        magnet_ratio_threshold=float(magnet_ratio),
    )
