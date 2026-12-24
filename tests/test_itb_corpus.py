"""Unit tests for ticket 01: deduplicated Pustakawan 2024 corpus & tie-breaker."""

from __future__ import annotations

from pathlib import Path

import pytest

from cpns_skd.constants import DEFAULT_PERSONAL_CONFIG, DEFAULT_SKD_DB, PII_COLUMN_NAMES
from cpns_skd.itb_corpus import load_pustakawan_corpus
from cpns_skd.personal import load_personal_config


def test_personal_scores_yaml_has_fixed_subtests_and_no_pii() -> None:
    raw = DEFAULT_PERSONAL_CONFIG.read_text(encoding="utf-8").lower()
    for pii_key in PII_COLUMN_NAMES:
        assert pii_key not in raw

    dist = load_personal_config(DEFAULT_PERSONAL_CONFIG)
    assert dist.mode == "fixed_skd_2024"
    assert dist.expected_total == 440.0
    assert dist.mean == {"twk": 110.0, "tiu": 145.0, "tkp": 185.0}
    assert dist.std == {"twk": 0.0, "tiu": 0.0, "tkp": 0.0}
    assert dist.pg_pass_all_probability() == 1.0


def test_pustakawan_corpus_deduplication_and_zero_pii() -> None:
    corpus = load_pustakawan_corpus(DEFAULT_SKD_DB)

    assert corpus.n_dedicated_formasi == 88
    assert corpus.n_rekap_total_formasi == 93
    assert corpus.n_overlap_kode_lokasi == 29
    assert corpus.n_rekap_kept_formasi == 64
    assert corpus.n_formasi == 152
    assert corpus.n_instansi == 45
    # RekapNasional entries must not duplicate any dedicated kode_lokasi.
    ded_lok = set(corpus.formasi_df.loc[corpus.formasi_df["source_group"] == "dedicated", "kode_lokasi"])
    rec_lok = set(corpus.formasi_df.loc[corpus.formasi_df["source_group"] == "rekap_nasional", "kode_lokasi"])
    assert ded_lok.isdisjoint(rec_lok)

    # Zero-PII column check on returned dataframe and summary keys.
    lowered_cols = {c.lower() for c in corpus.formasi_df.columns}
    assert lowered_cols.isdisjoint(PII_COLUMN_NAMES)
    assert set(corpus.summary().keys()).isdisjoint(PII_COLUMN_NAMES)


def test_unconditional_tail_curves_and_pg_pass_verification() -> None:
    corpus = load_pustakawan_corpus(DEFAULT_SKD_DB)

    assert corpus.n_hadir_all_2024 == 2389
    assert corpus.full_tail.n_scored == 2385
    assert corpus.full_tail.n_gt_threshold == 16
    assert corpus.full_tail.n_eq_threshold == 1
    assert corpus.full_tail.rate_gt_threshold == pytest.approx(16 / 2385)
    assert corpus.full_tail.tie_to_gt_ratio == pytest.approx(1 / 16)

    assert corpus.magnet_tail.n_scored == 972
    assert corpus.magnet_tail.n_gt_threshold == 10
    assert corpus.magnet_tail.rate_gt_threshold == pytest.approx(10 / 972)

    assert corpus.pg_check_s1_umum_2024.n_total_gt_threshold == 2694
    assert corpus.pg_check_s1_umum_2024.n_pg_pass == 2694
    assert corpus.pg_check_s1_umum_2024.pass_rate == 1.0


def test_tie_breaker_subtests_110_145_185_at_440() -> None:
    corpus = load_pustakawan_corpus(DEFAULT_SKD_DB)
    tb = corpus.tie_breaker_440

    assert tb.total_score == 440
    assert tb.n_tied == 341
    assert tb.n_beats_target == 308
    assert tb.n_exact_tie == 8
    assert tb.n_loses_to_target == 25
    assert tb.p_strict_loss == pytest.approx(308 / 341)
    assert tb.p_exact_tie == pytest.approx(8 / 341)
    assert tb.p_tie_loss == pytest.approx(312 / 341)
    assert tb.tkp_median == 195.0
    assert tb.pool_tie_to_gt_ratio is not None and tb.pool_tie_to_gt_ratio > 0


def test_missing_db_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_pustakawan_corpus(tmp_path / "does_not_exist.duckdb")
