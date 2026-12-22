"""Synthetic tests for the cross-year EDA drift section."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cpns_skd.constants import PG_FLOOR, PG_TKP, PG_TIU, PG_TWK
from cpns_skd.eda import (
    cross_year_markdown,
    cutoff_by_ratio,
    fresh_year_aggregates,
    is_sma_level,
    ratio_bin,
    render_cutoff_markdown,
)


def _formation(key: str, code: str, name: str, year: int, family_name: str = "ARSIPARIS AHLI PERTAMA") -> dict[str, object]:
    return {
        "formation_key": key,
        "kode_instansi": code,
        "instansi": name,
        "jabatan_formasi": family_name,
        "jenis_formasi": "UMUM",
        "jenjang_pendidikan": "S-1",
        "pendidikan_syarat": "(5100000) S-1 ILMU PERPUSTAKAAN",
        "kuota_formasi": 2,
        "exam_year": float(year),
    }


def _participant(key: str, year: int, total: float) -> dict[str, object]:
    return {
        "formation_key": key,
        "tahun_skd": year,
        "twk": float(PG_TWK),
        "tiu": float(PG_TIU),
        "tkp": total - PG_TWK - PG_TIU,
        "total": total,
        "keterangan": "P/L",
    }


def _frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    # Agency 3010 renamed across years (same BKN code) -> multi-year lineage.
    # Agency 9999 single year -> excluded.
    formations = pd.DataFrame(
        [
            _formation("a1", "3010", "Kementerian Pendidikan dan Kebudayaan", 2021),
            _formation("a2", "3010", "Kementerian Pendidikan, Kebudayaan, Riset dan Teknologi", 2023),
            _formation("b1", "9999", "Instansi Sendiri", 2021),
        ]
    )
    participants = pd.DataFrame(
        [
            _participant("a1", 2021, 420.0),
            _participant("a1", 2021, 400.0),
            _participant("a2", 2023, 380.0),
            _participant("a2", 2023, 360.0),
            _participant("b1", 2021, 350.0),
        ]
    )
    return formations, participants


def test_renamed_agency_with_same_code_is_cross_year_and_drift_signed() -> None:
    formations, participants = _frames()
    markdown = cross_year_markdown(formations, participants)

    assert "| Instansi |" in markdown  # agency column present
    assert "2021" in markdown and "2023" in markdown
    assert "Instansi Sendiri" not in markdown  # single-year agency excluded
    # Drift 2023 vs 2021: mean(380,360)=370 vs mean(420,400)=410 -> -40.0 poin.
    assert "-40.0 poin" in markdown
    assert "2021 → 2023" in markdown


def test_codeless_agencies_merge_on_canonical_name() -> None:
    formations, participants = _frames()
    # Same agency name except for a comma -> canonical merge without a code.
    formations.loc[0, "kode_instansi"] = ""
    formations.loc[1, "kode_instansi"] = ""
    formations.loc[0, "instansi"] = "Kementerian Pendidikan, Kebudayaan, Riset, dan Teknologi"
    markdown = cross_year_markdown(formations, participants)
    assert "-40.0 poin" in markdown
    assert "2021" in markdown and "2023" in markdown


def test_no_multi_year_agency_returns_empty() -> None:
    formations, participants = _frames()
    single = pd.DataFrame(
        [
            _formation("c1", "9001", "Instansi Satu Tahun", 2024),
        ]
    )
    only_one = pd.DataFrame([_participant("c1", 2024, 400.0)])
    assert cross_year_markdown(single, only_one) == ""


def _cutoff_frames() -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    # k=1: f_quiet has 2 PG (censored, M<=3), f_busy has 5 PG (competitive,
    # cutoff = 3rd-highest = 380), f_empty has none (unobserved, not 311).
    formations = pd.DataFrame(
        [
            {"formation_key": "f_quiet", "job_family": "pustakawan", "kuota_formasi": 1,
             "n_peserta_2024": 3, "n_pg_2024": 2},
            {"formation_key": "f_busy", "job_family": "pustakawan", "kuota_formasi": 1,
             "n_peserta_2024": 15, "n_pg_2024": 5},
            {"formation_key": "f_empty", "job_family": "pustakawan", "kuota_formasi": 1,
             "n_peserta_2024": 0, "n_pg_2024": 0},
            {"formation_key": "f_other", "job_family": "arsiparis", "kuota_formasi": 1,
             "n_peserta_2024": 99, "n_pg_2024": 99},
        ]
    )
    pg_scores = {
        "f_quiet": np.array([350.0, 400.0]),
        "f_busy": np.array([340.0, 360.0, 380.0, 420.0, 440.0]),
        "f_other": np.array([440.0] * 99),
    }
    return formations, pg_scores


def test_ratio_bin_edges() -> None:
    assert ratio_bin(0.0) == "<5x"
    assert ratio_bin(4.9) == "<5x"
    assert ratio_bin(5.0) == "5-10x"
    assert ratio_bin(78.0) == "40-80x"
    assert ratio_bin(150.0) == ">150x"


def test_cutoff_by_ratio_separates_censored_and_competitive() -> None:
    formations, pg_scores = _cutoff_frames()
    table = cutoff_by_ratio(formations, pg_scores, family="pustakawan")
    by_bin = table.set_index("rasio_pelamar_per_kursi")

    quiet = by_bin.loc["<5x"]
    assert quiet["n_formasi"] == 2  # f_quiet + f_empty; arsiparis excluded
    assert quiet["n_kompetitif"] == 0 and quiet["n_tanpa_pg"] == 1
    assert quiet["median_cutoff_311"] == "311"  # censored floored, empty floored
    assert quiet["median_cutoff_kompetitif"] == "-"  # no competitive row -> unobserved

    busy = by_bin.loc["10-20x"]
    assert busy["n_formasi"] == 1 and busy["n_kompetitif"] == 1
    assert busy["median_cutoff_kompetitif"] == "380"  # 3rd-highest of 5 PG scores
    assert busy["rata_rata_skor_pg"] == pytest.approx(388.0)  # mean(340,360,380,420,440)

    markdown = render_cutoff_markdown(table)
    assert "380" in markdown and "311" in markdown


def test_is_sma_level_covers_all_nomenclatures() -> None:
    for variant in ("SMA", "SLTA/SMA", "SLTA/SMA/SMK", "SLTA, SMK", "sma", "SLTA / SMA / SMK"):
        assert is_sma_level(variant)
    for higher in ("S-1", "S-1/D-IV", "D-III", "S-2", "(tidak rinci)", "Lainnya", ""):
        assert not is_sma_level(higher)


def test_fresh_year_aggregates_excludes_carryover_and_higher_levels() -> None:
    # One competitive SMA formation (5 fresh PG) plus a 2023 carry-over row that
    # must not enter the 2024 cutoff; an S-1 formation must stay out entirely.
    formations = pd.DataFrame(
        [
            {"formation_key": "sma1", "jenjang_pendidikan": "SLTA, SMK", "kuota_formasi": 1},
            {"formation_key": "s1x", "jenjang_pendidikan": "S-1", "kuota_formasi": 1},
        ]
    )
    participants = pd.DataFrame(
        [
            {"formation_key": "sma1", "tahun_skd": 2024, "twk": 65.0, "tiu": 80.0, "tkp": 200.0,
             "total": total, "keterangan": "P"}
            for total in (340.0, 360.0, 380.0, 420.0, 440.0)
        ]
        + [
            {"formation_key": "sma1", "tahun_skd": 2023, "twk": 65.0, "tiu": 80.0, "tkp": 200.0,
             "total": 550.0, "keterangan": "P/L"},
            {"formation_key": "s1x", "tahun_skd": 2024, "twk": 65.0, "tiu": 80.0, "tkp": 200.0,
             "total": 400.0, "keterangan": "P/L"},
        ]
    )
    per_formation, pg_scores = fresh_year_aggregates(formations, participants)
    sma_rows = per_formation[per_formation["jenjang_pendidikan"].map(is_sma_level)]
    assert sma_rows["n_peserta_2024"].tolist() == [5]  # carry-over 2023 excluded
    assert sma_rows["n_pg_2024"].tolist() == [5]
    table = cutoff_by_ratio(per_formation, pg_scores, family="sma")
    row = table.set_index("rasio_pelamar_per_kursi").loc["5-10x"]  # ratio 5/1
    assert row["median_cutoff_kompetitif"] == "380"  # 3rd-highest fresh PG score


def test_hadir_and_pg_columns_are_sane() -> None:
    formations, participants = _frames()
    markdown = cross_year_markdown(formations, participants)
    # Every emitted row must have p_hadir/p_PG between 0 and 1.
    for line in markdown.splitlines():
        if line.startswith("| 20"):
            parts = [p.strip() for p in line.strip("|").split("|")]
            assert 0.0 <= float(parts[5]) <= 1.0
            assert 0.0 <= float(parts[6]) <= 1.0
            assert not np.isnan(float(parts[5]))
