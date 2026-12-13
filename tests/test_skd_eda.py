"""Synthetic tests for the cross-year EDA drift section."""

from __future__ import annotations

import numpy as np
import pandas as pd

from cpns_skd.constants import PG_FLOOR, PG_TKP, PG_TIU, PG_TWK
from cpns_skd.eda import cross_year_markdown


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
