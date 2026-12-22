from __future__ import annotations

import numpy as np
import pytest

from cpns_measure.capture_recapture import chapman
from cpns_measure.allocation import build_weights
from cpns_measure.estimate import instance_interval, split_formations_by_aggregate_coverage
import pandas as pd


def test_chapman_known_value() -> None:
    result = chapman(100, 100, 20)
    assert result["estimate"] == pytest.approx(484.19, rel=1e-2)
    assert 100 <= result["ci_low"] <= result["estimate"]
    assert result["ci_high"] > result["estimate"]


def test_chapman_symmetric() -> None:
    assert chapman(80, 120, 15) == chapman(120, 80, 15)


def test_chapman_zero_overlap_is_finite_and_wide() -> None:
    result = chapman(10, 12, 0)
    assert np.isfinite(result["estimate"])
    assert result["ci_low"] >= 12
    assert result["ci_high"] > result["estimate"] * 2


def test_chapman_full_overlap() -> None:
    result = chapman(10, 10, 10)
    assert result["estimate"] == pytest.approx(10.0)
    assert result["ci_low"] >= 10


def test_chapman_invalid_overlap() -> None:
    with pytest.raises(ValueError):
        chapman(5, 5, 6)


def test_instance_interval_brackets_rate() -> None:
    low, high = instance_interval(100, 50)
    assert 0 <= low < 2.0 < high


def test_instance_interval_relative_width_widens_with_fewer_counts() -> None:
    narrow = instance_interval(1000, 100)
    wide = instance_interval(10, 100)
    rel_narrow = (narrow[1] - narrow[0]) / 10
    rel_wide = (wide[1] - wide[0]) / 0.1
    assert rel_narrow < rel_wide


def test_weights_are_positive() -> None:
    frame = pd.DataFrame(
        {
            "jumlah": [1, 100],
            "jenis_formasi": ["UMUM", "PENYANDANG DISABILITAS"],
            "nama_pendidikan": ["S-1", "SMA"],
            "lokasi_formasi": ["Kota", "Kecamatan"],
        }
    )
    weights = build_weights(frame)
    assert (weights > 0).all()
    assert weights[1] > weights[0]


def test_split_formations_by_aggregate_coverage_flags_uncovered_instansi() -> None:
    frame = pd.DataFrame(
        {
            "instansi": ["Instansi A", "Instansi A", "Kementerian Pendidikan Tinggi, Sains, dan Teknologi"],
            "jumlah": [1, 2, 3],
        }
    )
    covered, skipped = split_formations_by_aggregate_coverage(frame, {"Instansi A"})
    assert len(covered) == 2
    assert skipped == ["Kementerian Pendidikan Tinggi, Sains, dan Teknologi"]
