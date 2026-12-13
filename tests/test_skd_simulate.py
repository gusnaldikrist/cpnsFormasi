from __future__ import annotations

import numpy as np
import pandas as pd
import pandas.testing as pandas_testing
import pytest

from cpns_skd.simulate import simulate_baseline_cutoffs

SCORES = np.linspace(320, 500, 181)
GRID_COLUMNS = ["p_lolos_380", "p_lolos_400", "p_lolos_420", "p_lolos_440", "p_lolos_460"]


def formation(key: str, **overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "formation_key": key,
        "instansi": "Instansi A",
        "jabatan_formasi": "Pustakawan Ahli Pertama",
        "lokasi_formasi": "Jakarta",
        "jenis_formasi": "UMUM",
        "jenjang_pendidikan": "S-1",
        "kuota_formasi": 2,
        "jml_peserta": 2000,
        "hadir": 1800,
        "lolos_pg_jml": 900,
    }
    row.update(overrides)
    return row


def run_simulation(rows: list[dict[str, object]], **kwargs: object) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    scores = {str(row["formation_key"]): SCORES for row in rows}
    options: dict[str, object] = {"n_iterations": 2000, "seed": 42}
    options.update(kwargs)
    return simulate_baseline_cutoffs(frame, scores, SCORES, **options)  # type: ignore[arg-type]


def test_seed_reproducibility_bounds_and_monotonicity() -> None:
    rows = [formation("F1"), formation("F2", kuota_formasi=5, jml_peserta=500, hadir=450, lolos_pg_jml=200)]

    first = run_simulation(rows)
    second = run_simulation(rows)

    pandas_testing.assert_frame_equal(first, second)
    assert not {"nama", "no_peserta"} & set(first.columns)
    for column in ("cutoff_p50", "cutoff_p75", "cutoff_p80", "cutoff_p90"):
        assert first[column].between(311, 550).all()
    assert (first["cutoff_p50"] <= first["cutoff_p75"]).all()
    assert (first["cutoff_p75"] <= first["cutoff_p80"]).all()
    assert (first["cutoff_p80"] <= first["cutoff_p90"]).all()
    probabilities = first[GRID_COLUMNS].to_numpy()
    assert ((probabilities >= 0) & (probabilities <= 1)).all()
    assert (np.diff(probabilities, axis=1) >= 0).all()
    assert set(first["scenario"]) == {"historical2024_baseline"}
    assert set(first["evidence_tier"]) == {"Tier A"}


def test_cutoff_decreases_when_quota_increases() -> None:
    rows = [formation("k1", kuota_formasi=1), formation("k10", kuota_formasi=10)]
    result = run_simulation(rows, n_iterations=5000)

    p50 = dict(zip(result["formation_key"], result["cutoff_p50"]))
    assert p50["k10"] < p50["k1"]


def test_cutoff_increases_when_applicants_increase() -> None:
    rows = [
        formation("n_small", jml_peserta=100, hadir=90, lolos_pg_jml=80),
        formation("n_big", jml_peserta=5000, hadir=4500, lolos_pg_jml=4000),
    ]
    result = run_simulation(rows, n_iterations=5000)

    p50 = dict(zip(result["formation_key"], result["cutoff_p50"]))
    assert p50["n_big"] > p50["n_small"]


def test_censored_formation_sits_at_passing_grade_floor() -> None:
    result = run_simulation([formation("censored", lolos_pg_jml=0)])

    assert result.loc[0, "cutoff_p50"] == 311
    assert result.loc[0, "cutoff_p90"] == 311
    assert result.loc[0, "p_lolos_380"] == 1.0


def test_pooled_fallback_when_formation_has_no_pg_scores() -> None:
    result = simulate_baseline_cutoffs(
        pd.DataFrame([formation("F1")]), {}, SCORES, n_iterations=500, seed=7
    )

    assert result.loc[0, "n_pg_scores_hist"] == 0
    assert result.loc[0, "score_source"] == "pooled_global_fallback"


def test_simulation_rejects_nonpositive_quota() -> None:
    with pytest.raises(ValueError, match="kuota"):
        run_simulation([formation("bad", kuota_formasi=0)])
