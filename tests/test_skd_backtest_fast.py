from __future__ import annotations

import numpy as np
import pandas as pd
import pandas.testing as pandas_testing
import pytest

from cpns_skd.backtest import (
    _audit_for,
    observed_cutoffs,
    run_lofo_backtest,
    run_loio_backtest,
)
from cpns_skd.fast_backtest import FastPooledScores, SufficientFoldFitter
from cpns_skd.model_eb import (
    aggregate_hygiene,
    fit_from_aggregates,
)


def synthetic_backtest_frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    formations: list[dict[str, object]] = []
    participants: list[dict[str, object]] = []
    specs = [
        ("A1", "Instansi A", "PUSTAKAWAN AHLI PERTAMA", "(5100000) S-1 ILMU PERPUSTAKAAN", 1, 360.0),
        (
            "A2",
            "Instansi A",
            "PUSTAKAWAN AHLI PERTAMA",
            "; ".join(f"S-1 JURUSAN {i}" for i in range(9)),
            2,
            385.0,
        ),
        ("A3", "Instansi A", "PUSTAKAWAN AHLI PERTAMA", "(5100000) S-1 ILMU PERPUSTAKAAN", 1, 405.0),
        ("B1", "Instansi B", "PUSTAKAWAN AHLI PERTAMA", "(5100000) S-1 ILMU PERPUSTAKAAN", 1, 370.0),
        (
            "B2",
            "Instansi B",
            "PUSTAKAWAN AHLI PERTAMA",
            "; ".join(f"S-1 JURUSAN {i}" for i in range(9)),
            2,
            395.0,
        ),
        ("B3", "Instansi B", "PUSTAKAWAN AHLI PERTAMA", "(5100000) S-1 ILMU PERPUSTAKAAN", 1, 415.0),
    ]
    scores = 380.0 + np.linspace(-45.0, 55.0, 60)
    for key, instansi, jabatan, qualifications, kuota, base in specs:
        formations.append(
            {
                "formation_key": key,
                "instansi": instansi,
                "jabatan_formasi": jabatan,
                "jenis_formasi": "UMUM",
                "jenjang_pendidikan": "S-1",
                "pendidikan_syarat": qualifications,
                "kuota_formasi": kuota,
                "exam_year": 2024,
            }
        )
        for score in scores + (base - 380.0):
            total = float(score)
            participants.append(
                {
                    "formation_key": key,
                    "tahun_skd": 2024,
                    "twk": 80.0,
                    "tiu": 100.0,
                    "tkp": total - 180.0,
                    "total": total,
                    "keterangan": "P/L",
                }
            )
    return pd.DataFrame(formations), pd.DataFrame(participants)


def test_fast_pooled_quantiles_match_numpy_after_key_removal() -> None:
    rng = np.random.default_rng(3)
    scores = {
        "A": rng.normal(400, 30, size=50),
        "B": rng.normal(420, 20, size=80),
        "C": rng.normal(380, 25, size=30),
    }
    pooled = FastPooledScores(scores)
    for exclude in ({"A"}, {"B"}, {"A", "C"}):
        remaining = np.concatenate([value for key, value in scores.items() if key not in exclude])
        for probability in (0.0, 0.123, 0.5, 0.777, 1.0):
            assert pooled.quantile(probability, exclude) == pytest.approx(
                float(np.quantile(remaining, probability)), abs=1e-10
            )


def test_sufficient_fold_fitter_matches_direct_fit_for_lofo_and_loio() -> None:
    formations, participants = synthetic_backtest_frames()
    per_formation, pg_scores, audit = aggregate_hygiene(formations, participants)
    fitter = SufficientFoldFitter(per_formation, pg_scores, audit)

    for exclude in (["A1"], ["B2"]):
        train = per_formation[~per_formation["formation_key"].isin(exclude)].reset_index(drop=True)
        scores = {key: value for key, value in pg_scores.items() if key not in exclude}
        fast_model = fitter.fit(exclude, tau_year=0.0, estimate_skew=False)
        direct_model = fit_from_aggregates(train, scores, _audit_for(train), tau_year=0.0, estimate_skew=False)
        assert fast_model.mu0 == pytest.approx(direct_model.mu0, abs=1e-9)
        assert fast_model.global_sigma == pytest.approx(direct_model.global_sigma, abs=1e-9)
        assert fast_model.sigma_inst == pytest.approx(direct_model.sigma_inst, abs=1e-9)
        assert fast_model.tau_formation == pytest.approx(direct_model.tau_formation, abs=1e-9)
        assert fast_model.sigma_within == pytest.approx(direct_model.sigma_within, abs=1e-9)
        assert fast_model.score_ridge_lambda == pytest.approx(
            direct_model.score_ridge_lambda, abs=1e-8
        )
        assert fast_model.pg_prior_unseen_global == pytest.approx(
            direct_model.pg_prior_unseen_global, abs=1e-9
        )
        assert fast_model.hadir_prior_unseen_global == pytest.approx(
            direct_model.hadir_prior_unseen_global, abs=1e-9
        )
        for attr in (
            "hadir_prior_unseen_by_family",
            "pg_prior_unseen_by_family",
        ):
            fast_dict = getattr(fast_model, attr)
            direct_dict = getattr(direct_model, attr)
            for key in direct_dict:
                assert fast_dict[key] == pytest.approx(direct_dict[key], abs=1e-9)
        assert fast_model.training_counts == direct_model.training_counts
        for attr in ("job_effects", "breadth_effects", "instansi_effects", "sigma_by_family"):
            fast_dict = getattr(fast_model, attr)
            direct_dict = getattr(direct_model, attr)
            assert set(fast_dict) == set(direct_dict)
            for key in direct_dict:
                assert fast_dict[key] == pytest.approx(direct_dict[key], abs=1e-9)

    agency_keys = set(per_formation.loc[per_formation["instansi"] == "Instansi A", "formation_key"].astype(str))
    train = per_formation[~per_formation["formation_key"].isin(agency_keys)].reset_index(drop=True)
    scores = {key: value for key, value in pg_scores.items() if key not in agency_keys}
    fast_model = fitter.fit(agency_keys, tau_year=0.0, estimate_skew=True)
    direct_model = fit_from_aggregates(train, scores, _audit_for(train), tau_year=0.0, estimate_skew=True)
    assert fast_model.skew_alpha == pytest.approx(direct_model.skew_alpha, abs=1e-8)
    assert fast_model.mu0 == pytest.approx(direct_model.mu0, abs=1e-9)


def _assert_records_match(fast: pd.DataFrame, reference: pd.DataFrame) -> None:
    assert list(fast.columns) == list(reference.columns)
    assert len(fast) == len(reference)
    for column in fast.columns:
        if pd.api.types.is_numeric_dtype(fast[column]):
            np.testing.assert_allclose(
                fast[column].to_numpy(dtype=float),
                reference[column].to_numpy(dtype=float),
                rtol=1e-9,
                atol=1e-9,
                equal_nan=True,
                err_msg=column,
            )
        else:
            assert (fast[column].astype(str).to_numpy() == reference[column].astype(str).to_numpy()).all(), column


def test_fast_and_reference_lofo_engines_are_equivalent() -> None:
    formations, participants = synthetic_backtest_frames()
    per_formation, pg_scores, _ = aggregate_hygiene(formations, participants)
    obs = observed_cutoffs(per_formation, participants)
    fast = run_lofo_backtest(
        per_formation, pg_scores, obs, n_iterations=100, seed=17, eval_filter="ex_ante", engine="fast"
    )
    reference = run_lofo_backtest(
        per_formation, pg_scores, obs, n_iterations=100, seed=17, eval_filter="ex_ante", engine="reference"
    )
    _assert_records_match(fast, reference)


def test_fast_and_reference_loio_engines_are_equivalent() -> None:
    formations, participants = synthetic_backtest_frames()
    per_formation, pg_scores, _ = aggregate_hygiene(formations, participants)
    obs = observed_cutoffs(per_formation, participants)
    fast = run_loio_backtest(
        per_formation,
        pg_scores,
        obs,
        families=("normal", "skew"),
        n_iterations=100,
        seed=17,
        eval_filter="ex_ante",
        engine="fast",
    )
    reference = run_loio_backtest(
        per_formation,
        pg_scores,
        obs,
        families=("normal", "skew"),
        n_iterations=100,
        seed=17,
        eval_filter="ex_ante",
        engine="reference",
    )
    _assert_records_match(fast, reference)


def test_fast_deterministic_and_rejects_unknown_engine() -> None:
    formations, participants = synthetic_backtest_frames()
    per_formation, pg_scores, _ = aggregate_hygiene(formations, participants)
    obs = observed_cutoffs(per_formation, participants)
    first = run_lofo_backtest(
        per_formation, pg_scores, obs, n_iterations=100, seed=5, eval_filter="ex_ante", engine="fast"
    )
    second = run_lofo_backtest(
        per_formation, pg_scores, obs, n_iterations=100, seed=5, eval_filter="ex_ante", engine="fast"
    )
    pandas_testing.assert_frame_equal(first, second)
    with pytest.raises(ValueError, match="engine"):
        run_lofo_backtest(per_formation, pg_scores, obs, engine="unknown")
    with pytest.raises(ValueError, match="engine"):
        run_loio_backtest(per_formation, pg_scores, obs, engine="unknown")
