from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cpns_skd.backtest import (
    assess_calibration,
    crps_empirical,
    observed_cutoffs,
    run_lofo_backtest,
    run_loio_backtest,
    summarize_records,
)
from cpns_skd.model_eb import aggregate_hygiene, fit_from_aggregates, target_parameters
from cpns_skd.simulate import simulate_eb_cutoffs


def test_crps_matches_brute_force() -> None:
    samples = np.array([10.0, 20.0, 30.0, 60.0])
    observed = 25.0
    pairwise = np.mean([abs(a - b) for a in samples for b in samples])
    expected = float(np.mean(np.abs(samples - observed)) - 0.5 * pairwise)
    assert crps_empirical(samples, observed) == pytest.approx(expected)


def test_assess_calibration_invalid_warning_ok() -> None:
    assert assess_calibration(0.50)["status"] == "invalid"
    assert assess_calibration(0.97)["status"] == "invalid"
    assert assess_calibration(0.70)["status"] == "warning"
    assert assess_calibration(0.80, 0.80)["status"] == "ok"
    assert assess_calibration(0.80, 0.60)["status"] == "warning"


def synthetic_frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    formations = pd.DataFrame(
        [
            {
                "formation_key": "A1", "instansi": "Instansi A", "jabatan_formasi": "PUSTAKAWAN AHLI PERTAMA",
                "jenis_formasi": "UMUM", "jenjang_pendidikan": "S-1",
                "pendidikan_syarat": "(5100000) S-1 ILMU PERPUSTAKAAN", "kuota_formasi": 1,
            },
            {
                "formation_key": "A2", "instansi": "Instansi A", "jabatan_formasi": "ARSIPARIS AHLI PERTAMA",
                "jenis_formasi": "UMUM", "jenjang_pendidikan": "S-1",
                "pendidikan_syarat": "(5100000) S-1 ILMU PERPUSTAKAAN", "kuota_formasi": 1,
            },
            {
                "formation_key": "B1", "instansi": "Instansi B", "jabatan_formasi": "PUSTAKAWAN AHLI PERTAMA",
                "jenis_formasi": "UMUM", "jenjang_pendidikan": "S-1",
                "pendidikan_syarat": "(5100000) S-1 ILMU PERPUSTAKAAN", "kuota_formasi": 1,
            },
            {
                "formation_key": "B2", "instansi": "Instansi B", "jabatan_formasi": "ARSIPARIS AHLI PERTAMA",
                "jenis_formasi": "UMUM", "jenjang_pendidikan": "S-1",
                "pendidikan_syarat": "(5100000) S-1 ILMU PERPUSTAKAAN", "kuota_formasi": 10,
            },
        ]
    )

    def participant(key: str, total: float | None, tahun: int = 2024) -> dict[str, object]:
        if total is None:
            return {
                "formation_key": key, "tahun_skd": tahun, "twk": None, "tiu": None,
                "tkp": None, "total": None, "keterangan": "TH",
            }
        return {
            "formation_key": key, "tahun_skd": tahun, "twk": 70, "tiu": 90,
            "tkp": total - 160, "total": total, "keterangan": "P/L",
        }

    participants = pd.DataFrame(
        [
            participant("A1", 400), participant("A1", 410), participant("A1", 420),
            participant("A1", 430), participant("A1", None),
            participant("A2", 370), participant("A2", 380), participant("A2", 390), participant("A2", 500),
            participant("B1", 360), participant("B1", 370), participant("B1", 380),
            participant("B1", 390), participant("B1", 440, tahun=2023),
            participant("B2", 450),
        ]
    )
    return formations, participants


def test_observed_cutoff_and_competitive_filter() -> None:
    formations, participants = synthetic_frames()
    per_formation, _, _ = aggregate_hygiene(formations, participants)
    obs = observed_cutoffs(per_formation, participants).set_index("formation_key")

    # k=1: cutoff is the 3rd largest PG total (440, 390, 380; carry-over retained in rank).
    assert obs.loc["B1", "c_obs"] == 380.0
    assert bool(obs.loc["B1", "competitive"]) is True
    # B2: k=10, only 1 PG participant -> censored, no observed cutoff.
    assert bool(obs.loc["B2", "competitive"]) is False
    assert np.isnan(obs.loc["B2", "c_obs"])


def test_lofo_has_no_leakage_from_heldout_formation() -> None:
    formations, participants = synthetic_frames()
    per_formation, pg_scores, _ = aggregate_hygiene(formations, participants)
    obs = observed_cutoffs(per_formation, participants)
    records = run_lofo_backtest(
        per_formation, pg_scores, obs, n_iterations=200, seed=3
    )

    assert set(records["formation_key"]) == {"A1", "A2", "B1"}
    assert set(records["evidence_tier"]) == {"Tier A"}
    # Held-out A2 (PG scores 370/380/390/500) must not move its own mu:
    # brute-force refit without A2 gives the same target mu.
    train_per = per_formation[per_formation["formation_key"] != "A2"]
    train_scores = {k: v for k, v in pg_scores.items() if k != "A2"}
    brute_model = fit_from_aggregates(train_per, train_scores, {})
    held = per_formation.set_index("formation_key").loc["A2"]
    brute_params = target_parameters(
        brute_model,
        pd.DataFrame(
            [{"target_uuid": "A2", "instansi": held["instansi"], "jabatan": held["jabatan_formasi"],
              "nama_pendidikan": held["pendidikan_syarat"]}]
        ),
    )
    record_mu = float(records.loc[records["formation_key"] == "A2", "mu"].iloc[0])
    assert record_mu == pytest.approx(float(brute_params.iloc[0]["mu"]))


def test_loio_marks_held_agency_as_donor_tier() -> None:
    formations, participants = synthetic_frames()
    per_formation, pg_scores, _ = aggregate_hygiene(formations, participants)
    obs = observed_cutoffs(per_formation, participants)
    records = run_loio_backtest(
        per_formation, pg_scores, obs, families=("normal",), n_iterations=200, seed=5
    )
    assert set(records["evidence_tier"]) == {"Tier B"}
    summary = summarize_records(records)
    assert summary["LOIO:normal"]["n"] == 3
    assert 0.0 <= summary["LOIO:normal"]["coverage80"] <= 1.0


def test_skew_family_changes_cutoff_distribution() -> None:
    scenario = pd.DataFrame(
        [
            {
                "target_uuid": "u1", "formation_key": "k", "instansi": "A", "jabatan": "J",
                "lokasi_formasi": "L", "nama_pendidikan": "S-1 ILMU PERPUSTAKAAN", "kuota": 2,
                "scenario": "Base/Linear", "evidence_tier": "Tier A",
                "n_point": 100.0, "n_low": 100.0, "n_high": 100.0,
            }
        ]
    )
    params = pd.DataFrame(
        [
            {
                "target_uuid": "u1", "job_family": "pustakawan", "breadth": "eksklusif_perpus",
                "evidence_tier": "Tier A", "mu": 385.0, "sigma": 30.0, "sigma_inst_extra": 0.0,
                "hadir_alpha": 90.0, "hadir_beta": 10.0, "pg_alpha": 55.0, "pg_beta": 45.0,
            }
        ]
    )
    normal = simulate_eb_cutoffs(scenario, params, tau_year=0.0, n_iterations=2000, seed=11, score_family="normal")
    skew = simulate_eb_cutoffs(
        scenario, params, tau_year=0.0, n_iterations=2000, seed=11, score_family="skew", skew_alpha=1.5
    )
    assert normal["cutoff_p50"].between(311, 550).all()
    assert skew["cutoff_p50"].between(311, 550).all()
    assert float(skew["cutoff_p90"].iloc[0]) != pytest.approx(float(normal["cutoff_p90"].iloc[0]))
