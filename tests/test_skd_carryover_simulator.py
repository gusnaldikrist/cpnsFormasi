from __future__ import annotations

import numpy as np
import pandas as pd
import pandas.testing as pandas_testing
import pytest

from cpns_skd.constants import (
    CARRYOVER_STRESS_RATES,
    DEFAULT_CARRYOVER_STRESS_RATE,
    PII_COLUMN_NAMES,
    PG_FLOOR,
    SCORE_CEILING,
)
from cpns_skd.simulate import (
    _draw_applicant_counts,
    draw_applicant_counts,
    estimate_carryover_rate,
    load_carryover_rate,
    simulate_eb_cutoffs,
    simulate_mixture_cutoff,
    simulate_scenario_cutoffs,
)

CARRYOVER_POOL = np.linspace(350.0, 470.0, 300)
POOLED_SCORES = np.linspace(320.0, 500.0, 181)


def scenario_row(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "target_uuid": "u1",
        "formation_key": "key-u1",
        "instansi": "Kementerian Pendidikan Tinggi, Sains, dan Teknologi",
        "jabatan": "Pustakawan Ahli Pertama",
        "lokasi_formasi": "Unit X",
        "nama_pendidikan": "S-1 ILMU PERPUSTAKAAN",
        "kuota": 2,
        "scenario": "Stress/High",
        "evidence_tier": "Tier A",
        "n_point": 100.0,
        "n_low": 80.0,
        "n_high": 120.0,
    }
    row.update(overrides)
    return row


def params_frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "target_uuid": "u1",
                "job_family": "pustakawan",
                "breadth": "eksklusif_perpus",
                "evidence_tier": "Tier A",
                "mu": 380.0,
                "sigma": 30.0,
                "sigma_inst_extra": 0.0,
                "hadir_alpha": 90.0,
                "hadir_beta": 10.0,
                "pg_alpha": 55.0,
                "pg_beta": 45.0,
            }
        ]
    )


def test_lognormal_applicant_draws_are_positive_right_tailed_and_interval_matched() -> None:
    rng = np.random.default_rng(2026)
    draws = draw_applicant_counts(rng, 1000.0, 800.0, 1300.0, 100_000)
    assert (draws > 0).all()
    q025, q50, q975 = np.quantile(draws, [0.025, 0.50, 0.975])
    assert 0.98 * 1000 <= q50 <= 1.02 * 1000
    assert 0.90 * 800 <= q025 <= 1.10 * 800
    assert 0.90 * 1300 <= q975 <= 1.10 * 1300
    # Right-skewed: mean above median and upper tail heavier than lower tail.
    assert draws.mean() > q50
    assert (q975 - q50) > (q50 - q025)
    # Compatibility alias retained for existing callers.
    alias_draws = _draw_applicant_counts(np.random.default_rng(2026), 1000.0, 800.0, 1300.0, 1000)
    direct_draws = draw_applicant_counts(np.random.default_rng(2026), 1000.0, 800.0, 1300.0, 1000)
    np.testing.assert_array_equal(alias_draws, direct_draws)


def test_lognormal_tiny_asymmetric_n_low_does_not_explode_upper_tail() -> None:
    rng = np.random.default_rng(2026)
    draws = draw_applicant_counts(rng, 62.0, 1e-11, 506.0, 50_000)
    q50, q975 = np.quantile(draws, [0.50, 0.975])
    assert 0.95 * 62.0 <= q50 <= 1.05 * 62.0
    assert 0.90 * 506.0 <= q975 <= 1.15 * 506.0


def test_degenerate_interval_preserves_finalbkn_exact_count() -> None:
    rng = np.random.default_rng(1)
    exact = draw_applicant_counts(rng, 4321.0, 4321.0, 4321.0, 200)
    assert np.unique(exact).tolist() == [4321]
    scenario = pd.DataFrame(
        [scenario_row(n_point=500.0, n_low=500.0, n_high=500.0, scenario="FinalBKN")]
    )
    first = simulate_eb_cutoffs(scenario, params_frame(), tau_year=0.0, n_iterations=1000, seed=17)
    second = simulate_eb_cutoffs(scenario, params_frame(), tau_year=0.0, n_iterations=1000, seed=17)
    pandas_testing.assert_frame_equal(first, second)
    assert first["cutoff_p50"].between(PG_FLOOR, SCORE_CEILING).all()


def test_empirical_carryover_rate_and_stress_rates_contract() -> None:
    frame = pd.DataFrame(
        {
            "skd_2023": [20, 10],
            "skd_2024": [80, 390],
            "jml_peserta": [100, 400],
        }
    )
    assert estimate_carryover_rate(frame) == pytest.approx(30.0 / 500.0)
    summary = load_carryover_rate(frame)
    assert summary["pi_reuse"] == pytest.approx(0.06)
    assert summary["carryover_participants"] == 30
    assert summary["total_participants"] == 500
    assert 0.15 in summary["stress_rates"]
    assert 0.15 in CARRYOVER_STRESS_RATES
    assert DEFAULT_CARRYOVER_STRESS_RATE == 0.15
    assert not (PII_COLUMN_NAMES & set(summary))


def test_zero_carryover_equivalent_to_fresh_only_simulator() -> None:
    scenario = pd.DataFrame([scenario_row()])
    params = params_frame()
    fresh_only = simulate_eb_cutoffs(
        scenario, params, tau_year=15.0, n_iterations=2000, seed=42
    )
    zero_carry = simulate_eb_cutoffs(
        scenario,
        params,
        tau_year=15.0,
        pi_reuse=0.0,
        carryover_scores=CARRYOVER_POOL,
        n_iterations=2000,
        seed=42,
    )
    pandas_testing.assert_frame_equal(fresh_only, zero_carry)

    scenario_only_fresh = simulate_scenario_cutoffs(
        scenario, POOLED_SCORES, p_hadir=0.9, p_pg=0.5, n_iterations=1000, seed=7
    )
    scenario_zero_carry = simulate_scenario_cutoffs(
        scenario,
        POOLED_SCORES,
        p_hadir=0.9,
        p_pg=0.5,
        pi_reuse=0.0,
        carryover_scores=CARRYOVER_POOL,
        n_iterations=1000,
        seed=7,
    )
    pandas_testing.assert_frame_equal(scenario_only_fresh, scenario_zero_carry)


def test_cutoffs_monotone_in_applicants_pi_reuse_bounds_and_seeding() -> None:
    params = params_frame()
    low_row = pd.DataFrame([scenario_row(n_point=100.0, n_low=80.0, n_high=120.0)])
    high_row = pd.DataFrame([scenario_row(n_point=200.0, n_low=160.0, n_high=240.0)])
    low = simulate_eb_cutoffs(low_row, params, tau_year=15.0, n_iterations=4000, seed=11).iloc[0]
    high = simulate_eb_cutoffs(high_row, params, tau_year=15.0, n_iterations=4000, seed=11).iloc[0]
    for key in ("cutoff_p50", "cutoff_p80", "cutoff_p90"):
        assert high[key] >= low[key]
    assert high["p_lolos_440"] <= low["p_lolos_440"]

    scenario = pd.DataFrame([scenario_row()])
    previous = None
    repeated_reference: dict[str, object] | None = None
    for pi_reuse in (0.0, 0.15, 0.30):
        result = simulate_eb_cutoffs(
            scenario,
            params,
            tau_year=15.0,
            pi_reuse=pi_reuse,
            carryover_scores=CARRYOVER_POOL,
            n_iterations=4000,
            seed=19,
        ).iloc[0]
        assert PG_FLOOR <= result["cutoff_p50"] <= result["cutoff_p80"] <= result["cutoff_p90"] <= SCORE_CEILING
        assert 0.0 <= result["p_lolos_440"] <= 1.0
        if previous is not None:
            assert result["cutoff_p50"] >= previous["cutoff_p50"]
            assert result["cutoff_p80"] >= previous["cutoff_p80"]
            assert result["cutoff_p90"] >= previous["cutoff_p90"]
            assert result["p_lolos_440"] <= previous["p_lolos_440"]
        if pi_reuse == 0.15:
            repeated_reference = result.copy()
        previous = result

    repeated = simulate_eb_cutoffs(
        scenario,
        params,
        tau_year=15.0,
        pi_reuse=0.15,
        carryover_scores=CARRYOVER_POOL,
        n_iterations=4000,
        seed=19,
    ).iloc[0]
    assert previous is not None and repeated_reference is not None
    assert float(repeated["cutoff_p50"]) == pytest.approx(float(repeated_reference["cutoff_p50"]))
    assert float(repeated["cutoff_p90"]) == pytest.approx(float(repeated_reference["cutoff_p90"]))


def test_carryover_simulator_bounds_seeding_and_zero_pii() -> None:
    low = simulate_mixture_cutoff(
        n_total=120,
        kuota=2,
        mu_fresh=365.0,
        sigma_fresh=28.0,
        p_hadir=0.91,
        p_pg_fresh=0.44,
        pi_reuse=0.05,
        carryover_scores=CARRYOVER_POOL,
        n_iterations=2000,
        seed=7,
    )
    high = simulate_mixture_cutoff(
        n_total=120,
        kuota=2,
        mu_fresh=365.0,
        sigma_fresh=28.0,
        p_hadir=0.91,
        p_pg_fresh=0.44,
        pi_reuse=0.35,
        carryover_scores=CARRYOVER_POOL,
        n_iterations=2000,
        seed=7,
    )
    assert high.cutoff_p80 > low.cutoff_p80
    assert high.p_lolos_fixed < low.p_lolos_fixed
    assert PG_FLOOR <= low.cutoff_p50 <= low.cutoff_p80 <= low.cutoff_p90 <= SCORE_CEILING
    assert PG_FLOOR <= high.cutoff_p50 <= high.cutoff_p80 <= high.cutoff_p90 <= SCORE_CEILING
    assert simulate_mixture_cutoff(
        n_total=120,
        kuota=2,
        mu_fresh=365.0,
        sigma_fresh=28.0,
        p_hadir=0.91,
        p_pg_fresh=0.44,
        pi_reuse=0.15,
        carryover_scores=CARRYOVER_POOL,
        n_iterations=2000,
        seed=7,
    ) == simulate_mixture_cutoff(
        n_total=120,
        kuota=2,
        mu_fresh=365.0,
        sigma_fresh=28.0,
        p_hadir=0.91,
        p_pg_fresh=0.44,
        pi_reuse=0.15,
        carryover_scores=CARRYOVER_POOL,
        n_iterations=2000,
        seed=7,
    )

    scenario = pd.DataFrame([scenario_row()])
    output = simulate_eb_cutoffs(
        scenario,
        params_frame(),
        pi_reuse=0.15,
        carryover_scores=CARRYOVER_POOL,
        n_iterations=500,
        seed=3,
    )
    assert not (PII_COLUMN_NAMES & set(output.columns))
    assert (output["cutoff_p50"] >= PG_FLOOR).all()
    assert (output["cutoff_p90"] <= SCORE_CEILING).all()


def test_carryover_requires_scores_when_positive_and_accepts_pi_reuse_zero() -> None:
    scenario = pd.DataFrame([scenario_row()])
    with pytest.raises(ValueError, match="carryover_scores"):
        simulate_eb_cutoffs(
            scenario, params_frame(), pi_reuse=0.15, carryover_scores=None, n_iterations=100
        )
    with pytest.raises(ValueError, match="carryover_scores"):
        simulate_mixture_cutoff(
            n_total=100,
            kuota=2,
            mu_fresh=365.0,
            sigma_fresh=28.0,
            p_hadir=0.9,
            p_pg_fresh=0.5,
            pi_reuse=0.15,
            carryover_scores=[],
            n_iterations=100,
        )
    with pytest.raises(ValueError, match="pi_reuse"):
        simulate_eb_cutoffs(
            scenario,
            params_frame(),
            pi_reuse=1.5,
            carryover_scores=CARRYOVER_POOL,
            n_iterations=100,
        )


def test_conditional_mixture_matches_direct_mc_near_n_reuse_equals_3k() -> None:
    from cpns_skd.simulate import _simulate_cutoff_draws

    rng = np.random.default_rng(20261218)
    n_iter = 40_000
    kuota = 2  # 3 * kuota = 6
    n_reuse = np.full(n_iter, 6, dtype=int)
    n_fresh = np.full(n_iter, 100, dtype=int)
    co_pool = np.sort(CARRYOVER_POOL)
    mu_fresh = np.full(n_iter, 380.0, dtype=float)
    sigma_fresh = 25.0

    # Direct Monte Carlo reference via np.partition
    co_draws = co_pool[rng.integers(0, len(co_pool), size=(n_iter, 6))]
    fr_draws = rng.normal(380.0, sigma_fresh, size=(n_iter, 100))
    combined = np.concatenate([co_draws, fr_draws], axis=1)
    ref_cutoffs = np.clip(
        np.partition(combined, combined.shape[1] - 6, axis=1)[:, combined.shape[1] - 6],
        PG_FLOOR,
        SCORE_CEILING,
    )

    sim_cutoffs = _simulate_cutoff_draws(
        np.random.default_rng(999),
        kuota=kuota,
        n_reuse_draws=n_reuse,
        pg_fresh_draws=n_fresh,
        fresh_mu=mu_fresh,
        fresh_sigma=sigma_fresh,
        carryover_pool=co_pool,
        score_family="normal",
        skew_alpha=0.0,
    )
    for score in (400, 415, 430, 440):
        diff_pp = abs(np.mean(sim_cutoffs <= score) - np.mean(ref_cutoffs <= score)) * 100.0
        assert diff_pp < 0.5
    assert abs(np.median(sim_cutoffs) - np.median(ref_cutoffs)) < 0.5
