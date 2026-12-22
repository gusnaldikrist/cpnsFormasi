from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from cpns_skd.model_eb import (
    EbModel,
    fit_from_aggregates,
    formation_level_beta_moments,
    predictive_rate_parameters,
    target_parameters,
)


def _per_formation(rows: list[dict[str, object]]) -> pd.DataFrame:
    return pd.DataFrame(rows)


def _formation_row(
    key: str,
    *,
    instansi: str,
    job_family: str,
    breadth: str = "eksklusif_perpus",
    n_scores: int,
) -> dict[str, object]:
    return {
        "formation_key": key,
        "instansi": instansi,
        "jabatan_formasi": "PUSTAKAWAN AHLI PERTAMA",
        "job_family": job_family,
        "breadth": breadth,
        "n_peserta_2024": n_scores,
        "n_hadir_2024": n_scores,
        "n_pg_2024": n_scores,
        "n_non2024": 0,
        "censored_hist": False,
    }


def test_joint_ridge_decomposes_confounded_effects_without_double_counting() -> None:
    # Agency and job family are perfectly collinear (A ↔ pustakawan,
    # B ↔ arsiparis). A marginal fit would attribute the +15 gap twice; the
    # joint ridge splits the shared effect so observed combinations predict
    # the true means (not global mean + 2*gap).
    rows = []
    pg_scores: dict[str, np.ndarray] = {}
    for group_index, (agency, family, center) in enumerate(
        [
            ("Instansi A", "pustakawan", 400.0),
            ("Instansi B", "arsiparis", 370.0),
        ]
    ):
        for index in range(4):
            key = f"F{group_index}-{index}"
            rows.append(
                _formation_row(
                    key, instansi=agency, job_family=family, n_scores=25
                )
            )
            pg_scores[key] = center + np.linspace(-3.0, 3.0, 25)
    model = fit_from_aggregates(_per_formation(rows), pg_scores, {}, tau_year=0.0)
    assert model.mu0 == pytest.approx(np.mean([400.0, 370.0]), abs=1e-6)
    for agency, family, center in [
        ("Instansi A", "pustakawan", 400.0),
        ("Instansi B", "arsiparis", 370.0),
    ]:
        prediction = (
            model.mu0
            + model.instansi_effects[agency.casefold()]
            + model.job_effects[family]
            + model.breadth_effects["eksklusif_perpus"]
        )
        assert prediction == pytest.approx(center, abs=0.05)
    # Effect decomposition is orthogonal: each factor's weighted mean is zero
    # and the shared gap is split rather than counted twice.
    assert sum(model.instansi_effects.values()) == pytest.approx(0.0, abs=1e-8)
    assert sum(model.job_effects.values()) == pytest.approx(0.0, abs=1e-8)
    assert model.instansi_effects["instansi a"] == pytest.approx(7.5, abs=0.05)
    assert model.job_effects["pustakawan"] == pytest.approx(7.5, abs=0.05)


def test_within_and_between_formation_score_variance_are_separated() -> None:
    rng = np.random.default_rng(11)
    offsets = np.linspace(-8.0, 8.0, 12)
    within_sigma = 7.0
    rows = []
    pg_scores: dict[str, np.ndarray] = {}
    all_deviations: list[np.ndarray] = []
    for index, offset in enumerate(offsets):
        key = f"F{index}"
        rows.append(
            _formation_row(
                key,
                instansi="Instansi A",
                job_family="pustakawan",
                n_scores=40,
            )
        )
        scores = 380.0 + offset + rng.normal(0.0, within_sigma, size=40)
        pg_scores[key] = scores
        all_deviations.append(scores - scores.mean())
    model = fit_from_aggregates(_per_formation(rows), pg_scores, {}, tau_year=0.0)

    deviations = np.concatenate(all_deviations)
    expected_within = float(
        np.sqrt(np.sum(deviations**2) / sum(40 - 1 for _ in offsets))
    )
    expected_tau = float(np.std(offsets, ddof=1))
    assert model.sigma_within == pytest.approx(expected_within, rel=1e-3)
    assert model.global_sigma == pytest.approx(model.sigma_within, abs=1e-9)
    assert model.sigma_within == pytest.approx(within_sigma, abs=0.5)
    assert model.tau_formation == pytest.approx(expected_tau, abs=1.5)
    # Neither component absorbs the other: total formation dispersion would be
    # clearly larger if within-formation noise leaked into tau_formation.
    assert model.tau_formation < model.sigma_within
    assert model.tau_formation > 0.0


def test_formation_level_beta_moments_and_non_collapsing_tier_a_predictive() -> None:
    # Formation rates with real heterogeneity should produce a finite,
    # non-degenerate Beta concentration.
    successes = np.array([8.0, 9.0, 7.0, 10.0, 6.0, 9.0])
    totals = np.array([10.0] * 6)
    alpha, beta = formation_level_beta_moments(successes, totals)
    assert alpha > 0 and beta > 0
    assert alpha + beta < 1000

    prior = (6.0, 4.0)
    small = predictive_rate_parameters("Tier A", prior, (90.0, 100.0), None, None)
    huge = predictive_rate_parameters("Tier A", prior, (9000.0, 10_000.0), None, None)
    assert small[0] / sum(small) == pytest.approx(96.0 / 110.0)
    assert huge[0] / sum(huge) == pytest.approx(9006.0 / 10_010.0)
    # Even with 10k participants, predictive uncertainty does not collapse to
    # the total-participant posterior concentration (10010).
    assert sum(huge) < 20.0
    width_small = stats.beta.ppf(0.975, *small) - stats.beta.ppf(0.025, *small)
    width_huge = stats.beta.ppf(0.975, *huge) - stats.beta.ppf(0.025, *huge)
    assert width_small > 0.25
    assert width_huge > 0.2
    assert width_huge == pytest.approx(width_small, rel=0.3)

    model = EbModel(
        corpus_instansi={"kementerian keuangan"},
        mu0=385.0,
        instansi_effects={"kementerian keuangan": 0.0},
        sigma_by_family={"pustakawan": 28.0},
        global_sigma=28.0,
        hadir_prior_global=(9.0, 1.0),
        pg_prior_global=(6.0, 4.0),
        hadir_prior_by_family={"pustakawan": (9.0, 1.0)},
        pg_prior_by_family={"pustakawan": (6.0, 6.0)},
        hadir_agg_by_agency={"kementerian keuangan": (9000.0, 9500.0)},
        pg_agg_by_agency={"kementerian keuangan": (8000.0, 10_000.0)},
    )
    params = target_parameters(
        model,
        pd.DataFrame(
            [
                {
                    "target_uuid": "u",
                    "instansi": "Kementerian Keuangan",
                    "jabatan": "Pustakawan Ahli Pertama",
                    "nama_pendidikan": "S-1 ILMU PERPUSTAKAAN",
                }
            ]
        ),
    ).iloc[0]
    assert params["pg_alpha"] + params["pg_beta"] < 20.0
    assert params["hadir_alpha"] + params["hadir_beta"] < 30.0
    assert math.isfinite(params["pg_alpha"])
    assert params["pg_alpha"] > 0 and params["pg_beta"] > 0


def test_formation_level_beta_moments_unbiased_under_n1_dominance() -> None:
    rng = np.random.default_rng(2026)
    true_kappa = 20.0
    true_mean = 0.60
    # 70% n=1 formations, 30% n=20..40 formations drawn from Beta(12, 8)
    totals = np.concatenate([np.ones(700, dtype=float), rng.integers(20, 41, size=300).astype(float)])
    probs = rng.beta(true_mean * true_kappa, (1.0 - true_mean) * true_kappa, size=len(totals))
    successes = rng.binomial(totals.astype(int), probs).astype(float)
    alpha, beta = formation_level_beta_moments(successes, totals)
    est_kappa = alpha + beta
    # Naive unweighted estimator collapsed kappa to ~2.9; Kleinman stays near true_kappa=20.
    assert 12.0 <= est_kappa <= 35.0
    assert alpha / est_kappa == pytest.approx(true_mean, abs=0.05)


def test_tier_a_within_agency_predictive_not_wider_than_tier_bc() -> None:
    from cpns_skd.model_eb import fit_from_aggregates

    rows = []
    pg_scores: dict[str, np.ndarray] = {}
    rng = np.random.default_rng(7)
    # Agency A has tight within-agency rates (~0.60); Agencies B, C have wide cross-agency rates.
    for idx in range(8):
        key = f"A-{idx}"
        rows.append({
            "formation_key": key, "instansi": "Instansi A", "jabatan": "Pustakawan Ahli Pertama",
            "job_family": "pustakawan", "breadth": "eksklusif_perpus",
            "n_peserta_2024": 100.0, "n_hadir_2024": 90.0, "n_pg_2024": 54.0 + (idx % 2),
            "n_non2024": 0.0, "censored_hist": False,
        })
        pg_scores[key] = rng.normal(385.0, 20.0, size=20)
    for idx, rate in enumerate((0.20, 0.25, 0.85, 0.90)):
        ag = f"Instansi {'B' if idx < 2 else 'C'}"
        key = f"{ag}-{idx}"
        rows.append({
            "formation_key": key, "instansi": ag, "jabatan": "Pustakawan Ahli Pertama",
            "job_family": "pustakawan", "breadth": "eksklusif_perpus",
            "n_peserta_2024": 100.0, "n_hadir_2024": 90.0, "n_pg_2024": round(90.0 * rate),
            "n_non2024": 0.0, "censored_hist": False,
        })
        pg_scores[key] = rng.normal(385.0, 20.0, size=20)

    model = fit_from_aggregates(pd.DataFrame(rows), pg_scores, {"n_pg_scores_2024": 240})
    targets = pd.DataFrame([
        {"target_uuid": "tA", "instansi": "Instansi A", "jabatan": "Pustakawan Ahli Pertama", "nama_pendidikan": "S-1 ILMU PERPUSTAKAAN"},
        {"target_uuid": "tU", "instansi": "Instansi Baru", "jabatan": "Pustakawan Ahli Pertama", "nama_pendidikan": "S-1 ILMU PERPUSTAKAAN"},
    ])
    params = target_parameters(model, targets).set_index("target_uuid")
    kappa_a = params.loc["tA", "pg_alpha"] + params.loc["tA", "pg_beta"]
    kappa_u = params.loc["tU", "pg_alpha"] + params.loc["tU", "pg_beta"]
    assert kappa_a >= kappa_u


def test_fast_loio_unique_family_falls_back_to_global_unseen_prior() -> None:
    from cpns_skd.fast_backtest import SufficientFoldFitter, target_parameter_row_fast
    from cpns_skd.model_eb import fit_from_aggregates

    rows = []
    pg_scores: dict[str, np.ndarray] = {}
    rng = np.random.default_rng(11)
    for idx in range(5):
        key = f"A-{idx}"
        rows.append({
            "formation_key": key, "instansi": "Instansi A", "jabatan": "Pustakawan Ahli Pertama",
            "job_family": "pustakawan", "breadth": "eksklusif_perpus",
            "n_peserta_2024": 50.0, "n_hadir_2024": 45.0, "n_pg_2024": 25.0 + idx,
            "n_non2024": 0.0, "censored_hist": False,
        })
        pg_scores[key] = rng.normal(385.0, 20.0, size=10)
    # Instansi B uniquely holds job_family "arsiparis"
    rows.append({
        "formation_key": "B-0", "instansi": "Instansi B", "jabatan": "Arsiparis Ahli Pertama",
        "job_family": "arsiparis", "breadth": "eksklusif_perpus",
        "n_peserta_2024": 50.0, "n_hadir_2024": 45.0, "n_pg_2024": 20.0,
        "n_non2024": 0.0, "censored_hist": False,
    })
    pg_scores["B-0"] = rng.normal(390.0, 20.0, size=10)

    per_formation = pd.DataFrame(rows)
    fitter = SufficientFoldFitter(per_formation, pg_scores, {"n_pg_scores_2024": 60})
    fast_model = fitter.fit(exclude_keys={"B-0"}, tau_year=0.0)
    ref_model = fit_from_aggregates(per_formation[per_formation["formation_key"] != "B-0"], pg_scores, {"n_pg_scores_2024": 50}, tau_year=0.0)

    fast_row = target_parameter_row_fast(
        fast_model, target_uuid="B-0", instansi="Instansi B", jabatan="Arsiparis Ahli Pertama", nama_pendidikan="S-1 ILMU PERPUSTAKAAN"
    )
    ref_row = target_parameters(
        ref_model,
        pd.DataFrame([{"target_uuid": "B-0", "instansi": "Instansi B", "jabatan": "Arsiparis Ahli Pertama", "nama_pendidikan": "S-1 ILMU PERPUSTAKAAN"}]),
    ).iloc[0].to_dict()

    for col in ("pg_alpha", "pg_beta", "hadir_alpha", "hadir_beta", "mu", "sigma", "sigma_inst_extra"):
        assert fast_row[col] == pytest.approx(ref_row[col], rel=1e-9)
    assert fast_row["pg_alpha"] + fast_row["pg_beta"] > 2.5  # never (1.0, 1.0)


def test_joint_four_factor_location_region_and_ppg_monotonicity() -> None:
    from cpns_skd.model_eb import fit_from_aggregates

    rng = np.random.default_rng(123)
    rows = []
    pg_scores: dict[str, np.ndarray] = {}
    region_score_offsets = {
        "jawa_bali": 6.0,
        "pusat_jabodetabek": 1.0,
        "sumatera": -1.0,
        "nt_maluku_papua": -8.0,
    }
    region_ppg = {
        "jawa_bali": 0.72,
        "pusat_jabodetabek": 0.62,
        "sumatera": 0.56,
        "nt_maluku_papua": 0.42,
    }
    loc_by_region = {
        "jawa_bali": "Balai Konservasi Jawa Tengah",
        "pusat_jabodetabek": "Sekretariat Jenderal | Biro Perencanaan",
        "sumatera": "Balai Konservasi Bengkulu",
        "nt_maluku_papua": "Balai Konservasi Papua",
    }
    for agency_idx, agency in enumerate(("Kementerian Kehutanan", "Kementerian Pertanian")):
        agency_shift = 2.0 if agency_idx == 0 else -2.0
        for region, score_off in region_score_offsets.items():
            for rep in range(3):
                key = f"{agency}|{region}|{rep}"
                n_hadir = 100
                n_pg = int(round(n_hadir * region_ppg[region]))
                rows.append({
                    "formation_key": key,
                    "instansi": agency,
                    "jabatan_formasi": "Pustakawan Ahli Pertama",
                    "lokasi_formasi": loc_by_region[region],
                    "kota_kab_formasi": None,
                    "job_family": "pustakawan",
                    "breadth": "eksklusif_perpus",
                    "location_region": region,
                    "n_peserta_2024": 110.0,
                    "n_hadir_2024": float(n_hadir),
                    "n_pg_2024": float(n_pg),
                    "n_non2024": 0.0,
                    "censored_hist": False,
                })
                pg_scores[key] = rng.normal(385.0 + agency_shift + score_off, 18.0, size=25)

    model = fit_from_aggregates(pd.DataFrame(rows), pg_scores, {"n_pg_scores_2024": 600})
    assert model.region_effects["jawa_bali"] > model.region_effects["pusat_jabodetabek"]
    assert model.region_effects["sumatera"] > model.region_effects["nt_maluku_papua"]
    assert model.pg_region_logodds_shifts["jawa_bali"] > model.pg_region_logodds_shifts["nt_maluku_papua"]

    targets = pd.DataFrame([
        {
            "target_uuid": "t_jawa",
            "instansi": "Kementerian Kehutanan",
            "jabatan": "Pustakawan Ahli Pertama",
            "nama_pendidikan": "S-1 ILMU PERPUSTAKAAN",
            "lokasi_formasi": "Balai Konservasi Jawa Tengah",
        },
        {
            "target_uuid": "t_papua",
            "instansi": "Kementerian Kehutanan",
            "jabatan": "Pustakawan Ahli Pertama",
            "nama_pendidikan": "S-1 ILMU PERPUSTAKAAN",
            "lokasi_formasi": "Balai Konservasi Papua",
        },
    ])
    params = target_parameters(model, targets).set_index("target_uuid")
    assert params.loc["t_jawa", "mu"] > params.loc["t_papua", "mu"]
    p_jawa = params.loc["t_jawa", "pg_alpha"] / (params.loc["t_jawa", "pg_alpha"] + params.loc["t_jawa", "pg_beta"])
    p_papua = params.loc["t_papua", "pg_alpha"] / (params.loc["t_papua", "pg_alpha"] + params.loc["t_papua", "pg_beta"])
    assert p_jawa > p_papua


def test_fast_vs_reference_parity_with_location_region_and_unique_region_edge_case() -> None:
    from cpns_skd.fast_backtest import SufficientFoldFitter, target_parameter_row_fast
    from cpns_skd.model_eb import fit_from_aggregates

    rng = np.random.default_rng(77)
    rows = []
    pg_scores: dict[str, np.ndarray] = {}
    specs = [
        ("A-jawa", "Instansi A", "Balai Jawa Tengah", "jawa_bali", 70, 392.0),
        ("A-sum", "Instansi A", "Balai Bengkulu", "sumatera", 55, 385.0),
        ("B-jawa", "Instansi B", "Balai Jawa Timur", "jawa_bali", 65, 390.0),
        ("B-papua", "Instansi B", "Balai Papua", "nt_maluku_papua", 40, 376.0),
        ("C-kal", "Instansi C", "Balai Kalimantan Timur", "kalimantan_sulawesi", 48, 381.0),
    ]
    for key, inst, loc, reg, n_pg, mean_score in specs:
        rows.append({
            "formation_key": key,
            "instansi": inst,
            "jabatan_formasi": "Pustakawan Ahli Pertama",
            "lokasi_formasi": loc,
            "kota_kab_formasi": None,
            "job_family": "pustakawan",
            "breadth": "eksklusif_perpus",
            "location_region": reg,
            "n_peserta_2024": 110.0,
            "n_hadir_2024": 100.0,
            "n_pg_2024": float(n_pg),
            "n_non2024": 0.0,
            "censored_hist": False,
        })
        pg_scores[key] = rng.normal(mean_score, 18.0, size=15)

    per_formation = pd.DataFrame(rows)
    fitter = SufficientFoldFitter(per_formation, pg_scores, {"n_pg_scores_2024": 75})

    # Hold out Instansi C (unique region kalimantan_sulawesi)
    fast_model = fitter.fit(exclude_keys={"C-kal"}, tau_year=0.0)
    ref_model = fit_from_aggregates(
        per_formation[per_formation["formation_key"] != "C-kal"],
        pg_scores,
        {"n_pg_scores_2024": 60},
        tau_year=0.0,
    )
    assert fast_model.mu0 == pytest.approx(ref_model.mu0, rel=1e-11)
    assert fast_model.tau_formation == pytest.approx(ref_model.tau_formation, rel=1e-11)
    for reg in ("jawa_bali", "sumatera", "nt_maluku_papua"):
        assert fast_model.region_effects.get(reg, 0.0) == pytest.approx(
            ref_model.region_effects.get(reg, 0.0), abs=1e-11
        )
        assert fast_model.pg_region_logodds_shifts.get(reg, 0.0) == pytest.approx(
            ref_model.pg_region_logodds_shifts.get(reg, 0.0), abs=1e-11
        )

    fast_row = target_parameter_row_fast(
        fast_model,
        target_uuid="C-kal",
        instansi="Instansi C",
        jabatan="Pustakawan Ahli Pertama",
        nama_pendidikan="S-1 ILMU PERPUSTAKAAN",
        lokasi_formasi="Balai Kalimantan Timur",
    )
    ref_row = target_parameters(
        ref_model,
        pd.DataFrame([
            {
                "target_uuid": "C-kal",
                "instansi": "Instansi C",
                "jabatan": "Pustakawan Ahli Pertama",
                "nama_pendidikan": "S-1 ILMU PERPUSTAKAAN",
                "lokasi_formasi": "Balai Kalimantan Timur",
            }
        ]),
    ).iloc[0].to_dict()
    for col in ("pg_alpha", "pg_beta", "hadir_alpha", "hadir_beta", "mu", "sigma", "sigma_inst_extra"):
        assert fast_row[col] == pytest.approx(ref_row[col], rel=1e-11)
