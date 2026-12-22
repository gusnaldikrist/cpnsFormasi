from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cpns_skd.model_eb import (
    EbModel,
    aggregate_hygiene,
    canonical_instansi,
    beta_posterior,
    beta_prior_moments,
    classify_breadth,
    classify_job_family,
    estimate_group_effects,
    fit_eb_model,
    shrinkage_factor,
    target_parameters,
)
from cpns_skd.simulate import simulate_eb_cutoffs


def test_job_family_classification_is_symmetric_2024_2026() -> None:
    cases = {
        "ARSIPARIS AHLI PERTAMA": "arsiparis",
        "Arsiparis Ahli Pertama": "arsiparis",
        "PUSTAKAWAN AHLI PERTAMA": "pustakawan",
        "Pustakawan Ahli Pertama": "pustakawan",
        "PENELAAH TEKNIS KEBIJAKAN": "penelaah_kebijakan",
        "Penelaah Teknis Kebijakan": "penelaah_kebijakan",
        "PRANATA KOMPUTER AHLI PERTAMA": "s1_teknis_stem",
        "STATISTISI AHLI PERTAMA": "s1_teknis_stem",
        "PERENCANA AHLI PERTAMA": "s1_sosial_admin",
        "ANALIS KEBIJAKAN AHLI PERTAMA": "s1_sosial_admin",
        "676 AHLI PERTAMA": "s1_lainnya",
    }
    for jabatan, expected in cases.items():
        assert classify_job_family(jabatan) == expected, jabatan


def test_breadth_classification_from_tokens() -> None:
    assert classify_breadth("(5100000) S-1 ILMU PERPUSTAKAAN") == "eksklusif_perpus"
    assert (
        classify_breadth("(5100000) S-1 ILMU PERPUSTAKAAN/(5100001) S-1 KEARSIPAN")
        == "eksklusif_perpus"
    )
    assert (
        classify_breadth(
            "D-IV ILMU PERPUSTAKAAN | D-IV PERPUSTAKAAN DIGITAL | "
            "S-1 ILMU PERPUSTAKAAN | S-1 ILMU INFORMASI DAN PERPUSTAKAAN | "
            "S-1 ILMU PERPUSTAKAAN DAN INFORMASI ISLAM"
        )
        == "eksklusif_perpus"
    )
    assert (
        classify_breadth("S-1 ILMU PERPUSTAKAAN ; S-1 HUKUM ; S-1 MANAJEMEN ; S-1 EKONOMI ; S-1 SOSIOLOGI")
        == "serumpun_terbatas"
    )
    # <=3 tokens but not perpus-family: not exclusive.
    assert classify_breadth("S-1 HUKUM ; S-1 MANAJEMEN") == "serumpun_terbatas"
    nine = " ; ".join(f"S-1 JURUSAN {index}" for index in range(9))
    assert classify_breadth(nine) == "lintas_jurusan_lebar"
    assert classify_breadth("S-1 Semua Jurusan") == "lintas_jurusan_lebar"


def test_beta_posterior_shrinks_small_samples_to_prior() -> None:
    prior_mean = 0.5
    small_a, small_b = beta_posterior(5.0, 5.0, successes=9, total=10)
    large_a, large_b = beta_posterior(5.0, 5.0, successes=900, total=1000)
    small_mean = small_a / (small_a + small_b)
    large_mean = large_a / (large_a + large_b)
    assert abs(small_mean - prior_mean) < abs(large_mean - prior_mean)
    assert large_mean > 0.85


def test_group_effect_shrinkage_increases_with_sample_size() -> None:
    assert shrinkage_factor(5, within_var=900.0, between_var=100.0) < shrinkage_factor(
        500, within_var=900.0, between_var=100.0
    )

    def spread(mean: float, n: int) -> np.ndarray:
        pattern = np.array([-10.0, 10.0])
        return mean + np.tile(pattern, int(np.ceil(n / 2)))[:n]

    _, effects, _, _ = estimate_group_effects(
        {"small": spread(420.0, 4), "large": spread(420.0, 400), "base": spread(380.0, 400)}
    )
    assert effects["small"] < effects["large"]
    assert effects["small"] > 0


def synthetic_frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    formations = pd.DataFrame(
        [
            {
                "formation_key": "F1", "instansi": "Kementerian Keuangan",
                "jabatan_formasi": "PUSTAKAWAN AHLI PERTAMA", "jenis_formasi": "UMUM",
                "jenjang_pendidikan": "S-1", "pendidikan_syarat": "(5100000) S-1 ILMU PERPUSTAKAAN",
                "kuota_formasi": 2,
            },
            {
                "formation_key": "F2", "instansi": "Kementerian Keuangan",
                "jabatan_formasi": "ARSIPARIS AHLI PERTAMA", "jenis_formasi": "UMUM",
                "jenjang_pendidikan": "S-1", "pendidikan_syarat": "(5100000) S-1 ILMU PERPUSTAKAAN",
                "kuota_formasi": 5,
            },
            {
                "formation_key": "F3", "instansi": "Kementerian Perdagangan",
                "jabatan_formasi": "PRANATA KOMPUTER AHLI PERTAMA", "jenis_formasi": "UMUM",
                "jenjang_pendidikan": "S-1/D-IV", "pendidikan_syarat": "(5100000) S-1 ILMU KOMPUTER",
                "kuota_formasi": 1,
            },
        ]
    )

    def participant(key: str, tahun: int, total: float | None, keterangan: str) -> dict[str, object]:
        if total is None:
            return {
                "formation_key": key, "tahun_skd": tahun, "twk": None, "tiu": None,
                "tkp": None, "total": None, "keterangan": keterangan,
            }
        return {
            "formation_key": key, "tahun_skd": tahun, "twk": 70, "tiu": 90,
            "tkp": total - 160, "total": total, "keterangan": keterangan,
        }

    participants = pd.DataFrame(
        [
            participant("F1", 2024, 400, "P/L"),
            participant("F1", 2024, 420, "P"),
            participant("F1", 2024, None, "TH"),
            participant("F1", 2023, 500, "P/L"),  # carry-over: excluded from 2024 difficulty
            participant("F2", 2024, 380, "P"),
            participant("F2", 2024, 300, "TL"),
            participant("F3", 2024, 460, "P/L"),
        ]
    )
    return formations, participants


def test_hygiene_excludes_carryover_and_keeps_censored_scores() -> None:
    formations, participants = synthetic_frames()
    per_formation, pg_scores, audit = aggregate_hygiene(formations, participants)
    by_key = per_formation.set_index("formation_key")

    assert by_key.loc["F1", "n_peserta_2024"] == 3
    assert by_key.loc["F1", "n_hadir_2024"] == 2
    assert by_key.loc["F1", "n_pg_2024"] == 2
    assert by_key.loc["F1", "n_non2024"] == 1
    assert sorted(pg_scores["F1"].tolist()) == [400.0, 420.0]  # 500 excluded
    # F1 is censored historically (2 PG <= 3*2) yet its individual scores
    # are retained for the score distribution estimation.
    assert bool(by_key.loc["F1", "censored_hist"]) is True
    assert audit["n_excluded_tahun_non2024"] == 1

    model = fit_eb_model(formations, participants)
    expected_mu = float(np.mean([400.0, 420.0, 380.0, 460.0]))
    assert model.mu0 == pytest.approx(expected_mu)
    assert model.training_counts["n_pg_scores_2024"] == 4


def manual_model() -> EbModel:
    return EbModel(
        corpus_instansi={"kementerian keuangan"},
        mu0=385.0,
        instansi_effects={"kementerian keuangan": 5.0},
        job_effects={"pustakawan": -8.0},
        breadth_effects={"eksklusif_perpus": -3.0, "lintas_jurusan_lebar": 4.0},
        sigma_inst=6.0,
        sigma_by_family={"pustakawan": 28.0},
        global_sigma=30.0,
        hadir_prior_global=(9.0, 1.0),
        pg_prior_global=(6.0, 4.0),
        hadir_prior_by_family={"pustakawan": (9.0, 1.0)},
        pg_prior_by_family={"pustakawan": (6.0, 4.0)},
        hadir_agg_by_family={"pustakawan": (90.0, 100.0)},
        pg_agg_by_family={"pustakawan": (55.0, 90.0)},
    )


def test_target_parameters_tiers_and_missing_family_prior() -> None:
    targets = pd.DataFrame(
        [
            {
                "target_uuid": "a", "instansi": "Kementerian Keuangan", "jabatan": "Pustakawan Ahli Pertama",
                "nama_pendidikan": "S-1 ILMU PERPUSTAKAAN",
            },
            {
                "target_uuid": "b", "instansi": "Kementerian Kehutanan", "jabatan": "PENELAAH TEKNIS KEBIJAKAN",
                "nama_pendidikan": "S-1 ILMU PERPUSTAKAAN ; S-1 HUKUM",
            },
            {
                "target_uuid": "c", "instansi": "Badan Gizi Nasional", "jabatan": "Pustakawan Ahli Pertama",
                "nama_pendidikan": "S-1 ILMU PERPUSTAKAAN",
            },
        ]
    )
    params = target_parameters(manual_model(), targets).set_index("target_uuid")

    assert params.loc["a", "evidence_tier"] == "Tier A"
    assert params.loc["a", "sigma_inst_extra"] == 0.0
    assert params.loc["a", "mu"] == pytest.approx(385 + 5 - 8 - 3)
    # Penelaah has no historical family aggregate: global prior predictive.
    assert params.loc["b", "evidence_tier"] == "Tier B"
    assert params.loc["b", "pg_alpha"] == 6.0
    assert params.loc["b", "pg_beta"] == 4.0
    assert params.loc["c", "evidence_tier"] == "Tier C"
    assert params.loc["c", "sigma_inst_extra"] == 6.0


def test_donor_tier_intervals_are_wider_than_direct_tier() -> None:
    def scenario(uuid: str, tier: str) -> dict[str, object]:
        return {
            "target_uuid": uuid, "formation_key": f"k-{uuid}", "instansi": "X",
            "jabatan": "Pustakawan Ahli Pertama", "lokasi_formasi": "L",
            "nama_pendidikan": "S-1 ILMU PERPUSTAKAAN", "kuota": 2,
            "scenario": "Base/Linear", "evidence_tier": tier,
            "n_point": 100.0, "n_low": 80.0, "n_high": 120.0,
        }

    def param(uuid: str, tier: str, extra: float) -> dict[str, object]:
        return {
            "target_uuid": uuid, "job_family": "pustakawan", "breadth": "eksklusif_perpus",
            "evidence_tier": tier, "mu": 385.0, "sigma": 30.0, "sigma_inst_extra": extra,
            "hadir_alpha": 180.0, "hadir_beta": 20.0, "pg_alpha": 110.0, "pg_beta": 90.0,
        }

    rows = pd.DataFrame([scenario("A", "Tier A"), scenario("B", "Tier B"), scenario("C", "Tier C")])
    params = pd.DataFrame([param("A", "Tier A", 0.0), param("B", "Tier B", 6.0), param("C", "Tier C", 6.0)])
    result = simulate_eb_cutoffs(rows, params, tau_year=15.0, n_iterations=20_000, seed=42)
    widths = dict(zip(result["evidence_tier"], result["cutoff_p90"] - result["cutoff_p50"]))
    assert widths["Tier B"] > widths["Tier A"]
    assert widths["Tier C"] > widths["Tier A"]


def test_tier_a_uses_agency_counts_tier_b_uses_prior_predictive() -> None:
    model = manual_model()
    model.pg_agg_by_agency_family[("kementerian keuangan", "pustakawan")] = (90.0, 100.0)
    model.hadir_agg_by_agency_family[("kementerian keuangan", "pustakawan")] = (95.0, 100.0)
    targets = pd.DataFrame(
        [
            {
                "target_uuid": "a", "instansi": "Kementerian Keuangan", "jabatan": "Pustakawan Ahli Pertama",
                "nama_pendidikan": "S-1 ILMU PERPUSTAKAAN",
            },
            {
                "target_uuid": "b", "instansi": "Kementerian Kehutanan", "jabatan": "Pustakawan Ahli Pertama",
                "nama_pendidikan": "S-1 ILMU PERPUSTAKAAN",
            },
        ]
    )
    params = target_parameters(model, targets).set_index("target_uuid")
    # Tier A predictive Beta keeps the posterior MEAN from agency counts but
    # retains formation-level predictive uncertainty instead of collapsing to
    # the total agency participant count (old posterior concentration=110).
    expected_pg_mean = (6.0 + 90.0) / (6.0 + 4.0 + 100.0)
    assert params.loc["a", "pg_alpha"] / (
        params.loc["a", "pg_alpha"] + params.loc["a", "pg_beta"]
    ) == pytest.approx(expected_pg_mean)
    assert 4.0 < params.loc["a", "pg_alpha"] + params.loc["a", "pg_beta"] < 20.0
    expected_hadir_mean = (9.0 + 95.0) / (9.0 + 1.0 + 100.0)
    assert params.loc["a", "hadir_alpha"] / (
        params.loc["a", "hadir_alpha"] + params.loc["a", "hadir_beta"]
    ) == pytest.approx(expected_hadir_mean)
    assert params.loc["a", "hadir_alpha"] + params.loc["a", "hadir_beta"] < 20.0
    # Tier B same family: prior predictive only, NOT the family aggregate.
    assert params.loc["b", "pg_alpha"] == 6.0
    assert params.loc["b", "pg_beta"] == 4.0


def test_kemendikbudristek_predecessor_alias_for_successor_agencies() -> None:
    model = manual_model()
    # Real 2024 header omits the comma before "dan" — normalization must still match.
    predecessor_raw = "kementerian pendidikan, kebudayaan, riset dan teknologi"
    predecessor = canonical_instansi(predecessor_raw)
    model.corpus_instansi = {predecessor_raw}
    model.instansi_effects = {predecessor: 7.0}
    model.pg_agg_by_agency_family[(predecessor, "pustakawan")] = (80.0, 100.0)
    targets = pd.DataFrame(
        [
            {
                "target_uuid": "saintek", "instansi": "Kementerian Pendidikan Tinggi, Sains, dan Teknologi",
                "jabatan": "Pustakawan Ahli Pertama", "nama_pendidikan": "S-1 ILMU PERPUSTAKAAN",
            },
            {
                "target_uuid": "dasmen", "instansi": "Kementerian Pendidikan Dasar dan Menengah",
                "jabatan": "Pustakawan Ahli Pertama", "nama_pendidikan": "S-1 ILMU PERPUSTAKAAN",
            },
        ]
    )
    params = target_parameters(model, targets).set_index("target_uuid")
    assert params.loc["saintek", "evidence_tier"] == "Tier A"
    assert params.loc["dasmen", "evidence_tier"] == "Tier A"
    # Predecessor agency effect (+7) inherited by both successors.
    assert params.loc["saintek", "mu"] == pytest.approx(385 + 7 - 8 - 3)
    # Agency-family predictive Beta: posterior mean from (80,100) counts,
    # concentration stays formation-level (non-collapsed).
    expected_pg_mean = (6.0 + 80.0) / (6.0 + 4.0 + 100.0)
    assert params.loc["saintek", "pg_alpha"] / (
        params.loc["saintek", "pg_alpha"] + params.loc["saintek", "pg_beta"]
    ) == pytest.approx(expected_pg_mean)
    assert params.loc["saintek", "pg_alpha"] + params.loc["saintek", "pg_beta"] < 20.0


def test_beta_prior_moments_weights_by_sample_size() -> None:
    # 50 tiny formations (n=1, 100% pass) + 1 large formation (n=500, 40% pass).
    # Sample-size weighting keeps the prior mean near 0.45 rather than ~0.99.
    successes = np.array([1.0] * 50 + [200.0])
    totals = np.array([1.0] * 50 + [500.0])
    alpha, beta = beta_prior_moments(successes, totals)
    mean = alpha / (alpha + beta)
    assert 0.40 <= mean <= 0.50


def test_successor_ministry_maps_to_predecessor_tier_a() -> None:
    model = manual_model()
    predecessor = "kementerian pendidikan kebudayaan riset dan teknologi"
    model.corpus_instansi.add(predecessor)
    model.instansi_effects[predecessor] = -4.0
    model.pg_agg_by_agency_family[(predecessor, "pustakawan")] = (70.0, 150.0)
    targets = pd.DataFrame(
        [
            {
                "target_uuid": "dikti",
                "instansi": "Kementerian Pendidikan Tinggi, Sains, dan Teknologi",
                "jabatan": "Pustakawan Ahli Pertama",
                "nama_pendidikan": "S-1 ILMU PERPUSTAKAAN",
            },
            {
                "target_uuid": "dasmen",
                "instansi": "Kementerian Pendidikan Dasar dan Menengah",
                "jabatan": "Pustakawan Ahli Pertama",
                "nama_pendidikan": "S-1 ILMU PERPUSTAKAAN",
            },
        ]
    )
    params = target_parameters(model, targets).set_index("target_uuid")
    assert params.loc["dikti", "evidence_tier"] == "Tier A"
    assert params.loc["dasmen", "evidence_tier"] == "Tier A"
    assert params.loc["dikti", "sigma_inst_extra"] == 0.0
    assert params.loc["dikti", "mu"] == pytest.approx(385 - 4 - 8 - 3)
    expected_pg_mean = (6.0 + 70.0) / (6.0 + 4.0 + 150.0)
    assert params.loc["dikti", "pg_alpha"] / (
        params.loc["dikti", "pg_alpha"] + params.loc["dikti", "pg_beta"]
    ) == pytest.approx(expected_pg_mean)
    assert params.loc["dikti", "pg_alpha"] + params.loc["dikti", "pg_beta"] < 20.0
