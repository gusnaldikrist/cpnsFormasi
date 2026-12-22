from __future__ import annotations

import math

import numpy as np
import pandas as pd

from cpns_measure.allocation import (
    DEFAULT_ALLOCATION_ARTIFACT,
    EXTERNAL_TUNED_ALLOCATION_ARTIFACT,
    LEGACY_ALLOCATION_ARTIFACT,
    allocate_formation_group,
    extract_features,
    load_prior_artifact,
)
from cpns_measure.supply import (
    CANONICAL_LIBRARY_KEY,
    build_cross_agency_quota_table,
    canonical_discipline_key,
    compute_supply_features,
    infer_province,
    load_pddikti_supply_reference,
)


def _sample_frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "instansi": "Instansi A",
                "nama_jabatan": "Pustakawan Ahli Pertama",
                "nama_pendidikan": "S-1 Perpustakaan",
                "lokasi_formasi": "Universitas Brawijaya | UPT Perpustakaan",
                "jenis_formasi": "UMUM",
                "jumlah": 4,
                "jml_peserta": 100,
            },
            {
                "instansi": "Instansi B",
                "nama_jabatan": "Pustakawan Ahli Pertama",
                "nama_pendidikan": "S-1 Ilmu Perpustakaan dan Informasi Islam",
                "lokasi_formasi": "Universitas Hasanuddin | UPT. Perpustakaan",
                "jenis_formasi": "UMUM",
                "jumlah": 4,
                "jml_peserta": 200,
            },
            {
                "instansi": "Instansi C",
                "nama_jabatan": "Pustakawan Ahli Pertama",
                "nama_pendidikan": "D-IV Perpustakaan Digital | S-1 Ilmu Perpustakaan",
                "lokasi_formasi": "Institut Teknologi Sumatera | Unit Penunjang Akademik",
                "jenis_formasi": "UMUM",
                "jumlah": 2,
                "jml_peserta": 50,
            },
            {
                "instansi": "Instansi D",
                "nama_jabatan": "Pustakawan Ahli Pertama",
                "nama_pendidikan": "S-1 Ilmu Perpustakaan",
                "lokasi_formasi": "Institut Teknologi Bandung | UPT Perpustakaan",
                "jenis_formasi": "UMUM",
                "jumlah": 2,
                "jml_peserta": 75,
            },
            {
                "instansi": "Instansi E",
                "nama_jabatan": "Analis Kebijakan Ahli Pertama",
                "nama_pendidikan": "S-1 Ilmu Hukum",
                "lokasi_formasi": "Kementerian X | Jakarta Pusat",
                "jenis_formasi": "UMUM",
                "jumlah": 38,
                "jml_peserta": 1000,
            },
        ]
    )


def test_bkn_library_nomenclature_parity_collapses_variants() -> None:
    variants = [
        "S-1 Perpustakaan",
        "S-1 Ilmu Perpustakaan",
        "S-1 Perpustakaan dan Sains Informasi",
        "S-1 Ilmu Perpustakaan dan Informasi Islam",
        "D-IV Perpustakaan Digital | S-1 Ilmu Perpustakaan",
        "D-III Perpustakaan",
    ]
    for text in variants:
        assert canonical_discipline_key(text) == CANONICAL_LIBRARY_KEY

    frame = _sample_frame()
    table = build_cross_agency_quota_table(frame)
    # 4 + 4 + 2 + 2 = 12 library quota, 38 law quota, total = 50
    assert table["total_quota"] == 50.0
    assert table["by_discipline"][CANONICAL_LIBRARY_KEY] == 12.0
    assert table["by_discipline"]["ILMU HUKUM"] == 38.0


def test_supply_features_are_zero_leakage() -> None:
    frame_a = _sample_frame()
    frame_b = frame_a.copy()
    frame_b["jml_peserta"] = [99999, 0, 1, 55555, 7]
    frame_b["peserta"] = [12, 34, 56, 78, 90]
    frame_b["pelamar"] = [0, 0, 0, 0, 0]

    feats_a = compute_supply_features(frame_a)
    feats_b = compute_supply_features(frame_b)
    pd.testing.assert_frame_equal(feats_a, feats_b)

    expected_lib_scarcity = math.log(50.0 / 12.0)
    expected_law_scarcity = math.log(50.0 / 38.0)
    assert np.allclose(feats_a.loc[:3, "discipline_seat_scarcity"], expected_lib_scarcity)
    assert math.isclose(feats_a.loc[4, "discipline_seat_scarcity"], expected_law_scarcity)


def test_pddikti_reference_provenance_and_safe_fallbacks() -> None:
    ref = load_pddikti_supply_reference()
    assert ref is not None
    assert ref["provenance"]["source_status"] == "curated_ordinal_proxy_from_bps_pddikti_2024"
    assert ref["provenance"]["source_url"].startswith("https://")
    assert ref["provenance"]["curated_at"]
    assert ref["provenance"]["fallback_policy"]
    assert abs(float(np.median(list(ref["province_supply_density_index"].values())))) < 1e-6

    assert infer_province("Lembaga Rahasia Tidak Dikenal", "", "", ref) is None

    unknown_df = pd.DataFrame(
        [
            {
                "instansi": "Entitas Misterius",
                "nama_jabatan": "Pustakawan Ahli Pertama",
                "nama_pendidikan": "S-1 Ilmu Perpustakaan",
                "lokasi_formasi": "Kampus Entah Berantah",
                "jenis_formasi": "UMUM",
                "jumlah": 1,
            }
        ]
    )
    feats = compute_supply_features(unknown_df, supply_ref=ref)
    assert feats.loc[0, "province_supply_density"] == 0.0
    assert feats.loc[0, "local_library_supply"] == 0.0
    assert feats.loc[0, "has_home_discipline_prodi"] == 0.0
    assert feats.loc[0, "discipline_seat_scarcity"] == 0.0


def test_multimajor_generalist_does_not_pollute_library_quota() -> None:
    df = pd.DataFrame(
        [
            {
                "instansi": "Kemendiktisaintek",
                "nama_jabatan": "Pustakawan Ahli Pertama",
                "nama_pendidikan": "S-1 Perpustakaan | S-1 Ilmu Perpustakaan dan Informasi Islam",
                "lokasi_formasi": "Universitas Brawijaya | UPT Perpustakaan",
                "jenis_formasi": "UMUM",
                "jumlah": 4,
            },
            {
                "instansi": "Badan Gizi Nasional",
                "nama_jabatan": "Penelaah Teknis Kebijakan",
                "nama_pendidikan": "S-1 Hukum | S-1 Akuntansi | S-1 Manajemen | S-1 Ilmu Perpustakaan",
                "lokasi_formasi": "Universitas Brawijaya | Bagian Umum",
                "jenis_formasi": "UMUM",
                "jumlah": 40,
            },
        ]
    )
    table = build_cross_agency_quota_table(df)
    assert math.isclose(table["by_discipline"][CANONICAL_LIBRARY_KEY], 4.0 + 40.0 / 4.0)
    feats = compute_supply_features(df, quota_context=table)
    assert feats.loc[0, "discipline_seat_scarcity"] > feats.loc[1, "discipline_seat_scarcity"]
    assert feats.loc[0, "has_home_discipline_prodi"] == 1.0
    assert feats.loc[1, "has_home_discipline_prodi"] == 0.0


def test_home_discipline_prodi_indicator_matches_verified_ptn() -> None:
    rows = [
        ("Universitas Brawijaya | UPT Perpustakaan", 1.0),
        ("Universitas Hasanuddin | UPT. Perpustakaan", 1.0),
        ("Universitas Sumatera Utara | Perpustakaan", 1.0),
        ("Universitas Padjadjaran | Direktorat Pendidikan Non Gelar", 1.0),
        ("Universitas Halu Oleo | Unit Penunjang Akademik Perpustakaan", 1.0),
        ("Universitas Terbuka | Pusat Perpustakaan dan Kearsipan", 1.0),
        ("Institut Teknologi Bandung | UPT Perpustakaan", 0.0),
        ("Institut Teknologi Sumatera | Unit Penunjang Akademik", 0.0),
        ("Institut Pertanian Bogor | Lembaga Manajemen Informasi", 0.0),
        ("Institut Teknologi Sepuluh Nopember | Perpustakaan", 0.0),
        ("Universitas Negeri Surabaya | UPT Perpustakaan", 0.0),
        ("Universitas Negeri Yogyakarta | Fakultas Vokasi", 0.0),
    ]
    df = pd.DataFrame(
        [
            {
                "instansi": "Kemendiktisaintek",
                "nama_jabatan": "Pustakawan Ahli Pertama",
                "nama_pendidikan": "S-1 Ilmu Perpustakaan",
                "lokasi_formasi": loc,
                "jenis_formasi": "UMUM",
                "jumlah": 1,
            }
            for loc, _ in rows
        ]
    )
    feats = compute_supply_features(df)
    expected = [flag for _, flag in rows]
    assert feats["has_home_discipline_prodi"].tolist() == expected


def test_existing_artifacts_remain_readable_with_exact_conservation() -> None:
    frame = _sample_frame()
    extracted = extract_features(frame)
    for col in (
        "discipline_seat_scarcity",
        "province_supply_density",
        "local_library_supply",
        "has_home_discipline_prodi",
    ):
        assert col in extracted.columns

    for path in (
        LEGACY_ALLOCATION_ARTIFACT,
        DEFAULT_ALLOCATION_ARTIFACT,
        EXTERNAL_TUNED_ALLOCATION_ARTIFACT,
    ):
        artifact = load_prior_artifact(path)
        assert artifact is not None
        out = allocate_formation_group(frame, 100.0, prior_artifact=artifact)
        assert math.isclose(float(out["point"].sum()), 100.0, rel_tol=1e-9, abs_tol=1e-9)
        assert np.all(np.isfinite(out[["point", "ci_low", "ci_high"]].to_numpy()))
