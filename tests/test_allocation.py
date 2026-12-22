from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from cpns_measure.allocation import (
    CALIBRATED_PRIOR_VERSION,
    DEFAULT_ALLOCATION_ARTIFACT,
    FEATURE_NAMES,
    LEGACY_PRIOR_VERSION,
    allocate_formation_group,
    calibrated_weights,
    extract_features,
    fit_calibrated_prior,
    load_prior_artifact,
)


def _formation(key: str, **overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "formation_key": key,
        "instansi": "Kementerian Pendidikan Tinggi, Sains, dan Teknologi",
        "nama_jabatan": "PUSTAKAWAN AHLI PERTAMA",
        "lokasi_formasi": "UNIVERSITAS INDONESIA | UPT Perpustakaan",
        "jenis_formasi": "UMUM",
        "nama_pendidikan": "S-1 ILMU PERPUSTAKAAN",
        "jumlah": 2,
    }
    row.update(overrides)
    return row


def _features_for_multiple(mapping: dict[str, str]) -> pd.DataFrame:
    rows = [
        _formation(name, nama_pendidikan=qualification)
        for name, qualification in mapping.items()
    ]
    return extract_features(pd.DataFrame(rows)).set_index(pd.Index(mapping.keys()))


def _corpus_2024_row(key: str, **overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "formation_key": key,
        "instansi": "Kementerian Pendidikan, Kebudayaan, Riset, dan Teknologi",
        "jabatan_formasi": "PUSTAKAWAN AHLI PERTAMA",
        "lokasi_formasi": "UNIVERSITAS HASANUDDIN | UPT. Perpustakaan",
        "kota_kab_formasi": "Makassar",
        "jenis_formasi": "UMUM",
        "pendidikan_syarat": "(5100001) S-1 ILMU PERPUSTAKAAN",
        "jenjang_pendidikan": "S-1",
        "kuota": 2,
    }
    row.update(overrides)
    return row


def test_education_tier_prefers_qualification_text_over_coarse_jenjang() -> None:
    frame = pd.DataFrame(
        [
            _corpus_2024_row(
                "historical_s3",
                pendidikan_syarat="(9001055) S-3 MANAJEMEN SUMBER DAYA ALAM",
                jenjang_pendidikan="S-2",
            ),
            _corpus_2024_row(
                "combined_s3_s1",
                pendidikan_syarat="(5100001) S-1 ILMU PERPUSTAKAAN/ (9001055) S-3 MANAJEMEN",
                jenjang_pendidikan="S-2",
            ),
            _corpus_2024_row("fallback_jenjang", pendidikan_syarat="", jenjang_pendidikan="S-2"),
            _corpus_2024_row("d4_with_space", pendidikan_syarat="(5000657) D- IV KEARSIPAN", jenjang_pendidikan="S-1"),
        ]
    )
    features = extract_features(frame).set_index(frame["formation_key"])

    assert features.loc["historical_s3", "edu_s3"] == 1.0
    assert features.loc["historical_s3", "edu_s2"] == 0.0
    assert features.loc["combined_s3_s1", "edu_s1"] == 1.0
    assert features.loc["combined_s3_s1", "edu_s3"] == 0.0
    assert features.loc["fallback_jenjang", "edu_s2"] == 1.0
    assert features.loc["fallback_jenjang", "edu_s3"] == 0.0
    assert features.loc["d4_with_space", "edu_d4"] == 1.0


def test_historical_2024_s3_rows_map_cleanly_to_edu_s3() -> None:
    duckdb = pytest.importorskip("duckdb")
    db_path = DEFAULT_ALLOCATION_ARTIFACT.parents[3] / "data" / "skd" / "skd_hist.duckdb"
    if not db_path.exists():
        pytest.skip(f"historical SKD database not available: {db_path}")
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        frame = con.execute(
            """
            SELECT f.formasi_id, f.instansi, f.jabatan_formasi, f.lokasi_formasi,
                   f.kota_kab_formasi, f.jenis_formasi, f.jenjang_pendidikan,
                   f.pendidikan_syarat, f.kuota_formasi AS kuota
            FROM skd_hist_formasi f
            JOIN skd_source_file s ON s.file_sha256 = f.file_sha256
            WHERE s.periode_seleksi = 2024
              AND upper(coalesce(f.pendidikan_syarat, '')) LIKE '%S-3%'
            """
        ).df()
    finally:
        con.close()
    assert len(frame) >= 700
    features = extract_features(frame)
    assert int(features["edu_s3"].sum()) >= 700
    assert int(features["edu_s2"].sum()) == 0


def test_edu_profesi_is_separated_from_edu_specialist() -> None:
    features = _features_for_multiple(
        {
            "profesi_dokter": "PROFESI DOKTER",
            "profesi_apoteker": "PROFESI APOTEKER",
            "profesi_ners": "D-IV KEPERAWATAN | PROFESI NERS",
            "spesialis": "SPESIALIS BEDAH",
            "subspesialis": "SUBSPESIALIS ONKOLOGI",
            "profesional_word": "S-1 BAHASA INGGRIS UNTUK KOMUNIKASI BISNIS DAN PROFESIONAL",
        }
    )
    for key in ("profesi_dokter", "profesi_apoteker"):
        assert features.loc[key, "edu_profesi"] == 1.0
        assert features.loc[key, "edu_specialist"] == 0.0
    # Combined D-IV + Ners still resolves the broadest tier (D-IV) first.
    assert features.loc["profesi_ners", "edu_d4"] == 1.0
    assert features.loc["profesi_ners", "edu_profesi"] == 0.0
    for key in ("spesialis", "subspesialis"):
        assert features.loc[key, "edu_specialist"] == 1.0
        assert features.loc[key, "edu_profesi"] == 0.0
    assert features.loc["profesional_word", "edu_profesi"] == 0.0
    assert features.loc["profesional_word", "edu_specialist"] == 0.0


def test_job_family_indicators_are_symmetric_across_2024_and_2026_aliases() -> None:
    jobs = [
        "Dosen Asisten Ahli",
        "Dosen Lektor",
        "Dosen Lektor Kepala",
        "Dosen Pengajar",
        "Perawat Ahli Pertama",
        "Apoteker Ahli Pertama",
        "Pustakawan Ahli Pertama",
        "Arsiparis Terampil",
        "Analis Kebijakan Ahli Pertama",
        "Pranata Laboratorium Pendidikan Ahli Pertama",
        None,
        "PENGOLAH DATA DAN INFORMASI",
        "PENGADMINISTRASI PERKANTORAN",
        "OPERATOR LAYANAN KESEHATAN",
    ]
    frame_2026 = pd.DataFrame(
        [_formation(f"F{i}", nama_jabatan=job) for i, job in enumerate(jobs)]
    )
    frame_2024 = pd.DataFrame(
        [
            _corpus_2024_row(f"F{i}", jabatan_formasi=job)
            for i, job in enumerate(jobs)
        ]
    )
    features_2026 = extract_features(frame_2026)
    features_2024 = extract_features(frame_2024)
    job_columns = [name for name in FEATURE_NAMES if name.startswith("job_")]
    pd.testing.assert_frame_equal(
        features_2026[job_columns], features_2024[job_columns]
    )

    indexed = features_2026.set_index(frame_2026["formation_key"])
    assert indexed.loc["F0", "job_dosen_aa"] == 1.0
    assert indexed.loc["F0", "job_dosen_lektor"] == 0.0
    assert indexed.loc["F1", "job_dosen_lektor"] == 1.0
    assert indexed.loc["F2", "job_dosen_lektor"] == 1.0
    assert indexed.loc["F3", "job_dosen_other"] == 1.0
    assert indexed.loc["F4", "job_nakes"] == 1.0
    assert indexed.loc["F5", "job_nakes"] == 1.0
    assert indexed.loc["F6", "job_pustakawan"] == 1.0
    assert indexed.loc["F7", "job_arsiparis"] == 1.0
    assert indexed.loc["F7", "job_terampil"] == 1.0
    assert indexed.loc["F8", "job_analis_admin"] == 1.0
    assert indexed.loc["F9", "job_nakes"] == 0.0
    assert (indexed.loc["F10", job_columns] == 0.0).all()
    assert indexed.loc["F11", "job_pelaksana_umum"] == 1.0
    assert indexed.loc["F12", "job_pelaksana_umum"] == 1.0
    assert indexed.loc["F13", "job_pelaksana_umum"] == 1.0
    assert indexed.loc["F6", "job_pelaksana_umum"] == 0.0

    missing_aliases = pd.DataFrame([_corpus_2024_row("M1")]).drop(
        columns=["jabatan_formasi"]
    )
    missing_features = extract_features(missing_aliases)
    assert (missing_features[job_columns] == 0.0).all().all()


def test_feature_contract_parity_across_2024_and_2026_aliases() -> None:
    rows_2024 = [
        _corpus_2024_row(
            "s3",
            jabatan_formasi="DOSEN LEKTOR",
            pendidikan_syarat="(9001055) S-3 MANAJEMEN",
            jenjang_pendidikan="S-2",
            lokasi_formasi="UNIVERSITAS HASANUDDIN | Rumah Sakit Pendidikan",
        ),
        _corpus_2024_row(
            "garuda",
            jabatan_formasi="PERAWAT AHLI PERTAMA",
            pendidikan_syarat="(4100230) D-III KEPERAWATAN",
            jenjang_pendidikan="D-III",
            lokasi_formasi="SMA Unggul Garuda Mempawah, Provinsi Kalimantan Barat",
        ),
    ]
    rows_2026 = [
        _formation(
            "s3",
            nama_jabatan="DOSEN LEKTOR",
            nama_pendidikan="(9001055) S-3 MANAJEMEN",
            group_pendidikan="S-2",
            lokasi_formasi="UNIVERSITAS HASANUDDIN | Rumah Sakit Pendidikan",
            jumlah=2,
        ),
        _formation(
            "garuda",
            nama_jabatan="PERAWAT AHLI PERTAMA",
            nama_pendidikan="(4100230) D-III KEPERAWATAN",
            group_pendidikan="D-III",
            lokasi_formasi="SMA Unggul Garuda Mempawah, Provinsi Kalimantan Barat",
            jumlah=2,
        ),
    ]
    features_2024 = extract_features(pd.DataFrame(rows_2024))
    features_2026 = extract_features(pd.DataFrame(rows_2026))
    assert list(features_2024.columns) == FEATURE_NAMES
    assert list(features_2026.columns) == FEATURE_NAMES
    pd.testing.assert_frame_equal(features_2024, features_2026)


def test_location_tiers_flagship_regional_garuda_and_rs_units() -> None:
    regional_flagships = [
        "UNIVERSITAS HASANUDDIN",
        "UNIVERSITAS SUMATERA UTARA",
        "UNIVERSITAS ANDALAS",
        "UNIVERSITAS UDAYANA",
        "INSTITUT TEKNOLOGI SUMATERA",
        "UNIVERSITAS SYIAH KUALA",
        "UNIVERSITAS SRIWIJAYA",
        "UNIVERSITAS SAM RATULANGI",
        "UNIVERSITAS LAMBUNG MANGKURAT",
        "UNIVERSITAS RIAU",
        "UNIVERSITAS LAMPUNG",
        "UNIVERSITAS MULAWARMAN",
        "UNIVERSITAS HALU OLEO",
    ]
    rows = [
        _formation(
            f"regional_{i}",
            lokasi_formasi=f"{name} | UPT Perpustakaan",
        )
        for i, name in enumerate(regional_flagships)
    ]
    rows.extend(
        [
            _formation(
                "java_flagship",
                lokasi_formasi="UNIVERSITAS INDONESIA | UPT Perpustakaan",
            ),
            _formation(
                "garuda_1",
                lokasi_formasi="SMA Unggul Garuda Mempawah, Provinsi Kalimantan Barat",
            ),
            _formation(
                "garuda_2",
                lokasi_formasi="SMA Unggul Garuda Rejang Lebong, Provinsi Bengkulu | Subbagian Tata Usaha",
            ),
            _formation(
                "rs_pendidikan",
                lokasi_formasi="UNIVERSITAS HASANUDDIN | Rumah Sakit Pendidikan",
            ),
            _formation(
                "rsgm",
                lokasi_formasi="UNIVERSITAS HASANUDDIN | Rumah Sakit Gigi dan Mulut Unhas",
            ),
            _formation(
                "rsud",
                lokasi_formasi="Pemerintah Daerah | RSUD Kota Makassar",
            ),
            _formation(
                "rsup",
                lokasi_formasi="Kementerian Kesehatan | RSUP Dr. Wahidin Sudirohusodo",
            ),
            _formation(
                "rsptn",
                lokasi_formasi="UNIVERSITAS JEMBER | Biro Keuangan dan Umum | RSPTN",
            ),
            _formation(
                "non_rs",
                lokasi_formasi="UNIVERSITAS X | Program Studi Administrasi Rumah Sakit",
            ),
        ]
    )
    frame = pd.DataFrame(rows)
    features = extract_features(frame).set_index(frame["formation_key"])

    for i in range(len(regional_flagships)):
        key = f"regional_{i}"
        assert features.loc[key, "tier_regional_flagship"] == 1.0
        assert features.loc[key, "tier_java_flagship"] == 0.0
        assert features.loc[key, "tier_regional_hub"] == 0.0
        assert features.loc[key, "tier_high_barrier"] == 0.0
    assert features.loc["java_flagship", "tier_java_flagship"] == 1.0
    assert features.loc["java_flagship", "tier_regional_flagship"] == 0.0

    for key in ("garuda_1", "garuda_2"):
        assert features.loc[key, "is_garuda_unit"] == 1.0
        assert features.loc[key, "tier_high_barrier"] == 1.0
        assert features.loc[key, "tier_regional_hub"] == 0.0
        assert features.loc[key, "tier_central_ministry"] == 0.0

    for key in ("rs_pendidikan", "rsgm", "rsud", "rsup", "rsptn"):
        assert features.loc[key, "is_rs_unit"] == 1.0
    assert features.loc["non_rs", "is_rs_unit"] == 0.0


def test_library_placement_and_nomenclature_signals() -> None:
    rows = [
        _formation(
            "unesa_upt",
            instansi="Kementerian Pendidikan Tinggi",
            lokasi_formasi="UNIVERSITAS NEGERI SURABAYA | UPT Perpustakaan",
            nama_jabatan="PUSTAKAWAN AHLI PERTAMA",
            nama_pendidikan="S-1 ILMU PERPUSTAKAAN | S-1 ILMU PERPUSTAKAAN DAN INFORMASI",
        ),
        _formation(
            "unesa_fmipa",
            instansi="Kementerian Pendidikan Tinggi",
            lokasi_formasi="UNIVERSITAS NEGERI SURABAYA | Fakultas Matematika dan Ilmu Pengetahuan Alam",
            nama_jabatan="PUSTAKAWAN AHLI PERTAMA",
            nama_pendidikan="S-1 ILMU PERPUSTAKAAN | S-1 ILMU PERPUSTAKAAN DAN INFORMASI",
        ),
        _formation(
            "unhas_upt",
            instansi="Kementerian Pendidikan Tinggi",
            lokasi_formasi="UNIVERSITAS HASANUDDIN | UPT. Perpustakaan",
            nama_jabatan="PUSTAKAWAN AHLI PERTAMA",
            nama_pendidikan=(
                "D-IV ILMU PERPUSTAKAAN | D-IV PERPUSTAKAAN DIGITAL | "
                "S-1 ILMU PERPUSTAKAAN | S-1 ILMU INFORMASI DAN PERPUSTAKAAN | "
                "S-1 ILMU PERPUSTAKAAN DAN INFORMASI ISLAM"
            ),
        ),
        _formation(
            "unpad_direktorat",
            instansi="Kementerian Pendidikan Tinggi",
            lokasi_formasi="UNIVERSITAS PADJADJARAN | Direktorat Pendidikan Non Gelar",
            nama_jabatan="PUSTAKAWAN AHLI PERTAMA",
            nama_pendidikan="S-1 ILMU PERPUSTAKAAN",
        ),
        _formation(
            "islam_single",
            nama_pendidikan="S-1 ILMU PERPUSTAKAAN DAN INFORMASI ISLAM",
        ),
        _formation(
            "d4_only",
            nama_pendidikan="D-IV ILMU PERPUSTAKAAN",
        ),
        _formation(
            "kemenkeu_itjen",
            instansi="Kementerian Keuangan",
            lokasi_formasi="Inspektorat Jenderal (ITJEN)",
            nama_jabatan="PENELAAH TEKNIS KEBIJAKAN",
            nama_pendidikan="D-IV KEARSIPAN | S-1 ILMU PERPUSTAKAAN",
        ),
    ]
    frame = pd.DataFrame(rows)
    features = extract_features(frame).set_index(frame["formation_key"])

    assert features.loc["unesa_upt", "is_upt_perpus"] == 1.0
    assert features.loc["unesa_upt", "is_non_upt_perpus"] == 0.0
    assert features.loc["unesa_fmipa", "is_upt_perpus"] == 0.0
    assert features.loc["unesa_fmipa", "is_non_upt_perpus"] == 1.0
    assert features.loc["unhas_upt", "is_upt_perpus"] == 1.0
    assert features.loc["unhas_upt", "is_non_upt_perpus"] == 0.0
    assert features.loc["unpad_direktorat", "is_upt_perpus"] == 0.0
    assert features.loc["unpad_direktorat", "is_non_upt_perpus"] == 1.0
    assert features.loc["kemenkeu_itjen", "is_upt_perpus"] == 0.0
    assert features.loc["kemenkeu_itjen", "is_non_upt_perpus"] == 0.0
    assert features.loc["unhas_upt", "library_islam_or_multi"] == 1.0
    assert features.loc["unpad_direktorat", "library_islam_or_multi"] == 0.0
    assert features.loc["islam_single", "library_islam_or_multi"] == 1.0
    assert features.loc["d4_only", "d4_only_niche"] == 1.0
    assert features.loc["unpad_direktorat", "d4_only_niche"] == 0.0
    assert features.loc["unhas_upt", "d4_only_niche"] == 0.0


def test_intra_instance_same_jab_reg_count_is_order_invariant_and_agency_scoped() -> None:
    rows = [
        _formation(
            "a1",
            instansi="Instansi A",
            nama_jabatan="PUSTAKAWAN AHLI PERTAMA",
            lokasi_formasi="UNIVERSITAS PADJADJARAN | Bandung",
        ),
        _formation(
            "a2",
            instansi="Instansi A",
            nama_jabatan="PUSTAKAWAN AHLI PERTAMA",
            lokasi_formasi="UNIVERSITAS PADJADJARAN | Cirebon",
        ),
        _formation(
            "a3",
            instansi="Instansi A",
            nama_jabatan="PUSTAKAWAN AHLI PERTAMA",
            lokasi_formasi="UNIVERSITAS PADJADJARAN | Tasikmalaya",
        ),
        _formation(
            "a_single_job",
            instansi="Instansi A",
            nama_jabatan="ANALIS HUKUM AHLI PERTAMA",
            lokasi_formasi="UNIVERSITAS PADJADJARAN | Bandung",
        ),
        _formation(
            "b1",
            instansi="Instansi B",
            nama_jabatan="PUSTAKAWAN AHLI PERTAMA",
            lokasi_formasi="UNIVERSITAS HASANUDDIN | Makassar",
        ),
        _formation(
            "b2",
            instansi="Instansi B",
            nama_jabatan="PUSTAKAWAN AHLI PERTAMA",
            lokasi_formasi="UNIVERSITAS HASANUDDIN | Gowa",
        ),
    ]
    frame = pd.DataFrame(rows)
    features = extract_features(frame).set_index(frame["formation_key"])
    assert features.loc["a1", "log_same_jab_reg_count"] == pytest.approx(math.log(3.0))
    assert features.loc["a2", "log_same_jab_reg_count"] == pytest.approx(math.log(3.0))
    assert features.loc["a3", "log_same_jab_reg_count"] == pytest.approx(math.log(3.0))
    assert features.loc["a_single_job", "log_same_jab_reg_count"] == 0.0
    assert features.loc["b1", "log_same_jab_reg_count"] == pytest.approx(math.log(2.0))
    assert features.loc["b2", "log_same_jab_reg_count"] == pytest.approx(math.log(2.0))

    shuffled = frame.sample(frac=1.0, random_state=42).reset_index(drop=True)
    shuffled_features = extract_features(shuffled).set_index(shuffled["formation_key"])
    for column in FEATURE_NAMES:
        left = features[column].sort_index()
        right = shuffled_features[column].sort_index()
        assert left.equals(right), column

    single_agency = frame[frame["instansi"] == "Instansi A"]
    single_features = extract_features(single_agency).set_index(single_agency["formation_key"])
    assert single_features.loc["a1", "log_same_jab_reg_count"] == pytest.approx(math.log(3.0))
    one_row = extract_features(frame.iloc[:1])
    assert one_row.loc[0, "log_same_jab_reg_count"] == 0.0


def test_legacy_allocation_fallback_remains_intact_and_old_artifact_is_readable() -> None:
    frame = pd.DataFrame(
        [
            _formation("a", nama_pendidikan="S-1 ILMU PERPUSTAKAAN | S-1 HUKUM"),
            _formation(
                "b",
                instansi="Kementerian Kesehatan",
                nama_jabatan="PERAWAT AHLI PERTAMA",
                lokasi_formasi="Kementerian Kesehatan | Kecamatan Pahunga Lodu",
                nama_pendidikan="S-1 ILMU PERPUSTAKAAN",
                jumlah=5,
            ),
        ]
    )
    total = 4321.0
    allocation = allocate_formation_group(frame, total, prior_artifact=None)
    assert (allocation["prior_version"] == LEGACY_PRIOR_VERSION).all()
    assert allocation["point"].sum() == pytest.approx(total, rel=1e-12)
    assert (allocation["ci_low"] >= 0).all()
    assert (allocation["ci_low"] <= allocation["point"]).all()
    assert (allocation["point"] <= allocation["ci_high"]).all()
    assert (allocation["ci_high"] <= total).all()

    artifact = load_prior_artifact(DEFAULT_ALLOCATION_ARTIFACT)
    assert artifact is not None
    assert artifact["version"] == CALIBRATED_PRIOR_VERSION
    declared = artifact["model"]["feature_names"]
    assert set(declared) <= set(FEATURE_NAMES)
    assert set(declared) <= set(artifact["model"]["coefficients"])
    assert all(np.isfinite(float(artifact["model"]["coefficients"][name])) for name in declared)
    weights = calibrated_weights(frame, artifact)
    assert weights.shape == (2,) and np.all(weights > 0)


def test_extract_features_handles_empty_and_missing_optional_columns() -> None:
    empty = pd.DataFrame(
        columns=["lokasi_formasi", "jenis_formasi", "jumlah", "nama_pendidikan"]
    )
    empty_features = extract_features(empty)
    assert list(empty_features.columns) == FEATURE_NAMES
    assert len(empty_features) == 0

    minimal = pd.DataFrame([{"kuota": 1}])
    minimal_features = extract_features(minimal)
    assert list(minimal_features.columns) == FEATURE_NAMES
    assert minimal_features.loc[0, "log_quota"] == 0.0
    assert (minimal_features.loc[0, "job_nakes"] == 0.0)


def test_fit_calibrated_prior_accepts_extended_feature_contract() -> None:
    rows = []
    counts = []
    for agency in ("A", "B"):
        for i in range(8):
            rows.append(
                _corpus_2024_row(
                    f"{agency}-{i}",
                    instansi=f"Instansi {agency}",
                    jabatan_formasi="DOSEN ASISTEN AHLI"
                    if i % 2 == 0
                    else "PUSTAKAWAN AHLI PERTAMA",
                    pendidikan_syarat="(9001055) S-3 MANAJEMEN"
                    if i % 3 == 0
                    else "(5100001) S-1 ILMU PERPUSTAKAAN",
                    jenjang_pendidikan="S-2" if i % 3 == 0 else "S-1",
                    lokasi_formasi="UNIVERSITAS HASANUDDIN | Rumah Sakit Pendidikan"
                    if i % 2 == 0
                    else "UNIVERSITAS INDONESIA | UPT Perpustakaan",
                    kuota=1 + i % 3,
                )
            )
            counts.append(float(5 + i))
    frame = pd.DataFrame(rows)
    features = extract_features(frame)
    fitted = fit_calibrated_prior(features, pd.Series(counts), frame["instansi"], ridge=1.0)
    assert set(fitted["coefficients"]) == set(FEATURE_NAMES)
    assert all(np.isfinite(value) for value in fitted["coefficients"].values())


def test_library_nomenclature_variants_collapse_to_single_discipline() -> None:
    from cpns_measure.allocation import count_qualification_majors

    ub_edu = (
        "S-1 PERPUSTAKAAN | S-1 ILMU PERPUSTAKAAN DAN INFORMASI ISLAM | "
        "S-1 PERPUSTAKAAN DAN SAINS INFORMASI"
    )
    itb_edu = "S-1 ILMU PERPUSTAKAAN"
    unhas_edu = (
        "D-IV ILMU PERPUSTAKAAN | D-IV PERPUSTAKAAN DIGITAL | "
        "S-1 ILMU PERPUSTAKAAN | S-1 ILMU INFORMASI DAN PERPUSTAKAAN | "
        "S-1 ILMU PERPUSTAKAAN DAN INFORMASI ISLAM"
    )
    mixed_edu = (
        "S-1 ILMU PERPUSTAKAAN | S-1 PERPUSTAKAAN DAN SAINS INFORMASI | S-1 HUKUM"
    )
    coded_2024 = (
        "(5180000) S-1 ILMU PERPUSTAKAAN/ (5190017) S-1 ILMU PERPUSTAKAAN DAN INFORMASI/ "
        "(9000700) S-1 PERPUSTAKAAN DAN ILMU INFORMASI"
    )

    assert count_qualification_majors(ub_edu) == 1
    assert count_qualification_majors(itb_edu) == 1
    assert count_qualification_majors(unhas_edu) == 1
    assert count_qualification_majors(mixed_edu) == 2
    assert count_qualification_majors(coded_2024) == 1

    frame = pd.DataFrame(
        [
            _formation("ub", nama_pendidikan=ub_edu, jumlah=2),
            _formation("itb", nama_pendidikan=itb_edu, jumlah=2),
            _formation("mixed", nama_pendidikan=mixed_edu, jumlah=2),
        ]
    )
    features = extract_features(frame).set_index(frame["formation_key"])
    assert features.loc["ub", "log_breadth"] == pytest.approx(features.loc["itb", "log_breadth"])
    assert features.loc["ub", "library_exclusive"] == 1.0
    assert features.loc["itb", "library_exclusive"] == 1.0
    assert features.loc["mixed", "library_exclusive"] == 0.0
    assert features.loc["mixed", "log_breadth"] > features.loc["ub", "log_breadth"]
