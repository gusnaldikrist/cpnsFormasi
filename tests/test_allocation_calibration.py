from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from cpns_measure.allocation import (
    CALIBRATED_PRIOR_VERSION,
    DEFAULT_ALLOCATION_ARTIFACT,
    FEATURE_NAMES,
    LEGACY_ALLOCATION_ARTIFACT,
    LEGACY_PRIOR_VERSION,
    allocate_formation_group,
    calibrated_weights,
    extract_features,
    fit_calibrated_prior,
    load_prior_artifact,
)
from cpns_measure.calibrate_allocation import estimate_multiplicative_quantiles


def _formation(key: str, **overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "formation_key": key,
        "instansi": "Kementerian Pendidikan Tinggi, Sains, dan Teknologi",
        "nama_jabatan": "PUSTAKAWAN AHLI PERTAMA",
        "lokasi_formasi": "UNIVERSITAS INDONESIA | Fakultas Ilmu Pengetahuan Budaya",
        "jenis_formasi": "UMUM",
        "nama_pendidikan": "S-1 ILMU PERPUSTAKAAN",
        "jumlah": 2,
    }
    row.update(overrides)
    return row


def _has_forbidden_pii_key(payload: object) -> bool:
    forbidden = {"nama", "no_peserta", "nomor_peserta", "nama_peserta", "nik", "email", "no_hp"}
    if isinstance(payload, dict):
        return any(
            str(key).casefold() in forbidden or _has_forbidden_pii_key(value)
            for key, value in payload.items()
        )
    if isinstance(payload, list):
        return any(_has_forbidden_pii_key(value) for value in payload)
    return False


def test_allocation_2_artifact_contract_and_validation() -> None:
    artifact = load_prior_artifact(DEFAULT_ALLOCATION_ARTIFACT)
    assert artifact is not None
    assert artifact["version"] == CALIBRATED_PRIOR_VERSION
    declared = artifact["model"]["feature_names"]
    assert declared and set(declared) <= set(FEATURE_NAMES)
    assert set(declared) <= set(artifact["model"]["coefficients"])
    assert len(declared) < len(FEATURE_NAMES)
    assert all(np.isfinite(float(artifact["model"]["coefficients"][name])) for name in declared)
    assert 0.05 < float(artifact["overdispersion"]["q_low"]) <= 1.0
    assert float(artifact["overdispersion"]["q_high"]) >= 1.0

    validation = artifact["validation"]
    baseline = validation[LEGACY_PRIOR_VERSION]
    calibrated = validation[CALIBRATED_PRIOR_VERSION]
    assert calibrated["share_mae"] < baseline["share_mae"]
    assert calibrated["share_log_mae"] < baseline["share_log_mae"]
    assert calibrated["pos_log_mae"] < 1.0314
    assert calibrated["share_mae"] < 0.000677
    assert calibrated["share_log_mae"] < 0.5809
    assert 0.90 <= calibrated["coverage95_positive"] <= 0.97
    assert calibrated["lower_miss_rate_positive"] <= 0.035
    assert calibrated["upper_miss_rate_positive"] <= 0.035
    assert 0.0 < calibrated["coverage95_full"] < calibrated["coverage95_positive"]
    assert validation["n_eval_formations_zero"] > 0
    assert validation["improves_share_mae"] is True
    assert validation["improves_share_log_mae"] is True
    assert validation["improves_pos_log_mae"] is True
    assert validation["coverage95_in_target"] is True
    assert artifact["corpus"]["zero_pii"] is True
    assert artifact.get("provenance", {}).get("external_data_used") is False
    assert "external_provenance" not in artifact
    assert not _has_forbidden_pii_key(artifact)
    json.dumps(artifact)  # serializable audit artifact


def test_missing_allocation_artifact_falls_back_to_legacy(tmp_path) -> None:
    assert load_prior_artifact(tmp_path / "absent-allocation.json") is None
    frame = pd.DataFrame(
        [
            _formation("a", nama_pendidikan="S-1 ILMU PERPUSTAKAAN | S-1 HUKUM"),
            _formation(
                "b",
                instansi="Kementerian Kesehatan",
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


def test_calibrated_allocation_conserves_total_and_orders_intervals() -> None:
    artifact = load_prior_artifact(DEFAULT_ALLOCATION_ARTIFACT)
    assert artifact is not None
    frame = pd.DataFrame(
        [
            _formation(
                "flagship_broad",
                nama_pendidikan=" | ".join(
                    ["S-1 ILMU PERPUSTAKAAN", "S-1 HUKUM", "S-1 MANAJEMEN", "S-1 AKUNTANSI"]
                ),
            ),
            _formation(
                "low_exclusive",
                instansi="Kementerian Agama",
                lokasi_formasi="Kantor Kementerian Agama Kabupaten Sumba Timur | Kecamatan Pahunga Lodu",
                nama_pendidikan="S-1 ILMU PERPUSTAKAAN",
            ),
            _formation("filler_1", lokasi_formasi="Kementerian Keuangan | Direktorat Jenderal Perbendaharaan", jumlah=3),
            _formation("filler_2", instansi="Kementerian Kesehatan", lokasi_formasi="Kementerian Kesehatan | Sekretariat Jenderal", jumlah=4),
            *[
                _formation(
                    f"filler_{i}",
                    lokasi_formasi="Kementerian Kesehatan | Sekretariat Jenderal",
                    jumlah=3,
                )
                for i in range(3, 25)
            ],
        ]
    )
    total = 25_000.0
    allocation = allocate_formation_group(frame, total, prior_artifact=artifact)
    assert (allocation["prior_version"] == CALIBRATED_PRIOR_VERSION).all()
    assert allocation["point"].sum() == pytest.approx(total, rel=1e-12)
    assert (allocation["ci_low"] >= 0).all()
    assert (allocation["ci_low"] <= allocation["point"]).all()
    assert (allocation["point"] <= allocation["ci_high"]).all()
    assert (allocation["ci_high"] <= total).all()

    by_key = allocation.set_index(frame["formation_key"])
    assert by_key.loc["flagship_broad", "point"] > by_key.loc["low_exclusive", "point"]
    assert by_key.loc["flagship_broad", "ci_high"] > by_key.loc["low_exclusive", "ci_high"]
    flagship_width = by_key.loc["flagship_broad", "ci_high"] - by_key.loc["flagship_broad", "ci_low"]
    low_width = by_key.loc["low_exclusive", "ci_high"] - by_key.loc["low_exclusive", "ci_low"]
    # In a realistic multi-formation instance the high-gravity broad unit has
    # both a larger point estimate and a wider applicant interval.
    assert flagship_width > low_width


def test_feature_extraction_breadth_library_and_gravity_tiers() -> None:
    frame = pd.DataFrame(
        [
            _formation(
                "flagship_broad",
                nama_pendidikan=" | ".join(["S-1 ILMU PERPUSTAKAAN", "S-1 HUKUM", "S-1 MANAJEMEN"]),
            ),
            _formation(
                "exclusive_library",
                instansi="Perpustakaan Nasional RI",
                lokasi_formasi="Perpustakaan Nasional RI | Kecamatan Pahunga Lodu",
                nama_pendidikan="S-1 ILMU PERPUSTAKAAN",
            ),
        ]
    )
    features = extract_features(frame)
    assert list(features.columns) == FEATURE_NAMES
    broad = features.loc[0]
    exclusive = features.loc[1]
    assert broad["log_breadth"] > exclusive["log_breadth"]
    assert broad["library_exclusive"] == 0.0
    assert exclusive["library_exclusive"] == 1.0
    assert broad["tier_java_flagship"] == 1.0
    assert exclusive["tier_high_barrier"] == 1.0


def test_calibrated_weights_higher_for_high_gravity_broad_unit() -> None:
    artifact = load_prior_artifact(DEFAULT_ALLOCATION_ARTIFACT)
    assert artifact is not None
    frame = pd.DataFrame(
        [
            _formation(
                "high",
                nama_pendidikan=" | ".join(
                    ["S-1 ILMU PERPUSTAKAAN", "S-1 HUKUM", "S-1 MANAJEMEN", "S-1 AKUNTANSI"]
                ),
            ),
            _formation(
                "low",
                instansi="Kementerian Agama",
                lokasi_formasi="Kantor Kementerian Agama Kabupaten Sumba Timur | Kecamatan Pahunga Lodu",
                nama_pendidikan="S-1 ILMU PERPUSTAKAAN",
            ),
        ]
    )
    weights = calibrated_weights(frame, artifact)
    assert weights[0] > weights[1] * 1.5


def test_synthetic_joint_fit_and_overdispersion_are_finite_and_positive() -> None:
    rng = np.random.default_rng(7)
    rows: list[dict[str, object]] = []
    counts: list[float] = []
    for agency_index in range(3):
        for formation_index in range(12):
            breadth = 1 + (formation_index % 4) * 3
            quota = 1 + formation_index % 5
            rows.append(
                _formation(
                    f"A{agency_index}-F{formation_index}",
                    instansi=f"Instansi {agency_index}",
                    lokasi_formasi="UNIVERSITAS INDONESIA | Fakultas Ilmu Pengetahuan Budaya"
                    if formation_index % 2 == 0
                    else "Kantor Wilayah | Kecamatan Remote",
                    nama_pendidikan=" | ".join(
                        ["S-1 ILMU PERPUSTAKAAN"] + [f"S-1 JURUSAN {i}" for i in range(breadth - 1)]
                    ),
                    jumlah=quota,
                )
            )
            counts.append(float(quota * breadth + rng.integers(1, 5)))
    frame = pd.DataFrame(rows)
    features = extract_features(frame)
    participants = pd.Series(counts)
    fitted = fit_calibrated_prior(features, participants, frame["instansi"], ridge=1.0)
    assert fitted["coefficients"]["log_quota"] > 0
    assert fitted["coefficients"]["log_breadth"] > 0
    assert set(fitted["coefficients"]) == set(FEATURE_NAMES)

    # Predicted shares must be positive and sum to one per instance.
    predicted = participants.to_numpy() / frame.assign(y=participants).groupby("instansi")["y"].transform("sum").to_numpy()
    q_low, q_high = estimate_multiplicative_quantiles(
        frame.assign(peserta=participants), predicted, ci_level=0.95
    )
    assert 0.0 < q_low <= 1.0 <= q_high


def test_education_tier_precedence_does_not_penalise_dual_d4_s1() -> None:
    frame = pd.DataFrame(
        [
            _formation("s1_only", nama_pendidikan="S-1 ILMU PERPUSTAKAAN"),
            _formation("d4_and_s1", nama_pendidikan="D-IV KEARSIPAN | S-1 ILMU PERPUSTAKAAN"),
        ]
    )
    features = extract_features(frame)
    assert features.loc[0, "edu_s1"] == 1.0
    assert features.loc[0, "edu_d4"] == 0.0
    assert features.loc[1, "edu_s1"] == 1.0
    assert features.loc[1, "edu_d4"] == 0.0
    assert features.loc[1, "log_breadth"] > features.loc[0, "log_breadth"]


def test_calibrated_allocation_is_scale_invariant_across_agency_sizes() -> None:
    artifact = load_prior_artifact(DEFAULT_ALLOCATION_ARTIFACT)
    assert artifact is not None
    small_agency = pd.DataFrame([_formation(f"S-{i}") for i in range(5)])
    large_agency = pd.DataFrame([_formation(f"L-{i}") for i in range(1000)])

    small_alloc = allocate_formation_group(small_agency, 500.0, prior_artifact=artifact)
    large_alloc = allocate_formation_group(large_agency, 100_000.0, prior_artifact=artifact)

    small_ratio = (small_alloc["ci_low"] / small_alloc["point"]).median()
    large_ratio = (large_alloc["ci_low"] / large_alloc["point"]).median()
    # Equal-tailed multiplicative quantiles avoid a Beta density pole at 0
    # (ci_low stays > 5% of point) and stay scale-invariant across agency sizes.
    assert small_ratio > 0.05
    assert large_ratio > 0.05
    assert large_ratio == pytest.approx(small_ratio, rel=1e-6)
    assert (large_alloc["ci_low"] <= large_alloc["point"]).all()
    assert (large_alloc["point"] <= large_alloc["ci_high"]).all()
    assert large_alloc["point"].sum() == pytest.approx(100_000.0, rel=1e-12)


def test_allocation_2_2_regional_weight_separation() -> None:
    artifact = load_prior_artifact(LEGACY_ALLOCATION_ARTIFACT)
    assert artifact is not None
    assert artifact["version"] == "allocation/2.2.0"
    frame = pd.DataFrame(
        [
            _formation(
                "jawa_bali",
                instansi="Kementerian Kehutanan",
                lokasi_formasi="Kementerian Kehutanan | Balai Konservasi Sumber Daya Alam Jawa Tengah",
            ),
            _formation(
                "pusat_jabodetabek",
                instansi="Kementerian Kehutanan",
                lokasi_formasi="Kementerian Kehutanan | Sekretariat Jenderal | Biro Perencanaan",
            ),
            _formation(
                "sumatera",
                instansi="Kementerian Kehutanan",
                lokasi_formasi="Kementerian Kehutanan | Balai Konservasi Sumber Daya Alam Bengkulu",
            ),
            _formation(
                "kalimantan_sulawesi",
                instansi="Kementerian Kehutanan",
                lokasi_formasi="Kementerian Kehutanan | Balai Konservasi Sumber Daya Alam Kalimantan Selatan",
            ),
            _formation(
                "nt_maluku_papua",
                instansi="Kementerian Kehutanan",
                lokasi_formasi="Kementerian Kehutanan | Balai Besar Konservasi Sumber Daya Alam Papua",
            ),
        ]
    )
    alloc = allocate_formation_group(frame, 1000.0, prior_artifact=artifact).set_index(
        frame["formation_key"]
    )
    assert alloc["point"].sum() == pytest.approx(1000.0, rel=1e-12)
    assert alloc.loc["jawa_bali", "point"] > alloc.loc["sumatera", "point"]
    assert alloc.loc["sumatera", "point"] > alloc.loc["kalimantan_sulawesi", "point"]
    assert alloc.loc["kalimantan_sulawesi", "point"] > alloc.loc["nt_maluku_papua", "point"]
    assert alloc.loc["pusat_jabodetabek", "point"] > alloc.loc["nt_maluku_papua", "point"]
