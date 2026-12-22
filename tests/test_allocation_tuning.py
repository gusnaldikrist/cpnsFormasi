from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from cpns_measure.allocation import (
    CALIBRATED_PRIOR_VERSION,
    DEFAULT_ALLOCATION_ARTIFACT,
    EXTERNAL_TUNED_ALLOCATION_ARTIFACT,
    EXTERNAL_TUNED_PRIOR_VERSION,
    FEATURE_NAMES,
    LEGACY_ALLOCATION_ARTIFACT,
    allocate_formation_group,
    calibrated_log_weights,
    calibrated_weights,
    extract_features,
    fit_calibrated_prior,
    load_prior_artifact,
)
from cpns_measure.calibrate_allocation import (
    DEFAULT_EXTERNAL_BENCHMARK,
    EXTERNAL_SOURCE_STATUS,
    _group_kfold_folds,
    load_external_benchmark,
)


def _synthetic_frame() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for agency_index, agency_size in enumerate((4, 30, 120)):
        for i in range(agency_size):
            rows.append(
                {
                    "formation_key": f"A{agency_index}-{i}",
                    "instansi": f"Instansi {agency_index}",
                    "nama_jabatan": "DOSEN ASISTEN AHLI" if i % 2 == 0 else "PUSTAKAWAN AHLI PERTAMA",
                    "lokasi_formasi": "UNIVERSITAS INDONESIA | UPT Perpustakaan"
                    if i % 3 == 0
                    else "UNIVERSITAS HASANUDDIN | Rumah Sakit Pendidikan",
                    "jenis_formasi": "UMUM",
                    "nama_pendidikan": "S-1 ILMU PERPUSTAKAAN"
                    if i % 3 == 0
                    else "S-3 MANAJEMEN",
                    "jumlah": 1 + i % 4,
                }
            )
    frame = pd.DataFrame(rows)
    participants = np.asarray(
        [
            float((i % 5) + 1 + 4 * (agency_index + 1))
            for agency_index, agency_size in enumerate((4, 30, 120))
            for i in range(agency_size)
        ]
    )
    return frame, participants


def test_agency_weighting_options_are_deterministic_and_balanced() -> None:
    frame, participants = _synthetic_frame()
    features = extract_features(frame)
    fitted_raw = fit_calibrated_prior(
        features, participants, frame["instansi"], ridge=1.0, agency_weighting="raw"
    )
    fitted_sqrt = fit_calibrated_prior(
        features, participants, frame["instansi"], ridge=1.0, agency_weighting="sqrt"
    )
    fitted_equal = fit_calibrated_prior(
        features, participants, frame["instansi"], ridge=1.0, agency_weighting="equal"
    )
    assert fitted_raw["agency_weighting"] == "raw"
    assert fitted_sqrt["agency_weighting"] == "sqrt"
    assert fitted_equal["agency_weighting"] == "equal"
    assert fitted_raw["agency_weight_summary"]["mean_weight"] == pytest.approx(1.0)
    assert fitted_sqrt["agency_weight_summary"]["mean_weight"] == pytest.approx(1.0)
    assert fitted_equal["agency_weight_summary"]["mean_weight"] == pytest.approx(1.0)
    assert fitted_raw["agency_weight_summary"]["n_agencies"] == 3

    # Re-running each option must be bit-for-bit deterministic.
    for option, reference in (
        ("raw", fitted_raw),
        ("sqrt", fitted_sqrt),
        ("equal", fitted_equal),
    ):
        repeat = fit_calibrated_prior(
            features, participants, frame["instansi"], ridge=1.0, agency_weighting=option
        )
        assert repeat["coefficients"] == reference["coefficients"]
        assert repeat["intercept"] == reference["intercept"]

    # Balancing changes how much the dominant agency drives the fit.
    assert fitted_raw["coefficients"] != fitted_equal["coefficients"]

    # Every agency's predicted shares remain normalized to one.
    model = {"model": fitted_sqrt}
    for agency, group in frame.groupby("instansi"):
        weights = calibrated_log_weights(features.loc[group.index], model)
        shares = weights / weights.sum()
        assert shares.sum() == pytest.approx(1.0, rel=1e-12)
        assert np.all(shares > 0)
        assert group.shape[0] == len(shares)

    with pytest.raises(ValueError, match="agency_weighting"):
        fit_calibrated_prior(
            features, participants, frame["instansi"], agency_weighting="unknown"
        )


def test_per_feature_ridge_and_feature_selection_contracts() -> None:
    frame, participants = _synthetic_frame()
    features = extract_features(frame)
    selected = ["log_quota", "log_breadth", "edu_s3", "job_pustakawan"]
    fitted = fit_calibrated_prior(
        features,
        participants,
        frame["instansi"],
        ridge={"log_quota": 0.5, "edu_s3": 4.0},
        feature_ridge={"job_pustakawan": 2.0},
        agency_weighting="equal",
        feature_names=selected,
    )
    assert fitted["feature_names"] == selected
    assert set(fitted["coefficients"]) == set(selected)
    assert fitted["feature_ridge"]["log_quota"] == pytest.approx(0.5)
    assert fitted["feature_ridge"]["edu_s3"] == pytest.approx(4.0)
    assert fitted["feature_ridge"]["job_pustakawan"] == pytest.approx(2.0)
    assert fitted["feature_ridge"]["log_breadth"] == pytest.approx(0.0)
    assert all(np.isfinite(value) for value in fitted["coefficients"].values())

    strongly_regularized = fit_calibrated_prior(
        features,
        participants,
        frame["instansi"],
        ridge=1.0,
        feature_ridge={"log_quota": 1e9},
        feature_names=selected,
    )
    assert abs(strongly_regularized["coefficients"]["log_quota"]) < abs(
        fitted["coefficients"]["log_quota"]
    )

    with pytest.raises(ValueError, match="unknown feature"):
        fit_calibrated_prior(
            features,
            participants,
            frame["instansi"],
            ridge={"not_a_feature": 1.0},
            feature_names=selected,
        )
    with pytest.raises(ValueError, match=">= 0"):
        fit_calibrated_prior(
            features,
            participants,
            frame["instansi"],
            ridge=1.0,
            feature_ridge={"log_quota": -1.0},
            feature_names=selected,
        )


def test_official_and_external_artifacts_are_separate_and_audited() -> None:
    official = load_prior_artifact(DEFAULT_ALLOCATION_ARTIFACT)
    external = load_prior_artifact(EXTERNAL_TUNED_ALLOCATION_ARTIFACT)
    assert official is not None and external is not None
    assert official["version"] == CALIBRATED_PRIOR_VERSION == "allocation/3.0.0"
    assert external["version"] == EXTERNAL_TUNED_PRIOR_VERSION == "allocation/3.0.0-ext2026"
    assert official["version"] != external["version"]
    assert set(official["model"]["feature_names"]) < set(FEATURE_NAMES)
    assert set(external["model"]["feature_names"]) <= set(FEATURE_NAMES)
    assert "d4_only_niche" not in official["model"]["feature_names"]
    assert "d4_only_niche" not in external["model"]["feature_names"]
    assert max(abs(value) for value in official["model"]["coefficients"].values()) < 5.0
    assert max(abs(value) for value in external["model"]["coefficients"].values()) < 5.0
    assert official["provenance"]["external_data_used"] is False
    assert official["provenance"]["track"] == "official_bkn_only_2024"
    assert "external_provenance" not in official
    assert external["provenance"]["external_data_used"] is True
    assert external["provenance"]["track"] == "experimental_dual_track_ext2026"
    assert external["external_provenance"]["source_status"] == EXTERNAL_SOURCE_STATUS
    assert len(external["external_provenance"]["source_sha256"]) == 64
    assert len(external["external_provenance"]["sha256"]) == 64
    assert external["corpus"]["external_2026_rows"] == 7254
    assert external["corpus"]["external_2026_total_pelamar"] == 53503
    assert official["corpus"].get("external_2026_rows") is None

    official_validation = official["validation"]
    loio = official_validation[CALIBRATED_PRIOR_VERSION]
    assert loio["share_mae"] < 0.000677
    assert loio["share_log_mae"] < 0.5809
    assert loio["pos_log_mae"] <= 1.0314
    zero_shot = official_validation["external_2026_0shot"]
    assert zero_shot["rmsle"] < 1.118
    assert zero_shot["pos_log_mae"] < 1.632
    assert zero_shot["spearman"] > 0.527
    assert zero_shot["n_zero_applicants"] > 0
    assert "unhas_all" in zero_shot["diagnostics"]
    assert "sma_unggul_garuda" in zero_shot["diagnostics"]
    if "external_2026_kemenkum_0shot" in official_validation:
        kk0 = official_validation["external_2026_kemenkum_0shot"]
        assert kk0["n_rows"] == 23
        assert kk0["rmsle"] < 0.90
        assert kk0["spearman"] > 0.80

    external_validation = external["validation"]
    oof = external_validation["external_2026_oof_ptn"]
    assert oof["n_folds"] == 5
    assert oof["fold_group_column"] == "parent_unit"
    assert oof["pustakawan_umum_44"]["n_rows"] == 44
    assert oof["pustakawan_umum_44"]["spearman"] >= 0.75
    assert oof["pustakawan_umum_44"]["rmsle"] < 0.95
    assert oof["rmsle"] < 0.95
    assert oof["spearman"] > 0.527
    unhas_ratio = oof["diagnostics"]["unhas_all"]["predicted_to_actual_ratio"]
    assert unhas_ratio is not None and 0.8 <= unhas_ratio <= 1.25
    assert oof["diagnostics"]["pustakawan_unhas_vs_unpad"]["unhas_gt_unpad"] is True
    assert oof["diagnostics"]["pustakawan_unesa_separation"]["upt_gt_fakultas_per_row"] is True
    assert external_validation[EXTERNAL_TUNED_PRIOR_VERSION]["pustakawan_umum_44"]["spearman"] >= 0.75
    assert external_validation[EXTERNAL_TUNED_PRIOR_VERSION]["loio_2024"]["pos_log_mae"] <= 1.0314

    # Both artifacts produce normalized weights and exact total conservation.
    frame = pd.DataFrame(
        [
            {
                "formation_key": "a",
                "instansi": "Instansi A",
                "nama_jabatan": "PUSTAKAWAN AHLI PERTAMA",
                "lokasi_formasi": "UNIVERSITAS HASANUDDIN | UPT. Perpustakaan",
                "jenis_formasi": "UMUM",
                "nama_pendidikan": "S-1 ILMU PERPUSTAKAAN",
                "jumlah": 2,
            },
            {
                "formation_key": "b",
                "instansi": "Instansi A",
                "nama_jabatan": "DOSEN LEKTOR",
                "lokasi_formasi": "UNIVERSITAS HASANUDDIN | Rumah Sakit Pendidikan",
                "jenis_formasi": "UMUM",
                "nama_pendidikan": "S-3 MANAJEMEN",
                "jumlah": 1,
            },
        ]
    )
    for artifact in (official, external):
        allocation = allocate_formation_group(frame, 1000.0, prior_artifact=artifact)
        assert allocation["point"].sum() == pytest.approx(1000.0, rel=1e-12)
        assert (allocation["prior_version"] == artifact["version"]).all()
        weights = calibrated_weights(frame, artifact)
        assert np.all(weights > 0)


def test_artifact_loader_enforces_provenance_separation(tmp_path) -> None:
    assert load_prior_artifact(LEGACY_ALLOCATION_ARTIFACT)["version"] == "allocation/2.2.0"
    official = json.loads(DEFAULT_ALLOCATION_ARTIFACT.read_text(encoding="utf-8"))
    tampered_official = dict(official)
    tampered_official["external_provenance"] = {
        "source_status": EXTERNAL_SOURCE_STATUS,
        "source_sha256": "0" * 64,
    }
    path = tmp_path / "tampered_official.json"
    path.write_text(json.dumps(tampered_official), encoding="utf-8")
    with pytest.raises(ValueError, match="must not carry external provenance"):
        load_prior_artifact(path)

    external = json.loads(EXTERNAL_TUNED_ALLOCATION_ARTIFACT.read_text(encoding="utf-8"))
    missing_provenance = dict(external)
    missing_provenance.pop("external_provenance")
    path = tmp_path / "missing_provenance.json"
    path.write_text(json.dumps(missing_provenance), encoding="utf-8")
    with pytest.raises(ValueError, match="missing external_provenance"):
        load_prior_artifact(path)

    bad_status = json.loads(json.dumps(external))
    bad_status["external_provenance"]["source_status"] = "verified"
    path = tmp_path / "bad_status.json"
    path.write_text(json.dumps(bad_status), encoding="utf-8")
    with pytest.raises(ValueError, match="invalid source_status"):
        load_prior_artifact(path)


def test_external_benchmark_loader_and_parent_group_folds() -> None:
    if not DEFAULT_EXTERNAL_BENCHMARK.exists():
        pytest.skip("external Kemendiktisaintek benchmark not available")
    benchmark = load_external_benchmark(DEFAULT_EXTERNAL_BENCHMARK)
    assert len(benchmark.frame) == 7254
    assert int(benchmark.frame["peserta"].sum()) == 53503
    assert int(benchmark.frame["kuota"].sum()) == 10456
    assert benchmark.frame["parent_unit"].nunique() == 149
    digest = hashlib.sha256(DEFAULT_EXTERNAL_BENCHMARK.read_bytes()).hexdigest()
    assert benchmark.provenance["source_sha256"] == digest
    assert benchmark.provenance["source_status"] == EXTERNAL_SOURCE_STATUS

    folds, n_folds = _group_kfold_folds(benchmark.frame["parent_unit"], n_splits=5)
    assert n_folds == 5
    assert len(folds) == len(benchmark.frame)
    for fold in range(n_folds):
        assert (folds == fold).any()
    # No parent unit appears in more than one fold.
    for parent_unit in benchmark.frame["parent_unit"].unique():
        mask = benchmark.frame["parent_unit"].to_numpy() == parent_unit
        assert len(set(folds[mask].tolist())) == 1
    # Assignment is deterministic regardless of input order.
    shuffled = benchmark.frame.sample(frac=1.0, random_state=7).reset_index(drop=True)
    shuffled_folds, _ = _group_kfold_folds(shuffled["parent_unit"], n_splits=5)
    mapping_original = dict(zip(benchmark.frame["parent_unit"], folds))
    mapping_shuffled = dict(zip(shuffled["parent_unit"], shuffled_folds))
    assert mapping_original == mapping_shuffled