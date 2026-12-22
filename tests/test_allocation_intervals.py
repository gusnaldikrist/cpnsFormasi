from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cpns_measure.allocation import (
    CALIBRATED_PRIOR_VERSION,
    DEFAULT_ALLOCATION_ARTIFACT,
    EXTERNAL_TUNED_ALLOCATION_ARTIFACT,
    EXTERNAL_TUNED_PRIOR_VERSION,
    LEGACY_ALLOCATION_ARTIFACT,
    allocate_formation_group,
    assign_share_tier,
    calibrated_log_weights,
    extract_features,
    load_prior_artifact,
    resolve_overdispersion_quantiles,
)
from cpns_measure.calibrate_allocation import (
    DEFAULT_SHARE_TIER_EDGES,
    estimate_stratified_multiplicative_quantiles,
)
from cpns_measure.schemas import estimate_schema


def _row(key: str, quota: int, **overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "formation_key": key,
        "instansi": "Instansi A",
        "nama_jabatan": "PUSTAKAWAN AHLI PERTAMA",
        "lokasi_formasi": "UNIVERSITAS HASANUDDIN | UPT. Perpustakaan",
        "jenis_formasi": "UMUM",
        "nama_pendidikan": "S-1 ILMU PERPUSTAKAAN",
        "jumlah": quota,
    }
    row.update(overrides)
    return row


def test_share_tier_assignment_and_per_row_quantile_resolution() -> None:
    shares = np.array([0.0, 0.0005, 1e-6, 1e-5, 1e-4, 1e-3, 0.5])
    tiers = assign_share_tier(shares, [1e-6, 1e-5, 1e-4, 1e-3])
    assert tiers.tolist() == [0, 3, 1, 2, 3, 4, 4]

    overdispersion = {
        "q_low": 0.1,
        "q_high": 5.0,
        "share_tier_edges": [0.01, 0.1],
        "strata": {
            "tier_0": {"q_low": 0.5, "q_high": 20.0},
            "tier_1": {"q_low": 0.2, "q_high": 10.0},
            # tier_2 intentionally absent to exercise global fallback.
        },
    }
    frame_shares = np.array([0.001, 0.01, 0.05, 0.1, 0.5])
    q_low, q_high = resolve_overdispersion_quantiles(overdispersion, frame_shares)
    assert q_low.tolist() == [0.5, 0.2, 0.2, 0.1, 0.1]
    assert q_high.tolist() == [20.0, 10.0, 10.0, 5.0, 5.0]

    # Invalid or missing stratum definitions fall back to global quantiles.
    broken = {
        "q_low": 0.1,
        "q_high": 5.0,
        "share_tier_edges": [0.01],
        "strata": {"tier_0": {"q_low": 2.0, "q_high": 0.5}},
    }
    broken_low, broken_high = resolve_overdispersion_quantiles(broken, [0.001, 0.5])
    assert broken_low.tolist() == [0.1, 0.1]
    assert broken_high.tolist() == [5.0, 5.0]

    # Legacy artifacts with global q only need no stratum metadata.
    legacy_low, legacy_high = resolve_overdispersion_quantiles(
        {"q_low": 0.08, "q_high": 7.5}, [0.001, 0.2]
    )
    assert legacy_low.tolist() == [0.08, 0.08]
    assert legacy_high.tolist() == [7.5, 7.5]

    with pytest.raises(ValueError):
        assign_share_tier([0.1], [0.5, 0.1])


def test_stratified_estimator_shrinkage_and_small_stratum_fallback() -> None:
    rng = np.random.default_rng(11)
    n_big, n_small = 120, 6
    participants = np.concatenate(
        [rng.integers(5, 30, size=n_big), rng.integers(1, 4, size=n_small)]
    ).astype(float)
    eval_frame = pd.DataFrame(
        {
            "instansi": ["Agensi A"] * (n_big + n_small),
            "peserta": participants,
        }
    )
    predicted_share = rng.uniform(0.005, 0.05, size=n_big + n_small)
    labels = np.array(["big"] * n_big + ["small"] * n_small)

    estimated = estimate_stratified_multiplicative_quantiles(
        eval_frame,
        predicted_share,
        strata_labels=labels,
        minimum_samples=20,
        shrinkage_pseudo_count=100.0,
    )
    assert estimated["distribution"] == "stratified_multiplicative_oof_quantiles"
    assert estimated["minimum_samples"] == 20
    assert estimated["fallback"] == "global_quantiles"
    assert estimated["strata"]["small"]["n_samples"] == n_small
    assert estimated["strata"]["small"]["source"] == "global_fallback"
    assert estimated["strata"]["small"]["q_low"] == estimated["global"]["q_low"]
    assert estimated["strata"]["small"]["q_high"] == estimated["global"]["q_high"]
    assert estimated["strata"]["big"]["source"] == "stratum_shrunk"
    assert estimated["strata"]["big"]["shrunk"] is True
    assert 0.0 < estimated["strata"]["big"]["q_low"] <= 1.0
    assert estimated["strata"]["big"]["q_high"] >= 1.0

    repeat = estimate_stratified_multiplicative_quantiles(
        eval_frame,
        predicted_share,
        strata_labels=labels,
        minimum_samples=20,
        shrinkage_pseudo_count=100.0,
    )
    assert repeat == estimated

    no_shrink = estimate_stratified_multiplicative_quantiles(
        eval_frame,
        predicted_share,
        strata_labels=labels,
        minimum_samples=20,
        shrinkage_pseudo_count=0.0,
    )
    assert no_shrink["strata"]["big"]["source"] == "stratum_empirical"
    assert no_shrink["strata"]["big"]["shrunk"] is False

    tiers = estimate_stratified_multiplicative_quantiles(
        eval_frame, predicted_share, share_tier_edges=DEFAULT_SHARE_TIER_EDGES
    )
    assert tiers["strata_method"] == "predicted_share_tier"
    assert tiers["share_tier_edges"] == list(DEFAULT_SHARE_TIER_EDGES)
    assert set(tiers["strata"]) == {f"tier_{i}" for i in range(len(DEFAULT_SHARE_TIER_EDGES) + 1)}


def test_stratified_artifacts_meet_coverage_width_and_zero_diagnostics() -> None:
    official = load_prior_artifact(DEFAULT_ALLOCATION_ARTIFACT)
    external = load_prior_artifact(EXTERNAL_TUNED_ALLOCATION_ARTIFACT)
    assert official is not None and external is not None

    for artifact in (official, external):
        overdispersion = artifact["overdispersion"]
        assert overdispersion["distribution"] == "stratified_multiplicative_oof_quantiles"
        assert overdispersion["estimation"] == "stratified_equal_tailed_empirical_oof_ratio_quantiles"
        assert overdispersion["fallback"] == "global_quantiles"
        assert overdispersion["minimum_samples"] >= 1
        assert overdispersion["shrinkage_pseudo_count"] >= 0
        assert overdispersion["share_tier_edges"] == list(DEFAULT_SHARE_TIER_EDGES)
        assert len(overdispersion["strata"]) == len(DEFAULT_SHARE_TIER_EDGES) + 1
        for stratum in overdispersion["strata"].values():
            assert 0.0 < stratum["q_low"] <= 1.0 <= stratum["q_high"]
            assert stratum["n_samples"] >= 0

        validation = artifact["validation"]
        loio = (
            validation[CALIBRATED_PRIOR_VERSION]
            if artifact["version"] == CALIBRATED_PRIOR_VERSION
            else validation["loio_2024"]
        )
        assert 0.90 <= loio["coverage95_positive"] <= 0.97
        assert abs(loio["lower_miss_rate_positive"] - 0.025) <= 0.01
        assert abs(loio["upper_miss_rate_positive"] - 0.025) <= 0.01
        assert loio["mean_interval_width95_positive"] < 0.006909619447993184
        assert loio["mean_interval_width95"] < 0.0052791964899991765
        assert 0.25 <= loio["zero_applicant_fraction"] <= 0.285
        zero_diag = validation["zero_applicant_diagnostics"]["loio_2024"]
        assert zero_diag["n_zero"] == loio["n_zero_applicants"]
        assert zero_diag["coverage95_full"] < zero_diag["coverage95_positive"]

    official_external = official["validation"]["external_2026_0shot"]
    assert official_external["coverage95_positive"] > 0.90
    assert official_external["upper_miss_rate_positive"] <= 0.05
    assert official_external["lower_miss_rate_positive"] <= 0.05
    assert official_external["mean_interval_width95_positive"] < 0.0013079843893337912
    assert official_external["mean_interval_width95"] < 0.001030333970839912
    assert 0.30 <= official_external["zero_applicant_fraction"] <= 0.36
    zero_ext = official["validation"]["zero_applicant_diagnostics"]["external_2026_0shot"]
    assert zero_ext["n_zero"] == 2437
    assert zero_ext["coverage95_full"] < zero_ext["coverage95_positive"]

    external_oof = external["validation"]["external_2026_oof_ptn"]
    assert external_oof["coverage95_positive"] > 0.90
    assert external_oof["upper_miss_rate_positive"] <= 0.05
    assert external_oof["lower_miss_rate_positive"] <= 0.05
    assert external_oof["mean_interval_width95_positive"] < 0.0013079843893337912
    assert external_oof["mean_interval_width95"] < 0.001030333970839912
    assert external["validation"][EXTERNAL_TUNED_PRIOR_VERSION]["loio_2024"]["coverage95_positive"] >= 0.90


def test_allocate_formation_group_applies_per_stratum_quantiles_and_invariants() -> None:
    artifact = {
        "version": "allocation/test",
        "model": {
            "feature_names": ["log_quota"],
            "coefficients": {"log_quota": 1.0},
            "intercept": 0.0,
        },
        "overdispersion": {
            "q_low": 0.1,
            "q_high": 5.0,
            "share_tier_edges": [0.02, 0.5],
            "strata": {
                "tier_0": {"q_low": 0.8, "q_high": 1.5},
                "tier_1": {"q_low": 0.4, "q_high": 3.0},
                "tier_2": {"q_low": 0.2, "q_high": 2.0},
            },
        },
    }
    quotas = [1, 5, 94]
    frame = pd.DataFrame([_row(f"F{i}", quota) for i, quota in enumerate(quotas)])
    features = extract_features(frame)
    weights = calibrated_log_weights(features, artifact)
    normalized = weights / weights.sum()
    expected_low, expected_high = resolve_overdispersion_quantiles(
        artifact["overdispersion"], normalized
    )
    assert len(set(np.round(normalized, 6))) == 3

    total = 1000.0
    allocation = allocate_formation_group(frame, total, prior_artifact=artifact)
    assert allocation["point"].sum() == pytest.approx(total, rel=1e-12)
    assert np.allclose(allocation["ci_low"] / allocation["point"], expected_low)
    capped_expected_high = np.minimum(total / allocation["point"].to_numpy(), expected_high)
    assert np.allclose(allocation["ci_high"] / allocation["point"], capped_expected_high)
    assert (allocation["ci_low"] >= 0).all()
    assert (allocation["ci_low"] <= allocation["point"]).all()
    assert (allocation["point"] <= allocation["ci_high"]).all()
    assert (allocation["ci_high"] <= total).all()
    assert (allocation["prior_version"] == "allocation/test").all()

    schema_frame = allocation.rename_axis("formation_key").reset_index()
    schema_frame["method"] = "allocation"
    estimate_schema.validate(schema_frame)


def test_stratified_allocation_scale_invariance_and_legacy_fallback() -> None:
    artifact = load_prior_artifact(DEFAULT_ALLOCATION_ARTIFACT)
    assert artifact is not None
    frame = pd.DataFrame(
        [
            _row(
                "broad",
                quota=4,
                nama_pendidikan="S-1 ILMU PERPUSTAKAAN | S-1 HUKUM | S-1 MANAJEMEN",
            ),
            _row(
                "niche",
                quota=1,
                lokasi_formasi="UNIVERSITAS PADJADJARAN | Direktorat Pendidikan Non Gelar",
                nama_pendidikan="S-1 ILMU PERPUSTAKAAN",
            ),
            _row(
                "remote",
                quota=1,
                lokasi_formasi="Kementerian Kesehatan | Kecamatan Pahunga Lodu",
                nama_pendidikan="S-1 ILMU PERPUSTAKAAN",
            ),
        ]
    )
    small = allocate_formation_group(frame, 500.0, prior_artifact=artifact)
    large = allocate_formation_group(frame, 100_000.0, prior_artifact=artifact)
    assert np.allclose(small["ci_low"] / small["point"], large["ci_low"] / large["point"])
    assert np.allclose(small["ci_high"] / small["point"], large["ci_high"] / large["point"])
    assert small["point"].sum() == pytest.approx(500.0, rel=1e-12)
    assert large["point"].sum() == pytest.approx(100_000.0, rel=1e-12)
    assert (large["ci_high"] <= 100_000.0).all()

    legacy = load_prior_artifact(LEGACY_ALLOCATION_ARTIFACT)
    assert legacy is not None and "strata" not in legacy["overdispersion"]
    legacy_allocation = allocate_formation_group(frame, 1000.0, prior_artifact=legacy)
    assert np.allclose(
        legacy_allocation["ci_low"] / legacy_allocation["point"],
        float(legacy["overdispersion"]["q_low"]),
    )
    expected_legacy_high_ratio = np.minimum(
        1000.0 / legacy_allocation["point"].to_numpy(),
        float(legacy["overdispersion"]["q_high"]),
    )
    assert np.allclose(
        legacy_allocation["ci_high"] / legacy_allocation["point"],
        expected_legacy_high_ratio,
    )
    assert (legacy_allocation["prior_version"] == "allocation/2.2.0").all()

    legacy_fallback = allocate_formation_group(frame, 1000.0, prior_artifact=None)
    assert legacy_fallback["point"].sum() == pytest.approx(1000.0, rel=1e-12)
    assert (legacy_fallback["ci_low"] <= legacy_fallback["point"]).all()
    assert (legacy_fallback["point"] <= legacy_fallback["ci_high"]).all()