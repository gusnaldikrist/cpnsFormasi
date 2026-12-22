from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from cpns_measure.allocation import (
    DEFAULT_ALLOCATION_ARTIFACT,
    LEGACY_ALLOCATION_ARTIFACT,
    allocate_formation_group,
    load_prior_artifact,
)
from cpns_measure.gbdt import (
    GBDT_PRIOR_VERSION,
    fit_gbdt_binary,
    fit_gbdt_log_share,
    predict_gbdt_dataframe,
)
from cpns_measure.hurdle import DEFAULT_HURDLE_ARTIFACT, compute_roc_auc


def test_gbdt_captures_nonlinear_interaction_deterministically() -> None:
    rng = np.random.default_rng(7)
    n = 300
    a = rng.choice([-1.0, 1.0], size=n)
    b = rng.choice([-1.0, 1.0], size=n)
    noise = rng.normal(0.0, 0.1, size=n)
    features = pd.DataFrame({"log_quota": a + noise, "log_breadth": b + noise})
    # Pure XOR interaction — impossible for linear models
    y_bin = ((a * b) > 0).astype(float)

    m1 = fit_gbdt_binary(
        features, y_bin, feature_names=["log_quota", "log_breadth"],
        n_estimators=40, learning_rate=0.2, max_depth=3, min_samples_leaf=15, seed=123,
    )
    m2 = fit_gbdt_binary(
        features, y_bin, feature_names=["log_quota", "log_breadth"],
        n_estimators=40, learning_rate=0.2, max_depth=3, min_samples_leaf=15, seed=123,
    )
    assert json.dumps(m1) == json.dumps(m2)
    probs = expit(predict_gbdt_dataframe(features, m1))
    assert compute_roc_auc(y_bin.astype(int), probs) > 0.95


def test_gbdt_artifact_validation_bkn_only_and_conservation(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    n = 80
    features = pd.DataFrame({"log_quota": rng.normal(size=n), "log_breadth": rng.normal(size=n)})
    y = np.maximum(1.0, np.round(np.exp(2.0 + 0.5 * features["log_quota"].to_numpy())))
    instansi = pd.Series(["Instansi A" if i < 40 else "Instansi B" for i in range(n)])
    s1 = fit_gbdt_binary(features, (y > 0).astype(float), feature_names=["log_quota", "log_breadth"], n_estimators=5, max_depth=2, min_samples_leaf=10)
    s2 = fit_gbdt_log_share(features, y, instansi, feature_names=["log_quota", "log_breadth"], n_estimators=5, max_depth=2, min_samples_leaf=10)

    art = {
        "version": GBDT_PRIOR_VERSION,
        "model": s2,
        "hurdle_stage1": s1,
        "overdispersion": {"q_low": 0.4, "q_high": 2.2},
    }
    path = tmp_path / "allocation_4.0.0.json"
    path.write_text(json.dumps(art), encoding="utf-8")
    loaded = load_prior_artifact(path)
    assert loaded is not None and loaded["version"] == GBDT_PRIOR_VERSION

    # Reject external provenance on official allocation/4.0.0
    bad = dict(art, external_provenance={"source_status": "unverified"})
    bad_path = tmp_path / "bad_4.0.0.json"
    bad_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="external provenance"):
        load_prior_artifact(bad_path)

    # Exact conservation & valid interval ordering
    frame = pd.DataFrame(
        [
            {
                "instansi": "Instansi X",
                "nama_jabatan": "Pustakawan Ahli Pertama",
                "nama_pendidikan": "S-1 Ilmu Perpustakaan",
                "lokasi_formasi": "Universitas Brawijaya | UPT Perpustakaan",
                "jenis_formasi": "UMUM",
                "jumlah": 4,
            },
            {
                "instansi": "Instansi X",
                "nama_jabatan": "Analis Kebijakan Ahli Pertama",
                "nama_pendidikan": "S-1 Ilmu Hukum",
                "lokasi_formasi": "SMA Unggul Garuda Mempawah",
                "jenis_formasi": "UMUM",
                "jumlah": 1,
            },
        ]
    )
    total = 320.0
    out = allocate_formation_group(frame, total, prior_artifact=loaded)
    assert math.isclose(float(out["point"].sum()), total, rel_tol=1e-9, abs_tol=1e-9)
    assert np.all(out["ci_low"] >= 0.0)
    assert np.all(out["ci_low"] <= out["point"])
    assert np.all(out["point"] <= out["ci_high"])
    assert np.all(out["ci_high"] <= total)
    assert (out["prior_version"] == GBDT_PRIOR_VERSION).all()

    # Backwards compatibility with older versions
    for legacy in (LEGACY_ALLOCATION_ARTIFACT, DEFAULT_ALLOCATION_ARTIFACT, DEFAULT_HURDLE_ARTIFACT):
        assert load_prior_artifact(legacy) is not None


def test_residual_gbdt_preserves_linear_log_quota_extrapolation() -> None:
    rng = np.random.default_rng(19)
    n = 120
    quotas = rng.integers(1, 10, size=n).astype(float)
    features = pd.DataFrame({"log_quota": np.log(quotas), "log_breadth": rng.normal(size=n)})
    y = np.maximum(1.0, np.round(15.0 * quotas))
    instansi = pd.Series(["Instansi A" if i < 60 else "Instansi B" for i in range(n)])
    stage1 = fit_gbdt_binary(
        features, (y > 0).astype(float), feature_names=["log_quota", "log_breadth"], n_estimators=5, max_depth=2, min_samples_leaf=10
    )
    stage2 = fit_gbdt_log_share(
        features, y, instansi, feature_names=["log_quota", "log_breadth"], n_estimators=10, max_depth=2, min_samples_leaf=10, use_linear_base=True
    )
    assert "linear_base" in stage2
    from cpns_measure.gbdt import predict_gbdt_hurdle_weights

    extrap = pd.DataFrame({"log_quota": [math.log(50.0), math.log(500.0)], "log_breadth": [0.0, 0.0]})
    w = predict_gbdt_hurdle_weights(extrap, {"hurdle_stage1": stage1, "model": stage2})
    # Huge quota (500 vs 50) must still extrapolate strongly upward (>5x), unlike pure trees
    assert w[1] / w[0] > 5.0
