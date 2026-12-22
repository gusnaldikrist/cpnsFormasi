from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cpns_measure.allocation import (
    DEFAULT_ALLOCATION_ARTIFACT,
    LEGACY_ALLOCATION_ARTIFACT,
    allocate_formation_group,
    load_prior_artifact,
)
from cpns_measure.hurdle import (
    HURDLE_PRIOR_VERSION,
    compute_classification_metrics,
    compute_roc_auc,
    compute_zero_mass_leakage,
    fit_hurdle_allocation_model,
    predict_hurdle_probability,
    predict_hurdle_weights,
)


def _synthetic_hurdle_data() -> tuple[pd.DataFrame, np.ndarray, pd.Series]:
    rng = np.random.default_rng(42)
    n = 120
    attr = rng.normal(size=n)
    quota = rng.integers(1, 5, size=n).astype(float)
    features = pd.DataFrame({"log_quota": np.log(quota), "log_breadth": attr})
    # Strong separation: high log_breadth -> active, low -> zero applicants
    active = attr > -0.3
    y = np.where(active, np.round(np.exp(2.0 + 0.6 * np.log(quota) + 0.5 * attr)), 0.0)
    instansi = pd.Series(["Instansi A" if i < 60 else "Instansi B" for i in range(n)])
    return features, y, instansi


def test_stage1_classification_metrics_and_roc_auc() -> None:
    y_true = np.array([0, 0, 1, 1])
    p_perfect = np.array([0.05, 0.1, 0.9, 0.95])
    assert math.isclose(compute_roc_auc(y_true, p_perfect), 1.0)
    metrics = compute_classification_metrics(y_true, p_perfect)
    assert metrics["roc_auc"] == 1.0
    assert metrics["brier_score"] < 0.02
    assert metrics["log_loss"] < 0.15
    assert metrics["n_positive"] == 2 and metrics["n_zero"] == 2


def test_hurdle_fit_reduces_zero_mass_leakage_and_preserves_conservation() -> None:
    features, y, instansi = _synthetic_hurdle_data()
    fnames = ["log_quota", "log_breadth"]
    s1, s2 = fit_hurdle_allocation_model(
        features,
        y,
        instansi,
        feature_names=fnames,
        stage1_ridge=0.5,
        stage2_ridge=0.5,
    )
    p_pos = predict_hurdle_probability(features, s1)
    assert np.all((p_pos > 0.0) & (p_pos < 1.0))
    auc = compute_roc_auc((y > 0).astype(int), p_pos)
    assert auc > 0.95

    w_hurdle = predict_hurdle_weights(features, s1, s2)
    total = float(y.sum())
    pred_hurdle = total * (w_hurdle / w_hurdle.sum())
    assert math.isclose(float(pred_hurdle.sum()), total, rel_tol=1e-9, abs_tol=1e-9)

    # Compare against uniform baseline leakage
    uniform = np.full(len(y), total / len(y))
    leak_h = compute_zero_mass_leakage(y, pred_hurdle)
    leak_u = compute_zero_mass_leakage(y, uniform)
    assert leak_h["zero_applicant_mass_share"] < leak_u["zero_applicant_mass_share"] * 0.5


def test_hurdle_artifact_validation_and_exact_allocation_invariants(tmp_path: Path) -> None:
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
    artifact = {
        "version": HURDLE_PRIOR_VERSION,
        "model": {
            "feature_names": ["log_quota"],
            "coefficients": {"log_quota": 0.5},
            "intercept": 0.0,
        },
        "hurdle_stage1": {
            "model_type": "logistic_l2",
            "feature_names": ["log_quota"],
            "coefficients": {"log_quota": 1.2},
            "intercept": -0.2,
        },
        "overdispersion": {"q_low": 0.4, "q_high": 2.2},
    }
    path = tmp_path / "allocation_4.0.0_hurdle.json"
    path.write_text(json.dumps(artifact), encoding="utf-8")
    loaded = load_prior_artifact(path)
    assert loaded is not None and loaded["version"] == HURDLE_PRIOR_VERSION

    total = 250.0
    out = allocate_formation_group(frame, total, prior_artifact=loaded)
    assert math.isclose(float(out["point"].sum()), total, rel_tol=1e-9, abs_tol=1e-9)
    assert np.all(out["ci_low"] >= 0.0)
    assert np.all(out["ci_low"] <= out["point"])
    assert np.all(out["point"] <= out["ci_high"])
    assert np.all(out["ci_high"] <= total)
    assert (out["prior_version"] == HURDLE_PRIOR_VERSION).all()

    # Missing hurdle_stage1 block must fail validation
    bad = dict(artifact)
    del bad["hurdle_stage1"]
    bad_path = tmp_path / "bad_hurdle.json"
    bad_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="hurdle_stage1"):
        load_prior_artifact(bad_path)

    # Official hurdle artifact must reject external_provenance
    bad_ext = dict(artifact, external_provenance={"source_status": "unverified"})
    bad_ext_path = tmp_path / "bad_hurdle_ext.json"
    bad_ext_path.write_text(json.dumps(bad_ext), encoding="utf-8")
    with pytest.raises(ValueError, match="external provenance"):
        load_prior_artifact(bad_ext_path)

    # Legacy artifacts remain readable
    assert load_prior_artifact(LEGACY_ALLOCATION_ARTIFACT) is not None
    assert load_prior_artifact(DEFAULT_ALLOCATION_ARTIFACT) is not None
