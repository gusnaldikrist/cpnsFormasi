from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cpns_measure.allocation import (
    allocate_formation_group,
    load_prior_artifact,
)
from cpns_measure.estimate import validate_prior_track
from cpns_measure.ext2026_v4 import (
    EXT2026_V4_PRIOR_VERSION,
    apply_job_family_multipliers,
    classify_job_family,
    fit_job_family_multipliers,
)


def test_job_family_shrinkage_prevents_small_sample_explosion() -> None:
    # Small family (n=1, 100x raw ratio) must shrink heavily toward 1.0 & respect bounds
    frame = pd.DataFrame(
        [
            {"nama_jabatan": "Arsiparis Ahli Pertama"},
            *[
                {"nama_jabatan": "Pustakawan Ahli Pertama"}
                for _ in range(40)
            ],
        ]
    )
    actual = np.array([100.0] + [30.0] * 40)
    predicted = np.array([1.0] + [12.0] * 40)
    jf = fit_job_family_multipliers(frame, actual, predicted, shrinkage_n=15.0, bounds=(0.35, 3.5))
    # Arsiparis: n=1, clipped to 3.5, shrunk = exp((1/16)*ln(3.5)) ~ 1.08
    assert 1.0 < jf["multipliers"]["arsiparis"] < 1.15
    # Pustakawan: n=40, raw=2.5x, shrunk = exp((40/55)*ln(2.5)) ~ 1.95
    assert 1.8 < jf["multipliers"]["pustakawan"] < 2.2

    base_w = np.ones(len(frame))
    adj_w = apply_job_family_multipliers(frame, base_w, jf)
    assert adj_w[1] > adj_w[0]
    assert np.all(np.isfinite(adj_w) & (adj_w > 0.0))


def test_ext2026_v4_dual_track_isolation_and_conservation(tmp_path: Path) -> None:
    artifact = {
        "version": EXT2026_V4_PRIOR_VERSION,
        "model": {
            "feature_names": ["log_quota"],
            "coefficients": {"log_quota": 0.6},
            "intercept": 0.0,
        },
        "job_family_calibration": {
            "shrinkage_n": 15.0,
            "bounds": [0.35, 3.5],
            "multipliers": {"pustakawan": 2.0, "other": 1.0},
        },
        "external_provenance": {
            "source_status": "unverified_external_submit_18dec",
            "source_sha256": "a" * 64,
        },
        "overdispersion": {"q_low": 0.4, "q_high": 2.2},
    }
    path = tmp_path / "allocation_4.0.0_ext2026.json"
    path.write_text(json.dumps(artifact), encoding="utf-8")
    loaded = load_prior_artifact(path)
    assert loaded is not None and loaded["version"] == EXT2026_V4_PRIOR_VERSION

    # Missing external_provenance must be rejected
    bad = dict(artifact)
    del bad["external_provenance"]
    bad_path = tmp_path / "bad_ext2026.json"
    bad_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="external_provenance"):
        load_prior_artifact(bad_path)

    # Track guard blocks default directory and missing flag
    default_out = tmp_path / "estimates"
    with pytest.raises(ValueError, match="allow-experimental-dual-track"):
        validate_prior_track(
            loaded,
            output_dir=tmp_path / "estimates_ext2026_v4",
            allow_experimental_dual_track=False,
            default_estimate_dir=default_out,
        )
    with pytest.raises(ValueError, match="separate --out directory"):
        validate_prior_track(
            loaded,
            output_dir=default_out,
            allow_experimental_dual_track=True,
            default_estimate_dir=default_out,
        )
    assert validate_prior_track(
        loaded,
        output_dir=tmp_path / "estimates_ext2026_v4",
        allow_experimental_dual_track=True,
        default_estimate_dir=default_out,
    ) == "experimental_dual_track_ext2026"

    # Exact conservation with job-family multipliers applied
    frame = pd.DataFrame(
        [
            {
                "instansi": "Kemendiktisaintek",
                "nama_jabatan": "Pustakawan Ahli Pertama",
                "nama_pendidikan": "S-1 Ilmu Perpustakaan",
                "lokasi_formasi": "Universitas Brawijaya | UPT Perpustakaan",
                "jenis_formasi": "UMUM",
                "jumlah": 2,
            },
            {
                "instansi": "Kemendiktisaintek",
                "nama_jabatan": "Analis Kebijakan Ahli Pertama",
                "nama_pendidikan": "S-1 Ilmu Hukum",
                "lokasi_formasi": "Universitas Indonesia | Pusat",
                "jenis_formasi": "UMUM",
                "jumlah": 2,
            },
        ]
    )
    assert classify_job_family(frame).tolist() == ["pustakawan", "analis_admin"]
    out = allocate_formation_group(frame, 150.0, prior_artifact=loaded)
    assert math.isclose(float(out["point"].sum()), 150.0, rel_tol=1e-9, abs_tol=1e-9)
    assert out["point"].iloc[0] > out["point"].iloc[1]
    assert np.all(out["ci_low"] <= out["point"]) and np.all(out["point"] <= out["ci_high"])


def test_downstream_skd_guards_detect_ext2026_v4() -> None:
    from cpns_skd.shortlist import is_experimental_prior_summary

    assert is_experimental_prior_summary({"estimates_prior_versions": [EXT2026_V4_PRIOR_VERSION]})
    assert is_experimental_prior_summary({"estimates_prior_versions": ["allocation/3.0.0-ext2026"]})
    assert not is_experimental_prior_summary({"estimates_prior_versions": ["allocation/3.0.0"]})

