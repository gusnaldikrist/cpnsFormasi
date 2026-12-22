from __future__ import annotations

from pathlib import Path

import pytest

from cpns_measure.allocation import (
    CALIBRATED_PRIOR_VERSION,
    DEFAULT_ALLOCATION_ARTIFACT,
    EXTERNAL_TUNED_ALLOCATION_ARTIFACT,
    EXTERNAL_TUNED_PRIOR_VERSION,
    LEGACY_ALLOCATION_ARTIFACT,
    load_prior_artifact,
)
from cpns_measure.estimate import validate_prior_track
from cpns_skd.shortlist import is_experimental_prior_summary


def test_estimate_cli_track_guard_separates_experimental_outputs(tmp_path: Path) -> None:
    official = load_prior_artifact(DEFAULT_ALLOCATION_ARTIFACT)
    experimental = load_prior_artifact(EXTERNAL_TUNED_ALLOCATION_ARTIFACT)
    assert official is not None and experimental is not None
    assert validate_prior_track(
        official,
        output_dir=tmp_path / "estimates",
        allow_experimental_dual_track=False,
        default_estimate_dir=tmp_path / "estimates",
    ) == "official"
    assert validate_prior_track(
        None,
        output_dir=tmp_path / "estimates",
        allow_experimental_dual_track=False,
        default_estimate_dir=tmp_path / "estimates",
    ) == "legacy_fallback"

    default_out = tmp_path / "estimates"
    with pytest.raises(ValueError, match="allow-experimental-dual-track"):
        validate_prior_track(
            experimental,
            output_dir=tmp_path / "estimates_ext2026",
            allow_experimental_dual_track=False,
            default_estimate_dir=default_out,
        )
    with pytest.raises(ValueError, match="separate --out directory"):
        validate_prior_track(
            experimental,
            output_dir=default_out,
            allow_experimental_dual_track=True,
            default_estimate_dir=default_out,
        )
    assert validate_prior_track(
        experimental,
        output_dir=tmp_path / "estimates_ext2026",
        allow_experimental_dual_track=True,
        default_estimate_dir=default_out,
    ) == "experimental_dual_track_ext2026"


def test_shortlist_guard_detects_experimental_prior_version() -> None:
    assert is_experimental_prior_summary(
        {"estimates_prior_versions": ["allocation/3.0.0-ext2026"]}
    )
    assert not is_experimental_prior_summary(
        {"estimates_prior_versions": ["allocation/3.0.0"]}
    )
    assert not is_experimental_prior_summary(None)
    assert not is_experimental_prior_summary({})


def test_published_v3_artifacts_and_archive_are_distinct_and_present() -> None:
    official_path = DEFAULT_ALLOCATION_ARTIFACT
    external_path = EXTERNAL_TUNED_ALLOCATION_ARTIFACT
    archive_path = LEGACY_ALLOCATION_ARTIFACT
    assert official_path.name == "allocation_3.0.0.json"
    assert external_path.name == "allocation_3.0.0_ext2026.json"
    assert archive_path.name == "allocation_2.2.0.json"
    assert official_path.exists() and external_path.exists() and archive_path.exists()

    official = load_prior_artifact(official_path)
    external = load_prior_artifact(external_path)
    archive = load_prior_artifact(archive_path)
    assert official is not None and external is not None and archive is not None
    assert official["version"] == CALIBRATED_PRIOR_VERSION
    assert external["version"] == EXTERNAL_TUNED_PRIOR_VERSION
    assert archive["version"] == "allocation/2.2.0"
    assert "external_provenance" not in official
    assert official["provenance"]["external_data_used"] is False
    assert external["provenance"]["external_data_used"] is True
    assert external["external_provenance"]["source_status"] == "unverified_external_submit_18dec"
    assert official["overdispersion"]["strata"]
    assert external["overdispersion"]["strata"]
    assert "strata" not in archive["overdispersion"]