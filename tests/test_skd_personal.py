from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cpns_skd.personal import (
    PersonalScoreDistribution,
    draw_personal_scores,
    load_personal_config,
    personal_pass_probability,
    score_gap_for_target_probability,
)
from cpns_skd.simulate import simulate_eb_cutoffs

REPO_ROOT = Path(__file__).resolve().parents[1]


def write_config(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "personal_scores.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_single_history_entry_uses_default_std(tmp_path: Path) -> None:
    path = write_config(tmp_path, "skd_history:\n  - {twk: 85, tiu: 95, tkp: 175}\n")
    dist = load_personal_config(path)
    assert dist.mean == {"twk": 85.0, "tiu": 95.0, "tkp": 175.0}
    assert dist.std["tiu"] == 14.0
    assert dist.expected_total == 355.0


def test_tryout_recency_weighting_pulls_mean_to_recent(tmp_path: Path) -> None:
    path = write_config(
        tmp_path,
        """
recency_half_life_days: 30
tryouts:
  - {twk: 60, tiu: 70, tkp: 150, date: "2026-09-01"}
  - {twk: 90, tiu: 110, tkp: 190, date: "2026-12-01"}
""",
    )
    dist = load_personal_config(path)
    unweighted_tiu = (70 + 110) / 2
    assert unweighted_tiu < dist.mean["tiu"] < 110


def test_override_takes_precedence_per_subtest(tmp_path: Path) -> None:
    path = write_config(
        tmp_path,
        """
tryouts:
  - {twk: 80, tiu: 70, tkp: 170}
subtest_overrides:
  tiu: {mean: 120, std: 10}
""",
    )
    dist = load_personal_config(path)
    assert dist.mean["tiu"] == 120.0
    assert dist.std["tiu"] == 10.0
    assert dist.sources["tiu"] == "override"
    assert dist.sources["twk"] == "entries"


@pytest.mark.parametrize(
    "entry",
    ["{twk: 151, tiu: 100, tkp: 180}", "{twk: 80, tiu: 176, tkp: 180}", "{twk: 80, tiu: 100, tkp: 226}", "{twk: -1, tiu: 100, tkp: 180}"],
)
def test_validation_rejects_out_of_bounds_scores(tmp_path: Path, entry: str) -> None:
    path = write_config(tmp_path, f"skd_history:\n  - {entry}\n")
    with pytest.raises(ValueError, match="outside"):
        load_personal_config(path)


def test_loader_rejects_missing_subtest_data(tmp_path: Path) -> None:
    path = write_config(tmp_path, "skd_history:\n  - {twk: 80, tkp: 180}\n")
    with pytest.raises(ValueError, match="tiu"):
        load_personal_config(path)


def test_template_example_parses() -> None:
    dist = load_personal_config(REPO_ROOT / "docs" / "skd" / "personal_scores.example.yaml")
    assert dist.mean["twk"] == pytest.approx((85 + 88) / 2)


def synthetic_cutoff_draws() -> tuple[np.ndarray, float]:
    scenario = pd.DataFrame(
        [
            {
                "target_uuid": "u1", "formation_key": "k", "instansi": "A", "jabatan": "J",
                "lokasi_formasi": "L", "nama_pendidikan": "S-1 ILMU PERPUSTAKAAN", "kuota": 2,
                "scenario": "Base/Linear", "evidence_tier": "Tier A",
                "n_point": 100.0, "n_low": 100.0, "n_high": 100.0,
            }
        ]
    )
    params = pd.DataFrame(
        [
            {
                "target_uuid": "u1", "job_family": "pustakawan", "breadth": "eksklusif_perpus",
                "evidence_tier": "Tier A", "mu": 385.0, "sigma": 30.0, "sigma_inst_extra": 0.0,
                "hadir_alpha": 90.0, "hadir_beta": 10.0, "pg_alpha": 55.0, "pg_beta": 45.0,
            }
        ]
    )
    samples: dict[str, np.ndarray] = {}
    prediction = simulate_eb_cutoffs(
        scenario, params, tau_year=0.0, n_iterations=5000, seed=11, cutoff_samples=samples
    ).iloc[0]
    return samples["u1|Base/Linear"], float(prediction["p_lolos_420"])


def test_borderline_subtest_reduces_personal_probability() -> None:
    cutoffs, _ = synthetic_cutoff_draws()
    # High total (~427) but TIU mean barely above PG 80: PG risk dominates.
    borderline = PersonalScoreDistribution(
        mean={"twk": 120.0, "tiu": 82.0, "tkp": 225.0},
        std={"twk": 12.0, "tiu": 14.0, "tkp": 16.0},
    )
    strong = PersonalScoreDistribution(
        mean={"twk": 120.0, "tiu": 140.0, "tkp": 225.0},
        std={"twk": 12.0, "tiu": 14.0, "tkp": 16.0},
    )
    borderline_draws = draw_personal_scores(borderline, np.random.default_rng(7), 5000)
    strong_draws = draw_personal_scores(strong, np.random.default_rng(7), 5000)

    p_borderline = personal_pass_probability(cutoffs, borderline_draws)
    p_strong = personal_pass_probability(cutoffs, strong_draws)
    assert borderline.pg_risk()["tiu"] > 0.4
    assert p_borderline < 0.65
    assert p_strong > p_borderline

    gap_borderline, _ = score_gap_for_target_probability(cutoffs, borderline_draws)
    gap_strong, _ = score_gap_for_target_probability(cutoffs, strong_draws)
    # TIU bottleneck caps attainable probability below 80% for borderline.
    assert gap_borderline is None
    assert gap_strong is not None and gap_strong < 250


def test_score_gap_zero_when_already_above_target() -> None:
    draws = {
        "twk": np.full(100, 120.0),
        "tiu": np.full(100, 140.0),
        "tkp": np.full(100, 200.0),
    }
    gap, prob = score_gap_for_target_probability(np.full(100, 400.0), draws)
    assert gap == 0
    assert prob == 1.0


def test_score_gap_unreachable_when_subtest_always_fails_pg() -> None:
    draws = {
        "twk": np.full(100, 120.0),
        "tiu": np.full(100, 75.0),
        "tkp": np.full(100, 200.0),
    }
    gap, prob = score_gap_for_target_probability(np.full(100, 300.0), draws)
    assert gap is None
    assert prob == 0.0


def test_fixed_skd_2024_carryover_is_deterministic_with_zero_pg_risk(tmp_path: Path) -> None:
    path = write_config(tmp_path, "fixed_skd_2024: 440\n")
    dist = load_personal_config(path)
    assert dist.mode == "fixed_skd_2024"
    assert dist.expected_total == 440.0
    assert dist.std == {"twk": 0.0, "tiu": 0.0, "tkp": 0.0}
    assert dist.pg_risk() == {"twk": 0.0, "tiu": 0.0, "tkp": 0.0}
    assert dist.pg_pass_all_probability() == 1.0

    cutoffs = np.array([400.0, 439.0, 440.0, 441.0, 460.0])
    draws = draw_personal_scores(dist, np.random.default_rng(1), len(cutoffs))
    totals = draws["twk"] + draws["tiu"] + draws["tkp"]
    assert np.allclose(totals, 440.0)
    assert personal_pass_probability(cutoffs, draws) == pytest.approx(0.6)


def test_fixed_skd_2024_rejects_out_of_range(tmp_path: Path) -> None:
    for bad in (310, 551):
        path = write_config(tmp_path, f"fixed_skd_2024: {bad}\n")
        with pytest.raises(ValueError, match="outside valid carry-over range"):
            load_personal_config(path)
