from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cpns_skd.breakeven import compute_breakeven_surge_multiplier
from cpns_skd.constants import (
    M_STAR_CAP,
    M_STAR_FLOOR,
    M_STAR_SAFETY_THRESHOLD,
    SCENARIO_BASE,
    SCENARIO_FINAL_BKN,
    SCENARIO_STRESS,
    SCENARIO_STRESS_CARRYOVER_15,
    SCENARIO_STRESS_CARRYOVER_EMP,
)
from cpns_skd.personal import PersonalScoreDistribution
from cpns_skd.shortlist import build_shortlist_table, render_shortlist_markdown
from cpns_skd.simulate import simulate_eb_cutoffs
from cpns_skd.targets import build_scenarios

CARRYOVER_POOL = np.linspace(350.0, 470.0, 200)


def scenario_row(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "target_uuid": "u1",
        "formation_key": "key-u1",
        "instansi": "Kementerian Pendidikan Tinggi, Sains, dan Teknologi",
        "jabatan": "Pustakawan Ahli Pertama",
        "lokasi_formasi": "Unit X",
        "nama_pendidikan": "S-1 ILMU PERPUSTAKAAN",
        "kuota": 2,
        "scenario": SCENARIO_STRESS,
        "evidence_tier": "Tier A",
        "n_point": 150.0,
        "n_low": 110.0,
        "n_high": 200.0,
    }
    row.update(overrides)
    return row


def params_frame(mu: float = 365.0) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "target_uuid": "u1",
                "job_family": "pustakawan",
                "breadth": "eksklusif_perpus",
                "evidence_tier": "Tier A",
                "mu": mu,
                "sigma": 30.0,
                "sigma_inst_extra": 0.0,
                "hadir_alpha": 90.0,
                "hadir_beta": 10.0,
                "pg_alpha": 55.0,
                "pg_beta": 45.0,
            }
        ]
    )


def test_build_scenarios_includes_parallel_carryover_for_matched_and_keeps_override() -> None:
    targets = pd.DataFrame(
        [
            {
                "target_uuid": "ua",
                "instansi": "Kementerian Keuangan",
                "jabatan": "Pustakawan Ahli Pertama",
                "lokasi_formasi": "Unit X",
                "nama_pendidikan": "S-1 ILMU PERPUSTAKAAN",
                "kuota": 2,
                "cohort": "exact",
            },
            {
                "target_uuid": "ub",
                "instansi": "Kementerian Keuangan",
                "jabatan": "Pustakawan Ahli Pertama",
                "lokasi_formasi": "Unit Y",
                "nama_pendidikan": "S-1 ILMU PERPUSTAKAAN",
                "kuota": 2,
                "cohort": "exact",
            },
        ]
    )
    estimates = {"key-a": {"point": 10.0, "ci_low": 8.0, "ci_high": 12.0, "as_of_wib": "2026-12-04T11:00:00+07:00"}}
    factors = {SCENARIO_BASE: 2.0, SCENARIO_STRESS: 3.0}
    rows, audit, _ = build_scenarios(
        targets,
        {"ua": "key-a"},
        estimates,
        factors,
        {"kementerian keuangan"},
        overrides_by_uuid={"ub": {"n_point": 500.0, "n_low": 450.0, "n_high": 550.0}},
    )
    matched = rows[rows["target_uuid"] == "ua"]
    assert set(matched["scenario"]) == {
        SCENARIO_BASE,
        SCENARIO_STRESS,
        SCENARIO_STRESS_CARRYOVER_EMP,
        SCENARIO_STRESS_CARRYOVER_15,
    }
    assert audit["n_scenario_rows"] == 5  # 4 matched rows + 1 FinalBKN override
    carry_emp = matched[matched["scenario"] == SCENARIO_STRESS_CARRYOVER_EMP].iloc[0]
    carry_15 = matched[matched["scenario"] == SCENARIO_STRESS_CARRYOVER_15].iloc[0]
    stress = matched[matched["scenario"] == SCENARIO_STRESS].iloc[0]
    assert carry_emp["pi_reuse"] == pytest.approx(0.011144735175306487)
    assert carry_15["pi_reuse"] == pytest.approx(0.15)
    assert carry_emp["n_point"] == stress["n_point"] == 30.0
    assert carry_emp["n_low"] == stress["n_low"] == 24.0
    assert carry_emp["n_high"] == stress["n_high"] == 36.0
    override = rows[rows["target_uuid"] == "ub"]
    assert set(override["scenario"]) == {SCENARIO_FINAL_BKN}
    assert override.iloc[0]["pi_reuse"] == 0.0


def test_m_star_is_deterministic_floor_cap_and_monotone() -> None:
    first = compute_breakeven_surge_multiplier(
        scenario_row(), params_frame(mu=365.0), n_iterations=1000, seed=42
    )
    second = compute_breakeven_surge_multiplier(
        scenario_row(), params_frame(mu=365.0), n_iterations=1000, seed=42
    )
    assert first == second
    assert first["m_star_status"] == "found"
    assert M_STAR_FLOOR <= first["m_star"] <= M_STAR_CAP
    assert first["m_star_pass_probability"] <= M_STAR_SAFETY_THRESHOLD + 1e-12

    # Hard target already below the 0.90 safety threshold at 1x Stress -> floor.
    floor = compute_breakeven_surge_multiplier(
        scenario_row(kuota=1), params_frame(mu=430.0), n_iterations=1000, seed=42
    )
    assert floor["m_star"] == M_STAR_FLOOR
    assert floor["m_star_status"] == "floor_below_threshold"
    assert floor["m_star_pass_probability"] < M_STAR_SAFETY_THRESHOLD

    # Impossible-to-fail score (550 ceiling) stays above threshold at cap -> cap.
    capped = compute_breakeven_surge_multiplier(
        scenario_row(), params_frame(mu=365.0), fixed_score=550.0, n_iterations=1000, seed=42
    )
    assert capped["m_star"] == M_STAR_CAP
    assert capped["m_star_status"] == "capped_above_threshold"

    easier = compute_breakeven_surge_multiplier(
        scenario_row(kuota=4), params_frame(mu=365.0), n_iterations=1000, seed=42
    )
    harder = compute_breakeven_surge_multiplier(
        scenario_row(kuota=1), params_frame(mu=385.0), n_iterations=1000, seed=42
    )
    assert easier["m_star"] >= harder["m_star"]


def test_m_star_supports_fixed_and_stochastic_personal_modes() -> None:
    fixed = PersonalScoreDistribution(
        mean={"twk": 100.0, "tiu": 115.0, "tkp": 225.0},
        std={"twk": 0.0, "tiu": 0.0, "tkp": 0.0},
        mode="fixed_skd_2024",
        fixed_total=440.0,
    )
    stochastic = PersonalScoreDistribution(
        mean={"twk": 110.0, "tiu": 120.0, "tkp": 210.0},
        std={"twk": 12.0, "tiu": 14.0, "tkp": 16.0},
    )
    fixed_result = compute_breakeven_surge_multiplier(
        scenario_row(),
        params_frame(mu=365.0),
        personal_distribution=fixed,
        n_iterations=1000,
        seed=42,
    )
    stochastic_result = compute_breakeven_surge_multiplier(
        scenario_row(),
        params_frame(mu=365.0),
        personal_distribution=stochastic,
        n_iterations=1000,
        seed=42,
    )
    assert M_STAR_FLOOR <= fixed_result["m_star"] <= M_STAR_CAP
    assert M_STAR_FLOOR <= stochastic_result["m_star"] <= M_STAR_CAP
    assert len({fixed_result["m_star_status"], stochastic_result["m_star_status"]}) <= 2


def prediction_row(uuid: str, scenario: str, **overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "target_uuid": uuid,
        "formation_key": f"key-{uuid}",
        "instansi": "Kementerian Pendidikan Tinggi, Sains, dan Teknologi",
        "jabatan": "Pustakawan Ahli Pertama",
        "lokasi_formasi": f"Unit {uuid} | Sub {uuid}",
        "nama_pendidikan": "S-1 ILMU PERPUSTAKAAN",
        "kuota": 2,
        "scenario": scenario,
        "evidence_tier": "Tier A",
        "job_family": "pustakawan",
        "breadth": "eksklusif_perpus",
        "n_point": 100.0,
        "n_low": 80.0,
        "n_high": 120.0,
        "cutoff_p05": 380.0,
        "cutoff_p10": 390.0,
        "cutoff_p50": 420.0,
        "cutoff_p75": 430.0,
        "cutoff_p80": 435.0,
        "cutoff_p90": 450.0,
        "cutoff_p95": 460.0,
        "p_lolos_380": 0.10,
        "p_lolos_400": 0.30,
        "p_lolos_420": 0.50,
        "p_lolos_440": 0.80,
        "p_lolos_460": 0.95,
    }
    row.update(overrides)
    return row


def test_shortlist_surfaces_m_star_carryover_and_separates_saturated_top() -> None:
    rows: list[dict[str, object]] = []
    for uuid, m_star, co_emp, co_15 in (("a", 3.5, 0.72, 0.61), ("b", 1.4, 0.55, 0.33)):
        for scenario in (
            SCENARIO_BASE,
            SCENARIO_STRESS,
            SCENARIO_STRESS_CARRYOVER_EMP,
            SCENARIO_STRESS_CARRYOVER_15,
        ):
            base = prediction_row(uuid, scenario)
            base["p_lolos_personal"] = 1.0 if scenario in (SCENARIO_BASE, SCENARIO_STRESS) else (
                co_emp if scenario == SCENARIO_STRESS_CARRYOVER_EMP else co_15
            )
            base["m_star"] = m_star
            base["m_star_status"] = "found"
            base["m_star_pass_probability"] = 0.899
            if scenario == SCENARIO_STRESS_CARRYOVER_EMP:
                base["p_lolos_personal"] = co_emp
                base["cutoff_p80"] = 430.0
                base["cutoff_p90"] = 445.0
                base["p_lolos_420"] = 0.62
            if scenario == SCENARIO_STRESS_CARRYOVER_15:
                base["p_lolos_personal"] = co_15
                base["cutoff_p80"] = 445.0
                base["cutoff_p90"] = 460.0
                base["p_lolos_420"] = 0.41
            rows.append(base)
    predictions = pd.DataFrame(rows)
    table = build_shortlist_table(predictions)
    # Both are saturated at P=1.00 under Stress; M* breaks the tie (a is more resilient).
    assert list(table["target_uuid"]) == ["a", "b"]
    assert table.iloc[0]["m_star"] == 3.5
    assert table.iloc[0]["p_lolos_personal_co_emp"] > table.iloc[1]["p_lolos_personal_co_emp"]
    assert table.iloc[0]["p_lolos_personal_co_15"] > table.iloc[1]["p_lolos_personal_co_15"]

    markdown = render_shortlist_markdown(
        table,
        metrics={},
        calibration={"status": "warning", "reasons": ["LOIO outside target"]},
        join_summary={"n_matched": 2, "n_flagged": 0, "n_serumpun_umum": 0},
        snapshot_info={
            "as_of_wib": "2026-12-18T09:00:00+07:00",
            "close_wib": "2026-12-21T23:59:00+07:00",
            "age_hours": 10.0,
            "registration_open": True,
        },
        generated_date="2026-12-18",
    )
    assert "M*" in markdown
    assert "P Personal CO(emp)" in markdown
    assert "P Personal CO(15%)" in markdown
    assert "Stress+CarryOver(15%)" in markdown
    assert "3.50" in markdown
    assert "0.72" in markdown
    assert "0.61" in markdown
    assert "file://" not in markdown
    assert "warning" in markdown
    assert "magnet_ptn_jawa" in markdown or "Risiko Alokasi" in markdown


def test_mixed_pi_reuse_column_works_in_core_simulator() -> None:
    scenarios = pd.DataFrame(
        [
            scenario_row(
                target_uuid="u1",
                scenario=SCENARIO_STRESS,
                pi_reuse=0.0,
            ),
            scenario_row(
                target_uuid="u1",
                scenario=SCENARIO_STRESS_CARRYOVER_15,
                pi_reuse=0.15,
            ),
        ]
    )
    result = simulate_eb_cutoffs(
        scenarios,
        params_frame(mu=365.0),
        carryover_scores=CARRYOVER_POOL,
        n_iterations=1000,
        seed=5,
    )
    assert result["pi_reuse"].tolist() == [0.0, 0.15]
    assert result.loc[1, "cutoff_p80"] >= result.loc[0, "cutoff_p80"]
    assert result["cutoff_p90"].between(311, 550).all()


def test_shortlist_renders_grid_carryover_when_personal_mode_disabled() -> None:
    rows = [
        prediction_row("a", SCENARIO_BASE, m_star=1.0, m_star_status="floor_below_threshold"),
        prediction_row("a", SCENARIO_STRESS, m_star=1.0, m_star_status="floor_below_threshold"),
        prediction_row("a", SCENARIO_STRESS_CARRYOVER_EMP, p_lolos_420=0.55, m_star=1.0, m_star_status="floor_below_threshold"),
        prediction_row("a", SCENARIO_STRESS_CARRYOVER_15, p_lolos_420=0.41, m_star=1.0, m_star_status="floor_below_threshold"),
    ]
    table = build_shortlist_table(pd.DataFrame(rows))
    markdown = render_shortlist_markdown(
        table,
        metrics={},
        calibration={"status": "warning", "reasons": []},
        join_summary=None,
        snapshot_info={
            "as_of_wib": "2026-12-18T09:00:00+07:00",
            "close_wib": "2026-12-21T23:59:00+07:00",
            "age_hours": 10.0,
            "registration_open": True,
        },
        generated_date="2026-12-18",
    )
    assert "P@420 CO(emp)" in markdown
    assert "P@420 CO(15%)" in markdown
    assert "M* (@420)" in markdown
    assert "P(Lolos @420)" in markdown
    assert "P(Lolos personal)" not in markdown
    assert "P Personal (Stress)" not in markdown


def test_m_star_respects_baseline_pass_probability_alignment() -> None:
    below = compute_breakeven_surge_multiplier(
        scenario_row(),
        params_frame(),
        fixed_score=420.0,
        baseline_pass_probability=0.88,
        n_iterations=500,
        seed=42,
    )
    assert below["m_star"] == M_STAR_FLOOR
    assert below["m_star_status"] == "floor_below_threshold"
    assert below["m_star_pass_probability"] == pytest.approx(0.88)

    above = compute_breakeven_surge_multiplier(
        scenario_row(n_point=12.0, n_low=10.0, n_high=15.0),
        params_frame(mu=350.0),
        fixed_score=450.0,
        baseline_pass_probability=0.95,
        n_iterations=500,
        seed=42,
    )
    assert above["m_star_status"] != "floor_below_threshold"
    assert above["m_star"] >= M_STAR_FLOOR
