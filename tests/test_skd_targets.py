from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cpns_skd.simulate import simulate_scenario_cutoffs
from cpns_skd.targets import (
    build_scenarios,
    evidence_tier_for,
    load_overrides,
    load_projection_factors,
    load_target_csv,
)

HEADER = [
    "Instansi (SSCASN)",
    "Jabatan",
    "Jenis Formasi",
    "Kuota (jumlah)",
    "Unit Penempatan (lokasi_formasi)",
    "Kualifikasi Pendidikan (nama_pendidikan)",
    "Exact S-1 Ilmu Perpustakaan?",
    "ID Formasi (UUID SSCASN)",
]


def target_row(
    uuid: str,
    *,
    instansi: str = "Kementerian Keuangan",
    jenis: str = "UMUM",
    exact: str = "Ya",
    pendidikan: str = "S-1 ILMU PERPUSTAKAAN",
) -> list[object]:
    return [instansi, "Pustakawan Ahli Pertama", jenis, 2, "Unit X", pendidikan, exact, uuid]


def write_targets(path: Path, rows: list[list[object]]) -> Path:
    frame = pd.DataFrame(rows, columns=HEADER)
    frame.to_csv(path, index=False)
    return path


def target_frame(rows: list[dict[str, object]]) -> pd.DataFrame:
    return pd.DataFrame(rows)


def base_target(uuid: str, **overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "target_uuid": uuid,
        "instansi": "Kementerian Keuangan",
        "jabatan": "Pustakawan Ahli Pertama",
        "lokasi_formasi": "Unit X",
        "nama_pendidikan": "S-1 ILMU PERPUSTAKAAN",
        "kuota": 2,
        "cohort": "exact",
    }
    row.update(overrides)
    return row


def estimates() -> dict[str, dict[str, object]]:
    return {
        "key-a": {"point": 10.0, "ci_low": 8.0, "ci_high": 12.0, "as_of_wib": "2026-12-04T11:00:00+07:00"},
        "key-b": {"point": 20.0, "ci_low": 15.0, "ci_high": 25.0, "as_of_wib": "2026-12-04T11:00:00+07:00"},
    }


FACTORS = {"Base/Linear": 2.0, "Stress/High": 3.0}
CORPUS = {"kementerian keuangan"}


def test_loader_filters_exact_umum_and_separates_serumpun(tmp_path: Path) -> None:
    path = write_targets(
        tmp_path / "targets.csv",
        [
            target_row("u1"),
            target_row(
                "u2",
                exact="Tidak (serumpun)",
                pendidikan="S-1 PERPUSTAKAAN ; S-1 PERPUSTAKAAN DAN SAINS INFORMASI",
            ),
            target_row("u3", exact="Tidak (serumpun)", pendidikan="S-1 KEARSIPAN"),
            target_row("u4", jenis="PENYANDANG DISABILITAS"),
            target_row("u5", jenis="PUTRA/PUTRI PAPUA", exact="Tidak (serumpun)", pendidikan="S-1 KEARSIPAN"),
        ],
    )
    targets, serumpun, audit = load_target_csv(path)

    assert list(targets["target_uuid"]) == ["u1", "u2"]
    assert list(serumpun["target_uuid"]) == ["u3"]
    assert audit == {
        "total_csv_rows": 5,
        "total_targets": 2,
        "n_serumpun_umum": 1,
        "n_excluded_non_umum": 2,
    }


def test_loader_rejects_duplicate_uuid(tmp_path: Path) -> None:
    path = write_targets(tmp_path / "targets.csv", [target_row("u1"), target_row("u1")])
    with pytest.raises(ValueError, match="duplicate"):
        load_target_csv(path)


def test_join_accounting_and_scenario_scaling() -> None:
    targets = target_frame([base_target("ua"), base_target("ub"), base_target("uc")])
    key_map = {"ua": "key-a", "ub": "key-b"}
    rows, audit, per_target = build_scenarios(targets, key_map, estimates(), FACTORS, CORPUS)

    assert audit["n_matched"] + audit["n_matched_via_override"] + audit["n_flagged"] == audit["total_targets"] == 3
    assert audit["n_matched"] == 2
    assert audit["n_flagged"] == 1
    assert audit["flagged_by_reason"] == {"uuid_not_in_formation_snapshot": 1}
    assert per_target[2]["status"] == "flagged"
    scaled = rows[(rows["target_uuid"] == "ua")].sort_values("scenario")
    assert set(scaled["scenario"]) == {
        "Base/Linear",
        "Stress/High",
        "Stress+CarryOver(emp)",
        "Stress+CarryOver(15%)",
    }
    assert sorted(set(scaled["n_point"].tolist())) == [20.0, 30.0]
    stress = scaled[scaled["scenario"] == "Stress/High"].iloc[0]
    carryover = scaled[scaled["scenario"].str.startswith("Stress+CarryOver")]
    assert (carryover["n_point"].to_numpy() == stress["n_point"]).all()
    assert (carryover["n_low"].to_numpy() == stress["n_low"]).all()
    assert (carryover["n_high"].to_numpy() == stress["n_high"]).all()
    assert set(np.round(carryover["pi_reuse"], 6)) == {0.011145, 0.15}
    assert set(scaled.loc[scaled["scenario"] == "Stress/High", "pi_reuse"]) == {0.0}


def test_flag_reason_distinguishes_missing_estimate() -> None:
    targets = target_frame([base_target("ua")])
    _, audit, per_target = build_scenarios(targets, {"ua": "key-missing"}, estimates(), FACTORS, CORPUS)
    assert audit["flagged_by_reason"] == {"no_estimate_for_formation_key": 1}
    assert per_target[0]["formation_key"] == "key-missing"


def test_override_takes_precedence_and_can_match_flagged_uuid() -> None:
    targets = target_frame([base_target("ua"), base_target("uc")])
    rows, audit, per_target = build_scenarios(
        targets,
        {"ua": "key-a"},
        estimates(),
        FACTORS,
        CORPUS,
        overrides_by_key={"key-a": {"n_point": 500.0, "n_low": 500.0, "n_high": 500.0}},
        overrides_by_uuid={
            "uc": {"n_point": 700.0, "n_low": 650.0, "n_high": 750.0},
            "u-unused": {"n_point": 1.0, "n_low": 1.0, "n_high": 1.0},
        },
    )

    assert audit["n_matched"] == 0
    assert audit["n_matched_via_override"] == 2
    assert audit["n_flagged"] == 0
    assert set(rows["scenario"]) == {"FinalBKN"}
    assert sorted(rows["n_point"].tolist()) == [500.0, 700.0]
    assert audit["overrides_unmatched_uuids"] == ["u-unused"]
    assert {row["status"] for row in per_target} == {"matched_via_override"}


def test_load_overrides_validates_interval(tmp_path: Path) -> None:
    path = tmp_path / "override.csv"
    pd.DataFrame(
        [{"formation_key": "key-a", "n_applicants": 10, "n_low": 20, "n_high": 30}]
    ).to_csv(path, index=False)
    with pytest.raises(ValueError, match="n_low"):
        load_overrides(path)


def test_projection_factors(tmp_path: Path) -> None:
    path = tmp_path / "projection.json"
    path.write_text(
        json.dumps({"observed_last": 100, "scenario_low_linear": 250, "scenario_high_cap": 400}),
        encoding="utf-8",
    )
    factors, meta = load_projection_factors(path)
    assert factors == {"Base/Linear": 2.5, "Stress/High": 4.0}
    assert meta["observed_last"] == 100


def test_evidence_tier_mapping() -> None:
    assert evidence_tier_for("Kementerian Keuangan", CORPUS) == "Tier A"
    assert evidence_tier_for("Kementerian Kehutanan", CORPUS) == "Tier B"
    assert evidence_tier_for("Badan Gizi Nasional", CORPUS) == "Tier C"


def test_stress_cutoff_exceeds_base_in_expectation() -> None:
    scores = np.linspace(320, 500, 181)

    def scenario(name: str, n_point: float) -> dict[str, object]:
        return {
            "target_uuid": "u1",
            "formation_key": "key-a",
            "instansi": "Kementerian Keuangan",
            "jabatan": "Pustakawan Ahli Pertama",
            "lokasi_formasi": "Unit X",
            "nama_pendidikan": "S-1 ILMU PERPUSTAKAAN",
            "kuota": 3,
            "scenario": name,
            "evidence_tier": "Tier A",
            "n_point": n_point,
            "n_low": n_point * 0.7,
            "n_high": n_point * 1.4,
        }

    result = simulate_scenario_cutoffs(
        pd.DataFrame([scenario("Base/Linear", 40.0), scenario("Stress/High", 200.0)]),
        scores,
        p_hadir=0.9,
        p_pg=0.55,
        n_iterations=5000,
        seed=42,
    )
    p50 = dict(zip(result["scenario"], result["cutoff_p50"]))
    assert p50["Stress/High"] > p50["Base/Linear"]
    assert result["cutoff_p50"].between(311, 550).all()
