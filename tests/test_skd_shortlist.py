from __future__ import annotations

import pandas as pd

from cpns_skd.shortlist import (
    build_shortlist_table,
    detect_allocation_risk,
    render_shortlist_markdown,
)


def prediction_row(uuid: str, scenario: str, **overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "target_uuid": uuid,
        "formation_key": f"key-{uuid}",
        "instansi": "Instansi A",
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


def sample_predictions() -> pd.DataFrame:
    rows = [
        # u1: best under stress, wide interval
        prediction_row("u1", "Base/Linear", p_lolos_420=0.70, n_point=80.0),
        prediction_row("u1", "Stress/High", p_lolos_420=0.60, cutoff_p10=390.0, cutoff_p90=450.0),
        # u2: worse stress prob, interval overlapping u1's upper bound -> serial
        prediction_row("u2", "Base/Linear", p_lolos_420=0.50, n_point=90.0),
        prediction_row(
            "u2", "Stress/High", p_lolos_420=0.40, cutoff_p10=440.0, cutoff_p90=470.0,
            evidence_tier="Tier B", breadth="lintas_jurusan_lebar",
        ),
        # u3: clearly separated interval above the previous widest bound -> solid
        prediction_row("u3", "Base/Linear", p_lolos_420=0.30, n_point=95.0),
        prediction_row(
            "u3", "Stress/High", p_lolos_420=0.20, cutoff_p10=480.0, cutoff_p90=500.0,
            evidence_tier="Tier C", p_lolos_personal=0.15,
        ),
    ]
    return pd.DataFrame(rows)


def test_ranking_uses_stress_probability_and_flags_serial_overlap() -> None:
    table = build_shortlist_table(sample_predictions())
    assert list(table["target_uuid"]) == ["u1", "u2", "u3"]
    assert list(table["status"]) == ["solid", "serial", "solid"]
    assert table.iloc[0]["n_base"] == 80.0


def test_render_banner_frontmatter_and_no_file_links() -> None:
    table = build_shortlist_table(sample_predictions())
    markdown = render_shortlist_markdown(
        table,
        metrics={
            "LOIO:normal": {
                "n": 819, "coverage80": 0.65, "coverage90": 0.80,
                "crps_model": 22.0, "brier_mean_model": 0.15,
            }
        },
        calibration={"status": "warning", "reasons": ["LOIO outside target"]},
        join_summary={"n_matched": 143, "n_flagged": 48, "n_serumpun_umum": 39},
        snapshot_info={
            "as_of_wib": "2026-12-04T11:00:00+07:00",
            "close_wib": "2026-12-21T23:59:00+07:00",
            "age_hours": 216.0,
            "registration_open": True,
        },
        generated_date="2026-12-13",
        top_n=30,
    )
    assert markdown.startswith("---\n")
    assert "file://" not in markdown
    assert "72 jam" in markdown
    assert "321/2024" in markdown
    assert "warning" in markdown
    assert "143 matched" in markdown
    assert "[[04-Formasi/_Index" in markdown
    # Unit hierarchy separators must not break the Markdown table columns.
    assert "\\|" in markdown


def test_render_includes_personal_column_when_present() -> None:
    predictions = sample_predictions()
    predictions["p_lolos_personal"] = 0.42
    table = build_shortlist_table(predictions)
    markdown = render_shortlist_markdown(
        table,
        metrics={},
        calibration={"status": "ok", "reasons": []},
        join_summary=None,
        snapshot_info={"as_of_wib": "2026-12-13T00:00:00+07:00", "close_wib": "2026-12-21T23:59:00+07:00", "age_hours": 10.0, "registration_open": True},
        generated_date="2026-12-13",
    )
    assert "P Personal (Stress)" in markdown
    assert "674 Tahun 2026" in markdown
    assert "Ringkasan Lintas Instansi" in markdown
    assert "Top 3 Kandidat per Instansi" in markdown


def test_detect_allocation_risk_flags_java_magnet_ptn() -> None:
    inst = "Kementerian Pendidikan Tinggi, Sains, dan Teknologi"
    assert detect_allocation_risk(inst, "5374 | Institut Teknologi Bandung | UPT Perpustakaan") == "magnet_ptn_jawa"
    assert detect_allocation_risk(inst, "2453 | Universitas Timor | UPA Perpustakaan") == "-"
    assert detect_allocation_risk("Kementerian Kelautan dan Perikanan", "Politeknik Karawang") == "-"
