from __future__ import annotations

from pathlib import Path

from cpns_measure.config import (
    EARLY_OFFICIAL_POINTS,
    FALLBACK_LATEST_OFFICIAL,
    latest_official_snapshot,
    load_official_snapshot_series,
    official_growth_points,
)
from cpns_measure.ingest_official_aggregate import _resolve_raw_release


def _write_csv(path: Path, as_of: str, rows: list[tuple[str, int, int]]) -> None:
    lines = ["as_of_wib,instansi,pemilih_formasi,submit"]
    for instansi, pemilih, submit in rows:
        lines.append(f"{as_of},{instansi},{pemilih},{submit}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_snapshot_series_orders_chronologically_and_sums_totals(tmp_path: Path) -> None:
    _write_csv(
        tmp_path / "official_instance_2026-12-10.csv",
        "2026-12-10T09:00:00+07:00",
        [("Instansi A", 100, 40), ("Instansi B", 200, 80)],
    )
    _write_csv(
        tmp_path / "official_instance_2026-12-08.csv",
        "2026-12-08T09:00:00+07:00",
        [("Instansi A", 50, 20)],
    )

    series = load_official_snapshot_series(tmp_path)
    assert [item["as_of_wib"] for item in series] == [
        "2026-12-08T09:00:00+07:00",
        "2026-12-10T09:00:00+07:00",
    ]
    latest = latest_official_snapshot(tmp_path)
    assert latest["expected_rows"] == 2
    assert latest["total_pemilih"] == 300
    assert latest["total_submit"] == 120

    points = official_growth_points(tmp_path)
    assert points == [
        *EARLY_OFFICIAL_POINTS,
        ("2026-12-08T09:00:00+07:00", 50),
        ("2026-12-10T09:00:00+07:00", 300),
    ]


def test_snapshot_fallback_when_reference_dir_empty(tmp_path: Path) -> None:
    assert load_official_snapshot_series(tmp_path) == []
    assert latest_official_snapshot(tmp_path) == FALLBACK_LATEST_OFFICIAL
    points = official_growth_points(tmp_path)
    assert points[-1] == (
        FALLBACK_LATEST_OFFICIAL["as_of_wib"],
        FALLBACK_LATEST_OFFICIAL["total_pemilih"],
    )


def test_resolve_raw_release_prefers_matching_date_transcription(tmp_path: Path) -> None:
    csv_path = tmp_path / "official_instance_2026-12-18.csv"
    release_dir = tmp_path / "release"
    release_dir.mkdir()
    (release_dir / "20261217_bkn_infografik_17des2026_transcription.txt").write_text("old", encoding="utf-8")
    expected = release_dir / "20261218_bkn_infografik_18des2026_transcription.txt"
    expected.write_text("new", encoding="utf-8")
    assert _resolve_raw_release(csv_path, release_dir) == expected
