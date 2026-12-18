"""Load curated official per-instance aggregates and their source snapshot."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

from .config import RAW_DIR, REPO_ROOT, latest_official_snapshot
from .store import connect, ensure_source, finish_run, register_snapshot, start_run

PARSER_VERSION = "official-release/1.0.0"


def _resolve_raw_release(csv_path: Path, release_dir: Path | None = None) -> Path:
    """Find matching transcription/html release artifact for an official CSV."""
    directory = release_dir or (RAW_DIR / "release")
    date_digits = csv_path.stem.replace("official_instance_", "").replace("-", "")
    for pattern in (f"{date_digits}*_transcription.txt", f"{date_digits}*.html", "*_transcription.txt", "*.html"):
        matches = sorted(directory.glob(pattern))
        if matches:
            return matches[-1]
    raise SystemExit(f"berkas rilis mentah tidak ditemukan di {directory}")


def main() -> None:
    latest = latest_official_snapshot()
    default_csv = Path(latest["csv_path"]) if "csv_path" in latest else REPO_ROOT / "data" / "reference" / "official_instance_2026-12-04.csv"
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=default_csv)
    parser.add_argument("--raw-html", type=Path, default=None)
    parser.add_argument("--db", type=Path, default=REPO_ROOT / "data" / "cpns.duckdb")
    parser.add_argument("--expected-rows", type=int, default=None)
    parser.add_argument("--total-pemilih", type=int, default=None)
    parser.add_argument("--total-submit", type=int, default=None)
    args = parser.parse_args()

    raw_html = args.raw_html or _resolve_raw_release(args.csv)
    rows = list(csv.DictReader(args.csv.open(encoding="utf-8")))
    expected_rows = args.expected_rows if args.expected_rows is not None else len(rows)
    if len(rows) != expected_rows:
        raise SystemExit(f"harus {expected_rows} instansi, dapat {len(rows)}")
    total_p = sum(int(row["pemilih_formasi"]) for row in rows)
    total_s = sum(int(row["submit"]) for row in rows)
    expected_p = args.total_pemilih if args.total_pemilih is not None else total_p
    expected_s = args.total_submit if args.total_submit is not None else total_s
    if total_p != expected_p or total_s != expected_s:
        raise SystemExit(f"total tidak cocok: {total_p}/{total_s}")

    con = connect(args.db)
    source_url = rows[0]["source_url"]
    ensure_source(
        con,
        "release_kompas",
        kind="html",
        publisher="Kompas TV (mengutip rilis BKN @bkngoidofficial)",
        source_url=source_url,
        trust_tier=1,
        public_status="public",
        notes="Agregat per instansi; bukan per formasi.",
    )
    run_id = start_run(con, "ingest_official_aggregate", str(args.csv))
    snapshot_id, digest = register_snapshot(
        con,
        source_key="release_kompas",
        file_path=raw_html,
        source_url=source_url,
        method="httpx-get",
        content_type="text/html" if raw_html.suffix.casefold() in {".html", ".htm"} else "text/plain",
        parser_version=PARSER_VERSION,
        captured_at=rows[0]["as_of_wib"],
    )

    known = {
        row[0]
        for row in con.execute("SELECT DISTINCT instansi FROM formation_snapshot").fetchall()
    }
    unknown = sorted({row["instansi"] for row in rows} - known)
    if unknown:
        raise SystemExit(f"nama instansi tidak ada di snapshot formasi: {unknown}")

    columns = [
        "snapshot_id",
        "as_of_wib",
        "phase",
        "level",
        "instansi",
        "metric",
        "value",
        "source_url",
        "sha256_raw",
        "method",
        "captured_at",
    ]
    sql = f"INSERT INTO official_aggregate ({','.join(columns)}) VALUES ({','.join('?' for _ in columns)})"
    count = 0
    for row in rows:
        for metric, column in (("pemilih_formasi", "pemilih_formasi"), ("submit", "submit")):
            con.execute(
                sql,
                [
                    snapshot_id,
                    row["as_of_wib"],
                    "pendaftaran",
                    "instansi",
                    row["instansi"],
                    metric,
                    int(row[column]),
                    source_url,
                    digest,
                    "regex-li",
                    row["as_of_wib"],
                ],
            )
            count += 1

    finish_run(con, run_id, hashlib.sha256(digest.encode()).hexdigest())
    print(json.dumps({"snapshot_id": snapshot_id, "inserted": count, "run_id": run_id}))


if __name__ == "__main__":
    main()
