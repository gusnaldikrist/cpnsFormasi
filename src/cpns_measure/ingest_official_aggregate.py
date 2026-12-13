"""Load curated official per-instance aggregates and their source snapshot."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

from .config import REPO_ROOT
from .store import connect, ensure_source, finish_run, register_snapshot, start_run

PARSER_VERSION = "official-release/1.0.0"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=REPO_ROOT / "data" / "reference" / "official_instance_2026-12-04.csv")
    parser.add_argument("--raw-html", type=Path, required=True)
    parser.add_argument("--db", type=Path, default=REPO_ROOT / "data" / "cpns.duckdb")
    parser.add_argument("--expected-rows", type=int, default=22)
    parser.add_argument("--total-pemilih", type=int, default=570_546)
    parser.add_argument("--total-submit", type=int, default=191_426)
    args = parser.parse_args()

    rows = list(csv.DictReader(args.csv.open(encoding="utf-8")))
    if len(rows) != args.expected_rows:
        raise SystemExit(f"harus {args.expected_rows} instansi, dapat {len(rows)}")
    total_p = sum(int(row["pemilih_formasi"]) for row in rows)
    total_s = sum(int(row["submit"]) for row in rows)
    if total_p != args.total_pemilih or total_s != args.total_submit:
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
        file_path=args.raw_html,
        source_url=source_url,
        method="httpx-get",
        content_type="text/html" if args.raw_html.suffix.casefold() in {".html", ".htm"} else "text/plain",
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
