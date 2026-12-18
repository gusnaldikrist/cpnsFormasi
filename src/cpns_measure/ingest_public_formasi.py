"""Parse a raw public `spf` snapshot into formation_snapshot (append-only)."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from .config import REPO_ROOT, formation_key
from .store import connect, ensure_source, register_snapshot, start_run, finish_run

PARSER_VERSION = "spf/1.0.0"
REQUIRED = {
    "id",
    "event_id",
    "instansi",
    "jenis_pengadaan",
    "jenis_formasi",
    "jabatan_kode",
    "nama_jabatan",
    "group_pendidikan",
    "nama_pendidikan",
    "lokasi_formasi",
    "jumlah",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--db", type=Path, default=REPO_ROOT / "data" / "cpns.duckdb")
    parser.add_argument("--source-url", required=True)
    parser.add_argument("--captured-at", required=True)
    args = parser.parse_args()

    if not args.raw.exists():
        raise SystemExit(f"raw tidak ada: {args.raw}")
    payload = json.loads(args.raw.read_text(encoding="utf-8"))
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, list) or not data:
        raise SystemExit("payload bukan envelope data list")

    missing = REQUIRED - set(data[0])
    if missing:
        raise SystemExit(f"schema drift, field hilang: {sorted(missing)}")

    con = connect(args.db)
    ensure_source(
        con,
        "spf",
        kind="api",
        publisher="BKN / SSCASN",
        source_url="https://api-rekrutmen.bkn.go.id/portal/api/spf/{event_id}",
        trust_tier=0,
        public_status="public",
        notes="Kontrak publik; tanpa field jumlah pelamar per 2026-12-06.",
    )
    run_id = start_run(con, "ingest_public_formasi", str(args.raw))
    snapshot_id, digest = register_snapshot(
        con,
        source_key="spf",
        file_path=args.raw,
        source_url=args.source_url,
        method="httpx-get",
        content_type="application/json",
        parser_version=PARSER_VERSION,
        captured_at=args.captured_at,
    )

    columns = [
        "snapshot_id",
        "formation_id",
        "formation_key",
        "event_id",
        "instansi",
        "jenis_pengadaan",
        "jenis_formasi",
        "jabatan_kode",
        "nama_jabatan",
        "group_pendidikan",
        "nama_pendidikan",
        "lokasi_formasi",
        "jumlah",
        "is_disabilitas",
        "captured_at",
        "source_url",
        "sha256_raw",
        "method",
        "parser_version",
    ]
    placeholders = ",".join("?" for _ in columns)
    sql = f"INSERT INTO formation_snapshot ({','.join(columns)}) VALUES ({placeholders})"

    rows: list[list[object]] = []
    for row in data:
        try:
            key = formation_key(
                row["instansi"],
                row["jabatan_kode"],
                row["lokasi_formasi"],
                row["jenis_formasi"],
                row.get("nama_pendidikan") or "",
            )
            rows.append(
                [
                    snapshot_id,
                    row["id"],
                    key,
                    row["event_id"],
                    row["instansi"],
                    row.get("jenis_pengadaan"),
                    row["jenis_formasi"],
                    row["jabatan_kode"],
                    row["nama_jabatan"],
                    row.get("group_pendidikan"),
                    row.get("nama_pendidikan") or "",
                    row.get("lokasi_formasi") or "",
                    int(row["jumlah"]),
                    str(row.get("is_disabilitas", "0")) == "1",
                    args.captured_at,
                    args.source_url,
                    digest,
                    "httpx-get",
                    PARSER_VERSION,
                ]
            )
        except Exception as exc:  # noqa: BLE001 - report row context
            raise SystemExit(f"gagal baris {row.get('id')}: {exc}") from exc

    con.execute("BEGIN TRANSACTION")
    try:
        con.executemany(sql, rows)
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    inserted = len(rows)

    inputs_hash = hashlib.sha256(f"{digest}:{PARSER_VERSION}".encode()).hexdigest()
    finish_run(con, run_id, inputs_hash)
    print(json.dumps({"snapshot_id": snapshot_id, "inserted": inserted, "run_id": run_id}))


if __name__ == "__main__":
    main()
