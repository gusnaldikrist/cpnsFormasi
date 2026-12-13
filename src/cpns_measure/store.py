"""Append-only DuckDB writes and source/snapshot registration."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import duckdb

from .config import REPO_ROOT, iso_wib, new_id, sha256_file


SOURCE_IDS = {
    "spf": "src_spf_public",
    "event": "src_event_public",
    "bundle": "src_daftar_formasi_bundle",
    "release_kompas": "src_bkn_release_kompas_20261204",
    "release_pejuang": "src_pejuang_rekap_20261204",
    "har": "src_session_har",
    "manual": "src_manual_reference",
    "wayback": "src_wayback",
    "pdf": "src_instansi_pdf",
}


def connect(db_path: Path) -> duckdb.DuckDBPyConnection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(db_path))
    con.execute("SET TimeZone='Asia/Jakarta'")
    return con


def init_db(con: duckdb.DuckDBPyConnection, schema_path: Path) -> None:
    con.execute(schema_path.read_text(encoding="utf-8"))


def ensure_source(
    con: duckdb.DuckDBPyConnection,
    key: str,
    *,
    kind: str,
    publisher: str,
    source_url: str,
    trust_tier: int,
    public_status: str,
    notes: str | None = None,
) -> str:
    source_id = SOURCE_IDS.get(key, key)
    con.execute(
        """
        INSERT OR IGNORE INTO source
            (source_id, kind, publisher, source_url, trust_tier, public_status, first_seen_at, notes)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [source_id, kind, publisher, source_url, trust_tier, public_status, iso_wib(), notes],
    )
    return source_id


def register_snapshot(
    con: duckdb.DuckDBPyConnection,
    *,
    source_key: str,
    file_path: Path,
    source_url: str,
    method: str,
    http_status: int | None = None,
    content_type: str | None = None,
    parser_version: str | None = None,
    captured_at: str | None = None,
    notes: str | None = None,
) -> tuple[str, str]:
    """Return (snapshot_id, sha256). Idempotent on (source_url, sha256)."""
    digest = sha256_file(file_path)
    existing = con.execute(
        "SELECT snapshot_id FROM snapshot WHERE source_url = ? AND sha256_raw = ?",
        [source_url, digest],
    ).fetchone()
    if existing:
        return existing[0], digest

    snapshot_id = f"snap_{digest[:20]}"
    try:
        stored_path = str(file_path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        stored_path = str(file_path.resolve())
    con.execute(
        """
        INSERT INTO snapshot
            (snapshot_id, source_id, captured_at, method, source_url, http_status,
             content_type, file_path, byte_size, sha256_raw, parser_version, status, notes)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'ok', ?)
        """,
        [
            snapshot_id,
            SOURCE_IDS.get(source_key, source_key),
            captured_at or iso_wib(),
            method,
            source_url,
            http_status,
            content_type,
            stored_path,
            file_path.stat().st_size,
            digest,
            parser_version,
            notes,
        ],
    )
    return snapshot_id, digest


def start_run(con: duckdb.DuckDBPyConnection, command: str, note: str | None = None) -> str:
    run_id = new_id("run")
    con.execute(
        "INSERT INTO pipeline_run (run_id, started_at, command, note) VALUES (?, ?, ?, ?)",
        [run_id, iso_wib(), command, note],
    )
    return run_id


def finish_run(con: duckdb.DuckDBPyConnection, run_id: str, inputs_hash: str | None = None) -> None:
    con.execute(
        "UPDATE pipeline_run SET finished_at = ?, inputs_hash = ? WHERE run_id = ?",
        [iso_wib(), inputs_hash, run_id],
    )


def insert_records(con: duckdb.DuckDBPyConnection, table: str, columns: list[str], rows: Iterable[tuple]) -> int:
    placeholders = ",".join("?" for _ in columns)
    sql = f"INSERT INTO {table} ({','.join(columns)}) VALUES ({placeholders})"
    count = 0
    for row in rows:
        con.execute(sql, list(row))
        count += 1
    return count


def manifest_append(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
