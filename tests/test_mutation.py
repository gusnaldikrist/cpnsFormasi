from __future__ import annotations

from pathlib import Path

import duckdb
import pytest

SCHEMA = Path("schema/schema.sql")


def test_duplicate_formation_key_is_rejected() -> None:
    con = duckdb.connect()
    con.execute(SCHEMA.read_text(encoding="utf-8"))
    con.execute("INSERT INTO schema_version VALUES ('x', current_timestamp)")
    con.execute(
        "INSERT INTO source VALUES ('s','api','p','https://x',0,'public',current_timestamp,NULL)"
    )
    digest = "a" * 64
    con.execute(
        """
        INSERT INTO snapshot VALUES
        ('snap_1','s',current_timestamp,'httpx-get','https://x',200,'application/json',
         'x',1,?,NULL,'ok',NULL,NULL)
        """,
        [digest],
    )
    columns = "(snapshot_id,formation_id,formation_key,event_id,instansi,jenis_formasi,jabatan_kode,nama_jabatan,nama_pendidikan,lokasi_formasi,jumlah,captured_at,source_url,sha256_raw,method,parser_version)"
    row = "('snap_1','f1','k','e','i','UMUM','J','N','S-1','L',1,current_timestamp,'https://x',?,'httpx-get','p')"
    con.execute(f"INSERT INTO formation_snapshot {columns} VALUES {row}", [digest])
    with pytest.raises(duckdb.ConstraintException):
        con.execute(f"INSERT INTO formation_snapshot {columns} VALUES {row}", [digest])


def test_estimate_check_rejects_inverted_interval() -> None:
    con = duckdb.connect()
    con.execute(SCHEMA.read_text(encoding="utf-8"))
    con.execute(
        "INSERT INTO pipeline_run (run_id, started_at, command) VALUES ('r', current_timestamp, 'x')"
    )
    with pytest.raises(duckdb.ConstraintException):
        con.execute(
            """
            INSERT INTO estimate VALUES
            ('r','k','pemilih_formasi',current_timestamp,2,3,4,'allocation','h',NULL,current_timestamp)
            """
        )
