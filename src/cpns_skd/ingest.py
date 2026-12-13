"""Zero-PII ingest of standardized SKD benchmark workbooks into DuckDB.

Reads only ``Rekap_Formasi`` and ``Data_Peserta``. PII columns (``nama``,
``no_peserta``, ...) are dropped at read time, before validation or any
storage, and only an allowlist of anonymized columns is ever written.
Ingestion is idempotent on the workbook content hash (sha256).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import warnings
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from .constants import DEFAULT_SKD_DB, PII_COLUMN_NAMES
from .schemas import (
    FORMATION_COLUMNS,
    FORMATION_COUNT_COLUMNS,
    PARTICIPANT_COLUMNS,
    REQUIRED_FORMATION_COLUMNS,
    REQUIRED_PARTICIPANT_COLUMNS,
    SCORE_COLUMNS,
    validate_formations,
    validate_participants,
)

SKD_DB_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS skd_source_file (
    file_sha256                VARCHAR PRIMARY KEY,
    file_name                  VARCHAR NOT NULL,
    periode_seleksi            BIGINT NOT NULL DEFAULT 2024 CHECK (periode_seleksi >= 2021),
    n_formasi                  BIGINT NOT NULL CHECK (n_formasi >= 0),
    n_peserta                  BIGINT NOT NULL CHECK (n_peserta >= 0),
    n_peserta_tahun_non2024    BIGINT NOT NULL CHECK (n_peserta_tahun_non2024 >= 0),
    n_formasi_censored         BIGINT NOT NULL CHECK (n_formasi_censored >= 0),
    ingested_at                TIMESTAMPTZ NOT NULL DEFAULT current_timestamp
);

CREATE TABLE IF NOT EXISTS skd_hist_formasi (
    file_sha256       VARCHAR NOT NULL REFERENCES skd_source_file(file_sha256),
    formasi_id        VARCHAR NOT NULL,
    kode_instansi     VARCHAR,
    instansi          VARCHAR NOT NULL,
    kode_jabatan      VARCHAR,
    jabatan_formasi   VARCHAR NOT NULL,
    kode_lokasi       VARCHAR,
    lokasi_formasi    VARCHAR,
    kota_kab_formasi  VARCHAR,
    kode_jenis_formasi VARCHAR,
    jenis_formasi     VARCHAR NOT NULL,
    jenjang_pendidikan VARCHAR NOT NULL,
    pendidikan_syarat VARCHAR,
    kuota_formasi     BIGINT NOT NULL CHECK (kuota_formasi >= 0),
    jml_peserta       BIGINT NOT NULL CHECK (jml_peserta >= 0),
    hadir             BIGINT NOT NULL CHECK (hadir >= 0),
    tidak_hadir       BIGINT NOT NULL CHECK (tidak_hadir >= 0),
    skd_2023          BIGINT NOT NULL CHECK (skd_2023 >= 0),
    skd_2024          BIGINT NOT NULL CHECK (skd_2024 >= 0),
    lolos_pg_jml      BIGINT NOT NULL CHECK (lolos_pg_jml >= 0),
    lolos_pg_pct      DOUBLE CHECK (lolos_pg_pct >= 0),
    peserta_skb_jml   BIGINT NOT NULL CHECK (peserta_skb_jml >= 0),
    peserta_skb_pct   DOUBLE CHECK (peserta_skb_pct >= 0),
    nilai_max_all     DOUBLE CHECK (nilai_max_all BETWEEN 0 AND 550),
    nilai_min_all     DOUBLE CHECK (nilai_min_all BETWEEN 0 AND 550),
    nilai_max_pg      DOUBLE CHECK (nilai_max_pg BETWEEN 0 AND 550),
    nilai_min_pg      DOUBLE CHECK (nilai_min_pg BETWEEN 0 AND 550),
    PRIMARY KEY (file_sha256, formasi_id)
);

CREATE TABLE IF NOT EXISTS skd_hist_peserta_anon (
    file_sha256         VARCHAR NOT NULL REFERENCES skd_source_file(file_sha256),
    peserta_seq         BIGINT NOT NULL,
    formasi_id          VARCHAR NOT NULL,
    jabatan_formasi     VARCHAR,
    lokasi_formasi      VARCHAR,
    jenis_formasi       VARCHAR NOT NULL,
    pendidikan_peserta  VARCHAR,
    tahun_skd           BIGINT,
    twk                 DOUBLE CHECK (twk BETWEEN 0 AND 550),
    tiu                 DOUBLE CHECK (tiu BETWEEN 0 AND 550),
    tkp                 DOUBLE CHECK (tkp BETWEEN 0 AND 550),
    total               DOUBLE CHECK (total BETWEEN 0 AND 550),
    keterangan          VARCHAR,
    PRIMARY KEY (file_sha256, peserta_seq)
);
"""

FORMATION_SHEET = "Rekap_Formasi"
PARTICIPANT_SHEET = "Data_Peserta"
MIN_SUPPORTED_PERIOD = 2021


def infer_periode_seleksi(path: Path, participants: pd.DataFrame) -> int:
    """Infer selection cycle year from filename or max tahun_skd; reject pre-2021."""
    match = re.search(r"_(20\d{2})(?:\.xlsx)?$", path.name, flags=re.IGNORECASE)
    if match:
        period = int(match.group(1))
    else:
        years = pd.to_numeric(participants["tahun_skd"], errors="coerce").dropna()
        period = int(years.max()) if not years.empty else 2024
    if period < MIN_SUPPORTED_PERIOD:
        raise ValueError(
            f"periode_seleksi {period} < {MIN_SUPPORTED_PERIOD} "
            "(pre-2021 100-question scale-500 regime is unsupported)"
        )
    return period


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalized_column_name(name: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().casefold()).strip("_")


def _is_pii_column(name: Any) -> bool:
    return _normalized_column_name(name) in PII_COLUMN_NAMES


def _to_nonnegative_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or value is None or (isinstance(value, float) and math.isnan(value)):
        raise ValueError(f"{field} is required and must be a non-negative integer")
    if isinstance(value, str):
        value = value.strip()
        if not value:
            raise ValueError(f"{field} is required and must be a non-negative integer")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{field} must be a non-negative integer, got {value!r}") from error
    if not numeric.is_integer() or numeric < 0:
        raise ValueError(f"{field} must be a non-negative integer, got {value!r}")
    return int(numeric)


def _to_optional_int(value: Any, field: str) -> int | None:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if isinstance(value, str) and not value.strip():
        return None
    try:
        numeric = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as error:
        raise ValueError(f"{field} must be an integer, got {value!r}") from error
    if not numeric.is_integer():
        raise ValueError(f"{field} must be an integer, got {value!r}")
    return int(numeric)


def _to_optional_score(value: Any, field: str) -> float | None:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if isinstance(value, str) and not value.strip():
        return None
    try:
        numeric = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as error:
        raise ValueError(f"{field} must be a number in [0, 550], got {value!r}") from error
    if not 0 <= numeric <= 550:
        raise ValueError(f"{field} outside [0, 550]: {numeric}")
    return numeric


def _to_optional_nonnegative_float(value: Any) -> float | None:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    try:
        numeric = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return numeric if numeric >= 0 else None


def _to_text(value: Any) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return str(value).strip()


def _convert_formation_row(row: dict[str, Any]) -> dict[str, Any]:
    converted: dict[str, Any] = {}
    for column in FORMATION_COLUMNS:
        value = row.get(column)
        if column in FORMATION_COUNT_COLUMNS:
            converted[column] = _to_nonnegative_int(value, column)
        elif column in ("lolos_pg_pct", "peserta_skb_pct"):
            converted[column] = _to_optional_nonnegative_float(value)
        elif column in ("nilai_max_all", "nilai_min_all", "nilai_max_pg", "nilai_min_pg"):
            converted[column] = _to_optional_score(value, column)
        else:
            converted[column] = _to_text(value)
    return converted


def _convert_participant_row(row: dict[str, Any]) -> dict[str, Any]:
    converted: dict[str, Any] = {}
    for column in PARTICIPANT_COLUMNS:
        value = row.get(column)
        if column in SCORE_COLUMNS:
            converted[column] = _to_optional_score(value, column)
        elif column == "tahun_skd":
            converted[column] = _to_optional_int(value, column)
        else:
            converted[column] = _to_text(value)
    return converted


def _read_sheet_rows(workbook: Any, sheet_name: str, required: list[str]) -> list[dict[str, Any]]:
    if sheet_name not in workbook.sheetnames:
        raise ValueError(f"workbook missing required sheet: {sheet_name}")
    worksheet = workbook[sheet_name]
    rows = worksheet.iter_rows(values_only=True)
    try:
        header = next(rows)
    except StopIteration as error:
        raise ValueError(f"sheet {sheet_name} is empty") from error

    # Drop PII at read time: those positions are never read into a frame.
    indexes: dict[str, int] = {}
    for position, name in enumerate(header):
        if name is None or _is_pii_column(name):
            continue
        indexes[_normalized_column_name(name)] = position
    missing = [column for column in required if column not in indexes]
    if missing:
        raise ValueError(f"sheet {sheet_name} missing required columns: {missing}")

    records: list[dict[str, Any]] = []
    for raw_row in rows:
        if raw_row is None or all(value is None or value == "" for value in raw_row):
            continue
        records.append({column: raw_row[position] for column, position in indexes.items()})
    return records


def read_workbook(path: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Read one workbook, drop PII in memory, validate, and compute audit counts."""
    import openpyxl

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        formation_records = [
            _convert_formation_row(row)
            for row in _read_sheet_rows(workbook, FORMATION_SHEET, REQUIRED_FORMATION_COLUMNS)
        ]
        participant_records = [
            _convert_participant_row(row)
            for row in _read_sheet_rows(workbook, PARTICIPANT_SHEET, REQUIRED_PARTICIPANT_COLUMNS)
        ]
    finally:
        workbook.close()

    formations = validate_formations(pd.DataFrame(formation_records, columns=FORMATION_COLUMNS))
    participants = validate_participants(pd.DataFrame(participant_records, columns=PARTICIPANT_COLUMNS))
    periode = infer_periode_seleksi(path, participants)
    audit = {
        "n_formasi": int(len(formations)),
        "n_peserta": int(len(participants)),
        "n_peserta_tahun_non2024": int(
            ((participants["tahun_skd"].notna()) & (participants["tahun_skd"] != periode)).sum()
        ),
        "n_formasi_censored": int((formations["lolos_pg_jml"] <= 3 * formations["kuota_formasi"]).sum()),
    }
    return formations, participants, audit


def connect_skd_db(db_path: Path) -> duckdb.DuckDBPyConnection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    connection = duckdb.connect(str(db_path))
    connection.execute("SET TimeZone='Asia/Jakarta'")
    connection.execute(SKD_DB_SCHEMA_SQL)
    connection.execute(
        "ALTER TABLE skd_source_file ADD COLUMN IF NOT EXISTS periode_seleksi BIGINT DEFAULT 2024"
    )
    return connection


def _db_value(value: Any) -> Any:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value.item() if hasattr(value, "item") else value


def _insert_frame(
    connection: duckdb.DuckDBPyConnection, table: str, columns: list[str], frame: pd.DataFrame
) -> None:
    placeholders = ",".join("?" for _ in columns)
    sql = f"INSERT INTO {table} ({', '.join(columns)}) VALUES ({placeholders})"
    rows = [tuple(_db_value(value) for value in row) for row in frame[columns].itertuples(index=False, name=None)]
    connection.executemany(sql, rows)


def _stored_result(connection: duckdb.DuckDBPyConnection, digest: str, file_name: str) -> dict[str, Any]:
    row = connection.execute(
        """
        SELECT periode_seleksi, n_formasi, n_peserta, n_peserta_tahun_non2024, n_formasi_censored
        FROM skd_source_file WHERE file_sha256 = ?
        """,
        [digest],
    ).fetchone()
    counts = {
        "periode_seleksi": row[0],
        "n_formasi": row[1],
        "n_peserta": row[2],
        "n_peserta_tahun_non2024": row[3],
        "n_formasi_censored": row[4],
    }
    return {"file_name": file_name, "file_sha256": digest, "status": "skipped", **counts}


def ingest_workbook(connection: duckdb.DuckDBPyConnection, path: Path) -> dict[str, Any]:
    """Ingest one workbook idempotently; a known content hash is skipped."""
    digest = sha256_file(path)
    existing = connection.execute(
        "SELECT file_sha256 FROM skd_source_file WHERE file_sha256 = ?", [digest]
    ).fetchone()
    if existing:
        return _stored_result(connection, digest, path.name)

    formations, participants, audit = read_workbook(path)
    periode = infer_periode_seleksi(path, participants)
    connection.execute("BEGIN TRANSACTION")
    try:
        connection.execute(
            """
            INSERT INTO skd_source_file
                (file_sha256, file_name, periode_seleksi, n_formasi, n_peserta,
                 n_peserta_tahun_non2024, n_formasi_censored)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [digest, path.name, periode, audit["n_formasi"], audit["n_peserta"],
             audit["n_peserta_tahun_non2024"], audit["n_formasi_censored"]],
        )
        formation_rows = formations.assign(file_sha256=digest)
        _insert_frame(connection, "skd_hist_formasi", ["file_sha256", *FORMATION_COLUMNS], formation_rows)
        participant_rows = participants.assign(file_sha256=digest, peserta_seq=range(1, len(participants) + 1))
        _insert_frame(
            connection,
            "skd_hist_peserta_anon",
            ["file_sha256", "peserta_seq", *PARTICIPANT_COLUMNS],
            participant_rows,
        )
        connection.execute("COMMIT")
    except Exception:
        connection.execute("ROLLBACK")
        raise
    return {"file_name": path.name, "file_sha256": digest, "periode_seleksi": periode, "status": "ingested", **audit}


def ingest_directory(connection: duckdb.DuckDBPyConnection, input_dir: Path) -> list[dict[str, Any]]:
    """Ingest every ``Hasil_SKD*.xlsx`` workbook in a directory.

    Other spreadsheets in the same directory (e.g. ``Hasil_SKB_*``) are
    ignored so a shared raw folder can be pointed at directly.
    """
    if not input_dir.is_dir():
        raise ValueError(f"input directory not found: {input_dir}")
    workbooks = sorted(
        p
        for p in input_dir.iterdir()
        if p.is_file() and p.suffix.casefold() == ".xlsx" and p.name.casefold().startswith("hasil_skd")
    )
    return [ingest_workbook(connection, path) for path in workbooks]


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest SKD 2024 workbooks (zero-PII) into DuckDB")
    parser.add_argument("--input-dir", type=Path, required=True, help="directory containing Hasil_SKD_*.xlsx workbooks")
    parser.add_argument("--db", type=Path, default=DEFAULT_SKD_DB)
    args = parser.parse_args()

    connection = connect_skd_db(args.db)
    try:
        results = ingest_directory(connection, args.input_dir)
    finally:
        connection.close()
    print(json.dumps({"db": str(args.db), "files": results}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
