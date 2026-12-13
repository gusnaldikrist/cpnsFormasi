from __future__ import annotations

import hashlib

import pandas as pd
import pandera.pandas as pa
import pytest
from pandera.errors import SchemaErrors

from cpns_measure.schemas import aggregate_schema, estimate_schema, formation_schema


def base_formation() -> pd.DataFrame:
    digest = hashlib.sha256(b"x").hexdigest()
    return pd.DataFrame(
        {
            "snapshot_id": ["snap_abcdefgh", "snap_abcdefgh"],
            "formation_key": ["a|b|c|umum|s-1", "a|b|d|umum|s-1"],
            "instansi": ["Instansi A", "Instansi A"],
            "jabatan_kode": ["JP1", "JP2"],
            "lokasi_formasi": ["Lokasi 1", "Lokasi 2"],
            "jenis_formasi": ["UMUM", "UMUM"],
            "nama_pendidikan": ["S-1", "S-1"],
            "jumlah": [2, 3],
            "captured_at": pd.to_datetime(["2026-12-06T00:00:00Z"] * 2, utc=True),
            "source_url": ["https://example.test/a"] * 2,
            "sha256_raw": [digest, digest],
            "method": ["httpx-get", "httpx-get"],
        }
    )


def test_formation_schema_accepts_valid() -> None:
    formation_schema.validate(base_formation())


def test_formation_schema_rejects_negative_quota() -> None:
    frame = base_formation()
    frame.loc[0, "jumlah"] = -1
    with pytest.raises(SchemaErrors):
        formation_schema.validate(frame, lazy=True)


def test_formation_schema_rejects_bad_hash() -> None:
    frame = base_formation()
    frame.loc[0, "sha256_raw"] = "abc"
    with pytest.raises(SchemaErrors):
        formation_schema.validate(frame, lazy=True)


def test_formation_schema_rejects_unknown_method() -> None:
    frame = base_formation()
    frame.loc[0, "method"] = "scrape"
    with pytest.raises(SchemaErrors):
        formation_schema.validate(frame, lazy=True)


def test_aggregate_schema_rejects_negative() -> None:
    frame = pd.DataFrame(
        {
            "snapshot_id": ["s"],
            "as_of_wib": pd.to_datetime(["2026-12-04T04:00:00Z"], utc=True),
            "level": ["instansi"],
            "metric": ["submit"],
            "value": [-5],
            "sha256_raw": [hashlib.sha256(b"x").hexdigest()],
            "source_url": ["https://example.test"],
        }
    )
    with pytest.raises(SchemaErrors):
        aggregate_schema.validate(frame, lazy=True)


def test_estimate_schema_rejects_inverted_interval() -> None:
    frame = pd.DataFrame(
        {
            "formation_key": ["a|b|c|umum|s-1"],
            "point": [2.0],
            "ci_low": [3.0],
            "ci_high": [4.0],
            "method": ["allocation"],
        }
    )
    with pytest.raises(SchemaErrors):
        estimate_schema.validate(frame, lazy=True)
