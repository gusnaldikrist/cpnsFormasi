"""Pandera contracts for the fact tables."""

from __future__ import annotations

import pandera.pandas as pa
from pandera.pandas import Check, Column, DataFrameSchema

formation_schema = DataFrameSchema(
    {
        "snapshot_id": Column(str, Check.str_length(min_value=8)),
        "formation_key": Column(str, Check.str_length(min_value=8)),
        "instansi": Column(str, Check.str_length(min_value=2)),
        "jabatan_kode": Column(str, Check.str_length(min_value=1)),
        "lokasi_formasi": Column(str),
        "jenis_formasi": Column(str, Check.str_length(min_value=2)),
        "nama_pendidikan": Column(str),
        "jumlah": Column("int64", Check.ge(0)),
        "captured_at": Column("datetime64[ns, UTC]"),
        "source_url": Column(str, Check.str_startswith("http")),
        "sha256_raw": Column(str, Check.str_matches(r"^[0-9a-f]{64}$")),
        "method": Column(str, Check.isin(["httpx-get", "playwright", "har", "manual"])),
    },
    coerce=True,
    strict=False,
)

aggregate_schema = DataFrameSchema(
    {
        "snapshot_id": Column(str),
        "as_of_wib": Column("datetime64[ns, UTC]"),
        "level": Column(str, Check.isin(["nasional", "instansi", "formasi"])),
        "metric": Column(str, Check.isin(["pemilih_formasi", "submit", "ms", "hadir_skd"])),
        "value": Column("int64", Check.ge(0)),
        "sha256_raw": Column(str, Check.str_matches(r"^[0-9a-f]{64}$")),
        "source_url": Column(str, Check.str_startswith("http")),
    },
    coerce=True,
    strict=False,
)

estimate_schema = DataFrameSchema(
    {
        "formation_key": Column(str),
        "point": Column(float, Check.ge(0)),
        "ci_low": Column(float, Check.ge(0)),
        "ci_high": Column(float, Check.ge(0)),
        "method": Column(str, Check.isin(["direct", "reconstructed", "chapman", "bounds", "hierarchical", "allocation"])),
    },
    checks=[
        pa.Check(lambda frame: (frame["ci_low"] <= frame["point"]).all(), error="ci_low > point"),
        pa.Check(lambda frame: (frame["point"] <= frame["ci_high"]).all(), error="point > ci_high"),
    ],
    coerce=True,
    strict=False,
)
