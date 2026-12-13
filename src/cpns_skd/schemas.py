"""Pandera contracts for anonymized historical SKD frames.

Frames passed here must already have PII columns dropped (see ingest.py);
schemas therefore never see participant names or exam numbers.
"""

from __future__ import annotations

import pandas as pd
import pandera.pandas as pa
from pandera.errors import SchemaError, SchemaErrors
from pandera.pandas import Check, Column, DataFrameSchema

FORMATION_COLUMNS = [
    "formasi_id",
    "kode_instansi",
    "instansi",
    "kode_jabatan",
    "jabatan_formasi",
    "kode_lokasi",
    "lokasi_formasi",
    "kota_kab_formasi",
    "kode_jenis_formasi",
    "jenis_formasi",
    "jenjang_pendidikan",
    "pendidikan_syarat",
    "kuota_formasi",
    "jml_peserta",
    "hadir",
    "tidak_hadir",
    "skd_2023",
    "skd_2024",
    "lolos_pg_jml",
    "lolos_pg_pct",
    "peserta_skb_jml",
    "peserta_skb_pct",
    "nilai_max_all",
    "nilai_min_all",
    "nilai_max_pg",
    "nilai_min_pg",
]

REQUIRED_FORMATION_COLUMNS = [
    "formasi_id",
    "instansi",
    "jabatan_formasi",
    "jenis_formasi",
    "jenjang_pendidikan",
    "kuota_formasi",
    "jml_peserta",
    "hadir",
    "tidak_hadir",
    "skd_2023",
    "skd_2024",
    "lolos_pg_jml",
    "peserta_skb_jml",
]

FORMATION_COUNT_COLUMNS = [
    "kuota_formasi",
    "jml_peserta",
    "hadir",
    "tidak_hadir",
    "skd_2023",
    "skd_2024",
    "lolos_pg_jml",
    "peserta_skb_jml",
]

PARTICIPANT_COLUMNS = [
    "formasi_id",
    "jabatan_formasi",
    "lokasi_formasi",
    "jenis_formasi",
    "pendidikan_peserta",
    "tahun_skd",
    "twk",
    "tiu",
    "tkp",
    "total",
    "keterangan",
]

REQUIRED_PARTICIPANT_COLUMNS = [
    "formasi_id",
    "jenis_formasi",
    "tahun_skd",
    "twk",
    "tiu",
    "tkp",
    "total",
]

SCORE_COLUMNS = ["twk", "tiu", "tkp", "total"]


def _text_column(required: bool = True) -> Column:
    # Optional text is stored as "" (never literal "None"); only required
    # text must be non-empty.
    if required:
        return Column(str, Check.str_length(min_value=1))
    return Column(str)


def _count_column() -> Column:
    return Column("int64", Check.ge(0))


def _score_column() -> Column:
    # Absent participants (keterangan TH) legitimately have no scores.
    return Column(float, [Check.ge(0), Check.le(550)], nullable=True)


formation_schema = DataFrameSchema(
    {
        "formasi_id": _text_column(),
        "kode_instansi": _text_column(required=False),
        "instansi": _text_column(),
        "kode_jabatan": _text_column(required=False),
        "jabatan_formasi": _text_column(),
        "kode_lokasi": _text_column(required=False),
        "lokasi_formasi": _text_column(required=False),
        "kota_kab_formasi": _text_column(required=False),
        "kode_jenis_formasi": _text_column(required=False),
        "jenis_formasi": _text_column(),
        "jenjang_pendidikan": _text_column(),
        "pendidikan_syarat": _text_column(required=False),
        "kuota_formasi": _count_column(),
        "jml_peserta": _count_column(),
        "hadir": _count_column(),
        "tidak_hadir": _count_column(),
        "skd_2023": _count_column(),
        "skd_2024": _count_column(),
        "lolos_pg_jml": _count_column(),
        "lolos_pg_pct": Column(float, Check.ge(0), nullable=True),
        "peserta_skb_jml": _count_column(),
        "peserta_skb_pct": Column(float, Check.ge(0), nullable=True),
        "nilai_max_all": _score_column(),
        "nilai_min_all": _score_column(),
        "nilai_max_pg": _score_column(),
        "nilai_min_pg": _score_column(),
    },
    coerce=True,
    strict=False,
)

participant_schema = DataFrameSchema(
    {
        "formasi_id": _text_column(),
        "jabatan_formasi": _text_column(required=False),
        "lokasi_formasi": _text_column(required=False),
        "jenis_formasi": _text_column(),
        "pendidikan_peserta": _text_column(required=False),
        "tahun_skd": Column("Int64", nullable=True),
        "twk": _score_column(),
        "tiu": _score_column(),
        "tkp": _score_column(),
        "total": _score_column(),
        "keterangan": _text_column(required=False),
    },
    coerce=True,
    strict=False,
)


def validate_formations(frame: pd.DataFrame) -> pd.DataFrame:
    missing = [name for name in REQUIRED_FORMATION_COLUMNS if name not in frame.columns]
    if missing:
        raise ValueError(f"missing required formation columns: {missing}")
    if frame["formasi_id"].duplicated().any():
        raise ValueError("duplicate formasi_id in Rekap_Formasi")
    try:
        return formation_schema.validate(frame, lazy=True)
    except (SchemaError, SchemaErrors) as error:
        raise ValueError(f"invalid Rekap_Formasi: {error}") from error


def validate_participants(frame: pd.DataFrame) -> pd.DataFrame:
    missing = [name for name in REQUIRED_PARTICIPANT_COLUMNS if name not in frame.columns]
    if missing:
        raise ValueError(f"missing required participant columns: {missing}")
    try:
        return participant_schema.validate(frame, lazy=True)
    except (SchemaError, SchemaErrors) as error:
        raise ValueError(f"invalid Data_Peserta: {error}") from error
