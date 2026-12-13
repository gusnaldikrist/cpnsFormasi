"""Shared paths, hashing, time, and canonicalization helpers."""

from __future__ import annotations

import hashlib
import json
import re
import uuid
from datetime import datetime, timezone, timedelta
from pathlib import Path

WIB = timezone(timedelta(hours=7))
REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = REPO_ROOT / "data" / "raw"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
REFERENCE_DIR = REPO_ROOT / "data" / "reference"
ESTIMATE_DIR = REPO_ROOT / "data" / "estimates"
ARTIFACT_DIR = REPO_ROOT / "artifacts"

API_BASE = "https://api-rekrutmen.bkn.go.id"
EVENT_URL = f"{API_BASE}/portal/api/event"
SPF_URL = f"{API_BASE}/portal/api/spf"
PUBLIC_REFERER = "https://sscasn.bkn.go.id/daftar-formasi"
DEFAULT_UA = "cpnsFormasi-research/0.1 (+https://sscasn.bkn.go.id; contact: you@example.org)"


def now_wib() -> datetime:
    return datetime.now(tz=WIB)


def iso_wib(value: datetime | None = None) -> str:
    return (value or now_wib()).astimezone(WIB).isoformat(timespec="seconds")


def utc_stamp(value: datetime | None = None) -> str:
    return (value or datetime.now(tz=timezone.utc)).astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:16]}"


def canonical_text(value: str) -> str:
    return re.sub(r"\s+", " ", (value or "").strip()).casefold()


def formation_key(
    instansi: str,
    jabatan_kode: str,
    lokasi_formasi: str,
    jenis_formasi: str,
    nama_pendidikan: str,
) -> str:
    """Stable human-readable key; not an official identifier."""
    parts = [
        canonical_text(instansi),
        canonical_text(jabatan_kode),
        canonical_text(lokasi_formasi),
        canonical_text(jenis_formasi),
        canonical_text(nama_pendidikan),
    ]
    return "|".join(parts)


def write_atomic(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_bytes(payload)
    tmp.replace(path)


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]
