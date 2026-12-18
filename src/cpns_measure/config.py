"""Shared paths, hashing, time, and canonicalization helpers."""

from __future__ import annotations

import csv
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

EXPECTED_QUOTA = 142_954
EARLY_OFFICIAL_POINTS: tuple[tuple[str, int], ...] = (
    ("2026-11-30T12:43:00+07:00", 217_300),
    ("2026-12-01T09:49:00+07:00", 297_061),
)
FALLBACK_LATEST_OFFICIAL: dict[str, object] = {
    "as_of_wib": "2026-12-18T09:00:00+07:00",
    "expected_rows": 23,
    "total_pemilih": 2_190_524,
    "total_submit": 1_329_711,
}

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


def load_official_snapshot_series(reference_dir: Path | None = None) -> list[dict[str, object]]:
    """Read official per-instance CSV snapshots ordered chronologically."""
    directory = reference_dir or REFERENCE_DIR
    if not directory.exists():
        return []
    series: list[dict[str, object]] = []
    for path in sorted(directory.glob("official_instance_*.csv")):
        with path.open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        if not rows:
            continue
        series.append(
            {
                "csv_path": path,
                "as_of_wib": rows[0]["as_of_wib"],
                "expected_rows": len(rows),
                "total_pemilih": sum(int(row["pemilih_formasi"]) for row in rows),
                "total_submit": sum(int(row["submit"]) for row in rows),
            }
        )
    series.sort(key=lambda item: str(item["as_of_wib"]))
    return series


def latest_official_snapshot(reference_dir: Path | None = None) -> dict[str, object]:
    """Return metadata & totals for the latest official BKN snapshot."""
    series = load_official_snapshot_series(reference_dir)
    if series:
        return series[-1]
    return dict(FALLBACK_LATEST_OFFICIAL)


def official_growth_points(reference_dir: Path | None = None) -> list[tuple[str, int]]:
    """Combine early national totals with CSV-backed official snapshots."""
    series = load_official_snapshot_series(reference_dir)
    if not series:
        return [
            *EARLY_OFFICIAL_POINTS,
            (str(FALLBACK_LATEST_OFFICIAL["as_of_wib"]), int(FALLBACK_LATEST_OFFICIAL["total_pemilih"])),
        ]
    return [
        *EARLY_OFFICIAL_POINTS,
        *((str(item["as_of_wib"]), int(item["total_pemilih"])) for item in series),
    ]
