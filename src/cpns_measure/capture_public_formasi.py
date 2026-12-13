"""Capture public SSCASN formation data without authentication.

The endpoint contract is evidenced by the public bundle
`/_astro/DaftarFormasi.C-AU4ZtS.js`: /portal/api/spf/{event_id}.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

from .config import (
    DEFAULT_UA,
    EVENT_URL,
    PUBLIC_REFERER,
    RAW_DIR,
    SPF_URL,
    append_jsonl,
    iso_wib,
    sha256_bytes,
    utc_stamp,
    write_atomic,
)

REQUIRED_FIELDS = {"id", "instansi", "jenis_formasi", "jabatan_kode", "nama_jabatan", "jumlah"}


def fetch(client: httpx.Client, url: str, *, attempts: int = 5) -> httpx.Response:
    delay = 5.0
    last: httpx.Response | None = None
    for attempt in range(1, attempts + 1):
        response = client.get(url, headers={"Referer": PUBLIC_REFERER})
        last = response
        if response.status_code == 200:
            return response
        if response.status_code in {403, 429} or response.status_code >= 500:
            retry_after = response.headers.get("Retry-After")
            wait = float(retry_after) if retry_after and retry_after.isdigit() else delay
            print(
                f"[{attempt}/{attempts}] HTTP {response.status_code}; tunggu {wait:.0f}s",
                file=sys.stderr,
            )
            time.sleep(wait)
            delay = min(delay * 2, 120)
            continue
        return response
    assert last is not None
    return last


def validate_spf(payload: object) -> list[dict]:
    if not isinstance(payload, dict) or payload.get("error") is not False:
        raise ValueError("respons bukan envelope sukses")
    data = payload.get("data")
    if not isinstance(data, list) or not data:
        raise ValueError("data kosong/bukan list")
    missing = REQUIRED_FIELDS - set(data[0])
    if missing:
        raise ValueError(f"field wajib hilang: {sorted(missing)}")
    return data


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--event-id", required=True)
    parser.add_argument("--out", type=Path, default=RAW_DIR / "spf")
    parser.add_argument("--user-agent", default=DEFAULT_UA)
    parser.add_argument("--timeout", type=float, default=120.0)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    manifest = args.out / "manifest.jsonl"
    captured_at = iso_wib()

    with httpx.Client(
        timeout=httpx.Timeout(args.timeout, connect=30.0),
        follow_redirects=True,
        headers={"User-Agent": args.user_agent, "Accept": "application/json"},
    ) as client:
        events_response = fetch(client, EVENT_URL)
        events_body = events_response.content
        events_path = args.out / f"{utc_stamp()}_{sha256_bytes(events_body)[:8]}_events.json"
        write_atomic(events_path, events_body)
        append_jsonl(
            manifest,
            {
                "captured_at": captured_at,
                "url": EVENT_URL,
                "path": str(events_path),
                "sha256": sha256_bytes(events_body),
                "http_status": events_response.status_code,
                "content_type": events_response.headers.get("content-type"),
            },
        )
        if events_response.status_code != 200:
            raise SystemExit(f"event endpoint HTTP {events_response.status_code}")

        events = events_response.json()
        event_ids = {row["event_id"] for row in events.get("data", [])}
        if args.event_id not in event_ids:
            raise SystemExit(f"event_id tidak ditemukan; tersedia: {sorted(event_ids)}")

        url = f"{SPF_URL}/{args.event_id}"
        response = fetch(client, url)
        body = response.content
        digest = sha256_bytes(body)
        suffix = "json" if "json" in (response.headers.get("content-type") or "") else "bin"
        path = args.out / f"{utc_stamp()}_{digest[:8]}_spf_{args.event_id}.{suffix}"
        write_atomic(path, body)
        append_jsonl(
            manifest,
            {
                "captured_at": captured_at,
                "url": url,
                "path": str(path),
                "sha256": digest,
                "http_status": response.status_code,
                "content_type": response.headers.get("content-type"),
                "event_id": args.event_id,
            },
        )

    if response.status_code != 200:
        raise SystemExit(f"spf endpoint HTTP {response.status_code}: {body[:200]!r}")

    data = validate_spf(response.json())
    print(
        json.dumps(
            {
                "event_id": args.event_id,
                "rows": len(data),
                "instansi": len({row["instansi"] for row in data}),
                "sha256": digest,
                "captured_at": captured_at,
                "path": str(path),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
