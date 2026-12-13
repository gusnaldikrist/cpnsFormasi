"""Import a HAR from the user's own authenticated session.

Stores response bodies only; redacts headers that carry credentials.
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
from urllib.parse import urlparse

from .config import RAW_DIR, append_jsonl, iso_wib, sha256_bytes, utc_stamp, write_atomic

WANTED_HOSTS = {"api-rekrutmen.bkn.go.id", "daftar-sscasn.bkn.go.id", "sscasn.bkn.go.id"}
SENSITIVE = {"cookie", "authorization", "set-cookie", "x-csrf-token"}


def response_body(entry: dict) -> bytes | None:
    content = entry.get("response", {}).get("content", {})
    text = content.get("text")
    if text is None:
        return None
    if content.get("encoding") == "base64":
        return base64.b64decode(text)
    return text.encode("utf-8", errors="replace")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--har", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=RAW_DIR / "session")
    args = parser.parse_args()

    har = json.loads(args.har.read_text(encoding="utf-8"))
    entries = har.get("log", {}).get("entries", [])
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = args.out / "manifest.jsonl"
    captured = iso_wib()
    kept = 0

    for index, entry in enumerate(entries):
        request = entry.get("request", {})
        url = request.get("url", "")
        host = urlparse(url).hostname or ""
        if host not in WANTED_HOSTS:
            continue
        body = response_body(entry)
        if body is None:
            continue
        digest = sha256_bytes(body)
        content_type = entry.get("response", {}).get("content", {}).get("mimeType", "application/octet-stream")
        suffix = "json" if "json" in content_type else "html" if "html" in content_type else "bin"
        path = args.out / f"{utc_stamp()}_{index:04d}_{digest[:8]}.{suffix}"
        write_atomic(path, body)
        redacted = {
            key: ("<redacted>" if key.lower() in SENSITIVE else value)
            for key, value in request.get("headers", [])
        }
        append_jsonl(
            manifest,
            {
                "captured_at": captured,
                "url": url,
                "method": request.get("method"),
                "status": entry.get("response", {}).get("status"),
                "content_type": content_type,
                "path": str(path),
                "sha256": digest,
                "request_headers": redacted,
            },
        )
        kept += 1

    print(json.dumps({"entries": len(entries), "saved": kept, "out": str(args.out)}))


if __name__ == "__main__":
    main()
