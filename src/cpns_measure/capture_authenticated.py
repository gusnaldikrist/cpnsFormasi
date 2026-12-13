"""Capture a formation page from an authenticated session, if the browser gets counts.

Store DOM, screenshot, and API responses. Never store cookies in the repo.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

from .config import RAW_DIR, append_jsonl, iso_wib, sha256_bytes, utc_stamp, write_atomic

APPLICANT_HINTS = ("pelamar", "pendaftar", "peminat")


def has_applicant_key(value: object) -> bool:
    if isinstance(value, dict):
        return any(
            any(hint in str(key).lower() for hint in APPLICANT_HINTS) or has_applicant_key(item)
            for key, item in value.items()
        )
    if isinstance(value, list):
        return any(has_applicant_key(item) for item in value)
    return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--storage-state", type=Path, required=True)
    parser.add_argument("--url", required=True)
    parser.add_argument("--out", type=Path, default=RAW_DIR / "session")
    parser.add_argument("--wait-ms", type=int, default=8000)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    manifest = args.out / "manifest.jsonl"
    captured = iso_wib()
    found_applicant = False
    saved = 0

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        context = browser.new_context(storage_state=str(args.storage_state), viewport={"width": 1440, "height": 1000})
        page = context.new_page()

        def on_response(response) -> None:
            nonlocal found_applicant, saved
            url = response.url
            if "api-" not in url and "/api/" not in url:
                return
            try:
                content_type = response.headers.get("content-type", "")
                if "json" not in content_type:
                    return
                body = response.body()
            except Exception:
                return
            digest = sha256_bytes(body)
            path = args.out / f"{utc_stamp()}_{saved:04d}_{digest[:8]}.json"
            write_atomic(path, body)
            append_jsonl(
                manifest,
                {
                    "captured_at": captured,
                    "url": url,
                    "status": response.status,
                    "content_type": content_type,
                    "path": str(path),
                    "sha256": digest,
                },
            )
            saved += 1
            try:
                found_applicant = found_applicant or has_applicant_key(response.json())
            except Exception:
                pass

        page.on("response", on_response)
        page.goto(args.url, wait_until="networkidle", timeout=120_000)
        page.wait_for_timeout(args.wait_ms)
        html = page.content()
        html_path = args.out / f"{utc_stamp()}_dom.html"
        write_atomic(html_path, html.encode("utf-8"))
        page.screenshot(path=str(args.out / f"{utc_stamp()}_screen.png"), full_page=True)

        meta = {
            "captured_at": captured,
            "url": args.url,
            "final_url": page.url,
            "title": page.title(),
            "applicant_count_available": found_applicant,
            "note": None if found_applicant else "tidak tersedia lewat jalur ini",
            "dom_path": str(html_path),
            "responses_saved": saved,
        }
        (args.out / "capture_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        context.close()
        browser.close()

    print(json.dumps(meta, ensure_ascii=False))


if __name__ == "__main__":
    main()
