"""Save a Playwright storage state after a manual login (own account only)."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from playwright.sync_api import sync_playwright


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="https://daftar-sscasn.bkn.go.id/login")
    parser.add_argument("--out", type=Path, default=Path(".secrets/storage_state.json"))
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=False)
        context = browser.new_context()
        page = context.new_page()
        page.goto(args.url)
        print("Login manual di browser. Setelah masuk ke dashboard, tekan ENTER di terminal.")
        input()
        context.storage_state(path=str(args.out))
        browser.close()
    print(f"storage state -> {args.out}")
    if shutil.which("git"):
        print("pastikan .secrets/ masuk .gitignore")


if __name__ == "__main__":
    main()
