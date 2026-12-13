"""Extract the official per-instance aggregate released 2026-12-04 11:00 WIB.

The release is an Instagram infographic by @bkngoidofficial, reproduced
verbatim by Kompas TV. We store the reproduction as T1 and keep the URL.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
from pathlib import Path

from bs4 import BeautifulSoup

from .config import REFERENCE_DIR

AS_OF = "2026-12-04T11:00:00+07:00"
TOTAL_PEMILIH = 570_546
TOTAL_SUBMIT = 191_426
PATTERN = re.compile(r"^(.+?):\s*([\d.]+)\s*pelamar,\s*([\d.]+)\s*submit$")
ALIASES = {
    "Kementerian Kependudukan dan Pembangunan Keluarga/BKKBN": (
        "Kementerian Kependudukan Dan Pembangunan Keluarga/Badan Kependudukan Dan Keluarga Berencana Nasional"
    ),
}


def clean_number(value: str) -> int:
    return int(value.replace(".", ""))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--html", type=Path, required=True)
    parser.add_argument("--source-url", required=True)
    parser.add_argument("--out", type=Path, default=REFERENCE_DIR / "official_instance_2026-12-04.csv")
    args = parser.parse_args()

    raw = args.html.read_bytes()
    soup = BeautifulSoup(raw, "html.parser")
    rows: dict[str, tuple[int, int]] = {}
    for item in soup.find_all("li"):
        text = " ".join(item.get_text(" ", strip=True).split())
        match = PATTERN.match(text)
        if not match:
            continue
        name = ALIASES.get(match.group(1).strip(), match.group(1).strip())
        if len(name) < 5:
            continue
        rows.setdefault(name, (clean_number(match.group(2)), clean_number(match.group(3))))

    total_p = sum(value[0] for value in rows.values())
    total_s = sum(value[1] for value in rows.values())
    if total_p != TOTAL_PEMILIH or total_s != TOTAL_SUBMIT:
        raise SystemExit(
            f"total tidak cocok: {total_p}/{total_s}, expected {TOTAL_PEMILIH}/{TOTAL_SUBMIT}, rows={len(rows)}"
        )
    if len(rows) != 22:
        raise SystemExit(f"jumlah instansi {len(rows)} != 22; regex perlu diperiksa")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["as_of_wib", "instansi", "pemilih_formasi", "submit", "source_url", "sha256_raw", "method"]
        )
        digest = hashlib.sha256(raw).hexdigest()
        for name, (pemilih, submit) in rows.items():
            writer.writerow([AS_OF, name, pemilih, submit, args.source_url, digest, "regex-li"])
    print(f"{len(rows)} baris -> {args.out}")


if __name__ == "__main__":
    main()
