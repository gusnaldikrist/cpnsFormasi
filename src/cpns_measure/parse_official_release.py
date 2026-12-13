"""Extract official per-instance applicant aggregates from news reproductions.

Releases are Instagram infographics by @bkngoidofficial reproduced by
news outlets (Kompas TV 2026-12-04, Detik 2026-12-08, ...). We store the
reproduction as the source snapshot and keep the URL.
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
PATTERN_LI_LABELED = re.compile(
    r"^(.+?)\s+Pelamar:\s*([\d.]+)\s*orang\s+Submit:\s*([\d.]+)\s*orang$"
)
PATTERN_NUMBERED = re.compile(
    r"\b\d{1,2}\.\s+(.+?)\s+Pelamar:\s*([\d.]+)\s*orang\s+Submit:\s*([\d.]+)\s*orang"
)
ALIASES = {
    "Kementerian Kependudukan dan Pembangunan Keluarga/BKKBN": (
        "Kementerian Kependudukan Dan Pembangunan Keluarga/Badan Kependudukan Dan Keluarga Berencana Nasional"
    ),
    "Badan Pusat Statistik (BPS)": "Badan Pusat Statistik",
    "Badan Pengawasan Keuangan dan Pembangunan (BPKP)": "Badan Pengawasan Keuangan dan Pembangunan",
    "Badan Pemeriksa Keuangan (BPK)": "Badan Pemeriksa Keuangan",
    "Kementerian Kelautan dan Perikanan (KKP)": "Kementerian Kelautan dan Perikanan",
    "Kementerian Pendidikan Tinggi, Sains dan Teknologi": (
        "Kementerian Pendidikan Tinggi, Sains, dan Teknologi"
    ),
    "Kejaksaan RI": "Kejaksaan Republik Indonesia",
}


def clean_number(value: str) -> int:
    return int(value.replace(".", ""))


def parse_release_rows(raw: bytes) -> dict[str, tuple[int, int]]:
    """Extract {instansi: (pemilih, submit)} from a release reproduction HTML."""
    soup = BeautifulSoup(raw, "html.parser")
    rows: dict[str, tuple[int, int]] = {}

    def record(name: str, pemilih: str, submit: str) -> None:
        canonical = ALIASES.get(name.strip(), name.strip())
        if len(canonical) >= 5:
            rows.setdefault(canonical, (clean_number(pemilih), clean_number(submit)))

    for item in soup.find_all("li"):
        text = " ".join(item.get_text(" ", strip=True).split())
        match = PATTERN.match(text) or PATTERN_LI_LABELED.match(text)
        if match:
            record(match.group(1), match.group(2), match.group(3))
    if not rows:
        text = " ".join(soup.get_text(" ", strip=True).split())
        for match in PATTERN_NUMBERED.finditer(text):
            record(match.group(1), match.group(2), match.group(3))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--html", type=Path, required=True)
    parser.add_argument("--source-url", required=True)
    parser.add_argument("--out", type=Path, default=REFERENCE_DIR / "official_instance_2026-12-04.csv")
    parser.add_argument("--as-of", default=AS_OF)
    parser.add_argument("--total-pemilih", type=int, default=TOTAL_PEMILIH)
    parser.add_argument("--total-submit", type=int, default=TOTAL_SUBMIT)
    parser.add_argument("--expected-rows", type=int, default=22)
    args = parser.parse_args()

    raw = args.html.read_bytes()
    rows = parse_release_rows(raw)

    total_p = sum(value[0] for value in rows.values())
    total_s = sum(value[1] for value in rows.values())
    if total_p != args.total_pemilih or total_s != args.total_submit:
        raise SystemExit(
            f"total tidak cocok: {total_p}/{total_s}, expected {args.total_pemilih}/{args.total_submit}, rows={len(rows)}"
        )
    if len(rows) != args.expected_rows:
        raise SystemExit(f"jumlah instansi {len(rows)} != {args.expected_rows}; regex perlu diperiksa")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["as_of_wib", "instansi", "pemilih_formasi", "submit", "source_url", "sha256_raw", "method"]
        )
        digest = hashlib.sha256(raw).hexdigest()
        for name, (pemilih, submit) in rows.items():
            writer.writerow([args.as_of, name, pemilih, submit, args.source_url, digest, "regex-li"])
    print(f"{len(rows)} baris -> {args.out}")


if __name__ == "__main__":
    main()
