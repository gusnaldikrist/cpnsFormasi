"""Extract participant numbers and their formation headers from result PDFs.

Names are discarded; output is one row per participant number.
Use `pdftotext -layout` first, OCR only when there is no text layer.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

from .config import formation_key

PARSER_VERSION = "result-pdf/1.0.0"
NUMBER = re.compile(r"(?<![\d.])(\d{6,20})(?![\d.])")
STATUS = re.compile(r"\b(MS|TMS|HADIR|TIDAK HADIR|L|TL)\b", re.IGNORECASE)
HEADERS = {
    "instansi": re.compile(r"^\s*Instansi\s*[:\-]\s*(.+)$", re.IGNORECASE),
    "jabatan": re.compile(r"^\s*(?:Jabatan|Nama Jabatan)\s*[:\-]\s*(.+)$", re.IGNORECASE),
    "jabatan_kode": re.compile(r"^\s*Kode\s*Jabatan\s*[:\-]\s*(\S+)$", re.IGNORECASE),
    "lokasi": re.compile(r"^\s*(?:Lokasi|Unit Kerja|Lokasi Formasi)\s*[:\-]\s*(.+)$", re.IGNORECASE),
    "jenis": re.compile(r"^\s*Jenis\s*Formasi\s*[:\-]\s*(.+)$", re.IGNORECASE),
    "pendidikan": re.compile(r"^\s*(?:Pendidikan|Kualifikasi Pendidikan)\s*[:\-]\s*(.+)$", re.IGNORECASE),
}


@dataclass
class HeaderState:
    values: dict[str, str] = field(default_factory=dict)

    def update(self, line: str) -> bool:
        for name, pattern in HEADERS.items():
            match = pattern.match(line)
            if match:
                self.values[name] = re.sub(r"\s+", " ", match.group(1)).strip()
                return True
        return False

    def key(self) -> str:
        return formation_key(
            self.values.get("instansi", ""),
            self.values.get("jabatan_kode", self.values.get("jabatan", "")),
            self.values.get("lokasi", ""),
            self.values.get("jenis", ""),
            self.values.get("pendidikan", ""),
        )

    def complete(self) -> bool:
        return bool(self.values.get("instansi") and self.values.get("jabatan"))


def parse_text(text: str) -> list[dict]:
    state = HeaderState()
    rows: list[dict] = []
    page = 1
    seen: set[str] = set()
    for raw_line in text.splitlines():
        if "\f" in raw_line:
            page += raw_line.count("\f")
            raw_line = raw_line.replace("\f", "")
        line = raw_line.strip()
        if not line:
            continue
        if state.update(line):
            continue
        numbers = NUMBER.findall(line)
        if not numbers or not state.complete():
            continue
        status_match = STATUS.search(line)
        status = status_match.group(1).upper() if status_match else None
        key = state.key()
        for number in numbers:
            if number in seen:
                continue
            seen.add(number)
            rows.append(
                {
                    "formation_key": key,
                    "nomor_peserta": number,
                    "status": status,
                    "page": page,
                    "parser_version": PARSER_VERSION,
                }
            )
    return rows


def extract_pdf(path: Path) -> str:
    import pdfplumber

    pages: list[str] = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            pages.append(page.extract_text() or "")
    return "\n\f\n".join(pages)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", type=Path)
    parser.add_argument("--stdin", action="store_true")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--ocr", action="store_true", help="tandai sumber sebagai OCR")
    args = parser.parse_args()

    if args.stdin:
        text = sys.stdin.read()
    elif args.pdf:
        text = extract_pdf(args.pdf)
    else:
        raise SystemExit("pilih --stdin atau --pdf")

    rows = parse_text(text)
    if not rows:
        raise SystemExit("tidak ada nomor peserta terparse; periksa layout/OCR")

    writer = csv.DictWriter(
        sys.stdout if not args.out else args.out.open("w", newline="", encoding="utf-8"),
        fieldnames=["formation_key", "nomor_peserta", "status", "page", "parser_version"],
    )
    writer.writeheader()
    writer.writerows(rows)
    print(f"\n{len(rows)} baris; ocr={args.ocr}", file=sys.stderr)


if __name__ == "__main__":
    main()
