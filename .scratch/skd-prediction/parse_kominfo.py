"""Bersihkan MD hasil SKD Kominfo 2024 (pdftotext -layout) agar terbaca skill bkn-skd-to-xlsx.

Skill mengharapkan header rekap ala Markdown-table / teks datar yang menempel
(`JF0000334-ANALIS ...`, `30180019-LOKASI ...`, `1-UMUM 4 Pendidikan ...`),
sementara layout pdftotext memberi spasi lebar + wrap. Parser header memakai
state machine parse_kemnaker.py (terbukti untuk format SSCASN yang sama);
baris peserta asli dibiarkan utuh agar parser blob skill yang menangani.
Output: MD bersih -> input extract_skd_bkn.py.
"""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "parse_kemnaker", Path(__file__).with_name("parse_kemnaker.py")
)
assert spec and spec.loader
pk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pk)

RE_REKAP_SPLIT = re.compile(r"(?=^.*REKAPITULASI HASIL SELEKSI KOMPETENSI DASAR)", re.M)


def metric_line(block: str) -> str:
    for line in block.splitlines():
        s = line.strip().strip("|").replace("|", " ")
        t = s.split()
        if len(t) == 14 and t[0].isdigit() and t[1].isdigit() and "%" in t[7] and "%" in t[9]:
            return line.strip()
    raise ValueError("baris metrik 14 kolom tidak ditemukan")


def clean(in_md: Path, out_md: Path) -> None:
    text = in_md.read_text(encoding="utf-8")
    blocks = pk.parse(in_md)
    orig_blocks = [b for b in RE_REKAP_SPLIT.split(text) if "REKAPITULASI HASIL" in b]
    assert len(blocks) == len(orig_blocks), (len(blocks), len(orig_blocks))

    out: list[str] = []
    for i, ((cur, _ps), orig) in enumerate(zip(blocks, orig_blocks), start=1):
        rf, _rp = pk.build(cur, _ps, f"F{i:03d}")
        met = metric_line(orig)
        hasil = orig[orig.index(met) + len(met):]
        inst_count = cur.get("instansi_count") or 0
        header = (
            f"Instansi : {rf['kode_instansi']}-{rf['instansi']} {inst_count} "
            f"Jabatan Formasi : {rf['kode_jabatan']}-{rf['jabatan_formasi']} "
            f"Lokasi Formasi : {rf['kode_lokasi']}-{rf['lokasi_formasi']} "
            f"Jenis Formasi : {rf['kode_jenis_formasi']}-{rf['jenis_formasi']} "
            f"{rf['kuota_formasi']} {rf['pendidikan_syarat']}"
        )
        out.append(
            "REKAPITULASI HASIL SELEKSI KOMPETENSI DASAR\n"
            f"{header}\n"
            "Kehadiran Jumlah Peserta SKD\n"
            f"{met}\n"
            f"{hasil}"
        )
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(out), encoding="utf-8")
    print(f"{out_md}: {len(blocks)} blok")


if __name__ == "__main__":
    clean(Path(sys.argv[1]), Path(sys.argv[2]))
