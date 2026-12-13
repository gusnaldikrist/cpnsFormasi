from __future__ import annotations

from cpns_measure.parse_result_pdf import parse_text

SAMPLE = """
HASIL SELEKSI ADMINISTRASI
Instansi: Instansi A
Jabatan: Analis
Kode Jabatan: JP1
Lokasi: Jakarta
Jenis Formasi: UMUM
Pendidikan: S-1
1. 123456789012345678 MS
2. 123456789012345679 TMS
123456789012345680 MS

Instansi: Instansi B
Jabatan: Pranata
Kode Jabatan: JP2
Lokasi: Bandung
Jenis Formasi: UMUM
Pendidikan: S-1
123456789012345681 MS
"""


def test_parse_groups_and_status() -> None:
    rows = parse_text(SAMPLE)
    assert len(rows) == 4
    assert rows[0]["status"] == "MS"
    assert rows[1]["status"] == "TMS"
    assert "instansi a" in rows[0]["formation_key"]
    assert "instansi b" in rows[3]["formation_key"]


def test_duplicate_numbers_are_dropped() -> None:
    rows = parse_text(SAMPLE.replace("123456789012345680 MS", "123456789012345678 MS"))
    numbers = [row["nomor_peserta"] for row in rows]
    assert len(numbers) == len(set(numbers))
