"""Workbook nilai SKD Pustakawan 2024 dari skd_hist.duckdb (anon, zero-PII).

Satu baris per peserta pada semua formasi Pustakawan periode 2024 di DB
(17 file sumber), digabung metadata formasi. Nama/No Peserta sengaja tidak
ada (kebijakan zero-PII ingest); sumber workbook lengkap ada di vault
Benchmark-SKD-2024/raw. Output: data/skd/Nilai_SKD_Pustakawan_2024.xlsx
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

DB = Path("data/skd/skd_hist.duckdb")
OUT = Path("data/skd/Nilai_SKD_Pustakawan_2024.xlsx")

HEADER_FILL = PatternFill("solid", fgColor="1F4E78")
HEADER_FONT = Font(bold=True, color="FFFFFF")

FORMASI_SQL = """
SELECT f.file_name, fh.file_sha256, fh.formasi_id, fh.instansi, fh.jabatan_formasi,
       fh.lokasi_formasi, fh.jenis_formasi, fh.pendidikan_syarat, fh.kuota_formasi,
       fh.jml_peserta, fh.hadir, fh.tidak_hadir, fh.skd_2023, fh.skd_2024,
       fh.lolos_pg_jml, fh.lolos_pg_pct, fh.peserta_skb_jml, fh.peserta_skb_pct,
       fh.nilai_max_all, fh.nilai_min_all, fh.nilai_max_pg, fh.nilai_min_pg,
       fh.kota_kab_formasi, fh.jenjang_pendidikan
FROM skd_hist_formasi fh
JOIN skd_source_file f USING (file_sha256)
WHERE fh.jabatan_formasi ILIKE '%Pustakawan%' AND f.periode_seleksi = 2024
ORDER BY fh.instansi, fh.lokasi_formasi, fh.jenis_formasi
"""

PESERTA_SQL = """
SELECT p.file_sha256, p.formasi_id, p.peserta_seq, p.pendidikan_peserta,
       p.tahun_skd, p.twk, p.tiu, p.tkp, p.total, p.keterangan
FROM skd_hist_peserta_anon p
JOIN skd_hist_formasi fh
  ON fh.file_sha256 = p.file_sha256 AND fh.formasi_id = p.formasi_id
JOIN skd_source_file f ON f.file_sha256 = p.file_sha256
WHERE fh.jabatan_formasi ILIKE '%Pustakawan%' AND f.periode_seleksi = 2024
ORDER BY p.file_sha256, p.formasi_id, p.peserta_seq
"""


def style_header(ws, ncols: int) -> None:
    for c in range(1, ncols + 1):
        cell = ws.cell(row=1, column=c)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = f"A1:{get_column_letter(ncols)}1"
    ws.row_dimensions[1].height = 32


def widths(ws, spec: list[int]) -> None:
    for i, w in enumerate(spec, 1):
        ws.column_dimensions[get_column_letter(i)].width = w


def main() -> None:
    con = duckdb.connect(str(DB), read_only=True)
    formasi = con.execute(FORMASI_SQL).df()
    peserta = con.execute(PESERTA_SQL).df()
    con.close()

    fkey = {(r.file_sha256, r.formasi_id): r for r in formasi.itertuples(index=False)}
    # Peringkat kompetisi berdasar Total di dalam formasi (null terakhir).
    ranks = {}
    order: dict[tuple, list] = {}
    for row in peserta.itertuples(index=False):
        order.setdefault((row.file_sha256, row.formasi_id), []).append(row)
    for key, rows in order.items():
        scored = sorted(
            (r for r in rows if pd.notna(r.total)), key=lambda r: -r.total
        )
        for r in scored:
            ranks[(key, r.peserta_seq)] = 1 + sum(1 for s in scored if s.total > r.total)
    peserta["peringkat"] = [
        ranks.get(((r.file_sha256, r.formasi_id), r.peserta_seq))
        for r in peserta.itertuples(index=False)
    ]
    peserta["sort_total"] = peserta["total"].fillna(-1)
    peserta = peserta.sort_values(
        ["file_sha256", "formasi_id", "sort_total", "peserta_seq"],
        ascending=[True, True, False, True],
    )

    wb = Workbook()
    ws = wb.active
    ws.title = "Nilai_Peserta"
    cols_p = [
        "Instansi", "Unit / Lokasi Formasi", "Jenis Formasi", "Pendidikan Syarat",
        "Kuota Formasi", "Cutoff Aktual (Nilai Min P/L)", "Skor Tertinggi Formasi",
        "Formasi ID", "Sumber File", "Pendidikan Peserta", "Tahun SKD",
        "TWK", "TIU", "TKP", "Total", "Keterangan", "Peringkat Total di Formasi",
    ]
    ws.append(cols_p)
    for r in peserta.itertuples(index=False):
        f = fkey[(r.file_sha256, r.formasi_id)]
        ws.append([
            f.instansi, f.lokasi_formasi, f.jenis_formasi, f.pendidikan_syarat,
            f.kuota_formasi, f.nilai_min_pg, f.nilai_max_all, f.formasi_id,
            f.file_name, r.pendidikan_peserta, r.tahun_skd,
            r.twk, r.tiu, r.tkp, r.total, r.keterangan, r.peringkat,
        ])
    style_header(ws, len(cols_p))
    widths(ws, [34, 52, 15, 34, 12, 15, 15, 11, 30, 30, 11, 8, 8, 8, 10, 12, 14])

    ws2 = wb.create_sheet("Rekap_Formasi")
    cols_f = [
        "Instansi", "Jabatan Formasi", "Unit / Lokasi Formasi", "Jenis Formasi",
        "Jenjang Pendidikan", "Pendidikan Syarat", "Kota/Kab", "Kuota", "Jumlah Peserta",
        "Hadir", "Tidak Hadir", "SKD 2023", "SKD 2024", "Lolos PG", "% Lolos PG",
        "Peserta SKB", "% SKB dari Hadir", "Nilai Maks Semua", "Nilai Min Semua",
        "Nilai Maks Lolos PG", "Cutoff Aktual (Nilai Min P/L)", "Rasio Pelamar/Kuota",
        "Formasi ID", "Sumber File",
    ]
    ws2.append(cols_f)
    for f in formasi.itertuples(index=False):
        ws2.append([
            f.instansi, f.jabatan_formasi, f.lokasi_formasi, f.jenis_formasi,
            f.jenjang_pendidikan, f.pendidikan_syarat, f.kota_kab_formasi,
            f.kuota_formasi, f.jml_peserta, f.hadir, f.tidak_hadir, f.skd_2023,
            f.skd_2024, f.lolos_pg_jml, f.lolos_pg_pct, f.peserta_skb_jml,
            f.peserta_skb_pct, f.nilai_max_all, f.nilai_min_all, f.nilai_max_pg,
            f.nilai_min_pg,
            round(f.jml_peserta / f.kuota_formasi, 2) if f.kuota_formasi else None,
            f.formasi_id, f.file_name,
        ])
    style_header(ws2, len(cols_f))
    widths(ws2, [34, 26, 52, 22, 15, 36, 16, 9, 13, 9, 11, 10, 10, 10, 11, 11, 12, 13, 13, 14, 16, 14, 11, 30])
    for col in ("O", "Q"):
        for cell in ws2[col][1:]:
            cell.number_format = "0.00%"

    ws3 = wb.create_sheet("Keterangan")
    notes = [
        ("Nilai SKD Pustakawan 2024", ""),
        ("Sumber", f"{DB} — tabel skd_hist_formasi + skd_hist_peserta_anon joined skd_source_file"),
        ("Cakupan", "Semua formasi jabatan mengandung 'Pustakawan', periode_seleksi=2024, semua jenis formasi (UMUM, LULUSAN TERBAIK, disabilitas, wilayah)."),
        ("Isi", f"{len(formasi)} formasi / {len(peserta)} baris peserta dari 10 file sumber Hasil_SKD_*_2024.xlsx."),
        ("PII", "Nama dan No Peserta TIDAK disertakan (kebijakan zero-PII pada ingest). Workbook sumber lengkap ada di vault 04-Formasi/Benchmark-SKD-2024/raw."),
        ("Cutoff Aktual", "nilai_min_pg = skor peserta P/L terendah pada formasi (batas bawah peserta SKB teramati). Kosong bila tidak ada peserta P/L."),
        ("Keterangan", "P/L = lolos PG & masuk SKB; P = lolos PG tidak masuk SKB (kuota 3x terpenuhi); TL = tidak lolos PG; TH = tidak hadir (skor null)."),
        ("Peringkat", "Peringkat kompetisi berdasarkan Total di dalam formasi yang sama; TH (Total null) tidak diperingkat."),
        ("Dibuat", "build_pustakawan2024.py (.scratch/skd-prediction/)"),
    ]
    for a, b in notes:
        ws3.append([a, b])
    ws3.column_dimensions["A"].width = 18
    ws3.column_dimensions["B"].width = 110
    ws3["A1"].font = Font(bold=True, size=14)
    for row in ws3.iter_rows(min_row=2, max_col=1):
        row[0].font = Font(bold=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    wb.save(OUT)
    print(f"{OUT}: {len(peserta)} peserta, {len(formasi)} formasi")


if __name__ == "__main__":
    main()
