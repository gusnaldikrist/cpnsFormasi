"""Integrasi rekap nasional SKD 2024 (Google Sheets user) -> workbook korpus.

Sheet = 2.501 baris peserta level nasional (45 instansi, 149 triple
kode_instansi_kode_lokasi_jenis) dengan PII (nama + ID_Peserta) dan skor
TWK/TIU/TKP/total + keterangan. Aturan integrasi:

1. Triple = (kode_instansi, kode_lokasi, jenis); jenis token dinormalkan
   (LULUSAN->LULUSAN TERBAIK, PENYANDANG->PENYANDANG DISABILITAS; PUTRA
   diselesaikan via prefiks jenis DB pada (kode_instansi, kode_lokasi)).
2. Baris yang triple+skor+keterangannya SUDAH ada di peserta 2024 DB
   di-skip (anti double-count); sisanya jadi baris peserta baru.
3. Formasi baru = triple yang punya baris baru:
   - jabatan_formasi "(tanpa rincian jabatan)" (sheet tidak memuat jabatan);
   - jenjang_pendidikan "(tidak rinci)" -> di luar scope latih S-1 UMUM
     (konservatif; terdokumentasi);
   - kuota_formasi = ceil(n_P_L / 3) sebagai batas bawah (nPL==0 -> 1);
   - hadir/TH/PG/SKB diturunkan dari keterangan; nilai max/min dari total;
   - skd_2024 = semua baris (kohort 2024), skd_2023 = 0;
   - lokasi_formasi = salinan DB bila triple ada, else "<instansi> | <kode>";
   - kota_kab_formasi = turunan nama instansi (Kab./Kota/Prov./DKI/Pusat).
4. PII (nama, no_peserta) tetap tertulis di workbook dan dibuang saat
   ingest (konstanta PII_COLUMN_NAMES) — konsisten dengan 13 workbook lain.
"""

from __future__ import annotations

import collections
import csv
import json
import math
import re
import sys
from pathlib import Path

import duckdb
import openpyxl

SRC = Path("/tmp/opencode/rekpan.csv")
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("Hasil_SKD_RekapNasional_2024.xlsx")
DB = Path("/home/ubuntu/dev/cpnsFormasi/data/skd/skd_hist.duckdb")

JEN = {"UMUM": "UMUM", "LULUSAN": "LULUSAN TERBAIK", "PENYANDANG": "PENYANDANG DISABILITAS"}
PG_KET = {"P/L", "P"}

FORMATION_COLUMNS = [
    "formasi_id", "kode_instansi", "instansi", "kode_jabatan", "jabatan_formasi",
    "kode_lokasi", "lokasi_formasi", "kota_kab_formasi", "kode_jenis_formasi",
    "jenis_formasi", "jenjang_pendidikan", "pendidikan_syarat", "kuota_formasi",
    "jml_peserta", "hadir", "tidak_hadir", "skd_2023", "skd_2024", "lolos_pg_jml",
    "lolos_pg_pct", "peserta_skb_jml", "peserta_skb_pct", "nilai_max_all",
    "nilai_min_all", "nilai_max_pg", "nilai_min_pg",
]
PARTICIPANT_COLUMNS = [
    "formasi_id", "jabatan_formasi", "lokasi_formasi", "jenis_formasi", "no_urut",
    "no_peserta", "nama", "pendidikan_peserta", "tahun_skd", "twk", "tiu", "tkp",
    "total", "keterangan",
]


def num(x: str) -> float | None:
    return None if x in ("", "null") else float(x)


def kota_of(instansi: str) -> str:
    s = re.sub(r"\s+", " ", instansi).strip()
    if s.startswith("Pemerintah Kab."):
        return "Kab. " + s[len("Pemerintah Kab."):].strip()
    if s.startswith("Pemerintah Kota"):
        return "Kota " + s[len("Pemerintah Kota"):].strip()
    if "Daerah Khusus Ibukota Jakarta" in s:
        return "DKI Jakarta"
    if s.startswith(("Pemerintah Provinsi", "Pemprov")):
        return "Prov. " + re.sub(r"^(Pemerintah Provinsi|Pemprov)\s*", "", s).strip()
    return "Pusat"


def read_sheet():
    rows: list[dict] = []
    with SRC.open(encoding="utf-8") as f:
        hdr = None
        for r in csv.reader(f):
            if hdr is None:
                if r and r[1] == "ID_Peserta":
                    hdr = r[1:]
                continue
            if len(r) >= 10 and r[1].strip():
                d = dict(zip(hdr, r[1:10]))
                rows.append({
                    "id_peserta": d["ID_Peserta"].strip(),
                    "nama": d["Nama_Peserta"].strip(),
                    "k": d["ID_Formasi"].split("_")[0],
                    "l": d["ID_Formasi"].split("_")[1],
                    "jt": d["ID_Formasi"].split("_")[2],
                    "instansi": d["Instansi"].strip(),
                    "twk": num(d["Nilai_TWK"]), "tiu": num(d["Nilai_TIU"]),
                    "tkp": num(d["Nilai_TKP"]), "total": num(d["Nilai_Total"]),
                    "ket": d["Keterangan"].strip(),
                })
    return rows


def main() -> None:
    rows = read_sheet()
    con = duckdb.connect(str(DB), read_only=True)
    db_form = con.execute("""
        SELECT f.kode_instansi, f.kode_lokasi, f.jenis_formasi, f.lokasi_formasi,
               f.kota_kab_formasi, f.kode_jenis_formasi
        FROM skd_hist_formasi f JOIN skd_source_file s USING (file_sha256)
        WHERE CAST(REGEXP_EXTRACT(s.file_name, '((?:20)\\d\\d)', 1) AS INT) = 2024
    """).fetchall()
    db_pes = con.execute("""
        SELECT f.kode_instansi, f.kode_lokasi, f.jenis_formasi,
               p.twk, p.tiu, p.tkp, p.total, p.keterangan
        FROM skd_hist_peserta_anon p
        JOIN skd_hist_formasi f ON f.file_sha256 = p.file_sha256 AND f.formasi_id = p.formasi_id
        JOIN skd_source_file s ON s.file_sha256 = p.file_sha256
        WHERE CAST(REGEXP_EXTRACT(s.file_name, '((?:20)\\d\\d)', 1) AS INT) = 2024
    """).fetchall()
    con.close()

    form_by_triple: dict[tuple, dict] = {}
    for k, l, j, lok, kota, kj in db_form:
        form_by_triple.setdefault((k, l, j), {"lok": lok, "kota": kota, "kj": kj})
    putra_by_kl: dict[tuple, list[str]] = collections.defaultdict(list)
    for (k, l, j) in form_by_triple:
        if j.startswith("PUTRA"):
            putra_by_kl[(k, l)].append(j)
    pes_set = collections.Counter((k, l, j, tu, ti, tk, tt, ke) for k, l, j, tu, ti, tk, tt, ke in db_pes)

    jenis_log: list[str] = []
    skipped = 0
    new_rows: list[dict] = []
    for r in rows:
        j = JEN.get(r["jt"], r["jt"])
        if j == r["jt"] == "PUTRA":
            cands = putra_by_kl.get((r["k"], r["l"]), [])
            if len(cands) == 1:
                j = cands[0]
            elif len(cands) > 1:
                jenis_log.append(f"AMBIGUOUS PUTRA {r['k']}_{r['l']}: {cands}")
                j = cands[0]
            else:
                jenis_log.append(f"NO-CANDIDATE PUTRA {r['k']}_{r['l']}")
        key = (r["k"], r["l"], j, r["twk"], r["tiu"], r["tkp"], r["total"], r["ket"])
        if pes_set.get(key, 0) > 0:
            pes_set[key] -= 1
            skipped += 1
            continue
        r2 = dict(r)
        r2["jenis"] = j
        new_rows.append(r2)

    by_triple: dict[tuple, list[dict]] = collections.defaultdict(list)
    for r in new_rows:
        by_triple[(r["k"], r["l"], r["jenis"])].append(r)

    rows_f: list[dict] = []
    rows_p: list[dict] = []
    for i, (t, grp) in enumerate(sorted(by_triple.items()), start=1):
        fid = f"N{i:03d}"
        k, l, j = t
        inst = grp[0]["instansi"]
        n = len(grp)
        hadir = sum(1 for g in grp if g["ket"] != "TH")
        th = n - hadir
        pg = sum(1 for g in grp if g["ket"] in PG_KET)
        skb = sum(1 for g in grp if g["ket"] == "P/L")
        totals = [g["total"] for g in grp if g["total"] is not None]
        pg_totals = [g["total"] for g in grp if g["ket"] in PG_KET and g["total"] is not None]
        known = form_by_triple.get(t)
        if known:
            lok = known["lok"]
            kota = known["kota"]
            kj = known["kj"]
        else:
            lok = f"{inst} | {l}"
            kota = kota_of(inst)
            kj = None
        kuota = math.ceil(skb / 3) if skb > 0 else 1
        rows_f.append({
            "formasi_id": fid, "kode_instansi": k, "instansi": inst, "kode_jabatan": None,
            "jabatan_formasi": "(tanpa rincian jabatan)", "kode_lokasi": l,
            "lokasi_formasi": lok, "kota_kab_formasi": kota, "kode_jenis_formasi": kj,
            "jenis_formasi": j, "jenjang_pendidikan": "(tidak rinci)",
            "pendidikan_syarat": "", "kuota_formasi": kuota, "jml_peserta": n,
            "hadir": hadir, "tidak_hadir": th, "skd_2023": 0, "skd_2024": n,
            "lolos_pg_jml": pg,
            "lolos_pg_pct": round(pg / hadir, 4) if hadir else 0.0,
            "peserta_skb_jml": skb,
            "peserta_skb_pct": round(skb / hadir, 4) if hadir else 0.0,
            "nilai_max_all": max(totals) if totals else None,
            "nilai_min_all": min(totals) if totals else None,
            "nilai_max_pg": max(pg_totals) if pg_totals else None,
            "nilai_min_pg": min(pg_totals) if pg_totals else None,
        })
        for u, g in enumerate(grp, start=1):
            rows_p.append({
                "formasi_id": fid, "jabatan_formasi": "(tanpa rincian jabatan)",
                "lokasi_formasi": lok, "jenis_formasi": j, "no_urut": u,
                "no_peserta": g["id_peserta"], "nama": g["nama"],
                "pendidikan_peserta": "", "tahun_skd": 2024, "twk": g["twk"],
                "tiu": g["tiu"], "tkp": g["tkp"], "total": g["total"],
                "keterangan": g["ket"],
            })

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Rekap_Formasi"
    ws.append(FORMATION_COLUMNS)
    for r in rows_f:
        ws.append([r[c] for c in FORMATION_COLUMNS])
    ws2 = wb.create_sheet("Data_Peserta")
    ws2.append(PARTICIPANT_COLUMNS)
    for r in rows_p:
        ws2.append([r[c] for c in PARTICIPANT_COLUMNS])
    ws3 = wb.create_sheet("Log_Validasi")
    ws3.append(["item", "nilai"])
    for item, val in [
        ("sumber", "Google Sheets rekap nasional SKD 2024 (gid 0, 2501 baris peserta)"),
        ("n_baris_sheet", len(rows)),
        ("n_skip_sudah_di_db", skipped),
        ("n_baris_baru", len(rows_p)),
        ("n_formasi_baru", len(rows_f)),
        ("n_formasi_triple_sudah_ada_di_db", sum(1 for t in by_triple if t in form_by_triple)),
        ("kuota_rule", "ceil(n_P_L/3) sebagai batas bawah; nPL==0 -> 1"),
        ("jenjang_rule", "'(tidak rinci)' -> di luar scope latih S-1 UMUM (konservatif)"),
        ("skd_tahun_rule", "semua baris = 2024 (kohort ID_Peserta awalan 24); skd_2023=0"),
        ("pii_rule", "nama & no_peserta tertulis, dibuang saat ingest (PII_COLUMN_NAMES)"),
        ("id_rusak", "29 ID_Peserta notasi eksponen Google Sheets dipertahankan apa adanya"),
        ("jenis_log", "; ".join(jenis_log[:10]) or "-"),
    ]:
        ws3.append([item, val])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    wb.save(OUT)
    print(json.dumps({
        "n_baris_sheet": len(rows), "n_skip": skipped, "n_baru": len(rows_p),
        "n_formasi_baru": len(rows_f), "triple_ada_di_db": sum(1 for t in by_triple if t in form_by_triple),
        "jenis_log": jenis_log[:6], "out": str(OUT),
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()