"""Konversi PDF SSCASN-format Kemendagri 2024 -> Hasil_SKD_Kemendagri_2024.xlsx.

Format sumber sama dengan workbook 2024 lain (rekapitulasi per formasi +
tabel peserta bernilai). Peta kolom (diverifikasi terhadap
Hasil_SKD_Kemendikbudristek_2024.xlsx):
  - metrik[0] "Jumlah Formasi"  -> kuota_formasi
  - metrik[1..10]               -> jml_peserta, hadir, tidak_hadir, skd_2023,
                                   skd_2024, lolos_pg_jml, peserta_skb_jml
    (pct dihitung ulang round(x,4) dari pembilang/hadir, bukan % cetak)
  - metrik[11..14]              -> nilai_max_all, nilai_min_all,
                                   nilai_max_pg, nilai_min_pg (boleh null)
  - kode header                 -> kode_instansi, kode_jabatan, kode_lokasi,
                                   kode_jenis_formasi, jenis_formasi,
                                   pendidikan_syarat; jenjang = token pertama
                                   pendidikan_syarat tanpa kode.
  - kota_kab_formasi            -> token Kab./Kota/DKI Jakarta di teks lokasi,
                                   fallback "Pusat" (kolom opsional).

State machine per blok REKAPITULASI (layout -layout pdftotext):
  - Baris label (Instansi/Jabatan Formasi/Lokasi Formasi/Jenis Formasi/
    Pendidikan) membuka field; teks field bisa ter-wrap di ATAS maupun BAWAH
    baris label, dan kolom "Jumlah" (integer terakhir di baris, dipisah >=2
    spasi) adalah hitungan grup field tsb — di-strip sebagai count.
  - Baris wrap milik field BERIKUTNYA dideteksi lewat polanya: lokasi =
    mengandung " | "; pendidikan = diawali "(kode)" atau mengandung "/".
    Baris semacam itu saat field terbuka bukan pemiliknya ditahan di
    buffer pending dan di-prepend saat label field pemilik muncul.
  - Baris "Pemenuhan Passing" (kepala metrik) menutup field; baris nomor
    kolom (1..14) dan metrik mengikuti.
  - State PESERTA: hanya baris tabel peserta yang dicatat.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import openpyxl

RE_REKAP = re.compile(r"REKAPITULASI HASIL SELEKSI KOMPETENSI DASAR")
RE_MET = re.compile(
    r"^\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)%\s+"
    r"(\d+)\s+(\d+)%\s+(null|\d+)\s+(null|\d+)\s+(null|\d+)\s+(null|\d+)\s*$"
)
RE_PES = re.compile(
    r"^\s*(\d+)\s+(\d{17})\s+(.+?)\s{2,}(.+?)\s{2,}(20\d\d)\s+"
    r"(null|\d+)\s+(null|\d+)\s+(null|\d+)\s+(null|\d+)\s+"
    r"(P/L|TL|TH|P|L|DIS|TMS)\s*$"
)
RE_LABEL = re.compile(
    r"^\s+(Instansi|Jabatan Formasi|Lokasi Formasi|Jenis Formasi|Pendidikan)\s+:?\s*(.*)$"
)
RE_TAILCOUNT = re.compile(r"^(.*?)\s{2,}(\d+)\s*$")
RE_KOTA = re.compile(r"(Kab\.\s+[A-Za-z' ]+|Kota\s+[A-Za-z' ]+|DKI\s+Jakarta)")

FIELDS = ["instansi", "jabatan", "lokasi", "jenis", "pendidikan"]
LABEL2FIELD = {
    "Instansi": "instansi", "Jabatan Formasi": "jabatan", "Lokasi Formasi": "lokasi",
    "Jenis Formasi": "jenis", "Pendidikan": "pendidikan",
}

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


def num(tok: str) -> int | None:
    return None if tok in ("null", "-") else int(tok)


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


_JEN_ORDER = ["S-1", "S-2", "S-3", "D-IV", "D-III", "D-II", "D-I"]


def jenjang_of(pend: str) -> str:
    """Jenjang komposit (konvensi PUPR 2024): token jenjang distinct dalam
    urutan kanonik, digabung '/'. Fallback: token pertama pendidikan_syarat."""
    toks = re.findall(r"\b(S-[123]|D-(?:IV|III|II|I))\b", pend.upper())
    if toks:
        seen = [t for t in _JEN_ORDER if t in toks]
        return "/".join(seen)
    return re.sub(r"^\(\d+\)\s*", "", pend).split()[0]


def kota_of(lokasi: str) -> str:
    m = RE_KOTA.search(lokasi)
    return norm(m.group(1)) if m else "Pusat"


def parse(path: Path):
    lines = path.read_text(encoding="utf-8").splitlines()
    blocks: list[tuple[dict, list[dict]]] = []
    cur: dict = {}
    cur_pes: list[dict] = []
    state = "INIT"
    field: dict[str, list[str]] = {k: [] for k in FIELDS}
    pending: dict[str, list[str]] = {"lokasi": [], "pendidikan": [], "jabatan": []}
    counts: dict[str, int] = {}
    open_field: str | None = None
    lok_wrap = False

    def close_field() -> None:
        nonlocal open_field
        if open_field is None:
            return
        cur[f"{open_field}_raw"] = norm(" ".join(field[open_field]))
        cur[f"{open_field}_count"] = counts.get(open_field)
        field[open_field] = []
        counts.pop(open_field, None)
        open_field = None

    def take(text: str, owner: str) -> str:
        m = RE_TAILCOUNT.match(text)
        if m:
            cand = int(m.group(2))
            if owner not in counts:
                counts[owner] = cand
            return m.group(1)
        return text

    def reset() -> None:
        nonlocal field, pending, counts, open_field, lok_wrap
        field = {k: [] for k in FIELDS}
        pending = {"lokasi": [], "pendidikan": [], "jabatan": []}
        counts = {}
        open_field = None
        lok_wrap = False

    for raw in lines:
        line = raw.rstrip("\x0c")
        if RE_REKAP.search(line):
            close_field()
            if cur and "kuota_formasi" in cur:
                blocks.append((cur, cur_pes))
            cur, cur_pes = {}, []
            reset()
            state = "KODE"
            continue
        if state == "KODE":
            m = RE_MET.match(line)
            if m:
                close_field()
                lok_wrap = False
                g = [int(x) for x in m.groups()[:10]]
                nil = [num(x) for x in m.groups()[10:14]]
                cur.update(
                    kuota_formasi=g[0], jml_peserta=g[1], hadir=g[2], tidak_hadir=g[3],
                    skd_2023=g[4], skd_2024=g[5], lolos_pg_jml=g[6], peserta_skb_jml=g[8],
                    nilai_max_all=nil[0], nilai_min_all=nil[1], nilai_max_pg=nil[2],
                    nilai_min_pg=nil[3],
                )
                state = "PESERTA"
                continue
            m = RE_LABEL.match(line)
            if m:
                close_field()
                lok_wrap = False
                fn = LABEL2FIELD[m.group(1)]
                open_field = fn
                if pending.get(fn):
                    field[fn].extend(pending[fn])
                    pending[fn] = []
                txt = take(m.group(2), fn)
                mc = None
                if fn == "jabatan":
                    mc = re.match(r"^([A-Z]{1,2}\d+(?:-\d+)?)\s*-\s*(.*)$", txt)
                elif fn in ("instansi", "lokasi", "jenis"):
                    mc = re.match(r"^(\d+)\s*-\s*(.*)$", txt)
                if mc:
                    cur[f"{fn}_kode"] = mc.group(1)
                    txt = mc.group(2)
                field[fn].append(take(txt, fn))
                continue
            stripped = line.strip()
            if not stripped:
                lok_wrap = False
                continue
            if open_field is None:
                if stripped.startswith("Pemenuhan") and open_field is not None:
                    close_field()
                continue
            if stripped.startswith("Pemenuhan"):
                close_field()
                continue
            if " | " in stripped or stripped.endswith("|"):
                if open_field == "lokasi":
                    field["lokasi"].append(take(stripped, "lokasi"))
                else:
                    pending["lokasi"].append(stripped)
                lok_wrap = True
                continue
            if stripped.startswith("(") or "/" in stripped:
                if open_field == "pendidikan":
                    field["pendidikan"].append(take(stripped, "pendidikan"))
                else:
                    pending["pendidikan"].append(stripped)
                continue
            if lok_wrap:
                # lanjutan kalimat lokasi ter-wrap tanpa pemisah "|"
                if open_field == "lokasi":
                    field["lokasi"].append(take(stripped, "lokasi"))
                else:
                    pending["lokasi"].append(stripped)
                continue
            if open_field == "instansi":
                # wrap nama jabatan yang posisinya DI ATAS label Jabatan
                pending["jabatan"].append(stripped)
                continue
            field[open_field].append(take(stripped, open_field))
            continue
        m = RE_PES.match(line)
        if m and state == "PESERTA":
            cur_pes.append({
                "no_urut": int(m.group(1)), "no_peserta": m.group(2),
                "nama": norm(m.group(3)), "pendidikan_peserta": norm(m.group(4)),
                "tahun_skd": int(m.group(5)), "twk": num(m.group(6)),
                "tiu": num(m.group(7)), "tkp": num(m.group(8)),
                "total": num(m.group(9)), "keterangan": m.group(10),
            })
    close_field()
    if cur and "kuota_formasi" in cur:
        blocks.append((cur, cur_pes))
    return blocks


def build(cur: dict, ps: list[dict], fid: str) -> tuple[dict, list[dict]]:
    instansi = cur.get("instansi_raw", "")
    kode_instansi = cur.get("instansi_kode")
    if kode_instansi is None:
        m = re.match(r"^(\d+)\s+-\s+(.+)$", instansi)
        if m:
            kode_instansi, instansi = m.group(1), m.group(2)
    jabatan = cur.get("jabatan_raw", "")
    kode_jabatan = cur.get("jabatan_kode")
    if kode_jabatan is None:
        mj = re.match(r"^([A-Z]{1,2}\d+(?:-\d+)?)\s+-\s+(.+)$", jabatan)
        if mj:
            kode_jabatan, jabatan = mj.group(1), mj.group(2)
        else:
            kode_jabatan = None
    lokasi = cur.get("lokasi_raw", "")
    kode_lokasi = cur.get("lokasi_kode")
    jenis = cur.get("jenis_raw", "")
    kode_jenis = cur.get("jenis_kode")
    if kode_jenis is None:
        mjn = re.match(r"^(\d+)\s+-\s+(.+)$", jenis)
        if mjn:
            kode_jenis, jenis = mjn.group(1), mjn.group(2)
    pend = cur.get("pendidikan_raw", "")
    hadir, peserta = cur["hadir"], cur["jml_peserta"]
    zero = peserta == 0
    return (
        {
            "formasi_id": fid, "kode_instansi": kode_instansi, "instansi": norm(instansi),
            "kode_jabatan": kode_jabatan, "jabatan_formasi": norm(jabatan),
            "kode_lokasi": kode_lokasi, "lokasi_formasi": lokasi,
            "kota_kab_formasi": kota_of(lokasi), "kode_jenis_formasi": kode_jenis,
            "jenis_formasi": norm(jenis), "jenjang_pendidikan": jenjang_of(pend),
            "pendidikan_syarat": pend, "kuota_formasi": cur["kuota_formasi"],
            "jml_peserta": peserta, "hadir": hadir, "tidak_hadir": cur["tidak_hadir"],
            "skd_2023": cur["skd_2023"], "skd_2024": cur["skd_2024"],
            "lolos_pg_jml": cur["lolos_pg_jml"],
            "lolos_pg_pct": round(cur["lolos_pg_jml"] / hadir, 4) if hadir else 0.0,
            "peserta_skb_jml": cur["peserta_skb_jml"],
            "peserta_skb_pct": round(cur["peserta_skb_jml"] / hadir, 4) if hadir else 0.0,
            "nilai_max_all": None if zero else cur["nilai_max_all"],
            "nilai_min_all": None if zero else cur["nilai_min_all"],
            "nilai_max_pg": None if zero else cur["nilai_max_pg"],
            "nilai_min_pg": None if zero else cur["nilai_min_pg"],
        },
        [
            {
                "formasi_id": fid, "jabatan_formasi": norm(jabatan),
                "lokasi_formasi": lokasi, "jenis_formasi": norm(jenis), **p,
            }
            for p in ps
        ],
    )


def main(pdf_text: Path, out_xlsx: Path) -> None:
    blocks = parse(pdf_text)
    rows_f: list[dict] = []
    rows_p: list[dict] = []
    mismatches: list[str] = []
    for i, (f, ps) in enumerate(blocks, start=1):
        rf, rp = build(f, ps, f"F{i:03d}")
        rows_f.append(rf)
        rows_p.extend(rp)
        if len(ps) != rf["jml_peserta"]:
            mismatches.append(f"{rf['formasi_id']}: baris {len(ps)} != jml_peserta {rf['jml_peserta']}")
        if rf["hadir"] + rf["tidak_hadir"] != rf["jml_peserta"]:
            mismatches.append(f"{rf['formasi_id']}: hadir+TH != peserta")
        if rf["skd_2023"] + rf["skd_2024"] != rf["jml_peserta"]:
            mismatches.append(f"{rf['formasi_id']}: skd23+24 != peserta")
        if rf["kode_jabatan"] is None:
            mismatches.append(f"{rf['formasi_id']}: kode_jabatan hilang")
        if " | " not in rf["lokasi_formasi"] and not rf["lokasi_formasi"]:
            mismatches.append(f"{rf['formasi_id']}: lokasi kosong")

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
        ("n_formasi_blok", len(rows_f)),
        ("sum_kuota", sum(r["kuota_formasi"] for r in rows_f)),
        ("n_peserta_baris", len(rows_p)),
        ("sum_jml_peserta", sum(r["jml_peserta"] for r in rows_f)),
        ("n_p_l", sum(1 for r in rows_p if r["keterangan"] == "P/L")),
        ("n_tl", sum(1 for r in rows_p if r["keterangan"] == "TL")),
        ("n_th", sum(1 for r in rows_p if r["keterangan"] == "TH")),
        ("mismatch", len(mismatches)),
        ("kota_rule", "regex Kab./Kota/DKI Jakarta di teks lokasi; fallback Pusat"),
    ]:
        ws3.append([item, val])
    for m in mismatches[:60]:
        ws3.append(["mismatch_detail", m])
    out_xlsx.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out_xlsx)
    print(json.dumps({
        "n_formasi_blok": len(rows_f),
        "sum_kuota": sum(r["kuota_formasi"] for r in rows_f),
        "n_peserta_baris": len(rows_p),
        "n_p_l": sum(1 for r in rows_p if r["keterangan"] == "P/L"),
        "mismatch": mismatches[:15],
        "sample": [
            {k: r[k] for k in ("formasi_id", "jabatan_formasi", "lokasi_formasi", "jenis_formasi", "pendidikan_syarat", "kuota_formasi", "jml_peserta")}
            for r in rows_f[:3]
        ],
        "out": str(out_xlsx),
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))