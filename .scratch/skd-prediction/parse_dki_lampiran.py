#!/usr/bin/env python3
"""
Parser header metadata REKAPITULASI Hasil SKD CPNS Pemprov DKI Jakarta TA 2024
(Lampiran Pengumuman Sekda No 23 Tahun 2024, format SSCASN JasperReports plain-text).

Pola: memakai fungsi split/blok/validasi/write dari skill `bkn-skd-to-xlsx`
(extract_skd_bkn.py); hanya parse_rekap_block yang diganti karena layout DKI
memakai spasi sebelum tanda hubung, kode jabatan berversi (JF0000508-1), dan
teks lokasi ter-wrap beberapa baris (overflow di antara baris struktural).

Struktur per blok (dari pdftotext -layout):
    Instansi        : 6000 - <NAMA INSTANSI>            <4413>
    Jabatan Formasi : <JFxxxxxxx[-n]> - <NAMA JABATAN>  <jumlah>
    <overflow baris: awal teks lokasi, ter-wrap>
    Lokasi Formasi  : <6xxxxxx> - [<isi sebaris>]       <jumlah>
    <overflow baris: lanjutan teks lokasi>
    Jenis Formasi   : <kode> - <NAMA JENIS>             <jumlah>
    Pendidikan      [<kode>] <REQ>                      <jumlah>   (dpt ter-wrap atas/bawah)
    ... tabel rekap 14 kolom ...
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

SCRIPTS = Path('/home/ubuntu/.gemini/config/skills/bkn-skd-to-xlsx/scripts')
sys.path.insert(0, str(SCRIPTS))

import extract_skd_bkn as ex  # noqa: E402
from lokasi_mapper import map_kota_kab  # noqa: E402

MD = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('/tmp/opencode/lampiran_23_2024.md')
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path('/tmp/opencode/Hasil_SKD_PemprovDKI_2024.xlsx')

KODE_INSTANSI = '6000'
INSTANSI = 'Pemerintah Provinsi Daerah Khusus Ibukota Jakarta'

STRUCT_KW = ('Instansi', 'Jabatan Formasi', 'Lokasi Formasi', 'Jenis Formasi',
             'Pendidikan', 'Kehadiran', 'PANITIA SELEKSI', 'REKAPITULASI',
             'PENGADAAN CPNS', 'Kode', 'Jumlah', 'Laporan digenerate')


def is_struct(line: str) -> bool:
    s = line.strip()
    return (not s) or any(s.startswith(kw) or kw in s[:24] for kw in STRUCT_KW)


def clean(s: str) -> str:
    return ' '.join(s.split())


def strip_trailing_num(s: str) -> tuple[str, str]:
    """Pisahkan (teks, angka-akhir) pada akhir baris layout."""
    s = s.strip()
    if re.fullmatch(r'\d+', s):
        return '', s
    m = re.search(r'^(.*?)(\d+)\s*$', s)
    if m and m.group(1).strip():
        return m.group(1).strip(), m.group(2)
    return s, ''


def parse_rekap_dki(rekap_text: str, label: str = '') -> dict:
    lines = rekap_text.splitlines()
    _audit_up: list[tuple[str, str]] = []
    info = {
        'kode_instansi': KODE_INSTANSI, 'instansi': INSTANSI,
        'kode_jabatan': '', 'jabatan_formasi': '',
        'kode_lokasi': '', 'lokasi_formasi': '',
        'kode_jenis_formasi': '', 'jenis_formasi': '',
        'pendidikan_syarat': '', 'kuota_formasi': 0,
        'summary_nums': None,
    }

    idx_inst = idx_jab = idx_loc = idx_jen = idx_pend = None
    for i, l in enumerate(lines):
        s = l.strip()
        if idx_inst is None and s.startswith('Instansi') and ':' in s:
            idx_inst = i
        elif idx_jab is None and s.startswith('Jabatan Formasi') and ':' in s:
            idx_jab = i
        elif idx_loc is None and s.startswith('Lokasi Formasi') and ':' in s:
            idx_loc = i
        elif idx_jen is None and s.startswith('Jenis Formasi') and ':' in s:
            idx_jen = i
        elif idx_pend is None and s.startswith('Pendidikan'):
            idx_pend = i

    # --- Instansi ---
    if idx_inst is not None:
        s = lines[idx_inst].strip()
        m = re.search(r'Instansi\s*:\s*(\d{4})\s*-\s*(.+)$', s)
        if m:
            info['kode_instansi'] = m.group(1)
            nama, _ = strip_trailing_num(clean(m.group(2)))
            info['instansi'] = nama

    # --- Jabatan Formasi ---
    if idx_jab is not None:
        s = lines[idx_jab].strip()
        m = re.search(r'Jabatan Formasi\s*:\s*((?:JF|JP)[\w-]*[A-Za-z0-9])\s*-\s*(.+)$', s)
        if m:
            info['kode_jabatan'] = m.group(1)
            jab, _ = strip_trailing_num(clean(m.group(2)))
            info['jabatan_formasi'] = jab

    # --- Overflow antara Jabatan dan Lokasi = awal teks lokasi ---
    pre_overflow: list[str] = []
    if idx_jab is not None and idx_loc is not None:
        for l in lines[idx_jab + 1:idx_loc]:
            s = clean(l)
            if s and not is_struct(l):
                pre_overflow.append(s)

    # --- Lokasi Formasi ---
    inline_loc = ''
    if idx_loc is not None:
        s = lines[idx_loc].strip()
        m = re.search(r'Lokasi Formasi\s*:\s*(\d{6,10})\s*-\s*(.*)$', s)
        if m:
            info['kode_lokasi'] = m.group(1)
            inline_loc, _ = strip_trailing_num(clean(m.group(2)))

    # --- Overflow antara Lokasi dan Jenis = lanjutan teks lokasi ---
    post_overflow: list[str] = []
    if idx_loc is not None and idx_jen is not None:
        for l in lines[idx_loc + 1:idx_jen]:
            s = clean(l)
            if s and not is_struct(l):
                post_overflow.append(s)

    lokasi_parts = pre_overflow + ([inline_loc] if inline_loc else []) + post_overflow
    if lokasi_parts:
        info['lokasi_formasi'] = clean(' '.join(lokasi_parts))

    # --- Jenis Formasi ---
    if idx_jen is not None:
        s = lines[idx_jen].strip()
        m = re.search(r'Jenis Formasi\s*:\s*(\d+)\s*-\s*(.+)$', s)
        if m:
            info['kode_jenis_formasi'] = m.group(1)
            jenis, jml_jenis = strip_trailing_num(clean(m.group(2)))
            info['jenis_formasi'] = jenis
            if jml_jenis.isdigit():
                info['_jml_jenis'] = int(jml_jenis)

    # --- Pendidikan (label di tengah; bisa ter-wrap atas & bawah) ---
    if idx_pend is not None:
        s = lines[idx_pend].strip()
        same = re.sub(r'^Pendidikan\s*', '', s)
        same, jml_pend = strip_trailing_num(same)
        if jml_pend.isdigit():
            info['_jml_pend'] = int(jml_pend)
        up = ''
        if idx_pend > 0:
            cand = lines[idx_pend - 1]
            cs = clean(cand)
            if cs and not is_struct(cand):
                up = cs
                if up:
                    _audit_up.append((label, up[:60]))
        down_parts: list[str] = []
        j = idx_pend + 1
        while j < len(lines) and len(down_parts) < 2:
            cand = lines[j]
            cs = clean(cand)
            if not cs:
                break
            if is_struct(cand) or cs.startswith(('Hadir', 'Tidak', 'Grade', 'Keseluruhan', 'Pemenuhan', 'Peserta', 'Nilai', 'Tertinggi', 'Terendah', '%')):
                break
            down_parts.append(cs)
            j += 1
        pend = clean(' '.join(x for x in [up, same] + down_parts if x))
        # buang prefiks kode数量 ala "(5123000)"? simpan apa adanya (konsisten dgn corpus)
        info['pendidikan_syarat'] = pend

    # --- Summary 14 kolom (deteksi sama dgn skill) ---
    for line in lines:
        s = line.strip().strip('|').replace('|', ' ')
        tokens = s.split()
        if (len(tokens) == 14 and tokens[0].isdigit() and tokens[1].isdigit()
                and '%' in tokens[7] and '%' in tokens[9]):
            info['summary_nums'] = tokens
            break
    if info['summary_nums']:
        info['kuota_formasi'] = int(info['summary_nums'][0])

    info['kota_kab_formasi'] = map_kota_kab(info['lokasi_formasi'])
    info['jenjang_pendidikan'] = ex.infer_jenjang(info['pendidikan_syarat'])
    info['_audit_up'] = _audit_up
    return info


def fix_pendidikan_wrap(peserta_list: list, md_lines: list) -> tuple[int, list]:
    """Rekonstruksi pendidikan_peserta yang ter-wrap 3 baris di layout PDF.

    Pola DKI (formasi D-IV nakes): sel Pendidikan ter-wrap ke baris atas & bawah
    baris identitas peserta, mis.:
        D-IV KEBIDANAN (S.D
        <no> <nopes> <NAMA>            2024 <skor...>
        LULUSAN TAHUN 2021)
    atau fragmen tengah jatuh di baris identitas (menempel ke nama):
        D-IV BIDAN PENDIDIK
        <no> <nopes> <NAMA> (S.D LULUSAN TAHUN   2024 <skor...>
                                   2021)
    """
    idx: dict[str, int] = {}
    for i, l in enumerate(md_lines):
        for m in re.finditer(r'\b(246000\d{11})\b', l):
            idx.setdefault(m.group(1), i)

    STRUCT = ('Laporan', 'PANITIA', 'REKAPITULASI', 'PENGADAAN', 'Halaman',
              'Kode', 'Jumlah', 'Instansi', 'Jabatan', 'Lokasi', 'Jenis',
              'Pendidikan', 'Kehadiran', 'Nilai', 'No ', 'HASIL', 'Tentang')

    def ok(s: str) -> bool:
        if not s:
            return False
        if re.search(r'\b246000\d{11}\b', s):
            return False
        if re.match(r'^\d+\s', s):
            return False
        return not s.startswith(STRUCT)

    fixed, rest = 0, []
    for p in peserta_list:
        if p['pendidikan_peserta']:
            continue
        i = idx.get(p['no_peserta'])
        if i is None:
            rest.append(p)
            continue
        up = ' '.join(md_lines[i - 1].split()) if i > 0 else ''
        down = ' '.join(md_lines[i + 1].split()) if i + 1 < len(md_lines) else ''
        parts = []
        if ok(up):
            parts.append(up)
        nama = p['nama']
        if '(' in nama and nama.count('(') > nama.count(')'):
            k = nama.rfind(' (')
            if k > 0:
                parts.append(nama[k + 1:].strip())
                nama = nama[:k].strip()
        if ok(down):
            parts.append(down)
        pend = ' '.join(x for x in parts if x)
        if pend and pend.count('(') == pend.count(')'):
            p['pendidikan_peserta'] = pend
            p['nama'] = nama
            fixed += 1
        else:
            rest.append(p)
    return fixed, rest


def fix_pendidikan_xslice(peserta_list: list, md_lines: list, idx: dict) -> tuple[int, list]:
    """Pass 2: fragmen Pendidikan di baris identitas (mis. 'MASYARAKAT') yang
    oleh parser utama menempel ke nama / terpotong slice-x. Fragmen dipisah
    dari nama oleh gap >=2 spasi pada layout, jadi di-split ulang dari baris
    identitas; fragmen atas/bawah tetap dari baris sekitarnya."""
    fixed, rest = 0, []
    STRUCT = ('Laporan', 'PANITIA', 'REKAPITULASI', 'PENGADAAN', 'Halaman',
              'Kode', 'Jumlah', 'Instansi', 'Jabatan', 'Lokasi', 'Jenis',
              'Pendidikan', 'Kehadiran', 'Nilai', 'No ', 'HASIL', 'Tentang')

    def ok(s: str) -> bool:
        return bool(s) and not s.startswith(STRUCT) \
            and not re.search(r'\b246000\d{11}\b', s) and not re.match(r'^\d+\s', s)

    for p in peserta_list:
        if p['pendidikan_peserta']:
            continue
        i = idx.get(p['no_peserta'])
        if i is None:
            rest.append(p)
            continue
        idline = md_lines[i]
        segs = re.split(r'\s{2,}', idline.strip())
        frag = ''
        nama_clean = p['nama']
        if len(segs) >= 4:
            cand = segs[3]
            if not re.match(r'^20\d\d$', cand) and not cand.replace('.', '').isdigit():
                frag = cand
                if p['nama'].startswith(segs[2]):
                    nama_clean = segs[2]
        up = ' '.join(md_lines[i - 1].split()) if i > 0 else ''
        down = ' '.join(md_lines[i + 1].split()) if i + 1 < len(md_lines) else ''
        if not ok(up):
            up = ''
        if not ok(down):
            down = ''
        pend = ' '.join(x for x in [up, frag, down] if x)
        if nama_clean:
            p['nama'] = nama_clean
        if pend:
            p['pendidikan_peserta'] = pend
            fixed += 1
        else:
            rest.append(p)
    return fixed, rest


def main():
    text = MD.read_text(encoding='utf-8')
    blocks = ex.split_formasi_blocks(text)

    formasi_list, peserta_list, validasi_list = [], [], []
    anomali: list[str] = []

    for idx, b in enumerate(blocks, 1):
        fid = f'F{idx:03d}'
        rekap_text, hasil_text = ex.split_rekap_vs_hasil(b)
        info = parse_rekap_dki(rekap_text, fid)
        info['formasi_id'] = fid
        peserta = ex.parse_peserta_from_hasil(hasil_text, info['pendidikan_syarat'])

        sn = info['summary_nums']
        if not sn:
            validasi_list.append({
                'formasi_id': fid, 'status_validasi': 'FAIL',
                'selisih_peserta': len(peserta), 'selisih_th': 0,
                'selisih_pg': 0, 'selisih_skb': 0,
                'error_aritmetika_skor': 0, 'error_urutan_no': 0,
                'catatan_anomali': 'Summary row tidak ditemukan',
            })
            formasi_list.append(info)
            continue

        ep, eh, et = int(sn[1]), int(sn[2]), int(sn[3])
        es23, es24 = int(sn[4]), int(sn[5])
        epg = int(sn[6])
        eskb = int(sn[8])
        emax_all = None if sn[10] == 'null' else int(sn[10])
        emin_all = None if sn[11] == 'null' else int(sn[11])
        emax_pg = None if sn[12] == 'null' else int(sn[12])
        emin_pg = None if sn[13] == 'null' else int(sn[13])

        info.update({
            'jml_peserta': ep, 'hadir': eh, 'tidak_hadir': et,
            'skd_2023': es23, 'skd_2024': es24,
            'lolos_pg_jml': epg,
            'lolos_pg_pct': round(epg / eh, 4) if eh > 0 else 0,
            'peserta_skb_jml': eskb,
            'peserta_skb_pct': round(eskb / eh, 4) if eh > 0 else 0,
            'nilai_max_all': emax_all, 'nilai_min_all': emin_all,
            'nilai_max_pg': emax_pg, 'nilai_min_pg': emin_pg,
        })

        # silang jumlah formasi (kuota) dgn kolom Jumlah baris Jenis/Pendidikan
        for k in ('_jml_jenis', '_jml_pend'):
            if k in info and info[k] != info['kuota_formasi']:
                anomali.append(f'{fid}: {k}={info[k]} vs kuota={info["kuota_formasi"]}')
        info.pop('_jml_jenis', None)
        info.pop('_jml_pend', None)
        if info.get('_audit_up'):
            anomali.append(f'{fid}: pendidikan-prewrap {info["_audit_up"]}')
        info.pop('_audit_up', None)

        formasi_list.append(info)

        for p in peserta:
            p['formasi_id'] = fid
            p['jabatan_formasi'] = info['jabatan_formasi']
            p['lokasi_formasi'] = info['lokasi_formasi']
            p['jenis_formasi'] = info['jenis_formasi']
            peserta_list.append(p)

        ap = len(peserta)
        at = sum(1 for p in peserta if p['keterangan'] == 'TH')
        apg = sum(1 for p in peserta if p['keterangan'] == 'P' or p['keterangan'].startswith('P/L'))
        askb = sum(1 for p in peserta if p['keterangan'].startswith('P/L'))
        arith = sum(1 for p in peserta if p['total'] is not None and p['twk'] is not None
                    and p['tiu'] is not None and p['tkp'] is not None
                    and (p['twk'] + p['tiu'] + p['tkp'] != p['total']))
        seq = sum(1 for i, p in enumerate(peserta, 1) if p['no_urut'] != i)

        status = 'PASS' if (ap == ep and at == et and apg == epg and askb == eskb
                            and arith == 0 and seq == 0) else 'FAIL'
        validasi_list.append({
            'formasi_id': fid, 'status_validasi': status,
            'selisih_peserta': ap - ep, 'selisih_th': at - et,
            'selisih_pg': apg - epg, 'selisih_skb': askb - eskb,
            'error_aritmetika_skor': arith, 'error_urutan_no': seq,
            'catatan_anomali': None,
        })

    md_lines = text.splitlines()
    n_fixed, rest = fix_pendidikan_wrap(peserta_list, md_lines)
    print(f'  fix pendidikan wrap : {n_fixed} baris direkonstruksi, sisa {len(rest)}')
    # pass 2: fragmen kolom-x
    idx2: dict[str, int] = {}
    for i, l in enumerate(md_lines):
        for m in re.finditer(r'\b(246000\d{11})\b', l):
            idx2.setdefault(m.group(1), i)
    n_fixed2, rest2 = fix_pendidikan_xslice(peserta_list, md_lines, idx2)
    print(f'  fix pendidikan xslice: {n_fixed2} baris, sisa kosong {len(rest2)}')
    for p in rest2[:5]:
        print('    REST:', p['formasi_id'], p['no_peserta'], p['nama'][:40])

    n_jab, n_pend, n_jen, n_sim = ex.write_xlsx(OUT, formasi_list, peserta_list, validasi_list)

    fails = [v for v in validasi_list if v['status_validasi'] != 'PASS']
    empty_meta = sum(1 for f in formasi_list for k in
                     ('kode_jabatan', 'jabatan_formasi', 'kode_lokasi', 'lokasi_formasi', 'jenis_formasi')
                     if not f.get(k))
    empty_pend = sum(1 for p in peserta_list if not p['pendidikan_peserta'])

    print(f'Output: {OUT}')
    print(f'  Rekap_Formasi    : {len(formasi_list)} formasi (empty_meta={empty_meta})')
    print(f'  Data_Peserta     : {len(peserta_list)} peserta (empty_pendidikan={empty_pend})')
    print(f'  Log_Validasi     : {len(validasi_list)} formasi (PASS={len(validasi_list)-len(fails)}, FAIL={len(fails)})')
    print(f'  Rekap_Jabatan    : {n_jab} baris')
    print(f'  Rekap_Pendidikan : {n_pend} baris')
    print(f'  Rekap_Jenjang    : {n_jen} baris')
    print(f'  Simulasi_Skor    : {n_sim} baris')

    tot_kuota = sum(f['kuota_formasi'] for f in formasi_list)
    tot_pes = sum(f.get('jml_peserta', 0) for f in formasi_list)
    tot_hadir = sum(f.get('hadir', 0) for f in formasi_list)
    tot_pg = sum(f.get('lolos_pg_jml', 0) for f in formasi_list)
    tot_skb = sum(f.get('peserta_skb_jml', 0) for f in formasi_list)
    print(f'  TOTAL kuota={tot_kuota} peserta={tot_pes} hadir={tot_hadir} PG={tot_pg} SKB={tot_skb}')

    if anomali:
        print(f'  ANOMALI jumlah-formasi ({len(anomali)}):')
        for a in anomali[:10]:
            print('   ', a)
    if fails:
        print('DETAIL FAIL:')
        for v in fails[:20]:
            print(' ', v)

    # ekspor CSV peserta (SKD only)
    csv_path = OUT.with_suffix('.peserta.csv')
    import csv as _csv
    cols = ['formasi_id', 'kode_instansi', 'instansi', 'kode_jabatan', 'jabatan_formasi',
            'kode_lokasi', 'lokasi_formasi', 'kode_jenis_formasi', 'jenis_formasi',
            'no_urut', 'no_peserta', 'nama', 'pendidikan_peserta', 'tahun_skd',
            'twk', 'tiu', 'tkp', 'total', 'keterangan']
    fmap = {f['formasi_id']: f for f in formasi_list}
    with open(csv_path, 'w', newline='', encoding='utf-8') as fh:
        w = _csv.writer(fh)
        w.writerow(cols)
        for p in peserta_list:
            f = fmap.get(p['formasi_id'], {})
            w.writerow([
                p['formasi_id'], f.get('kode_instansi', ''), f.get('instansi', ''),
                f.get('kode_jabatan', ''), f.get('jabatan_formasi', ''),
                f.get('kode_lokasi', ''), f.get('lokasi_formasi', ''),
                f.get('kode_jenis_formasi', ''), f.get('jenis_formasi', ''),
                p['no_urut'], p['no_peserta'], p['nama'], p['pendidikan_peserta'],
                p['tahun_skd'], p['twk'], p['tiu'], p['tkp'], p['total'], p['keterangan'],
            ])
    print(f'  CSV peserta      : {csv_path}')

    # sanity check lintas sumber: blok 60000249 (Pustakawan) vs CSV sampel lama
    for f in formasi_list:
        if f['kode_lokasi'] == '60000249':
            n = sum(1 for p in peserta_list if p['formasi_id'] == f['formasi_id'])
            print(f"  CHECK 60000249: kuota={f['kuota_formasi']} peserta={n} "
                  f"hadir={f.get('hadir')} PG={f.get('lolos_pg_jml')} SKB={f.get('peserta_skb_jml')} "
                  f"jabatan={f['jabatan_formasi']!r}")
            break


if __name__ == '__main__':
    main()
