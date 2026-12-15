---
title: "Draf permintaan informasi publik PPID — Kemendagri (SKD 2024)"
date: 2026-12-15
tags:
  - project/cpnsFormasi
  - measurement/ppid
status: draft
project: cpnsFormasi
---

# Draf surat — PPID Kemendagri (Hasil SKD CPNS TA 2024)

> Kembali ke: [[README|📁 Indeks Pengukuran]] — draf induk: `permintaan-informasi-ppid.md` (BKN)

## Latar belakang

Benchmark SKD 2024 lintas instansi (lihat `~/vault/01-Projects/CPNS/04-Formasi/Benchmark-SKD-2024/`)
sudah mencakup 8 instansi, tetapi **Kemendagri belum ada**: portal resminya tidak lagi terjangkau
dari lingkungan kerja ini.

| Fakta | Nilai | Sumber |
|:---|:---|:---|
| Formasi CPNS 2024 | 326 kebutuhan | Tirto/Detik (surat Setjen 800.1.2/3928/SJ) |
| Surat pengumuman hasil SKD | Setjen Kemendagri No. 800.1.2/6215/SJ | Tribun, 19 Nov 2024 |
| Peserta berhak SKB (P/L) | 706 orang | Tribun, 19 Nov 2024 |
| Dokumen PPID | 300365809 "HASIL SELEKSI SKD CPNS TAHUN 2024" (terbit 19 Nov 2024); 300370920 "PENGUMUMAN KELULUSAN SKD CPNS 2024" (terbit 24 Des 2024) | indeks pencarian |

Status kanal per 15 Des 2026: `ppid.kemendagri.go.id` **NXDOMAIN**; `infocasn.kemendagri.go.id`
hanya menampilkan halaman proxy default; portal baru `ppid.kemendagri.co` statis (tanpa repositori
dokumen); tidak ada snapshot Wayback; mirror Scribd hanya berisi pengumuman formasi (800.1.2/3928/SJ).

**Kanal yang terverifikasi hidup:** email `ppid@kemendagri.co`, hotline 0823-3145-2027,
formulir online `https://ppid.kemendagri.co/permohonan.html` (10 hari kerja; gratis; fotokopi
Rp 150/lembar).

## Draf surat

```
Kepada Yth.
Pejabat Pengelola Informasi dan Dokumentasi (PPID)
Kementerian Dalam Negeri
Jalan Merdeka Utara No. 7, Gambir, Jakarta Pusat 10110
ppid@kemendagri.co

Perihal: Permohonan Informasi Publik — Hasil SKD CPNS Tahun Anggaran
         2024 (Pengumuman Sekretariat Jenderal Kemendagri
         Nomor 800.1.2/6215/SJ)

Dengan hormat,

1. Identitas Pemohon
   Nama        : [Nama Lengkap]
   NIK         : [NIK]
   Alamat      : [Alamat lengkap]
   Email       : [Email]
   No. HP/WA   : [Nomor]

2. Dasar permohonan
   Pasal 7 dan Pasal 10 Undang-Undang Nomor 14 Tahun 2008 tentang
   Keterbukaan Informasi Publik; Pasal 11 (isi permohonan) dan Pasal 13
   (format informasi). Pemohon merujuk dokumen yang telah dipublikasikan
   PPID: "HASIL SELEKSI SKD CPNS TAHUN 2024" (nomor dokumen 300365809,
   terbit 19 November 2024) dan "PENGUMUMAN KELULUSAN SKD CPNS 2024"
   (nomor dokumen 300370920, terbit 24 Desember 2024).

3. Pokok permohonan
   a. Salinan berkas pengumuman hasil SKD CPNS TA 2024 beserta
      lampirannya (Pengumuman Sekretariat Jenderal Nomor
      800.1.2/6215/SJ), karena kanal resminya tidak lagi terjangkau
      (infocasn.kemendagri.go.id tidak aktif dan
      ppid.kemendagri.go.id tidak resolve).
   b. Bila memungkinkan, rekapitulasi agregat per formasi dalam format
      CSV dengan kolom seperti poin 5, sehingga dapat direkap silang
      terhadap rilis BKN.

4. Definisi yang diminta (agar tidak multitafsir)
   a. "Hadir" = peserta yang benar-benar mengikuti SKD CAT.
   b. Kode P/L = lulus SKD dan berhak mengikuti SKB; P = lulus SKD;
      TL = tidak lulus; TH = tidak hadir.
   c. "Lolos passing grade" = peserta hadir yang nilai totalnya melampaui
      nilai ambang batas jabatan yang berlaku.
   d. Satu baris = satu kombinasi:
      instansi × kode jabatan × lokasi formasi × jenis formasi ×
      jenjang/kualifikasi pendidikan.

5. Field yang diminta (satu baris per formasi)
   kode_instansi; instansi; kode_jabatan; jabatan_formasi;
   lokasi_formasi; kota_kab_formasi; jenis_formasi;
   jenjang_pendidikan; pendidikan_syarat; kuota_formasi;
   jml_peserta; hadir; tidak_hadir; skd_2023; skd_2024;
   lolos_pg_jml; peserta_skb_jml;
   nilai_max_total; nilai_min_total; nilai_max_pg; nilai_min_pg.
   c. Opsional (bila tersedia): tabel peserta anonim dengan kolom
      formasi_id; tahun_skd; twk; tiu; tkp; total; keterangan.

6. Format
   a. CSV (UTF-8) atau Parquet; kolom persis seperti poin 5.
   b. Sertakan kamus data, definisi status, dan tanggal ekstrak.

7. Hal yang tidak diminta
   Nama peserta, NIK, nomor peserta, dan dokumen unggahan.

8. Tujuan penggunaan
   Penelitian independen non-komersial: benchmark sebaran nilai dan
   keketatan SKD 2024 lintas instansi sebagai acuan target skor SKD
   2026, dengan jejak audit ke sumber resmi.

9. Jangka waktu dan biaya
   Kami memahami jangka waktu 10 hari kerja dan perpanjangan maksimal
   7 hari kerja sesuai panduan PPID, serta biaya sesuai ketentuan
   (fotokopi Rp 150/lembar bila berlaku).

10. Kontak
    [Email] / [No. HP]. Mohon balasan dikirim ke email tersebut.

Atas perhatian dan kerja sama Bapak/Ibu, kami ucapkan terima kasih.

Hormat kami,

[Nama Lengkap]
[NIK]
[Tanggal]
```

## Tindak lanjut

1. **Update 15 Des 2026:** dokumen ditemukan via mirror **DocShare (WPS) 329114**
   (`Pengumuman_Hasil_Seleksi_Kompetensi_Dasar_dan_Peserta_yang_Berhak.pdf`, 723 hal /
   33,7 MB); 60 halaman preview + metadata tersimpan di
   [[_Raw-Sources/skd-2024/skd-kemendagri-2024-extract|skd-kemendagri-2024-extract]].
   Unduh penuh butuh login WPS (`https://ap.wps.com/l/cbCaimJR33RhVuGE`) — surat PPID di
   bawah tetap relevan bila mirror tidak bisa diunduh penuh.
2. Kirim surat via email `ppid@kemendagri.co` dan/atau formulir
   `https://ppid.kemendagri.co/permohonan.html`; arsip surat di `data/raw/ppid/`.
3. Bila lampiran PDF penuh diterima → konversi ke workbook `Hasil_SKD_Kemendagri_2024.xlsx`
   (pola adapter `bkn-skd-to-xlsx` yang dipakai 12 workbook lain; struktur lampiran sudah
   dikonfirmasi sama: rekapitulasi per formasi + tabel peserta TWK/TIU/TKP/Total/Keterangan) →
   `make skd-ingest` → isi bagian 4 catatan
   [[04-Formasi/Benchmark-SKD-2024/Benchmark-SKD-2024-Kemendagri|Benchmark-SKD-2024-Kemendagri]].
4. Bila PPID hanya bisa memberi agregat per formasi (bukan peserta) → cukup untuk
   rasio keketatan; sebaran nilai tetap perlu lampiran peserta.