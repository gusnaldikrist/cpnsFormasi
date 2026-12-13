---
title: "05 — Draf permintaan informasi publik PPID"
date: 2026-12-06
tags:
  - project/cpnsFormasi
  - measurement/ppid
status: draft
project: cpnsFormasi
---

# 05 — Jalur resmi paralel: permohonan informasi publik

> Kembali ke: [[README|📁 Indeks Pengukuran]]

Jalur PPID dipakai **paralel**, bukan sebagai pengganti capture. Tujuannya mendapatkan angka agregat per formasi yang tidak dikirim ke klien publik, dengan definisi dan periode yang tidak bisa dijawab normatif.

## 5.1 Strategi

1. **BKN (PPID pusat)** — meminta rekapitulasi agregat dari basis data SSCASN. Alamat terverifikasi: Jl. Mayjen Sutoyo No. 12, Jakarta Timur 13640; persuratan@bkn.go.id. Pengajuan online: `https://support-siasn.bkn.go.id/login-as` (tombol "Ajukan Permohonan Informasi Publik").
2. **Instansi penyelenggara** — meminta rekap formasi miliknya sendiri. Ini lebih mungkin dijawab karena data ada di panitia instansi dan sudah dipublikasikan sebagian.
3. **Kanal lain** — surat resmi ke PPID BKN, tembusan KemenPANRB, dan (bila perlu) keberatan/komisi informasi.

Kirim ke BKN lebih dulu; setelah 3 hari kerja, kirim ke 5 instansi dengan kuota terbesar dan 5 dengan rasio tertinggi (lihat `data/estimates/decision_table.csv`).

## 5.2 Prinsip agar tidak dijawab normatif

- Sebut **definisi** (pemilih formasi vs submit vs MS vs hadir).
- Sebut **timestamp** dan **zona waktu**.
- Sebut **kunci baris** dan **field** yang diminta.
- Sebut **format** (CSV/Parquet), bukan "data lengkap".
- Sebut **periode** harian, bukan "terbaru".
- Nyatakan **tanpa data pribadi**.
- Minta **metadata** (tanggal ekstrak, definisi status, versi basis data).
- Tetapkan **cara rekonsiliasi** bila ada perbedaan dengan rilis publik.

## 5.3 Draf surat — BKN

```
Kepada Yth.
Pejabat Pengelola Informasi dan Dokumentasi (PPID)
Badan Kepegawaian Negara (BKN)
Jl. Mayjen Sutoyo No. 12
Jakarta Timur 13640
persuratan@bkn.go.id

Perihal: Permohonan Informasi Publik — Rekapitulasi Agregat Pemilih Formasi
         Seleksi CPNS Tahun Anggaran 2026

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
   (format informasi). Pemohon juga merujuk Pasal 15 (jangka waktu) dan
   Pasal 17 (keberatan).

3. Pokok permohonan
   Kami memohon informasi publik berupa **rekapitulasi agregat** jumlah
   pelamar per formasi pada Seleksi CPNS Tahun Anggaran 2026 yang
   diselenggarakan melalui SSCASN. Kami tidak meminta basis data mentah
   dan tidak meminta data pribadi.

4. Definisi yang diminta (agar tidak multitafsir)
   a. "Pemilih formasi" = pelamar unik yang telah menyimpan pilihan
      formasi pada SSCASN, sebelum atau sesudah submit.
   b. "Submit" = pelamar yang telah menekan "akhiri pendaftaran" dan
      masuk antrean verifikasi.
   c. "MS" = berkas dinyatakan Memenuhi Syarat pada seleksi administrasi.
   d. Satu baris = satu kombinasi:
      instansi × kode jabatan × lokasi formasi × jenis formasi ×
      kualifikasi pendidikan.
   e. Satuan = orang unik; bila satu orang dapat memilih lebih dari satu
      formasi, mohon dijelaskan aturan deduplikasinya.

5. Periode dan timestamp
   a. Snapshot harian pada pukul 11.00 WIB, sejak 27 November 2026
      sampai 21 Desember 2026.
   b. Bila snapshot harian tidak tersedia, minimal:
      (i) 1 Desember 2026 09.49 WIB,
      (ii) 4 Desember 2026 11.00 WIB,
      (iii) 21 Desember 2026 23.59 WIB.
   c. Setiap angka disertai timestamp ekstrak dan zona waktu WIB
      (UTC+07:00).

6. Field yang diminta
   instansi; kode_jabatan; nama_jabatan; lokasi_formasi; jenis_formasi;
   group_pendidikan; nama_pendidikan; jumlah_kebutuhan (kursi);
   jumlah_pemilih_formasi; jumlah_submit; jumlah_MS; tanggal_ekstrak;
   versi_definisi.

7. Format
   a. CSV (UTF-8) atau Parquet; bila hanya tersedia PDF, mohon PDF
      bertabel yang dapat diekstrak, bukan gambar.
   b. Nama kolom persis seperti poin 6; satu baris per formasi.
   c. Sertakan kamus data dan catatan perubahan definisi.

8. Hal yang tidak diminta
   Nama pelamar, NIK, nomor HP, email, alamat, nilai SKD, dan dokumen
   unggahan. Bila nomor peserta disertakan, mohon dipisahkan.

9. Tujuan penggunaan
   Penelitian independen non-komersial untuk mengukur persaingan formasi
   secara berinterval dan menyusun jejak audit. Hasil akan dipublikasikan
   dengan sitasi ke BKN dan tautan ke data mentah agregat.

10. Jangka waktu dan biaya
    Kami memahami jangka waktu 10 hari kerja dan perpanjangan 7 hari
    kerja. Kami siap membayar biaya salinan sesuai standar yang berlaku
    dan mohon rincian biaya sebelum pemrosesan bila ada.

11. Kontak
    [Email] / [No. HP]. Mohon balasan dikirim ke email tersebut.

Atas perhatian dan kerja sama Bapak/Ibu, kami ucapkan terima kasih.

Hormat kami,

[Nama Lengkap]
[NIK]
[Tanggal]
```

## 5.4 Draf surat — instansi

Ganti bagian 3–6 dengan cakupan instansi:

```
3. Pokok permohonan
   Rekapitulasi agregat jumlah pemilih formasi dan submit untuk seluruh
   formasi CPNS Tahun Anggaran 2026 di lingkungan [Nama Instansi],
   sebagaimana diumumkan pada laman resmi instansi.

5. Periode
   Snapshot harian 27 November–21 Desember 2026 pukul 11.00 WIB; minimal
   4 Desember 2026 11.00 WIB dan 21 Desember 2026 23.59 WIB.

6. Field
   kode_jabatan; nama_jabatan; lokasi_formasi; jenis_formasi;
   group_pendidikan; nama_pendidikan; jumlah_kebutuhan;
   jumlah_pemilih_formasi; jumlah_submit; jumlah_MS; tanggal_ekstrak.
```

## 5.5 Tindak lanjut

| Hari kerja | Tindakan |
|:---|:---|
| 0 | Kirim ke PPID BKN via kanal online + arsip PDF surat |
| 3 | Kirim ke 10 instansi prioritas |
| 10 | Bila belum ada balasan, kirim pengingat dan catat |
| 17 | Bila tetap tanpa jawaban, ajukan keberatan (Pasal 17) |
| 40 | Bila keberatan gagal, pertimbangkan sengketa ke Komisi Informasi (Pasal 22) |

Simpan nomor registrasi, tanggal, dan seluruh balasan di `ppid_request` + `data/raw/ppid/`.

## 5.6 Yang tidak boleh diminta

- Akses langsung ke database/SSCASN.
- Seluruh baris transaksi mentah.
- Data pribadi pelamar.
- "Semua data" tanpa field dan periode.
- Angka yang belum ada (mis. hasil SKD sebelum SKD).
