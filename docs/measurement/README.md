---
title: Pengukuran Pelamar per Formasi CPNS 2026
date: 2026-12-06
tags:
  - project/cpnsFormasi
  - measurement
status: draft
project: cpnsFormasi
---

# Pengukuran Pelamar per Formasi CPNS 2026

> Kembali ke: [[../../index|📁 Ringkasan Proyek]]

Dokumen ini memperlakukan "jumlah pelamar per formasi" sebagai **masalah pengukuran**, bukan angka tunggal yang di-scrape. Setiap langkah diberi status verifikasi:

- **[V]** bisa diverifikasi sekarang, dengan artefak mentah di `data/raw/` dan hash.
- **[A]** butuh artefak yang belum ada (HAR sesi sendiri, PDF hasil seleksi, daftar peserta SKD).
- **[U]** asumsi yang harus diuji; boleh dipakai sementara, tidak boleh jadi klaim.

## Urutan dokumen

1. [[00-estimand|00 — Estimand, kunci baris, denominator]]
2. [[01-source-map|01 — Peta sumber dan sumber yang harus ditolak]]
3. [[02-pipeline|02 — Pipeline capture, ekstraksi, penyimpanan]]
4. [[03-estimation|03 — Estimasi berinterval, bukan angka palsu presisi]]
5. [[04-validation|04 — Invariant, tes pandera, validasi eksternal]]
6. [[05-ppid-request|05 — Draf permintaan informasi publik PPID]]
7. [[06-decision|06 — Tabel keputusan berinterval dan kondisi batal]]
8. [[07-hasil-awal|07 — Hasil awal 4 Desember 2026 (contoh jalan)]]

## Batas keras

- Hanya **data agregat**; tanpa nama, NIK, nomor HP, atau dokumen pribadi (UU PDP 27/2022).
- Hanya jalur **publik** dan **sesi sah sendiri**; tanpa enumerasi ID aplikasi orang lain, tanpa melewati login/otorisasi (UU ITE Pasal 30).
- Bila server tidak mengirim angka ke klien, tulis **"tidak tersedia lewat jalur ini"** lalu pindah jalur. Tidak ada angka karangan.
- Semua klaim tentang isi situs dipisahkan menjadi **terverifikasi** atau **asumsi**.

## Ringkasan temuan verifikasi 2026-12-06

**[V]** Kontrak publik `sscasn.bkn.go.id/daftar-formasi` memanggil `https://api-rekrutmen.bkn.go.id/portal/api/spf/{event_id}`. Respons berisi 21.429 baris formasi untuk 22 instansi, dengan field `jumlah` (kuota) tetapi **tanpa field jumlah pelamar**. Jumlah kuota 22 instansi = 132.498, sama dengan rekap media yang mengutip pengumuman instansi.

**[V]** BKN merilis agregat pelamar **per instansi** (bukan per formasi) per 4 Desember 2026 11.00 WIB: 570.546 pemilih formasi, 191.426 submit, 22 instansi.

**[V] 2026-12-07 (sesi sah):** kaskade read-only `seleksi/*.json` pasca-login (tanpa memulai pendaftaran) juga tanpa field pelamar — baris formasi hanya `jumlah` (kuota) + penghasilan/ipk/toefl. Jalur "halaman pilih formasi setelah login" tutup.

**[V] 2026-12-11:** wizard walk sesi sah (melanjutkan draft Pustakawan Ahli Pertama × Kemendiktisaintek, tanpa finalisasi): panel tahap 1–4 berisi 0 kata "pelamar"; panel formasi hanya "Kuota Formasi". Recapture publik: 28.683 baris / 23 instansi / kuota 142.954 — Kemendiktisaintek masuk pasca-capture 6–7 Des; formasi draft user ada di publik dengan jumlah 2, sama dengan angka wizard.

**[A]** Angka per formasi saat pendaftaran: sisa jalur = PDF hasil seleksi administrasi & daftar peserta SKD setelah Januari–Februari 2027, dan permintaan PPID.

**Konsekuensi:** untuk formasi tanpa angka langsung, estimand diisi dengan **alokasi berinterval** dari total instansi + kuota formasi, bukan angka titik. Rekomendasi memakai batas bawah/atas rasio, bukan peringkat presisi.

## Artefak

- Skema: `schema/schema.sql`
- Capture & parse: `src/cpns_measure/`
- Tes invariant: `tests/`
- Draf PPID: `artifacts/ppid/permintaan-informasi-ppid.md`
- Tabel keputusan: `data/estimates/decision_table.csv` (dihasilkan pipeline)

## Matriks status per langkah

| Langkah | Status | Dasar |
|:--|:--|:--|
| 1. Estimand | **[V]** definisi; **[U]** aturan satu-formasi & definisi batal | dokumen 00 |
| 2. Peta sumber | **[V]** sumber publik & kontrak; **[A]** sesi/PDF; **[U]** field pelamar | dokumen 01 |
| 3. Pipeline | **[V]** capture/parse/skema; **[A]** capture sesi; **[U]** OCR layout | dokumen 02 + kode |
| 4. Estimasi | **[V]** kode interval; **[A]** data kalibrasi; **[U]** bobot prior & refleksivitas | dokumen 03 |
| 5. Validasi | **[V]** invariant pandera; **[A]** validasi eksternal; **[U]** coverage | dokumen 04 + tes |
| 6. PPID | **[V]** alamat/kanal; **[A]** pengiriman & nomor registrasi | dokumen 05 |
| 7. Keputusan | **[V]** tabel berinterval; **[U]** rekomendasi final | dokumen 06/07 |

