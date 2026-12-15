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

Draf surat lengkap ada di `artifacts/ppid/permintaan-informasi-ppid.md`. Dokumen ini hanya mencatat strategi dan status.

## 5.1 Mengapa jalur ini dipakai

API publik 2026 tidak mengirim jumlah pelamar per formasi. PPID adalah jalur sah untuk meminta **agregat per formasi** tanpa menyentuh data pribadi. Jalur ini berjalan **paralel** dengan capture publik, bukan menggantikannya.

## 5.2 Urutan pengiriman

1. PPID BKN — Jl. Mayjen Sutoyo No. 12, Jakarta Timur 13640; `persuratan@bkn.go.id`; kanal online `https://support-siasn.bkn.go.id/login-as`. **[V]** alamat & kanal.
2. Setelah 3 hari kerja: 5 instansi kuota terbesar dan 5 instansi rasio tertinggi (lihat `data/estimates/decision_table.csv`).
3. Bila lewat 10 hari kerja tanpa jawaban: pengingat; 17 hari: keberatan (Pasal 17 UU 14/2008); 40 hari: pertimbangkan sengketa ke Komisi Informasi (Pasal 22).

## 5.3 Kunci agar tidak dijawab normatif

- Definisi eksplisit: pemilih formasi ≠ submit ≠ MS ≠ hadir SKD.
- Timestamp + zona waktu WIB, snapshot harian, bukan "data terbaru".
- Kunci baris: instansi × kode jabatan × lokasi × jenis formasi × pendidikan.
- Format CSV/Parquet berkam kolom tetap; tanpa PII.
- Minta metadata ekstrak, definisi status, dan versi basis data.

## 5.4 Status

- **[V]** draf surat, alamat, kanal, dan dasar hukum tersusun.
- **[V]** draf surat PPID Kemendagri (benchmark SKD 2024; kanal `ppid@kemendagri.co`, portal lama mati) di `artifacts/ppid/permintaan-informasi-ppid-kemendagri.md`.
- **[A]** pengiriman, nomor registrasi, dan balasan belum ada.
- **[U]** kemungkinan BKN membuka data per formasi sebelum 21 Desember 2026.

## 5.5 Penyimpanan

Simpan nomor registrasi, tanggal kirim, dan seluruh balasan di tabel `ppid_request` serta `data/raw/ppid/`.
