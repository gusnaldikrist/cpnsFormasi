---
title: "00 — Estimand, kunci baris, denominator"
date: 2026-12-06
tags:
  - project/cpnsFormasi
  - measurement/estimand
status: draft
project: cpnsFormasi
---

# 00 — Definisi estimand

> Kembali ke: [[README|📁 Indeks Pengukuran]]

## 0.1 Pemisahan lima populasi

Jangan mencampur lima hal yang berbeda. Masing-masing punya definisi, waktu, dan kegagalan ukur sendiri.

| Kode | Populasi | Definisi operasional | Sumber angka | Status |
|:---|:---|:---|:---|:---|
| `A` | akun dibuat | akun SSCASN selesai dibuat, belum tentu memilih formasi | rilis BKN (mis. 278.241 per 23 Nov) | [V] untuk total; [A] per formasi |
| `F` | formasi dipilih | pelamar unik yang menyimpan pilihan formasi; **estimand utama** | halaman pilihan formasi (sesi sendiri) atau alokasi | [A] per formasi |
| `S` | resume submit | pelamar yang menekan "akhiri pendaftaran" dan masuk antrean verifikasi | rilis BKN per instansi; PDF/status instansi | [V] agregat; [A] per formasi |
| `P` | lolos administrasi | berkas dinyatakan MS oleh panitia | PDF pengumuman hasil seleksi administrasi | [A] |
| `H` | hadir SKD | peserta yang benar-benar hadir di titik/lokasi/sesi SKD | daftar hadir / berita acara / rekap SKD | [A] |

Rasio pelamar per kursi yang beredar biasanya mencampur `F` (pemilih) dengan `S` (submit) tanpa menyebutnya. Di dokumen ini `F` dan `S` selalu diberi label.

## 0.2 Estimand utama (satu)

> **\(N_f(t_c)\)** = jumlah **pelamar unik** yang telah **memilih formasi \(f\)** dan tercatat di SSCASN pada **\(t_c\) = 21 Desember 2026, 23.59.59 WIB** (batas akhir pendaftaran), pada fase **pendaftaran**, sebelum seleksi administrasi.

Alasan memilih `F` dan bukan `S`:

- `F` adalah angka yang dipakai publik untuk "peminat formasi" dan tersedia lebih awal.
- `S` lebih dekat ke populasi yang benar-benar diproses, tetapi bergantung pada penyelesaian dokumen dan bisa berubah karena pembatalan/validasi.
- `H` paling relevan untuk kompetisi nyata, tetapi baru ada setelah SKD (Februari 2027).

Estimand sekunder, dilaporkan terpisah:

- \(S_f(t_c)\): submit per formasi pada waktu yang sama.
- \(R_f(t_c) = N_f(t_c) / Q_f\): rasio pemilih per kursi; \(Q_f\) = kuota kebutuhan formasi \(f\).
- \(P_f\): jumlah MS; \(H_f\): jumlah hadir SKD. Keduanya untuk validasi eksternal, bukan untuk mengisi `F` secara langsung.

## 0.3 Waktu, fase, dan satuan

- Zona waktu: **WIB (UTC+07:00)**. Semua timestamp disimpan ISO-8601 dengan offset, mis. `2026-12-04T11:00:00+07:00`.
- Fase: `pendaftaran` (27 Nov–21 Des 2026), `seleksi_administrasi`, `skd`, `skb`.
- Satuan: **orang unik**, bukan sesi, bukan akun ganda, bukan klik.
- Aturan deduplikasi [U]: satu orang hanya dapat memiliki satu pilihan formasi aktif per periode. Bila aturan ini salah, \(\sum_f N_f \neq A\) dan total harus dilaporkan sebagai "pemilih formasi", bukan "orang".
- Akun yang memilih lalu membatalkan tanpa memilih ulang: [U] apakah langsung keluar dari `F` atau tetap tercatat. Harus diuji dari definisi resmi.

## 0.4 Kunci baris (granularitas minimal)

Satu baris = satu formasi publik, dengan kunci:

```
instansi × jabatan_kode × lokasi_formasi × jenis_formasi × nama_pendidikan
```

Padanan field API:

| Komponen | Field `spf` | Contoh |
|:---|:---|:---|
| instansi | `instansi` | `Badan Gizi Nasional` |
| jabatan | `jabatan_kode` + `nama_jabatan` | `JP4291044` / `PENELAAH TEKNIS KEBIJAKAN` |
| lokasi | `lokasi_formasi` (string lengkap, termasuk unit kerja) | `Badan Gizi Nasional \| KPPG ... \| Subbagian ...` |
| jenis formasi | `jenis_formasi` | `UMUM`, `PENYANDANG DISABILITAS`, ... |
| pendidikan | `nama_pendidikan` (daftar jurusan) + `group_pendidikan` | `S-1 AKUNTANSI \| ...` |

`id` formasi dipakai sebagai kunci teknis stabil **di dalam satu snapshot**, bukan kunci abadi antar-tahun.

Agregasi yang lebih kasar (instansi, atau instansi × jabatan) hanya boleh dihitung dari baris-baris ini, tidak sebaliknya.

## 0.5 Denominator

Denominator rasio adalah **\(Q_f\) = `jumlah`**, yaitu kuota kebutuhan formasi pada pengumuman resmi, dengan satuan kursi. Bukan:

- jumlah pelamar tahun lalu,
- total kuota instansi,
- jumlah formasi (bukan kursi),
- formasi yang sudah terisi.

Rasio \(R_f\) tidak berdimensi (pelamar per kursi). Untuk agregat instansi:

\[
R_a = \frac{\sum_{f \in a} N_f}{\sum_{f \in a} Q_f}
\]

## 0.6 Yang bukan estimand

- Jumlah akun unik nasional (itu `A`, bukan `F`).
- Jumlah pendaftar yang akan hadir SKD (itu `H`).
- Peluang lolos seseorang (butuh skor, passing grade, dan komposisi pesaing).
- "Peringkat termudah" tanpa interval dan tanpa tanggal.

## 0.7 Kriteria selesai

Estimand dianggap terukur bila:

1. Ada angka `F` per baris pada \(t_c\), **atau** interval yang mencakup nilai sebenarnya dan lebar interval dilaporkan.
2. Setiap angka dapat ditelusuri ke `(raw_sha256, source_url, captured_at, method)`.
3. Total per instansi menjumlah ke rilis resmi pada timestamp yang sama; bila tidak, selisihnya dijelaskan.
4. Tidak ada nomor peserta ganda dalam satu daftar; tidak ada baris formasi ganda dalam satu snapshot.
