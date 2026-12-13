---
title: "06 — Tabel keputusan berinterval"
date: 2026-12-06
tags:
  - project/cpnsFormasi
  - measurement/decision
status: draft
project: cpnsFormasi
---

# 06 — Keputusan

> Kembali ke: [[README|📁 Indeks Pengukuran]]

## 6.1 Bentuk tabel

Satu baris = satu formasi kandidat, dengan interval. Tidak ada baris tanpa interval.

| Kolom | Isi |
|:---|:---|
| `rank_low` | peringkat berdasarkan `ratio_ci_high` (konservatif) |
| `instansi`, `jabatan`, `lokasi`, `jenis_formasi`, `pendidikan` | kunci baris |
| `kuota` | `Q_f` |
| `n_point`, `n_low`, `n_high` | estimasi pemilih formasi + interval |
| `ratio_point`, `ratio_low`, `ratio_high` | `n/Q` |
| `method` | `direct`, `reconstructed`, `chapman`, `bounds`, `hierarchical`, `allocation` |
| `as_of_wib` | timestamp angka |
| `status` | `solid` (angka langsung), `estimated`, `serial` (interval tumpang tindih) |
| `kill` | kondisi yang membatalkan rekomendasi |

## 6.2 Aturan peringkat

1. Saring formasi yang memenuhi profil pengguna (pendidikan, jenis formasi, lokasi).
2. Urutkan dengan `ratio_ci_high` menaik. Ini optimistis terhadap ketidakpastian: formasi yang batas atasnya rendah lebih aman.
3. Tandai `serial` bila `ratio_ci_low` < `ratio_ci_high` formasi lain di atasnya; jangan klaim peringkat presisi.
4. Pecah seri dengan: kuota lebih besar (lebih toleran), lalu `ratio_point` lebih rendah.
5. Tampilkan `n_high` dan `ratio_high`, bukan hanya `point`.
6. Untuk pengguna dengan satu pilihan, laporkan **P(ratio ≤ 3×)** dan **P(ratio ≤ 10×)** dari posterior, bila model Bayesian dipakai.

## 6.3 Rekomendasi awal (diisi pipeline)

Jalankan:

```bash
make estimate
```

Hasil ada di `data/estimates/decision_table.csv`, ringkasan di `data/estimates/summary.md` dan [[07-hasil-awal]].

**Hasil 4 Desember 2026 (profil S-1/UMUM; angka & run terbaru ada di `data/estimates/summary.json`):**

- Rasio nasional 22 instansi: **4,31 pemilih/kursi** (570.546 / 132.498).
- Instansi paling longgar: Kemenkes 0,96 (0,94–0,97), Kemenhut 1,40 (1,39–1,41), Kemenag 1,44 (1,41–1,47).
- Instansi paling ketat: BSSN 81,69 (80,44–82,94), Kemenkum 51,88 (51,49–52,27), KemenHAM 51,40 (50,96–51,85).
- Shortlist formasi peringkat 1: Kemenhut — Polisi Kehutanan Ahli Pertama — kuota 1.110 — rasio 0,37–0,44. Peringkat 2: Kejaksaan — Jaksa Ahli Pertama — kuota 534 — rasio 1,02–1,18.
- Dari 30 kandidat shortlist, 22 bertanda `serial`; peringkat belum boleh diklaim presisi.

**Penting:** rasio formasi masih **alokasi prior**, karena API publik tidak mengirim jumlah pelamar per formasi. Angka instansi resmi; angka formasi estimasi.

Karena saat ini tidak ada angka langsung per formasi, semua baris shortlist berstatus `estimated` atau `serial`. Jangan menyebutnya "angka BKN per formasi".

## 6.4 Kondisi yang membatalkan rekomendasi

Rekomendasi **batal** bila salah satu terjadi:

1. **Definisi berubah.** `F` diganti `S` atau `P`, atau aturan satu-formasi berubah.
2. **Timestamp basi.** Snapshot lebih dari 72 jam pada fase pendaftaran; rasio bisa berbalik.
3. **Refleksivitas kuat.** Formasi masuk daftar "sepi" yang viral; pertumbuhan > 2× median instansi dalam 48 jam.
4. **Invariant gagal.** `INV-03`, `INV-04`, `INV-06`, `INV-08`, atau `INV-09` merah.
5. **Kuota berubah.** Instansi merevisi `Q_f` atau menutup formasi.
6. **Formasi ditutup/penuh.** Status formasi "ditutup" atau kuota terisi sebelum deadline.
7. **Syarat administratif berubah.** STR, akreditasi, usia, atau IPK direvisi.
8. **Denominator salah.** `Q_f` bukan kuota resmi, atau `Q_f = 0`.
9. **Interaksi tak teramati.** Formasi mensyaratkan penempatan yang tidak tercermin di lokasi (mis. mutasi, masa kerja).
10. **Kalibrasi gagal.** Backtest coverage < 80% pada nominal 80%.

Bila batal, jangan hapus baris; ubah `status = batal` dan tulis alasannya.

## 6.5 Cara membaca untuk pengguna

- "Rasio 1,8" berarti estimasi 1,8 pelamar per kursi, bukan peluang lolos 1/1,8.
- Peluang lolos juga ditentukan passing grade dan peringkat 3×; rasio rendah hanya mengurangi tekanan, bukan menjamin.
- Formasi khusus (disabilitas, Papua, cumlaude) sering "sepi" karena syarat, bukan karena mudah.
- Lonjakan terbesar biasanya terjadi di hari-hari akhir; angka 4 Desember bukan angka final 21 Desember.
- Bila dua formasi intervalnya tumpang tindih, pilih berdasarkan lokasi dan beban kerja, bukan selisih rasio.

## 6.6 Contoh tabel keputusan (format)

| rank_low | formasi | kuota | n_low–n_high | ratio_low–ratio_high | metode | status | kill |
|:--:|:---|--:|:--|:--|:---|:---|:---|
| 1 | [instansi] — [jabatan] — [lokasi] | 2 | 1–4 | 0,5–2,0 | allocation | estimated | naik >2× median |
| 2 | ... | 1 | 1–5 | 1,0–5,0 | hierarchical | serial | kuota direvisi |

Angka di atas adalah **format**, bukan hasil final. Hasil aktual dihasilkan pipeline dan diberi tanggal.
