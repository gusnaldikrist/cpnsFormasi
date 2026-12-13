---
title: "04 — Invariant dan validasi eksternal"
date: 2026-12-06
tags:
  - project/cpnsFormasi
  - measurement/validation
status: draft
project: cpnsFormasi
---

# 04 — Uji kebenaran

> Kembali ke: [[README|📁 Indeks Pengukuran]]

Tes di sini dirancang **bisa gagal**. Tes yang selalu hijau berarti tidak menguji apa pun.

## 4.1 Invariant yang harus runtuh bila data salah

| ID | Invariant | Level | Bila gagal |
|:---|:---|:---|:---|
| `INV-01` | Satu snapshot tidak punya baris formasi ganda pada kunci `instansi × jabatan_kode × lokasi_formasi × jenis_formasi × nama_pendidikan` | snapshot | karantina snapshot; cek duplikasi API |
| `INV-02` | Σ`jumlah` per snapshot = Σ kuota resmi instansi yang tercakup | snapshot | rekonsiliasi dengan lampiran resmi |
| `INV-03` | Σ pelamar per instansi = total resmi pada `as_of` yang sama | agregat | jangan estimasi; cari selisih |
| `INV-04` | `submit <= pelamar` untuk setiap instansi dan waktu | agregat | tukar label atau perbaiki parse |
| `INV-05` | Total pelamar monoton tidak menurun antar-rilis | time series | tandai revisi/definisi berubah |
| `INV-06` | Tidak ada nomor peserta ganda dalam satu daftar | daftar peserta | karantina daftar |
| `INV-07` | Jumlah baris daftar = jumlah nomor unik | daftar peserta | karantina halaman |
| `INV-08` | `P_f <= N_f`, `H_f <= N_f`, `H_f <= 3Q_f` | estimasi | hentikan run |
| `INV-09` | `ci_low <= point <= ci_high`, `ci_high <= N_a` | estimasi | hentikan run |
| `INV-10` | Σ share estimasi per instansi = 1 (±1e-9) dan Σ point = N_a (±1) | estimasi | normalisasi ulang / hentikan |
| `INV-11` | Setiap fakta punya `sha256_raw`, `source_url`, `captured_at`, `method` | semua | tolak baris |
| `INV-12` | `captured_at` memiliki offset +07:00 atau UTC yang eksplisit | semua | tolak baris |
| `INV-13` | Tidak ada kolom PII terlarang (NIK, nama, HP, email) di tabel fakta | semua | redaksi |
| `INV-14` | Rasio yang dilaporkan = point / `jumlah` yang sama baris | keputusan | hitung ulang |
| `INV-15` | Formasi dengan `jumlah = 0` tidak masuk denominator | keputusan | keluarkan |

Implementasi pandera ada di `src/cpns_measure/schemas.py`, dijalankan oleh `tests/test_invariants.py` dan `make validate`. Contoh kontrak:

```python
formation_schema = DataFrameSchema({
    "snapshot_id": Column(str, Check.str_length(min_value=8)),
    "formation_key": Column(str, Check.str_length(min_value=10), unique=True),
    "jumlah": Column("int64", Check.ge(0)),
    "captured_at": Column("datetime64[ns, UTC]"),
    "sha256_raw": Column(str, Check.str_matches(r"^[0-9a-f]{64}$")),
})
```

Status implementasi per 2026-12-06: `INV-01`–`INV-15` sudah dijalankan `validate.py` dan semuanya hijau pada run demo. `INV-08` untuk `P_f`/`H_f` dan `INV-12` (offset eksplisit, saat ini dicek lewat rentang tanggal) menunggu tabel peserta terisi; `INV-13` saat ini memeriksa nama kolom fakta, bukan isi sel.

Tes juga mencakup **mutasi** (`tests/test_mutation.py`): salin DataFrame, rusak satu invariant, pastikan validator gagal. Tanpa tes mutasi, validator bisa saja tidak terpasang.

## 4.2 Tes unit estimator

- Chapman: \(n_1=n_2=m=10\) → \(\hat N \approx 10\); \(m=0\) → finite, `ci_low >= max(n1,n2)`; simetris terhadap pertukaran daftar.
- Bounds: kasus mustahil (`P_f > N_a`) harus melempar error.
- Alokasi: Σ point = total; semua share > 0; CI melebar saat total naik dan menyempit saat `alpha_0` naik.
- Determinisme: seed sama → output sama; `inputs_hash` berubah bila input berubah.

## 4.3 Validasi di luar diriku

Urutan, dari yang paling murah:

1. **Closure dengan rilis resmi.** Setiap total per instansi harus sama persis dengan rilis pada timestamp yang sama. Bila rilis hanya gambar, dua orang mentranskripsi terpisah; selisih > 0 = buka ulang.
2. **Replikasi HAR pihak lain.** Minta satu orang dengan akun sendiri menjalankan `capture_authenticated` pada jam yang sama. Bandingkan field, bukan screenshot. Bila angka berbeda jauh, cek cache/definisi.
3. **Snapshot Wayback.** Simpan CDX + snapshot halaman rilis; bandingkan dengan capture sendiri. Wayback yang tidak punya halaman formasi tetap berguna untuk rilis agregat.
4. **Pra-registrasi prediksi.** Sebelum rilis berikutnya, kunci `estimate` dengan `run_id`, hash input, dan waktu. Setelah rilis, hitung error dan coverage. Jangan mengubah model di tengah tanpa mencatat.
5. **Ekstraksi buta orang kedua.** Dua ekstraktor independent atas PDF yang sama; hitung disagreement per halaman/nomor. Ambang: 0 duplikat, ≤0,1% baris berbeda; di atas itu, adjudikasi.
6. **Re-run pipeline oleh orang lain dari artefak mentah.** Hanya `data/raw/` + skema + kode; harus menghasilkan `inputs_hash` yang sama dan angka yang sama. Bila tidak, ada ketergantungan tersembunyi.

## 4.4 Validasi dengan realisasi tahap lanjut

Setelah Januari–Februari 2027:

- Bandingkan `P_f` (MS) dengan `N_f` yang diestimasi: `P/N` harus ≤1.
- Bandingkan `H_f` dengan `N_f`: `H/N` ≤1; jika `H_f` mendekati `3Q_f`, estimasi `N_f` di bawah `3Q_f` hampir pasti salah.
- Uji rank correlation estimasi final vs `H_f`; laporkan, bukan hanya cerita sukses.
- Bila formasi dengan estimasi "sepi" justru `H_f = 3Q_f`, tandai kegagalan model dan periksa refleksivitas.

## 4.5 Kriteria lulus

Pipeline boleh menghasilkan rekomendasi hanya bila:

- semua `INV-01`–`INV-15` hijau (atau penyimpangan dijelaskan tertulis),
- coverage interval pada backtest ≥ 80% untuk nominal 80%,
- tidak ada formasi dalam shortlist yang `ci_low`/`ci_high` melewati batas kewajaran (mis. `ci_low > N_a`),
- dua orang menyetujui definisi estimand dan timestamp.
