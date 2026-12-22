# cpnsFormasi

Pengukuran **jumlah pelamar per formasi CPNS 2026** dan **prediksi probabilistik cutoff SKD** yang dapat diaudit: estimand eksplisit, sumber mentah ber-hash, estimasi berinterval, invariant yang bisa gagal, Empirical Bayes + Monte Carlo, dan jalur PPID paralel.

Bukan scraper angka tunggal. Data publik 2026 hanya memberi **agregat per instansi**; angka per formasi diisi dengan alokasi berinterval dan ditandai sebagai estimasi sampai ada respons server/daftar peserta.

> **Untuk AI Agent / Onboarding Cepat:** baca `AGENTS.md` lalu `docs/AGENT_CONTEXT.md` untuk memahami arsitektur lengkap tanpa menelusuri seluruh codebase.

## Mulai

```bash
make venv
make demo   # pipeline pengukuran 2026 + validasi invariant + pytest
make skd    # pipeline prediksi SKD (EB + Monte Carlo + backtest + shortlist + vault export) + pytest
```

Hasil utama:

- `data/estimates/decision_table.csv` — kandidat berinterval `cpns_measure` (bukan angka final)
- `data/estimates/instance_ratio.csv` — rasio resmi per instansi + CI
- `data/estimates/summary.json` & `summary.md` — profil, jumlah kandidat, status
- `data/cpns.duckdb` — fakta pengukuran 2026 append-only
- `docs/measurement/reference/allocation_2.1.0.json` — artefak prior alokasi terkalibrasi empiris (fallback ke `allocation/1.0.0` bila absen)
- `data/skd/skd_hist.duckdb` — korpus historis SKD zero-PII (2021–2024)
- `data/skd/predictions_2026.csv`, `backtest_report.md`, `summary.md` — prediksi cutoff SKD, kalibrasi LOFO/LOIO, shortlist konservatif

## Dokumen

- Konteks ringkas arsitektur (onboarding agent): `docs/AGENT_CONTEXT.md`
- Indeks & status verifikasi pengukuran: `docs/measurement/README.md`
- Estimand, peta sumber, pipeline, estimasi, validasi, PPID, keputusan: `docs/measurement/00-estimand.md` s.d. `07-hasil-awal.md`
- Spesifikasi prediksi SKD: `.scratch/skd-prediction/spec.md`
- Draf PPID: `artifacts/ppid/permintaan-informasi-ppid.md`

## Batas

Hanya agregat, tanpa PII. Hanya jalur publik dan sesi sah sendiri. Bila angka tidak dikirim ke klien: **tidak tersedia lewat jalur ini**, lalu pindah ke estimasi/PPID.

## Konvensi

Lihat `AGENTS.md` dan `~/vault/AGENTS.md`. Logging wajib ke vault setelah task; jangan commit/push tanpa persetujuan eksplisit.
