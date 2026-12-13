# cpnsFormasi

Pengukuran **jumlah pelamar per formasi CPNS 2026** yang dapat diaudit: estimand eksplisit, sumber mentah ber-hash, estimasi berinterval, invariant yang bisa gagal, dan jalur PPID paralel.

Bukan scraper angka tunggal. Data publik 2026 hanya memberi **agregat per instansi**; angka per formasi diisi dengan alokasi berinterval dan ditandai sebagai estimasi sampai ada respons server/daftar peserta.

## Mulai

```bash
make venv
make demo
```

Hasil:

- `data/estimates/decision_table.csv` — kandidat berinterval (bukan angka final)
- `data/estimates/instance_ratio.csv` — rasio resmi per instansi + CI
- `data/estimates/summary.json` — profil, jumlah kandidat, status
- `data/cpns.duckdb` — fakta append-only

## Dokumen

- Indeks & status verifikasi: `docs/measurement/README.md`
- Estimand: `docs/measurement/00-estimand.md`
- Peta sumber: `docs/measurement/01-source-map.md`
- Pipeline: `docs/measurement/02-pipeline.md`
- Estimasi: `docs/measurement/03-estimation.md`
- Validasi: `docs/measurement/04-validation.md`
- Draf PPID: `artifacts/ppid/permintaan-informasi-ppid.md`
- Keputusan: `docs/measurement/06-decision.md`

## Batas

Hanya agregat, tanpa PII. Hanya jalur publik dan sesi sah sendiri. Bila angka tidak dikirim ke klien: **tidak tersedia lewat jalur ini**, lalu pindah ke estimasi/PPID.

## Konvensi

Lihat `AGENTS.md` dan `~/vault/AGENTS.md`. Logging wajib ke vault setelah task.
