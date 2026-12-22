---
title: "02 — Pipeline capture, ekstraksi, penyimpanan"
date: 2026-12-06
tags:
  - project/cpnsFormasi
  - measurement/pipeline
status: draft
project: cpnsFormasi
---

# 02 — Pipeline

> Kembali ke: [[README|📁 Indeks Pengukuran]]

Prinsip: **raw dulu, parse kemudian, angka terakhir**. Setiap tahap punya hash dan bisa diulang tanpa menyentuh sumber.

## 2.1 Alur

```
capture (httpx/Playwright/mitmproxy)
  → data/raw/<source>/<UTC>_<slug>.<ext> + sha256
  → manifest.jsonl (append-only)
  → parse (versi parser dicatat)
  → data/processed/<snapshot_id>/<table>.parquet
  → load DuckDB (insert-only, snapshot_id)
  → estimate (run_id, inputs_hash)
  → validate (pandera)
  → decision_table.csv + laporan
```

Aturan:

- File `data/raw/` **tidak pernah ditimpa**. Nama mengandung UTC dan hash pendek; isi diverifikasi ulang sebelum parse.
- `data/processed/` boleh dibangun ulang; `data/estimates/` selalu menyimpan `run_id` dan `inputs_hash`.
- Semua tabel punya `snapshot_id`, `captured_at`, `source_url`, `sha256_raw`, `method`, `parser_version`.
- Tidak ada `UPDATE` pada fakta; koreksi = snapshot baru + baris `supersedes_id`.
- Kolom PII: tidak ada. Header `Cookie`/`Authorization` di-redact dari HAR.

## 2.2 Capture

### a. API publik (httpx)

```bash
.venv/bin/python -m cpns_measure.capture_public_formasi \
  --event-id 01a1f6d0-b9de-7098-8ffc-ea929f5ad285 \
  --out data/raw/spf \
  --user-agent "cpnsFormasi-research/0.1 (contact: you@example.org)"
```

Perilaku skrip:

- `GET /portal/api/event` lebih dulu; validasi event ada.
- Satu `GET /portal/api/spf/{event}`; simpan `Content-Type`, status, `captured_at` (WIB + UTC), sha256.
- Hormati `Retry-After`; backoff eksponensial pada 403/429/5xx.
- Jika `content-type` bukan JSON atau schema berubah: simpan tetap sebagai `*.bin` dan gagalkan parse, **jangan** menebak.
- Idempoten di tingkat data: snapshot dengan hash sama tidak menambah baris fakta; file raw baru tetap disimpan sebagai bukti capture.

Cron harian (contoh, 2×/hari pada jam tidak sibuk):

```cron
17 6,18 * * * cd /home/ubuntu/dev/cpnsFormasi && .venv/bin/python -m cpns_measure.capture_public_formasi --event-id 01a1f6d0-b9de-7098-8ffc-ea929f5ad285 --out data/raw/spf >> artifacts/capture.log 2>&1
```

### b. Sesi sendiri (Playwright, hanya bila angka pelamar memang dikirim)

1. Login manual di browser, simpan `storage_state`:

```bash
.venv/bin/playwright install chromium
.venv/bin/python -m cpns_measure.login_state --out .secrets/storage_state.json
```

2. Rekam halaman pilih formasi + respons jaringan:

```bash
.venv/bin/python -m cpns_measure.capture_authenticated \
  --storage-state .secrets/storage_state.json \
  --url "https://daftar-sscasn.bkn.go.id/<jalur-pilih-formasi>" \
  --out data/raw/session
```

Skrip menyimpan:

- `*.har` (header sensitif di-redact),
- `*.html` (DOM setelah render),
- `*.jsonl` respons `api-*` yang mengandung kata `pelamar`/`formasi`,
- `capture_meta.json` berisi versi browser, viewport, timestamp, URL final.

Bila halaman **tidak** memuat `jumlah_pelamar` sama sekali, tulis di `capture_meta.json`:

```json
{"applicant_count_available": false, "note": "tidak tersedia lewat jalur ini"}
```

dan jangan mengarang kolom.

### c. mitmproxy (alternatif)

```bash
mitmproxy --save-stream-file artifacts/session.mitm --set save_stream_file=artifacts/session.mitm
```

Setelah sesi, ekspor `har`/`jsonl` dengan filter host `api-rekrutmen.bkn.go.id` dan `daftar-sscasn.bkn.go.id`. Hanya untuk sesi sendiri.

## 2.3 Ekstraksi PDF

Urutan: teks dulu, OCR hanya bila teks tidak memadai.

```bash
pdftotext -layout -enc UTF-8 pengumuman.pdf - \
  | .venv/bin/python -m cpns_measure.parse_result_pdf --stdin --out data/processed/hasil.csv
```

Fallback `pdfplumber` (bila `pdftotext` tidak ada):

```bash
.venv/bin/python -m cpns_measure.parse_result_pdf --pdf pengumuman.pdf
```

Fallback OCR (halaman hasil scan):

```bash
pdftoppm -r 300 -png pengumuman.pdf /tmp/hal
for f in /tmp/hal-*.png; do tesseract "$f" stdout -l ind --psm 6; done \
  | .venv/bin/python -m cpns_measure.parse_result_pdf --stdin --ocr
```

Aturan ekstraksi:

- Kenali header formasi (`Instansi`, `Jabatan`, `Lokasi`, `Jenis Formasi`, `Pendidikan`) sebagai state; nomor peserta di bawah header milik formasi itu.
- Nomor peserta dinormalisasi (strip spasi/tanda baca), harus unik per daftar.
- Status `MS`/`TMS`/`L`/`TL` disimpan bila ada; nama dibuang.
- Halaman yang gagal parse masuk `quarantine_pages` dengan nomor halaman; tidak diisi manual tanpa catatan.
- Hasil selalu menyertakan `page`, `bbox` (bila ada), dan `parser_version`.

## 2.4 Rekonstruksi hitungan dari daftar nomor peserta

`parse_result_pdf` mengeluarkan tabel baris:

```
list_id, formation_key, nomor_peserta, status, page, parser_version
```

Agregat:

```sql
SELECT list_id, formation_key, count(DISTINCT nomor_peserta) AS n
FROM participant_row
GROUP BY 1, 2;
```

Uji wajib: `count(*) = count(DISTINCT nomor_peserta)` per `list_id`. Bila gagal, daftar tidak boleh dipakai.

## 2.5 Penyimpanan

- Format: Parquet (kolom) + DuckDB (query). Jangan CSV untuk fakta.
- Skema: `schema/schema.sql`; jalankan:

```bash
.venv/bin/python -m cpns_measure.init_db --db data/cpns.duckdb --schema schema/schema.sql
```

- Tabel fakta: `source`, `snapshot`, `formation_snapshot`, `official_aggregate`, `participant_row`, `estimate`, `invariant_result`, `ppid_request`, `decision`.
- `snapshot.sha256_raw` + `byte_size` + `content_type` wajib.
- View `v_latest_formation` hanya mengambil snapshot `status='ok'` terakhir per `event_id`.
- Backup harian `data/cpns.duckdb` + `data/raw/` ke direktori di luar repo; uji restore kuartalan.

## 2.6 Penanganan kegagalan

| Gejala | Tindakan |
|:---|:---|
| `403 bot access not allowed` | berhenti, backoff 15–60 menit, turunkan laju; jangan ganti IP |
| JSON valid tetapi field hilang | simpan, tandai `schema_drift`, parse gagal terkontrol |
| PDF tidak punya layer teks | OCR; catat `ocr=true`, kualitas halaman |
| Nomor peserta ganda | gagalkan agregat, periksa kolom/halaman |
| Total instansi ≠ rilis resmi | jangan estimasi; buka tiket rekonsiliasi |
| Snapshot lebih tua dari rilis | estimasi diberi label `stale`, bukan final |

## 2.7 Perintah lengkap

```bash
make capture       # capture publik
make parse         # parse snapshot terbaru (alias: ingest)
make validate      # invariant pandera
make estimate      # interval + decision table (allocation/3.0.0, fallback 1.0.0)
make calibrate-allocation  # bangun ulang artefak allocation/3.0.0 (+ 3.0.0-ext2026 bila benchmark tersedia)
make test          # unit + invariant
```

Perintah tidak menimpa raw; capture baru selalu menjadi file baru dengan hash.
