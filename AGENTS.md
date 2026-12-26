# AGENTS.md — Konvensi Proyek cpnsFormasi

> Baca juga: `~/AGENTS.md` (kontrak global), `~/dev/AGENTS.md` (peta portofolio), `~/vault/AGENTS.md` (vault).
> Vault hub: `~/vault/01-Projects/cpnsFormasi/index.md` · Domain CPNS (zero-code): `~/vault/01-Projects/CPNS/index.md`

## 0. Konteks

Kode & pipeline di `~/dev/cpnsFormasi`; logging/dokumentasi di `~/vault/01-Projects/cpnsFormasi/`. Hub vault memakai `index.md` (bukan `spec.md`). Proyek ini mengekspor hasil ke domain CPNS (`04-Formasi/Prediksi-SKD-2026.md`) dan merekam log ke vault.

## 1. Struktur

- `src/cpns_measure/` — pengukuran pelamar/formasi 2026; `src/cpns_skd/` — prediksi SKD (EB + Monte Carlo).
- `tests/` — pytest (~210+ tes); `schema/`, `pyproject.toml`, `Makefile`.
- `docs/` — spesifikasi & audit; `docs/AGENT_CONTEXT.md` = ringkasan arsitektur on-demand (~14 KB, cek snapshot/tanggal).
- `.agents/` — aturan & workflow lokal (`vault-logging.md`, `git-convention.md`, `code-style.md`, `workflows/new-feature.md`).
- `data/` — **Tier 3, di-ignore git & search**: `cpns.duckdb`, `skd/skd_hist.duckdb`, `data/raw/spf/*.json` (3×67 MB), `data/skd/*.md` (26.8/23.7 MB), `data/estimates*` (4 folder × ~18 MB).

## 2. Aturan Utama

1. **Logging wajib ke vault** setelah task/sesi — lihat `.agents/rules/vault-logging.md` (format kanonik).
2. **Frontmatter YAML** wajib di note vault (title/date/tags/status/project; tambah `updated` untuk living doc).
3. **Wikilink** `[[...]]` untuk tautan dalam vault; dilarang `file:///...`. Rujukan ke kode pakai path `~/dev/...`.
4. **Git:** Conventional Commits, branch `feat/x`/`fix/x`, atomic, jangan force push ke `main`. **Tanpa persetujuan eksplisit user, JANGAN commit/push.**
5. **Zero PII:** kolom `nama`, `no_peserta`, `nomor_peserta`, `nama_peserta` wajib dibuang di memori dan dilarang masuk DuckDB, CSV/Parquet, log, atau ekspor vault.
6. **Data Tier 3:** jangan baca file besar utuh; pakai `rg -n`/head/query. Jangan `rg -uuu`; `data/` sudah di-ignore.
7. **Ekspor vault** hanya ke file yang disepakati (mis. `~/vault/01-Projects/CPNS/04-Formasi/Prediksi-SKD-2026.md`); artefak staging di `~/dokumen/` (lihat `~/dokumen/README.md`).

## 3. Perintah Penting (lihat `Makefile`)

```bash
make venv       # siapkan .venv
make demo       # pipeline pengukuran 2026 + invariant + pytest
make skd        # ingest SKD + EDA + backtest + prediksi + shortlist + test
.venv/bin/python -m pytest -q   # tes langsung
```

## 4. Gotchas

- `data/estimates/` dan `data/estimates_ext2026/` dipakai default oleh `cpns_skd/constants.py`; versi lain (`estimates_2.2.0`, `_v4`) arsip/eksperimen — cek referensi sebelum menghapus.
- `allocation/*` berversi (`2.2.0`, `3.0.0`, `4.0.0`, fallback `1.0.0`); jangan ubah artefak referensi tanpa memperbarui spesifikasi/audit.
- Beberapa tes memakai `tmp_path`; jangan arahkan output ke `vault/` saat tes.
- Export vault dapat menimpa `Prediksi-SKD-2026.md`; cek diff sebelum commit (butuh approval).

## 5. Rujukan

| Tujuan | Lokasi |
|---|---|
| Onboarding cepat | `docs/AGENT_CONTEXT.md` |
| Indeks pengukuran | `docs/measurement/README.md` |
| Aturan agent proyek | `AGENTS.md` (file ini) + `.agents/rules/*` |
| Hub vault | `~/vault/01-Projects/cpnsFormasi/index.md` |
| Logging kanonik | `.agents/rules/vault-logging.md` |
