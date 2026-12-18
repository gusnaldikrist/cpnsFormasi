# Agent Context Pack — `cpnsFormasi`

> **Tujuan dokumen ini:** Memberikan pemahaman operasional lengkap tentang proyek `cpnsFormasi` kepada agent lain **tanpa perlu menelusuri codebase** terlebih dahulu.
> **Snapshot acuan:** 2026-12-18 (`feat/skd-prediction`). Untuk aturan gaya kode, Git, dan logging wajib ke vault, baca juga `AGENTS.md` dan `~/vault/AGENTS.md`.

---

## 1. Masalah Inti & Batas Kepatuhan (Non-Negotiable)

1. **Keterbatasan sumber data publik 2026:** Endpoint publik SSCASN (`/portal/api/spf/{event_id}`) dan API sesi login sah (`seleksi/*.json` + wizard UI) hanya mengirim `jumlah` (**kuota kursi**), bukan jumlah pelamar per formasi. Rilis resmi BKN hanya memberi agregat **per instansi**.
2. **Solusi dua subsistem berbasis interval & probabilitas:**
   - `src/cpns_measure/`: Alokasi pelamar berinterval per formasi dari total resmi instansi + proyeksi ke penutupan pendaftaran (`2026-12-21T23:59:59+07:00`).
   - `src/cpns_skd/`: Prediksi probabilistik cutoff SKD 2026 ($C_{j,w}$) melalui Hierarchical Empirical Bayes + simulasi Monte Carlo (10.000 iterasi) untuk 191 target `UMUM` + `Exact S-1 Ilmu Perpustakaan = Ya`.
3. **Guardrails keras:**
   - **Zero PII:** Kolom `nama`, `no_peserta`, `nomor_peserta`, `nama_peserta` wajib dibuang saat baca di memori dan dilarang keras masuk DuckDB, CSV/Parquet, log, atau ekspor vault.
   - **No point-only / fabricated numbers:** Setiap estimasi pelamar wajib menyertakan `(point, ci_low, ci_high)`; setiap cutoff SKD wajib menyertakan `(P50, P75, P80, P90)`, skenario, dan `evidence_tier`. Jika server tidak mengirim angka, tulis *"tidak tersedia lewat jalur ini"*.
   - **Akses sah:** Hanya endpoint publik (`httpx` wajar, tanpa burst) dan sesi milik sendiri; dilarang enumerasi ID aplikasi orang lain atau bypass otorisasi/CAPTCHA.
   - **Append-only provenance:** `data/raw/` tidak pernah ditimpa; fakta di `data/cpns.duckdb` membawa `(snapshot_id, captured_at, source_url, sha256_raw, method)`.
   - **Git & Vault:** Dilarang `git commit`/`push` tanpa persetujuan eksplisit user. Setiap selesai task, **wajib** catat hasil ke `~/vault/01-Projects/cpnsFormasi/session-log.md` (pakai `[[wikilink]]` dan YAML frontmatter, dilarang path `file:///...`).

---

## 2. Aliran Data Lintas Subsistem

```text
[BKN Public API / Rilis Agregat BKN]
        │
        ▼  (1) cpns_measure  ──► data/cpns.duckdb + data/estimates/
           - capture_public_formasi, ingest_public_formasi
           - ingest_official_aggregate, project_growth
           - estimate (Beta allocation per instansi), validate (15 INV + 3 Pandera)
                │
                │  bridge via: target_uuid -> formation_key -> estimates_all.csv
                │              + projection.json (Base/Linear vs Stress/High)
                ▼
[SSCASN Target CSV] ──► (2) cpns_skd  ──► data/skd/ + vault Prediksi-SKD-2026.md
                           - ingest (zero-PII Excel 8-sheet -> skd_hist.duckdb)
                           - model_eb (Hierarchical Empirical Bayes, 2024 hygiene)
                           - simulate (10k Monte Carlo + Beta order-statistic trick)
                           - backtest (ex-ante LOFO/LOIO), temporal (2021->2024), stress_test
                           - personal (S_me / fixed carry-over), shortlist (ranking konservatif)
```

---

## 3. Subsistem 1 — `src/cpns_measure/` (Pengukuran & Alokasi Pelamar 2026)

- **Estimand utama:** $N_f(t_c)$ = jumlah pelamar unik pemilih formasi $f$ pada batas akhir pendaftaran $t_c = \text{2026-12-21T23:59:59+07:00}$ (WIB). Lima populasi dipisah ketat: `A` (akun), `F` (`pemilih_formasi`, utama), `S` (`submit`), `P` (`ms`), `H` (`hadir_skd`).
- **Kunci baris kanonis (`config.formation_key`):**
  `canonical(instansi)|canonical(jabatan_kode)|canonical(lokasi_formasi)|canonical(jenis_formasi)|canonical(nama_pendidikan)`
  UUID `formation_id` stabil dalam satu snapshot dan dipakai menjembatani CSV target 2026 ke `v_latest_formation`.
- **Database (`data/cpns.duckdb`, `schema/schema.sql`):**
  Tabel: `source`, `snapshot`, `formation_snapshot`, `official_aggregate`, `participant_list`, `participant_row`, `estimate`, `invariant_result`, `ppid_request`, `decision`; views: `v_latest_formation`, `v_ratio_instance`.
  - Snapshot formasi aktif: 28.683 formasi, 23 instansi, total kuota 142.954.
  - Sumber kebenaran snapshot agregat resmi BKN: `data/reference/official_instance_*.csv` (dibaca dinamis lewat helper di `config.py` oleh `ingest_official_aggregate.py`, `estimate.py`, `project_growth.py`, `validate.py`, dan `Makefile`).
- **Estimasi (`estimate.py`) & Proyeksi (`project_growth.py`):**
  - Instansi tanpa agregat resmi dipisahkan (`split_formations_by_aggregate_coverage`), tidak diisi nol.
  - Bobot prior alokasi: $Q_f^{0.6} \times \text{jenis} \times \text{pendidikan} \times \text{lokasi}$; interval kredibel 95% dari `Beta(alpha, alpha_total - alpha) * total_instansi`. Ranking konservatif memakai `ratio_high` dan menandai `serial` jika interval tumpang tindih.
  - `project_growth.py` mengekstrapolasi titik total resmi (30 Nov–1 Des historis + seluruh `official_instance_*.csv`) ke 21 Des 23:59 WIB (`scenario_low_linear` dan `scenario_high_cap` = 3 juta).
- **Validasi (`validate.py` + `schemas.py`):** 15 invariant SQL (`INV-01`..`INV-15`) + 3 skema Pandera (`SCHEMA-FORMATION`, `SCHEMA-AGGREGATE`, `SCHEMA-ESTIMATE`).

---

## 4. Subsistem 2 — `src/cpns_skd/` (Prediksi Probabilistik Cutoff SKD 2026)

- **Database (`data/skd/skd_hist.duckdb`):** Ingest idempoten (by SHA-256) dari workbook 8-sheet `Hasil_SKD_*.xlsx` di `~/vault/01-Projects/CPNS/04-Formasi/Benchmark-SKD-2024/raw`. Mencakup 18 file (35.533 formasi, 570.920 peserta anon) dari siklus 2021, 2023, dan 2024 (incl. Pemprov DKI Jakarta).
- **Hygiene & Ambang PG (`constants.py`, `model_eb.py`):**
  - KepmenPAN-RB 321/2024 & 674/2026: `TWK >= 65` (maks 150), `TIU >= 80` (maks 175), `TKP >= 166` (maks 225), `Total >= 311` (maks 550).
  - Training hanya memakai `S-1` + `UMUM` + `exam_year == 2024` + `tahun_skd == 2024` (6.761 formasi, 85.528 skor PG). Baris carry-over (`tahun_skd != 2024`) dikeluarkan dari estimasi rate/kesulitan 2024. Formasi censored ($M \le 3k$) hanya menyumbang skor PG individual, bukan cutoff mentah.
- **Model Empirical Bayes (`model_eb.py`):**
  - `p_hadir` & `p_PG`: Kleinman sample-size-weighted Beta-Binomial priors (`Tier A` memakai posterior instansi×family/instansi bila $n \ge 30$; `Tier B/C` memakai prior prediktif + `sigma_inst_extra`). Alias pendahulu memetakan `Kemendikbudristek`/`Kemendikbud` ke `Kemendiktisaintek` dan `Kemendikdasmen` (`Tier A`); `gizi` bertier `Tier C`.
  - Skor PG: $\mu_j = \mu_0 + \hat{\alpha}_{\text{instansi}} + \hat{\gamma}_{\text{job\_family}} + \hat{\eta}_{\text{breadth}}$ + `tau_formation` + $\delta_t \sim \mathcal{N}(\delta_{\text{year}}, \tau_{\text{year}}^2)$ (baseline `delta_year=0.0`, `tau_year=15.0`).
- **Simulasi & Target 2026 (`simulate.py`, `targets.py`):**
  - Bridge `target_uuid -> formation_key -> estimates_all.csv` + `projection.json` (`Base/Linear` vs `Stress/High`), atau override `actual_applicants_override.csv` (`FinalBKN`). Saat ini 191/191 target `UMUM + Exact=Ya` matched (39 `serumpun` di luar ranking utama).
  - Monte Carlo deterministik ($B = 10.000$, seed `20261213`): bila $M \le 3k$ cutoff = 311; bila $M > 3k$ memakai exact order-statistic Beta trick $U \sim \text{Beta}(M - 3k + 1, 3k) \to \text{clip}(F_j^{-1}(U), 311, 550)$.
- **Mode Personal, Evaluasi, Stress Test, dan Shortlist:**
  - `personal.py`: otomatis memuat `data/skd/personal_scores.yaml` (mode aktif: `fixed_skd_2024: 440`, carry-over tanpa risiko PG subtes; juga mendukung simulasi stokastik subtes).
  - `backtest.py`: protokol *ex-ante* ($N/k \ge 8$, `tau_year=0`) LOFO/LOIO ($n=2.202$). Status saat ini `warning` (LOIO macro Cov80 ~0,737, LOFO ~0,718 vs target `[0.75, 0.85]`; family `normal` terpilih). Sesuai ADR, `warning` diterima dan risiko dikelola di shortlist.
  - `temporal.py`: panel 2021→2023→2024 & out-of-time backtest 2021→2024 memvalidasi `delta_year=0, tau_year=15` (`Unseen Cov80=0.809`).
  - `stress_test.py`: uji gravitasi + veteran carry-over (`pi_reuse`) untuk kelemahan prior uniform per instansi (hipotesis *"Next Perpusnas"*; PTN Jawa ditandai `magnet_ptn_jawa`).
  - `shortlist.py`: ranking konservatif pada `Stress/High` (atau `FinalBKN`), flag `serial` jika interval 80% tumpang tindih, sematkan banner invalidasi (umur snapshot >72 jam, KepmenPAN-RB 674/2026, status kalibrasi), tulis `data/skd/summary.md`, dan ekspor ke `~/vault/01-Projects/CPNS/04-Formasi/Prediksi-SKD-2026.md`.

---

## 5. Peta Direktori & Perintah Operasional

- `src/cpns_measure/` — pipeline pengukuran 2026.
- `src/cpns_skd/` — pipeline prediksi SKD.
- `tests/` — unit & invariant tests (`.venv/bin/pytest -q`).
- `docs/measurement/` — dokumen metodologi 00–07; `docs/skd/` — template config skor personal.
- `.scratch/skd-prediction/` — `spec.md`, `issues/01..06`, dan parser sekali pakai korpus SKD.
- `data/` & `artifacts/` — ter-gitignore (regeneratable via `Makefile`, kecuali raw capture & `data/reference/` lokal).

```bash
make demo      # reset + init + ingest spf + official + project + estimate + validate + pytest
make skd       # skd-ingest + skd-eda + skd-backtest + skd-predict-2026 + skd-shortlist + pytest
.venv/bin/pytest -q
.venv/bin/python -m cpns_skd.temporal
.venv/bin/python -m cpns_skd.stress_test
```
