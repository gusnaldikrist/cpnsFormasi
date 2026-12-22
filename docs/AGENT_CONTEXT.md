# Agent Context Pack — `cpnsFormasi`

> **Tujuan dokumen ini:** Memberikan pemahaman operasional lengkap tentang proyek `cpnsFormasi` kepada agent lain **tanpa perlu menelusuri codebase** terlebih dahulu.
> **Snapshot acuan:** 2026-12-22 (`main`, `allocation/4.0.0` promoted). Untuk aturan gaya kode, Git, dan logging wajib ke vault, baca juga `AGENTS.md` dan `~/vault/AGENTS.md`.

---

## 1. Masalah Inti & Batas Kepatuhan (Non-Negotiable)

1. **Keterbatasan sumber data publik 2026:** Endpoint publik SSCASN (`/portal/api/spf/{event_id}`) dan API sesi login sah (`seleksi/*.json` + wizard UI) hanya mengirim `jumlah` (**kuota kursi**), bukan jumlah pelamar per formasi. Rilis resmi BKN hanya memberi agregat **per instansi**.
2. **Solusi dua subsistem berbasis interval & probabilitas:**
   - `src/cpns_measure/`: Alokasi pelamar berinterval per formasi dari total resmi instansi + proyeksi ke penutupan pendaftaran (`2026-12-21T23:59:59+07:00`).
   - `src/cpns_skd/`: Prediksi probabilistik cutoff SKD 2026 ($C_{j,w}$) melalui Hierarchical Empirical Bayes + simulasi Monte Carlo (10.000 iterasi) untuk 230 target `UMUM` S-1 Ilmu Perpustakaan (termasuk seluruh varian nomenklatur ekuivalen `S-1 Perpustakaan`, `S-1 Perpustakaan dan Sains Informasi`, `S-1 Ilmu Informasi dan Perpustakaan`, `S-1 Keperpustakaan`, dll.).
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
           - estimate (prior alokasi `allocation/4.0.0` Residual GBDT Hurdle BKN-only + konteks kuota lintas-instansi, fallback `3.0.0` / `1.0.0`; dual-track `4.0.0-ext2026` hanya lewat flag eksperimen + output terpisah), validate (15 INV + 3 Pandera)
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
  - Bobot prior alokasi resmi BKN-only: **`allocation/4.0.0` (Residual GBDT Hurdle; dilatih 100% hanya korpus SKD 2024, nol data eksternal)** — Stage 1 binary logistic GBDT $P(N_f > 0 \mid X_f)$ + Stage 2 log-linear multinomial base + residual pohon GBDT terbatas (`[-1,5, +1,5]`, pure-NumPy JSON tree tanpa pickle) + fitur sisi suplai (`cpns_measure.supply`, fraksional lintas-instansi, BPS/PDDikti median-centered) + penyetaraan nomenklatur Perpustakaan BKN + interval OOF terstratifikasi 95%. Lulus semua 4 gerbang promosi (`passed=True`): LOIO 2024 `Cov95_pos 94,92%`, 0-shot Kemendiktisaintek 2026 `MME 2,0919` / `RMSLE 0,9389` / `Spearman 0,5998`, 44 Pustakawan UMUM `MME 2,4503` / `<=2× 34,2%` / `Spearman 0,7450`, 0-shot Kemenkum 2026 `MME 1,6051` / `RMSLE 0,6788` / `Spearman 0,8982`. Artefak resmi `docs/measurement/reference/allocation_4.0.0.json` (dipakai default oleh `estimate.py`); `allocation_3.0.0.json` dan `allocation_2.2.0.json` **diarsipkan** (`--prior-track official-v3` tetap tersedia). `estimate.py` menghitung `quota_context` lintas-instansi nasional penuh (28.683 formasi) sebelum loop per instansi.
  - **Dual-track eksperimen `allocation/4.0.0-ext2026`** (`docs/measurement/reference/allocation_4.0.0_ext2026.json`, provenance `unverified_external_submit_18dec` + SHA-256): Stage 1 hurdle + 2024 recency decay (`0,25`) + benchmark eksternal 2026 + EB-shrunk job-family multipliers; OOF-PTN 5-fold bebas leakage `RMSLE 0,8110`, `Spearman 0,6005`, `Cov95_pos 95,43%`, 44 Pustakawan UMUM **`MME 1,5602` / `<=2× 76,3%` / `sum 1.096,4/1.265`**. Hanya dapat dipakai lewat `--prior-track ext2026 --allow-experimental-dual-track` / `--allocation-track ext2026 --allow-experimental-dual-track` dengan output terpisah; semua guard `cpns_measure` & `cpns_skd` memblokir seluruh versi `*-ext2026` tanpa flag eksperimen. Audit otomatis: `docs/measurement/v4_allocation_audit.md` (`make audit-v4`).
  - Ranking konservatif memakai `ratio_high` dan menandai `serial` jika interval tumpang tindih; zero-applicant diagnostics dilaporkan eksplisit bersama coverage positive-only.
  - `project_growth.py` mengekstrapolasi titik total resmi (30 Nov–1 Des historis + seluruh `official_instance_*.csv`) ke 21 Des 23:59 WIB (`scenario_low_linear` dan `scenario_high_cap` = 3 juta).
- **Validasi (`validate.py` + `schemas.py`):** 15 invariant SQL (`INV-01`..`INV-15`) + 3 skema Pandera (`SCHEMA-FORMATION`, `SCHEMA-AGGREGATE`, `SCHEMA-ESTIMATE`).

---

## 4. Subsistem 2 — `src/cpns_skd/` (Prediksi Probabilistik Cutoff SKD 2026)

- **Database (`data/skd/skd_hist.duckdb`):** Ingest idempoten (by SHA-256) dari workbook 8-sheet `Hasil_SKD_*.xlsx` di `~/vault/01-Projects/CPNS/04-Formasi/Benchmark-SKD-2024/raw`. Mencakup 18 file (35.533 formasi, 570.920 peserta anon) dari siklus 2021, 2023, dan 2024 (incl. Pemprov DKI Jakarta).
- **Hygiene & Ambang PG (`constants.py`, `model_eb.py`):**
  - KepmenPAN-RB 321/2024 & 674/2026: `TWK >= 65` (maks 150), `TIU >= 80` (maks 175), `TKP >= 166` (maks 225), `Total >= 311` (maks 550).
  - Training hanya memakai `S-1` + `UMUM` + `exam_year == 2024` + `tahun_skd == 2024` (6.761 formasi, 85.528 skor PG). Baris carry-over (`tahun_skd != 2024`) dikeluarkan dari estimasi rate/kesulitan 2024. Formasi censored ($M \le 3k$) hanya menyumbang skor PG individual, bukan cutoff mentah.
- **Model Empirical Bayes (`model_eb.py`):**
  - `p_hadir` & `p_PG`: estimator Kleinman sample-size-weighted yang unbiased pada dominansi `n = 1` (`beta_prior_moments`); **Tier B/C** memakai prior Kleinman lintas-instansi, sedangkan **Tier A** memakai posterior mean instansi×family/instansi ($n \ge 30$) dengan konsentrasi **within-agency** antar-formasi (tidak pernah lebih lebar dari prior lintas-instansi Tier B/C), ditambah shift log-odds `p_PG` intra-instansi per `location_region` yang di-shrink & zero-centered (`jawa_bali` `+0,3608` s.d. `nt_maluku_papua` `-0,5519`). Alias pendahulu memetakan `Kemendikbudristek`/`Kemendikbud` ke `Kemendiktisaintek` dan `Kemendikdasmen` (`Tier A`); `gizi` bertier `Tier C`.
  - Skor PG: $\mu_j = \mu_0 + \hat{\alpha}_{\text{instansi}} + \hat{\gamma}_{\text{job\_family}} + \hat{\eta}_{\text{breadth}} + \hat{\zeta}_{\text{region}}$ + `tau_formation` (`6,159`) + $\delta_t \sim \mathcal{N}(\delta_{\text{year}}, \tau_{\text{year}}^2)$ (baseline `delta_year=0.0`, `tau_year=15.0`). Keempat efek aditif diestimasi **joint** via ridge Empirical Bayes (`fit_joint_score_from_sufficient`). Backtest ex-ante jujur (n=2.202): LOFO Cov80 **0,767** / CRPS **12,01**; LOIO Cov80 **0,716** (macro **0,732**, CRPS **14,83**, `calibration = warning` akibat pergeseran `p_PG` instansi tak teramati).
- **Simulasi & Target 2026 (`simulate.py`, `targets.py`):**
  - Bridge `target_uuid -> formation_key -> estimates_all.csv` + `projection.json` (`Base/Linear` vs `Stress/High`), atau override `actual_applicants_override.csv` (`FinalBKN`). Saat ini 230/230 target `UMUM` S-1 Ilmu Perpustakaan / nomenklatur ekuivalen matched (`0` serumpun tersisih, `920` baris skenario).
  - Monte Carlo deterministik ($B = 10.000$, seed `20261213`): bila $M \le 3k$ cutoff = 311; bila $M > 3k$ memakai exact order-statistic Beta trick $U \sim \text{Beta}(M - 3k + 1, 3k) \to \text{clip}(F_j^{-1}(U), 311, 550)$. Jumlah pelamar 2026 di-cuplik LogNormal right-tailed pada skala log dari `(n_low, n_point, n_high)` (deterministik bila `n_low == n_high`, mis. `FinalBKN`).
  - Carry-over mixture (`simulate.py`): `pi_reuse > 0` menggunakan order-statistic kondisional eksak (`_conditional_mixture_cutoff`, Rényi/Malmquist spacing atas realisasi `n_reuse, n_fresh`) mencampur veteran carry-over (hadir & PG 100%, skor dari pool empiris tanpa drift tahun) dengan fresh test-taker, degenerasi identik ke fresh-only saat `pi_reuse = 0`. Laju empiris $\hat{\pi}_{\text{reuse}} \approx 1.11\%$ diekspos bersama stress rates (`CARRYOVER_STRESS_RATES = (0.15,)`).
- **Mode Personal, Evaluasi, Stress Test, dan Shortlist:**
  - `personal.py`: otomatis memuat `data/skd/personal_scores.yaml` (mode aktif: `fixed_skd_2024: 440`, carry-over tanpa risiko PG subtes; juga mendukung simulasi stokastik subtes).
  - `backtest.py`: protokol *ex-ante* ($N/k \ge 8$, `tau_year=0`) LOFO/LOIO ($n=2.202$). Engine default `fast` memakai sufficient statistics + `FastBacktestContext` (runtime ~47 detik untuk LOFO/LOIO penuh + `tau_sensitivity`; `engine="reference"` tetap tersedia untuk uji ekuivalensi). Status saat ini **`warning`** (LOIO macro Cov80 0,732, LOFO 0,767; CRPS `12,01` / `14,83`; family `normal` terpilih).
  - `temporal.py`: panel 2021→2023→2024 & out-of-time backtest 2021→2024 memvalidasi `delta_year=0, tau_year=15` (`All Cov80=0,825`, `Unseen Cov80=0,851`).
  - `stress_test.py`: uji gravitasi + veteran carry-over (`pi_reuse`) untuk kelemahan prior uniform per instansi (hipotesis *"Next Perpusnas"*; PTN Jawa ditandai `magnet_ptn_jawa`).
  - `shortlist.py`: ranking konservatif pada `Stress/High` (atau `FinalBKN`) dengan skenario paralel `Stress+CarryOver(emp)` dan `Stress+CarryOver(15%)` (veteran carry-over 100% hadir/PG, skor pool empiris; prior `allocation/3.0.0`), menyematkan break-even surge multiplier deterministik `M*` (ambang P(Lolos personal) 0,90; floor 1,0 / cap 10,0), kolom carry-over pass probabilities, flag `serial` jika interval 80% tumpang tindih, sematkan banner invalidasi (umur snapshot >72 jam, KepmenPAN-RB 674/2026, status kalibrasi), tulis `data/skd/summary.md`, dan ekspor ke `~/vault/01-Projects/CPNS/04-Formasi/Prediksi-SKD-2026.md`.

---

## 5. Peta Direktori & Perintah Operasional

- `src/cpns_measure/` — pipeline pengukuran 2026.
- `src/cpns_skd/` — pipeline prediksi SKD.
- `tests/` — unit & invariant tests (`.venv/bin/pytest -q`).
- `docs/measurement/` — dokumen metodologi 00–07 + artefak `reference/allocation_4.0.0.json` (resmi BKN-only), `reference/allocation_4.0.0_ext2026.json` (dual-track eksperimen), `reference/pddikti_supply_2024.json`, arsip baseline `reference/allocation_{3.0.0,3.0.0_ext2026,2.2.0}.json` + audit `v4_allocation_audit.md` & `v3_allocation_audit.md`; `docs/skd/` — template config skor personal, `eb_calibration_diagnostic.md`, `v2_before_after_audit.md`.
- `.scratch/skd-prediction/` — `spec.md`, `issues/01..06`, dan parser sekali pakai korpus SKD; `.scratch/skd-v2-calibration/` — tiket Phase 1–2 kalibrasi v2.
- `data/` & `artifacts/` — ter-gitignore (regeneratable via `Makefile`, kecuali raw capture & `data/reference/` lokal); `data/skd/phase1_checkpoint.*`, `v2_before_after_audit.*`, `calibration_diagnostic.json`.

```bash
make demo      # reset + init + ingest spf + official + project + estimate + validate + pytest
make calibrate-allocation-v4  # hurdle + Residual GBDT 4.0.0 + leak-free 4.0.0-ext2026 + audit-v4
make audit-v4  # terbitkan ulang docs/measurement/v4_allocation_audit.md secara otomatis
make skd       # skd-ingest + skd-eda + skd-backtest + skd-predict-2026 + skd-shortlist + pytest
make estimate-ext2026         # dual-track eksperimen ke data/estimates_ext2026/ (wajib flag eksperimen)
make skd-predict-2026-ext2026 # prediksi dual-track eksperimen ke berkas terpisah
.venv/bin/python -m cpns_skd.external_posterior --export-vault
make skd-temporal  # panel multi-periode + out-of-time backtest 2021->2024
.venv/bin/pytest -q
.venv/bin/python -m cpns_skd.temporal
.venv/bin/python -m cpns_skd.stress_test
```
