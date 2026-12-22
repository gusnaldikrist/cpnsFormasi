# SKD v2 — Before vs After Audit (Tiket 11–14: Universal Unit Location Regions)

> Catatan historis: dokumen ini merekam baseline `allocation/2.2.0` yang kini **diarsipkan**; status terkini ada di `docs/measurement/v3_allocation_audit.md` (`allocation/3.0.0` official + `allocation/3.0.0-ext2026` dual-track eksperimen).

- Generated: 2026-12-18T22:45:00+08:00
- Verifikasi pipeline penuh: `make calibrate-allocation`, `make demo` (`INV-01`..`INV-15` + 3 Pandera = 0 gagal, `allocation/2.2.0`), `make skd` (**230/230** target UMUM S-1 Perpustakaan/serumpun matched, **920** baris skenario, calibration `warning` jujur), `make skd-temporal`, `pytest -q` (**178 passed**).

## 1. Kalibrasi Hierarchical EB (LOFO/LOIO ex-ante 2.202 formasi)

| Protokol | n | Cov80 (Pre → +Location) | Cov90 (Pre → +Location) | CRPS (Pre → +Location) | Brier mean (Pre → +Location) |
|---|---:|---|---|---|---|
| LOFO:normal | 2202 | 0.771 → 0.767 | 0.861 → **0.871** | 12.40 → **12.01** | 0.0997 → **0.0963** |
| LOIO:normal | 2202 | 0.718 → 0.716 | 0.817 → **0.820** | 15.34 → **14.83** | 0.1260 → **0.1216** |
| LOIO:skew | 2202 | 0.722 → 0.716 | 0.825 → **0.829** | 15.47 → **14.97** | 0.1274 → 0.1274 |

- **Status kalibrasi:** `warning` (LOIO macro Cov80 = **0.732** vs target `[0.75, 0.85]`; LOFO Cov80 = **0.767** di dalam target). CRPS turun tajam (~0.39–0.51 poin) dan `tau_formation` turun `6.678 → 6.159` karena `location_region` menyerap variasi antar-wilayah.
- Family terpilih: **normal** (CRPS lebih rendah dari `skew`).

## 2. Alokasi Pelamar 2026 (`allocation/2.1.0` → `allocation/2.2.0`)

- **Shared classifier (`src/cpns_measure/location.py`):** 6 makro-wilayah dengan regex batas kata (`\b...\b`) dan presedensi unit daerah di atas hierarki pusat; cakupan non-fallback **100,00%** di 2024 S-1 UMUM (7.343 baris) dan 2026 UMUM (230 target).
- **Equal-tailed multiplicative OOS (`docs/measurement/reference/allocation_2.2.0.json`):** `ci_low = point * 0.0746`, `ci_high = min(total, point * 7.5486)` (100% *scale-invariant*, tanpa fitur gaji/tukin).
- **Validasi OOS 20-fold LOIO (20.098 formasi; 14.715 positif, 5.383 nol):**
  - `share_mae` full: **0.000677** (vs `0.000688` di `2.1.0` dan `0.000814` di `1.0.0`).
  - `share_log_mae` full: **0.5809** (vs `0.6018` di `2.1.0` dan `0.8124` di `1.0.0`).
  - `coverage95_positive`: **0.9500** (`lower_miss = 2.50%`, `upper_miss = 2.50%`).
- **Integritas LogNormal pada 230 target:** `max(q975_drawn / n_high) = 1.1306`, **`0/230`** target mengalami ledakan ekor atas (`> 1.25x`).

### Dampak Regional Lintas Instansi Multi-Wilayah 2026 (Skenario Stress/High)

| Instansi (230 Target UMUM) | `jawa_bali` (n_point / P90) | `pusat_jabodetabek` | `sumatera` | `kalimantan_sulawesi` | `nt_maluku_papua` |
|---|---|---|---|---|---|
| Kehutanan (81) | 42.0 / 443.5 | 37.3 / 432.5 | 40.0 / 430.8 | 20.7 / 415.9 | 8.5 / 392.1 |
| Badan Gizi Nasional (39) | 228.7 / 457.3 | 107.9 / 446.3 | 167.5 / 446.1 | 100.4 / 433.3 | 40.0 / 416.3 |
| Kemendikdasmen (32) | 85.8 / 448.2 | 71.7 / 438.2 | 63.9 / 437.0 | 37.4 / 423.8 | 19.9 / 406.2 |
| Kementan (11) | 77.4 / 446.8 | 60.2 / 434.4 | 34.3 / 431.8 | - | 16.1 / 399.1 |
| Kemendiktisaintek (57) | 53.8 / 438.0 | 32.3 / 428.0 | 33.2 / 423.6 | 28.9 / 409.4 | 8.6 / 386.8 |
| Kepolisian Negara (1) | - | 34.8 / 441.2 | - | - | - |

### Top-10 Shortlist Konservatif + Interval Pelamar `(point, ci_low, ci_high)` & `M*`

| Rank | Instansi | Unit | k | Alokasi Base `(point, ci_low, ci_high)` | Skenario Stress `[n_low–n_high]` | P Stress | M* | P CO(emp) | P CO(15%) |
|---:|---|---|---:|---|---|---:|---:|---:|---:|
| 1 | Kemendiktisaintek | 2453 \| Universitas Timor \| UPA Perpustakaan | 2 | (10.9, 0.8, 82.1) | 13.8 [1.0–104.4] | 1.00 | 10.00 (capped) | 1.00 | 1.00 |
| 2 | Kemendiktisaintek | 2040 \| Universitas Pattimura \| Fak. Hukum | 1 | (5.2, 0.4, 39.5) | 6.7 [0.5–50.2] | 1.00 | 10.00 (capped) | 1.00 | 1.00 |
| 3 | Kemendiktisaintek | 185 \| SMA Unggul Garuda Manokwari | 1 | (6.8, 0.5, 51.6) | 8.7 [0.6–65.6] | 1.00 | 10.00 (capped) | 1.00 | 0.99 |
| 4 | Kemendiktisaintek | 1913 \| Universitas Nusa Cendana \| UPT Perpustakaan | 1 | (6.1, 0.5, 46.3) | 7.8 [0.6–58.9] | 1.00 | 10.00 (capped) | 1.00 | 0.99 |
| 5 | Kemendiktisaintek | 1914 \| Universitas Nusa Cendana \| UPT Perpustakaan | 1 | (6.1, 0.5, 46.3) | 7.8 [0.6–58.9] | 1.00 | 10.00 (capped) | 1.00 | 0.99 |
| 6 | Kementerian Kehutanan | Ditjen KSDAE \| BBKSDA Papua \| Bag. Tata Usaha | 1 | (5.3, 0.4, 40.2) | 6.8 [0.5–51.1] | 1.00 | 10.00 (capped) | 1.00 | 0.99 |
| 7 | Kementerian Kehutanan | Ditjen KSDAE \| BBKSDA Papua Barat Daya \| Bag. TU | 1 | (5.3, 0.4, 40.2) | 6.8 [0.5–51.1] | 1.00 | 10.00 (capped) | 1.00 | 0.99 |
| 8 | BKKBN | Perwakilan BKKBN Prov. NTT \| Sekretariat | 1 | (5.9, 0.4, 44.9) | 7.6 [0.6–57.1] | 1.00 | 10.00 (capped) | 1.00 | 0.99 |
| 9 | Kemendiktisaintek | 2049 \| Universitas Pattimura \| UPA Perpustakaan | 1 | (5.2, 0.4, 39.5) | 6.7 [0.5–50.2] | 1.00 | 10.00 (capped) | 1.00 | 1.00 |
| 10 | Kementerian Kehutanan | Ditjen Planologi \| BPKH Wilayah XVII \| Subbag TU | 1 | (7.4, 0.6, 56.0) | 9.4 [0.7–71.3] | 1.00 | 10.00 (capped) | 1.00 | 0.99 |

## 3. Konsistensi `Stress` / `M*` & Dampak Carry-Over Mixture Eksak

- **Konsistensi `Stress` vs `M*` (230/230 target):** `P(Lolos Stress) < 0.90` = **37**, `M* floor_below_threshold` = **37**, `found` = **169**, `capped_above_threshold` = **24**, kontradiksi = **0**. Median `M*` = **1.85**, maksimum = **10.00**.
- **Dampak Carry-Over Mixture:**
  - Median `P(Lolos personal)`: **0.950** (`Stress`) → **0.947** (`Stress+CarryOver(emp)`, $\pi_{\text{reuse}} = 0.0111$) → **0.891** (`Stress+CarryOver(15%)`).
  - Median `Cutoff P80`: **420.1** (`Stress`) → **421.5** (`CO(emp)`) → **432.8** (`CO(15%)`).
  - Target di bawah ambang `0.90`: **37** (`Stress`) → **42** (`CO(emp)`) → **128** (`CO(15%)`).

## 4. Validasi Temporal (`2021 → 2024`, baseline `delta = 0, tau = 15`)

- `all_2024_ex_ante` ($n = 2.202$): **Cov80 = 0.825**, **Cov90 = 0.912**, bias = -10.0, CRPS = **15.10**.
- `unseen_agencies_2021_to_2024` ($n = 1.757$): **Cov80 = 0.851**, **Cov90 = 0.933**, bias = -6.5, CRPS = **14.16**.
- `s1_summary`: `n_agency_pairs = 3`, `n_agency_family_pairs = 8`, `delta_mean_unweighted = -8.91`, `rms_shift = 8.97`, `empirical_tau_year = 6.0`.

## 5. Artefak & Vault

- Ekspor vault: `~/vault/01-Projects/CPNS/04-Formasi/Prediksi-SKD-2026.md` (frontmatter YAML valid, wikilink Obsidian, tanpa `file:///`).
- Artefak referensi: `docs/measurement/reference/allocation_2.2.0.json`, `data/skd/backtest_report.json`, `data/skd/temporal_shift.json`, `data/skd/summary.md`.
- Log vault: `session-log.md`, `changelog.md`, `decisions.md`, `index.md` + `docs/AGENT_CONTEXT.md` disinkronkan. Tidak ada `git commit`/`push`.
