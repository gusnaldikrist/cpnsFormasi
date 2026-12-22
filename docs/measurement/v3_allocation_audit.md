# Audit Before-vs-After `allocation/3.0.0` (Tiket 01–04, 19 Des 2026)

- **Status:** final audit pasca integrasi end-to-end; working tree belum di-commit (menunggu persetujuan user).
- **Lingkup:** LOIO 2024, OOF-PTN Kemendiktisaintek 2026, interval heteroskedastik, pipeline nasional 23 instansi, 230 target `UMUM` S-1 Ilmu Perpustakaan, serta pemisahan ketat track resmi BKN-only vs dual-track eksternal.
- **Referensi artefak:** `docs/measurement/reference/allocation_3.0.0.json` (resmi), `docs/measurement/reference/allocation_3.0.0_ext2026.json` (dual-track eksperimental), `docs/measurement/reference/allocation_2.2.0.json` (arsip baseline).

## 0. Verifikasi Pipeline Penuh

- `make calibrate-allocation` → artefak resmi + dual-track terbentuk dan lolos loader contract.
- `make demo` → `INV-01`..`INV-15` + 3 skema Pandera: **failures=0**; `estimate` resmi memakai `allocation/3.0.0` (5 strata interval, `overdispersion_stratified=true`).
- `make skd` → **230/230** target matched, **920** baris skenario (`4` skenario × `230`), kalibrasi backtest `warning` jujur, **0** kontradiksi `Stress`/`M*`, **0/230** ledakan ekor LogNormal (`q975 > 1,25 × n_high`).
- `python -m cpns_skd.external_posterior --export-vault` → `7.254/7.254` baris eksternal matched, verdict **33 ROBUST / 9 SENSITIVE_SNIPER / 15 HIGH_RISK**, label jalur resmi otomatis `allocation/3.0.0`; [[01-Projects/CPNS/04-Formasi/Dual-Track-Kemendiktisaintek-2026|Dual-Track-Kemendiktisaintek-2026]] diekspor.
- `estimate-ext2026` dan `skd-predict-2026-ext2026` dijalankan ke direktori/berkas terpisah (`data/estimates_ext2026`, `data/skd/predictions_2026_ext2026.csv`) dengan guard CLI eksperimen; tidak menimpa jalur resmi.
- `pytest -q` → **206 passed**.

## 1. Deltas Metrik Validasi (2.2.0 → 3.0.0 → 3.0.0-ext2026)

### 1.1 LOIO 2024 (20 instansi, 20.098 formasi; 5.383 nol = 26,8%)

| Metrik | 2.2.0 (arsip) | 3.0.0 resmi (37 fitur) | 3.0.0-ext2026 (37 fitur) |
|---|---:|---:|---:|
| `ShareMAE` | 0.000677 | 0.000625 | 0.000622 |
| `ShareLogMAE` | 0.5809 | 0.5020 | 0.5046 |
| `ShareLogMAE_positive` (`eps=1e-4`, apples-to-apples) | 0.5821 | 0.5484 | 0.5526 |
| `Cov95_pos` | 95.00% | 95.20% | 94.79% |
| Miss bawah / atas (positif) | 2.50% / 2.50% | 2.47% / 2.33% | 2.37% / 2.84% |
| `mean_interval_width95_positive` | 0.006910 | 0.005772 | 0.005040 |
| `mean_interval_width95` (full) | 0.005279 | 0.004381 | 0.003830 |

- Zero-applicant diagnostics eksplisit: 2024 `5383` formasi nol (`26.8%`), `coverage95_full` 69.70% vs `coverage95_positive` 95.20%.
- Artefak resmi: strata share-tier `[1e-06, 1e-05, 0.0001, 0.001]`, `minimum_samples=50`, shrinkage `200.0`, fallback `global_quantiles`; global `q_low=0.072960`, `q_high=18.4377`.
- **Hotfix audit (19 Des 09:35):** (1) `is_non_upt_perpus` dipersempit eksklusif ke `is_university & job_pustakawan & ~is_upt_perpus` (tidak lagi menembak kementerian non-PTN seperti Kemenkeu ITJEN/BATII); (2) `d4_only_niche` (2 baris / 0 peserta di 2024 → ledakan koefisien `-5.55`) di-prune (`38 → 37` fitur, `max|coef|` turun `5.55 → 3.51` resmi / `3.32` ext2026); (3) baris `ShareLogMAE_positive` disamakan definisinya (`eps=1e-4`) dengan `allocation_2.2.0.json` (`0.5821 → 0.5484`, perbaikan `-5.8%`).

### 1.2 Kemendiktisaintek 2026 (7.254 baris; 2.437 nol = 33,6%)

| Metrik | 2.2.0 (baseline forensik*) | 3.0.0 resmi (0-shot) | 3.0.0-ext2026 (OOF-PTN 5-fold) |
|---|---:|---:|---:|
| `RMSLE` | 1.118* | 0.9804 | 0.9038 |
| `PosLogMAE` | 1.632* | 0.9198 | 0.8501 |
| `Spearman` | 0.527* | 0.5844 | 0.6074 |
| Pustakawan UMUM 44 `RMSLE` | 1.140* | 1.1831 | 0.8739 |
| Pustakawan UMUM 44 `Spearman` | 0.644* | 0.7042 | 0.8132 |
| `Cov95_pos` | 83.9%* | 98.03% | 97.18% |
| Miss bawah / atas (positif) | 1.5% / 14.6%* | 0.93% / 1.04% | 1.66% / 1.16% |
| `mean_interval_width95_positive` (share) | 0.001308 (terhitung ulang; baseline forensik ~0.00131) | 0.001234 | 0.001173 |
| Zero-applicant | 33.6% | 33.60% | 33.60% |

*Angka baseline 2.2.0 untuk 2026 adalah angka audit forensik yang tercatat di `spec.md`; evaluasi ulang artefak 2.2.0 dengan ekstraktor fitur saat ini memberi `RMSLE 1.1270`, `PosLogMAE 1.6245`, `Spearman 0.5203` dan `Cov95_pos 83.83%` — tetap kalah dari 3.0.0. Ekstensi dual-track membawa provenance `source_status: unverified_external_submit_18dec` + SHA-256 `1709eab5…` dan tidak pernah tercampur ke artefak resmi.

## 2. Resolusi Studi Kasus Forensik

### 2.1 Benchmark eksternal 2026 (prediksi share-scaled)

| Kasus | Aktual | 3.0.0 resmi pred (rasio) | 3.0.0-ext2026 OOF pred (rasio) |
|---|---:|---:|---:|
| Unhas ALL | 8,554 | 7,768.1 (0.91×) | 9,880.7 (1.16×) |
| Unpad ALL | 110 | 163.2 (1.48×) | 133.6 (1.21×) |
| Unhas Pustakawan | 164 | 30.4 (0.19×) | 59.5 (0.36×) |
| Unpad Pustakawan | 12 | 13.2 (1.10×) | 15.5 (1.29×) |
| UB Pustakawan | 179 | 41.2 (0.23×) | 68.7 (0.38×) |
| ITB Pustakawan | 73 | 21.6 (0.30×) | 30.3 (0.42×) |
| Unesa Pustakawan (semua) | 127 | 66.5 (0.52×) | 102.5 (0.81×) |
| Unesa UPT Pustakawan | 76 | 19.3 (0.25×) | 32.5 (0.43×) |
| Unesa Fakultas Pustakawan (3 baris) | 22 | 35.4 (1.61×) | 52.5 (2.39×) |
| SMA Unggul Garuda (271 baris) | 1,028 | 3,551.6 (3.45×) | 1,055.7 (1.03×) |

- **Separasi UPT vs Fakultas (Unesa):** 3.0.0 resmi `UPT per baris 19.28` > `Fakultas per baris 11.80`; ext OOF `32.45` > `17.51`.
- **Unhas > Unpad Pustakawan:** resmi `30.41` > `13.23`; ext OOF `59.52` > `15.53`.
- **SMA Unggul Garuda:** resmi 0-shot masih over-predict `3.45×` karena fitur `is_garuda_unit` tidak memiliki dukungan 2024 (koefisien 0); artefak ext2026 yang dilatih joint memangkas ke `1.03×` (terkoreksi).
- **Unhas ALL overshoot:** resmi 0-shot `0.91×` (tidak overshoot); ext OOF `1.16×` (overshoot terkendali, jauh di bawah prediksi joint lama `~12.375`).
- **Catatan kehati-hatian Kemenkeu ITJEN ($k=4$):** meski `is_non_upt_perpus` tidak lagi menembak Kemenkeu, titik alokasi ITJEN tetap rendah (`point=7.70`, `ci_high=49.30` resmi; `point=10.32`, `ci_high=60.50` ext2026) karena porsi besar kuota SMA Bea Cukai & S-1 Akuntansi/Hukum di Kemenkeu menyedot share instansi. Perlakukan ITJEN secara konservatif pada batas atas interval (`ci_high ~50–60`), bukan angka titik tunggal ~8 pelamar.

### 2.2 Interval alokasi nasional 230 target UMUM S-1 (jumlah per unit; tepat `(point, ci_low, ci_high)`)

| Unit / Kasus | k | n | 2.2.0 arsip `(point, lo, hi)` | 3.0.0 resmi `(point, lo, hi)` | 3.0.0-ext2026 `(point, lo, hi)` |
|---|---:|---:|---:|---:|---:|
| Unhas Pustakawan | 7 | 2 | (59.63, 4.45, 450.13) | (68.93, 4.54, 451.52) | (124.36, 6.85, 605.03) |
| Unpad Pustakawan | 2 | 2 | (29.83, 2.22, 225.18) | (14.84, 1.42, 103.21) | (21.98, 1.46, 134.54) |
| UB Pustakawan | 6 | 2 | (129.00, 9.62, 973.78) | (92.51, 5.96, 602.12) | (144.95, 7.71, 694.51) |
| ITB Pustakawan | 2 | 1 | (56.89, 4.24, 429.48) | (28.51, 1.75, 183.01) | (44.82, 2.67, 263.44) |
| Unesa UPT Pustakawan | 3 | 2 | (60.74, 4.53, 458.51) | (43.29, 2.79, 281.77) | (68.16, 4.30, 409.13) |
| Unesa Fakultas Pustakawan | 3 | 3 | (89.67, 6.69, 676.91) | (63.23, 3.88, 405.91) | (93.41, 5.55, 548.99) |
| SMA Unggul Garuda Pustakawan | 7 | 7 | (87.89, 6.55, 663.48) | (74.09, 5.85, 512.91) | (27.60, 5.87, 308.94) |

- Interpretasi: `point` per unit disajikan sebagai jumlah eksak; `ci_low`/`ci_high` adalah jumlah batas bawah/atas per formasi dalam unit tersebut (bukan penjumlahan independen). Nilai per formasi tersedia di `data/estimates*/estimates_all.csv` dan `estimates_2.2.0/estimates_all.csv`.

## 3. Stabilitas Lintas 23 Instansi Nasional 2026

- Semua **23/23** instansi mempertahankan konservasi total poin eksak (`max |Σpoint − total resmi| = 5.82e-11`), **0** interval invalid, dan **0** formasi hilang. Pergeseran share formasi teratas terbesar `7.83` poin persentase (Kejaksaan); arah perubahan konsisten dalam batas wajar.

| Instansi | Formasi | Total resmi | Top-share 2.2 | Top-share 3.0 | Top-share ext | Median rel-width 2.2 | 3.0 | ext |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Badan Gizi Nasional | 552 | 86,876 | 1.2% | 3.3% | 2.6% | 7.47 | 5.39 | 5.82 |
| Badan Intelijen Negara | 202 | 7,215 | 5.4% | 5.1% | 6.4% | 7.47 | 5.39 | 4.59 |
| Badan Pemeriksa Keuangan | 51 | 54,348 | 21.1% | 19.7% | 19.8% | 7.47 | 5.39 | 4.59 |
| Badan Pengawasan Keuangan dan Pembangunan | 27 | 90,068 | 61.3% | 62.5% | 62.2% | 7.47 | 5.39 | 4.59 |
| Badan Pusat Statistik | 135 | 197,565 | 15.8% | 16.8% | 17.0% | 7.47 | 6.36 | 5.82 |
| Badan Siber dan Sandi Negara | 2 | 23,052 | 99.9% | 99.9% | 99.9% | 4.20 | 3.65 | 2.77 |
| Kejaksaan Republik Indonesia | 30 | 11,618 | 44.8% | 37.0% | 39.5% | 7.47 | 5.39 | 4.59 |
| Kementerian Agama | 2319 | 38,434 | 3.3% | 1.2% | 1.2% | 7.47 | 6.36 | 5.82 |
| Kementerian Hak Asasi Manusia | 16 | 147,639 | 51.3% | 46.5% | 45.8% | 7.47 | 5.39 | 4.59 |
| Kementerian Hukum | 53 | 202,095 | 21.0% | 19.8% | 19.0% | 7.47 | 5.39 | 5.82 |
| Kementerian Imigrasi dan Pemasyarakatan | 206 | 287,625 | 56.7% | 59.2% | 59.7% | 7.47 | 6.36 | 5.82 |
| Kementerian Kehutanan | 3782 | 341,558 | 3.4% | 3.0% | 2.9% | 7.47 | 10.21 | 10.98 |
| Kementerian Kelautan dan Perikanan | 606 | 64,861 | 5.9% | 11.0% | 7.7% | 7.47 | 6.36 | 5.82 |
| Kementerian Kependudukan Dan Pembangunan Keluarga/Badan Kependudukan Dan Keluarga Berencana Nasional | 173 | 27,787 | 8.8% | 8.7% | 8.7% | 7.47 | 5.39 | 4.59 |
| Kementerian Kesehatan | 9922 | 54,957 | 2.0% | 0.8% | 0.8% | 7.47 | 10.21 | 10.98 |
| Kementerian Keuangan | 158 | 49,582 | 49.2% | 52.4% | 52.7% | 7.47 | 6.36 | 5.82 |
| Kementerian Koperasi | 274 | 66,772 | 17.3% | 15.1% | 15.6% | 7.47 | 6.36 | 5.82 |
| Kementerian Luar Negeri | 24 | 8,792 | 17.7% | 23.4% | 22.8% | 7.47 | 5.39 | 4.59 |
| Kementerian Pendidikan Dasar dan Menengah | 1229 | 102,485 | 2.9% | 2.0% | 1.9% | 7.47 | 6.36 | 5.82 |
| Kementerian Pendidikan Tinggi, Sains, dan Teknologi | 7254 | 91,971 | 0.9% | 3.1% | 3.4% | 7.47 | 10.21 | 10.98 |
| Kementerian Pertanian | 1013 | 130,244 | 1.7% | 2.2% | 2.3% | 7.47 | 6.36 | 5.82 |
| Kepolisian Negara | 633 | 19,135 | 0.9% | 1.8% | 1.4% | 7.47 | 5.39 | 4.59 |
| Mahkamah Agung RI | 22 | 85,845 | 46.0% | 51.0% | 50.2% | 7.47 | 5.39 | 4.59 |

- Catatan: beberapa instansi dengan ribuan formasi kecil (Kehutanan, Kesehatan, Kemendiktisaintek) memiliki median relative width lebih lebar pada 3.0 karena stratum share-tier kecil memakai `q_high` lebih lebar secara lokal, namun mean interval global turun (lihat §1) dan coverage eksternal membaik.

## 4. Dampak pada 230 Target UMUM S-1 Ilmu Perpustakaan

| Track | Matched | Baris skenario | M* median | M* maks | M* status (found/floor/capped) | Kontradiksi Stress/M* | Ledakan LogNormal >1.25× |
|---|---:|---:|---:|---:|---|---:|---:|
| 2.2.0 | 230/230 | 920 | 1.88 | 10.00 | 169/37/24 | 0 | 0/230 (maks rasio 1.082) |
| 3.0.0 | 230/230 | 920 | 2.07 | 10.00 | 162/56/12 | 0 | 0/230 |
| ext2026 | 230/230 | 920 | 1.83 | 10.00 | 172/45/13 | 0 | 0/230 |

### 4.1 Median cutoff P50/P80/P90 dan `P(Lolos | 440)` per skenario

| Track | Skenario | P50 median | P80 median | P90 median | `P(Lolos|440)` median | Target `P<0.90` |
|---|---|---:|---:|---:|---:|---:|
| 2.2.0 | Base/Linear | 388.7 | 416.0 | 427.7 | 0.963 | 34 |
| 2.2.0 | Stress/High | 395.1 | 419.9 | 430.9 | 0.948 | 37 |
| 2.2.0 | Stress+CarryOver(emp) | 396.4 | 421.6 | 432.4 | 0.946 | 43 |
| 2.2.0 | Stress+CarryOver(15%) | 412.2 | 432.9 | 441.0 | 0.890 | 127 |
| 3.0.0 | Base/Linear | 391.2 | 415.4 | 426.1 | 0.969 | 31 |
| 3.0.0 | Stress/High | 396.4 | 419.3 | 430.0 | 0.956 | 55 |
| 3.0.0 | Stress+CarryOver(emp) | 398.5 | 421.0 | 430.9 | 0.954 | 66 |
| 3.0.0 | Stress+CarryOver(15%) | 413.0 | 431.8 | 440.6 | 0.897 | 118 |
| ext2026 | Base/Linear | 392.0 | 417.3 | 428.1 | 0.963 | 29 |
| ext2026 | Stress/High | 397.6 | 421.2 | 431.9 | 0.948 | 45 |
| ext2026 | Stress+CarryOver(emp) | 399.3 | 423.0 | 433.1 | 0.944 | 49 |
| ext2026 | Stress+CarryOver(15%) | 416.8 | 436.0 | 443.0 | 0.868 | 138 |

### 4.2 Sensitivitas Top-20 Shortlist

- Overlap Top-20: **9/20** (`3.0.0 vs 2.2.0`), **10/20** (`ext vs 2.2.0`), **15/20** (`ext vs 3.0.0`).
- Rank #1: 2.2.0 = Universitas Timor UPA; 3.0.0 = Universitas Pattimura Fakultas Hukum; ext2026 = SMA Unggul Garuda Manokwari.

| Rank | 2.2.0 | 3.0.0 resmi | 3.0.0-ext2026 |
|---:|---|---|---|
| 1 | Kementerian Pendidikan Tinggi, Sains, dan Teknologi — 2453 \| Universitas Timor \| Unit Penunjang Akademik Perpustakaan (P=0.999, M*=10.00) | Kementerian Pendidikan Tinggi, Sains, dan Teknologi — 2040 \| Universitas Pattimura \| Fakultas Hukum \| Bagian Umum (P=1.000, M*=10.00) | Kementerian Pendidikan Tinggi, Sains, dan Teknologi — 185 \| SMA Unggul Garuda Manokwari, Provinsi Papua Barat (P=1.000, M*=10.00) |
| 2 | Kementerian Pendidikan Tinggi, Sains, dan Teknologi — 185 \| SMA Unggul Garuda Manokwari, Provinsi Papua Barat (P=0.999, M*=10.00) | Kementerian Pendidikan Tinggi, Sains, dan Teknologi — 2453 \| Universitas Timor \| Unit Penunjang Akademik Perpustakaan (P=1.000, M*=10.00) | Kementerian Pendidikan Tinggi, Sains, dan Teknologi — 182 \| SMA Unggul Garuda Timor Tengah Selatan, Provinsi Nusa Tenggara Timur (P=1.000, M*=10.00) |
| 3 | Kementerian Pendidikan Tinggi, Sains, dan Teknologi — 2049 \| Universitas Pattimura \| Unit Penunjang Akademik Perpustakaan \| Subbagian Umum (P=0.999, M*=10.00) | Kementerian Pendidikan Tinggi, Sains, dan Teknologi — 2049 \| Universitas Pattimura \| Unit Penunjang Akademik Perpustakaan \| Subbagian Umum (P=1.000, M*=10.00) | Kementerian Keuangan — Inspektorat Jenderal (ITJEN) (P=0.999, M*=9.70) |
| 4 | Kementerian Pendidikan Tinggi, Sains, dan Teknologi — 1913 \| Universitas Nusa Cendana \| Unit Pelaksana Teknis Perpustakaan (P=0.999, M*=10.00) | Kementerian Keuangan — Inspektorat Jenderal (ITJEN) (P=0.999, M*=10.00) | Kementerian Pendidikan Tinggi, Sains, dan Teknologi — 184 \| SMA Unggul Garuda Bulungan, Provinsi Kalimantan Utara (P=0.999, M*=10.00) |
| 5 | Kementerian Pendidikan Tinggi, Sains, dan Teknologi — 1914 \| Universitas Nusa Cendana \| Unit Pelaksana Teknis Perpustakaan (P=0.999, M*=10.00) | Kementerian Pendidikan Tinggi, Sains, dan Teknologi — 1914 \| Universitas Nusa Cendana \| Unit Pelaksana Teknis Perpustakaan (P=0.999, M*=10.00) | Kementerian Pendidikan Tinggi, Sains, dan Teknologi — 2453 \| Universitas Timor \| Unit Penunjang Akademik Perpustakaan (P=0.999, M*=10.00) |
| 6 | Kementerian Pendidikan Tinggi, Sains, dan Teknologi — 2040 \| Universitas Pattimura \| Fakultas Hukum \| Bagian Umum (P=0.999, M*=10.00) | Kementerian Pendidikan Tinggi, Sains, dan Teknologi — 185 \| SMA Unggul Garuda Manokwari, Provinsi Papua Barat (P=0.999, M*=10.00) | Kementerian Pendidikan Tinggi, Sains, dan Teknologi — 1914 \| Universitas Nusa Cendana \| Unit Pelaksana Teknis Perpustakaan (P=0.998, M*=10.00) |
| 7 | Kementerian Kehutanan — Kementerian Kehutanan \| Direktorat Jenderal Konservasi Sumber Daya Alam dan Ekosistem \| Ba (P=0.998, M*=10.00) | Kementerian Pendidikan Tinggi, Sains, dan Teknologi — 1913 \| Universitas Nusa Cendana \| Unit Pelaksana Teknis Perpustakaan (P=0.998, M*=10.00) | Kementerian Pendidikan Tinggi, Sains, dan Teknologi — 187 \| SMA Unggul Garuda Mempawah, Provinsi Kalimantan Barat (P=0.998, M*=10.00) |
| 8 | Kementerian Kehutanan — Kementerian Kehutanan \| Direktorat Jenderal Konservasi Sumber Daya Alam dan Ekosistem \| Ba (P=0.998, M*=10.00) | Kementerian Pendidikan Tinggi, Sains, dan Teknologi — 182 \| SMA Unggul Garuda Timor Tengah Selatan, Provinsi Nusa Tenggara Timur (P=0.998, M*=10.00) | Kementerian Pendidikan Tinggi, Sains, dan Teknologi — 2040 \| Universitas Pattimura \| Fakultas Hukum \| Bagian Umum (P=0.997, M*=10.00) |
| 9 | Kementerian Kehutanan — Kementerian Kehutanan \| Direktorat Jenderal Konservasi Sumber Daya Alam dan Ekosistem \| Ba (P=0.998, M*=10.00) | Kementerian Pertanian — Kementerian Pertanian \| BADAN PERAKITAN DAN MODERNISASI PERTANIAN \| BALAI BESAR PENERAPAN  (P=0.997, M*=10.00) | Kementerian Pendidikan Tinggi, Sains, dan Teknologi — 1913 \| Universitas Nusa Cendana \| Unit Pelaksana Teknis Perpustakaan (P=0.997, M*=10.00) |
| 10 | Kementerian Pendidikan Tinggi, Sains, dan Teknologi — 182 \| SMA Unggul Garuda Timor Tengah Selatan, Provinsi Nusa Tenggara Timur (P=0.998, M*=10.00) | Badan Gizi Nasional — Badan Gizi Nasional \| KPPG Kelas I Maluku \| Bagian Umum dan Ketatausahaan (P=0.997, M*=8.35) | Kementerian Pendidikan Tinggi, Sains, dan Teknologi — 183 \| SMA Unggul Garuda Konawe Selatan, Provinsi Sulawesi Tenggara (P=0.997, M*=10.00) |
| 11 | Kementerian Kependudukan Dan Pembangunan Keluarga/Badan Kependudukan Dan Keluarga Berencana Nasional — Kementerian Kependudukan dan Pembangunan Keluarga/Badan Kependudukan dan Keluarga Berencan (P=0.998, M*=10.00) | Badan Gizi Nasional — Badan Gizi Nasional \| KPPG Kelas I Nusa Tenggara Timur \| Bagian Umum dan Ketatausahaan (P=0.997, M*=8.35) | Kementerian Pendidikan Tinggi, Sains, dan Teknologi — 2049 \| Universitas Pattimura \| Unit Penunjang Akademik Perpustakaan \| Subbagian Umum (P=0.997, M*=10.00) |
| 12 | Kementerian Kehutanan — Kementerian Kehutanan \| Direktorat Jenderal Konservasi Sumber Daya Alam dan Ekosistem \| Ba (P=0.998, M*=10.00) | Kementerian Pendidikan Tinggi, Sains, dan Teknologi — 1986 \| Universitas Palangka Raya \| Unit Penunjang Akademik Perpustakaan (P=0.997, M*=10.00) | Kementerian Kependudukan Dan Pembangunan Keluarga/Badan Kependudukan Dan Keluarga Berencana Nasional — Kementerian Kependudukan dan Pembangunan Keluarga/Badan Kependudukan dan Keluarga Berencan (P=0.996, M*=10.00) |
| 13 | Kementerian Kehutanan — Kementerian Kehutanan \| Direktorat Jenderal Pengelolaan Daerah Aliran Sungai dan Rehabilit (P=0.998, M*=10.00) | Badan Gizi Nasional — Badan Gizi Nasional \| KPPG Kelas I Papua Barat \| Bagian Umum dan Ketatausahaan (P=0.997, M*=7.68) | Kementerian Pendidikan Dasar dan Menengah — Kementerian Pendidikan Dasar dan Menengah \| Direktorat Jenderal Guru dan Tenaga Kependidik (P=0.995, M*=9.93) |
| 14 | Kementerian Kehutanan — Kementerian Kehutanan \| Direktorat Jenderal Pengelolaan Hutan Lestari \| Balai Pengelolaan  (P=0.997, M*=10.00) | Kementerian Pertanian — Kementerian Pertanian \| BADAN PERAKITAN DAN MODERNISASI PERTANIAN \| BALAI BESAR PENERAPAN  (P=0.996, M*=10.00) | Kementerian Pertanian — Kementerian Pertanian \| BADAN PERAKITAN DAN MODERNISASI PERTANIAN \| BALAI BESAR PENERAPAN  (P=0.995, M*=10.00) |
| 15 | Kementerian Kehutanan — Kementerian Kehutanan \| Direktorat Jenderal Pengelolaan Daerah Aliran Sungai dan Rehabilit (P=0.997, M*=10.00) | Badan Gizi Nasional — Badan Gizi Nasional \| KPPG Kelas I Papua \| Bagian Umum dan Ketatausahaan (P=0.996, M*=7.68) | Kementerian Pendidikan Dasar dan Menengah — Kementerian Pendidikan Dasar dan Menengah \| Direktorat Jenderal Guru dan Tenaga Kependidik (P=0.995, M*=9.93) |
| 16 | Kementerian Kehutanan — Kementerian Kehutanan \| Direktorat Jenderal Planologi Kehutanan \| Balai Pemantapan Kawasan (P=0.997, M*=10.00) | Kementerian Pendidikan Dasar dan Menengah — Kementerian Pendidikan Dasar dan Menengah \| Direktorat Jenderal Guru dan Tenaga Kependidik (P=0.995, M*=10.00) | Badan Gizi Nasional — Badan Gizi Nasional \| KPPG Kelas I Nusa Tenggara Barat \| Bagian Umum dan Ketatausahaan (P=0.995, M*=6.10) |
| 17 | Kementerian Pertanian — Kementerian Pertanian \| BADAN PERAKITAN DAN MODERNISASI PERTANIAN \| BALAI BESAR PENERAPAN  (P=0.997, M*=10.00) | Badan Gizi Nasional — Badan Gizi Nasional \| KPPG Kelas I Maluku Utara \| Bagian Umum dan Ketatausahaan (P=0.995, M*=8.35) | Kementerian Pertanian — Kementerian Pertanian \| BADAN PERAKITAN DAN MODERNISASI PERTANIAN \| BALAI BESAR PENERAPAN  (P=0.995, M*=10.00) |
| 18 | Kementerian Kehutanan — Kementerian Kehutanan \| Direktorat Jenderal Pengelolaan Hutan Lestari \| Balai Pengelolaan  (P=0.997, M*=10.00) | Badan Gizi Nasional — Badan Gizi Nasional \| KPPG Kelas I Nusa Tenggara Barat \| Bagian Umum dan Ketatausahaan (P=0.995, M*=8.35) | Badan Gizi Nasional — Badan Gizi Nasional \| KPPG Kelas I Papua Tengah \| Bagian Umum dan Ketatausahaan (P=0.993, M*=5.75) |
| 19 | Kementerian Pertanian — Kementerian Pertanian \| BADAN PERAKITAN DAN MODERNISASI PERTANIAN \| BALAI BESAR PENERAPAN  (P=0.997, M*=10.00) | Kementerian Pendidikan Tinggi, Sains, dan Teknologi — 187 \| SMA Unggul Garuda Mempawah, Provinsi Kalimantan Barat (P=0.995, M*=8.72) | Badan Gizi Nasional — Badan Gizi Nasional \| KPPG Kelas I Nusa Tenggara Timur \| Bagian Umum dan Ketatausahaan (P=0.993, M*=6.10) |
| 20 | Kementerian Kehutanan — Kementerian Kehutanan \| Direktorat Jenderal Pengelolaan Daerah Aliran Sungai dan Rehabilit (P=0.996, M*=10.00) | Badan Gizi Nasional — Badan Gizi Nasional \| KPPG Kelas I Papua Selatan \| Bagian Umum dan Ketatausahaan (P=0.995, M*=7.68) | Badan Gizi Nasional — Badan Gizi Nasional \| KPPG Kelas I Maluku Utara \| Bagian Umum dan Ketatausahaan (P=0.993, M*=6.10) |

### 4.3 Top-10 resmi 3.0.0 + interval alokasi Base `(point, ci_low, ci_high)`

| Rank | Instansi | Unit | k | Base resmi `(point, lo, hi)` | Stress `[n_low–n_high]` | P Stress | M* |
|---:|---|---|---:|---|---|---:|---:|
| 1 | Kementerian Pendidikan Tinggi, Sains, dan Teknologi | 2040 \| Universitas Pattimura \| Fakultas Hukum \| Bagian Umum | 1 | (2.72, 0.55, 28.32) | 0.7–38.8 | 1.000 | 10.00 (capped_above_threshold) |
| 2 | Kementerian Pendidikan Tinggi, Sains, dan Teknologi | 2453 \| Universitas Timor \| Unit Penunjang Akademik Perpustakaan | 2 | (8.11, 1.63, 84.43) | 2.2–115.6 | 1.000 | 10.00 (capped_above_threshold) |
| 3 | Kementerian Pendidikan Tinggi, Sains, dan Teknologi | 2049 \| Universitas Pattimura \| Unit Penunjang Akademik Perpustakaan \| Subbagian Umum | 1 | (2.76, 0.55, 28.71) | 0.8–39.3 | 1.000 | 10.00 (capped_above_threshold) |
| 4 | Kementerian Keuangan | Inspektorat Jenderal (ITJEN) | 4 | (7.43, 0.46, 47.72) | 0.6–65.3 | 0.999 | 10.00 (capped_above_threshold) |
| 5 | Kementerian Pendidikan Tinggi, Sains, dan Teknologi | 1914 \| Universitas Nusa Cendana \| Unit Pelaksana Teknis Perpustakaan | 1 | (4.68, 0.94, 48.74) | 1.3–66.7 | 0.999 | 10.00 (capped_above_threshold) |
| 6 | Kementerian Pendidikan Tinggi, Sains, dan Teknologi | 185 \| SMA Unggul Garuda Manokwari, Provinsi Papua Barat | 1 | (4.68, 0.94, 48.70) | 1.3–66.7 | 0.999 | 10.00 (capped_above_threshold) |
| 7 | Kementerian Pendidikan Tinggi, Sains, dan Teknologi | 1913 \| Universitas Nusa Cendana \| Unit Pelaksana Teknis Perpustakaan | 1 | (4.68, 0.94, 48.74) | 1.3–66.7 | 0.998 | 10.00 (capped_above_threshold) |
| 8 | Kementerian Pendidikan Tinggi, Sains, dan Teknologi | 182 \| SMA Unggul Garuda Timor Tengah Selatan, Provinsi Nusa Tenggara Timur | 1 | (4.68, 0.94, 48.70) | 1.3–66.7 | 0.998 | 10.00 (capped_above_threshold) |
| 9 | Kementerian Pertanian | Kementerian Pertanian \| BADAN PERAKITAN DAN MODERNISASI PERTANIAN \| BALAI BESAR PENERAPAN MODERNISASI PERTANIAN NUSA TENGGARA TIMUR | 1 | (10.14, 2.04, 105.50) | 2.8–144.5 | 0.997 | 10.00 (capped_above_threshold) |
| 10 | Badan Gizi Nasional | Badan Gizi Nasional \| KPPG Kelas I Maluku \| Bagian Umum dan Ketatausahaan | 3 | (22.04, 1.35, 141.48) | 1.9–193.8 | 0.997 | 8.35 (found) |

## 5. Pemisahan Provenance & Pengelolaan `allocation/2.2.0`

- **`allocation/3.0.0` (resmi BKN-only):** dilatih hanya pada `skd_hist.duckdb` siklus 2024; `provenance.external_data_used=false`; loader menolak artefak resmi yang membawa `external_provenance`.
- **`allocation/3.0.0-ext2026` (dual-track eksperimen):** joint 2024 + benchmark eksternal; wajib `external_provenance` (`source_status: unverified_external_submit_18dec`, SHA-256 file) dan CLI `--allow-experimental-dual-track` + output directory/berkas terpisah untuk `estimate`, `targets`, `shortlist`, `external_posterior`.
- **`allocation_2.2.0.json` diarsipkan** sebagai baseline historis/audit (tidak lagi default); keputusan ADR tercatat di [[decisions|Decisions Log]]. Import/konstanta legacy hanya dipakai untuk membaca arsip & kompatibilitas backward.
- **Vault sinkron:** [[index|Index]], [[decisions|Decisions]], [[session-log|Session Log]], [[changelog|Changelog]], [[01-Projects/CPNS/04-Formasi/Prediksi-SKD-2026|Prediksi-SKD-2026]], [[01-Projects/CPNS/04-Formasi/Dual-Track-Kemendiktisaintek-2026|Dual-Track-Kemendiktisaintek-2026]]; tanpa `file:///` dan tanpa PII.

## 6. Reproduksi

```bash
make calibrate-allocation     # allocation_3.0.0.json + allocation_3.0.0_ext2026.json
make demo                     # reset + ingest + official + project + estimate resmi + validate + pytest
make estimate-ext2026         # dual-track terpisah ke data/estimates_ext2026/
make skd                      # ingest + eda + backtest + targets resmi + shortlist + vault export
make skd-predict-2026-ext2026 # prediksi dual-track terpisah ke data/skd/predictions_2026_ext2026.csv
.venv/bin/python -m cpns_skd.external_posterior --export-vault
.venv/bin/python -m pytest -q
```
