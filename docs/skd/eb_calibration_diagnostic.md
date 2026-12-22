# SKD EB v2 — Diagnostic Residual & Tail Sources (Unbiased Kleinman + 4-Factor Location-Region)

- Status kalibrasi: **warning** (LOIO macro Cov80 **0.732** sedikit di bawah target `[0.75, 0.85]`; LOFO Cov80 **0.767** di dalam target)
- Family terpilih: **normal** (CRPS lebih rendah dari `skew`)

## Metrik Utama (LOFO/LOIO ex-ante 2.202 formasi)

| Metrik | Pre-Location (v2) | + Location-Region (v2.2) | Δ |
|---|---:|---:|---:|
| LOFO:normal Cov80 | **0.771** | 0.767 | -0.003 |
| LOFO:normal Cov90 | 0.861 | **0.871** | +0.010 |
| LOFO:normal CRPS | 12.401 | **12.010** | -0.391 |
| LOFO:normal Brier | 0.0997 | **0.0963** | -0.0034 |
| LOIO:normal Cov80 | **0.718** | 0.716 | -0.002 |
| LOIO:normal Cov90 | 0.817 | **0.820** | +0.002 |
| LOIO:normal CRPS | 15.342 | **14.833** | -0.509 |
| LOIO:normal Brier | 0.1260 | **0.1216** | -0.0044 |
| LOIO:skew Cov80 | **0.722** | 0.716 | -0.006 |
| LOIO:skew Cov90 | 0.825 | **0.829** | +0.004 |
| LOIO:skew CRPS | 15.465 | **14.974** | -0.491 |
| LOIO:skew Brier | 0.1274 | 0.1274 | 0.000 |

## Dekomposisi Varians, Efek Wilayah & Prior Rate (fit penuh 2024)

- `mu0` = **383.294**
- `sigma_within` = **28.581** (deviasi peserta terhadap rata-rata formasi sendiri; dof within)
- `tau_formation` = **6.159** (turun dari `6.678` karena variasi antar-wilayah kini dijelaskan oleh faktor `location_region`)
- `sigma_inst` = **5.176**, ridge $\lambda$ (empirical Bayes marginal likelihood) = **47.270**
- **Efek skor 4-faktor simultan (`region_effects`):** `jawa_bali` **`+2.865`**, `pusat_jabodetabek` **`+0.349`**, `sumatera` **`-1.553`**, `kalimantan_sulawesi` **`-4.901`**, `nt_maluku_papua` **`-8.401`**.
- **Shift log-odds `p_PG` intra-instansi (EB-shrunk, zero-centered):** `jawa_bali` **`+0.3608`**, `pusat_jabodetabek` **`+0.0038`**, `sumatera` **`-0.0826`**, `kalimantan_sulawesi` **`-0.3455`**, `nt_maluku_papua` **`-0.5519`**.
- Prior lintas-instansi Kleinman (Tier B/C, unbiased pada dominansi `n = 1`): `pg_prior_global = Beta(6.45, 5.47)` ($\kappa = 11.92$), `hadir_prior_global = Beta(111.52, 9.99)` ($\kappa = 121.51$).
- Konsentrasi *within-agency* Tier A `p_PG` (`pg_within_kappa_by_agency`): rentang **14.82–36.50** (selalu $\ge$ prior lintas-instansi `11.92`, tidak pernah lebih lebar dari Tier B/C).

## Rincian LOIO per Instansi (2.202 formasi)

| Instansi | n | Cov80 | CRPS |
|---|---:|---:|---:|
| Kementerian Kesehatan | 236 | 0.860 | 11.34 |
| Perpustakaan Nasional RI | 41 | 0.854 | 10.75 |
| Kementerian Komunikasi dan Informatika | 183 | 0.820 | 14.56 |
| Kementerian Dalam Negeri | 116 | 0.793 | 14.18 |
| Kementerian Pertanian | 288 | 0.767 | 14.76 |
| Kementerian Ketenagakerjaan | 155 | 0.761 | 14.63 |
| Kementerian Perdagangan | 20 | 0.750 | 13.68 |
| Kementerian Kelautan dan Perikanan | 30 | 0.733 | 11.47 |
| Kementerian Pendidikan, Kebudayaan, Riset dan Teknologi | 374 | 0.706 | 16.58 |
| Pemerintah Provinsi Daerah Khusus Ibukota Jakarta | 481 | 0.657 | 14.39 |
| Kementerian Keuangan | 29 | 0.586 | 9.02 |
| Kementerian Pekerjaan Umum dan Perumahan Rakyat | 249 | 0.498 | 18.95 |

## Validasi Temporal (`2021 -> 2024`, baseline `delta_year = 0`, `tau_year = 15`)

- `all_2024_ex_ante` ($n = 2.202$): **Cov80 = 0.825**, **Cov90 = 0.912**, bias = -10.0, CRPS = **15.10**.
- `unseen_agencies_2021_to_2024` ($n = 1.757$): **Cov80 = 0.851**, **Cov90 = 0.933**, bias = -6.5, CRPS = **14.16**.
- `paired_agencies_2021_to_2024` ($n = 445$): Cov80 = 0.719, Cov90 = 0.829, bias = -24.0, CRPS = **18.80**.
- `empirical` (`delta_year = -8.91`, `tau_year = 10.0`, $n = 2.202$): Cov80 = 0.736, Cov90 = 0.842, bias = -1.5, CRPS = **14.64**.
