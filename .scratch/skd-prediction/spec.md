# Spec — Prediksi Probabilistik SKD CPNS 2026 (`cpns_skd`)

> **Status:** Approved (2026-12-13)  
> **Repo:** `~/dev/cpnsFormasi` (modul baru di sebelah `cpns_measure`)  
> **Framework:** CRISP-DM selaras standar auditabilitas & interval-based measurement `cpnsFormasi`  
> **Tickets:** `.scratch/skd-prediction/issues/01-*.md` s/d `06-*.md`

---

## 1. Tujuan & Estimand

Menghasilkan keputusan berbasis probabilitas (bukan angka tunggal) untuk:
1. **Shortlist/ranking formasi CPNS 2026** jalur `UMUM` kualifikasi `Exact S-1 Ilmu Perpustakaan = Ya` (191 formasi pada 9 instansi: 104 Arsiparis Ahli Pertama, 47 Pustakawan Ahli Pertama, 40 Penelaah Teknis Kebijakan).
2. **Distribusi batas aman skor SKD ($C_{j,w}$)** (`P50`, `P75`, `P80`, `P90`) — yaitu skor minimal agar masuk peringkat $3k_j$ di antara peserta lulus *passing grade* (PG) ketiga subtes (KepmenPAN-RB 321/2024: TWK $\ge 65$, TIU $\ge 80$, TKP $\ge 166$, Total $\ge 311$, skala maks 550).
3. **Probabilitas lolos SKB**:
   - Grid skor standar: $s \in \{380, 400, 420, 440, 460\}$.
   - Mode personal opsional ($S_{\text{me}}$) dari skor SKD sebelumnya dan/atau riwayat tryout CAT per subtes, termasuk risiko gagal PG di salah satu subtes.

### Guardrails Wajib
- **Zero PII:** Kolom `nama` dan `no_peserta` dari data peserta historis wajib dibuang saat pembacaan di memori dan tidak pernah disimpan ke DuckDB, CSV/Parquet, log, atau output vault.
- **No Point-Only Claims:** Setiap prediksi wajib disertai interval (`P50`–`P90`), skenario pelamar (`Base/Linear` vs `Stress/High` atau `FinalBKN`), dan label keyakinan (`evidence_tier`: `Tier A`, `Tier B`, `Tier C`).
- **Simplicity & Determinism:** Gunakan `numpy` dan `scipy.stats` murni (tanpa dependensi MCMC berat seperti PyMC/Stan), selalu deterministik dengan RNG seed tetap, serta `openpyxl` untuk pembacaan workbook Excel SKD.

---

## 2. Sumber Data & Ruang Lingkup

- **Korpus Historis SKD (MVP, Pluggable):** 6 workbook Excel SKD 2024 berformat seragam 8-sheet (`Perpusnas`, `Kemenkeu`, `KKP`, `Kemendag`, `Kementan`, `PUPR` — 3 overlap langsung dengan target 2026, 3 donor K/L & profil Pustakawan/Arsiparis). Penambahan workbook instansi/periode baru dengan skema sama harus langsung terbaca saat *re-run*.
- **Target 2026:** Daftar formasi S-1 Perpustakaan SSCASN 2026, difilter ke jalur `UMUM` + `Exact S-1 Ilmu Perpustakaan = Ya` (191 formasi; 39 formasi serumpun disimpan sebagai flag opsional di luar ranking utama).
- **Estimasi Pelamar 2026 ($N_{\text{new}}$):** Estimasi interval per formasi dan proyeksi penutupan 21 Des 2026 (`Base/Linear` vs `Stress/High`) dari pipeline `cpns_measure`, plus mekanisme *override* untuk angka pelamar final resmi BKN pascapenutupan.

---

## 3. Metode Statistik Inti

1. **Hierarchical Empirical Bayes (*Partial Pooling*):**
   - Rasio hadir ($p_{\text{hadir}}$) dan rasio lulus PG ($p_{\text{PG}}$) dimodelkan dengan Beta-Binomial Empirical Bayes.
   - Distribusi skor kondisional lulus PG $F_j(x \mid \text{lulus PG})$ memakai efek aditif ter-shrinkage:
     $$\mu_j = \mu_0 + \hat{\alpha}_{\text{instansi}(j)} + \hat{\gamma}_{\text{jabatan}(j)} + \hat{\eta}_{\text{breadth}(j)}$$
     dengan kelompok jabatan (`pustakawan`, `arsiparis`, `penelaah_kebijakan`, `s1_sosial_admin`, `s1_teknis_stem`, `s1_lainnya`) dan keterbukaan jurusan (`eksklusif_perpus`, `serumpun_terbatas`, `lintas_jurusan_lebar`).
   - *Data hygiene* CPNS: peserta pakai nilai tahun sebelumnya (`tahun_skd != 2024`) dipisahkan dari estimasi $p_{\text{hadir}}$ & kesulitan soal 2024; formasi *censored* ($M \le 3k$) tidak dipakai sebagai cutoff kompetitif.
   - Target `Tier B` (instansi belum punya SKD 2024) dan `Tier C` (badan baru seperti BGN) menerima varians tambahan antar-instansi ($\sigma_{\text{inst}}^2$) agar interval prediksi melebar secara jujur.
   - Pergeseran kesulitan soal antar-periode: $\delta_t \sim \mathcal{N}(0, \tau^2)$ dengan default $\tau = 15$ poin dan uji sensitivitas $\tau \in \{10, 15, 20\}$.
2. **Simulasi Monte Carlo Cepat (*Exact Beta Order-Statistic Trick*):**
   - Untuk setiap iterasi $b = 1 \dots B$ ($B = 10{,}000$): tarik $N_{j,w}^{(b)}$, lalu $H^{(b)} \sim \text{Binomial}(N_{j,w}^{(b)}, p_{\text{hadir}}^{(b)})$ dan $M^{(b)} \sim \text{Binomial}(H^{(b)}, p_{\text{PG}}^{(b)})$.
   - Jika $M^{(b)} \le 3k_j \implies C_{j,w}^{(b)} = 311$.
   - Jika $M^{(b)} > 3k_j \implies U^{(b)} \sim \text{Beta}(M^{(b)} - 3k_j + 1,\, 3k_j)$ dan $C_{j,w}^{(b)} = \text{clip}(F_j^{-1}(U^{(b)}) + \delta_t^{(b)}, 311, 550)$.
3. **Backtesting & Kondisi Batal:**
   - Validasi via **Leave-One-Formasi-Out (LOFO)** dan **Leave-One-Instansi-Out (LOIO)** dengan metrik *empirical coverage* (target 80% PI $\in [75\%, 85\%]$, 90% PI $\in [85\%, 95\%]$), **CRPS**, dan **Brier Score** vs baseline naif.
   - Kondisi batal otomatis: perubahan PG/jumlah soal, snapshot pendaftaran $> 72$ jam saat fase pendaftaran aktif, atau kegagalan kalibrasi LOIO di luar batas toleransi.

---

## 4. Peta Ticket & Urutan Dependensi

- `01` — End-to-End Tracer Bullet: Zero-PII SKD 2024 Ingest to Baseline Cutoff Simulator *(unblocked)*
- `02` — 2026 Exact S-1 Ilmu Perpustakaan Target Bridge & Multi-Scenario Applicant Scaling *(blocked by: 01)*
- `03` — Hierarchical Empirical Bayes Shrinkage, Domain Features & Donor-Tier Uncertainty *(blocked by: 02)*
- `04` — Calibration Backtest Suite (LOFO & LOIO) & Cross-Year Shift Sensitivity *(blocked by: 03)*
- `05` — Personal Score Mode ($S_{\text{me}}$), Subtest PG Risk & Score-Gap Calculator *(blocked by: 03)*
- `06` — Unified Workflow, Conservative Decision Shortlist & Vault Export *(blocked by: 04, 05)*
