---
title: "03 — Estimasi berinterval"
date: 2026-12-06
tags:
  - project/cpnsFormasi
  - measurement/estimation
status: draft
project: cpnsFormasi
---

# 03 — Estimasi, bukan angka tunggal

> Kembali ke: [[README|📁 Indeks Pengukuran]]

Output yang dilarang: satu angka desimal presisi untuk formasi yang tidak pernah dikirim angkanya. Output yang diminta: **titik + interval + metode + asumsi + tanggal**.

## 3.1 Urutan metode

Gunakan yang paling kiri lebih dulu; pindah ke kanan hanya bila syaratnya tidak terpenuhi.

1. **Angka langsung** dari respons server ke sesi sendiri (bila ada field pelamar). Status [A].
2. **Rekonstruksi** dari daftar peserta (jumlah unik). Status [A].
3. **Capture–recapture Chapman** bila ada dua daftar parsial independen atas populasi yang sama.
4. **Bounds** dari total instansi, kuota, dan kapasitas SKD.
5. **Model hierarkis Bayesian** dengan shrinkage, untuk mengisi sel yang kosong.
6. **Alokasi proporsional sederhana** hanya sebagai baseline pembanding.

## 3.2 Angka langsung

Bila `jumlah_pelamar` ada di DOM/JSON sesi sendiri:

- Simpan nilai + `captured_at` + formasi key.
- Jangan menjumlahkan lintas snapshot (double count). Ambil satu snapshot final per timestamp.
- Tetap hitung interval: angka server bisa stale/cache. Gunakan selisih dua capture berdekatan untuk estimasi error baca; bila identik, error baca = 0, bukan error sampling.
- Bila angka adalah "jumlah lulus verifikasi", jangan beri label `F`; itu `P` atau `S`.

## 3.3 Capture–recapture (Chapman)

Syarat:

- Dua daftar \(A\) dan \(B\) adalah sampel dari **populasi yang sama** (mis. dua pengumuman peserta SKD dari dua sumber/instansi, atau dua snapshot daftar yang independen).
- Keanggotaan tidak sempurna (tidak semua orang ada di kedua daftar).
- Individu dapat dicocokkan dengan kunci pseudonim (nomor peserta).
- Populasi tertutup selama periode tangkap.
- Peluang tertangkap kira-kira sama (atau bias diketahui).

Rumus:

\[
\hat N = \frac{(n_1+1)(n_2+1)}{m+1} - 1
\]

dengan \(n_1=|A|\), \(n_2=|B|\), \(m=|A \cap B|\). Varians:

\[
\widehat{\mathrm{Var}}(\hat N)=
\frac{(n_1+1)(n_2+1)(n_1-m)(n_2-m)}
{(m+1)^2(m+2)}
\]

Interval 95% log-normal:

\[
\exp\left(\ln \hat N \pm 1.96\sqrt{\ln\left(1+\frac{\widehat{\mathrm{Var}}}{\hat N^2}\right)}\right)
\]

Batas bawah dipotong pada \(\max(n_1,n_2)\).

Kegagalan yang harus dilaporkan, bukan disembunyikan:

- \(m=0\): Chapman masih bisa dihitung, interval sangat lebar; jangan pakai untuk ranking.
- Daftar saling bergantung (B diambil dari A): estimasi bias ke bawah.
- Heterogenitas peluang (formasi populer muncul di kedua daftar, formasi sepi tidak): Chapman mengasumsikan campuran sama; laporkan stratifikasi per formasi.
- Perbedaan definisi (A = MS, B = diundang SKD): yang diestimasi adalah populasi **gabungan**, bukan `F`. Konversi ke `F` butuh asumsi terpisah.

## 3.4 Bounds

Untuk tiap formasi \(f\) di instansi \(a\):

- \(N_f \ge \max(P_f, H_f)\) (peserta yang lolos/hadir pasti bagian dari pelamar).
- \(N_f \le N_a - \sum_{g \ne f} \max(P_g, H_g)\) bila semua formasi lain punya batas bawah.
- \(H_f \le \min(N_f,\,3Q_f)\) [U: aturan peringkat 3×].
- \(0 \le N_f \le N_a\).
- \(\sum_{f \in a} N_f = N_a\) (bila satu orang satu formasi).

Bila batas bawah > batas atas, ada pelanggaran invariant; hentikan estimasi.

## 3.5 Model hierarkis Bayesian (shrinkage)

Dipakai hanya untuk sel tanpa angka langsung. Tujuannya bukan "menebak tepat", tetapi meminjam pola formasi lain dan menghasilkan interval yang jujur.

Model:

\[
\begin{aligned}
N_a &\sim \text{resmi (fixed)} \\
\mathbf{N}_a \mid N_a, \mathbf{p}_a &\sim \text{Multinomial}(N_a, \mathbf{p}_a) \\
\mathbf{p}_a &= \text{softmax}(\boldsymbol{\eta}_a) \\
\eta_{f} &= \beta_0 + \mathbf{x}_f^\top \boldsymbol{\beta} + u_a + v_{f} \\
u_a &\sim \mathcal N(0, \sigma_u^2), \quad v_f \sim \mathcal N(0, \sigma_v^2)
\end{aligned}
\]

Kovariat \(\mathbf{x}_f\): \(\log Q_f\), jenis formasi, jenjang pendidikan, indikator lokasi ibu kota/remote, keluarga jabatan, dan (bila ada) hasil tahun lalu. Prior \(\beta\) regularized normal; \(\sigma\) half-normal. Posterior dengan NUTS (PyMC); jika PyMC tidak tersedia, fallback ke Dirichlet–Multinomial empiris:

\[
\mathbf{p}_a \sim \text{Dirichlet}(\alpha_0 \mathbf{w}_a), \quad
N_f / N_a \sim \text{Beta}(\alpha_0 w_f,\ \alpha_0 (1-w_f))
\]

Bobot baseline 1.0.0 \(w_f \propto Q_f^{0.6} \cdot \text{jenis} \cdot \text{pendidikan} \cdot \text{lokasi}\) adalah **[U]** awal dan diganti oleh prior terkalibrasi empiris **`allocation/3.0.0`**: model log-linear multinomial terkondisi (ridge) 38 fitur terpilih (kuota, breadth jurusan, perpustakaan eksklusif, presedensi jenjang saling eksklusif + `edu_profesi`, tier flagship Jawa/regional + Garuda/`is_rs_unit`, jenis formasi, 5 indikator wilayah unit lokasi universal `cpns_measure.location.classify_location_region`, job-family `job_*`, subunit perpustakaan UPT/non-UPT/nomenklatur, `log_same_jab_reg_count`; tanpa fitur gaji). Interval kredibel 95% memakai kuantil multiplikatif empiris *equal-tailed* OOS **terstratifikasi per predicted-share tier** (`edges=[1e-6, 1e-5, 1e-4, 1e-3]`, `minimum_samples=50`, shrinkage pseudo-count `200`, fallback global `q_low`/`q_high`) dengan `ci_low = point * q_low[stratum]`, `ci_high = min(total, point * q_high[stratum])`; *scale-invariant* dan bebas pole di nol. LOIO 2024: `share_mae 0,000623`, `share_log_mae 0,5016`, `PosLogMAE 0,5481`, `Cov95_pos 95,25%` (miss bawah/atas `2,45%/2,30%`, width positif `0,005616`); 0-shot 2026: `RMSLE 0,9797`, `PosLogMAE 0,9197`, `Spearman 0,5839`, `Cov95_pos 98,01%`. Artefak resmi `docs/measurement/reference/allocation_3.0.0.json` (dibangun via `make calibrate-allocation`); baseline `docs/measurement/reference/allocation_2.2.0.json` diarsipkan untuk audit. Jalur eksperimen **`allocation/3.0.0-ext2026`** joint 2024 + benchmark eksternal (provenance `unverified_external_submit_18dec`, SHA-256) hanya dapat dipakai lewat flag eksperimen dan output terpisah. `estimate` memuat artefak resmi secara default dan otomatis jatuh ke `allocation/1.0.0` bila artefak tidak tersedia. Implementasi `estimate.py` mempertahankan konservasi total per instansi secara eksak di level titik (\(\sum_f \text{point}_f = N_a\)) serta `0 <= ci_low <= point <= ci_high <= total`. Audit lengkap v3: `docs/measurement/v3_allocation_audit.md`.

Pembaruan **`allocation/4.0.0`** (resmi BKN-only, dipromosikan otomatis lewat 4 gerbang validasi) meningkatkan prior di atas dengan: (1) fitur sisi suplai bebas leakage (`cpns_measure.supply`: kelangkaan kursi lintas-instansi fraksional, indeks suplai provinsi median-centered dari BPS/PDDikti, jumlah prodi perpustakaan lokal, dan keberadaan prodi asal di kampus tujuan) serta penyetaraan nomenklatur Perpustakaan BKN; (2) arsitektur *two-stage hurdle* (Stage 1 binary logistic GBDT $P(N_f > 0 \mid X_f)$); dan (3) Stage 2 **Residual GBDT** (basis log-linear multinomial + residual pohon GBDT pure-NumPy terbatas `[-1,5, +1,5]` agar ekstrapolasi `log_quota` pada instansi berkuota besar seperti Kemenkum tetap linier). Jalur eksperimental **`allocation/4.0.0-ext2026`** menambahkan peluruhan bobot korpus 2024 (`recency_decay=0,25`) dan *EB-shrunk job-family multipliers* yang divalidasi dengan protokol OOF-PTN 5-fold bebas leakage (`MME Pustakawan 44 = 1,5602`, `<=2× = 76,3%`, `Cov95+ = 95,43%`). Audit otomatis lengkap: `docs/measurement/v4_allocation_audit.md` (`make audit-v4`).

Shrinkage: formasi dengan kuota besar dan banyak tetangga tidak otomatis "ketat"; model menarik rasio ekstrem ke rata-rata instansi sejauh bukti sedikit. Interval melebar pada formasi dengan kuota kecil dan fitur langka.

## 3.6 Kalibrasi

Data latih yang dibutuhkan [A]:

- CPNS 2024/2025: `N_f` per formasi dari capture sesi sendiri atau rekonstruksi PDF;
- `Q_f`, jenis formasi, pendidikan, lokasi;
- timestamp fase yang sama (bukan angka final).

Metrik kalibrasi:

- coverage interval 80%/95% (target ≈ nominal);
- CRPS / log score;
- kalibrasi per kelompok kuota (1, 2–5, 6–20, >20);
- ranking: Spearman \(\rho\) dan overlap@20 vs realisasi.

Bila coverage < nominal − 10 poin, interval terlalu sempit: naikkan \(\alpha_0^{-1}\) atau \(\sigma\), jangan mengecilkan interval agar terlihat yakin.

## 3.7 Output

`estimate` menyimpan:

```
run_id, formation_key, estimand, as_of_wib, point, ci_low, ci_high, method,
inputs_hash, prior_version, created_at
```

Aturan:

- `ci_low <= point <= ci_high`.
- `ci_low >= 0`, `ci_high <= N_a`.
- Ranking memakai `ci_high` (konservatif) dan `point`; tampilkan keduanya. Formasi dengan interval tumpang tindih diberi label "seri".
- Rasio dihitung setelah estimasi: `point/Q`, `ci_low/Q`, `ci_high/Q`.
- Tidak ada angka formasi tanpa metode.

## 3.8 Refleksivitas

Publikasi daftar "sepi peminat" mengubah perilaku pelamar. Konsekuensi:

1. **Ranking bergeser setelah rilis.** Formasi yang muncul di daftar sepi menerima lonjakan; formasi yang tidak muncul kehilangan relative share. Karena itu `as_of` wajib dan prediksi final harus diperbarui.
2. **Goodhart.** "Sepi" menjadi target; syarat administratif tetap, jadi lonjakan bisa berhenti di verifikasi dan rasio final tidak sebanding.
3. **Umpan balik media.** Semakin banyak artikel mengutip formasi yang sama, semakin besar pergeseran; ini tidak acak terhadap sisa error.
4. **Mitigasi:**
   - ukur residual pra/pasca-rilis per formasi (event study) dan jadikan kovariat;
   - pertahankan set formasi kontrol yang tidak disebut media;
   - laporkan dua skenario: "tanpa pergeseran" dan "pergeseran teramati";
   - pra-registrasi prediksi sebelum rilis berikutnya (lihat [[04-validation]]).

## 3.9 Yang tidak boleh dilakukan

- Mengisi sel kosong dengan nol.
- Membagi total instansi rata ke semua formasi tanpa interval.
- Memakai angka tahun lalu sebagai angka tahun ini.
- Menyebut interval "confidence interval 95%" bila yang dipakai adalah prior interval (sebut **interval kredibel**).
- Mengurutkan formasi hanya dengan `point` ketika `ci_low` dan `ci_high` tumpang tindih.
