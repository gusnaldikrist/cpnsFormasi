---
title: "01 — Peta sumber dan sumber yang harus ditolak"
date: 2026-12-06
tags:
  - project/cpnsFormasi
  - measurement/sources
status: draft
project: cpnsFormasi
---

# 01 — Peta sumber

> Kembali ke: [[README|📁 Indeks Pengukuran]]

Diurut dari paling mentah. "Mentah" = sedekat mungkin dengan respons server/artefak resmi, bukan "paling lengkap".

## Tabel sumber

| # | Sumber | Angka `F` per formasi? | Granularitas | Latensi | Status publik | Otoritas | Status |
|:--|:---|:---|:---|:---|:---|:---|:---|
| a1 | Respons `spf` dari portal publik, disimpan sebagai JSON + sha256 | **Tidak.** Hanya `jumlah` (kuota) | formasi | snapshot per capture | publik, tanpa login | kontrak resmi BKN | **[V]** |
| a2 | Respons halaman pilih formasi dari sesi sah sendiri (HAR/Playwright) | **Tidak** — teruji 2026-12-07: kaskade `seleksi/*.json` sesi sah hanya mengirim `jumlah` (kuota) + penghasilan/ipk/toefl, tanpa field pelamar | formasi | per capture | butuh akun sendiri | respons server ke sesi sendiri | **[V]** |
| a3 | Bundle JS `DaftarFormasi.C-AU4ZtS.js` sebagai kontrak endpoint | Tidak ada field pelamar; membuktikan nama endpoint & parameter | — | statis | publik | bukti kontrak | **[V]** |
| b1 | PDF pengumuman hasil seleksi administrasi | **Tidak langsung**: berisi daftar nomor peserta MS/TMS per formasi; `N` dihitung dari daftar, `P` dari status MS | per formasi + nomor peserta | terbit Jan 2027 [U] | publik via instansi | resmi instansi | **[A]** |
| b2 | PDF jadwal/sesi/titik lokasi SKD dan daftar peserta SKD | Tidak; berisi `H` dan nomor peserta yang diundang | per formasi/sesi/titik | Feb 2027 | publik via instansi/BKN | resmi | **[A]** |
| c1 | Rilis agregat BKN per instansi (Instagram @bkngoidofficial, dikutip media) | **Tidak.** Hanya total per instansi (`F` dan `S`) | instansi | harian | publik | resmi BKN, tetapi gambar medsos | **[V]** untuk angka yang dikutip; **[A]** untuk gambar asli |
| c2 | Lampiran kebutuhan formasi resmi tiap instansi | Tidak; hanya `Q` | formasi | sebelum pendaftaran | publik via pengumuman instansi | resmi instansi | **[V]** lewat API; **[A]** untuk PDF sumber |
| c3 | Siaran pers/berita nasional yang mengutip rilis BKN | Sama seperti c1 | instansi | mengikuti rilis | publik | sekunder | **[V]** dengan atribusi |
| c4 | Rekap pihak ketiga (PejuangPNS, LangitCASN, dll.) | Kadang mengaku per formasi, tetapi metode tidak selalu transparan | bervariasi | bervariasi | publik | turunan | **[U]** |
| d1 | Wayback CDX + snapshot halaman rilis/API | Tidak menambah granularitas; berguna untuk audit & replikasi | halaman | tertinggal | publik | arsip | **[V]** untuk ketersediaan; **[A]** untuk snapshot yang relevan |
| d2 | Screenshot medsos tanpa URL/timestamp | Tidak dapat direplikasi | — | — | — | rendah | **[U]** |

## a. Jalur mentah dari sesi sendiri + kontrak API

**Yang terverifikasi [V] (2026-12-06):**

- `GET https://api-rekrutmen.bkn.go.id/portal/api/event` → 3 event, termasuk `01a1f6d0-b9de-7098-8ffc-ea929f5ad285` "Seleksi CASN Nasional 2026".
- `GET https://api-rekrutmen.bkn.go.id/portal/api/spf/{event_id}` → 21.429 baris; field: `id, event_id, instansi, jenis_pengadaan, jenis_formasi, jabatan_kode, nama_jabatan, group_pendidikan, nama_pendidikan, lokasi_formasi, jumlah, ...`; **tanpa** `jumlah_pelamar`.
- Bukti kontrak ada di bundle `https://sscasn.bkn.go.id/_astro/DaftarFormasi.C-AU4ZtS.js`: `H="https://api-rekrutmen.bkn.go.id"`, `U=\`${H}/portal/api/spf\``, lalu `fetch(\`${U}/${encodeURIComponent(i)}\`)`.
- Endpoint ini **publik** dan tidak memerlukan login. Batas akses yang teramati: sempat `403 {"message":"bot access not allowed"}` saat burst; perlu User-Agent wajar, satu request per event, dan cache harian.
- Angka kuota API menjumlah tepat ke **132.498** untuk 22 instansi, sama dengan rekap media yang mengutip pengumuman instansi. Ini bukti bahwa `jumlah` adalah kuota, bukan pelamar.
- **(2026-12-07, sesi sah, read-only tanpa memulai pendaftaran)** Kaskade `seleksi/event.json` → `seleksi/rekrutmenInstansi.json` → `seleksi/rekrutmenJenisPengadaan.json` → `seleksi/jenis_formasi.json` → `seleksi/pendidikan.json` → `seleksi/jabatan.json` → `seleksi/formasiPilihan.json` / `seleksi/lokasiKerja.json`: baris formasi terakhir membawa `jumlah` (kuota), `penghasilanMin/Max`, `ipkMin`, `toefl` — **tanpa** field pelamar. Catatan param: `pendidikan` menerima **kode** (bukan `id`). Contoh: Kejaksaan RI × S-1 HUKUM → Jaksa Ahli Pertama × Kejaksaan Agung Jakarta: `jumlah` 534 (= kuota publik), penghasilan 10.626.570–11.233.828. Artefak: `artifacts/session/*.json` + entri manifest `session-api`.
- **(2026-12-11, wizard walk sesi sah)** Draft pendaftaran user dilanjutkan read-only (`/seleksi/4931ffb0…`; status "Sedang Diproses"; no. register 3025112947842484): panel tahap 1–4 + panel aktif dibuka via `toggleStep`; teks UI berisi **0** kata "pelamar"; panel formasi hanya menampilkan "Kuota Formasi: 2" + tautan kualifikasi pendidikan; payload `seleksi.json?dtPendaftaranId=` membawa `lokasiKerja.jumlah` (2) + `ipkMin` (2,8) — tanpa pelamar; tidak ada tombol finalisasi yang diklik; status draft tidak berubah.
- **(2026-12-11, recapture publik)** `spf` kini **28.683 baris / 23 instansi / kuota 142.954** — **Kemendiktisaintek masuk** setelah capture 6–7 Des (angka 21.429/22/132.498 adalah snapshot per 4–7 Des). Formasi draft user (Pustakawan Ahli Pertama × ITB UPT Perpustakaan, kode lokasi 5374) ada di capture publik dengan `jumlah` 2 — sama dengan angka wizard. Capture: `data/raw/spf/20261211T020908Z_d3eb1476_spf_nasional_23instansi.json`.

**Yang belum terverifikasi [A]/[U]:**

- ~~Apakah halaman pilih formasi setelah login mengirim `jumlah_pelamar` ke klien?~~ Terjawab 2026-12-07: **tidak** (lihat butir terverifikasi di atas).
- Apakah satu akun boleh mengganti formasi berkali-kali dan bagaimana efeknya pada hitungan (relevan bila PDF/PPID memberi angka per formasi).

**Keputusan jalur:** karena `F` per formasi **tidak tersedia lewat jalur publik (2026-12-06) maupun kaskade sesi sah pasca-login (2026-12-07)**, estimasi memakai alokasi dari total instansi. Sisa jalur angka langsung: PDF hasil seleksi administrasi & daftar peserta SKD (Jan–Feb 2027) dan PPID.

## b. PDF hasil seleksi dan SKD

Angka yang bisa direkonstruksi:

- Jumlah nomor peserta unik per formasi dari daftar MS → `P_f` (bukan `N_f`; pelamar TMS juga bagian dari `N_f` bila daftar TMS diterbitkan).
- Jumlah peserta diundang/hadir SKD → `H_f`; batas atas `H_f` adalah `3 × Q_f` menurut aturan peringkat 3 kali formasi [U, perlu verifikasi teks resmi].
- `H_f` dapat dipakai sebagai **batas bawah** `N_f ≥ H_f`, dan untuk kalibrasi tingkat konversi `H/P`, `P/N`.

Yang harus dijaga: PDF sering hanya memuat nama + nomor peserta + formasi. Nama boleh dibuang; nomor peserta disimpan (pseudonim, bukan data pribadi langsung).

## c. Rekap resmi dan lampiran kebutuhan

Rilis BKN per 4 Desember 2026 11.00 WIB yang dikutip Kompas TV memuat 22 baris instansi: total 570.546 pelamar dan 191.426 submit. Angka per instansi lengkap ada di `data/reference/official_instance_2026-12-04.csv`; sumber dan hash di `data/raw/manifest.jsonl`.

Rilis ini **tidak** memuat formasi. Jangan menurunkan angka formasi dari rilis ini tanpa model dan tanpa interval.

## d. Wayback CDX

Gunakan untuk:

- membuktikan halaman/angka pernah terbit pada waktu tertentu;
- mereplikasi capture oleh orang lain;
- mendeteksi revisi senyap.

CDX saat ini bisa membalas `429`; backoff dan simpan respons mentah. Wayback **tidak** menambah granularitas formasi.

## Sumber turunan yang HARUS ditolak (atau hanya dipakai sebagai petunjuk)

1. **Artikel SEO/AI tanpa tanggal, tanpa tautan sumber, tanpa definisi `F` vs `S`.** Ciri: "jumlah pelamar per formasi" tetapi angka tidak bisa dilacak.
2. **Screenshot grup WhatsApp/Telegram** tanpa URL, timestamp, dan nama akun.
3. **Rekap yang menjumlahkan pelamar lintas formasi** lalu menyebutnya "orang" tanpa menjelaskan deduplikasi.
4. **Angka "real-time" dari halaman login orang lain** yang tidak disertai HAR/HTML mentah.
5. **Peringkat "formasi sepi"** yang disusun dari sampel formasi populer, lalu digeneralisasi ke seluruh formasi.
6. **Data tahun sebelumnya** yang ditempel ke tabel 2026 tanpa mencocokkan kode jabatan/lokasi.
7. **Angka yang sudah dibulatkan** (mis. "sekitar 10 ribu") lalu dipakai sebagai denominator presisi.
8. **Total nasional 3 juta** sebagai realisasi; itu proyeksi Kepala BKN, bukan capaian.

## Izin dan kepatuhan

- `spf` publik: wajar, tanpa login, tanpa token. Simpan User-Agent, `captured_at`, `source_url`, `sha256`.
- Sesi sendiri: cookie/token **tidak** di-commit; hanya `storage_state.json` yang di-ignore.
- Tanpa enumerasi `id` aplikasi orang lain. `id` formasi bukan data pribadi.
- Tanpa menyimpan NIK/nama. Nomor peserta hanya untuk rekonstruksi agregat.
- Patuhi `robots.txt` dan batas laju; bila `403 bot access not allowed`, berhenti dan ulangi setelah jeda, jangan ganti IP secara agresif.
