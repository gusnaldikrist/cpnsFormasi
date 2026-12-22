# Rapor Audit Alokasi v4 (*Brutally Honest Before / After*)

> **Dibuat otomatis:** `2026-12-22T15:05:59+07:00` oleh `python -m cpns_measure.audit_v4`
> **Konteks kuota 2026:** Lintas-instansi nasional penuh (`data/cpns.duckdb`, identik dengan `estimate.py`)
> **Prinsip:** Nol *cherry-picking*, nol kebocoran total fold OOF. Metrik *out-of-fold* dan *in-sample* dipisahkan secara eksplisit.

---

## 1. Status Keputusan & Gerbang Promosi

- **Jalur Resmi BKN-only:** `allocation/4.0.0` (Residual GBDT Hurdle) **LULUS semua 4 gerbang promosi** (`status = promoted`) dan dipromosikan sebagai default resmi baru di `estimate.py` (`allocation/3.0.0` diarsipkan sebagai baseline historis).
- **Jalur Eksperimental Dual-Track (`ext2026`):** `allocation/4.0.0-ext2026` (Hurdle + Recency Decay + EB-Shrunk Job-Family, divalidasi **OOF-PTN 5-fold bebas leakage** & **Kemenkum out-of-agency**) diaktifkan pada `--prior-track ext2026` dengan isolasi output terpisah. *Catatan jujur:* `4.0.0-ext2026` unggul kuat pada Kemendiktisaintek & 44 Pustakawan (`OOF <=2× = 76.3%`, `MME = 1.5602`), namun multiplier jabatan Kemendiktisaintek tidak digeneralisasikan buta ke lintas-kementerian (`Kemenkum out-of-agency MME = 2.71`), sehingga untuk lintas-instansi resmi tetap memakai `allocation/4.0.0` (BKN-only).

---

## 2. Kemendiktisaintek 2026 (7.254 Formasi, 53.503 Submit)

| Model | MME | `±20%` | `±50%` | `≤2×` | `>3×` | `>5×` | RMSLE | Spearman | Leak 0-pelamar |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `3.0.0` | 2.2004 | 12.7% | 34.4% | 45.5% | 34.6% | 14.7% | 0.9717 | 0.5846 | 11.05% |
| `4.0.0-hurdle` | 2.3309 | 12.9% | 32.6% | 42.1% | 38.8% | 18.1% | 0.9605 | 0.5793 | 10.38% |
| `4.0.0` | 2.0919 | 13.3% | 36.5% | 46.7% | 32.4% | 12.1% | 0.9389 | 0.5998 | 10.46% |
| `3.0.0-ext2026 (in-sample)` | 2.0105 | 15.2% | 39.3% | 49.8% | 30.4% | 12.1% | 0.8965 | 0.6006 | 9.52% |
| `4.0.0-ext2026 (OOF-PTN 5-fold)` | 2.0140 | 15.1% | 40.3% | 49.6% | 28.4% | 14.0% | 0.8110 | 0.6005 | 6.88% |

---

## 3. 44 Pustakawan Ahli Pertama UMUM (Aktual: 1.265 Submit)

| Model | MME | `±20%` | `±50%` | `≤2×` | `>3×` | `>5×` | RMSLE | Spearman | Leak 0 | `sum_pred` |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `3.0.0` | 2.5444 | 10.5% | 21.1% | 26.3% | 42.1% | 13.2% | 1.1522 | 0.6666 | 6.61% | 519.9 |
| `4.0.0-hurdle` | 2.5126 | 13.2% | 26.3% | 31.6% | 44.7% | 10.5% | 1.1189 | 0.7251 | 5.98% | 510.5 |
| `4.0.0` | 2.4503 | 15.8% | 28.9% | 34.2% | 31.6% | 7.9% | 1.1025 | 0.7450 | 5.94% | 587.2 |
| `3.0.0-ext2026 (in-sample)` | 1.7890 | 15.8% | 52.6% | 63.2% | 13.2% | 5.3% | 0.7923 | 0.8194 | 2.55% | 811.5 |
| `4.0.0-ext2026 (OOF-PTN 5-fold)` | 1.5602 | 18.4% | 65.8% | 76.3% | 13.2% | 10.5% | 0.8507 | 0.7525 | 2.41% | 1096.4 |

### Spot-Check Kampus Utama Pustakawan 44 (Aktual vs Prediksi)

| Kampus | n | Aktual | `3.0.0` (0-shot) | `4.0.0-hurdle` (0-shot) | `4.0.0` Residual GBDT (0-shot) | `3.0.0-ext2026` (in-sample) | `4.0.0-ext2026` (OOF-PTN) |
|:---|---:|---:|---:|---:|---:|---:|---:|
| **UB** | 1 | 179 | 45.6 (`0.25×`) | 43.6 (`0.24×`) | 68.3 (`0.38×`) | 79.4 (`0.44×`) | 107.2 (`0.60×`) |
| **Unhas** | 1 | 164 | 26.3 (`0.16×`) | 34.7 (`0.21×`) | 59.6 (`0.36×`) | 52.3 (`0.32×`) | 96.4 (`0.59×`) |
| **ITERA** | 1 | 80 | 19.6 (`0.24×`) | 20.4 (`0.25×`) | 17.6 (`0.22×`) | 36.4 (`0.45×`) | 43.8 (`0.55×`) |
| **UNESA** | 5 | 127 | 79.4 (`0.63×`) | 67.9 (`0.53×`) | 56.3 (`0.44×`) | 111.9 (`0.88×`) | 156.7 (`1.23×`) |
| **ITB** | 1 | 73 | 22.4 (`0.31×`) | 20.4 (`0.28×`) | 17.0 (`0.23×`) | 38.8 (`0.53×`) | 51.3 (`0.70×`) |
| **USU** | 1 | 64 | 25.2 (`0.39×`) | 27.8 (`0.43×`) | 47.2 (`0.74×`) | 35.0 (`0.55×`) | 33.8 (`0.53×`) |

---

## 4. Uji Lintas-Instansi — Kemenkum 2026 (23 Formasi, 201.035 Submit)

| Model | MME | `±20%` | `±50%` | `≤2×` | `>3×` | `>5×` | RMSLE | Spearman |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| `3.0.0` | 1.5837 | 17.4% | 43.5% | 78.3% | 8.7% | 8.7% | 0.7274 | 0.8745 |
| `4.0.0-hurdle` | 1.8148 | 17.4% | 43.5% | 69.6% | 8.7% | 0.0% | 0.7334 | 0.8735 |
| `4.0.0` | 1.6051 | 21.7% | 47.8% | 73.9% | 8.7% | 0.0% | 0.6788 | 0.8982 |
| `3.0.0-ext2026 (in-sample)` | 1.5407 | 30.4% | 60.9% | 82.6% | 0.0% | 0.0% | 0.4943 | 0.9279 |
| `4.0.0-ext2026 (out-of-agency)` | 2.7057 | 8.7% | 26.1% | 47.8% | 43.5% | 8.7% | 1.0903 | 0.7678 |
| `4.0.0-ext2026 (in-sample)` | 1.6976 | 8.7% | 34.8% | 56.5% | 21.7% | 0.0% | 0.8198 | 0.9407 |

---

## 5. Cakupan Interval OOF 95% (Formasi Positif, Target 90%–97%)

| Artefak | Protokol | `coverage95+` | `low_miss` | `high_miss` | Status |
|:---|:---|---:|---:|---:|:---|
| `4.0.0-hurdle` | LOIO 2024 | **97.18%** | 2.21% | 0.61% | WARN |
| `4.0.0` Residual GBDT | LOIO 2024 | **94.92%** | 2.45% | 2.64% | PASS |
| `4.0.0-ext2026` | OOF-PTN 5-fold (bebas leakage) | **95.43%** | 2.55% | 2.01% | PASS |
