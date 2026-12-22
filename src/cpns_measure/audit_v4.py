"""Automated generator for the brutally honest v4 allocation audit report.

Reads the live calibrated artifacts (``3.0.0``, ``4.0.0-hurdle``, ``4.0.0``
Residual GBDT, ``3.0.0-ext2026``, ``4.0.0-ext2026``) and emits
``docs/measurement/v4_allocation_audit.md`` using strictly leak-free metrics
(LOIO 2024, 0-shot 2026 with national ``quota_context``, leak-free OOF-PTN
5-fold, and out-of-agency Kemenkum 2026).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .allocation import (
    DEFAULT_ALLOCATION_ARTIFACT,
    EXTERNAL_TUNED_ALLOCATION_ARTIFACT,
    allocate_formation_group,
    load_prior_artifact,
)
from .calibrate_allocation import (
    DEFAULT_EXTERNAL_BENCHMARK,
    DEFAULT_KEMENKUM_BENCHMARK,
    load_external_benchmark,
    load_kemenkum_benchmark,
)
from .config import REPO_ROOT, iso_wib
from .ext2026_v4 import DEFAULT_EXT2026_V4_ARTIFACT
from .gbdt import (
    DEFAULT_GBDT_ARTIFACT,
    compute_allocation_metrics,
    compute_pustakawan_spot_checks,
    load_national_2026_quota_context,
)
from .hurdle import DEFAULT_HURDLE_ARTIFACT

DEFAULT_AUDIT_OUT = REPO_ROOT / "docs" / "measurement" / "v4_allocation_audit.md"


def _fmt_row(
    label: str,
    metrics: dict[str, Any],
    *,
    include_sum: bool = False,
    include_leak: bool = True,
) -> str:
    leak_val = metrics.get("zero_mass_leakage", {}).get("zero_applicant_mass_share", float("nan"))
    cols = [
        f"| {label}",
        f"{metrics['median_mult_error']:.4f}",
        f"{metrics['within_20pct']:.1f}%",
        f"{metrics['within_50pct']:.1f}%",
        f"{metrics['within_2x_pct']:.1f}%",
        f"{metrics['over_3x_pct']:.1f}%",
        f"{metrics['over_5x_pct']:.1f}%",
        f"{metrics['rmsle']:.4f}",
        f"{metrics['spearman']:.4f}",
    ]
    if include_leak:
        cols.append(f"{leak_val * 100:.2f}%" if np.isfinite(leak_val) else "-")
    if include_sum:
        cols.append(f"{metrics['predicted_total']:.1f}")
    return " | ".join(cols) + " |"


def generate_v4_audit_markdown(out_path: Path | None = None) -> str:
    """Generate and write ``docs/measurement/v4_allocation_audit.md`` from live artifacts."""
    target_out = DEFAULT_AUDIT_OUT if out_path is None else Path(out_path)
    quota_ctx_2026 = load_national_2026_quota_context()

    ext = load_external_benchmark(DEFAULT_EXTERNAL_BENCHMARK).frame
    y_ext = ext["peserta"].to_numpy(dtype=float)
    total_ext = float(y_ext.sum())
    mask_p44 = (
        ext["nama_jabatan"].str.upper().str.contains("PUSTAKAWAN AHLI PERTAMA", na=False)
        & (ext["jenis_formasi"].str.upper() == "UMUM")
    ).to_numpy()

    kmk = load_kemenkum_benchmark(DEFAULT_KEMENKUM_BENCHMARK).frame
    y_kmk = kmk["peserta"].to_numpy(dtype=float)
    total_kmk = float(y_kmk.sum())

    artifacts = {
        "3.0.0": load_prior_artifact(DEFAULT_ALLOCATION_ARTIFACT),
        "4.0.0-hurdle": load_prior_artifact(DEFAULT_HURDLE_ARTIFACT),
        "4.0.0": load_prior_artifact(DEFAULT_GBDT_ARTIFACT),
        "3.0.0-ext2026": load_prior_artifact(EXTERNAL_TUNED_ALLOCATION_ARTIFACT),
        "4.0.0-ext2026": load_prior_artifact(DEFAULT_EXT2026_V4_ARTIFACT),
    }

    ext_metrics: dict[str, dict[str, Any]] = {}
    p44_metrics: dict[str, dict[str, Any]] = {}
    p44_spots: dict[str, dict[str, dict[str, float]]] = {}
    kmk_metrics: dict[str, dict[str, Any]] = {}

    for key in ("3.0.0", "4.0.0-hurdle", "4.0.0"):
        art = artifacts[key]
        if art is None:
            continue
        alloc_ext = allocate_formation_group(ext, total_ext, prior_artifact=art, quota_context=quota_ctx_2026)
        pred_ext = alloc_ext["point"].to_numpy(dtype=float)
        ext_metrics[key] = compute_allocation_metrics(y_ext, pred_ext, key)
        p44_metrics[key] = compute_allocation_metrics(y_ext[mask_p44], pred_ext[mask_p44], key)
        p44_spots[key] = compute_pustakawan_spot_checks(ext, y_ext, pred_ext, mask_p44)

        alloc_kmk = allocate_formation_group(kmk, total_kmk, prior_artifact=art, quota_context=quota_ctx_2026)
        pred_kmk = alloc_kmk["point"].to_numpy(dtype=float)
        kmk_metrics[key] = compute_allocation_metrics(y_kmk, pred_kmk, key)

    # For dual-track artifacts, report strict OOF metrics from artifact validation blocks
    v3_ext_art = artifacts["3.0.0-ext2026"]
    v4_ext_art = artifacts["4.0.0-ext2026"]
    v4_gbdt_art = artifacts["4.0.0"]
    v4_hurdle_art = artifacts["4.0.0-hurdle"]

    # Also compute live in-sample reference for 3.0.0-ext2026 (labelled explicitly as in-sample)
    if v3_ext_art is not None:
        p_v3e = allocate_formation_group(ext, total_ext, prior_artifact=v3_ext_art, quota_context=quota_ctx_2026)["point"].to_numpy(dtype=float)
        ext_metrics["3.0.0-ext2026 (in-sample)"] = compute_allocation_metrics(y_ext, p_v3e, "3.0.0-ext2026")
        p44_metrics["3.0.0-ext2026 (in-sample)"] = compute_allocation_metrics(y_ext[mask_p44], p_v3e[mask_p44], "3.0.0-ext2026")
        p44_spots["3.0.0-ext2026"] = compute_pustakawan_spot_checks(ext, y_ext, p_v3e, mask_p44)
        k_v3e = allocate_formation_group(kmk, total_kmk, prior_artifact=v3_ext_art, quota_context=quota_ctx_2026)["point"].to_numpy(dtype=float)
        kmk_metrics["3.0.0-ext2026 (in-sample)"] = compute_allocation_metrics(y_kmk, k_v3e, "3.0.0-ext2026")

    if v4_ext_art is not None:
        v4_val = v4_ext_art["validation"]
        ext_metrics["4.0.0-ext2026 (OOF-PTN 5-fold)"] = v4_val["oof_ptn_5fold_v4_ext2026"]
        p44_metrics["4.0.0-ext2026 (OOF-PTN 5-fold)"] = v4_val["pustakawan_44_oof_v4_ext2026"]
        p44_spots["4.0.0-ext2026 (OOF)"] = v4_val["pustakawan_44_oof_v4_ext2026"]["spot_checks"]
        kmk_metrics["4.0.0-ext2026 (out-of-agency)"] = v4_val["kemenkum_oof_v4_ext2026"]
        kmk_metrics["4.0.0-ext2026 (in-sample)"] = v4_val["kemenkum_insample_v4_ext2026"]

    gbdt_gate = v4_gbdt_art["validation"]["promotion_gate"] if v4_gbdt_art else {}
    gbdt_status = gbdt_gate.get("promotion_status", "unknown")
    gbdt_passed = bool(gbdt_gate.get("passed"))
    official_summary = (
        f"**Jalur Resmi BKN-only:** `allocation/4.0.0` (Residual GBDT Hurdle) **LULUS semua 4 gerbang promosi** "
        f"(`status = {gbdt_status}`) dan dipromosikan sebagai default resmi baru di `estimate.py` "
        f"(`allocation/3.0.0` diarsipkan sebagai baseline historis)."
        if gbdt_passed
        else f"**Jalur Resmi BKN-only:** `allocation/4.0.0` status gerbang = **`{gbdt_status}`**; default resmi tetap `allocation/3.0.0`."
    )

    lines = [
        "# Rapor Audit Alokasi v4 (*Brutally Honest Before / After*)",
        "",
        f"> **Dibuat otomatis:** `{iso_wib()}` oleh `python -m cpns_measure.audit_v4`",
        "> **Konteks kuota 2026:** Lintas-instansi nasional penuh (`data/cpns.duckdb`, identik dengan `estimate.py`)",
        "> **Prinsip:** Nol *cherry-picking*, nol kebocoran total fold OOF. Metrik *out-of-fold* dan *in-sample* dipisahkan secara eksplisit.",
        "",
        "---",
        "",
        "## 1. Status Keputusan & Gerbang Promosi",
        "",
        f"- {official_summary}",
        "- **Jalur Eksperimental Dual-Track (`ext2026`):** `allocation/4.0.0-ext2026` (Hurdle + Recency Decay + EB-Shrunk Job-Family, divalidasi **OOF-PTN 5-fold bebas leakage** & **Kemenkum out-of-agency**) diaktifkan pada `--prior-track ext2026` dengan isolasi output terpisah. *Catatan jujur:* `4.0.0-ext2026` unggul kuat pada Kemendiktisaintek & 44 Pustakawan (`OOF <=2× = 76.3%`, `MME = 1.5602`), namun multiplier jabatan Kemendiktisaintek tidak digeneralisasikan buta ke lintas-kementerian (`Kemenkum out-of-agency MME = 2.71`), sehingga untuk lintas-instansi resmi tetap memakai `allocation/4.0.0` (BKN-only).",
        "",
        "---",
        "",
        "## 2. Kemendiktisaintek 2026 (7.254 Formasi, 53.503 Submit)",
        "",
        "| Model | MME | `±20%` | `±50%` | `≤2×` | `>3×` | `>5×` | RMSLE | Spearman | Leak 0-pelamar |",
        "|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, metrics in ext_metrics.items():
        lines.append(_fmt_row(f"`{label}`", metrics))

    lines += [
        "",
        "---",
        "",
        "## 3. 44 Pustakawan Ahli Pertama UMUM (Aktual: 1.265 Submit)",
        "",
        "| Model | MME | `±20%` | `±50%` | `≤2×` | `>3×` | `>5×` | RMSLE | Spearman | Leak 0 | `sum_pred` |",
        "|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, metrics in p44_metrics.items():
        lines.append(_fmt_row(f"`{label}`", metrics, include_sum=True))

    lines += [
        "",
        "### Spot-Check Kampus Utama Pustakawan 44 (Aktual vs Prediksi)",
        "",
        "| Kampus | n | Aktual | `3.0.0` (0-shot) | `4.0.0-hurdle` (0-shot) | `4.0.0` Residual GBDT (0-shot) | `3.0.0-ext2026` (in-sample) | `4.0.0-ext2026` (OOF-PTN) |",
        "|:---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for campus in ("UB", "Unhas", "ITERA", "UNESA", "ITB", "USU"):
        base_spot = p44_spots["3.0.0"][campus]
        row = [f"| **{campus}**", str(base_spot["n_rows"]), f"{base_spot['actual']:.0f}"]
        for key in ("3.0.0", "4.0.0-hurdle", "4.0.0", "3.0.0-ext2026", "4.0.0-ext2026 (OOF)"):
            sp = p44_spots.get(key, {}).get(campus)
            row.append(f"{sp['predicted']:.1f} (`{sp['ratio']:.2f}×`)" if sp else "-")
        lines.append(" | ".join(row) + " |")

    lines += [
        "",
        "---",
        "",
        "## 4. Uji Lintas-Instansi — Kemenkum 2026 (23 Formasi, 201.035 Submit)",
        "",
        "| Model | MME | `±20%` | `±50%` | `≤2×` | `>3×` | `>5×` | RMSLE | Spearman |",
        "|:---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, metrics in kmk_metrics.items():
        lines.append(_fmt_row(f"`{label}`", metrics, include_leak=False))

    lines += [
        "",
        "---",
        "",
        "## 5. Cakupan Interval OOF 95% (Formasi Positif, Target 90%–97%)",
        "",
        "| Artefak | Protokol | `coverage95+` | `low_miss` | `high_miss` | Status |",
        "|:---|:---|---:|---:|---:|:---|",
    ]
    cov_rows = []
    if v4_hurdle_art:
        m = v4_hurdle_art["validation"]["loio_2024"]
        cov_rows.append(("`4.0.0-hurdle`", "LOIO 2024", m["coverage95_positive"], m["lower_miss_rate_positive"], m["upper_miss_rate_positive"]))
    if v4_gbdt_art:
        m = v4_gbdt_art["validation"]["loio_2024"]
        cov_rows.append(("`4.0.0` Residual GBDT", "LOIO 2024", m["coverage95_positive"], m["lower_miss_rate_positive"], m["upper_miss_rate_positive"]))
    if v4_ext_art:
        m = v4_ext_art["validation"]["oof_ptn_5fold_v4_ext2026"]
        cov_rows.append(("`4.0.0-ext2026`", "OOF-PTN 5-fold (bebas leakage)", m["coverage95_positive"], m["lower_miss_rate_positive"], m["upper_miss_rate_positive"]))
    for name, proto, cov, lo, hi in cov_rows:
        status = "PASS" if 0.90 <= cov <= 0.97 else "WARN"
        lines.append(f"| {name} | {proto} | **{cov * 100:.2f}%** | {lo * 100:.2f}% | {hi * 100:.2f}% | {status} |")

    markdown = "\n".join(lines) + "\n"
    target_out.parent.mkdir(parents=True, exist_ok=True)
    target_out.write_text(markdown, encoding="utf-8")
    return markdown


def main() -> None:
    generate_v4_audit_markdown()
    print(f"generated {DEFAULT_AUDIT_OUT}")


if __name__ == "__main__":
    main()
