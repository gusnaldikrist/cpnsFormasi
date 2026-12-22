"""Offline empirical calibration of within-instance applicant allocation.

Fits the allocation/3.0.0 log-linear share prior on the historical 2024 SKD
formation corpus, validates it leave-one-agency-out (LOIO) and against the
external Kemendiktisaintek 18 Dec 2026 benchmark with 5-fold GroupKFold by
parent unit/PTN, estimates equal-tailed multiplicative OOS residual quantiles,
and writes versioned JSON reference artifacts consumed by
``cpns_measure.estimate``. Official BKN-only (``allocation/3.0.0``) and the
optional dual-track joint artifact (``allocation/3.0.0-ext2026``) are emitted
separately with explicit provenance metadata.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from scipy import stats

from .allocation import (
    AGENCY_WEIGHTING_OPTIONS,
    CALIBRATED_PRIOR_VERSION,
    DEFAULT_ALLOCATION_ARTIFACT,
    EXTERNAL_TUNED_ALLOCATION_ARTIFACT,
    EXTERNAL_TUNED_PRIOR_VERSION,
    FEATURE_NAMES,
    LEGACY_PRIOR_VERSION,
    assign_share_tier,
    build_weights,
    calibrated_log_weights,
    extract_features,
    fit_calibrated_prior,
    load_prior_artifact,
    resolve_overdispersion_quantiles,
)
from .config import REPO_ROOT, iso_wib
from .supply import build_cross_agency_quota_table

DEFAULT_SKD_DB = REPO_ROOT / "data" / "skd" / "skd_hist.duckdb"
DEFAULT_EXTERNAL_BENCHMARK = (
    REPO_ROOT / "data" / "external" / "kemendiktisaintek_submit_20261218.xlsx"
)
DEFAULT_KEMENKUM_BENCHMARK = (
    REPO_ROOT / "data" / "external" / "kemenkum_submit_20261220.csv"
)
DEFAULT_EXTERNAL_CATALOG_DB = REPO_ROOT / "data" / "cpns.duckdb"
EXTERNAL_SOURCE_STATUS = "unverified_external_submit_18dec"
KEMENKUM_SOURCE_STATUS = "unverified_external_submit_kemenkum_20dec"
KEMENKUM_GROUP_LABEL = "Kementerian Hukum__external_2026"
KEMENKUM_WEIGHT_CAP = 50_000.0
SHARE_ERROR_EPSILON = 1e-4
COVERAGE_TARGET = (0.90, 0.97)
EXTERNAL_GROUP_LABEL = "Kemendiktisaintek__external_2026"
TARGET_PUSTAKAWAN_JABATAN = "PUSTAKAWAN AHLI PERTAMA"
TARGET_PUSTAKAWAN_JENIS = "UMUM"

# Features removed by the dual-validation backward pruning pass & domain rules:
# zero-support in 2024 (job_dosen_other), zero-participant separation
# (d4_only_niche: 2 rows, 0 participants in 2024 -> -5.55 explosion), redundant
# hub tier, hospital-job indicator (Kemenkes/Unhas overshoot), and
# library_islam_or_multi (under BKN nomenclature parity, library-science
# variants are equivalent rather than a separate lower-demand discipline).
PRUNED_FEATURE_NAMES = (
    "job_nakes",
    "tier_regional_hub",
    "job_dosen_other",
    "d4_only_niche",
    "library_islam_or_multi",
)
SELECTED_FEATURE_NAMES = [
    name for name in FEATURE_NAMES if name not in set(PRUNED_FEATURE_NAMES)
]
DEFAULT_RIDGE = 1.0
DEFAULT_AGENCY_WEIGHTING = "raw"
DEFAULT_SHARE_TIER_EDGES = (1e-6, 1e-5, 1e-4, 1e-3)
DEFAULT_MIN_STRATUM_SAMPLES = 50
DEFAULT_SHRINKAGE_PSEUDO_COUNT = 200.0
RIDGE_GRID = (0.25, 0.5, 1.0, 2.0, 4.0)
AGENCY_WEIGHTING_GRID = list(AGENCY_WEIGHTING_OPTIONS)

FEATURE_DEFINITIONS = {
    "log_quota": "log(kuota_formasi), quota elasticity",
    "log_breadth": "log(1 + number of accepted study programmes)",
    "is_library": "qualification list mentions PERPUSTAKAAN",
    "library_exclusive": "library-science qualification with a single accepted programme",
    "edu_s1": "qualification text contains S-1",
    "edu_d4": "qualification text contains D-IV/D-4",
    "edu_d3": "qualification text contains D-III/D-3",
    "edu_s2": "qualification text contains S-2",
    "edu_s3": "qualification text contains S-3",
    "edu_specialist": "qualification text contains SPESIALIS/SUBSPESIALIS",
    "edu_profesi": "qualification text contains PROFESI/NERS/APOTEKER/DOKTER",
    "edu_sma": "qualification text contains SLTA/SMA/SMK",
    "tier_java_flagship": "recognised flagship PTN in Java (magnet PTN list)",
    "tier_regional_flagship": "major non-Java regional flagship PTN anchor",
    "tier_high_barrier": "remote/field placement or SMA Unggul Garuda",
    "tier_central_ministry": "central ministry/agency office placement outside university units",
    "tier_regional_hub": "non-flagship university/provincial-city/regency-hub placement",
    "is_rs_unit": "hospital placement (RS Pendidikan/RSGM/RSUD/RSUP/RSPTN)",
    "is_garuda_unit": "SMA Unggul Garuda boarding-school unit",
    "region_pusat_jabodetabek": "universal unit-location region == pusat_jabodetabek",
    "region_jawa_bali": "universal unit-location region == jawa_bali",
    "region_sumatera": "universal unit-location region == sumatera",
    "region_kalimantan_sulawesi": "universal unit-location region == kalimantan_sulawesi",
    "region_nt_maluku_papua": "universal unit-location region == nt_maluku_papua",
    "jenis_lulusan_terbaik": "jenis_formasi == LULUSAN TERBAIK",
    "jenis_disabilitas": "jenis_formasi == PENYANDANG DISABILITAS",
    "jenis_papua": "jenis_formasi contains PAPUA",
    "jenis_kalimantan": "jenis_formasi contains KALIMANTAN",
    "job_dosen_aa": "job title is Dosen Asisten Ahli",
    "job_dosen_lektor": "job title is Dosen Lektor",
    "job_dosen_other": "job title is Dosen outside Asisten Ahli/Lektor",
    "job_nakes": "health-worker job family (dokter/perawat/apoteker/nakes)",
    "job_pustakawan": "job title contains PUSTAKAWAN",
    "job_arsiparis": "job title contains ARSIPARIS",
    "job_analis_admin": "analyst/administrator job family",
    "job_terampil": "job title contains TERAMPIL",
    "job_pelaksana_umum": "broad clerical/data-operator pelaksana role (Pengolah Data dan Informasi, Pengadministrasi Perkantoran, Operator/Pengelola Layanan)",
    "is_upt_perpus": "library placement at UPT/UPA central library subunit",
    "is_non_upt_perpus": "library formation outside UPT library subunit (faculty/directorate)",
    "library_islam_or_multi": "library qualification includes Islamic nomenclature or multiple variants",
    "d4_only_niche": "library qualification restricted to D-IV only",
    "log_same_jab_reg_count": "log1p count of intra-instance same-job same-region substitutes",
    "discipline_seat_scarcity": "log(total_national_quota / discipline_national_quota) from public quotas only under BKN library parity",
    "province_supply_density": "curated PDDikti/BPS 2024 log-relative student supply density index by placement province (0.0 fallback)",
    "local_library_supply": "log1p count of verified public S-1/D-IV library science programs in the placement province for library formations",
    "has_home_discipline_prodi": "1.0 when a library formation is placed at a verified PTN hosting an active S-1/D-IV library science program",
}


def _load_corpus(skd_db: Path, cycle: int) -> tuple[pd.DataFrame, int, int]:
    if not skd_db.exists():
        raise ValueError(f"SKD historical database not found: {skd_db}")
    connection = duckdb.connect(str(skd_db), read_only=True)
    try:
        total_rows = int(connection.execute("SELECT count(*) FROM skd_hist_formasi").fetchone()[0])
        frame = connection.execute(
            """
            SELECT f.formasi_id,
                   f.instansi,
                   f.jabatan_formasi,
                   f.lokasi_formasi,
                   f.kota_kab_formasi,
                   f.jenis_formasi,
                   f.jenjang_pendidikan,
                   f.pendidikan_syarat,
                   f.kuota_formasi AS kuota,
                   f.jml_peserta AS peserta
            FROM skd_hist_formasi f
            JOIN skd_source_file s ON s.file_sha256 = f.file_sha256
            WHERE s.periode_seleksi = ?
            ORDER BY f.instansi, f.formasi_id, f.kuota_formasi, f.jml_peserta
            """,
            [cycle],
        ).df()
    finally:
        connection.close()
    if frame.empty:
        raise ValueError(f"no historical formations for cycle {cycle}")
    return frame, total_rows, int(len(frame))


def _load_national_catalog_quota_context(catalog_path: Path) -> dict[str, Any]:
    """Load public-quota-only cross-agency discipline totals from 2026 catalog."""
    connection = duckdb.connect(str(catalog_path), read_only=True)
    try:
        full_catalog = connection.execute(
            "SELECT nama_pendidikan, jumlah FROM v_latest_formation"
        ).df()
    finally:
        connection.close()
    return build_cross_agency_quota_table(full_catalog)


def _normalize_match_text(value: object) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip().upper())


def _parent_unit_from_location(location: object) -> str:
    parts = [part.strip() for part in str(location or "").split("|")]
    if len(parts) > 1:
        return parts[1]
    return parts[0] if parts else ""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass
class ExternalBenchmark:
    frame: pd.DataFrame
    features: pd.DataFrame
    provenance: dict[str, Any]


def load_external_benchmark(
    benchmark_path: Path | str,
    *,
    catalog_db: Path | str = DEFAULT_EXTERNAL_CATALOG_DB,
) -> ExternalBenchmark:
    """Load the Kemendiktisaintek 18 Dec 2026 benchmark and join it to catalog features."""
    path = Path(benchmark_path)
    catalog_path = Path(catalog_db)
    if not path.exists():
        raise ValueError(f"external benchmark not found: {path}")
    if not catalog_path.exists():
        raise ValueError(f"formation catalog database not found: {catalog_path}")
    source_sha256 = _sha256_file(path)
    sheet = pd.read_excel(path, sheet_name="data", header=0)
    sheet.columns = [str(column).strip().lower() for column in sheet.columns]
    required_columns = {"jabatan", "lokasi_formasi", "jalur", "pelamar", "kebutuhan"}
    missing_columns = sorted(required_columns - set(sheet.columns))
    if missing_columns:
        raise ValueError(f"external benchmark missing columns: {missing_columns}")
    sheet["pelamar"] = pd.to_numeric(sheet["pelamar"], errors="raise").astype(int)
    sheet["kebutuhan"] = pd.to_numeric(sheet["kebutuhan"], errors="raise").astype(int)
    if (sheet["pelamar"] < 0).any() or (sheet["kebutuhan"] <= 0).any():
        raise ValueError("external benchmark has invalid pelamar/kebutuhan values")

    connection = duckdb.connect(str(catalog_path), read_only=True)
    try:
        catalog = connection.execute(
            "SELECT * FROM v_latest_formation WHERE instansi ILIKE '%Pendidikan Tinggi%'"
        ).df()
    finally:
        connection.close()
    if catalog.empty:
        raise ValueError("formation catalog has no Kemendiktisaintek rows")

    sheet["_match_key"] = (
        sheet["jabatan"].map(_normalize_match_text)
        + "||"
        + sheet["lokasi_formasi"].map(_normalize_match_text)
        + "||"
        + sheet["jalur"].map(_normalize_match_text)
    )
    catalog["_match_key"] = (
        catalog["nama_jabatan"].map(_normalize_match_text)
        + "||"
        + catalog["lokasi_formasi"].map(_normalize_match_text)
        + "||"
        + catalog["jenis_formasi"].map(_normalize_match_text)
    )
    if sheet["_match_key"].duplicated().any():
        raise ValueError("external benchmark contains duplicate jabatan/location/jalur keys")
    if catalog["_match_key"].duplicated().any():
        raise ValueError("formation catalog contains duplicate Kemendiktisaintek keys")

    merged = catalog.merge(
        sheet[
            [
                "_match_key",
                "jabatan",
                "lokasi_formasi",
                "jalur",
                "pelamar",
                "kebutuhan",
            ]
        ],
        on="_match_key",
        how="inner",
        validate="one_to_one",
        suffixes=("_catalog", "_external"),
    )
    if len(merged) != len(sheet):
        raise ValueError(
            f"external benchmark join mismatch: matched {len(merged)} of {len(sheet)} rows"
        )
    merged = merged.sort_values("_match_key").reset_index(drop=True)
    merged["lokasi_formasi"] = merged["lokasi_formasi_external"]
    merged["jenis_formasi"] = merged["jalur"].fillna(merged["jenis_formasi"])
    merged["kuota"] = merged["kebutuhan"]
    merged["peserta"] = merged["pelamar"]
    merged["parent_unit"] = merged["lokasi_formasi_external"].map(_parent_unit_from_location)
    features = extract_features(
        merged,
        quota_context=_load_national_catalog_quota_context(catalog_path),
    )
    provenance = {
        "source_path": str(
            path.relative_to(REPO_ROOT) if path.is_relative_to(REPO_ROOT) else path
        ),
        "source_status": EXTERNAL_SOURCE_STATUS,
        "source_sha256": source_sha256,
        "sha256": source_sha256,
        "benchmark_rows": int(len(merged)),
        "benchmark_total_pelamar": int(merged["pelamar"].sum()),
        "benchmark_total_kebutuhan": int(merged["kebutuhan"].sum()),
        "benchmark_parent_units": int(merged["parent_unit"].nunique()),
        "catalog_path": str(
            catalog_path.relative_to(REPO_ROOT)
            if catalog_path.is_relative_to(REPO_ROOT)
            else catalog_path
        ),
        "zero_pii": True,
    }
    return ExternalBenchmark(frame=merged, features=features, provenance=provenance)


def load_kemenkum_benchmark(
    benchmark_path: Path | str = DEFAULT_KEMENKUM_BENCHMARK,
    *,
    catalog_db: Path | str = DEFAULT_EXTERNAL_CATALOG_DB,
) -> ExternalBenchmark:
    """Load the Kementerian Hukum 20 Dec 2026 submit benchmark and join to UMUM catalog rows."""
    path = Path(benchmark_path)
    catalog_path = Path(catalog_db)
    if not path.exists():
        raise ValueError(f"kemenkum benchmark not found: {path}")
    if not catalog_path.exists():
        raise ValueError(f"formation catalog database not found: {catalog_path}")
    source_sha256 = _sha256_file(path)
    sheet = pd.read_csv(path)
    sheet.columns = [str(column).strip().lower() for column in sheet.columns]
    required = {"jabatan", "lokasi_formasi", "kebutuhan", "submit"}
    missing = sorted(required - set(sheet.columns))
    if missing:
        raise ValueError(f"kemenkum benchmark missing columns: {missing}")
    sheet["submit"] = pd.to_numeric(sheet["submit"], errors="raise").astype(int)
    sheet["kebutuhan"] = pd.to_numeric(sheet["kebutuhan"], errors="raise").astype(int)
    if (sheet["submit"] < 0).any() or (sheet["kebutuhan"] <= 0).any():
        raise ValueError("kemenkum benchmark has invalid submit/kebutuhan values")

    connection = duckdb.connect(str(catalog_path), read_only=True)
    try:
        catalog = connection.execute(
            "SELECT * FROM v_latest_formation "
            "WHERE instansi = 'Kementerian Hukum' AND UPPER(jenis_formasi) = 'UMUM'"
        ).df()
    finally:
        connection.close()
    if catalog.empty:
        raise ValueError("formation catalog has no Kementerian Hukum UMUM rows")

    sheet["_match_key"] = (
        sheet["jabatan"].map(_normalize_match_text)
        + "||"
        + sheet["lokasi_formasi"].map(_normalize_match_text)
    )
    catalog["_match_key"] = (
        catalog["nama_jabatan"].map(_normalize_match_text)
        + "||"
        + catalog["lokasi_formasi"].map(_normalize_match_text)
    )
    merged = catalog.merge(
        sheet[["_match_key", "jabatan", "lokasi_formasi", "kebutuhan", "submit"]],
        on="_match_key",
        how="inner",
        validate="one_to_one",
        suffixes=("_catalog", "_external"),
    )
    if len(merged) != len(sheet):
        raise ValueError(
            f"kemenkum benchmark join mismatch: matched {len(merged)} of {len(sheet)} rows"
        )
    merged = merged.sort_values("_match_key").reset_index(drop=True)
    merged["lokasi_formasi"] = merged["lokasi_formasi_external"]
    merged["kuota"] = merged["kebutuhan"]
    merged["peserta"] = merged["submit"]
    merged["parent_unit"] = merged["lokasi_formasi_external"].map(_parent_unit_from_location)
    features = extract_features(
        merged,
        quota_context=_load_national_catalog_quota_context(catalog_path),
    )
    provenance = {
        "source_path": str(
            path.relative_to(REPO_ROOT) if path.is_relative_to(REPO_ROOT) else path
        ),
        "source_status": KEMENKUM_SOURCE_STATUS,
        "source_sha256": source_sha256,
        "benchmark_rows": int(len(merged)),
        "benchmark_total_submit": int(merged["submit"].sum()),
        "benchmark_total_kebutuhan": int(merged["kebutuhan"].sum()),
        "zero_pii": True,
    }
    return ExternalBenchmark(frame=merged, features=features, provenance=provenance)


def _kemenkum_metrics(
    frame: pd.DataFrame,
    predicted_counts: np.ndarray,
    *,
    overdispersion: dict[str, Any] | None = None,
) -> dict[str, Any]:
    actual = frame["peserta"].to_numpy(dtype=float)
    pred = np.asarray(predicted_counts, dtype=float)
    rmsle = float(np.sqrt(np.mean((np.log1p(pred) - np.log1p(actual)) ** 2)))
    spearman = float(stats.spearmanr(actual, pred).statistic)
    jab = frame["nama_jabatan"].fillna("").astype(str).str.upper()
    grp = frame["group_pendidikan"].fillna("").astype(str).str.upper()
    d3_mask = jab.str.contains("PENGOLAH DATA", regex=False)
    sma_mask = grp.str.contains("SLTA", regex=False)
    s1_mask = grp.str.contains("S-1", regex=False)
    result: dict[str, Any] = {
        "n_rows": int(len(frame)),
        "actual_total": float(actual.sum()),
        "predicted_total": float(pred.sum()),
        "rmsle": rmsle,
        "spearman": spearman,
        "d3_pelaksana_actual": float(actual[d3_mask].sum()),
        "d3_pelaksana_predicted": float(pred[d3_mask].sum()),
        "sma_actual": float(actual[sma_mask].sum()),
        "sma_predicted": float(pred[sma_mask].sum()),
        "s1_actual": float(actual[s1_mask].sum()),
        "s1_predicted": float(pred[s1_mask].sum()),
    }
    if overdispersion is not None:
        total = max(float(actual.sum()), 1e-12)
        pred_share = pred / total
        q_low_arr, q_high_arr = resolve_overdispersion_quantiles(overdispersion, pred_share)
        lo = pred * q_low_arr
        hi = np.minimum(total, pred * q_high_arr)
        result["coverage95"] = float(((actual >= lo) & (actual <= hi)).mean())
    return result


def _inputs_hash(frame: pd.DataFrame) -> str:
    columns = [
        "formasi_id",
        "instansi",
        "jabatan_formasi",
        "lokasi_formasi",
        "kota_kab_formasi",
        "jenis_formasi",
        "jenjang_pendidikan",
        "pendidikan_syarat",
        "kuota",
        "peserta",
    ]
    payload = frame[columns].sort_values(columns).to_csv(index=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def estimate_multiplicative_quantiles(
    eval_frame: pd.DataFrame,
    predicted_share: np.ndarray,
    *,
    ci_level: float = 0.95,
) -> tuple[float, float]:
    """Calibrate equal-tailed empirical multiplicative quantiles on positive OOF shares.

    Returns ``(q_low, q_high)`` satisfying ``0 < q_low <= 1 <= q_high`` so that
    ``[point * q_low, min(total, point * q_high)]`` achieves balanced lower and
    upper tail error rates (~2.5% each at 95% CI) without a Beta density pole
    at zero and with strict scale invariance across agency formation counts.
    """
    if not 0.0 < ci_level < 1.0:
        raise ValueError("ci_level must be strictly inside (0, 1)")
    totals = eval_frame.groupby("instansi")["peserta"].transform("sum").to_numpy(dtype=float)
    actual_share = eval_frame["peserta"].to_numpy(dtype=float) / np.clip(totals, 1e-12, None)
    positive = eval_frame["peserta"].to_numpy(dtype=float) > 0
    if not positive.any():
        raise ValueError("cannot calibrate multiplicative quantiles without positive participant formations")
    ratios = actual_share[positive] / np.clip(np.asarray(predicted_share, dtype=float)[positive], 1e-12, None)
    tail = 0.5 * (1.0 - ci_level)
    q_low, q_high = np.quantile(ratios, [tail, 1.0 - tail])
    return float(min(max(q_low, 1e-6), 1.0)), float(max(q_high, 1.0))


def estimate_stratified_multiplicative_quantiles(
    eval_frame: pd.DataFrame,
    predicted_share: np.ndarray,
    *,
    share_tier_edges: list[float] | tuple[float, ...] = DEFAULT_SHARE_TIER_EDGES,
    strata_labels: np.ndarray | pd.Series | None = None,
    minimum_samples: int = DEFAULT_MIN_STRATUM_SAMPLES,
    shrinkage_pseudo_count: float = DEFAULT_SHRINKAGE_PSEUDO_COUNT,
    ci_level: float = 0.95,
) -> dict[str, Any]:
    """Estimate stratified equal-tailed multiplicative OOF quantiles.

    Strata are predicted-share tiers by default (or explicit ``strata_labels``
    for testing/diagnostics). Each stratum with at least ``minimum_samples``
    positive OOF rows gets its empirical equal-tailed quantiles shrunk toward
    the global quantiles with a pseudo-count weight ``n / (n + alpha)``; smaller
    strata fall back to the global pair.
    """
    if minimum_samples < 1:
        raise ValueError("minimum_samples must be >= 1")
    if shrinkage_pseudo_count < 0 or not math.isfinite(float(shrinkage_pseudo_count)):
        raise ValueError("shrinkage_pseudo_count must be finite and >= 0")
    totals = eval_frame.groupby("instansi")["peserta"].transform("sum").to_numpy(dtype=float)
    actual_share = eval_frame["peserta"].to_numpy(dtype=float) / np.clip(totals, 1e-12, None)
    predicted = np.asarray(predicted_share, dtype=float)
    positive = eval_frame["peserta"].to_numpy(dtype=float) > 0
    if not positive.any():
        raise ValueError("cannot calibrate multiplicative quantiles without positive participant formations")
    ratios = actual_share[positive] / np.clip(predicted[positive], 1e-12, None)
    tail = 0.5 * (1.0 - ci_level)
    global_low, global_high = np.quantile(ratios, [tail, 1.0 - tail])
    global_low = float(min(max(global_low, 1e-6), 1.0))
    global_high = float(max(global_high, 1.0))

    if strata_labels is None:
        tier_indices = assign_share_tier(predicted, share_tier_edges)
        labels = np.asarray([f"tier_{int(tier)}" for tier in tier_indices], dtype=object)
        strata_method = "predicted_share_tier"
        stored_edges = [float(edge) for edge in share_tier_edges]
        all_labels = [f"tier_{tier}" for tier in range(len(stored_edges) + 1)]
    else:
        labels = np.asarray([str(label) for label in strata_labels], dtype=object)
        if len(labels) != len(eval_frame):
            raise ValueError("strata_labels and eval_frame length mismatch")
        strata_method = "custom_labels"
        stored_edges = []
        all_labels = sorted(set(labels.tolist()))
    strata: dict[str, dict[str, Any]] = {}
    for label in all_labels:
        mask = positive & (labels == label)
        stratum_ratios = ratios[mask[positive]]
        n_samples = int(len(stratum_ratios))
        if n_samples < minimum_samples:
            q_low, q_high = global_low, global_high
            source = "global_fallback"
            shrunk = False
        else:
            raw_low, raw_high = np.quantile(stratum_ratios, [tail, 1.0 - tail])
            weight = n_samples / (n_samples + float(shrinkage_pseudo_count))
            q_low = float(weight * raw_low + (1.0 - weight) * global_low)
            q_high = float(weight * raw_high + (1.0 - weight) * global_high)
            q_low = float(min(max(q_low, 1e-6), 1.0))
            q_high = float(max(q_high, 1.0))
            source = "stratum_shrunk" if shrinkage_pseudo_count > 0 else "stratum_empirical"
            shrunk = bool(shrinkage_pseudo_count > 0)
        strata[label] = {
            "q_low": q_low,
            "q_high": q_high,
            "n_samples": n_samples,
            "source": source,
            "shrunk": shrunk,
        }
    return {
        "distribution": "stratified_multiplicative_oof_quantiles",
        "q_low": global_low,
        "q_high": global_high,
        "ci_level": float(ci_level),
        "estimation": "stratified_equal_tailed_empirical_oof_ratio_quantiles",
        "formula": (
            "per-stratum ci_low = point * q_low[stratum]; "
            "ci_high = min(total, point * q_high[stratum])"
        ),
        "strata_method": strata_method,
        "share_tier_edges": stored_edges,
        "minimum_samples": int(minimum_samples),
        "shrinkage_pseudo_count": float(shrinkage_pseudo_count),
        "fallback": "global_quantiles",
        "global": {
            "q_low": global_low,
            "q_high": global_high,
            "n_samples": int(positive.sum()),
        },
        "strata": strata,
    }


def _validation_metrics(
    eval_frame: pd.DataFrame,
    predicted_share: np.ndarray,
    *,
    multiplicative_bounds: tuple[float, float] | None = None,
    concentration: float = 1.0,
) -> dict[str, float]:
    totals = eval_frame.groupby("instansi")["peserta"].transform("sum").to_numpy(dtype=float)
    actual_share = eval_frame["peserta"].to_numpy(dtype=float) / np.clip(totals, 1e-12, None)
    predicted = np.asarray(predicted_share, dtype=float)
    positive = eval_frame["peserta"].to_numpy(dtype=float) > 0

    if multiplicative_bounds is not None:
        q_low, q_high = multiplicative_bounds
        q_low_array = np.asarray(q_low, dtype=float)
        q_high_array = np.asarray(q_high, dtype=float)
        if q_low_array.ndim == 0:
            q_low_array = np.full(len(predicted), float(q_low_array), dtype=float)
        if q_high_array.ndim == 0:
            q_high_array = np.full(len(predicted), float(q_high_array), dtype=float)
        low = np.clip(predicted * q_low_array, 0.0, predicted)
        high = np.minimum(1.0, np.maximum(predicted * q_high_array, predicted))
    else:
        alpha = np.clip(concentration * totals * predicted, 1e-9, None)
        beta = np.clip(concentration * totals * (1.0 - predicted), 1e-9, None)
        low = stats.beta.ppf(0.025, alpha, beta)
        high = stats.beta.ppf(0.975, alpha, beta)
    covered = (actual_share >= low) & (actual_share <= high)
    below_low = actual_share < low
    above_high = actual_share > high
    pos_log_mae = float(
        np.mean(
            np.abs(
                np.log(actual_share[positive] + SHARE_ERROR_EPSILON)
                - np.log(predicted[positive] + SHARE_ERROR_EPSILON)
            )
        )
    )

    def _subset_metrics(mask: np.ndarray) -> dict[str, float]:
        actual_subset = actual_share[mask]
        predicted_subset = predicted[mask]
        return {
            "share_mae": float(np.mean(np.abs(actual_subset - predicted_subset))),
            "share_log_mae": float(
                np.mean(
                    np.abs(
                        np.log(actual_subset + SHARE_ERROR_EPSILON)
                        - np.log(predicted_subset + SHARE_ERROR_EPSILON)
                    )
                )
            ),
            "pos_log_mae": float(
                np.mean(
                    np.abs(
                        np.log(actual_subset[actual_subset > 0] + SHARE_ERROR_EPSILON)
                        - np.log(
                            np.clip(
                                predicted_subset[actual_subset > 0],
                                -SHARE_ERROR_EPSILON + 1e-12,
                                None,
                            )
                            + SHARE_ERROR_EPSILON
                        )
                    )
                )
            )
            if (actual_subset > 0).any()
            else float("nan"),
            "coverage95": float(np.mean(covered[mask])),
            "lower_miss_rate": float(np.mean(below_low[mask])),
            "upper_miss_rate": float(np.mean(above_high[mask])),
            "mean_interval_width95": float(np.mean(high[mask] - low[mask])),
        }

    full = _subset_metrics(np.ones(len(eval_frame), dtype=bool))
    pos = _subset_metrics(positive)
    return {
        "share_mae": full["share_mae"],
        "share_log_mae": full["share_log_mae"],
        "pos_log_mae": pos_log_mae,
        "pos_log_mae_full": full["pos_log_mae"],
        "n_formations": int(len(eval_frame)),
        "n_positive": int(positive.sum()),
        "n_zero_applicants": int((~positive).sum()),
        "zero_applicant_fraction": float((~positive).mean()),
        "coverage95_full": full["coverage95"],
        "lower_miss_rate_full": full["lower_miss_rate"],
        "upper_miss_rate_full": full["upper_miss_rate"],
        "mean_interval_width95": full["mean_interval_width95"],
        "share_mae_positive": pos["share_mae"],
        "share_log_mae_positive": pos["share_log_mae"],
        "pos_log_mae_positive": pos["pos_log_mae"],
        "coverage95_positive": pos["coverage95"],
        "lower_miss_rate_positive": pos["lower_miss_rate"],
        "upper_miss_rate_positive": pos["upper_miss_rate"],
        "mean_interval_width95_positive": pos["mean_interval_width95"],
    }


def _baseline_frame(frame: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "jumlah": frame["kuota"].to_numpy(),
            "jenis_formasi": frame["jenis_formasi"].to_numpy(),
            "nama_pendidikan": frame["jenjang_pendidikan"].fillna("").to_numpy(),
            "lokasi_formasi": frame["lokasi_formasi"].fillna("").to_numpy(),
        },
        index=frame.index,
    )


def _group_kfold_folds(parent_units: pd.Series, n_splits: int = 5) -> tuple[np.ndarray, int]:
    """Deterministic balanced GroupKFold assignment by parent unit/PTN."""
    values = parent_units.fillna("").astype(str).to_numpy()
    counts = pd.Series(values).value_counts()
    unique_groups = sorted(counts.index, key=lambda group: (-int(counts[group]), str(group)))
    effective_splits = min(int(n_splits), max(1, len(unique_groups)))
    fold_sizes = np.zeros(effective_splits, dtype=int)
    folds = np.empty(len(values), dtype=int)
    for group in unique_groups:
        indices = np.where(values == group)[0]
        fold = int(np.argmin(fold_sizes))
        folds[indices] = fold
        fold_sizes[fold] += len(indices)
    return folds, effective_splits


def _external_metrics(
    frame: pd.DataFrame,
    predicted_counts: np.ndarray,
    *,
    overdispersion: dict[str, Any] | None = None,
) -> dict[str, Any]:
    actual = frame["peserta"].to_numpy(dtype=float)
    predicted = np.clip(np.asarray(predicted_counts, dtype=float), 0.0, None)
    positive = actual > 0
    if not positive.any():
        raise ValueError("external benchmark has no positive applicant rows")
    log_error = np.log1p(predicted) - np.log1p(actual)
    rmsle = float(np.sqrt(np.mean(log_error**2)))
    rmsle_positive = float(np.sqrt(np.mean(log_error[positive] ** 2)))
    pos_log_mae = float(
        np.mean(
            np.abs(
                np.log(actual[positive] + SHARE_ERROR_EPSILON)
                - np.log(predicted[positive] + SHARE_ERROR_EPSILON)
            )
        )
    )
    spearman = float(stats.spearmanr(predicted, actual).statistic)
    if not math.isfinite(spearman):
        spearman = 0.0
    metrics: dict[str, Any] = {
        "n_rows": int(len(frame)),
        "n_positive": int(positive.sum()),
        "n_zero_applicants": int((~positive).sum()),
        "zero_applicant_fraction": float((~positive).mean()),
        "actual_total": float(actual.sum()),
        "predicted_total": float(predicted.sum()),
        "rmsle": rmsle,
        "rmsle_positive": rmsle_positive,
        "pos_log_mae": pos_log_mae,
        "spearman": spearman,
    }

    target_mask = (
        frame["nama_jabatan"].fillna("").astype(str).str.strip().str.upper()
        == TARGET_PUSTAKAWAN_JABATAN
    ) & (
        frame["jenis_formasi"].fillna("").astype(str).str.strip().str.upper()
        == TARGET_PUSTAKAWAN_JENIS
    )
    target_actual = actual[target_mask.to_numpy()]
    target_predicted = predicted[target_mask.to_numpy()]
    target_positive = target_actual > 0
    if len(target_actual) == 0:
        target_metrics = {"n_rows": 0}
    else:
        target_log_error = np.log1p(target_predicted) - np.log1p(target_actual)
        target_rho = float(stats.spearmanr(target_predicted, target_actual).statistic)
        target_metrics = {
            "label": "Pustakawan Ahli Pertama UMUM",
            "n_rows": int(len(target_actual)),
            "n_positive": int(target_positive.sum()),
            "n_zero_applicants": int((~target_positive).sum()),
            "actual_total": float(target_actual.sum()),
            "predicted_total": float(target_predicted.sum()),
            "rmsle": float(np.sqrt(np.mean(target_log_error**2))),
            "pos_log_mae": float(
                np.mean(
                    np.abs(
                        np.log(target_actual[target_positive] + SHARE_ERROR_EPSILON)
                        - np.log(target_predicted[target_positive] + SHARE_ERROR_EPSILON)
                    )
                )
            ),
            "spearman": target_rho if math.isfinite(target_rho) else 0.0,
        }
    metrics["pustakawan_umum_44"] = target_metrics

    location = frame["lokasi_formasi"].fillna("").astype(str)
    parent_unit = frame["parent_unit"].fillna("").astype(str)
    quota = frame["kuota"].to_numpy(dtype=float)
    case_masks = {
        "unhas_all": location.str.contains("Universitas Hasanuddin", case=False, na=False),
        "unpad_all": location.str.contains("Universitas Padjadjaran", case=False, na=False),
        "pustakawan_unhas": target_mask
        & parent_unit.str.contains("Hasanuddin", case=False, na=False),
        "pustakawan_unpad": target_mask
        & parent_unit.str.contains("Padjadjaran", case=False, na=False),
        "pustakawan_ub": target_mask
        & parent_unit.str.contains("Brawijaya", case=False, na=False),
        "pustakawan_itb": target_mask
        & parent_unit.str.contains("Institut Teknologi Bandung", case=False, na=False),
        "pustakawan_itera": target_mask
        & parent_unit.str.contains("Institut Teknologi Sumatera", case=False, na=False),
        "pustakawan_unesa": target_mask
        & parent_unit.str.contains("Negeri Surabaya", case=False, na=False),
        "pustakawan_unesa_upt": target_mask
        & parent_unit.str.contains("Negeri Surabaya", case=False, na=False)
        & location.str.contains("UPT Perpustakaan", case=False, na=False),
        "pustakawan_unesa_fakultas": target_mask
        & parent_unit.str.contains("Negeri Surabaya", case=False, na=False)
        & location.str.contains("Fakultas", case=False, na=False),
        "sma_unggul_garuda": location.str.contains("SMA Unggul Garuda", case=False, na=False),
    }
    diagnostics: dict[str, dict[str, Any]] = {}
    for name, mask in case_masks.items():
        mask_array = mask.to_numpy()
        case_actual = float(actual[mask_array].sum())
        case_predicted = float(predicted[mask_array].sum())
        diagnostics[name] = {
            "n_rows": int(mask_array.sum()),
            "actual": case_actual,
            "predicted": case_predicted,
            "predicted_to_actual_ratio": (
                float(case_predicted / case_actual) if case_actual > 0 else None
            ),
            "predicted_mean_per_row": (
                float(case_predicted / mask_array.sum()) if mask_array.any() else 0.0
            ),
            "predicted_per_quota": (
                float(case_predicted / quota[mask_array].sum())
                if mask_array.any() and quota[mask_array].sum() > 0
                else None
            ),
        }
    upt_case = diagnostics["pustakawan_unesa_upt"]
    faculty_case = diagnostics["pustakawan_unesa_fakultas"]
    diagnostics["pustakawan_unesa_separation"] = {
        "upt_predicted": upt_case["predicted"],
        "fakultas_predicted_total": faculty_case["predicted"],
        "upt_predicted_mean_per_row": upt_case["predicted_mean_per_row"],
        "fakultas_predicted_mean_per_row": faculty_case["predicted_mean_per_row"],
        "upt_gt_fakultas_per_row": bool(
            upt_case["predicted_mean_per_row"] > faculty_case["predicted_mean_per_row"]
        ),
    }
    unhas_case = diagnostics["pustakawan_unhas"]
    unpad_case = diagnostics["pustakawan_unpad"]
    diagnostics["pustakawan_unhas_vs_unpad"] = {
        "unhas_predicted": unhas_case["predicted"],
        "unpad_predicted": unpad_case["predicted"],
        "unhas_gt_unpad": bool(unhas_case["predicted"] > unpad_case["predicted"]),
    }
    metrics["diagnostics"] = diagnostics
    if overdispersion is not None:
        actual_total = max(float(actual.sum()), 1e-12)
        actual_share = actual / actual_total
        predicted_share = predicted / actual_total
        q_low, q_high = resolve_overdispersion_quantiles(overdispersion, predicted_share)
        low_share = np.clip(predicted_share * q_low, 0.0, predicted_share)
        high_share = np.minimum(
            1.0, np.maximum(predicted_share * q_high, predicted_share)
        )
        covered = (actual_share >= low_share) & (actual_share <= high_share)
        below = actual_share < low_share
        above = actual_share > high_share
        width_share = high_share - low_share
        metrics["coverage95_full"] = float(np.mean(covered))
        metrics["coverage95_positive"] = float(np.mean(covered[positive]))
        metrics["lower_miss_rate_positive"] = float(np.mean(below[positive]))
        metrics["upper_miss_rate_positive"] = float(np.mean(above[positive]))
        metrics["lower_miss_rate_full"] = float(np.mean(below))
        metrics["upper_miss_rate_full"] = float(np.mean(above))
        metrics["mean_interval_width95"] = float(np.mean(width_share))
        metrics["mean_interval_width95_positive"] = float(np.mean(width_share[positive]))
        metrics["mean_interval_width95_positive_counts"] = float(
            np.mean(width_share[positive] * actual_total)
        )
    return metrics


@dataclass
class ModelPredictionResult:
    eval_frame: pd.DataFrame
    predicted_share: np.ndarray
    predicted_baseline_share: np.ndarray


def _fit_model(
    frame: pd.DataFrame,
    features: pd.DataFrame,
    *,
    feature_names: list[str],
    ridge: float | dict[str, float],
    agency_weighting: str,
    feature_ridge: dict[str, float] | None = None,
    extra_frame: pd.DataFrame | None = None,
    extra_features: pd.DataFrame | None = None,
    extra_label: str = EXTERNAL_GROUP_LABEL,
    extra_datasets: list[tuple[pd.DataFrame, pd.DataFrame, str, float | None]] | None = None,
) -> dict[str, Any]:
    x_parts = [features[feature_names]]
    y_parts = [frame["peserta"].to_numpy(dtype=float)]
    inst_parts = [frame["instansi"].astype(str).to_numpy()]
    if extra_frame is not None:
        if extra_features is None:
            raise ValueError("extra_features is required when extra_frame is provided")
        x_parts.append(extra_features[feature_names])
        y_parts.append(extra_frame["peserta"].to_numpy(dtype=float))
        inst_parts.append(np.full(len(extra_frame), extra_label, dtype=object))
    if extra_datasets:
        for ds_frame, ds_features, ds_label, ds_cap in extra_datasets:
            ds_y = ds_frame["peserta"].to_numpy(dtype=float)
            if ds_cap is not None and ds_y.sum() > ds_cap:
                ds_y = ds_y * (float(ds_cap) / float(ds_y.sum()))
            x_parts.append(ds_features[feature_names])
            y_parts.append(ds_y)
            inst_parts.append(np.full(len(ds_frame), ds_label, dtype=object))
    X = pd.concat(x_parts, ignore_index=True) if len(x_parts) > 1 else x_parts[0]
    y = np.concatenate(y_parts) if len(y_parts) > 1 else y_parts[0]
    instansi = (
        pd.Series(np.concatenate(inst_parts))
        if len(inst_parts) > 1
        else frame["instansi"].astype(str)
    )
    return fit_calibrated_prior(
        X,
        y,
        instansi,
        ridge=ridge,
        agency_weighting=agency_weighting,
        feature_ridge=feature_ridge,
        feature_names=feature_names,
    )


def _predict_external_counts(
    model: dict[str, Any],
    external_features: pd.DataFrame,
    total_participants: float,
) -> np.ndarray:
    weights = calibrated_log_weights(external_features, {"model": model})
    weights = np.clip(weights, 1e-300, None)
    return weights / weights.sum() * float(total_participants)


def _loio_predictions(
    frame: pd.DataFrame,
    features: pd.DataFrame,
    *,
    feature_names: list[str],
    ridge: float | dict[str, float],
    agency_weighting: str,
    feature_ridge: dict[str, float] | None = None,
    extra_frame: pd.DataFrame | None = None,
    extra_features: pd.DataFrame | None = None,
    extra_datasets: list[tuple[pd.DataFrame, pd.DataFrame, str, float | None]] | None = None,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    eval_agencies = []
    for agency, group in frame.groupby("instansi", sort=True):
        if len(group) >= 2 and group["peserta"].sum() > 0:
            eval_agencies.append(agency)
    if not eval_agencies:
        raise ValueError("no agencies eligible for cross-agency validation")

    predicted_model = np.full(len(frame), np.nan)
    predicted_baseline = np.full(len(frame), np.nan)
    for agency in eval_agencies:
        heldout_mask = (frame["instansi"] == agency).to_numpy()
        train_mask = ~heldout_mask
        fitted = _fit_model(
            frame.loc[train_mask],
            features.loc[train_mask],
            feature_names=feature_names,
            ridge=ridge,
            agency_weighting=agency_weighting,
            feature_ridge=feature_ridge,
            extra_frame=extra_frame,
            extra_features=extra_features,
            extra_datasets=extra_datasets,
        )
        weights = calibrated_log_weights(features.loc[heldout_mask], {"model": fitted})
        weights = np.clip(weights, 1e-300, None)
        predicted_model[heldout_mask] = weights / weights.sum()
        baseline_weights = build_weights(_baseline_frame(frame.loc[heldout_mask]))
        predicted_baseline[heldout_mask] = baseline_weights / baseline_weights.sum()

    eval_mask = frame["instansi"].isin(eval_agencies).to_numpy()
    eval_frame = frame.loc[eval_mask].copy()
    return (
        eval_frame,
        predicted_model[eval_mask],
        predicted_baseline[eval_mask],
    )


def _evaluate_external_oof_ptn(
    frame: pd.DataFrame,
    features: pd.DataFrame,
    external: ExternalBenchmark,
    *,
    feature_names: list[str],
    ridge: float | dict[str, float],
    agency_weighting: str,
    feature_ridge: dict[str, float] | None = None,
    n_splits: int = 5,
    overdispersion: dict[str, Any] | None = None,
    extra_datasets: list[tuple[pd.DataFrame, pd.DataFrame, str, float | None]] | None = None,
) -> dict[str, Any]:
    folds, n_folds = _group_kfold_folds(external.frame["parent_unit"], n_splits=n_splits)
    total_external = float(external.frame["peserta"].sum())
    predicted_counts = np.full(len(external.frame), np.nan)
    fold_sizes = []
    for fold in range(n_folds):
        train_mask = folds != fold
        test_mask = folds == fold
        fold_sizes.append(int(test_mask.sum()))
        fitted = _fit_model(
            frame,
            features,
            feature_names=feature_names,
            ridge=ridge,
            agency_weighting=agency_weighting,
            feature_ridge=feature_ridge,
            extra_frame=external.frame.loc[train_mask].reset_index(drop=True),
            extra_features=external.features.loc[train_mask].reset_index(drop=True),
            extra_datasets=extra_datasets,
        )
        full_prediction = _predict_external_counts(fitted, external.features, total_external)
        predicted_counts[test_mask] = full_prediction[test_mask]
    metrics = _external_metrics(
        external.frame, predicted_counts, overdispersion=overdispersion
    )
    metrics["protocol"] = "group_kfold_parent_unit_oof_joint_2024_2026"
    metrics["fold_group_column"] = "parent_unit"
    metrics["n_folds"] = int(n_folds)
    metrics["fold_sizes"] = fold_sizes
    return metrics


def _evaluate_external_fixed_model(
    model: dict[str, Any],
    external: ExternalBenchmark,
    *,
    n_splits: int = 5,
    overdispersion: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    total_external = float(external.frame["peserta"].sum())
    predicted_counts = _predict_external_counts(model, external.features, total_external)
    zero_shot = _external_metrics(
        external.frame, predicted_counts, overdispersion=overdispersion
    )
    zero_shot["protocol"] = "zero_shot_2024_only"
    folds, n_folds = _group_kfold_folds(external.frame["parent_unit"], n_splits=n_splits)
    oof_counts = np.full(len(external.frame), np.nan)
    for fold in range(n_folds):
        test_mask = folds == fold
        oof_counts[test_mask] = predicted_counts[test_mask]
    oof = _external_metrics(
        external.frame, oof_counts, overdispersion=overdispersion
    )
    oof["protocol"] = "group_kfold_parent_unit_fixed_2024_model"
    oof["fold_group_column"] = "parent_unit"
    oof["n_folds"] = int(n_folds)
    return zero_shot, oof


def _feature_definitions_for(feature_names: list[str]) -> dict[str, str]:
    return {
        name: FEATURE_DEFINITIONS.get(name, "")
        for name in feature_names
    }


def _tuning_metadata(
    feature_names: list[str],
    *,
    ridge: float,
    agency_weighting: str,
    external_track: bool,
) -> dict[str, Any]:
    return {
        "protocol": (
            "dual_validation_ridge_grid_backward_pruning"
            if external_track
            else "loio_2024_ridge_grid_backward_pruning_with_2026_0shot"
        ),
        "ridge_grid": list(RIDGE_GRID),
        "agency_weighting_grid": list(AGENCY_WEIGHTING_GRID),
        "selected_ridge": float(ridge),
        "selected_agency_weighting": str(agency_weighting),
        "initial_features": list(FEATURE_NAMES),
        "selected_features": list(feature_names),
        "removed_features": [name for name in FEATURE_NAMES if name not in set(feature_names)],
        "retention_rule": (
            "keep only features that improve or preserve LOIO 2024 (share_mae, "
            "share_log_mae, pos_log_mae) together with external 2026 validation "
            "(RMSLE, pos_log_mae, Spearman; Pustakawan OOF-PTN when external track)"
        ),
        "zero_pii": True,
    }


def _write_artifact(path: Path, artifact: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(artifact, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def build_calibration_artifact(
    skd_db: Path = DEFAULT_SKD_DB,
    *,
    cycle: int = 2024,
    ridge: float | dict[str, float] = DEFAULT_RIDGE,
    agency_weighting: str = DEFAULT_AGENCY_WEIGHTING,
    feature_names: list[str] | None = None,
    feature_ridge: dict[str, float] | None = None,
    external_benchmark_path: Path | None = None,
    kemenkum_benchmark_path: Path | None = None,
    catalog_db_path: Path = DEFAULT_EXTERNAL_CATALOG_DB,
    train_on_external: bool = False,
) -> dict:
    """Run deterministic dual-protocol calibration and return the audited artifact dict."""
    raw_frame, total_rows_in_db, rows_in_cycle = _load_corpus(skd_db, cycle)
    frame = raw_frame[raw_frame["kuota"] > 0].reset_index(drop=True)
    if frame.empty:
        raise ValueError("no eligible formations after positive-quota filter")
    features = extract_features(frame)
    participants = frame["peserta"].to_numpy(dtype=float)
    instansi = frame["instansi"].astype(str)
    inputs_hash = _inputs_hash(raw_frame)
    selected_features = list(feature_names or SELECTED_FEATURE_NAMES)
    unknown = [name for name in selected_features if name not in FEATURE_NAMES]
    if unknown:
        raise ValueError(f"unknown selected features: {unknown}")
    unknown = [name for name in selected_features if name not in features.columns]
    if unknown:
        raise ValueError(f"selected features missing from extraction: {unknown}")
    if train_on_external and external_benchmark_path is None:
        raise ValueError("train_on_external requires external_benchmark_path")

    external: ExternalBenchmark | None = None
    if external_benchmark_path is not None:
        external = load_external_benchmark(
            external_benchmark_path, catalog_db=catalog_db_path
        )
    kemenkum: ExternalBenchmark | None = None
    if kemenkum_benchmark_path is not None:
        kemenkum = load_kemenkum_benchmark(
            kemenkum_benchmark_path, catalog_db=catalog_db_path
        )
    extra_datasets = (
        [(kemenkum.frame, kemenkum.features, KEMENKUM_GROUP_LABEL, KEMENKUM_WEIGHT_CAP)]
        if (train_on_external and kemenkum is not None)
        else None
    )

    if train_on_external:
        assert external is not None
        eval_frame, p_model, p_base = _loio_predictions(
            frame,
            features,
            feature_names=selected_features,
            ridge=ridge,
            agency_weighting=agency_weighting,
            feature_ridge=feature_ridge,
            extra_frame=external.frame,
            extra_features=external.features,
            extra_datasets=extra_datasets,
        )
        overdispersion = estimate_stratified_multiplicative_quantiles(
            eval_frame, p_model
        )
        external_validation = _evaluate_external_oof_ptn(
            frame,
            features,
            external,
            feature_names=selected_features,
            ridge=ridge,
            agency_weighting=agency_weighting,
            feature_ridge=feature_ridge,
            overdispersion=overdispersion,
            extra_datasets=extra_datasets,
        )
        model_fit = _fit_model(
            frame,
            features,
            feature_names=selected_features,
            ridge=ridge,
            agency_weighting=agency_weighting,
            feature_ridge=feature_ridge,
            extra_frame=external.frame,
            extra_features=external.features,
            extra_datasets=extra_datasets,
        )
        joint_insample = _external_metrics(
            external.frame,
            _predict_external_counts(
                model_fit,
                external.features,
                float(external.frame["peserta"].sum()),
            ),
            overdispersion=overdispersion,
        )
        joint_insample["protocol"] = "joint_2024_2026_in_sample"
        version = EXTERNAL_TUNED_PRIOR_VERSION
        zero_shot, external_oof = None, None
    else:
        eval_frame, p_model, p_base = _loio_predictions(
            frame,
            features,
            feature_names=selected_features,
            ridge=ridge,
            agency_weighting=agency_weighting,
            feature_ridge=feature_ridge,
        )
        overdispersion = estimate_stratified_multiplicative_quantiles(
            eval_frame, p_model
        )
        external_validation = None
        model_fit = _fit_model(
            frame,
            features,
            feature_names=selected_features,
            ridge=ridge,
            agency_weighting=agency_weighting,
            feature_ridge=feature_ridge,
        )
        joint_insample = None
        version = CALIBRATED_PRIOR_VERSION
        if external is not None:
            zero_shot, external_oof = _evaluate_external_fixed_model(
                model_fit, external, overdispersion=overdispersion
            )
        else:
            zero_shot, external_oof = None, None

    kemenkum_eval = None
    if kemenkum is not None:
        kemenkum_eval = _kemenkum_metrics(
            kemenkum.frame,
            _predict_external_counts(
                model_fit,
                kemenkum.features,
                float(kemenkum.frame["peserta"].sum()),
            ),
            overdispersion=overdispersion,
        )
        kemenkum_eval["protocol"] = (
            "joint_2024_2026_kemenkum_in_sample"
            if train_on_external
            else "external_2026_kemenkum_0shot"
        )

    q_low = float(overdispersion["q_low"])
    q_high = float(overdispersion["q_high"])
    q_low_array, q_high_array = resolve_overdispersion_quantiles(overdispersion, p_model)
    metrics_model = _validation_metrics(
        eval_frame,
        p_model,
        multiplicative_bounds=(q_low_array, q_high_array),
        concentration=1.0,
    )
    metrics_baseline = _validation_metrics(
        eval_frame, p_base, multiplicative_bounds=None, concentration=1.0
    )
    model_fit["feature_definitions"] = _feature_definitions_for(selected_features)

    improves_mae = metrics_model["share_mae"] < metrics_baseline["share_mae"]
    improves_log_mae = metrics_model["share_log_mae"] < metrics_baseline["share_log_mae"]
    improves_pos_log_mae = metrics_model["pos_log_mae"] < metrics_baseline["pos_log_mae"]
    coverage_in_target = COVERAGE_TARGET[0] <= metrics_model["coverage95_positive"] <= COVERAGE_TARGET[1]
    lower_tail_balanced = abs(metrics_model["lower_miss_rate_positive"] - 0.025) <= 0.01
    upper_tail_balanced = abs(metrics_model["upper_miss_rate_positive"] - 0.025) <= 0.01

    validation: dict[str, Any] = {
        "protocol": "leave_one_agency_out",
        "fold_column": "instansi",
        "n_folds": int(len(eval_frame["instansi"].unique())),
        "n_eval_formations": int(len(eval_frame)),
        "n_eval_formations_positive": int((eval_frame["peserta"] > 0).sum()),
        "n_eval_formations_zero": int((eval_frame["peserta"] == 0).sum()),
        "n_eval_instansi": int(eval_frame["instansi"].nunique()),
        "share_error_epsilon": SHARE_ERROR_EPSILON,
        LEGACY_PRIOR_VERSION: metrics_baseline,
        version: metrics_model,
        "target_coverage95_range": list(COVERAGE_TARGET),
        "improves_share_mae": bool(improves_mae),
        "improves_share_log_mae": bool(improves_log_mae),
        "improves_pos_log_mae": bool(improves_pos_log_mae),
        "coverage95_in_target": bool(coverage_in_target),
        "lower_tail_balanced": bool(lower_tail_balanced),
        "upper_tail_balanced": bool(upper_tail_balanced),
        "loio_2024": {**metrics_model, "protocol": "leave_one_agency_out"},
        "zero_applicant_diagnostics": {
            "loio_2024": {
                "n_zero": int(metrics_model["n_zero_applicants"]),
                "fraction": float(metrics_model["zero_applicant_fraction"]),
                "coverage95_full": float(metrics_model["coverage95_full"]),
                "coverage95_positive": float(metrics_model["coverage95_positive"]),
            }
        },
    }
    if external is not None:
        if train_on_external:
            validation["external_2026_oof_ptn"] = external_validation
            validation["external_2026_joint_insample"] = joint_insample
            validation["pustakawan_umum_44"] = external_validation["pustakawan_umum_44"]
            validation[EXTERNAL_TUNED_PRIOR_VERSION] = {
                **external_validation,
                "loio_2024": metrics_model,
            }
            validation["zero_applicant_diagnostics"]["external_2026_oof_ptn"] = {
                "n_zero": int(external_validation["n_zero_applicants"]),
                "fraction": float(external_validation["zero_applicant_fraction"]),
                "coverage95_full": float(external_validation["coverage95_full"]),
                "coverage95_positive": float(external_validation["coverage95_positive"]),
            }
        else:
            validation["external_2026_0shot"] = zero_shot
            validation["external_2026_oof_ptn"] = external_oof
            validation["pustakawan_umum_44"] = zero_shot["pustakawan_umum_44"]
            validation["zero_applicant_diagnostics"]["external_2026_0shot"] = {
                "n_zero": int(zero_shot["n_zero_applicants"]),
                "fraction": float(zero_shot["zero_applicant_fraction"]),
                "coverage95_full": float(zero_shot["coverage95_full"]),
                "coverage95_positive": float(zero_shot["coverage95_positive"]),
            }
    if kemenkum_eval is not None:
        key_name = (
            "external_2026_kemenkum_joint"
            if train_on_external
            else "external_2026_kemenkum_0shot"
        )
        validation[key_name] = kemenkum_eval

    corpus_block: dict[str, Any] = {
        "source": "data/skd/skd_hist.duckdb::skd_hist_formasi",
        "cycle": int(cycle),
        "rows_total_in_database": int(total_rows_in_db),
        "rows_in_cycle": int(rows_in_cycle),
        "rows_eligible_quota_positive": int(len(frame)),
        "rows_positive_participants": int((frame["peserta"] > 0).sum()),
        "rows_excluded_zero_quota": int(rows_in_cycle - len(frame)),
        "n_instansi": int(frame["instansi"].nunique()),
        "zero_pii": True,
        "inputs_hash": inputs_hash,
    }
    if train_on_external and external is not None:
        corpus_block["source"] = (
            "data/skd/skd_hist.duckdb::skd_hist_formasi + "
            "data/external/kemendiktisaintek_submit_20261218.xlsx"
        )
        corpus_block["external_2026_rows"] = int(len(external.frame))
        corpus_block["external_2026_total_pelamar"] = int(external.frame["peserta"].sum())
        corpus_block["external_2026_total_kebutuhan"] = int(external.frame["kuota"].sum())
        corpus_block["combined_inputs_hash"] = hashlib.sha256(
            (inputs_hash + "|" + external.provenance["source_sha256"]).encode("utf-8")
        ).hexdigest()

    description = (
        "Empirically calibrated within-instance applicant share prior learned from the "
        "historical 2024 SKD formation corpus with leave-one-agency-out validation and "
        "equal-tailed multiplicative residual quantiles."
    )
    if train_on_external:
        description = (
            "EXPERIMENTAL dual-track joint prior learned from the 2024 historical SKD "
            "corpus plus the external Kemendiktisaintek 18 Dec 2026 submit snapshot "
            "(unverified external benchmark); strictly separated from BKN-only claims."
        )
    artifact: dict[str, Any] = {
        "version": version,
        "created_at": iso_wib(),
        "generated_by": "cpns_measure.calibrate_allocation",
        "description": description,
        "provenance": {
            "track": (
                "experimental_dual_track_ext2026"
                if train_on_external
                else "official_bkn_only_2024"
            ),
            "external_data_used": bool(train_on_external),
            "zero_pii": True,
        },
        "corpus": corpus_block,
        "model": model_fit,
        "overdispersion": overdispersion,
        "validation": validation,
        "tuning": _tuning_metadata(
            selected_features,
            ridge=float(ridge) if isinstance(ridge, (int, float)) else DEFAULT_RIDGE,
            agency_weighting=agency_weighting,
            external_track=bool(train_on_external),
        ),
    }
    if train_on_external and external is not None:
        ext_prov = dict(external.provenance)
        if kemenkum is not None:
            ext_prov["kemenkum_2026"] = kemenkum.provenance
        artifact["external_provenance"] = ext_prov
        artifact["tuning"]["selection_metrics"] = {
            "loio_2024": {
                key: metrics_model[key]
                for key in ("share_mae", "share_log_mae", "pos_log_mae")
            },
            "external_2026_oof_ptn": {
                key: external_validation[key]
                for key in ("rmsle", "pos_log_mae", "spearman")
            },
            "pustakawan_umum_44": {
                key: external_validation["pustakawan_umum_44"][key]
                for key in ("rmsle", "spearman")
            },
        }
    elif external is not None:
        artifact["tuning"]["selection_metrics"] = {
            "loio_2024": {
                key: metrics_model[key]
                for key in ("share_mae", "share_log_mae", "pos_log_mae")
            },
            "external_2026_0shot": {
                key: zero_shot[key]
                for key in ("rmsle", "pos_log_mae", "spearman")
            },
        }
    return artifact


def build_external_tuned_artifact(
    skd_db: Path = DEFAULT_SKD_DB,
    *,
    external_benchmark_path: Path = DEFAULT_EXTERNAL_BENCHMARK,
    kemenkum_benchmark_path: Path | None = None,
    catalog_db_path: Path = DEFAULT_EXTERNAL_CATALOG_DB,
    cycle: int = 2024,
    ridge: float | dict[str, float] = DEFAULT_RIDGE,
    agency_weighting: str = DEFAULT_AGENCY_WEIGHTING,
    feature_names: list[str] | None = None,
    feature_ridge: dict[str, float] | None = None,
) -> dict:
    """Build the optional dual-track joint 2024 + external 2026 artifact."""
    return build_calibration_artifact(
        skd_db,
        cycle=cycle,
        ridge=ridge,
        agency_weighting=agency_weighting,
        feature_names=feature_names,
        feature_ridge=feature_ridge,
        external_benchmark_path=external_benchmark_path,
        kemenkum_benchmark_path=kemenkum_benchmark_path,
        catalog_db_path=catalog_db_path,
        train_on_external=True,
    )


def evaluate_candidate(
    frame: pd.DataFrame,
    features: pd.DataFrame,
    *,
    feature_names: list[str],
    ridge: float | dict[str, float] = DEFAULT_RIDGE,
    agency_weighting: str = DEFAULT_AGENCY_WEIGHTING,
    external: ExternalBenchmark | None = None,
) -> dict[str, Any]:
    """Leakage-free LPIO/OOF-PTN evaluation helper used by tuning passes."""
    eval_frame, p_model, p_base = _loio_predictions(
        frame,
        features,
        feature_names=feature_names,
        ridge=ridge,
        agency_weighting=agency_weighting,
    )
    q_low, q_high = estimate_multiplicative_quantiles(eval_frame, p_model, ci_level=0.95)
    loio = _validation_metrics(
        eval_frame, p_model, multiplicative_bounds=(q_low, q_high), concentration=1.0
    )
    baseline = _validation_metrics(
        eval_frame, p_base, multiplicative_bounds=None, concentration=1.0
    )
    result: dict[str, Any] = {
        "loio_2024": loio,
        "baseline_1.0.0": baseline,
        "q_low": q_low,
        "q_high": q_high,
    }
    if external is not None:
        model = _fit_model(
            frame,
            features,
            feature_names=feature_names,
            ridge=ridge,
            agency_weighting=agency_weighting,
        )
        result["external_2026_0shot"] = _external_metrics(
            external.frame,
            _predict_external_counts(
                model, external.features, float(external.frame["peserta"].sum())
            ),
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Calibrate allocation/3.0.0 empirical prior from historical SKD corpus"
    )
    parser.add_argument("--skd-db", type=Path, default=DEFAULT_SKD_DB)
    parser.add_argument("--out", type=Path, default=DEFAULT_ALLOCATION_ARTIFACT)
    parser.add_argument("--out-external", type=Path, default=EXTERNAL_TUNED_ALLOCATION_ARTIFACT)
    parser.add_argument("--cycle", type=int, default=2024)
    parser.add_argument("--ridge", type=float, default=DEFAULT_RIDGE)
    parser.add_argument(
        "--agency-weighting",
        choices=list(AGENCY_WEIGHTING_OPTIONS),
        default=DEFAULT_AGENCY_WEIGHTING,
    )
    parser.add_argument(
        "--external-benchmark",
        type=Path,
        default=None,
        help="optional external Kemendiktisaintek 2026 benchmark xlsx for validation",
    )
    parser.add_argument(
        "--kemenkum-benchmark",
        type=Path,
        default=None,
        help="optional external Kementerian Hukum 2026 submit CSV benchmark",
    )
    parser.add_argument(
        "--catalog-db",
        type=Path,
        default=DEFAULT_EXTERNAL_CATALOG_DB,
        help="formation catalog database used to join external benchmark features",
    )
    parser.add_argument(
        "--emit-external",
        action="store_true",
        help="also emit the joint allocation/3.0.0-ext2026 dual-track artifact",
    )
    args = parser.parse_args()
    if args.emit_external and args.external_benchmark is None:
        raise SystemExit("--emit-external requires --external-benchmark")

    official = build_calibration_artifact(
        args.skd_db,
        cycle=args.cycle,
        ridge=args.ridge,
        agency_weighting=args.agency_weighting,
        external_benchmark_path=args.external_benchmark,
        kemenkum_benchmark_path=args.kemenkum_benchmark,
        catalog_db_path=args.catalog_db,
    )
    _write_artifact(args.out, official)
    loaded = load_prior_artifact(args.out)
    if loaded is None or loaded["version"] != CALIBRATED_PRIOR_VERSION:
        raise SystemExit("written official allocation artifact failed contract validation")

    emitted = {"official": str(args.out), "version": official["version"]}
    if args.emit_external:
        external_artifact = build_external_tuned_artifact(
            args.skd_db,
            external_benchmark_path=args.external_benchmark,
            kemenkum_benchmark_path=args.kemenkum_benchmark,
            catalog_db_path=args.catalog_db,
            cycle=args.cycle,
            ridge=args.ridge,
            agency_weighting=args.agency_weighting,
        )
        _write_artifact(args.out_external, external_artifact)
        loaded_external = load_prior_artifact(args.out_external)
        if loaded_external is None or loaded_external["version"] != EXTERNAL_TUNED_PRIOR_VERSION:
            raise SystemExit("written external allocation artifact failed contract validation")
        emitted["external"] = str(args.out_external)
        emitted["external_version"] = external_artifact["version"]

    summary = {
        "out": emitted,
        "version": official["version"],
        "corpus_rows_in_database": official["corpus"]["rows_total_in_database"],
        "corpus_rows_used": official["corpus"]["rows_eligible_quota_positive"],
        "q_low": official["overdispersion"]["q_low"],
        "q_high": official["overdispersion"]["q_high"],
        "validation": official["validation"],
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()