"""Empirical allocation prior (allocation/3.0.0) and legacy fallback helpers.

The calibrated prior is a ridge-penalised conditional multinomial log-linear
model over within-instance applicant shares. It is fitted offline on the
historical SKD formation corpus and persisted as a versioned JSON reference
artifact; the estimation pipeline only reads the coefficients and the
empirical Beta overdispersion parameter at runtime.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize

from .config import REPO_ROOT
from .ext2026_v4 import (
    EXT2026_V4_PRIOR_VERSION,
    apply_job_family_multipliers,
)
from .gbdt import (
    GBDT_PRIOR_VERSION,
    predict_gbdt_hurdle_weights,
)
from .hurdle import (
    HURDLE_PRIOR_VERSION,
    predict_hurdle_probability,
)
from .location import classify_location_region
from .supply import compute_supply_features, split_qualification_tokens

LEGACY_PRIOR_VERSION = "allocation/1.0.0"
CALIBRATED_PRIOR_VERSION = "allocation/3.0.0"
EXTERNAL_TUNED_PRIOR_VERSION = "allocation/3.0.0-ext2026"
SUPPORTED_CALIBRATED_VERSIONS = (
    CALIBRATED_PRIOR_VERSION,
    EXTERNAL_TUNED_PRIOR_VERSION,
    HURDLE_PRIOR_VERSION,
    GBDT_PRIOR_VERSION,
    EXT2026_V4_PRIOR_VERSION,
)
LEGACY_CALIBRATED_VERSIONS = ("allocation/2.2.0",)
REFERENCE_DIR = REPO_ROOT / "docs" / "measurement" / "reference"
DEFAULT_ALLOCATION_ARTIFACT = REFERENCE_DIR / "allocation_3.0.0.json"
EXTERNAL_TUNED_ALLOCATION_ARTIFACT = REFERENCE_DIR / "allocation_3.0.0_ext2026.json"
LEGACY_ALLOCATION_ARTIFACT = REFERENCE_DIR / "allocation_2.2.0.json"
AGENCY_WEIGHTING_OPTIONS = ("raw", "sqrt", "equal")

EDUCATION_WEIGHT = [
    ("SMA", 1.4),
    ("SMK", 1.4),
    ("D-III", 1.0),
    ("D-IV", 1.0),
    ("S-1", 1.0),
    ("S-2", 0.7),
    ("S-3", 0.5),
    ("DOKTER", 0.8),
]
JENIS_WEIGHT = {
    "UMUM": 1.0,
    "PENYANDANG DISABILITAS": 0.35,
    "PUTRA/PUTRI PAPUA": 0.25,
    "CUMLAUDE": 0.5,
}

FEATURE_NAMES = [
    "log_quota",
    "log_breadth",
    "is_library",
    "library_exclusive",
    "edu_s1",
    "edu_d4",
    "edu_d3",
    "edu_s2",
    "edu_s3",
    "edu_specialist",
    "edu_profesi",
    "edu_sma",
    "tier_java_flagship",
    "tier_regional_flagship",
    "tier_high_barrier",
    "tier_central_ministry",
    "tier_regional_hub",
    "is_rs_unit",
    "is_garuda_unit",
    "region_pusat_jabodetabek",
    "region_jawa_bali",
    "region_sumatera",
    "region_kalimantan_sulawesi",
    "region_nt_maluku_papua",
    "jenis_lulusan_terbaik",
    "jenis_disabilitas",
    "jenis_papua",
    "jenis_kalimantan",
    "job_dosen_aa",
    "job_dosen_lektor",
    "job_dosen_other",
    "job_nakes",
    "job_pustakawan",
    "job_arsiparis",
    "job_analis_admin",
    "job_terampil",
    "job_pelaksana_umum",
    "is_upt_perpus",
    "is_non_upt_perpus",
    "library_islam_or_multi",
    "d4_only_niche",
    "log_same_jab_reg_count",
    "discipline_seat_scarcity",
    "province_supply_density",
    "local_library_supply",
    "has_home_discipline_prodi",
]

# Feature list frozen on the legacy allocation/2.2.0 artifact. Older artifacts
# remain readable by padding the new v3 features with zero coefficients.
LEGACY_FEATURE_NAMES = [
    "log_quota",
    "log_breadth",
    "is_library",
    "library_exclusive",
    "edu_s1",
    "edu_d4",
    "edu_d3",
    "edu_s2",
    "edu_s3",
    "edu_specialist",
    "edu_sma",
    "tier_java_flagship",
    "tier_high_barrier",
    "tier_central_ministry",
    "tier_regional_hub",
    "region_pusat_jabodetabek",
    "region_jawa_bali",
    "region_sumatera",
    "region_kalimantan_sulawesi",
    "region_nt_maluku_papua",
    "jenis_lulusan_terbaik",
    "jenis_disabilitas",
    "jenis_papua",
    "jenis_kalimantan",
]

UNIVERSITY_TOKENS = ("UNIVERSITAS", "INSTITUT", "POLITEKNIK", "AKADEMI", "SEKOLAH TINGGI")
FLAGSHIP_KEYWORDS = (
    "INSTITUT TEKNOLOGI BANDUNG",
    "INSTITUT TEKNOLOGI SEPULUH NOPEMBER",
    "INSTITUT PERTANIAN BOGOR",
    "UNIVERSITAS INDONESIA",
    "UNIVERSITAS GADJAH MADA",
    "UNIVERSITAS PADJADJARAN",
    "UNIVERSITAS AIRLANGGA",
    "UNIVERSITAS DIPONEGORO",
    "UNIVERSITAS BRAWIJAYA",
    "UNIVERSITAS SEBELAS MARET",
    "UNIVERSITAS NEGERI YOGYAKARTA",
    "UNIVERSITAS NEGERI JAKARTA",
    "UNIVERSITAS NEGERI SEMARANG",
    "UNIVERSITAS NEGERI MALANG",
    "UNIVERSITAS NEGERI SURABAYA",
    "UNIVERSITAS SULTAN AGENG TIRTAYASA",
    "UNIVERSITAS TERBUKA",
    "POLITEKNIK NEGERI JAKARTA",
    "POLITEKNIK NEGERI BANDUNG",
)
REGIONAL_FLAGSHIP_KEYWORDS = (
    "UNIVERSITAS HASANUDDIN",
    "UNIVERSITAS SUMATERA UTARA",
    "UNIVERSITAS ANDALAS",
    "UNIVERSITAS UDAYANA",
    "INSTITUT TEKNOLOGI SUMATERA",
    "UNIVERSITAS SYIAH KUALA",
    "UNIVERSITAS SRIWIJAYA",
    "UNIVERSITAS SAM RATULANGI",
    "UNIVERSITAS LAMBUNG MANGKURAT",
    "UNIVERSITAS RIAU",
    "UNIVERSITAS LAMPUNG",
    "UNIVERSITAS MULAWARMAN",
    "UNIVERSITAS HALU OLEO",
)
HIGH_BARRIER_KEYWORDS = (
    "KECAMATAN",
    "PUSKESMAS",
    "POSYANDU",
    "DESA",
    "PERBATASAN",
    "TERPENCIL",
    "PEDALAMAN",
    "PULAU",
    "KEPULAUAN",
    "RUTAN",
    "LAPAS",
    "LEMBAGA PEMASYARAKATAN",
    "BALAI PEMASYARAKATAN",
    "IMIGRASI",
    "NARKOBA",
    "KONSERVASI",
    "TAMAN NASIONAL",
    "KABUPATEN",
    "KAB.",
)
CENTRAL_OFFICE_KEYWORDS = ("PUSAT", "DIREKTORAT", "SEKRETARIAT", "JAKARTA", "KEMENTERIAN")
REGIONAL_HUB_KEYWORDS = ("KOTA", "PROVINSI", "KANTOR WILAYAH", "BALAI BESAR", "RUMAH SAKIT")


def education_weight(text: str) -> float:
    upper = (text or "").upper()
    for token, weight in EDUCATION_WEIGHT:
        if token in upper:
            return weight
    return 1.0


def location_weight(text: str) -> float:
    upper = (text or "").upper()
    weight = 1.0
    if "JAKARTA" in upper:
        weight *= 1.25
    if any(token in upper for token in ("KECAMATAN", "PUSKESMAS", "POSYANDU", "DESA")):
        weight *= 0.85
    return weight


def build_weights(frame: pd.DataFrame) -> np.ndarray:
    """Legacy allocation/1.0.0 hand-tuned weights."""
    base = np.power(frame["jumlah"].to_numpy(dtype=float), 0.6)
    jenis = frame["jenis_formasi"].str.upper().map(lambda value: JENIS_WEIGHT.get(value, 1.0)).to_numpy()
    pendidikan = frame["nama_pendidikan"].map(education_weight).to_numpy()
    lokasi = frame["lokasi_formasi"].map(location_weight).to_numpy()
    weights = base * jenis * pendidikan * lokasi
    weights[~np.isfinite(weights)] = 1.0
    return np.clip(weights, 1e-9, None)


def count_qualification_majors(text: object) -> int:
    """Count distinct accepted disciplines in 2024 ``pendidikan_syarat`` or 2026 ``nama_pendidikan``.

    Library-science nomenclature variants (e.g. ``S-1 Perpustakaan``,
    ``S-1 Ilmu Perpustakaan``, ``S-1 Perpustakaan dan Sains Informasi``,
    ``S-1 Ilmu Perpustakaan dan Informasi Islam``) are treated as equivalent
    under BKN nomenclature parity and collapsed to one canonical discipline.
    """
    tokens = split_qualification_tokens(str(text or ""))
    if not tokens:
        return 1
    canonical: set[str] = set()
    for token in tokens:
        upper = token.upper()
        if "PERPUSTAKAAN" in upper:
            canonical.add("__PERPUSTAKAAN__")
        else:
            canonical.add(upper)
    return max(1, len(canonical))


def _quota_series(frame: pd.DataFrame) -> pd.Series:
    for column in ("jumlah", "kuota_formasi", "kuota"):
        if column in frame.columns:
            return pd.to_numeric(frame[column], errors="coerce").fillna(0).clip(lower=1)
    raise ValueError("formation frame requires a quota column (jumlah/kuota_formasi/kuota)")


def _upper_text_series(frame: pd.DataFrame, columns: tuple[str, ...], index: pd.Index) -> pd.Series:
    """Coalesce uppercase text from the first available column alias."""
    combined = pd.Series("", index=index, dtype="object")
    for column in columns:
        if column not in frame.columns:
            continue
        values = frame[column].fillna("").astype(str).str.replace(r"\s+", " ", regex=True).str.strip().str.upper()
        combined = combined.where(combined != "", values)
    return combined


def _combine_upper_columns(frame: pd.DataFrame, columns: tuple[str, ...], index: pd.Index) -> pd.Series:
    combined = pd.Series("", index=index, dtype="object")
    for column in columns:
        if column not in frame.columns:
            continue
        values = frame[column].fillna("").astype(str).str.replace(r"\s+", " ", regex=True).str.strip().str.upper()
        combined = (combined + " " + values).str.strip()
    return combined


def extract_features(
    frame: pd.DataFrame,
    *,
    quota_context: dict[str, Any] | None = None,
    supply_ref: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Deterministic transferable features shared by the 2024 corpus and 2026 formations."""
    idx = frame.index
    lokasi = _upper_text_series(frame, ("lokasi_formasi",), idx)
    kota = _upper_text_series(frame, ("kota_kab_formasi",), idx)
    qualification = _upper_text_series(frame, ("pendidikan_syarat", "nama_pendidikan"), idx)
    fallback_education = _combine_upper_columns(
        frame, ("jenjang_pendidikan", "group_pendidikan"), idx
    )

    # Qualification text takes precedence whenever it carries an explicit
    # education-tier token; coarse jenjang/group columns only fill gaps.
    education_precedence = [
        ("edu_sma", r"SLTA|SMA|SMK"),
        ("edu_s1", r"(?<![A-Z0-9])S-?1(?![0-9])"),
        ("edu_d4", r"(?<![A-Z0-9])D\s*-?\s*(?:IV|4)(?![A-Z0-9])"),
        ("edu_d3", r"(?<![A-Z0-9])D\s*-?\s*(?:III|3)(?![A-Z0-9])"),
        ("edu_s2", r"(?<![A-Z0-9])S-?2(?![0-9])"),
        ("edu_s3", r"(?<![A-Z0-9])S-?3(?![0-9])"),
        ("edu_specialist", r"\b(?:SUB)?SPESIALIS\b"),
        ("edu_profesi", r"\b(?:PROFESI|NERS|APOTEKER|DOKTER)\b"),
    ]
    tier_pattern = "|".join(f"(?:{pattern})" for _, pattern in education_precedence)
    has_qualification_tier = qualification.str.contains(tier_pattern, regex=True, na=False)
    education_text = qualification.where(has_qualification_tier, fallback_education)

    location_text = lokasi + " " + kota
    n_major = qualification.map(count_qualification_majors)
    job_text = _upper_text_series(frame, ("nama_jabatan", "jabatan_formasi"), idx)

    features = pd.DataFrame(index=idx)
    features["log_quota"] = np.log(_quota_series(frame).clip(lower=1))
    features["log_breadth"] = np.log1p(n_major.astype(float))
    features["is_library"] = qualification.str.contains("PERPUSTAKAAN", regex=False).astype(float)
    features["library_exclusive"] = (
        (features["is_library"] > 0) & (n_major <= 1)
    ).astype(float)

    # Mutually-exclusive primary education precedence (broadest eligible pool
    # wins) so accepting additional tiers such as D-IV alongside S-1 never
    # penalises predicted demand below an S-1-only formation.
    assigned = pd.Series(False, index=idx)
    for name, pattern in education_precedence:
        matched = education_text.str.contains(pattern, regex=True, na=False) & ~assigned
        features[name] = matched.astype(float)
        assigned = assigned | matched

    has_dosen = job_text.str.contains(r"\bDOSEN\b", regex=True, na=False)
    features["job_dosen_aa"] = (
        has_dosen & job_text.str.contains("ASISTEN AHLI", regex=False, na=False)
    ).astype(float)
    features["job_dosen_lektor"] = (
        has_dosen & job_text.str.contains("LEKTOR", regex=False, na=False)
    ).astype(float)
    features["job_dosen_other"] = (
        has_dosen
        & (features["job_dosen_aa"] == 0)
        & (features["job_dosen_lektor"] == 0)
    ).astype(float)
    features["job_nakes"] = job_text.str.contains(
        r"KESEHATAN|DOKTER|PERAWAT|BIDAN|APOTEKER|NERS|GIZI|FARMASI|PEREKAM MEDIS"
        r"|RADIOGRAFER|FISIOTERAPI|OKUPASI TERAPI|SANITARIAN|TERAPIS"
        r"|ANALIS LABORATORIUM KESEHATAN|PRANATA LABORATORIUM KESEHATAN",
        regex=True,
        na=False,
    ).astype(float)
    features["job_pustakawan"] = job_text.str.contains("PUSTAKAWAN", regex=False, na=False).astype(float)
    features["job_arsiparis"] = job_text.str.contains("ARSIPARIS", regex=False, na=False).astype(float)
    features["job_analis_admin"] = job_text.str.contains(
        r"\bANALIS\b|\bADMINISTRATOR\b|\bADMIN\b", regex=True, na=False
    ).astype(float)
    features["job_terampil"] = job_text.str.contains(r"\bTERAMPIL\b", regex=True, na=False).astype(float)
    features["job_pelaksana_umum"] = job_text.str.contains(
        r"PENGOLAH\s+DATA\s+DAN\s+INFORMASI|PENGADMINISTRASI\s+PERKANTORAN"
        r"|OPERATOR\s+LAYANAN|PENGELOLA\s+LAYANAN",
        regex=True,
        na=False,
    ).astype(float)

    is_university = lokasi.map(lambda value: any(token in value for token in UNIVERSITY_TOKENS))
    is_remote = location_text.map(
        lambda value: any(token in value for token in HIGH_BARRIER_KEYWORDS)
    ) | kota.str.startswith("KAB")
    is_java_flagship = location_text.map(
        lambda value: any(token in value for token in FLAGSHIP_KEYWORDS)
    )
    is_regional_flagship = location_text.map(
        lambda value: any(token in value for token in REGIONAL_FLAGSHIP_KEYWORDS)
    )
    is_any_flagship = is_java_flagship | is_regional_flagship
    is_central_office = (
        (kota == "PUSAT")
        | location_text.map(lambda value: any(token in value for token in CENTRAL_OFFICE_KEYWORDS))
    ) & ~is_university
    is_garuda_unit = location_text.str.contains(
        r"SMA\s+UNGGUL\s+GARUDA|SEKOLAH\s+MENENGAH\s+ATAS\s+UNGGUL\s+GARUDA",
        regex=True,
        na=False,
    )
    is_rs_unit = location_text.str.contains(
        r"\bRSGM\b|\bRSUD\b|\bRSUP\b|\bRSPTN\b"
        r"|\bRS\s+(?:UMUM|PRATAMA|PENDIDIKAN|PARU|JIWA|GERBANG|HENDRIK|MATA)\b"
        r"|\bRUMAH\s+SAKIT\s+(?:PENDIDIKAN|GIGI|UMUM|UNIVERSITAS|PARU|JIWA|MATA|BESAR)\b",
        regex=True,
        na=False,
    )

    features["tier_java_flagship"] = is_java_flagship.astype(float)
    features["tier_regional_flagship"] = (is_regional_flagship & ~is_java_flagship).astype(float)
    features["tier_high_barrier"] = (
        (is_remote | is_garuda_unit) & ~is_any_flagship
    ).astype(float)
    features["tier_central_ministry"] = (
        is_central_office & ~is_any_flagship & ~is_remote & ~is_garuda_unit
    ).astype(float)
    features["tier_regional_hub"] = (
        (~is_any_flagship & ~is_remote & ~is_central_office & ~is_garuda_unit)
        & (
            is_university
            | kota.str.startswith("KOTA")
            | kota.str.startswith("DKI")
            | location_text.map(
                lambda value: any(token in value for token in REGIONAL_HUB_KEYWORDS)
            )
        )
    ).astype(float)
    features["is_rs_unit"] = is_rs_unit.astype(float)
    features["is_garuda_unit"] = is_garuda_unit.astype(float)

    has_library_location = location_text.str.contains(
        r"\bPERPUSTAKAAN\b|\bPUSTAKA\b", regex=True, na=False
    )
    has_upt_marker = location_text.str.contains(
        r"\bUPT\b|\bUPA\b|UNIT\s+PELAKSANA\s+TEKNIS|UNIT\s+PENUNJANG\s+AKADEMIK"
        r"|PUSAT\s+PERPUSTAKAAN",
        regex=True,
        na=False,
    )
    is_upt_perpus = has_library_location & has_upt_marker
    features["is_upt_perpus"] = is_upt_perpus.astype(float)
    features["is_non_upt_perpus"] = (
        is_university & (features["job_pustakawan"] > 0) & ~is_upt_perpus
    ).astype(float)
    features["library_islam_or_multi"] = (
        (features["is_library"] > 0)
        & (qualification.str.contains(r"\bISLAM\b", regex=True, na=False) | (n_major >= 2))
    ).astype(float)
    has_d4_token = qualification.str.contains(
        r"(?<![A-Z0-9])D\s*-?\s*(?:IV|4)(?![A-Z0-9])", regex=True, na=False
    )
    has_non_d4_tier = qualification.str.contains(
        r"(?<![A-Z0-9])S-?[123](?![0-9])|(?<![A-Z0-9])D\s*-?\s*(?:III|3)(?![A-Z0-9])|SLTA|SMA|SMK",
        regex=True,
        na=False,
    )
    features["d4_only_niche"] = (
        (features["is_library"] > 0) & has_d4_token & ~has_non_d4_tier
    ).astype(float)

    raw_lokasi = frame.get("lokasi_formasi", pd.Series("", index=idx))
    raw_kota = frame.get("kota_kab_formasi", pd.Series(None, index=idx))
    raw_instansi = frame.get("instansi", pd.Series(None, index=idx))
    regions = pd.Series(
        [
            classify_location_region(loc, kt, instansi=inst)
            for loc, kt, inst in zip(raw_lokasi, raw_kota, raw_instansi)
        ],
        index=idx,
    )
    for region_name in (
        "pusat_jabodetabek",
        "jawa_bali",
        "sumatera",
        "kalimantan_sulawesi",
        "nt_maluku_papua",
    ):
        features[f"region_{region_name}"] = (regions == region_name).astype(float)

    instansi_key = frame.get("instansi", pd.Series("", index=idx)).fillna("").astype(str).str.strip()
    group_keys = instansi_key + "\x1f" + job_text + "\x1f" + regions.astype(str)
    counts_by_key = group_keys.value_counts()
    same_group_count = group_keys.map(counts_by_key).fillna(1.0).to_numpy(dtype=float)
    features["log_same_jab_reg_count"] = np.log1p(np.maximum(same_group_count - 1.0, 0.0))

    jenis = frame.get("jenis_formasi", pd.Series("", index=idx)).fillna("").astype(str).str.upper()
    features["jenis_lulusan_terbaik"] = (jenis == "LULUSAN TERBAIK").astype(float)
    features["jenis_disabilitas"] = (jenis == "PENYANDANG DISABILITAS").astype(float)
    features["jenis_papua"] = jenis.str.contains("PAPUA", regex=False).astype(float)
    features["jenis_kalimantan"] = jenis.str.contains("KALIMANTAN", regex=False).astype(float)

    supply_features = compute_supply_features(
        frame,
        quota_context=quota_context,
        supply_ref=supply_ref,
    )
    for col in supply_features.columns:
        features[col] = supply_features[col]
    return features[FEATURE_NAMES]


def _feature_ridge_penalties(
    ridge: float | dict[str, float],
    feature_names: list[str],
    feature_ridge: dict[str, float] | None,
) -> np.ndarray:
    """Resolve global/per-feature L2 penalties into one deterministic vector."""
    if isinstance(ridge, dict):
        penalties = {name: 0.0 for name in feature_names}
        for name, value in ridge.items():
            if name not in penalties:
                raise ValueError(f"ridge specified for unknown feature {name!r}")
            penalties[name] = float(value)
    else:
        if not isinstance(ridge, (int, float)) or not math.isfinite(float(ridge)):
            raise ValueError("ridge must be a finite number or feature->penalty mapping")
        penalties = {name: float(ridge) for name in feature_names}
    if feature_ridge is not None:
        for name, value in feature_ridge.items():
            if name not in penalties:
                raise ValueError(f"feature_ridge specified for unknown feature {name!r}")
            penalties[name] = float(value)
    values = np.asarray([penalties[name] for name in feature_names], dtype=float)
    if np.any(values < 0) or not np.all(np.isfinite(values)):
        raise ValueError("ridge penalties must be finite and >= 0")
    return values


def _agency_group_weights(
    groups: list[np.ndarray],
    counts: np.ndarray,
    agency_weighting: str,
) -> np.ndarray:
    """Normalized agency-level likelihood weights (mean weight = 1)."""
    normalized = str(agency_weighting).strip().lower()
    aliases = {
        "raw": "raw",
        "sqrt": "sqrt",
        "sqrt-balanced": "sqrt",
        "equal": "equal",
        "equal-agency": "equal",
    }
    if normalized not in aliases:
        raise ValueError(
            f"agency_weighting must be one of {AGENCY_WEIGHTING_OPTIONS}, got {agency_weighting!r}"
        )
    mode = aliases[normalized]
    if mode == "raw":
        return np.ones(len(groups), dtype=float)
    totals = np.asarray([float(counts[idx].sum()) for idx in groups], dtype=float)
    if mode == "sqrt":
        base = 1.0 / np.sqrt(np.clip(totals, 1e-12, None))
    else:
        base = 1.0 / np.clip(totals, 1e-12, None)
    return base / float(base.mean())


def fit_calibrated_prior(
    features: pd.DataFrame,
    participants: np.ndarray | pd.Series,
    instansi: pd.Series,
    *,
    ridge: float | dict[str, float] = 1.0,
    feature_ridge: dict[str, float] | None = None,
    agency_weighting: str = "raw",
    feature_names: list[str] | None = None,
) -> dict[str, Any]:
    """Fit ridge-penalised conditional multinomial log-linear share weights.

    The instance total enters as an implicit fixed effect in the multinomial
    likelihood, so only within-instance share variation identifies the
    coefficients. Coefficients are stored on the natural feature scale.
    ``agency_weighting`` balances raw (participant-mass), sqrt-balanced, or
    equal-agency likelihood contributions; per-feature L2 penalties can be
    supplied via a ``ridge`` mapping or ``feature_ridge`` overrides.
    """
    if isinstance(ridge, (int, float)) and ridge < 0:
        raise ValueError("ridge must be >= 0")
    if feature_names is None:
        selected_features = [name for name in FEATURE_NAMES if name in features.columns]
    else:
        selected_features = [str(name) for name in feature_names]
        missing_columns = [name for name in selected_features if name not in features.columns]
        if missing_columns:
            raise ValueError(f"features DataFrame missing columns: {missing_columns}")
    if not selected_features:
        raise ValueError("at least one feature is required")
    penalties = _feature_ridge_penalties(ridge, selected_features, feature_ridge)

    feature_matrix = features[selected_features].to_numpy(dtype=float)
    counts = np.asarray(participants, dtype=float)
    if len(feature_matrix) != len(counts):
        raise ValueError("features and participants length mismatch")
    if np.any(counts < 0) or not np.all(np.isfinite(counts)):
        raise ValueError("participants must be finite and >= 0")

    mean = feature_matrix.mean(axis=0)
    scale = feature_matrix.std(axis=0)
    scale[scale < 1e-12] = 1.0
    standardized = (feature_matrix - mean) / scale

    labels = (
        instansi.astype(str).to_numpy()
        if isinstance(instansi, pd.Series)
        else pd.Series(instansi).astype(str).to_numpy()
    )
    if len(labels) != len(counts):
        raise ValueError("instansi and participants length mismatch")
    unique_instansi = sorted(set(labels))
    groups = []
    for label in unique_instansi:
        idx = np.where(labels == label)[0]
        if len(idx) >= 2 and counts[idx].sum() > 0:
            groups.append(idx)
    if not groups:
        raise ValueError("no multi-formation instances with positive participants")
    group_weights = _agency_group_weights(groups, counts, agency_weighting)

    def objective(beta: np.ndarray) -> tuple[float, np.ndarray]:
        nll = 0.0
        gradient = np.zeros_like(beta)
        for idx, weight in zip(groups, group_weights):
            z = standardized[idx]
            y = counts[idx]
            eta = z @ beta
            eta -= eta.max()
            probabilities = np.exp(eta)
            probabilities /= probabilities.sum()
            nll -= float(weight) * float(np.dot(y, np.log(probabilities + 1e-300)))
            gradient -= float(weight) * (z.T @ (y - y.sum() * probabilities))
        nll += float(np.dot(penalties, beta * beta))
        gradient += 2.0 * penalties * beta
        return nll, gradient

    result = minimize(
        objective,
        np.zeros(feature_matrix.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 500, "ftol": 1e-10},
    )
    if not result.success:
        raise RuntimeError(f"calibration fit failed: {result.message}")
    beta_scaled = result.x
    coefficients = beta_scaled / scale
    intercept = -float(np.dot(beta_scaled, mean / scale))
    ridge_metadata: float | dict[str, float]
    if isinstance(ridge, dict):
        ridge_metadata = {str(name): float(value) for name, value in ridge.items()}
    else:
        ridge_metadata = float(ridge)
    return {
        "feature_names": list(selected_features),
        "coefficients": {
            name: float(value)
            for name, value in zip(selected_features, coefficients)
        },
        "intercept": intercept,
        "standardization": {
            "mean": {name: float(value) for name, value in zip(selected_features, mean)},
            "scale": {name: float(value) for name, value in zip(selected_features, scale)},
        },
        "ridge": ridge_metadata,
        "feature_ridge": {
            name: float(value) for name, value in zip(selected_features, penalties)
        },
        "agency_weighting": str(agency_weighting),
        "agency_weight_summary": {
            "n_agencies": int(len(groups)),
            "min_weight": float(group_weights.min()),
            "max_weight": float(group_weights.max()),
            "mean_weight": float(group_weights.mean()),
        },
        "optimizer": {
            "method": "L-BFGS-B",
            "success": bool(result.success),
            "iterations": int(result.nit),
            "objective": float(result.fun),
        },
        "n_formations": int(len(counts)),
        "n_instansi": int(len(unique_instansi)),
        "n_instansi_used": int(len(groups)),
    }


def calibrated_log_weights(features: pd.DataFrame, artifact: dict[str, Any]) -> np.ndarray:
    model = artifact["model"]
    coefficients = model["coefficients"]
    feature_names = model.get("feature_names")
    if not isinstance(feature_names, list) or not feature_names:
        feature_names = [name for name in FEATURE_NAMES if name in coefficients]
    feature_matrix = features[feature_names].to_numpy(dtype=float)
    beta = np.asarray([float(coefficients[name]) for name in feature_names], dtype=float)
    logits = feature_matrix @ beta + float(model.get("intercept", 0.0))
    logits -= np.nanmax(logits) if len(logits) else 0.0
    return np.exp(np.clip(logits, -700.0, 700.0))


def assign_share_tier(predicted_share: np.ndarray | pd.Series, share_tier_edges: list[float] | tuple[float, ...]) -> np.ndarray:
    """Assign predicted-share tier indices deterministically from ordered edges."""
    edges = np.asarray(share_tier_edges, dtype=float)
    if edges.ndim != 1 or len(edges) == 0:
        raise ValueError("share_tier_edges must be a non-empty 1D sequence")
    if np.any(~np.isfinite(edges)) or np.any(np.diff(edges) < 0):
        raise ValueError("share_tier_edges must be finite and non-decreasing")
    shares = np.asarray(predicted_share, dtype=float)
    return np.searchsorted(edges, shares, side="right")


def resolve_overdispersion_quantiles(
    overdispersion: dict[str, Any],
    predicted_share: np.ndarray | pd.Series,
) -> tuple[np.ndarray, np.ndarray]:
    """Resolve per-row ``(q_low, q_high)`` arrays with global fallback.

    New artifacts persist a ``strata`` mapping keyed by ``tier_<n>`` along with
    ``share_tier_edges``. Older artifacts without strata transparently fall back
    to their global ``q_low``/``q_high`` pair.
    """
    shares = np.asarray(predicted_share, dtype=float)
    q_low_global = float(overdispersion["q_low"])
    q_high_global = float(overdispersion["q_high"])
    q_low = np.full(len(shares), q_low_global, dtype=float)
    q_high = np.full(len(shares), q_high_global, dtype=float)
    strata = overdispersion.get("strata")
    edges = overdispersion.get("share_tier_edges")
    if not isinstance(strata, dict) or not strata or not isinstance(edges, list) or not edges:
        return q_low, q_high
    tiers = assign_share_tier(shares, edges)
    for tier in np.unique(tiers):
        stratum = strata.get(f"tier_{int(tier)}")
        if not isinstance(stratum, dict):
            continue
        stratum_low = stratum.get("q_low")
        stratum_high = stratum.get("q_high")
        if (
            not isinstance(stratum_low, (int, float))
            or not isinstance(stratum_high, (int, float))
            or not math.isfinite(float(stratum_low))
            or not math.isfinite(float(stratum_high))
            or not (0.0 < float(stratum_low) <= 1.0 <= float(stratum_high))
        ):
            continue
        mask = tiers == tier
        q_low[mask] = float(stratum_low)
        q_high[mask] = float(stratum_high)
    return q_low, q_high


def is_experimental_prior_version(version: object) -> bool:
    """Return True for any experimental dual-track allocation version (e.g. *-ext2026)."""
    text = str(version or "").strip()
    return text in (EXTERNAL_TUNED_PRIOR_VERSION, EXT2026_V4_PRIOR_VERSION) or "ext2026" in text


def _validate_gbdt_block(block: dict[str, Any], label: str) -> None:
    features = block.get("feature_names")
    if not isinstance(features, list) or not features:
        raise ValueError(f"{label} missing feature_names")
    if len(set(features)) != len(features):
        raise ValueError(f"{label} feature_names contains duplicates")
    unknown = [name for name in features if name not in FEATURE_NAMES]
    if unknown:
        raise ValueError(f"{label} has unknown features: {unknown}")
    for scalar in ("base_score", "learning_rate"):
        val = block.get(scalar)
        if not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            raise ValueError(f"{label} {scalar} must be a finite number")
    trees = block.get("trees")
    if not isinstance(trees, list) or not trees:
        raise ValueError(f"{label} missing trees")
    if not all(isinstance(tree, dict) for tree in trees):
        raise ValueError(f"{label} trees must be JSON objects")


def calibrated_weights(
    frame: pd.DataFrame,
    artifact: dict[str, Any],
    *,
    quota_context: dict[str, Any] | None = None,
) -> np.ndarray:
    """Compute unnormalized non-negative allocation weights for any supported artifact."""
    features = extract_features(frame, quota_context=quota_context)
    version = artifact.get("version")
    if version == GBDT_PRIOR_VERSION:
        weights = predict_gbdt_hurdle_weights(features, artifact)
    else:
        weights = calibrated_log_weights(features, artifact)
        if isinstance(artifact.get("hurdle_stage1"), dict):
            weights = weights * predict_hurdle_probability(features, artifact["hurdle_stage1"])
        if version == EXT2026_V4_PRIOR_VERSION:
            weights = apply_job_family_multipliers(
                frame, weights, artifact.get("job_family_calibration")
            )
    weights[~np.isfinite(weights)] = 1.0
    return np.clip(weights, 1e-12, None)


def load_prior_artifact(path: Path | str | None) -> dict[str, Any] | None:
    """Load and validate an allocation reference artifact; return None when absent."""
    if path is None:
        return None
    artifact_path = Path(path)
    if not artifact_path.exists():
        return None
    try:
        artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid allocation artifact {artifact_path}: {exc}") from exc
    if not isinstance(artifact, dict):
        raise ValueError("allocation artifact must be a JSON object")
    version = artifact.get("version")
    is_legacy_calibrated = version in LEGACY_CALIBRATED_VERSIONS
    if not is_legacy_calibrated and version not in SUPPORTED_CALIBRATED_VERSIONS:
        raise ValueError(f"unsupported allocation artifact version: {version!r}")
    model = artifact.get("model")
    if not isinstance(model, dict):
        raise ValueError("allocation artifact missing model block")
    is_gbdt = version == GBDT_PRIOR_VERSION
    coefficients = model.get("coefficients")
    if not is_gbdt and not isinstance(coefficients, dict):
        raise ValueError("allocation artifact missing model.coefficients")
    declared_features = model.get("feature_names")
    if is_legacy_calibrated:
        if not isinstance(declared_features, list) or not declared_features:
            declared_features = list(LEGACY_FEATURE_NAMES)
        required_features = [str(name) for name in declared_features]
        unknown = [name for name in required_features if name not in LEGACY_FEATURE_NAMES]
        if unknown:
            raise ValueError(f"legacy allocation artifact has unknown features: {unknown}")
    else:
        if not isinstance(declared_features, list) or not declared_features:
            raise ValueError("allocation artifact missing model.feature_names")
        required_features = [str(name) for name in declared_features]
        unknown = [name for name in required_features if name not in FEATURE_NAMES]
        if unknown:
            raise ValueError(f"allocation artifact has unknown features: {unknown}")
        if len(set(required_features)) != len(required_features):
            raise ValueError("allocation artifact feature_names contains duplicates")
    if is_gbdt:
        _validate_gbdt_block(model, "gbdt model")
        stage1 = artifact.get("hurdle_stage1")
        if not isinstance(stage1, dict):
            raise ValueError("gbdt allocation artifact missing hurdle_stage1 block")
        _validate_gbdt_block(stage1, "gbdt hurdle_stage1")
        linear_base = model.get("linear_base")
        if linear_base is not None:
            if not isinstance(linear_base, dict) or not isinstance(linear_base.get("coefficients"), dict):
                raise ValueError("gbdt model.linear_base missing coefficients")
    else:
        missing = [name for name in required_features if name not in coefficients]
        if missing:
            raise ValueError(f"allocation artifact missing coefficients: {missing}")
        for name in required_features:
            value = coefficients[name]
            if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(f"allocation coefficient {name} is not finite")
    if is_legacy_calibrated:
        # Allocation/2.2.0 artifacts predate the v3 domain features. Pad them
        # with zero coefficients so legacy artifacts stay readable with identical logits.
        for name in FEATURE_NAMES:
            if name not in coefficients:
                coefficients[name] = 0.0
    external_provenance = artifact.get("external_provenance")
    official_versions = (CALIBRATED_PRIOR_VERSION, GBDT_PRIOR_VERSION, HURDLE_PRIOR_VERSION)
    if version in official_versions and external_provenance not in (None, {}):
        raise ValueError("official allocation artifact must not carry external provenance")
    if is_experimental_prior_version(version):
        if not isinstance(external_provenance, dict):
            raise ValueError("external-tuned allocation artifact missing external_provenance")
        if external_provenance.get("source_status") != "unverified_external_submit_18dec":
            raise ValueError("external-tuned allocation artifact has invalid source_status")
        digest = external_provenance.get("source_sha256") or external_provenance.get("sha256")
        if not isinstance(digest, str) or len(digest) != 64:
            raise ValueError("external-tuned allocation artifact needs a SHA-256 digest")
    if version == EXT2026_V4_PRIOR_VERSION:
        jf_block = artifact.get("job_family_calibration")
        if not isinstance(jf_block, dict) or not isinstance(jf_block.get("multipliers"), dict):
            raise ValueError("ext2026 v4 artifact missing job_family_calibration.multipliers")
        for fam, mult in jf_block["multipliers"].items():
            if not isinstance(mult, (int, float)) or not math.isfinite(float(mult)) or float(mult) <= 0.0:
                raise ValueError(f"job_family multiplier {fam!r} must be finite and > 0")
    if not is_gbdt and (version == HURDLE_PRIOR_VERSION or isinstance(artifact.get("hurdle_stage1"), dict)):
        stage1 = artifact.get("hurdle_stage1")
        if not isinstance(stage1, dict):
            raise ValueError("hurdle allocation artifact missing hurdle_stage1 block")
        s1_features = stage1.get("feature_names")
        s1_coeffs = stage1.get("coefficients")
        if not isinstance(s1_features, list) or not s1_features:
            raise ValueError("hurdle_stage1 missing feature_names")
        if len(set(s1_features)) != len(s1_features):
            raise ValueError("hurdle_stage1 feature_names contains duplicates")
        unknown_s1 = [name for name in s1_features if name not in FEATURE_NAMES]
        if unknown_s1:
            raise ValueError(f"hurdle_stage1 has unknown features: {unknown_s1}")
        if not isinstance(s1_coeffs, dict):
            raise ValueError("hurdle_stage1 missing coefficients")
        for name in s1_features:
            value = s1_coeffs.get(name)
            if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(f"hurdle_stage1 coefficient {name} is not finite")
        intercept = stage1.get("intercept", 0.0)
        if not isinstance(intercept, (int, float)) or not math.isfinite(float(intercept)):
            raise ValueError("hurdle_stage1 intercept is not finite")
    overdispersion = artifact.get("overdispersion", {})
    if not isinstance(overdispersion, dict):
        raise ValueError("allocation artifact overdispersion must be a JSON object")
    q_low = overdispersion.get("q_low")
    q_high = overdispersion.get("q_high")
    if (
        q_low is None
        or q_high is None
        or not isinstance(q_low, (int, float))
        or not isinstance(q_high, (int, float))
        or not math.isfinite(float(q_low))
        or not math.isfinite(float(q_high))
        or not (0.0 < float(q_low) <= 1.0 <= float(q_high))
    ):
        raise ValueError("allocation artifact overdispersion must satisfy 0 < q_low <= 1 <= q_high")
    strata = overdispersion.get("strata")
    if strata is not None:
        if not isinstance(strata, dict):
            raise ValueError("allocation artifact overdispersion.strata must be a JSON object")
        edges = overdispersion.get("share_tier_edges", [])
        if not isinstance(edges, list):
            raise ValueError("allocation artifact share_tier_edges must be a list")
        if edges:
            edge_values = []
            for value in edges:
                if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                    raise ValueError("allocation artifact share_tier_edges must be finite numbers")
                edge_values.append(float(value))
            if any(right < left for left, right in zip(edge_values, edge_values[1:])):
                raise ValueError("allocation artifact share_tier_edges must be non-decreasing")
        for key, stratum in strata.items():
            if not isinstance(stratum, dict):
                raise ValueError(f"allocation artifact stratum {key!r} must be a JSON object")
            stratum_low = stratum.get("q_low")
            stratum_high = stratum.get("q_high")
            if (
                stratum_low is None
                or stratum_high is None
                or not isinstance(stratum_low, (int, float))
                or not isinstance(stratum_high, (int, float))
                or not math.isfinite(float(stratum_low))
                or not math.isfinite(float(stratum_high))
                or not (0.0 < float(stratum_low) <= 1.0 <= float(stratum_high))
            ):
                raise ValueError(
                    f"allocation artifact stratum {key!r} must satisfy 0 < q_low <= 1 <= q_high"
                )
    return artifact


def allocate_formation_group(
    frame: pd.DataFrame,
    total: float,
    *,
    prior_artifact: dict[str, Any] | None = None,
    concentration: float = 1.0,
    quota_context: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Allocate an instance total across formations with intervals.

    Returns columns ``point``, ``ci_low``, ``ci_high`` and ``prior_version`` on
    the input index. Both the calibrated equal-tailed multiplicative prior and
    the legacy hand-tuned prior conserve the instance total exactly at the
    point level.
    """
    if total < 0:
        raise ValueError("total must be >= 0")
    if prior_artifact is not None:
        weights = calibrated_weights(frame, prior_artifact, quota_context=quota_context)
        normalized = weights / weights.sum()
        overdispersion = prior_artifact["overdispersion"]
        q_low, q_high = resolve_overdispersion_quantiles(overdispersion, normalized)
        point = total * normalized
        low = np.clip(point * q_low, 0.0, point)
        high = np.minimum(total, np.maximum(point * q_high, point))
        low = np.minimum(low, point)
        high = np.maximum(high, point)
        version = str(prior_artifact.get("version", CALIBRATED_PRIOR_VERSION))
    else:
        weights = build_weights(frame)
        normalized = weights / weights.sum()
        alpha = concentration * total * normalized
        alpha_total = float(alpha.sum())
        point = total * alpha / alpha_total
        low = total * stats.beta.ppf(0.025, alpha, alpha_total - alpha)
        high = total * stats.beta.ppf(0.975, alpha, alpha_total - alpha)
        low = np.clip(np.minimum(low, point), 0.0, None)
        high = np.maximum(high, point)
        version = LEGACY_PRIOR_VERSION
    return pd.DataFrame(
        {
            "point": np.asarray(point, dtype=float),
            "ci_low": np.asarray(low, dtype=float),
            "ci_high": np.asarray(high, dtype=float),
            "prior_version": version,
        },
        index=frame.index,
    )


# Backwards-compatible alias used by existing imports/tests.
PRIOR_VERSION = LEGACY_PRIOR_VERSION
