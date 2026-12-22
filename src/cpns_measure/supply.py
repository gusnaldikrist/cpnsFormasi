"""Deterministic, zero-leakage supply-side features for allocation.

Computes:
1. Cross-agency discipline seat scarcity purely from public quotas
   (``jumlah`` / ``kuota_formasi`` / ``kuota``) with zero applicant leakage.
2. Province-level higher-education graduate supply density from a curated
   PDDikti/BPS public reference artifact.
3. Local discipline supply count (public S-1/D-IV library programs in the
   target province) and home-program indicator (whether the target PTN hosts
   an active matching home study program).

Library-science nomenclature variants are collapsed to one canonical
discipline key (``"__PERPUSTAKAAN__"``) under BKN parity so naming
variants never duplicate supply or scarcity.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import REPO_ROOT

DEFAULT_SUPPLY_REFERENCE = REPO_ROOT / "docs" / "measurement" / "reference" / "pddikti_supply_2024.json"
CANONICAL_LIBRARY_KEY = "__PERPUSTAKAAN__"

_PROVINCE_ALIASES: tuple[tuple[str, str], ...] = (
    ("PAPUA BARAT DAYA", "PAPUA BARAT DAYA"),
    ("PAPUA PEGUNUNGAN", "PAPUA PEGUNUNGAN"),
    ("PAPUA SELATAN", "PAPUA SELATAN"),
    ("PAPUA TENGAH", "PAPUA TENGAH"),
    ("PAPUA BARAT", "PAPUA BARAT"),
    ("PAPUA", "PAPUA"),
    ("KEPULAUAN BANGKA BELITUNG", "KEPULAUAN BANGKA BELITUNG"),
    ("BANGKA BELITUNG", "KEPULAUAN BANGKA BELITUNG"),
    ("BELITUNG", "KEPULAUAN BANGKA BELITUNG"),
    ("KEPULAUAN RIAU", "KEPULAUAN RIAU"),
    ("BATAM", "KEPULAUAN RIAU"),
    ("TANJUNGPINANG", "KEPULAUAN RIAU"),
    ("MALUKU UTARA", "MALUKU UTARA"),
    ("TERNATE", "MALUKU UTARA"),
    ("MALUKU", "MALUKU"),
    ("AMBON", "MALUKU"),
    ("NUSA TENGGARA TIMUR", "NUSA TENGGARA TIMUR"),
    ("TIMOR TENGAH", "NUSA TENGGARA TIMUR"),
    ("KUPANG", "NUSA TENGGARA TIMUR"),
    ("NUSA TENGGARA BARAT", "NUSA TENGGARA BARAT"),
    ("MATARAM", "NUSA TENGGARA BARAT"),
    ("KALIMANTAN UTARA", "KALIMANTAN UTARA"),
    ("BULUNGAN", "KALIMANTAN UTARA"),
    ("TARAKAN", "KALIMANTAN UTARA"),
    ("KALIMANTAN TIMUR", "KALIMANTAN TIMUR"),
    ("SAMARINDA", "KALIMANTAN TIMUR"),
    ("BALIKPAPAN", "KALIMANTAN TIMUR"),
    ("KALIMANTAN SELATAN", "KALIMANTAN SELATAN"),
    ("BANJARMASIN", "KALIMANTAN SELATAN"),
    ("BANJARBARU", "KALIMANTAN SELATAN"),
    ("KALIMANTAN TENGAH", "KALIMANTAN TENGAH"),
    ("PALANGKA RAYA", "KALIMANTAN TENGAH"),
    ("PALANGKARAYA", "KALIMANTAN TENGAH"),
    ("KALIMANTAN BARAT", "KALIMANTAN BARAT"),
    ("MEMPAWAH", "KALIMANTAN BARAT"),
    ("PONTIANAK", "KALIMANTAN BARAT"),
    ("SULAWESI TENGGARA", "SULAWESI TENGGARA"),
    ("KONAWE", "SULAWESI TENGGARA"),
    ("KENDARI", "SULAWESI TENGGARA"),
    ("SULAWESI SELATAN", "SULAWESI SELATAN"),
    ("MAKASSAR", "SULAWESI SELATAN"),
    ("SULAWESI TENGAH", "SULAWESI TENGAH"),
    ("PALU", "SULAWESI TENGAH"),
    ("SULAWESI UTARA", "SULAWESI UTARA"),
    ("MANADO", "SULAWESI UTARA"),
    ("SULAWESI BARAT", "SULAWESI BARAT"),
    ("GORONTALO", "GORONTALO"),
    ("SUMATERA UTARA", "SUMATERA UTARA"),
    ("MEDAN", "SUMATERA UTARA"),
    ("SUMATERA BARAT", "SUMATERA BARAT"),
    ("PADANG", "SUMATERA BARAT"),
    ("PAYAKUMBUH", "SUMATERA BARAT"),
    ("SUMATERA SELATAN", "SUMATERA SELATAN"),
    ("PALEMBANG", "SUMATERA SELATAN"),
    ("ACEH", "ACEH"),
    ("BANDA ACEH", "ACEH"),
    ("RIAU", "RIAU"),
    ("PEKANBARU", "RIAU"),
    ("JAMBI", "JAMBI"),
    ("BENGKULU", "BENGKULU"),
    ("REJANG LEBONG", "BENGKULU"),
    ("LAMPUNG", "LAMPUNG"),
    ("BANDAR LAMPUNG", "LAMPUNG"),
    ("DKI JAKARTA", "DKI JAKARTA"),
    ("JAKARTA", "DKI JAKARTA"),
    ("BANTEN", "BANTEN"),
    ("TANGERANG", "BANTEN"),
    ("SERANG", "BANTEN"),
    ("DI YOGYAKARTA", "DI YOGYAKARTA"),
    ("D.I. YOGYAKARTA", "DI YOGYAKARTA"),
    ("YOGYAKARTA", "DI YOGYAKARTA"),
    ("SLEMAN", "DI YOGYAKARTA"),
    ("JAWA BARAT", "JAWA BARAT"),
    ("BANDUNG", "JAWA BARAT"),
    ("BOGOR", "JAWA BARAT"),
    ("DEPOK", "JAWA BARAT"),
    ("BEKASI", "JAWA BARAT"),
    ("SUMEDANG", "JAWA BARAT"),
    ("SUBANG", "JAWA BARAT"),
    ("CIAMIS", "JAWA BARAT"),
    ("CIREBON", "JAWA BARAT"),
    ("GARUT", "JAWA BARAT"),
    ("KARAWANG", "JAWA BARAT"),
    ("CIMAHI", "JAWA BARAT"),
    ("JAWA TENGAH", "JAWA TENGAH"),
    ("SEMARANG", "JAWA TENGAH"),
    ("SURAKARTA", "JAWA TENGAH"),
    ("SOLO", "JAWA TENGAH"),
    ("MAGELANG", "JAWA TENGAH"),
    ("PURWOKERTO", "JAWA TENGAH"),
    ("KEBUMEN", "JAWA TENGAH"),
    ("BREBES", "JAWA TENGAH"),
    ("PEKALONGAN", "JAWA TENGAH"),
    ("DEMAK", "JAWA TENGAH"),
    ("SUKOHARJO", "JAWA TENGAH"),
    ("BOYOLALI", "JAWA TENGAH"),
    ("JAWA TIMUR", "JAWA TIMUR"),
    ("SURABAYA", "JAWA TIMUR"),
    ("MALANG", "JAWA TIMUR"),
    ("MAGETAN", "JAWA TIMUR"),
    ("JEMBER", "JAWA TIMUR"),
    ("GRESIK", "JAWA TIMUR"),
    ("BOJONEGORO", "JAWA TIMUR"),
    ("BANYUWANGI", "JAWA TIMUR"),
    ("LUMAJANG", "JAWA TIMUR"),
    ("BALI", "BALI"),
    ("DENPASAR", "BALI"),
)

_DEGREE_PREFIX_RE = re.compile(
    r"^\s*(?:SLTA|SMA|SMK|SPESIALIS|SUBSPESIALIS|PROFESI|S-?[123]|D\s*-?\s*(?:I{1,3}|IV|[1234]))\s+",
    re.IGNORECASE,
)


def _norm_upper(value: object) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip().upper()


def split_qualification_tokens(value: str) -> list[str]:
    """Split 2024 coded or 2026 delimited qualification strings into clean tokens."""
    coded = re.findall(r"\(\d+\)[^|;]*", value)
    if coded:
        out: list[str] = []
        for match in coded:
            for chunk in re.split(r"\s*/?\s*(?=\(\d+\))", match):
                cleaned = re.sub(r"^\s*\(\d+\)\s*", "", chunk).strip()
                cleaned = re.sub(r"\s+", " ", cleaned)
                if cleaned:
                    out.append(cleaned)
        return out
    parts = [part.strip() for part in re.split(r"[|;]", value) if part.strip()]
    if len(parts) <= 1 and "/" in value:
        parts = [part.strip() for part in value.split("/") if part.strip()]
    return [re.sub(r"\s+", " ", part) for part in parts if part]


def canonical_discipline_keys(qualification_text: object) -> list[str]:
    """Return deduplicated canonical discipline keys for a qualification string.

    Under BKN nomenclature parity, every token containing ``PERPUSTAKAAN``
    collapses to ``"__PERPUSTAKAAN__"`` while non-library tokens strip degree
    prefixes. Multi-discipline formations keep all their distinct disciplines
    so generalist roles never dump 100% of their quota into library science.
    """
    raw = _norm_upper(qualification_text)
    if not raw:
        return ["__UNKNOWN__"]
    tokens = split_qualification_tokens(raw) or [raw]
    keys: list[str] = []
    seen: set[str] = set()
    for token in tokens:
        upper = _norm_upper(token)
        if not upper:
            continue
        if "PERPUSTAKAAN" in upper:
            key = CANONICAL_LIBRARY_KEY
        else:
            key = _DEGREE_PREFIX_RE.sub("", upper).strip() or upper
        if key not in seen:
            seen.add(key)
            keys.append(key)
    return keys or ["__UNKNOWN__"]


def canonical_discipline_key(qualification_text: object) -> str:
    """Map qualification text to its primary canonical discipline key.

    Pure-library formations (all tokens collapse to library science) return
    ``"__PERPUSTAKAAN__"``; multi-discipline formations return their first
    canonical discipline key.
    """
    keys = canonical_discipline_keys(qualification_text)
    if len(keys) == 1 and keys[0] == CANONICAL_LIBRARY_KEY:
        return CANONICAL_LIBRARY_KEY
    return keys[0]


def _quota_values(frame: pd.DataFrame) -> np.ndarray:
    for col in ("jumlah", "kuota_formasi", "kuota"):
        if col in frame.columns:
            return pd.to_numeric(frame[col], errors="coerce").fillna(0.0).clip(lower=0.0).to_numpy(dtype=float)
    raise ValueError("supply feature computation requires a quota column (jumlah/kuota_formasi/kuota)")


def _qualification_series(frame: pd.DataFrame) -> pd.Series:
    idx = frame.index
    qual = pd.Series("", index=idx, dtype="object")
    for col in ("pendidikan_syarat", "nama_pendidikan"):
        if col in frame.columns:
            vals = frame[col].fillna("").astype(str)
            qual = qual.where(qual.str.strip() != "", vals)
    return qual


def build_cross_agency_quota_table(frame: pd.DataFrame) -> dict[str, Any]:
    """Compute public-quota totals per canonical discipline (zero leakage).

    Distributes multi-discipline formation quotas fractionally across their
    distinct canonical disciplines so broad generalist roles do not inflate
    niche discipline seat counts. Never reads participant/applicant columns.
    """
    qual = _qualification_series(frame)
    quotas = _quota_values(frame)
    key_lists = qual.map(canonical_discipline_keys).tolist()
    by_discipline: dict[str, float] = {}
    for keys, quota in zip(key_lists, quotas):
        if quota > 0.0 and keys:
            share = float(quota) / float(len(keys))
            for key in keys:
                by_discipline[key] = by_discipline.get(key, 0.0) + share
    total = float(sum(by_discipline.values()))
    return {
        "total_quota": total,
        "by_discipline": by_discipline,
    }


def _validate_supply_reference(payload: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("PDDikti supply reference must be a JSON object")
    prov = payload.get("provenance")
    if not isinstance(prov, dict) or not prov.get("source_url"):
        raise ValueError("PDDikti supply reference missing provenance block or source_url")
    for key in (
        "province_supply_density_index",
        "provincial_library_prodi_count",
        "library_home_prodi_ptn",
        "ptn_province_map",
    ):
        if key not in payload:
            raise ValueError(f"PDDikti supply reference missing required key {key!r}")
    density_values = [float(v) for v in payload["province_supply_density_index"].values()]
    if density_values and abs(float(np.median(density_values))) > 1e-6:
        raise ValueError("province_supply_density_index must be centered at median 0.0")
    derived_counts: dict[str, int] = {}
    for item in payload["library_home_prodi_ptn"]:
        province = _norm_upper(item.get("province"))
        if province:
            derived_counts[province] = derived_counts.get(province, 0) + 1
    declared_counts = {
        _norm_upper(k): int(v)
        for k, v in payload["provincial_library_prodi_count"].items()
        if int(v) > 0
    }
    if derived_counts != declared_counts:
        raise ValueError(
            "provincial_library_prodi_count does not match library_home_prodi_ptn tally"
        )
    return payload


@lru_cache(maxsize=4)
def _load_default_reference_cached(path_str: str) -> dict[str, Any] | None:
    path = Path(path_str)
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return _validate_supply_reference(data)


def load_pddikti_supply_reference(path: Path | str | None = None) -> dict[str, Any] | None:
    """Load and validate the curated PDDikti supply reference JSON."""
    target = DEFAULT_SUPPLY_REFERENCE if path is None else Path(path)
    if path is None:
        return _load_default_reference_cached(str(target))
    if not target.exists():
        return None
    data = json.loads(target.read_text(encoding="utf-8"))
    return _validate_supply_reference(data)


def infer_province(
    lokasi: object,
    kota: object = None,
    instansi: object = None,
    supply_ref: dict[str, Any] | None = None,
) -> str | None:
    """Deterministically resolve an Indonesian province name from location text."""
    loc_text = _norm_upper(lokasi)
    kota_text = _norm_upper(kota)
    inst_text = _norm_upper(instansi)
    combined = f"{loc_text} {kota_text}".strip()

    if supply_ref is not None:
        ptn_map: dict[str, str] = supply_ref.get("ptn_province_map", {})
        for ptn_name, province in ptn_map.items():
            if ptn_name in loc_text:
                return province

    for alias, province in _PROVINCE_ALIASES:
        if re.search(rf"(?<![A-Z0-9]){re.escape(alias)}(?![A-Z0-9])", combined):
            return province

    if inst_text:
        for alias, province in _PROVINCE_ALIASES:
            if re.search(rf"(?<![A-Z0-9]){re.escape(alias)}(?![A-Z0-9])", inst_text):
                return province
    return None


def _home_prodi_names(supply_ref: dict[str, Any] | None) -> tuple[str, ...]:
    if supply_ref is None:
        return ()
    entries = supply_ref.get("library_home_prodi_ptn", [])
    return tuple(_norm_upper(item["name"]) for item in entries if isinstance(item, dict) and item.get("name"))


def compute_supply_features(
    frame: pd.DataFrame,
    *,
    quota_context: dict[str, Any] | None = None,
    supply_ref: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Compute the 4 deterministic, zero-leakage supply-side features.

    Columns returned:
    - ``discipline_seat_scarcity``: ``log(total_quota / discipline_quota)``
      computed purely from public quotas (higher = scarcer seats nationally).
    - ``province_supply_density``: curated PDDikti/BPS log-relative student
      supply index for the placement province (``0.0`` fallback when unknown).
    - ``local_library_supply``: ``log1p(n_public_library_prodi_in_province)``
      for library-science formations, ``0.0`` otherwise.
    - ``has_home_discipline_prodi``: ``1.0`` when a library-science formation
      is placed at a verified PTN hosting an active S-1/D-IV library science
      program, ``0.0`` otherwise.
    """
    idx = frame.index
    ref = load_pddikti_supply_reference() if supply_ref is None else supply_ref
    context = build_cross_agency_quota_table(frame) if quota_context is None else quota_context

    total_quota = float(context.get("total_quota", 0.0))
    by_discipline: dict[str, float] = context.get("by_discipline", {})

    qual = _qualification_series(frame)
    disc_key_lists = qual.map(canonical_discipline_keys).tolist()
    is_library_pure = [
        len(keys) == 1 and keys[0] == CANONICAL_LIBRARY_KEY for keys in disc_key_lists
    ]

    scarcity_vals = np.zeros(len(frame), dtype=float)
    if total_quota > 0.0:
        for i, keys in enumerate(disc_key_lists):
            accessible_quota = sum(float(by_discipline.get(k, 0.0)) for k in keys)
            if accessible_quota > 0.0:
                ratio = max(1.0, min(1e6, total_quota / accessible_quota))
                scarcity_vals[i] = float(np.log(ratio))

    lokasi = frame.get("lokasi_formasi", pd.Series("", index=idx)).fillna("").astype(str)
    kota = frame.get("kota_kab_formasi", pd.Series("", index=idx)).fillna("").astype(str)
    instansi = frame.get("instansi", pd.Series("", index=idx)).fillna("").astype(str)

    density_map: dict[str, float] = ref.get("province_supply_density_index", {}) if ref else {}
    lib_prodi_map: dict[str, int] = ref.get("provincial_library_prodi_count", {}) if ref else {}
    home_names = _home_prodi_names(ref)

    density_vals = np.zeros(len(frame), dtype=float)
    local_lib_vals = np.zeros(len(frame), dtype=float)
    home_vals = np.zeros(len(frame), dtype=float)

    for i, (loc, kt, inst, lib_flag) in enumerate(zip(lokasi, kota, instansi, is_library_pure)):
        prov = infer_province(loc, kt, inst, ref)
        if prov is not None:
            density_vals[i] = float(density_map.get(prov, 0.0))
            if lib_flag:
                local_lib_vals[i] = float(np.log1p(max(0, int(lib_prodi_map.get(prov, 0)))))
        if lib_flag and home_names:
            loc_up = _norm_upper(loc)
            if any(name in loc_up for name in home_names):
                home_vals[i] = 1.0

    return pd.DataFrame(
        {
            "discipline_seat_scarcity": scarcity_vals,
            "province_supply_density": density_vals,
            "local_library_supply": local_lib_vals,
            "has_home_discipline_prodi": home_vals,
        },
        index=idx,
    )
