"""Hierarchical Empirical Bayes model for SKD score prediction (ticket 03).

Pure numpy/scipy. Training uses only historical S-1/UMUM formations and
participating rows with ``tahun_skd == 2024`` (carry-over rows are retained
in the anonymized store for historical rank checks but excluded from
attendance and 2024-difficulty estimation). Censored formations
($M \\le 3k$) contribute through their pass counts and individual scores,
never through raw cutoff averages.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from cpns_measure.location import classify_location_region

from .constants import (
    PG_FLOOR,
    PG_TKP,
    PG_TIU,
    PG_TWK,
)

DEFAULT_TAU = 15.0
TRAINING_YEAR = 2024

JOB_FAMILIES = (
    "pustakawan",
    "arsiparis",
    "penelaah_kebijakan",
    "s1_sosial_admin",
    "s1_teknis_stem",
    "s1_lainnya",
)

_STEM_KEYWORDS = (
    "TEKNISI", "INSINYUR", "LABORATORIUM", "STATISTISI", "PRANATA KOMPUTER",
    "TEKNOLOGI INFORMASI", "ILMU KOMPUTER", "SISTEM INFORMASI", "TEKNIK",
    "SURVEYOR", "DOKTER", "PERAWAT", "BIDAN", "APOTEKER", "MEDIK",
    "VETERINER", "PENGUJI", "INSPEKTUR", "PEMETAAN",
    "KONSTRUKSI", "INFRASTRUKTUR", "SUMBER DAYA AIR", "JALAN DAN JEMBATAN",
    "PERUMAHAN", "BANGUNAN", "BENIH TANAMAN", "BIBIT TERNAK", "MUTU PAKAN",
    "ORGANISME PENGGANGGU", "GEOSPASIAL",
)
_SOCIAL_KEYWORDS = (
    "ANALIS KEBIJAKAN", "PERENCANA", "HUBUNGAN MASYARAKAT", "SUMBER DAYA MANUSIA",
    "KEUANGAN", "ANGGARAN", "HUKUM", "ADMINISTRASI", "PENATA LAYANAN",
    "STANDARDISASI", "KEBIJAKAN", "SOSIAL", "EKONOMI", "MANAJEMEN", "AUDITOR",
    "PENGELOLAAN", "FASILITATOR", "PERUNDANG-UNDANGAN",
)


def classify_job_family(jabatan: Any) -> str:
    """Map a historical or 2026 jabatan name to a normalized job family."""
    upper = re.sub(r"\s+", " ", str(jabatan or "")).strip().upper()
    if "PUSTAKAWAN" in upper:
        return "pustakawan"
    if "ARSIPARIS" in upper:
        return "arsiparis"
    if "PENELAAH" in upper and "KEBIJAKAN" in upper:
        return "penelaah_kebijakan"
    if any(keyword in upper for keyword in _STEM_KEYWORDS):
        return "s1_teknis_stem"
    if any(keyword in upper for keyword in _SOCIAL_KEYWORDS):
        return "s1_sosial_admin"
    return "s1_lainnya"


def qualification_tokens(qualification: Any) -> list[str]:
    """Split a qualification string into major tokens.

    Historical SKD sheets join tokens with ``/ (code)``; the 2026 SSCASN
    export uses `` ; ``. Both separators (and ``|``) are handled, and
    leading numeric codes are stripped for content checks.
    """
    text = str(qualification or "")
    parts = re.split(r"[;|]|\s*/\s*(?=\(\d+\))", text)
    tokens: list[str] = []
    for part in parts:
        token = re.sub(r"^\s*\(\d+\)\s*", "", part).strip()
        token = re.sub(r"\s+", " ", token)
        if token:
            tokens.append(token)
    return tokens


def _is_perpus_family_token(token: str) -> bool:
    upper = token.upper()
    return "PERPUSTAKAAN" in upper or "KEARSIPAN" in upper


def classify_breadth(qualification: Any) -> str:
    """Classify major-eligibility breadth from qualification tokens.

    Library-science nomenclature variants are collapsed to one canonical
    discipline under BKN nomenclature parity so multi-variant library-only
    formations remain ``eksklusif_perpus``.
    """
    tokens = qualification_tokens(qualification)
    joined = " ".join(tokens).upper()
    if not tokens or "SEMUA JURUSAN" in joined:
        return "lintas_jurusan_lebar"
    canonical = {
        "__PERPUSTAKAAN__" if "PERPUSTAKAAN" in token.upper() else token.upper()
        for token in tokens
    }
    if len(canonical) >= 9:
        return "lintas_jurusan_lebar"
    if len(canonical) <= 3 and all(_is_perpus_family_token(token) for token in tokens):
        return "eksklusif_perpus"
    return "serumpun_terbatas"


def canonical_instansi(name: Any) -> str:
    # Commas are not load-bearing in agency names (the 2024 Kemendikbudristek
    # header omits the comma before "dan" that the 2026 successor name has).
    cleaned = re.sub(r"\s+", " ", str(name or "").replace(",", " ")).strip().casefold()
    return HISTORICAL_AGENCY_ALIASES.get(cleaned, cleaned)


# Kemendikbudristek (2024 corpus) split into Kemendiktisaintek and
# Kemendikdasmen; both successors inherit the predecessor agency evidence.
# In 2021/2023 workbooks the ministry header reads "Kementerian Pendidikan dan Kebudayaan".
PREDECESSOR_AGENCY = "kementerian pendidikan kebudayaan riset dan teknologi"
HISTORICAL_AGENCY_ALIASES: dict[str, str] = {
    "kementerian pendidikan dan kebudayaan": PREDECESSOR_AGENCY,
}
SUCCESSOR_AGENCIES = {
    "kementerian pendidikan tinggi sains dan teknologi",
    "kementerian pendidikan dasar dan menengah",
}


def evidence_tier_for(instansi: str, corpus_instansi: set[str]) -> str:
    canonical = canonical_instansi(instansi)
    corpus = {canonical_instansi(name) for name in corpus_instansi}
    if "gizi" in canonical:
        return "Tier C"
    if canonical in corpus:
        return "Tier A"
    if canonical in SUCCESSOR_AGENCIES and PREDECESSOR_AGENCY in corpus:
        return "Tier A"
    return "Tier B"


def formation_level_beta_moments(
    successes: np.ndarray | pd.Series,
    totals: np.ndarray | pd.Series,
) -> tuple[float, float]:
    """Unbiased Kleinman sample-size-weighted Beta-Binomial predictive moments.

    Delegates to ``beta_prior_moments`` so formations with ``n = 1`` (where
    naive ``r(1-r)/n`` is identically zero) never induce downward bias in
    overdispersion concentration.
    """
    return beta_prior_moments(np.asarray(successes, dtype=float), np.asarray(totals, dtype=float))


def beta_prior_moments(successes: np.ndarray, totals: np.ndarray) -> tuple[float, float]:
    """Kleinman sample-size-weighted Beta(a0, b0) method-of-moments prior.

    Weighting by formation denominator prevents tiny formations (n=1..3)
    from distorting the prior mean or overdispersion estimate.
    """
    successes = np.asarray(successes, dtype=float)
    totals = np.asarray(totals, dtype=float)
    valid = totals > 0
    if valid.sum() == 0:
        return 1.0, 1.0
    s_valid = successes[valid]
    n_valid = totals[valid]
    rates = s_valid / n_valid
    total_n = float(np.sum(n_valid))
    mean_rate = float(np.clip(np.sum(s_valid) / total_n, 1e-4, 1 - 1e-4))
    k_groups = len(n_valid)
    if k_groups >= 2:
        q_stat = float(np.sum(n_valid * (rates - mean_rate) ** 2))
        denom = total_n - k_groups - float(np.sum(n_valid**2)) / total_n + 1.0
        if denom > 0:
            rho = (q_stat / (mean_rate * (1.0 - mean_rate)) - (k_groups - 1.0)) / denom
        else:
            rho = 0.0
    else:
        rho = 0.0
    if rho <= 0:
        concentration = 1_000.0
    else:
        rho = min(rho, 1.0 - 1e-4)
        concentration = (1.0 - rho) / rho
    concentration = float(np.clip(concentration, 0.5, 10_000.0))
    return mean_rate * concentration, (1 - mean_rate) * concentration


def beta_posterior(alpha0: float, beta0: float, successes: float, total: float) -> tuple[float, float]:
    return alpha0 + successes, beta0 + max(total - successes, 0.0)


def predictive_rate_parameters(
    tier: str,
    prior: tuple[float, float],
    agency_family_agg: tuple[float, float] | None,
    agency_agg: tuple[float, float] | None,
    family_agg: tuple[float, float] | None,
    *,
    within_agency_kappa: float | None = None,
) -> tuple[float, float]:
    """Formation-level predictive Beta parameters for p_hadir / p_PG.

    Tier B/C (unseen agency) uses the Kleinman cross-agency prior directly.
    Tier A (observed agency) shrinks the posterior mean using agency counts and
    sets predictive concentration from within-agency formation heterogeneity
    (never wider than the cross-agency Tier B/C prior).
    """
    if tier != "Tier A":
        return prior
    chosen = None
    for agg in (agency_family_agg, agency_agg):
        if agg is not None and agg[1] >= 30:
            chosen = agg
            break
    if chosen is None and family_agg is not None:
        chosen = family_agg
    if chosen is None:
        return prior
    successes, total = float(chosen[0]), float(chosen[1])
    if total <= 0:
        return prior
    alpha_post = float(prior[0]) + successes
    beta_post = float(prior[1]) + max(total - successes, 0.0)
    posterior_total = alpha_post + beta_post
    if posterior_total <= 0:
        return prior
    mean_rate = alpha_post / posterior_total
    cross_agency_kappa = float(prior[0] + prior[1])
    base_kappa = float(within_agency_kappa) if within_agency_kappa is not None else cross_agency_kappa
    concentration = max(base_kappa, cross_agency_kappa)
    concentration = float(np.clip(concentration, 0.5, 10_000.0))
    return float(mean_rate * concentration), float((1.0 - mean_rate) * concentration)


def estimate_region_pg_logodds_shifts(
    agency_region_pg: dict[tuple[str, str], tuple[float, float]],
) -> dict[str, float]:
    """Estimate EB-shrunk, zero-centered within-agency regional log-odds shifts for p_PG."""
    by_agency: dict[str, list[tuple[str, float, float]]] = {}
    region_hadir: dict[str, float] = {}
    for (agency, region), (pg_sum, hadir_sum) in agency_region_pg.items():
        if hadir_sum <= 0:
            continue
        by_agency.setdefault(agency, []).append((region, float(pg_sum), float(hadir_sum)))
        region_hadir[region] = region_hadir.get(region, 0.0) + float(hadir_sum)

    weighted_sum: dict[str, float] = {}
    weight_total: dict[str, float] = {}
    for entries in by_agency.values():
        if len(entries) < 2:
            continue
        agency_pg = sum(item[1] for item in entries)
        agency_hadir = sum(item[2] for item in entries)
        if agency_hadir <= 0:
            continue
        p_a = (agency_pg + 0.5) / (agency_hadir + 1.0)
        eta_a = float(np.log(p_a / (1.0 - p_a)))
        for region, pg_val, hadir_val in entries:
            p_ar = (pg_val + 0.5) / (hadir_val + 1.0)
            eta_ar = float(np.log(p_ar / (1.0 - p_ar)))
            diff = eta_ar - eta_a
            var_ar = 1.0 / (pg_val + 0.5) + 1.0 / (max(hadir_val - pg_val, 0.0) + 0.5)
            w_ar = 1.0 / var_ar
            weighted_sum[region] = weighted_sum.get(region, 0.0) + w_ar * diff
            weight_total[region] = weight_total.get(region, 0.0) + w_ar

    if len(weighted_sum) < 2:
        return {}
    raw_shifts = {region: weighted_sum[region] / weight_total[region] for region in weighted_sum}
    sampling_vars = {region: 1.0 / weight_total[region] for region in weighted_sum}
    between_var = max(
        float(np.var(list(raw_shifts.values()), ddof=1) - np.mean(list(sampling_vars.values()))),
        0.0,
    )
    if between_var <= 0.0:
        return {}
    shrunk = {
        region: float(between_var / (between_var + sampling_vars[region])) * raw_shifts[region]
        for region in raw_shifts
    }
    total_hadir = sum(region_hadir.get(region, 0.0) for region in shrunk)
    if total_hadir > 0:
        mean_shift = (
            sum(region_hadir.get(region, 0.0) * shrunk[region] for region in shrunk)
            / total_hadir
        )
    else:
        mean_shift = float(np.mean(list(shrunk.values())))
    return {region: float(value - mean_shift) for region, value in shrunk.items()}


def _apply_logodds_shift(alpha: float, beta: float, shift: float) -> tuple[float, float]:
    """Shift a Beta(alpha, beta) mean on the logit scale while preserving kappa = alpha + beta."""
    kappa = float(alpha + beta)
    if abs(shift) < 1e-12 or kappa <= 0.0:
        return float(alpha), float(beta)
    mean_rate = float(np.clip(alpha / kappa, 1e-6, 1.0 - 1e-6))
    logit_shifted = float(np.log(mean_rate / (1.0 - mean_rate)) + shift)
    p_new = float(1.0 / (1.0 + np.exp(-np.clip(logit_shifted, -20.0, 20.0))))
    return float(p_new * kappa), float((1.0 - p_new) * kappa)


def shrinkage_factor(n: int, within_var: float, between_var: float) -> float:
    """Precision weight tau^2 / (tau^2 + sigma^2/n) for a group effect."""
    if n <= 0 or between_var <= 0:
        return 0.0
    return float(between_var / (between_var + within_var / n))


def estimate_group_effects(
    groups: dict[str, np.ndarray],
) -> tuple[float, dict[str, float], float, float]:
    """Shrunk additive group effects around the pooled mean (MoM between-var)."""
    nonempty = {key: np.asarray(values, dtype=float) for key, values in groups.items() if len(values) > 0}
    if not nonempty:
        return 0.0, {}, 0.0, 0.0
    all_values = np.concatenate(list(nonempty.values()))
    global_mean = float(np.mean(all_values))
    # Pooled within-group variance.
    ss_within = 0.0
    dof_within = 0
    for values in nonempty.values():
        if len(values) > 1:
            ss_within += float(np.sum((values - np.mean(values)) ** 2))
            dof_within += len(values) - 1
    if dof_within > 0:
        within_var = ss_within / dof_within
    elif len(all_values) > 1:
        within_var = float(np.var(all_values, ddof=1))
    else:
        within_var = 0.0
    means = {key: float(np.mean(values)) for key, values in nonempty.items()}
    if len(means) >= 2:
        mean_variance = float(np.var(list(means.values()), ddof=1))
        sampling_var = float(np.mean([within_var / len(nonempty[key]) for key in nonempty]))
        between_var = max(mean_variance - sampling_var, 0.0)
    else:
        between_var = 0.0
    effects = {
        key: shrinkage_factor(len(nonempty[key]), within_var, between_var) * (means[key] - global_mean)
        for key in nonempty
    }
    return global_mean, effects, between_var, within_var


def empirical_bayes_ridge_lambda(
    gram: np.ndarray,
    xty: np.ndarray,
    yty_centered: float,
    sigma_within_sq: float,
    *,
    min_lambda: float = 1e-4,
    max_lambda: float = 1e6,
) -> float:
    """Empirical Bayes ridge penalty from marginal likelihood (closed-form eig)."""
    if sigma_within_sq <= 1e-12 or len(xty) == 0:
        return min_lambda
    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    eigenvalues = np.clip(eigenvalues, 0.0, None)
    projections_sq = (eigenvectors.T @ xty) ** 2

    def objective(log_lambda: float) -> float:
        penalty = float(np.exp(log_lambda))
        denominator = eigenvalues + penalty
        log_det = float(np.sum(np.log(denominator)) - len(eigenvalues) * np.log(penalty))
        quadratic = (yty_centered - float(np.sum(projections_sq / denominator))) / sigma_within_sq
        return log_det + quadratic

    result = minimize_scalar(
        objective,
        bounds=(np.log(min_lambda), np.log(max_lambda)),
        method="bounded",
        options={"xatol": 1e-3},
    )
    if not result.success:
        return min_lambda
    return float(np.exp(result.x))


def fit_joint_score_from_sufficient(
    *,
    gram: np.ndarray,
    xty: np.ndarray,
    yty_centered: float,
    global_mean: float,
    weight_by_category: np.ndarray,
    category_blocks: dict[str, list[str]],
    sigma_within: float,
    penalty_lambda: float | None = None,
) -> dict[str, Any]:
    """Solve centered joint ridge score model and decompose additive effects."""
    total_columns = int(len(weight_by_category))
    active = np.where(weight_by_category > 0)[0]
    if len(active) == 0:
        return {
            "effects": {name: {} for name in category_blocks},
            "sigma_inst": 0.0,
            "ridge_lambda": 0.0,
            "mu0": float(global_mean),
        }
    sub_gram = gram[np.ix_(active, active)]
    sub_xty = xty[active]
    sigma_within_sq = float(sigma_within) ** 2
    if penalty_lambda is None:
        penalty_lambda = empirical_bayes_ridge_lambda(
            sub_gram, sub_xty, yty_centered, sigma_within_sq
        )
    beta_full = np.zeros(total_columns, dtype=float)
    beta_full[active] = np.linalg.solve(
        sub_gram + float(penalty_lambda) * np.eye(len(active)), sub_xty
    )

    effects: dict[str, dict[str, float]] = {name: {} for name in category_blocks}
    offset = 0
    inst_weights_sq = []
    for factor, categories in category_blocks.items():
        block_size = len(categories)
        indices = np.arange(offset, offset + block_size)
        weights = weight_by_category[indices]
        total_weight = float(weights.sum())
        if total_weight > 0:
            normalized = weights / total_weight
            block_beta = beta_full[indices]
            block_offset = float(np.dot(normalized, block_beta))
            for local_idx, category in enumerate(categories):
                if weights[local_idx] > 0:
                    effects[factor][str(category)] = float(block_beta[local_idx] - block_offset)
            if factor == "instansi":
                centered = np.where(weights > 0, block_beta - block_offset, 0.0)
                inst_weights_sq.append(float(np.dot(normalized, centered**2)))
        offset += block_size

    sigma_inst = float(np.sqrt(max(inst_weights_sq[0], 0.0))) if inst_weights_sq else 0.0
    return {
        "effects": effects,
        "sigma_inst": sigma_inst,
        "ridge_lambda": float(penalty_lambda),
        "mu0": float(global_mean),
    }


@dataclass
class EbModel:
    tau_year: float = DEFAULT_TAU
    corpus_instansi: set[str] = field(default_factory=set)
    mu0: float = 0.0
    instansi_effects: dict[str, float] = field(default_factory=dict)
    job_effects: dict[str, float] = field(default_factory=dict)
    breadth_effects: dict[str, float] = field(default_factory=dict)
    region_effects: dict[str, float] = field(default_factory=dict)
    pg_region_logodds_shifts: dict[str, float] = field(default_factory=dict)
    sigma_inst: float = 0.0
    tau_formation: float = 0.0
    sigma_by_family: dict[str, float] = field(default_factory=dict)
    global_sigma: float = 0.0
    sigma_within: float = 0.0
    score_ridge_lambda: float = 0.0
    skew_alpha: float = 0.0
    hadir_prior_global: tuple[float, float] = (1.0, 1.0)
    pg_prior_global: tuple[float, float] = (1.0, 1.0)
    hadir_prior_by_family: dict[str, tuple[float, float]] = field(default_factory=dict)
    pg_prior_by_family: dict[str, tuple[float, float]] = field(default_factory=dict)
    hadir_prior_unseen_by_family: dict[str, tuple[float, float]] = field(default_factory=dict)
    pg_prior_unseen_by_family: dict[str, tuple[float, float]] = field(default_factory=dict)
    hadir_prior_unseen_global: tuple[float, float] = (1.0, 1.0)
    pg_prior_unseen_global: tuple[float, float] = (1.0, 1.0)
    hadir_agg_by_family: dict[str, tuple[float, float]] = field(default_factory=dict)
    pg_agg_by_family: dict[str, tuple[float, float]] = field(default_factory=dict)
    hadir_agg_by_agency_family: dict[tuple[str, str], tuple[float, float]] = field(default_factory=dict)
    pg_agg_by_agency_family: dict[tuple[str, str], tuple[float, float]] = field(default_factory=dict)
    hadir_agg_by_agency: dict[str, tuple[float, float]] = field(default_factory=dict)
    pg_agg_by_agency: dict[str, tuple[float, float]] = field(default_factory=dict)
    hadir_within_kappa_by_agency: dict[str, float] = field(default_factory=dict)
    pg_within_kappa_by_agency: dict[str, float] = field(default_factory=dict)
    training_counts: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        return {
            "tau_year": self.tau_year,
            "mu0": self.mu0,
            "sigma_inst": self.sigma_inst,
            "tau_formation": self.tau_formation,
            "global_sigma": self.global_sigma,
            "sigma_within": self.sigma_within,
            "score_ridge_lambda": self.score_ridge_lambda,
            "skew_alpha": self.skew_alpha,
            "instansi_effects": self.instansi_effects,
            "job_effects": self.job_effects,
            "breadth_effects": self.breadth_effects,
            "region_effects": self.region_effects,
            "pg_region_logodds_shifts": self.pg_region_logodds_shifts,
            "sigma_by_family": self.sigma_by_family,
            "training_counts": self.training_counts,
        }


def _is_s1_umum(frame: pd.DataFrame) -> pd.Series:
    jenis = frame["jenis_formasi"].astype(str).str.strip().str.upper()
    jenjang = frame["jenjang_pendidikan"].astype(str).str.upper()
    return (jenis == "UMUM") & jenjang.str.contains("S-1", regex=False)


def aggregate_hygiene(
    formations: pd.DataFrame,
    participants: pd.DataFrame,
    *,
    training_year: int = TRAINING_YEAR,
) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict[str, Any]]:
    """Per-formation fresh-year-only aggregates for S-1/UMUM training formations.

    Carry-over rows (tahun_skd != training_year) are counted (retained) but
    excluded from every rate and from the conditional PG score distribution.
    """
    train = formations.loc[_is_s1_umum(formations)].copy()
    if "exam_year" in train.columns:
        train = train[train["exam_year"] == training_year]
    train["job_family"] = train["jabatan_formasi"].map(classify_job_family)
    train["breadth"] = train["pendidikan_syarat"].map(classify_breadth)
    loc_col = train["lokasi_formasi"] if "lokasi_formasi" in train.columns else pd.Series("", index=train.index)
    kota_col = train["kota_kab_formasi"] if "kota_kab_formasi" in train.columns else pd.Series(None, index=train.index)
    train["location_region"] = [
        classify_location_region(loc, kota, instansi=inst)
        for loc, kota, inst in zip(loc_col, kota_col, train["instansi"])
    ]

    scoped = participants[participants["formation_key"].isin(set(train["formation_key"]))].copy()
    is_2024 = pd.to_numeric(scoped["tahun_skd"], errors="coerce") == training_year
    keterangan = scoped["keterangan"].fillna("").astype(str).str.strip().str.upper()
    hadir = (keterangan != "TH") & is_2024
    no_keterangan = keterangan == ""
    if no_keterangan.any():
        hadir = hadir | (no_keterangan & is_2024 & scoped["total"].notna())
    scores_present = scoped[["twk", "tiu", "tkp", "total"]].notna().all(axis=1)
    is_pg = (
        is_2024
        & keterangan.ne("TH")
        & scores_present
        & (scoped["twk"] >= PG_TWK)
        & (scoped["tiu"] >= PG_TIU)
        & (scoped["tkp"] >= PG_TKP)
        & (scoped["total"] >= PG_FLOOR)
    )
    scoped = scoped.assign(_is_2024=is_2024, _hadir=hadir, _is_pg=is_pg)

    grouped = scoped.groupby("formation_key", sort=False).agg(
        n_peserta_2024=("_is_2024", "sum"),
        n_hadir_2024=("_hadir", "sum"),
        n_pg_2024=("_is_pg", "sum"),
        n_non2024=("_is_2024", lambda values: int((~values).sum())),
    )
    per_formation = train.merge(grouped, on="formation_key", how="left")
    for column in ("n_peserta_2024", "n_hadir_2024", "n_pg_2024", "n_non2024"):
        per_formation[column] = per_formation[column].fillna(0).astype(int)
    per_formation["censored_hist"] = per_formation["n_pg_2024"] <= 3 * per_formation["kuota_formasi"]

    pg_scores: dict[str, np.ndarray] = {}
    pg_rows = scoped.loc[scoped["_is_pg"], ["formation_key", "total"]]
    for key, group in pg_rows.groupby("formation_key", sort=False):
        pg_scores[str(key)] = group["total"].to_numpy(dtype=float)

    audit = {
        "n_formasi_train": int(len(train)),
        "n_participants_in_scope": int(len(scoped)),
        "n_excluded_tahun_non2024": int((~is_2024).sum()),
        "n_pg_scores_2024": int(len(pg_rows)),
        "n_formasi_censored_hist": int(per_formation["censored_hist"].sum()),
    }
    return per_formation, pg_scores, audit


def fit_from_aggregates(
    per_formation: pd.DataFrame,
    pg_scores: dict[str, np.ndarray],
    audit: dict[str, Any],
    *,
    tau_year: float = DEFAULT_TAU,
    estimate_skew: bool = False,
) -> EbModel:
    """Fit priors/effects from pre-aggregated hygiene frames (used by backtest refits)."""
    model = EbModel(tau_year=float(tau_year), training_counts=audit)
    model.corpus_instansi = {canonical_instansi(name) for name in per_formation["instansi"].unique()}

    # Beta priors: global + per job family (family needs >= 3 formations).
    model.hadir_prior_global = beta_prior_moments(
        per_formation["n_hadir_2024"].to_numpy(), per_formation["n_peserta_2024"].to_numpy()
    )
    model.pg_prior_global = beta_prior_moments(
        per_formation["n_pg_2024"].to_numpy(), per_formation["n_hadir_2024"].to_numpy()
    )
    for family, group in per_formation.groupby("job_family", sort=False):
        if len(group) >= 3:
            model.hadir_prior_by_family[str(family)] = beta_prior_moments(
                group["n_hadir_2024"].to_numpy(), group["n_peserta_2024"].to_numpy()
            )
            model.pg_prior_by_family[str(family)] = beta_prior_moments(
                group["n_pg_2024"].to_numpy(), group["n_hadir_2024"].to_numpy()
            )
        model.hadir_prior_unseen_by_family[str(family)] = formation_level_beta_moments(
            group["n_hadir_2024"].to_numpy(), group["n_peserta_2024"].to_numpy()
        )
        model.pg_prior_unseen_by_family[str(family)] = formation_level_beta_moments(
            group["n_pg_2024"].to_numpy(), group["n_hadir_2024"].to_numpy()
        )
        model.hadir_agg_by_family[str(family)] = (
            float(group["n_hadir_2024"].sum()),
            float(group["n_peserta_2024"].sum()),
        )
        model.pg_agg_by_family[str(family)] = (
            float(group["n_pg_2024"].sum()),
            float(group["n_hadir_2024"].sum()),
        )
    model.hadir_prior_unseen_global = formation_level_beta_moments(
        per_formation["n_hadir_2024"].to_numpy(), per_formation["n_peserta_2024"].to_numpy()
    )
    model.pg_prior_unseen_global = formation_level_beta_moments(
        per_formation["n_pg_2024"].to_numpy(), per_formation["n_hadir_2024"].to_numpy()
    )

    # Agency-level aggregates (recalibration ticket 06): pass-rate
    # heterogeneity across agencies is large, so Tier A targets borrow
    # their own agency's counts while unseen agencies stay on the prior.
    agency_canonical = per_formation["instansi"].map(canonical_instansi)
    if "location_region" in per_formation.columns:
        region_series = per_formation["location_region"].astype(str)
    else:
        loc_col = per_formation.get("lokasi_formasi", pd.Series("", index=per_formation.index))
        kota_col = per_formation.get("kota_kab_formasi", pd.Series(None, index=per_formation.index))
        region_series = pd.Series(
            [
                classify_location_region(loc, kota, instansi=inst)
                for loc, kota, inst in zip(loc_col, kota_col, per_formation["instansi"])
            ],
            index=per_formation.index,
        )
    agency_region_pg: dict[tuple[str, str], tuple[float, float]] = {}
    for (agency, region), group in per_formation.groupby([agency_canonical, region_series], sort=False):
        agency_region_pg[(str(agency), str(region))] = (
            float(group["n_pg_2024"].sum()),
            float(group["n_hadir_2024"].sum()),
        )
    model.pg_region_logodds_shifts = estimate_region_pg_logodds_shifts(agency_region_pg)
    for (agency, family), group in per_formation.groupby([agency_canonical, per_formation["job_family"]], sort=False):
        key = (str(agency), str(family))
        model.hadir_agg_by_agency_family[key] = (
            float(group["n_hadir_2024"].sum()),
            float(group["n_peserta_2024"].sum()),
        )
        model.pg_agg_by_agency_family[key] = (
            float(group["n_pg_2024"].sum()),
            float(group["n_hadir_2024"].sum()),
        )
    for agency, group in per_formation.groupby(agency_canonical, sort=False):
        agency_key = str(agency)
        model.hadir_agg_by_agency[agency_key] = (
            float(group["n_hadir_2024"].sum()),
            float(group["n_peserta_2024"].sum()),
        )
        model.pg_agg_by_agency[agency_key] = (
            float(group["n_pg_2024"].sum()),
            float(group["n_hadir_2024"].sum()),
        )
        if len(group) >= 2:
            hadir_a_w, hadir_b_w = beta_prior_moments(
                group["n_hadir_2024"].to_numpy(), group["n_peserta_2024"].to_numpy()
            )
            pg_a_w, pg_b_w = beta_prior_moments(
                group["n_pg_2024"].to_numpy(), group["n_hadir_2024"].to_numpy()
            )
            model.hadir_within_kappa_by_agency[agency_key] = float(hadir_a_w + hadir_b_w)
            model.pg_within_kappa_by_agency[agency_key] = float(pg_a_w + pg_b_w)

    # Additive score effects (joint centered ridge EB over individual PG
    # scores). Censored formations contribute individual PG scores here,
    # never a raw formation cutoff.
    all_scores = np.concatenate(list(pg_scores.values())) if pg_scores else np.array([], dtype=float)
    n_rows = len(per_formation)
    score_n = np.zeros(n_rows, dtype=float)
    score_sum = np.zeros(n_rows, dtype=float)
    score_sumsq = np.zeros(n_rows, dtype=float)
    keys = per_formation["formation_key"].astype(str).to_numpy()
    for idx, key in enumerate(keys):
        values = pg_scores.get(key)
        if values is None or len(values) == 0:
            continue
        arr = np.asarray(values, dtype=float)
        score_n[idx] = float(len(arr))
        score_sum[idx] = float(arr.sum())
        score_sumsq[idx] = float(np.dot(arr, arr))

    positive = score_n > 0
    if positive.any():
        within_ss = float(
            np.sum(
                score_sumsq[positive]
                - np.square(score_sum[positive]) / score_n[positive]
            )
        )
        within_dof = int(np.sum(score_n[positive] - 1.0))
        if within_dof > 0:
            sigma_within = float(np.sqrt(max(within_ss / within_dof, 0.0)))
        else:
            sigma_within = float(np.std(all_scores, ddof=1)) if len(all_scores) > 1 else 0.0
        if sigma_within <= 0.0 and len(all_scores) > 1:
            sigma_within = float(np.std(all_scores, ddof=1))

        agency_labels = per_formation["instansi"].map(canonical_instansi).astype(str).to_numpy()
        job_labels = per_formation["job_family"].astype(str).to_numpy()
        breadth_labels = per_formation["breadth"].astype(str).to_numpy()
        region_labels = region_series.astype(str).to_numpy()
        score_idx = np.where(positive)[0]
        agency_categories = sorted(set(agency_labels[score_idx].tolist()))
        job_categories = sorted(set(job_labels[score_idx].tolist()))
        breadth_categories = sorted(set(breadth_labels[score_idx].tolist()))
        region_categories = sorted(set(region_labels[score_idx].tolist()))
        agency_lookup = {value: i for i, value in enumerate(agency_categories)}
        job_lookup = {value: i for i, value in enumerate(job_categories)}
        breadth_lookup = {value: i for i, value in enumerate(breadth_categories)}
        region_lookup = {value: i for i, value in enumerate(region_categories)}
        n_agency = len(agency_categories)
        n_job = len(job_categories)
        n_breadth = len(breadth_categories)
        n_region = len(region_categories)
        total_columns = n_agency + n_job + n_breadth + n_region
        design = np.zeros((len(score_idx), total_columns), dtype=float)
        row_selector = np.arange(len(score_idx))
        design[row_selector, [agency_lookup[agency_labels[i]] for i in score_idx]] = 1.0
        design[row_selector, [n_agency + job_lookup[job_labels[i]] for i in score_idx]] = 1.0
        design[
            row_selector,
            [n_agency + n_job + breadth_lookup[breadth_labels[i]] for i in score_idx],
        ] = 1.0
        design[
            row_selector,
            [n_agency + n_job + n_breadth + region_lookup[region_labels[i]] for i in score_idx],
        ] = 1.0
        n_sel = score_n[score_idx]
        s_sel = score_sum[score_idx]
        sq_sel = score_sumsq[score_idx]
        total_n = float(n_sel.sum())
        total_sum = float(s_sel.sum())
        total_sq = float(sq_sel.sum())
        global_mean = total_sum / total_n if total_n > 0 else 0.0
        weight_by_category = design.T @ n_sel
        mean_indicator = weight_by_category / total_n if total_n > 0 else np.zeros(total_columns)
        gram = (
            design.T @ (design * n_sel[:, None])
            - total_n * np.outer(mean_indicator, mean_indicator)
        )
        xty = design.T @ s_sel - mean_indicator * total_sum
        yty_centered = max(total_sq - total_sum * total_sum / total_n, 0.0) if total_n > 0 else 0.0
        joint = fit_joint_score_from_sufficient(
            gram=gram,
            xty=xty,
            yty_centered=yty_centered,
            global_mean=global_mean,
            weight_by_category=weight_by_category,
            category_blocks={
                "instansi": agency_categories,
                "job_family": job_categories,
                "breadth": breadth_categories,
                "location_region": region_categories,
            },
            sigma_within=sigma_within,
        )
        effects = joint["effects"]
        model.mu0 = float(joint["mu0"])
        model.instansi_effects = effects["instansi"]
        model.job_effects = effects["job_family"]
        model.breadth_effects = effects["breadth"]
        model.region_effects = effects["location_region"]
        model.sigma_inst = float(joint["sigma_inst"])
        model.score_ridge_lambda = float(joint["ridge_lambda"])
        model.sigma_within = sigma_within
        model.global_sigma = sigma_within
        model.sigma_by_family = {family: sigma_within for family in job_categories}

        # Residual between-formation variance around the joint additive fit
        # (formations with >=3 PG scores; MoM corrected for sampling noise).
        residuals: list[float] = []
        sampling_vars: list[float] = []
        for idx in score_idx:
            n_scores = float(score_n[idx])
            if n_scores < 3:
                continue
            predicted = (
                model.mu0
                + model.instansi_effects.get(str(agency_labels[idx]), 0.0)
                + model.job_effects.get(str(job_labels[idx]), 0.0)
                + model.breadth_effects.get(str(breadth_labels[idx]), 0.0)
                + model.region_effects.get(str(region_labels[idx]), 0.0)
            )
            residuals.append(float(score_sum[idx] / n_scores - predicted))
            sampling_vars.append(float(sigma_within**2 / n_scores))
        if len(residuals) >= 3:
            between = float(np.var(residuals, ddof=1) - np.mean(sampling_vars))
            model.tau_formation = float(np.sqrt(between)) if between > 0 else 0.0
    else:
        model.mu0 = 0.0
        model.instansi_effects = {}
        model.job_effects = {}
        model.breadth_effects = {}
        model.region_effects = {}
        model.sigma_inst = 0.0
        model.sigma_within = 0.0
        model.global_sigma = 0.0
        model.sigma_by_family = {}
        model.score_ridge_lambda = 0.0

    if estimate_skew and len(all_scores) > 100:
        from scipy import stats as _stats

        model.skew_alpha = float(_stats.skewnorm.fit(all_scores)[0])
    return model


def fit_eb_model(
    formations: pd.DataFrame,
    participants: pd.DataFrame,
    *,
    tau_year: float = DEFAULT_TAU,
    training_year: int = TRAINING_YEAR,
) -> EbModel:
    """Fit Beta-Binomial priors and shrunk additive score effects from raw frames."""
    per_formation, pg_scores, audit = aggregate_hygiene(
        formations, participants, training_year=training_year
    )
    return fit_from_aggregates(per_formation, pg_scores, audit, tau_year=tau_year, estimate_skew=True)


def resolve_agency_candidates(instansi: Any) -> list[str]:
    """Canonical agency name plus predecessor alias for split successor ministries."""
    canonical = canonical_instansi(instansi)
    if canonical in SUCCESSOR_AGENCIES:
        return [canonical, PREDECESSOR_AGENCY]
    return [canonical]


def target_parameter_row(
    model: EbModel,
    *,
    target_uuid: str,
    instansi: str,
    jabatan: str,
    nama_pendidikan: str,
    lokasi_formasi: Any = "",
    kota_kab_formasi: Any = None,
) -> dict[str, Any]:
    """Compute per-target EB parameters for a single target formation."""
    family = classify_job_family(jabatan)
    breadth = classify_breadth(nama_pendidikan)
    region = classify_location_region(lokasi_formasi, kota_kab_formasi, instansi=instansi)
    tier = evidence_tier_for(str(instansi), model.corpus_instansi)
    agency_candidates = resolve_agency_candidates(instansi)
    agency_effect = next(
        (model.instansi_effects[key] for key in agency_candidates if key in model.instansi_effects),
        0.0,
    )
    mu = (
        model.mu0
        + agency_effect
        + model.job_effects.get(family, 0.0)
        + model.breadth_effects.get(breadth, 0.0)
        + model.region_effects.get(region, 0.0)
    )

    def _resolve_family_agg(agg: dict) -> tuple[float, float] | None:
        for key in agency_candidates:
            if (key, family) in agg:
                return agg[(key, family)]
        return None

    def _resolve_agency_agg(agg: dict) -> tuple[float, float] | None:
        for key in agency_candidates:
            if key in agg:
                return agg[key]
        return None

    def _resolve_within_kappa(kappas: dict[str, float]) -> float | None:
        for key in agency_candidates:
            if key in kappas:
                return kappas[key]
        return None

    if tier == "Tier A":
        hadir_prior = model.hadir_prior_by_family.get(family, model.hadir_prior_global)
        pg_prior = model.pg_prior_by_family.get(family, model.pg_prior_global)
    else:
        hadir_prior = (
            model.hadir_prior_unseen_by_family.get(family, model.hadir_prior_unseen_global)
            if model.hadir_prior_unseen_by_family
            else model.hadir_prior_by_family.get(family, model.hadir_prior_global)
        )
        pg_prior = (
            model.pg_prior_unseen_by_family.get(family, model.pg_prior_unseen_global)
            if model.pg_prior_unseen_by_family
            else model.pg_prior_by_family.get(family, model.pg_prior_global)
        )
    hadir_a, hadir_b = predictive_rate_parameters(
        tier,
        hadir_prior,
        _resolve_family_agg(model.hadir_agg_by_agency_family),
        _resolve_agency_agg(model.hadir_agg_by_agency),
        model.hadir_agg_by_family.get(family),
        within_agency_kappa=_resolve_within_kappa(model.hadir_within_kappa_by_agency),
    )
    pg_a, pg_b = predictive_rate_parameters(
        tier,
        pg_prior,
        _resolve_family_agg(model.pg_agg_by_agency_family),
        _resolve_agency_agg(model.pg_agg_by_agency),
        model.pg_agg_by_family.get(family),
        within_agency_kappa=_resolve_within_kappa(model.pg_within_kappa_by_agency),
    )
    pg_a, pg_b = _apply_logodds_shift(
        pg_a, pg_b, model.pg_region_logodds_shifts.get(region, 0.0)
    )
    return {
        "target_uuid": str(target_uuid),
        "job_family": family,
        "breadth": breadth,
        "location_region": region,
        "evidence_tier": tier,
        "mu": float(mu),
        "sigma": float(model.sigma_by_family.get(family, model.global_sigma)),
        "sigma_inst_extra": float(model.sigma_inst if tier != "Tier A" else 0.0),
        "tau_formation": float(model.tau_formation),
        "hadir_alpha": float(hadir_a),
        "hadir_beta": float(hadir_b),
        "pg_alpha": float(pg_a),
        "pg_beta": float(pg_b),
        "tau_year": float(model.tau_year),
    }


def target_parameters(model: EbModel, targets: pd.DataFrame) -> pd.DataFrame:
    """Per-target EB parameters (mu, sigma, tier, Beta posterior params)."""
    rows = [
        target_parameter_row(
            model,
            target_uuid=str(target.target_uuid),
            instansi=str(target.instansi),
            jabatan=str(target.jabatan),
            nama_pendidikan=str(target.nama_pendidikan),
            lokasi_formasi=getattr(target, "lokasi_formasi", ""),
            kota_kab_formasi=getattr(target, "kota_kab_formasi", None),
        )
        for target in targets.itertuples(index=False)
    ]
    return pd.DataFrame(rows)


def load_training_frames(
    skd_db: Path, *, periode: int | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not skd_db.exists():
        raise ValueError(f"SKD historical database not found: {skd_db}; run cpns_skd.ingest first")
    connection = duckdb.connect(str(skd_db), read_only=True)
    try:
        formations = connection.execute(
            """
            SELECT f.file_sha256, s.file_name, f.formasi_id, f.kode_instansi, f.instansi, f.jabatan_formasi,
                   f.lokasi_formasi, f.kota_kab_formasi,
                   f.jenis_formasi, f.jenjang_pendidikan, f.pendidikan_syarat, f.kuota_formasi
            FROM skd_hist_formasi f JOIN skd_source_file s USING (file_sha256)
            """
        ).df()
        participants = connection.execute(
            """
            SELECT p.file_sha256, s.file_name, p.formasi_id, p.tahun_skd, p.twk, p.tiu, p.tkp, p.total, p.keterangan
            FROM skd_hist_peserta_anon p JOIN skd_source_file s USING (file_sha256)
            """
        ).df()
    finally:
        connection.close()
    for frame in (formations, participants):
        frame["formation_key"] = frame["file_sha256"].astype(str).str[:12] + "|" + frame["formasi_id"].astype(str)
        years = frame["file_name"].astype(str).str.extract(r"((?:20)\d\d)")[0]
        frame["exam_year"] = pd.to_numeric(years, errors="coerce")
    if periode is not None:
        formations = formations[formations["exam_year"] == int(periode)].copy()
        participants = participants[participants["exam_year"] == int(periode)].copy()
    return formations, participants


def render_eda_markdown(per_formation: pd.DataFrame, pg_scores: dict[str, np.ndarray], audit: dict[str, Any]) -> str:
    def score_stats(keys: list[str]) -> tuple[int, float, float]:
        values = [pg_scores[key] for key in keys if key in pg_scores and len(pg_scores[key]) > 0]
        if not values:
            return 0, float("nan"), float("nan")
        joined = np.concatenate(values)
        return len(joined), float(np.mean(joined)), float(np.median(joined))

    def table(group_column: str, title: str) -> list[str]:
        lines = [f"## {title}", ""]
        lines.append(
            "| Strata | Formasi | Peserta 2024 | p_hadir | p_PG (punya hadir) | Skor PG n | Mean | Median | Censored |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for name, group in per_formation.groupby(group_column, sort=True):
            n_scores, mean_score, median_score = score_stats(list(group["formation_key"]))
            peserta = int(group["n_peserta_2024"].sum())
            hadir = int(group["n_hadir_2024"].sum())
            pg = int(group["n_pg_2024"].sum())
            lines.append(
                f"| {name} | {len(group)} | {peserta} | {hadir / peserta if peserta else float('nan'):.3f} "
                f"| {pg / hadir if hadir else float('nan'):.3f} | {n_scores} | {mean_score:.1f} | {median_score:.1f} "
                f"| {int(group['censored_hist'].sum())} |"
            )
        lines.append("")
        return lines

    lines = [
        "# SKD — EDA Audit Strata (Tiket 03)",
        "",
        "Korpus latih: formasi S-1 UMUM 2024. Semua rate/skor memakai baris "
        "`tahun_skd == 2024` saja; baris carry-over ditahan di store anon "
        "untuk cek ranking historis dan dikeluarkan dari estimasi.",
        "",
        f"- Formasi latih: {audit['n_formasi_train']}",
        f"- Peserta anon dalam scope: {audit['n_participants_in_scope']}",
        f"- Dikecualikan (`tahun_skd != 2024`): {audit['n_excluded_tahun_non2024']}",
        f"- Skor PG 2024 terpakai: {audit['n_pg_scores_2024']}",
        f"- Formasi censored historis ($M_{{2024}} \\le 3k$): {audit['n_formasi_censored_hist']}",
        "",
    ]
    lines += table("job_family", "Per job family")
    lines += table("breadth", "Per eligibility breadth")
    lines += table("instansi", "Per instansi donor")
    return "\n".join(lines)
