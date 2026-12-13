"""Hierarchical Empirical Bayes model for SKD score prediction (ticket 03).

Pure numpy/scipy. Training uses only historical S-1/UMUM formations and
participating rows with ``tahun_skd == 2024`` (carry-over rows are retained
in the anonymized store for historical rank checks but excluded from
attendance and 2024-difficulty estimation). Censored formations
($M \\le 3k$) contribute through their pass counts and individual scores,
never through raw cutoff averages.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from .constants import (
    DEFAULT_PREDICTIONS_2026,
    DEFAULT_SKD_DB,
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
    """Classify major-eligibility breadth from qualification tokens."""
    tokens = qualification_tokens(qualification)
    joined = " ".join(tokens).upper()
    if not tokens or "SEMUA JURUSAN" in joined or len(tokens) >= 9:
        return "lintas_jurusan_lebar"
    if len(tokens) <= 3 and all(_is_perpus_family_token(token) for token in tokens):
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


@dataclass
class EbModel:
    tau_year: float = DEFAULT_TAU
    corpus_instansi: set[str] = field(default_factory=set)
    mu0: float = 0.0
    instansi_effects: dict[str, float] = field(default_factory=dict)
    job_effects: dict[str, float] = field(default_factory=dict)
    breadth_effects: dict[str, float] = field(default_factory=dict)
    sigma_inst: float = 0.0
    tau_formation: float = 0.0
    sigma_by_family: dict[str, float] = field(default_factory=dict)
    global_sigma: float = 0.0
    skew_alpha: float = 0.0
    hadir_prior_global: tuple[float, float] = (1.0, 1.0)
    pg_prior_global: tuple[float, float] = (1.0, 1.0)
    hadir_prior_by_family: dict[str, tuple[float, float]] = field(default_factory=dict)
    pg_prior_by_family: dict[str, tuple[float, float]] = field(default_factory=dict)
    hadir_agg_by_family: dict[str, tuple[float, float]] = field(default_factory=dict)
    pg_agg_by_family: dict[str, tuple[float, float]] = field(default_factory=dict)
    hadir_agg_by_agency_family: dict[tuple[str, str], tuple[float, float]] = field(default_factory=dict)
    pg_agg_by_agency_family: dict[tuple[str, str], tuple[float, float]] = field(default_factory=dict)
    hadir_agg_by_agency: dict[str, tuple[float, float]] = field(default_factory=dict)
    pg_agg_by_agency: dict[str, tuple[float, float]] = field(default_factory=dict)
    training_counts: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        return {
            "tau_year": self.tau_year,
            "mu0": self.mu0,
            "sigma_inst": self.sigma_inst,
            "tau_formation": self.tau_formation,
            "global_sigma": self.global_sigma,
            "skew_alpha": self.skew_alpha,
            "instansi_effects": self.instansi_effects,
            "job_effects": self.job_effects,
            "breadth_effects": self.breadth_effects,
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
        model.hadir_agg_by_family[str(family)] = (
            float(group["n_hadir_2024"].sum()),
            float(group["n_peserta_2024"].sum()),
        )
        model.pg_agg_by_family[str(family)] = (
            float(group["n_pg_2024"].sum()),
            float(group["n_hadir_2024"].sum()),
        )

    # Agency-level aggregates (recalibration ticket 06): pass-rate
    # heterogeneity across agencies is large, so Tier A targets borrow
    # their own agency's counts while unseen agencies stay on the prior.
    agency_canonical = per_formation["instansi"].map(canonical_instansi)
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
        model.hadir_agg_by_agency[str(agency)] = (
            float(group["n_hadir_2024"].sum()),
            float(group["n_peserta_2024"].sum()),
        )
        model.pg_agg_by_agency[str(agency)] = (
            float(group["n_pg_2024"].sum()),
            float(group["n_hadir_2024"].sum()),
        )

    # Additive score effects. Censored formations contribute individual
    # PG scores here (pg_scores), never a raw formation cutoff.
    def scores_for(mask_by_key: pd.Series) -> dict[str, np.ndarray]:
        grouped: dict[str, list[np.ndarray]] = {}
        key_to_group = mask_by_key.to_dict()
        for key, values in pg_scores.items():
            group_name = key_to_group.get(key)
            if group_name is not None:
                grouped.setdefault(str(group_name), []).append(values)
        return {name: np.concatenate(parts) for name, parts in grouped.items()}

    by_job = scores_for(per_formation.set_index("formation_key")["job_family"])
    by_instansi = scores_for(per_formation.set_index("formation_key")["instansi"].map(canonical_instansi))
    by_breadth = scores_for(per_formation.set_index("formation_key")["breadth"])

    mu_job, job_effects, _, _ = estimate_group_effects(by_job)
    _, breadth_effects, _, _ = estimate_group_effects(by_breadth)
    _, instansi_effects_raw, between_instansi, _ = estimate_group_effects(by_instansi)
    # Job-family deviations are estimated around the global mean; agency
    # and breadth effects are added on top of the same global mean.
    all_scores = np.concatenate(list(pg_scores.values())) if pg_scores else np.array([], dtype=float)
    model.mu0 = mu_job if len(all_scores) else 0.0
    model.job_effects = job_effects
    model.breadth_effects = breadth_effects
    # Re-center agency effects on the global mean (estimate_group_effects
    # already centers on its own pooled mean, identical to the global mean).
    model.instansi_effects = instansi_effects_raw
    model.sigma_inst = float(np.sqrt(between_instansi))
    model.global_sigma = float(np.std(all_scores, ddof=1)) if len(all_scores) > 1 else 0.0
    model.sigma_by_family = {
        family: float(np.std(values, ddof=1)) if len(values) > 1 else model.global_sigma
        for family, values in by_job.items()
    }
    # Residual between-formation variance around the additive prediction
    # (formations with >=3 PG scores; MoM corrected for sampling noise).
    residuals: list[float] = []
    sampling_vars: list[float] = []
    for formation in per_formation.itertuples(index=False):
        record = formation._asdict()
        scores = pg_scores.get(str(record["formation_key"]))
        if scores is None or len(scores) < 3:
            continue
        predicted = (
            model.mu0
            + model.instansi_effects.get(canonical_instansi(record["instansi"]), 0.0)
            + model.job_effects.get(str(record["job_family"]), 0.0)
            + model.breadth_effects.get(str(record["breadth"]), 0.0)
        )
        residuals.append(float(np.mean(scores) - predicted))
        sampling_vars.append(float(model.global_sigma**2 / len(scores)))
    if len(residuals) >= 3:
        between = float(np.var(residuals, ddof=1) - np.mean(sampling_vars))
        model.tau_formation = float(np.sqrt(between)) if between > 0 else 0.0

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


def target_parameters(model: EbModel, targets: pd.DataFrame) -> pd.DataFrame:
    """Per-target EB parameters (mu, sigma, tier, Beta posterior params)."""
    rows: list[dict[str, Any]] = []
    for target in targets.itertuples(index=False):
        record = target._asdict()
        family = classify_job_family(record["jabatan"])
        breadth = classify_breadth(record["nama_pendidikan"])
        tier = evidence_tier_for(str(record["instansi"]), model.corpus_instansi)
        agency_candidates = [canonical_instansi(record["instansi"])]
        if agency_candidates[0] in SUCCESSOR_AGENCIES:
            agency_candidates.append(PREDECESSOR_AGENCY)
        agency_effect = next(
            (model.instansi_effects[key] for key in agency_candidates if key in model.instansi_effects),
            0.0,
        )
        mu = (
            model.mu0
            + agency_effect
            + model.job_effects.get(family, 0.0)
            + model.breadth_effects.get(breadth, 0.0)
        )
        # Tier A (agency observed): posterior from agency counts when the
        # agency stratum is large enough, else agency-wide, else family.
        # Tier B/C (agency unseen): the family/global prior itself is the
        # predictive distribution -- a tight family-aggregate posterior
        # would hide agency heterogeneity (backtest ticket 04 finding).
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

        def predictive_params(
            prior: tuple[float, float],
            agency_family_agg: tuple[float, float] | None,
            agency_agg: tuple[float, float] | None,
            family_agg: tuple[float, float] | None,
        ) -> tuple[float, float]:
            if tier == "Tier A":
                for agg in (agency_family_agg, agency_agg):
                    if agg is not None and agg[1] >= 30:
                        return beta_posterior(*prior, *agg)
                if family_agg is not None:
                    return beta_posterior(*prior, *family_agg)
            return prior

        hadir_a, hadir_b = predictive_params(
            model.hadir_prior_by_family.get(family, model.hadir_prior_global),
            _resolve_family_agg(model.hadir_agg_by_agency_family),
            _resolve_agency_agg(model.hadir_agg_by_agency),
            model.hadir_agg_by_family.get(family),
        )
        pg_a, pg_b = predictive_params(
            model.pg_prior_by_family.get(family, model.pg_prior_global),
            _resolve_family_agg(model.pg_agg_by_agency_family),
            _resolve_agency_agg(model.pg_agg_by_agency),
            model.pg_agg_by_family.get(family),
        )
        rows.append(
            {
                "target_uuid": str(record["target_uuid"]),
                "job_family": family,
                "breadth": breadth,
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
        )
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
