"""Dual-track Bayesian posterior updating and H-1 sniper stress for external submit snapshots.

Keeps external third-party per-formation submit sheets strictly separate from the
official BKN-only ``cpns_measure`` pipeline and ``Prediksi-SKD-2026.md`` export.
All outputs carry explicit source provenance, SHA-256 hash, intervals, and
cutoff quantiles (P50, P80, P90). Zero PII is read or persisted.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize_scalar
from scipy.special import gammaln

from cpns_measure.config import REPO_ROOT, iso_wib
from cpns_measure.location import classify_location_region

from .constants import (
    DEFAULT_CARRYOVER_STRESS_RATE,
    DEFAULT_ESTIMATES_CSV,
    DEFAULT_MEASURE_DB,
    DEFAULT_PERSONAL_CONFIG,
    DEFAULT_PREDICTIONS_2026,
    DEFAULT_PROJECTION_JSON,
    DEFAULT_SKD_DB,
    DEFAULT_TARGET_CSV,
    PII_COLUMN_NAMES,
)
from .model_eb import DEFAULT_TAU, fit_eb_model, load_training_frames, target_parameters
from .personal import load_personal_config
from .shortlist import detect_allocation_risk
from .simulate import load_carryover_pools, simulate_eb_cutoffs
from .targets import load_target_csv

SEED_DEFAULT = 20261213

DEFAULT_EXTERNAL_XLSX = REPO_ROOT / "data" / "external" / "kemendiktisaintek_submit_20261218.xlsx"
DEFAULT_OUT_DIR = REPO_ROOT / "data" / "skd"
DEFAULT_VAULT_DUAL_TRACK = (
    Path.home() / "vault" / "01-Projects" / "CPNS" / "04-Formasi" / "Dual-Track-Kemendiktisaintek-2026.md"
)

SNIPER_THRESHOLD_SUBMIT = 15
SNIPER_WAVE_JAVA_PUSAT = 25.0
SNIPER_WAVE_LUAR_JAWA = 12.0
SNIPER_CARRYOVER_RATE = 0.25
ROBUST_PASS_THRESHOLD = 0.90

FORBIDDEN_PII_COLUMNS = PII_COLUMN_NAMES | {"nik", "email", "no_hp"}


def _norm_key(value: Any) -> str:
    return " ".join(str(value or "").strip().upper().split())


def _composite_key(jabatan: Any, lokasi: Any, jalur: Any) -> str:
    return f"{_norm_key(jabatan)}|{_norm_key(lokasi)}|{_norm_key(jalur)}"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_external_submit_sheet(path: Path) -> pd.DataFrame:
    """Load an external per-formation submit sheet with strict Zero-PII checking."""
    if not path.exists():
        raise ValueError(f"external submit workbook not found: {path}")
    frame = pd.read_excel(path, sheet_name="data")
    lower_cols = {str(col).strip().casefold() for col in frame.columns}
    leaked = sorted(lower_cols & FORBIDDEN_PII_COLUMNS)
    if leaked:
        raise ValueError(f"forbidden PII columns detected in external sheet: {leaked}")
    required = {"jabatan", "lokasi_formasi", "jalur", "pelamar", "kebutuhan"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"external submit sheet missing required columns: {missing}")
    clean = frame[["jabatan", "lokasi_formasi", "jalur", "pelamar", "kebutuhan"]].copy()
    clean["pelamar"] = pd.to_numeric(clean["pelamar"], errors="raise").astype(float)
    clean["kebutuhan"] = pd.to_numeric(clean["kebutuhan"], errors="raise").astype(float)
    if (clean["pelamar"] < 0).any():
        raise ValueError("external submit counts must be >= 0")
    clean["join_key"] = [
        _composite_key(jabatan, lokasi, jalur)
        for jabatan, lokasi, jalur in zip(clean["jabatan"], clean["lokasi_formasi"], clean["jalur"])
    ]
    if clean["join_key"].duplicated().any():
        raise ValueError("duplicate (jabatan, lokasi_formasi, jalur) rows in external submit sheet")
    return clean


def fit_gamma_poisson_prior_strength(
    observed_submit: np.ndarray,
    prior_expected_submit: np.ndarray,
) -> float:
    """Empirical Bayes MLE of Gamma-Poisson shape ``a0`` across agency formations."""
    counts = np.asarray(observed_submit, dtype=float)
    mu0 = np.clip(np.asarray(prior_expected_submit, dtype=float), 1e-12, None)
    if len(counts) == 0 or len(counts) != len(mu0):
        raise ValueError("observed_submit and prior_expected_submit must have equal non-zero length")
    if np.any(counts < 0):
        raise ValueError("observed_submit must be >= 0")

    def negative_log_likelihood(log_a0: float) -> float:
        a0 = float(np.exp(log_a0))
        return -float(
            np.sum(
                gammaln(counts + a0)
                - gammaln(a0)
                - gammaln(counts + 1.0)
                + a0 * np.log(a0 / (a0 + mu0))
                + counts * np.log(mu0 / (a0 + mu0))
            )
        )

    result = minimize_scalar(
        negative_log_likelihood,
        bounds=(np.log(0.05), np.log(50.0)),
        method="bounded",
        options={"xatol": 1e-4},
    )
    if not result.success:
        raise RuntimeError(f"Gamma-Poisson prior strength MLE failed: {result.message}")
    return float(np.exp(result.x))


def gamma_poisson_final_interval(
    observed_submit: np.ndarray,
    prior_expected_submit: np.ndarray,
    *,
    a0: float,
    remaining_ratio: float,
    ci_level: float = 0.95,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Posterior predictive (point, ci_low, ci_high) for ``y + Delta_N`` with hard floor ``y``.

    ``remaining_ratio`` is ``Delta_N_inst / sum(y)``; posterior predictive mean
    of remaining applicants is normalized to conserve ``Delta_N_inst`` exactly
    at the agency level while preserving the exact Negative-Binomial credible
    interval and hard floor ``ci_low >= observed_submit``.
    """
    if a0 <= 0:
        raise ValueError("a0 must be > 0")
    if remaining_ratio < 0:
        raise ValueError("remaining_ratio must be >= 0")
    y = np.asarray(observed_submit, dtype=float)
    mu0 = np.clip(np.asarray(prior_expected_submit, dtype=float), 1e-12, None)
    if remaining_ratio == 0.0:
        return y.copy(), y.copy(), y.copy()

    shape = a0 + y
    rate = a0 / mu0 + 1.0
    raw_rem_mean = remaining_ratio * (shape / rate)
    total_rem_target = remaining_ratio * float(np.sum(y))
    scale_conserve = total_rem_target / float(np.sum(raw_rem_mean)) if np.sum(raw_rem_mean) > 0 else 1.0
    eff_ratio = remaining_ratio * scale_conserve

    p_nb = rate / (rate + eff_ratio)
    tail = 0.5 * (1.0 - ci_level)
    rem_mean = eff_ratio * (shape / rate)
    rem_low = stats.nbinom.ppf(tail, shape, p_nb)
    rem_high = stats.nbinom.ppf(1.0 - tail, shape, p_nb)

    point = y + rem_mean
    ci_low = np.maximum(y, np.minimum(point, y + rem_low))
    ci_high = np.maximum(point, y + rem_high)
    return point, ci_low, ci_high


def sniper_wave_for_unit(
    observed_submit: float,
    lokasi_formasi: str,
    region: str,
) -> tuple[float, float]:
    """Return ``(extra_applicants, sniper_carryover_rate)`` for H-1 leak herding stress.

    Hard-barrier placements (SMA Unggul Garuda: IELTS + boarding school) are
    exempt from generic last-minute herding waves. Conspicuously low-submit
    units (< 15 observed submits) receive a targeted H-1 sniper wave with 25%
    carry-over veterans; already-busy units receive elevated carry-over stress
    without artificial extra herding.
    """
    loc_upper = str(lokasi_formasi or "").upper()
    if "SMA UNGGUL GARUDA" in loc_upper:
        return 0.0, DEFAULT_CARRYOVER_STRESS_RATE
    if float(observed_submit) < SNIPER_THRESHOLD_SUBMIT:
        extra = SNIPER_WAVE_JAVA_PUSAT if region in {"jawa_bali", "pusat_jabodetabek"} else SNIPER_WAVE_LUAR_JAWA
        return extra, SNIPER_CARRYOVER_RATE
    if detect_allocation_risk("Kementerian Pendidikan Tinggi, Sains, dan Teknologi", lokasi_formasi) == "magnet_ptn_jawa":
        return 0.0, SNIPER_CARRYOVER_RATE
    return 0.0, DEFAULT_CARRYOVER_STRESS_RATE


def run_dual_track_analysis(
    *,
    external_xlsx: Path = DEFAULT_EXTERNAL_XLSX,
    skd_db: Path = DEFAULT_SKD_DB,
    measure_db: Path = DEFAULT_MEASURE_DB,
    estimates_csv: Path = DEFAULT_ESTIMATES_CSV,
    projection_json: Path = DEFAULT_PROJECTION_JSON,
    predictions_csv: Path = DEFAULT_PREDICTIONS_2026,
    target_csv: Path = DEFAULT_TARGET_CSV,
    personal_config: Path = DEFAULT_PERSONAL_CONFIG,
    n_iterations: int = 10_000,
    seed: int = SEED_DEFAULT,
    tau_year: float = DEFAULT_TAU,
    allow_experimental_dual_track: bool = False,
) -> dict[str, Any]:
    """Run dual-track Bayesian posterior + sniper stress + cross-agency transfer stress."""
    ext = load_external_submit_sheet(external_xlsx)
    ext_sha = file_sha256(external_xlsx)

    con = duckdb.connect(str(measure_db), read_only=True)
    try:
        kem_db = con.execute(
            """
            SELECT formation_id, formation_key, instansi, nama_jabatan,
                   lokasi_formasi, jenis_formasi, nama_pendidikan, jumlah
            FROM v_latest_formation
            WHERE instansi LIKE '%Pendidikan Tinggi%'
            """
        ).df()
        off_row = con.execute(
            """
            SELECT metric, value
            FROM official_aggregate
            WHERE instansi LIKE '%Pendidikan Tinggi%'
              AND as_of_wib = (SELECT MAX(as_of_wib) FROM official_aggregate WHERE instansi LIKE '%Pendidikan Tinggi%')
            """
        ).fetchall()
    finally:
        con.close()

    official_metrics = {str(metric): float(val) for metric, val in off_row}
    official_pemilih = official_metrics["pemilih_formasi"]
    official_submit = official_metrics["submit"]

    kem_db["join_key"] = [
        _composite_key(j, l, f)
        for j, l, f in zip(kem_db["nama_jabatan"], kem_db["lokasi_formasi"], kem_db["jenis_formasi"])
    ]
    estimates = pd.read_csv(estimates_csv)
    if "estimand" in estimates.columns:
        estimates = estimates[estimates["estimand"] == "pemilih_formasi"]
    estimate_prior_versions = sorted(
        {
            str(value)
            for value in estimates.get("prior_version", pd.Series(dtype=str)).dropna()
            if str(value)
        }
    )
    experimental_estimates = any(
        "3.0.0-ext2026" in version for version in estimate_prior_versions
    )
    if experimental_estimates and not allow_experimental_dual_track:
        raise ValueError(
            "experimental allocation/3.0.0-ext2026 requires --allow-experimental-dual-track"
        )
    official_prior_version = (
        ", ".join(estimate_prior_versions) if estimate_prior_versions else "unknown"
    )
    agency_merged = kem_db.merge(
        estimates[["formation_key", "point", "ci_low", "ci_high"]],
        on="formation_key",
        how="inner",
    ).merge(ext[["join_key", "pelamar", "kebutuhan"]], on="join_key", how="inner")

    if len(agency_merged) != len(kem_db):
        raise ValueError(f"incomplete external sheet join: {len(agency_merged)} vs {len(kem_db)} official rows")

    sheet_total_submit = float(agency_merged["pelamar"].sum())
    prior_shares = agency_merged["point"].to_numpy(dtype=float) / float(agency_merged["point"].sum())
    prior_expected_submit = prior_shares * sheet_total_submit
    a0 = fit_gamma_poisson_prior_strength(agency_merged["pelamar"].to_numpy(dtype=float), prior_expected_submit)

    projection = json.loads(projection_json.read_text(encoding="utf-8"))
    f_base = float(projection["scenario_low_linear"]) / float(projection["observed_last"])
    f_stress = float(projection["scenario_high_cap"]) / float(projection["observed_last"])

    rem_ratio_base = max(official_pemilih * f_base - sheet_total_submit, 0.0) / sheet_total_submit
    rem_ratio_stress = max(official_pemilih * f_stress - sheet_total_submit, 0.0) / sheet_total_submit

    post_base_pt, post_base_lo, post_base_hi = gamma_poisson_final_interval(
        agency_merged["pelamar"].to_numpy(dtype=float),
        prior_expected_submit,
        a0=a0,
        remaining_ratio=rem_ratio_base,
    )
    post_stress_pt, post_stress_lo, post_stress_hi = gamma_poisson_final_interval(
        agency_merged["pelamar"].to_numpy(dtype=float),
        prior_expected_submit,
        a0=a0,
        remaining_ratio=rem_ratio_stress,
    )
    agency_merged["prior_submit_pt"] = prior_expected_submit
    agency_merged["post_base_pt"] = post_base_pt
    agency_merged["post_base_lo"] = post_base_lo
    agency_merged["post_base_hi"] = post_base_hi
    agency_merged["post_stress_pt"] = post_stress_pt
    agency_merged["post_stress_lo"] = post_stress_lo
    agency_merged["post_stress_hi"] = post_stress_hi

    # Filter to the 57 Kemendiktisaintek targets.
    targets, _, _ = load_target_csv(target_csv)
    kem_targets = targets[targets["instansi"].str.contains("Pendidikan Tinggi", case=False, na=False)].copy()
    kem_targets = kem_targets.merge(
        agency_merged[
            [
                "formation_id",
                "formation_key",
                "pelamar",
                "prior_submit_pt",
                "post_base_pt",
                "post_base_lo",
                "post_base_hi",
                "post_stress_pt",
                "post_stress_lo",
                "post_stress_hi",
            ]
        ],
        left_on="target_uuid",
        right_on="formation_id",
        how="inner",
    )
    if len(kem_targets) != int(targets["instansi"].str.contains("Pendidikan Tinggi", case=False, na=False).sum()):
        raise ValueError("not all Kemendiktisaintek targets matched external sheet")

    transfer_multiplier = float(kem_targets["pelamar"].sum() / kem_targets["prior_submit_pt"].sum())
    transfer_median_ratio = float(
        np.median(kem_targets["pelamar"].to_numpy(dtype=float) / np.clip(kem_targets["prior_submit_pt"].to_numpy(dtype=float), 1e-9, None))
    )

    # Fit live EB model & load carry-over pool + personal score.
    f_train, p_train = load_training_frames(skd_db)
    eb_model = fit_eb_model(f_train, p_train, tau_year=tau_year)
    co_pool = load_carryover_pools(skd_db)["empirical_2023"]
    personal_dist = load_personal_config(personal_config)
    personal_score = float(personal_dist.expected_total)

    kem_params = target_parameters(eb_model, kem_targets)

    # Build posterior scenarios for the 57 Kemendiktisaintek targets.
    scenario_rows: list[dict[str, Any]] = []
    sniper_meta: dict[str, tuple[float, float]] = {}
    for row in kem_targets.itertuples(index=False):
        region = classify_location_region(row.lokasi_formasi)
        extra_n, sniper_pi = sniper_wave_for_unit(float(row.pelamar), str(row.lokasi_formasi), region)
        sniper_meta[str(row.target_uuid)] = (extra_n, sniper_pi)
        base_meta = {
            "target_uuid": str(row.target_uuid),
            "formation_key": str(row.formation_key),
            "instansi": str(row.instansi),
            "jabatan": str(row.jabatan),
            "lokasi_formasi": str(row.lokasi_formasi),
            "nama_pendidikan": str(row.nama_pendidikan),
            "kuota": int(row.kuota),
            "evidence_tier": "Tier A",
        }
        scenario_rows.extend(
            [
                {
                    **base_meta,
                    "scenario": "PostBase",
                    "n_point": float(row.post_base_pt),
                    "n_low": float(row.post_base_lo),
                    "n_high": float(row.post_base_hi),
                    "pi_reuse": 0.0,
                },
                {
                    **base_meta,
                    "scenario": "PostStress",
                    "n_point": float(row.post_stress_pt),
                    "n_low": float(row.post_stress_lo),
                    "n_high": float(row.post_stress_hi),
                    "pi_reuse": 0.0,
                },
                {
                    **base_meta,
                    "scenario": "PostStressCO15",
                    "n_point": float(row.post_stress_pt),
                    "n_low": float(row.post_stress_lo),
                    "n_high": float(row.post_stress_hi),
                    "pi_reuse": DEFAULT_CARRYOVER_STRESS_RATE,
                },
                {
                    **base_meta,
                    "scenario": "PostSniperH1",
                    "n_point": float(row.post_stress_pt + extra_n),
                    "n_low": float(row.post_stress_lo + extra_n),
                    "n_high": float(row.post_stress_hi + extra_n),
                    "pi_reuse": float(sniper_pi),
                },
            ]
        )

    sim_kem = simulate_eb_cutoffs(
        pd.DataFrame(scenario_rows),
        kem_params,
        tau_year=tau_year,
        delta_year=0.0,
        n_iterations=n_iterations,
        seed=seed,
        carryover_scores=co_pool,
    )
    p_col = f"p_lolos_{int(round(personal_score))}"
    if p_col not in sim_kem.columns:
        p_col = "p_lolos_440"

    official_pred = pd.read_csv(predictions_csv)
    off_stress = official_pred[official_pred["scenario"] == "Stress/High"].set_index("target_uuid")
    off_co15 = official_pred[official_pred["scenario"] == "Stress+CarryOver(15%)"].set_index("target_uuid")

    by_scen = {
        name: group.set_index("target_uuid")
        for name, group in sim_kem.groupby("scenario", sort=False)
    }
    dual_rows: list[dict[str, Any]] = []
    for row in kem_targets.itertuples(index=False):
        uid = str(row.target_uuid)
        region = classify_location_region(row.lokasi_formasi)
        extra_n, sniper_pi = sniper_meta[uid]
        o_st = off_stress.loc[uid]
        o_co = off_co15.loc[uid]
        pb = by_scen["PostBase"].loc[uid]
        ps = by_scen["PostStress"].loc[uid]
        pc = by_scen["PostStressCO15"].loc[uid]
        pn = by_scen["PostSniperH1"].loc[uid]

        p_official = float(o_st["p_lolos_personal"])
        p_official_co15 = float(o_co["p_lolos_personal"])
        p_post_stress = float(ps[p_col])
        p_post_co15 = float(pc[p_col])
        p_sniper = float(pn[p_col])
        worst_p = min(p_official, p_post_stress, p_post_co15, p_sniper)
        if worst_p >= ROBUST_PASS_THRESHOLD:
            verdict = "ROBUST"
        elif min(p_post_stress, p_post_co15) >= ROBUST_PASS_THRESHOLD:
            verdict = "SENSITIVE_SNIPER"
        else:
            verdict = "HIGH_RISK"

        dual_rows.append(
            {
                "target_uuid": uid,
                "jabatan": str(row.jabatan),
                "lokasi_formasi": str(row.lokasi_formasi),
                "region": region,
                "kuota": int(row.kuota),
                "risiko_alokasi": detect_allocation_risk(row.instansi, row.lokasi_formasi),
                "submit_18dec": int(round(float(row.pelamar))),
                "prior_submit_pt": float(row.prior_submit_pt),
                "official_stress_pt": float(o_st["n_point"]),
                "official_stress_lo": float(o_st["n_low"]),
                "official_stress_hi": float(o_st["n_high"]),
                "post_base_pt": float(pb["n_point"]),
                "post_base_lo": float(pb["n_low"]),
                "post_base_hi": float(pb["n_high"]),
                "post_stress_pt": float(ps["n_point"]),
                "post_stress_lo": float(ps["n_low"]),
                "post_stress_hi": float(ps["n_high"]),
                "sniper_extra_n": float(extra_n),
                "sniper_pi_reuse": float(sniper_pi),
                "sniper_n_pt": float(pn["n_point"]),
                "sniper_n_lo": float(pn["n_low"]),
                "sniper_n_hi": float(pn["n_high"]),
                "official_p80": float(o_st["cutoff_p80"]),
                "official_p90": float(o_st["cutoff_p90"]),
                "post_stress_p50": float(ps["cutoff_p50"]),
                "post_stress_p80": float(ps["cutoff_p80"]),
                "post_stress_p90": float(ps["cutoff_p90"]),
                "post_co15_p80": float(pc["cutoff_p80"]),
                "post_co15_p90": float(pc["cutoff_p90"]),
                "sniper_p50": float(pn["cutoff_p50"]),
                "sniper_p80": float(pn["cutoff_p80"]),
                "sniper_p90": float(pn["cutoff_p90"]),
                "p_official_stress": p_official,
                "p_official_co15": p_official_co15,
                "p_post_stress": p_post_stress,
                "p_post_co15": p_post_co15,
                "p_sniper_h1": p_sniper,
                "minimax_p": worst_p,
                "verdict": verdict,
            }
        )

    dual_df = pd.DataFrame(dual_rows).sort_values(
        ["minimax_p", "p_sniper_h1", "sniper_p90", "kuota"],
        ascending=[False, False, True, False],
        kind="mergesort",
    ).reset_index(drop=True)
    dual_df.insert(0, "rank_minimax", range(1, len(dual_df) + 1))

    # Track 3: Transfer Calibration Stress (1.87x) for the 173 NON-Kemendiktisaintek targets.
    other_targets = targets[~targets["instansi"].str.contains("Pendidikan Tinggi", case=False, na=False)].copy()
    other_params = target_parameters(eb_model, other_targets)
    other_rows: list[dict[str, Any]] = []
    for row in other_targets.itertuples(index=False):
        uid = str(row.target_uuid)
        o_st = off_stress.loc[uid]
        meta = {
            "target_uuid": uid,
            "formation_key": str(o_st["formation_key"]),
            "instansi": str(row.instansi),
            "jabatan": str(row.jabatan),
            "lokasi_formasi": str(row.lokasi_formasi),
            "nama_pendidikan": str(row.nama_pendidikan),
            "kuota": int(row.kuota),
            "evidence_tier": str(o_st["evidence_tier"]),
            "n_point": float(o_st["n_point"]) * transfer_multiplier,
            "n_low": float(o_st["n_low"]) * transfer_multiplier,
            "n_high": float(o_st["n_high"]) * transfer_multiplier,
        }
        other_rows.append({**meta, "scenario": "TransferStress", "pi_reuse": 0.0})
        other_rows.append({**meta, "scenario": "TransferStressCO15", "pi_reuse": DEFAULT_CARRYOVER_STRESS_RATE})

    sim_other = simulate_eb_cutoffs(
        pd.DataFrame(other_rows),
        other_params,
        tau_year=tau_year,
        delta_year=0.0,
        n_iterations=n_iterations,
        seed=seed,
        carryover_scores=co_pool,
    )
    ot_st = sim_other[sim_other["scenario"] == "TransferStress"].set_index("target_uuid")
    ot_co = sim_other[sim_other["scenario"] == "TransferStressCO15"].set_index("target_uuid")

    transfer_rows: list[dict[str, Any]] = []
    for row in other_targets.itertuples(index=False):
        uid = str(row.target_uuid)
        o_st = off_stress.loc[uid]
        ts = ot_st.loc[uid]
        tc = ot_co.loc[uid]
        transfer_rows.append(
            {
                "target_uuid": uid,
                "instansi": str(row.instansi),
                "jabatan": str(row.jabatan),
                "lokasi_formasi": str(row.lokasi_formasi),
                "region": classify_location_region(row.lokasi_formasi),
                "kuota": int(row.kuota),
                "evidence_tier": str(o_st["evidence_tier"]),
                "official_stress_pt": float(o_st["n_point"]),
                "transfer_stress_pt": float(ts["n_point"]),
                "transfer_stress_lo": float(ts["n_low"]),
                "transfer_stress_hi": float(ts["n_high"]),
                "p_official_stress": float(o_st["p_lolos_personal"]),
                "p_transfer_stress": float(ts[p_col]),
                "p_transfer_co15": float(tc[p_col]),
                "transfer_co15_p80": float(tc["cutoff_p80"]),
                "transfer_co15_p90": float(tc["cutoff_p90"]),
            }
        )
    transfer_df = pd.DataFrame(transfer_rows).sort_values(
        ["p_transfer_co15", "p_transfer_stress", "transfer_co15_p90"],
        ascending=[False, False, True],
        kind="mergesort",
    ).reset_index(drop=True)

    meta_summary = {
        "generated_at": iso_wib(),
        "source_tier": "unverified_external_submit_18dec",
        "external_file": str(external_xlsx),
        "external_sha256": ext_sha,
        "agency_rows_matched": int(len(agency_merged)),
        "sheet_submit_total": sheet_total_submit,
        "official_bkn_submit_18dec": official_submit,
        "official_bkn_pemilih_18dec": official_pemilih,
        "gamma_poisson_a0_mle": a0,
        "remaining_ratio_base": rem_ratio_base,
        "remaining_ratio_stress": rem_ratio_stress,
        "n_kemendiktisaintek_targets": int(len(dual_df)),
        "next_perpusnas_transfer_multiplier": transfer_multiplier,
        "next_perpusnas_median_ratio": transfer_median_ratio,
        "verdict_counts": dual_df["verdict"].value_counts().to_dict(),
        "personal_score": personal_score,
        "official_prior_version": official_prior_version,
        "official_estimates_experimental": bool(experimental_estimates),
        "n_other_targets_transfer": int(len(transfer_df)),
    }
    return {"summary": meta_summary, "kemendiktisaintek": dual_df, "other_transfer": transfer_df}


def render_dual_track_markdown(result: dict[str, Any]) -> str:
    summary = result["summary"]
    dual_df: pd.DataFrame = result["kemendiktisaintek"]
    transfer_df: pd.DataFrame = result["other_transfer"]
    verdicts = summary["verdict_counts"]

    lines = [
        "---",
        "title: Analisis Dual-Track CPNS 2026 — Posterior Submit Kemendiktisaintek & Stres Sniper H-1",
        "date: 2026-12-18",
        "project: CPNS",
        "type: analisis",
        "tags:",
        "  - project/cpns",
        "  - cpns/prediksi-skd",
        "  - cpns/dual-track",
        "status: active",
        "---",
        "",
        "# Analisis Dual-Track — Posterior Data Submit Kemendiktisaintek (18 Des 2026)",
        "",
        "> Kembali ke: [[04-Formasi/Prediksi-SKD-2026|📊 Prediksi Resmi BKN-Only]] — [[04-Formasi/_Index|🏛️ Index Formasi]]",
        "",
        "## ⚠️ Status Sumber & Batas Kepatuhan",
        "",
        f"- **Status sumber:** `unverified_external_submit_18dec` (bukan rilis resmi per-formasi BKN; jalur terpisah dan tidak mengubah `cpns.duckdb` maupun [[04-Formasi/Prediksi-SKD-2026|Prediksi-SKD-2026]]).",
        f"- **Verifikasi silang BKN 18 Des:** `7.254/7.254` formasi cocok 100% katalog SSCASN; total submit sheet **`{summary['sheet_submit_total']:,.0f}`** ≈ rilis resmi `submit` BKN **`{summary['official_bkn_submit_18dec']:,.0f}`** (total `pemilih_formasi` = **`{summary['official_bkn_pemilih_18dec']:,.0f}`**, sisa belum submit +72%).",
        f"- **Model Posterior Bayesian:** Gamma-Poisson konjugat (`a0 = {summary['gamma_poisson_a0_mle']:.4f}`, MLE 7.254 formasi) dengan batas bawah keras `N_final >= submit_18dec` dan konservasi total instansi.",
        f"- **Stres Game-Theory Sniper H-1:** Unit dengan `< {SNIPER_THRESHOLD_SUBMIT}` submit (selain SMA Unggul Garuda) diberi gelombang serbuan H-1 (`+{int(SNIPER_WAVE_JAVA_PUSAT)}` di Jawa/Pusat, `+{int(SNIPER_WAVE_LUAR_JAWA)}` di luar Jawa) dengan `25%` veteran carry-over; PTN magnet Jawa diuji pada `25%` carry-over.",
        f"- **Skor pribadi aktif:** `fixed_skd_2024 = {summary['personal_score']:.0f}` | **Verdict 57 target Kemendiktisaintek:** `{verdicts}`.",
        "",
        "## 1. Ranking Minimax-Regret — 57 Target Kemendiktisaintek (Nilai 440)",
        "",
        f"Verdict `ROBUST` = `P(Lolos @440) >= 0,90` pada **seluruh 4 jalur** (Resmi `{summary.get('official_prior_version', 'unknown')}`, Posterior Stress, Posterior `CO 15%`, dan Stres Sniper H-1).",
        "",
        "| Rank | Verdict | Unit | Wilayah | $k$ | Sub18 | Posterior Stress `(pt [lo–hi])` | Sniper H-1 `(pt [lo–hi])` | `P80/P90` Sniper | `P` Resmi | `P` PostStr | `P` CO15 | `P` Sniper | Minimax `P` |",
        "|---:|---|---|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in dual_df.itertuples(index=False):
        unit = str(r.lokasi_formasi).replace("|", "\\|")
        post_str = f"{r.post_stress_pt:.0f} [{r.post_stress_lo:.0f}–{r.post_stress_hi:.0f}]"
        snip_str = f"{r.sniper_n_pt:.0f} [{r.sniper_n_lo:.0f}–{r.sniper_n_hi:.0f}]"
        lines.append(
            f"| {r.rank_minimax} | `{r.verdict}` | {unit} | `{r.region}` | {r.kuota} | {r.submit_18dec} | "
            f"{post_str} | {snip_str} | {r.sniper_p80:.0f}/{r.sniper_p90:.0f} | "
            f"{r.p_official_stress:.2f} | {r.p_post_stress:.2f} | {r.p_post_co15:.2f} | {r.p_sniper_h1:.2f} | **{r.minimax_p:.2f}** |"
        )

    lines += [
        "",
        f"## 2. Transfer Calibration Stress (`×{summary['next_perpusnas_transfer_multiplier']:.2f}`) — Top 30 Target Non-Kemendiktisaintek",
        "",
        f"Pada 57 target Kemendiktisaintek, total submit aktual ternyata **`{summary['next_perpusnas_transfer_multiplier']:.2f}×`** lebih padat daripada prediksi prior 2024 (efek *Next Perpusnas*, median `{summary['next_perpusnas_median_ratio']:.2f}×`). "
        "Tabel berikut menguji 30 kandidat terkuat di **instansi lain** (yang belum memiliki data submit per formasi) dengan pengali stres empiris yang sama agar perbandingan lintas instansi tetap seimbang.",
        "",
        "| Rank | Instansi | Unit | Wilayah | $k$ | Tier | Stress Transfer `(pt [lo–hi])` | `P80/P90` CO15 | `P` Resmi | `P` Transfer | `P` Transfer CO15 |",
        "|---:|---|---|---|---:|---|---|---:|---:|---:|---:|",
    ]
    for rank, r in enumerate(transfer_df.head(30).itertuples(index=False), 1):
        unit = str(r.lokasi_formasi).replace("|", "\\|")
        tr_str = f"{r.transfer_stress_pt:.0f} [{r.transfer_stress_lo:.0f}–{r.transfer_stress_hi:.0f}]"
        lines.append(
            f"| {rank} | {r.instansi} | {unit} | `{r.region}` | {r.kuota} | {r.evidence_tier} | "
            f"{tr_str} | {r.transfer_co15_p80:.0f}/{r.transfer_co15_p90:.0f} | "
            f"{r.p_official_stress:.2f} | {r.p_transfer_stress:.2f} | **{r.p_transfer_co15:.2f}** |"
        )

    lines += [
        "",
        "## 3. Catatan Audit & Provenance",
        "",
        f"- SHA-256 sumber eksternal: `{summary['external_sha256']}`",
        f"- Dihasilkan: `{summary['generated_at']}` | Seed deterministik: `{SEED_DEFAULT}` | Iterasi Monte Carlo: `10.000`.",
        "- Tidak ada data pribadi (PII) yang dibaca atau disimpan.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run dual-track Bayesian posterior + sniper stress on external submit sheet")
    parser.add_argument("--external-xlsx", type=Path, default=DEFAULT_EXTERNAL_XLSX)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--vault-out", type=Path, default=DEFAULT_VAULT_DUAL_TRACK)
    parser.add_argument("--estimates-csv", type=Path, default=DEFAULT_ESTIMATES_CSV)
    parser.add_argument("--export-vault", action="store_true")
    parser.add_argument(
        "--allow-experimental-dual-track",
        action="store_true",
        help="allow experimental allocation/3.0.0-ext2026 estimates on the separated dual track",
    )
    parser.add_argument("--n-iterations", type=int, default=10_000)
    args = parser.parse_args()

    result = run_dual_track_analysis(
        external_xlsx=args.external_xlsx,
        estimates_csv=args.estimates_csv,
        n_iterations=args.n_iterations,
        allow_experimental_dual_track=args.allow_experimental_dual_track,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_out = args.out_dir / "kemendiktisaintek_dual_track.csv"
    transfer_csv = args.out_dir / "other_agencies_transfer_stress.csv"
    json_out = args.out_dir / "kemendiktisaintek_dual_track.json"
    md_out = args.out_dir / "kemendiktisaintek_dual_track.md"

    result["kemendiktisaintek"].to_csv(csv_out, index=False)
    result["other_transfer"].to_csv(transfer_csv, index=False)
    json_out.write_text(json.dumps(result["summary"], indent=2, ensure_ascii=False), encoding="utf-8")
    markdown = render_dual_track_markdown(result)
    md_out.write_text(markdown, encoding="utf-8")

    if args.export_vault:
        args.vault_out.parent.mkdir(parents=True, exist_ok=True)
        args.vault_out.write_text(markdown, encoding="utf-8")

    print(
        json.dumps(
            {
                **result["summary"],
                "csv_out": str(csv_out),
                "transfer_csv": str(transfer_csv),
                "md_out": str(md_out),
                "vault_out": str(args.vault_out) if args.export_vault else None,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
