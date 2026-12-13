"""2026 Exact S-1 Perpustakaan target bridge and applicant scaling (ticket 02).

Joins the SSCASN target list to per-formation applicant interval estimates
via the canonical identity chain: target UUID (``ID Formasi (UUID SSCASN)``)
-> ``formation_key`` in the latest ``cpns_measure`` formation snapshot ->
estimate row. Targets that cannot be matched (e.g. an agency captured after
the estimate snapshot) are flagged explicitly in the join-coverage audit;
they are never dropped silently or filled with fake zeros.
"""

from __future__ import annotations

import argparse
import json
import re
import warnings
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from .constants import (
    DEFAULT_ESTIMATES_CSV,
    DEFAULT_MEASURE_DB,
    DEFAULT_JOIN_AUDIT_JSON,
    DEFAULT_JOIN_AUDIT_MD,
    DEFAULT_OVERRIDE_CSV,
    DEFAULT_PREDICTIONS_2026,
    DEFAULT_PROJECTION_JSON,
    DEFAULT_SKD_DB,
    DEFAULT_TARGET_CSV,
    PG_FLOOR,
    PG_TKP,
    PG_TIU,
    PG_TWK,
    SCENARIO_BASE,
    SCENARIO_FINAL_BKN,
    SCENARIO_STRESS,
)

TARGET_COLUMNS = {
    "instansi": "Instansi (SSCASN)",
    "jabatan": "Jabatan",
    "jenis_formasi": "Jenis Formasi",
    "kuota": "Kuota (jumlah)",
    "lokasi_formasi": "Unit Penempatan (lokasi_formasi)",
    "nama_pendidikan": "Kualifikasi Pendidikan (nama_pendidikan)",
    "exact_flag": "Exact S-1 Ilmu Perpustakaan?",
    "target_uuid": "ID Formasi (UUID SSCASN)",
}


def canonical_instansi(name: Any) -> str:
    return re.sub(r"\s+", " ", str(name or "").replace(",", " ")).strip().casefold()


def evidence_tier_for(instansi: str, corpus_instansi: set[str]) -> str:
    # Single source of truth in model_eb (incl. Kemendikbudristek predecessor alias).
    from .model_eb import evidence_tier_for as _evidence_tier_for

    return _evidence_tier_for(instansi, corpus_instansi)


def load_target_csv(path: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Load targets (UMUM + Exact Ya) and UMUM serumpun rows from the SSCASN export."""
    if not path.exists():
        raise ValueError(f"target CSV not found: {path}")
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [header for header in TARGET_COLUMNS.values() if header not in raw.columns]
    if missing:
        raise ValueError(f"target CSV missing required columns: {missing}")

    frame = raw.rename(columns={header: name for name, header in TARGET_COLUMNS.items()})[
        list(TARGET_COLUMNS)
    ].copy()
    for column in ("instansi", "jabatan", "jenis_formasi", "lokasi_formasi", "nama_pendidikan", "target_uuid"):
        frame[column] = frame[column].astype(str).str.strip()
    frame["jenis_formasi"] = frame["jenis_formasi"].str.upper()
    frame["exact_flag"] = frame["exact_flag"].astype(str).str.strip()
    frame["kuota"] = pd.to_numeric(frame["kuota"], errors="raise")
    if (frame["kuota"] < 0).any() or (frame["kuota"] % 1 != 0).any():
        raise ValueError("target kuota must be a non-negative integer")
    frame["kuota"] = frame["kuota"].astype(int)
    if (frame["target_uuid"] == "").any():
        raise ValueError("target UUID must be present for every row")
    if frame["target_uuid"].duplicated().any():
        raise ValueError("duplicate target UUID in target CSV")

    is_umum = frame["jenis_formasi"] == "UMUM"
    is_exact = frame["exact_flag"].str.casefold() == "ya"
    targets = frame[is_umum & is_exact].copy()
    targets["cohort"] = "exact"
    serumpun = frame[is_umum & ~is_exact].copy()
    serumpun["cohort"] = "serumpun"
    audit = {
        "total_csv_rows": int(len(frame)),
        "total_targets": int(len(targets)),
        "n_serumpun_umum": int(len(serumpun)),
        "n_excluded_non_umum": int((~is_umum).sum()),
    }
    if audit["total_csv_rows"] != audit["total_targets"] + audit["n_serumpun_umum"] + audit["n_excluded_non_umum"]:
        raise AssertionError("target loader accounting mismatch")
    return targets, serumpun, audit


def load_formation_key_map(measure_db: Path) -> dict[str, str]:
    """Map SSCASN formation UUID -> canonical formation_key from the latest snapshot."""
    if not measure_db.exists():
        raise ValueError(f"cpns_measure database not found: {measure_db}")
    connection = duckdb.connect(str(measure_db), read_only=True)
    try:
        rows = connection.execute("SELECT formation_id, formation_key FROM v_latest_formation").fetchall()
    finally:
        connection.close()
    return {str(uuid): str(key) for uuid, key in rows}


def load_estimates(path: Path) -> dict[str, dict[str, Any]]:
    """Load per-formation applicant estimates keyed by canonical formation_key."""
    if not path.exists():
        raise ValueError(f"estimates CSV not found: {path}")
    frame = pd.read_csv(path)
    required = ["formation_key", "point", "ci_low", "ci_high"]
    missing = [name for name in required if name not in frame.columns]
    if missing:
        raise ValueError(f"estimates CSV missing required columns: {missing}")
    if "estimand" in frame.columns:
        frame = frame[frame["estimand"] == "pemilih_formasi"]
    if frame["formation_key"].duplicated().any():
        raise ValueError("duplicate formation_key in estimates CSV")
    for column in ("point", "ci_low", "ci_high"):
        frame[column] = pd.to_numeric(frame[column], errors="raise")
        if (frame[column] < 0).any():
            raise ValueError(f"estimates {column} must be >= 0")
    if ((frame["ci_low"] > frame["point"]) | (frame["point"] > frame["ci_high"])).any():
        raise ValueError("estimates intervals must satisfy ci_low <= point <= ci_high")
    estimates: dict[str, dict[str, Any]] = {}
    for row in frame.itertuples(index=False):
        record = row._asdict()
        estimates[str(record["formation_key"])] = {
            "point": float(record["point"]),
            "ci_low": float(record["ci_low"]),
            "ci_high": float(record["ci_high"]),
            "as_of_wib": str(record.get("as_of_wib", "")),
        }
    return estimates


def load_projection_factors(path: Path) -> tuple[dict[str, float], dict[str, Any]]:
    """Return Base/Stress scaling factors to the 21 Dec 2026 closing projection."""
    if not path.exists():
        raise ValueError(f"projection JSON not found: {path}")
    projection = json.loads(path.read_text(encoding="utf-8"))
    observed = float(projection["observed_last"])
    if observed <= 0:
        raise ValueError("projection observed_last must be > 0")
    base_total = float(projection["scenario_low_linear"])
    stress_total = float(projection.get("scenario_high_cap", projection.get("scenario_mid", 0)))
    if base_total <= 0 or stress_total <= 0:
        raise ValueError("projection scenario totals must be > 0")
    factors = {
        SCENARIO_BASE: base_total / observed,
        SCENARIO_STRESS: stress_total / observed,
    }
    meta = {
        "observed_last": observed,
        "base_total": base_total,
        "stress_total": stress_total,
        "as_of_wib": projection.get("as_of_wib", ""),
        "close_wib": projection.get("close_wib", ""),
    }
    return factors, meta


def load_overrides(path: Path | None) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]]]:
    """Load FinalBKN overrides keyed by formation_key and by target UUID."""
    by_key: dict[str, dict[str, float]] = {}
    by_uuid: dict[str, dict[str, float]] = {}
    if path is None:
        return by_key, by_uuid
    if not path.exists():
        raise ValueError(f"override CSV not found: {path}")
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if "n_applicants" not in frame.columns:
        raise ValueError("override CSV requires an n_applicants column")
    has_key = "formation_key" in frame.columns
    has_uuid = "target_uuid" in frame.columns
    if not has_key and not has_uuid:
        raise ValueError("override CSV requires formation_key and/or target_uuid columns")
    for row in frame.itertuples(index=False):
        record = row._asdict()
        n_applicants = float(record["n_applicants"])
        if n_applicants < 0 or n_applicants % 1 != 0:
            raise ValueError("override n_applicants must be a non-negative integer")
        n_low = float(record["n_low"]) if str(record.get("n_low", "")).strip() else n_applicants
        n_high = float(record["n_high"]) if str(record.get("n_high", "")).strip() else n_applicants
        if not (n_low <= n_applicants <= n_high):
            raise ValueError("override interval must satisfy n_low <= n_applicants <= n_high")
        entry = {"n_point": n_applicants, "n_low": n_low, "n_high": n_high}
        key = str(record.get("formation_key", "")).strip()
        uuid = str(record.get("target_uuid", "")).strip()
        if key:
            if key in by_key:
                raise ValueError(f"duplicate override for formation_key {key}")
            by_key[key] = entry
        if uuid:
            if uuid in by_uuid:
                raise ValueError(f"duplicate override for target_uuid {uuid}")
            by_uuid[uuid] = entry
        if not key and not uuid:
            raise ValueError("override row has neither formation_key nor target_uuid")
    return by_key, by_uuid


def load_pooled_historical(skd_db: Path) -> tuple[set[str], float, float, np.ndarray]:
    """Pooled historical inputs: corpus agencies, p_hadir, p_PG, and PG scores (S-1 UMUM)."""
    if not skd_db.exists():
        raise ValueError(f"SKD historical database not found: {skd_db}; run cpns_skd.ingest first")
    connection = duckdb.connect(str(skd_db), read_only=True)
    try:
        agencies = {
            canonical_instansi(row[0])
            for row in connection.execute("SELECT DISTINCT instansi FROM skd_hist_formasi").fetchall()
        }
        totals = connection.execute(
            """
            SELECT COALESCE(SUM(jml_peserta), 0), COALESCE(SUM(hadir), 0), COALESCE(SUM(lolos_pg_jml), 0)
            FROM skd_hist_formasi
            WHERE UPPER(jenis_formasi) = 'UMUM' AND UPPER(jenjang_pendidikan) LIKE '%S-1%'
            """
        ).fetchone()
        scores = connection.execute(
            """
            SELECT p.total
            FROM skd_hist_peserta_anon p
            JOIN skd_hist_formasi f
              ON f.file_sha256 = p.file_sha256 AND f.formasi_id = p.formasi_id
            WHERE UPPER(f.jenis_formasi) = 'UMUM'
              AND UPPER(f.jenjang_pendidikan) LIKE '%S-1%'
              AND p.twk >= ? AND p.tiu >= ? AND p.tkp >= ? AND p.total >= ?
            """,
            [PG_TWK, PG_TIU, PG_TKP, PG_FLOOR],
        ).fetchall()
    finally:
        connection.close()
    jml_peserta, hadir, lolos_pg = (float(totals[0]), float(totals[1]), float(totals[2]))
    p_hadir = hadir / jml_peserta if jml_peserta > 0 else 0.0
    p_pg = lolos_pg / hadir if hadir > 0 else 0.0
    pooled_scores = np.array([float(row[0]) for row in scores], dtype=float)
    return agencies, p_hadir, p_pg, pooled_scores


def build_scenarios(
    targets: pd.DataFrame,
    formation_key_map: dict[str, str],
    estimates: dict[str, dict[str, Any]],
    factors: dict[str, float],
    corpus_instansi: set[str],
    *,
    overrides_by_key: dict[str, dict[str, float]] | None = None,
    overrides_by_uuid: dict[str, dict[str, float]] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any], list[dict[str, Any]]]:
    """Expand matched targets into Base/Stress scenario rows (or FinalBKN overrides)."""
    overrides_by_key = overrides_by_key or {}
    overrides_by_uuid = overrides_by_uuid or {}
    rows: list[dict[str, Any]] = []
    per_target: list[dict[str, Any]] = []
    used_override_keys: set[str] = set()
    used_override_uuids: set[str] = set()

    for target in targets.itertuples(index=False):
        record = target._asdict()
        uuid = str(record["target_uuid"])
        formation_key = formation_key_map.get(uuid, "")
        estimate = estimates.get(formation_key) if formation_key else None
        override = overrides_by_uuid.get(uuid) or (overrides_by_key.get(formation_key) if formation_key else None)
        tier = evidence_tier_for(str(record["instansi"]), corpus_instansi)
        base_row = {
            "target_uuid": uuid,
            "formation_key": formation_key,
            "instansi": record["instansi"],
            "jabatan": record["jabatan"],
            "lokasi_formasi": record["lokasi_formasi"],
            "nama_pendidikan": record["nama_pendidikan"],
            "kuota": int(record["kuota"]),
            "cohort": record.get("cohort", "exact"),
            "evidence_tier": tier,
        }
        if override is not None:
            if uuid in overrides_by_uuid:
                used_override_uuids.add(uuid)
            if formation_key and formation_key in overrides_by_key:
                used_override_keys.add(formation_key)
            rows.append(
                {
                    **base_row,
                    "scenario": SCENARIO_FINAL_BKN,
                    "n_point": override["n_point"],
                    "n_low": override["n_low"],
                    "n_high": override["n_high"],
                    "estimate_as_of": "",
                }
            )
            per_target.append(
                {**base_row, "status": "matched_via_override", "reason": "", "formation_key": formation_key}
            )
        elif estimate is None:
            reason = "uuid_not_in_formation_snapshot" if not formation_key else "no_estimate_for_formation_key"
            per_target.append({**base_row, "status": "flagged", "reason": reason, "formation_key": formation_key})
        else:
            for scenario in (SCENARIO_BASE, SCENARIO_STRESS):
                factor = factors[scenario]
                rows.append(
                    {
                        **base_row,
                        "scenario": scenario,
                        "n_point": estimate["point"] * factor,
                        "n_low": estimate["ci_low"] * factor,
                        "n_high": estimate["ci_high"] * factor,
                        "estimate_as_of": estimate["as_of_wib"],
                    }
                )
            per_target.append({**base_row, "status": "matched", "reason": "", "formation_key": formation_key})

    audit: dict[str, Any] = {
        "total_targets": int(len(targets)),
        "n_matched": int(sum(1 for row in per_target if row["status"] == "matched")),
        "n_matched_via_override": int(sum(1 for row in per_target if row["status"] == "matched_via_override")),
        "n_flagged": int(sum(1 for row in per_target if row["status"] == "flagged")),
        "flagged_by_reason": {},
        "n_scenario_rows": int(len(rows)),
        "overrides_applied": int(
            sum(1 for row in per_target if row["status"] == "matched_via_override")
        ),
        "overrides_unmatched_keys": sorted(set(overrides_by_key) - used_override_keys),
        "overrides_unmatched_uuids": sorted(set(overrides_by_uuid) - used_override_uuids),
        "factors": factors,
    }
    for row in per_target:
        if row["status"] == "flagged":
            audit["flagged_by_reason"][row["reason"]] = audit["flagged_by_reason"].get(row["reason"], 0) + 1
    if audit["n_matched"] + audit["n_matched_via_override"] + audit["n_flagged"] != audit["total_targets"]:
        raise AssertionError("join accounting mismatch: matched + flagged != total targets")
    return pd.DataFrame(rows), audit, per_target


def render_audit_markdown(loader_audit: dict[str, Any], build_audit: dict[str, Any], per_target: list[dict[str, Any]]) -> str:
    flagged = [row for row in per_target if row["status"] == "flagged"]
    lines = [
        "# SKD 2026 — Join Coverage Audit (Tiket 02)",
        "",
        "> Target `UMUM` + `Exact S-1 Ilmu Perpustakaan = Ya`; identitas kanonis UUID SSCASN "
        "→ `formation_key` snapshot `cpns_measure` → estimates. Target tanpa estimate "
        "di-flag eksplisit di bawah (tidak di-drop diam-diam, tidak diisi nol palsu).",
        "",
        "## Ringkasan",
        "",
        f"- Baris CSV target: {loader_audit['total_csv_rows']}",
        f"- Target utama (UMUM+Exact): {loader_audit['total_targets']}",
        f"- Serumpun UMUM (di luar ranking utama): {loader_audit['n_serumpun_umum']}",
        f"- Non-UMUM (di luar scope): {loader_audit['n_excluded_non_umum']}",
        f"- Matched ke estimates: {build_audit['n_matched']}",
        f"- Matched via override FinalBKN: {build_audit['n_matched_via_override']}",
        f"- Flagged (tidak diprediksi): {build_audit['n_flagged']}",
        f"- Baris skenario prediksi: {build_audit['n_scenario_rows']}",
        f"- Faktor Base/Linear: {build_audit['factors'][SCENARIO_BASE]:.4f}x; "
        f"Stress/High: {build_audit['factors'][SCENARIO_STRESS]:.4f}x",
        f"- Flagged per alasan: {build_audit['flagged_by_reason'] or '-'}",
        f"- Override tak terpakai (key): {build_audit['overrides_unmatched_keys'] or '-'}",
        f"- Override tak terpakai (uuid): {build_audit['overrides_unmatched_uuids'] or '-'}",
        "",
        "## Target ter-flag",
        "",
    ]
    if flagged:
        lines.append("| Instansi | Jabatan | Kuota | Alasan | UUID |")
        lines.append("|---|---|---|---|---|")
        for row in flagged:
            lines.append(
                f"| {row['instansi']} | {row['jabatan']} | {row['kuota']} | {row['reason']} | {row['target_uuid']} |"
            )
    else:
        lines.append("Tidak ada target ter-flag.")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    from .model_eb import fit_eb_model, load_training_frames, target_parameters
    from .simulate import simulate_eb_cutoffs

    parser = argparse.ArgumentParser(description="2026 SKD target bridge and multi-scenario cutoff prediction")
    parser.add_argument("--target-csv", type=Path, default=DEFAULT_TARGET_CSV)
    parser.add_argument("--measure-db", type=Path, default=DEFAULT_MEASURE_DB)
    parser.add_argument("--estimates-csv", type=Path, default=DEFAULT_ESTIMATES_CSV)
    parser.add_argument("--projection-json", type=Path, default=DEFAULT_PROJECTION_JSON)
    parser.add_argument("--skd-db", type=Path, default=DEFAULT_SKD_DB)
    parser.add_argument("--override-csv", type=Path, default=None, help="defaults to data/skd/actual_applicants_override.csv when present")
    parser.add_argument("--out", type=Path, default=DEFAULT_PREDICTIONS_2026)
    parser.add_argument("--audit-json", type=Path, default=DEFAULT_JOIN_AUDIT_JSON)
    parser.add_argument("--audit-md", type=Path, default=DEFAULT_JOIN_AUDIT_MD)
    parser.add_argument("--include-serumpun", action="store_true", help="also predict UMUM serumpun formations (cohort=serumpun)")
    parser.add_argument("--personal-config", type=Path, default=None, help="personal scores YAML/JSON (default: data/skd/personal_scores.yaml when present)")
    parser.add_argument("--no-personal", action="store_true", help="force grid-only mode even if a personal config exists")
    parser.add_argument("--tau", type=float, default=15.0, help="cross-year difficulty shift sd (points)")
    parser.add_argument("--delta-year", type=float, default=0.0, help="empirical cross-year score drift mean (points)")
    parser.add_argument("--n-iterations", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20261213)
    args = parser.parse_args()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        targets, serumpun, loader_audit = load_target_csv(args.target_csv)
    if args.include_serumpun:
        targets = pd.concat([targets, serumpun], ignore_index=True)
    key_map = load_formation_key_map(args.measure_db)
    estimates = load_estimates(args.estimates_csv)
    factors, projection_meta = load_projection_factors(args.projection_json)
    override_path = args.override_csv if args.override_csv is not None else (
        DEFAULT_OVERRIDE_CSV if DEFAULT_OVERRIDE_CSV.exists() else None
    )
    overrides_by_key, overrides_by_uuid = load_overrides(override_path)
    train_formations, train_participants = load_training_frames(args.skd_db)
    model = fit_eb_model(train_formations, train_participants, tau_year=args.tau)

    scenario_rows, build_audit, per_target = build_scenarios(
        targets, key_map, estimates, factors, model.corpus_instansi,
        overrides_by_key=overrides_by_key, overrides_by_uuid=overrides_by_uuid,
    )
    params = target_parameters(model, targets)

    from .constants import DEFAULT_PERSONAL_CONFIG
    from .personal import (
        draw_personal_scores,
        load_personal_config,
        personal_pass_probability,
        score_gap_for_target_probability,
    )

    personal_path: Path | None = None
    if not args.no_personal:
        if args.personal_config is not None:
            personal_path = args.personal_config
        elif DEFAULT_PERSONAL_CONFIG.exists():
            personal_path = DEFAULT_PERSONAL_CONFIG
    personal_summary: dict[str, Any] | None = None
    cutoff_samples: dict[str, Any] = {}
    predictions = simulate_eb_cutoffs(
        scenario_rows, params, tau_year=args.tau, delta_year=args.delta_year,
        n_iterations=args.n_iterations, seed=args.seed,
        cutoff_samples=cutoff_samples if personal_path is not None else None,
    )
    if personal_path is not None:
        distribution = load_personal_config(personal_path)
        personal_rng = np.random.default_rng(args.seed + 999983)
        personal_draws = draw_personal_scores(distribution, personal_rng, args.n_iterations)
        risks = distribution.pg_risk()
        pass_all = distribution.pg_pass_all_probability()
        personal_probs: list[float] = []
        gaps: list[float] = []
        for row in predictions.itertuples(index=False):
            record = row._asdict()
            samples = cutoff_samples[f"{record['target_uuid']}|{record['scenario']}"]
            personal_probs.append(personal_pass_probability(samples, personal_draws))
            gap, _ = score_gap_for_target_probability(samples, personal_draws)
            gaps.append(float(gap) if gap is not None else np.nan)
        predictions["p_lolos_personal"] = personal_probs
        predictions["personal_mode"] = distribution.mode
        predictions["personal_expected_total"] = distribution.expected_total
        predictions["margin_p80"] = distribution.expected_total - predictions["cutoff_p80"]
        predictions["margin_p90"] = distribution.expected_total - predictions["cutoff_p90"]
        predictions["score_gap_80"] = gaps
        predictions["gap_80_reachable"] = [not np.isnan(value) for value in gaps]
        predictions["pg_pass_all_prob"] = pass_all
        predictions["risiko_pg_twk"] = risks["twk"]
        predictions["risiko_pg_tiu"] = risks["tiu"]
        predictions["risiko_pg_tkp"] = risks["tkp"]
        personal_summary = {"config": str(personal_path), **distribution.summary()}

    audit = {
        **loader_audit,
        "total_targets_in_scope": build_audit["total_targets"],
        "n_matched": build_audit["n_matched"],
        "n_matched_via_override": build_audit["n_matched_via_override"],
        "n_flagged": build_audit["n_flagged"],
        "flagged_by_reason": build_audit["flagged_by_reason"],
        "n_scenario_rows": build_audit["n_scenario_rows"],
        "overrides_applied": build_audit["overrides_applied"],
        "overrides_unmatched_keys": build_audit["overrides_unmatched_keys"],
        "overrides_unmatched_uuids": build_audit["overrides_unmatched_uuids"],
        "include_serumpun": bool(args.include_serumpun),
        "projection": projection_meta,
        "factors": factors,
        "model": model.summary(),
        "personal": personal_summary,
        "n_pooled_pg_scores": int(model.training_counts.get("n_pg_scores_2024", 0)),
        "per_target": per_target,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.out, index=False)
    args.audit_json.parent.mkdir(parents=True, exist_ok=True)
    args.audit_json.write_text(json.dumps(audit, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    args.audit_md.write_text(render_audit_markdown(loader_audit, build_audit, per_target), encoding="utf-8")
    print(
        json.dumps(
            {
                "out": str(args.out),
                "audit_json": str(args.audit_json),
                "audit_md": str(args.audit_md),
                "total_targets": loader_audit["total_targets"],
                "n_matched": build_audit["n_matched"],
                "n_matched_via_override": build_audit["n_matched_via_override"],
                "n_flagged": build_audit["n_flagged"],
                "n_scenario_rows": build_audit["n_scenario_rows"],
                "factors": factors,
                "tau_year": args.tau,
                "personal_mode": personal_summary is not None,
                "mu0": model.mu0,
                "sigma_inst": model.sigma_inst,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
