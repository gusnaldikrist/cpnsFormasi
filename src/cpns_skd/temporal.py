"""Multi-period (2021 / 2023 / 2024) paired cross-year shift estimator & temporal backtest.

Measures empirical score inflation (delta_year) and cross-year volatility
(tau_year) from paired within-agency, within-education-tier, within-job-family
transitions across selection cycles, and runs a true out-of-time backtest
(train on 2021 S-1 Umum -> predict actual 2024 S-1 Umum cutoffs).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from .backtest import EX_ANTE_RATIO_THRESHOLD, crps_empirical, observed_cutoffs
from .constants import DEFAULT_SKD_DB, PG_FLOOR, PG_TKP, PG_TIU, PG_TWK
from .model_eb import (
    aggregate_hygiene,
    canonical_instansi,
    classify_job_family,
    fit_eb_model,
    load_training_frames,
    target_parameters,
)
from .simulate import simulate_eb_cutoffs

DEFAULT_TEMPORAL_JSON = DEFAULT_SKD_DB.with_name("temporal_shift.json")
DEFAULT_TEMPORAL_MD = DEFAULT_SKD_DB.with_name("temporal_shift.md")


def _jenjang_group(value: Any) -> str:
    upper = str(value or "").upper()
    if "S-2" in upper or "S-3" in upper or "DOKTOR" in upper:
        return "S-2/S-3"
    if "S-1" in upper or "D-IV" in upper:
        return "S-1/D-IV"
    if "D-III" in upper:
        return "D-III"
    return "Lainnya"


def load_multi_period_fresh_panel(skd_db: Path) -> pd.DataFrame:
    """Load fresh (tahun_skd == periode_seleksi) UMUM participant rows across all cycles."""
    con = duckdb.connect(str(skd_db), read_only=True)
    try:
        df = con.execute(
            """
            SELECT s.periode_seleksi, f.instansi, f.jabatan_formasi, f.jenjang_pendidikan,
                   f.jenis_formasi, p.tahun_skd, p.twk, p.tiu, p.tkp, p.total, p.keterangan
            FROM skd_hist_peserta_anon p
            JOIN skd_hist_formasi f
              ON f.file_sha256 = p.file_sha256 AND f.formasi_id = p.formasi_id
            JOIN skd_source_file s ON s.file_sha256 = p.file_sha256
            WHERE UPPER(f.jenis_formasi) = 'UMUM'
              AND p.tahun_skd = s.periode_seleksi
            """
        ).df()
    finally:
        con.close()
    if df.empty:
        return df
    df["agency"] = df["instansi"].map(canonical_instansi)
    df["jenjang_group"] = df["jenjang_pendidikan"].map(_jenjang_group)
    df["job_family"] = df["jabatan_formasi"].map(classify_job_family)
    ket = df["keterangan"].fillna("").astype(str).str.strip().str.upper()
    df["hadir"] = ket != "TH"
    df["is_pg"] = (
        df["hadir"]
        & df[["twk", "tiu", "tkp", "total"]].notna().all(axis=1)
        & (df["twk"] >= PG_TWK)
        & (df["tiu"] >= PG_TIU)
        & (df["tkp"] >= PG_TKP)
        & (df["total"] >= PG_FLOOR)
    )
    return df


def compute_paired_shifts(panel: pd.DataFrame, *, min_pg_n: int = 20) -> dict[str, Any]:
    """Compute paired within-(agency, jenjang_group) and within-(agency, jenjang, family) shifts."""
    if panel.empty:
        return {"agency_jenjang_pairs": [], "agency_family_pairs": [], "recommended": {"delta_year": 0.0, "tau_year": 15.0}}

    def summarize_group(g: pd.DataFrame) -> dict[str, float]:
        n_all = len(g)
        n_hadir = int(g["hadir"].sum())
        pg = g.loc[g["is_pg"], "total"].to_numpy(dtype=float)
        return {
            "n_peserta": int(n_all),
            "n_hadir": n_hadir,
            "n_pg": int(len(pg)),
            "p_hadir": float(n_hadir / n_all) if n_all else float("nan"),
            "p_pg": float(len(pg) / n_hadir) if n_hadir else float("nan"),
            "mean_pg": float(np.mean(pg)) if len(pg) else float("nan"),
            "median_pg": float(np.median(pg)) if len(pg) else float("nan"),
            "sd_pg": float(np.std(pg, ddof=1)) if len(pg) > 1 else float("nan"),
        }

    def build_pairs(group_cols: list[str]) -> list[dict[str, Any]]:
        stats_rows: list[dict[str, Any]] = []
        for keys, grp in panel.groupby([*group_cols, "periode_seleksi"], sort=True):
            key_tuple = keys if isinstance(keys, tuple) else (keys,)
            rec = dict(zip([*group_cols, "periode"], key_tuple))
            rec.update(summarize_group(grp))
            stats_rows.append(rec)
        sdf = pd.DataFrame(stats_rows)
        pairs: list[dict[str, Any]] = []
        for keys, grp in sdf.groupby(group_cols, sort=True):
            grp_sorted = grp.sort_values("periode").reset_index(drop=True)
            if len(grp_sorted) < 2:
                continue
            for idx in range(len(grp_sorted) - 1):
                prev_r = grp_sorted.iloc[idx]
                curr_r = grp_sorted.iloc[idx + 1]
                if prev_r["n_pg"] < min_pg_n or curr_r["n_pg"] < min_pg_n:
                    continue
                se_diff = float(
                    np.sqrt((prev_r["sd_pg"] ** 2) / prev_r["n_pg"] + (curr_r["sd_pg"] ** 2) / curr_r["n_pg"])
                )
                entry = {col: str(prev_r[col]) for col in group_cols}
                entry.update(
                    {
                        "from_periode": int(prev_r["periode"]),
                        "to_periode": int(curr_r["periode"]),
                        "n_pg_from": int(prev_r["n_pg"]),
                        "n_pg_to": int(curr_r["n_pg"]),
                        "mean_from": float(prev_r["mean_pg"]),
                        "mean_to": float(curr_r["mean_pg"]),
                        "delta_mean": float(curr_r["mean_pg"] - prev_r["mean_pg"]),
                        "se_delta_mean": se_diff,
                        "p_pg_from": float(prev_r["p_pg"]),
                        "p_pg_to": float(curr_r["p_pg"]),
                        "delta_p_pg": float(curr_r["p_pg"] - prev_r["p_pg"]),
                        "sd_from": float(prev_r["sd_pg"]),
                        "sd_to": float(curr_r["sd_pg"]),
                    }
                )
                pairs.append(entry)
        return pairs

    agency_jenjang_pairs = build_pairs(["agency", "jenjang_group"])
    agency_family_pairs = build_pairs(["agency", "jenjang_group", "job_family"])

    # Empirical estimate of cross-year shift from S-1/D-IV paired transitions (2021 -> 2024).
    s1_pairs = [p for p in agency_jenjang_pairs if p["jenjang_group"] == "S-1/D-IV"]
    s1_fam_pairs = [p for p in agency_family_pairs if p["jenjang_group"] == "S-1/D-IV"]
    if s1_pairs:
        deltas = np.array([p["delta_mean"] for p in s1_pairs], dtype=float)
        delta_mean_emp = float(np.mean(deltas))
        # Empirical RMS / SD across S-1 agency & job-family transitions (floor 5.0 to avoid underdispersion).
        fam_deltas = np.array([p["delta_mean"] for p in s1_fam_pairs], dtype=float) if s1_fam_pairs else deltas
        raw_sd = float(np.std(fam_deltas, ddof=1)) if len(fam_deltas) >= 2 else float(abs(delta_mean_emp))
        rms_shift = float(np.sqrt(np.mean(fam_deltas**2)))
        # Conservative empirical tau: max of empirical between-transition SD and 6.0 floor.
        tau_emp = float(max(raw_sd, 6.0))
    else:
        delta_mean_emp = 0.0
        rms_shift = 15.0
        tau_emp = 15.0

    return {
        "agency_jenjang_pairs": agency_jenjang_pairs,
        "agency_family_pairs": agency_family_pairs,
        "s1_summary": {
            "n_agency_pairs": len(s1_pairs),
            "n_agency_family_pairs": len(s1_fam_pairs),
            "delta_mean_unweighted": delta_mean_emp,
            "rms_shift": rms_shift,
            "empirical_tau_year": tau_emp,
        },
        "recommended": {
            "delta_year": round(delta_mean_emp, 2),
            "tau_year": round(tau_emp, 2),
        },
    }


def run_temporal_backtest_2021_to_2024(
    skd_db: Path,
    *,
    delta_year: float = 0.0,
    tau_year: float = 10.0,
    n_iterations: int = 2000,
    seed: int = 20261213,
) -> dict[str, Any]:
    """True out-of-time validation: train ONLY on 2021 S-1 Umum -> predict 2024 S-1 Umum."""
    f21, p21 = load_training_frames(skd_db, periode=2021)
    f24, p24 = load_training_frames(skd_db, periode=2024)
    if f21.empty or f24.empty:
        return {"status": "skipped", "reason": "missing 2021 or 2024 frames"}

    model_21 = fit_eb_model(f21, p21, tau_year=tau_year, training_year=2021)
    per24, _, _ = aggregate_hygiene(f24, p24, training_year=2024)
    obs24 = observed_cutoffs(per24, p24)
    eval_obs = obs24[obs24["ex_ante_competitive"]].copy().sort_values("formation_key")
    per_by_key = per24.set_index("formation_key")

    rows: list[dict[str, Any]] = []
    for idx, obs_row in enumerate(eval_obs.itertuples(index=False)):
        key = str(obs_row.formation_key)
        held = per_by_key.loc[key]
        tdf = pd.DataFrame(
            [
                {
                    "target_uuid": key,
                    "instansi": held["instansi"],
                    "jabatan": held["jabatan_formasi"],
                    "nama_pendidikan": held["pendidikan_syarat"],
                    "lokasi_formasi": held.get("lokasi_formasi", ""),
                    "kota_kab_formasi": held.get("kota_kab_formasi"),
                }
            ]
        )
        par = target_parameters(model_21, tdf)
        tier = str(par.iloc[0]["evidence_tier"])
        scen = pd.DataFrame(
            [
                {
                    "target_uuid": key,
                    "formation_key": key,
                    "instansi": held["instansi"],
                    "jabatan": held["jabatan_formasi"],
                    "lokasi_formasi": held.get("lokasi_formasi", ""),
                    "nama_pendidikan": held["pendidikan_syarat"],
                    "kuota": int(obs_row.kuota),
                    "scenario": "temporal_21_24",
                    "evidence_tier": tier,
                    "n_point": float(obs_row.n_input),
                    "n_low": float(obs_row.n_input),
                    "n_high": float(obs_row.n_input),
                }
            ]
        )
        samples: dict[str, np.ndarray] = {}
        pred = simulate_eb_cutoffs(
            scen,
            par,
            tau_year=tau_year,
            delta_year=delta_year,
            n_iterations=n_iterations,
            seed=seed + idx,
            cutoff_samples=samples,
        ).iloc[0]
        c_obs = float(obs_row.c_obs_uncond)
        rows.append(
            {
                "formation_key": key,
                "instansi": str(held["instansi"]),
                "agency_canonical": canonical_instansi(held["instansi"]),
                "paired_in_2021": tier == "Tier A",
                "evidence_tier": tier,
                "c_obs": c_obs,
                "cutoff_p05": float(pred["cutoff_p05"]),
                "cutoff_p10": float(pred["cutoff_p10"]),
                "cutoff_p50": float(pred["cutoff_p50"]),
                "cutoff_p90": float(pred["cutoff_p90"]),
                "cutoff_p95": float(pred["cutoff_p95"]),
                "crps": crps_empirical(samples[f"{key}|temporal_21_24"], c_obs),
                "bias": c_obs - float(pred["cutoff_p50"]),
            }
        )
    res_df = pd.DataFrame(rows)

    def _agg(sub: pd.DataFrame) -> dict[str, Any]:
        if sub.empty:
            return {"n": 0}
        return {
            "n": int(len(sub)),
            "coverage80": float(np.mean((sub["c_obs"] >= sub["cutoff_p10"]) & (sub["c_obs"] <= sub["cutoff_p90"]))),
            "coverage90": float(np.mean((sub["c_obs"] >= sub["cutoff_p05"]) & (sub["c_obs"] <= sub["cutoff_p95"]))),
            "bias_mean": float(sub["bias"].mean()),
            "crps_mean": float(sub["crps"].mean()),
        }

    by_agency = {
        str(inst): _agg(grp) for inst, grp in res_df.groupby("instansi", sort=True)
    }
    return {
        "status": "ok",
        "delta_year_used": float(delta_year),
        "tau_year_used": float(tau_year),
        "all_2024_ex_ante": _agg(res_df),
        "paired_agencies_2021_to_2024": _agg(res_df[res_df["paired_in_2021"]]),
        "unseen_agencies_2021_to_2024": _agg(res_df[~res_df["paired_in_2021"]]),
        "by_agency": by_agency,
    }


def render_temporal_markdown(shifts: dict[str, Any], bt_zero: dict[str, Any], bt_emp: dict[str, Any]) -> str:
    lines = [
        "# SKD — Analisis Panel Multi-Periode (2021 → 2023 → 2024) & Temporal Backtest",
        "",
        "## 1. Pergeseran Skor Berpasangan (Within-Agency, Within-Jenjang, Fresh Only)",
        "",
        "| Instansi | Jenjang | Periode | n PG Awal | n PG Akhir | Mean Awal | Mean Akhir | Δ Mean | p_PG Awal | p_PG Akhir | Δ p_PG |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in shifts["agency_jenjang_pairs"]:
        lines.append(
            f"| {r['agency']} | {r['jenjang_group']} | {r['from_periode']}→{r['to_periode']} "
            f"| {r['n_pg_from']} | {r['n_pg_to']} | {r['mean_from']:.1f} | {r['mean_to']:.1f} "
            f"| {r['delta_mean']:+.1f} | {r['p_pg_from']:.3f} | {r['p_pg_to']:.3f} | {r['delta_p_pg']:+.3f} |"
        )
    lines += [
        "",
        "## 2. Pergeseran per Rumpun Jabatan S-1/D-IV (2021 → 2024)",
        "",
        "| Instansi | Job Family | Periode | n Awal | n Akhir | Mean Awal | Mean Akhir | Δ Mean | Δ p_PG |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in shifts["agency_family_pairs"]:
        if r["jenjang_group"] != "S-1/D-IV":
            continue
        lines.append(
            f"| {r['agency']} | {r['job_family']} | {r['from_periode']}→{r['to_periode']} "
            f"| {r['n_pg_from']} | {r['n_pg_to']} | {r['mean_from']:.1f} | {r['mean_to']:.1f} "
            f"| {r['delta_mean']:+.1f} | {r['delta_p_pg']:+.3f} |"
        )
    rec = shifts["recommended"]
    s1s = shifts["s1_summary"]
    lines += [
        "",
        "## 3. Estimasi Empiris Parameter Lintas-Periode (S-1/D-IV)",
        "",
        f"- Rata-rata *score drift* ($\\hat{{\\Delta}}_{{\\text{{year}}}}$): **{rec['delta_year']:+.2f} poin** (RMS pergeseran = {s1s['rms_shift']:.2f} poin)",
        f"- Volatilitas antar-periode empiris ($\\hat{{\\tau}}_{{\\text{{year}}}}$): **{rec['tau_year']:.2f} poin**",
        "",
        "## 4. True Out-of-Time Temporal Backtest (Latih 2021 → Prediksi 2024, Ex-Ante $N/k \\ge 8$)",
        "",
        "| Konfigurasi | Subset 2024 | n | Cov80 | Cov90 | Bias (obs-P50) | CRPS |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for label, bt in [
        (f"No-drift (delta=0, tau={bt_zero.get('tau_year_used', 0):.1f})", bt_zero),
        (f"Empirical (delta={bt_emp.get('delta_year_used', 0):+.1f}, tau={bt_emp.get('tau_year_used', 0):.1f})", bt_emp),
    ]:
        for sub_name, key in [
            ("Paired agencies (2021→2024)", "paired_agencies_2021_to_2024"),
            ("Unseen agencies (2021→2024)", "unseen_agencies_2021_to_2024"),
            ("All 2024 ex-ante", "all_2024_ex_ante"),
        ]:
            m = bt.get(key, {})
            if m.get("n", 0) > 0:
                lines.append(
                    f"| {label} | {sub_name} | {m['n']} | {m['coverage80']:.3f} | {m['coverage90']:.3f} "
                    f"| {m['bias_mean']:+.1f} | {m['crps_mean']:.2f} |"
                )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-period paired shift estimator and 2021->2024 temporal backtest")
    parser.add_argument("--db", type=Path, default=DEFAULT_SKD_DB)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_TEMPORAL_JSON)
    parser.add_argument("--out-md", type=Path, default=DEFAULT_TEMPORAL_MD)
    parser.add_argument("--n-iterations", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261213)
    args = parser.parse_args()

    panel = load_multi_period_fresh_panel(args.db)
    shifts = compute_paired_shifts(panel)
    rec_delta = float(shifts["recommended"]["delta_year"])
    rec_tau = float(shifts["recommended"]["tau_year"])
    bt_zero = run_temporal_backtest_2021_to_2024(
        args.db, delta_year=0.0, tau_year=15.0, n_iterations=args.n_iterations, seed=args.seed
    )
    bt_emp = run_temporal_backtest_2021_to_2024(
        args.db, delta_year=rec_delta, tau_year=max(rec_tau, 10.0), n_iterations=args.n_iterations, seed=args.seed
    )
    payload = {"shifts": shifts, "temporal_backtest_no_drift": bt_zero, "temporal_backtest_empirical": bt_emp}
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    args.out_md.write_text(render_temporal_markdown(shifts, bt_zero, bt_emp), encoding="utf-8")
    print(json.dumps({"recommended": shifts["recommended"], "s1_summary": shifts["s1_summary"]}, indent=2))


if __name__ == "__main__":
    main()
