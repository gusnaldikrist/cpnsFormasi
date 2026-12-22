"""Interval estimates: instance ratios and formation-level allocation.

No point estimate without an interval. Formation allocation is prior-driven
until direct counts or participant lists exist; that is stated in every row.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import pandas as pd
from scipy import stats

from .allocation import (
    DEFAULT_ALLOCATION_ARTIFACT,
    EXTERNAL_TUNED_ALLOCATION_ARTIFACT,
    LEGACY_PRIOR_VERSION,
    PRIOR_VERSION,
    allocate_formation_group,
    is_experimental_prior_version,
    load_prior_artifact,
)
from .ext2026_v4 import DEFAULT_EXT2026_V4_ARTIFACT
from .gbdt import DEFAULT_GBDT_ARTIFACT
from .supply import build_cross_agency_quota_table
from .config import ESTIMATE_DIR, REPO_ROOT, latest_official_snapshot
from .store import connect, finish_run, start_run


def validate_prior_track(
    prior: dict | None,
    *,
    output_dir: Path,
    allow_experimental_dual_track: bool,
    default_estimate_dir: Path = ESTIMATE_DIR,
) -> str:
    """Guard experimental dual-track artifacts from contaminating BKN-only outputs."""
    if prior is None:
        return "legacy_fallback"
    if is_experimental_prior_version(prior.get("version")):
        if not allow_experimental_dual_track:
            raise ValueError(
                f"{prior.get('version')} is experimental dual-track; pass "
                "--allow-experimental-dual-track with a separate --out directory"
            )
        if output_dir.resolve() == default_estimate_dir.resolve():
            raise ValueError(
                "experimental dual-track estimate must use a separate --out directory "
                "(not data/estimates)"
            )
        return "experimental_dual_track_ext2026"
    return "official"


def split_formations_by_aggregate_coverage(
    formations: pd.DataFrame, covered_instansi: set[str]
) -> tuple[pd.DataFrame, list[str]]:
    """Keep only instansi with an official aggregate; flag the rest explicitly.

    Formations whose instansi has no official applicant total (e.g. an
    agency captured after the aggregate snapshot) cannot be allocated
    honestly, so they are excluded and reported instead of crashing or
    being filled with invented numbers.
    """
    covered = formations[formations["instansi"].isin(covered_instansi)]
    skipped = sorted(set(formations["instansi"].astype(str)) - set(covered_instansi))
    return covered.copy(), skipped


def instance_interval(n: int, q: int) -> tuple[float, float]:
    """Jeffreys Gamma-Poisson interval for a rate, scaled by quota."""
    if q <= 0:
        return (math.nan, math.nan)
    low = 0.0 if n == 0 else stats.gamma.ppf(0.025, n + 0.5, scale=1.0) / q
    high = stats.gamma.ppf(0.975, n + 0.5, scale=1.0) / q
    return float(low), float(high)


def cell(value: object) -> str:
    return str(value).replace("|", "\\|")


def markdown_table(frame: pd.DataFrame, columns: list[str]) -> str:
    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join(["---"] * len(columns)) + "|"]
    for row in frame[columns].itertuples(index=False):
        lines.append("| " + " | ".join(cell(value) for value in row) + " |")
    return "\n".join(lines)


def render_markdown(summary: dict, instance: pd.DataFrame, candidates: pd.DataFrame) -> str:
    loose = instance.head(8).copy()
    tight = instance.tail(8).iloc[::-1].copy()
    for frame in (loose, tight):
        frame["ratio_ci"] = frame.apply(
            lambda row: f"{row['ratio']:.2f} ({row['ratio_low']:.2f}–{row['ratio_high']:.2f})", axis=1
        )
    short = candidates.head(15).copy()
    short["n_ci"] = short.apply(lambda row: f"{row['ci_low']:.0f}–{row['ci_high']:.0f}", axis=1)
    short["ratio_ci"] = short.apply(
        lambda row: f"{row['ratio_low']:.2f}–{row['ratio_high']:.2f}", axis=1
    )

    projection = ESTIMATE_DIR / "projection.json"
    if projection.exists():
        projected = json.loads(projection.read_text())
        projection_block = "\n".join(
            [
                f"- Skenario linear: **{projected['scenario_low_linear']:,}**",
                f"- Skenario eksponensial/cap: **{projected['scenario_mid']:,}**",
            ]
        )
    else:
        projection_block = "Belum dihitung; jalankan `make project`."

    return f"""# Ringkasan hasil estimasi

- Run: `{summary['run_id']}`
- As-of: `{summary['as_of_wib']}` (fase pendaftaran)
- Profil: `{summary['profile']}`
- Metode: `{summary['method']}`
- Prior alokasi: `{summary.get('prior_version', PRIOR_VERSION)}`
- Rasio nasional (instansi beragregat resmi): **{summary['national_ratio']:.2f}** pelamar/kursi
- Kandidat shortlist: {summary['candidates']}; berstatus serial: {summary['serial']}

> Angka per formasi adalah **alokasi prior**, bukan angka BKN per formasi. Semua baris wajib dibaca dengan interval.

## Instansi paling longgar (resmi, {summary['as_of_wib']})

{markdown_table(loose, ['instansi', 'jumlah', 'pemilih_formasi', 'ratio_ci'])}

## Instansi paling ketat

{markdown_table(tight, ['instansi', 'jumlah', 'pemilih_formasi', 'ratio_ci'])}

## Shortlist formasi ({summary['profile']}, maks. {summary['per_instansi']} per instansi)

{markdown_table(short, ['rank_low', 'instansi', 'nama_jabatan', 'lokasi_formasi', 'kuota', 'n_ci', 'ratio_ci', 'status'])}

## Proyeksi total nasional ke 21 Des 2026 23.59 WIB

{projection_block}

## Kondisi batal

Snapshot >72 jam, lonjakan >2x median instansi, kuota/definisi berubah, invariant merah, formasi ditutup, atau kalibrasi gagal.
"""


def main() -> None:
    latest = latest_official_snapshot()
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=Path, default=REPO_ROOT / "data" / "cpns.duckdb")
    parser.add_argument("--as-of", default=str(latest["as_of_wib"]))
    parser.add_argument("--expected-pemilih", type=int, default=int(latest["total_pemilih"]))
    parser.add_argument("--expected-submit", type=int, default=int(latest["total_submit"]))
    parser.add_argument("--profile-education", default="S-1")
    parser.add_argument("--profile-jenis", default="UMUM")
    parser.add_argument("--top", type=int, default=30)
    parser.add_argument("--per-instansi", type=int, default=3, help="batasi kandidat per instansi agar tabel beragam")
    parser.add_argument("--concentration", type=float, default=1.0, help="prior strength in units of instance total")
    parser.add_argument(
        "--prior-artifact",
        type=Path,
        default=None,
        help="allocation reference artifact (default: official 3.0.0; ext2026 with --prior-track ext2026)",
    )
    parser.add_argument(
        "--prior-track",
        choices=("official", "official-v3", "ext2026", "ext2026-v3"),
        default="official",
        help="official BKN-only (4.0.0 Residual GBDT if promoted, else 3.0.0), official-v3 (archived 3.0.0), or experimental ext2026/ext2026-v3",
    )
    parser.add_argument(
        "--allow-experimental-dual-track",
        action="store_true",
        help="required to use experimental ext2026 artifacts with a separate --out directory",
    )
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--out", type=Path, default=ESTIMATE_DIR)
    args = parser.parse_args()

    prior_path = args.prior_artifact
    if prior_path is None:
        if args.prior_track == "ext2026":
            prior_path = (
                DEFAULT_EXT2026_V4_ARTIFACT
                if DEFAULT_EXT2026_V4_ARTIFACT.exists()
                else EXTERNAL_TUNED_ALLOCATION_ARTIFACT
            )
        elif args.prior_track == "ext2026-v3":
            prior_path = EXTERNAL_TUNED_ALLOCATION_ARTIFACT
        elif args.prior_track == "official-v3":
            prior_path = DEFAULT_ALLOCATION_ARTIFACT
        else:
            candidate_v4 = load_prior_artifact(DEFAULT_GBDT_ARTIFACT)
            if (
                candidate_v4 is not None
                and candidate_v4.get("promotion_status") == "promoted"
            ):
                prior_path = DEFAULT_GBDT_ARTIFACT
            else:
                prior_path = DEFAULT_ALLOCATION_ARTIFACT
    prior = load_prior_artifact(prior_path)
    try:
        prior_track = validate_prior_track(
            prior,
            output_dir=args.out,
            allow_experimental_dual_track=args.allow_experimental_dual_track,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    prior_version = str(prior["version"]) if prior is not None else LEGACY_PRIOR_VERSION

    con = connect(args.db)
    formations = con.execute(
        """
        SELECT formation_key, instansi, nama_jabatan, lokasi_formasi,
               jenis_formasi, nama_pendidikan, group_pendidikan, jumlah
        FROM v_latest_formation
        WHERE jumlah > 0
        """
    ).df()
    if formations.empty:
        raise SystemExit("tidak ada formasi; jalankan ingest dulu")

    aggregates = con.execute(
        """
        SELECT instansi, metric, value
        FROM official_aggregate
        WHERE as_of_wib = ? AND level = 'instansi'
        """,
        [args.as_of],
    ).df()
    if aggregates.empty:
        raise SystemExit(f"tidak ada agregat resmi pada {args.as_of}")
    pivot = aggregates.pivot(index="instansi", columns="metric", values="value").reset_index()
    if "pemilih_formasi" not in pivot or "submit" not in pivot:
        raise SystemExit("agregat harus punya pemilih_formasi dan submit")

    quotas = formations.groupby("instansi", as_index=False)["jumlah"].sum()
    instance = pivot.merge(quotas, on="instansi", how="left", validate="one_to_one")
    if instance["jumlah"].isna().any():
        raise SystemExit(f"instansi tanpa kuota: {instance.loc[instance['jumlah'].isna(), 'instansi'].tolist()}")
    if int(instance["pemilih_formasi"].sum()) != args.expected_pemilih:
        raise SystemExit("total pemilih tidak sama dengan rilis resmi")
    if int(instance["submit"].sum()) != args.expected_submit:
        raise SystemExit("total submit tidak sama dengan rilis resmi")

    covered_instansi = set(instance["instansi"].astype(str))
    formations_all = formations
    formations, skipped_instansi = split_formations_by_aggregate_coverage(formations, covered_instansi)
    print(
        json.dumps(
            {
                "instansi_without_aggregate": skipped_instansi,
                "formations_without_aggregate": int(len(formations_all) - len(formations)),
            }
        )
    )

    interval = instance.apply(lambda row: instance_interval(int(row["pemilih_formasi"]), int(row["jumlah"])), axis=1)
    instance["ratio"] = instance["pemilih_formasi"] / instance["jumlah"]
    instance["ratio_low"] = [pair[0] for pair in interval]
    instance["ratio_high"] = [pair[1] for pair in interval]
    instance = instance.sort_values("ratio")
    instance["rank"] = range(1, len(instance) + 1)

    run_id = start_run(con, "estimate", args.as_of)
    inputs = formations.sort_values("formation_key").to_csv(index=False) + args.as_of + str(args.concentration)
    if prior is not None:
        inputs += prior_version + hashlib.sha256(prior_path.read_bytes()).hexdigest()
    inputs_hash = hashlib.sha256(inputs.encode()).hexdigest()

    quota_context = build_cross_agency_quota_table(formations_all)
    estimates: list[dict] = []
    for instansi, group in formations.groupby("instansi", sort=False):
        total = int(instance.loc[instance["instansi"] == instansi, "pemilih_formasi"].iloc[0])
        allocated = allocate_formation_group(
            group,
            total,
            prior_artifact=prior,
            concentration=args.concentration,
            quota_context=quota_context,
        )
        for row, p, lo, hi in zip(
            group.itertuples(index=False),
            allocated["point"].to_numpy(),
            allocated["ci_low"].to_numpy(),
            allocated["ci_high"].to_numpy(),
        ):
            estimates.append(
                {
                    "run_id": run_id,
                    "formation_key": row.formation_key,
                    "estimand": "pemilih_formasi",
                    "as_of_wib": args.as_of,
                    "point": float(p),
                    "ci_low": float(lo),
                    "ci_high": float(hi),
                    "method": "allocation",
                    "inputs_hash": inputs_hash,
                    "prior_version": prior_version,
                    "instansi": row.instansi,
                    "nama_jabatan": row.nama_jabatan,
                    "lokasi_formasi": row.lokasi_formasi,
                    "jenis_formasi": row.jenis_formasi,
                    "nama_pendidikan": row.nama_pendidikan,
                    "kuota": int(row.jumlah),
                }
            )

    estimates_frame = pd.DataFrame(estimates)
    estimates_frame["ratio_point"] = estimates_frame["point"] / estimates_frame["kuota"]
    estimates_frame["ratio_low"] = estimates_frame["ci_low"] / estimates_frame["kuota"]
    estimates_frame["ratio_high"] = estimates_frame["ci_high"] / estimates_frame["kuota"]

    con.executemany(
        """
        INSERT INTO estimate
            (run_id, formation_key, estimand, as_of_wib, point, ci_low, ci_high,
             method, inputs_hash, prior_version)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        estimates_frame[
            [
                "run_id",
                "formation_key",
                "estimand",
                "as_of_wib",
                "point",
                "ci_low",
                "ci_high",
                "method",
                "inputs_hash",
                "prior_version",
            ]
        ].itertuples(index=False, name=None),
    )

    candidates = estimates_frame[
        estimates_frame["jenis_formasi"].str.upper().str.contains(args.profile_jenis.upper(), regex=False)
        & estimates_frame["nama_pendidikan"].str.upper().str.contains(args.profile_education.upper(), regex=False)
    ].copy()
    candidates = candidates.sort_values(["ratio_high", "kuota"], ascending=[True, False])
    if args.per_instansi > 0:
        candidates = candidates.groupby("instansi", sort=False, group_keys=False).head(args.per_instansi)
    candidates = candidates.head(args.top).reset_index(drop=True)
    candidates["rank_low"] = range(1, len(candidates) + 1)
    floor_high = -math.inf
    statuses: list[str] = []
    for row in candidates.itertuples():
        statuses.append("serial" if row.ratio_low < floor_high else "estimated")
        floor_high = max(floor_high, row.ratio_high)
    candidates["status"] = statuses
    candidates["kill_condition"] = (
        "snapshot >72 jam; lonjakan >2x median instansi; kuota/definisi berubah; invariant merah"
    )

    con.executemany(
        """
        INSERT INTO decision
            (run_id, rank_low, formation_key, kuota, n_point, n_low, n_high,
             ratio_point, ratio_low, ratio_high, method, status, as_of_wib, kill_condition)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        candidates[
            [
                "run_id",
                "rank_low",
                "formation_key",
                "kuota",
                "point",
                "ci_low",
                "ci_high",
                "ratio_point",
                "ratio_low",
                "ratio_high",
                "method",
                "status",
                "as_of_wib",
                "kill_condition",
            ]
        ].itertuples(index=False, name=None),
    )

    args.out.mkdir(parents=True, exist_ok=True)
    instance.to_csv(args.out / "instance_ratio.csv", index=False)
    candidates.to_csv(args.out / "decision_table.csv", index=False)
    estimates_frame.drop(columns=["instansi", "nama_jabatan", "lokasi_formasi", "jenis_formasi", "nama_pendidikan", "kuota"]).to_csv(
        args.out / "estimates_all.csv", index=False
    )
    summary = {
        "run_id": run_id,
        "as_of_wib": args.as_of,
        "profile": f"{args.profile_education}/{args.profile_jenis}",
        "candidates": len(candidates),
        "instansi_without_aggregate": skipped_instansi,
        "formations_without_aggregate": int(len(formations_all) - len(formations)),
        "serial": statuses.count("serial"),
        "per_instansi": args.per_instansi,
        "national_ratio": args.expected_pemilih / int(formations["jumlah"].sum()),
        "method": "allocation (prior-driven); no direct formation counts",
        "prior_version": prior_version,
        "prior_track": prior_track,
        "prior_artifact": str(prior_path) if prior is not None else None,
        "overdispersion_q_low": (
            float(prior["overdispersion"]["q_low"]) if prior is not None else None
        ),
        "overdispersion_q_high": (
            float(prior["overdispersion"]["q_high"]) if prior is not None else None
        ),
        "overdispersion_stratified": bool(
            prior is not None and isinstance(prior["overdispersion"].get("strata"), dict)
        ),
        "overdispersion_strata": (
            len(prior["overdispersion"]["strata"])
            if prior is not None and isinstance(prior["overdispersion"].get("strata"), dict)
            else 0
        ),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (args.out / "summary.md").write_text(render_markdown(summary, instance, candidates), encoding="utf-8")
    finish_run(con, run_id, inputs_hash)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
