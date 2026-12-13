"""EDA report over historical strata used by the EB model (ticket 03)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .constants import DEFAULT_SKD_DB, PG_FLOOR, PG_TKP, PG_TIU, PG_TWK
from .model_eb import aggregate_hygiene, canonical_instansi, classify_job_family, load_training_frames, render_eda_markdown


def agency_grouping(formations: pd.DataFrame) -> pd.Series:
    """Agency lineage key: kode_instansi when present, else canonical name.

    Renamed ministries (e.g. Kemendikbud → Kemendikbudristek) share one BKN
    agency code across years, so the code keeps their cross-year drift
    comparable; the canonical name is the fallback for code-less rows.
    """
    codes = formations["kode_instansi"].fillna("").astype(str).str.strip()
    fallback = formations["instansi"].map(canonical_instansi)
    return codes.where(codes != "", fallback)


def cross_year_markdown(formations: pd.DataFrame, participants: pd.DataFrame) -> str:
    """Empirical cross-year drift per agency with >=2 exam years (S-1 UMUM)."""
    if "exam_year" not in formations.columns or formations["exam_year"].nunique() < 2:
        return ""
    agency_key = agency_grouping(formations)
    years_by_agency = pd.DataFrame({"agency": agency_key, "year": formations["exam_year"]})
    years_per_agency = years_by_agency.groupby("agency")["year"].nunique()
    multi_year = set(years_per_agency[years_per_agency >= 2].index)
    if not multi_year:
        return ""
    scoped = formations[
        formations["jenis_formasi"].astype(str).str.upper().eq("UMUM")
        & formations["jenjang_pendidikan"].astype(str).str.upper().str.contains("S-1", regex=False)
        & agency_key.isin(multi_year)
    ].copy()
    if scoped.empty:
        return ""
    scoped["job_family"] = scoped["jabatan_formasi"].map(classify_job_family)
    scoped["agency"] = agency_key.loc[scoped.index]
    display_name = (
        scoped.sort_values("exam_year")
        .groupby("agency")["instansi"].last()
        .map(canonical_instansi)
        .to_dict()
    )
    exam_by_key = scoped.set_index("formation_key")["exam_year"].to_dict()
    family_by_key = scoped.set_index("formation_key")["job_family"].to_dict()
    agency_by_key = scoped.set_index("formation_key")["agency"].to_dict()
    rows = participants[participants["formation_key"].isin(exam_by_key)].copy()
    rows["exam_year"] = rows["formation_key"].map(exam_by_key)
    rows["job_family"] = rows["formation_key"].map(family_by_key)
    rows["agency"] = rows["formation_key"].map(agency_by_key)
    current = rows[pd.to_numeric(rows["tahun_skd"], errors="coerce") == rows["exam_year"]].copy()
    current["hadir"] = current["keterangan"].fillna("").astype(str).str.strip().str.upper() != "TH"
    current["is_pg"] = (
        current["hadir"]
        & current[["twk", "tiu", "tkp", "total"]].notna().all(axis=1)
        & (current["twk"] >= PG_TWK)
        & (current["tiu"] >= PG_TIU)
        & (current["tkp"] >= PG_TKP)
        & (current["total"] >= PG_FLOOR)
    )
    lines = [
        "## Cross-year drift empiris antar-tahun ujian (S-1 UMUM)",
        "",
        "Instansi (linage kode BKN) dengan >=2 tahun ujian dalam korpus; peserta "
        "memakai tahun ujian file-nya sendiri (`tahun_skd == exam_year`).",
        "",
        "| Tahun ujian | Instansi | Family | Formasi | Peserta | p_hadir | p_PG | PG n | PG mean | PG median |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    means: dict[tuple[str, float, str], float] = {}
    formation_counts = scoped.groupby(["agency", "exam_year", "job_family"]).size().to_dict()
    for (agency, year, family), group in current.groupby(["agency", "exam_year", "job_family"], sort=True):
        pg = group.loc[group["is_pg"], "total"]
        hadir_n = int(group["hadir"].sum())
        means[(agency, float(year), str(family))] = float(pg.mean()) if len(pg) else float("nan")
        label = display_name.get(str(agency), str(agency))
        lines.append(
            f"| {int(year)} | {label} | {family} | {int(formation_counts.get((agency, year, family), 0))} "
            f"| {len(group)} | {hadir_n / len(group) if len(group) else float('nan'):.3f} "
            f"| {len(pg) / hadir_n if hadir_n else float('nan'):.3f} | {len(pg)} "
            f"| {pg.mean() if len(pg) else float('nan'):.1f} | {pg.median() if len(pg) else float('nan'):.1f} |"
        )
    lines += ["", "Drift mean skor PG per family (tahun ujian pertama → terakhir instansi):", ""]
    by_agency_family: dict[tuple[str, str], list[tuple[float, float]]] = {}
    for (agency, year, family), value in means.items():
        if np.isfinite(value):
            by_agency_family.setdefault((agency, family), []).append((year, value))
    for (agency, family), pairs in sorted(by_agency_family.items()):
        if len(pairs) < 2:
            continue
        pairs.sort()
        (year_first, before), (year_last, after) = pairs[0], pairs[-1]
        label = display_name.get(agency, agency)
        lines.append(
            f"- {label} / {family}: **{after - before:+.1f} poin** "
            f"({int(year_first)} → {int(year_last)}: {before:.1f} → {after:.1f})"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render SKD strata EDA audit (2024-only hygiene)")
    parser.add_argument("--db", type=Path, default=DEFAULT_SKD_DB)
    parser.add_argument("--out", type=Path, default=DEFAULT_SKD_DB.with_name("eda_audit.md"))
    args = parser.parse_args()

    formations, participants = load_training_frames(args.db)
    per_formation, pg_scores, audit = aggregate_hygiene(formations, participants)
    markdown = render_eda_markdown(per_formation, pg_scores, audit)
    cross_year = cross_year_markdown(formations, participants)
    if cross_year:
        markdown = markdown.rstrip() + "\n\n" + cross_year
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(markdown, encoding="utf-8")
    print(json.dumps({"out": str(args.out), **audit}, indent=2))


if __name__ == "__main__":
    main()
