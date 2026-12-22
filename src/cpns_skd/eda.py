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


RATIO_BIN_EDGES = (5.0, 10.0, 20.0, 40.0, 80.0, 150.0)
RATIO_BIN_LABELS = ("<5x", "5-10x", "10-20x", "20-40x", "40-80x", "80-150x", ">150x")


def is_sma_level(jenjang: object) -> bool:
    """True for SMA/SLTA/SMK-level formation nomenclatures, any spelling.

    Normalizes separators/spaces first (``SLTA, SMK`` -> ``SLTA/SMK``) so every
    observed variant (``SMA``, ``SLTA/SMA``, ``SLTA/SMA/SMK``, ``SLTA, SMK``)
    matches, without matching higher levels that merely contain those tokens
    inside other words -- the raw ``jenjang_pendidikan`` vocabulary is closed,
    so a token check on the normalized string is sufficient and auditable.
    """
    normalized = str(jenjang).upper().replace(" ", "").replace(",", "/")
    return "SMA" in normalized or "SLTA" in normalized or "SMK" in normalized


def ratio_bin(ratio: float) -> str:
    """Applicant-per-seat bin label, e.g. ``10-20x`` (lower edge inclusive)."""
    value = float(ratio)
    for edge, label in zip(RATIO_BIN_EDGES, RATIO_BIN_LABELS, strict=False):
        if value < edge:
            return label
    return RATIO_BIN_LABELS[-1]


def cutoff_by_ratio(
    per_formation: pd.DataFrame,
    pg_scores: dict[str, np.ndarray],
    *,
    family: str = "pustakawan",
) -> pd.DataFrame:
    """Actual 2024 SKB-entry cutoff by applicant-per-seat ratio, one row per bin.

    ``per_formation`` must come from :func:`aggregate_hygiene` (fresh-year
    counts only). The actual cutoff of a formation is the minimum PG score
    among its SKB participants, i.e. the ``3k``-th order statistic when the
    formation is competitive (``M > 3k``). Censored formations (``M <= 3k``,
    or no PG participant at all) have no binding cutoff: their ranking
    cutoff is floored at the passing-grade total (:data:`PG_FLOOR`) for the
    ``*_311`` columns, and they are excluded from the ``*_kompetitif``
    columns instead of being silently treated as a 311 cutoff.

    ``n`` counts every formation in the bin (including zero-applicant ones,
    ratio 0 -> ``<5x``); ``n_tanpa_pg`` counts formations with no PG
    participant, whose cutoff is unobserved rather than 311.
    """
    scoped = per_formation.copy()
    if family.lower() == "sma":
        scoped = scoped[scoped["jenjang_pendidikan"].map(is_sma_level)]
    elif "job_family" in scoped.columns:
        scoped = scoped[scoped["job_family"].astype(str).str.lower() == family.lower()]
    scoped["ratio"] = scoped["kuota_formasi"].astype(float).replace(0, np.nan)
    scoped = scoped[scoped["ratio"].notna()]
    scoped["ratio"] = scoped["n_peserta_2024"].astype(float) / scoped["ratio"]
    scoped["bin_"] = scoped["ratio"].map(ratio_bin)
    scoped["censored_"] = scoped["n_pg_2024"].astype(int) <= 3 * scoped["kuota_formasi"].astype(int)
    scoped["cutoff_actual"] = np.nan
    scoped["pg_mean"] = np.nan
    for idx, row in scoped.iterrows():
        key = str(row["formation_key"])
        scores = np.sort(np.asarray(pg_scores.get(key, []), dtype=float))
        if len(scores) == 0:
            continue
        scoped.at[idx, "pg_mean"] = float(scores.mean())
        if not bool(row["censored_"]):
            scoped.at[idx, "cutoff_actual"] = float(scores[-3 * int(row["kuota_formasi"])])

    def _fmt(values: pd.Series) -> str:
        clean = pd.to_numeric(values, errors="coerce").dropna()
        return f"{clean.median():.0f}" if len(clean) else "-"

    rows: list[dict[str, object]] = []
    for label in RATIO_BIN_LABELS:
        group = scoped[scoped["bin_"] == label]
        if group.empty:
            continue
        competitive = group.loc[~group["censored_"], "cutoff_actual"]
        floored = group["cutoff_actual"].fillna(PG_FLOOR)
        pg_weighted = (
            float(np.average(group["pg_mean"].dropna(), weights=group.loc[group["pg_mean"].notna(), "n_pg_2024"]))
            if group["pg_mean"].notna().any()
            else float("nan")
        )
        rows.append(
            {
                "rasio_pelamar_per_kursi": label,
                "n_formasi": int(len(group)),
                "n_kompetitif": int((~group["censored_"]).sum()),
                "n_tanpa_pg": int((group["n_pg_2024"].astype(int) == 0).sum()),
                "pct_censored": float(group["censored_"].mean() * 100),
                "rata_rata_skor_pg": pg_weighted,
                "median_cutoff_311": _fmt(floored),
                "p80_cutoff_311": f"{floored.quantile(0.8):.0f}" if len(floored) else "-",
                "median_cutoff_kompetitif": _fmt(competitive),
                "p80_cutoff_kompetitif": f"{competitive.quantile(0.8):.0f}" if len(competitive.dropna()) else "-",
            }
        )
    return pd.DataFrame(rows)


def render_cutoff_markdown(
    table: pd.DataFrame, *, family: str = "pustakawan", header_lines: list[str] | None = None
) -> str:
    """Markdown rendering of :func:`cutoff_by_ratio` with censored caveats."""
    title = family if "/" in family else family.title()
    lines = [
        f"# Cutoff Aktual SKD 2024 — {title} per Rasio Pelamar/Kursi",
        "",
        "Cutoff aktual = skor PG terendah peserta SKB (statistik urut ke-3k). "
        "Formasi censored (jumlah lolos PG \u2264 3k) tidak punya cutoff mengikat: "
        "kolom `_311` mem-floor mereka ke 311, kolom `_kompetitif` mengecualikannya. "
        "Rasio memakai peserta 2024 (``tahun_skd == 2024``) per kuota.",
        "",
    ]
    if header_lines:
        lines += header_lines + [""]
    header = (
        "| Rasio Pelamar/Kursi | Formasi | Kompetitif | Tanpa PG | Censored % | "
        "Rata-rata Skor PG | Median Batas Lolos (311) | Batas Aman 80% (311) | "
        "Median Kompetitif | Batas Aman 80% Kompetitif |"
    )
    lines += [header, "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in table.itertuples(index=False):
        pg_mean = f"{row.rata_rata_skor_pg:.1f}" if np.isfinite(row.rata_rata_skor_pg) else "-"
        lines.append(
            f"| {row.rasio_pelamar_per_kursi} | {row.n_formasi} | {row.n_kompetitif} | {row.n_tanpa_pg} "
            f"| {row.pct_censored:.0f}% | {pg_mean} | {row.median_cutoff_311} | {row.p80_cutoff_311} "
            f"| {row.median_cutoff_kompetitif} | {row.p80_cutoff_kompetitif} |"
        )
    lines.append("")
    return "\n".join(lines)


def fresh_year_aggregates(
    formations: pd.DataFrame,
    participants: pd.DataFrame,
    *,
    training_year: int = 2024,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Fresh-year per-formation aggregates for ANY formation subset.

    Same hygiene as :func:`aggregate_hygiene` (``tahun_skd == training_year``
    only, PG by KepmenPAN-RB subtest rule) but without the S-1/UMUM training
    filter, so non-S-1 universes (e.g. SMA/SLTA level) reuse the exact same
    cutoff definition. Carry-over rows stay excluded from every count.
    """
    scoped_formations = formations.copy()
    keys = set(scoped_formations["formation_key"].astype(str))
    scoped = participants[participants["formation_key"].astype(str).isin(keys)].copy()
    is_fresh = pd.to_numeric(scoped["tahun_skd"], errors="coerce") == training_year
    keterangan = scoped["keterangan"].fillna("").astype(str).str.strip().str.upper()
    hadir = (keterangan != "TH") & is_fresh
    hadir = hadir | ((keterangan == "") & is_fresh & scoped["total"].notna())
    scores_present = scoped[["twk", "tiu", "tkp", "total"]].notna().all(axis=1)
    is_pg = (
        is_fresh
        & keterangan.ne("TH")
        & scores_present
        & (scoped["twk"] >= PG_TWK)
        & (scoped["tiu"] >= PG_TIU)
        & (scoped["tkp"] >= PG_TKP)
        & (scoped["total"] >= PG_FLOOR)
    )
    scoped = scoped.assign(_is_fresh=is_fresh, _hadir=hadir, _is_pg=is_pg)
    grouped = scoped.groupby("formation_key", sort=False).agg(
        n_peserta_2024=("_is_fresh", "sum"),
        n_hadir_2024=("_hadir", "sum"),
        n_pg_2024=("_is_pg", "sum"),
    )
    per_formation = scoped_formations.merge(grouped, on="formation_key", how="left")
    for column in ("n_peserta_2024", "n_hadir_2024", "n_pg_2024"):
        per_formation[column] = per_formation[column].fillna(0).astype(int)
    pg_scores: dict[str, np.ndarray] = {}
    for key, group in scoped.loc[scoped["_is_pg"], ["formation_key", "total"]].groupby("formation_key", sort=False):
        pg_scores[str(key)] = group["total"].to_numpy(dtype=float)
    return per_formation, pg_scores


def _cutoff_main() -> None:
    parser = argparse.ArgumentParser(description="Render actual 2024 cutoff by applicant ratio (Pustakawan)")
    parser.add_argument("--db", type=Path, default=DEFAULT_SKD_DB)
    parser.add_argument("--out-md", type=Path, default=DEFAULT_SKD_DB.with_name("cutoff_2024_pustakawan.md"))
    parser.add_argument("--out-csv", type=Path, default=DEFAULT_SKD_DB.with_name("cutoff_2024_pustakawan.csv"))
    parser.add_argument("--family", default="pustakawan")
    args = parser.parse_args()

    formations, participants = load_training_frames(args.db)
    if args.family.lower() == "sma":
        per_formation, pg_scores = fresh_year_aggregates(
            formations[
                (formations["exam_year"] == 2024)
                & (formations["jenis_formasi"].astype(str).str.strip().str.upper() == "UMUM")
                & formations["jenjang_pendidikan"].map(is_sma_level)
            ],
            participants,
        )
        family_rows = per_formation
        variants = family_rows["jenjang_pendidikan"].value_counts().to_dict()
        header_lines = [
            "- Universe: formasi jenjang SMA/SLTA/SMK (nomenklatur apa pun) UMUM, ujian 2024 "
            f"({len(family_rows)} formasi; {int((family_rows['n_pg_2024'].astype(int) > 0).sum())} punya >=1 peserta PG).",
            f"- Varian nomenklatur jenjang: {variants}.",
        ]
        render_family = "SMA/SLTA"
    else:
        per_formation, pg_scores, audit = aggregate_hygiene(formations, participants)
        family_rows = per_formation[per_formation["job_family"].astype(str).str.lower() == args.family.lower()]
        header_lines = [
            f"- Universe: formasi `job_family == {args.family}` UMUM S-1/D-IV, ujian 2024 "
            f"({len(family_rows)} formasi; {int((family_rows['n_pg_2024'].astype(int) > 0).sum())} punya >=1 peserta PG).",
            f"- Korpus latih total (S-1 UMUM 2024): {audit['n_formasi_train']} formasi, "
            f"{audit['n_formasi_censored_hist']} censored historis.",
        ]
        render_family = args.family
    table = cutoff_by_ratio(per_formation, pg_scores, family=args.family)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(
        render_cutoff_markdown(table, family=render_family, header_lines=header_lines), encoding="utf-8"
    )
    table.to_csv(args.out_csv, index=False)
    print(json.dumps({"out_md": str(args.out_md), "out_csv": str(args.out_csv)}, indent=2))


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


def cutoff_entrypoint() -> None:
    """Console entry for ``python -m cpns_skd.eda_cutoff`` (see Makefile)."""
    _cutoff_main()


if __name__ == "__main__":
    main()
