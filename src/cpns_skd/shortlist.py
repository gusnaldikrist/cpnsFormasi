"""Conservative decision shortlist and vault export (ticket 06).

Ranking is deliberately pessimistic: targets are ordered by their
*Stress/High* (or FinalBKN) pass probability at the reference score, and a
candidate is flagged ``serial`` whenever its 80% cutoff interval overlaps
the widest upper bound seen among better-ranked candidates -- adjacent
ranks with overlapping intervals cannot be confidently ordered.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from .constants import (
    DEFAULT_JOIN_AUDIT_JSON,
    DEFAULT_PREDICTIONS_2026,
    DEFAULT_PROJECTION_JSON,
    PG_FLOOR,
    PG_TKP,
    PG_TIU,
    PG_TWK,
    SCENARIO_BASE,
    SCENARIO_FINAL_BKN,
    SCENARIO_STRESS,
)

DEFAULT_BACKTEST_REPORT = DEFAULT_PREDICTIONS_2026.with_name("backtest_report.json")
DEFAULT_SUMMARY = DEFAULT_PREDICTIONS_2026.with_name("summary.md")
DEFAULT_VAULT_OUT = (
    Path.home() / "vault" / "01-Projects" / "CPNS" / "04-Formasi" / "Prediksi-SKD-2026.md"
)

_MAGNET_PTN_KEYWORDS = (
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


def detect_allocation_risk(instansi: Any, lokasi_formasi: Any) -> str:
    """Flag units where uniform prior allocation likely underestimates demand."""
    inst_upper = str(instansi or "").upper()
    loc_upper = str(lokasi_formasi or "").upper()
    if "PENDIDIKAN TINGGI" in inst_upper and any(kw in loc_upper for kw in _MAGNET_PTN_KEYWORDS):
        return "magnet_ptn_jawa"
    return "-"


def build_shortlist_table(predictions: pd.DataFrame, reference_score: int = 420) -> pd.DataFrame:
    """Rank targets conservatively and flag overlapping intervals as serial."""
    prob_column = f"p_lolos_{reference_score}"
    if prob_column not in predictions.columns:
        raise ValueError(f"predictions missing reference pass-probability column {prob_column}")
    conservative = predictions[
        predictions["scenario"].isin([SCENARIO_STRESS, SCENARIO_FINAL_BKN])
    ].copy()
    if conservative.empty:
        raise ValueError("no Stress/High or FinalBKN scenario rows in predictions")

    base_rows = predictions[predictions["scenario"] == SCENARIO_BASE].set_index("target_uuid")
    conservative["n_base"] = conservative["target_uuid"].map(base_rows["n_point"])
    conservative["n_stress"] = conservative["n_point"]
    conservative["risiko_alokasi"] = [
        detect_allocation_risk(inst, loc)
        for inst, loc in zip(conservative["instansi"], conservative["lokasi_formasi"])
    ]

    use_personal_rank = (
        "p_lolos_personal" in conservative.columns and conservative["p_lolos_personal"].notna().all()
    )
    sort_prob_column = "p_lolos_personal" if use_personal_rank else prob_column
    conservative["_rank_prob_col"] = sort_prob_column

    ranked = conservative.sort_values(
        by=[sort_prob_column, "cutoff_p90", "instansi", "jabatan", "lokasi_formasi"],
        ascending=[False, True, True, True, True],
    ).reset_index(drop=True)
    ranked["rank"] = range(1, len(ranked) + 1)

    statuses: list[str] = []
    widest_upper = float("-inf")
    for row in ranked.itertuples(index=False):
        record = row._asdict()
        statuses.append("serial" if float(record["cutoff_p10"]) < widest_upper else "solid")
        widest_upper = max(widest_upper, float(record["cutoff_p90"]))
    ranked["status"] = statuses
    return ranked


def _snapshot_banner(snapshot_info: dict[str, Any]) -> list[str]:
    lines: list[str] = []
    age_hours = snapshot_info.get("age_hours")
    if age_hours is not None and snapshot_info.get("registration_open") and age_hours > 72:
        lines.append(
            f"- ⚠️ **Snapshot estimasi berumur {age_hours:.0f} jam (>72 jam) saat pendaftaran masih aktif** "
            f"(as-of {snapshot_info.get('as_of_wib')}, penutupan {snapshot_info.get('close_wib')}) — "
            "jalankan ulang pipeline pengukuran sebelum keputusan final."
        )
    elif age_hours is not None:
        lines.append(
            f"- Snapshot estimasi as-of {snapshot_info.get('as_of_wib')} (umur {age_hours:.0f} jam)"
        )
    lines.append(
        f"- ⚠️ Prediksi memakai nilai ambang batas **KepmenPAN-RB No. 674 Tahun 2026** (TWK ≥{PG_TWK}, TIU ≥{PG_TIU}, "
        f"TKP ≥{PG_TKP}, total ≥{PG_FLOOR}; konsisten dengan KepmenPAN-RB 321/2024). "
        "Bila aturan PG/jumlah soal berubah, seluruh prediksi tidak berlaku."
    )
    return lines


def _format_n_range(record: dict[str, Any]) -> str:
    if pd.notna(record.get("n_base")):
        return f"{record['n_base']:.0f}–{record['n_stress']:.0f}"
    return f"{record['n_stress']:.0f} (FinalBKN)"


def _render_agency_summary(table: pd.DataFrame, prob_col: str, has_personal: bool) -> list[str]:
    lines = [
        "## Ringkasan Lintas Instansi (Skenario Konservatif Stress/FinalBKN)",
        "",
    ]
    margin_hdr = " | Margin thd P80" if has_personal and "margin_p80" in table.columns else ""
    margin_sep = "---:|" if has_personal and "margin_p80" in table.columns else ""
    lines.append(f"| Instansi | Formasi | Tier | Cutoff P80 | Cutoff P90 | P(Lolos){margin_hdr} |")
    lines.append(f"|---|---:|---|---:|---:|---:|{margin_sep}")

    grouped = []
    for instansi, group in table.groupby("instansi", sort=False):
        grouped.append((float(group[prob_col].max()), str(instansi), group))
    for _, instansi, group in sorted(grouped, key=lambda item: (-item[0], item[1])):
        tier = str(group["evidence_tier"].iloc[0])
        p80_rng = f"{group['cutoff_p80'].min():.0f}–{group['cutoff_p80'].max():.0f}"
        p90_rng = f"{group['cutoff_p90'].min():.0f}–{group['cutoff_p90'].max():.0f}"
        p_rng = f"{group[prob_col].min():.2f}–{group[prob_col].max():.2f}"
        margin_cell = ""
        if has_personal and "margin_p80" in group.columns:
            m_min, m_max = float(group["margin_p80"].min()), float(group["margin_p80"].max())
            margin_cell = f" | {m_min:+.0f} s/d {m_max:+.0f}"
        lines.append(
            f"| {_cell(instansi)} | {len(group)} | {_cell(tier)} | {p80_rng} | {p90_rng} | {p_rng}{margin_cell} |"
        )
    lines.append("")
    return lines


def _render_per_agency_top(
    table: pd.DataFrame,
    prob_col: str,
    *,
    has_personal: bool,
    per_agency: int = 3,
    reference_score: int = 420,
) -> list[str]:
    has_margin = has_personal and "margin_p80" in table.columns and "margin_p90" in table.columns
    lines = [
        f"## Top {per_agency} Kandidat per Instansi (Komparasi Seimbang Lintas Instansi)",
        "",
        "Catatan: tag `magnet_ptn_jawa` menandai PTN favorit Pulau Jawa di mana alokasi prior seragam "
        "berisiko *underestimate* jumlah pelamar aktual — perlakukan peluangnya lebih konservatif.",
        "",
    ]
    personal_hdr = " | P Personal (Stress)" if has_personal else ""
    margin_hdr = " | Margin P80 / P90" if has_margin else ""
    lines.append(
        "| Instansi | Jabatan | Unit | Kuota | N Base–Stress | Cutoff P50 / P80 / P90 "
        f"| P(@{reference_score}){personal_hdr}{margin_hdr} | Tier | Risiko Alokasi |"
    )
    extra_sep = ("---:|" if has_personal else "") + ("---:|" if has_margin else "")
    lines.append(f"|---|---|---|---:|---|---|---:|{extra_sep}---|---|")

    agency_order = [
        inst
        for _, inst in sorted(
            [(float(g[prob_col].max()), str(inst)) for inst, g in table.groupby("instansi", sort=False)],
            key=lambda item: (-item[0], item[1]),
        )
    ]
    for instansi in agency_order:
        sub = table[table["instansi"] == instansi].head(per_agency)
        for row in sub.itertuples(index=False):
            record = row._asdict()
            p_cell = f" | {record['p_lolos_personal']:.2f}" if has_personal else ""
            m_cell = (
                f" | {record['margin_p80']:+.0f} / {record['margin_p90']:+.0f}"
                if has_margin
                else ""
            )
            risk_label = str(record.get("risiko_alokasi", "-"))
            lines.append(
                f"| {_cell(record['instansi'])} | {_cell(record['jabatan'])} | {_cell(record['lokasi_formasi'])} "
                f"| {int(record['kuota'])} | {_cell(_format_n_range(record))} "
                f"| {record['cutoff_p50']:.0f} / {record['cutoff_p80']:.0f} / {record['cutoff_p90']:.0f} "
                f"| {record[prob_key(reference_score)]:.2f}{p_cell}{m_cell} "
                f"| {_cell(record['evidence_tier'])} | {_cell(risk_label)} |"
            )
    lines.append("")
    return lines


def render_shortlist_markdown(
    table: pd.DataFrame,
    *,
    metrics: dict[str, Any],
    calibration: dict[str, Any],
    join_summary: dict[str, Any] | None,
    snapshot_info: dict[str, Any],
    generated_date: str,
    top_n: int = 30,
    reference_score: int = 420,
) -> str:
    has_personal = "p_lolos_personal" in table.columns and table["p_lolos_personal"].notna().any()
    use_personal_rank = "p_lolos_personal" in table.columns and table["p_lolos_personal"].notna().all()
    active_prob_col = "p_lolos_personal" if use_personal_rank else prob_key(reference_score)
    has_margin = has_personal and "margin_p80" in table.columns and "margin_p90" in table.columns
    personal_note = ""
    if use_personal_rank and "personal_expected_total" in table.columns:
        score_val = float(table["personal_expected_total"].iloc[0])
        mode_val = str(table.get("personal_mode", pd.Series(["stochastic"])).iloc[0])
        if mode_val == "fixed_skd_2024":
            personal_note = (
                f"- Mode skor pribadi aktif: **Carry-over SKD 2024 tetap = {score_val:.0f}** "
                "(std = 0, risiko gagal PG subtes = 0%, sah sesuai Lampiran I angka 6 KepmenPAN-RB 674/2026)."
            )
        else:
            personal_note = f"- Mode skor pribadi aktif: estimasi stokastik (expected total = {score_val:.1f})."
    lines = [
        "---",
        "title: Prediksi SKD CPNS 2026 — Shortlist Konservatif S-1 Ilmu Perpustakaan",
        f"date: {generated_date}",
        "project: CPNS",
        "type: prediksi",
        "tags:",
        "  - project/cpns",
        "  - cpns/prediksi-skd",
        "status: active",
        "---",
        "",
        "# Prediksi SKD CPNS 2026 — Shortlist Konservatif",
        "",
        "> Kembali ke: [[04-Formasi/_Index|🏛️ Index Formasi]] — [[index|🏠 Hub CPNS]]",
        "",
        "## ⚠️ Kondisi Invalidasi",
        "",
    ]
    lines += _snapshot_banner(snapshot_info)
    if personal_note:
        lines.append(personal_note)
    lines.append(
        f"- Status kalibrasi backtest: **{calibration.get('status', 'unknown')}** "
        f"({'; '.join(calibration.get('reasons', [])) or 'tanpa alasan'})"
    )
    lines += [
        "",
        "## Ringkasan Kalibrasi (backtest LOFO/LOIO terakhir)",
        "",
    ]
    if metrics:
        lines.append("| Protokol | n | Cov80 | Cov90 | CRPS | Brier (mean) |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for name, entry in sorted(metrics.items()):
            lines.append(
                f"| {name} | {entry['n']} | {entry['coverage80']:.3f} | {entry['coverage90']:.3f} "
                f"| {entry['crps_model']:.2f} | {entry.get('brier_mean_model', float('nan')):.4f} |"
            )
        lines.append("")
    if join_summary:
        lines += [
            f"Joincoverage target 2026: {join_summary.get('n_matched', '?')} matched, "
            f"{join_summary.get('n_flagged', '?')} flagged (detail di audit join), "
            f"{join_summary.get('n_serumpun_umum', '?')} serumpun di luar ranking utama.",
            "",
        ]
    lines += _render_agency_summary(table, active_prob_col, has_personal)
    lines += _render_per_agency_top(
        table, active_prob_col, has_personal=has_personal, per_agency=3, reference_score=reference_score
    )
    rank_label = (
        f"P Personal (skor tetap {float(table['personal_expected_total'].iloc[0]):.0f})"
        if use_personal_rank and "personal_expected_total" in table.columns
        else f"P(lolos) pada skor acuan {reference_score}"
    )
    lines += [
        f"## Shortlist Global Top {min(top_n, len(table))} (peringkat konservatif: {rank_label}, skenario Stress)",
        "",
        "Status `serial` = interval cutoff 80% tumpang tindih dengan kandidat di atasnya "
        "(urutan tidak dapat dibedakan secara percaya diri).",
        "",
    ]

    personal_header = " | P Personal (Stress)" if has_personal else ""
    margin_header = " | Margin P80 / P90" if has_margin else ""
    lines.append(
        "| Rank | Status | Instansi | Jabatan | Unit | Kuota | N 2026 Base–Stress "
        f"| Cutoff P50 | P80 | P90 | P(Lolos @400) | P(Lolos @{reference_score}) | P(Lolos @440){personal_header}{margin_header} "
        "| Evidence Tier | Keterbukaan Jurusan | Risiko Alokasi |"
    )
    lines.append(
        "|---:|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|"
        + ("---:|" if has_personal else "")
        + ("---:|" if has_margin else "")
        + "---|---|---|"
    )
    for row in table.head(top_n).itertuples(index=False):
        record = row._asdict()
        n_range = _format_n_range(record)
        personal_cell = (
            f"{record['p_lolos_personal']:.2f} | "
            if has_personal and pd.notna(record.get("p_lolos_personal"))
            else ("- | " if has_personal else "")
        )
        margin_cell = (
            f"{record['margin_p80']:+.0f} / {record['margin_p90']:+.0f} | "
            if has_margin and pd.notna(record.get("margin_p80"))
            else ("- | " if has_margin else "")
        )
        risk_label = str(record.get("risiko_alokasi", "-"))
        lines.append(
            f"| {int(record['rank'])} | {_cell(record['status'])} | {_cell(record['instansi'])} | {_cell(record['jabatan'])} "
            f"| {_cell(record['lokasi_formasi'])} | {int(record['kuota'])} | {_cell(n_range)} "
            f"| {record['cutoff_p50']:.0f} | {record['cutoff_p80']:.0f} | {record['cutoff_p90']:.0f} "
            f"| {record['p_lolos_400']:.2f} | {record[prob_key(reference_score)]:.2f} "
            f"| {record['p_lolos_440']:.2f} | {personal_cell}{margin_cell}{_cell(record['evidence_tier'])} "
            f"| {_cell(record['breadth'])} | {_cell(risk_label)} |"
        )
    lines += [
        "",
        f"Menampilkan {min(top_n, len(table))} dari {len(table)} formasi terprediksi; "
        "lengkapnya di `predictions_2026.csv` pipeline. Cutoff/Peluang memakai skenario konservatif "
        "(Stress/High atau FinalBKN) dan model Empirical Bayes (Tiket 03, rekalibrasi Tiket 06); "
        "angka titik tanpa interval tidak pernah ditampilkan.",
        "",
        "> Sumber benchmark historis: [[04-Formasi/Benchmark-SKD-2024/_Index|Benchmark SKD 2024]]. "
        "File sumber mentah tidak diubah oleh export ini.",
        "",
    ]
    return "\n".join(lines)


def prob_key(score: int) -> str:
    return f"p_lolos_{score}"


def _cell(value: Any) -> str:
    return str(value).replace("|", "\\|")


def snapshot_info(projection: dict[str, Any], now: datetime) -> dict[str, Any]:
    as_of = datetime.fromisoformat(str(projection.get("as_of_wib", "")))
    close = datetime.fromisoformat(str(projection.get("close_wib", "")))
    age_hours = (now - as_of).total_seconds() / 3600.0
    return {
        "as_of_wib": str(projection.get("as_of_wib", "")),
        "close_wib": str(projection.get("close_wib", "")),
        "age_hours": age_hours,
        "registration_open": now < close,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Conservative SKD decision shortlist + vault export")
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS_2026)
    parser.add_argument("--backtest-report", type=Path, default=DEFAULT_BACKTEST_REPORT)
    parser.add_argument("--join-audit", type=Path, default=DEFAULT_JOIN_AUDIT_JSON)
    parser.add_argument("--projection-json", type=Path, default=DEFAULT_PROJECTION_JSON)
    parser.add_argument("--out", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--vault-out", type=Path, default=DEFAULT_VAULT_OUT)
    parser.add_argument("--export-vault", action="store_true")
    parser.add_argument("--top-n", type=int, default=30)
    parser.add_argument("--reference-score", type=int, default=420)
    args = parser.parse_args()

    predictions = pd.read_csv(args.predictions)
    table = build_shortlist_table(predictions, reference_score=args.reference_score)
    backtest_report = json.loads(args.backtest_report.read_text(encoding="utf-8"))
    join_summary = json.loads(args.join_audit.read_text(encoding="utf-8")) if args.join_audit.exists() else None
    projection = json.loads(args.projection_json.read_text(encoding="utf-8"))
    now = datetime.now(timezone.utc)
    markdown = render_shortlist_markdown(
        table,
        metrics=backtest_report.get("metrics", {}),
        calibration=backtest_report.get("calibration", {}),
        join_summary=join_summary,
        snapshot_info=snapshot_info(projection, now),
        generated_date=now.date().isoformat(),
        top_n=args.top_n,
        reference_score=args.reference_score,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(markdown, encoding="utf-8")
    vault_written: str | None = None
    if args.export_vault:
        args.vault_out.parent.mkdir(parents=True, exist_ok=True)
        args.vault_out.write_text(markdown, encoding="utf-8")
        vault_written = str(args.vault_out)
    print(
        json.dumps(
            {
                "out": str(args.out),
                "vault_out": vault_written,
                "n_ranked": int(len(table)),
                "n_serial_top": int((table.head(args.top_n)["status"] == "serial").sum()),
                "calibration_status": backtest_report.get("calibration", {}).get("status"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
