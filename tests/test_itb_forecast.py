"""Comprehensive unit & invariant tests for ITB SKD fixed-score forecast."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import duckdb
import pytest

from cpns_skd.constants import DEFAULT_SKD_DB, PII_COLUMN_NAMES
from cpns_skd.itb_corpus import compute_tie_breaker_stats, load_pustakawan_corpus
from cpns_skd.itb_forecast import (
    CarryOverParams,
    DEFAULT_OUT_JSON,
    DEFAULT_OUT_MD,
    aggregate_admin_ms_rows,
    build_stage0_matrix,
    build_stage2_lookup_table,
    derive_carryover_params,
    estimate_live_score_shift,
    evaluate_stage0_scenario,
    evaluate_stage2_conditioned,
    exact_exceedance_convolution,
    load_live_scores_csv,
    render_forecast_markdown,
    run_itb_forecast,
    sobol_variance_decomposition,
    write_forecast_reports,
)


def _all_keys_lower(obj: object) -> set[str]:
    keys: set[str] = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            keys.add(str(k).lower())
            keys.update(_all_keys_lower(v))
    elif isinstance(obj, list):
        for item in obj:
            keys.update(_all_keys_lower(item))
    return keys


def test_deduplicated_corpus_counts_and_disjoint_kode_lokasi() -> None:
    corpus = load_pustakawan_corpus(DEFAULT_SKD_DB)
    assert corpus.n_formasi == 152
    assert corpus.n_instansi == 45
    assert corpus.n_overlap_kode_lokasi == 29

    ded_lok = set(corpus.formasi_df.loc[corpus.formasi_df["source_group"] == "dedicated", "kode_lokasi"])
    rec_lok = set(corpus.formasi_df.loc[corpus.formasi_df["source_group"] == "rekap_nasional", "kode_lokasi"])
    assert ded_lok.isdisjoint(rec_lok)


def test_zero_pii_guards_stage1_stage3_and_outputs(tmp_path: Path) -> None:
    # Stage 1 PDF table helper drops PII columns in memory and counts only MS rows.
    agg = aggregate_admin_ms_rows(
        [
            ["No", "No Peserta", "Nama Peserta", "NIK", "Formasi", "Status"],
            ["1", "263010000001", "ALPHA SECRET", "3273010000000001", "ITB UPT Perpustakaan", "MS"],
            ["2", "263010000002", "BETA SECRET", "3273010000000002", "ITB UPT Perpustakaan", "TMS"],
            ["3", "263010000003", "GAMMA SECRET", "3273010000000003", "ITB UPT Perpustakaan", "Memenuhi Syarat"],
            ["4", "263010000004", "DELTA SECRET", "3273010000000004", "ITB UPT Perpustakaan", "Tidak Memenuhi Syarat"],
        ]
    )
    assert agg == {"ITB UPT Perpustakaan": 2}
    serialized_agg = json.dumps(agg).upper()
    assert "SECRET" not in serialized_agg
    assert "263010000001" not in serialized_agg

    # Stage 3 CSV loader rejects PII columns and out-of-range subtest values.
    pii_csv = tmp_path / "pii.csv"
    pii_csv.write_text("nama,instansi,twk,tiu,tkp\nAlice,ITB,100,120,180\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Zero-PII"):
        load_live_scores_csv(pii_csv)

    bad_score_csv = tmp_path / "bad.csv"
    bad_score_csv.write_text("instansi,twk,tiu,tkp\nITB,151,120,180\n", encoding="utf-8")
    with pytest.raises(ValueError, match="outside valid bounds"):
        load_live_scores_csv(bad_score_csv)

    missing_col_csv = tmp_path / "missing.csv"
    missing_col_csv.write_text("instansi,twk,tiu\nITB,100,120\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required columns"):
        load_live_scores_csv(missing_col_csv)

    # Report JSON keys contain zero PII identifiers.
    report = run_itb_forecast(sobol_samples=128)
    assert _all_keys_lower(report).isdisjoint(PII_COLUMN_NAMES | {"nik", "nama_lengkap"})


def test_rank_distribution_sums_to_one_and_self_exclusion() -> None:
    corpus = load_pustakawan_corpus(DEFAULT_SKD_DB)
    matrix = build_stage0_matrix(corpus)
    for group_name, rows in matrix.items():
        for r in rows:
            rank_sum = r["p_rank_1_2"] + r["p_rank_3_4"] + r["p_rank_5_6"] + r["p_gugur"]
            assert math.isclose(rank_sum, 1.0, abs_tol=1e-12), group_name
            assert math.isclose(
                r["p_rank_1_2"] + r["p_rank_3_4"] + r["p_rank_5_6"],
                r["p_pass"],
                abs_tol=1e-12,
            )
            assert 0.0 <= r["p_pass"] <= 1.0

    # With n_pool=1 and self_exclude=1, zero fresh competitors remain.
    zero_co = CarryOverParams(label="zero", m_co_elig=0, q_itb=0.0, known_atoms=0)
    res_self = exact_exceedance_convolution(
        n_pool=1,
        p_fresh_attendance=1.0,
        p_gt=1.0,
        p_eq=0.0,
        p_tie_loss=1.0,
        carryover=zero_co,
        kuota=2,
        self_exclude=1,
    )
    assert res_self.n_fresh_effective == 0.0
    assert res_self.p_rank_1_2 == 1.0
    assert res_self.p_pass == 1.0

    # known_atoms >= 3k (6) guarantees Gugur = 100%.
    full_co = CarryOverParams(label="blocked", m_co_elig=6, q_itb=0.0, known_atoms=6)
    res_blocked = exact_exceedance_convolution(
        n_pool=10,
        p_fresh_attendance=0.0,
        p_gt=0.0,
        p_eq=0.0,
        p_tie_loss=0.0,
        carryover=full_co,
        kuota=2,
    )
    assert res_blocked.p_pass == 0.0
    assert res_blocked.p_gugur == 1.0


def test_monotonicity_in_n_submit_n_co_and_delta_tail() -> None:
    corpus = load_pustakawan_corpus(DEFAULT_SKD_DB)
    matrix = build_stage0_matrix(corpus)

    for anchor in ("full", "magnet"):
        p_by_n = [r["p_pass"] for r in matrix["by_n_submit"] if r["tail_anchor"] == anchor]
        assert all(p_by_n[i] >= p_by_n[i + 1] - 1e-12 for i in range(len(p_by_n) - 1))

        p_by_delta = [r["p_pass"] for r in matrix["by_delta_tail"] if r["tail_anchor"] == anchor]
        assert all(p_by_delta[i] >= p_by_delta[i + 1] - 1e-12 for i in range(len(p_by_delta) - 1))

    lookup = build_stage2_lookup_table(corpus, n_submit=228)
    for col in ("p_pass_full_q10", "p_pass_full_q17", "p_pass_full_q25", "p_pass_magnet_q17"):
        vals = [row[col] for row in lookup]
        assert all(vals[i] >= vals[i + 1] - 1e-12 for i in range(len(vals) - 1)), col


def test_tie_breaker_110_145_185_more_conservative_than_100_130_210() -> None:
    corpus = load_pustakawan_corpus(DEFAULT_SKD_DB)
    con = duckdb.connect(str(DEFAULT_SKD_DB), read_only=True)
    try:
        tb_strong = compute_tie_breaker_stats(con, total=440, twk=100, tiu=130, tkp=210)
    finally:
        con.close()

    assert corpus.tie_breaker_440.p_tie_loss > tb_strong.p_tie_loss
    res_weak = evaluate_stage0_scenario(
        corpus, n_submit=228, tail_anchor="full", p_tie_loss=corpus.tie_breaker_440.p_tie_loss
    )
    res_strong = evaluate_stage0_scenario(
        corpus, n_submit=228, tail_anchor="full", p_tie_loss=tb_strong.p_tie_loss
    )
    assert res_weak.p_pass < res_strong.p_pass


def test_carryover_derivation_respects_coverage_and_hard_floor() -> None:
    co = derive_carryover_params(
        observed_umum_gt_440=17,
        observed_cumlaude_gt_440=1,
        observed_agencies=50,
        total_agencies=56,
        p_reapply=0.75,
        q_itb=0.12,
    )
    assert math.isclose(co.coverage_ratio, 50 / 56)
    assert math.isclose(co.p_skb_fail, 6.0 / 24.0)
    assert co.p_exact_ip == 1.0
    assert co.m_co_elig >= 5

    low = derive_carryover_params(observed_umum_gt_440=1, observed_cumlaude_gt_440=0, hard_floor=5)
    assert low.m_co_elig == 5


def test_sobol_determinism_and_orthogonality_bounds() -> None:
    corpus = load_pustakawan_corpus(DEFAULT_SKD_DB)
    s1 = sobol_variance_decomposition(corpus, n_samples=128, seed=12345)
    s2 = sobol_variance_decomposition(corpus, n_samples=128, seed=12345)
    assert s1 == s2
    assert 0.0 <= s1["p05_p_pass"] <= s1["p50_p_pass"] <= s1["p95_p_pass"] <= 1.0
    assert math.isclose(sum(s1["normalized_share"].values()), 1.0, abs_tol=1e-9)
    assert s1["total_order_sti"]["delta_tail"] > s1["total_order_sti"]["p_ms"]


def test_synthetic_stage0_to_stage3_progression(tmp_path: Path) -> None:
    s0 = run_itb_forecast(n_submit=228, sobol_samples=128, seed=99)
    s1 = run_itb_forecast(n_submit=228, n_ms=200, sobol_samples=128, seed=99)
    s2 = run_itb_forecast(n_submit=228, n_ms=200, n_co_itb=4, sobol_samples=128, seed=99)

    live_csv = tmp_path / "live_scores.csv"
    with live_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["instansi", "twk", "tiu", "tkp"])
        for i in range(60):
            writer.writerow(["Perpustakaan Nasional RI", 95 + (i % 15), 110 + (i % 25), 185 + (i % 15)])

    shift = estimate_live_score_shift(live_csv, db_path=DEFAULT_SKD_DB, seed=99)
    assert shift.n_rows == 60
    assert shift.matched_mode == "agency_fixed_effect"
    assert shift.n_agencies_matched == 1

    s3 = run_itb_forecast(
        n_submit=228, n_ms=200, n_co_itb=4, live_scores_csv=live_csv, sobol_samples=128, seed=99
    )

    assert [s0["active_stage"], s1["active_stage"], s2["active_stage"], s3["active_stage"]] == [0, 1, 2, 3]
    assert s0["variance_reduction_vs_stage0"] == 0.0
    assert s1["variance_reduction_vs_stage0"] > 0.0
    assert s2["variance_reduction_vs_stage0"] > s1["variance_reduction_vs_stage0"]
    assert s3["variance_reduction_vs_stage0"] > s2["variance_reduction_vs_stage0"]

    md_path, json_path = write_forecast_reports(
        s3, out_md=tmp_path / "out.md", out_json=tmp_path / "out.json"
    )
    assert md_path.exists() and json_path.exists()
    md_text = render_forecast_markdown(s3)
    assert "Stage 3" in md_text
    assert "Tabel Lookup Stage 2" in md_text
    assert _all_keys_lower(json.loads(json_path.read_text(encoding="utf-8"))).isdisjoint(PII_COLUMN_NAMES)

    # Verify default Stage 0 output files exist and are numerically consistent & zero-PII.
    assert DEFAULT_OUT_MD.exists() and DEFAULT_OUT_JSON.exists()
    saved = json.loads(DEFAULT_OUT_JSON.read_text(encoding="utf-8"))
    assert saved["active_stage"] == 0
    assert saved["corpus_summary"]["n_formasi"] == 152
    assert saved["corpus_summary"]["n_instansi"] == 45
    assert _all_keys_lower(saved).isdisjoint(PII_COLUMN_NAMES)
    saved_md = DEFAULT_OUT_MD.read_text(encoding="utf-8")
    assert "Stage 0" in saved_md
    assert "Zero PII" in saved_md


def test_bugfix_umum_only_tail_and_magnet_dominance_envelope() -> None:
    corpus = load_pustakawan_corpus(DEFAULT_SKD_DB)
    # Full tail must exclude Disabilitas rows (pure UMUM).
    assert corpus.full_tail.n_scored == corpus.n_hadir_umum_2024
    assert corpus.full_tail.n_scored < corpus.n_hadir_all_2024

    # Magnet conservative envelope must never appear safer than Full at any delta_tail.
    matrix = build_stage0_matrix(corpus)
    by_d: dict[float, dict[str, float]] = {}
    for row in matrix["by_delta_tail"]:
        by_d.setdefault(row["delta_tail"], {})[row["tail_anchor"]] = row["p_pass"]
    for dval, pair in by_d.items():
        assert pair["magnet"] <= pair["full"] + 1e-12, f"Magnet > Full at delta={dval}"


def test_bugfix_carryover_shadow_supply_and_sobol_tail_sampling() -> None:
    corpus = load_pustakawan_corpus(DEFAULT_SKD_DB)
    co = derive_carryover_params(observed_umum_gt_440=corpus.full_tail.n_gt_threshold + 1)
    co_no_cross = derive_carryover_params(
        observed_umum_gt_440=corpus.full_tail.n_gt_threshold + 1, cross_jabatan_uplift=0.0
    )
    # Verified Priority #3 + Bonus #2: 50/56 coverage, Beta(6, 18) -> 0.25 fail rate, floor=5,
    # and 25% cross-jabatan shadow supply scales national_gt_440_est strictly upward.
    assert math.isclose(co.p_skb_fail, 0.25)
    assert co.m_co_elig == 5
    assert math.isclose(co.national_gt_440_est / co_no_cross.national_gt_440_est, 1.25, rel_tol=1e-9)

    sob = sobol_variance_decomposition(corpus, n_samples=128, seed=77)
    assert "tail_sampling" in sob["total_order_sti"]
    assert sob["total_order_sti"]["tail_sampling"] > 0.0


def test_bugfix_stage3_agency_weighted_quantiles_and_subtest_tie_adjustment(tmp_path: Path) -> None:
    # Construct two synthetic CSVs with identical total shifts (~0) but opposite TKP shifts:
    # TKP up (+15, TIU -15) vs TKP down (-15, TIU +15).
    csv_tkp_up = tmp_path / "tkp_up.csv"
    csv_tkp_dn = tmp_path / "tkp_dn.csv"
    con = duckdb.connect(str(DEFAULT_SKD_DB), read_only=True)
    try:
        rows_dikti = con.execute(
            """
            SELECT p.twk, p.tiu, p.tkp
            FROM skd_hist_peserta_anon p
            JOIN skd_hist_formasi f USING (file_sha256, formasi_id)
            JOIN skd_source_file s USING (file_sha256)
            WHERE s.periode_seleksi = 2024 AND p.tahun_skd = 2024
              AND UPPER(f.jenis_formasi) = 'UMUM' AND UPPER(f.jenjang_pendidikan) LIKE '%S-1%'
              AND LOWER(f.instansi) LIKE '%pendidikan%'
              AND p.twk IS NOT NULL AND p.tiu IS NOT NULL AND p.tkp IS NOT NULL
            LIMIT 200
            """
        ).fetchall()
        rows_kemenkeu = con.execute(
            """
            SELECT p.twk, p.tiu, p.tkp
            FROM skd_hist_peserta_anon p
            JOIN skd_hist_formasi f USING (file_sha256, formasi_id)
            JOIN skd_source_file s USING (file_sha256)
            WHERE s.periode_seleksi = 2024 AND p.tahun_skd = 2024
              AND UPPER(f.jenis_formasi) = 'UMUM' AND UPPER(f.jenjang_pendidikan) LIKE '%S-1%'
              AND LOWER(f.instansi) LIKE '%keuangan%'
              AND p.twk IS NOT NULL AND p.tiu IS NOT NULL AND p.tkp IS NOT NULL
            LIMIT 40
            """
        ).fetchall()
    finally:
        con.close()

    # Exact zero-shift multi-agency sample (83% Dikti / 17% Kemenkeu -> must NOT be distorted by 16k Kemenkeu rows).
    csv_zero = tmp_path / "zero_multi.csv"
    with csv_zero.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["instansi", "twk", "tiu", "tkp"])
        for twk, tiu, tkp in rows_dikti:
            w.writerow(["Kementerian Pendidikan, Kebudayaan, Riset, dan Teknologi", twk, tiu, tkp])
        for twk, tiu, tkp in rows_kemenkeu:
            w.writerow(["Kementerian Keuangan", twk, tiu, tkp])

    est_zero = estimate_live_score_shift(csv_zero, db_path=DEFAULT_SKD_DB, seed=42)
    assert est_zero.matched_mode == "agency_fixed_effect"
    assert est_zero.n_agencies_matched == 2
    # Must stay near 0 (within reasonable sampling fluctuation, not biased by -8..-12 from Kemenkeu mix).
    assert abs(est_zero.delta_tail_est) < 12.0

    for path, d_tiu, d_tkp in ((csv_tkp_up, -15.0, 15.0), (csv_tkp_dn, 15.0, -15.0)):
        with path.open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["instansi", "twk", "tiu", "tkp"])
            for twk, tiu, tkp in rows_dikti:
                w.writerow([
                    "Kementerian Pendidikan, Kebudayaan, Riset, dan Teknologi",
                    twk,
                    min(175.0, max(0.0, tiu + d_tiu)),
                    min(225.0, max(0.0, tkp + d_tkp)),
                ])

    est_up = estimate_live_score_shift(csv_tkp_up, db_path=DEFAULT_SKD_DB, seed=42)
    est_dn = estimate_live_score_shift(csv_tkp_dn, db_path=DEFAULT_SKD_DB, seed=42)
    assert est_up.p_tie_loss_adjusted is not None and est_dn.p_tie_loss_adjusted is not None
    assert est_up.p_tie_loss_adjusted > est_dn.p_tie_loss_adjusted
