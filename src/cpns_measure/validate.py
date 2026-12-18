"""Run invariant checks and write invariant_result rows."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from .config import EXPECTED_QUOTA, REPO_ROOT, latest_official_snapshot
from .schemas import aggregate_schema, estimate_schema, formation_schema
from .store import connect, finish_run, start_run

_LATEST = latest_official_snapshot()
EXPECTED_PEMILIH = int(_LATEST["total_pemilih"])
EXPECTED_SUBMIT = int(_LATEST["total_submit"])


def record(con, run_id: str, test_id: str, passed: bool, observed: str, expected: str, detail: str = "") -> None:
    con.execute(
        "INSERT INTO invariant_result (run_id, test_id, status, observed, expected, detail) VALUES (?, ?, ?, ?, ?, ?)",
        [run_id, test_id, "pass" if passed else "fail", observed, expected, detail],
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=Path, default=REPO_ROOT / "data" / "cpns.duckdb")
    args = parser.parse_args()
    con = connect(args.db)
    run_id = start_run(con, "validate")
    failures = 0

    def check(
        test_id: str,
        query: str,
        expected: str,
        passed_when_zero: bool = True,
        params: list | None = None,
    ) -> None:
        nonlocal failures
        value = con.execute(query, params or []).fetchone()[0]
        passed = (value == 0) if passed_when_zero else bool(value)
        record(con, run_id, test_id, passed, str(value), expected)
        if not passed:
            failures += 1

    latest = latest_official_snapshot()
    expected_pemilih = int(latest["total_pemilih"])

    check(
        "INV-01",
        """
        SELECT count(*) FROM (
            SELECT snapshot_id, formation_key, count(*) c
            FROM formation_snapshot GROUP BY 1,2 HAVING count(*) > 1
        )
        """,
        "0 duplikat kunci per snapshot",
    )
    check(
        "INV-02",
        """
        SELECT abs(sum(jumlah) - ?) FROM formation_snapshot
        WHERE snapshot_id = (
            SELECT snapshot_id FROM snapshot WHERE source_id='src_spf_public'
            ORDER BY captured_at DESC LIMIT 1
        )
        """,
        f"kuota = {EXPECTED_QUOTA}",
        params=[EXPECTED_QUOTA],
    )
    check(
        "INV-03",
        """
        SELECT abs(sum(value) - ?) FROM official_aggregate
        WHERE metric = 'pemilih_formasi' AND level='instansi'
          AND as_of_wib = (SELECT max(as_of_wib) FROM official_aggregate)
        """,
        f"total pemilih = {expected_pemilih}",
        params=[expected_pemilih],
    )
    check(
        "INV-04",
        """
        SELECT count(*) FROM (
            SELECT instansi, max(CASE WHEN metric='pemilih_formasi' THEN value END) p,
                   max(CASE WHEN metric='submit' THEN value END) s
            FROM official_aggregate WHERE level='instansi'
              AND as_of_wib = (SELECT max(as_of_wib) FROM official_aggregate)
            GROUP BY instansi
        ) WHERE s > p
        """,
        "submit <= pemilih",
    )
    check(
        "INV-05",
        """
        SELECT count(*) FROM (
            SELECT as_of_wib, sum(value) total,
                   lag(sum(value)) OVER (ORDER BY as_of_wib) previous
            FROM official_aggregate WHERE metric='pemilih_formasi' AND level='instansi'
            GROUP BY as_of_wib
        ) WHERE previous IS NOT NULL AND total < previous
        """,
        "total monoton",
    )
    check(
        "INV-06",
        "SELECT count(*) FROM (SELECT list_id, nomor_peserta FROM participant_row GROUP BY 1,2 HAVING count(*)>1)",
        "0 nomor ganda per daftar",
    )
    check(
        "INV-07",
        """
        SELECT count(*) FROM participant_list l
        JOIN (SELECT list_id, count(*) c FROM participant_row GROUP BY 1) r USING (list_id)
        WHERE l.total_rows IS NOT NULL AND l.total_rows <> r.c
        """,
        "baris = nomor unik",
    )
    check(
        "INV-08",
        """
        SELECT count(*) FROM estimate e
        JOIN v_latest_formation f USING (formation_key)
        WHERE e.run_id = (SELECT run_id FROM estimate ORDER BY created_at DESC LIMIT 1)
          AND f.jumlah > 0 AND e.point > (
            SELECT sum(value) FROM official_aggregate a
            WHERE a.instansi = f.instansi AND a.metric='pemilih_formasi'
              AND a.as_of_wib = (SELECT max(as_of_wib) FROM official_aggregate) LIMIT 1
        ) + 1
        """,
        "point <= total instansi",
    )
    check(
        "INV-09",
        """
        SELECT count(*) FROM estimate e
        JOIN v_latest_formation f USING (formation_key)
        WHERE e.run_id = (SELECT run_id FROM estimate ORDER BY created_at DESC LIMIT 1)
          AND (ci_low > point OR point > ci_high OR ci_low < 0
               OR e.ci_high > (
                    SELECT sum(value) FROM official_aggregate a
                    WHERE a.instansi = f.instansi AND a.metric='pemilih_formasi'
                      AND a.as_of_wib = (SELECT max(as_of_wib) FROM official_aggregate) LIMIT 1
               ) + 1)
        """,
        "batas interval valid dan <= total instansi",
    )
    check(
        "INV-10",
        """
        SELECT count(*) FROM (
            SELECT e.run_id, f.instansi, abs(sum(e.point) - max(a.value)) delta
            FROM estimate e
            JOIN v_latest_formation f USING (formation_key)
            JOIN official_aggregate a ON a.instansi = f.instansi AND a.metric='pemilih_formasi'
              AND a.as_of_wib = (SELECT max(as_of_wib) FROM official_aggregate)
            WHERE e.run_id = (SELECT run_id FROM estimate ORDER BY created_at DESC LIMIT 1)
            GROUP BY 1,2
        ) WHERE delta > 1.0
        """,
        "jumlah point per instansi = total",
    )
    check(
        "INV-11",
        """
        SELECT count(*) FROM formation_snapshot
        WHERE sha256_raw IS NULL OR source_url IS NULL OR captured_at IS NULL OR method IS NULL
        """,
        "metadata lengkap",
    )
    check(
        "INV-12",
        """
        SELECT count(*) FROM (
            SELECT captured_at FROM formation_snapshot
            UNION ALL SELECT captured_at FROM official_aggregate
        ) WHERE captured_at IS NULL OR captured_at < TIMESTAMPTZ '2020-01-01 00:00:00+00'
        """,
        "captured_at ber-offset dan masuk akal",
    )
    check(
        "INV-13",
        """
        SELECT count(*) FROM information_schema.columns
        WHERE table_name IN ('formation_snapshot','official_aggregate','participant_row')
          AND lower(column_name) IN ('nik','nama','name','email','no_hp','nomor_hp')
        """,
        "tidak ada kolom PII",
    )
    check(
        "INV-14",
        """
        SELECT count(*) FROM decision
        WHERE run_id = (SELECT run_id FROM decision ORDER BY created_at DESC LIMIT 1)
          AND (abs(ratio_point - n_point / kuota) > 1e-9
               OR abs(ratio_low - n_low / kuota) > 1e-9
               OR abs(ratio_high - n_high / kuota) > 1e-9)
        """,
        "rasio = angka / kuota",
    )
    check(
        "INV-15",
        """
        SELECT count(*) FROM decision d
        JOIN v_latest_formation f USING (formation_key)
        WHERE d.run_id = (SELECT run_id FROM decision ORDER BY created_at DESC LIMIT 1)
          AND f.jumlah = 0
        """,
        "kuota 0 tidak masuk keputusan",
    )

    # Pandera contracts (failures are recorded as INV-13).
    try:
        frame = con.execute("SELECT * FROM formation_snapshot").df()
        formation_schema.validate(frame, lazy=True)
        record(con, run_id, "SCHEMA-FORMATION", True, str(len(frame)), "pandera")
    except Exception as exc:  # noqa: BLE001
        failures += 1
        record(con, run_id, "SCHEMA-FORMATION", False, "invalid", "pandera", str(exc)[:2000])

    try:
        aggregate = con.execute("SELECT * FROM official_aggregate").df()
        aggregate_schema.validate(aggregate, lazy=True)
        record(con, run_id, "SCHEMA-AGGREGATE", True, str(len(aggregate)), "pandera")
    except Exception as exc:  # noqa: BLE001
        failures += 1
        record(con, run_id, "SCHEMA-AGGREGATE", False, "invalid", "pandera", str(exc)[:2000])

    try:
        estimates = con.execute("SELECT * FROM estimate").df()
        estimate_schema.validate(estimates, lazy=True)
        record(con, run_id, "SCHEMA-ESTIMATE", True, str(len(estimates)), "pandera")
    except Exception as exc:  # noqa: BLE001
        failures += 1
        record(con, run_id, "SCHEMA-ESTIMATE", False, "invalid", "pandera", str(exc)[:2000])

    finish_run(con, run_id)
    print(f"run_id={run_id} failures={failures}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
