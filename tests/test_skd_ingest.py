from __future__ import annotations

from pathlib import Path

import pytest

from cpns_skd.ingest import connect_skd_db, ingest_directory, ingest_workbook, read_workbook

SECRET_NAME = "SECRET-NAMA-123"
SECRET_NUMBER = "SECRET-NOMOR-456"

FORMATION_HEADER = [
    "formasi_id",
    "instansi",
    "jabatan_formasi",
    "jenis_formasi",
    "jenjang_pendidikan",
    "kuota_formasi",
    "jml_peserta",
    "hadir",
    "tidak_hadir",
    "skd_2023",
    "skd_2024",
    "lolos_pg_jml",
    "peserta_skb_jml",
]
PARTICIPANT_HEADER = [
    "formasi_id",
    "jabatan_formasi",
    "lokasi_formasi",
    "jenis_formasi",
    "no_urut",
    "no_peserta",
    "nama",
    "pendidikan_peserta",
    "tahun_skd",
    "twk",
    "tiu",
    "tkp",
    "total",
    "keterangan",
]


def default_formations() -> list[list[object]]:
    return [
        ["F1", "Instansi A", "Pustakawan Ahli Pertama", "UMUM", "S-1", 2, 10, 9, 1, 1, 9, 6, 6],
        ["F2", "Instansi A", "Arsiparis Ahli Pertama", "UMUM", "S-1", 5, 3, 3, 0, 0, 3, 2, 2],
    ]


def default_participants() -> list[list[object]]:
    return [
        ["F1", "Pustakawan Ahli Pertama", "Jakarta", "UMUM", 1, SECRET_NUMBER, SECRET_NAME,
         "S-1 Ilmu Perpustakaan", 2024, 70, 90, 200, 360, "P/L"],
        ["F1", "Pustakawan Ahli Pertama", "Jakarta", "UMUM", 2, SECRET_NUMBER + "B", SECRET_NAME + "B",
         "S-1 Ilmu Perpustakaan", 2023, 70, 90, 210, 370, "P"],
        ["F2", "Arsiparis Ahli Pertama", "Bogor", "UMUM", 1, SECRET_NUMBER + "C", SECRET_NAME + "C",
         "S-1", 2024, None, None, None, None, "TH"],
    ]


def write_workbook(
    path: Path,
    *,
    formation_rows: list[list[object]] | None = None,
    participant_rows: list[list[object]] | None = None,
    formation_header: list[str] | None = None,
    participant_header: list[str] | None = None,
) -> Path:
    import openpyxl

    workbook = openpyxl.Workbook()
    formation_sheet = workbook.active
    formation_sheet.title = "Rekap_Formasi"
    formation_sheet.append(formation_header or FORMATION_HEADER)
    for row in formation_rows if formation_rows is not None else default_formations():
        formation_sheet.append(row)
    participant_sheet = workbook.create_sheet("Data_Peserta")
    participant_sheet.append(participant_header or PARTICIPANT_HEADER)
    for row in participant_rows if participant_rows is not None else default_participants():
        participant_sheet.append(row)
    workbook.save(path)
    workbook.close()
    return path


def test_read_workbook_drops_pii_in_memory(tmp_path: Path) -> None:
    path = write_workbook(tmp_path / "Hasil_SKD_Uji_2024.xlsx")
    formations, participants, audit = read_workbook(path)

    assert not {"nama", "no_peserta"} & set(participants.columns)
    assert SECRET_NAME not in participants.to_csv(index=False)
    assert SECRET_NUMBER not in participants.to_csv(index=False)
    assert audit == {
        "n_formasi": 2,
        "n_peserta": 3,
        "n_peserta_tahun_non2024": 1,
        "n_formasi_censored": 2,
    }
    assert len(formations) == 2


def test_ingest_is_idempotent_and_db_has_no_pii(tmp_path: Path) -> None:
    path = write_workbook(tmp_path / "Hasil_SKD_Uji_2024.xlsx")
    db_path = tmp_path / "skd_hist.duckdb"
    connection = connect_skd_db(db_path)

    first = ingest_workbook(connection, path)
    second = ingest_workbook(connection, path)

    assert first["status"] == "ingested"
    assert second["status"] == "skipped"
    assert connection.execute("SELECT count(*) FROM skd_source_file").fetchone()[0] == 1
    assert connection.execute("SELECT count(*) FROM skd_hist_peserta_anon").fetchone()[0] == 3

    tables = [
        row[0]
        for row in connection.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main'"
        ).fetchall()
    ]
    assert set(tables) == {"skd_source_file", "skd_hist_formasi", "skd_hist_peserta_anon"}
    for table in tables:
        columns = [
            row[0]
            for row in connection.execute(
                "SELECT column_name FROM information_schema.columns WHERE table_name = ?", [table]
            ).fetchall()
        ]
        assert not {"nama", "no_peserta"} & set(columns)
        for row in connection.execute(f"SELECT * FROM {table}").fetchall():
            assert SECRET_NAME not in str(row)
            assert SECRET_NUMBER not in str(row)

    # Absent participants keep NULL scores instead of invented zeros.
    assert connection.execute(
        "SELECT twk FROM skd_hist_peserta_anon WHERE keterangan = 'TH'"
    ).fetchone()[0] is None
    connection.close()


def test_new_workbook_is_picked_up_on_rerun(tmp_path: Path) -> None:
    input_dir = tmp_path / "raw"
    input_dir.mkdir()
    db_path = tmp_path / "skd_hist.duckdb"
    first_path = write_workbook(input_dir / "Hasil_SKD_Satu_2024.xlsx")

    connection = connect_skd_db(db_path)
    assert ingest_directory(connection, input_dir)[0]["status"] == "ingested"

    other_formations = default_formations()
    other_formations[0][0] = "F9"
    other_participants = default_participants()
    other_participants[0][0] = "F9"
    write_workbook(input_dir / "Hasil_SKD_Dua_2024.xlsx", formation_rows=other_formations, participant_rows=other_participants)
    # Non-SKD workbooks sharing the directory are ignored, not ingested.
    write_workbook(input_dir / "Hasil_SKB_Lain_2024.xlsx", formation_rows=other_formations, participant_rows=other_participants)
    statuses = sorted(result["status"] for result in ingest_directory(connection, input_dir))

    assert statuses == ["ingested", "skipped"]
    assert connection.execute("SELECT count(*) FROM skd_source_file").fetchone()[0] == 2
    assert first_path.exists()
    connection.close()


def test_validation_rejects_score_above_550(tmp_path: Path) -> None:
    rows = default_participants()
    rows[0][12] = 999
    path = write_workbook(tmp_path / "bad_score.xlsx", participant_rows=rows)
    with pytest.raises(ValueError, match="550"):
        read_workbook(path)


def test_validation_rejects_negative_quota(tmp_path: Path) -> None:
    rows = default_formations()
    rows[0][5] = -1
    path = write_workbook(tmp_path / "bad_quota.xlsx", formation_rows=rows)
    with pytest.raises(ValueError, match="kuota|Rekap_Formasi"):
        read_workbook(path)


def test_validation_rejects_missing_required_column(tmp_path: Path) -> None:
    header = [name for name in PARTICIPANT_HEADER if name != "total"]
    total_index = PARTICIPANT_HEADER.index("total")
    rows = [[value for index, value in enumerate(row) if index != total_index] for row in default_participants()]
    path = write_workbook(tmp_path / "missing_total.xlsx", participant_header=header, participant_rows=rows)
    with pytest.raises(ValueError, match="total"):
        read_workbook(path)


def test_validation_rejects_duplicate_formasi_id(tmp_path: Path) -> None:
    rows = default_formations()
    rows.append(list(rows[0]))
    path = write_workbook(tmp_path / "duplicate.xlsx", formation_rows=rows)
    with pytest.raises(ValueError, match="duplicate"):
        read_workbook(path)


def test_ingest_records_periode_seleksi_and_rejects_pre_2021(tmp_path: Path) -> None:
    p2021 = default_participants()
    for row in p2021:
        row[8] = 2021
    path_2021 = write_workbook(tmp_path / "Hasil_SKD_Perpusnas_2021.xlsx", participant_rows=p2021)
    db_path = tmp_path / "skd.duckdb"
    con = connect_skd_db(db_path)
    res = ingest_workbook(con, path_2021)
    assert res["periode_seleksi"] == 2021
    assert res["n_peserta_tahun_non2024"] == 0
    assert con.execute("SELECT periode_seleksi FROM skd_source_file").fetchone()[0] == 2021
    con.close()

    path_2019 = write_workbook(tmp_path / "Hasil_SKD_Old_2019.xlsx", participant_rows=p2021)
    with pytest.raises(ValueError, match="pre-2021"):
        read_workbook(path_2019)
