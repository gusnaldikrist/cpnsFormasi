from __future__ import annotations

from cpns_measure.parse_official_release import parse_release_rows


def test_parse_kompas_li_format() -> None:
    html = b"<html><body><ul><li>Kementerian Keuangan: 11.426 pelamar, 4.093 submit</li></ul></body></html>"
    rows = parse_release_rows(html)
    assert rows == {"Kementerian Keuangan": (11426, 4093)}


def test_parse_detik_numbered_format_with_aliases() -> None:
    html = (
        "<html><body><p>Berikut daftar: 1. Badan Pusat Statistik (BPS) "
        "Pelamar: 59.562 orang Submit: 24.457 orang "
        "20. Kementerian Pendidikan Tinggi, Sains dan Teknologi "
        "Pelamar: 4.698 orang Submit: 573 orang "
        "21. Kejaksaan RI Pelamar: 4.211 orang Submit: 736 orang</p></body></html>"
    ).encode()
    rows = parse_release_rows(html)
    assert rows["Badan Pusat Statistik"] == (59562, 24457)
    assert rows["Kementerian Pendidikan Tinggi, Sains, dan Teknologi"] == (4698, 573)
    assert rows["Kejaksaan Republik Indonesia"] == (4211, 736)
