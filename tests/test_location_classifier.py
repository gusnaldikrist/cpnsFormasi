"""Unit tests for the shared universal geographic unit-location classifier."""

from __future__ import annotations

import pytest

from cpns_measure.location import MACRO_REGIONS, classify_location_region
from cpns_skd import classify_location_region as skd_classify_location_region


def test_shared_helper_identity() -> None:
    assert classify_location_region is skd_classify_location_region
    assert len(MACRO_REGIONS) == 6


@pytest.mark.parametrize(
    ("lokasi", "kota", "expected"),
    [
        ("Sekretariat Jenderal | Biro Perencanaan", "Pusat", "pusat_jabodetabek"),
        ("Universitas Indonesia | Direktorat SDM", None, "pusat_jabodetabek"),
        ("Institut Pertanian Bogor | LMITD", None, "pusat_jabodetabek"),
        ("Institut Teknologi Bandung | UPT Perpustakaan", None, "jawa_bali"),
        ("Universitas Negeri Surabaya | PSDKU Magetan", None, "jawa_bali"),
        ("Universitas Sumatera Utara | Perpustakaan", None, "sumatera"),
        ("Institut Teknologi Sumatera | UPA Perpustakaan", None, "sumatera"),
        ("Universitas Hasanuddin | UPT. Perpustakaan", None, "kalimantan_sulawesi"),
        ("Universitas Palangka Raya | UPA Perpustakaan", None, "kalimantan_sulawesi"),
        ("Universitas Nusa Cendana | UPT Perpustakaan", None, "nt_maluku_papua"),
        ("Universitas Pattimura | Fakultas Hukum", None, "nt_maluku_papua"),
        ("Unit Pelaksana Teknis Daerah", None, "lainnya_nasional"),
    ],
)
def test_all_six_macro_regions(lokasi: str, kota: str | None, expected: str) -> None:
    assert classify_location_region(lokasi, kota) == expected


@pytest.mark.parametrize(
    ("tricky_text", "expected"),
    [
        # "ENDE" inside "JENDERAL" must not match Ende (NTT)
        ("Kementerian Pertanian | SEKRETARIAT JENDERAL | BIRO PERENCANAAN", "pusat_jabodetabek"),
        ("Kementerian Kehutanan | Direktorat Jenderal Planologi Kehutanan | Sekretariat Direktorat Jenderal", "pusat_jabodetabek"),
        ("PERGURUAN TINGGI NEGERI | Universitas Jenderal Soedirman | Biro Umum", "jawa_bali"),
        # "ROTE" inside "PROTEKSI" / "PROTOKOL"
        ("Bagian Hubungan Masyarakat dan Protokol", "lainnya_nasional"),
        ("Balai Proteksi Tanaman", "lainnya_nasional"),
        # "ALOR" inside "KALORI"
        ("Direktorat Pengawasan Kalori dan Gizi", "lainnya_nasional"),
        # "BIMA" inside "BIMAS" / "KOMBINASI"
        ("Direktorat Jenderal Bimas Islam", "pusat_jabodetabek"),
        # "SOLO" inside "SOLUSI" / "KONSOLIDASI"
        ("Subbagian Konsolidasi Laporan", "lainnya_nasional"),
        # "PATI" inside "BUPATI" / "SIMPATI"
        ("Bagian Layanan Simpati Publik", "lainnya_nasional"),
        # "NIAS" inside "INISIASI" / "ORGANISASI"
        ("Biro Organisasi dan Tata Laksana", "pusat_jabodetabek"),
        ("Subbagian Inisiasi Program", "lainnya_nasional"),
    ],
)
def test_substring_collision_regressions(tricky_text: str, expected: str) -> None:
    assert classify_location_region(tricky_text) == expected


@pytest.mark.parametrize(
    ("place_text", "expected"),
    [
        ("Kantor Wilayah Kab. Ende", "nt_maluku_papua"),
        ("Unit Kerja Kab. Rote Ndao", "nt_maluku_papua"),
        ("Stasiun Karantina Kab. Alor", "nt_maluku_papua"),
        ("Kota Bima", "nt_maluku_papua"),
        ("Unit Kerja Solo", "jawa_bali"),
        ("Kab. Pati", "jawa_bali"),
        ("Kepulauan Nias", "sumatera"),
    ],
)
def test_short_place_names_match_on_word_boundaries(place_text: str, expected: str) -> None:
    assert classify_location_region(place_text) == expected


@pytest.mark.parametrize(
    ("lokasi", "kota", "expected"),
    [
        # Forestry units nested under Direktorat Jenderal
        (
            "Kementerian Kehutanan | Direktorat Jenderal Planologi Kehutanan | Balai Pemantapan Kawasan Hutan Wilayah X | Subbagian Tata Usaha",
            None,
            "nt_maluku_papua",
        ),
        (
            "Kementerian Kehutanan | Direktorat Jenderal Pengelolaan Hutan Lestari | Balai Pengelolaan Hutan Lestari Wilayah II | Subbagian Tata Usaha",
            None,
            "sumatera",
        ),
        (
            "Kementerian Kehutanan | Direktorat Jenderal Konservasi Sumber Daya Alam dan Ekosistem | Balai Taman Nasional Kelimutu | Subbagian Tata Usaha",
            None,
            "nt_maluku_papua",
        ),
        (
            "Kementerian Kehutanan | Direktorat Jenderal Konservasi Sumber Daya Alam dan Ekosistem | Balai Besar Taman Nasional Kerinci Seblat | Bagian Tata Usaha",
            None,
            "sumatera",
        ),
        (
            "Kementerian Kehutanan | Direktorat Jenderal Pengelolaan Daerah Aliran Sungai dan Rehabilitasi Hutan | Balai Pengelolaan Daerah Aliran Sungai Barito | Subbagian Tata Usaha",
            None,
            "kalimantan_sulawesi",
        ),
        (
            "Kementerian Kehutanan | Direktorat Jenderal Penegakan Hukum Kehutanan | Balai Penegakan Hukum Kehutanan Wilayah Jawa, Bali, dan Nusa Tenggara | Subbagian Tata Usaha",
            None,
            "jawa_bali",
        ),
        # Kemendikdasmen BPMP / BGTK / BBPPMPV
        (
            "Kementerian Pendidikan Dasar dan Menengah | Direktorat Jenderal Guru dan Tenaga Kependidikan | Balai Guru dan Tenaga Kependidikan Provinsi Sulawesi Utara",
            None,
            "kalimantan_sulawesi",
        ),
        (
            "Kementerian Pendidikan Dasar dan Menengah | Direktorat Jenderal Pendidikan Menengah dan Pendidikan Khusus | Balai Besar Pengembangan Penjaminan Mutu Pendidikan Vokasi Bidang Otomotif dan Elektronika | BAGIAN TATA USAHA",
            None,
            "jawa_bali",
        ),
        # BGN KPPG
        (
            "Badan Gizi Nasional | KPPG Kelas I Gorontalo | Bagian Umum dan Ketatausahaan",
            None,
            "kalimantan_sulawesi",
        ),
        # Kementan BRMP
        (
            "Kementerian Pertanian | BADAN PERAKITAN DAN MODERNISASI PERTANIAN | BALAI BESAR PENERAPAN MODERNISASI PERTANIAN NUSA TENGGARA TIMUR",
            None,
            "nt_maluku_papua",
        ),
        (
            "Kementerian Pertanian | BADAN PERAKITAN DAN MODERNISASI PERTANIAN | BALAI BESAR PERAKITAN DAN MODERNISASI PERTANIAN TANAMAN PADI",
            None,
            "jawa_bali",
        ),
        # BKKBN Perwakilan
        (
            "Kementerian Kependudukan dan Pembangunan Keluarga/BKKBN | Perwakilan BKKBN Provinsi Nusa Tenggara Timur | Sekretariat",
            None,
            "nt_maluku_papua",
        ),
        # 2024 kota_kab_formasi == 'Pusat' must not override regional lokasi_formasi
        (
            "KEMENTERIAN PENDIDIKAN, KEBUDAYAAN, RISET, DAN TEKNOLOGI | PERGURUAN TINGGI NEGERI | UNIVERSITAS LAMBUNG MANGKURAT | BIRO KEUANGAN DAN UMUM",
            "Pusat",
            "kalimantan_sulawesi",
        ),
    ],
)
def test_hierarchy_precedence_and_regional_units(
    lokasi: str, kota: str | None, expected: str
) -> None:
    assert classify_location_region(lokasi, kota) == expected


@pytest.mark.parametrize("bad_input", [None, "", "   ", float("nan"), "nan", "None"])
def test_missing_or_empty_inputs_return_fallback(bad_input: object) -> None:
    assert classify_location_region(bad_input) == "lainnya_nasional"
    assert classify_location_region(bad_input, bad_input) == "lainnya_nasional"
