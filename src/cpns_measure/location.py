"""Shared universal geographic unit-location classifier for cpns_measure and cpns_skd."""

from __future__ import annotations

import math
import re
from typing import Any

MACRO_REGIONS: tuple[str, ...] = (
    "pusat_jabodetabek",
    "jawa_bali",
    "sumatera",
    "kalimantan_sulawesi",
    "nt_maluku_papua",
    "lainnya_nasional",
)


def _normalize_text(value: Any) -> str:
    """Normalize arbitrary input (including None/NaN) to space-separated uppercase tokens."""
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    text = str(value).strip()
    if not text or text.casefold() in {"nan", "none", "null"}:
        return ""
    return re.sub(r"[^A-Z0-9]+", " ", text.upper()).strip()


def _compile_word_pattern(terms: tuple[str, ...]) -> re.Pattern[str]:
    """Compile a strict word-boundary regex for normalized uppercase terms."""
    escaped = [re.escape(term) for term in sorted(terms, key=len, reverse=True)]
    return re.compile(r"\b(?:" + "|".join(escaped) + r")\b")


# Specific multi-region or named unit prefixes checked before generic province/city tokens.
_SPECIAL_UNIT_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        _compile_word_pattern((
            "WILAYAH JAWA BALI DAN NUSA TENGGARA",
            "JAWA BALI DAN NUSA TENGGARA",
        )),
        "jawa_bali",
    ),
    # Balai Pemantapan Kawasan Hutan (BPKH) Wilayah I..XXII
    (
        _compile_word_pattern((
            "BALAI PEMANTAPAN KAWASAN HUTAN WILAYAH I",
            "BALAI PEMANTAPAN KAWASAN HUTAN WILAYAH II",
            "BALAI PEMANTAPAN KAWASAN HUTAN WILAYAH XII",
            "BALAI PEMANTAPAN KAWASAN HUTAN WILAYAH XIII",
            "BALAI PEMANTAPAN KAWASAN HUTAN WILAYAH XVIII",
            "BALAI PEMANTAPAN KAWASAN HUTAN WILAYAH XIX",
            "BALAI PEMANTAPAN KAWASAN HUTAN WILAYAH XX",
        )),
        "sumatera",
    ),
    (
        _compile_word_pattern((
            "BALAI PEMANTAPAN KAWASAN HUTAN WILAYAH III",
            "BALAI PEMANTAPAN KAWASAN HUTAN WILAYAH IV",
            "BALAI PEMANTAPAN KAWASAN HUTAN WILAYAH V",
            "BALAI PEMANTAPAN KAWASAN HUTAN WILAYAH VI",
            "BALAI PEMANTAPAN KAWASAN HUTAN WILAYAH VII",
            "BALAI PEMANTAPAN KAWASAN HUTAN WILAYAH XV",
            "BALAI PEMANTAPAN KAWASAN HUTAN WILAYAH XVI",
            "BALAI PEMANTAPAN KAWASAN HUTAN WILAYAH XXI",
            "BALAI PEMANTAPAN KAWASAN HUTAN WILAYAH XXII",
        )),
        "kalimantan_sulawesi",
    ),
    (
        _compile_word_pattern((
            "BALAI PEMANTAPAN KAWASAN HUTAN WILAYAH VIII",
            "BALAI PEMANTAPAN KAWASAN HUTAN WILAYAH XI",
        )),
        "jawa_bali",
    ),
    (
        _compile_word_pattern((
            "BALAI PEMANTAPAN KAWASAN HUTAN WILAYAH IX",
            "BALAI PEMANTAPAN KAWASAN HUTAN WILAYAH X",
            "BALAI PEMANTAPAN KAWASAN HUTAN WILAYAH XIV",
            "BALAI PEMANTAPAN KAWASAN HUTAN WILAYAH XVII",
        )),
        "nt_maluku_papua",
    ),
    # Balai Pengelolaan Hutan Lestari (BPHL) Wilayah I..XVIII
    (
        _compile_word_pattern((
            "BALAI PENGELOLAAN HUTAN LESTARI WILAYAH I",
            "BALAI PENGELOLAAN HUTAN LESTARI WILAYAH II",
            "BALAI PENGELOLAAN HUTAN LESTARI WILAYAH III",
            "BALAI PENGELOLAAN HUTAN LESTARI WILAYAH IV",
            "BALAI PENGELOLAAN HUTAN LESTARI WILAYAH V",
            "BALAI PENGELOLAAN HUTAN LESTARI WILAYAH VI",
        )),
        "sumatera",
    ),
    (
        _compile_word_pattern((
            "BALAI PENGELOLAAN HUTAN LESTARI WILAYAH VII",
            "BALAI PENGELOLAAN HUTAN LESTARI WILAYAH VIII",
        )),
        "jawa_bali",
    ),
    (
        _compile_word_pattern((
            "BALAI PENGELOLAAN HUTAN LESTARI WILAYAH IX",
            "BALAI PENGELOLAAN HUTAN LESTARI WILAYAH X",
            "BALAI PENGELOLAAN HUTAN LESTARI WILAYAH XI",
            "BALAI PENGELOLAAN HUTAN LESTARI WILAYAH XII",
            "BALAI PENGELOLAAN HUTAN LESTARI WILAYAH XIII",
            "BALAI PENGELOLAAN HUTAN LESTARI WILAYAH XIV",
            "BALAI PENGELOLAAN HUTAN LESTARI WILAYAH XV",
        )),
        "kalimantan_sulawesi",
    ),
    (
        _compile_word_pattern((
            "BALAI PENGELOLAAN HUTAN LESTARI WILAYAH XVI",
            "BALAI PENGELOLAAN HUTAN LESTARI WILAYAH XVII",
            "BALAI PENGELOLAAN HUTAN LESTARI WILAYAH XVIII",
        )),
        "nt_maluku_papua",
    ),
    # Balai Penyuluhan dan Pengembangan SDM (BP2SDM) Wilayah I..VII
    (
        _compile_word_pattern((
            "BALAI PENYULUHAN DAN PENGEMBANGAN SUMBER DAYA MANUSIA WILAYAH I",
            "BALAI PENYULUHAN DAN PENGEMBANGAN SUMBER DAYA MANUSIA WILAYAH II",
        )),
        "sumatera",
    ),
    (
        _compile_word_pattern((
            "BALAI PENYULUHAN DAN PENGEMBANGAN SUMBER DAYA MANUSIA WILAYAH III",
        )),
        "pusat_jabodetabek",
    ),
    (
        _compile_word_pattern((
            "BALAI PENYULUHAN DAN PENGEMBANGAN SUMBER DAYA MANUSIA WILAYAH IV",
            "BALAI PENYULUHAN DAN PENGEMBANGAN SUMBER DAYA MANUSIA WILAYAH VI",
        )),
        "kalimantan_sulawesi",
    ),
    (
        _compile_word_pattern((
            "BALAI PENYULUHAN DAN PENGEMBANGAN SUMBER DAYA MANUSIA WILAYAH V",
        )),
        "jawa_bali",
    ),
    (
        _compile_word_pattern((
            "BALAI PENYULUHAN DAN PENGEMBANGAN SUMBER DAYA MANUSIA WILAYAH VII",
        )),
        "nt_maluku_papua",
    ),
    # Balai Perbenihan Tanaman Hutan (BPTH)
    (
        _compile_word_pattern((
            "BALAI PERBENIHAN TANAMAN HUTAN WILAYAH I",
        )),
        "sumatera",
    ),
    (
        _compile_word_pattern((
            "BALAI PERBENIHAN TANAMAN HUTAN WILAYAH II",
        )),
        "kalimantan_sulawesi",
    ),
    (
        _compile_word_pattern((
            "BALAI PERBENIHAN TANAMAN HUTAN WILAYAH III",
        )),
        "jawa_bali",
    ),
    # Balai Pelestarian Kebudayaan (BPK) Wilayah I..XXIII
    (
        _compile_word_pattern((
            "BALAI PELESTARIAN KEBUDAYAAN WILAYAH I",
            "BALAI PELESTARIAN KEBUDAYAAN WILAYAH II",
            "BALAI PELESTARIAN KEBUDAYAAN WILAYAH III",
            "BALAI PELESTARIAN KEBUDAYAAN WILAYAH IV",
            "BALAI PELESTARIAN KEBUDAYAAN WILAYAH V",
            "BALAI PELESTARIAN KEBUDAYAAN WILAYAH VI",
            "BALAI PELESTARIAN KEBUDAYAAN WILAYAH VII",
        )),
        "sumatera",
    ),
    (
        _compile_word_pattern((
            "BALAI PELESTARIAN KEBUDAYAAN WILAYAH VIII",
            "BALAI PELESTARIAN KEBUDAYAAN WILAYAH IX",
            "BALAI PELESTARIAN KEBUDAYAAN WILAYAH X",
            "BALAI PELESTARIAN KEBUDAYAAN WILAYAH XI",
            "BALAI PELESTARIAN KEBUDAYAAN WILAYAH XV",
        )),
        "jawa_bali",
    ),
    (
        _compile_word_pattern((
            "BALAI PELESTARIAN KEBUDAYAAN WILAYAH XII",
            "BALAI PELESTARIAN KEBUDAYAAN WILAYAH XIII",
            "BALAI PELESTARIAN KEBUDAYAAN WILAYAH XIV",
            "BALAI PELESTARIAN KEBUDAYAAN WILAYAH XVII",
            "BALAI PELESTARIAN KEBUDAYAAN WILAYAH XVIII",
            "BALAI PELESTARIAN KEBUDAYAAN WILAYAH XIX",
        )),
        "kalimantan_sulawesi",
    ),
    (
        _compile_word_pattern((
            "BALAI PELESTARIAN KEBUDAYAAN WILAYAH XVI",
            "BALAI PELESTARIAN KEBUDAYAAN WILAYAH XX",
            "BALAI PELESTARIAN KEBUDAYAAN WILAYAH XXI",
            "BALAI PELESTARIAN KEBUDAYAAN WILAYAH XXII",
            "BALAI PELESTARIAN KEBUDAYAAN WILAYAH XXIII",
        )),
        "nt_maluku_papua",
    ),
)

# Macro-region geographic patterns (word-boundary matched).
# Ordered from eastern/specific island groups toward western/Jabodetabek so that
# explicit regional identifiers (e.g. Universitas Nusa Cendana, Papua Barat)
# are never swallowed by generic terms.
_REGION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "nt_maluku_papua",
        _compile_word_pattern((
            # Provinces & islands
            "NUSA TENGGARA TIMUR",
            "NUSA TENGGARA BARAT",
            "NTT",
            "NTB",
            "MALUKU UTARA",
            "MALUKU",
            "PAPUA BARAT DAYA",
            "PAPUA BARAT",
            "PAPUA TENGAH",
            "PAPUA PEGUNUNGAN",
            "PAPUA SELATAN",
            "PAPUA",
            "FLORES",
            "SUMBA",
            "SUMBAWA",
            "LOMBOK",
            "TIMOR",
            "TIMOR TENGAH SELATAN",
            "TIMOR TENGAH UTARA",
            "ROTE",
            "ALOR",
            "HALMAHERA",
            "SERAM",
            "BURU",
            # Cities / regencies
            "KUPANG",
            "MATARAM",
            "BIMA",
            "ENDE",
            "MAUMERE",
            "LABUAN BAJO",
            "ATAMBUA",
            "WAINGAPU",
            "DOMPU",
            "PRAYA",
            "SELONG",
            "AMBON",
            "TUAL",
            "TERNATE",
            "TIDORE",
            "SOFIFI",
            "JAYAPURA",
            "MERAUKE",
            "MANOKWARI",
            "SORONG",
            "NABIRE",
            "TIMIKA",
            "BIAK",
            "WAMENA",
            "FAKFAK",
            "KAIMANA",
            # National parks, watersheds, & PTN
            "KELIMUTU",
            "KOMODO",
            "DODOKAN MOYOSARI",
            "MEMBERAMO",
            "WAEHAPU BATU MERAH",
            "UNIVERSITAS NUSA CENDANA",
            "UNIVERSITAS TIMOR",
            "UNIVERSITAS MATARAM",
            "UNIVERSITAS PATTIMURA",
            "UNIVERSITAS KHAIRUN",
            "UNIVERSITAS CENDERAWASIH",
            "UNIVERSITAS PAPUA",
            "UNIVERSITAS MUSAMUS",
            "POLITEKNIK NEGERI KUPANG",
            "POLITEKNIK NEGERI AMBON",
            "POLITEKNIK PERTANIAN NEGERI KUPANG",
        )),
    ),
    (
        "kalimantan_sulawesi",
        _compile_word_pattern((
            # Provinces
            "KALIMANTAN BARAT",
            "KALIMANTAN TENGAH",
            "KALIMANTAN SELATAN",
            "KALIMANTAN TIMUR",
            "KALIMANTAN UTARA",
            "KALIMANTAN",
            "SULAWESI UTARA",
            "SULAWESI TENGAH",
            "SULAWESI SELATAN",
            "SULAWESI TENGGARA",
            "SULAWESI BARAT",
            "SULAWESI",
            "GORONTALO",
            # Cities / regencies
            "PONTIANAK",
            "SINGKAWANG",
            "SAMBAS",
            "MEMPAWAH",
            "KETAPANG",
            "SINTANG",
            "PALANGKA RAYA",
            "PALANGKARAYA",
            "SAMPIT",
            "PANGKALAN BUN",
            "BANJARMASIN",
            "BANJARBARU",
            "TANAH LAUT",
            "MARTAPURA",
            "SAMARINDA",
            "BALIKPAPAN",
            "BONTANG",
            "KUTAI",
            "TARAKAN",
            "NUNUKAN",
            "BULUNGAN",
            "TANJUNG SELOR",
            "NUSANTARA",
            "MANADO",
            "BITUNG",
            "TOMOHON",
            "KOTAMOBAGU",
            "TAHUNA",
            "PALU",
            "POSO",
            "TOLITOLI",
            "LUWUK",
            "MAKASSAR",
            "PAREPARE",
            "PALOPO",
            "GOWA",
            "MAROS",
            "BONE",
            "KENDARI",
            "BAUBAU",
            "KONAWE",
            "KONAWE SELATAN",
            "KOLAKA",
            "WAKATOBI",
            "MAMUJU",
            "MAJENE",
            # National parks, watersheds, & PTN
            "BARITO",
            "KAPUAS",
            "MAHAKAM",
            "MAHAKAM BERAU",
            "KAYAN MENTARANG",
            "SEBANGAU",
            "BOGANI NANI WARTABONE",
            "BONE LIMBOTO",
            "KARAMA",
            "KONAWEHA",
            "PALU POSO",
            "TONDANO",
            "UNIVERSITAS HASANUDDIN",
            "UNIVERSITAS NEGERI MAKASSAR",
            "UNIVERSITAS TANJUNGPURA",
            "UNIVERSITAS PALANGKA RAYA",
            "UNIVERSITAS LAMBUNG MANGKURAT",
            "UNIVERSITAS MULAWARMAN",
            "UNIVERSITAS SAM RATULANGI",
            "UNIVERSITAS NEGERI MANADO",
            "UNIVERSITAS NEGERI GORONTALO",
            "UNIVERSITAS TADULAKO",
            "UNIVERSITAS HALU OLEO",
            "UNIVERSITAS SULAWESI BARAT",
            "INSTITUT TEKNOLOGI KALIMANTAN",
            "POLITEKNIK NEGERI PONTIANAK",
            "POLITEKNIK NEGERI SAMARINDA",
            "POLITEKNIK NEGERI BANJARMASIN",
            "POLITEKNIK NEGERI MANADO",
            "POLITEKNIK NEGERI UJUNG PANDANG",
        )),
    ),
    (
        "sumatera",
        _compile_word_pattern((
            # Provinces
            "ACEH",
            "SUMATERA UTARA",
            "SUMATERA BARAT",
            "RIAU",
            "KEPULAUAN RIAU",
            "KEP RIAU",
            "JAMBI",
            "SUMATERA SELATAN",
            "BENGKULU",
            "LAMPUNG",
            "KEPULAUAN BANGKA BELITUNG",
            "BANGKA BELITUNG",
            "SUMATERA",
            # Cities / regencies
            "BANDA ACEH",
            "LHOKSEUMAWE",
            "LANGSA",
            "SABANG",
            "MEDAN",
            "BINJAI",
            "PEMATANGSIANTAR",
            "SIBOLGA",
            "PADANGSIDIMPUAN",
            "NIAS",
            "DELI SERDANG",
            "PADANG",
            "BUKITTINGGI",
            "PAYAKUMBUH",
            "PADANGPANJANG",
            "SOLOK",
            "PARIAMAN",
            "PEKANBARU",
            "DUMAI",
            "BENGKALIS",
            "SIAK",
            "BATAM",
            "TANJUNGPINANG",
            "TANJUNG PINANG",
            "BINTAN",
            "NATUNA",
            "KERINCI",
            "PALEMBANG",
            "LUBUKLINGGAU",
            "PRABUMULIH",
            "PAGAR ALAM",
            "REJANG LEBONG",
            "CURUP",
            "BANDAR LAMPUNG",
            "METRO",
            "PANGKALPINANG",
            "PANGKAL PINANG",
            "BELITUNG",
            "BELITUNG TIMUR",
            "BANGKA",
            # National parks, watersheds, & PTN
            "BATANGHARI",
            "MUSI",
            "KERINCI SEBLAT",
            "BUNG HATTA",
            "UNIVERSITAS SYIAH KUALA",
            "UNIVERSITAS SUMATERA UTARA",
            "UNIVERSITAS NEGERI MEDAN",
            "UNIVERSITAS ANDALAS",
            "UNIVERSITAS NEGERI PADANG",
            "INSTITUT SENI INDONESIA PADANGPANJANG",
            "UNIVERSITAS RIAU",
            "UNIVERSITAS JAMBI",
            "UNIVERSITAS SRIWIJAYA",
            "UNIVERSITAS BENGKULU",
            "UNIVERSITAS LAMPUNG",
            "INSTITUT TEKNOLOGI SUMATERA",
            "UNIVERSITAS BANGKA BELITUNG",
            "UNIVERSITAS MARITIM RAJA ALI HAJI",
            "POLITEKNIK NEGERI BATAM",
            "POLITEKNIK NEGERI PADANG",
            "POLITEKNIK NEGERI MEDAN",
            "POLITEKNIK NEGERI SRIWIJAYA",
            "POLITEKNIK NEGERI LAMPUNG",
            "POLITEKNIK PERTANIAN NEGERI PAYAKUMBUH",
            "AKADEMI KOMUNITAS NEGERI REJANG LEBONG",
        )),
    ),
    (
        "pusat_jabodetabek",
        _compile_word_pattern((
            # DKI Jakarta & Jabodetabek cities/regencies
            "DKI JAKARTA",
            "DAERAH KHUSUS JAKARTA",
            "DAERAH KHUSUS IBUKOTA JAKARTA",
            "JAKARTA PUSAT",
            "JAKARTA UTARA",
            "JAKARTA BARAT",
            "JAKARTA SELATAN",
            "JAKARTA TIMUR",
            "JAKARTA",
            "KEPULAUAN SERIBU",
            "JABODETABEK",
            "BOGOR",
            "DEPOK",
            "TANGERANG SELATAN",
            "TANGERANG",
            "BEKASI",
            "CIBINONG",
            "SERPONG",
            "CIKARANG",
            "PONDOK CABE",
            # Watersheds, & Jabodetabek PTN / central technical units
            "CITARUM CILIWUNG",
            "CILIWUNG",
            "UNIVERSITAS INDONESIA",
            "INSTITUT PERTANIAN BOGOR",
            "UNIVERSITAS NEGERI JAKARTA",
            "UNIVERSITAS TERBUKA",
            "POLITEKNIK NEGERI JAKARTA",
            "POLITEKNIK NEGERI MEDIA KREATIF",
            "BALAI TEKNOLOGI AIR MINUM",
            "BALAI BESAR PERAKITAN DAN MODERNISASI PASCAPANEN PERTANIAN",
            "BALAI PENGUJIAN MUTU DAN SERTIFIKASI PRODUK HEWAN",
        )),
    ),
    (
        "jawa_bali",
        _compile_word_pattern((
            # Provinces
            "JAWA BARAT",
            "JAWA TENGAH",
            "JAWA TIMUR",
            "D I YOGYAKARTA",
            "DAERAH ISTIMEWA YOGYAKARTA",
            "YOGYAKARTA",
            "BANTEN",
            "BALI",
            "JAWA",
            # Cities / regencies
            "BANDUNG",
            "CIMAHI",
            "CIREBON",
            "TASIKMALAYA",
            "GARUT",
            "SUKABUMI",
            "SUBANG",
            "SUMEDANG",
            "INDRAMAYU",
            "KARAWANG",
            "PURWAKARTA",
            "CIANJUR",
            "MAJALENGKA",
            "KUNINGAN",
            "PANGANDARAN",
            "BANJAR",
            "SERANG",
            "CILEGON",
            "PANDEGLANG",
            "LEBAK",
            "SEMARANG",
            "SURAKARTA",
            "SOLO",
            "SALATIGA",
            "MAGELANG",
            "PEKALONGAN",
            "TEGAL",
            "PURWOKERTO",
            "BANYUMAS",
            "CILACAP",
            "KUDUS",
            "PATI",
            "JEPARA",
            "REMBANG",
            "KEBUMEN",
            "KLATEN",
            "BOYOLALI",
            "SRAGEN",
            "WONOGIRI",
            "SLEMAN",
            "BANTUL",
            "GUNUNGKIDUL",
            "KULON PROGO",
            "SURABAYA",
            "MALANG",
            "BATU",
            "KEDIRI",
            "BLITAR",
            "MADIUN",
            "MOJOKERTO",
            "PASURUAN",
            "PROBOLINGGO",
            "BANYUWANGI",
            "JEMBER",
            "SIDOARJO",
            "GRESIK",
            "LAMONGAN",
            "TUBAN",
            "BOJONEGORO",
            "JOMBANG",
            "NGANJUK",
            "NGAWI",
            "MAGETAN",
            "PONOROGO",
            "PACITAN",
            "TULUNGAGUNG",
            "TRENGGALEK",
            "LUMAJANG",
            "BONDOWOSO",
            "SITUBONDO",
            "BANGKALAN",
            "SAMPANG",
            "PAMEKASAN",
            "SUMENEP",
            "DENPASAR",
            "BADUNG",
            "GIANYAR",
            "TABANAN",
            "BULELENG",
            "KARANGASEM",
            "KLUNGKUNG",
            "BANGLI",
            "JEMBRANA",
            # National parks, watersheds, & PTN / regional technical units
            "CIMANUK CITANDUY",
            "PEMALI JRATUN",
            "SERAYU OPAK PROGO",
            "UNDA ANYAR",
            "GUNUNG CIREMAI",
            "INSTITUT TEKNOLOGI BANDUNG",
            "UNIVERSITAS PADJADJARAN",
            "UNIVERSITAS PENDIDIKAN INDONESIA",
            "INSTITUT SENI BUDAYA INDONESIA BANDUNG",
            "UNIVERSITAS SILIWANGI",
            "UNIVERSITAS SINGAPERBANGSA",
            "UNIVERSITAS SULTAN AGENG TIRTAYASA",
            "UNIVERSITAS JENDERAL SOEDIRMAN",
            "UNIVERSITAS DIPONEGORO",
            "UNIVERSITAS NEGERI SEMARANG",
            "UNIVERSITAS SEBELAS MARET",
            "UNIVERSITAS TIDAR",
            "UNIVERSITAS GADJAH MADA",
            "UNIVERSITAS NEGERI YOGYAKARTA",
            "INSTITUT SENI INDONESIA YOGYAKARTA",
            "UNIVERSITAS AIRLANGGA",
            "INSTITUT TEKNOLOGI SEPULUH NOPEMBER",
            "UNIVERSITAS BRAWIJAYA",
            "UNIVERSITAS NEGERI MALANG",
            "UNIVERSITAS NEGERI SURABAYA",
            "UNIVERSITAS JEMBER",
            "UNIVERSITAS TRUNOJOYO",
            "UNIVERSITAS UDAYANA",
            "UNIVERSITAS PENDIDIKAN GANESHA",
            "INSTITUT SENI INDONESIA DENPASAR",
            "POLITEKNIK NEGERI BANDUNG",
            "POLITEKNIK NEGERI SUBANG",
            "POLITEKNIK NEGERI SEMARANG",
            "POLITEKNIK NEGERI MALANG",
            "POLITEKNIK NEGERI BALI",
            "AKADEMI METROLOGI DAN INSTRUMENTASI",
            "BALAI BESAR PERAKITAN DAN MODERNISASI PERTANIAN TANAMAN PADI",
            "BALAI PERAKITAN DAN PENGUJIAN TANAMAN ANEKA KACANG",
            "BALAI BESAR PENGEMBANGAN PENJAMINAN MUTU PENDIDIKAN VOKASI BIDANG PERTANIAN",
            "BALAI BESAR PENGEMBANGAN PENJAMINAN MUTU PENDIDIKAN VOKASI BIDANG OTOMOTIF DAN ELEKTRONIKA",
            "BALAI BESAR PENGEMBANGAN PENJAMINAN MUTU PENDIDIKAN VOKASI BIDANG SENI DAN BUDAYA",
        )),
    ),
)

# Central-ministry / central-headquarters fallback patterns, applied ONLY when
# no specific geographic identifier matched.
_CENTRAL_FALLBACK_PATTERN = _compile_word_pattern((
    "SEKRETARIAT JENDERAL",
    "INSPEKTORAT JENDERAL",
    "SEKRETARIAT UTAMA",
    "SEKRETARIAT BADAN",
    "BIRO PERENCANAAN",
    "BIRO HUKUM",
    "BIRO UMUM",
    "BIRO KEUANGAN",
    "BIRO ORGANISASI",
    "BIRO HUBUNGAN MASYARAKAT",
    "BIRO SUMBER DAYA MANUSIA",
    "BIRO PENGELOLAAN BARANG MILIK NEGARA",
    "PUSAT DATA DAN TEKNOLOGI INFORMASI",
    "PUSAT DATA DAN INFORMASI",
    "PUSAT KEBIJAKAN",
    "PUSAT PERBUKUAN",
    "PUSAT PENDIDIKAN",
    "PUSAT PELATIHAN",
    "PUSAT PENYULUHAN",
    "PUSAT PENGEMBANGAN",
    "PUSAT PENILAIAN",
    "PUSAT KURIKULUM",
    "PUSAT BIBLIOGRAFI",
    "PUSAT PRESERVASI",
    "PUSAT PENANGANAN ISU STRATEGIS",
    "DIREKTORAT JENDERAL",
    "DEPUTI",
    "PUSJARAH POLRI",
    "SEKRETARIAT DEWAN KEHORMATAN PENYELENGGARA PEMILU",
    "KLINIK PRATAMA",
    "BADAN PENGAWASAN KEUANGAN DAN PEMBANGUNAN",
    "BADAN TEKNOLOGI INFORMASI DAN INTELIJEN KEUANGAN",
    "PERPUSTAKAAN NASIONAL RI",
    "SEKRETARIAT JENDERAL DPR RI",
))


def _match_region(text: str) -> str | None:
    """Match specific unit rules and geographic macro-region patterns."""
    if not text:
        return None
    for pattern, region in _SPECIAL_UNIT_RULES:
        if pattern.search(text):
            return region
    for region, pattern in _REGION_PATTERNS:
        if pattern.search(text):
            return region
    return None


def classify_location_region(
    lokasi_formasi: Any,
    kota_kab_formasi: Any = None,
    *,
    instansi: Any = None,
) -> str:
    """Classify an agency unit placement into one of six macro-regions.

    Specific geographic identifiers (provinces, cities, islands, national parks,
    watersheds, regional unit codes, and universities) take precedence over
    generic central-ministry hierarchy prefixes and ``kota_kab_formasi == 'Pusat'``.
    """
    loc_norm = _normalize_text(lokasi_formasi)
    kota_norm = _normalize_text(kota_kab_formasi)
    inst_norm = _normalize_text(instansi)

    if not loc_norm and not kota_norm and not inst_norm:
        return "lainnya_nasional"

    # 1. Explicit non-Pusat kota_kab_formasi is an authoritative geographic field.
    if kota_norm and kota_norm != "PUSAT":
        matched = _match_region(kota_norm)
        if matched is not None:
            return matched

    # 2. Specific geographic identifiers in lokasi_formasi (before central prefixes).
    matched = _match_region(loc_norm)
    if matched is not None:
        return matched

    # 3. Regional agency name (e.g. Pemerintah Provinsi DKI Jakarta) if provided.
    matched = _match_region(inst_norm)
    if matched is not None:
        return matched

    # 4. Central-ministry / headquarters fallback when no regional identifier matched.
    if kota_norm == "PUSAT":
        return "pusat_jabodetabek"
    if _CENTRAL_FALLBACK_PATTERN.search(loc_norm):
        return "pusat_jabodetabek"

    return "lainnya_nasional"
