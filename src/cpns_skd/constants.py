"""Shared constants for SKD prediction (KepmenPAN-RB 321/2024)."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SKD_DATA_DIR = REPO_ROOT / "data" / "skd"
DEFAULT_SKD_DB = SKD_DATA_DIR / "skd_hist.duckdb"
DEFAULT_PREDICTIONS = SKD_DATA_DIR / "baseline_predictions.csv"

# Passing-grade thresholds per subtest and total floor.
PG_TWK = 65
PG_TIU = 80
PG_TKP = 166
PG_FLOOR = 311
SCORE_CEILING = 550

DEFAULT_TARGET_CSV = (
    Path.home() / "vault" / "01-Projects" / "CPNS" / "04-Formasi" / "SSCASN-S1-Perpustakaan-2026.csv"
)
DEFAULT_MEASURE_DB = REPO_ROOT / "data" / "cpns.duckdb"
DEFAULT_ESTIMATES_CSV = REPO_ROOT / "data" / "estimates" / "estimates_all.csv"
DEFAULT_PROJECTION_JSON = REPO_ROOT / "data" / "estimates" / "projection.json"
DEFAULT_PREDICTIONS_2026 = SKD_DATA_DIR / "predictions_2026.csv"
DEFAULT_JOIN_AUDIT_JSON = SKD_DATA_DIR / "join_coverage.json"
DEFAULT_JOIN_AUDIT_MD = SKD_DATA_DIR / "join_coverage.md"
DEFAULT_OVERRIDE_CSV = SKD_DATA_DIR / "actual_applicants_override.csv"
DEFAULT_PERSONAL_CONFIG = SKD_DATA_DIR / "personal_scores.yaml"

# Personal subtest score bounds and passing grades (KepmenPAN-RB 321/2024).
SUBTEST_MAX = {"twk": 150, "tiu": 175, "tkp": 225}
SUBTEST_PG = {"twk": PG_TWK, "tiu": PG_TIU, "tkp": PG_TKP}
DEFAULT_PERSONAL_STD = {"twk": 12.0, "tiu": 14.0, "tkp": 16.0}

SCENARIO_BASE = "Base/Linear"
SCENARIO_STRESS = "Stress/High"
SCENARIO_FINAL_BKN = "FinalBKN"

DEFAULT_SCORE_GRID = (380, 400, 420, 440, 460)
BASELINE_SCENARIO = "historical2024_baseline"
# Ticket 1 only covers formations observed directly in 2024; the
# donor/new-agency tiers for 2026 targets arrive in ticket 03.
BASELINE_EVIDENCE_TIER = "Tier A"

PII_COLUMN_NAMES = {"nama", "no_peserta", "nomor_peserta", "nama_peserta"}
