"""Crude scenario projection of the national total to the registration deadline.

Three official total points only. This is a sensitivity aid, not a promise.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from .config import ESTIMATE_DIR, WIB

POINTS = [
    ("2026-11-30T12:43:00+07:00", 217_300),
    ("2026-12-01T09:49:00+07:00", 297_061),
    ("2026-12-04T11:00:00+07:00", 570_546),
    ("2026-12-08T09:30:00+07:00", 886_583),
    ("2026-12-13T15:00:00+07:00", 1_344_547),
    ("2026-12-14T14:30:00+07:00", 1_478_338),
    ("2026-12-15T15:00:00+07:00", 1_653_481),
    ("2026-12-17T08:00:00+07:00", 1_967_538),
]
CLOSE = datetime.fromisoformat("2026-12-21T23:59:00+07:00")
CAP = 3_000_000


def days_since_start(stamp: str) -> float:
    start = datetime.fromisoformat("2026-11-27T00:00:00+07:00")
    return (datetime.fromisoformat(stamp) - start).total_seconds() / 86_400


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ESTIMATE_DIR / "projection.json")
    args = parser.parse_args()

    x = np.array([days_since_start(stamp) for stamp, _ in POINTS])
    y = np.array([value for _, value in POINTS], dtype=float)
    target = (CLOSE - datetime.fromisoformat("2026-11-27T00:00:00+07:00")).total_seconds() / 86_400

    slope, intercept = np.polyfit(x, y, 1)
    linear = slope * target + intercept
    growth = np.polyfit(x, np.log(y), 1)[0]
    exponential = float(y[-1] * np.exp(growth * (target - x[-1])))

    result = {
        "as_of_wib": POINTS[-1][0],
        "close_wib": CLOSE.isoformat(),
        "observed_last": int(y[-1]),
        "scenario_low_linear": int(max(y[-1], linear)),
        "scenario_mid": int(min(CAP, max(y[-1], exponential))),
        "scenario_high_cap": CAP,
        "daily_linear_increment": round(float(slope), 1),
        "daily_log_growth": round(float(growth), 4),
        "method": "3 titik total resmi; ekstrapolasi linear/eksponensial, cap proyeksi BKN 3 juta",
        "status": "asumsi yang harus diuji",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
