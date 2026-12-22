"""Crude scenario projection of the national total to the registration deadline.

Official total points loaded from `data/reference/official_instance_*.csv`
(plus early November/December totals). This is a sensitivity aid, not a promise.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from .config import ESTIMATE_DIR, REFERENCE_DIR, official_growth_points

POINTS = official_growth_points()
CLOSE = datetime.fromisoformat("2026-12-21T23:59:00+07:00")
CAP = 3_000_000


def days_since_start(stamp: str) -> float:
    start = datetime.fromisoformat("2026-11-27T00:00:00+07:00")
    return (datetime.fromisoformat(stamp) - start).total_seconds() / 86_400


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-dir", type=Path, default=REFERENCE_DIR)
    parser.add_argument("--out", type=Path, default=ESTIMATE_DIR / "projection.json")
    args = parser.parse_args()

    points = official_growth_points(args.reference_dir)
    x = np.array([days_since_start(stamp) for stamp, _ in points])
    y = np.array([value for _, value in points], dtype=float)
    target = (CLOSE - datetime.fromisoformat("2026-11-27T00:00:00+07:00")).total_seconds() / 86_400

    slope, intercept = np.polyfit(x, y, 1)
    linear = slope * target + intercept
    growth = np.polyfit(x, np.log(y), 1)[0]
    rem_days = max(0.0, target - x[-1])
    exponential = float(y[-1] * np.exp(growth * rem_days))
    if len(x) >= 2 and x[-1] > x[-2] and y[-2] > 0:
        recent_exp = float(y[-1] * ((y[-1] / y[-2]) ** (rem_days / (x[-1] - x[-2]))))
    else:
        recent_exp = exponential

    high_cap = max(float(CAP), exponential, recent_exp)
    scenario_low = max(float(y[-1]), float(linear))
    scenario_mid = min(high_cap, max(float(y[-1]), exponential))

    result = {
        "as_of_wib": points[-1][0],
        "close_wib": CLOSE.isoformat(),
        "observed_last": int(y[-1]),
        "scenario_low_linear": int(scenario_low),
        "scenario_mid": int(scenario_mid),
        "scenario_high_cap": int(high_cap),
        "daily_linear_increment": round(float(slope), 1),
        "daily_log_growth": round(float(growth), 4),
        "n_points": len(points),
        "method": (
            f"{len(points)} titik total resmi; ekstrapolasi linear/eksponensial"
            + (
                " (observed > cap 3 juta; high memakai eksponensial/laju akhir)"
                if y[-1] >= CAP
                else ", cap proyeksi BKN 3 juta"
            )
        ),
        "status": "asumsi yang harus diuji",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
