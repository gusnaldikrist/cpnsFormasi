"""EDA report over historical strata used by the EB model (ticket 03)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .constants import DEFAULT_SKD_DB
from .model_eb import aggregate_hygiene, load_training_frames, render_eda_markdown


def main() -> None:
    parser = argparse.ArgumentParser(description="Render SKD strata EDA audit (2024-only hygiene)")
    parser.add_argument("--db", type=Path, default=DEFAULT_SKD_DB)
    parser.add_argument("--out", type=Path, default=DEFAULT_SKD_DB.with_name("eda_audit.md"))
    args = parser.parse_args()

    formations, participants = load_training_frames(args.db)
    per_formation, pg_scores, audit = aggregate_hygiene(formations, participants)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render_eda_markdown(per_formation, pg_scores, audit), encoding="utf-8")
    print(json.dumps({"out": str(args.out), **audit}, indent=2))


if __name__ == "__main__":
    main()
