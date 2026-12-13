"""Create the DuckDB schema."""

from __future__ import annotations

import argparse
from pathlib import Path

from .config import REPO_ROOT
from .store import connect


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=Path, default=REPO_ROOT / "data" / "cpns.duckdb")
    parser.add_argument("--schema", type=Path, default=REPO_ROOT / "schema" / "schema.sql")
    args = parser.parse_args()
    con = connect(args.db)
    con.execute(args.schema.read_text(encoding="utf-8"))
    print(f"schema applied to {args.db}")


if __name__ == "__main__":
    main()
