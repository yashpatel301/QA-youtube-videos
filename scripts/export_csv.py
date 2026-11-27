"""Dump tables and views to exports/*.csv for Power BI (fallback when the Postgres connector isn't available)."""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tubeqa.db import get_engine  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "exports"
SOURCES = ["requests", "eval_runs", "eval_items", "videos", "vw_requests_daily", "vw_lang_pair", "vw_eval_summary"]


def main() -> None:
    OUT.mkdir(exist_ok=True)
    with get_engine().connect() as conn:
        for name in SOURCES:
            df = pd.read_sql_table(name, conn) if not name.startswith("vw_") else pd.read_sql(f"SELECT * FROM {name}", conn)
            df.to_csv(OUT / f"{name}.csv", index=False)
            print(f"{name:<20} {len(df):>6} rows -> exports/{name}.csv")


if __name__ == "__main__":
    main()
