"""Write the frozen live price forecasts for the latest origin (protocol v3, secondary track).

    python experiments/live_run_price.py [--dry-run]

Needs the data panel (run `live_run.py` first). Writes live/forecasts_price/{asset}_{origin}.json and a
manifest row, never overwriting. Origins on or before the protocol-v3 tag date are skipped. With
--dry-run the forecasts are printed and nothing is written.
"""

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from oilfc.live.price import FIRST_ORIGIN_AFTER, price_record  # noqa: E402
from oilfc.live.records import write_forecast  # noqa: E402

OUT = ROOT / "live" / "forecasts_price"
ASSETS = ("brent", "wti")


def code_version() -> str:
    """Git commit of the code, with '+dirty' if the code, config or experiments have uncommitted edits."""

    def git(*args):
        return subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True
        ).stdout.strip()

    dirty = git("status", "--porcelain", "--", "src", "configs", "experiments")
    return git("rev-parse", "HEAD") + ("+dirty" if dirty else "")


def main():
    dry = "--dry-run" in sys.argv
    panel = pd.read_parquet(ROOT / "data" / "processed" / "panel_daily.parquet")
    panel.index = pd.to_datetime(panel.index)
    version = code_version()
    for asset in ASSETS:
        price = panel[f"{asset}_spot"]
        origin = price[price > 0].index[-1]
        if not dry and (
            origin <= FIRST_ORIGIN_AFTER or (OUT / f"{asset}_{origin.date()}.json").exists()
        ):
            print(f"{asset}: no price forecast due for origin {origin.date()}")
            continue
        rec = price_record(panel, asset, code_version=version)
        if not dry:
            print(f"wrote {write_forecast(rec, OUT).relative_to(ROOT)}")
        for h, v in rec["horizons"].items():
            print(f"  {asset} {rec['origin_date']} {h}d: {json.dumps(v['price'])}")


if __name__ == "__main__":
    main()
