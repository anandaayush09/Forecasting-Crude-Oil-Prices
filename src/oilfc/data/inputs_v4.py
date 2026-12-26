"""Downloads for the input blocks of protocol v4, cached under data/raw/v4_*.parquet.

    python -m oilfc.data.inputs_v4 weekly macro news

weekly: EIA historical files, no key. macro: every ALFRED vintage, needs OILFC_FRED_API_KEY. news: GDELT
DOC 2.0 timelines, no key, rate limited. These files are separate from the daily panel, which the
volatility work and the live tracks read.
"""

import argparse
import io
import os
import time
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

from .eia import fetch_eia

RAW = Path(__file__).resolve().parents[3] / "data" / "raw"
FRED_API = "https://api.stlouisfed.org/fred/series/observations"
GDELT_API = "https://api.gdeltproject.org/api/v2/doc/doc"
GDELT_QUERY = '"crude oil" OR OPEC'
GDELT_START = 2017
WEEKLY = {
    "gasoline_stocks": "WGTSTUS1",
    "distillate_stocks": "WDISTUS1",
    "refinery_utilisation": "WPULEUS3",
    "crude_production": "WCRFPUS2",
    "crude_net_imports": "WCRNTUS2",
    "cushing_stocks": "W_EPC0_SAX_YCUOK_MBBL",
}
MACRO = ("INDPRO", "PAYEMS", "CPIAUCSL")


def parse_vintages(observations: list[dict]) -> pd.DataFrame:
    """ALFRED observations as (date, realtime_start, realtime_end, value); "." becomes NaN."""
    v = pd.DataFrame(observations, columns=["date", "realtime_start", "realtime_end", "value"])
    v["value"] = pd.to_numeric(v["value"], errors="coerce")
    for col in ("date", "realtime_start", "realtime_end"):
        # 9999-12-31 marks "still current" and does not fit a nanosecond timestamp
        text = v[col].replace("9999-12-31", "2200-12-31")
        v[col] = pd.to_datetime(text)
    return v


def fetch_vintages(series_id: str, timeout: int = 120) -> pd.DataFrame:
    key = os.environ.get("OILFC_FRED_API_KEY", "").strip()
    if not key:
        raise RuntimeError("the macro block needs OILFC_FRED_API_KEY")
    observations, total = [], 1
    while len(observations) < total:
        params = {
            "series_id": series_id,
            "api_key": key,
            "file_type": "json",
            "realtime_start": "1776-07-04",
            "realtime_end": "9999-12-31",
            "observation_start": "1985-01-01",
            "limit": 100000,
            "offset": len(observations),
        }
        r = requests.get(FRED_API, params=params, timeout=timeout)
        if not r.ok:  # the request URL carries the key, so do not raise with it
            raise RuntimeError(f"ALFRED {series_id}: HTTP {r.status_code}")
        payload = r.json()
        total = payload["count"]
        observations += payload["observations"]
    return parse_vintages(observations)


def parse_gdelt_timeline(text: str) -> pd.Series:
    """A timeline CSV (Date, Series, Value) as a daily series."""
    df = pd.read_csv(io.StringIO(text.lstrip("\ufeff")))
    s = pd.Series(df["Value"].to_numpy(float), index=pd.to_datetime(df["Date"]))
    return s.sort_index()


def _request_timeline(mode: str, year: int, pause: float, retries: int, timeout: int) -> str:
    params = {
        "query": f"({GDELT_QUERY})",
        "mode": mode,
        "format": "csv",
        "startdatetime": f"{year}0101000000",
        "enddatetime": f"{year}1231235959",
    }
    for attempt in range(retries):
        time.sleep(
            pause * 2**attempt
        )  # at most one request every 5 seconds, longer after a refusal
        r = requests.get(GDELT_API, params=params, timeout=timeout)
        if r.ok:
            return r.text
        if r.status_code != 429:
            break
        print(f"GDELT {mode} {year}: rate limited, attempt {attempt + 1} of {retries}", flush=True)
    raise RuntimeError(f"GDELT {mode} {year}: HTTP {r.status_code}")


def fetch_gdelt(mode: str, pause: float = 10.0, retries: int = 6, timeout: int = 120) -> pd.Series:
    """One timeline (`timelinetone` or `timelinevol`), a calendar year per request.

    Each year is saved as soon as it arrives, so a run stopped by the rate limit resumes where it left off.
    """
    RAW.mkdir(parents=True, exist_ok=True)
    parts = []
    for year in range(GDELT_START, 2026):
        cache = RAW / f"v4_gdelt_{mode}_{year}.csv"
        cached = cache.exists()
        text = (
            cache.read_text(encoding="utf-8")
            if cached
            else _request_timeline(mode, year, pause, retries, timeout)
        )
        if not text.lstrip("\ufeff").startswith("Date,"):
            raise RuntimeError(f"GDELT {mode} {year}: not a timeline: {text[:200]}")
        s = parse_gdelt_timeline(text)
        daily = len(s) >= 300 and s.index.to_series().diff().median() == pd.Timedelta(days=1)
        if not (daily and (s.index.year == year).all()):
            raise RuntimeError(
                f"GDELT {mode} {year}: expected daily values for that year, got {len(s)} rows"
            )
        if not cached:
            cache.write_text(text, encoding="utf-8")
            print(f"GDELT {mode} {year}: saved", flush=True)
        parts.append(s)
    return pd.concat(parts)


def _save(name: str, frame: pd.DataFrame) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(RAW / f"v4_{name}.parquet")


def download(block: str) -> None:
    if block == "weekly":
        for name, key in WEEKLY.items():
            _save(name, fetch_eia(key, "w").rename(name).to_frame())
    elif block == "macro":
        for series_id in MACRO:
            _save(series_id, fetch_vintages(series_id))
    else:
        _save("news_tone", fetch_gdelt("timelinetone").rename("value").to_frame())
        _save("news_volume", fetch_gdelt("timelinevol").rename("value").to_frame())


def load(name: str) -> pd.DataFrame:
    return pd.read_parquet(RAW / f"v4_{name}.parquet")


def available(block: str) -> bool:
    names = {"weekly": WEEKLY, "macro": MACRO, "news": ("news_tone", "news_volume")}[block]
    return all((RAW / f"v4_{n}.parquet").exists() for n in names)


if __name__ == "__main__":
    load_dotenv(RAW.parents[1] / ".env")
    ap = argparse.ArgumentParser()
    ap.add_argument("blocks", nargs="+", choices=["weekly", "macro", "news"])
    for block in ap.parse_args().blocks:
        download(block)
        print(f"{block}: saved")
