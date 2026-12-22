"""FRED downloader.

With OILFC_FRED_API_KEY set it uses the official API, which answers cloud runners. Without a key it uses
the public CSV endpoint: that needs no key but refuses GitHub's runner IPs (HTTP 403 since 2026-12-18).
Both return the current vintage of the series.

Freshness of the live forecasts does not depend on this module: the forecast origin is the last EIA spot
price date, and EIA publishes about a week late. A green run with nothing new to commit is normal.
"""

from __future__ import annotations

import io
import os

import pandas as pd
import requests

FRED_CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv"
FRED_API = "https://api.stlouisfed.org/fred/series/observations"


def parse_fred_csv(text: str, series_id: str) -> pd.Series:
    df = pd.read_csv(io.StringIO(text), na_values=["."])
    date_col, val_col = df.columns[0], df.columns[1]
    s = pd.Series(
        pd.to_numeric(df[val_col], errors="coerce").to_numpy(),
        index=pd.DatetimeIndex(pd.to_datetime(df[date_col]), name="date"),
        name=series_id,
    )
    return s.sort_index()


def parse_fred_json(payload: dict, series_id: str) -> pd.Series:
    """Series from an API `observations` reply; the missing marker "." becomes NaN."""
    obs = payload["observations"]
    assert payload.get("count", len(obs)) == len(obs), f"{series_id}: API reply is truncated"
    s = pd.Series(
        pd.to_numeric([o["value"] for o in obs], errors="coerce"),
        index=pd.DatetimeIndex(pd.to_datetime([o["date"] for o in obs]), name="date"),
        name=series_id,
    )
    return s.sort_index()


def fetch_fred(series_id: str, timeout: int = 60) -> pd.Series:
    key = os.environ.get("OILFC_FRED_API_KEY", "").strip()
    if not key:
        r = requests.get(FRED_CSV, params={"id": series_id}, timeout=timeout)
        r.raise_for_status()
        return parse_fred_csv(r.text, series_id)
    r = requests.get(
        FRED_API,
        params={"series_id": series_id, "api_key": key, "file_type": "json"},
        timeout=timeout,
    )
    if not r.ok:  # the request URL carries the key, so do not raise with it
        raise RuntimeError(f"FRED API {series_id}: HTTP {r.status_code}")
    return parse_fred_json(r.json(), series_id)
