"""Protocol v3 (ADR 0014): it extends v1 and v2 without changing them."""

import hashlib
from datetime import date
from pathlib import Path

import yaml

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
V1 = yaml.safe_load((CONFIGS / "protocol.yaml").read_text())
V3 = yaml.safe_load((CONFIGS / "protocol_v3.yaml").read_text())


def test_v1_and_v2_are_unchanged_since_v3_was_written():
    for base in V3["extends"]:
        text = (CONFIGS / base["file"]).read_bytes().replace(b"\r\n", b"\n")
        assert hashlib.sha256(text).hexdigest() == base["sha256_lf"], base["file"]


def test_the_price_study_never_reaches_the_holdout():
    assert V3["price_study"]["targets_end_before"] == V1["clean_holdout_start"]
    assert V3["price_study"]["test_start"] < V1["clean_holdout_start"]
    for start, end in V3["reporting"]["episodes"].values():
        assert V3["price_study"]["test_start"] <= start < end < date(2025, 7, 1)


def test_the_claim_family_matches_the_assets_and_horizons():
    s = V3["price_study"]
    n = len(s["assets"]) * len(s["horizons"])
    assert f"= {n} tests" in s["claim"]["tests"]
    assert set(V3["price_live_track"]["horizons"]) <= set(s["horizons"])
    assert set(V3["price_live_track"]["models"]) <= {
        s["benchmarks"]["primary"],
        s["primary_system"],
    }
