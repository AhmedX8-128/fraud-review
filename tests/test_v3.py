import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from scipy.special import expit

from api.main import app
from src.model.benchmark import split, summarize
from src.model.ranking import ROOT, select

client = TestClient(app)
data = (ROOT / "examples/transactions.csv").read_bytes()


def submit(raw=data, **params):
    return client.post(
        "/v3/review", params=params, files={"file": ("demo.csv", raw, "text/csv")}
    )


def test_additive_explanations():
    rows = submit(explain_top=3).json()["alerts"]
    assert len(rows) == 20
    assert "explanation" not in rows[3]
    for row in rows[:3]:
        explanation = row["explanation"]
        assert len(explanation["factors"]) == 5
        reconstructed = (
            explanation["base"]
            + explanation["other"]
            + sum(item["effect"] for item in explanation["factors"])
        )
        assert abs(reconstructed - explanation["margin"]) < 1e-5
        assert abs(expit(reconstructed) - row["score"]) < 1e-5


def test_features_only():
    df = pd.read_csv(ROOT / "examples/transactions.csv")
    other = df.assign(Time=777, Class=1, private_note="never_export").iloc[:, ::-1]
    original = submit(explain_top=0).json()
    response = submit(other.to_csv(index=False).encode(), explain_top=0)
    assert original == response.json()
    assert "never_export" not in response.text


@pytest.mark.parametrize(
    "bps,k", [(1, 0), (10, 1), (25, 2), (100, 10), (200, 20), (1000, 100)]
)
def test_budget(bps, k):
    result = submit(bps=bps, explain_top=0).json()
    assert result["review_rows"] == result["capacity"] == k
    assert sum(r["priority"] == 1 for r in result["alerts"]) == (k + 1) // 2


def test_small_batch_manual_capacity_and_cutoff():
    raw = (ROOT / "examples/small_batch.csv").read_bytes()
    assert submit(raw).json()["review_rows"] == 0
    result = submit(raw, limit=3).json()
    assert result["review_rows"] == 3
    assert result["alerts"][0]["priority"] == 1
    assert submit(raw, limit=3, minimum=1).json()["review_rows"] == 0


@pytest.mark.parametrize(
    "opts",
    [
        {"limit": 0},
        {"bps": 1001},
        {"method": "none"},
        {"minimum": 1.5},
        {"explain_top": 101},
    ],
)
def test_bounds(opts):
    assert submit(**opts).status_code == 422


def test_forest_compatibility():
    previous = client.post("/review", files={"file": ("x.csv", data)}).json()
    assert previous["alerts"] == submit(method="isolation").json()["alerts"]


def test_ties_keep_input_order():
    assert select(np.array([0.5, 0.8, 0.8, 0.5]), 100, 3, 0.5).tolist() == [1, 2, 0]


def test_split_never_divides_equal_timestamps():
    df = pd.DataFrame({"Time": np.repeat(np.arange(10), 4), "Class": [0, 1] * 20})
    a, b, c = split(df)
    assert a.Time.max() < b.Time.min() and b.Time.max() < c.Time.min()
    with pytest.raises(ValueError):
        split(df.iloc[::-1])


def test_benchmark_math():
    y = np.zeros(100, dtype=int)
    y[0] = y[2] = 1
    report = summarize(y, np.ones(100), np.arange(100, 0, -1))
    row = next(r for r in report["budgets"] if r["bps"] == 200)
    assert row["hits"] == row["missed"] == row["false_alerts"] == 1
    assert row["precision"] == row["recall"] == 0.5
    assert report["ap"] == pytest.approx(5 / 6)


def test_published_totals():
    report = json.loads((ROOT / "docs/benchmark.json").read_text())
    for model in report["models"].values():
        for r in model["budgets"]:
            assert r["hits"] + r["missed"] == report["positives"]
            assert r["hits"] + r["false_alerts"] == r["reviewed"]
            assert r["reviewed"] == report["n"] * r["bps"] // 10000


@pytest.mark.parametrize(
    "raw",
    [data + b"1,2,3\n", data + b"\n", data + b"\xff", data.replace(b"V1,", b"V2,", 1)],
)
def test_malformed_rows(raw):
    assert submit(raw).status_code in (400, 422)
