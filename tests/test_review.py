from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import app, model
from src.model.predict import build_review_queue

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
client = TestClient(app)


def review(data):
    return client.post("/review", files={"file": ("test.csv", data, "text/csv")})


def test_demo():
    assert client.get("/health").status_code == 200
    result = review((EXAMPLES / "transactions.csv").read_bytes()).json()
    assert result["input_rows"] == 1000 and result["review_rows"] == 20
    alerts = result["alerts"]
    assert [r["priority"] for r in alerts] == [1] * 10 + [2] * 10
    assert alerts == sorted(alerts, key=lambda r: -r["score"])
    assert all(set(r) == {"source_row", "score", "priority"} for r in alerts)


@pytest.mark.parametrize("size,count", [(40, 0), (49, 0), (50, 1), (99, 1), (100, 2)])
def test_rounding_and_stable_ties(size, count):
    one = pd.read_csv(EXAMPLES / "transactions.csv").head(1)
    rows = pd.concat([one] * size, ignore_index=True)
    queue = build_review_queue(rows, model)
    assert list(queue.index) == list(range(count))
    if size == 50:
        assert queue.priority.tolist() == [2]


@pytest.mark.parametrize(
    "raw,status", [(b"", 400), (b"X,Y\n", 400), (b"A,A\n1,2", 422), (b"V1\n3", 422)]
)
def test_invalid_file(raw, status):
    assert review(raw).status_code == status


def test_invalid_number():
    frame = pd.read_csv(EXAMPLES / "small_batch.csv")
    frame.loc[0, "Amount"] = float("inf")
    response = review(frame.to_csv(index=False).encode())
    assert response.status_code == 422 and "Amount" in response.json()["detail"]
