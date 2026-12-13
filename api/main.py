import csv
import io
from itertools import chain
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile

from src.model.ranking import (
    FEATURES,
    ROOT,
    explain,
    features,
    load_booster,
    scores_for,
    select,
)

app = FastAPI(title="Credit Card Fraud Review", version="3.0.0")
model = joblib.load(ROOT / "models/isolation_forest_v2.joblib")
booster = load_booster()


def parse_csv(file):
    if file.size is not None and file.size > 32 * 1024 * 1024:
        raise HTTPException(413, "CSV exceeds 32 MiB.")
    stream = io.TextIOWrapper(file.file, encoding="utf-8-sig", newline="")
    try:
        reader = csv.reader(stream, strict=True)
        header = next(reader, [])
        if not header:
            raise HTTPException(400, "The CSV file is empty.")
        try:
            first = next(reader)
        except StopIteration:
            raise HTTPException(400, "The CSV contains no data rows.") from None
        if len(set(header)) != len(header):
            raise HTTPException(422, "Duplicate column names.")
        if not set(FEATURES) <= set(header):
            missing = [c for c in FEATURES if c not in header]
            raise HTTPException(422, "Missing required columns: " + ", ".join(missing))
        for i, row in enumerate(chain([first], reader), start=1):
            if i > 100000:
                raise HTTPException(413, "Maximum 100,000 rows per batch.")
            if len(row) != len(header) or any("\x00" in cell for cell in row):
                raise HTTPException(400, f"Malformed CSV at data row {i}.")
        stream.seek(0)
        return features(pd.read_csv(stream, usecols=FEATURES))
    except (pd.errors.ParserError, UnicodeDecodeError, csv.Error):
        raise HTTPException(400, "Could not read the CSV file.") from None
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None
    finally:
        stream.detach()


def rank(x, method, bps, limit, minimum, legacy_split=False):
    scores = scores_for(x, booster if method == "xgboost" else model, method)
    selected = select(scores, bps, limit, minimum)
    first = (len(selected) + int(not legacy_split)) // 2
    alerts = [
        dict(
            source_row=int(idx) + 1,
            score=float(scores[idx]),
            priority=1 if i < first else 2,
        )
        for i, idx in enumerate(selected)
    ]
    return dict(input_rows=len(x), review_rows=len(alerts), alerts=alerts)


@app.post("/review")
def legacy(file: UploadFile = File(...)):
    return rank(parse_csv(file), "isolation", 200, None, None, legacy_split=True)


@app.post("/v3/review")
def review(
    file: UploadFile = File(...),
    method: Literal["xgboost", "isolation"] = "xgboost",
    bps: int = Query(200, ge=1, le=1000),
    limit: int | None = Query(None, ge=1, le=10000),
    minimum: float | None = Query(None, ge=0, le=1),
    explain_top: int = Query(10, ge=0, le=100),
):
    x = parse_csv(file)
    result = rank(x, method, bps, limit, minimum)
    top = result["alerts"][:explain_top] if method == "xgboost" else []
    if top:
        explanations = explain(booster, x.iloc[[r["source_row"] - 1 for r in top]])
        for r, why in zip(top, explanations, strict=True):
            r["explanation"] = why
    return dict(
        **result,
        method=method,
        capacity=min(limit, len(x)) if limit else len(x) * bps // 10000,
        minimum=minimum,
    )


@app.get("/health")
def health():
    return {"status": "ok"}
