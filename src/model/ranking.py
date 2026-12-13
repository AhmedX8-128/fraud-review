from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]
ROOT = Path(__file__).resolve().parents[2]
WEIGHTS = ROOT / "models/fraud_v3.ubj"


def features(frame):
    missing = [key for key in FEATURES if key not in frame.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))
    data = frame[FEATURES].apply(pd.to_numeric, errors="coerce")
    values = data.to_numpy(dtype=float)
    invalid = ~np.isfinite(values) | (np.abs(values) > np.finfo(np.float32).max)
    if invalid.any():
        i, j = np.argwhere(invalid)[0]
        raise ValueError(f"Invalid numeric value in {FEATURES[j]} at data row {i + 1}")
    if (values[:, -1] < 0).any():
        raise ValueError("Amount must be non-negative for this dataset.")
    return data


def load_booster():
    booster = xgb.Booster()
    booster.load_model(WEIGHTS)
    booster.set_param({"nthread": 2})
    if booster.feature_names != FEATURES:
        raise ValueError("Incompatible XGBoost model schema")
    return booster


def scores_for(x, model, method):
    if method == "xgboost":
        return model.inplace_predict(x)
    if method == "isolation":
        return -model.score_samples(x)
    raise ValueError("Unsupported model")


def select(scores, bps, limit=None, minimum=None):
    n = len(scores)
    k = n * bps // 10000 if limit is None else min(n, limit)
    indices = np.argsort(-scores, kind="stable")[:k]
    if minimum is not None:
        indices = indices[scores[indices] >= minimum]
    return indices


def contributions(model, x):
    return model.predict(xgb.DMatrix(x, nthread=2), pred_contribs=True)


def explain(model, x):
    summaries = []
    for values in contributions(model, x):
        keys = np.argsort(-np.abs(values[:-1]), kind="stable")[:5]
        summaries.append(
            dict(
                base=float(values[-1]),
                margin=float(values.sum()),
                other=float(values[:-1].sum() - values[keys].sum()),
                factors=[
                    dict(feature=FEATURES[j], effect=float(values[j])) for j in keys
                ],
            )
        )
    return summaries
