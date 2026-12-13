import argparse

import joblib
import numpy as np
import pandas as pd

from src.model.benchmark import validate
from src.model.ranking import ROOT, features, load_booster, scores_for, select


def compare(df):
    validate(df)
    x = features(df)
    y = df.Class.to_numpy()
    rows = []
    for name, model in [
        ("xgboost", load_booster()),
        ("isolation", joblib.load(ROOT / "models/isolation_forest_v2.joblib")),
    ]:
        scores = scores_for(x, model, name)
        for size in [100, 500, 1000, 5000, len(df)]:
            positions = np.concatenate(
                [
                    start + select(scores[start : start + size], 200)
                    for start in range(0, len(df), size)
                ]
            )
            hits = int(y[positions].sum())
            rows.append(
                {
                    "model": name,
                    "batch": size,
                    "reviews": len(positions),
                    "hits": hits,
                    "false_alerts": len(positions) - hits,
                    "missed": int(y.sum()) - hits,
                }
            )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("test_csv")
    args = parser.parse_args()
    print(compare(pd.read_csv(args.test_csv)).to_string(index=False))
