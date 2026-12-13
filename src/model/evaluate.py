import argparse
from pathlib import Path

import joblib
import pandas as pd

from src.model.predict import build_review_queue


def evaluate(frame, model):
    labels = frame["Class"]
    if not labels.isin([0, 1]).all():
        raise ValueError("Class must contain only 0 and 1.")
    queue = build_review_queue(frame, model)
    total = int(labels.sum())
    rows = []
    for priority in (1, 2):
        selected = queue[queue.priority <= priority]
        positives = selected[selected.Class == 1]
        hits = len(positives)
        rows.append(
            {
                "top_pct": priority,
                "reviewed": len(selected),
                "hits": hits,
                "false_alerts": len(selected) - hits,
                "missed": total - hits,
                "recall_pct": round(100 * hits / total, 2) if total else None,
                "precision_pct": round(100 * hits / len(selected), 2)
                if len(selected)
                else None,
                "flagged_fraud_amount": round(positives.Amount.sum(), 2),
            }
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    model_path = (
        Path(__file__).resolve().parents[2] / "models/isolation_forest_v2.joblib"
    )
    print(
        evaluate(pd.read_csv(args.csv), joblib.load(model_path)).to_string(index=False)
    )
