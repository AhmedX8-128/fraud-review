import numpy as np
import pandas as pd


def build_review_queue(transactions, model):
    required_columns = model.feature_names_in_
    missing = [col for col in required_columns if col not in transactions.columns]

    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    features = transactions[required_columns].apply(pd.to_numeric, errors="coerce")
    invalid = ~np.isfinite(features.to_numpy(dtype=float))

    if invalid.any():
        row, col = np.argwhere(invalid)[0]
        column = required_columns[col]
        raise ValueError(f"Invalid numeric value in {column} at data row {row + 1}")

    scores = -model.score_samples(features)
    ranked = transactions.assign(score=scores).sort_values(
        "score", ascending=False, kind="stable"
    )

    first_end = int(len(ranked) * 0.01)
    second_end = int(len(ranked) * 0.02)

    first = ranked.iloc[:first_end].assign(priority=1)
    second = ranked.iloc[first_end:second_end].assign(priority=2)

    return pd.concat([first, second])
