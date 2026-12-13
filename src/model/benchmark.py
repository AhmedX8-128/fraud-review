import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import auc, average_precision_score, precision_recall_curve

from src.model.ranking import ROOT, WEIGHTS, features, load_booster, scores_for, select

BUDGETS = (10, 25, 50, 100, 200, 300, 500, 1000)
REPORT = ROOT / "docs/benchmark.json"


def validate(df):
    if df.empty or not df.Class.isin([0, 1]).all() or df.Class.nunique() != 2:
        raise ValueError("Provide Class 0 and 1 for evaluation.")
    if not np.isfinite(df.Time).all() or not df.Time.is_monotonic_increasing:
        raise ValueError("Provide finite, ascending Time values.")


def split(df):
    validate(df)
    boundary1, boundary2 = [df.Time.iloc[int(len(df) * q)] for q in (0.70, 0.85)]
    parts = (
        df[df.Time < boundary1],
        df[(df.Time >= boundary1) & (df.Time < boundary2)],
        df[df.Time >= boundary2],
    )
    for part in parts:
        validate(part)
    return parts


def train(train_df, valid_df):
    params = dict(
        max_depth=4,
        learning_rate=0.08,
        subsample=0.85,
        colsample_bytree=0.85,
        min_child_weight=2,
        reg_lambda=4,
        random_state=42,
        tree_method="hist",
        scale_pos_weight=10,
        n_jobs=2,
        eval_metric="aucpr",
    )
    candidate = xgb.XGBClassifier(**params, n_estimators=500, early_stopping_rounds=40)
    candidate.fit(
        features(train_df),
        train_df.Class,
        eval_set=[(features(valid_df), valid_df.Class)],
        verbose=False,
    )
    rounds = candidate.best_iteration + 1
    development = pd.concat([train_df, valid_df])
    final = xgb.XGBClassifier(**params, n_estimators=rounds)
    final.fit(features(development), development.Class)
    WEIGHTS.parent.mkdir(exist_ok=True)
    final.get_booster().save_model(WEIGHTS)
    return rounds


def summarize(labels, amounts, scores):
    positives = int(labels.sum())
    p, r, _ = precision_recall_curve(labels, scores, drop_intermediate=True)

    ix = np.unique(np.linspace(0, len(p) - 1, min(400, len(p)), dtype=int))
    rows = []
    for bps in BUDGETS:
        selected = select(scores, bps)
        hits = int(labels[selected].sum())
        rows.append(
            dict(
                bps=bps,
                reviewed=len(selected),
                hits=hits,
                false_alerts=len(selected) - hits,
                missed=positives - hits,
                precision=hits / len(selected) if len(selected) else None,
                recall=hits / positives,
                flagged_amount=round(
                    float((labels[selected] * amounts[selected]).sum()), 2
                ),
            )
        )
    return dict(
        ap=float(average_precision_score(labels, scores)),
        pr_auc=float(auc(r, p)),
        curve=[[float(r[i]), float(p[i])] for i in ix],
        budgets=rows,
    )


def evaluate(df, forest, booster):
    validate(df)
    x = features(df)
    labels = df.Class.to_numpy(dtype=int)
    values = x.Amount.to_numpy()
    result = dict(
        n=len(df),
        positives=int(labels.sum()),
        fraud_amount=round(float(values @ labels), 2),
        models={},
    )
    for name, model in [("xgboost", booster), ("isolation", forest)]:
        scores = scores_for(x, model, name)
        result["models"][name] = summarize(labels, values, scores)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", type=Path)
    parser.add_argument(
        "--train",
        action="store_true",
        help="Refit XGBoost on development rows and replace the packaged benchmark.",
    )
    args = parser.parse_args()
    df = pd.read_csv(args.csv)
    forest = joblib.load(ROOT / "models/isolation_forest_v2.joblib")
    if args.train:
        with args.csv.open("rb") as source:
            if (
                hashlib.file_digest(source, "sha256").hexdigest()
                != "76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89"
            ):
                parser.error(
                    "Training benchmark requires the documented source file to preserve the shared split. Omit --train for fresh evaluation."
                )
        a, b, test = split(df)
        rounds = train(a, b)
        result = evaluate(test, forest, load_booster())
        result.update(
            train_rows=len(a),
            validation_rows=len(b),
            test_start=float(test.Time.min()),
            rounds=rounds,
        )
        dest = REPORT
    else:
        result = evaluate(df, forest, load_booster())
        dest = ROOT / "outputs/evaluation.json"
    dest.parent.mkdir(exist_ok=True, parents=True)
    dest.write_text(json.dumps(result, allow_nan=False, indent=2))
    print(dest, result.get("rounds"), result["n"], result["positives"])
    for name, stats in result["models"].items():
        print(name, stats["ap"], stats["pr_auc"])
        print(pd.DataFrame(stats["budgets"]).to_string(index=False))


if __name__ == "__main__":
    main()
