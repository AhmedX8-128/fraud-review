from pathlib import Path

import numpy as np
import pandas as pd


def generate():
    folder = Path(__file__).resolve().parent
    rng = np.random.default_rng(159)
    columns = [f"V{i}" for i in range(1, 29)]
    frame = pd.DataFrame(rng.normal(0, 0.65, (1000, 28)), columns=columns)
    frame["Amount"] = rng.lognormal(3, 1, len(frame)).round(2)

    for idx in rng.choice(len(frame), 12, replace=False):
        frame.loc[idx, columns] *= 9
    frame = frame.round(5)
    frame.to_csv(folder / "transactions.csv", index=False)
    frame.head(40).to_csv(folder / "small_batch.csv", index=False)
    frame[columns].head(3).to_csv(folder / "missing_amount_demo.csv", index=False)


if __name__ == "__main__":
    generate()
