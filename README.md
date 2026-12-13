# Fraud Review V3

[العربية](README.ar.md) · [Demo](docs/demo.mp4) · [Portfolio text](docs/portfolio.md) · [Evaluation data](docs/benchmark.json)

How much fraud can a team find with a limited number of reviews? This bilingual app ranks transactions with a supervised XGBoost model or an unsupervised Isolation Forest. Analysts can set a queue size, inspect TreeSHAP explanations and compare the cost of different review budgets.

On 42,724 historical transactions, reviewing the top 2% with XGBoost found **46 of 52 labeled frauds**, compared with 37 for Isolation Forest. A smaller XGBoost queue of 213 rows found 43. These results describe a previously examined period. No new independent evaluation period was available.

![Review queue and local explanation](docs/dashboard.png)

## Try locally

Use Python 3.12. Only load model files from trusted sources. Joblib can execute code. On Windows, extract the ZIP and run **Start.cmd**. It creates a virtual environment and installs the dependencies on first run. Alternatively, in PowerShell:

```powershell
py -3.12 -m venv .venv
.\\.venv\\Scripts\\python.exe -m pip install -r requirements.txt
.\\.venv\\Scripts\\python.exe start.py
```

On Linux or macOS:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python start.py
```

On macOS, XGBoost may require the OpenMP runtime (libomp). The Docker option is `docker compose up --build` and `docker compose down`. Run one launcher at a time.

Open the [dashboard](http://127.0.0.1:8512) or [API docs](http://127.0.0.1:8112/docs). Stop the launcher with Ctrl+C.

1. The 1,000-row synthetic example opens automatically. Change model or budget and inspect the results. The sample has no fraud labels.
2. Switch to **Upload CSV** and use an authorized, anonymized file. Select **Rank transactions**. The maximum is 32 MiB and 100,000 data records. Use UTF-8, unique headers, numeric V1–V28 and nonnegative Amount. Preserve a consistent field count and omit blank lines.
3. XGBoost explanations cover up to the first 25 alerts in the UI. Columns V1–V28 are already transformed in the source. Their original business meanings are unavailable. Only compatible inputs should be scored. The score is uncalibrated, especially given the positive class weight of 10.
4. Download the ranked queue. It contains only the 1-based data row, score and priority. Track the input file separately. Never submit personal information, card numbers or raw payment records. There is no authentication or persistent case storage.
5. **Model comparison** uses the saved historical benchmark, independently of the upload. Adjust the review share and cost assumptions, then expand the table to export all budgets.

## API

```bash
curl -F "file=@examples/transactions.csv" "http://127.0.0.1:8112/v3/review?method=xgboost&bps=50&explain_top=5"
curl -F "file=@examples/small_batch.csv" "http://127.0.0.1:8112/v3/review?limit=3&minimum=0.01"
```

| Parameter | Behavior |
|---|---|
| method | xgboost (default) or isolation |
| bps | 1–1000 basis points. 200 means 2%. The row quota rounds down. |
| limit | 1–10,000 rows. Overrides bps and caps at batch size. |
| minimum | Optional inclusive 0–1 score floor. May leave slots empty. Score scales differ between models. |
| explain_top | 0–100 XGBoost rows, default 10. Returns the base, five largest absolute feature effects, sum of remaining effects and total margin. |

V3 places the first half of the selected rows in priority 1, rounding up. Ties keep source order. The original `POST /review` keeps Isolation Forest at 2% and the original priority rounding for valid inputs. Use `GET /health` to check availability.

For TreeSHAP, base + five effects + remaining effects equals the raw margin. The logistic transform of that margin yields the score. Contributions describe how a prediction was formed. They cannot establish actual wrongdoing.

## Historical evaluation

![Precision-recall curve and cost sensitivity](docs/evaluation.png)

| Model | Review share | Reviews | Hits | False alerts | Missed | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| Isolation Forest | 2% | 854 | 37 | 817 | 15 | 4.33% | 71.15% |
| XGBoost | 2% | 854 | 46 | 808 | 6 | 5.39% | 88.46% |
| XGBoost | 0.5% | 213 | 43 | 170 | 9 | 20.19% | 82.69% |
| XGBoost | 0.1% | 42 | 37 | 5 | 15 | 88.10% | 71.15% |

The 42-row XGBoost queue matched the **number** of frauds found by the original 854-row queue. The two sets may differ. The 0.1% scenario is a retrospective example. Choose operating points on validation data before testing a new period.

Average precision rose from 0.0897 to 0.7605. Trapezoidal PR-AUC rose from 0.0863 to 0.7599. The chart uses a compact set of points. The metrics use all thresholds. The cost panel subtracts the cost of every review from a hypothetical preventable share of flagged fraud value. It omits intervention friction and does not measure actual savings.

The 2% queue assumes a whole batch. In consecutive batches of 100, 500, 1,000 and 5,000 rows, XGBoost found 44, 46, 45 and 46 cases respectively. Isolation Forest found 34, 36, 36 and 37. These batch sizes reuse the same test observations. Smaller real-world windows may produce different results.

## Reproduce or evaluate a new period

The models use only V1–V28 and Amount. The [ULB / Worldline dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) is excluded. Follow the dataset terms. The original project used [this TensorFlow-hosted CSV](https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv). Place an authorized copy at `data/raw/creditcard.csv`. The training command checks its SHA-256 to keep the paired comparison consistent.

- Chronological split with shared timestamps kept together. Training 199,364, validation 42,719, historical test 42,724 starting at Time 151328. The source has repeated observations and no unique transaction identifier.
- XGBoost chooses the number of rounds using validation aucpr and 40 rounds of patience. It then refits 92 trees on 242,083 development records using Class as the target. The original Isolation Forest uses the same development period without fitting to Class. Both approaches were developed with historical data and have different supervision.
- The original notebooks 01–06 describe V2 and the earlier autoencoder. Their working directory is notebooks. Notebook 06 replaces the forest artifact. The V3 experiment is in src/model/benchmark.py.

Run from the root with the environment active. The training command replaces the XGBoost model and report. Stop the app first.

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
python examples/generate.py
python -m src.model.benchmark data/raw/creditcard.csv --train
# Optional new chronological data with Time and both Class labels
python -m src.model.benchmark data/processed/new_period.csv
python -m src.model.batches data/processed/new_period.csv
```

The fresh evaluation writes only aggregates to outputs/evaluation.json. It leaves the dashboard benchmark unchanged. Future production work should verify training compatibility, calibrate scores on a new period, monitor drift, and implement authentication, authorization and privacy controls.

## Repository

FastAPI lives in api/, ranking and evaluation in src/model/, and Streamlit in dashboard/. The workflow runs tests and checks Compose configuration. Source data, local outputs and environment files stay outside version control. Review rights to distribute trained artifacts before publishing. This package grants no new rights to third-party data or software.
