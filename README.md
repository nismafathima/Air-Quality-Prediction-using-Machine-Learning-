# Air Quality Prediction & Intelligence System

An end-to-end data science and ML engineering project. It predicts hourly **PM2.5** concentration from pollutant and weather measurements using the real-world **Beijing Multi-Site Air-Quality** dataset (UCI, 2013–2017).

It covers dataset download and validation, EDA with statistical tests, feature engineering, a comparison of four regression models, MLflow tracking, versioned model artefacts, a FastAPI prediction backend, a five-page Streamlit dashboard, drift monitoring, tests and GitHub Actions CI.

> **Verification status.** Model scores, dataset statistics and test results are not included here. They are produced when you run the commands below on your machine. See section 12 for what has and has not been executed.

---

## 1. Objective

- Analyse pollution patterns (daily, monthly, seasonal, hourly, weekday/weekend).
- Predict hourly PM2.5 with validated, compared models.
- Serve predictions through FastAPI with validated inputs and plain-language explanations.
- Present insights, model performance and monitoring in Streamlit. The dashboard calls the API automatically.

## 2. Dataset

| Item | Detail |
|---|---|
| Name | Beijing Multi-Site Air Quality |
| Source | UCI Machine Learning Repository, dataset id 501 |
| Dataset page | https://archive.ics.uci.edu/dataset/501 |
| Download link | https://archive.ics.uci.edu/static/public/501/beijing+multi+site+air+quality+data.zip |
| DOI / licence | 10.24432/C5RK5G · CC BY 4.0 |
| Coverage | Hourly, 1 March 2013 to 28 February 2017, 12 stations |
| Archive layout | Outer ZIP → inner ZIP `PRSA2017_Data_20130301-20170228.zip` → one CSV per station |
| Default station | Aotizhongxin (set in `configs/config.yaml`) |

The downloader fetches and extracts the archive automatically. Nothing needs to be downloaded or moved by hand.

**Download safety** (`src/data/download.py`):
- Retries up to three times with back-off.
- Writes to a `.part` file and renames only when complete, so an interrupted download leaves no broken ZIP.
- Compares bytes received with `Content-Length` when no compression is applied, to catch truncation.
- Rejects responses that are not ZIP archives (for example an HTML error page).
- Extracts nested archives and checks that the chosen station's CSV exists.
- Removes a bad archive so the next run downloads it again.

**Cleaning rules** (`src/data/clean.py`):
- Duplicate timestamps are removed.
- Values outside physical bounds (for example negative concentrations) become missing. Counts are saved to `reports/validation_report.json`.
- The series is placed on a complete hourly grid. Gaps of up to 3 hours are interpolated; longer gaps are not filled and their rows are dropped.
- PM2.5 spikes beyond the IQR fence are **flagged, not removed**.

## 3. Architecture

```
Streamlit dashboard (dashboard/)  ──HTTP──▶  FastAPI (api/main.py)
        │                                         │
        │ reads reports/, processed CSV           │ calls
        ▼                                         ▼
  report files                         Inference module (src/inference/)
                                                  │ uses the same features as training
                                                  ▼
                                  Feature engineering (src/features/engineering.py)
                                                  ▲
                                                  │ trained by
                                    Training pipeline (src/pipeline.py) ──▶ MLflow
                                                  │
                                                  ▼
                                      models/versions/vN, models/current
```

The dashboard never loads the model or computes predictions. Every prediction goes through the API.

## 4. Data science workflow

1. **Validation and cleaning** (see section 2).
2. **EDA** (`src/analysis/eda.py`): summary statistics with skew and kurtosis, Pearson and Spearman correlations, daily/monthly/seasonal/hourly/weekday profiles, and a Kruskal-Wallis test for seasonal differences. Outputs are written to `reports/eda/` and `reports/figures/`.
3. **Features**: five pollutants, five weather variables, cyclic hour and month encodings, and a weekend flag.
4. **Split**: chronological only. Train ends 31 Dec 2015, validation covers 2016, and test covers Jan–Feb 2017. Scaling is fitted on training data only, inside each pipeline.
5. **Models**: Linear Regression (baseline), Ridge, Random Forest and XGBoost.
6. **Selection**: the model with the lowest **validation** MAE is chosen. Test scores are reported but never used for selection.
7. **Evaluation**: MAE, RMSE, R², permutation feature importance and residual analysis.

## 5. ML engineering

| Requirement | Where |
|---|---|
| Reproducible training pipeline | `src/pipeline.py`, `scripts/run_pipeline.py` |
| Data validation | `src/data/validate.py`, `src/data/clean.py`, `src/data/loader.py` |
| Model versioning with config and metadata | `src/models/registry.py` |
| MLflow tracking | `src/pipeline.py::log_to_mlflow` |
| Unit and integration tests | `tests/unit/`, `tests/integration/` |
| GitHub Actions | `.github/workflows/ci.yml` |
| Drift and prediction monitoring | `src/monitoring/drift.py`, dashboard Monitoring page |
| Structured logging and error handling | `src/utils/logging_utils.py`, API middleware and exception handler |
| Reusable inference module | `src/inference/predictor.py` |
| Configuration, seeds, secrets via env | `configs/config.yaml`, `src/utils/config.py`, `src/utils/seed.py`, `.env` |
| Modular, typed, documented code | All packages |

**Drift.** Training distributions are saved in the model metadata. The Monitoring page compares the last 90 days of data using the Population Stability Index (PSI ≥ 0.1 warning, ≥ 0.2 drift). Each prediction is checked for unusual inputs (|z| ≥ 4) and logged to `logs/predictions.csv`.

## 6. AQI

AQI is **optional and for display only**. PM2.5 is the ML target.

- Standard: US EPA, *Final Updates to the Air Quality Index (AQI) for Particulate Matter* (fact sheet, February 2024), based on the 2024 PM2.5 NAAQS rule (89 FR 16202, 6 March 2024), effective 6 May 2024.
- Breakpoints (24-hour PM2.5, µg/m³): Good 0.0–9.0 · Moderate 9.1–35.4 · Unhealthy for Sensitive Groups 35.5–55.4 · Unhealthy 55.5–125.4 · Very Unhealthy 125.5–225.4 · Hazardous 225.5–325.4.
- EPA defines AQI on 24-hour averages. Applying it to hourly values gives an approximate label only.

The breakpoints were checked against EPA-derived sources during this review. Old 12.0 µg/m³ breakpoints are not used.

## 7. FastAPI endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | API status and whether a model is loaded (`degraded` if not) |
| GET | `/model-info` | Model name, version, features, validation and test metrics |
| GET | `/sample-request` | A real observation from the test period, so no JSON has to be typed |
| POST | `/predict` | PM2.5 prediction with category, approximate AQI, explanation and alerts |

Swagger UI: `http://127.0.0.1:8000/docs`.

Error responses: invalid input returns **422** with the field name and reason; no model returns **503**; an unreadable processed dataset returns **500** with a clear message.

## 8. Dashboard pages

1. **Overview**: headline metrics, last seven days of observations, a live prediction for the latest observation, and insights computed from the data.
2. **Data Analysis**: date, pollutant and day-type filters; trends; distributions; correlation heatmap; monthly and weekday comparisons; CSV download.
3. **Prediction**: input form with the API's validation bounds, a "Load example from dataset" button, and a plain-language explanation.
4. **Model Performance**: model comparison, MAE/RMSE/R², actual vs predicted, residuals, feature importance.
5. **Monitoring**: API and model health, PSI drift table, reference-vs-recent comparison, prediction log and unusual-input alerts.

If the API is not running, the dashboard shows the exact command to start it.

## 9. Windows PowerShell setup (run in this order)

Requires **Python 3.11**. Open PowerShell in the project folder.

```powershell
# --- Step 1: environment ---
cd C:\path\to\air-quality-prediction
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
#   If activation is blocked, run once:  Set-ExecutionPolicy -Scope CurrentUser RemoteSigned

python -m pip install --upgrade pip
pip install -r requirements-dev.txt

# --- Step 2: settings ---
Copy-Item .env.example .env

# --- Step 3: download and check the dataset (uses the internet once) ---
python -m scripts.download_data
#   Re-download if needed:  python -m scripts.download_data --force

# --- Step 4: train, evaluate and register models (several minutes) ---
python -m scripts.run_pipeline

# --- Step 5: run the tests ---
python -m pytest -q

# --- Step 6: start the API (terminal 1) ---
cd C:\path\to\air-quality-prediction
.\.venv\Scripts\Activate.ps1
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
#   Swagger UI: http://127.0.0.1:8000/docs   (leave this window open)

# --- Step 7: start the dashboard (terminal 2, a NEW PowerShell window) ---
cd C:\path\to\air-quality-prediction
.\.venv\Scripts\Activate.ps1
streamlit run dashboard/app.py
#   Dashboard: http://localhost:8501   (leave this window open)

# --- Optional: smoke-test the running API (terminal 3) ---
cd C:\path\to\air-quality-prediction
.\.venv\Scripts\Activate.ps1
python -m scripts.api_test

# --- Optional: MLflow UI (terminal 3) ---
mlflow ui --backend-store-uri mlruns
#   http://127.0.0.1:5000
```

Start the API before the dashboard, and train the model (Step 4) before starting the API. Without a trained model the API starts in `degraded` mode and prediction returns a clear 503 message.

To point the dashboard at another API address, set `API_BASE_URL` in `.env`, or run `$env:API_BASE_URL = "http://127.0.0.1:8001"` before starting Streamlit.

## 10. Running each part on its own

| Task | Command |
|---|---|
| Download and verify the dataset | `python -m scripts.download_data` (`--force` to repeat) |
| Train and register models | `python -m scripts.run_pipeline` |
| All tests | `python -m pytest -q` |
| Unit tests only | `python -m pytest tests/unit -q` |
| Integration tests only | `python -m pytest tests/integration -q` |
| API | `python -m uvicorn api.main:app --host 127.0.0.1 --port 8000` |
| Dashboard | `streamlit run dashboard/app.py` |
| API smoke test | `python -m scripts.api_test` (API must be running) |

Tests use synthetic data and fake network responses, so they run without the dataset or internet access. The MLflow and XGBoost tests are skipped automatically if those packages are missing.

## 11. Project structure

```
air-quality-prediction/
├── api/                      FastAPI app and Pydantic schemas
├── configs/config.yaml       paths, dataset URL, split dates, model and monitoring settings
├── dashboard/                Streamlit entry point, five pages, API client, shared helpers
├── scripts/                  download_data.py, run_pipeline.py, api_test.py
├── src/
│   ├── analysis/eda.py       EDA, statistical tests, figures
│   ├── data/                 download, loader, validate, clean, split
│   ├── features/             feature engineering shared by training and inference
│   ├── inference/            predictor, AQI conversion
│   ├── models/               training, comparison, permutation importance, registry
│   ├── monitoring/drift.py   PSI drift, unusual-input alerts, prediction log
│   ├── pipeline.py           orchestration and MLflow logging
│   └── utils/                config, logging, seeds, JSON helpers
├── tests/                    unit/, integration/, helpers.py, conftest.py
├── .github/workflows/ci.yml
├── requirements.txt, requirements-dev.txt, pytest.ini, .env.example
└── README.md
```

Generated during use (not in the ZIP): `data/raw/`, `data/processed/`, `models/versions/`, `models/current/`, `reports/`, `mlruns/`, `logs/`.

## 12. Verification status

| Item | Status |
|---|---|
| Dataset URL and archive layout | Checked against the UCI dataset page |
| AQI breakpoints | Checked against EPA 2024 sources |
| Every Python file compiles | Verified |
| Downloader fails cleanly offline (retries, message, exit code 1) | Verified |
| Downloader, extraction and corruption handling (with fake network responses) | Verified with the fallback runner (section below) |
| Core data, model, registry, AQI and drift logic | Verified with the fallback runner on synthetic data |
| FastAPI endpoints and API tests | **Not executed**: FastAPI could not be installed in the build environment |
| API client ↔ FastAPI integration tests | **Not executed**: same reason |
| Streamlit pages (headless tests) | **Not executed**: Streamlit could not be installed |
| MLflow logging and XGBoost | **Not executed**: not installed in the build environment |
| Real dataset download and full training run | **Not executed**: no internet in the build environment |
| GitHub Actions | **Not executed** |

Run section 9 on your machine to complete verification. Commands in this README were written to match the scripts, but the Windows commands themselves have not been run on Windows.
