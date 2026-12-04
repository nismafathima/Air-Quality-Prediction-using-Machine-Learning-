# Air Quality Prediction & Intelligence System

An end-to-end Data Science and Machine Learning Engineering project that predicts hourly **PM2.5 concentration** using the real-world **Beijing Multi-Site Air-Quality Dataset** from the UCI Machine Learning Repository (2013–2017).

The project combines data validation, exploratory data analysis, feature engineering, regression model comparison, MLflow experiment tracking, model versioning, FastAPI, Streamlit, drift monitoring and automated testing.

The Streamlit dashboard communicates with FastAPI automatically for predictions and monitoring. Users do not need to manually submit JSON requests through Swagger.

---

## 1. Project Objectives

- Analyse air pollution patterns across time.
- Predict hourly PM2.5 concentration from pollutant and weather measurements.
- Compare regression algorithms using chronological data splitting.
- Track experiments and manage model versions.
- Expose predictions through a REST API.
- Build an interactive dashboard for analysis, prediction and monitoring.
- Include automated tests and GitHub Actions CI.

## 2. Dataset

| Item | Details |
|---|---|
| Dataset | Beijing Multi-Site Air Quality |
| Source | UCI Machine Learning Repository |
| Dataset ID | 501 |
| Coverage | March 2013 – February 2017 |
| Frequency | Hourly |
| Stations | 12 |
| Selected station | Aotizhongxin |
| Target | PM2.5 |
| Licence | CC BY 4.0 |
| DOI | 10.24432/C5RK5G |

**Dataset:** https://archive.ics.uci.edu/dataset/501

The downloader automatically downloads and extracts the dataset, including its nested ZIP archive. No manual dataset movement is required.

### Data cleaning and validation

The cleaning pipeline:
- Removes duplicate timestamps.
- Converts physically impossible measurements into missing values.
- Creates a complete hourly time index.
- Does not interpolate missing pollutant or weather measurements.
- Drops rows that cannot be used because required features or the target are missing.
- Flags PM2.5 outliers using the IQR method instead of automatically removing them.

Validation information is saved in the project reports.

## 3. Project Architecture

```text
             Streamlit Dashboard
                     |
                     | HTTP requests
                     v
                FastAPI Backend
                     |
          +----------+----------+
          |          |          |
       Predict    Anomalies   Drift
          |
          v
    Inference Module
          |
    Feature Engineering
          |
      Model v2
          ^
          |
   Training Pipeline
          |
       MLflow
```

The training and inference workflows use shared feature engineering logic.

The dashboard uses the API for predictions and monitoring rather than loading the machine learning model directly.

## 4. Data Science Workflow

1. **Data collection:** Download the UCI dataset.
2. **Validation and cleaning:** Check timestamps, duplicates, invalid measurements and missing values.
3. **Exploratory Data Analysis:** Examine distributions, correlations and pollution patterns.
4. **Feature engineering:** Prepare pollutant, weather and time-based features.
5. **Data splitting:** Use chronological train, validation and test sets to avoid random time-series leakage.
6. **Model comparison:** Evaluate Linear Regression, Ridge, Random Forest and XGBoost.
7. **Model selection:** Select using validation MAE.
8. **Evaluation:** Report MAE, RMSE and R² on the test set.
9. **Model registration:** Save model artefacts and metadata.

## 5. Model Performance

The currently registered model is **v2**.

| Metric | Validation | Test |
|---|---:|---:|
| MAE | 12.85 | 15.72 |
| RMSE | 21.80 | 32.35 |
| R² | 0.9196 | 0.9212 |

The model predicts PM2.5 concentration in µg/m³.

These results are from the completed training run. They are not assumed to be results from a new training run.

## 6. Machine Learning Engineering

| Component | Implementation |
|---|---|
| Data pipeline | Download, validation and cleaning |
| Feature engineering | Shared training and inference features |
| Model training | Regression model comparison |
| Experiment tracking | MLflow |
| Model versioning | Versioned model artefacts and metadata |
| Model inference | Reusable prediction module |
| API | FastAPI and Pydantic validation |
| Dashboard | Streamlit |
| Monitoring | PSI drift and unusual-input detection |
| Logging | Prediction logging |
| Testing | Pytest unit and integration tests |
| CI | GitHub Actions |

### Monitoring

The monitoring system includes:
- Population Stability Index (PSI) based drift checks.
- Reference versus recent data comparison.
- Unusual input detection.
- Prediction logging.
- API and model health information.

The monitoring dashboard retrieves its monitoring information through FastAPI.

## 7. FastAPI Backend

The FastAPI backend provides the following endpoints:

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | API and model health |
| GET | `/model-info` | Model version, features and metrics |
| GET | `/sample-request` | Example observation from the dataset |
| POST | `/predict` | PM2.5 prediction |
| GET | `/monitor/drift` | Data drift information |
| GET | `/anomalies` | Unusual-input information |

**API documentation:** `http://127.0.0.1:8000/docs`

The API includes input validation and structured error responses.

## 8. Streamlit Dashboard

The dashboard contains five pages.

### 1. Overview
- Project and dataset information.
- Pollution summary metrics.
- Recent observations.
- Key data insights.

### 2. Data Analysis
- Pollution trends.
- Distributions and correlations.
- Date and pollutant filters.
- Monthly and weekday comparisons.

### 3. Prediction
- Editable pollutant and weather inputs.
- PM2.5 prediction through FastAPI.
- Pollution category and approximate AQI.
- Prediction explanation.

### 4. Model Performance
- Model comparison.
- MAE, RMSE and R².
- Actual versus predicted values.
- Residual analysis and feature importance.

### 5. Monitoring
- API and model health.
- Data drift information.
- Reference versus recent distributions.
- Prediction logs and unusual-input alerts.

**Dashboard URL:** `http://localhost:8501`

## 9. Technologies Used

- **Programming:** Python
- **Data processing:** Pandas, NumPy
- **Visualisation:** Matplotlib, Seaborn, Streamlit
- **Machine Learning:** Scikit-learn, XGBoost
- **API development:** FastAPI, Pydantic
- **Experiment tracking:** MLflow
- **Testing:** Pytest
- **Version control:** Git and GitHub
- **CI:** GitHub Actions

## 10. Installation and Execution

Requires Python 3.11.

### Step 1: Clone the repository

```powershell
git clone YOUR_GITHUB_REPOSITORY_URL
cd air-quality-prediction
```

### Step 2: Create and activate the environment

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
```

### Step 3: Configure environment variables

```powershell
Copy-Item .env.example .env
```

### Step 4: Download the dataset

```powershell
python -m scripts.download_data
```

### Step 5: Train and register models

```powershell
python -m scripts.run_pipeline
```

### Step 6: Run tests

```powershell
python -m pytest -q
```

### Step 7: Start FastAPI

Open a separate PowerShell terminal:

```powershell
.\.venv\Scripts\Activate.ps1
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

### Step 8: Start Streamlit

Open another PowerShell terminal:

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run dashboard/app.py
```

Open the dashboard at:

`http://localhost:8501`

Start FastAPI before Streamlit. The API requires a registered model to provide predictions.

## 11. Project Structure

```text
air-quality-prediction/
│
├── api/
│   ├── main.py
│   ├── schemas.py
│   └── services.py
│
├── configs/
│   └── config.yaml
│
├── dashboard/
│   ├── app.py
│   ├── api_client.py
│   └── pages/
│       ├── overview.py
│       ├── data_analysis.py
│       ├── prediction.py
│       ├── model_performance.py
│       └── monitoring.py
│
├── models/
│   └── current/
│       ├── metadata.json
│       └── model.joblib
│
├── scripts/
│   ├── download_data.py
│   ├── run_pipeline.py
│   └── api_test.py
│
├── src/
│   ├── analysis/
│   ├── data/
│   ├── features/
│   ├── inference/
│   ├── models/
│   ├── monitoring/
│   ├── utils/
│   └── pipeline.py
│
├── tests/
│   ├── unit/
│   └── integration/
│
├── .github/workflows/
├── .env.example
├── requirements.txt
├── requirements-dev.txt
├── pytest.ini
└── README.md
```

Generated datasets, logs, MLflow runs, reports and older model versions are excluded from the Git repository.

## 12. Verification Status

The following checks have been completed during development:

| Check | Result |
|---|---|
| Model v2 training and registration | Completed |
| Model v2 inference through FastAPI | Verified |
| FastAPI health endpoint | Verified |
| Prediction through Streamlit dashboard | Verified |
| Model Performance dashboard | Opened and checked |
| API integration and monitoring tests | 34 passed |
| Earlier full project test suite | 63 passed before the latest API integration |
| Git commit | Completed |

The 34 targeted tests were run after the FastAPI integration. The full test suite has not yet been rerun after those latest changes.

---

**Dataset attribution:** Beijing Multi-Site Air Quality Dataset, UCI Machine Learning Repository. DOI: 10.24432/C5RK5G. Licence: CC BY 4.0.
