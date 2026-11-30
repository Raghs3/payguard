# PayGuard — Real-Time Digital Payment Fraud Detection

PayGuard is an MLOps course project (AI3206C) for fraud scoring on digital payment transactions. It trains and packages a LightGBM model, serves predictions through FastAPI, streams transactions through Kafka for scoring ([`docs/KAFKA.md`](docs/KAFKA.md)), keeps per-card history in a Redis online feature store ([`docs/FEATURE_STORE.md`](docs/FEATURE_STORE.md)), and runs locally in Docker. Drift monitoring and champion-challenger retraining are available as offline tools ([`docs/MONITORING_AND_RETRAINING.md`](docs/MONITORING_AND_RETRAINING.md)).

## Quick start: from a fresh clone to live fraud alerts

Commands are for Windows PowerShell, run from the repository root.

**Install first:** Git, Python 3.12 or 3.13, and Docker Desktop.

**1. Get the code**

```powershell
git clone https://github.com/Raghs3/payguard.git
cd payguard
```

**2. Get the data.** Download `train_transaction.csv` and `train_identity.csv` from the [IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection/data) page (Kaggle account needed; accept the competition rules) and put both in `data/raw/`.

**3. Set up Python** (once). Use `py -3.13` if that is the version you have.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**4. Create the model** (once, takes a few minutes). It is not stored in Git.

```powershell
.\.venv\Scripts\python.exe -m src.models.train_final
```

This writes `models/payguard-lightgbm.joblib`. A warning about the holdout is expected (see [Limitations](#limitations-and-prerequisites)). If the file already exists, skip this step.

**5. Start everything.** Open Docker Desktop and wait until it is running, then:

```powershell
docker compose up -d --build
docker compose ps
```

The first start downloads images and takes a few minutes. `kafka`, `payguard-redis` and `payguard-api` should show `healthy`, and `consumer` should be `Up`. The API documentation is at `http://127.0.0.1:8000/docs`.

**6. Watch fraud scoring.** In one terminal:

```powershell
docker compose logs -f consumer
```

In a second terminal:

```powershell
docker compose run --rm producer --limit 300 --rate 15
```

After about 25 seconds, scored transactions appear in the first terminal, with `ALERT` on the flagged ones.

**7. Stop**

```powershell
docker compose down       # stop, keeping Kafka messages and Redis history
docker compose down -v    # stop and erase both for a clean start
```

**Run the tests** (no data or Docker needed):

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
```

More on Kafka (topics, design, demo script, results) is in [`docs/KAFKA.md`](docs/KAFKA.md). The sections below describe the model and API in detail.

## Project layout

```text
.
├── configs/                    # Final model and experiment settings
├── data/                       # Local raw/processed data; not committed
├── docs/                       # PRD, architecture, benchmark, design notes
├── infra/
│   ├── Dockerfile               # Inference image
│   ├── Dockerfile.ingestion     # Kafka producer/consumer image
│   ├── requirements-ingestion.txt
│   └── requirements-serving.txt # Small, pinned serving runtime
├── models/                     # Local model packages; not committed
├── reports/                    # Tuning and benchmark results
├── src/
│   ├── ingestion/               # Kafka producer and scoring consumer
│   ├── features/                # Behavioural features and Redis feature store
│   ├── models/                  # Training and model package code
│   ├── serving/                 # FastAPI application
│   └── monitoring/              # Drift and performance checks, HTML report
├── pipelines/                   # Retraining pipeline and Airflow DAG
├── tests/                       # Synthetic model and API tests
├── .github/workflows/ci.yml     # Tests and Docker build check
├── .dockerignore                # Excludes data and model artifacts from images
└── docker-compose.yml           # Kafka, Redis, API and consumer; read-only model mount
```

See [`docs/PRD.md`](docs/PRD.md) for the problem and scope, [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the system design, [`docs/BENCHMARK.md`](docs/BENCHMARK.md) for model comparisons, and [`docs/FEATURE_STORE.md`](docs/FEATURE_STORE.md) for the online feature store.

## Deployment overview

The implemented deployment is local: a Python FastAPI service or a Docker container loads a prebuilt model package and scores one transaction per request. Docker exposes port `8000`. The container does not contain training data or the model package; Compose mounts the local model package read-only when the container starts.

The same stack can be deployed to one AWS EC2 server, with MLflow, Airflow, a web console (`src/console/`) and an HTTPS proxy that requires an API key for the API and a password for the web pages: see [`infra/aws/README.md`](infra/aws/README.md). There is no Kubernetes, managed-service or production-grade deployment. The local Compose file does not run Airflow; the Feast definitions are not run anywhere.

## Model packaging and MLflow

`src/models/train_final.py` reads configuration from [`configs/final.json`](configs/final.json), chooses the highest-PR-AUC LightGBM trial from `reports/tuning_results.csv`, trains on the older time period, and evaluates on the newest 20% holdout. It packages the fitted classifier with its preprocessing state, categorical mappings, and ordered feature names.

Prerequisites:

- Download the labeled IEEE-CIS files into `data/raw/`: `train_transaction.csv` and `train_identity.csv`. See [`data/README.md`](data/README.md).
- Keep the existing `reports/tuning_results.csv` available.
- Install the model and MLflow dependencies described in the Python setup section.

From the repository root, run:

```powershell
python -m src.models.train_final
```

By default, this writes `models/payguard-lightgbm.joblib`, logs the package and readable preprocessing JSON to MLflow, and registers the LightGBM model as `payguard-lightgbm`. The package writer refuses to overwrite an existing file. To generate another package, set a new `model_package_path` in `configs/final.json` first.

The current tuning results file predates the locked-holdout field. The final training command warns about this and continues; the resulting holdout metrics may be optimistic. Rerun tuning with the current holdout rule before treating those metrics as a clean final evaluation.

Local MLflow records use `mlflow.db`. To view them, open a second terminal and run:

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Then open `http://127.0.0.1:5000` in a browser.

## FastAPI prediction API

The application is [`src/serving/app.py`](src/serving/app.py). Start it from the repository root after the model package exists:

```powershell
uvicorn src.serving.app:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/docs` for interactive API documentation.

### `GET /health`

Loads the configured package and reports whether it is available:

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8000/health -Method Get
```

Successful response:

```json
{"status":"ok","model_loaded":true}
```

If the package cannot be loaded, the endpoint returns HTTP 503.

### `POST /predict`

Send a flat JSON object containing all **431 required model features**, using the exact feature names stored in the package. Missing required features or values of the wrong type return HTTP 422. The response contains a boolean fraud decision and a probability when the model supports probabilities:

```json
{"fraud_prediction":false,"fraud_probability":0.0653}
```

This example response is illustrative; the result depends on the submitted transaction and model package. The API also accepts known extra transaction fields such as `TransactionID`, `TransactionDT`, and `isFraud`; preprocessing drops them before scoring.

To submit a real row from the local training files in Windows PowerShell:

```powershell
$payload = python -c "import pandas as pd; tx=pd.read_csv('data/raw/train_transaction.csv',nrows=1); ident=pd.read_csv('data/raw/train_identity.csv'); print(tx.merge(ident,on='TransactionID',how='left').to_json(orient='records')[1:-1])"
Invoke-RestMethod -Uri http://127.0.0.1:8000/predict -Method Post -ContentType 'application/json' -Body $payload
```

This request-generation example reads the local dataset on the host; the API container itself does not need those files.

## Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `PAYGUARD_MODEL_PATH` | `models/payguard-lightgbm.joblib` locally; `/app/models/payguard-lightgbm.joblib` in the image | Path to the packaged model and preprocessing state |
| `PAYGUARD_FRAUD_THRESHOLD` | `0.5` | Probability cutoff for returning `fraud_prediction: true` |
| `REDIS_HOST`, `REDIS_PORT` | `127.0.0.1`, `6379` | Online feature store. Predictions still work when Redis is unavailable |

Windows PowerShell example for local serving:

```powershell
$env:PAYGUARD_MODEL_PATH = (Resolve-Path .\models\payguard-lightgbm.joblib).Path
$env:PAYGUARD_FRAUD_THRESHOLD = "0.5"
uvicorn src.serving.app:app --host 127.0.0.1 --port 8000
```

Compose passes these values into the container. Set a different threshold before recreating it, for example:

```powershell
$env:PAYGUARD_FRAUD_THRESHOLD = "0.35"
docker compose up -d --force-recreate
```

## Local Python setup and execution

Use a Python installation compatible with the pinned serving stack (Python 3.13 is used by the Docker image). From the repository root in PowerShell:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

With a model package present, start the API using the Uvicorn command above. Run the complete synthetic test suite with:

```powershell
python -m pytest tests -q
```

The tests do not need the private dataset or a trained model artifact. They use synthetic data and test-only model doubles.

## Docker image

Build from the repository root so Docker uses the root `.dockerignore` and can read the files under `infra/`:

```powershell
docker build --file infra/Dockerfile --tag payguard-api:local .
```

The image installs only inference dependencies from `infra/requirements-serving.txt` and starts:

```text
uvicorn src.serving.app:app --host 0.0.0.0 --port 8000
```

Port `8000` is exposed. The model is not copied into the image, so the image can be built in CI without a local artifact.

## Docker Compose

Before starting Compose, place a trusted package at `models/payguard-lightgbm.joblib`. Then build and run:

```powershell
docker compose up -d --build
docker compose ps
Invoke-RestMethod -Uri http://127.0.0.1:8000/health -Method Get
```

Compose also starts Kafka, Redis and the scoring consumer ([`docs/KAFKA.md`](docs/KAFKA.md)). The API service publishes `8000:8000` and mounts the host `models/` directory at `/app/models` as read-only. Follow the valid `POST /predict` example above to score a real row. View logs and stop the service with:

```powershell
docker compose logs -f payguard-api
docker compose down
```

### Model storage and data handling

The `.joblib` artifact is ignored by Git (`*.joblib` in `.gitignore`) and excluded from Docker build contexts by `.dockerignore`, along with `data/` and CSV files. Keep the package in the local `models/` directory or a trusted artifact store, and mount/copy it to the host before starting Compose. The bind mount is read-only. Do not commit the model package, raw training files, or private data.

## GitHub Actions CI

The workflow at [`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs on pushes to `dev` and `main` and on pull requests targeting those branches. It uses Python 3.12, installs `requirements.txt`, runs `python -m pytest tests -q`, and builds the `payguard-api:ci` and `payguard-ingestion:ci` images. Synthetic tests and `.dockerignore` mean CI does not require private datasets or `models/payguard-lightgbm.joblib`. CI builds the image but does not deploy it.

## Limitations and prerequisites

- Training requires the labeled IEEE-CIS training CSVs and tuning results; neither dataset nor model artifact is stored in Git.
- Serving and Compose require a compatible model package at the configured path. If it has not been supplied locally, the API health endpoint reports that the model is unavailable.
- `/predict` requires every one of the package’s 431 features. The feature names and order are stored in the package; callers should use the training/serving preprocessing contract.
- Missing or unseen categorical values are encoded as missing values and use LightGBM’s learned missing-value behavior.
- The current tuning results lack the holdout metadata field, so final training warns that its evaluation may be optimistic.
- The API itself has no authentication; on AWS the proxy in front of it checks one shared API key. Kafka and Redis are single instances without encryption or authentication.
- Behavioural features from Redis are computed but are not inputs to the model, so they do not change any score.
- Drift monitoring and retraining are run by hand; they do not read the Kafka topics. A promoted model is used after the API is restarted.
- The AWS deployment is a single server run by a script, with no redundancy, automatic deployment from CI, or Kubernetes.

## Branching and workflow

- `main` — demo-ready state.
- `dev` — integration branch; feature branches merge here first.
- `feature/<short-name>` — one branch per task (for example, `feature/fastapi-serving`).
- Open a pull request into `dev`; at least one teammate reviews before merge. Merge `dev` to `main` before reviews or demos.

## Documentation index

| Document | Purpose |
|---|---|
| [`docs/PRD.md`](docs/PRD.md) | Problem definition, scope, and success metrics |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | System design and data flow |
| [`docs/DECISIONS.md`](docs/DECISIONS.md) | Design decisions and their reasons |
| [`docs/BENCHMARK.md`](docs/BENCHMARK.md) | Model comparisons and evaluation notes |
| [`docs/FEATURE_STORE.md`](docs/FEATURE_STORE.md) | Online feature store: what is built and how to run it |
| [`docs/FEATURE_STORE_DESIGN.md`](docs/FEATURE_STORE_DESIGN.md) | Earlier feature-store design draft |
| [`docs/MONITORING_AND_RETRAINING.md`](docs/MONITORING_AND_RETRAINING.md) | Drift monitoring and retraining |
| [`docs/KAFKA.md`](docs/KAFKA.md) | Streaming: run guide, demo script, design and results |
| [`data/README.md`](data/README.md) | Dataset source and local download instructions |
