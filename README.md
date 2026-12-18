# Resistance Lab

An academic research workspace for simulating DC series circuits with loose electrical connections, extracting electrical features from measured waveforms, training real Scikit-learn classifiers, evaluating them on grouped held-out data, and inspecting a configurable Decision Tree pilot.

> **Research disclaimer:** Resistance Lab works on simulated data (ngspice DC operating points or imported CSV datasets). It is a research and teaching prototype, **not a validated real-world loose-connection detection system**. Metrics reflect only the synthetic dataset and grouped split being evaluated and must not be presented as field performance. The Decision Tree Pilot is a simulated research experiment.

---

## Stack and architecture

| Layer | Technology |
| --- | --- |
| Frontend | React 19, TypeScript, Vite (custom CSS design system preserved from the original workspace) |
| Backend | Python 3.11+, FastAPI, Pydantic |
| ML / data | Scikit-learn (`DecisionTreeClassifier`, `RandomForestClassifier`, `StratifiedGroupKFold`), pandas, NumPy, joblib |
| Persistence | SQLite (`data/resistance_lab.db` by default) |
| Simulation | ngspice (only simulation source; no synthetic fallback exists) |
| Tests | pytest + FastAPI TestClient (backend), Vitest + React Testing Library (frontend) |

```
backend/
  config.py          constants, feature schema, limits, DB path resolution
  database.py        SQLite schema and connection helpers
  features.py        electrical feature equations and leakage exclusion
  splitting.py       grouped, stratified, reproducible train/test split
  evaluation.py      held-out metrics, per-load metrics, analytical summary
  schemas.py         Pydantic request validation
  services/          datasets, simulation (ngspice), and model training/inference
  routers/           /api system, datasets, and models routes
  main.py            FastAPI app factory, error handling, static SPA serving
  init_db.py         database initialization entry point
frontend/
  src/pages/         Simulation, Analysis, Detection, Evaluation, Pilot, Requirements
  src/components/    charts, confusion matrix, metric cards, tree view
  src/workspace.tsx  single client-side source of truth for datasets/models
  src/api.ts         typed API client
tests/               backend pytest suite
server.py            compatibility launcher (uvicorn on port 8765)
```

The backend is the single source of truth for datasets, model state, settings, and staleness. The React workspace loads `/api/health`, `/api/settings`, `/api/datasets`, and `/api/models` and refreshes after mutations.

---

## Prerequisites

- Python 3.11 or newer
- Node.js 20+ and npm
- ngspice on `PATH` **only** if you want to run new circuit simulations. Importing existing CSV datasets, training, evaluation, and prediction work without ngspice.

---

## Setup

### 1. Python environment and backend dependencies

PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt   # includes runtime requirements + pytest/httpx
```

Use `pip install -r requirements.txt` for runtime-only installs. Runtime packages: FastAPI, uvicorn, Scikit-learn, pandas, NumPy, joblib, python-multipart, Pydantic.

### 2. Initialize SQLite

```powershell
python -m backend.init_db
```

This creates `data/resistance_lab.db` (or the path in `RESISTANCE_LAB_DB_PATH`) and applies the schema idempotently. The server and tests also initialize the schema automatically when needed.

### 3. Build the frontend

```powershell
cd frontend
npm install
npm run build
cd ..
```

The production bundle is written to `frontend/dist/`, which FastAPI serves.

### 4. Run

```powershell
python server.py
```

Open <http://127.0.0.1:8765>. Interactive API documentation is at <http://127.0.0.1:8765/api/docs>.

Environment variables:

| Variable | Default | Purpose |
| --- | --- | --- |
| `RESISTANCE_LAB_DB_PATH` | `data/resistance_lab.db` | SQLite database file location |
| `RESISTANCE_LAB_PORT` | `8765` | Port used by `server.py` |

### Frontend development mode

Run the backend (`python server.py`) and in a second terminal:

```powershell
cd frontend
npm run dev
```

Vite serves <http://127.0.0.1:5173> and proxies `/api` to `http://127.0.0.1:8765`.

### Deploy the frontend on Netlify and the API on Render

Netlify serves the React frontend; FastAPI must run as a separate public web service. This repository includes `render.yaml` for the API service.

1. Commit and push the project to GitHub, including `render.yaml` and the API URL configuration changes.
2. In Render, create a **Blueprint** from this GitHub repository and deploy the `resistance-lab-api` web service described in `render.yaml`.
3. When the service is live, open `https://<your-render-service>.onrender.com/api/health`. It should return JSON with `"status": "ok"`.
4. In Netlify, open the site's environment variables and set `VITE_API_BASE_URL` to the Render service's base URL, for example `https://resistance-lab-api.onrender.com` (do not add `/api`). The CORS allowlist in Render must include the exact Netlify site origin.
5. Trigger a new Netlify deploy so Vite builds the frontend with the API URL. Open the site and import a labeled CSV to use analysis, training, evaluation, and prediction.

The included Render service uses its free plan and stores SQLite at `/tmp/resistance_lab.db`. Free instances can sleep and their local files are temporary, so uploaded datasets and trained models may be lost after a restart or spin-down; re-import the CSV when needed. For persistent SQLite data, use a paid Render web service with a persistent disk and set `RESISTANCE_LAB_DB_PATH` to a path on that disk (for example `/var/data/resistance_lab.db`). New ngspice simulations require ngspice to be installed on the API host; the included Python service does not install it, so use CSV import unless you configure a host/container with ngspice.

The frontend reads `VITE_API_BASE_URL` at build time. Local development leaves it unset and continues to use the Vite `/api` proxy.

---

## Workspace workflow

1. **Circuit simulation (01)** — configure source voltage, resistance ranges for each severity, noise, repeated runs, and load resistances. The backend validates the config, runs ngspice DC operating points, and saves the resulting labeled dataset. If ngspice is unavailable, the API returns HTTP 503 and **no substitute dataset is generated**. You can also import CSV datasets, switch the active dataset, replace a dataset's contents, export CSV, or delete datasets.
2. **Electrical analysis (02)** — derived electrical quantities, severity breakdown, box/scatter summaries, and per-record analysis computed from stored dataset rows.
3. **AI detection (03)** — inspect feature preview, select Decision Tree or Random Forest, configure the held-out test share and split seed, train, review training/prediction counts, metrics, feature importance, per-record held-out predictions and probabilities, and run predictions on unseen measurements via JSON form or CSV upload (inline and downloadable results).
4. **Model evaluation (04)** — inspect the held-out split configuration (dataset size, class distribution, strategy, seed, group counts, overlap), metric cards, confusion matrix, per-load performance, and a dynamically generated analytical summary derived only from evaluated data.
5. **Decision Tree Pilot (05)** — research experiment page with configurable criterion, max depth, min samples split/leaf, max features, class weight, CCP alpha, min impurity decrease, test share, and seed. Displays tree statistics, interactive SVG tree visualization, feature importance, predictions, and metrics. Clearly labeled as a simulated research experiment, not validated real-world detection.
6. **Requirements map (06)** — live status of the project requirements backed by actual backend state.

---

## Features and leakage rules

Features are computed only from valid electrical measurements: `load_ohms`, `contact_voltage_v`, and `current_a` (all validated finite values; load > 0, voltage ≥ 0, current > 0). The reference resistance comes from a configurable setting (default `0.050 Ω`).

| Feature | Equation / definition |
| --- | --- |
| `contact_voltage_v` | measured contact voltage drop (V) |
| `current_a` | measured current (A) |
| `estimated_contact_resistance_ohm` | `contact_voltage_v / current_a` (Ω) |
| `load_ohms` | known load resistance (Ω) |
| `load_normalized_resistance` | `estimated_contact_resistance_ohm / load_ohms` (Ω/Ω) |
| `resistance_ratio` | `estimated_contact_resistance_ohm / reference_resistance_ohm` (Ω/Ω) |
| `contact_power_w` | `current_a² × estimated_contact_resistance_ohm` (W) |

**Never used as model inputs:** ground-truth labels (`label`, `severity`), actual sampled `contact_resistance_ohms`, ideal/noise-free voltages or currents, seeds, run IDs, group IDs, or row indices. Labels are used only as supervised targets and for evaluation. Feature rows are validated for finite values before training or prediction. Schema version: `electrical-v1`.

---

## Models, splitting, and evaluation

### Classifiers

- `decision_tree` (default): `sklearn.tree.DecisionTreeClassifier`
- `random_forest`: `sklearn.ensemble.RandomForestClassifier`

Hyperparameters such as `criterion`, `max_depth`, `min_samples_split`, `min_samples_leaf`, `max_features`, `class_weight`, `ccp_alpha`, `min_impurity_decrease`, and `n_estimators` are passed to the real estimator. `random_state` is set from `split_seed`. Fitted estimators are stored as joblib blobs in SQLite along with metadata, feature configuration, split summary, metrics, predictions, and a JSON tree export for decision trees.

When `class_weight="balanced"` is used, the exported tree's `samples` and `counts` are class-weighted counts matching Scikit-learn's leaf decision rule and are flagged with `class_weighted: true`; the estimator object itself stores the raw training data counts.

### Reproducible grouped split

Training and evaluation use `StratifiedGroupKFold(shuffle=True, random_state=split_seed)` via `backend/splitting.py`:

- Groups are resolved in priority order: explicit `group_id`, then `seed` (scoped safely), then `S###` prefix in `simulation_run_id`, then run ID, then row index.
- Candidate fold counts are tried deterministically; the valid split whose holdout share is closest to `test_percent` is chosen.
- Both `Normal` and `Faulty / Loose` must appear in both training and held-out partitions, and at least two groups are required.
- The returned split summary records strategy, seed, requested/actual test percent, record/class counts, group counts, fold information, and verifies zero train/test group overlap.
- The same dataset + seed + split config reproduces the same partition.

### Held-out metrics

Metrics are computed from real predictions on the held-out partition only: accuracy, precision, recall, F1 (positive class = `Faulty / Loose`), confusion matrix (`tn`, `fp`, `fn`, `tp`), prediction counts, per-load metrics, and an analytical summary derived from the actual evaluated data. No metrics or datasets are fabricated.

---

## API summary

All endpoints are under `/api`. Errors return `{"detail": ...}` with appropriate HTTP status codes (400/404/409/422/503).

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/health` | service status, ngspice availability, versions, feature schema, active dataset |
| GET | `/api/settings` | reference resistance, active dataset ID, schema version |
| PUT | `/api/settings/reference-resistance` | update reference resistance and invalidate affected models |
| POST | `/api/simulate` | run ngspice simulation and persist a labeled dataset |
| GET | `/api/datasets` | list datasets and active dataset ID |
| POST | `/api/datasets/import` | import CSV dataset (multipart `file`, optional `name`) |
| GET | `/api/datasets/{id}` | dataset metadata and paginated rows (`limit`, `offset`) |
| PUT | `/api/datasets/{id}/import` | replace dataset contents from CSV; marks derived models stale |
| DELETE | `/api/datasets/{id}` | delete dataset and cascade-delete its models |
| POST | `/api/datasets/{id}/activate` | set active dataset |
| GET | `/api/datasets/{id}/analysis` | electrical analysis and summaries |
| GET | `/api/datasets/{id}/features` | computed feature preview (`limit`) |
| GET | `/api/datasets/{id}/export` | canonical CSV export |
| POST | `/api/models` | train classifier on a dataset with grouped held-out split |
| GET | `/api/models` | list models (`dataset_id`, `purpose` filters) |
| GET | `/api/models/{id}` | model detail, metrics, split summary, tree export (if any) |
| GET | `/api/models/{id}/predictions` | held-out predictions and probabilities |
| POST | `/api/models/{id}/predict` | predict unseen measurement records by JSON |
| POST | `/api/models/{id}/predict-csv` | predict unseen records from uploaded CSV |

### CSV format

CSV import accepts canonical snake_case columns and legacy/alternative aliases (for example `contact_voltage_drop_v` → `contact_voltage_v`, `actual_contact_resistance_ohms` → `contact_resistance_ohms`, `load_resistance_ohms` → `load_ohms`). Required measurement columns are `load_ohms`, `contact_voltage_v`, and `current_a`; labels and severity are optional for unlabeled datasets but required for training/evaluation. Exports use canonical snake_case headers and are round-trip importable; optional metadata such as `simulation_run_id`, `group_id`, `seed`, `severity`, `label`, `contact_resistance_ohms`, ideal values, and noise columns are preserved when present. Uploads are limited to 10 MB, datasets to 50,000 rows, and prediction batches to 5,000 records.

---

## Persistence and staleness invalidation

SQLite stores settings, datasets (metadata + rows), and models (metadata, hyperparameters, split summary, metrics, predictions, joblib estimator blob, tree export).

Models are automatically marked **stale** with a reason when:

- the source dataset's content hash changes (replacement or re-import),
- the source dataset is deleted (cascade),
- the feature schema version changes,
- the reference resistance setting changes from the value used at training time.

The API also re-checks freshness on read. Stale models are returned with `stale: true`, a `stale_reason`, and `null` for derived results (`metrics`, `confusion_matrix`, `predictions`, `tree`, feature importance). Calls to prediction endpoints for stale models return HTTP 409. Retraining produces a fresh model. Datasets and models persist across server restarts.

---

## Tests

Backend (53 tests):

```powershell
.\.venv\Scripts\python.exe -m pytest
```

Covers feature equations/validation and ground-truth exclusion, grouped split determinism/group integrity, metric and per-load/summary math, real Scikit-learn training and stored-estimator prediction equivalence, tree export, CSV alias/round-trip handling, analysis, training/evaluation/predictions on unseen records (JSON + CSV), persistence across app restart, staleness invalidation and 409 responses, cascade deletion, and mocked ngspice success/failure/503 behavior.

Frontend (25 tests):

```powershell
cd frontend
npm test
```

Covers utility/math rendering, components (charts, confusion matrix, tree view, metric cards), API client behavior, and end-to-end workspace page interactions with a mocked API.

Production build check:

```powershell
cd frontend
npm run build
```

---

## Research limitations

- Circuit data is generated by a simplified DC series model in ngspice with synthetic resistance ranges and noise; it does not capture thermal drift, AC effects, contact oxidation, vibration, or measurement hardware behavior.
- Datasets are small simulated studies. Held-out metrics vary with the chosen dataset, split seed, group definitions, and hyperparameters.
- Grouped splitting reduces optimistic bias from repeated runs/loads but cannot make synthetic data representative of real installations.
- The Decision Tree Pilot and any exported tree are for teaching and exploratory analysis only. Do not deploy these models for safety-critical or field fault detection without independent validation on real measured data.
