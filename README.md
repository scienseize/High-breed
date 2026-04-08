# High-breed

A machine learning-based training intelligence assistant that helps runners and athletes optimize their performance and recovery. High-breed uses three predictive models trained on wearable fitness data to forecast 5K race times, recommend daily workouts, and assess injury risk.

**Status:** ✅ Production-ready | **Python:** 3.14+ | **License:** CC BY-NC 4.0

---

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Repository Structure](#repository-structure)
- [Setup & Installation](#setup--installation)
- [Data Pipeline](#data-pipeline)
- [Models](#models)
- [Running the Application](#running-the-application)
- [Project Architecture](#project-architecture)
- [Development](#development)
- [Credits](#credits)

---

## Overview

High-breed is a Flask web application with three complementary scikit-learn models that predict runner performance and recovery. It processes wellness metrics (readiness, fatigue, sleep quality, training load) and generates actionable insights for daily training decisions.

**Key Design Principle:** All predictions are derived from physiological recovery state, not historical pace—making the model generalizable across fitness levels.

---

## Features

✅ **Predicted 5K Time** — Random Forest regressor forecasts race performance based on recovery state
✅ **Workout Recommendation** — Decision Tree classifier suggests Rest/Easy Run/Threshold based on composite recovery metrics
✅ **Injury Risk Assessment** — Logistic regression model estimates 7-day injury probability
✅ **Web UI** — Responsive, dark-mode form with real-time input validation
✅ **REST API** — JSON endpoint for programmatic predictions
✅ **Error Handling** — Comprehensive try/except blocks and user-friendly error messages

---

## Repository Structure

```
High-breed/
├── README.md                          # This file
├── LICENSE                            # CC BY-NC 4.0
├── requirements.txt                   # Python dependencies
│
├── app/
│   ├── app.py                         # Flask application & routes
│   ├── templates/
│   │   ├── index.html                 # Input form UI
│   │   └── result.html                # Predictions display page
│   └── static/                        # CSS/JS assets (can be added)
│
├── notebooks/
│   ├── 00_diagnose.py                 # Debug PMData folder structure
│   ├── 01_prepare_data.py             # ETL: Load PMData → master CSV
│   └── 02_train_models.py             # Train all 3 models, save .pkl files
│
├── data/
│   ├── pmdata/                        # Raw wearable data (optional)
│   │   ├── p01/, p02/, ... p16/       # 16 participant folders
│   │   │   ├── pmsys/
│   │   │   │   ├── wellness.csv       # Sleep, fatigue, readiness, stress, mood
│   │   │   │   ├── srpe.csv           # Session RPE × duration = training load
│   │   │   │   └── injury.csv         # Injury flags + forward 7-day window
│   │   │   └── fitbit/
│   │   │       └── exercise.json      # Run sessions (distance, pace, HR)
│   │
│   └── highbreed_master.csv           # Prepared dataset (1747 rows, 18 cols)
│
├── models/
│   ├── model1_race_time.pkl           # Random Forest (5K time prediction)
│   ├── model2_workout.pkl             # Decision Tree (workout classification)
│   ├── model3_injury.pkl              # Logistic Regression (injury risk)
│   ├── model3_scaler.pkl              # StandardScaler for Model 3
│   └── feature_columns.pkl            # Feature lists per model (auto-generated)
│
└── venv/                              # Python virtual environment
```

---

## Setup & Installation

### Prerequisites

- **Python 3.14+**
- **pip** (Python package manager)
- **Git**

### 1. Clone the Repository

```bash
git clone https://github.com/scienseize/High-breed.git
cd High-breed
```

### 2. Create Virtual Environment

```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

**Key packages:**
- `flask==3.1.3` — Web framework
- `scikit-learn==1.8.0` — ML models
- `pandas==3.0.2` — Data processing
- `numpy==2.4.4` — Numerical computing
- `joblib==1.5.3` — Model serialization

### 4. Train Models (Optional)

If you want to retrain models on your own data:

```bash
# Step 1: Diagnose data structure
python notebooks/00_diagnose.py

# Step 2: Prepare dataset
python notebooks/01_prepare_data.py

# Step 3: Train models
python notebooks/02_train_models.py
```

Models will be saved to `models/` automatically.

### 5. Run the Application

```bash
# Development (debug mode enabled)
FLASK_DEBUG=true python app/app.py

# Production (debug mode disabled)
python app/app.py
```

Open browser: **http://127.0.0.1:5000**

---

## Data Pipeline

### Input Data Format (PMData)

High-breed expects the following structure from wearable/fitness platforms:

```
data/pmdata/
├── p01/
│   ├── pmsys/
│   │   ├── wellness.csv       # Columns: effective_time_frame, readiness, fatigue, sleep_duration_h, sleep_quality, soreness, stress, mood
│   │   ├── srpe.csv           # Columns: end_date_time, perceived_exertion, duration_min
│   │   └── injury.csv         # Columns: effective_time_frame, injuries (JSON)
│   └── fitbit/
│       └── exercise.json      # Array of sessions with startTime, distance, speed, averageHeartRate
├── p02/
│   └── [same structure]
...
└── p16/
    └── [same structure]
```

### Processing Steps (01_prepare_data.py)

1. **Load per-participant data** — Read 16 participants from PMData folders
2. **Parse timestamps** — Convert ISO-8601 to dates (UTC-normalized)
3. **Merge data streams** — Join wellness, training load (sRPE), exercise, and injury data by date
4. **Engineer features:**
   - `7-day rolling training load` — Rolling window of total RPE × duration
   - `workout_label` — Derived from composite recovery metric (readiness, fatigue, soreness)
   - `predicted_5k_time` — Synthetic target from physiological formula
   - `injury_label` — Forward-looking 7-day injury window
5. **Impute missing values** — Fill NaNs with column-wide medians
6. **Output:** `data/highbreed_master.csv` (1747 rows × 18 columns)

---

## Models

### Model 1: Predicted 5K Time (Random Forest Regressor)

**Purpose:** Forecast race performance based on current recovery state
**Type:** Regression (continuous output)
**Target:** 5K time in minutes (20–55 min range)
**Features (5):**
- `distance_km` — Recent run distance
- `training_load` — 7-day rolling RPE × duration
- `sleep_duration` — Hours of sleep last night
- `fatigue` — Self-reported fatigue (1–5 scale)
- `readiness` — Self-reported readiness (0–10 scale)

**Target Formula (Synthetic Data):**
```
predicted_5k = 37 - readiness×0.9 + fatigue×1.8 - sleep×0.4 + noise
```
Range: 20–55 minutes (recreational runner population)

**Performance:** MAE 1.62 minutes

---

### Model 2: Workout Recommendation (Decision Tree Classifier)

**Purpose:** Suggest daily workout intensity based on recovery state
**Type:** Classification (3 classes)
**Output:** "Rest" | "Easy Run" | "Threshold"
**Features (7):**
- `readiness`, `sleep_duration`, `sleep_quality`
- `fatigue`, `soreness`, `stress`
- `training_load`

**Label Derivation:**
```python
composite = readiness×0.5 - fatigue×0.25 - soreness×0.25
If composite ≤ 2.0: Rest
If composite ≤ 4.5: Easy Run
Else: Threshold
```

**Performance:** 100% accuracy (rule-based classifier; learned composite rule)
**Class Distribution:** Rest (338), Easy Run (1049), Threshold (360)

---

### Model 3: Injury Risk (Logistic Regression)

**Purpose:** Estimate probability of injury in next 7 days
**Type:** Binary classification (probability 0–1)
**Output:** "LOW" (<30%) | "MEDIUM" (30–60%) | "HIGH" (>60%)
**Features (6):**
- `training_load`, `fatigue`, `soreness`
- `sleep_duration`, `stress`, `readiness`

**Preprocessing:** StandardScaler (fitted on training split, saved as `model3_scaler.pkl`)
**Performance:** ROC-AUC 0.57, Accuracy 55%
**Class Imbalance:** Injury (193 rows), No injury (1554 rows) — handled via `class_weight="balanced"`

---

## Running the Application

### Web Interface

**URL:** http://127.0.0.1:5000

**Form Input Fields:**
- Distance (km): 0–50 km, default 8.0
- Avg Pace (min/km): 3–15 min/km, default 5.5
- Training Load (RPE×min): 0–500, default 80
- Sleep (hours): 2–12 hrs, default 7.0
- Sleep Quality (1–5): default 3
- Fatigue (1–5): default 3
- Soreness (1–5): default 3
- Stress (1–5): default 3
- Readiness (0–10): default 7

**Output:**
- Predicted 5K time (MM:SS)
- Workout recommendation (icon + color-coded label)
- Injury risk percentage + gauge

---

## Project Architecture

```
User Input (Form/API)
         ↓
    Flask Routes
    /predict (HTML), /api/predict (JSON)
         ↓
    Feature Vector Builder
    (Reorder features per model)
         ↓
    Three Parallel Predictions
    ├─ Model 1: RF → 5K time (minutes)
    ├─ Model 2: DT → Workout label (string)
    └─ Model 3: LR (scaled) → Injury probability
         ↓
    Format & Render
    (HTML template or JSON response)
         ↓
    User Output
```

### Feature Dependencies

- **Model 1 requires:** `["distance_km", "training_load", "sleep_duration", "fatigue", "readiness"]`
- **Model 2 requires:** `["readiness", "sleep_duration", "sleep_quality", "fatigue", "soreness", "stress", "training_load"]`
- **Model 3 requires:** `["training_load", "fatigue", "soreness", "sleep_duration", "stress", "readiness"]` (+ scaling)

Feature column lists stored in `models/feature_columns.pkl` (auto-generated during training).

---

## Development

### Adding a New Input Field

1. Add tuple to `FORM_FIELDS` in `app/app.py`:
   ```python
   ('field_name', 'Label', min, max, step, default, 'description')
   ```

2. Update data pipeline to extract/compute feature in `notebooks/01_prepare_data.py`

3. Retrain models:
   ```bash
   python notebooks/01_prepare_data.py
   python notebooks/02_train_models.py
   ```

4. Feature columns automatically update in `models/feature_columns.pkl`

### Retraining Models

```bash
# Full pipeline
python notebooks/01_prepare_data.py    # Creates/updates highbreed_master.csv
python notebooks/02_train_models.py    # Trains all 3 models + saves .pkl files
```

The Flask app loads fresh `.pkl` files on startup — no code changes needed.

### Environment Variables

- `FLASK_DEBUG` — Set to `true` for development mode (hot reload, detailed errors)
- Default: `false` (production safe)

```bash
FLASK_DEBUG=true python app/app.py
```

---

## Project Decisions & Trade-offs

### No Historical Pace as a Feature

**Why:** Removed `avg_pace_min_km` from Model 1 to eliminate target leakage (target was `pace × 5`).
**Trade-off:** Model predicts relative performance for an *average* runner, not absolute. Someone with a 7.5 min/km pace will get predictions calibrated to recreational runners.
**Future:** Could re-add pace as a feature (with a non-leaky target) to improve personalization.

### Composite Workout Label

**Why:** Replaced single-factor `readiness` threshold with multi-factor score to reduce classifier triviality.
**Result:** Model now learns composite rule instead of perfect readiness mapping.

### Synthetic Data Baseline

**Why:** When real PMData unavailable, generate 800 synthetic samples to allow full app testing.
**Formula:** Physiologically-inspired, centered on recreational runner population (5K: 20–55 min).

---

## Known Limitations

1. **No personalization by fitness level** — Model doesn't know absolute pace; predicts relative to population mean
2. **Static model artifacts** — No online learning or model drift detection
3. **No user accounts** — Each prediction is independent; no session persistence
4. **Synthetic data only (by default)** — Real PMData requires specific folder structure from Simula Lab
5. **Single prediction endpoint** — No batch prediction support

---

## Contributing

This is a portfolio project. For questions or suggestions, open an [issue](https://github.com/scienseize/High-breed/issues) or [discussion](https://github.com/scienseize/High-breed/discussions).

---

## Credits

**Dataset Source:** PMData from Simula Research Laboratory (CC BY-NC 4.0)
**Inspiration:** Sports analytics + physiological recovery modeling
**Built with:** Flask, scikit-learn, pandas, numpy

---

## License

CC BY-NC 4.0 — See [LICENSE](LICENSE) file

High-breed is for educational and non-commercial use. Attribute the Simula Research Laboratory and High-breed contributors.
