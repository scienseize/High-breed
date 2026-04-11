# High-breed

A machine learning-based training intelligence assistant that helps runners and athletes optimize their performance and recovery. High-breed uses three predictive models trained on wearable fitness data to forecast 5K race times, recommend daily workouts, and assess injury risk.

---

## Overview

High-breed is a Flask web application with three complementary scikit-learn models that predict runner performance and recovery. It processes wellness metrics (readiness, fatigue, sleep quality, training load) and generates actionable insights for daily training decisions.

**Key Design Principle:** All predictions are derived from physiological recovery state, making the model generalizable across fitness levels (elite sprinters to casual joggers).

---

## Features

✅ **Predicted 5K Time** — Random Forest regressor (6 features) forecasts race performance; extrapolates from 2.5–15 min/km range
✅ **Workout Recommendation** — Decision Tree classifier suggests Rest/Easy Run/Threshold based on composite recovery  
✅ **Injury Risk Assessment** — Gradient Boosting model estimates 7-day injury probability with 45% recall
✅ **Web UI** — Responsive dark-mode form with validation, clamping warnings, input echo
✅ **REST API** — JSON endpoint for programmatic predictions  
✅ **Error Handling** — User-friendly messages; invalid inputs clamped & reported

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
│   │   └── result.html                # Predictions display + clamping warnings
│   └── static/                        # CSS/JS assets
│
├── notebooks/
│   ├── 00_diagnose.py                 # Debug PMData folder structure
│   ├── 01_prepare_data.py             # ETL: Load PMData → highbreed_master.csv
│   └── 02_train_models.py             # Train all 3 models, save to models/
│
├── data/
│   ├── pmdata/                        # Raw wearable data (16 participants)
│   │   ├── p01/, p02/, ... p16/
│   │   │   ├── pmsys/
│   │   │   │   ├── wellness.csv       # Readiness, fatigue, sleep, stress, mood
│   │   │   │   ├── srpe.csv           # Session RPE × duration = training_load
│   │   │   │   └── injury.csv         # Injury flags
│   │   │   └── fitbit/
│   │   │       └── exercise.json      # Run sessions (distance, pace, HR)
│   │
│   └── highbreed_master.csv           # Prepared dataset (1747 rows × 20 cols)
│
├── models/
│   ├── model1_race_time.pkl           # Random Forest (pace-aware 5K prediction)
│   ├── model2_workout.pkl             # Decision Tree (3-class recommendation)
│   ├── model3_injury.pkl              # Gradient Boosting (7-day injury probability)
│   ├── model3_scaler.pkl              # StandardScaler for Model 3
│   └── feature_columns.pkl            # Feature lists per model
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
- `scikit-learn==1.8.0` — ML models (Random Forest, Decision Tree, Gradient Boosting)
- `pandas==3.0.2` — Data processing
- `numpy==2.4.4` — Numerical computing
- `joblib==1.5.3` — Model serialization

### 4. Train Models (Optional)

If you want to retrain on your own data:

```bash
# Step 1: Diagnose data structure
python notebooks/00_diagnose.py

# Step 2: Prepare dataset
python notebooks/01_prepare_data.py

# Step 3: Train all 3 models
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

## Models

### Model 1: Predicted 5K Time (Random Forest Regressor)

**Purpose:** Forecast race performance based on current recovery state and pace

**Type:** Regression (continuous output, 20–55 minutes)

**Features (6):**

- `distance_km` — Recent run distance
- `had_run_today` — Binary: 1 if distance > 0, else 0
- `avg_pace_min_km` — Recent running pace (min/km); default 7.0 on rest days
- `training_load` — Today's training load (RPE × duration)
- `sleep_duration` — Hours of sleep last night
- `fatigue` — Self-reported fatigue (1–5 scale)
- `readiness` — Self-reported readiness (0–10 scale)

**Target:** Anchored to actual pace when available: `pace × 5 + recovery_adjustment`. On non-run days, reverts to physiology: `37 - readiness×0.9 + fatigue×1.8 - sleep×0.4`

**Data Augmentation:** 400 synthetic samples added (pace range 2.5–15 min/km) to enable extrapolation for elite/beginner runners

**Performance:**

- MAE: **0.54 minutes** (vs 1.36 before denoising)
- Test set: ~2147 samples (20% real + 80% synthetic)
- Label noise removed (no random jitter in target)

---

### Model 2: Workout Recommendation (Decision Tree Classifier)

**Purpose:** Suggest daily workout intensity based on recovery state

**Type:** Classification (3 classes: Rest, Easy Run, Threshold)

**Features (7):**

- `readiness`, `sleep_duration`, `sleep_quality`
- `fatigue`, `soreness`, `stress`
- `training_load`

**Label Derivation:**

```python
composite = readiness×0.5 - fatigue×0.25 - soreness×0.25
if composite < 0.5:  Rest
elif composite < 2.5: Easy Run
else:                 Threshold
```

**Performance:**

- Accuracy: **99%** | Weighted F1: **0.99**
- Test split breakdown:
  - Easy Run: precision 1.00, recall 0.98 (268 samples)
  - Rest: precision 0.95, recall 1.00 (60 samples)
  - Threshold: precision 0.92, recall 1.00 (22 samples)

---

### Model 3: Injury Risk (Gradient Boosting Classifier)

**Purpose:** Estimate probability of injury in next 7 days

**Type:** Binary classification (probability 0–1)

**Output:** "LOW" (<30%) | "MEDIUM" (30–60%) | "HIGH" (>60%)

**Features (8):**

- `training_load` — Today's load
- `training_load_7d` — 7-day rolling total (estimated as `training_load × 5.0` at inference)
- `had_run_today` — Binary indicator
- `fatigue`, `soreness`, `sleep_duration`
- `stress`, `readiness`

**Preprocessing:** StandardScaler (fitted on training split, saved for consistency)

**Algorithm:** GradientBoostingClassifier (n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8)

**Class Balancing:** Balanced sample weights during training to improve minority class recall

**Performance:**

- ROC-AUC: **0.71** (vs 0.57 with Logistic Regression)
- Accuracy: **76%** (vs 87% with LR, trade-off for injury recall)
- **Injury Recall: 45%** (vs 5% with LR) — prioritizes catching injuries
- **Injury Precision: 22%** — higher false positive rate, acceptable for safety
- Class split: 1476 no-injury, 191 injury (11% positive)

**Training Data:** 1667 samples (80 incomplete-lookahead rows excluded)

---

## Running the Application

### Web Interface

**URL:** http://127.0.0.1:5000

**Form Input Fields (with defaults):**

| Field                   | Min | Max  | Default | Notes                                 |
| ----------------------- | --- | ---- | ------- | ------------------------------------- |
| Distance (km)           | 0   | 50   | 5.0     | Use 0 for rest days                   |
| Avg Pace (min/km)       | 0   | 15   | 5.5     | Ignored on rest days; defaults to 7.0 |
| Training Load (RPE·min) | 0   | 2000 | 200     | RPE (1–10) × duration (min)           |
| Sleep (hours)           | 0   | 12   | 7.0     | Hours of sleep last night             |
| Sleep Quality (1–5)     | 0   | 5    | 3       | 1=very poor, 5=excellent              |
| Fatigue (1–5)           | 0   | 5    | 3       | 1=very low, 5=very high               |
| Soreness (1–5)          | 0   | 5    | 3       | 1=none, 5=very sore                   |
| Stress (1–5)            | 0   | 5    | 3       | 1=very relaxed, 5=very stressed       |
| Readiness (0–10)        | 0   | 10   | 5       | 0=not ready, 10=peak                  |

**Output:**

- **Predicted 5K Time** (MM:SS format, e.g., "14:30")
- **Workout Recommendation** (Rest 🛌, Easy Run 🏃, or Threshold ⚡) with color coding
- **Injury Risk** (percentage + LOW/MEDIUM/HIGH + visual gauge)
- **Summary Banner** — Color-coded guidance (🟢 Green Light / 🟡 Yellow Light / 🔴 Red Light)
- **Input Echo** — Displays all parsed values for transparency

---

## Credits

**Dataset Source:** [PMData](https://osf.io/vx4bk/) from Simula Research Laboratory (CC BY-NC 4.0)

**Inspiration:** Sports analytics, physiological recovery modeling, machine learning in sports science

**Built with:** Flask, scikit-learn, pandas, numpy, Jinja2

**Author:** Bill (GitHub: [scienseize](https://github.com/scienseize))

---

## License

CC BY-NC 4.0 — See [LICENSE](LICENSE) file

High-breed is for educational and non-commercial use. Attribute the Simula Research Laboratory and High-breed contributors.
