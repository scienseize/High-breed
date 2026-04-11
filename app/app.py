"""
High-breed — Flask Application
================================
Run from the High-breed/ directory:
    python app/app.py

Then open http://127.0.0.1:5000 in your browser.
"""

import os
import sys
import joblib
import numpy as np
from flask import Flask, render_template, request, jsonify

# ── PATHS ─────────────────────────────────────────────────────
BASE       = os.path.join(os.path.dirname(__file__), '..')
MODEL_DIR  = os.path.join(BASE, 'models')
TMPL_DIR   = os.path.join(os.path.dirname(__file__), 'templates')
STATIC_DIR = os.path.join(os.path.dirname(__file__), 'static')

app = Flask(__name__,
            template_folder=TMPL_DIR,
            static_folder=STATIC_DIR)


# ── LOAD MODELS ───────────────────────────────────────────────
def load_models():
    required = ['model1_race_time.pkl', 'model2_workout.pkl',
                'model3_injury.pkl',    'model3_scaler.pkl',
                'feature_columns.pkl']
    for f in required:
        if not os.path.exists(os.path.join(MODEL_DIR, f)):
            sys.exit(
                f"\n❌  Model file not found: {f}\n"
                f"    Run  python notebooks/02_train_models.py  first.\n"
            )

    m1      = joblib.load(os.path.join(MODEL_DIR, 'model1_race_time.pkl'))
    m2      = joblib.load(os.path.join(MODEL_DIR, 'model2_workout.pkl'))
    m3      = joblib.load(os.path.join(MODEL_DIR, 'model3_injury.pkl'))
    scaler3 = joblib.load(os.path.join(MODEL_DIR, 'model3_scaler.pkl'))
    feat    = joblib.load(os.path.join(MODEL_DIR, 'feature_columns.pkl'))
    return m1, m2, m3, scaler3, feat

model1, model2, model3, scaler3, FEATURE_COLS = load_models()
print("✅  All models loaded.")


# ── FORM FIELD DEFINITIONS ────────────────────────────────────
# Each entry: (html_name, label, min, max, step, default, description)
FORM_FIELDS = [
    ('distance_km',    'Distance (km)',          0,  50,  0.1, 5.0,
     'Your run distance today — use 0 for rest days'),
    ('avg_pace_min_km','Avg Pace (min/km)',       0,  15,  0.1, 5.5,
     'Minutes per kilometre — use 0 for rest days (no run)'),
    ('training_load',  'Training Load (RPE×min)', 0, 2000, 1,  200,
     'RPE (1–10) × session duration in minutes'),
    ('sleep_duration', 'Sleep (hours)',           0,  12,  0.5, 7.0,
     'Hours of sleep last night'),
    ('sleep_quality',  'Sleep Quality (1–5)',     0,   5,  1,   3,
     '1 = very poor, 3 = normal, 5 = excellent'),
    ('fatigue',        'Fatigue (1–5)',           0,   5,  1,   3,
     '1 = very low, 3 = normal, 5 = very high'),
    ('soreness',       'Soreness (1–5)',          0,   5,  1,   3,
     '1 = none, 3 = moderate, 5 = very sore'),
    ('stress',         'Stress (1–5)',            0,   5,  1,   3,
     '1 = very relaxed, 3 = normal, 5 = very stressed'),
    ('readiness',      'Readiness (0–10)',        0,  10,  1,   5,
     '0 = not ready at all, 10 = peak readiness'),
]


# ── HELPERS ───────────────────────────────────────────────────
def parse_form(form):
    """Parse and validate all form fields. Returns (values dict, clamped list)."""
    values = {}
    clamped = []
    for name, label, lo, hi, step, default, _ in FORM_FIELDS:
        raw = form.get(name, default)
        try:
            val = float(raw)
            clamped_val = max(lo, min(hi, val))
            if clamped_val != val:
                clamped.append(f"{label}: {val} → {clamped_val}")
            val = clamped_val
        except (ValueError, TypeError):
            val = float(default)
        values[name] = val
    # Derived feature — not a form field but needed by Model 1 and 3
    values["had_run_today"] = 1.0 if values["distance_km"] > 0 else 0.0
    return values, clamped


def build_feature_vector(values, feature_list):
    """Build numpy array in the exact order the model was trained on."""
    return np.array([[values.get(f, 0.0) for f in feature_list]])


def format_race_time(minutes):
    """Convert decimal minutes to MM:SS string."""
    m = int(minutes)
    s = int(round((minutes - m) * 60))
    if s == 60:
        m += 1
        s = 0
    return f"{m}:{s:02d}"


WORKOUT_ICONS = {
    'Rest':      '🛌',
    'Easy Run':  '🏃',
    'Threshold': '⚡',
}

WORKOUT_COLORS = {
    'Rest':      '#3B82F6',   # blue
    'Easy Run':  '#10B981',   # green
    'Threshold': '#F59E0B',   # amber
}

INJURY_COLORS = {
    'LOW':    '#10B981',
    'MEDIUM': '#F59E0B',
    'HIGH':   '#EF4444',
}

# ── THRESHOLDS ────────────────────────────────────────────────
RACE_TIME_MIN           = 12.0   # minutes — minimum plausible 5K time
RACE_TIME_MAX           = 60.0   # minutes — maximum plausible 5K time
INJURY_MEDIUM_THRESHOLD = 0.30   # probability above which risk is MEDIUM
INJURY_HIGH_THRESHOLD   = 0.60   # probability above which risk is HIGH


def injury_level(prob):
    if prob < INJURY_MEDIUM_THRESHOLD:
        return 'LOW'
    elif prob < INJURY_HIGH_THRESHOLD:
        return 'MEDIUM'
    else:
        return 'HIGH'


# ── ROUTES ────────────────────────────────────────────────────
@app.route('/', methods=['GET'])
def index():
    return render_template('index.html', fields=FORM_FIELDS)


def enrich_values(values):
    """Add derived features that models need but users don't enter directly."""
    # On rest days (no run), pace=0 was never in training data — use a neutral
    # median-like value so the model doesn't misread it as an elite pace.
    if values.get("had_run_today", 0) == 0:
        values["avg_pace_min_km"] = 7.0

    # training_load_7d is not collected from the form — estimate it from today's
    # load assuming roughly consistent training across the past week.
    values["training_load_7d"] = values.get("training_load", 0) * 5.0
    return values


@app.route('/predict', methods=['POST'])
def predict():
    values, clamped = parse_form(request.form)
    values = enrich_values(values)

    try:
        # --- Model 1: Race Time ---
        X1 = build_feature_vector(values, FEATURE_COLS['model1'])
        raw_time = float(model1.predict(X1)[0])
        raw_time = max(RACE_TIME_MIN, min(RACE_TIME_MAX, raw_time))
        race_time_fmt = format_race_time(raw_time)

        # --- Model 2: Workout Recommendation ---
        X2 = build_feature_vector(values, FEATURE_COLS['model2'])
        workout = str(model2.predict(X2)[0])

        # --- Model 3: Injury Risk ---
        X3 = build_feature_vector(values, FEATURE_COLS['model3'])
        X3_sc = scaler3.transform(X3)
        inj_prob = float(model3.predict_proba(X3_sc)[0][1])
        inj_level = injury_level(inj_prob)
        inj_pct   = round(inj_prob * 100, 1)
    except Exception as e:
        return (
            f"<h2>Prediction error</h2><p>{e}</p><a href='/'>Try again</a>",
            500
        )

    result = {
        # Model 1
        'race_time':          race_time_fmt,
        'race_time_minutes':  round(raw_time, 2),
        # Model 2
        'workout':            workout,
        'workout_icon':       WORKOUT_ICONS.get(workout, '🏃'),
        'workout_color':      WORKOUT_COLORS.get(workout, '#6B7280'),
        # Model 3
        'injury_pct':         inj_pct,
        'injury_level':       inj_level,
        'injury_color':       INJURY_COLORS.get(inj_level, '#6B7280'),
        'injury_gauge_width': min(100, inj_pct),
        # Echo inputs for display
        'inputs':             values,
    }

    return render_template('result.html', r=result, fields=FORM_FIELDS, clamped=clamped)


@app.route('/api/predict', methods=['POST'])
def api_predict():
    """JSON endpoint — useful for testing."""
    if not request.is_json:
        return jsonify({"error": "Content-Type must be application/json"}), 400

    try:
        values, _ = parse_form(request.json or {})
        values = enrich_values(values)

        X1 = build_feature_vector(values, FEATURE_COLS['model1'])
        raw_time = float(model1.predict(X1)[0])
        raw_time = max(RACE_TIME_MIN, min(RACE_TIME_MAX, raw_time))

        X2 = build_feature_vector(values, FEATURE_COLS['model2'])
        workout = str(model2.predict(X2)[0])

        X3 = build_feature_vector(values, FEATURE_COLS['model3'])
        X3_sc = scaler3.transform(X3)
        inj_prob = float(model3.predict_proba(X3_sc)[0][1])
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    return jsonify({
        'predicted_5k_time': format_race_time(raw_time),
        'workout':           workout,
        'injury_risk_pct':   round(inj_prob * 100, 1),
        'injury_level':      injury_level(inj_prob),
    })


# ── MAIN ──────────────────────────────────────────────────────
if __name__ == '__main__':
    print("\nHigh-breed is running → http://127.0.0.1:5000\n")
    debug = os.environ.get('FLASK_DEBUG', 'false').lower() == 'true'
    app.run(debug=debug, host='127.0.0.1', port=5000)
