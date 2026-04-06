"""
RunWise — Flask Application
============================
Run from the runwise/ directory:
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
    ('distance_km',    'Distance (km)',          0,  50,  0.1, 8.0,
     'Your run distance today or most recent session'),
    ('avg_pace_min_km','Avg Pace (min/km)',       3,  15,  0.1, 5.5,
     'Minutes per kilometre — e.g. 5.5 for 5:30/km'),
    ('training_load',  'Training Load (RPE×min)', 0, 500,  1,  80,
     'RPE (1–10) × session duration in minutes'),
    ('sleep_duration', 'Sleep (hours)',           2,  12,  0.5, 7.0,
     'Hours of sleep last night'),
    ('sleep_quality',  'Sleep Quality (1–5)',     1,   5,  1,   3,
     '1 = very poor, 3 = normal, 5 = excellent'),
    ('fatigue',        'Fatigue (1–5)',           1,   5,  1,   3,
     '1 = very low, 3 = normal, 5 = very high'),
    ('soreness',       'Soreness (1–5)',          1,   5,  1,   3,
     '1 = none, 3 = moderate, 5 = very sore'),
    ('stress',         'Stress (1–5)',            1,   5,  1,   3,
     '1 = very relaxed, 3 = normal, 5 = very stressed'),
    ('readiness',      'Readiness (0–10)',        0,  10,  1,   7,
     '0 = not ready at all, 10 = peak readiness'),
]


# ── HELPERS ───────────────────────────────────────────────────
def parse_form(form):
    """Parse and validate all form fields, return dict of floats."""
    values = {}
    for name, label, lo, hi, step, default, _ in FORM_FIELDS:
        raw = form.get(name, default)
        try:
            val = float(raw)
            val = max(lo, min(hi, val))   # clamp to valid range
        except (ValueError, TypeError):
            val = float(default)
        values[name] = val
    return values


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


def injury_level(prob):
    if prob < 0.30:
        return 'LOW'
    elif prob < 0.60:
        return 'MEDIUM'
    else:
        return 'HIGH'


# ── ROUTES ────────────────────────────────────────────────────
@app.route('/', methods=['GET'])
def index():
    return render_template('index.html', fields=FORM_FIELDS)


@app.route('/predict', methods=['POST'])
def predict():
    values = parse_form(request.form)

    # --- Model 1: Race Time ---
    X1 = build_feature_vector(values, FEATURE_COLS['model1'])
    raw_time = float(model1.predict(X1)[0])
    raw_time = max(12.0, min(60.0, raw_time))   # sanity clamp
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
        'injury_color':       INJURY_COLORS[inj_level],
        'injury_gauge_width': min(100, inj_pct),
        # Echo inputs for display
        'inputs':             values,
    }

    return render_template('result.html', r=result, fields=FORM_FIELDS)


@app.route('/api/predict', methods=['POST'])
def api_predict():
    """JSON endpoint — useful for testing."""
    values = parse_form(request.json or {})

    X1 = build_feature_vector(values, FEATURE_COLS['model1'])
    raw_time = float(model1.predict(X1)[0])

    X2 = build_feature_vector(values, FEATURE_COLS['model2'])
    workout = str(model2.predict(X2)[0])

    X3 = build_feature_vector(values, FEATURE_COLS['model3'])
    X3_sc = scaler3.transform(X3)
    inj_prob = float(model3.predict_proba(X3_sc)[0][1])

    return jsonify({
        'predicted_5k_time': format_race_time(raw_time),
        'workout':           workout,
        'injury_risk_pct':   round(inj_prob * 100, 1),
        'injury_level':      injury_level(inj_prob),
    })


# ── MAIN ──────────────────────────────────────────────────────
if __name__ == '__main__':
    print("\n🏃 RunWise is running → http://127.0.0.1:5000\n")
    app.run(debug=True, host='127.0.0.1', port=5000)
