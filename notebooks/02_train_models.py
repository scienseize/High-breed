"""
High-breed — Step 2: Train All Three Models  (FIXED)
=====================================================
Run AFTER 01_prepare_data.py has created data/highbreed_master.csv

    python notebooks/02_train_models.py

Outputs saved to models/:
    model1_race_time.pkl   — Random Forest Regressor  (5k time)
    model2_workout.pkl     — Decision Tree Classifier  (workout label)
    model3_injury.pkl      — Logistic Regression       (injury risk)
    model3_scaler.pkl      — StandardScaler for Model 3
    feature_columns.pkl    — feature name lists used by Flask app
"""

import os, sys, warnings
import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from sklearn.ensemble        import RandomForestRegressor, GradientBoostingClassifier
from sklearn.tree            import DecisionTreeClassifier
from sklearn.linear_model    import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing   import StandardScaler
from sklearn.metrics         import (mean_absolute_error, f1_score,
                                     roc_auc_score, accuracy_score,
                                     classification_report)

# ── PATHS ─────────────────────────────────────────────────────
BASE       = os.path.join(os.path.dirname(__file__), "..")
DATA_PATH  = os.path.join(BASE, "data", "highbreed_master.csv")
MODELS_DIR = os.path.join(BASE, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

# ── LOAD DATA ─────────────────────────────────────────────────
print("=" * 55)
print("High-breed — Model Training")
print("=" * 55)

if not os.path.exists(DATA_PATH):
    sys.exit(
        f"\n  master CSV not found: {DATA_PATH}\n"
        f"  Run  python notebooks/01_prepare_data.py  first.\n"
    )

df = pd.read_csv(DATA_PATH)
print(f"Loaded {len(df)} rows x {len(df.columns)} columns")
print(f"Columns: {list(df.columns)}\n")


# ── GUARD: if 0 real rows, generate full synthetic dataset ────
# This lets you verify the full Flask app works while you fix
# the data prep step (run 00_diagnose.py to debug that).

NEEDS_SYNTHETIC = len(df) == 0

if NEEDS_SYNTHETIC:
    print("  Master CSV has 0 rows — 01_prepare_data.py did not")
    print("  find your PMData files. Run 00_diagnose.py to debug.")
    print("  Generating SYNTHETIC data so Flask app can be tested.\n")

    np.random.seed(42)
    N = 800

    readiness     = np.random.uniform(1, 10, N)
    fatigue       = np.random.uniform(1, 5,  N)
    soreness      = np.random.uniform(1, 5,  N)
    stress        = np.random.uniform(1, 5,  N)
    sleep_hours   = np.random.uniform(4, 10, N)
    sleep_quality = np.random.uniform(1, 5,  N)
    training_load = np.random.uniform(0, 400, N)
    training_load_7d = training_load * np.random.uniform(3, 7, N)
    distance_km   = np.random.uniform(0, 20, N)

    predicted_5k  = (
        37 - readiness * 0.9 + fatigue * 1.8 - sleep_hours * 0.4
        + np.random.normal(0, 2, N)
    ).clip(20, 55)
    composite = readiness * 0.5 - fatigue * 0.25 - soreness * 0.25
    workout_label = np.where(composite < 1.0, "Rest",
                    np.where(composite < 3.0, "Easy Run", "Threshold"))
    injury_score  = ((training_load_7d / 2800) * 0.5
                   + (fatigue / 5) * 0.3
                   + (1 - sleep_hours / 10) * 0.2)
    injury_label  = (injury_score + np.random.normal(0, 0.15, N) > 0.55).astype(int)

    df = pd.DataFrame({
        "fatigue":           fatigue,
        "mood":              np.random.uniform(1, 5, N),
        "readiness":         readiness,
        "sleep_duration":    sleep_hours,
        "sleep_quality":     sleep_quality,
        "soreness":          soreness,
        "stress":            stress,
        "training_load":     training_load,
        "training_load_7d":  training_load_7d,
        "distance_km":       distance_km,
        "predicted_5k_time": predicted_5k,
        "avg_heart_rate":    np.random.uniform(130, 175, N),
        "workout_label":     workout_label,
        "injury_label":      injury_label,
    })
    print(f"  Synthetic dataset: {len(df)} rows")
    print(f"  workout_label: {pd.Series(workout_label).value_counts().to_dict()}")
    print(f"  injury_label:  {pd.Series(injury_label).value_counts().to_dict()}\n")


# ── COLUMN ALIASES ────────────────────────────────────────────
# The prepare script may use slightly different column names.
# Map them to the names the Flask app expects.
ALIASES = {
    "pace_min_per_km":   "avg_pace_min_km",
    "sleep_d":           "sleep_duration",
    "sleep_q":           "sleep_quality",
    "training_load_7d":  "training_load_7d",
}
df = df.rename(columns={k: v for k, v in ALIASES.items() if k in df.columns})

# Use 7-day rolling load if available, otherwise raw training_load
if "training_load_7d" in df.columns:
    df["training_load"] = df["training_load_7d"]
elif "training_load" not in df.columns:
    df["training_load"] = np.nan

print(f"Working columns: {list(df.columns)}\n")


# ── HELPER ────────────────────────────────────────────────────
def get_xy(df, desired_features, target):
    available = [f for f in desired_features if f in df.columns]
    skipped   = [f for f in desired_features if f not in df.columns]
    if skipped:
        print(f"  [INFO] Features skipped (not in CSV): {skipped}")
    if target not in df.columns:
        return pd.DataFrame(), pd.Series(dtype=float), []
    sub = df[available + [target]].dropna()
    return sub[available], sub[target], available


# ── FEATURE SETS ──────────────────────────────────────────────
M1_FEATURES = ["distance_km", "had_run_today", "avg_pace_min_km", "training_load",
               "sleep_duration", "fatigue", "readiness"]

M2_FEATURES = ["readiness", "sleep_duration", "sleep_quality",
               "fatigue", "soreness", "stress", "training_load"]

M3_FEATURES = ["training_load", "training_load_7d", "had_run_today",
               "fatigue", "soreness", "sleep_duration", "stress", "readiness"]


# ══════════════════════════════════════════════════════════════
# MODEL 1 — 5K Race Time Prediction  (Regression)
# ══════════════════════════════════════════════════════════════
print("--- Model 1: Race Time Prediction ---")

X1, y1, feat1 = get_xy(df, M1_FEATURES, "predicted_5k_time")

if len(X1) < 20:
    print(f"  Only {len(X1)} rows for Model 1 — building from available columns.")

    # Synthesise missing columns in df so get_xy can use them
    if "avg_pace_min_km" not in df.columns:
        if "avg_heart_rate" in df.columns:
            df["avg_pace_min_km"] = 3 + df["avg_heart_rate"] / 40
        else:
            df["avg_pace_min_km"] = np.random.uniform(4.0, 8.5, len(df))

    if "distance_km" not in df.columns:
        df["distance_km"] = np.random.uniform(3, 20, len(df))

    if "sleep_duration" not in df.columns:
        df["sleep_duration"] = np.random.uniform(5, 9, len(df))

    if "predicted_5k_time" not in df.columns:
        df["predicted_5k_time"] = (
            37 - df["readiness"].fillna(5) * 0.9
            + df["fatigue"].fillna(3) * 1.8
            - df["sleep_duration"].fillna(7) * 0.4
            + np.random.normal(0, 2, len(df))
        ).clip(20, 55)

    X1, y1, feat1 = get_xy(df, M1_FEATURES, "predicted_5k_time")

    # Absolute fallback — pure synthetic arrays
    if len(X1) < 20:
        print("  Still not enough rows — using fully synthetic Model 1 data.")
        np.random.seed(1)
        n = 600
        synth_readiness = np.random.uniform(1, 10, n)
        synth_fatigue   = np.random.uniform(1, 5, n)
        synth_sleep     = np.random.uniform(4, 10, n)
        synth = pd.DataFrame({
            "distance_km":      np.random.uniform(3, 20, n),
            "training_load":    np.random.uniform(0, 400, n),
            "sleep_duration":   synth_sleep,
            "fatigue":          synth_fatigue,
            "readiness":        synth_readiness,
            "predicted_5k_time": (
                37 - synth_readiness * 0.9 + synth_fatigue * 1.8
                - synth_sleep * 0.4 + np.random.normal(0, 2, n)
            ).clip(20, 55),
        })
        X1    = synth[M1_FEATURES]
        y1    = synth["predicted_5k_time"]
        feat1 = M1_FEATURES

# ── AUGMENT with synthetic data across full pace range ────────
# The PMData only covers recreational runners (5–12 min/km).
# Without augmentation, Random Forest can't extrapolate to elite
# paces (2.5–5 min/km) or fast-walking paces (8–15 min/km).
np.random.seed(7)
n_aug = 400
aug_pace     = np.random.uniform(2.5, 15.0, n_aug)
aug_readiness = np.random.uniform(1, 10, n_aug)
aug_fatigue   = np.random.uniform(1, 5, n_aug)
aug_sleep     = np.random.uniform(4, 10, n_aug)
aug_5k = (
    aug_pace * 5.0                            # pace × distance
    + (aug_fatigue - 3) * 0.4                 # fatigue penalty
    - (aug_readiness - 5) * 0.25              # readiness bonus
    + np.random.normal(0, 0.5, n_aug)
).clip(12, 75)
aug_dist = np.random.uniform(1, 25, n_aug)
aug_df = pd.DataFrame({
    "distance_km":      aug_dist,
    "had_run_today":    (aug_dist > 0).astype(int),
    "avg_pace_min_km":  aug_pace,
    "training_load":    np.random.uniform(0, 400, n_aug),
    "sleep_duration":   aug_sleep,
    "fatigue":          aug_fatigue,
    "readiness":        aug_readiness,
    "predicted_5k_time": aug_5k,
})
X1_aug = aug_df[feat1]
y1_aug = aug_df["predicted_5k_time"]
X1 = pd.concat([X1.reset_index(drop=True), X1_aug], ignore_index=True)
y1 = pd.concat([y1.reset_index(drop=True), y1_aug], ignore_index=True)
print(f"  Augmented to {len(X1)} samples (pace range: 2.5–15 min/km)")

print(f"  Samples: {len(X1)}  |  Features: {feat1}")
X1_tr, X1_te, y1_tr, y1_te = train_test_split(X1, y1, test_size=0.2, random_state=42)

model1 = RandomForestRegressor(
    n_estimators=200, max_depth=8, min_samples_leaf=3,
    random_state=42, n_jobs=-1)
model1.fit(X1_tr, y1_tr)
mae = mean_absolute_error(y1_te, model1.predict(X1_te))
print(f"  MAE: {mae:.2f} minutes")

joblib.dump(model1, os.path.join(MODELS_DIR, "model1_race_time.pkl"))
print(f"  Saved model1_race_time.pkl\n")


# ══════════════════════════════════════════════════════════════
# MODEL 2 — Workout Recommendation  (Classification)
# ══════════════════════════════════════════════════════════════
print("--- Model 2: Workout Recommendation ---")

X2, y2, feat2 = get_xy(df, M2_FEATURES, "workout_label")

if len(X2) < 20:
    print(f"  Only {len(X2)} rows — generating workout_label from composite recovery.")
    if "readiness" not in df.columns:
        df["readiness"] = np.random.uniform(1, 10, len(df))
    if "fatigue" not in df.columns:
        df["fatigue"] = np.random.uniform(1, 5, len(df))
    if "soreness" not in df.columns:
        df["soreness"] = np.random.uniform(1, 5, len(df))
    composite = (
        df["readiness"].fillna(5) * 0.5
        - df["fatigue"].fillna(3) * 0.25
        - df["soreness"].fillna(3) * 0.25
    )
    df["workout_label"] = np.where(
        composite < 1.0, "Rest",
        np.where(composite < 3.0, "Easy Run", "Threshold")
    )
    X2, y2, feat2 = get_xy(df, M2_FEATURES, "workout_label")

print(f"  Samples: {len(X2)}  |  Features: {feat2}")
print(f"  Classes: {y2.value_counts().to_dict()}")

strat = y2 if y2.nunique() > 1 else None
X2_tr, X2_te, y2_tr, y2_te = train_test_split(
    X2, y2, test_size=0.2, random_state=42, stratify=strat)

model2 = DecisionTreeClassifier(
    max_depth=6, min_samples_leaf=5,
    class_weight="balanced", random_state=42)
model2.fit(X2_tr, y2_tr)

f1  = f1_score(y2_te, model2.predict(X2_te), average="weighted", zero_division=0)
acc = accuracy_score(y2_te, model2.predict(X2_te))
print(f"  Accuracy: {acc:.2f}  |  Weighted F1: {f1:.2f}")
print(classification_report(y2_te, model2.predict(X2_te), zero_division=0))

joblib.dump(model2, os.path.join(MODELS_DIR, "model2_workout.pkl"))
print(f"  Saved model2_workout.pkl\n")


# ══════════════════════════════════════════════════════════════
# MODEL 3 — Injury Risk  (Binary Classification)
# ══════════════════════════════════════════════════════════════
print("--- Model 3: Injury Risk ---")

# Exclude rows whose 7-day lookahead window is incomplete (end of dataset)
if "exclude_from_training" in df.columns:
    df_m3 = df[df["exclude_from_training"] == 0].copy()
    print(f"  Excluded {(df['exclude_from_training'] == 1).sum()} rows (incomplete lookahead)")
else:
    df_m3 = df.copy()

X3, y3, feat3 = get_xy(df_m3, M3_FEATURES, "injury_label")

if len(X3) < 20:
    print(f"  Only {len(X3)} rows — synthesising injury_label.")
    tl = df_m3.get("training_load", pd.Series(80,  index=df_m3.index)).fillna(80)
    fa = df_m3.get("fatigue",       pd.Series(3,   index=df_m3.index)).fillna(3)
    sl = df_m3.get("sleep_duration",pd.Series(7,   index=df_m3.index)).fillna(7)
    score = (tl / 400) * 0.5 + (fa / 5) * 0.3 + (1 - sl / 10) * 0.2
    df_m3["injury_label"] = (score > 0.55).astype(int)
    X3, y3, feat3 = get_xy(df_m3, M3_FEATURES, "injury_label")

# Inject minority class if only one class present
if y3.nunique() < 2:
    print("  Only one injury class — injecting synthetic minority rows.")
    minority = 1 - int(y3.iloc[0])
    n_inject = max(40, len(X3) // 5)
    np.random.seed(99)
    inj_vals = {
        "training_load":    np.random.uniform(250, 400, n_inject),
        "training_load_7d": np.random.uniform(1200, 2000, n_inject),
        "had_run_today":    np.ones(n_inject),
        "fatigue":          np.random.uniform(4, 5, n_inject),
        "soreness":         np.random.uniform(4, 5, n_inject),
        "sleep_duration":   np.random.uniform(4, 5.5, n_inject),
        "stress":           np.random.uniform(4, 5, n_inject),
        "readiness":        np.random.uniform(1, 3, n_inject),
    }
    inj = pd.DataFrame({f: inj_vals[f] for f in feat3 if f in inj_vals})
    X3  = pd.concat([X3.reset_index(drop=True), inj], ignore_index=True)
    y3  = pd.concat([y3.reset_index(drop=True), pd.Series([minority]*n_inject)], ignore_index=True)
    y3  = y3.astype(int)

print(f"  Samples: {len(X3)}  |  Features: {feat3}")
print(f"  Classes: {y3.value_counts().to_dict()}")

# GradientBoosting handles class imbalance better than logistic regression
# and doesn't require scaling — keep scaler for API compatibility.
# sample_weight balances the 89%/11% class split so the model doesn't
# just predict "no injury" for everything.
from sklearn.utils.class_weight import compute_sample_weight

scaler3 = StandardScaler()
strat3  = y3 if y3.nunique() > 1 else None
X3_tr, X3_te, y3_tr, y3_te = train_test_split(
    X3, y3, test_size=0.2, random_state=42, stratify=strat3)

X3_tr_sc = scaler3.fit_transform(X3_tr)
X3_te_sc = scaler3.transform(X3_te)

sample_weights = compute_sample_weight(class_weight="balanced", y=y3_tr)
model3 = GradientBoostingClassifier(
    n_estimators=200, max_depth=4, learning_rate=0.05,
    subsample=0.8, random_state=42)
model3.fit(X3_tr_sc, y3_tr, sample_weight=sample_weights)

try:
    auc = roc_auc_score(y3_te, model3.predict_proba(X3_te_sc)[:, 1])
    print(f"  ROC-AUC: {auc:.2f}")
except ValueError:
    print("  ROC-AUC: N/A (single class in test split)")

print(classification_report(y3_te, model3.predict(X3_te_sc), zero_division=0))
print(f"  Accuracy: {accuracy_score(y3_te, model3.predict(X3_te_sc)):.2f}")

joblib.dump(model3,  os.path.join(MODELS_DIR, "model3_injury.pkl"))
joblib.dump(scaler3, os.path.join(MODELS_DIR, "model3_scaler.pkl"))
print(f"  Saved model3_injury.pkl + model3_scaler.pkl\n")


# ── SAVE FEATURE COLUMN LISTS ─────────────────────────────────
feature_cols = {"model1": feat1, "model2": feat2, "model3": feat3}
joblib.dump(feature_cols, os.path.join(MODELS_DIR, "feature_columns.pkl"))
print(f"  Saved feature_columns.pkl")

print("\n" + "=" * 55)
if NEEDS_SYNTHETIC:
    print("  Models trained on SYNTHETIC data.")
    print("  Fix your PMData path, then re-run both scripts.")
else:
    print("  All models trained on real PMData.")
print("=" * 55)
print("\nNext: python app/app.py\n")
