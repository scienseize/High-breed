import json
import os

import numpy as np
import pandas as pd

# ── CONFIG ────────────────────────────────────────────────────
PMDATA_ROOT = "data/pmdata"
OUTPUT_PATH = "data/highbreed_master.csv"
PARTICIPANTS = [f"p{str(i).zfill(2)}" for i in range(1, 17)]


# ── HELPERS ───────────────────────────────────────────────────


def safe_read_csv(path):
    if os.path.exists(path):
        try:
            return pd.read_csv(path)
        except Exception as e:
            print(f"    [WARN] Could not read {path}: {e}")
    return pd.DataFrame()


def safe_read_json(path):
    if os.path.exists(path):
        try:
            with open(path, "r") as f:
                return json.load(f)
        except Exception as e:
            print(f"    [WARN] Could not read {path}: {e}")
    return []


def parse_iso(series):
    """
    Parse ISO-8601 timestamps like '2019-11-16T08:52:38.649Z'
    into date-only (time stripped) values.
    """
    return (
        pd.to_datetime(series, errors="coerce", utc=True)
        .dt.normalize()
        .dt.tz_localize(None)
    )


# ── LOADERS ───────────────────────────────────────────────────


def load_wellness(p_dir):
    """
    pmsys/wellness.csv
    Real columns: effective_time_frame, fatigue, mood, readiness,
                  sleep_duration_h, sleep_quality, soreness, stress
    """
    path = os.path.join(p_dir, "pmsys", "wellness.csv")
    df = safe_read_csv(path)
    if df.empty:
        return pd.DataFrame()

    # Parse the ISO timestamp date column
    df["date"] = parse_iso(df["effective_time_frame"])
    df = df.dropna(subset=["date"])

    # Rename sleep_duration_h → sleep_duration for consistency
    df = df.rename(columns={"sleep_duration_h": "sleep_duration"})

    keep = [
        "date",
        "fatigue",
        "mood",
        "readiness",
        "sleep_duration",
        "sleep_quality",
        "soreness",
        "stress",
    ]
    existing = [c for c in keep if c in df.columns]
    df = df[existing].copy()

    for col in existing:
        if col != "date":
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def load_srpe(p_dir):
    """
    pmsys/srpe.csv
    Real columns: end_date_time, activity_names, perceived_exertion, duration_min
    training_load = perceived_exertion * duration_min
    """
    path = os.path.join(p_dir, "pmsys", "srpe.csv")
    df = safe_read_csv(path)
    if df.empty:
        return pd.DataFrame()

    df["date"] = parse_iso(df["end_date_time"])
    df = df.dropna(subset=["date"])

    df["perceived_exertion"] = pd.to_numeric(df["perceived_exertion"], errors="coerce")
    df["duration_min"] = pd.to_numeric(df["duration_min"], errors="coerce")
    df["training_load"] = df["perceived_exertion"] * df["duration_min"]

    # Sum sessions per day (some days have multiple sessions)
    daily = df.groupby("date", as_index=False)["training_load"].sum()
    return daily


def load_exercise(p_dir):
    """
    fitbit/exercise.json
    Real columns: startTime, activityName, distance (km), duration (ms),
                  speed (km/h), averageHeartRate
    We keep running/jogging/walking/treadmill sessions.
    """
    path = os.path.join(p_dir, "fitbit", "exercise.json")
    raw = safe_read_json(path)
    if not raw:
        return pd.DataFrame()

    records = []
    for session in raw:
        name = str(session.get("activityName", "")).lower()
        if not any(kw in name for kw in ["run", "jog", "walk", "treadmill", "outdoor"]):
            continue

        start_raw = session.get("startTime") or session.get("originalStartTime")
        if not start_raw:
            continue

        # distance is in km (Fitbit Versa 2 confirmed from distanceUnit='Kilometer')
        dist_km = float(session.get("distance", 0) or 0)
        dur_ms = float(session.get("duration", 0) or 0)
        speed_kmh = float(session.get("speed", 0) or 0)
        avg_hr = session.get("averageHeartRate")

        duration_min = dur_ms / 60_000
        # pace min/km from speed km/h
        if speed_kmh > 0:
            pace_min_km = 60.0 / speed_kmh
        elif dist_km > 0 and duration_min > 0:
            pace_min_km = duration_min / dist_km
        else:
            pace_min_km = np.nan

        try:
            date = pd.to_datetime(start_raw, errors="coerce")
            if date is pd.NaT:
                continue
            date = date.normalize()
        except Exception:
            continue

        records.append(
            {
                "date": date,
                "distance_km": round(dist_km, 3),
                "duration_min": round(duration_min, 2),
                "pace_min_per_km": (
                    round(pace_min_km, 3) if not pd.isna(pace_min_km) else np.nan
                ),
                "avg_heart_rate": float(avg_hr) if avg_hr is not None else np.nan,
            }
        )

    if not records:
        return pd.DataFrame()

    df = pd.DataFrame(records).dropna(subset=["date"])
    # Remove implausible paces (>15 min/km is walking/data error, not running)
    df = df[df["pace_min_per_km"].isna() | (df["pace_min_per_km"] <= 15.0)]
    # Keep only the fastest (lowest pace) session per day
    df = df.sort_values("pace_min_per_km", na_position="last").drop_duplicates(
        subset=["date"], keep="first"
    )
    return df


def load_injury(p_dir):
    """
    pmsys/injury.csv
    Real columns: effective_time_frame, injuries
    'injuries' is a JSON blob like {} or {...actual injury data...}
    We flag a date as injured if injuries is non-empty (not '{}').
    """
    path = os.path.join(p_dir, "pmsys", "injury.csv")
    df = safe_read_csv(path)
    if df.empty:
        return pd.DataFrame()

    df["date"] = parse_iso(df["effective_time_frame"])
    df = df.dropna(subset=["date"])

    # An injury exists if the 'injuries' field is not empty JSON
    def is_real_injury(val):
        s = str(val).strip()
        if s in ("{}", "[]", "", "nan", "None"):
            return False
        try:
            parsed = json.loads(s)
            # Empty dict/list = no injury
            if isinstance(parsed, (dict, list)) and len(parsed) == 0:
                return False
            return True
        except Exception:
            # If it's not parseable JSON but has content, treat as injury
            return len(s) > 2

    if "injuries" in df.columns:
        df["has_injury"] = df["injuries"].apply(is_real_injury)
        injury_df = df[df["has_injury"]][["date"]].drop_duplicates()
    else:
        # Fallback: any row in injury.csv = an injury was reported
        injury_df = df[["date"]].drop_duplicates()

    return injury_df.rename(columns={"date": "injury_date"})


# ── PER-PARTICIPANT BUILD ──────────────────────────────────────


def build_participant_df(pid, pmdata_root):
    p_dir = os.path.join(pmdata_root, pid)
    if not os.path.isdir(p_dir):
        print(f"  [SKIP] Not found: {p_dir}")
        return pd.DataFrame()

    print(f"  Loading {pid}...")

    wellness = load_wellness(p_dir)
    srpe = load_srpe(p_dir)
    exercise = load_exercise(p_dir)
    injuries = load_injury(p_dir)

    if wellness.empty:
        print(f"    [WARN] No wellness data — skipping {pid}")
        return pd.DataFrame()

    df = wellness.copy()
    df["participant"] = pid

    # Merge training load from srpe
    if not srpe.empty:
        df = df.merge(srpe, on="date", how="left")
    else:
        df["training_load"] = np.nan

    # Merge exercise features
    if not exercise.empty:
        df = df.merge(exercise, on="date", how="left")
    else:
        for col in [
            "distance_km",
            "duration_min",
            "pace_min_per_km",
            "avg_heart_rate",
        ]:
            df[col] = np.nan

    # ── INJURY LABEL: 1 if any injury in next 7 days ──────────
    df["injury_label"] = 0
    if not injuries.empty:
        injury_dates = set(injuries["injury_date"].dt.date)

        def check_window(row_date):
            for offset in range(1, 8):
                if (row_date + pd.Timedelta(days=offset)).date() in injury_dates:
                    return 1
            return 0

        df["injury_label"] = df["date"].apply(check_window)

    # ── HAD RUN TODAY flag ────────────────────────────────────────
    df["had_run_today"] = (df["distance_km"].fillna(0) > 0).astype(int)

    # ── PREDICTED 5K TARGET ──────────────────────────────────────
    # When pace data is available, anchor to actual pace + small physiology
    # adjustment. No random noise — it inflates the regression target variance.
    has_pace = df["pace_min_per_km"].notna() & (df["pace_min_per_km"] > 0)
    physio_adj = (
        (df["fatigue"].fillna(3) - 3) * 0.4       # higher fatigue → slower
        - (df["readiness"].fillna(5) - 5) * 0.25  # higher readiness → faster
    )
    pace_based = (df["pace_min_per_km"] * 5.0 + physio_adj).clip(12, 50)
    physio_based = (
        37
        - df["readiness"].fillna(5) * 0.9
        + df["fatigue"].fillna(3) * 1.8
        - df["sleep_duration"].fillna(7) * 0.4
    ).clip(20, 55)
    df["predicted_5k_time"] = np.where(has_pace, pace_based, physio_based)

    return df


# ── MAIN ──────────────────────────────────────────────────────


def main():
    print(f"\n{'=' * 60}")
    print("High-breed | Step 1: Data Preparation")
    print(f"{'=' * 60}")

    if not os.path.isdir(PMDATA_ROOT):
        print(f"\n[ERROR] Cannot find PMData at: '{PMDATA_ROOT}'")
        print("  Make sure you run this from the High-breed/ folder and")
        print("  that data/pmdata/p01/ exists.")
        return

    all_frames = []
    for pid in PARTICIPANTS:
        frame = build_participant_df(pid, PMDATA_ROOT)
        if not frame.empty:
            all_frames.append(frame)

    if not all_frames:
        print("\n[ERROR] No data was loaded.")
        return

    master = pd.concat(all_frames, ignore_index=True)
    master = master.sort_values(["participant", "date"]).reset_index(drop=True)

    # ── 7-day rolling training load ───────────────────────────
    master["training_load_7d"] = master.groupby("participant")[
        "training_load"
    ].transform(lambda x: x.rolling(7, min_periods=1).sum())

    # ── Exclude last 7 days per participant from injury training ──
    # Rows near the dataset end have incomplete 7-day injury lookahead windows,
    # which would produce wrong labels. Flag them to exclude from Model 3 only.
    max_dates = master.groupby("participant")["date"].transform("max")
    master["exclude_from_training"] = (
        master["date"] > max_dates - pd.Timedelta(days=7)
    ).astype(int)

    # ── Workout label from composite recovery metric ─────────────
    composite = (
        master["readiness"].fillna(5) * 0.5
        - master["fatigue"].fillna(3) * 0.25
        - master["soreness"].fillna(3) * 0.25
    )
    master["workout_label"] = np.where(
        composite < 0.5, "Rest",
        np.where(composite < 2.5, "Easy Run", "Threshold")
    )

    # ── Drop rows with no wellness data at all ────────────────
    core = [
        "fatigue",
        "readiness",
        "sleep_duration",
        "sleep_quality",
        "soreness",
        "stress",
    ]
    master = master.dropna(subset=[c for c in core if c in master.columns], how="all")

    # ── Fill remaining numeric NaNs with column medians ───────
    num_cols = master.select_dtypes(include=[np.number]).columns.tolist()
    master[num_cols] = master[num_cols].fillna(master[num_cols].median())

    # ── Save ──────────────────────────────────────────────────
    os.makedirs("data", exist_ok=True)
    master.to_csv(OUTPUT_PATH, index=False)

    print(f"\n{'=' * 60}")
    print(f"SUCCESS  |  Saved → {OUTPUT_PATH}")
    print(f"  Rows         : {len(master):,}")
    print(f"  Columns      : {len(master.columns)}")
    print(f"  Participants : {master['participant'].nunique()}")
    print(
        f"  Date range   : {master['date'].min().date()} → {master['date'].max().date()}"
    )
    print(
        f"  injury_label : {int(master['injury_label'].sum())} positive "
        f"({master['injury_label'].mean() * 100:.1f}%)"
    )
    print(f"  workout_label: {master['workout_label'].value_counts().to_dict()}")
    print(f"\n  Column list  : {list(master.columns)}")
    print(f"{'=' * 60}")
    print("\nNext step: python notebooks/02_train_models.py\n")


if __name__ == "__main__":
    main()
