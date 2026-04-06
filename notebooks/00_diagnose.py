"""
RunWise — Diagnostic: Inspect Your PMData Download
====================================================
Run this FIRST before anything else if you get errors.

    python notebooks/00_diagnose.py

It will print exactly what files it found, open the first
wellness.csv and srpe.csv it can find, and show you the
real column names so you can confirm everything is correct.
"""

import os
import json
import pandas as pd

BASE     = os.path.join(os.path.dirname(__file__), '..')
DATA_DIR = os.path.join(BASE, 'data', 'pmdata')

print("=" * 60)
print("RunWise — Data Diagnostic")
print("=" * 60)

# ── 1. Check if pmdata folder exists ─────────────────────────
if not os.path.isdir(DATA_DIR):
    print(f"\n❌  Folder not found: {DATA_DIR}")
    print("\n    Make sure you unzipped PMData into:")
    print("    runwise/data/pmdata/")
    print("    so that runwise/data/pmdata/p01/ exists.\n")
    exit(1)

print(f"\n✅  Found: {DATA_DIR}")

# ── 2. List all files (first 3 levels deep) ──────────────────
print("\n📁  Folder tree (first 3 levels):")
for root, dirs, files in os.walk(DATA_DIR):
    depth = root.replace(DATA_DIR, '').count(os.sep)
    if depth > 3:
        continue
    indent = '    ' * depth
    folder = os.path.basename(root)
    print(f"{indent}📂 {folder}/")
    sub_indent = '    ' * (depth + 1)
    for f in sorted(files):
        size = os.path.getsize(os.path.join(root, f))
        print(f"{sub_indent}📄 {f}  ({size:,} bytes)")

# ── 3. Find the first wellness.csv anywhere in the tree ──────
print("\n🔍  Searching for wellness.csv ...")
wellness_found = []
srpe_found     = []
injury_found   = []
exercise_found = []

for root, dirs, files in os.walk(DATA_DIR):
    for f in files:
        full = os.path.join(root, f)
        fl   = f.lower()
        if fl == 'wellness.csv':   wellness_found.append(full)
        if fl == 'srpe.csv':       srpe_found.append(full)
        if fl == 'injury.csv':     injury_found.append(full)
        if fl == 'exercise.json':  exercise_found.append(full)

print(f"  wellness.csv  found: {len(wellness_found)}")
print(f"  srpe.csv      found: {len(srpe_found)}")
print(f"  injury.csv    found: {len(injury_found)}")
print(f"  exercise.json found: {len(exercise_found)}")

# ── 4. Print actual column names from first found files ──────
def show_csv(path, label):
    print(f"\n{'─'*50}")
    print(f"  {label}")
    print(f"  Path: {path}")
    try:
        df = pd.read_csv(path, nrows=3)
        print(f"  Columns ({len(df.columns)}): {list(df.columns)}")
        print(f"  First 3 rows:")
        print(df.to_string(index=False))
    except Exception as e:
        print(f"  ❌  Could not read: {e}")

def show_json(path, label):
    print(f"\n{'─'*50}")
    print(f"  {label}")
    print(f"  Path: {path}")
    try:
        with open(path) as fh:
            data = json.load(fh)
        if isinstance(data, list):
            df = pd.DataFrame(data[:3])
        elif isinstance(data, dict):
            # Some exercise.json files are {activityType: [{...}]}
            # Try to flatten
            for key, val in data.items():
                if isinstance(val, list) and len(val) > 0:
                    df = pd.DataFrame(val[:3])
                    print(f"  Top-level key: '{key}'")
                    break
            else:
                df = pd.DataFrame([data])
        print(f"  Columns ({len(df.columns)}): {list(df.columns)}")
        print(f"  First 3 rows:")
        print(df.to_string(index=False))
    except Exception as e:
        print(f"  ❌  Could not read: {e}")

if wellness_found:
    show_csv(wellness_found[0], "WELLNESS.CSV — actual columns")
else:
    print("\n❌  No wellness.csv found anywhere under data/pmdata/")

if srpe_found:
    show_csv(srpe_found[0], "SRPE.CSV — actual columns")
else:
    print("\n❌  No srpe.csv found anywhere under data/pmdata/")

if injury_found:
    show_csv(injury_found[0], "INJURY.CSV — actual columns")
else:
    print("\n❌  No injury.csv found anywhere under data/pmdata/")

if exercise_found:
    show_json(exercise_found[0], "EXERCISE.JSON — actual keys")
else:
    print("\n❌  No exercise.json found anywhere under data/pmdata/")
    # Check what json files DO exist
    json_files = []
    for root, dirs, files in os.walk(DATA_DIR):
        for f in files:
            if f.endswith('.json'):
                json_files.append(os.path.join(root, f))
    if json_files:
        print(f"\n  Other .json files found ({len(json_files)}):")
        for j in json_files[:10]:
            print(f"    {j}")

print(f"\n{'='*60}")
print("  Copy this entire output and share it to get a fix.")
print(f"{'='*60}\n")
