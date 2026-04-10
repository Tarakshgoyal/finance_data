"""
preprocess_paper.py
===================
Reproduces the 8 steps of preprocessing detailed in the paper, maintaining all
methodological quirks (like applying SMOTE and MinMax scaling prior to CV splits).
"""

import os
import sys
import json
import warnings
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import KFold
from imblearn.over_sampling import SMOTE

warnings.filterwarnings("ignore")

# Force UTF-8 output on Windows
if sys.stdout.encoding != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

INPUT_FILE = os.path.join(os.path.dirname(__file__), "data", "combined_windowed_270.csv")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "res")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# -------------------------------------------------------------------------
# STEP 3: DATA LABELING
# -------------------------------------------------------------------------
# The paper scans the price series to identify 5 trend patterns:
# upward, downward, double top, rounded bottom, and rounded top.
# Since it does not provide exact mathematical definitions, we enforce 
# a heuristic shape detector over the 15-day window's closing prices.

def classify_trend(prices):
    """
    Given an array of 15 prices, returns one of the 5 trend strings, or 'none'.
    """
    prices = np.array(prices)
    norm = prices / prices[0]  # normalize to start
    x = np.arange(15)
    
    # Linear fit
    slope, intercept = np.polyfit(x, norm, 1)
    
    # Quadratic fit
    a, b, c = np.polyfit(x, norm, 2)
    
    # Peak detection logic for double top
    part1, part2 = np.split(norm, [7])
    peak1, peak2 = np.max(part1), np.max(part2)
    mid_min = np.min(norm[5:10])
    
    # 1. Double Top
    if peak1 > 1.015 and peak2 > 1.015 and mid_min < min(peak1, peak2) - 0.01 and abs(norm[-1] - 1.0) < 0.02:
        return 'double_top'
    # 2. Upward
    elif slope > 0.002:
        return 'upward'
    # 3. Downward
    elif slope < -0.002:
        return 'downward'
    # 4. Rounded Bottom
    elif a > 0.0001:
        return 'rounded_bottom'
    # 5. Rounded Top
    elif a < -0.0001:
        return 'rounded_top'
    
    return 'none'


def main():
    print("=" * 60)
    print(" PAPER PREPROCESSING PIPELINE")
    print("=" * 60)
    
    # 1. Load Data
    print(f"Loading data from: {INPUT_FILE}")
    if not os.path.exists(INPUT_FILE):
        print(f"Error: {INPUT_FILE} not found. Please run build_dataset.py first.")
        sys.exit(1)
        
    df = pd.read_csv(INPUT_FILE)
    
    # STEP 2: Data Cleaning
    print("Step 2: Cleaning Data (dropping NaN values)")
    df = df.dropna()
    initial_rows = len(df)
    
    # STEP 3: Data Labeling
    print("Step 3: Data Labeling (5 trend classes)")
    # Extract the 15 closing prices per row
    close_cols = [f"D{i}_close" for i in range(1, 16)]
    
    trends = []
    for row in df[close_cols].values:
        trends.append(classify_trend(row))
        
    df["trend_label"] = trends
    
    # Filter only rows matching the 5 patterns
    df_labeled = df[df["trend_label"] != "none"].copy()
    print(f"  Rows before filtering: {initial_rows}")
    print(f"  Rows identified with strict patterns: {len(df_labeled)}")
    
    class_counts = df_labeled["trend_label"].value_counts()
    print("  Class distribution:")
    for label, count in class_counts.items():
        print(f"    - {label}: {count}")
    
    # STEP 4 & 5: Feature Engineering & Window Construction
    # (Already fully assembled into 270 columns from build procedure)
    feature_cols = [c for c in df_labeled.columns if c.startswith("D")]
    X = df_labeled[feature_cols].values
    
    # Map classes to integers
    class_map = {
        'upward': 0,
        'downward': 1,
        'double_top': 2,
        'rounded_bottom': 3,
        'rounded_top': 4
    }
    y = np.array([class_map[lbl] for lbl in df_labeled["trend_label"]])
    
    # STEP 6: Handling Class Imbalance (SMOTE)
    print("\nStep 6: SMOTE Oversampling (applied to full dataset -> Leakage flaw)")
    smote = SMOTE(random_state=42)
    X_sm, y_sm = smote.fit_resample(X, y)
    print(f"  Shape after SMOTE: X={X_sm.shape}, y={y_sm.shape}")
    
    unique, counts = np.unique(y_sm, return_counts=True)
    print("  Balanced class distribution:")
    for lbl, count in zip(unique, counts):
        print(f"    - Class {lbl}: {count}")

    # STEP 7: Data Scaling (Min-Max)
    print("\nStep 7: Data Scaling (applied to full dataset -> Leakage flaw)")
    scaler = MinMaxScaler(feature_range=(0, 1))
    X_scaled = scaler.fit_transform(X_sm)
    print("  Features normalized to [0, 1]")
    
    # STEP 8: Data Splitting (10-Fold CV)
    print("\nStep 8: 10-Fold Cross-Validation splits (random splitting -> Leakage flaw)")
    kf = KFold(n_splits=10, shuffle=True, random_state=42)
    
    cv_splits = {}
    for fold, (train_idx, test_idx) in enumerate(kf.split(X_scaled)):
        cv_splits[f"fold_{fold+1}"] = {
            "train_indices": train_idx.tolist(),
            "test_indices": test_idx.tolist()
        }
    
    # Save outputs to 'res' directory
    print("\nSaving final artifacts ...")
    x_path = os.path.join(OUTPUT_DIR, "X.npy")
    y_path = os.path.join(OUTPUT_DIR, "y.npy")
    splits_path = os.path.join(OUTPUT_DIR, "cv_splits_10fold.json")
    csv_path = os.path.join(OUTPUT_DIR, "processed_data.csv")
    
    np.save(x_path, X_scaled)
    np.save(y_path, y_sm)
    with open(splits_path, "w") as f:
        json.dump(cv_splits, f)
        
    df_out = pd.DataFrame(X_scaled, columns=feature_cols)
    df_out["trend_label"] = y_sm
    df_out.to_csv(csv_path, index=False)
        
    print(f"  - Features saved to  : {x_path}")
    print(f"  - Labels saved to    : {y_path}")
    print(f"  - Folds saved to     : {splits_path}")
    print(f"  - Full CSV saved to  : {csv_path}")
    print("Done! Preprocessing complete.\n")


if __name__ == "__main__":
    main()
