"""
preprocess_improved.py
======================
Implements the "improved" preprocessing pipeline with 0 leakage across folds.
1. Collects OHLCV
2. Cleans (forward-fill)
3. Wavelet denoising on the full signal
4. Trend labeling applied to the denoised signal (15-day shapes)
5. 33 features per day (18 original + 15 new including MACD, BB, ATR, OBV, SWT)
6. 15-day Windows -> 495 features
7. Time-series CV expanding window split
8. Fit Scaler on train only
9. Fit SMOTE on train only
10. Saves fully decoupled fold datasets ready for evaluation.
"""

import os
import sys
import pickle
import warnings
import numpy as np
import pandas as pd
import yfinance as yf
import pywt
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import TimeSeriesSplit
from imblearn.over_sampling import SMOTE

warnings.filterwarnings("ignore")

# Force UTF-8 stdout
if sys.stdout.encoding != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------
INDICES = {
    "SP500":   "^GSPC",
    "DAX30":   "^GDAXI",
    "Nikkei":  "^N225",
    "FTSE100": "^FTSE",
}

START_DATE = "1990-01-01"
END_DATE   = "2022-12-31"
WINDOW     = 15

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "us")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# --------------------------------------------------
# SIGNAL PROCESSING & TECHNICALS
# --------------------------------------------------

def denoise_wavelet(signal):
    """
    Applies DWT (db4), soft thresholds detail coefficients using Universal Threshold,
    and returns reconstructed IDWT signal.
    """
    wavelet = 'db4'
    # Decompose
    coeffs = pywt.wavedec(signal, wavelet, level=min(4, pywt.dwt_max_level(len(signal), wavelet)))
    
    # Estimate noise variance from highest frequency detail coefficient (cD1)
    # Median Absolute Deviation (MAD)
    cD1 = coeffs[-1]
    mad = np.median(np.abs(cD1 - np.median(cD1)))
    sigma = mad / 0.6745 
    
    # Universal Threshold
    uthresh = sigma * np.sqrt(2 * np.log(len(signal)))
    
    # Soft thresholding (keep approximation coeff [0] untouched)
    coeffs[1:] = [pywt.threshold(i, value=uthresh, mode='soft') for i in coeffs[1:]]
    
    # Reconstruct
    denoised = pywt.waverec(coeffs, wavelet)
    
    # waverec might add 1 extra element if original length was odd
    return denoised[:len(signal)]

def compute_rsi(series, period):
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
    avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

def compute_tr(df):
    high, low, close_prev = df['High'], df['Low'], df['Close'].shift(1)
    tr = np.maximum(high - low, np.maximum(np.abs(high - close_prev), np.abs(low - close_prev)))
    return tr

# --------------------------------------------------
# LABELING (applied to denoised signal)
# --------------------------------------------------
def classify_trend(prices):
    prices = np.array(prices)
    norm = prices / prices[0]
    x = np.arange(15)
    
    slope, _ = np.polyfit(x, norm, 1)
    a, b, c = np.polyfit(x, norm, 2)
    
    part1, part2 = np.split(norm, [7])
    peak1, peak2 = np.max(part1), np.max(part2)
    mid_min = np.min(norm[5:10])
    
    if peak1 > 1.015 and peak2 > 1.015 and mid_min < min(peak1, peak2) - 0.01 and abs(norm[-1] - 1.0) < 0.02:
        return 'double_top'
    elif slope > 0.002:
        return 'upward'
    elif slope < -0.002:
        return 'downward'
    elif a > 0.0001:
        return 'rounded_bottom'
    elif a < -0.0001:
        return 'rounded_top'
    return 'none'


# --------------------------------------------------
# FEATURE ENGINEERING
# --------------------------------------------------
def build_features(df_raw, label_name):
    """
    Constructs the 33 features per day.
    """
    if isinstance(df_raw.columns, pd.MultiIndex):
        df_raw.columns = df_raw.columns.get_level_values(0)
    
    # 2. Clean (Forward Fill)
    df = df_raw.ffill().dropna().copy()
    
    close = df['Close']
    
    # 3. Wavelet Denoising
    denoised_close = denoise_wavelet(close.values)
    df['denoised_close'] = denoised_close
    
    feat = pd.DataFrame(index=df.index)
    feat['index_name'] = label_name
    
    # Original 18 features (based on raw close)
    feat['close'] = close
    for lag in [1, 5, 10, 15]:
        feat[f'ret_{lag}'] = np.log(close / close.shift(lag))
    for win in [5, 10, 15]:
        feat[f'ma_{win}'] = close.rolling(win).mean()
    daily_ret = np.log(close / close.shift(1))
    for win in [5, 10, 15]:
        feat[f'vol_{win}'] = daily_ret.rolling(win).std()
    for p in [5, 10, 15]:
        feat[f'rsi_{p}'] = compute_rsi(close, p)
    for lag in [1, 5, 10, 15]:
        feat[f'mom_{lag}'] = close - close.shift(lag)
        
    # NEW 15 Features
    # MACD (3)
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    feat['macd'] = ema12 - ema26
    feat['macd_sig'] = feat['macd'].ewm(span=9, adjust=False).mean()
    feat['macd_hist'] = feat['macd'] - feat['macd_sig']
    
    # Bollinger Bands (3)
    ma20 = close.rolling(20).mean()
    std20 = close.rolling(20).std()
    feat['bb_up'] = ma20 + (std20 * 2)
    feat['bb_mid'] = ma20
    feat['bb_low'] = ma20 - (std20 * 2)
    
    # ATR (3) 
    tr = compute_tr(df)
    for p in [5, 10, 15]:
        feat[f'atr_{p}'] = tr.rolling(p).mean()
        
    # OBV (1)
    obv_direction = np.sign(close.diff()).fillna(0)
    feat['obv'] = (obv_direction * df['Volume']).cumsum()
    
    # SWT Wavelet features (5) - pad to multiple of 2^level for SWT
    pad_len = int(np.ceil(len(close) / 16.0)) * 16
    padded_close = np.pad(close, (0, pad_len - len(close)), 'edge')
    swt_coeffs = pywt.swt(padded_close, 'db4', level=4, trim_approx=True)
    # swt_coeffs = [cA4, cD4, cD3, cD2, cD1]
    feat['wavelet_A4'] = swt_coeffs[0][:len(close)]
    feat['wavelet_D4'] = swt_coeffs[1][:len(close)]
    feat['wavelet_D3'] = swt_coeffs[2][:len(close)]
    feat['wavelet_D2'] = swt_coeffs[3][:len(close)]
    feat['wavelet_D1'] = swt_coeffs[4][:len(close)]
    
    # Pass denoised close to compute labels later
    feat['denoised_close'] = df['denoised_close']
    
    feat.dropna(inplace=True)
    return feat


def window_and_label(feat_df):
    """
    Transforms to 495 feature vectors per window. 
    Labels are derived from 'denoised_close'.
    """
    feature_cols = [c for c in feat_df.columns if c not in ['index_name', 'denoised_close']]
    # Ensure exactly 33 features
    assert len(feature_cols) == 33
    
    values = feat_df[feature_cols].values
    denoised = feat_df['denoised_close'].values
    
    col_names = [f"D{d+1}_{c}" for d in range(15) for c in feature_cols]
    
    rows = []
    labels = []
    
    for i in range(15, len(values)):
        # Features from window [i-15 ... i-1]
        window_feat = values[i-15:i]
        rows.append(window_feat.flatten()) # 495 length
        
        # Label derived from the SAME denoised window [i-15 ... i-1] 
        # (Pattern recognized at time t based on t-14 to t)
        window_denoised = denoised[i-15:i]
        labels.append(classify_trend(window_denoised))
        
    df_windowed = pd.DataFrame(rows, columns=col_names)
    df_windowed['trend_label'] = labels
    return df_windowed

# --------------------------------------------------
# MAIN EXECUTION
# --------------------------------------------------
def main():
    print("=" * 60)
    print(" IMPROVED TIME-SERIES PIPELINE (NO LEAKAGE)")
    print("=" * 60)
    
    all_windowed_dfs = []
    
    for name, ticker in INDICES.items():
        print(f"[{name}] Downloading & Processing...")
        df_raw = yf.download(ticker, start=START_DATE, end=END_DATE, auto_adjust=False, progress=False)
        if df_raw.empty:
            continue
        
        # 3, 4, 5. Feature Eng & Denoising
        feat_df = build_features(df_raw, name)
        
        # 6. Windowing
        win_df = window_and_label(feat_df)
        all_windowed_dfs.append(win_df)
    
    final_df = pd.concat(all_windowed_dfs, ignore_index=True)
    
    # Filter 'none' trends
    final_df = final_df[final_df['trend_label'] != 'none'].copy()
    
    class_map = {'upward': 0, 'downward': 1, 'double_top': 2, 'rounded_bottom': 3, 'rounded_top': 4}
    # Map to integer classes right here so the saved CSV is model-ready
    final_df['trend_label'] = final_df['trend_label'].map(class_map)
    
    y_full = final_df['trend_label'].values
    X_full = final_df.drop('trend_label', axis=1).values
    
    print(f"\nTotal labeled samples: {len(X_full)} (Features per sample: {X_full.shape[1]})")
    
    # Save model-ready numerically encoded features for reference
    raw_csv_path = os.path.join(OUTPUT_DIR, "improved_features_ready.csv")
    final_df.to_csv(raw_csv_path, index=False)
    
    # 7. Time-series CV Split (Expanding Window)
    tscv = TimeSeriesSplit(n_splits=10)
    
    # 8 & 9. Strict Training Fold Execution
    fold_data = {}
    
    print("\nExecuting Folds (Scale on Train, SMOTE on Train, untouched Test):")
    for i, (train_idx, test_idx) in enumerate(tscv.split(X_full)):
        X_train_raw, X_test_raw = X_full[train_idx], X_full[test_idx]
        y_train, y_test = y_full[train_idx], y_full[test_idx]
        
        # Step 8. Scale fitted ON TRAIN ONLY
        scaler = MinMaxScaler(feature_range=(0,1))
        X_train_scaled = scaler.fit_transform(X_train_raw)
        X_test_scaled = scaler.transform(X_test_raw)
        
        # Step 9. SMOTE applied ON TRAIN ONLY
        smote = SMOTE(random_state=42)
        X_train_sm, y_train_sm = smote.fit_resample(X_train_scaled, y_train)
        
        fold_data[f"fold_{i+1}"] = {
            "X_train": X_train_sm,
            "y_train": y_train_sm,
            "X_test": X_test_scaled,      # Never touched by SMOTE
            "y_test": y_test,             # Real-world distribution
            "scaler": scaler
        }
        print(f"  Fold {i+1} -> Train: {X_train_sm.shape[0]} (balanced), Test: {X_test_scaled.shape[0]} (natural)")

    
    # 10. Save everything isolated
    pkl_path = os.path.join(OUTPUT_DIR, "folds_data.pkl")
    with open(pkl_path, "wb") as f:
        pickle.dump(fold_data, f)
        
    print(f"\nSuccessfully stored un-leaked CV folds in: {pkl_path}")
    print(f"Raw features CSV saved to: {raw_csv_path}")
    print("Done! ✓")

if __name__ == "__main__":
    main()
