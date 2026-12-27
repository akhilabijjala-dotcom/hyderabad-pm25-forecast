import numpy as np, pandas as pd

HORIZON = 24  # hours ahead

def make_features(df):
    df = df.asfreq("h")  # keeps lags correct if hours are missing
    X = df.copy()
    for lag in (1, 3, 24, 48, 168):
        X[f"pm_lag_{lag}"] = df.pm2_5.shift(lag)
    for w in (6, 24):
        X[f"pm_mean_{w}"] = df.pm2_5.rolling(w).mean()
    target_time = df.index + pd.Timedelta(hours=HORIZON)
    X["hour_sin"] = np.sin(2 * np.pi * target_time.hour / 24)
    X["hour_cos"] = np.cos(2 * np.pi * target_time.hour / 24)
    X["month"] = target_time.month
    return X
