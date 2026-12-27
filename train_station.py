import json
import os

import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

from data import ARCHIVE, WEATHER, _get
from features import HORIZON, make_features


def train_station(station_csv="station.csv"):
    if not os.path.exists(station_csv):
        raise FileNotFoundError(
            f"Station data file not found: {station_csv}. Run download.py first."
        )

    air = pd.read_csv(station_csv, parse_dates=["time"], index_col="time")
    if "pm2_5" not in air.columns:
        raise ValueError("station.csv must contain a 'pm2_5' column")

    air = air[~air.index.duplicated()].sort_index()
    air["pm2_5"] = pd.to_numeric(air["pm2_5"], errors="coerce")
    air["pm2_5"] = air["pm2_5"].where(air["pm2_5"] > 0)
    air = air.asfreq("h")

    if air.empty:
        raise ValueError("station.csv contains no usable PM2.5 records")

    end = min(air.index.max(), pd.Timestamp.today() - pd.Timedelta(days=7))
    weather = _get(
        ARCHIVE,
        hourly=WEATHER,
        start_date=air.index.min().strftime("%Y-%m-%d"),
        end_date=end.strftime("%Y-%m-%d"),
    )

    df = weather.join(air)
    features = make_features(df)
    target = features["pm2_5"].shift(-HORIZON)
    usable = features["pm2_5"].notna() & target.notna()
    features, target = features.loc[usable], target.loc[usable]

    if len(features) < 100:
        raise ValueError(
            f"Only {len(features)} usable hourly rows; at least 100 are required"
        )

    cut = int(len(features) * 0.8)
    cutoff = features.index[cut]
    training_mask = features.index < cutoff - pd.Timedelta(hours=HORIZON)
    X_train = features.loc[training_mask]
    y_train = target.loc[training_mask]
    X_test = features.iloc[cut:]
    y_test = target.iloc[cut:]

    if X_train.empty or X_test.empty:
        raise ValueError("Train/test split produced an empty split")

    model = HistGradientBoostingRegressor(
        loss="absolute_error",
        max_leaf_nodes=7,
        min_samples_leaf=100,
        learning_rate=0.03,
        random_state=42,
    )
    change_target = y_train - X_train["pm2_5"]
    model.fit(X_train, change_target)

    predicted_change = model.predict(X_test)
    predictions = X_test["pm2_5"].to_numpy() + predicted_change

    scores = {
        "model_mae": round(mean_absolute_error(y_test, predictions), 2),
        "baseline_mae": round(
            mean_absolute_error(y_test, X_test["pm2_5"]), 2
        ),
        "test_from": str(cutoff.date()),
    }
    print(scores)
    joblib.dump(model, "station_model.joblib")
    with open("station_metrics.json", "w", encoding="utf-8") as metrics_file:
        json.dump(scores, metrics_file, indent=2)

    return model, scores


if __name__ == "__main__":
    train_station()