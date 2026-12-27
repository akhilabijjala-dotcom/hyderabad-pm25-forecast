import os

import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

from data import ARCHIVE, WEATHER, _get
from features import HORIZON, make_features


def run_experiments(station_csv="station.csv"):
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

    end = min(air.index.max(), pd.Timestamp.today() - pd.Timedelta(days=7))
    weather = _get(
        ARCHIVE,
        hourly=WEATHER,
        start_date=str(air.index.min().date()),
        end_date=str(end.date()),
    )

    features = make_features(weather.join(air))
    target = features["pm2_5"].shift(-HORIZON)
    usable = features["pm2_5"].notna() & target.notna()
    features, target = features.loc[usable], target.loc[usable]

    if len(features) < 300:
        raise ValueError(
            f"Only {len(features)} usable hourly rows; at least 300 are required"
        )

    train_end = int(len(features) * 0.6)
    validation_end = int(len(features) * 0.8)
    cutoff = features.index[train_end] - pd.Timedelta(hours=HORIZON)

    X_train = features.loc[features.index < cutoff]
    y_train = target.loc[X_train.index]
    X_validation = features.iloc[train_end:validation_end]
    y_validation = target.iloc[train_end:validation_end]

    print(
        "baseline: same as now   ",
        mean_absolute_error(y_validation, X_validation["pm2_5"]),
    )
    print(
        "baseline: last 24h mean ",
        mean_absolute_error(
            y_validation,
            X_validation["pm_mean_24"].fillna(X_validation["pm2_5"]),
        ),
    )

    small = {
        "max_leaf_nodes": 7,
        "min_samples_leaf": 100,
        "learning_rate": 0.03,
    }
    experiments = [
        ("current", {}, False),
        ("absolute error loss", {"loss": "absolute_error"}, False),
        ("smaller model", small, False),
        ("predict the change", {"loss": "absolute_error", **small}, True),
    ]

    for name, params, predict_change in experiments:
        if predict_change:
            train_target = y_train - X_train["pm2_5"]
        else:
            train_target = y_train

        model = HistGradientBoostingRegressor(
            random_state=42,
            **params,
        )
        model.fit(X_train, train_target)

        predictions = model.predict(X_validation)
        if predict_change:
            predictions = predictions + X_validation["pm2_5"].to_numpy()

        print(name.ljust(24), mean_absolute_error(y_validation, predictions))


if __name__ == "__main__":
    run_experiments()
