import json, joblib, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from data import history
from features import make_features, HORIZON

def train(df):
    X = make_features(df)
    y = X.pm2_5.shift(-HORIZON)
    keep = X.notna().all(axis=1) & y.notna()
    X, y = X[keep], y[keep]
    cut = int(len(X) * 0.8)  # split by time, never shuffle
    end = cut - HORIZON      # gap so training targets don't leak into test
    model = HistGradientBoostingRegressor(learning_rate=0.05, max_iter=300, random_state=42)
    model.fit(X[:end], y[:end])
    scores = {
        "model_mae": round(mean_absolute_error(y[cut:], model.predict(X[cut:])), 2),
        "baseline_mae": round(mean_absolute_error(y[cut:], X.pm2_5[cut:]), 2),
        "test_from": str(X.index[cut].date()),
    }
    return model, scores

if __name__ == "__main__":
    end = pd.Timestamp.today() - pd.Timedelta(days=7)
    model, scores = train(history("2023-01-01", end.strftime("%Y-%m-%d")))
    joblib.dump(model, "model.joblib")
    json.dump(scores, open("metrics.json", "w"), indent=2)
    print(scores)
