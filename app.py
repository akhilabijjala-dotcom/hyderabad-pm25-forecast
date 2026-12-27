import json
import os

import joblib
import numpy as np
import pandas as pd
import requests
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

from data import LIVE, WEATHER, _get
from features import HORIZON, make_features

URL = "https://api.openaq.org/v3/sensors/12235583/hours"
app = FastAPI(title="Hyderabad PM2.5 Forecast (Zoo Park)")


def load_model():
    model_path = "station_model.joblib"
    if not os.path.exists(model_path):
        raise HTTPException(
            503,
            "Station model is not available. Run train_station.py first.",
        )
    return joblib.load(model_path)


model = load_model()


def recent_station():
    api_key = os.getenv("OPENAQ_API_KEY")
    results = []

    if api_key:
        start = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=10)
        try:
            response = requests.get(
                URL,
                timeout=60,
                headers={"X-API-Key": api_key},
                params={
                    "datetime_from": start.strftime("%Y-%m-%dT%H:00:00Z"),
                    "limit": 1000,
                },
            )
            response.raise_for_status()
            results = response.json().get("results", [])
        except requests.RequestException as error:
            print(f"OpenAQ request failed; using cached station data: {error}")

    if not results:
        station_csv = "station.csv"
        if not os.path.exists(station_csv):
            raise RuntimeError("OpenAQ returned no readings and station.csv is missing")

        cached = pd.read_csv(station_csv, parse_dates=["time"], index_col="time")
        if "pm2_5" not in cached.columns or cached.empty:
            raise RuntimeError("Cached station.csv contains no PM2.5 readings")

        station = pd.to_numeric(cached["pm2_5"], errors="coerce")
        station = station[~station.index.duplicated()].sort_index()
    else:
        station = pd.Series(
            {
                item["period"]["datetimeFrom"]["utc"]: item["value"]
                for item in results
                if item.get("period") and item.get("period").get("datetimeFrom")
            },
            dtype=float,
        )
        station.index = (
            pd.to_datetime(station.index, utc=True)
            .tz_convert("Asia/Kolkata")
            .tz_localize(None)
            .floor("h")
        )

    if station.empty:
        raise RuntimeError("OpenAQ response contained no valid station readings")

    station = station[~station.index.duplicated()].sort_index()
    station = station.where(station > 0, np.nan).rename("pm2_5")
    return station


@app.get("/forecast")
def forecast():
    try:
        air = recent_station()
        weather = _get(
            LIVE,
            hourly=WEATHER,
            past_days=10,
            forecast_days=1,
        )
        features = make_features(weather.join(air))
        valid_features = features.loc[features["pm2_5"].notna()]
        if valid_features.empty:
            raise RuntimeError("No recent valid PM2.5 readings")

        row = valid_features.iloc[[-1]]
        now = float(row["pm2_5"].iloc[0])
        predicted_change = float(model.predict(row)[0])
    except HTTPException:
        raise
    except Exception as error:
        print(f"Forecast error: {error}")
        raise HTTPException(
            status_code=503,
            detail="Could not get recent data",
        ) from error

    return {
        "based_on": str(row.index[0]),
        "forecast_for": str(row.index[0] + pd.Timedelta(hours=HORIZON)),
        "pm2_5_now": now,
        "pm2_5_predicted": round(now + predicted_change, 1),
    }


@app.get("/metrics")
def metrics():
    metrics_path = "station_metrics.json"
    if not os.path.exists(metrics_path):
        raise HTTPException(503, "Station metrics are not available")
    with open(metrics_path, "r", encoding="utf-8") as metrics_file:
        return json.load(metrics_file)

@app.get("/history")
def history():
    try:
        station = recent_station().dropna().tail(48)
    except Exception as error:
        raise HTTPException(
            status_code=503,
            detail="Could not get station history",
        ) from error
    return {"values": station.tolist()}

PAGE = """<!doctype html>
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Zoo Park PM2.5 Forecast</title>
<style>
body{font-family:sans-serif;max-width:600px;margin:auto;padding:20px}
b{font-size:2.5rem} svg{width:100%;border:1px solid #ccc}
</style>
<h1>PM2.5 at Zoo Park, Hyderabad</h1>
<p>Latest reading (&micro;g/m&sup3;)<br><b id="now">...</b> <span id="t1"></span></p>
<p>24 hours later (forecast)<br><b id="next">...</b> <span id="t2"></span></p>
<h3>Last 48 available readings</h3>
<svg viewBox="0 0 300 100"><polyline id="line" fill="none" stroke="teal" stroke-width="2"/></svg>
<p id="range"></p>
<p><a href="/docs">API docs</a></p>
<script>
const $ = id => document.getElementById(id);
const get = url => fetch(url).then(r => { if (!r.ok) throw 0; return r.json(); });
get("/forecast").then(d => {
  $("now").textContent = d.pm2_5_now; $("t1").textContent = d.based_on;
  $("next").textContent = d.pm2_5_predicted; $("t2").textContent = d.forecast_for;
}).catch(() => $("now").textContent = "Unavailable");
get("/history").then(d => {
  const v = d.values, lo = Math.min(...v), hi = Math.max(...v);
  $("line").setAttribute("points", v.map((y, i) =>
    (i * 300 / (v.length - 1)) + "," + (95 - (y - lo) * 90 / (hi - lo || 1))).join(" "));
  $("range").textContent = "Lowest " + lo + ", highest " + hi;
});
</script>
"""

@app.get("/", response_class=HTMLResponse)
def home():
    return PAGE
