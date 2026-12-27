import pandas as pd, requests

LAT, LON = 17.385, 78.4867  # Hyderabad
AIR = "https://air-quality-api.open-meteo.com/v1/air-quality"
ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
LIVE = "https://api.open-meteo.com/v1/forecast"
WEATHER = "temperature_2m,relative_humidity_2m,wind_speed_10m,precipitation"

def _get(url, **params):
    params.update(latitude=LAT, longitude=LON, timezone="Asia/Kolkata")
    r = requests.get(url, params=params, timeout=60)
    r.raise_for_status()
    df = pd.DataFrame(r.json()["hourly"])
    df["time"] = pd.to_datetime(df["time"])
    return df.set_index("time")

def history(start, end):
    air = _get(AIR, hourly="pm2_5", start_date=start, end_date=end)
    wx = _get(ARCHIVE, hourly=WEATHER, start_date=start, end_date=end)
    return air.join(wx)

def recent():
    air = _get(AIR, hourly="pm2_5", past_days=10, forecast_days=1)
    wx = _get(LIVE, hourly=WEATHER, past_days=10, forecast_days=1)
    now = pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None)
    return air.join(wx).loc[:now]
