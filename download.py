import os
import time

import pandas as pd
import requests

URL = "https://api.openaq.org/v3/sensors/12235583/hours"
LIMIT = 1000


def download_station_data():
    api_key = os.getenv("OPENAQ_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENAQ_API_KEY is not set. Export it before running this script."
        )

    headers = {"X-API-Key": api_key}
    rows = []
    page = 1

    while True:
        response = requests.get(
            URL,
            headers=headers,
            timeout=60,
            params={
                "datetime_from": "2023-01-01T00:00:00Z",
                "limit": LIMIT,
                "page": page,
            },
        )
        response.raise_for_status()
        results = response.json().get("results", [])
        rows.extend(
            (item["period"]["datetimeFrom"]["utc"], item["value"])
            for item in results
        )
        print("page", page, "rows", len(rows))

        if len(results) < LIMIT:
            break
        page += 1
        time.sleep(1.5)

    df = pd.DataFrame(rows, columns=["time", "pm2_5"])
    if df.empty:
        raise RuntimeError("The OpenAQ API returned no hourly PM2.5 records.")

    df["time"] = (
        pd.to_datetime(df["time"], utc=True)
        .dt.tz_convert("Asia/Kolkata")
        .dt.tz_localize(None)
        .dt.floor("h")
    )
    df = df.drop_duplicates("time").sort_values("time")
    df.to_csv("station.csv", index=False)

    print(df.pm2_5.describe())
    print(df.set_index("time").pm2_5.resample("MS").count().to_string())
    return df


if __name__ == "__main__":
    download_station_data()
