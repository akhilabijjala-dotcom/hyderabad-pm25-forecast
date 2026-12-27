import os

import requests

api_key = os.getenv("OPENAQ_API_KEY")
if not api_key:
    raise SystemExit("OPENAQ_API_KEY is not set. Export it before running this script.")

r = requests.get(
    "https://api.openaq.org/v3/locations",
    headers={"X-API-Key": api_key},
    params={"coordinates": "17.385,78.4867", "radius": 25000,
            "parameters_id": 2, "limit": 100},  # 2 = PM2.5
    timeout=60,
)
r.raise_for_status()

for loc in r.json()["results"]:
    first = (loc.get("datetimeFirst") or {}).get("utc", "?")[:10]
    last = (loc.get("datetimeLast") or {}).get("utc", "?")[:10]
    ids = [s["id"] for s in loc["sensors"] if s["parameter"]["name"] == "pm25"]
    print(loc["id"], ids, first, "to", last, "|", loc["name"])