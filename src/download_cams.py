import os
import time
from datetime import date, timedelta

import pandas as pd
import requests

from src.find_stations import CITIES

URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
START = "2022-08-01"
END = (date.today() - timedelta(days=1)).isoformat()

def fetch_cams(lat, lon, start, end):
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start,
        "end_date": end,
        "hourly": "pm2_5",
        "domains": "cams_global",
        "timezone": "Asia/Kolkata",
    }
    response = requests.get(URL, params=params, timeout=120)
    if response.status_code != 200:
        print("Open-Meteo said:", response.text)
        response.raise_for_status()
    return pd.DataFrame(response.json()["hourly"])

if __name__ == "__main__":
    os.makedirs("data/raw/cams", exist_ok=True)
    for city, (lat, lon) in CITIES.items():
        path = f"data/raw/cams/{city}.csv"
        if os.path.exists(path):
            print(f"{city}: already downloaded, skipping")
            continue
        hours = fetch_cams(lat, lon, START, END)
        hours.to_csv(path, index=False)
        known = hours.dropna(subset=["pm2_5"])
        print(f"{city}: {len(hours)} hours, {len(known)} with a value, from {known['time'].iloc[0]} to {known['time'].iloc[-1]}")
        time.sleep(20)  # avoid rate limiting
