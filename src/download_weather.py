import os
import time
from datetime import date, timedelta

import pandas as pd
import requests

from src.find_stations import CITIES

URL = "https://archive-api.open-meteo.com/v1/archive"
END = (date.today() - timedelta(days=1)).isoformat()
MODEL = "era5"
FOLDER = "data/raw/weather_era5"

DAILY = {
    "temperature_2m_mean",
    "relative_humidity_2m_mean",
    "precipitation_sum",
    "wind_speed_10m_mean",
    "wind_speed_10m_max",
    "wind_direction_10m_dominant",
    "shortwave_radiation_sum",
}

def fetch_weather(lat,lon,start,end,model=None, url=URL):
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start,
        "end_date": end,
        "daily": ",".join(DAILY),
        "timezone": "Asia/Kolkata",
    }
    if model:
        params["models"] = model
    response = requests.get(url, params=params,timeout=120)
    if response.status_code != 200:
        print("Open-Meteo said:",response.text)
        response.raise_for_status()
    table = pd.DataFrame(response.json()["daily"])
    return table.rename(columns={"time":"date"})

if __name__ == "__main__" :
    stations = pd.read_csv("data/stations.csv")
    starts = stations.groupby("city")["sensor_first"].min()
    os.makedirs(FOLDER,exist_ok=True)
    for city, (lat,lon) in CITIES.items():
        path = f"{FOLDER}/{city}.csv"
        if os.path.exists(path):
            print(f"{city}: already downloded, skipping")
            continue
        table = fetch_weather(lat,lon,starts[city],END,model=MODEL)
        table.to_csv(path,index=False)
        missing = table.isna().sum().sum()
        print(f"{city}: {len(table)} days ({table["date"].iloc[0]}) to ({table['date'].iloc[-1]}), {missing} missing values")
        time.sleep(60)
