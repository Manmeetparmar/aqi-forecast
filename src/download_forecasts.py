import os
import time

from src.daily_update import FORECAST_MODEL
from src.download_weather import END, fetch_weather
from src.find_stations import CITIES

# Old weather forecasts, to measure how they differ from ERA5, the weather the models learned from.
# ECMWF changed its model on 12 November 2024 and the wind dropped the same day, so earlier days are left out.
URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
START = "2024-11-13"
FOLDER = "data/raw/weather_forecasts"

if __name__ == "__main__":
    os.makedirs(FOLDER, exist_ok=True)
    for city, (lat, lon) in CITIES.items():
        path = f"{FOLDER}/{city}.csv"
        if os.path.exists(path):
            print(f"{city}: already downloaded, skipping")
            continue
        table = fetch_weather(lat, lon, START, END, model=FORECAST_MODEL, url=URL)
        table.to_csv(path, index=False)
        missing = table.isna().sum().sum()
        print(f"{city}: {len(table)} days ({table['date'].iloc[0]} to {table['date'].iloc[-1]}), {missing} missing values")
        time.sleep(10)
