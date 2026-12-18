import pandas as pd

from src.download_weather import fetch_weather, END
from src.find_stations import CITIES

if __name__ == "__main__":
    lat, lon = CITIES["Delhi"]
    era5 = fetch_weather(lat, lon, "2016-01-01", END, model="era5")
    saved = pd.read_csv("data/raw/weather/Delhi.csv")
    both = saved.merge(era5, on="date", suffixes=("_default", "_era5"))
    both = both[both["date"] < "2026-01-01"]
    year = both["date"].str[:4].rename("year")
    columns = {
        "wind_speed_10m_mean_default": "wind default",
        "wind_speed_10m_mean_era5": "wind ERA5",
        "temperature_2m_mean_default": "temp default",
        "temperature_2m_mean_era5": "temp ERA5",
    }
    table = both.groupby(year)[list(columns)].mean().rename(columns=columns)
    print("Delhi, yearly means (wind in km/h, temp in °C)")
    print(table.round(1))
