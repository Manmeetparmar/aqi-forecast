import json

import pandas as pd
import requests

URL = "https://archive-api.open-meteo.com/v1/archive"

DAILY = {
    "temperature_2m_mean",
    "relative_humidity_2m_mean",
    "precipitation_sum",
    "wind_speed_10m_mean",
    "wind_speed_10m_max",
    "wind_direction_10m_dominant",
    "shortwave_radiation_sum",
}

params = {
    "latitude": 28.6139,
    "longitude": 77.2090,
    "start_date": "2026-12-01",
    "end_date": "2026-12-09",
    "daily": ",".join(DAILY),
    "timezone": "Asia/Kolkata",
}

response = requests.get(URL,params=params,timeout=60)
print("Status:",response.status_code)
data = response.json()

with open("data/sample_weather.json","w") as f:
    json.dump(data,f,indent=2)

if response.status_code != 200:
    print("error:",data["reason"])
else:
    print("Units:",data["daily_units"])
    print(pd.DataFrame(data["daily"]))