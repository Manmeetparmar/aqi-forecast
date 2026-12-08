import time
from datetime import date,timedelta
import pandas as pd

from src.openaq_client import get

RECENT = (date.today() - timedelta(days=7)).isoformat()
STATIONS_PER_CITY = 5

CITIES = {
    "Delhi": (28.6139, 77.2090),
    "Mumbai": (19.0760, 72.8777),
    "Kolkata": (22.5726, 88.3639),
    "Chennai": (13.0827, 80.2707),
    "Bengaluru": (12.9716, 77.5946),
    "Hyderabad": (17.3850, 78.4867),
    "Ahmedabad": (23.0225, 72.5714),
    "Lucknow": (26.8467, 80.9462),
    "Patna": (25.5941, 85.1376),
    "Jodhpur": (26.2389, 73.0243),
    "Bathinda": (30.2110, 74.9455),
}

def date_only(dt):
    if dt is None:
        return None
    return dt['local'][:10]

def all_locations_near(lat,lon):
    locations = []
    page = 1
    while True:
        data = get("/locations", params={"coordinates": f"{lat},{lon}", "radius": 25000, "monitor": "true","limit": 100, "page": page})
        locations.extend(data["results"])
        if len(data["results"]) < 100:
            break
        page += 1
    return locations

def sensor_dates(sensor_id):
    time.sleep(1)
    sensor = get(f"/sensors/{sensor_id}")["results"][0]
    return date_only(sensor["datetimeFirst"]), date_only(sensor["datetimeLast"])

def stations_near(lat,lon):
    active = []
    for loc in all_locations_near(lat,lon):
        last = date_only(loc["datetimeLast"])
        if last is not None and last >= RECENT:
            active.append(loc)
    active.sort(key=lambda loc: loc["distance"])

    stations = []
    for loc in active[:STATIONS_PER_CITY]:
        for sensor in loc["sensors"]:
            if sensor["parameter"]["name"] == "pm25":
                first,last = sensor_dates(sensor["id"])
                stations.append({
                    "location_id": loc["id"],
                    "name": loc["name"],
                    "provider": loc["provider"]["name"],
                    "distance_km": round(loc["distance"]/1000, 1),
                    "sensor_id": sensor["id"],
                    "sensor_first": first,
                    "sensor_last": last,
                })
    return stations

if __name__ == "__main__":
    rows = []
    for city,(lat,lon) in CITIES.items():
        found = stations_near(lat,lon)
        for s in found:
            s["city"] = city
        rows.extend(found)
        print(f"{city}: {len(found)} PM2.5 sensors")
    table = pd.DataFrame(rows)
    table = table[["city","location_id","name","provider","distance_km","sensor_id","sensor_first","sensor_last"]]
    table.to_csv("data/stations.csv", index=False)
    print(f"Saved {len(table)} rows to data/stations.csv")