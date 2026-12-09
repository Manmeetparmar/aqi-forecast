import json

from src.openaq_client import get

SENSOR_ID = 12234778

data = get(f"/sensors/{SENSOR_ID}/days", params={"date_from": "2026-12-01", "date_to": "2026-12-08"})

with open("data/sample_days.json","w") as f:
    json.dump(data,f,indent=2)

print("meta:",data["meta"])
print("days returned:", len(data["results"]))

first = data["results"][0]
print("keys:",list(first.keys()))
print("date:", first["period"]["datetimeFrom"]["local"])
print("value:", first["value"])
print("coverage:", first["coverage"])