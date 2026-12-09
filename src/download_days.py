import os
import time
from datetime import date
import pandas as pd

from src.openaq_client import get

LIMIT = 1000
TODAY = date.today().isoformat()

def fetch_days(sensor_id,date_from,date_to):
    days = []
    page = 1
    while True:
        time.sleep(1)
        data = get(f"/sensors/{sensor_id}/days", params={"date_from": date_from,"date_to": date_to, "limit": LIMIT,"page": page})
        days.extend(data["results"])
        if len(data["results"]) < LIMIT:
            break
        page += 1
    return days

def to_rows(day,sensor_id):
    summary = day["summary"] or {}
    return {"sensor_id": sensor_id,"date": day["period"]["datetimeFrom"]["local"][:10],"pm25": day["value"],
            "hours": day["coverage"]["observedCount"],"coverage_pct": day["coverage"]["percentComplete"],
            "min": summary.get("min"),"max": summary.get("max"),
            }

if __name__ == "__main__":
    stations = pd.read_csv("data/stations.csv")
    os.makedirs("data/raw", exist_ok=True)
    total = 0
    for _,s in stations.iterrows():
        path = f"data/raw/sensor_{s['sensor_id']}.csv"
        if os.path.exists(path):
            print(f"{s["city"]} {s['sensor_id']}: already downloaded, skipping")
            continue
        days = fetch_days(s['sensor_id'],s['sensor_first'],TODAY)
        if len(days) == 0:
            print(f"{s['city']} {s['sensor_id']}: NO DATA")
            continue
        rows = [to_rows(day,s["sensor_id"]) for day in days]
        pd.DataFrame(rows).to_csv(path, index=False)
        total += len(rows)
        print(f"{s['city']} {s['sensor_id']}: {len(rows)} days ({rows[0]['date']} to {rows[-1]['date']})")
    print(f"Done. {total} new rows saved.")