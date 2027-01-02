from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd

from src.clean import clean, to_city_days
from src.daily_update import add_days
from src.database import connect, load_readings, save
from src.features import FEATURES, add_features
from src.find_stations import CITIES
from src.metrics import category
from src.train import AHEAD, load_model
from src.weather_offsets import PATH, correct

# Run after daily_update. Forecasts today's and tomorrow's PM2.5 for every city and saves them.
# Each forecast is made twice, with the weather forecast as it is and corrected (_fixed), to compare them later.
NEEDED = ["lag_1", "lag_2", "lag_3"]  # with none of the last 3 days known, there is no forecast

def make_rows(pm25, weather, day, ahead):
    days = pd.concat([pm25, weather])
    days["date"] = pd.to_datetime(days["date"])
    table = add_features(days, ahead)
    return table[table["date"] == day].dropna(subset=NEEDED, how="all")

def predict(db, today, models, offsets):
    pm25 = to_city_days(clean(load_readings(db)))[["city", "date", "pm25"]]
    pm25 = pm25[pm25["date"] < today]
    parts = []
    for name, ahead in AHEAD.items():
        day = add_days(today, ahead - 1)
        weather = pd.read_sql("SELECT * FROM forecasts WHERE made_on = ? AND date = ?", db, params=(today, day))
        if len(weather) == 0:
            raise SystemExit(f"No weather forecast for {day} made on {today}. Run src.daily_update first.")
        for ending, table in {"": weather, "_fixed": correct(weather, offsets)}.items():
            rows = make_rows(pm25, table, day, ahead)
            if len(rows) == 0:
                raise SystemExit(f"No city has a reading from the 3 days before {today}.")
            parts.append(pd.DataFrame({
                "city": rows["city"],
                "date": day,
                "model": f"boosting_{name}{ending}",
                "pm25": models[name].predict(rows[FEATURES], validate_features=True),
            }))
    return pd.concat(parts)

if __name__ == "__main__":
    now = datetime.now(ZoneInfo("Asia/Kolkata"))
    today = now.date().isoformat()
    models = {name: load_model(name) for name in AHEAD}
    offsets = pd.read_csv(PATH, index_col="city")
    db = connect()
    rows = predict(db, today, models, offsets)
    with db:
        save(db, "predictions", rows.assign(kind="live", made_at=now.strftime("%Y-%m-%dT%H:%M")))

    for name, ahead in AHEAD.items():
        day = add_days(today, ahead - 1)
        saved = pd.read_sql("""
            SELECT city, pm25, made_at FROM predictions
            WHERE date = ? AND model = ? AND kind = 'live' ORDER BY pm25 DESC
        """, db, params=(day, f"boosting_{name}_fixed"))
        saved["category"] = category(saved["pm25"])
        print(f"\nPM2.5 forecast for {name}, {day}")
        print(saved.round(1).to_string(index=False))
        missing = sorted(set(CITIES) - set(saved["city"]))
        if missing:
            print("No forecast for:", ", ".join(missing))
    db.close()
