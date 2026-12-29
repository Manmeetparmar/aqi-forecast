import pandas as pd

from src.clean import clean, load_sensors, load_weather, to_city_days
from src.database import connect, count, load_readings, save
from src.final import NAMES

# Loads the CSVs into the database, then checks them. Running it again adds nothing twice.
TEST_RUN = "2026-12-28T12:54"  # when final.py made the test forecasts

def read_tables():
    stations = pd.read_csv("data/stations.csv")
    wide = pd.read_csv("results/test_forecasts.csv")[["city", "date"] + NAMES]
    long = wide.melt(id_vars=["city", "date"], var_name="model", value_name="pm25")
    return {
        "stations": stations[["sensor_id", "city", "location_id", "name", "provider"]],
        "readings": load_sensors().drop(columns=["city", "location_id", "provider"]),
        "weather": load_weather().dropna(),
        "predictions": long.assign(kind="test", made_at=TEST_RUN),
    }

def city_days(db):
    days = to_city_days(clean(load_readings(db)))
    weather = pd.read_sql("SELECT * FROM weather", db)
    return days.merge(weather, on=["city", "date"])

if __name__ == "__main__":
    tables = read_tables()
    db = connect()
    with db:
        for name, rows in tables.items():
            save(db, name, rows)
    for name, rows in tables.items():
        print(f"{name:<12} {len(rows):>6} rows in the CSVs, {count(db, name):>6} in the database")
        assert count(db,name) >= len(rows), f"{name}: some rows are missing"
    print("\nCity-days, worked out again from the database")
    csv = pd.read_csv("data/processed/city_days.csv")
    days = city_days(db)
    days = days[days["date"] <= csv["date"].max()]
    pd.testing.assert_frame_equal(days[csv.columns], csv)
    print(f"All {len(days)} city-days are the same as in city_days.csv")

    print("\nDay 18 test MAE, worked out again from the database")
    predictions = pd.read_sql("SELECT * FROM predictions WHERE kind = 'test'", db)
    rows = predictions.merge(days[["city", "date", "pm25"]], on=["city", "date"], suffixes=("", "_real"))
    error = (rows["pm25"] - rows["pm25_real"]).abs()
    print(error.groupby(rows["model"]).mean().round(2).to_string())
    db.close()
