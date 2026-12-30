import time
from datetime import date, timedelta, datetime
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from src.database import connect, count, save
from src.download_days import fetch_days, to_rows
from src.download_weather import MODEL, fetch_weather
from src.find_stations import CITIES

# Run once a day. It fills every day since the last run, so a missed morning repairs itself.
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
FORECAST_MODEL = "ecmwf_ifs025"  # the same centre and the same grid size as ERA5
OVERLAP = 2      # fetch the last days again, in case they were saved before they were complete
QUIET_DAYS = 30  # a sensor with nothing new for this long counts as switched off
TABLES = ["readings", "weather", "forecasts"]

def add_days(day, n):
    return (date.fromisoformat(day) + timedelta(days=n)).isoformat()

def active_sensors(db):
    newest = db.execute("SELECT MAX(date) FROM readings").fetchone()[0]
    return db.execute("""
        SELECT stations.city, readings.sensor_id, MAX(readings.date)
        FROM readings
        JOIN stations ON readings.sensor_id = stations.sensor_id
        GROUP BY readings.sensor_id
        HAVING MAX(readings.date) >= ?
        ORDER BY stations.city, readings.sensor_id
    """, (add_days(newest, -QUIET_DAYS),)).fetchall()

def get_readings(sensor_id, start, end):
    return pd.DataFrame([to_rows(day, sensor_id) for day in fetch_days(sensor_id, start, end)])

def get_weather(city, start, end):
    time.sleep(1)
    lat, lon = CITIES[city]
    return fetch_weather(lat, lon, start, end, model=MODEL).dropna().assign(city=city)

def get_forecast(city, today):
    time.sleep(1)
    lat, lon = CITIES[city]
    table = fetch_weather(lat, lon, today, add_days(today,1), model=FORECAST_MODEL, url=FORECAST_URL)
    return table.assign(city=city, made_on=today)

def make_jobs(db, today):
    yesterday = add_days(today, -1)
    jobs = []
    for city, sensor_id, last in active_sensors(db):
        jobs.append(("readings", f"{city} {sensor_id}", get_readings, (sensor_id, add_days(last, -OVERLAP), yesterday)))
    for city, last in db.execute("SELECT city, MAX(date) FROM weather GROUP BY city").fetchall():
        jobs.append(("weather", city, get_weather, (city, add_days(last, -OVERLAP), yesterday)))
    for city in CITIES:
        jobs.append(("forecasts", city, get_forecast, (city, today)))
    return jobs

def run_jobs(db, jobs):
    failed = []
    for job in jobs:
        table, name, fetch, args = job
        try:
            rows = fetch(*args)
        except requests.RequestException as error:
            print(f"{table} {name}: FAILED ({error})")
            failed.append(job)
            continue
        if len(rows) > 0:
            with db:
                save(db, table, rows)
        print(f"{table} {name}: {len(rows)} days")
    return failed

if __name__ == "__main__":
    today = datetime.now(ZoneInfo("Asia/Kolkata")).date().isoformat()
    db = connect()
    before = {table: count(db, table) for table in TABLES}
    failed = run_jobs(db, make_jobs(db, today))
    if failed:
        print(f"\n{len(failed)} failed. Trying only those again in a minute.")
        time.sleep(60)
        failed = run_jobs(db, failed)

    print(f"\nDaily update, {today}")
    for table in TABLES:
        newest = db.execute(f"SELECT MAX(date) FROM {table}").fetchone()[0]
        print(f"{table:<10} {before[table]:>6} rows before, {count(db, table):>6} now, newest day {newest}")
    db.close()
    if failed:
        raise SystemExit(f"{len(failed)} downloads failed twice")
