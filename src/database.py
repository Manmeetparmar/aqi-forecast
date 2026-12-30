import sqlite3

import pandas as pd
# The project's database: one file with five tables.
# Dates are text like 2026-12-29, so sorting them as text also sorts them by time.
PATH = "data/aqi.db"

WEATHER_COLUMNS = """
    temperature_2m_mean REAL NOT NULL,
    relative_humidity_2m_mean REAL NOT NULL,
    precipitation_sum REAL NOT NULL,
    wind_speed_10m_mean REAL NOT NULL,
    wind_speed_10m_max REAL NOT NULL,
    wind_direction_10m_dominant REAL NOT NULL,
    shortwave_radiation_sum REAL NOT NULL,
"""

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS stations (
    sensor_id INTEGER PRIMARY KEY,
    city TEXT NOT NULL,
    location_id INTEGER NOT NULL,
    name TEXT NOT NULL,
    provider TEXT NOT NULL
) STRICT;

CREATE TABLE IF NOT EXISTS readings (
    sensor_id INTEGER NOT NULL REFERENCES stations (sensor_id),
    date TEXT NOT NULL,
    pm25 REAL,
    hours INTEGER NOT NULL,
    coverage_pct REAL NOT NULL,
    min REAL,
    max REAL,
    PRIMARY KEY (sensor_id, date)
) STRICT;

CREATE TABLE IF NOT EXISTS weather (
    city TEXT NOT NULL,
    date TEXT NOT NULL,
    {WEATHER_COLUMNS}
    PRIMARY KEY (city, date)
) STRICT;

CREATE TABLE IF NOT EXISTS forecasts (
    city TEXT NOT NULL,
    date TEXT NOT NULL,
    made_on TEXT NOT NULL,
    {WEATHER_COLUMNS}
    PRIMARY KEY (city, date, made_on)
) STRICT;

CREATE TABLE IF NOT EXISTS predictions (
    city TEXT NOT NULL,
    date TEXT NOT NULL,
    model TEXT NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('test', 'live')),
    made_at TEXT NOT NULL,
    pm25 REAL NOT NULL,
    PRIMARY KEY (city, date, model, kind)
) STRICT;
"""

# A saved forecast or prediction never changes. In the other tables, a newer value replaces the old one.
NEVER_CHANGE = ["forecasts", "predictions"]

def connect(path=PATH):
    db = sqlite3.connect(path)
    db.execute("PRAGMA foreign_keys = ON")
    db.executescript(SCHEMA)
    return db

def save(db, table, rows):
    names = ", ".join(rows.columns)
    marks = ", ".join(["?"] * len(rows.columns))
    if table in NEVER_CHANGE:
        sql = f"INSERT INTO {table} ({names}) VALUES ({marks}) ON CONFLICT DO NOTHING"
    else:
        sql = f"INSERT OR REPLACE INTO {table} ({names}) VALUES ({marks})"
    values = rows.astype(object).where(rows.notna(), None)
    db.executemany(sql, values.values.tolist())

def count(db, table):
    return db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]

def load_readings(db):
    return pd.read_sql("""SELECT readings.*, stations.city, stations.location_id, stations.provider FROM readings
    JOIN stations ON readings.sensor_id = stations.sensor_id""",db)
