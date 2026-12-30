import pandas as pd
import pytest
import requests

from src import daily_update
from src.daily_update import make_jobs, run_jobs
from src.database import WEATHER_COLUMNS, connect, save

TODAY = "2026-12-30"
WEATHER = [line.split()[0] for line in WEATHER_COLUMNS.strip().splitlines()]

def fake_days(sensor_id, start, end):
    return [{
        "value": 50.0,
        "period": {"datetimeFrom": {"local": f"{day.date()}T00:00:00+05:30"}},
        "coverage": {"observedCount": 24, "percentComplete": 100.0},
        "summary": {"min": 10.0, "max": 90.0},
    } for day in pd.date_range(start, end)]

def fake_weather(value):
    def fetch(lat, lon, start, end, model=None, url=None):
        table = pd.DataFrame({"date": pd.date_range(start, end).strftime("%Y-%m-%d")})
        table[WEATHER] = value
        if model == "era5":
            table.loc[table["date"] > "2026-12-24", WEATHER] = None
        return table
    return fetch

def dates(db, sensor_id):
    rows = db.execute("SELECT date FROM readings WHERE sensor_id = ? ORDER BY date", (sensor_id,))
    return [row[0] for row in rows]

@pytest.fixture
def db(monkeypatch):
    monkeypatch.setattr(daily_update, "fetch_days", fake_days)
    monkeypatch.setattr(daily_update, "fetch_weather", fake_weather(1.0))
    monkeypatch.setattr(daily_update.time, "sleep", lambda seconds: None)
    db = connect(":memory:")
    save(db, "stations", pd.DataFrame({"sensor_id": [1, 2, 3], "city": "Delhi", "location_id": [10, 20, 30], "name": "x", "provider": "CPCB"}))
    save(db, "readings", pd.DataFrame({"sensor_id": [1, 2, 3], "date": ["2026-12-26", "2026-12-26", "2022-10-31"], "pm25": 40.0, "hours": 9, "coverage_pct": 38.0}))
    save(db, "weather", pd.DataFrame([{"city": "Delhi", "date": "2026-12-20", **dict.fromkeys(WEATHER, 0.5)}]))
    db.commit()
    yield db
    db.close()

def test_fills_the_missing_days_of_sensors_that_still_report(db):
    assert run_jobs(db, make_jobs(db, TODAY)) == []
    assert dates(db, 1) == ["2026-12-24", "2026-12-25", "2026-12-26", "2026-12-27", "2026-12-28", "2026-12-29"]
    assert dates(db, 3) == ["2022-10-31"]
    assert db.execute("SELECT hours FROM readings WHERE sensor_id = 1 AND date = '2026-12-26'").fetchone() == (24,)

def test_running_it_twice_changes_nothing(db):
    run_jobs(db, make_jobs(db, TODAY))
    first = sorted(db.iterdump())
    run_jobs(db, make_jobs(db, TODAY))
    assert sorted(db.iterdump()) == first

def test_one_failed_download_does_not_stop_the_others(db, monkeypatch):
    def broken(sensor_id, start, end):
        if sensor_id == 1:
            raise requests.ConnectionError("no answer")
        return fake_days(sensor_id, start, end)
    monkeypatch.setattr(daily_update, "fetch_days", broken)
    failed = run_jobs(db, make_jobs(db, TODAY))
    assert [name for table, name, fetch, args in failed] == ["Delhi 1"]
    assert dates(db, 1) == ["2026-12-26"]
    assert dates(db, 2)[-1] == "2026-12-29"
    monkeypatch.setattr(daily_update, "fetch_days", fake_days)
    assert run_jobs(db, failed) == []
    assert dates(db, 1)[-1] == "2026-12-29"

def test_era5_days_that_are_still_blank_are_left_out(db):
    run_jobs(db, make_jobs(db, TODAY))
    assert db.execute("SELECT MAX(date) FROM weather").fetchone() == ("2026-12-24",)

def test_a_later_run_corrects_the_weather_but_keeps_the_forecast(db, monkeypatch):
    run_jobs(db, make_jobs(db, TODAY))
    monkeypatch.setattr(daily_update, "fetch_weather", fake_weather(2.0))
    run_jobs(db, make_jobs(db, TODAY))
    assert db.execute("SELECT temperature_2m_mean FROM weather WHERE date = '2026-12-24'").fetchone() == (2.0,)
    assert db.execute("SELECT date, made_on, temperature_2m_mean FROM forecasts WHERE city = 'Delhi'").fetchall() == [
        ("2026-12-30", TODAY, 1.0), ("2026-12-31", TODAY, 1.0)]
