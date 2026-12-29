import sqlite3

import pandas as pd
import pytest

from src.database import connect, count, load_readings, save

STATION = {"sensor_id": 1, "city": "Delhi", "location_id": 10, "name": "ITO", "provider": "CPCB"}
READING = {"sensor_id": 1, "date": "2026-01-01", "pm25": 80.0, "hours": 20, "coverage_pct": 83.0, "min": 40.0, "max": 120.0}
PREDICTION = {"city": "Delhi", "date": "2026-01-02", "model": "boosting", "kind": "live", "made_at": "2026-01-01T20:00", "pm25": 90.0}

def one_row(row, **changes):
    return pd.DataFrame([{**row, **changes}])

@pytest.fixture
def db():
    db = connect(":memory:")
    save(db, "stations", one_row(STATION))
    db.commit()
    yield db
    db.close()

def test_same_reading_twice_is_one_row_with_the_newer_value(db):
    save(db, "readings", one_row(READING))
    save(db, "readings", one_row(READING, pm25=85.0, hours=24))
    assert count(db, "readings") == 1
    assert db.execute("SELECT pm25, hours FROM readings").fetchone() == (85.0, 24)

def test_a_saved_prediction_never_changes(db):
    save(db, "predictions", one_row(PREDICTION))
    save(db, "predictions", one_row(PREDICTION, pm25=50.0))
    assert db.execute("SELECT pm25 FROM predictions").fetchall() == [(90.0,)]

@pytest.mark.parametrize("table, bad", [
    ("readings", one_row(READING, sensor_id=2)),
    ("readings", one_row(READING, pm25="high")),
    ("predictions", one_row(PREDICTION, pm25=None)),
    ("predictions", one_row(PREDICTION, kind="guess")),
])
def test_bad_rows_are_refused(db, table, bad):
    with pytest.raises(sqlite3.IntegrityError):
        save(db, table, bad)

def test_a_crash_halfway_saves_nothing(db):
    with pytest.raises(ZeroDivisionError):
        with db:
            save(db, "readings", one_row(READING))
            1 / 0
    assert count(db, "readings") == 0

def test_load_readings_adds_the_city_and_keeps_blanks(db):
    save(db, "readings", one_row(READING, pm25=None))
    rows = load_readings(db)
    assert rows["city"].tolist() == ["Delhi"]
    assert rows["pm25"].isna().all()
