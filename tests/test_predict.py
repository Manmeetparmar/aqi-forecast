import pandas as pd
import pytest
from lightgbm.basic import LightGBMError

from src.boosting import fit_boosting
from src.database import WEATHER_COLUMNS, connect, save
from src.features import FEATURES
from src.predict import make_rows, predict
from src.train import AHEAD, load_model, make_table, save_model

TODAY = "2026-12-30"
WEATHER = [line.split()[0] for line in WEATHER_COLUMNS.strip().splitlines()]

class LastValue:
    def predict(self, rows, validate_features):
        return rows["lag_1"].fillna(rows["lag_2"])

MODELS = {name: LastValue() for name in AHEAD}
OFFSETS = pd.DataFrame({"wind_speed_10m_mean": 0.5}, index=["Delhi", "Mumbai", "Patna"])

def add_readings(db, sensor_id, values, last):
    dates = pd.date_range(end=last, periods=len(values)).strftime("%Y-%m-%d")
    save(db, "readings", pd.DataFrame({
        "sensor_id": sensor_id, "date": dates, "pm25": values, "hours": 24, "coverage_pct": 100.0, "min": 5.0, "max": 200.0,
    }))

@pytest.fixture
def db():
    db = connect(":memory:")
    cities = ["Delhi", "Mumbai", "Patna"]
    save(db, "stations", pd.DataFrame({"sensor_id": [1, 2, 3], "city": cities, "location_id": [10, 20, 30], "name": "x", "provider": "CPCB"}))
    add_readings(db, 1, [50.0, 60.0, 70.0, 80.0], last="2026-12-29")
    add_readings(db, 2, [20.0, 30.0], last="2026-12-28")  # yesterday is missing
    add_readings(db, 3, [90.0, 90.0], last="2026-12-26")  # nothing in the last 3 days
    for day in [TODAY, "2026-12-31"]:
        save(db, "forecasts", pd.DataFrame({"city": cities, "date": day, "made_on": TODAY, **dict.fromkeys(WEATHER, 1.0)}))
    yield db
    db.close()

def test_every_city_with_recent_readings_gets_both_days(db):
    rows = predict(db, TODAY, MODELS, OFFSETS)
    assert rows.values.tolist() == [
        ["Delhi", "2026-12-30", "boosting_today", 80.0],
        ["Mumbai", "2026-12-30", "boosting_today", 30.0],
        ["Delhi", "2026-12-30", "boosting_today_fixed", 80.0],
        ["Mumbai", "2026-12-30", "boosting_today_fixed", 30.0],
        ["Delhi", "2026-12-31", "boosting_tomorrow", 80.0],
        ["Mumbai", "2026-12-31", "boosting_tomorrow", 30.0],
        ["Delhi", "2026-12-31", "boosting_tomorrow_fixed", 80.0],
        ["Mumbai", "2026-12-31", "boosting_tomorrow_fixed", 30.0],
    ]

class Wind:
    def predict(self, rows, validate_features):
        return rows["wind_speed_10m_mean"]

def test_only_the_fixed_forecast_gets_corrected_weather(db):
    rows = predict(db, TODAY, {name: Wind() for name in AHEAD}, OFFSETS)
    assert rows.groupby("model")["pm25"].unique().explode().to_dict() == {
        "boosting_today": 1.0, "boosting_today_fixed": 0.5,
        "boosting_tomorrow": 1.0, "boosting_tomorrow_fixed": 0.5,
    }

def test_a_reading_from_today_is_never_used(db):
    before = predict(db, TODAY, MODELS, OFFSETS)
    add_readings(db, 1, [199.0], last=TODAY)
    pd.testing.assert_frame_equal(predict(db, TODAY, MODELS, OFFSETS), before)

def test_yesterdays_weather_forecast_is_not_enough(db):
    with pytest.raises(SystemExit, match="daily_update"):
        predict(db, "2026-12-31", MODELS, OFFSETS)

def test_it_says_so_when_every_station_is_silent(db):
    db.execute("DELETE FROM readings WHERE date > '2026-12-26'")
    with pytest.raises(SystemExit, match="3 days"):
        predict(db, TODAY, MODELS, OFFSETS)

@pytest.mark.parametrize("ahead", [1, 2])
def test_live_features_are_the_same_as_in_training(ahead):
    days = pd.DataFrame({"city": "Delhi", "date": pd.date_range("2026-12-01", periods=12).strftime("%Y-%m-%d")})
    days["pm25"] = [float(n * n) for n in range(5, 17)]
    for i, name in enumerate(WEATHER):
        days[name] = [i + 0.5 * n for n in range(12)]
    trained = make_table(days, ahead).iloc[-1]
    pm25 = days[["city", "date", "pm25"]].iloc[:-ahead]
    live = make_rows(pm25, days.drop(columns="pm25").iloc[-1:], "2026-12-12", ahead).iloc[0]
    assert live[FEATURES].tolist() == trained[FEATURES].tolist()

def test_a_saved_model_forecasts_the_same_and_checks_its_columns(tmp_path):
    rows = pd.DataFrame({name: [float(n % 7) for n in range(100)] for name in FEATURES})
    rows["pm25"] = 10 * rows["lag_1"]
    model = fit_boosting(rows, FEATURES)
    save_model(model, "today", folder=tmp_path)
    loaded = load_model("today", folder=tmp_path)
    assert loaded.predict(rows[FEATURES]).tolist() == model.predict(rows[FEATURES]).tolist()
    with pytest.raises(LightGBMError, match="lag_1"):
        loaded.predict(rows[FEATURES[::-1]], validate_features=True)
