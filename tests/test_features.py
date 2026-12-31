import pandas as pd
import pytest

from src.features import FEATURES, WEATHER, add_features


def make_days(values, start="2025-01-01", wind=0):
    dates = pd.date_range(start, periods=len(values), freq="D")
    days = pd.DataFrame({"city": "Test", "date": dates, "pm25": values})
    days["wind_direction_10m_dominant"] = wind
    for name in WEATHER:
        days[name] = 1.0  # the values don't matter here, the columns just have to exist
    return days

def test_no_feature_uses_the_target_day_or_later():
    days = make_days(list(range(10, 210, 10)))  # 20 days: 10, 20, ..., 200
    before = add_features(days)
    for i in range(len(days)):
        changed = days.copy()
        changed.loc[i:, "pm25"] = 999  # day i and every day after it
        after = add_features(changed)
        assert before.loc[i, FEATURES].equals(after.loc[i, FEATURES]), f"day {i} saw the future"

def test_lags_and_means_by_hand():
    out = add_features(make_days([10, 20, 30, 40, 50, 60, 70, 80])).iloc[-1]  # the 80 day
    assert out["lag_1"] == 70
    assert out["lag_2"] == 60
    assert out["lag_3"] == 50
    assert out["lag_7"] == 10
    assert out["mean_3d"] == 60  # (50 + 60 + 70) / 3
    assert out["mean_7d"] == 40  # (10 + 20 + ... + 70) / 7

def test_two_days_ahead_leaves_out_the_day_before_too():
    days = make_days([10, 20, 30, 40, 50, 60, 70, 80, 90])
    out = add_features(days, ahead=2).iloc[-1]  # the 90 day, forecast when 70 was the newest value
    assert out["lag_1"] == 70
    assert out["lag_7"] == 10
    assert out["mean_3d"] == 60  # (50 + 60 + 70) / 3
    days.loc[7:, "pm25"] = 999  # the day before and the day itself
    assert add_features(days, ahead=2).iloc[-1][FEATURES].equals(out[FEATURES])

def test_wind_direction_goes_round_in_a_circle():
    out = add_features(make_days([10, 20, 30, 40], wind=[0, 90, 350, 10]))
    assert out["wind_sin"].tolist() == pytest.approx([0, 1, -0.174, 0.174], abs=0.001)
    assert out["wind_cos"].tolist() == pytest.approx([1, 0, 0.985, 0.985], abs=0.001)


def test_diwali_and_the_day_after():
    out = add_features(make_days([50, 50, 50, 50, 50], start="2025-10-18"))  # Diwali was 20 Oct
    assert out["diwali"].tolist() == [0, 0, 1, 1, 0]
