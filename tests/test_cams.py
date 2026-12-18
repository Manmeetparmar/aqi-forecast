import pandas as pd
import pytest

from src.cams import city_factors, daily_cams

def test_a_day_needs_all_24_hours():
    times = pd.date_range("2025-07-01 00:00", periods=48, freq="h")
    values = [10.0] * 12 + [30.0] * 12 + [50.0] * 23 + [None]
    hours = pd.DataFrame({"time": times.strftime("%Y-%m-%dT%H:%M"), "pm2_5": values})
    days = daily_cams(hours)
    assert days.to_dict() == {pd.Timestamp("2025-07-01"): 20.0}


def test_factor_is_ratio_of_means():
    rows = pd.DataFrame({"city": ["A", "A", "B"], "pm25": [30, 50, 10], "cams": [10, 30, 40]})
    factors = city_factors(rows)
    assert factors["A"] == pytest.approx(2.0)
    assert factors["B"] == pytest.approx(0.25)
