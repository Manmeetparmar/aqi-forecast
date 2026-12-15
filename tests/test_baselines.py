import pandas as pd
import pytest

from src.baselines import add_baselines

nan = float("nan")

def make_days(values, city="Test"):
    dates = pd.date_range("2025-01-01", periods=len(values), freq="D")
    days = pd.DataFrame({"city": city, "date": dates, "pm25": values})
    return days.dropna(subset=["pm25"])  # a missing day is a missing row, as in city_days.csv

def test_persistence_uses_the_calendar_day_before():
    out = add_baselines(make_days([10, 20, None, 40, 50]))
    # Day 4 (40) comes after a missing day, so it has no forecast.
    # Shifting rows instead of days would wrongly give it 20.
    assert out["persistence"].tolist() == pytest.approx([nan, 10, 20, nan, 40], nan_ok=True)

def test_week_baselines():
    out = add_baselines(make_days([10, 20, None, 40, 50, 60, 70, 80, 90]))
    # last_week: exactly 7 calendar days earlier
    assert out["last_week"].tolist() == pytest.approx([nan] * 7 + [10, 20], nan_ok=True)
    # mean_7d: mean of the 7 days before, once at least 5 of them have a value
    # day 7: (10 + 20 + 40 + 50 + 60) / 5 = 36, the missing day is skipped
    # day 8: (10 + 20 + 40 + 50 + 60 + 70) / 6
    # day 9: (20 + 40 + 50 + 60 + 70 + 80) / 6
    expected = [nan] * 6 + [36, 250 / 6, 320 / 6]
    assert out["mean_7d"].tolist() == pytest.approx(expected, nan_ok=True)

def test_cities_never_mix():
    days = pd.concat([make_days([10, 20], "A"), make_days([100, 200], "B")])
    out = add_baselines(days)
    # B's first day must not be forecast from A's last day (20)
    assert out["persistence"].tolist() == pytest.approx([nan, 10, nan, 100], nan_ok=True)

def test_no_baseline_sees_the_day_it_forecasts():
    days = make_days([10, 20, 30, 40, 50, 60, 70, 80])
    changed = days.copy()
    changed.loc[changed.index[-1], "pm25"] = 999  # change only the last day's real value
    before = add_baselines(days).iloc[-1]
    after = add_baselines(changed).iloc[-1]
    for name in ["persistence", "mean_7d", "last_week"]:
        assert before[name] == after[name]
