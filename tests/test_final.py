import numpy as np
import pandas as pd

from src.features import FEATURES
from src.final import NAMES, forecast, gain_range

def made_up_days(count):
    rng = np.random.default_rng(0)
    rows = pd.DataFrame(rng.uniform(10, 100, size=(count, len(FEATURES))), columns=FEATURES)
    rows["date"] = pd.date_range("2025-01-01", periods=count)
    rows["pm25"] = rows["lag_1"] + 5
    rows["cams"] = 30.0
    return rows

def test_forecasts_never_use_the_real_values():
    rows = made_up_days(300)
    before, after = rows[:250], rows[250:]
    changed = after.assign(pm25=999.0)
    assert np.allclose(forecast(before, after)[NAMES], forecast(before, changed)[NAMES])

def test_gain_range():
    rows = pd.DataFrame({"date": pd.date_range("2025-01-01", periods=140), "pm25": 50.0})
    rows["persistence"] = 60.0
    rows["always_better"] = 53.0
    rows["same_on_average"] = np.tile([55.0, 65.0], 70)
    assert np.allclose(gain_range(rows, "always_better"), [7, 7])
    low, high = gain_range(rows, "same_on_average")
    assert low < 0 < high
