import numpy as np
import pandas as pd

from src.boosting import fit_boosting

def test_boosting_learns_from_days_with_gaps():
    lag_1 = np.arange(0, 100, 0.5)
    rows = pd.DataFrame({"lag_1": lag_1, "pm25": np.where(lag_1 < 50, 20.0, 80.0)})
    rows.loc[::10, "lag_1"] = np.nan
    new = pd.DataFrame({"lag_1": [25.0, 75.0, np.nan]})
    forecast = fit_boosting(rows, ["lag_1"]).predict(new)
    assert np.allclose(forecast[:2], [20, 80], atol=1)
    assert np.isfinite(forecast[2])

def test_absolute_error_aims_at_the_median():
    rows = pd.DataFrame({"x": np.zeros(100), "pm25": [10.0] * 80 + [100.0] * 20})
    new = pd.DataFrame({"x": [0.0]})
    squared = fit_boosting(rows, ["x"]).predict(new)
    absolute = fit_boosting(rows, ["x"], loss="l1").predict(new)
    assert np.isclose(squared[0], 28)
    assert np.isclose(absolute[0], 10)
