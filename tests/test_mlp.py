import numpy as np
import pandas as pd

from src.mlp import SEEDS, fit_average, fit_mlp, log_inputs

def double_days():
    lag_1 = np.linspace(10, 200, 400)
    month = np.tile([1, 2, 3, 4], 100)
    return pd.DataFrame({"lag_1": lag_1, "month": month, "pm25": 2 * lag_1})

def test_only_pm25_inputs_are_logged():
    rows = pd.DataFrame({"lag_1": [0.0, 99.0], "month": [1, 12]})
    logged = log_inputs(rows)
    assert np.allclose(logged["lag_1"], [0, np.log(100)])
    assert list(logged["month"]) == [1, 12]
    assert list(rows["lag_1"]) == [0.0, 99.0]

def test_forecast_comes_back_in_micrograms():
    model = fit_mlp(double_days(), ["lag_1", "month"])
    new = pd.DataFrame({"lag_1": [50.0, 100.0], "month": [2, 3]})
    assert np.allclose(model.predict(new), [100, 200], rtol=0.1)

def test_seeds_and_their_average():
    rows, columns = double_days(), ["lag_1", "month"]
    forecasts = [fit_mlp(rows, columns, seed=seed).predict(rows[columns]) for seed in SEEDS]
    again = fit_mlp(rows, columns, seed=0).predict(rows[columns])
    assert np.allclose(again, forecasts[0])
    assert not np.allclose(forecasts[0], forecasts[1])
    average = fit_average(rows, columns).predict(rows[columns])
    assert np.allclose(average, np.mean(forecasts, axis=0))
