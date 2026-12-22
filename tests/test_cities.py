import numpy as np
import pandas as pd

from src.boosting import fit_boosting
from src.cities import fit_per_city

def two_cities():
    lag_1 = np.arange(0, 100, 0.5)
    pm25 = np.where(lag_1 < 50, 20.0, 80.0)
    clean = pd.DataFrame({"city": "Clean", "lag_1": lag_1, "pm25": pm25})
    smoggy = pd.DataFrame({"city": "Smoggy", "lag_1": lag_1, "pm25": pm25 + 100})
    rows = pd.concat([clean, smoggy], ignore_index=True)
    rows["city"] = rows["city"].astype("category")
    new = pd.DataFrame({
        "lag_1": [25.0, 25.0, 75.0, 75.0],
        "city": ["Smoggy", "Clean", "Smoggy", "Clean"],
    }, index=[7, 3, 9, 1])
    new["city"] = new["city"].astype(rows["city"].dtype)
    return rows, new

def test_each_city_is_forecast_by_its_own_model():
    rows, new = two_cities()
    forecast = fit_per_city(rows, ["lag_1", "city"]).predict(new)
    assert list(forecast.index) == [7, 3, 9, 1]
    assert np.allclose(forecast, [120, 20, 180, 80], atol=1)

def test_one_model_needs_the_city_to_tell_them_apart():
    rows, new = two_cities()
    without = fit_boosting(rows, ["lag_1"]).predict(new[["lag_1"]])
    with_city = fit_boosting(rows, ["lag_1", "city"]).predict(new)
    assert np.allclose(without, [70, 70, 130, 130], atol=1)
    assert np.allclose(with_city, [120, 20, 180, 80], atol=1)
