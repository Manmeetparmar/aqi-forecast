import pandas as pd
import pytest

from src.features import WEATHER
from src.weather_offsets import FIX, correct, measure, swap_weather

DAYS = ["2026-12-01", "2026-12-02"]

def make_weather(city, humidity, wind):
    return pd.DataFrame({"city": city, "date": DAYS, FIX[0]: humidity, FIX[1]: wind, FIX[2]: wind})

def test_the_offset_is_each_citys_own_average_gap():
    forecasts = pd.concat([make_weather("Delhi", [50.0, 60.0], [4.0, 6.0]), make_weather("Mumbai", [70.0, 70.0], [9.0, 9.0])])
    era5 = pd.concat([make_weather("Delhi", [56.0, 68.0], [5.0, 8.0]), make_weather("Mumbai", [70.0, 70.0], [10.0, 10.0])])
    offsets = measure(forecasts, era5)
    assert offsets.loc["Delhi"].tolist() == [-7.0, -1.5, -1.5]
    assert offsets.loc["Mumbai"].tolist() == [0.0, -1.0, -1.0]

def test_days_without_era5_are_left_out():
    forecasts = make_weather("Delhi", [50.0, 0.0], [4.0, 0.0])
    era5 = make_weather("Delhi", [55.0, 99.0], [5.0, 99.0]).iloc[:1]
    assert measure(forecasts, era5).loc["Delhi"].tolist() == [-5.0, -1.0, -1.0]

def test_corrected_weather_stays_possible_and_the_original_is_kept():
    offsets = pd.DataFrame({FIX[0]: [-7.0], FIX[1]: [2.0], FIX[2]: [2.0]}, index=["Delhi"])
    weather = make_weather("Delhi", [50.0, 97.0], [5.0, 1.0])
    fixed = correct(weather, offsets)
    assert fixed[FIX[0]].tolist() == [57.0, 100.0]  # 104% humidity doesn't exist
    assert fixed[FIX[1]].tolist() == [3.0, 0.0]     # neither does a wind of -1
    assert weather[FIX[0]].tolist() == [50.0, 97.0]

def test_a_city_without_an_offset_is_an_error():
    offsets = pd.DataFrame({FIX[0]: [-7.0]}, index=["Delhi"])
    with pytest.raises(ValueError, match="no offset"):
        correct(make_weather("Patna", [50.0, 60.0], [4.0, 6.0]), offsets)

def test_swapping_the_weather_keeps_the_pm25():
    names = WEATHER + ["wind_direction_10m_dominant"]
    days = pd.DataFrame({"city": "Delhi", "date": DAYS, "pm25": [80.0, 90.0], **dict.fromkeys(names, 1.0)})
    other = pd.DataFrame({"city": "Delhi", "date": DAYS[::-1], **dict.fromkeys(names, 2.0)})
    out = swap_weather(days, other)
    assert out["pm25"].tolist() == [80.0, 90.0]
    assert (out[names] == 2.0).all().all()
