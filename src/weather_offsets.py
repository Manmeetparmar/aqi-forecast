import pandas as pd

from src.boosting import fit_boosting
from src.cities import SETTINGS
from src.database import connect
from src.download_forecasts import FOLDER
from src.features import FEATURES, WEATHER
from src.find_stations import CITIES
from src.metrics import mae
from src.split import VAL_START, load_days, split
from src.train import AHEAD, make_table

# The models learned from ERA5 weather, but live they get ECMWF's forecast, which differs from it in a steady way.
# An offset is the average of (forecast - ERA5) in one city. Subtracting it makes a forecast look like ERA5.
FIX = ["relative_humidity_2m_mean", "wind_speed_10m_mean", "wind_speed_10m_max"]
PATH = "models/weather_offsets.csv"

def load_forecasts():
    return pd.concat([pd.read_csv(f"{FOLDER}/{city}.csv").assign(city=city) for city in CITIES])

def add_era5(forecasts, era5):
    return forecasts.merge(era5, on=["city", "date"], suffixes=("", "_era5"))

def measure(forecasts, era5, columns=FIX):
    pairs = add_era5(forecasts, era5)
    gaps = pd.DataFrame({name: pairs[name] - pairs[f"{name}_era5"] for name in columns})
    return gaps.groupby(pairs["city"]).mean()

def correct(weather, offsets):
    if not weather["city"].isin(offsets.index).all():
        raise ValueError("a city has no offset")
    out = weather.copy()
    for name in offsets.columns:
        highest = 100 if "humidity" in name else None
        out[name] = (out[name] - out["city"].map(offsets[name])).clip(0, highest)
    return out

def swap_weather(days, weather):
    columns = ["city", "date", "wind_direction_10m_dominant"] + WEATHER
    return days[["city", "date", "pm25"]].merge(weather[columns], on=["city", "date"])

if __name__ == "__main__":
    db = connect()
    era5 = pd.read_sql("SELECT * FROM weather", db)
    db.close()
    forecasts = load_forecasts()
    cut = str(VAL_START.date())
    early = forecasts[forecasts["date"] < cut]
    late = forecasts[forecasts["date"] >= cut]

    print(f"1. The weather itself: offsets measured before {cut}, checked after it")
    before = add_era5(late, era5)
    after = correct(before, measure(early, era5, WEATHER))
    print(pd.DataFrame({name: {
        "average gap": (before[name] - before[f"{name}_era5"]).mean(),
        "typical error": mae(before[f"{name}_era5"], before[name]),
        "after the fix": mae(after[f"{name}_era5"], after[name]),
    } for name in WEATHER}).T.round(2).to_string())

    print("\n2. PM2.5 on validation: the same model, three kinds of weather")
    days = pd.concat(split(load_days()))
    days["date"] = days["date"].dt.strftime("%Y-%m-%d")
    versions = {
        "ERA5 (never known live)": era5,
        "forecast as it is": forecasts,
        "forecast corrected": correct(forecasts, measure(early, era5)),
    }
    for name, ahead in AHEAD.items():
        table = make_table(days, ahead)
        model = fit_boosting(table[table["date"] < VAL_START], FEATURES, **SETTINGS)
        print(name)
        for label, weather in versions.items():
            rows = make_table(swap_weather(days, weather), ahead)
            rows = rows[rows["date"] >= VAL_START].dropna(subset=["lag_1"])
            pm25 = model.predict(rows[FEATURES])
            print(f"  {label:<24} {len(rows)} days: MAE {mae(rows['pm25'], pm25):.2f}, bias {(pm25 - rows['pm25']).mean():+.2f}")
        print(f"  {'persistence':<24} {len(rows)} days: MAE {mae(rows['pm25'], rows['lag_1']):.2f}")

    offsets = measure(forecasts, era5)
    offsets.round(3).to_csv(PATH)
    print(f"\n3. Saved {PATH}, measured on every day since {forecasts['date'].min()}")
    print(offsets.round(1).to_string())
