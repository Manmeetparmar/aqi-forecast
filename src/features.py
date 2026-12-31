import numpy as np
import pandas as pd

from src.split import VAL_START, load_days, split

# Each row is the day being forecast. PM2.5 features may only use days that were complete by then.
# ahead=1: made on the morning of that day, so the newest complete day is the day before.
# ahead=2: made one morning earlier, so every PM2.5 feature moves back by one more day.
# Weather is for the row's own date: live, it comes from the weather forecast.
LAGS = [1, 2, 3, 7]
WEATHER = [
    "temperature_2m_mean",
    "relative_humidity_2m_mean",
    "precipitation_sum",
    "wind_speed_10m_mean",
    "wind_speed_10m_max",
    "shortwave_radiation_sum",
]
DIWALI = pd.to_datetime([
    "2016-10-30", "2017-10-19", "2018-11-07", "2019-10-27", "2020-11-14", "2021-11-04",
    "2022-10-24", "2023-11-12", "2024-10-31", "2025-10-20", "2026-11-08",
])
FEATURES = (
    [f"lag_{k}" for k in LAGS]
    + ["mean_3d", "mean_7d"]
    + WEATHER
    + ["wind_sin", "wind_cos", "month", "weekday", "diwali"]
)

def add_features(days, ahead=1):
    parts = []
    for city, one in days.groupby("city"):
        one = one.set_index("date").asfreq("D")
        pm25 = one["pm25"]
        for k in LAGS:
            one[f"lag_{k}"] = pm25.shift(k + ahead - 1)
        one["mean_3d"] = pm25.shift(ahead).rolling(3, min_periods=2).mean()
        one["mean_7d"] = pm25.shift(ahead).rolling(7, min_periods=5).mean()
        one["city"] = city
        parts.append(one.reset_index())
    out = pd.concat(parts, ignore_index=True)

    angle = np.radians(out["wind_direction_10m_dominant"])
    out["wind_sin"] = np.sin(angle)
    out["wind_cos"] = np.cos(angle)
    out["month"] = out["date"].dt.month
    out["weekday"] = out["date"].dt.day_of_week
    yesterday = out["date"] - pd.Timedelta(days=1)
    out["diwali"] = (out["date"].isin(DIWALI) | yesterday.isin(DIWALI)).astype(int)
    return out

if __name__ == "__main__":
    train, val = split(load_days())
    table = add_features(pd.concat([train, val])).dropna(subset=["pm25"])
    parts = {"train": table[table["date"] < VAL_START], "val": table[table["date"] >= VAL_START]}

    print(f"{len(FEATURES)} features\n")
    for name, part in parts.items():
        complete = part[FEATURES].notna().all(axis=1)
        print(f"{name:<5} {len(part):>6} days, {complete.sum():>6} have every feature ({complete.mean():.0%})")

    print("\nDays with a value, per PM2.5 feature (train)")
    print(parts["train"][FEATURES[:6]].notna().sum().to_string())

    print("\nCorrelation with the day's PM2.5 (train)")
    corr = parts["train"][FEATURES + ["pm25"]].corr()["pm25"].drop("pm25")
    print(corr.sort_values().round(2).to_string())

    row = table[(table["city"] == "Lucknow") & (table["date"] == "2025-10-21")]
    print("\nLucknow, 21 Oct 2025 (the day after Diwali)")
    print(row[["pm25"] + FEATURES].T.round(1).to_string(header=False))
