import os

import pandas as pd

from src.find_stations import CITIES
from src.download_weather import FOLDER

DOUBLED_UNTIL = "2024-10-23"
MIN_READINGS_DOUBLED = 36
MIN_READINGS = 18
MAX_REAL_HOURLY = 1000
MIN_REAL_DAILY = 2
MAX_TIMES_OTHERS = 5
MIN_SUSPECT = 100


def load_sensors():
    stations = pd.read_csv("data/stations.csv")
    tables = [pd.read_csv(f"data/raw/sensor_{s}.csv") for s in stations["sensor_id"]]
    df = pd.concat(tables,ignore_index=True)
    labels = stations[["sensor_id", "city", "location_id", "provider"]]
    return df.merge(labels, on="sensor_id")

def drop(df,bad,reason):
    print(f"{reason}: {bad.sum()} days dropped")
    return df[~bad]

def other_median(df):
    small = df[["city", "date", "location_id", "pm25"]]
    pairs = small.merge(small, on=["city", "date"], suffixes = ("", "_other"))
    pairs = pairs[pairs["location_id"] != pairs["location_id_other"]]
    return pairs.groupby(["location_id", "date"])["pm25_other"].median()

def clean(df):
    df = drop(df, df["pm25"].isna(),"no value")
    doubled = df["date"] <= DOUBLED_UNTIL
    too_few = (
        ( doubled & (df["hours"] < MIN_READINGS_DOUBLED)) | (~doubled & (df["hours"] < MIN_READINGS))
    )
    df = drop(df, too_few, "too few hours")
    df = drop(df, df["max"] > MAX_REAL_HOURLY, "error code in day")
    df = drop(df, df["max"] - df["min"] < 0.01, "stuck sensor")
    df = drop(df, df["pm25"] < MIN_REAL_DAILY, "too low to be real")
    others = other_median(df).rename("others")
    df = df.join(others, on=["location_id", "date"])
    far_above = (df["pm25"] > MAX_TIMES_OTHERS * df["others"]) & (df["pm25"] > MIN_SUSPECT)
    df = drop(df, far_above, "far above the other stations")
    return df.drop(columns="others")

def to_city_days(df):
    grouped = df.groupby(["city","date"])
    table = grouped.agg(pm25 = ("pm25","median"),n_stations = ("pm25","size"))
    return table.reset_index()

def load_weather():
    frames = []
    for city in CITIES:
        w = pd.read_csv(f"{FOLDER}/{city}.csv")
        w["city"] = city
        frames.append(w)
    return pd.concat(frames, ignore_index=True)

if __name__ == "__main__":
    df = load_sensors()
    print(f"Loaded {len(df)} station-days from {df['sensor_id'].nunique()} sensors")
    clashes = df.duplicated(["location_id","date"]).sum()
    assert clashes == 0, f"{clashes} days where one station has two sensors"
    df = clean(df)
    print(f"Kept {len(df)} station-days")
    print(df["pm25"].describe())
    table = to_city_days(df).merge(load_weather(), on= ["city","date"], how="left")
    assert table.isna().sum().sum() == 0, "some city-days have no weather"
    os.makedirs("data/processed", exist_ok=True)
    table.to_csv("data/processed/city_days.csv", index = False)
    print(f"Saved {len(table)} city-days to data/processed/city_days.csv")

    summary = table.groupby("city")["date"].agg(["min","max","count"])
    span = pd.to_datetime(summary["max"]) - pd.to_datetime(summary["min"])
    summary["missing"] = span.dt.days + 1 -summary["count"]
    print(summary)
    print(pd.crosstab(table["city"],table["date"].str[:4]))
