from pathlib import Path

import pandas as pd

from src.baselines import score_table
from src.features import FEATURES, add_features
from src.linear import fit_linear, NO_WEATHER
from src.split import VAL_START, load_days, split

def daily_cams(hours):
    date = pd.to_datetime(hours["time"]).dt.normalize().rename("date")
    days = hours.groupby(date)["pm2_5"].agg(["mean", "count"])
    return days.loc[days["count"] == 24, "mean"].rename("cams")

def load_cams():
    parts = []
    for path in sorted(Path("data/raw/cams").glob("*.csv")):
        days = daily_cams(pd.read_csv(path)).reset_index()
        days["city"] = path.stem
        parts.append(days)
    return pd.concat(parts, ignore_index=True)

def city_factors(rows):
    means = rows.groupby("city")[["pm25", "cams"]].mean()
    return means["pm25"] / means["cams"]

if __name__ == "__main__":
    train, val = split(load_days())
    table = add_features(pd.concat([train, val], ignore_index=True)).dropna(subset=["pm25"])
    table = table.merge(load_cams(), on=["city", "date"], how="left")
    train_rows = table[table["date"] < VAL_START]
    val_rows = table[table["date"] >= VAL_START]
    print(f"CAMS has a value on {train_rows['cams'].notna().sum()} of {len(train_rows)} training days and {val_rows['cams'].notna().sum()} of {len(val_rows)} validation days")

    factors = city_factors(train_rows.dropna(subset=["cams"]))
    linear = fit_linear(train_rows.dropna(subset=FEATURES), NO_WEATHER)

    rows = val_rows.dropna(subset=FEATURES + ["cams"]).copy()
    rows["persistence"] = rows["lag_1"]
    rows["linear_no_weather"] = linear.predict(rows[NO_WEATHER])
    rows["cams_scaled"] = rows["cams"] * rows["city"].map(factors)
    print(f"Scored on {len(rows)} validation days (every feature and CAMS known)\n")

    names = ["persistence", "linear_no_weather", "cams", "cams_scaled"]
    scores = score_table(rows, names)
    Path("results").mkdir(exist_ok=True)
    scores.round(3).to_csv("results/cams_val.csv", index=False)

    overall = scores[scores["city"] == "All cities"].set_index("model")
    overall["bias"] = [(rows[name] - rows["pm25"]).mean() for name in names]
    print("\nAll Cities")
    print(overall[["mae", "rmse", "category_acc", "bias"]].round(3))

    mae = scores.pivot(index="city", columns="model", values="mae")
    mae = mae.reindex(index=scores["city"].unique(), columns=names)
    mae["factor"] = factors
    print("\nMAE per city (µg/m³, lower is better), and each city's CAMS factor")
    print(mae.round(2))
