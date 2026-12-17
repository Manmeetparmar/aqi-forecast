from pathlib import Path

import pandas as pd

from src.metrics import score
from src.split import VAL_START, load_days, split

# Each row is the day being forecast. The forecast is made the evening before,
# so a baseline may only use days before the row's date.
BASELINES = ["persistence", "mean_7d", "last_week", "train_median"]

def add_baselines(days):
    parts = []
    for city, one in days.groupby("city"):
        one = one.set_index("date").asfreq("D")
        pm25 = one["pm25"]
        one["persistence"] = pm25.shift(1)
        one["mean_7d"] = pm25.shift(1).rolling(7, min_periods=5).mean()
        one["last_week"] = pm25.shift(7)
        one["city"] = city
        parts.append(one.reset_index())
    return pd.concat(parts, ignore_index=True)

def score_table(rows, names):
    results = []
    groups = list(rows.groupby("city")) + [("All cities", rows)]
    for city, part in groups:
        for name in names:
            result = score(part["pm25"], part[name])
            results.append({"city": city, "model": name, "days": len(part), **result})
    return pd.DataFrame(results)

if __name__ == "__main__":
    train, val = split(load_days())
    days = add_baselines(pd.concat([train, val]))
    days["train_median"] = train["pm25"].median()

    rows = days[days["date"] >= VAL_START].dropna(subset=["pm25"] + BASELINES)
    print(f"Scored on {len(rows)} of {len(val)} validation days (every baseline has a forecast)\n")

    table = score_table(rows, BASELINES)
    Path("results").mkdir(exist_ok=True)
    table.round(3).to_csv("results/baselines_val.csv", index=False)

    overall = table[table["city"] == "All cities"].set_index("model")
    print("All cities")
    print(overall[["mae", "rmse", "category_acc"]].round(3))

    mae = table.pivot(index="city", columns="model", values="mae")
    mae = mae.reindex(index=table["city"].unique(), columns=BASELINES)
    mae["best"] = mae.idxmin(axis=1)
    print("\nMAE per city (µg/m³, lower is better)")
    print(mae.round(1))
