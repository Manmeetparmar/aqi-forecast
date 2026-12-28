import pandas as pd

from src.boosting import fit_boosting
from src.cities import SETTINGS
from src.features import FEATURES, add_features
from src.metrics import CATEGORIES, category
from src.split import split, load_days, VAL_START
from src.tune import folds

# Where does the model fail? The same tables for any set of forecast days:
# by city, by season, by the real AQI category, and as an alarm for very bad days.
SEASONS = {"Winter": [1, 2], "Pre-monsoon": [3, 4, 5], "Monsoon": [6, 7, 8, 9], "Post-monsoon": [10, 11, 12]}
MODELS = ["persistence", "boosting"]

def add_forecasts(before, rows):
    rows = rows.copy()
    rows["persistence"] = rows["lag_1"]
    rows["boosting"] = fit_boosting(before, FEATURES, **SETTINGS).predict(rows[FEATURES])
    return rows

def breakdown(rows, groups):
    table = pd.DataFrame({"days": rows.groupby(groups).size(), "real": rows["pm25"].groupby(groups).mean()})
    for name in MODELS:
        error = rows[name] - rows["pm25"]
        table[f"{name}_mae"] = error.abs().groupby(groups).mean()
        table[f"{name}_bias"] = error.groupby(groups).mean()
    return table

def in_order(table, order):
    return table.loc[[name for name in order if name in table.index]]

def alarms(rows, limit):
    bad = rows["pm25"] > limit
    table = {}
    for name in MODELS:
        warned = rows[name] > limit
        table[name] = {
            "bad_days": bad.sum(),
            "caught": (bad & warned).sum(),
            "missed": (bad & ~warned).sum(),
            "false_alarms": (~bad & warned).sum(),
        }
    return pd.DataFrame(table).T

def report(rows):
    month_to_season = {month: season for season, months in SEASONS.items() for month in months}
    season = rows["date"].dt.month.map(month_to_season).rename("season")
    real_category = pd.Series(category(rows["pm25"]), index=rows.index, name="category")
    print("\nBy city")
    print(breakdown(rows, rows["city"]).round(1).to_string())
    print("\nBy season")
    print(in_order(breakdown(rows, season), SEASONS).round(1).to_string())
    print("\nBy the day's real AQI category")
    print(in_order(breakdown(rows, real_category), CATEGORIES).round(1).to_string())
    for limit in [120, 250]:
        print(f"\nAs an alarm for days above {limit}")
        print(alarms(rows, limit).to_string())

    squared = (rows["boosting"] - rows["pm25"]) ** 2
    worst = squared.nlargest(len(rows) // 20)
    print(f"\nThe worst 5% of days hold {worst.sum() / squared.sum():.0%} of LightGBM's squared error. The 8 worst:")
    columns = ["city", "date", "n_stations", "lag_1", "pm25", "boosting"]
    print(rows.loc[worst.index[:8], columns].to_string(index=False, float_format="%.0f"))

if __name__ == "__main__":
    train, val = split(load_days())
    every_day = add_features(pd.concat([train, val])).dropna(subset=["pm25"])
    train_rows = every_day[every_day["date"] < VAL_START]
    val_rows = every_day[every_day["date"] >= VAL_START].dropna(subset=FEATURES)

    earlier = pd.concat([add_forecasts(before, block) for before, block in folds(train_rows)])
    print(f"=== July 2021 to June 2025, the three cross-validation blocks ({len(earlier)} days) ===")
    report(earlier)

    rows = add_forecasts(train_rows, val_rows)
    print(f"\n=== Validation, July to December 2025 ({len(rows)} days) ===")
    report(rows)
