from itertools import product

import pandas as pd

from src.baselines import score_table
from src.boosting import fit_boosting
from src.features import FEATURES, add_features
from src.split import VAL_START, load_days, split
from src.tune import RUNS, cross_validate, search

# One model for all 11 cities (with and without the city's name), against one model per city.
# SETTINGS are the ones cross-validation chose on Day 15.
SETTINGS = {"loss": "l1", "trees": 300, "leaves": 31, "rate": 0.03, "min_leaf": 20}
WITH_CITY = FEATURES + ["city"]

class CityModels:
    def __init__(self, models):
        self.models = models

    def predict(self, rows):
        forecast = pd.Series(float("nan"), index=rows.index)
        for city, part in rows.groupby("city"):
            forecast[part.index] = self.models[city].predict(part.drop(columns="city"))
        return forecast

def fit_per_city(rows, columns, **settings):
    own_columns = [name for name in columns if name != "city"]
    models = {}
    for city, own in rows.groupby("city"):
        models[city] = fit_boosting(own, own_columns, **settings)
    return CityModels(models)


if __name__ == "__main__":
    train, val = split(load_days())
    every_day = add_features(pd.concat([train, val])).dropna(subset=["pm25"])
    every_day["city"] = every_day["city"].astype("category")
    train_rows = every_day[every_day["date"] < VAL_START]
    rows = every_day[every_day["date"] >= VAL_START].dropna(subset=FEATURES).copy()


    cross_validate("one_model", fit_boosting, train_rows, SETTINGS)
    cross_validate("one_model_city", fit_boosting, train_rows, SETTINGS, WITH_CITY)
    grid = [
        {"loss": "l1", "trees": t, "leaves": l, "rate": 0.03, "min_leaf": m}
        for t, l, m in product([200, 300], [7, 15, 31], [10, 20, 40])
    ]
    table, best = search("per_city", fit_per_city, train_rows, grid, WITH_CITY)
    print("One model per city: cross-validated MAE (rows: trees and leaves, columns: min_leaf)")
    print(table.pivot(index=["trees", "leaves"], columns="min_leaf", values="cv_mae").round(2))

    runs = pd.read_csv(RUNS).tail(2 + len(grid))
    print("\nEach version's best run, forecasting three blocks of the training years")
    print(runs.sort_values("cv_mae").drop_duplicates("model").drop(columns=["time", "settings"]).to_string(index=False))
    print("Settings of the per-city models:", best)


    rows["persistence"] = rows["lag_1"]
    rows["one_model"] = fit_boosting(train_rows, FEATURES, **SETTINGS).predict(rows[FEATURES])
    rows["one_model_city"] = fit_boosting(train_rows, WITH_CITY, **SETTINGS).predict(rows[WITH_CITY])
    rows["per_city"] = fit_per_city(train_rows, WITH_CITY, **best).predict(rows[WITH_CITY])
    rows["never_seen"] = float("nan")
    for city, part in rows.groupby("city"):
        others = train_rows[train_rows["city"] != city]
        rows.loc[part.index, "never_seen"] = fit_boosting(others, FEATURES, **SETTINGS).predict(part[FEATURES])

    names = ["persistence", "one_model", "one_model_city", "per_city", "never_seen"]
    scores = score_table(rows, names)
    scores.round(3).to_csv("results/cities_val.csv", index=False)
    print(f"\nValidation, scored once ({len(rows)} days)")
    print(scores[scores["city"] == "All cities"].set_index("model")[["mae", "rmse", "category_acc"]].round(3))


    mae_table = scores.pivot(index="city", columns="model", values="mae")
    mae_table = mae_table.reindex(index=scores["city"].unique(), columns=names)
    print("\nMAE per city (µg/m³, lower is better)")
    print(mae_table.round(1).to_string())

    same_months = train_rows[train_rows["date"].dt.month >= 7]
    levels = pd.DataFrame({
        "train_days": train_rows.groupby("city").size(),
        "before": same_months.groupby("city")["pm25"].mean(),
        "validation": rows.groupby("city")["pm25"].mean(),
    })
    for name in ["one_model", "one_model_city", "per_city"]:
        levels[name] = (rows[name] - rows["pm25"]).groupby(rows["city"]).mean()
    print("\nTraining days, average July to December PM2.5 before and in validation, then each model's average error")
    print(levels.round(1).to_string())
