from pathlib import Path

import pandas as pd
from lightgbm import LGBMRegressor

from src.baselines import score_table
from src.features import FEATURES, add_features
from src.forest import fit_forest
from src.linear import NO_WEATHER, fit_linear
from src.metrics import mae
from src.split import split, VAL_START, load_days

def fit_boosting(rows, columns, loss="l2", trees=100, leaves=31, rate=0.1, min_leaf=20):
    model = LGBMRegressor(objective=loss, n_estimators=trees, num_leaves=leaves, learning_rate=rate, min_child_samples=min_leaf, random_state=0, verbose=-1)
    model.fit(rows[columns], rows["pm25"])
    return model

if __name__ == "__main__":
    train, val = split(load_days())
    every_day = add_features(pd.concat([train, val])).dropna(subset=["pm25"])
    table = every_day.dropna(subset=FEATURES)
    train_rows = table[table["date"] < VAL_START]
    train_gaps = every_day[every_day["date"] < VAL_START]
    rows = table[table["date"] >= VAL_START].copy()
    print(f"Trained on {len(train_rows)} complete days or all {len(train_gaps)} days, scored on {len(rows)} validation days\n")

    rows["persistence"] = rows["lag_1"]
    rows["linear_no_weather"] = fit_linear(train_rows, NO_WEATHER).predict(rows[NO_WEATHER])
    rows["forest"] = fit_forest(train_rows, FEATURES).predict(rows[FEATURES])
    rows["boosting"] = fit_boosting(train_rows, FEATURES).predict(rows[FEATURES])
    rows["boosting_gaps"] = fit_boosting(train_gaps, FEATURES).predict(rows[FEATURES])
    rows["boosting_l1"] = fit_boosting(train_gaps, FEATURES, loss="l1").predict(rows[FEATURES])

    names = ["persistence", "linear_no_weather", "forest", "boosting", "boosting_gaps", "boosting_l1"]
    scores = score_table(rows, names)
    Path("results").mkdir(exist_ok=True)
    scores.round(3).to_csv("results/boosting_val.csv", index=False)

    overall = scores[scores["city"] == "All cities"].set_index("model")
    overall["bias"] = [(rows[name] - rows["pm25"]).mean() for name in names]
    overall["highest"] = [rows[name].max() for name in names]
    print("All cities")
    print(overall[["mae", "rmse", "category_acc", "bias", "highest"]].round(3))
    print(f"Highest real PM2.5 on these days: {rows['pm25'].max():.1f}")

    mae_table = scores.pivot(index="city", columns= "model", values="mae")
    mae_table = mae_table.reindex(index=scores["city"].unique(), columns=names)
    print("\nMAE per city (µg/m³, lower is better)")
    print(mae_table.round(1).to_string())

    long_run = fit_boosting(train_gaps, FEATURES, loss="l1", trees=500)
    counts = [30, 50, 100, 200, 500]
    curve = pd.DataFrame({
        "training days": [mae(train_gaps["pm25"], long_run.predict(train_gaps[FEATURES], num_iteration=k)) for k in counts],
        "validation days": [mae(rows["pm25"], long_run.predict(rows[FEATURES], num_iteration=k)) for k in counts],
    }, index=counts)
    print("\nMAE as trees are added (boosting_l1)")
    print(curve.round(2))
