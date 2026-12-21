from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance

from src.baselines import score_table
from src.features import add_features, FEATURES, WEATHER
from src.linear import fit_linear, NO_WEATHER
from src.metrics import mae
from src.split import split, VAL_START, load_days

FEATURE_SETS = {"forest": FEATURES, "forest_no_weather": NO_WEATHER}

def fit_forest(rows, columns, trees=300, min_leaf=5, max_features=1/3):
    model = RandomForestRegressor(n_estimators=trees, min_samples_leaf=min_leaf, max_features=max_features, n_jobs=-1, random_state=0)
    model.fit(rows[columns], rows["pm25"])
    return model

if __name__ == "__main__":
    train, val = split(load_days())
    table = add_features(pd.concat([train, val])).dropna(subset = ["pm25"] + FEATURES)
    train_rows = table[table["date"] < VAL_START]
    rows = table[table["date"] >= VAL_START].copy()
    print(f"Trained on {len(train_rows)} days, scored on {len(rows)} validation days\n")

    rows["persistence"] = rows["lag_1"]
    rows["linear"] = fit_linear(train_rows, FEATURES).predict(rows[FEATURES])
    rows["linear_no_weather"] = fit_linear(train_rows, NO_WEATHER).predict(rows[NO_WEATHER])
    models = {}
    for name, columns in FEATURE_SETS.items():
        models[name] = fit_forest(train_rows, columns)
        rows[name] = models[name].predict(rows[columns])

    names = ["persistence", "linear", "linear_no_weather"] + list(FEATURE_SETS)
    scores = score_table(rows, names)
    Path("results").mkdir(exist_ok=True)
    scores.round(3).to_csv("results/forest_val.csv", index=False)

    overall = scores[scores["city"] == "All cities"].set_index("model")
    overall["bias"] = [(rows[name] - rows["pm25"]).mean() for name in names]
    print("All cities")
    print(overall[["mae", "rmse", "category_acc", "bias"]].round(3))

    mae_table = scores.pivot(index="city", columns="model", values="mae")
    mae_table = mae_table.reindex(index=scores["city"].unique(), columns=names)
    print("\nMAE per city (µg/m³, lower is better)")
    print(mae_table.round(1))

    forest = models["forest"]
    shuffled = permutation_importance(forest, rows[FEATURES], rows["pm25"], scoring="neg_mean_absolute_error", n_repeats=5, random_state=0)
    importance = pd.DataFrame({
        "built_in": forest.feature_importances_,
        "mae_rise": shuffled.importances_mean,
    }, index=FEATURES).sort_values("mae_rise")
    print("\nWhat the forest relies on: its built-in share, and how much validation MAE rises when the feature is shuffled")
    print(importance.iloc[::-1].round(3))

    weather = WEATHER + ["wind_sin", "wind_cos"]
    mixed = rows[FEATURES].copy()
    mixed[weather] = mixed[weather].sample(frac=1, random_state=0).to_numpy()
    rise = mae(rows["pm25"], forest.predict(mixed)) - mae(rows["pm25"], rows["forest"])
    print(f"\nShuffling all {len(weather)} weather features together raises MAE by {rise:.2f}")

    Path("figures").mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(importance.index, importance["mae_rise"])
    ax.set_xlabel("Rise in validation MAE when the feature is shuffled (µg/m³)")
    ax.set_title("What the random forest relies on")
    fig.tight_layout()
    fig.savefig("figures/05_forest_importance.png", dpi=150)
    print("Saved figures/05_forest_importance.png")
