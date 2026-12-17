from pathlib import Path

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.baselines import score_table
from src.features import add_features, FEATURES, WEATHER
from src.split import VAL_START, load_days, split

# Two versions of the same model: all 17 features, and the 9 left without the weather.
NO_WEATHER = [name for name in FEATURES if name not in WEATHER + ["wind_cos", "wind_sin"]]
FEATURE_SETS = {"linear": FEATURES, "linear_no_weather": NO_WEATHER}

def fit_linear(rows, columns):
    model = make_pipeline(StandardScaler(), LinearRegression())
    model.fit(rows[columns], rows["pm25"])
    return model

if __name__ == "__main__":
    train, val = split(load_days())
    table = add_features(pd.concat([train, val])).dropna(subset=["pm25"] + FEATURES)
    train_rows = table[table["date"] < VAL_START]
    rows = table[table["date"] >= VAL_START].copy()
    print(f"Trained on {len(train_rows)} days, scored on {len(rows)} of {len(val)} validation days (every feature known)\n")

    rows["persistence"] = rows["lag_1"]
    models = {}
    for name, columns in FEATURE_SETS.items():
        models[name] = fit_linear(train_rows, columns)
        rows[name] = models[name].predict(rows[columns])

    names = ["persistence", "mean_7d"] + list(FEATURE_SETS)
    scores = score_table(rows, names)
    Path("results").mkdir(exist_ok=True)
    scores.round(3).to_csv("results/linear_val.csv", index=False)

    overall = scores[scores["city"] == "All cities"].set_index("model")
    overall["bias"] = [(rows[name] - rows["pm25"]).mean() for name in names]
    overall["lowest"] = [rows[name].min() for name in names]
    print("All cities")
    print(overall[["mae", "rmse", "category_acc", "bias", "lowest"]].round(3))

    mae = scores.pivot(index="city", columns="model", values="mae")
    mae = mae.reindex(index=scores["city"].unique(), columns=names)
    print("\nMAE per city (µg/m³, lower is better)")
    print(mae.round(1))

    scaler, regression = models["linear"][0], models["linear"][-1]
    weights = pd.DataFrame({"per 1 SD": regression.coef_, "per 1 unit": regression.coef_ / scaler.scale_}, index=FEATURES)
    print("\nWeights of the 17-feature model (change in the forecast, in µg/m³)")
    print(weights.round(2))
