import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import VotingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.baselines import score_table
from src.boosting import fit_boosting
from src.cities import SETTINGS
from src.features import FEATURES, add_features
from src.split import VAL_START, load_days, split
from src.tune import cross_validate


# A small neural network (MLP). It starts from random weights, so one run can be lucky or unlucky.
# Every version is run with 5 seeds and reported as a mean and a spread.
SEEDS = [0, 1, 2, 3, 4]
PM25_INPUTS = [name for name in FEATURES if name.startswith(("lag_", "mean_"))]
BASE = {"width": 64, "scale": True, "log": True, "early": True}
CHANGES = {
    "mlp": {},
    "no_scaling": {"scale": False},
    "no_log": {"log": False},
    "no_early_stopping": {"early": False},
    "width_16": {"width": 16},
    "width_256": {"width": 256},
}

def log_inputs(rows):
    rows = rows.copy()
    names = [name for name in PM25_INPUTS if name in rows.columns]
    rows[names] = np.log1p(rows[names])
    return rows

def build_mlp(width=64, scale=True, log=True, early=True, seed=0):
    steps, target = [], []
    if log:
        steps.append(FunctionTransformer(log_inputs))
        target.append(FunctionTransformer(np.log1p, np.expm1))
    if scale:
        steps.append(StandardScaler())
    target.append(StandardScaler())
    steps.append(MLPRegressor(hidden_layer_sizes=(width,), early_stopping=early, max_iter=500, random_state=seed))
    return TransformedTargetRegressor(make_pipeline(*steps), transformer=make_pipeline(*target))


def fit_mlp(rows, columns, **settings):
    return build_mlp(**settings).fit(rows[columns], rows["pm25"])

def fit_average(rows, columns, **settings):
    networks = [(f"seed_{seed}", build_mlp(seed=seed, **settings)) for seed in SEEDS]
    return VotingRegressor(networks).fit(rows[columns], rows["pm25"])

def mean_and_spread(values):
    return {"mean": np.mean(values), "spread": np.std(values, ddof=1), "lowest": min(values), "highest": max(values)}


if __name__ == "__main__":
    train, val = split(load_days())
    every_day = add_features(pd.concat([train, val])).dropna(subset=["pm25"])
    train_gaps = every_day[every_day["date"] < VAL_START]
    train_rows = train_gaps.dropna(subset=FEATURES)
    rows = every_day[every_day["date"] >= VAL_START].dropna(subset=FEATURES).copy()

    results = {}
    for name, change in CHANGES.items():
        maes = [cross_validate("mlp", fit_mlp, train_rows, {**BASE, **change, "seed": seed}) for seed in SEEDS]
        results[name] = mean_and_spread(maes)
    print("Cross-validated MAE of each version, over 5 seeds")
    print(pd.DataFrame(results).T.round(2).to_string())

    print("\nCross-validated MAE")
    print(f"MLP, average forecast of the 5 seeds   {cross_validate('mlp_average', fit_average, train_rows, BASE):.2f}")
    print(f"LightGBM, the same complete days       {cross_validate('boosting_complete', fit_boosting, train_rows, SETTINGS):.2f}")
    print(f"LightGBM, all training days            {cross_validate('boosting', fit_boosting, train_gaps, SETTINGS):.2f}")

    rows["persistence"] = rows["lag_1"]
    rows["boosting"] = fit_boosting(train_gaps, FEATURES, **SETTINGS).predict(rows[FEATURES])
    epochs = {}
    for seed in SEEDS:
        model = fit_mlp(train_rows, FEATURES, **BASE, seed=seed)
        rows[f"mlp_{seed}"] = model.predict(rows[FEATURES])
        epochs[f"mlp_{seed}"] = model.regressor_[-1].n_iter_
    networks = list(epochs)
    rows["mlp_average"] = rows[networks].mean(axis=1)

    names = ["persistence", "boosting"] + networks + ["mlp_average"]
    scores = score_table(rows, names)
    scores.round(3).to_csv("results/mlp_val.csv", index=False)
    overall = scores[scores["city"] == "All cities"].set_index("model")[["mae", "rmse", "category_acc"]]
    overall["epochs"] = pd.Series(epochs)
    print(f"\nValidation, scored once ({len(rows)} days)")
    print(overall.round(3).to_string(na_rep=""))
    print("\nThe 5 networks on validation")
    print(pd.DataFrame({name: mean_and_spread(overall.loc[networks, name]) for name in ["mae", "rmse", "category_acc"]}).T.round(3).to_string())

    mae_table = scores.pivot(index="city", columns="model", values="mae")
    mae_table = mae_table.reindex(index=scores["city"].unique(), columns=["persistence", "boosting", "mlp_average"])
    print("\nMAE per city (µg/m³, lower is better)")
    print(mae_table.round(1).to_string())
