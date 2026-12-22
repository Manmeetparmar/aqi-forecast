from datetime import datetime
from itertools import product
from pathlib import Path

import pandas as pd

from src.baselines import score_table
from src.boosting import fit_boosting
from src.features import FEATURES, add_features
from src.forest import fit_forest
from src.metrics import mae
from src.split import VAL_START, load_days, split

# Time-series cross-validation inside the training years, so validation stays untouched.
# Each block is forecast by models trained only on the days before it.
# Each block holds about 2,000 days, like validation. The middle one is two years long
# because only 3 cities have data during the 2022 to 2025 gap.

BLOCKS = [
    ("2021-07-01", "2022-07-01"),
    ("2022-07-01", "2024-07-01"),
    ("2024-07-01", "2025-07-01"),
]
RUNS = Path("results/runs.csv")

def folds(rows):
    for start, end in BLOCKS:
        before = rows[rows["date"] < start]
        block = rows[(rows["date"] >= start) & (rows["date"] < end)] 
        yield before, block.dropna(subset=FEATURES)

def log_run(model, settings, errors, path=RUNS):
    row = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "model": model,
        "settings": " ".join(f"{name}={value}" for name, value in settings.items()),
    }
    for number, error in enumerate(errors, start=1):
        row[f"block_{number}"] = round(error,3)
    row["cv_mae"] = round(sum(errors) / len(errors), 3)
    path.parent.mkdir(exist_ok=True)
    pd.DataFrame([row]).to_csv(path, mode="a", header= not path.exists(), index=False)

def cross_validate(model, fit, rows, settings, columns=FEATURES):
    errors = []
    for before, block in folds(rows):
        fitted = fit(before, columns, **settings)
        errors.append(mae(block["pm25"], fitted.predict(block[columns])))
    log_run(model, settings, errors)
    return sum(errors) / len(errors)

def search(model, fit, rows, grid, columns=FEATURES):
    tried = [cross_validate(model, fit, rows, settings, columns) for settings in grid]
    best = grid[tried.index(min(tried))]
    table = pd.DataFrame(grid)
    table["cv_mae"] = tried
    return table, best

if __name__ == "__main__":
    train, val = split(load_days())
    every_day = add_features(pd.concat([train, val])).dropna(subset=["pm25"])
    train_gaps = every_day[every_day["date"] < VAL_START]
    train_rows = train_gaps.dropna(subset=FEATURES)
    rows = every_day[every_day["date"] >= VAL_START].dropna(subset=FEATURES).copy()

    for (start, end), (before, block) in zip(BLOCKS, folds(train_gaps)):
        persistence = mae(block["pm25"], block["lag_1"])
        print(f"Block {start} to {end}: {len(block)} days to forecast, {len(before)} days before it, persistence MAE {persistence:.2f}")
    
    counts, _ = search("forest", fit_forest, train_rows, [{"trees": k} for k in [50, 100, 200, 300, 500]])
    print("\nRandom forest: cross-validated MAE as trees are added")
    print(counts.round(3).to_string(index=False))

    grid = [{"min_leaf": a, "max_features": b} for a, b in product([1, 2, 5, 10, 20], [0.33, 0.5, 1.0])]
    forest, best_forest = search("forest", fit_forest, train_rows, grid)
    print("\nRandom forest, 300 trees: cross-validated MAE (rows: min_leaf, columns: max_features)")
    print(forest.pivot(index="min_leaf", columns="max_features", values="cv_mae").round(3))

    losses, _ = search("boosting", fit_boosting, train_gaps, [{"loss": "l2"}, {"loss": "l1"}])
    print("\nLightGBM, default settings: squared against absolute error")
    print(losses.round(3).to_string(index=False))

    grid = [
        {"loss": "l1", "trees": t, "leaves": l, "rate": r, "min_leaf": m}
        for l, r, m, t in product([7, 15, 31, 63], [0.03, 0.1], [20, 50, 100], [50, 100, 200, 300, 500, 800])
    ]
    boosting, best_boosting = search("boosting", fit_boosting, train_gaps, grid)
    print("\nLightGBM, absolute error: the 10 best of", len(grid), "settings")
    print(boosting.sort_values("cv_mae").head(10).round(3).to_string(index=False))

    print("\nChosen forest:", best_forest)
    print("Chosen LightGBM:", best_boosting)

    rows["persistence"] = rows["lag_1"]
    rows["forest"] = fit_forest(train_rows, FEATURES).predict(rows[FEATURES])
    rows["forest_tuned"] = fit_forest(train_rows, FEATURES, **best_forest).predict(rows[FEATURES])
    rows["boosting_l1"] = fit_boosting(train_gaps, FEATURES, loss="l1").predict(rows[FEATURES])
    rows["boosting_tuned"] = fit_boosting(train_gaps, FEATURES, **best_boosting).predict(rows[FEATURES])

    names = ["persistence", "forest", "forest_tuned", "boosting_l1", "boosting_tuned"]
    scores = score_table(rows, names)
    scores.round(3).to_csv("results/tuned_val.csv", index=False)
    print(f"\nValidation, scored once ({len(rows)} days)")
    print(scores[scores["city"] == "All cities"].set_index("model")[["mae", "rmse", "category_acc"]].round(3))
