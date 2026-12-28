import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.baselines import score_table
from src.boosting import fit_boosting
from src.cams import load_cams
from src.cities import SETTINGS
from src.errors import report
from src.features import FEATURES, add_features
from src.forest import fit_forest
from src.linear import NO_WEATHER, fit_linear
from src.metrics import mae
from src.mlp import fit_average
from src.split import TEST_START, VAL_START, load_days, split, test_part

# The one and only run on the 2026 test days.
#   python3 -m src.final        rehearsal: the same code on the validation days
#   python3 -m src.final test   the real thing, works only once
# The choice was made before the run: LightGBM with the settings from Day 15.
RESULT = Path("results/test.csv")
FOREST = {"min_leaf": 10, "max_features": 0.5}
NAMES = ["persistence", "cams", "linear_no_weather", "forest", "mlp_average", "boosting"]

def forecast(before, rows):
    rows = rows.copy()
    complete = before.dropna(subset=FEATURES)
    rows["persistence"] = rows["lag_1"]
    rows["linear_no_weather"] = fit_linear(complete, NO_WEATHER).predict(rows[NO_WEATHER])
    rows["forest"] = fit_forest(complete, FEATURES, **FOREST).predict(rows[FEATURES])
    rows["mlp_average"] = fit_average(complete, FEATURES).predict(rows[FEATURES])
    rows["boosting"] = fit_boosting(before, FEATURES, **SETTINGS).predict(rows[FEATURES])
    return rows

def gain_range(rows, name, tries=2000):
    gain = (rows["persistence"] - rows["pm25"]).abs() - (rows[name] - rows["pm25"]).abs()
    weeks = gain.groupby(rows["date"].dt.to_period("W")).agg(["sum", "count"]).to_numpy()
    picks = np.random.default_rng(0).integers(len(weeks), size=(tries, len(weeks)))
    totals = weeks[picks].sum(axis=1)
    return np.percentile(totals[:, 0] / totals[:, 1], [2.5, 97.5])

if __name__ == "__main__":
    real_run = sys.argv[1:] == ["test"]
    if real_run and RESULT.exists():
        sys.exit("The test days were already scored once. The result is in results/test.csv.")

    days = load_days()
    parts = list(split(days))
    start = VAL_START
    if real_run:
        parts.append(test_part(days))
        start = TEST_START
    table = add_features(pd.concat(parts)).dropna(subset=["pm25"])
    table = table.merge(load_cams(), on=["city", "date"], how="left")
    before = table[table["date"] < start]
    after = table[table["date"] >= start]
    rows = forecast(before, after.dropna(subset=FEATURES + ["cams"]))
    print("TEST RUN" if real_run else "Rehearsal on validation")
    print(f"Trained on {len(before)} days before {start.date()}, scored on {len(rows)} of the {len(after)} days after\n")

    scores = score_table(rows, NAMES)
    overall = scores[scores["city"] == "All cities"].set_index("model")[["mae", "rmse", "category_acc"]]
    overall["bias"] = [(rows[name] - rows["pm25"]).mean() for name in NAMES]
    print(overall.round(3).to_string())
    low, high = gain_range(rows, "boosting")
    gain = overall.loc["persistence", "mae"] - overall.loc["boosting", "mae"]
    print(f"\nLightGBM's MAE is {gain:.2f} lower than persistence's (95% range {low:.2f} to {high:.2f})")

    known = after.dropna(subset=["lag_1"])
    model = fit_boosting(before, FEATURES, **SETTINGS)
    print(f"With the days that have gaps ({len(known)} days): persistence {mae(known['pm25'], known['lag_1']):.2f}, LightGBM {mae(known['pm25'], model.predict(known[FEATURES])):.2f}")

    if real_run:
        scores.round(3).to_csv(RESULT, index=False)
        columns = ["city", "date", "n_stations", "lag_1", "pm25"] + NAMES
        rows[columns].to_csv("data/processed/test_forecasts.csv", index=False, float_format="%.2f")
    report(rows)
