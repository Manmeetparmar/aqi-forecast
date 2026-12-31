from pathlib import Path

import lightgbm
import pandas as pd

from src.boosting import fit_boosting
from src.cities import SETTINGS
from src.database import connect
from src.features import FEATURES, add_features
from src.metrics import mae
from src.split import split, load_days, VAL_START
from src.load_history import city_days

# Trains the two live models on every day in the database and saves them.
# At 6 AM the newest complete day is yesterday: today is 1 day ahead of it, tomorrow is 2.
AHEAD = {"today": 1, "tomorrow": 2}
FOLDER = Path("models")

def make_table(days, ahead):
    days = days.assign(date=pd.to_datetime(days["date"]))
    return add_features(days, ahead).dropna(subset=["pm25"])

def save_model(model, name, folder=FOLDER):
    folder.mkdir(exist_ok=True)
    model.booster_.save_model(folder / f"{name}.txt")

def load_model(name, folder=FOLDER):
    return lightgbm.Booster(model_file=folder / f"{name}.txt")

if __name__ == "__main__":
    print("Check on validation: trained before July 2025, scored on July to December 2025")
    old_days = pd.concat(split(load_days()))
    for name, ahead in AHEAD.items():
        table = make_table(old_days, ahead)
        before = table[table["date"] < VAL_START]
        rows = table[table["date"] >= VAL_START].dropna(subset=["lag_1"])
        model = fit_boosting(before, FEATURES, **SETTINGS)
        same = mae(rows["pm25"], rows["lag_1"])
        ours = mae(rows["pm25"], model.predict(rows[FEATURES]))
        print(f"{name:<9} {len(rows)} days: persistence {same:.2f}, LightGBM {ours:.2f} ({1 - ours / same:.0%} lower)")

    db = connect()
    days = city_days(db)
    db.close()
    print()
    for name, ahead in AHEAD.items():
        table = make_table(days, ahead)
        save_model(fit_boosting(table, FEATURES, **SETTINGS), name)
        print(f"Saved {FOLDER / name}.txt, trained on {len(table)} days up to {table['date'].max().date()}")
