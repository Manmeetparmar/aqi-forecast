import numpy as np
import pandas as pd

from src.split import split,load_days

# CPCB National AQI for PM2.5 (24-hour average, in µg/m³).
# Each limit is the top of a category: up to 30 is Good, up to 60 Satisfactory, and so on.
LIMITS = [30, 60, 90, 120, 250]
CATEGORIES = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]

def to_arrays(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if actual.shape != predicted.shape:
        raise ValueError(f"different sizes: {actual.shape} and {predicted.shape}")
    if np.isnan(actual).any() or np.isnan(predicted).any():
        raise ValueError("missing values (NaN)")
    return actual, predicted

def mae(actual, predicted):
    actual, predicted = to_arrays(actual, predicted)
    return float(np.mean(np.abs(predicted - actual)))

def rmse(actual, predicted):
    actual, predicted = to_arrays(actual, predicted)
    return float(np.sqrt(np.mean((predicted - actual)**2)))

def category(pm25):
    pm25 = np.asarray(pm25, dtype=float)
    if np.isnan(pm25).any():
        raise ValueError("missing values (NaN)")
    index = np.searchsorted(LIMITS, pm25, side="left")
    return np.array(CATEGORIES)[index]

def category_accuracy(actual, predicted):
    actual, predicted = to_arrays(actual, predicted)
    return float(np.mean(category(actual) == category(predicted)))

def score(actual, predicted):
    return {
        "mae": mae(actual, predicted),
        "rmse": rmse(actual, predicted),
        "category_acc": category_accuracy(actual, predicted),
    }

if __name__ == "__main__":
    train, val = split(load_days())

    shares = pd.DataFrame({
        "train": pd.Series(category(train["pm25"])).value_counts(normalize=True),
        "val": pd.Series(category(val["pm25"])).value_counts(normalize=True),
    }).reindex(CATEGORIES).fillna(0)
    print("Share of days in each AQI category (%)")
    print((100 * shares).round(1))

    guess = train["pm25"].median()
    result = score(val["pm25"], np.full(len(val), guess))
    print(f"\nAlways forecasting {guess:.1f} (the train median), scored on val:")
    print(f"MAE {result['mae']:.1f}  RMSE {result['rmse']:.1f}  category right {100 * result['category_acc']:.1f}%")
