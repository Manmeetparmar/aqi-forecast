import numpy as np
import pandas as pd

from src.features import FEATURES
from src.tune import BLOCKS, folds, log_run

def test_each_block_is_forecast_only_from_days_before_it():
    dates = pd.date_range("2020-01-01", "2025-06-30")
    rows = pd.DataFrame(1.0, index=range(len(dates)), columns=FEATURES + ["pm25"])
    rows["date"] = dates
    rows.loc[::10, "lag_1"] = np.nan
    parts = list(folds(rows))
    assert len(parts) == len(BLOCKS)
    for (start, end), (before, block) in zip(BLOCKS, parts):
        assert before["date"].max() < block["date"].min()
        assert block["date"].min() == pd.Timestamp(start)
        assert block["date"].max() < pd.Timestamp(end)
        assert before["lag_1"].isna().any()
        assert block[FEATURES].notna().all().all()

def test_every_run_adds_one_line(tmp_path):
    path = tmp_path / "runs.csv"
    log_run("forest", {"trees": 50}, [10.0, 12.0, 14.0], path)
    log_run("forest", {"trees": 100}, [9.0, 11.0, 13.0], path)
    runs = pd.read_csv(path)
    assert list(runs["settings"]) == ["trees=50", "trees=100"]
    assert list(runs["cv_mae"]) == [12.0, 11.0]
