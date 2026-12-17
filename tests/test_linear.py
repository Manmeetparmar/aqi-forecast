import pandas as pd
import pytest

from src.features import FEATURES
from src.linear import FEATURE_SETS, fit_linear

def test_learns_a_known_rule():
    rows = pd.DataFrame({"lag_1": [10, 20, 30, 40, 50], "month": [1, 5, 2, 8, 3]})
    rows["pm25"] = 0.8 * rows["lag_1"] + 2 * rows["month"] + 5
    model = fit_linear(rows, ["lag_1", "month"])

    new_day = pd.DataFrame({"lag_1": [100], "month": [12]})
    assert model.predict(new_day)[0] == pytest.approx(0.8 * 100 + 2 * 12 + 5)

    scaler, regression = model[0], model[-1]
    assert (regression.coef_ / scaler.scale_).tolist() == pytest.approx([0.8, 2])

def test_models_only_use_checked_features():
    for name, columns in FEATURE_SETS.items():
        unchecked = set(columns) - set(FEATURES)
        assert not unchecked, f"{name} uses {unchecked}"
