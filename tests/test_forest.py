import numpy as np
import pandas as pd

from src.forest import fit_forest
from src.linear import fit_linear


def test_forest_learns_a_jump_that_a_line_cannot():
    lag_1 = np.arange(0, 100, 0.5)
    rows = pd.DataFrame({"lag_1": lag_1, "pm25": np.where(lag_1 < 50, 20.0, 80.0)})
    new = pd.DataFrame({"lag_1": [25.0, 75.0]})
    forest = fit_forest(rows, ["lag_1"]).predict(new)
    line = fit_linear(rows, ["lag_1"]).predict(new)
    assert np.allclose(forest, [20, 80], atol=1)
    assert not np.allclose(line, [20, 80], atol=1)

def test_same_days_give_the_same_forest():
    rng = np.random.default_rng(0)
    rows = pd.DataFrame(rng.normal(size=(200, 3)), columns=["a", "b", "c"])
    rows["pm25"] = 10 * rows["a"] + rng.normal(size=200)
    first = fit_forest(rows, ["a", "b", "c"]).predict(rows[["a", "b", "c"]])
    second = fit_forest(rows, ["a", "b", "c"]).predict(rows[["a", "b", "c"]])
    assert np.allclose(first, second)
