import pandas as pd

from src.errors import alarms, breakdown

def test_breakdown_by_hand():
    rows = pd.DataFrame({
        "city": ["A", "A", "B"],
        "pm25": [10.0, 20.0, 100.0],
        "persistence": [12.0, 26.0, 90.0],
        "boosting": [7.0, 23.0, 100.0],
    })
    table = breakdown(rows, rows["city"])
    assert list(table["days"]) == [2, 1]
    assert list(table["real"]) == [15, 100]
    assert list(table["persistence_mae"]) == [4, 10]
    assert list(table["persistence_bias"]) == [4, -10]
    assert list(table["boosting_mae"]) == [3, 0]
    assert list(table["boosting_bias"]) == [0, 0]

def test_alarms_by_hand():
    rows = pd.DataFrame({
        "pm25": [130.0, 300.0, 120.0, 50.0],
        "persistence": [125.0, 90.0, 121.0, 40.0],
        "boosting": [121.0, 200.0, 100.0, 60.0],
    })
    table = alarms(rows, 120)
    assert list(table.loc["persistence"]) == [2, 1, 1, 1]
    assert list(table.loc["boosting"]) == [2, 2, 0, 0]
