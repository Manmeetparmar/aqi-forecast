import pytest

from src.metrics import mae, rmse, category, category_accuracy, score


def test_mae_and_rmse_by_hand():
    actual = [50, 60, 70, 80]
    predicted = [53, 56, 70, 80]  # errors: +3, -4, 0, 0
    assert mae(actual, predicted) == pytest.approx(1.75)  # (3 + 4) / 4
    assert rmse(actual, predicted) == pytest.approx(2.5)  # sqrt((9 + 16) / 4)

def test_perfect_forecast():
    days = [12, 45, 300]
    assert mae(days, days) == 0
    assert rmse(days, days) == 0
    assert category_accuracy(days, days) == 1

def test_rmse_punishes_one_big_miss():
    actual = [100, 100, 100, 100]
    steady = [105, 95, 105, 95]  # off by 5 every day
    one_big = [100, 100, 100, 120]  # right 3 days, off by 20 once
    assert mae(actual, steady) == pytest.approx(5)
    assert mae(actual, one_big) == pytest.approx(5)
    assert rmse(actual, steady) == pytest.approx(5)
    assert rmse(actual, one_big) == pytest.approx(10)  # sqrt(400 / 4)

@pytest.mark.parametrize("pm25, expected", [
    (0, "Good"),
    (30, "Good"),
    (30.5, "Satisfactory"),
    (60, "Satisfactory"),
    (61, "Moderate"),
    (90, "Moderate"),
    (91, "Poor"),
    (120, "Poor"),
    (121, "Very Poor"),
    (250, "Very Poor"),
    (251, "Severe"),
])
def test_category_edges(pm25, expected):
    assert category([pm25])[0] == expected

def test_category_accuracy_by_hand():
    actual = [25, 45, 95, 300]
    predicted = [35, 50, 119, 260]
    # Good vs Satisfactory: wrong, though only 10 off
    # Satisfactory, Poor, Severe: right, though the last is 40 off
    assert category_accuracy(actual, predicted) == 0.75

def test_score_has_all_three():
    actual = [50, 60, 70, 80]
    predicted = [53, 56, 70, 80]
    expected = {"mae": 1.75, "rmse": 2.5, "category_acc": 1.0}
    assert score(actual, predicted) == pytest.approx(expected)

def test_bad_input_raises():
    with pytest.raises(ValueError):
        mae([10, 20, 30], [10, 20])  # different lengths
    with pytest.raises(ValueError):
        mae([10, 20, 30], 20)  # one number, not one per day
    with pytest.raises(ValueError):
        rmse([10, float("nan")], [10, 20])  # missing value
    with pytest.raises(ValueError):
        category([float("nan")])  # would be called Severe without the check
