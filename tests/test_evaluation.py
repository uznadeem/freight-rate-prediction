import numpy as np
import pandas as pd
import pytest

from src.evaluation import evaluate_validation, familiarity_masks, regression_metrics


def test_metric_values_and_percentage_units():
    metrics = regression_metrics([100, 200, 300], [110, 180, 330])
    assert metrics == pytest.approx({
        "n": 3, "mae": 20, "rmse": np.sqrt(1400 / 3), "mape_pct": 10, "r2": 0.93,
    })


def test_undefined_metrics():
    assert regression_metrics([], []) == dict(n=0, mae=None, rmse=None, mape_pct=None, r2=None)
    assert regression_metrics([12], [10])["r2"] is None
    assert regression_metrics([10, 10], [9, 9])["r2"] is None
    assert regression_metrics([0, 10], [1, 10])["mape_pct"] is None


def test_geographic_subgroups_use_only_training_and_preserve_row_alignment():
    train = pd.DataFrame({"pickup": ["A", "B"], "delivery": ["B", "C"]})
    validation = pd.DataFrame({
        "pickup": ["A", "B", "X", "C"], "delivery": ["B", "A", "A", "X"],
        "posted_rate": [100, 200, 300, 400],
    }, index=[2, 7, 2, 9])
    masks = familiarity_masks(train, validation)
    assert masks.index.equals(validation.index)
    assert masks.seen_route.tolist() == [True, False, False, False]
    assert masks.unseen_route.tolist() == [False, True, True, True]
    assert masks.unseen_city.tolist() == [False, False, True, True]
    predictions = pd.Series([95, 190, 320, 440], index=validation.index)
    scores = evaluate_validation(train, validation, predictions)
    expected = {"overall": (4, 75 / 4), "seen_route": (1, 5), "unseen_route": (3, 70 / 3),
                "unseen_city": (2, 30)}
    for group, (size, mae) in expected.items():
        assert scores[group]["n"] == size
        assert scores[group]["mae"] == pytest.approx(mae)


def test_empty_geographic_subgroups_have_null_scores():
    train = pd.DataFrame({"pickup": ["A"], "delivery": ["B"], "posted_rate": [30]})
    scores = evaluate_validation(train, train.copy(), pd.Series([32]))
    for group in ["unseen_route", "unseen_city"]:
        assert scores[group] == dict(n=0, mae=None, rmse=None, mape_pct=None, r2=None)


def test_rejects_misalignment_or_invalid_metrics_input():
    with pytest.raises(ValueError, match="indices"):
        regression_metrics(pd.Series([2, 3]), pd.Series([3, 2], index=[1, 0]))
    with pytest.raises(ValueError, match="one-dimensional"):
        regression_metrics([2, 3], [3])
    with pytest.raises(ValueError, match="finite"):
        regression_metrics([2, 3], [3, np.inf])
