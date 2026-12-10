import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_series_equal

from src.baseline import LinearBaseline, fit_rate_per_mile, predict_rate_per_mile, run_experiment


@pytest.fixture
def training():
    return pd.DataFrame({
        "pickup": ["A", "A", "B", "B"], "delivery": ["B", "B", "A", "A"],
        "equipment": ["Dry Van", "Reefer", "Dry Van", "Reefer"],
        "distance": [100, 200, 300, 400], "weight": [10_000, 20_000, None, -100],
        "date": ["2025-01-01", "2025-02-03", "2025-04-04", "2025-06-30"],
        "posted_rate": [300, 800, 600, 400],
    }, index=[7, 5, 9, 2])


def test_rate_per_mile_uses_median_of_training_ratios(training):
    original = training.copy(deep=True)
    median = fit_rate_per_mile(training)
    assert median == 2.5  # Individual ratios are 3, 4, 2 and 1.
    query = pd.DataFrame({"distance": [50, 150], "posted_rate": [999, 999]}, index=[3, 1])
    predicted = predict_rate_per_mile(query, median)
    assert_series_equal(predicted, pd.Series([125.0, 375.0], index=query.index, name="predicted_rate"))
    assert_frame_equal(training, original)


@pytest.mark.parametrize("bad", [0, -1, np.nan, np.inf])
def test_reference_rejects_invalid_distances_or_targets(training, bad):
    with pytest.raises(ValueError, match="distance"):
        predict_rate_per_mile(training.assign(distance=bad), 2)
    with pytest.raises(ValueError, match="posted_rate"):
        fit_rate_per_mile(training.assign(posted_rate=bad))


def test_linear_uses_training_only_and_handles_reduced_schema_and_new_categories(training):
    original = training.copy(deep=True)
    model = LinearBaseline().fit(training)
    # Same seven columns as the December input. Includes categories never seen in training.
    query = pd.DataFrame({
        "pickup": ["A", "New city"], "delivery": ["New city", "A"], "distance": [360, 100],
        "equipment": ["Dry Van", "New equipment"], "weight": [None, 47_500],
        "date": ["2025-12-01", "2025-12-02"], "predicted_rate": [None, None],
    }, index=[8, 4])
    before = query.copy(deep=True)
    predicted = model.predict(query)
    assert predicted.index.equals(query.index)
    assert (np.isfinite(predicted) & predicted.gt(0)).all()
    assert model.preprocessor_.weight_median_ == 15_000
    assert model.preprocessor_.transform(query).weight.tolist() == [15_000, 47_500]
    categories = model.pipeline_.named_steps["encode"].named_transformers_["categories"].categories_
    assert [set(values) for values in categories] == [
        {"A", "B"}, {"A", "B"}, {"Dry Van", "Reefer"}, {"A → B", "B → A"},
    ]
    assert_series_equal(model.predict(query.assign(posted_rate=-999, market_index=100)), predicted)
    assert_frame_equal(training, original)
    assert_frame_equal(query, before)


def test_direct_linear_prediction_and_nonpositive_floor(training):
    simple = training.assign(pickup="A", delivery="B", equipment="Dry Van", date="2025-01-01",
                             weight=15_000, posted_rate=4 * training.distance - 300)
    model = LinearBaseline().fit(simple)
    query = simple.iloc[:2].assign(distance=[1, 101])
    assert model.predict_raw(query).tolist() == pytest.approx([-296, 104])
    assert model.predict(query).tolist() == pytest.approx([0.01, 104])


def test_experiment_uses_reserved_rows_only_for_split_metadata(tmp_path, training):
    validation = training.iloc[:2].assign(date=["2025-07-01", "2025-08-31"])
    reserved = training.iloc[:1].assign(date="2025-09-01", posted_rate=np.nan, distance=np.nan)
    path = tmp_path / "development.csv"
    pd.concat([reserved, validation, training]).to_csv(path, index=False)
    report = run_experiment(path)
    assert report["splits"]["reserved_internal_test"] == {
        "n": 1, "first_date": "2025-09-01", "last_date": "2025-09-01",
    }
    assert report["models"]["median_rate_per_mile"]["training_median_usd_per_mile"] == 2.5
    for model in report["models"].values():
        assert model["development_validation"]["overall"]["n"] == 2
        assert model["development_validation"]["seen_route"]["n"] == 2
        assert model["raw_nonfinite_count"] == 0
