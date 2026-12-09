import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_series_equal

from src.preprocessing import FreightPreprocessor


@pytest.fixture
def training():
    return pd.DataFrame({
        "weight": [20_000, 30_001, 34_000, 47_500, None, -100, 0],
        "market_index": [0.8, None, 1.4, 1.1, None, None, None],
        "date": ["2025-10-31"] * 7,
    })


def test_fit_uses_valid_training_values_without_mutating_input(training):
    original = training.copy(deep=True)
    cleaner = FreightPreprocessor().fit(training)

    assert cleaner.weight_median_ == 32_000.5
    assert cleaner.market_index_median_ == 1.1
    assert_frame_equal(training, original)


def test_transform_imputes_from_fit_and_preserves_observations(training):
    cleaner = FreightPreprocessor().fit(training)
    loads = pd.DataFrame({
        "weight": pd.array([None, -75, 0, 47_500, 45_000], dtype="Int64"),
        "market_index": [None, 4.0, 6.0, None, 8.0],
        "date": ["2025-11-01"] * 5,
    }, index=[8, 3, 8, 1, 5])
    original = loads.copy(deep=True)

    cleaned = cleaner.transform(loads)

    expected = original.assign(
        weight=[32_000.5, 32_000.5, 32_000.5, 47_500.0, 45_000.0],
        market_index=[1.1, 4.0, 6.0, 1.1, 8.0],
        date=pd.to_datetime(original.date),
    )
    assert_frame_equal(cleaned, expected, check_exact=True)
    assert_frame_equal(loads, original)
    assert_frame_equal(cleaner.transform(cleaned), expected, check_exact=True)


def test_preserves_ids_targets_route_labels_signals_and_row_order(training):
    loads = pd.DataFrame({
        "load_id": ["TE-000007", "TE-000002"],
        "pickup": ["New Pickup", "Chicago"],
        "delivery": ["New Delivery", "St. Louis"],
        "equipment": ["New Equipment", "Dry Van"],
        "distance": [2_829.8, 70.0],
        "pickup_lat": [40.1, 32.8], "pickup_lon": [-88.4, -117.2],
        "delivery_lat": [28.4, 39.0], "delivery_lon": [-83.5, -90.0],
        "weight": [47_500, 17_000],
        "date": ["2025-12-09", "2025-11-01"],
        "quote_signal": [1.33, 2.49],
        "posted_rate": [25_533.0, 57.22],
    }, index=[12, 4])
    cleaner = FreightPreprocessor().fit(
        training.assign(pickup="Lexington", delivery="Fort Wayne", equipment="Dry Van")
    )

    expected = loads.assign(date=pd.to_datetime(loads.date))
    assert_frame_equal(cleaner.transform(loads), expected, check_exact=True)


def test_reduced_december_schema(training):
    december = pd.DataFrame({
        "pickup": ["Lexington"], "delivery": ["Fort Wayne"], "distance": [360],
        "equipment": ["Dry Van"], "weight": [32_000], "date": ["2025-12-01"],
        "predicted_rate": [np.nan],
    })
    cleaned = FreightPreprocessor().fit(training).transform(december)
    assert_frame_equal(cleaned, december.assign(date=pd.to_datetime(december.date)))


@pytest.mark.parametrize("bad_date", ["2025-02-30", "unknown", None])
def test_invalid_or_missing_date_reports_row_and_format(training, bad_date):
    loads = pd.DataFrame({"weight": [1], "date": [bad_date]}, index=["bad-row"])
    cleaner = FreightPreprocessor().fit(training)
    with pytest.raises(ValueError, match="date at index 'bad-row'.*YYYY-MM-DD"):
        cleaner.transform(loads)


def test_transform_requires_fit(training):
    with pytest.raises(RuntimeError, match="fit"):
        FreightPreprocessor().transform(training)


@pytest.mark.parametrize("field, values", [
    ("weight", [np.nan, -1, 0]),
    ("market_index", [np.nan, np.nan, np.nan]),
])
def test_fit_requires_an_observation_for_each_median(training, field, values):
    cleaner = FreightPreprocessor().fit(training)
    unusable = training.head(3).assign(**{field: values})
    with pytest.raises(ValueError, match=f"{field}.*no valid training values"):
        cleaner.fit(unusable)
    assert (cleaner.weight_median_, cleaner.market_index_median_) == (32_000.5, 1.1)


def test_fit_without_market_index_cannot_impute_it_later(training):
    cleaner = FreightPreprocessor().fit(training)
    cleaner.fit(training.drop(columns="market_index"))
    assert cleaner.market_index_median_ is None
    observed = training.assign(market_index=5.0)
    assert_series_equal(cleaner.transform(observed).market_index, observed.market_index)
    with pytest.raises(ValueError, match="fit received no market_index"):
        cleaner.transform(training)


def test_nonfinite_values_are_excluded_from_both_medians_and_replaced(training):
    loads = training.iloc[:3].assign(weight=[np.inf, 5.0, -np.inf], market_index=[-np.inf, np.inf, 1.0])
    cleaned = FreightPreprocessor().fit(loads).transform(loads)
    assert cleaned.weight.tolist() == [5.0, 5.0, 5.0]
    assert cleaned.market_index.tolist() == [1.0, 1.0, 1.0]
