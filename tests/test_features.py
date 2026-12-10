import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_index_equal, assert_series_equal

from src.features import build_features
from src.preprocessing import FreightPreprocessor


CORE = ["pickup", "delivery", "distance", "equipment", "weight", "route",
        "day_of_week", "day_of_month", "month", "day_of_year", "is_weekend"]
EXTENDED = CORE + ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "market_index"]


@pytest.fixture
def loads():
    return pd.DataFrame({
        "load_id": ["L4", "L1", "L3", "L2"],
        "pickup": pd.Categorical(["Lexington", "Fort Wayne", "New City", "Chicago"]),
        "delivery": ["Fort Wayne", "Lexington", "Chicago", "New City"],
        "distance": [360.0, 363.0, 90.5, 89.0],
        "equipment": pd.Categorical(["Dry Van", "Dry Van", "New Equipment", "Flatbed"]),
        "weight": [32_000, 47_500, 23_000, 39_000],
        "date": pd.to_datetime(["2024-02-29", "2024-12-31", "2025-11-01", "2025-11-02"]),
        "pickup_lat": [38.0, 41.0, 35.0, 42.0], "pickup_lon": [-84.0, -85.0, -91.0, -88.0],
        "delivery_lat": [41.0, 38.0, 42.0, 35.0], "delivery_lon": [-85.0, -84.0, -88.0, -91.0],
        "market_index": [1.04, 0.98, 1.2, 1.1], "quote_signal": [2.12, 1.94, 2.8, 1.7],
        "posted_rate": [700.0, 890.0, 395.0, 210.0], "predicted_rate": [None] * 4,
    }, index=pd.Index([9, 2, 9, 1], name="original_row"))


def test_directional_routes_and_unseen_labels(loads):
    features = build_features(loads)
    assert features.route.tolist() == [
        "Lexington → Fort Wayne", "Fort Wayne → Lexington",
        "New City → Chicago", "Chicago → New City",
    ]
    for field in ["pickup", "delivery", "equipment"]:
        assert_series_equal(features[field], loads[field])


def test_route_separator_inside_city_does_not_merge_routes(loads):
    unusual = loads.iloc[:2].assign(pickup=["A → B", "A"], delivery=["C", "B → C"])
    assert build_features(unusual).route.nunique() == 2


def test_calendar_values_and_weekend_boundaries(loads):
    # Include Friday, Monday, and New Year's Day in addition to the fixture's leap dates.
    dates = ["2024-02-29", "2024-12-31", "2025-01-01", "2025-10-31",
             "2025-11-01", "2025-11-02", "2025-11-03"]
    calendar_loads = loads.iloc[[0] * len(dates)].assign(date=pd.to_datetime(dates))
    result = build_features(calendar_loads)
    expected = pd.DataFrame({
        "day_of_week": [3, 1, 2, 4, 5, 6, 0],
        "day_of_month": [29, 31, 1, 31, 1, 2, 3],
        "month": [2, 12, 1, 10, 11, 11, 11],
        "day_of_year": [60, 366, 1, 304, 305, 306, 307],
        "is_weekend": [0, 0, 0, 0, 1, 1, 0],
    }, dtype="int32", index=calendar_loads.index)
    assert_frame_equal(result[expected.columns], expected)


@pytest.mark.parametrize("feature_set, columns", [("core", CORE), ("extended", EXTENDED)])
def test_default_schema_order_and_input_preservation(loads, feature_set, columns):
    shuffled = loads.iloc[:, ::-1].copy()
    original = shuffled.copy(deep=True)
    features = build_features(shuffled, feature_set)

    assert features.columns.tolist() == columns
    assert_index_equal(features.index, original.index, exact=True)
    supplied = [column for column in columns if column in original]
    assert_frame_equal(features[supplied], original[supplied], check_exact=True)
    assert_frame_equal(features, build_features(loads, feature_set))
    assert_frame_equal(shuffled, original)


@pytest.mark.parametrize("feature_set", ["core", "extended"])
def test_experimental_quote_is_appended_unchanged(loads, feature_set):
    default = build_features(loads, feature_set)
    experimental = build_features(loads, feature_set, include_quote_signal=True)
    assert experimental.columns.tolist() == [*default.columns, "quote_signal"]
    assert_frame_equal(experimental[default.columns], default)
    assert_series_equal(experimental.quote_signal, loads.quote_signal, check_exact=True)


def test_december_core_after_preprocessing():
    training = pd.DataFrame({"weight": [20_000, 30_000], "market_index": [.8, 1.2]})
    cleaner = FreightPreprocessor().fit(training)
    december = pd.DataFrame({
        "pickup": ["Lexington"], "delivery": ["Fort Wayne"], "distance": [360],
        "equipment": ["Dry Van"], "weight": [32_000], "date": ["2025-12-01"],
        "predicted_rate": [None],
    })
    cleaned = cleaner.transform(december)
    features = build_features(cleaned)
    assert features.columns.tolist() == CORE
    assert features.iloc[0].tolist() == [
        "Lexington", "Fort Wayne", 360, "Dry Van", 32_000, "Lexington → Fort Wayne", 0, 1, 12, 335, 0,
    ]
    with pytest.raises(ValueError, match="pickup_lat, pickup_lon, delivery_lat, delivery_lon, market_index"):
        build_features(cleaned, "extended")


@pytest.mark.parametrize("column, feature_set, quote", [
    ("pickup", "core", False), ("date", "core", False), ("market_index", "extended", False),
    ("quote_signal", "core", True), ("quote_signal", "extended", True),
])
def test_missing_requested_columns(loads, column, feature_set, quote):
    with pytest.raises(ValueError, match=f"Missing columns.*{column}"):
        build_features(loads.drop(columns=column), feature_set, include_quote_signal=quote)


def test_invalid_feature_options(loads):
    with pytest.raises(ValueError, match="feature_set.*'core' or 'extended'"):
        build_features(loads, "unknown")
    with pytest.raises(TypeError, match="include_quote_signal"):
        build_features(loads, include_quote_signal="false")


@pytest.mark.parametrize("date", ["2025-01-01", pd.NaT])
def test_date_must_come_from_preprocessing(loads, date):
    with pytest.raises(ValueError, match="date.*FreightPreprocessor"):
        build_features(loads.assign(date=date))
