import json

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from src.advanced_experiments import _run, chronological_folds, fit_experiment, specifications
from src.advanced_features import (
    EARTH_RADIUS_MILES, ExperimentalPricing, HistoricalPricing, after_warmup,
    geographic_terms, recent_rows, recency_weights, region_labels,
)
from src.baseline import CORE_INPUTS
from src.models import EXTENDED_INPUTS
from src.pricing_models import StructuredPricing


def loads():
    dates = pd.date_range("2025-01-01", "2025-10-31")
    i = np.arange(len(dates))
    distance = 220 + (i * 53) % 1600
    return pd.DataFrame({
        "date": dates, "pickup": np.take(["A", "B", "C"], i % 3),
        "delivery": np.take(["D", "E"], (i // 3) % 2),
        "equipment": np.take(["Dry Van", "Flatbed", "Reefer"], i % 3),
        "weight": 20_000 + i * 40, "distance": distance,
        "pickup_lat": 32 + i % 3, "pickup_lon": -87 + i % 3,
        "delivery_lat": 39 + i % 2, "delivery_lon": -83 + i % 2,
        "market_index": .9 + i % 5 / 10,
        "posted_rate": (distance * 1.6 + 150 + i % 3 * 7) * (1 + i % 5 / 20),
    }, index=i[::-1])


def test_expanding_folds_preserve_boundaries_and_all_evaluation_rows():
    data = loads()
    folds = list(chronological_folds(data))
    assert [(len(t), len(v)) for _, t, v in folds] == [(120, 61), (181, 62), (243, 61)]
    for _, train, validation in folds:
        assert train.date.max() < validation.date.min()
        assert set(train.index).isdisjoint(validation.index)
    actual = pd.concat([val for _, _, val in folds])
    assert_frame_equal(actual, data.loc[data.date.ge("2025-05-01")])


def test_training_recency_decay_and_cutoff():
    dates = pd.Series(pd.to_datetime(["2025-01-01", "2025-01-31", "2025-03-02", "2025-04-01"]))
    weights = recency_weights(dates, 30)
    np.testing.assert_allclose(weights / weights.iloc[-1], [.125, .25, .5, 1])
    assert weights.mean() == pytest.approx(1)
    assert len(recent_rows(pd.DataFrame({"date": dates}), 90)) == 3


def test_geometry_has_units_directions_regions_and_zero_guard():
    trips = pd.DataFrame({
        "pickup_lat": [0, 0, 10], "pickup_lon": [1, 0, 30],
        "delivery_lat": [0, 0, 10], "delivery_lon": [0, 1, 30],
        "distance": [90, 90, 120],
    })
    geometry = geographic_terms(trips)
    assert geometry.haversine_miles.tolist() == pytest.approx([EARTH_RADIUS_MILES * np.pi / 180] * 2 + [0])
    assert geometry.signed_lon_delta.tolist() == [-1, 1, 0]
    assert geometry.abs_lon_delta.tolist() == [1, 1, 0]
    assert geometry.bearing_sin.tolist() == pytest.approx([-1, 1, 0])
    assert geometry.road_to_haversine.iloc[2] == geometry.bearing_cos.iloc[2] == 0
    assert geometry.near_coincident.tolist() == [0, 0, 1]
    assert np.isfinite(geometry).all().all()
    assert region_labels(trips).pickup_region.iloc[2] == "2/3"


@pytest.mark.parametrize(("name", "coordinates", "market", "squared"), [
    ("coordinates_only", True, False, False), ("market_only", False, True, True),
    ("extended_first_order", True, True, False),
])
def test_ablation_excludes_feature_inputs_and_interactions(name, coordinates, market, squared):
    data = loads().head(50)
    config = specifications()[name]
    model = ExperimentalPricing(**config["features"]).fit(data)
    features = model.feature_names_
    assert ("pickup_lat/100" in features) == coordinates
    assert ("m" in features) == market
    assert ("m^2" in features) == squared
    assert ("d*m*pickup_lat/100" in features) == (coordinates and market)
    assert ("Dry Van*d*m" in features) == market
    assert ("market_index" in model.inputs) == market
    assert ("pickup_lat" in model.inputs) == coordinates


@pytest.mark.parametrize("schema", ["core", "extended"])
def test_models_fit_only_training_and_predict_on_required_schema(schema):
    _, training, validation = next(chronological_folds(loads()))
    original = training.copy(deep=True)
    columns = CORE_INPUTS + (EXTENDED_INPUTS if schema == "extended" else [])
    query = validation[columns].assign(pickup="Unseen", weight=np.nan)
    model = StructuredPricing(schema).fit(training, sample_weight=recency_weights(training.date, 30))
    before = model.scaler_.scale_.copy()
    predictions = model.predict(query)
    assert predictions.index.equals(query.index)
    assert predictions.gt(0).all() and np.isfinite(predictions).all()
    assert model.cleaner_.weight_median_ == training.weight.median()
    assert "Unseen" not in model.encoder_.categories_[0]
    np.testing.assert_array_equal(before, model.scaler_.scale_)
    assert_frame_equal(training, original)


def test_history_excludes_own_same_day_and_future_targets_and_freezes_validation():
    train = pd.DataFrame({
        "date": pd.to_datetime(["2025-01-02", "2025-01-01", "2025-01-02", "2025-01-03"]),
        "pickup": ["A"] * 4, "delivery": ["B"] * 4, "equipment": ["Dry Van"] * 4,
        "distance": [100] * 4, "posted_rate": [500, 300, 700, 900],
    }, index=[8, 2, 4, 9])
    transformed = HistoricalPricing().fit_transform(train)
    assert transformed.loc[[8, 4], "global_rpm"].tolist() == [3, 3]
    assert transformed.loc[[8, 4], "route_equipment_count"].tolist() == [1, 1]
    assert transformed.loc[9, "global_rpm"] == 5
    changed = train.copy()
    changed.loc[[8, 4, 9], "posted_rate"] = 10_000
    revised = HistoricalPricing().fit_transform(changed)
    assert_frame_equal(transformed.loc[[8, 4, 2]], revised.loc[[8, 4, 2]])
    history = HistoricalPricing()
    history.fit_transform(train)
    query = train.head(2).assign(date=pd.Timestamp("2025-02-01"), pickup="X", delivery="Y",
                                 equipment="Unknown", posted_rate=500_000)
    predicted_history = history.transform(query)
    assert_frame_equal(predicted_history, history.transform(query.drop(columns="posted_rate")))
    assert predicted_history.global_rpm.tolist() == [6, 6]
    assert predicted_history.route_equipment_rpm.tolist() == [6, 6]
    assert predicted_history.route_equipment_count.tolist() == [0, 0]
    with pytest.raises(ValueError, match="after the last training date"):
        history.transform(train.drop(columns="posted_rate"))


def test_recent_history_drops_old_observations_and_matched_warmup_rows():
    train = loads().head(120)
    recent = HistoricalPricing(90)
    history = recent.fit_transform(train)
    assert history.global_count.iloc[-1] == 90
    query = train.iloc[-1:].assign(date=train.date.max() + pd.Timedelta(1, unit="D"))
    assert recent.transform(query).global_count.iloc[0] == 90
    _, t, v = next(chronological_folds(loads()))
    specs = specifications()
    _, history_fit, _ = fit_experiment(specs["core_history"], t, v)
    _, matched_fit, _ = fit_experiment(specs["core_warmup_reference"], t, v)
    assert history_fit.index.equals(after_warmup(t).index)
    assert history_fit.index.equals(matched_fit.index)


def test_consistent_metrics_include_every_fold_and_partition():
    splits = list(chronological_folds(loads()))
    result = _run("core", specifications()["core"], splits)
    assert result["pooled"]["overall"]["n"] == 184
    for key, _, val in splits:
        score = result["folds"][key]
        assert score["overall"]["n"] == len(val)
        assert score["raw_nonfinite"] == score["raw_nonpositive"] == 0
        assert sum(group["n"] for group in score["groups"]["equipment"].values()) == len(val)
        assert sum(group["n"] for group in score["groups"]["price_tail"].values()) == len(val)
    assert result["pooled"]["overall"]["worst_shares"]["1"]["n"] == 2
    json.dumps(result, allow_nan=False)
