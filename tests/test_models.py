import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from scipy.sparse import issparse

from src.baseline import CATEGORICAL
from src.features import build_features
from src.models import CONFIGS, EXTENDED_INPUTS, FreightRegressor, positive_predictions


@pytest.fixture
def loads():
    i = np.arange(90)
    distance = 120 + 4 * i
    frame = pd.DataFrame({
        "pickup": np.where(i % 2, "A", "B"), "delivery": np.where(i % 3, "C", "D"),
        "equipment": np.where(i % 2, "Dry Van", "Reefer"), "distance": distance,
        "weight": np.where(i % 5, 30_000 + i, np.nan),
        "date": pd.date_range("2025-01-01", periods=len(i)),
        "pickup_lat": 32 + i / 50, "pickup_lon": -88.0,
        "delivery_lat": 34.0, "delivery_lon": -83.0,
        "market_index": np.where(i % 7, 1 + i / 100, np.nan),
        "load_id": i, "posted_rate": distance * (2 + i % 5 / 10),
        "predicted_rate": -1, "quote_signal": "excluded",
    }, index=i[::-1])
    return frame


@pytest.mark.parametrize("name", CONFIGS)
@pytest.mark.parametrize("feature_set", ["core", "extended"])
def test_training_and_unseen_predictions(loads, name, feature_set):
    train = loads.copy(deep=True)
    model = FreightRegressor(name, feature_set).fit(train)
    query = loads.iloc[:4].drop(columns=["posted_rate", "load_id", "quote_signal"]).assign(
        pickup="New city", equipment="New equipment", weight=[np.nan, 25, 90, 55], market_index=7.5,
    )
    if feature_set == "core":
        query = query.drop(columns=EXTENDED_INPUTS)
    before = query.copy(deep=True)
    result = model.predict(query)
    assert result.index.equals(query.index)
    assert (np.isfinite(result) & result.gt(0)).all()
    assert_frame_equal(before, query)
    assert_frame_equal(train, loads)
    assert model.preprocessor_.weight_median_ == loads.weight.median()
    if feature_set == "extended":
        assert model.preprocessor_.market_index_median_ == loads.market_index.median()
        assert set(EXTENDED_INPUTS) <= set(model.feature_names_)
    else:
        assert model.preprocessor_.market_index_median_ is None
        assert set(EXTENDED_INPUTS).isdisjoint(model.feature_names_)
    assert {"date", "posted_rate", "rate_per_mile", "load_id", "predicted_rate", "quote_signal"}.isdisjoint(
        model.feature_names_
    )
    if name == "catboost":
        assert model.estimator_.feature_names_ == model.feature_names_
        assert model.estimator_.get_cat_feature_indices() == [
            j for j, field in enumerate(model.feature_names_) if field in CATEGORICAL
        ]
    else:
        encoder = model.estimator_.named_steps["encode"].named_transformers_["categories"]
        assert set(encoder.categories_[0]) == set(loads.pickup)
        assert set(encoder.categories_[2]) == set(loads.equipment)


@pytest.mark.parametrize("name", ["random_forest", "hist_gradient_boosting"])
def test_high_cardinality_and_unknown_route_handling(loads, name):
    train = pd.concat([loads] * 4, ignore_index=True)
    train["pickup"] = [f"City-{i}" for i in range(len(train))]
    model = FreightRegressor(name, "core").fit(train)
    design = model.estimator_.named_steps["encode"]
    features = build_features(model.preprocessor_.transform(train[model.input_columns]))
    encoded = design.transform(features)
    if name == "random_forest":
        assert issparse(encoded)
        assert encoded.shape[1] <= 4 * 64 + 7
    else:
        assert np.max(encoded[:, :4]) < 128
        assert model.estimator_.named_steps["regression"].is_categorical_[:4].all()
        unseen = features.iloc[:1].assign(pickup="New", route="New → C")
        assert np.isnan(design.transform(unseen)[0, [0, 3]]).all()


def test_per_mile_fit_and_conversion_match_independent_target_construction(loads):
    query = loads.iloc[:7].assign(distance=np.linspace(70, 760, 7))
    per_mile = FreightRegressor("hist_gradient_boosting", "core", "rate_per_mile").fit(loads)
    manual = FreightRegressor("hist_gradient_boosting", "core").fit(
        loads.assign(posted_rate=loads.posted_rate / loads.distance)
    )
    np.testing.assert_allclose(per_mile.predict_raw(query), manual.predict_raw(query) * query.distance)
    with pytest.raises(ValueError, match="distance"):
        per_mile.predict_raw(query.assign(distance=0))


def test_floor_and_invalid_prediction_policy():
    assert positive_predictions(pd.Series([-1, 0, .005, 2])).tolist() == [.01, .01, .005, 2]
    with pytest.raises(ValueError, match="nonfinite"):
        positive_predictions(pd.Series([np.nan, 12]))
