import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_series_equal

from src.distance_models import (
    TARGETS, DistanceConfig, DistancePricing, DistanceSpecialists, ResidualCorrection, combined_weights,
    distance_partition, fixed_variable_terms, forward_residuals, per_mile_terms, reconstruct_price,
    transform_target,
)
from src.pricing_models import pricing_terms


def observations(n=110):
    rng = np.random.default_rng(42)
    distance = rng.uniform(120, 2500, n)
    equipment = rng.choice(["Dry Van", "Reefer", "Flatbed"], n)
    return pd.DataFrame({
        "date": pd.date_range("2025-01-01", periods=n), "pickup": "A", "delivery": "B",
        "distance": distance, "equipment": equipment, "weight": rng.uniform(19_000, 40_000, n),
        "pickup_lat": 35., "pickup_lon": -85., "delivery_lat": 39., "delivery_lon": -90.,
        "market_index": 1., "posted_rate": (2 + (equipment == "Reefer") * .15) * distance + 220 + rng.normal(0, 55, n),
    }, index=np.arange(n)[::-1])


@pytest.mark.parametrize("representation", TARGETS)
def test_target_round_trip_is_positive_finite_and_preserves_index(representation):
    prices = pd.Series([200., 1000., 4000.], index=[9, 3, 1], name="posted_rate")
    miles = pd.Series([75., 230., 2300.], index=prices.index)
    encoded = transform_target(prices, miles, representation)
    decoded = reconstruct_price(encoded, miles, representation)
    assert np.isfinite(decoded).all() and decoded.gt(0).all()
    assert_series_equal(decoded, prices.rename("predicted_rate"), rtol=1e-12, atol=1e-12)
    with pytest.raises(ValueError, match="positive and finite"):
        transform_target(prices, miles.mask(miles.eq(75), 0), representation)
    with pytest.raises(ValueError, match="positive and finite"):
        transform_target(prices.mask(prices.eq(200), np.inf), miles, representation)


def test_recency_and_distance_weights_normalize_on_training_subset():
    data = pd.DataFrame({"date": ["2025-01-01", "2025-01-31", "2025-03-02"], "distance": [250., 1000., 2000.]})
    for power in [0, .5, 1]:
        weights = combined_weights(data, 30, power)
        expected = np.array([.25, .5, 1.]) * (data.distance / 1000)**power
        np.testing.assert_allclose(weights, expected / expected.mean())
        assert weights.mean() == pytest.approx(1)
    assert combined_weights(data.iloc[:2], 30, 1).mean() == pytest.approx(1)


def test_specialist_routes_at_boundaries_and_preserves_duplicate_indices(monkeypatch):
    fitted = []

    class MarkerPricing:
        def __init__(self, spec):
            pass

        def fit(self, train):
            self.value = 1500. if train.distance.max() > 1500 else 1000.
            fitted.append(train.distance.tolist())
            return self

        def predict_raw(self, rows):
            assert "posted_rate" not in rows
            return pd.Series(self.value, index=rows.index)

    monkeypatch.setattr("src.distance_models.DistancePricing", MarkerPricing)
    data = pd.DataFrame({"distance": [1510., 1500., 1499., 1501., 1000.]}, index=[9, 1, 9, 2, 5])
    original = data.copy()
    assert distance_partition(data.distance, (700, 1500)).tolist() == [2, 1, 1, 2, 1]
    assert distance_partition(pd.Series([700, 701, 1500, 1501]), (700, 1500)).tolist() == [0, 1, 1, 2]
    model = DistanceSpecialists(DistanceConfig(boundaries=(1500,))).fit(data)
    estimates = model.predict_raw(data)
    assert fitted == [[1500., 1499., 1000.], [1510., 1501.]]
    assert estimates.index.equals(data.index)
    assert estimates.tolist() == [1500., 1000., 1000., 1500., 1000.]
    assert model.boundary_jumps(data)["1500"].tolist() == [500.] * 4
    assert_frame_equal(data, original)


@pytest.mark.parametrize("schema", ["core", "extended"])
def test_training_only_design_and_schema_compatible_inference(schema):
    data = observations()
    config = DistanceConfig(schema, 60 if schema == "core" else 30, "log_rate_per_mile", design="per_mile")
    model = DistancePricing(config)
    training = data.iloc[:90]
    snapshot = training.copy(deep=True)
    model.fit(training)
    query = data.iloc[90:][model.inputs].assign(weight=np.nan, pickup="Unseen city")
    expected = query.copy(deep=True)
    prices = model.predict(query)
    assert prices.index.equals(query.index) and prices.gt(0).all() and np.isfinite(prices).all()
    assert model.cleaner_.weight_median_ == training.weight.median()
    assert "Unseen city" not in model.encoder_.categories_[0]
    assert ("market_index" in model.inputs) == (schema == "extended")
    assert "inverse_d" in model.feature_names_ and "pickup_A" in model.feature_names_
    assert_frame_equal(training, snapshot)
    assert_frame_equal(query, expected)


def test_distinct_fixed_and_variable_terms_reconstruct_prices():
    data = observations()
    terms = fixed_variable_terms(pricing_terms(data, True, False))
    assert {"d", "d*m", "d^2", "Dry Van", "Dry Van*d", "d*weekend"} <= set(terms)
    assert {"w", "m", "sqrt(d)", "pickup_lat/100", "weekend"}.isdisjoint(terms)
    rate_terms = per_mile_terms(data, extended=True)
    assert {"w", "m", "inverse_d", "Dry Van*m"}.issubset(rate_terms)
    assert "d*m" not in rate_terms
    fit = DistancePricing(DistanceConfig(design="fixed_variable")).fit(data.iloc[:90])
    loads = data.iloc[90:].drop(columns="posted_rate")
    components = fit.cost_components(loads)
    np.testing.assert_allclose(components.fixed_price + components.variable_price, fit.predict_raw(loads))
    np.testing.assert_allclose(components.variable_per_mile * loads.distance, components.variable_price)


def test_forward_residuals_are_earlier_only_and_require_cache_provenance():
    rows = observations(181)
    calls = []

    class Estimator:
        converged_ = True

        def fit(self, data):
            self.end = data.date.max()
            calls.append(data.index)
            return self

        def predict_raw(self, inputs):
            assert "posted_rate" not in inputs and inputs.date.min() > self.end
            return pd.Series(1000., index=inputs.index)

    march = rows.loc[rows.date.between("2025-03-01", "2025-04-30")]
    early = rows.loc[rows.date.lt("2025-03-01")]
    cached = {"2025-03-01": (early.index, pd.Series(1000., index=march.index), True)}
    result, windows = forward_residuals(rows, Estimator, cached)
    assert len(calls) == 1 and windows[0]["reused"] and not windows[1]["reused"]
    assert all(note["last_training_date"] < note["first_residual_date"] for note in windows)
    assert_series_equal(result.residual, (rows.loc[result.index, "posted_rate"] - 1000).rename("residual"))
    bad = {"2025-03-01": (rows.index, pd.Series(0., index=march.index), True)}
    with pytest.raises(ValueError, match="mismatched"):
        forward_residuals(rows, Estimator, bad)


def test_smoothed_residual_lookup_falls_back_for_sparse_and_unseen_groups():
    calibration = pd.DataFrame({
        "distance": [400.] * 61, "equipment": ["Van"] * 30 + ["Flatbed"] * 30 + ["Tiny"],
        "residual": [10.] * 30 + [30.] * 30 + [70.],
    })
    model = ResidualCorrection("distance_equipment").fit(calibration)
    evaluation = pd.DataFrame({"distance": [400, 400, 500, 800], "equipment": ["Van", "Tiny", "New", "Van"],
                               "posted_rate": [1, 1, 1, 1]}, index=[8, 2, 8, 1])
    result = model.predict(evaluation)
    assert result.tolist() == [22.5, 30., 30., 30.]
    assert_series_equal(result, model.predict(evaluation.assign(posted_rate=20000)))
    proportional = ResidualCorrection("per_mile").fit(calibration)
    assert proportional.predict(evaluation).tolist() == pytest.approx([30, 30, 37.5, 60])
