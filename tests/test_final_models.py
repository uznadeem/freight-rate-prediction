import json
from dataclasses import asdict

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_series_equal

from src.final_models import (
    DISTANCE_KNOTS, CandidatePricing, PredictionStrategy, PricingConfig, distance_hinges,
    inference_context, load_strategy, routing_branches,
)
from src.pricing_models import SPECS


def freight_rows():
    n = 90
    i = np.arange(n)
    distance = 120 + 31*i % 2000
    return pd.DataFrame({
        "date": pd.date_range("2025-01-03", periods=n), "pickup": np.where(i % 2, "A", "B"),
        "delivery": np.where(i % 3, "B", "C"), "distance": distance,
        "equipment": np.take(["Dry Van", "Reefer", "Flatbed"], i % 3),
        "weight": np.where(i % 10, 19_000 + i * 58, np.nan),
        "pickup_lat": 36 + i % 2, "pickup_lon": -85., "delivery_lat": 37 + i % 3,
        "delivery_lon": -89., "market_index": np.where(i % 9, .9 + i / 500, np.nan),
        "posted_rate": (1.98 + i % 3 / 10) * distance + 220,
    }, index=i[::-1])


def test_hinges_are_scaled_and_continuous_at_each_knot():
    distance = pd.Series([100., 300., 500., 700., 950., 1500., 2500.])
    result = distance_hinges(distance)
    np.testing.assert_allclose(result, [
        [0, 0, 0], [0, 0, 0], [.2, 0, 0], [.4, 0, 0], [.65, .25, 0],
        [1.2, .8, 0], [2.2, 1.8, 1.],
    ])
    for knot in DISTANCE_KNOTS:
        near = distance_hinges(pd.Series([knot-.001, knot, knot+.001]))
        assert near.diff().abs().max().max() <= .0000011


def test_equipment_and_market_hinge_interactions():
    rows = freight_rows().head(3).assign(distance=[800., 1000., 2000.], market_index=[1.2, 1.3, 1.4],
                                         weight=23000)
    ext = CandidatePricing(PricingConfig("extended", piecewise="interactions"))._numeric_terms(rows)
    core = CandidatePricing(PricingConfig("core", piecewise="interactions"))._numeric_terms(rows)
    pure = CandidatePricing(PricingConfig("extended", piecewise="hinges"))._numeric_terms(rows)
    np.testing.assert_allclose(ext["hinge_700*m"], [.12, .39, 1.82])
    np.testing.assert_allclose(ext["hinge_700*Dry Van"], [.1, 0, 0])
    np.testing.assert_allclose(ext["hinge_1500*Flatbed"], [0, 0, .5])
    assert "hinge_700*m" not in core and "hinge_700*Dry Van" in core
    assert "hinge_700" in pure and "hinge_700*Dry Van" not in pure


def test_fit_passes_normalized_training_recency_weights(monkeypatch):
    model = CandidatePricing(PricingConfig("core", 30))
    rows = freight_rows()
    captured = {}

    def fit_parent(self, training, *, sample_weight):
        captured["rows"] = training.index
        captured["weights"] = sample_weight
        return self

    monkeypatch.setattr("src.final_models.ExperimentalPricing.fit", fit_parent)
    model.fit(rows)
    weights = captured["weights"]
    assert captured["rows"].equals(rows.index)
    assert weights.mean() == pytest.approx(1)
    assert weights.iloc[-31] / weights.iloc[-1] == pytest.approx(.5)


@pytest.mark.parametrize("geography", ["core", "extended", "regions_only", "cities_and_regions"])
def test_training_statistics_and_schema_compatibility(geography):
    config = PricingConfig(geography)
    train = freight_rows().iloc[:70].copy()
    train_before = train.copy(deep=True)
    fitted = CandidatePricing(config).fit(train)
    query = freight_rows().iloc[70:][config.required_columns].assign(pickup="New city", weight=np.nan)
    if geography == "extended":
        query["market_index"] = 100.0
    before = query.copy(deep=True)
    output = fitted.predict(query)
    assert output.index.equals(query.index)
    assert np.isfinite(output).all() and output.gt(0).all()
    assert_frame_equal(train, train_before)
    assert_frame_equal(query, before)
    assert fitted.cleaner_.weight_median_ == train.weight.median()
    if geography == "extended":
        assert fitted.cleaner_.market_index_median_ == train.market_index.median()
    if geography == "regions_only":
        assert fitted.encoder_.feature_names_in_.tolist() == ["pickup_region", "delivery_region"]
    if geography in ("regions_only", "cities_and_regions"):
        assert "haversine_miles" in fitted.feature_names_


def test_original_missingness_unknown_cities_and_routing():
    rows = freight_rows().iloc[:5].assign(
        market_index=[1.1, np.nan, 1.3, 1.4, np.inf],
        pickup=["A", "A", "Unseen", "A", "B"], pickup_lat=[34, 35, 35, np.nan, 36],
    )
    before = rows.copy(deep=True)
    context = inference_context(rows, {"A", "B", "C"})
    assert context.observed_market.tolist() == [True, False, True, True, False]
    assert context.familiar_cities.tolist() == [True, True, False, True, True]
    assert routing_branches(context, "missing_market").tolist() == [
        "primary", "geographic", "primary", "core", "geographic",
    ]
    assert routing_branches(context, "missing_market_or_unseen").tolist() == [
        "primary", "geographic", "geographic", "core", "geographic",
    ]
    assert_frame_equal(rows, before)
    reduced = rows[PricingConfig("core").required_columns]
    assert routing_branches(inference_context(reduced, {"A", "B", "C"}), "missing_market").eq("core").all()


def test_selection_serialization_refits_and_preserves_duplicate_index(tmp_path):
    config = PricingConfig("core", 60, max_iter=6000)
    selection = {
        "schema_version": 1, "huber_parameters": SPECS["scaled"], "distance_knots_miles": DISTANCE_KNOTS,
        "strategies": {"december": {"policy": "single", "components": {"primary": asdict(config)}}},
    }
    path = tmp_path / "selection.json"
    path.write_text(json.dumps(selection))
    training = freight_rows().iloc[:70]
    test = freight_rows().iloc[70:74][config.required_columns].set_axis([2, 8, 2, 3])
    first = load_strategy(path, "december").fit(training)
    second = load_strategy(path, "december").fit(training)
    predicted = first.predict(test)
    assert predicted.index.tolist() == [2, 8, 2, 3]
    assert_series_equal(predicted, second.predict(test))
    assert predicted.gt(0).all()
    with pytest.raises(RuntimeError, match="Fit the pricing strategy"):
        PredictionStrategy("single", {"primary": config}).predict(test)


def test_routed_prediction_preserves_order_and_duplicate_indices(monkeypatch):
    seen = []

    class FittedModel:
        converged_ = True

        def __init__(self, config):
            self.config = config

        def fit(self, rows):
            return self

        def predict_raw(self, rows):
            seen.append((self.config.geography, rows.index.tolist()))
            price = {"extended": 200., "regions_only": 130., "core": -5.}[self.config.geography]
            return pd.Series(price, index=rows.index)

    monkeypatch.setattr("src.final_models.CandidatePricing", FittedModel)
    rows = freight_rows()
    config = {"primary": PricingConfig("extended"), "geographic": PricingConfig("regions_only"),
              "core": PricingConfig("core")}
    strategy = PredictionStrategy("missing_market_or_unseen", config).fit(rows)
    query = rows.head(4).assign(
        pickup=["A", "New City", "A", "A"], market_index=[1.0, 1.0, 1.0, np.nan],
        delivery_lat=[41., 41., np.nan, 41.],
    ).set_axis([5, 1, 5, 2])
    assert strategy.predict(query).tolist() == [200., 130., .01, 130.]
    assert seen == [("extended", [5]), ("regions_only", [1, 2]), ("core", [5])]
