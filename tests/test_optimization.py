import json

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_series_equal
from sklearn.linear_model import HuberRegressor

from src import optimization as opt
from src.baseline import CORE_INPUTS
from src.model_comparison import city_stress_split
from src.models import EXTENDED_INPUTS
from src.pricing_models import StructuredPricing
from src.splitting import split_development


def historical_loads():
    dates = pd.to_datetime(np.repeat(
        ["2025-01-15", "2025-04-15", "2025-06-30", "2025-07-01", "2025-08-31",
         "2025-09-01", "2025-10-31"], 24,
    ))
    i = np.arange(len(dates))
    cities = ["City " + str(x) for x in range(12)]
    distance = 100 + (i * 41) % 1900
    market = 1 + (i % 7) / 20
    return pd.DataFrame({
        "date": dates, "pickup": np.take(cities, i % 12),
        "delivery": np.take(cities, (i + 3 + i // 12) % 12),
        "equipment": np.take(["Dry Van", "Flatbed", "Reefer"], i % 3),
        "distance": distance, "weight": np.where(i % 9 == 0, np.nan, 22_000 + 40*i),
        "pickup_lat": 32 + i % 9 / 2, "pickup_lon": -81 - i % 6 / 3,
        "delivery_lat": 35 + i % 5 / 2, "delivery_lon": -93 - i % 8 / 3,
        "market_index": np.where(i % 9 == 0, np.nan, market),
        "posted_rate": 200 + distance * (1.75 + i % 3 / 10) * market,
    }, index=pd.Index(i[::-1], name="source_row"))


def test_huber_parameters_and_training_only_transforms():
    train, validation, _ = split_development(historical_loads())
    snapshot = train.copy(deep=True)
    config = opt.huber_config("extended", {"epsilon": 1.5, "alpha": 10.0})
    model = opt._model(config).fit(train)
    assert model.regressor_.epsilon == 1.5
    assert model.regressor_.alpha == 10.0
    assert model.regressor_.max_iter == 3000
    assert model.cleaner_.market_index_median_ == train.market_index.median()
    assert model.cleaner_.weight_median_ == train.weight.median()
    matrix, _ = model._design(model.cleaner_.transform(train[model.inputs]))
    np.testing.assert_allclose(model.scaler_.var_, matrix.toarray().var(axis=0), atol=1e-12)
    known = model.encoder_.categories_[0].copy()
    model.predict(validation.assign(pickup="Validation city", market_index=100, weight=np.nan))
    np.testing.assert_array_equal(known, model.encoder_.categories_[0])
    assert_frame_equal(train, snapshot)


def test_market_normalized_dollar_conversion_and_validation(monkeypatch):
    train, validation, _ = split_development(historical_loads())
    validation = validation.iloc[:5].assign(market_index=[.8, 1.0, 1.2, np.nan, 1.4])
    median = train.market_index.median()
    original_fit = HuberRegressor.fit
    fitted_targets = []

    def record_fit(self, matrix, target):
        fitted_targets.append(target.copy())
        return original_fit(self, matrix, target)

    monkeypatch.setattr(HuberRegressor, "fit", record_fit)
    normalized = StructuredPricing(normalized=True).fit(train)
    np.testing.assert_allclose(fitted_targets[0], train.posted_rate / train.market_index.fillna(median) / 1000)
    monkeypatch.setattr(normalized.regressor_, "predict", lambda matrix: np.full(matrix.shape[0], 1.25))
    np.testing.assert_allclose(normalized.predict_raw(validation), 1250 * validation.market_index.fillna(median))
    with pytest.raises(ValueError, match="positive and finite"):
        normalized.predict_raw(validation.assign(market_index=0))
    with pytest.raises(ValueError, match="positive and finite"):
        StructuredPricing(normalized=True).fit(train.assign(market_index=-1))


def test_blends_use_aligned_prices_and_only_three_fixed_weights():
    a = pd.Series([100.0, 200.0], index=[6, 2])
    b = pd.Series([60.0, 100.0], index=[6, 2])
    for weight, expected in zip(opt.HUBER_WEIGHTS, [[70.0, 125.0], [80.0, 150.0], [90.0, 175.0]]):
        assert_series_equal(opt.blend_prices(a, b, weight), pd.Series(expected, index=a.index))
    with pytest.raises(ValueError, match="aligned"):
        opt.blend_prices(a, b.iloc[::-1], .5)
    with pytest.raises(ValueError, match="predefined"):
        opt.blend_prices(a, b, .3)


@pytest.mark.parametrize("schema", ["core", "extended"])
def test_fitted_models_accept_required_prediction_schema(schema):
    train, validation, _ = split_development(historical_loads())
    config = opt.huber_config(schema)
    columns = CORE_INPUTS + (EXTENDED_INPUTS if schema == "extended" else [])
    query = validation.loc[:, columns].assign(pickup="Another city")
    baseline, details = opt.fit_predict(config, train, query)
    assert baseline.index.equals(query.index) and (np.isfinite(baseline) & baseline.gt(0)).all()
    assert "quote_signal" not in details["features"]
    assert ("market_index" in query) == (schema == "extended")


def test_city_holdouts_are_repeatable_and_exclude_both_endpoints():
    train, validation, _ = split_development(historical_loads())
    original = train.copy()
    city_sets = []
    for seed in opt.CITY_SEEDS:
        held, reduced, later = city_stress_split(train, validation, seed=seed)
        repeated, _, _ = city_stress_split(train.iloc[::-1].drop(columns="posted_rate"), validation, seed=seed)
        assert held == repeated
        assert set(held).isdisjoint(set(reduced.pickup) | set(reduced.delivery))
        assert (later.pickup.isin(held) | later.delivery.isin(held)).all()
        assert (pd.to_datetime(later.date) > train.date.max()).all()
        city_sets.append(held)
    assert city_sets[0] != city_sets[1]
    assert_frame_equal(train, original)


def score(mae, converged=True, nonpositive=0):
    return {"converged": converged, "raw_nonfinite": 0, "raw_nonpositive": nonpositive,
            "metrics": {"overall": {"mae": mae}}}


def test_selects_only_converged_candidates_and_requires_meaningful_gain():
    runs = {"reference": score(105), "small_gain": score(104.5), "nonconverged": score(85, False),
            "unreliable": score(80, nonpositive=1)}
    assert opt.select_standalone(runs) == "reference"
    runs["clear_gain"] = score(103)
    assert opt.select_standalone(runs) == "clear_gain"
    report = {"standalone": score(100), "ensemble": score(100.5)}
    robust = {"standalone": score(200), "ensemble": score(175)}
    weak = {"standalone": score(200), "ensemble": score(190)}
    assert opt.select_final("standalone", "ensemble", report, [robust, weak])[0] == "standalone"
    assert opt.select_final("standalone", "ensemble", report, [robust, robust])[0] == "ensemble"
    report["ensemble"] = score(98)
    assert opt.select_final("standalone", "ensemble", report, [weak, weak])[0] == "ensemble"
    worse = {"standalone": score(200), "ensemble": score(225)}
    assert opt.select_final("standalone", "ensemble", report, [worse, worse])[0] == "standalone"
    assert opt.select_final("standalone", "ensemble", report, [worse, weak])[0] == "ensemble"


def test_end_to_end_phase_separation_and_report_shape(monkeypatch):
    raw = historical_loads()
    train, validation, reserved = split_development(raw)
    calls = []

    def fit_predict(config, training, inputs, *, require_convergence=False):
        assert "posted_rate" not in inputs
        calls.append((training.index.copy(), inputs.index.copy(), require_convergence))
        return pd.Series(inputs.distance * 2.1 + 30), {
            "features": ["distance"], "converged": True, "iterations": 10,
            "fit_seconds": 0.01, "prediction_seconds": 0.01,
        }

    monkeypatch.setattr(opt, "fit_predict", fit_predict)
    report = opt.optimize(train, validation)
    training_prefix = list(train.index)
    assert all(set(fit).issubset(training_prefix) and set(predict).issubset(validation.index)
               and not final for fit, predict, final in calls)
    assert all(report["selection"][schema]["trial"] == "reference" for schema in ("extended", "core"))
    assert len(report["trials"]["extended"]) == 10 and len(report["trials"]["core"]) == 9
    assert report["market_index_missingness"]["normalized"]["originally_missing"]["n"] > 0
    assert all(not overlap for hold in report["city_holdouts"].values()
               for overlap in hold["training_endpoint_overlap"].values())
    fixed = json.dumps(report["selection"], allow_nan=False)
    refit = pd.concat([train, validation])
    calls.clear()
    final = opt.final_evaluation(refit, reserved, json.loads(fixed))
    assert len(calls) == 3
    for training, inputs, check in calls:
        assert training.equals(refit.index) and inputs.equals(reserved.index) and check
    for model in final["runs"].values():
        assert model["metrics"]["overall"]["n"] == len(reserved)
        assert sum(x["n"] for x in model["by_month"].values()) == len(reserved)
        assert sum(x["n"] for x in model["by_distance_miles"].values()) == len(reserved)
        assert model["metrics"]["seen_city"]["n"] + model["metrics"]["unseen_city"]["n"] == len(reserved)
        assert model["raw_nonfinite"] == model["raw_nonpositive"] == 0
    assert final["runs"]["core"]["configuration"]["params"]["max_iter"] == opt.FINAL_MAX_ITER
    json.dumps(final, allow_nan=False)
