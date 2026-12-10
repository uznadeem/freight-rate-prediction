import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from scipy import sparse

from src.models import EXTENDED_INPUTS
from src.pricing_models import (
    HybridPricing, PricingCatBoost, StructuredPricing, forward_residuals, pricing_terms,
)


def sample(n=90):
    i = np.arange(n)
    distance = 220 + i * 15
    return pd.DataFrame({
        "date": pd.date_range("2025-01-01", periods=n), "distance": distance,
        "weight": 16000 + 90*i, "equipment": np.array(["Dry Van", "Reefer", "Flatbed"])[i % 3],
        "pickup": np.where(i % 2, "A", "B"), "delivery": np.where(i % 3, "D", "C"),
        "pickup_lat": 33 + i % 5, "delivery_lat": 34.0, "pickup_lon": -86.0,
        "delivery_lon": -93.0, "market_index": .92 + i / 500,
        "posted_rate": distance * (2 + .1*(i % 3)) + i**.5,
    }, index=i[::-1])


def test_exact_numeric_equipment_and_city_interactions():
    data = sample().iloc[:2].assign(date=pd.to_datetime(["2025-01-04", "2025-01-06"]),
        distance=[500, 1000], weight=[20000, 40000], market_index=[1.2, 1.4], pickup_lat=35)
    row = pricing_terms(data, extended=True, expanded=True).iloc[0]
    expected = {"d": .5, "d^2": .25, "sqrt(d)": np.sqrt(.5), "w": .5, "m": 1.2,
        "d*m": .6, "d*w": .25, "w*m": .6, "d*w*m": .3, "m^2": 1.44, "d*m^2": .72,
        "pickup_lat/100": .35, "d*pickup_lat/100": .175, "d*m*pickup_lat/100": .21,
        "d*m^2*pickup_lat/100": .252, "Dry Van": 1, "Dry Van*d": .5, "Dry Van*d*m": .6,
        "Dry Van*d*w": .25, "Reefer": 0, "weekend": 1, "d*weekend": .5, "d*m*weekend": .6,
        "d*w^2": .125, "d*m*w^2": .15, "d*log(d)": .5*np.log(.5), "d*m*log(d)": .6*np.log(.5)}
    for name, value in expected.items():
        assert row[name] == pytest.approx(value)
    fitted = StructuredPricing(spec="expanded").fit(sample())
    matrix, names = fitted._design(data)
    assert sparse.isspmatrix_csr(matrix)
    for field in ["pickup", "delivery"]:
        city = data[field].iloc[0]
        assert matrix[0, names.index(f"d*{field}_{city}")] == .5
        assert matrix[0, names.index(f"d*m*{field}_{city}")] == .6


@pytest.mark.parametrize("schema", ["extended", "core"])
def test_training_only_transforms_sparse_scaling_unknowns_and_immutability(schema):
    train = sample()
    if schema == "core":
        train = train.drop(columns=EXTENDED_INPUTS)
    original = train.copy()
    model = StructuredPricing(schema).fit(train)
    clean = model.cleaner_.transform(train)
    matrix, columns = model._design(clean)
    expected_scale = np.std(matrix.toarray(), axis=0)
    np.testing.assert_allclose(model.scaler_.var_, expected_scale**2, atol=1e-12)
    unseen = train.iloc[:3].assign(pickup="New", delivery="Other", weight=[None, 1, 99999])
    before = unseen.copy()
    query, _ = model._design(model.cleaner_.transform(unseen))
    assert query[:, [j for j, c in enumerate(columns) if c.startswith(("d*pickup_", "d*delivery_"))
                     and "/100" not in c]].nnz == 0
    assert model.cleaner_.weight_median_ == train.weight.median()
    assert set(model.encoder_.categories_[0]) == set(train.pickup)
    prices = model.predict(unseen.drop(columns="posted_rate"))
    assert prices.index.equals(unseen.index) and (np.isfinite(prices) & prices.gt(0)).all()
    assert_frame_equal(train, original)
    assert_frame_equal(unseen, before)


def test_normalized_catboost_refits_only_on_training_and_returns_dollars():
    data = sample()
    train = data.copy()
    train.iloc[0, train.columns.get_loc("market_index")] = np.nan
    query = data.iloc[:4].assign(market_index=[.8, 1.3, np.nan, 1.1])
    normalized = PricingCatBoost(normalized=True).fit(train)
    index = train.market_index.fillna(train.market_index.median())
    direct = PricingCatBoost().fit(train.assign(posted_rate=train.posted_rate/index))
    np.testing.assert_allclose(normalized.predict_raw(query),
                               direct.predict_raw(query)*query.market_index.fillna(index.median()))
    for bad in [0, -1]:
        with pytest.raises(ValueError, match="positive and finite"):
            normalized.predict_raw(query.assign(market_index=bad))
    assert set(normalized.feature_names_).isdisjoint({"posted_rate", "quote_signal", "load_id", "date"})


def test_oof_predictions_use_only_prior_months_and_refit_full_base(monkeypatch):
    data = sample()
    fits, queries = [], []
    original_fit, original_predict = StructuredPricing.fit, StructuredPricing.predict_raw

    def trace_fit(self, training):
        fits.append(training.index.tolist())
        return original_fit(self, training)

    def trace_predict(self, loads):
        queries.append(loads.index.tolist())
        return original_predict(self, loads)

    monkeypatch.setattr(StructuredPricing, "fit", trace_fit)
    monkeypatch.setattr(StructuredPricing, "predict_raw", trace_predict)
    hybrid = HybridPricing().fit(data)
    months = data.date.dt.month
    assert fits == [data[months < m].index.tolist() for m in (2, 3)] + [data.index.tolist()]
    assert queries == [data[months == m].index.tolist() for m in (2, 3)]
    for f in hybrid.folds_:
        assert f["last_fit_date"] < f["first_predict_date"]
    q = data.iloc[:5].drop(columns="posted_rate")
    np.testing.assert_allclose(hybrid.predict_raw(q), hybrid.base_.predict_raw(q) + hybrid.residual_.predict_raw(q))
    assert (hybrid.predict(q) > 0).all()


def test_signed_residual_is_observed_minus_forward_prediction(monkeypatch):
    data = sample()
    monkeypatch.setattr(StructuredPricing, "fit", lambda self, rows: self)
    monkeypatch.setattr(StructuredPricing, "iterations_", 1, raising=False)
    monkeypatch.setattr(StructuredPricing, "converged_", True, raising=False)
    monkeypatch.setattr(StructuredPricing, "predict_raw", lambda self, rows: rows.distance*2)
    oof, folds = forward_residuals(data)
    np.testing.assert_allclose(oof.oof_residual, oof.posted_rate - oof.distance*2)
    assert oof.index.equals(data[data.date.dt.month > 1].index)
    assert len(folds) == 2
