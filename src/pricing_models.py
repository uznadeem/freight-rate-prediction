"""Structured freight pricing, market ablations, and forward-only residual learning."""

import warnings

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from scipy import sparse
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import HuberRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .baseline import CATEGORICAL, CORE_INPUTS
from .features import build_features
from .models import CONFIGS, EXTENDED_INPUTS, positive_predictions
from .preprocessing import FreightPreprocessor


COORDS = EXTENDED_INPUTS[:-1]
EQUIPMENT = ("Dry Van", "Reefer", "Flatbed")
SPECS = {
    "original": dict(epsilon=1.35, alpha=.01, max_iter=500, tol=1e-5),
    "scaled": dict(epsilon=1.35, alpha=.1, max_iter=3000, tol=1e-6),
    "expanded": dict(epsilon=1.35, alpha=.1, max_iter=3000, tol=1e-6),
}


def positive_measurement(values, name):
    if not (np.isfinite(values) & values.gt(0)).all():
        raise ValueError(f"{name} must be positive and finite.")
    return values


def pricing_terms(clean, extended, expanded, *, coordinates=None, market=None, market_squared=True):
    """Named numerical columns; city interactions are added separately as sparse blocks."""
    coordinates = extended if coordinates is None else coordinates
    market = extended if market is None else market
    d = positive_measurement(clean.distance, "distance") / 1000
    w = clean.weight / 40000
    weekend = clean.date.dt.dayofweek.ge(5).astype(float)
    terms = {"d": d, "d^2": d**2, "sqrt(d)": np.sqrt(d), "w": w, "d*w": d*w}
    if market:
        m = clean.market_index
        terms.update({"m": m, "d*m": d*m, "w*m": w*m, "d*w*m": d*w*m})
        if market_squared:
            terms.update({"m^2": m**2, "d*m^2": d*m**2})
    if coordinates:
        for field in COORDS:
            c = clean[field] / 100
            terms.update({field+"/100": c, "d*"+field+"/100": d*c})
            if market:
                terms["d*m*"+field+"/100"] = d*m*c
            if expanded:
                terms["d*m^2*"+field+"/100"] = d*m**2*c
    for label in EQUIPMENT:
        indicator = clean.equipment.eq(label).astype(float)
        terms[label] = indicator
        terms[label+"*d"] = indicator*d
        terms[label+"*d*w"] = indicator*d*w
        if market:
            terms[label+"*d*m"] = indicator*d*m
    terms.update({"weekend": weekend, "d*weekend": d*weekend})
    if expanded:
        terms.update({"d*m*weekend": d*m*weekend, "d*w^2": d*w**2, "d*m*w^2": d*m*w**2,
                      "d*log(d)": d*np.log(d), "d*m*log(d)": d*m*np.log(d)})
    return pd.DataFrame(terms, index=clean.index)


class StructuredPricing:
    """Sparse Huber regression fitted on price in thousands of dollars."""

    def __init__(self, schema="extended", spec="scaled", *, params=None, normalized=False):
        if schema not in ("core", "extended") or spec not in SPECS or (schema == "core" and spec == "expanded"):
            raise ValueError("Unsupported structured pricing specification.")
        if normalized and schema != "extended":
            raise ValueError("Market normalization requires the extended schema.")
        self.schema, self.spec = schema, spec
        self.params = {**SPECS[spec], **(params or {})}
        self.normalized = normalized
        self.inputs = CORE_INPUTS + (EXTENDED_INPUTS if schema == "extended" else [])

    def _numeric_terms(self, clean):
        return pricing_terms(clean, self.schema == "extended", self.spec == "expanded")

    def _categorical_inputs(self, clean):
        return clean[["pickup", "delivery"]]

    def _design(self, clean):
        terms = self._numeric_terms(clean)
        indicators = self.encoder_.transform(self._categorical_inputs(clean))
        city_names = self.encoder_.get_feature_names_out().tolist()
        d = terms["d"].to_numpy()[:, None]
        blocks = [sparse.csr_matrix(terms), indicators.multiply(d)]
        names = [*terms, *["d*"+name for name in city_names]]
        if self.spec == "expanded":
            blocks.append(indicators.multiply(d * clean.market_index.to_numpy()[:, None]))
            names.extend("d*m*"+name for name in city_names)
        return sparse.hstack(blocks, format="csr"), names

    def _fit_design(self, training):
        inputs = training[self.inputs]
        self.cleaner_ = FreightPreprocessor().fit(inputs)
        clean = self.cleaner_.transform(inputs)
        self.encoder_ = OneHotEncoder(handle_unknown="ignore").fit(self._categorical_inputs(clean))
        matrix, self.feature_names_ = self._design(clean)
        self.scaler_ = None
        if self.spec != "original":
            self.scaler_ = StandardScaler(with_mean=False).fit(matrix)
            matrix = self.scaler_.transform(matrix)
        return clean, matrix

    def fit(self, training, *, sample_weight=None):
        clean, matrix = self._fit_design(training)
        target = positive_measurement(training.posted_rate, "posted_rate") / 1000
        if self.normalized:
            target = target / positive_measurement(clean.market_index, "market_index")
        self.regressor_ = HuberRegressor(**self.params)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            if sample_weight is None:
                self.regressor_.fit(matrix, target)
            else:
                self.regressor_.fit(matrix, target, sample_weight=sample_weight)
        self.iterations_ = int(self.regressor_.n_iter_)
        self.converged_ = (self.iterations_ < self.params["max_iter"] and
                           not any(issubclass(w.category, ConvergenceWarning) for w in caught))
        return self

    def predict_raw(self, loads):
        clean = self.cleaner_.transform(loads[self.inputs])
        matrix, _ = self._design(clean)
        if self.scaler_ is not None:
            matrix = self.scaler_.transform(matrix)
        dollars = self.regressor_.predict(matrix) * 1000
        if self.normalized:
            dollars *= positive_measurement(clean.market_index, "market_index").to_numpy()
        return pd.Series(dollars, index=loads.index, name="predicted_rate")

    def predict(self, loads):
        return positive_predictions(self.predict_raw(loads))

    def details(self):
        return {"schema": self.schema, "spec": self.spec, "features": self.feature_names_,
                "target": "posted_rate / market_index / 1000" if self.normalized else "posted_rate / 1000",
                "params": self.params.copy(), "scaled": self.scaler_ is not None,
                "converged": self.converged_, "iterations": self.iterations_}


class PricingCatBoost:
    """Phase 06 CatBoost with an explicit subset of extended inputs and optional target normalization."""

    def __init__(self, extras=EXTENDED_INPUTS, normalized=False):
        self.extras = list(extras)
        if not set(self.extras) <= set(EXTENDED_INPUTS) or (normalized and "market_index" not in self.extras):
            raise ValueError("Invalid extended fields for this target.")
        self.inputs = CORE_INPUTS + self.extras
        self.normalized = normalized

    def _features(self, loads):
        clean = self.cleaner_.transform(loads[self.inputs])
        return pd.concat([build_features(clean, "core"), clean[self.extras]], axis=1)

    def fit(self, training, residuals=None):
        self.cleaner_ = FreightPreprocessor().fit(training[self.inputs])
        features = self._features(training)
        self.feature_names_ = list(features)
        target = training.posted_rate if residuals is None else residuals
        if not target.index.equals(training.index):
            raise ValueError("Targets must align with training rows.")
        if self.normalized:
            target = target / positive_measurement(features.market_index, "market_index")
        self.regressor_ = CatBoostRegressor(cat_features=CATEGORICAL, **CONFIGS["catboost"])
        self.regressor_.fit(features, target)
        return self

    def predict_raw(self, loads):
        features = self._features(loads)
        values = self.regressor_.predict(features)
        if self.normalized:
            values = values * positive_measurement(features.market_index, "market_index").to_numpy()
        return pd.Series(values, index=loads.index, name="predicted_rate")

    def predict(self, loads):
        return positive_predictions(self.predict_raw(loads))

    def details(self):
        return {"features": self.feature_names_, "params": CONFIGS["catboost"], "categorical": CATEGORICAL,
                "target": "posted_rate / market_index" if self.normalized else "posted_rate"}


def forward_residuals(training):
    """Warm up on the first month. Each later month gets a fresh earlier-only base."""
    months = pd.to_datetime(training.date).dt.to_period("M")
    pieces, folds = [], []
    for month in sorted(months.unique())[1:]:
        earlier, later = training.loc[months < month], training.loc[months == month]
        base = StructuredPricing().fit(earlier)
        residual = later.posted_rate - base.predict_raw(later)
        pieces.append(later.assign(oof_residual=residual))
        folds.append({"last_fit_date": str(pd.to_datetime(earlier.date).max().date()),
                      "first_predict_date": str(pd.to_datetime(later.date).min().date()),
                      "last_predict_date": str(pd.to_datetime(later.date).max().date()),
                      "n_fit": len(earlier), "n_predict": len(later), "iterations": base.iterations_,
                      "converged": base.converged_})
    if not pieces:
        raise ValueError("At least two training months are required for forward residuals.")
    return pd.concat(pieces), folds


class HybridPricing:
    """Expanding-window residual CatBoost added to a full-training structured base."""

    def fit(self, training):
        oof, self.folds_ = forward_residuals(training)
        self.residual_ = PricingCatBoost().fit(oof, residuals=oof.oof_residual)
        self.base_ = StructuredPricing().fit(training)
        return self

    def predict_raw(self, loads):
        return self.base_.predict_raw(loads) + self.residual_.predict_raw(loads)

    def predict(self, loads):
        return positive_predictions(self.predict_raw(loads))

    def details(self):
        residual = self.residual_.details()
        residual["target"] = "actual minus earlier-only base prediction in USD"
        return {"base": self.base_.details(), "residual": residual, "folds": self.folds_,
                "converged": self.base_.converged_ and all(f["converged"] for f in self.folds_)}
