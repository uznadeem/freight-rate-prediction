"""Fixed nonlinear candidates for chronological freight experiments."""

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

from .baseline import CATEGORICAL, CORE_INPUTS, POSITIVE_FLOOR_USD
from .features import build_features
from .preprocessing import FreightPreprocessor


SEED = 42
EXTENDED_INPUTS = ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "market_index"]
CONFIGS = {
    "random_forest": dict(n_estimators=80, max_depth=16, min_samples_leaf=5,
                          random_state=SEED, n_jobs=2),
    "hist_gradient_boosting": dict(loss="absolute_error", max_iter=150, learning_rate=0.08,
                                   max_leaf_nodes=31, max_bins=255, early_stopping=False,
                                   random_state=SEED),
    "catboost": dict(loss_function="MAE", iterations=250, depth=6, learning_rate=0.08,
                     random_seed=SEED, thread_count=2, verbose=False, allow_writing_files=False),
}


def _estimator(name):
    if name == "catboost":
        return CatBoostRegressor(cat_features=CATEGORICAL, **CONFIGS[name])
    if name == "random_forest":
        # Bound route vocabulary and keep the resulting indicator matrix sparse.
        encoder = OneHotEncoder(max_categories=64, handle_unknown="infrequent_if_exist")
        model = RandomForestRegressor(**CONFIGS[name])
    else:
        # Codes identify unordered categories to HGB. Unknowns follow its missing-value path.
        encoder = OrdinalEncoder(max_categories=128, handle_unknown="use_encoded_value",
                                 unknown_value=np.nan)
        model = HistGradientBoostingRegressor(categorical_features=list(range(len(CATEGORICAL))),
                                              **CONFIGS[name])
    columns = ColumnTransformer([("categories", encoder, CATEGORICAL)],
                                remainder="passthrough", sparse_threshold=1.0)
    return Pipeline([("encode", columns), ("regression", model)])


def _positive(values, name):
    values = values.astype("float64")
    if not (np.isfinite(values) & values.gt(0)).all():
        raise ValueError(f"{name} must contain positive finite values.")
    return values


class FreightRegressor:
    """Fit a fresh cleaner, categorical representation and model on the supplied training rows."""

    def __init__(self, name, feature_set, target="posted_rate"):
        if name not in CONFIGS or feature_set not in ("core", "extended"):
            raise ValueError("Unknown model or feature set.")
        if target not in ("posted_rate", "rate_per_mile"):
            raise ValueError("Expected posted_rate or rate_per_mile as target.")
        self.name, self.feature_set, self.target = name, feature_set, target
        self.input_columns = CORE_INPUTS + (EXTENDED_INPUTS if feature_set == "extended" else [])

    def fit(self, training):
        inputs = training[self.input_columns]
        cleaner = FreightPreprocessor().fit(inputs)
        features = build_features(cleaner.transform(inputs), self.feature_set)
        y = _positive(training["posted_rate"], "posted_rate")
        if self.target == "rate_per_mile":
            y = y / _positive(features["distance"], "distance")
        estimator = _estimator(self.name)
        estimator.fit(features, y)
        self.preprocessor_, self.estimator_ = cleaner, estimator
        self.feature_names_ = features.columns.tolist()
        return self

    def predict_raw(self, loads):
        """Return indexed total-dollar predictions for either training target."""
        if not hasattr(self, "estimator_"):
            raise RuntimeError("Call fit before predicting.")
        features = build_features(self.preprocessor_.transform(loads[self.input_columns]), self.feature_set)
        raw = pd.Series(self.estimator_.predict(features), index=loads.index, name="predicted_rate")
        if self.target == "rate_per_mile":
            raw = raw.mul(_positive(features["distance"], "distance")).rename("predicted_rate")
        return raw

    def predict(self, loads):
        return positive_predictions(self.predict_raw(loads))


def positive_predictions(raw):
    """Apply the baseline's one-cent replacement only to nonpositive dollar estimates."""
    invalid = int((~np.isfinite(raw)).sum())
    if invalid:
        raise ValueError(f"Model produced {invalid} nonfinite raw predictions.")
    return raw.mask(raw.le(0), POSITIVE_FLOOR_USD)
