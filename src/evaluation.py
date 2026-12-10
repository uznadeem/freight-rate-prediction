"""Regression metrics and training-relative geographic subgroups."""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)


def regression_metrics(actual, predicted) -> dict:
    """Score paired one-dimensional observations. Undefined metrics are returned as None.

    MAPE is expressed in percent and is undefined for a zero actual. R² needs
    at least two distinct actual values. Empty groups retain their sample size.
    """
    if isinstance(actual, pd.Series) and isinstance(predicted, pd.Series):
        if not actual.index.equals(predicted.index):
            raise ValueError("Actual and predicted indices must match in order.")
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if actual.ndim != 1 or predicted.shape != actual.shape:
        raise ValueError("Expected matching one-dimensional actual and predicted values.")
    if not (np.isfinite(actual).all() and np.isfinite(predicted).all()):
        raise ValueError("Actual and predicted values must be finite.")
    result = dict(n=len(actual), mae=None, rmse=None, mape_pct=None, r2=None)
    if len(actual):
        result["mae"] = float(mean_absolute_error(actual, predicted))
        result["rmse"] = float(np.sqrt(mean_squared_error(actual, predicted)))
        if (actual != 0).all():
            result["mape_pct"] = float(mean_absolute_percentage_error(actual, predicted) * 100)
        if actual.min() != actual.max():
            result["r2"] = float(r2_score(actual, predicted))
    return result


def familiarity_masks(training: pd.DataFrame, validation: pd.DataFrame) -> pd.DataFrame:
    """A route is ordered. A city is familiar if training used it at either endpoint."""
    endpoints = ["pickup", "delivery"]
    known_routes = pd.MultiIndex.from_frame(training[endpoints])
    seen = pd.MultiIndex.from_frame(validation[endpoints]).isin(known_routes)
    known_cities = set(training["pickup"]) | set(training["delivery"])
    unseen_city = ~validation["pickup"].isin(known_cities) | ~validation["delivery"].isin(known_cities)
    return pd.DataFrame(
        {"seen_route": seen, "unseen_route": ~seen, "unseen_city": unseen_city},
        index=validation.index,
    )


def evaluate_validation(training: pd.DataFrame, validation: pd.DataFrame, predictions: pd.Series) -> dict:
    """Evaluate indexed predictions overall and within each training-relative subgroup."""
    actual = validation["posted_rate"]
    scores = {"overall": regression_metrics(actual, predictions)}
    for name, mask in familiarity_masks(training, validation).items():
        scores[name] = regression_metrics(actual.loc[mask], predictions.loc[mask])
    return scores
