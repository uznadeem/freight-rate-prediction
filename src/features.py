"""Feature sets for freight loads returned by FreightPreprocessor.transform."""

from typing import Literal

import pandas as pd


_CORE_INPUTS = ("pickup", "delivery", "distance", "equipment", "weight")
_EXTENDED_INPUTS = ("pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "market_index")


def _route_endpoint(cities: pd.Series) -> pd.Series:
    # Double literal arrows so the single arrow between cities always identifies direction.
    return cities.astype("string").str.replace("→", "→→", regex=False)


def build_features(
    loads: pd.DataFrame,
    feature_set: Literal["core", "extended"] = "core",
    *,
    include_quote_signal: bool = False,
) -> pd.DataFrame:
    """Select inputs and derive route and calendar fields from preprocessed loads.

    Core returns the five shared inputs, the directional route, and five integers.
    day_of_week runs from Monday (0) to Sunday (6), day_of_month from 1 to 31,
    month from 1 to 12, and day_of_year from 1 to 365 (366 in leap years).
    is_weekend is 1 on Saturday or Sunday and 0 on weekdays.

    Extended appends the four supplied coordinates and market_index. Setting
    include_quote_signal=True appends the supplied quote as the last column in
    either set. Pass the output of a preprocessor fitted on training rows.
    """
    if feature_set not in ("core", "extended"):
        raise ValueError(f"Unknown feature_set {feature_set!r}. Expected 'core' or 'extended'.")
    if not isinstance(include_quote_signal, bool):
        raise TypeError("include_quote_signal must be True or False.")
    extra = list(_EXTENDED_INPUTS) if feature_set == "extended" else []
    if include_quote_signal:
        extra.append("quote_signal")

    required = [*_CORE_INPUTS, "date", *extra]
    missing = [column for column in required if column not in loads]
    if missing:
        raise ValueError(f"Missing columns for the {feature_set} feature set: {', '.join(missing)}")
    dates = loads["date"]
    if not pd.api.types.is_datetime64_any_dtype(dates) or dates.isna().any():
        raise ValueError("date must contain nonmissing datetimes from FreightPreprocessor.transform.")

    features = loads.loc[:, list(_CORE_INPUTS)].copy()
    features["route"] = _route_endpoint(loads["pickup"]) + " → " + _route_endpoint(loads["delivery"])
    features["day_of_week"] = dates.dt.dayofweek
    features["day_of_month"] = dates.dt.day
    features["month"] = dates.dt.month
    features["day_of_year"] = dates.dt.dayofyear
    features["is_weekend"] = features["day_of_week"].ge(5).astype("int32")
    for column in extra:
        features[column] = loads[column]
    return features
