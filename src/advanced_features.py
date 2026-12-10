"""Experimental feature construction for the Phase 07B structured models."""

import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import QuantileRegressor

from .baseline import CORE_INPUTS
from .pricing_models import COORDS, StructuredPricing, positive_measurement, pricing_terms


EARTH_RADIUS_MILES = 3958.76
MIN_HAVERSINE_MILES = 1.0
DISTANCE_EDGES = [0, 300, 700, 1500, np.inf]
DISTANCE_LABELS = ["up to 300", "300–700", "700–1500", "over 1500"]
HISTORY_WARMUP_DAYS = 28
HISTORY_SMOOTHING = 20
QUANTILE_SECONDS = 15
GROUPS = {
    "global": (["_global"], None),
    "equipment": (["equipment"], "global"),
    "pickup": (["pickup"], "global"),
    "delivery": (["delivery"], "global"),
    "route": (["pickup", "delivery"], "global"),
    "route_equipment": (["pickup", "delivery", "equipment"], "route"),
    "equipment_distance": (["equipment", "_distance_band"], "equipment"),
}


def distance_bands(distance):
    return pd.cut(distance, DISTANCE_EDGES, labels=DISTANCE_LABELS, include_lowest=True)


def geographic_terms(loads):
    """Measure endpoint geometry and guard undefined ratios and bearings."""
    pickup_lat, pickup_lon, delivery_lat, delivery_lon = loads[COORDS].to_numpy(dtype=float).T
    lat1, lon1, lat2, lon2 = np.deg2rad([pickup_lat, pickup_lon, delivery_lat, delivery_lon])
    delta_lat, delta_lon = lat2 - lat1, lon2 - lon1
    h = np.sin(delta_lat / 2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(delta_lon / 2)**2
    miles = 2 * EARTH_RADIUS_MILES * np.arcsin(np.sqrt(np.clip(h, 0, 1)))
    use_geometry = miles > MIN_HAVERSINE_MILES
    ratio = np.divide(loads.distance.to_numpy(), miles, out=np.zeros_like(miles), where=use_geometry)
    bearing = np.arctan2(np.sin(delta_lon) * np.cos(lat2),
                         np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(delta_lon))
    return pd.DataFrame({
        "haversine_miles": miles, "signed_lat_delta": delivery_lat - pickup_lat,
        "signed_lon_delta": delivery_lon - pickup_lon, "abs_lat_delta": abs(delivery_lat - pickup_lat),
        "abs_lon_delta": abs(delivery_lon - pickup_lon), "road_to_haversine": ratio,
        "bearing_sin": np.where(use_geometry, np.sin(bearing), 0),
        "bearing_cos": np.where(use_geometry, np.cos(bearing), 0),
        "near_coincident": (~use_geometry).astype(float),
    }, index=loads.index)


def region_labels(loads):
    """Fixed 5° latitude by 10° longitude cells for each endpoint."""
    regions = {}
    for endpoint in ("pickup", "delivery"):
        lat = np.floor(loads[endpoint + "_lat"] / 5).astype(int).astype(str)
        lon = np.floor(loads[endpoint + "_lon"] / 10).astype(int).astype(str)
        regions[endpoint + "_region"] = lat + "/" + lon
    return pd.DataFrame(regions, index=loads.index)


def recency_weights(dates, half_life):
    if half_life <= 0:
        raise ValueError("Half-life must be positive.")
    dates = pd.to_datetime(dates)
    age = (dates.max() - dates).dt.days
    weights = 0.5 ** (age / half_life)
    return weights / weights.mean()


def recent_rows(loads, days):
    dates = pd.to_datetime(loads.date)
    return loads.loc[dates > dates.max() - pd.Timedelta(days, unit="D")]


def _history_keys(loads):
    return loads[["pickup", "delivery", "equipment"]].assign(
        _date=pd.to_datetime(loads.date).dt.normalize(), _global=0,
        _distance_band=distance_bands(loads.distance).astype("string"),
    )


def _smoothed_history(raw, index):
    features = pd.DataFrame(index=index)
    for name, (_, parent) in GROUPS.items():
        median, count = raw[name]
        count = np.nan_to_num(count, nan=0.0)
        if parent:
            fallback = features[parent + "_rpm"].to_numpy()
            median = np.where(count > 0,
                              (median * count + HISTORY_SMOOTHING * fallback) / (count + HISTORY_SMOOTHING),
                              fallback)
        features[name + "_rpm"] = median
        features[name + "_count"] = count
    return features


class HistoricalPricing:
    """Generate forward-only training summaries and freeze one lookup for future rows."""

    def __init__(self, recent_days=None):
        self.recent_days = recent_days

    def fit_transform(self, training):
        source = _history_keys(training).assign(
            _rpm=positive_measurement(training.posted_rate, "posted_rate") /
            positive_measurement(training.distance, "distance")
        ).sort_values("_date", kind="stable")
        self.last_date_ = source._date.max()
        span = (self.last_date_ - source._date.min()).days
        window = pd.Timedelta(self.recent_days or (span + 1), unit="D")
        query = _history_keys(training)
        known = source[source._date > self.last_date_ - window]
        raw, self.lookups_ = {}, {}
        for name, (keys, _) in GROUPS.items():
            dated = [*keys, "_date"]
            summaries = (source.set_index("_date").groupby(keys, sort=False, observed=True)["_rpm"]
                         .rolling(window, closed="left", min_periods=1).agg(["median", "count"]))
            summaries = summaries.loc[~summaries.index.duplicated()]
            aligned = summaries.reindex(pd.MultiIndex.from_frame(query[dated]))
            raw[name] = aligned["median"].to_numpy(), aligned["count"].to_numpy()
            self.lookups_[name] = known.groupby(keys, observed=True)["_rpm"].agg(["median", "count"])
        return _smoothed_history(raw, training.index)

    def transform(self, loads):
        query = _history_keys(loads)
        if not query._date.gt(self.last_date_).all():
            raise ValueError("Frozen historical features require dates after the last training date.")
        raw = {}
        for name, (keys, _) in GROUPS.items():
            index = pd.Index(query[keys[0]]) if len(keys) == 1 else pd.MultiIndex.from_frame(query[keys])
            aligned = self.lookups_[name].reindex(index)
            raw[name] = aligned["median"].to_numpy(), aligned["count"].to_numpy()
        return _smoothed_history(raw, loads.index)


def after_warmup(loads):
    dates = pd.to_datetime(loads.date)
    return loads.loc[dates >= dates.min() + pd.Timedelta(HISTORY_WARMUP_DAYS, unit="D")]


class QuantileBudgetExceeded(RuntimeError):
    """The exact linear-programming solve did not finish within the declared budget."""


class ExperimentalPricing(StructuredPricing):
    """Reuse the sparse structured pipeline with explicit experimental inputs."""

    def __init__(self, *, coordinates=False, market=False, market_squared=True, geography=False,
                 regions_only=False, history=False, quantile_alpha=None):
        super().__init__()
        self.coordinates, self.market, self.market_squared = coordinates, market, market_squared
        self.geography, self.regions_only, self.history = geography, regions_only, history
        self.quantile_alpha = quantile_alpha
        self.inputs = CORE_INPUTS + (COORDS if coordinates else []) + (["market_index"] if market else [])
        if history:
            self.inputs += [key for name in GROUPS for key in (name + "_rpm", name + "_count")]

    def _numeric_terms(self, clean):
        terms = pricing_terms(clean, False, False, coordinates=self.coordinates,
                              market=self.market, market_squared=self.market_squared)
        additions = {}
        if self.geography:
            geography = geographic_terms(clean)
            additions = geography.to_dict("series")
            additions["haversine_miles"] /= 1000
            additions["road_to_haversine"] = geography.road_to_haversine.clip(upper=4)
            additions["d*road_to_haversine"] = terms.d * additions["road_to_haversine"]
        if self.history:
            for name in GROUPS:
                additions["d*history_" + name + "_rpm"] = terms.d * clean[name + "_rpm"]
                additions["d*log_history_" + name + "_count"] = terms.d * np.log1p(clean[name + "_count"])
        return terms.assign(**additions)

    def _categorical_inputs(self, clean):
        if self.regions_only:
            return region_labels(clean)
        labels = super()._categorical_inputs(clean)
        return pd.concat([labels, region_labels(clean)], axis=1) if self.geography else labels

    def fit(self, training, *, sample_weight=None):
        if self.quantile_alpha is None:
            return super().fit(training, sample_weight=sample_weight)
        _, matrix = self._fit_design(training)
        self.regressor_ = QuantileRegressor(quantile=.5, alpha=self.quantile_alpha, solver="highs-ipm",
                                            solver_options={"time_limit": QUANTILE_SECONDS})
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                self.regressor_.fit(matrix.tocsc(), positive_measurement(training.posted_rate, "posted_rate") / 1000)
        except ConvergenceWarning as exc:
            raise QuantileBudgetExceeded(str(exc)) from exc
        self.converged_ = True
        self.iterations_ = int(self.regressor_.n_iter_)
        return self
