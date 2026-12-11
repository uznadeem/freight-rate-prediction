"""Distance and target experiments built on the existing sparse pricing design."""

from dataclasses import dataclass
import warnings

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import HuberRegressor

from .advanced_features import distance_bands, recency_weights
from .final_models import CandidatePricing, PricingConfig
from .pricing_models import COORDS, EQUIPMENT, SPECS, positive_measurement


TARGETS = ("price", "rate_per_mile", "log_rate_per_mile", "log_price")
CORRECTIONS = ("global", "distance", "distance_equipment", "per_mile")
MIN_GROUP_COUNT = 30
PRIOR_COUNT = 50
BOUNDARY_WINDOW = 100
REFERENCE_LIMIT = 6000


@dataclass(frozen=True)
class DistanceConfig:
    geography: str = "extended"
    half_life: int = 30
    target: str = "price"
    power: float = 0.0
    design: str = "original"
    boundaries: tuple[int, ...] = ()
    correction: str | None = None

    def __post_init__(self):
        if self.geography not in ("extended", "core") or self.half_life not in (30, 60):
            raise ValueError("Use a selected pricing schema and recency half-life.")
        if self.target not in TARGETS or self.power not in (0, .5, 1):
            raise ValueError("Unsupported target or distance power.")
        if self.design not in ("original", "per_mile", "fixed_variable"):
            raise ValueError("Unsupported pricing design.")
        if self.design == "per_mile" and self.target not in ("rate_per_mile", "log_rate_per_mile"):
            raise ValueError("The per-mile feature design requires a per-mile target.")
        if self.design == "fixed_variable" and self.target != "price":
            raise ValueError("Dollar cost components require the direct-price target.")
        if tuple(self.boundaries) not in ((), (1500,), (700, 1500)):
            raise ValueError("Use the predefined distance boundaries.")
        if self.correction is not None and self.correction not in CORRECTIONS:
            raise ValueError("Unsupported residual correction.")


def transform_target(price, miles, representation):
    """Use thousands of dollars, dollars per mile, or natural logs of those units."""
    price = positive_measurement(price, "posted_rate")
    miles = positive_measurement(miles, "distance")
    if representation not in TARGETS or not price.index.equals(miles.index):
        raise ValueError("Expected a supported representation and aligned price and distance.")
    target = price / miles if "per_mile" in representation else price / 1000
    positive_measurement(target, "scaled target")
    return np.log(target) if representation.startswith("log_") else target


def reconstruct_price(target, miles, representation):
    """Return dollar estimates. The caller applies the existing price floor after diagnostics."""
    miles = positive_measurement(miles, "distance")
    if representation not in TARGETS or not target.index.equals(miles.index):
        raise ValueError("Expected a supported representation and aligned target and distance.")
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        value = np.exp(target) if representation.startswith("log_") else target
        return (value * (miles if "per_mile" in representation else 1000)).rename("predicted_rate")


def combined_weights(loads, half_life, power):
    miles = positive_measurement(loads.distance, "distance")
    weights = recency_weights(loads.date, half_life)
    if power == 0:
        return weights
    weighted = weights * (miles / 1000)**power
    return weighted / weighted.mean()


def _target_alpha(direct, target, base_alpha):
    """Match the scale of the L2 penalty using training-only interquartile spreads."""
    price_iqr = direct.quantile(.75) - direct.quantile(.25)
    target_iqr = target.quantile(.75) - target.quantile(.25)
    return float(base_alpha * price_iqr / target_iqr) if min(price_iqr, target_iqr) > 1e-8 else base_alpha


def distance_partition(miles, boundaries):
    """Return left-inclusive band indices. The knot itself belongs to the shorter band."""
    return np.searchsorted(boundaries, positive_measurement(miles, "distance"), side="left")


def per_mile_terms(clean, extended):
    """Represent variable-rate effects directly and retain an inverse-mile base-charge term."""
    d = positive_measurement(clean.distance, "distance") / 1000
    weight = clean.weight / 40000
    terms = {"d": d, "inverse_d": 1 / d, "w": weight,
             "weekend": clean.date.dt.dayofweek.ge(5).astype(float)}
    if extended:
        m = clean.market_index
        terms.update({"m": m, "m^2": m**2, "w*m": weight*m})
        for name in COORDS:
            coord = clean[name] / 100
            terms[name + "/100"] = coord
            terms[name + "*m/100"] = coord*m
    for label in EQUIPMENT:
        indicator = clean.equipment.eq(label).astype(float)
        terms[label] = indicator
        terms[label + "*w"] = indicator*weight
        if extended:
            terms[label + "*m"] = indicator*m
    return pd.DataFrame(terms, index=clean.index)


def fixed_variable_terms(terms):
    """Keep equipment intercepts and distance-multiplied terms from the original design."""
    columns = [name for name in terms if name in (*EQUIPMENT, "d", "d^2")
               or name.startswith("d*") or "d" in name.split("*")[1:]]
    return terms.loc[:, columns]


class DistancePricing(CandidatePricing):
    """One fitted Huber model using a declared target, design and training weights."""

    def __init__(self, specification):
        self.specification = specification
        super().__init__(PricingConfig(specification.geography, specification.half_life, max_iter=REFERENCE_LIMIT))

    def _numeric_terms(self, clean):
        design = self.specification.design
        if design == "per_mile":
            return per_mile_terms(clean, self.market)
        terms = super()._numeric_terms(clean)
        return fixed_variable_terms(terms) if design == "fixed_variable" else terms

    def _design(self, clean):
        if self.specification.design != "per_mile":
            return super()._design(clean)
        terms = self._numeric_terms(clean)
        cities = self.encoder_.transform(self._categorical_inputs(clean))
        return sparse.hstack([sparse.csr_matrix(terms), cities], format="csr"), [
            *terms, *self.encoder_.get_feature_names_out(),
        ]

    def fit(self, training):
        spec = self.specification
        if spec.target == "price" and spec.power == 0:
            return super().fit(training)
        _, matrix = self._fit_design(training)
        target = transform_target(training.posted_rate, training.distance, spec.target)
        params = self.params.copy()
        if spec.target != "price":
            params["alpha"] = _target_alpha(training.posted_rate / 1000, target, SPECS["scaled"]["alpha"])
        self.params = params
        self.regressor_ = HuberRegressor(**params)
        weights = combined_weights(training, spec.half_life, spec.power)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            self.regressor_.fit(matrix, target, sample_weight=weights)
        self.iterations_ = int(self.regressor_.n_iter_)
        self.converged_ = (self.iterations_ < params["max_iter"] and
                           not any(issubclass(w.category, ConvergenceWarning) for w in caught))
        return self

    def _prediction_matrix(self, loads):
        clean = self.cleaner_.transform(loads[self.inputs])
        matrix, _ = self._design(clean)
        return self.scaler_.transform(matrix)

    def predict_raw(self, loads):
        if self.specification.target == "price":
            return super().predict_raw(loads)
        raw = self.regressor_.predict(self._prediction_matrix(loads))
        return reconstruct_price(pd.Series(raw, index=loads.index), loads.distance, self.specification.target)

    def cost_components(self, loads):
        if self.specification.design != "fixed_variable":
            raise ValueError("Cost components require the fixed-variable specification.")
        matrix = self._prediction_matrix(loads)
        coefficients = self.regressor_.coef_
        fixed = np.array([name in EQUIPMENT for name in self.feature_names_])
        fixed_cost = (matrix[:, fixed] @ coefficients[fixed] + self.regressor_.intercept_) * 1000
        variable_price = matrix[:, ~fixed] @ coefficients[~fixed] * 1000
        return pd.DataFrame({"fixed_price": fixed_cost, "variable_price": variable_price,
                             "variable_per_mile": variable_price / loads.distance.to_numpy()},
                            index=loads.index)


class DistanceSpecialists:
    """Fit a separate selected design per band and route on supplied miles."""

    def __init__(self, specification):
        self.specification = specification

    def fit(self, training):
        assignments = distance_partition(training.distance, self.specification.boundaries)
        self.fit_rows_ = [training.iloc[np.flatnonzero(assignments == label)] for label in
                          range(len(self.specification.boundaries) + 1)]
        if any(rows.empty for rows in self.fit_rows_):
            raise ValueError("A distance specialist received no training records.")
        self.models_ = [DistancePricing(self.specification).fit(rows) for rows in self.fit_rows_]
        return self

    def predict_raw(self, loads):
        assignments = distance_partition(loads.distance, self.specification.boundaries)
        prices = np.empty(len(loads), dtype=float)
        for label, model in enumerate(self.models_):
            positions = np.flatnonzero(assignments == label)
            if len(positions):
                prices[positions] = model.predict_raw(loads.iloc[positions]).to_numpy()
        return pd.Series(prices, index=loads.index, name="predicted_rate")

    def boundary_jumps(self, loads):
        """Compare adjacent models at fixed distance for loads near each boundary."""
        jumps = {}
        for label, boundary in enumerate(self.specification.boundaries):
            points = loads.loc[loads.distance.between(boundary - BOUNDARY_WINDOW, boundary + BOUNDARY_WINDOW)]
            at_knot = points.assign(distance=float(boundary))
            if not points.empty:
                jumps[str(boundary)] = (self.models_[label + 1].predict_raw(at_knot) -
                                        self.models_[label].predict_raw(at_knot))
        return jumps


def forward_windows(training):
    """Forecast March–April, then May–June and July–August within the training fold."""
    dates = pd.to_datetime(training.date)
    for start, end in [("2025-03-01", "2025-05-01"), ("2025-05-01", "2025-07-01"),
                       ("2025-07-01", "2025-09-01")]:
        earlier = training.loc[dates < start]
        later = training.loc[(dates >= start) & (dates < end)]
        if len(earlier) and len(later):
            yield start, earlier, later


def forward_residuals(training, estimator_factory, cached=None):
    """Use earlier-only fits or predictions cached under the exact same training indices."""
    cached = cached or {}
    parts, windows = [], []
    for key, earlier, later in forward_windows(training):
        if key in cached:
            fit_index, predicted, converged = cached[key]
            if not fit_index.equals(earlier.index) or not predicted.index.equals(later.index):
                raise ValueError("Cached residual prediction has a mismatched training or prediction window.")
            reused = True
        else:
            model = estimator_factory().fit(earlier)
            predicted = model.predict_raw(later.drop(columns="posted_rate"))
            converged = model.converged_
            reused = False
        if not np.isfinite(predicted).all():
            raise ValueError("Calibration predictions must be finite.")
        parts.append(later[["date", "distance", "equipment"]].assign(residual=later.posted_rate - predicted))
        windows.append({"last_training_date": str(pd.to_datetime(earlier.date).max().date()),
                        "first_residual_date": str(pd.to_datetime(later.date).min().date()),
                        "last_residual_date": str(pd.to_datetime(later.date).max().date()),
                        "n_train": len(earlier), "n_residuals": len(later), "reused": reused,
                        "converged": converged})
    if not parts:
        raise ValueError("No earlier-only residuals are available.")
    return pd.concat(parts), windows


class ResidualCorrection:
    """Calibrate median actual-minus-predicted residuals with sparse-group fallback."""

    def __init__(self, mode):
        if mode not in CORRECTIONS:
            raise ValueError("Unsupported residual correction.")
        self.mode = mode

    def fit(self, calibration):
        value = calibration.residual
        if self.mode == "per_mile":
            value = value / positive_measurement(calibration.distance, "distance")
        self.global_ = float(value.median())
        if not np.isfinite(self.global_):
            raise ValueError("Calibration requires finite residuals.")
        frame = calibration.assign(band=distance_bands(calibration.distance), value=value)
        self.bands_ = {}
        self.groups_ = {}
        for band, stats in frame.groupby("band", observed=True).value.agg(["size", "median"]).iterrows():
            count = int(stats["size"])
            if count >= MIN_GROUP_COUNT:
                self.bands_[band] = float(stats["median"])
        if self.mode == "distance_equipment":
            grouped = frame.groupby(["band", "equipment"], observed=True).value.agg(["size", "median"])
            for (band, equipment), stats in grouped.iterrows():
                count = int(stats["size"])
                if count >= MIN_GROUP_COUNT:
                    parent = self.bands_.get(band, self.global_)
                    self.groups_[(band, equipment)] = (count * stats["median"] + PRIOR_COUNT * parent) / (count + PRIOR_COUNT)
        return self

    def predict(self, loads):
        band = distance_bands(loads.distance).astype(object)
        if self.mode == "global":
            return pd.Series(self.global_, index=loads.index)
        adjustment = band.map(self.bands_).fillna(self.global_)
        if self.mode == "distance_equipment":
            lookup = pd.MultiIndex.from_arrays([band, loads.equipment])
            by_equipment = pd.Series([self.groups_.get(key, np.nan) for key in lookup], index=loads.index)
            adjustment = by_equipment.fillna(adjustment)
        if self.mode == "per_mile":
            adjustment = adjustment * loads.distance
        return adjustment

    def details(self):
        return {"mode": self.mode, "units": "usd_per_mile" if self.mode == "per_mile" else "usd",
                "global_median_adjustment": self.global_, "bands": self.bands_,
                "band_equipment": {f"{band} | {equipment}": value for (band, equipment), value in self.groups_.items()}}
