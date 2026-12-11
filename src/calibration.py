"""Earlier-only residual calibration shared by development and final prediction."""

from time import perf_counter

import numpy as np
import pandas as pd

from .advanced_features import DISTANCE_EDGES, distance_bands
from .pricing_models import positive_measurement


CORRECTIONS = ("global", "distance", "distance_equipment", "per_mile")
MIN_GROUP_COUNT = 30
PRIOR_COUNT = 50
PROPORTIONAL_CALIBRATION = {
    "method": "distance_band_proportional_median",
    "distance_cutoffs_miles": DISTANCE_EDGES[1:-1],
    "minimum_group_size": MIN_GROUP_COUNT,
    "fallback": "global_median",
    "history": "complete_forward_oof",
}
DEVELOPMENT_WINDOWS = (("2025-03-01", "2025-05-01"), ("2025-05-01", "2025-07-01"),
                       ("2025-07-01", "2025-09-01"))
FINAL_WINDOWS = (*DEVELOPMENT_WINDOWS, ("2025-09-01", "2025-11-01"))


def forward_windows(training, *, include_final_period=False):
    """Build earlier-only windows. September–October is reserved for the final fit."""
    dates = pd.to_datetime(training.date, errors="raise")
    windows = FINAL_WINDOWS if include_final_period else DEVELOPMENT_WINDOWS
    for start, end in windows:
        earlier = training.loc[dates < start]
        later = training.loc[(dates >= start) & (dates < end)]
        if len(earlier) and len(later):
            yield start, earlier, later


def forward_residuals(training, estimator_factory, cached=None, *, include_final_period=False):
    """Use earlier-only fits or predictions cached under the exact same training indices."""
    cached = cached or {}
    parts, windows = [], []
    for key, earlier, later in forward_windows(training, include_final_period=include_final_period):
        if key in cached:
            fit_index, predicted, converged = cached[key]
            if not fit_index.equals(earlier.index) or not predicted.index.equals(later.index):
                raise ValueError("Cached residual prediction has a mismatched training or prediction window.")
            reused = True
            fit_details = {}
        else:
            start = perf_counter()
            model = estimator_factory().fit(earlier)
            fitted_at = perf_counter()
            predicted = model.predict_raw(later.drop(columns="posted_rate"))
            converged = model.converged_
            reused = False
            fit_details = {"iterations": getattr(model, "iterations_", None),
                           "fit_seconds": fitted_at - start,
                           "prediction_seconds": perf_counter() - fitted_at}
        if not predicted.index.equals(later.index):
            raise ValueError("Calibration predictions must align with their prediction rows.")
        if not np.isfinite(predicted).all():
            raise ValueError("Calibration predictions must be finite.")
        parts.append(later[["date", "distance", "equipment"]].assign(residual=later.posted_rate - predicted))
        windows.append({"first_training_date": str(pd.to_datetime(earlier.date).min().date()),
                        "last_training_date": str(pd.to_datetime(earlier.date).max().date()),
                        "first_residual_date": str(pd.to_datetime(later.date).min().date()),
                        "last_residual_date": str(pd.to_datetime(later.date).max().date()),
                        "n_train": len(earlier), "n_residuals": len(later), "reused": reused,
                        "converged": converged, **fit_details})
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
        self.band_counts_ = {}
        for band, stats in frame.groupby("band", observed=False).value.agg(["size", "median"]).iterrows():
            count = int(stats["size"])
            self.band_counts_[band] = count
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
