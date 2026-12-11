"""Fit and use the selected freight pricing strategies from a versioned JSON file."""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .advanced_features import ExperimentalPricing, recency_weights
from .baseline import CORE_INPUTS
from .calibration import PROPORTIONAL_CALIBRATION, ResidualCorrection, forward_residuals
from .models import positive_predictions
from .pricing_models import COORDS, EQUIPMENT, SPECS


DISTANCE_KNOTS = (300, 700, 1500)
HALF_LIVES = (30, 60)
GEOGRAPHIES = ("core", "extended", "cities_and_regions", "regions_only")
PIECEWISE_OPTIONS = ("none", "hinges", "interactions")
POLICIES = ("single", "missing_market", "missing_market_or_unseen")


@dataclass(frozen=True)
class PricingConfig:
    geography: str
    half_life: int | None = None
    piecewise: str = "none"
    max_iter: int = SPECS["scaled"]["max_iter"]

    def __post_init__(self):
        if self.geography not in GEOGRAPHIES or self.piecewise not in PIECEWISE_OPTIONS:
            raise ValueError("Unsupported freight pricing feature specification.")
        if self.half_life is not None and self.half_life not in HALF_LIVES:
            raise ValueError("Use a previously evaluated half-life of 30 or 60 days.")
        if self.max_iter <= 0:
            raise ValueError("The optimizer needs a positive iteration limit.")

    @property
    def required_columns(self):
        return [*CORE_INPUTS, *(COORDS if self.geography != "core" else []),
                *(["market_index"] if self.geography == "extended" else [])]


def distance_hinges(distance):
    """Continuous positive-part ramps in thousands of road miles."""
    return pd.DataFrame({f"hinge_{knot}": (distance - knot).clip(lower=0) / 1000
                         for knot in DISTANCE_KNOTS}, index=distance.index)


class CandidatePricing(ExperimentalPricing):
    """Fit one structured, optionally time-weighted Huber candidate."""

    def __init__(self, config):
        self.config = config
        geography = config.geography
        super().__init__(
            coordinates=geography != "core", market=geography == "extended",
            geography=geography in ("cities_and_regions", "regions_only"),
            regions_only=geography == "regions_only",
        )
        self.params["max_iter"] = config.max_iter

    def _numeric_terms(self, clean):
        terms = super()._numeric_terms(clean)
        if self.config.piecewise == "none":
            return terms
        hinges = distance_hinges(clean.distance)
        columns = hinges.to_dict("series")
        if self.config.piecewise == "interactions":
            for name, hinge in hinges.items():
                for equipment in EQUIPMENT:
                    columns[f"{name}*{equipment}"] = hinge * clean.equipment.eq(equipment).astype(float)
                if self.market:
                    columns[f"{name}*m"] = hinge * clean.market_index
        return terms.assign(**columns)

    def fit(self, training):
        weights = None
        if self.config.half_life is not None:
            weights = recency_weights(training.date, self.config.half_life)
        return super().fit(training, sample_weight=weights)


def inference_context(loads, known_cities):
    """Read availability and city familiarity from the original inputs."""
    observed_market = pd.Series(False, index=loads.index)
    if "market_index" in loads:
        observed_market = np.isfinite(pd.to_numeric(loads.market_index, errors="coerce").to_numpy(
            dtype=float, na_value=np.nan,
        ))
    coordinates = loads.reindex(columns=COORDS).apply(pd.to_numeric, errors="coerce")
    valid_coordinates = (
        coordinates[["pickup_lat", "delivery_lat"]].abs().le(90).all(axis=1)
        & coordinates[["pickup_lon", "delivery_lon"]].abs().le(180).all(axis=1)
    )
    familiar = loads.pickup.isin(known_cities) & loads.delivery.isin(known_cities)
    return pd.DataFrame({"observed_market": observed_market, "coordinates": valid_coordinates,
                         "familiar_cities": familiar}, index=loads.index)


def routing_branches(context, policy):
    """Choose a prediction branch without fitted values or target information."""
    if policy not in POLICIES:
        raise ValueError(f"Unknown routing policy {policy!r}.")
    if policy == "single":
        return pd.Series("primary", index=context.index, name="branch")
    primary = context.observed_market
    if policy == "missing_market_or_unseen":
        primary = primary & context.familiar_cities
    return pd.Series(np.select(
        [primary & context.coordinates, context.coordinates], ["primary", "geographic"], default="core",
    ), index=context.index, name="branch")


class PredictionStrategy:
    """Refit the recorded components and return positive prices in original row order."""

    def __init__(self, policy, components, *, calibration=None):
        if policy not in POLICIES:
            raise ValueError(f"Unknown routing policy {policy!r}.")
        expected = {"primary"} if policy == "single" else {"primary", "geographic", "core"}
        if set(components) != expected:
            raise ValueError(f"Expected components {sorted(expected)} for {policy}.")
        if policy != "single" and (
            components["primary"].geography != "extended"
            or components["geographic"].geography not in ("cities_and_regions", "regions_only")
            or components["core"].geography != "core"
        ):
            raise ValueError("Routing requires extended, market-free geographic, and core components.")
        if calibration is not None and (calibration != PROPORTIONAL_CALIBRATION or policy != "single"
                                        or components["primary"].geography != "extended"):
            raise ValueError("The approved proportional calibration requires a single extended model.")
        self.policy = policy
        self.components = dict(components)
        self.calibration = calibration

    def fit(self, training):
        models = {}
        for branch, config in self.components.items():
            model = CandidatePricing(config).fit(training)
            if not model.converged_:
                raise RuntimeError(f"Huber did not converge for the '{branch}' component.")
            models[branch] = model
        if self.calibration is not None:
            config = self.components["primary"]
            labeled = training[[*config.required_columns, "posted_rate"]]
            residuals, windows = forward_residuals(labeled, lambda: CandidatePricing(config),
                                                   include_final_period=True)
            if not all(window["converged"] for window in windows):
                raise RuntimeError("Huber did not converge in an earlier-only calibration window.")
            correction = ResidualCorrection("per_mile").fit(residuals)
            self.correction_ = correction
            self.calibration_report_ = {
                **self.calibration,
                **correction.details(),
                "n_oof_residuals": len(residuals),
                "windows": windows,
                "band_counts": correction.band_counts_,
                "fallback_bands": [band for band in correction.band_counts_ if band not in correction.bands_],
            }
        self.models_ = models
        self.known_cities_ = set(training.pickup) | set(training.delivery)
        return self

    def branches(self, loads):
        if not hasattr(self, "models_"):
            raise RuntimeError("Fit the pricing strategy before predicting.")
        if self.policy == "single":
            return pd.Series("primary", index=loads.index, name="branch")
        return routing_branches(inference_context(loads, self.known_cities_), self.policy)

    def predict_raw(self, loads):
        """Return model estimates before applying the positive price floor."""
        branch = self.branches(loads).to_numpy()
        prices = np.empty(len(loads), dtype=float)
        for name, model in self.models_.items():
            positions = np.flatnonzero(branch == name)
            if len(positions):
                prices[positions] = model.predict_raw(loads.iloc[positions]).to_numpy()
        raw = pd.Series(prices, index=loads.index, name="predicted_rate")
        if self.calibration is not None:
            raw = raw.add(self.correction_.predict(loads)).rename("predicted_rate")
        return raw

    def predict(self, loads):
        return positive_predictions(self.predict_raw(loads))


def load_strategy(path, scenario):
    """Load 'full' or 'december' from the final model-selection artifact."""
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    if document["schema_version"] != 1:
        raise ValueError("Unsupported final selection artifact version.")
    if document["huber_parameters"] != SPECS["scaled"] or document["distance_knots_miles"] != list(DISTANCE_KNOTS):
        raise ValueError("The artifact does not match the installed pricing specification.")
    strategy = document["strategies"][scenario]
    return PredictionStrategy(strategy["policy"],
                              {key: PricingConfig(**value) for key, value in strategy["components"].items()},
                              calibration=strategy.get("calibration"))
