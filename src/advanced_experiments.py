"""Phase 07B rolling development and city-holdout experiments."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from .advanced_features import (
    HISTORY_SMOOTHING, HISTORY_WARMUP_DAYS, QUANTILE_SECONDS, ExperimentalPricing, HistoricalPricing,
    QuantileBudgetExceeded, after_warmup, distance_bands, geographic_terms, recency_weights, recent_rows,
)
from .baseline import CORE_INPUTS
from .evaluation import familiarity_masks, regression_metrics
from .model_comparison import city_stress_split
from .models import EXTENDED_INPUTS, positive_predictions
from .optimization import CITY_SEEDS, versions
from .pricing_experiments import error_distribution
from .pricing_models import COORDS, SPECS, StructuredPricing


FOLDS = {
    "may_june": ("2025-05-01", "2025-07-01"),
    "july_august": ("2025-07-01", "2025-09-01"),
    "september_october": ("2025-09-01", "2025-11-01"),
}
QUANTILE_ALPHAS = (.0001, .001, .01)
REFERENCE = {"core": {}, "extended": {"coordinates": True, "market": True}}
GEO = {
    "geo_extended": {**REFERENCE["extended"], "geography": True},
    "geo_without_market": {"coordinates": True, "geography": True},
    "geo_regions_only": {"coordinates": True, "geography": True, "regions_only": True},
}


def chronological_folds(loads):
    dates = pd.to_datetime(loads.date)
    for name, (start, end) in FOLDS.items():
        yield name, loads.loc[(dates >= "2025-01-01") & (dates < start)], loads.loc[(dates >= start) & (dates < end)]


def specifications():
    configs = {}
    for schema, features in REFERENCE.items():
        configs[schema] = {"strategy": "reference", "reference": schema, "features": features}
        for half_life in (30, 60, 90):
            configs[f"{schema}_half_{half_life}"] = {
                **configs[schema], "strategy": "recency", "half_life": half_life,
            }
        configs[f"{schema}_recent_90"] = {**configs[schema], "strategy": "recency", "recent_days": 90}
        matched = f"{schema}_warmup_reference"
        configs[matched] = {**configs[schema], "strategy": "matched_reference", "warmup": True}
        for variant, days in [("history", None), ("history_recent", 90)]:
            configs[f"{schema}_{variant}"] = {
                "strategy": "history", "reference": matched, "full_training_reference": schema,
                "features": {**features, "history": True}, "warmup": True, "history_days": days,
            }
    for name, features in {
        "coordinates_only": {"coordinates": True}, "market_only": {"market": True},
        "extended_first_order": {**REFERENCE["extended"], "market_squared": False},
    }.items():
        configs[name] = {"strategy": "ablation", "reference": "extended", "features": features}
    for name, features in GEO.items():
        configs[name] = {"strategy": "geography", "reference": "extended", "features": features}
    return configs


def coordinate_diagnostics(loads):
    endpoints = []
    for side in ("pickup", "delivery"):
        coords = loads[[side, side + "_lat", side + "_lon"]]
        endpoints.append(coords.set_axis(["city", "lat", "lon"], axis=1))
    distinct = pd.concat(endpoints).drop_duplicates()
    coordinates = geographic_terms(loads)
    ratio = coordinates.loc[coordinates.near_coincident.eq(0), "road_to_haversine"]
    return {
        "n": len(loads), "cities": int(distinct.city.nunique()),
        "cities_with_multiple_coordinates": int(distinct.groupby("city").size().gt(1).sum()),
        "outside_coordinate_bounds": int((distinct.lat.abs().gt(90) | distinct.lon.abs().gt(180)).sum()),
        "near_coincident_loads": int(coordinates.near_coincident.sum()),
        "road_shorter_than_haversine": int(loads.distance.lt(coordinates.haversine_miles).sum()),
        "ratio_above_clip": int(ratio.gt(4).sum()),
        "ratio_quantiles": {str(p): ratio.quantile(p / 100) for p in [0, 1, 50, 95, 99, 100]},
        "haversine_road_pearson": coordinates.haversine_miles.corr(loads.distance),
    }


def fit_experiment(config, train, validation):
    """Fit using training only and build evaluation inputs without accessing targets."""
    start = perf_counter()
    inputs = validation.drop(columns="posted_rate", errors="ignore")
    fit_rows = recent_rows(train, config["recent_days"]) if "recent_days" in config else train
    history = None
    if config["features"].get("history"):
        history = HistoricalPricing(config["history_days"])
        fit_rows = pd.concat([fit_rows, history.fit_transform(fit_rows)], axis=1)
    if config.get("warmup"):
        fit_rows = after_warmup(fit_rows)
    weights = recency_weights(fit_rows.date, config["half_life"]) if "half_life" in config else None
    if config["strategy"] == "reference":
        model = StructuredPricing(schema=config["reference"])
    else:
        model = ExperimentalPricing(**config["features"])
    model.fit(fit_rows, sample_weight=weights)
    fitted = perf_counter()
    if history is not None:
        inputs = pd.concat([inputs, history.transform(inputs)], axis=1)
    raw = model.predict_raw(inputs)
    return raw, fit_rows, {
        "n_fit": len(fit_rows), "first_fit_date": str(pd.to_datetime(fit_rows.date).min().date()),
        "last_fit_date": str(pd.to_datetime(fit_rows.date).max().date()),
        "fit_pickup_cities": int(fit_rows.pickup.nunique()), "fit_delivery_cities": int(fit_rows.delivery.nunique()),
        "fit_directional_routes": int(fit_rows[["pickup", "delivery"]].drop_duplicates().shape[0]),
        "required_input_columns": [column for column in model.inputs if column in train.columns],
        "features": model.feature_names_, "converged": model.converged_, "iterations": model.iterations_,
        "fit_seconds": fitted - start, "inference_seconds": perf_counter() - fitted,
        "raw_nonfinite": int((~np.isfinite(raw)).sum()), "raw_nonpositive": int(raw.le(0).sum()),
    }


def _extreme_band(train_values, evaluation_values):
    lower, upper = train_values.quantile([.01, .99])
    return np.select([evaluation_values < lower, evaluation_values > upper], ["low", "high"], default="middle")


def _sample_rows(train, fit_rows, validation, raw):
    familiarity = familiarity_masks(fit_rows, validation)
    return pd.DataFrame({
        "actual": validation.posted_rate, "predicted": positive_predictions(raw),
        "month": pd.to_datetime(validation.date).dt.strftime("%Y-%m"),
        "distance": distance_bands(validation.distance), "equipment": validation.equipment,
        "market_observation": np.where(validation.market_index.isna(), "missing", "present"),
        "city": np.where(familiarity.unseen_city, "unseen", "seen"),
        "route": np.where(familiarity.unseen_route, "unseen", "seen"),
        "price_tail": _extreme_band(train.posted_rate, validation.posted_rate),
        "per_mile_tail": _extreme_band(train.posted_rate / train.distance, validation.posted_rate / validation.distance),
    }, index=validation.index)


def score_predictions(rows):
    return {**regression_metrics(rows.actual, rows.predicted), **error_distribution(rows.actual, rows.predicted)}


def summarize(rows):
    grouped = {}
    for field in ["month", "distance", "equipment", "market_observation", "city", "route", "price_tail", "per_mile_tail"]:
        grouped[field] = {str(key): score_predictions(group) for key, group in rows.groupby(field, observed=True)}
    return {"overall": score_predictions(rows), "groups": grouped}


def _run(name, config, folds):
    parts, report = [], {}
    for key, train, validation in folds:
        print(f"{name} · {key} · {len(train):,} training rows", flush=True)
        start = perf_counter()
        try:
            raw, fit_rows, details = fit_experiment(config, train, validation)
        except QuantileBudgetExceeded as exc:
            report[key] = {"status": "solver_unsuccessful", "fit_seconds": perf_counter() - start, "message": str(exc)}
            continue
        rows = _sample_rows(train, fit_rows, validation, raw)
        parts.append(rows)
        report[key] = {"status": "scored", **details, **summarize(rows)}
        print(f"  {name} · {key} · MAE {report[key]['overall']['mae']:.2f}, {details['fit_seconds']:.1f}s", flush=True)
    return {"configuration": config, "folds": report,
            "pooled": summarize(pd.concat(parts)) if len(parts) == len(folds) else None}


def _run_jobs(configs, folds, workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(_run, name, config, folds): name for name, config in configs.items()}
        results = {jobs[job]: job.result() for job in as_completed(jobs)}
    return {key: results[key] for key in configs}


def _run_quantile(folds, workers):
    """Probe the complete first-fold design at the middle alpha before scheduling further solves."""
    pilots, trials = {}, {}
    for schema, features in REFERENCE.items():
        config = {"strategy": "quantile", "reference": schema, "features": {**features, "quantile_alpha": .001}}
        pilots[schema] = _run(f"{schema}_quantile_feasibility", config, folds[:1])
        if pilots[schema]["pooled"] is not None:
            for alpha in QUANTILE_ALPHAS:
                trials[f"{schema}_quantile_{alpha}"] = {
                    **config, "features": {**features, "quantile_alpha": alpha},
                }
    return pilots, _run_jobs(trials, folds, workers) if trials else {}


def _comparisons(runs):
    for result in runs.values():
        baseline = runs[result["configuration"]["reference"]]
        if result["pooled"] is None:
            continue
        pairs = [("pooled", result["pooled"], baseline["pooled"])]
        pairs += [(key, fit, baseline["folds"][key]) for key, fit in result["folds"].items()]
        for _, score, reference in pairs:
            base_mae = reference["overall"]["mae"]
            gain = base_mae - score["overall"]["mae"]
            score["mae_gain"] = {"usd": gain, "percent": 100 * gain / base_mae if base_mae else None}


def _stress_shortlist(runs):
    keys = ["core", "extended", *GEO]
    for strategy in ("ablation", "recency", "quantile", "history"):
        candidates = [
            (name, result) for name, result in runs.items()
            if result["configuration"]["strategy"] == strategy and result["pooled"] is not None
            and all(fold["converged"] for fold in result["folds"].values())
        ]
        if candidates:
            name, best = max(candidates, key=lambda pair: pair[1]["pooled"]["mae_gain"]["percent"])
            keys.extend([best["configuration"]["reference"], name])
    return list(dict.fromkeys(keys))


def run_investigation(loads, workers):
    start = perf_counter()
    geography = coordinate_diagnostics(loads)
    print("Coordinate diagnostics", geography, flush=True)
    folds = list(chronological_folds(loads))
    pilots, quantile = _run_quantile(folds, workers)
    runs = _run_jobs(specifications(), folds, workers)
    runs.update(quantile)
    _comparisons(runs)
    _, train, validation = folds[1]
    holdouts, stress_folds = {}, []
    for seed in CITY_SEEDS:
        held, reduced, later = city_stress_split(train, validation, seed=seed)
        holdouts[str(seed)] = {"cities": held, "n_train": len(reduced), "n_evaluation": len(later),
                               "training_endpoint_overlap": {endpoint: sorted(set(held) & set(reduced[endpoint]))
                                                             for endpoint in ["pickup", "delivery"]}}
        stress_folds.append((str(seed), reduced, later))
    shortlist = _stress_shortlist(runs)
    stress = _run_jobs({key: runs[key]["configuration"] for key in shortlist}, stress_folds, workers)
    _comparisons(stress)
    market = pd.DataFrame({"month": pd.to_datetime(loads.date).dt.strftime("%Y-%m"), "index": loads.market_index})
    market_by_month = {
        month: {"n": len(group), "missing": int(group["index"].isna().sum()),
                "p10": group["index"].quantile(.1), "median": group["index"].median(), "p90": group["index"].quantile(.9)}
        for month, group in market.groupby("month")
    }
    return {
        "evaluation_protocol": "Three expanding development cross-validation folds. September–October was observed in Phase 07.",
        "versions": versions(), "huber_parameters": SPECS["scaled"], "quantile_alpha_values": QUANTILE_ALPHAS,
        "quantile_solver": {"method": "highs-ipm", "quantile": .5, "time_limit_seconds": QUANTILE_SECONDS},
        "historical_pricing": {"warmup_days": HISTORY_WARMUP_DAYS, "smoothing_count": HISTORY_SMOOTHING,
                               "recent_variant_days": 90, "same_day_targets": "excluded"},
        "folds": {k: {"n_train": len(t), "n_evaluation": len(v), "first_training_date": t.date.min(),
                      "last_training_date": t.date.max(), "first_evaluation_date": v.date.min(),
                      "last_evaluation_date": v.date.max()} for k, t, v in folds},
        "coordinates": geography, "market_by_month": market_by_month, "runs": runs,
        "quantile_feasibility": pilots, "city_holdouts": holdouts, "stress_runs": stress,
        "elapsed_seconds": perf_counter() - start,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    loads = pd.read_csv(root / "data/train-test.csv", usecols=[*CORE_INPUTS, *EXTENDED_INPUTS, "posted_rate"])
    report = run_investigation(loads, args.workers)
    output = root / "results/advanced_experiment_metrics.json"
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {output}", flush=True)


if __name__ == "__main__":
    main()
