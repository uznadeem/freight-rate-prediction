"""Optimize on July–August, persist selection, then score the reserved model-development test."""

import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import pandas as pd

from .baseline import CORE_INPUTS, POSITIVE_FLOOR_USD, fit_rate_per_mile, predict_rate_per_mile
from .evaluation import evaluate_validation, familiarity_masks, regression_metrics
from .model_comparison import city_stress_split
from .models import CONFIGS, EXTENDED_INPUTS, SEED, FreightRegressor, positive_predictions
from .pricing_experiments import error_distribution
from .pricing_models import SPECS, PricingCatBoost, StructuredPricing
from .splitting import split_development


HUBER_TRIALS = {
    "reference": {},
    "epsilon_1.15": {"epsilon": 1.15},
    "epsilon_1.50": {"epsilon": 1.5},
    "alpha_1": {"alpha": 1.0},
    "alpha_10": {"alpha": 10.0},
}
HUBER_WEIGHTS = (0.25, 0.50, 0.75)
CITY_SEEDS = (SEED, 1729)
MIN_MAE_GAIN = 1.0
STRESS_GAIN_FRACTION = 0.10
FINAL_MAX_ITER = 6000
MARKET_LIMITATION = "The market index's business meaning and quote-time availability are unverified."


def versions():
    dependencies = ["numpy", "pandas", "scipy", "scikit-learn", "catboost"]
    return {"python": platform.python_version(), **{name: version(name) for name in dependencies}}


def huber_config(schema, overrides=None, normalized=False):
    return {
        "family": "structured_huber",
        "schema": schema,
        "params": {**SPECS["scaled"], **(overrides or {})},
        "normalized": normalized,
        "target": "(posted_rate / market_index) / 1000" if normalized else "posted_rate / 1000",
        "design": "scaled structured pricing terms with distance-weighted pickup and delivery indicators",
        "scaling": {"name": "StandardScaler", "with_mean": False},
        "encoding": {"name": "OneHotEncoder", "handle_unknown": "ignore", "fields": ["pickup", "delivery"]},
        "required_columns": CORE_INPUTS + (EXTENDED_INPUTS if schema == "extended" else []),
    }


BOOST_CONFIGS = {
    "extended": {
        "family": "market_normalized_catboost", "params": CONFIGS["catboost"],
        "target": "posted_rate / market_index", "required_columns": CORE_INPUTS + EXTENDED_INPUTS,
    },
    "core": {
        "family": "core_hist_gradient_boosting", "params": CONFIGS["hist_gradient_boosting"],
        "target": "posted_rate", "required_columns": CORE_INPUTS,
    },
}
RATE_PER_MILE = {"family": "median_rate_per_mile", "target": "posted_rate / distance",
                 "required_columns": ["distance"]}


def ensemble_config(huber, boosting, weight):
    return {"family": "weighted_ensemble", "huber_weight": weight, "huber": huber, "boosting": boosting,
            "required_columns": huber["required_columns"]}


def blend_prices(huber, boosting, weight):
    """Average aligned total-dollar predictions."""
    if weight not in HUBER_WEIGHTS or not huber.index.equals(boosting.index):
        raise ValueError("Use a predefined Huber weight and aligned predictions.")
    return weight * huber + (1 - weight) * boosting


def _model(config):
    if config["family"] == "structured_huber":
        return StructuredPricing(config["schema"], params=config["params"], normalized=config["normalized"])
    if config["family"] == "market_normalized_catboost":
        return PricingCatBoost(normalized=True)
    if config["family"] == "core_hist_gradient_boosting":
        return FreightRegressor("hist_gradient_boosting", "core")
    raise ValueError(f"Unsupported model family {config['family']!r}.")


def fit_predict(config, train, inputs, *, require_convergence=False):
    """Fit freshly on train, then produce raw dollar predictions from feature-only inputs."""
    family = config["family"]
    if family == "weighted_ensemble":
        huber, first = fit_predict(config["huber"], train, inputs, require_convergence=require_convergence)
        boosting, second = fit_predict(config["boosting"], train, inputs, require_convergence=require_convergence)
        start = perf_counter()
        raw = blend_prices(huber, boosting, config["huber_weight"])
        return raw, _ensemble_details(first, second, perf_counter() - start)

    start = perf_counter()
    if family == "median_rate_per_mile":
        fitted = fit_rate_per_mile(train)
        fit_done = perf_counter()
        raw = predict_rate_per_mile(inputs, fitted)
        details = {"features": ["distance"], "fitted_dollars_per_mile": fitted, "converged": True}
    else:
        model = _model(config).fit(train)
        fit_done = perf_counter()
        converged = getattr(model, "converged_", True)
        if require_convergence and not converged:
            raise RuntimeError(f"Selected Huber failed to converge during January–August refit: {config['params']}")
        raw = model.predict_raw(inputs)
        details = {"features": model.feature_names_, "converged": converged,
                   "iterations": getattr(model, "iterations_", None)}
    details["fit_seconds"] = fit_done - start
    details["prediction_seconds"] = perf_counter() - fit_done
    return raw, details


def _ensemble_details(huber, boosting, blend_seconds):
    return {
        "components": {"huber": huber, "boosting": boosting},
        "converged": huber["converged"] and boosting["converged"],
        "fit_seconds": huber["fit_seconds"] + boosting["fit_seconds"],
        "prediction_seconds": huber["prediction_seconds"] + boosting["prediction_seconds"] + blend_seconds,
    }


def assess(train, evaluation, raw):
    """Score every row, counting invalid raw outputs and recording score diagnostics."""
    raw_nonfinite = int((~np.isfinite(raw)).sum())
    raw_nonpositive = int((np.isfinite(raw) & raw.le(0)).sum())
    prices = positive_predictions(raw)
    return {
        "metrics": evaluate_validation(train, evaluation, prices),
        "errors": error_distribution(evaluation.posted_rate, prices),
        "raw_nonfinite": raw_nonfinite,
        "raw_nonpositive": raw_nonpositive,
    }


def _run(label, config, train, validation, *, require_convergence=False):
    print(f"Fitting {label} on {len(train):,} rows", flush=True)
    raw, details = fit_predict(config, train, validation.drop(columns="posted_rate"),
                               require_convergence=require_convergence)
    report = {"configuration": config, **details, **assess(train, validation, raw)}
    print(f"  MAE {mae(report):.2f}; fit {details['fit_seconds']:.1f}s", flush=True)
    return report, raw


def mae(run):
    return run["metrics"]["overall"]["mae"]


def eligible(run):
    return run["converged"] and run["raw_nonfinite"] == run["raw_nonpositive"] == 0


def select_standalone(runs):
    """Prefer the incumbent when no eligible challenger saves at least one dollar per load."""
    candidates = [key for key, report in runs.items() if eligible(report)]
    if not candidates:
        raise RuntimeError("No converged, reliable Huber candidate.")
    best = min(candidates, key=lambda key: mae(runs[key]))
    if "reference" in candidates and mae(runs["reference"]) - mae(runs[best]) < MIN_MAE_GAIN:
        return "reference"
    return best


def select_final(standalone, ensemble, runs, stress):
    """Promote a blend for a clear gain while guarding against repeatable geographic regression."""
    if not eligible(runs[ensemble]):
        return standalone, "The standalone Huber met the convergence and prediction reliability checks."
    gain = mae(runs[standalone]) - mae(runs[ensemble])
    if any(not eligible(holdout[ensemble]) for holdout in stress):
        return standalone, "The blend failed a convergence or prediction reliability check on the city holdouts."
    geographic_maes = [(mae(holdout[ensemble]), mae(holdout[standalone])) for holdout in stress]
    if all(blend >= (1 + STRESS_GAIN_FRACTION) * base for blend, base in geographic_maes):
        return standalone, "The blend raised MAE by at least 10% on both city holdouts."
    robust = all(blend <= (1 - STRESS_GAIN_FRACTION) * base for blend, base in geographic_maes)
    if gain >= MIN_MAE_GAIN:
        return ensemble, "The blend improved chronological MAE by at least $1 per load."
    if gain >= -MIN_MAE_GAIN and robust:
        return ensemble, "The blend lowered both city-holdout MAEs by at least 10% within $1 chronological MAE."
    return standalone, "The standalone Huber led after applying the chronological and geographic improvement thresholds."


def _final_config(config):
    """Predeclare a larger convergence ceiling for the larger final training window."""
    if config["family"] == "weighted_ensemble":
        return {**config, "huber": _final_config(config["huber"])}
    return {**config, "params": {**config["params"], "max_iter": FINAL_MAX_ITER}}


def _period(frame):
    dates = pd.to_datetime(frame.date)
    return {"n": len(frame), "first_date": str(dates.min().date()), "last_date": str(dates.max().date())}


def record_selection(report):
    """Attach the final decisions using only completed development and geographic metrics."""
    report["selection_policy"] = {
        "minimum_chronological_gain_usd": MIN_MAE_GAIN,
        "geographic_gain_fraction_in_both_holdouts": STRESS_GAIN_FRACTION,
        "geographic_regression_veto_fraction_in_both_holdouts": STRESS_GAIN_FRACTION,
        "refit_huber_iteration_ceiling": FINAL_MAX_ITER,
        "ensemble_weights": HUBER_WEIGHTS, "routing": "none",
        "nonpositive_price_floor_usd": POSITIVE_FLOOR_USD,
    }
    selection = {}
    for schema, trials in report["trials"].items():
        standalone = select_standalone({
            name: run for name, run in trials.items() if run["configuration"]["family"] == "structured_huber"
        })
        ensemble = min(
            (name for name, run in trials.items() if run["configuration"]["family"] == "weighted_ensemble"),
            key=lambda name: mae(trials[name]),
        )
        shortlisted = [holdout["runs"][schema] for holdout in report["city_holdouts"].values()]
        key, reason = select_final(standalone, ensemble, trials, shortlisted)
        availability = (MARKET_LIMITATION if schema == "extended" else
                        "Uses the six fields supplied for December. The specified lane's cities are historically present.")
        selection[schema] = {
            "trial": key, "development_mae": mae(trials[key]), "rationale": f"{reason} {availability}",
            "configuration": _final_config(trials[key]["configuration"]),
        }
    report["selection"] = selection
    return report


def optimize(train, validation):
    """Search and select using January–August records only. This API receives no reserved rows."""
    start = perf_counter()
    runs, predictions, shortlists, stress, standalone = {}, {}, {}, {}, {}
    for schema in ("extended", "core"):
        reports, raw = {}, {}
        runs[schema], predictions[schema] = reports, raw
        for key, overrides in HUBER_TRIALS.items():
            reports[key], raw[key] = _run(f"{schema} {key}", huber_config(schema, overrides), train, validation)
        if schema == "extended":
            reports["normalized"], raw["normalized"] = _run(
                "extended normalized", huber_config(schema, normalized=True), train, validation,
            )
        model_key = select_standalone(reports)
        standalone[schema] = model_key
        strongest_huber = min((key for key in reports if eligible(reports[key])), key=lambda key: mae(reports[key]))
        reports["boosting"], raw["boosting"] = _run(schema + " boosting", BOOST_CONFIGS[schema], train, validation)
        ensemble_keys = []
        for weight in HUBER_WEIGHTS:
            key = f"ensemble_{int(weight*100)}"
            ensemble_keys.append(key)
            tick = perf_counter()
            raw[key] = blend_prices(raw[strongest_huber], raw["boosting"], weight)
            blend_seconds = perf_counter() - tick
            reports[key] = {
                "configuration": ensemble_config(reports[strongest_huber]["configuration"], BOOST_CONFIGS[schema], weight),
                "huber_trial": strongest_huber,
                **_ensemble_details(reports[strongest_huber], reports["boosting"], blend_seconds),
                **assess(train, validation, raw[key]),
            }
        best_ensemble = min(ensemble_keys, key=lambda key: mae(reports[key]))
        shortlists[schema] = list(dict.fromkeys([
            "reference", "alpha_10", model_key, strongest_huber, "boosting", best_ensemble,
        ]))

    missing = validation.market_index.isna()
    missing_market = {}
    for key in ["reference", standalone["extended"], "normalized", "boosting"]:
        missing_market[key] = {
            "originally_missing": regression_metrics(validation.posted_rate.loc[missing],
                                                      positive_predictions(predictions["extended"][key]).loc[missing]),
            "originally_present": regression_metrics(validation.posted_rate.loc[~missing],
                                                      positive_predictions(predictions["extended"][key]).loc[~missing]),
        }

    for seed in CITY_SEEDS:
        held, reduced, later = city_stress_split(train, validation, seed=seed)
        endpoint_overlap = {field: sorted(set(held).intersection(reduced[field])) for field in ["pickup", "delivery"]}
        stress[str(seed)] = {
            "cities": held, "training": _period(reduced), "evaluation": _period(later),
            "training_endpoint_overlap": endpoint_overlap, "runs": {},
        }
        for schema, names in shortlists.items():
            reports, raw_by_trial = {}, {}
            for key in names:
                config = runs[schema][key]["configuration"]
                # Reuse already fitted components if they are in the shortlist.
                if config["family"] == "weighted_ensemble":
                    huber = runs[schema][key]["huber_trial"]
                    raw_huber, info_huber = raw_by_trial[huber]
                    raw_boost, info_boost = raw_by_trial["boosting"]
                    tick = perf_counter()
                    blended = blend_prices(raw_huber, raw_boost, config["huber_weight"])
                    blend_seconds = perf_counter() - tick
                    reports[key] = {
                        "configuration": config, **_ensemble_details(info_huber, info_boost, blend_seconds),
                        **assess(reduced, later, blended),
                    }
                else:
                    reports[key], raw_pred = _run(f"city {seed} {schema} {key}", config, reduced, later)
                    raw_by_trial[key] = raw_pred, reports[key]
            stress[str(seed)]["runs"][schema] = reports

    return record_selection({
        "versions": versions(), "primary_metric": "mae_usd", "training": _period(train),
        "development_validation": _period(validation), "market_index_limitation": MARKET_LIMITATION,
        "trials": runs, "market_index_missingness": missing_market, "city_holdouts": stress,
        "elapsed_seconds": perf_counter() - start,
    })


def final_evaluation(train_and_validation, reserved, selection):
    """Refit exactly the recorded configurations and score every September–October row."""
    start = perf_counter()
    runs = {}
    configs = {schema: picked["configuration"] for schema, picked in selection.items()}
    configs["rate_per_mile"] = RATE_PER_MILE
    masks = familiarity_masks(train_and_validation, reserved)
    month = pd.to_datetime(reserved.date).dt.strftime("%Y-%m")
    distance = pd.cut(reserved.distance, [-np.inf, 300, 700, 1500, np.inf],
                      labels=["up_to_300", "over_300_up_to_700", "over_700_up_to_1500", "over_1500"])
    for key, config in configs.items():
        report, raw = _run(f"final {key}", config, train_and_validation, reserved, require_convergence=True)
        predicted = positive_predictions(raw)
        report["metrics"]["seen_city"] = regression_metrics(
            reserved.posted_rate.loc[~masks.unseen_city], predicted.loc[~masks.unseen_city],
        )
        for label, groups in [("by_month", month), ("by_distance_miles", distance)]:
            report[label] = {
                str(group): regression_metrics(reserved.posted_rate.loc[groups == group],
                                               predicted.loc[groups == group])
                for group in groups.dropna().unique()
            }
        runs[key] = report
    benchmark = mae(runs["rate_per_mile"])
    for key in selection:
        delta = benchmark - mae(runs[key])
        runs[key]["mae_gain_over_reference"] = {"usd": delta, "percent": 100 * delta / benchmark}
    return {"versions": versions(), "training": _period(train_and_validation),
            "reserved_model_development_test": _period(reserved), "runs": runs,
            "elapsed_seconds": perf_counter() - start}


def _write_json(path, report):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["all", "optimize", "final"], default="all")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    data = pd.read_csv(root / "data/train-test.csv", usecols=[*CORE_INPUTS, *EXTENDED_INPUTS, "posted_rate"])
    train, validation, reserved = split_development(data)
    output = root / "results/optimization_metrics.json"
    if args.stage in ("all", "optimize"):
        _write_json(output, optimize(train, validation))
        print(f"Selection recorded in {output}", flush=True)
    if args.stage in ("all", "final"):
        saved = output.read_bytes()
        fixed = json.loads(saved)["selection"]
        report = final_evaluation(pd.concat([train, validation]), reserved, fixed)
        report["optimization_report_sha256"] = sha256(saved).hexdigest()
        report["fixed_selection"] = fixed
        _write_json(root / "results/final_evaluation_metrics.json", report)


if __name__ == "__main__":
    main()
