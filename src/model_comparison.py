"""Run Phase 06 with python -m src.model_comparison from the repository root."""

import json
from pathlib import Path
from time import perf_counter

import catboost
import numpy as np
import pandas as pd
import sklearn

from .baseline import CORE_INPUTS, fit_rate_per_mile, predict_rate_per_mile
from .evaluation import evaluate_validation
from .models import CONFIGS, EXTENDED_INPUTS, SEED, FreightRegressor, positive_predictions
from .splitting import split_development


def city_stress_split(training, validation, n_cities=4, *, seed=SEED):
    """Sample sorted training city names without replacement, independently of prices."""
    cities = sorted(set(training["pickup"]) | set(training["delivery"]))
    held = sorted(np.random.default_rng(seed).choice(cities, size=n_cities, replace=False).tolist())
    train_mask = training["pickup"].isin(held) | training["delivery"].isin(held)
    val_mask = validation["pickup"].isin(held) | validation["delivery"].isin(held)
    reduced = training.loc[~train_mask].copy()
    later = validation.loc[val_mask].copy()
    if reduced.empty or later.empty:
        raise ValueError("The fixed city holdout produced an empty training or evaluation subset.")
    if set(held).intersection(reduced["pickup"]) or set(held).intersection(reduced["delivery"]):
        raise RuntimeError("A held-out city appears in stress-test training.")
    return held, reduced, later


def _run(name, feature_set, target, training, validation):
    start = perf_counter()
    if name == "median_rate_per_mile":
        fitted_rate = fit_rate_per_mile(training)
        fit_done = perf_counter()
        raw = predict_rate_per_mile(validation, fitted_rate)
        features = ["distance"]
    else:
        model = FreightRegressor(name, feature_set, target).fit(training)
        fit_done = perf_counter()
        raw = model.predict_raw(validation)
        features = model.feature_names_
    predictions = positive_predictions(raw)
    predict_done = perf_counter()
    return {
        "model": name, "feature_set": feature_set, "target": target, "features": features,
        "n_train": len(training), "fit_seconds": round(fit_done - start, 4),
        "predict_seconds": round(predict_done - fit_done, 4),
        "raw_nonfinite_count": int((~np.isfinite(raw)).sum()),
        "raw_nonpositive_count": int(raw.le(0).sum()),
        "metrics": evaluate_validation(training, validation, predictions),
    }


def _mae(run):
    return run["metrics"]["overall"]["mae"]


def _candidate(run):
    return {key: run[key] for key in ("model", "feature_set", "target")}


def run_comparison(data_path, baseline_path):
    """Fit six fixed primary models, pair targets on the same rows, then refit for the city holdout."""
    start = perf_counter()
    columns = [*CORE_INPUTS, *EXTENDED_INPUTS, "posted_rate"]
    training, validation, reserved = split_development(pd.read_csv(data_path, usecols=columns))
    saved = json.loads(Path(baseline_path).read_text(encoding="utf-8"))
    for key, frame in [("training", training), ("development_validation", validation),
                       ("reserved_internal_test", reserved)]:
        if saved["splits"][key]["n"] != len(frame):
            raise ValueError(f"Split size differs from the saved baseline for {key}.")
    references = {key: value["development_validation"] for key, value in saved["models"].items()}
    primary = [_run(name, group, "posted_rate", training, validation)
               for group in ("core", "extended") for name in CONFIGS]
    primary.sort(key=_mae)
    alternatives = []
    winners = {}
    for group in ("core", "extended"):
        direct = next(run for run in primary if run["feature_set"] == group)
        alternate = _run(direct["model"], group, "rate_per_mile", training, validation)
        alternatives.append(alternate)
        winners[group] = min([direct, alternate], key=_mae)

    held, reduced, later = city_stress_split(training, validation)
    stress = [_run("median_rate_per_mile", "distance_only", "rate_per_mile", reduced, later)]
    for winner in winners.values():
        stress.append(_run(winner["model"], winner["feature_set"], winner["target"], reduced, later))
    for run in primary + alternatives:
        run["mae_improvement"] = {}
        for reference, scores in references.items():
            benchmark = scores["overall"]["mae"]
            delta = benchmark - _mae(run)
            run["mae_improvement"][reference] = {"usd": delta, "percent": 100 * delta / benchmark}

    return {
        "primary_metric": "mae", "metric_units": "Totals in USD; MAPE in percent",
        "seed": SEED, "versions": {"scikit_learn": sklearn.__version__, "catboost": catboost.__version__,
                                   "numpy": np.__version__, "pandas": pd.__version__},
        "splits": saved["splits"], "configurations": CONFIGS,
        "configuration_notes": {
            "random_forest": "Bounded-depth bagged trees with at least five loads per leaf. Sparse one-hot encoding capped at 64 levels per field; rare levels pooled, unknowns use the pool when present.",
            "hist_gradient_boosting": "Absolute-error boosting with fixed rounds and 31 leaves. At most 128 unordered levels per field fit within 255 bins. Unknown codes are missing.",
            "catboost": "Native categorical statistics learned on training only. Fixed depth-six trees and MAE loss limit complexity and align with development scoring.",
            "extended": "market_index availability at quote time is unverified. December lacks the index and coordinates.",
        },
        "baselines": references, "primary_ranked_by_mae": primary,
        "rate_per_mile_target_runs": alternatives,
        "best_primary": _candidate(primary[0]),
        "best_after_target_comparison": {group: _candidate(run) for group, run in winners.items()},
        "best_overall": _candidate(min(winners.values(), key=_mae)),
        "city_stress": {
            "selection": "Four names drawn from sorted January–June endpoint cities with default_rng(seed).",
            "held_out_cities": held, "n_train": len(reduced), "n_validation": len(later),
            "held_out_training_loads": len(training) - len(reduced),
            "held_out_cities_present_in_training": False, "runs": stress,
        },
        "execution_seconds": round(perf_counter() - start, 4),
    }


def main():
    root = Path(__file__).resolve().parents[1]
    results = root / "results"
    report = run_comparison(root / "data" / "train-test.csv", results / "baseline_metrics.json")
    output = results / "model_comparison_metrics.json"
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for run in report["primary_ranked_by_mae"] + report["rate_per_mile_target_runs"]:
        print(f"{run['model']:24} {run['feature_set']:8} {run['target']:14} MAE ${_mae(run):.2f}")
    print(f"Full metrics and stress test: {output}")


if __name__ == "__main__":
    main()
