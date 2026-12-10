"""Run Phase 06B with python -m src.pricing_experiments. All scored prices are in dollars."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from .baseline import CORE_INPUTS
from .evaluation import evaluate_validation, familiarity_masks
from .model_comparison import city_stress_split
from .models import EXTENDED_INPUTS, positive_predictions
from .pricing_models import COORDS, HybridPricing, PricingCatBoost, StructuredPricing
from .splitting import split_development


def error_distribution(actual, predicted):
    """Signed error is estimate minus actual. Worst shares use ceil(fraction × n) loads."""
    if not actual.index.equals(predicted.index) or actual.empty:
        raise ValueError("Expected nonempty aligned prices.")
    error = predicted - actual
    absolute = error.abs().sort_values(ascending=False)
    total = absolute.sum()
    tails = {}
    for pct in [1, 5, 10]:
        n = int(np.ceil(len(error)*pct/100))
        tails[str(pct)] = {"n": n, "absolute_error_share_pct": float(100*absolute.iloc[:n].sum()/total) if total else 0.0}
    return {"mean_signed": float(error.mean()), "median_absolute": float(absolute.median()),
            "percentiles": {str(p): float(absolute.quantile(p/100)) for p in [50, 75, 90, 95, 99, 100]},
            "worst_shares": tails}


def _groups(error, labels):
    frame = pd.DataFrame({"error": error, "absolute": error.abs(), "group": labels.astype("string").fillna("Missing/invalid")})
    summary = frame.groupby("group").agg(n=("error", "size"), mae=("absolute", "mean"),
                                          mean_signed=("error", "mean"), median_absolute=("absolute", "median"),
                                          total_absolute=("absolute", "sum"))
    total = frame.absolute.sum()
    summary["error_share_pct"] = 100*summary.total_absolute/total if total else 0.0
    return summary.drop(columns="total_absolute").to_dict("index")


def group_diagnostics(training, val, predicted):
    err = predicted - val.posted_rate
    route = familiarity_masks(training, val).seen_route.map({True: "Seen", False: "Unseen"})
    return {name: _groups(err, labels) for name, labels in {
        "distance_miles": pd.cut(val.distance, [-np.inf, 300, 700, 1500, np.inf],
                                 labels=["≤300", "300–700", "700–1500", ">1500"]),
        "equipment": val.equipment,
        "weight_lb": pd.cut(val.weight.where(val.weight.gt(0)), [0, 20000, 30000, 40000, np.inf],
                            labels=["≤20000", "20000–30000", "30000–40000", ">40000"]),
        "month": pd.to_datetime(val.date).dt.strftime("%Y-%m"), "route": route,
        "market_index": pd.cut(val.market_index, [-np.inf, .9, 1.0, 1.2, np.inf],
                               labels=["≤0.9", "0.9–1.0", "1.0–1.2", ">1.2"]),
    }.items()}


def market_diagnostics(loads):
    """Describe observed index values; missing observations are excluded from value statistics."""
    frame = loads.assign(month=pd.to_datetime(loads.date).dt.strftime("%Y-%m"), rpm=loads.posted_rate/loads.distance)
    monthly = {}
    for month, g in frame.groupby("month"):
        s = g.market_index
        monthly[month] = {"n": len(g), "missing": int(s.isna().sum()), "mean": s.mean(), "std": s.std(),
                          "p10": s.quantile(.1), "median": s.median(), "p90": s.quantile(.9),
                          "rpm_pearson": s.corr(g.rpm), "rpm_spearman": s.corr(g.rpm, method="spearman")}
    daily = frame.groupby("date").market_index.agg(["mean", "std"])
    return {"monthly": monthly, "observed_days": len(daily), "daily_mean_min": daily["mean"].min(),
            "daily_mean_max": daily["mean"].max(), "sd_of_daily_means": daily["mean"].std(),
            "mean_within_day_sd": daily["std"].mean(), "pooled_rpm_pearson": frame.market_index.corr(frame.rpm),
            "pooled_rpm_spearman": frame.market_index.corr(frame.rpm, method="spearman")}


def _evaluate(name, model, training, validation, fit_rows=None):
    print(f"Fitting {name} ({len(training) if fit_rows is None else len(fit_rows):,} training rows)", flush=True)
    start = perf_counter()
    model.fit(training if fit_rows is None else fit_rows)
    fitted = perf_counter()
    raw = model.predict_raw(validation)
    pred = positive_predictions(raw)
    end = perf_counter()
    result = {"n_fit": len(training if fit_rows is None else fit_rows), "fit_seconds": fitted-start,
              "predict_seconds": end-fitted, "raw_nonfinite": int((~np.isfinite(raw)).sum()),
              "raw_nonpositive": int(raw.le(0).sum()), "configuration": model.details(),
              "metrics": evaluate_validation(training, validation, pred),
              "errors": error_distribution(validation.posted_rate, pred)}
    print(f"  MAE {result['metrics']['overall']['mae']:.2f}; fit {fitted-start:.1f}s", flush=True)
    return result, pred


def price_extremes(training, val, predictions):
    """Use training 1st/99th percentiles for both total-dollar and per-mile cohorts."""
    report = {}
    for label, train_value, val_value in [
        ("per_mile", training.posted_rate/training.distance, val.posted_rate/val.distance),
        ("total_dollars", training.posted_rate, val.posted_rate),
    ]:
        low, high = train_value.quantile([.01, .99])
        cohorts = {}
        for group, mask in [("low", val_value < low), ("middle", val_value.between(low, high)), ("high", val_value > high)]:
            g = val.loc[mask]
            if g.empty:
                cohorts[group] = {"n": 0}
                continue
            weights = g.weight.where(g.weight.gt(0)).dropna()
            markets = g.market_index.dropna()
            cohorts[group] = {"n": len(g), "median_total": g.posted_rate.median(),
                              "median_rpm": (g.posted_rate/g.distance).median(), "median_miles": g.distance.median(),
                              "median_valid_weight": weights.median() if len(weights) else None,
                              "median_observed_market": markets.median() if len(markets) else None, "equipment_counts": g.equipment.value_counts().to_dict(),
                              "models": {}}
            for name, pred in predictions.items():
                err = pred.loc[mask] - g.posted_rate
                cohorts[group]["models"][name] = {"mae": err.abs().mean(), "mean_signed": err.mean(),
                    "share_of_all_absolute_error_pct": 100*err.abs().sum()/(pred-val.posted_rate).abs().sum()}
        report[label] = {"training_p01": low, "training_p99": high, "groups": cohorts}
    return report


def choose_extended(results):
    """Among converged fits within $1 MAE of the best, prefer the simpler structured specification."""
    order = ["huber_original", "huber_scaled", "huber_expanded", "cat_market", "cat_coordinates",
             "cat_normalized", "hybrid_oof"]
    eligible = [key for key in order if results[key]["configuration"].get("converged", True)]
    scores = {key: results[key]["metrics"]["overall"]["mae"] for key in eligible}
    if "hybrid_oof" in scores and "huber_scaled" in scores and scores["hybrid_oof"] > .99*scores["huber_scaled"]:
        eligible.remove("hybrid_oof")
    best = min(scores[key] for key in eligible)
    return next(key for key in eligible if scores[key] <= best+1)


def run_experiments(data_path, baseline_path):
    start = perf_counter()
    train, val, reserved = split_development(pd.read_csv(data_path, usecols=[*CORE_INPUTS, *EXTENDED_INPUTS, "posted_rate"]))
    reference = json.loads(Path(baseline_path).read_text())["models"]["median_rate_per_mile"]["development_validation"]["overall"]["mae"]
    factories = {"cat_extended": PricingCatBoost, "huber_original": lambda: StructuredPricing(spec="original"),
                 "huber_scaled": StructuredPricing, "huber_expanded": lambda: StructuredPricing(spec="expanded"),
                 "huber_core": lambda: StructuredPricing("core"), "hybrid_oof": HybridPricing,
                 "cat_coordinates": lambda: PricingCatBoost(COORDS), "cat_market": lambda: PricingCatBoost(["market_index"]),
                 "cat_normalized": lambda: PricingCatBoost(normalized=True), "cat_trimmed": PricingCatBoost}
    rpm = train.posted_rate/train.distance
    lo, hi = rpm.quantile([.01, .99])
    retained = train.loc[rpm.between(lo, hi)]
    results, predictions = {}, {}
    for name, make_model in factories.items():
        fit_rows = retained if name == "cat_trimmed" else None
        results[name], predictions[name] = _evaluate(name, make_model(), train, val, fit_rows)
    benchmark = results["cat_extended"]["metrics"]["overall"]["mae"]
    for run in results.values():
        mae = run["metrics"]["overall"]["mae"]
        run["improvement"] = {k: {"usd": v-mae, "pct": 100*(v-mae)/v}
                              for k, v in [("rate_per_mile", reference), ("extended_catboost", benchmark)]}
    extended = choose_extended(results)
    core = "huber_core"
    held, reduced, later = city_stress_split(train, val)
    stress = {}
    for key in [core, extended]:
        stress[key], _ = _evaluate(key+" city holdout", factories[key](), reduced, later)
    groups = group_diagnostics(train, val, predictions["cat_extended"])
    robust = next((key for key in ["huber_scaled", "huber_expanded"] if results[key]["configuration"]["converged"]), "huber_original")
    extremes = price_extremes(train, val, {key: predictions[key] for key in ["cat_extended", robust]})
    errors = (predictions["cat_extended"] - val.posted_rate).abs()
    clean_inputs = val.assign(weight=val.weight.where(val.weight.gt(0)))
    return {"n_train": len(train), "n_validation": len(val), "n_reserved": len(reserved),
            "reference_mae": {"rate_per_mile": reference, "extended_catboost": benchmark}, "runs": results,
            "signed_error_definition": "predicted minus actual USD", "baseline_groups": groups,
            "absolute_error_input_spearman": {k: errors.corr(clean_inputs[k], method="spearman")
                                             for k in ["distance", "weight", *EXTENDED_INPUTS]},
            "market": market_diagnostics(pd.concat([train, val])), "extremes": extremes,
            "training_rpm_filter": {"p01": lo, "p99": hi, "excluded": len(train)-len(retained)},
            "city_stress": {"cities": held, "n_train": len(reduced), "n_validation": len(later), "runs": stress},
            "extended_candidate": extended, "core_candidate": core, "elapsed_seconds": perf_counter()-start}


def main():
    root = Path(__file__).resolve().parents[1]
    result = run_experiments(root/"data/train-test.csv", root/"results/baseline_metrics.json")
    path = root/"results/pricing_experiment_metrics.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
