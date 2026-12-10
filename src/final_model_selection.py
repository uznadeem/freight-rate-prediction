"""Run the bounded Phase 08 comparison and save the selected pricing configurations."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from .advanced_experiments import _sample_rows, chronological_folds, score_predictions
from .baseline import CORE_INPUTS, POSITIVE_FLOOR_USD
from .evaluation import regression_metrics
from .final_models import (
    DISTANCE_KNOTS, CandidatePricing, PredictionStrategy, PricingConfig, inference_context, routing_branches,
)
from .model_comparison import city_stress_split
from .models import EXTENDED_INPUTS
from .optimization import CITY_SEEDS, versions
from .pricing_models import EQUIPMENT, SPECS


MIN_MAE_GAIN = 1.0
MAX_FOLD_LOSS = 10.0
CITY_LOSS_FRACTION = 0.10
CITY_LOSS_FLOOR = 5.0
REFIT_ITERATION_LIMIT = 6000
MAX_NEW_CONFIGS = 12
ROUTING_POLICIES = ("missing_market", "missing_market_or_unseen")
INDEPENDENCE = (
    "All three windows are development cross-validation. Prior development used their outcomes, "
    "including September–October. No untouched labeled test set remains."
)
REFERENCES = {
    "core": PricingConfig("core"),
    "core_30": PricingConfig("core", 30),
    "core_60": PricingConfig("core", 60),
    "extended": PricingConfig("extended"),
    "extended_30": PricingConfig("extended", 30),
    "extended_60": PricingConfig("extended", 60),
    "geo_cities": PricingConfig("cities_and_regions"),
    "geo_regions": PricingConfig("regions_only"),
}
FAMILIES = {
    "core": {"core"}, "full": {"extended"}, "geographic": {"cities_and_regions", "regions_only"},
}


def initial_candidates():
    """Two hinge specifications for each declared reference combination."""
    return {
        f"{name}_{kind}": PricingConfig(REFERENCES[name].geography, REFERENCES[name].half_life, kind)
        for name in ["core", "core_30", "extended_30", "extended_60"]
        for kind in ["hinges", "interactions"]
    }


def _per_group(rows, field):
    return {str(key): {
        **regression_metrics(group.actual, group.predicted),
        "mean_signed": float((group.predicted - group.actual).mean()),
    } for key, group in rows.groupby(field, observed=True)}


def _december_groups(rows):
    dry_van = rows.equipment.eq("Dry Van")
    distance_band = rows.december_distance
    return {
        name: regression_metrics(rows.actual.loc[mask], rows.predicted.loc[mask])
        for name, mask in {
            "dry_van": dry_van, "300_to_700_inclusive": distance_band,
            "dry_van_300_to_700_inclusive": dry_van & distance_band,
            "familiar_cities": rows.city.eq("seen"),
        }.items()
    }


def _score(rows):
    return {
        "overall": score_predictions(rows),
        "groups": {field: _per_group(rows, field) for field in [
            "month", "distance", "equipment", "market_observation", "city", "route", "price_tail", "per_mile_tail",
        ]},
        "december_relevant": _december_groups(rows),
    }


def _timefold(train, validation):
    return {
        "n_train": len(train), "n_eval": len(validation),
        "train_from": str(train.date.min()), "train_to": str(train.date.max()),
        "evaluation_from": str(validation.date.min()), "evaluation_to": str(validation.date.max()),
    }


def run_candidate(name, config, folds):
    details, cached = {}, {}
    for key, train, evaluation in folds:
        print(f"{name} · {key} · {len(train):,} training rows", flush=True)
        started = perf_counter()
        fitted = CandidatePricing(config).fit(train)
        fit_done = perf_counter()
        raw = fitted.predict_raw(evaluation.drop(columns="posted_rate"))
        predicted_at = perf_counter()
        rows = _sample_rows(train, train, evaluation, raw)
        rows["december_distance"] = evaluation.distance.between(300, 700)
        cached[key] = raw
        details[key] = {
            **_score(rows), **_timefold(train, evaluation), "converged": fitted.converged_,
            "iterations": fitted.iterations_, "features": fitted.feature_names_,
            "raw_nonfinite": int((~np.isfinite(raw)).sum()), "raw_nonpositive": int(raw.le(0).sum()),
            "fit_seconds": fit_done - started, "predict_seconds": predicted_at - fit_done,
        }
        print(f"  {name} · {key} · MAE {details[key]['overall']['mae']:.2f} "
              f"· {fitted.iterations_} iterations · {fit_done - started:.1f}s", flush=True)
    pooled = []
    for key, train, evaluation in folds:
        rows = _sample_rows(train, train, evaluation, cached[key])
        rows["december_distance"] = evaluation.distance.between(300, 700)
        pooled.append(rows)
    return {"configuration": asdict(config), "required_columns": config.required_columns,
            "folds": details, "pooled": _score(pd.concat(pooled))}, cached


def _fit_jobs(candidates, folds, workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(run_candidate, name, config, folds): name for name, config in candidates.items()}
        finished = {jobs[job]: job.result() for job in as_completed(jobs)}
    return ({name: finished[name][0] for name in candidates},
            {name: finished[name][1] for name in candidates})


def mae(report):
    return report["pooled"]["overall"]["mae"]


def eligible(report):
    return all(fold["converged"] and fold["raw_nonfinite"] == fold["raw_nonpositive"] == 0
               for fold in report["folds"].values())


def stable_gain(candidate, reference):
    return (eligible(candidate) and mae(reference) - mae(candidate) >= MIN_MAE_GAIN
            and all(run["overall"]["mae"] - reference["folds"][key]["overall"]["mae"] <= MAX_FOLD_LOSS
                    for key, run in candidate["folds"].items()))


def city_reliability(candidate, reference):
    if not eligible(candidate):
        return False
    for seed, run in candidate["folds"].items():
        benchmark = reference["folds"][seed]["overall"]["mae"]
        if run["overall"]["mae"] - benchmark > max(CITY_LOSS_FLOOR, benchmark * CITY_LOSS_FRACTION):
            return False
    return True


def _simplicity(config):
    return ({"none": 0, "hinges": 1, "interactions": 2}[config["piecewise"]],
            config["half_life"] is not None, config["geography"] == "cities_and_regions")


def choose_component(incumbent, names, chronological, holdouts):
    """Prefer the simpler eligible configuration within one dollar of the leading challenger."""
    qualified = [
        name for name in names if name != incumbent
        and stable_gain(chronological[name], chronological[incumbent])
        and city_reliability(holdouts[name], holdouts[incumbent])
    ]
    if not qualified:
        return incumbent
    best = min(mae(chronological[key]) for key in qualified)
    close = [name for name in qualified if mae(chronological[name]) <= best + MIN_MAE_GAIN]
    return min(close, key=lambda key: (_simplicity(chronological[key]["configuration"]), mae(chronological[key])))


def geographic_candidates(rolling):
    """Transfer the best converged market-free hinge representation to the region model."""
    keys = [key for key in initial_candidates() if key.startswith("core") and eligible(rolling[key])]
    best = min(keys, key=lambda key: mae(rolling[key]) - mae(rolling[_matched_reference(key)])) if keys else None
    piecewise = rolling[best]["configuration"]["piecewise"] if best is not None else "hinges"
    return {
        "geo_regions_30": PricingConfig("regions_only", 30),
        "geo_regions_piecewise": PricingConfig("regions_only", piecewise=piecewise),
    }, best


def _matched_reference(name):
    for suffix in ("_hinges", "_interactions"):
        if name.endswith(suffix):
            return name.removesuffix(suffix)
    return {
        "core_30": "core", "core_60": "core", "extended_30": "extended", "extended_60": "extended",
        "geo_regions_30": "geo_regions", "geo_regions_piecewise": "geo_regions",
    }.get(name, name)


def _add_comparisons(results):
    for name, candidate in results.items():
        reference_name = _matched_reference(name)
        if reference_name not in results:
            continue
        reference = results[reference_name]
        gain = mae(reference) - mae(candidate)
        candidate["matched_reference"] = {
            "name": reference_name, "mae_gain_usd": gain,
            "mae_gain_pct": 100 * gain / mae(reference) if mae(reference) else None,
        }


def _branch_report(rows, branches):
    return {
        branch: regression_metrics(rows.actual.loc[branches.eq(branch)], rows.predicted.loc[branches.eq(branch)])
        for branch in ["primary", "geographic", "core"]
    }


def evaluate_policy(policy, components, reports, cache, folds):
    """Apply inference-only branch decisions to cached out-of-fold predictions."""
    details, pooled, branch_names = {}, [], []
    for key, train, evaluation in folds:
        started = perf_counter()
        context = inference_context(evaluation.drop(columns="posted_rate"), set(train.pickup) | set(train.delivery))
        branches = routing_branches(context, policy)
        prices = np.empty(len(evaluation), dtype=float)
        for branch, candidate in components.items():
            mask = branches.eq(branch).to_numpy()
            prediction = cache[candidate][key]
            if not prediction.index.equals(evaluation.index):
                raise ValueError("Cached predictions do not align to this fold.")
            prices[mask] = prediction.to_numpy()[mask]
        raw = pd.Series(prices, index=evaluation.index, name="predicted_rate")
        rows = _sample_rows(train, train, evaluation, raw)
        rows["december_distance"] = evaluation.distance.between(300, 700)
        used = set(branches)
        policy_seconds = perf_counter() - started
        details[key] = {
            **_score(rows), "branches": _branch_report(rows, branches),
            "converged": all(reports[components[branch]]["folds"][key]["converged"] for branch in used),
            "raw_nonfinite": int((~np.isfinite(raw)).sum()), "raw_nonpositive": int(raw.le(0).sum()),
            "routing_seconds": policy_seconds,
            "component_fit_seconds": sum(reports[name]["folds"][key]["fit_seconds"] for name in components.values()),
        }
        pooled.append(rows)
        branch_names.append(branches)
    combined = pd.concat(pooled)
    return {"policy": policy, "components": components, "folds": details,
            "pooled": {**_score(combined), "branches": _branch_report(combined, pd.concat(branch_names))}}


def _stress_folds(fold):
    _, train, evaluation = fold
    stress, holdouts = [], {}
    for seed in CITY_SEEDS:
        held, reduced, later = city_stress_split(train, evaluation, seed=seed)
        stress.append((str(seed), reduced, later))
        holdouts[str(seed)] = {
            **_timefold(reduced, later), "cities": held,
            "training_endpoint_overlap": {col: sorted(set(held) & set(reduced[col])) for col in ["pickup", "delivery"]},
        }
    return stress, holdouts


def _selection_record(policy, components, results, stress, combined):
    configs = {branch: PricingConfig(**{**combined[name]["configuration"], "max_iter": REFIT_ITERATION_LIMIT})
               for branch, name in components.items()}
    return {
        "policy": policy, "component_names": components,
        "components": {branch: asdict(config) for branch, config in configs.items()},
        "required_columns_by_component": {branch: config.required_columns for branch, config in configs.items()},
        "development_mae": mae(results),
        "city_holdout_mae": {seed: value["overall"]["mae"] for seed, value in stress["folds"].items()},
    }


def run_selection(loads, workers):
    started = perf_counter()
    folds = list(chronological_folds(loads))
    initial = initial_candidates()
    models = {**REFERENCES, **initial}
    rolling, cache = _fit_jobs(models, folds, workers)
    geographic, transfer_source = geographic_candidates(rolling)
    models.update(geographic)
    if len(initial) + len(geographic) > MAX_NEW_CONFIGS:
        raise RuntimeError("The experiment exceeds its configuration budget.")
    geo_scores, geo_cache = _fit_jobs(geographic, folds, workers)
    rolling.update(geo_scores)
    cache.update(geo_cache)
    _add_comparisons(rolling)

    stress, holdouts = _stress_folds(folds[1])
    incumbents = {"full": "extended_30", "december": "core", "geographic": "geo_regions"}
    candidates = {
        "full": [key for key, config in models.items() if config.geography in FAMILIES["full"]],
        "december": [key for key, config in models.items() if config.geography in FAMILIES["core"]],
        "geographic": [key for key, config in models.items() if config.geography in FAMILIES["geographic"]],
    }
    to_stress = {"core", "core_30", "core_60", "extended", "extended_30", "extended_60", *candidates["geographic"]}
    for scenario, keys in candidates.items():
        base = rolling[incumbents[scenario]]
        to_stress.update(key for key in keys if stable_gain(rolling[key], base))
    stress_scores, stress_cache = _fit_jobs({key: models[key] for key in models if key in to_stress}, stress, workers)
    _add_comparisons(stress_scores)
    choice = {
        scenario: choose_component(incumbents[scenario], [key for key in keys if key in to_stress],
                                   rolling, stress_scores)
        for scenario, keys in candidates.items()
    }
    components = {"primary": choice["full"], "geographic": choice["geographic"], "core": choice["december"]}
    policies, policy_stress = {}, {}
    for policy in ROUTING_POLICIES:
        policies[policy] = evaluate_policy(policy, components, rolling, cache, folds)
        policy_stress[policy] = evaluate_policy(policy, components, stress_scores, stress_cache, stress)
    full = choice["full"]
    qualified = [
        policy for policy in ROUTING_POLICIES
        if stable_gain(policies[policy], rolling[full]) and city_reliability(policy_stress[policy], stress_scores[full])
    ]
    if qualified:
        strongest = min(mae(policies[policy]) for policy in qualified)
        policy = next(key for key in qualified if mae(policies[key]) <= strongest + MIN_MAE_GAIN)
        full_record = _selection_record(policy, components, policies[policy], policy_stress[policy], rolling)
        full_reason = "Routing improved pooled MAE by at least $1 and met both fold and city reliability limits."
    else:
        full_record = _selection_record("single", {"primary": full}, rolling[full], stress_scores[full], rolling)
        full_reason = "The standalone model met selection criteria. Neither routing policy qualified."
    full_record["rationale"] = full_reason + " The business meaning and quote-time availability of market_index remain unverified."
    core = choice["december"]
    core_record = _selection_record("single", {"primary": core}, rolling[core], stress_scores[core], rolling)
    core_record["rationale"] = (
        "Selected using full development MAE, convergence and fold and city stability."
        " The model uses only the six December fields. December subgroups are supporting evidence."
    )
    selection = {"schema_version": 1, "huber_parameters": SPECS["scaled"],
                 "distance_knots_miles": DISTANCE_KNOTS, "strategies": {"full": full_record, "december": core_record},
                 "evaluation_protocol": INDEPENDENCE, "versions": versions(),
                 "training": {"data": "data/train-test.csv", "window": "all January–October labeled records",
                              "target": "posted_rate / 1000", "scale": "StandardScaler(with_mean=False)",
                              "encoder": "OneHotEncoder(handle_unknown=ignore)", "positive_floor_usd": POSITIVE_FLOOR_USD}}
    for name, record in selection["strategies"].items():
        configs = {key: PricingConfig(**value) for key, value in record["components"].items()}
        print(f"Verifying final {name} convergence on all {len(loads):,} labeled loads", flush=True)
        tick = perf_counter()
        refitted = PredictionStrategy(record["policy"], configs).fit(loads)
        record["full_training_verification"] = {
            "n_train": len(loads), "fit_seconds": perf_counter() - tick,
            "components": {key: {"converged": model.converged_, "iterations": model.iterations_,
                                 "features": model.feature_names_} for key, model in refitted.models_.items()},
        }
    metrics = {
        "evaluation_protocol": INDEPENDENCE, "versions": versions(), "new_configurations": len(initial) + len(geographic),
        "folds": {key: _timefold(t, v) for key, t, v in folds}, "city_holdouts": holdouts,
        "rolling": rolling, "stress": stress_scores, "geographic_hinge_transfer_source": transfer_source,
        "component_selection": choice, "routing": policies, "routing_stress": policy_stress,
        "incumbents": incumbents, "selection_rules": {
            "minimum_pooled_mae_gain_usd": MIN_MAE_GAIN, "max_fold_mae_increase_usd": MAX_FOLD_LOSS,
            "max_city_mae_increase": f"larger of ${CITY_LOSS_FLOOR:g} or {CITY_LOSS_FRACTION:.0%}",
            "simplicity_within_usd": MIN_MAE_GAIN,
        }, "elapsed_seconds": perf_counter() - started,
    }
    return selection, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    loads = pd.read_csv(root / "data/train-test.csv", usecols=[*CORE_INPUTS, *EXTENDED_INPUTS, "posted_rate"])
    selection, metrics = run_selection(loads, args.workers)
    for name, report in [("final_model_selection", selection), ("model_improvement_metrics", metrics)]:
        path = root / "results" / (name + ".json")
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"Wrote {path}", flush=True)


if __name__ == "__main__":
    main()
