"""Run the bounded Phase 09B experiments without publishing submission predictions."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from hashlib import file_digest
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from .advanced_experiments import _extreme_band, chronological_folds
from .advanced_features import distance_bands
from .baseline import CORE_INPUTS
from .distance_models import (
    BOUNDARY_WINDOW, CORRECTIONS, MIN_GROUP_COUNT, PRIOR_COUNT, REFERENCE_LIMIT,
    DistanceConfig, DistancePricing, DistanceSpecialists, ResidualCorrection,
    distance_partition, forward_residuals,
)
from .evaluation import evaluate_validation, familiarity_masks, regression_metrics
from .final_model_selection import INDEPENDENCE, _december_groups, _stress_folds, _timefold
from .models import EXTENDED_INPUTS, positive_predictions
from .optimization import versions
from .pricing_experiments import error_distribution
from .pricing_models import SPECS


LONG = "over 1500"
SHORT = ("up to 300", "300–700")
RULES = {
    "minimum_pooled_mae_gain_usd": 1.0,
    "minimum_full_long_haul_mae_gain_usd": 2.0,
    "maximum_short_band_mae_loss_usd": 3.0,
    "maximum_fold_mae_loss_usd": 10.0,
    "maximum_holdout_mae_loss_usd_floor": 5.0,
    "maximum_holdout_mae_loss_fraction": .10,
    "maximum_december_dry_van_300_700_mae_loss_usd": 2.0,
    "maximum_specialist_boundary_p95_absolute_jump_usd": 100.0,
    "near_tie_simplicity_margin_usd": 1.0,
}
PRIMARY_BUDGET = 20
COMBINATION_BUDGET = 4
CORE_BUDGET = 4
FULL, CORE = DistanceConfig(), DistanceConfig("core", 60)
REFERENCE_ARTIFACT = "results/model_improvement_metrics.json"
SELECTION_ARTIFACT = "results/final_model_selection.json"
PROTECTED = (
    "data/train-test.csv", "data/validation.csv", "data/validation-predictions-template.csv",
    "data/december-chart-inputs.csv", "score.py", "validation_predictions.csv", "december_predictions.csv",
    SELECTION_ARTIFACT, "results/prediction_summary.json", REFERENCE_ARTIFACT,
    "results/baseline_metrics.json", "results/model_comparison_metrics.json",
    "results/pricing_experiment_metrics.json", "results/optimization_metrics.json",
    "results/advanced_experiment_metrics.json", "results/final_evaluation_metrics.json",
    "notebooks/01_exploratory_data_analysis.ipynb", "notebooks/02_pricing_error_analysis.ipynb",
    "notebooks/03_generalization_analysis.ipynb",
)


def initial_configurations():
    return {
        "extended_reference": FULL, "core_reference": CORE,
        "rate_per_mile": replace(FULL, target="rate_per_mile"),
        "log_rate_per_mile": replace(FULL, target="log_rate_per_mile"),
        "log_price": replace(FULL, target="log_price"),
        "log_rate_per_mile_rate_design": replace(FULL, target="log_rate_per_mile", design="per_mile"),
        "specialist_two": replace(FULL, boundaries=(1500,)),
        "direct_weight_half": replace(FULL, power=.5),
        "direct_weight_one": replace(FULL, power=1),
        "rate_per_mile_weight_one": replace(FULL, target="rate_per_mile", power=1),
        "fixed_variable": replace(FULL, design="fixed_variable"),
    }


def _score(rows):
    actual, estimates = rows.actual, rows.predicted
    return {
        **regression_metrics(actual, estimates), **error_distribution(actual, estimates),
        "median_signed": float((estimates - actual).median()),
    }


def _groups(rows, columns):
    return {
        str(key) if isinstance(key, str) else " | ".join(key): _score(group)
        for key, group in rows.groupby(columns, observed=True)
    }


def describe(rows):
    return {
        "overall": _score(rows),
        "groups": {field: _groups(rows, field) for field in (
            "distance", "equipment", "month", "city", "route", "per_mile_tail", "price_tail",
        )},
        "distance_and_per_mile_tail": _groups(rows, ["distance", "per_mile_tail"]),
        "distance_and_price_tail": _groups(rows, ["distance", "price_tail"]),
        "december_relevant": _december_groups(rows),
    }


def _price_rows(train, validation, prices):
    familiarity = familiarity_masks(train, validation)
    return pd.DataFrame({
        "actual": validation.posted_rate, "predicted": positive_predictions(prices),
        "month": pd.to_datetime(validation.date).dt.strftime("%Y-%m"),
        "distance": distance_bands(validation.distance), "equipment": validation.equipment,
        "city": np.where(familiarity.unseen_city, "unseen", "seen"),
        "route": np.where(familiarity.unseen_route, "unseen", "seen"),
        "price_tail": _extreme_band(train.posted_rate, validation.posted_rate),
        "per_mile_tail": _extreme_band(train.posted_rate / train.distance, validation.posted_rate / validation.distance),
        "december_distance": validation.distance.between(300, 700),
    }, index=validation.index)


def _model(spec):
    return DistanceSpecialists(spec) if spec.boundaries else DistancePricing(spec)


def _fit_record(model, training):
    return {
        "n_train": len(training), "params": model.params,
        "iterations": model.iterations_, "converged": model.converged_,
        "pickup_cities": int(training.pickup.nunique()), "delivery_cities": int(training.delivery.nunique()),
        "directional_routes": len(training[["pickup", "delivery"]].drop_duplicates()),
        "features": model.feature_names_,
    }


def _distribution(values):
    return {
        "n": len(values), "min": float(values.min()), "p05": float(values.quantile(.05)),
        "median": float(values.median()), "p95": float(values.quantile(.95)), "max": float(values.max()),
        "nonpositive_count": int(values.le(0).sum()),
    }


def _fit_fold(spec, train, validation):
    inputs = validation.drop(columns="posted_rate")
    start = perf_counter()
    model = _model(spec).fit(train)
    fit_done = perf_counter()
    raw = model.predict_raw(inputs)
    predict_done = perf_counter()
    details = {"fit_seconds": fit_done-start, "prediction_seconds": predict_done-fit_done}
    if spec.boundaries:
        assignments = distance_partition(validation.distance, spec.boundaries)
        components = {}
        for band, fitted in enumerate(model.models_):
            fit_rows = model.fit_rows_[band]
            evaluated = validation.iloc[np.flatnonzero(assignments == band)]
            components[str(band)] = _fit_record(fitted, fit_rows)
            if np.isfinite(raw).all():
                components[str(band)]["evaluation"] = evaluate_validation(
                    fit_rows, evaluated, positive_predictions(raw.iloc[np.flatnonzero(assignments == band)]),
                )
        details["components"] = components
        details["converged"] = all(component["converged"] for component in components.values())
        bounds = {}
        for key, jump in model.boundary_jumps(inputs).items():
            boundary = int(key)
            bounds[key] = {
                "same_load_at_knot_long_minus_short": _distribution(jump),
                "p95_absolute_jump": float(jump.abs().quantile(.95)),
            }
            for side, mask in {
                "short_side": validation.distance.between(boundary-BOUNDARY_WINDOW, boundary),
                "long_side": validation.distance.between(boundary, boundary+BOUNDARY_WINDOW, inclusive="right"),
            }.items():
                if np.isfinite(raw).all():
                    bounds[key][side] = regression_metrics(validation.posted_rate.loc[mask], positive_predictions(raw.loc[mask]))
        details["near_boundaries"] = bounds
    else:
        details["components"] = {"0": _fit_record(model, train)}
        details["converged"] = model.converged_
        if spec.design == "fixed_variable":
            details["statistical_components"] = {
                name: _distribution(group) for name, group in model.cost_components(inputs).items()
            }
    return raw, details


def _fold_report(train, validation, raw, details):
    result = {**details, **_timefold(train, validation),
              "raw_nonfinite": int((~np.isfinite(raw)).sum()),
              "raw_nonpositive": int(raw.le(0).sum())}
    if result["raw_nonfinite"]:
        return {**result, "status": "nonfinite"}, None
    rows = _price_rows(train, validation, raw)
    return {**result, "status": "scored", **describe(rows)}, rows


def _report(spec, parts, details):
    return {"configuration": asdict(spec), "folds": details,
            "pooled": describe(pd.concat(parts)) if len(parts) == len(details) else None}


def run_candidate(name, spec, folds):
    result, cache, parts = {}, {}, []
    for fold, train, validation in folds:
        print(f"{name} · {fold} · fitting {len(train):,}", flush=True)
        raw, details = _fit_fold(spec, train, validation)
        result[fold], rows = _fold_report(train, validation, raw, details)
        cache[fold] = (train.index, raw, details["converged"])
        if rows is not None:
            parts.append(rows)
            print(f"  {name} · {fold} · MAE {result[fold]['overall']['mae']:.2f} "
                  f"· {details['fit_seconds']:.1f}s · converged {details['converged']}", flush=True)
    return _report(spec, parts, result), cache


def _fit_jobs(configs, folds, workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks = {pool.submit(run_candidate, name, spec, folds): name for name, spec in configs.items()}
        bundles = {tasks[task]: task.result() for task in as_completed(tasks)}
    return ({name: bundles[name][0] for name in configs}, {name: bundles[name][1] for name in configs})


def _calibrations(base, folds, cached):
    """Reuse matching scored windows only when they are inside the next training period."""
    by_dates = {str(pd.to_datetime(val.date).min().date()): cached[key] for key, _, val in folds}
    if len(folds) > 1 and all(len(t0.index.difference(t1.index)) == 0 for (_, t0, _), (_, t1, _)
                             in zip(folds, folds[1:])):
        start = perf_counter()
        residuals, windows = forward_residuals(folds[-1][1], lambda: DistancePricing(base), by_dates)
        elapsed = perf_counter() - start
        output = {}
        for key, train, _ in folds:
            within = residuals.index.isin(train.index)
            cutoff = str(pd.to_datetime(train.date).max().date())
            output[key] = (residuals.loc[within], [window for window in windows
                           if window["last_residual_date"] <= cutoff], elapsed)
        return output
    output = {}
    for key, train, _ in folds:
        start = perf_counter()
        residuals, windows = forward_residuals(train, lambda: DistancePricing(base))
        output[key] = (residuals, windows, perf_counter() - start)
    return output


def corrected_runs(base_name, base_spec, base_report, cached, folds, modes):
    calibrations = _calibrations(base_spec, folds, cached)
    reports = {}
    for mode in modes:
        parts, details = [], {}
        for key, train, validation in folds:
            calibration, windows, elapsed = calibrations[key]
            start = perf_counter()
            correction = ResidualCorrection(mode).fit(calibration)
            raw = cached[key][1] + correction.predict(validation.drop(columns="posted_rate"))
            previous = base_report["folds"][key]
            metadata = {
                "fit_seconds": previous["fit_seconds"],
                "prediction_seconds": previous["prediction_seconds"],
                "shared_calibration_generation_seconds": elapsed,
                "correction_fit_and_apply_seconds": perf_counter() - start,
                "correction": correction.details(),
                "correction_base": base_name, "oof_windows": windows, "n_oof_residuals": len(calibration),
                "converged": previous["converged"] and all(window["converged"] for window in windows),
                "components": previous["components"],
            }
            details[key], rows = _fold_report(train, validation, raw, metadata)
            if rows is not None:
                parts.append(rows)
        reports[mode] = _report(replace(base_spec, correction=mode), parts, details)
        if reports[mode]["pooled"] is not None:
            print(f"{base_name} + {mode} correction · pooled MAE {mae(reports[mode]):.2f}", flush=True)
    return reports


def mae(run):
    return run["pooled"]["overall"]["mae"] if run["pooled"] is not None else float("inf")


def eligible(run):
    return run["pooled"] is not None and all(
        fit["converged"] and fit["raw_nonfinite"] == fit["raw_nonpositive"] == 0
        for fit in run["folds"].values()
    )


def chronological_support(run, reference, *, core=False):
    if not eligible(run) or mae(reference) - mae(run) < RULES["minimum_pooled_mae_gain_usd"]:
        return False
    if any(fit["overall"]["mae"] - reference["folds"][key]["overall"]["mae"] > RULES["maximum_fold_mae_loss_usd"]
           for key, fit in run["folds"].items()):
        return False
    if core:
        group = "dry_van_300_to_700_inclusive"
        return (run["pooled"]["december_relevant"][group]["mae"] -
                reference["pooled"]["december_relevant"][group]["mae"] <= RULES["maximum_december_dry_van_300_700_mae_loss_usd"])
    distances, baseline = run["pooled"]["groups"]["distance"], reference["pooled"]["groups"]["distance"]
    return (distances[LONG]["mae"] <= baseline[LONG]["mae"] - RULES["minimum_full_long_haul_mae_gain_usd"]
            and all(distances[key]["mae"] - baseline[key]["mae"] <= RULES["maximum_short_band_mae_loss_usd"]
                    for key in SHORT)
            and all(knot["p95_absolute_jump"] <= RULES["maximum_specialist_boundary_p95_absolute_jump_usd"]
                    for fit in run["folds"].values() for knot in fit.get("near_boundaries", {}).values()))


def holdout_support(run, reference):
    if not eligible(run):
        return False
    for key, fit in run["folds"].items():
        benchmark = reference["folds"][key]["overall"]["mae"]
        allowed = max(RULES["maximum_holdout_mae_loss_usd_floor"], benchmark * RULES["maximum_holdout_mae_loss_fraction"])
        if fit["overall"]["mae"] - benchmark > allowed:
            return False
    return True


def best_converged(runs, names):
    candidates = [name for name in names if eligible(runs[name])]
    return min(candidates, key=lambda key: mae(runs[key])) if candidates else None


def combination_configurations(runs, specs, target, weight):
    """Combine only directions already supported against their corresponding base."""
    universal = {}
    reference = runs["extended_reference"]
    if target and chronological_support(runs[target], reference):
        if weight and chronological_support(runs[weight], reference):
            proposed = replace(specs[target], power=specs[weight].power)
            if proposed not in specs.values():
                universal["target_and_weight"] = proposed
        if chronological_support(runs["specialist_two"], reference):
            universal["target_and_specialists"] = replace(specs[target], boundaries=(1500,))
    if weight and chronological_support(runs[weight], reference) and chronological_support(runs["fixed_variable"], reference):
        universal["fixed_variable_and_weight"] = replace(specs["fixed_variable"], power=specs[weight].power)
    return universal


def _simplify(spec):
    return (len(spec["boundaries"]), bool(spec["correction"]), spec["design"] != "original",
            spec["target"] != "price", spec["power"] != 0)


def recommend(rolling, stress, scenario):
    reference = scenario + "_reference"
    geography = rolling[reference]["configuration"]["geography"]
    considered = [key for key in stress if key != reference and rolling[key]["configuration"]["geography"] == geography]
    qualified = [key for key in considered if chronological_support(rolling[key], rolling[reference], core=scenario == "core")
                 and holdout_support(stress[key], stress[reference])]
    if qualified:
        best = min(mae(rolling[key]) for key in qualified)
        close = [key for key in qualified if mae(rolling[key]) <= best + RULES["near_tie_simplicity_margin_usd"]]
        selected = min(close, key=lambda key: (_simplify(rolling[key]["configuration"]), mae(rolling[key])))
        reason = "Meets the pooled, fold, distance or December subgroup, convergence, and city-holdout criteria."
    else:
        selected = reference
        reason = "The recorded strategy leads among candidates meeting the practical replacement criteria."
    chosen = rolling[selected]
    return {
        "selected": selected, "reference": reference, "change_recommended": selected != reference,
        "configuration": chosen["configuration"], "rationale": reason, "qualified": qualified,
        "pooled_mae": mae(chosen), "pooled_mae_improvement_usd": mae(rolling[reference]) - mae(chosen),
        "holdout_mae": {seed: f["overall"]["mae"] for seed, f in stress[selected]["folds"].items()},
    }


def verify_references(root, rolling, stress=None):
    """Compare fresh predictions with an independent aggregation of the saved fold metrics."""
    saved = json.loads((root / REFERENCE_ARTIFACT).read_text(encoding="utf-8"))
    audit = {}
    for name, prior in [("extended_reference", "extended_30"), ("core_reference", "core_60")]:
        original = saved["rolling"][prior]
        counts = [fit["overall"]["n"] for fit in original["folds"].values()]
        pooled_mae = sum(fit["overall"]["mae"] * fit["overall"]["n"] for fit in original["folds"].values()) / sum(counts)
        previous = original["pooled"]["overall"]
        current = rolling[name]["pooled"]["overall"]
        for metric in ("mae", "rmse", "mape_pct", "r2", "median_absolute"):
            if not np.isclose(previous[metric], current[metric], atol=1e-7, rtol=1e-8):
                raise ValueError(f"Reference reproduction failed for {name} {metric}.")
        if not np.isclose(pooled_mae, current["mae"]) or current["n"] != sum(counts):
            raise ValueError("The independent weighted reference aggregate differs.")
        bands = rolling[name]["pooled"]["groups"]["distance"]
        for group, values in bands.items():
            assert all(np.isclose(values[key], original["pooled"]["groups"]["distance"][group][key])
                       for key in ("n", "mae", "mape_pct"))
        audit[name] = {
            "saved_fold_weighted_mae": pooled_mae, "reproduced": current,
            "distance": {band: {"n": v["n"], "mae": v["mae"], "mape_pct": v["mape_pct"],
                                "absolute_error_share_pct": 100*v["n"]*v["mae"]/(current["n"]*current["mae"])}
                         for band, v in bands.items()},
        }
        if stress is not None:
            for seed, fit in stress[name]["folds"].items():
                assert np.isclose(fit["overall"]["mae"], saved["stress"][prior]["folds"][seed]["overall"]["mae"])
    return audit


def _comparisons(rolling):
    for name, run in rolling.items():
        if run["pooled"] is not None:
            reference = "core_reference" if run["configuration"]["geography"] == "core" else "extended_reference"
            base = mae(rolling[reference])
            run["gain_vs_selected_reference"] = {"usd": base - mae(run), "pct": 100*(base-mae(run))/base if base else None}


def run_experiments(loads, root, workers):
    start = perf_counter()
    folds = list(chronological_folds(loads))
    specs = initial_configurations()
    # The references start first and are verified before the candidate sweep.
    references = {key: specs[key] for key in ("extended_reference", "core_reference")}
    rolling, cache = _fit_jobs(references, folds, workers)
    audit = verify_references(root, rolling)
    print("Verified fresh chronological references against Phase 08", flush=True)
    results, raw = _fit_jobs({name: cfg for name, cfg in specs.items() if name not in references}, folds, workers)
    rolling.update(results)
    cache.update(raw)
    ref = rolling["extended_reference"]
    alt = best_converged(rolling, ["rate_per_mile", "log_rate_per_mile", "log_price", "log_rate_per_mile_rate_design"])
    weight = best_converged(rolling, ["direct_weight_half", "direct_weight_one"])
    for mode, report in corrected_runs("extended_reference", FULL, ref, cache["extended_reference"], folds, CORRECTIONS).items():
        rolling["correction_" + mode] = report

    optional = combination_configurations(rolling, specs, alt, weight)
    if chronological_support(rolling["specialist_two"], ref):
        optional["specialist_three"] = replace(FULL, boundaries=(700, 1500))
    if optional:
        extra, raw = _fit_jobs(optional, folds, workers)
        rolling.update(extra)
        cache.update(raw)
        specs.update(optional)
    correction = best_converged(rolling, ["correction_" + mode for mode in CORRECTIONS])
    components = {}
    if correction and chronological_support(rolling[correction], ref):
        base = best_converged(rolling, [
            name for name, spec in specs.items() if spec.geography == "extended" and not spec.boundaries
            and name != "extended_reference" and chronological_support(rolling[name], ref)
        ])
        if base:
            mode = rolling[correction]["configuration"]["correction"]
            rolling["candidate_and_correction"] = corrected_runs(base, specs[base], rolling[base], cache[base], folds, [mode])[mode]
            components["candidate_and_correction"] = {"base": base, "correction": correction}

    # Transfer the leading target, direct weighting, and supported reduced-schema adjustments.
    core = {}
    for name in (alt, weight):
        if name:
            core["core_" + name] = replace(specs[name], geography="core", half_life=60)
    if chronological_support(rolling["fixed_variable"], ref):
        core["core_fixed_variable"] = replace(CORE, design="fixed_variable")
    if core:
        extra, raw = _fit_jobs(core, folds, workers)
        rolling.update(extra)
        cache.update(raw)
        specs.update(core)
    core_candidates = list(core)
    if correction and chronological_support(rolling[correction], ref):
        mode = rolling[correction]["configuration"]["correction"]
        name = "core_correction_" + mode
        rolling[name] = corrected_runs("core_reference", CORE, rolling["core_reference"],
                                       cache["core_reference"], folds, [mode])[mode]
        core_candidates.append(name)

    combinations = [name for name in optional if name != "specialist_three"] + list(components)
    full_candidates = [key for key, run in rolling.items()
                       if key != "extended_reference" and run["configuration"]["geography"] == "extended"]
    if len(full_candidates) > PRIMARY_BUDGET or len(combinations) > COMBINATION_BUDGET or len(core_candidates) > CORE_BUDGET:
        raise RuntimeError("The declared experiment budget was exceeded.")
    _comparisons(rolling)

    # Stress the strongest chronological fits, with one explicit specialist check.
    promising = sorted([key for key in full_candidates if chronological_support(rolling[key], ref)], key=lambda key: mae(rolling[key]))
    leading = best_converged(rolling, full_candidates)
    shortlist = list(dict.fromkeys([*promising[:2], *([leading] if leading else []), "specialist_two"]))[:4]
    core_shortlist = [name for name in core_candidates if chronological_support(rolling[name], rolling["core_reference"], core=True)]
    selected = ["extended_reference", "core_reference", *shortlist, *core_shortlist]
    correction_bases = {}
    for key in selected:
        if rolling[key]["configuration"]["correction"]:
            correction_bases[key] = next(iter(rolling[key]["folds"].values()))["correction_base"]
    fitted = {key: specs[key] for key in [*selected, *correction_bases.values()] if key in specs}
    stress_folds, holdout_info = _stress_folds(folds[1])
    stress, stress_cache = _fit_jobs(fitted, stress_folds, workers)
    for base in dict.fromkeys(correction_bases.values()):
        modes = {key: rolling[key]["configuration"]["correction"]
                 for key, source in correction_bases.items() if source == base}
        corrected = corrected_runs(base, specs[base], stress[base], stress_cache[base], stress_folds, dict.fromkeys(modes.values()))
        stress.update({key: corrected[mode] for key, mode in modes.items()})
    stress = {key: stress[key] for key in selected}
    verify_references(root, rolling, stress)
    _comparisons(stress)
    recommendation = {
        "evaluation_protocol": INDEPENDENCE, "criteria": RULES,
        "huber_parameters": {**SPECS["scaled"], "max_iter": REFERENCE_LIMIT},
        "alternate_target_alpha": "0.1 times the training IQR of posted_rate / 1000 divided by the target IQR. Use 0.1 for a near-constant target.",
        "full": recommend(rolling, stress, "extended"), "december": recommend(rolling, stress, "core"),
    }
    return {
        "evaluation_protocol": INDEPENDENCE, "versions": versions(), "criteria": RULES,
        "huber_parameters": recommendation["huber_parameters"], "alpha_rule": recommendation["alternate_target_alpha"],
        "folds": {key: _timefold(train, val) for key, train, val in folds}, "reference_audit": audit,
        "rolling": rolling, "stress": stress, "city_holdouts": holdout_info,
        "strongest_alternative_target": alt, "strongest_direct_weight": weight,
        "combinations": combinations, "combination_components": components,
        "three_band_tested": "specialist_three" in rolling,
        "budget": {"full": len(full_candidates), "combined": len(combinations), "december": len(core_candidates)},
        "recalibration": {"min_group_count": MIN_GROUP_COUNT, "equipment_shrinkage_prior_count": PRIOR_COUNT,
                          "residual_definition": "actual minus predicted dollars from earlier-only fits"},
        "boundary_window_miles": BOUNDARY_WINDOW, "elapsed_seconds": perf_counter()-start,
    }, recommendation


def _hashes(root):
    output = {}
    for name in PROTECTED:
        with (root / name).open("rb") as handle:
            output[name] = file_digest(handle, "sha256").hexdigest()
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    before = _hashes(root)
    selection = json.loads((root / SELECTION_ARTIFACT).read_text(encoding="utf-8"))
    for scenario, config in [("full", FULL), ("december", CORE)]:
        recorded = selection["strategies"][scenario]
        assert recorded["policy"] == "single" and recorded["components"]["primary"] == {
            "geography": config.geography, "half_life": config.half_life, "piecewise": "none", "max_iter": REFERENCE_LIMIT,
        }
    loads = pd.read_csv(root / "data/train-test.csv", usecols=[*CORE_INPUTS, *EXTENDED_INPUTS, "posted_rate"])
    metrics, recommendation = run_experiments(loads, root, args.workers)
    after = _hashes(root)
    if before != after:
        raise RuntimeError("A protected file changed during the experiments.")
    metrics["protected_sha256"] = after
    for name, report in [("distance_experiment_metrics", metrics), ("distance_model_recommendation", recommendation)]:
        path = root / "results" / (name + ".json")
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"Wrote {path}", flush=True)


if __name__ == "__main__":
    main()
