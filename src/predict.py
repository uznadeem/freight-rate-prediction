"""Generate submission predictions from the approved model strategies."""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd

from .baseline import POSITIVE_FLOOR_USD
from .final_models import inference_context, load_strategy
from .models import positive_predictions
from .optimization import versions


TRAINING_PATH = "data/train-test.csv"
VALIDATION_PATH = "data/validation.csv"
TEMPLATE_PATH = "data/validation-predictions-template.csv"
DECEMBER_PATH = "data/december-chart-inputs.csv"
SELECTION_PATH = "results/final_model_selection.json"
PROTECTED_INPUTS = (TRAINING_PATH, VALIDATION_PATH, TEMPLATE_PATH, DECEMBER_PATH, "score.py", SELECTION_PATH)
VALIDATION_COLUMNS = ["load_id", "predicted_rate"]
DECEMBER_COLUMNS = ["pickup", "delivery", "distance", "equipment", "weight", "date", "predicted_rate"]
VALIDATION_IDS = {f"TE-{number:06d}" for number in range(1, 12_001)}
DECEMBER_DATES = pd.date_range("2025-12-01", "2025-12-31", freq="D").strftime("%Y-%m-%d").tolist()
TRAINING_ROWS = 48_000


def _columns(frame, expected, label):
    if list(frame.columns) != expected:
        raise ValueError(f"{label} must have these columns in order: {', '.join(expected)}")


def _check_ids(ids, label, expected):
    text = ids.astype("string")
    if text.isna().any() or text.str.strip().eq("").any():
        raise ValueError(f"{label} contains missing load_id values.")
    if text.duplicated().any():
        raise ValueError(f"{label} contains duplicate load_id values.")
    missing, extra = expected - set(text), set(text) - expected
    if missing or extra:
        raise ValueError(f"{label} has {len(missing)} missing and {len(extra)} unexpected load_id values.")


def _check_prices(prices):
    numbers = pd.to_numeric(prices, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    if not (np.isfinite(numbers) & (numbers > 0)).all():
        raise ValueError("Output prices must be finite and strictly positive.")
    if not np.array_equal(numbers, numbers.round(2)):
        raise ValueError("Output prices must be rounded to cents.")


def round_predictions(raw):
    """Check model output and apply the one-cent floor before and after rounding."""
    numbers = raw.astype(float)
    finite = np.isfinite(numbers)
    positive = positive_predictions(numbers)
    rounded = positive.round(2)
    output = rounded.mask(rounded.le(0), POSITIVE_FLOOR_USD)
    _check_prices(output)
    model_adjustments = int((finite & numbers.le(0)).sum())
    rounding_adjustments = int(rounded.le(0).sum())
    return output, {
        "raw_nonfinite_count": int((~finite).sum()),
        "raw_nonpositive_count": model_adjustments,
        "nonpositive_floor_adjustments": model_adjustments,
        "rounding_floor_adjustments": rounding_adjustments,
        "total_floor_adjustments": model_adjustments + rounding_adjustments,
        "floor_usd": POSITIVE_FLOOR_USD,
    }


def populate_validation(load_ids, template, rates):
    """Align row-indexed predictions to the template by the original load_id."""
    _columns(template, VALIDATION_COLUMNS, "Validation template")
    _check_ids(load_ids, "Validation inputs", VALIDATION_IDS)
    _check_ids(template.load_id, "Validation template", VALIDATION_IDS)
    if not load_ids.index.equals(rates.index):
        raise ValueError("Validation rates must align with the validation row index.")
    lookup = pd.Series(rates.to_numpy(), index=load_ids.to_numpy())
    output = template.assign(predicted_rate=template.load_id.map(lookup))
    _check_prices(output.predicted_rate)
    return output


def populate_december(inputs, rates):
    _columns(inputs, DECEMBER_COLUMNS, "December inputs")
    if sorted(inputs.date.astype("string").fillna("").tolist()) != DECEMBER_DATES:
        raise ValueError("December inputs must contain exactly one row for each December 2025 date.")
    if not inputs.index.equals(rates.index):
        raise ValueError("December rates must align with the December row index.")
    output = inputs.assign(predicted_rate=rates)
    _check_prices(output.predicted_rate)
    return output


def prediction_statistics(rates):
    """Summarize written dollar values using the population standard deviation."""
    if rates.empty:
        return {"n": 0}
    return {
        "n": len(rates),
        "minimum": float(rates.min()),
        "maximum": float(rates.max()),
        "mean": float(rates.mean()),
        "median": float(rates.median()),
        "standard_deviation": float(rates.std(ddof=0)),
        "percentiles": {str(p): float(rates.quantile(p / 100)) for p in (1, 5, 25, 50, 75, 95, 99)},
    }


def validation_statistics(inputs, predictions, known_cities):
    rates = inputs.load_id.map(predictions.set_index("load_id").predicted_rate)
    month = pd.to_datetime(inputs.date, format="%Y-%m-%d", errors="raise").dt.strftime("%Y-%m")
    familiarity = inference_context(inputs, known_cities).familiar_cities
    return {
        "overall": prediction_statistics(rates),
        "by_month": {str(key): prediction_statistics(group) for key, group in rates.groupby(month)},
        "by_equipment": {str(key): prediction_statistics(group) for key, group in rates.groupby(inputs.equipment)},
        "by_city_familiarity": {
            "known": prediction_statistics(rates.loc[familiarity]),
            "unfamiliar": prediction_statistics(rates.loc[~familiarity]),
        },
    }


def december_statistics(predictions):
    rates = predictions.predicted_rate
    return {
        "overall": prediction_statistics(rates),
        "minimum_dates": predictions.loc[rates.eq(rates.min()), "date"].tolist(),
        "maximum_dates": predictions.loc[rates.eq(rates.max()), "date"].tolist(),
    }


def _checksum(path):
    with path.open("rb") as source:
        return sha256(source.read()).hexdigest()


def _fit_and_predict(strategy, training, inputs, label):
    print(f"Fitting {label} on {len(training):,} labeled loads", flush=True)
    start = perf_counter()
    strategy.fit(training)
    fitted_at = perf_counter()
    raw = strategy.predict_raw(inputs)
    inferred_at = perf_counter()
    rates, diagnostics = round_predictions(raw)
    report = {
        "fit_seconds": fitted_at - start,
        "inference_seconds": inferred_at - fitted_at,
        "n_predictions": len(rates),
        "calibration": getattr(strategy, "calibration_report_", None),
        **diagnostics,
        "components": {
            name: {
                "huber_parameters": model.params,
                "converged": model.converged_,
                "iterations": model.iterations_,
                "scaling": model.scaler_.get_params(),
                "weight_median_lb": model.cleaner_.weight_median_,
                "market_index_median": model.cleaner_.market_index_median_,
            }
            for name, model in strategy.models_.items()
        },
    }
    return rates, report


def generate_predictions(root):
    """Refit selected models and publish checked CSVs and their descriptive summary."""
    root = Path(root)
    before = {path: _checksum(root / path) for path in PROTECTED_INPUTS}
    selection_path = root / SELECTION_PATH
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    full = load_strategy(selection_path, "full")
    december = load_strategy(selection_path, "december")
    full_columns = selection["strategies"]["full"]["required_columns_by_component"]["primary"]
    training = pd.read_csv(root / TRAINING_PATH, usecols=[*full_columns, "posted_rate"])
    if len(training) != TRAINING_ROWS:
        raise ValueError(f"Expected {TRAINING_ROWS:,} labeled training rows.")
    training_dates = pd.to_datetime(training.date, format="%Y-%m-%d", errors="raise")
    if not training_dates.between("2025-01-01", "2025-10-31").all():
        raise ValueError("Final training requires labeled January–October 2025 records.")
    validation = pd.read_csv(root / VALIDATION_PATH, usecols=["load_id", *full_columns], dtype={"load_id": "string"})
    template = pd.read_csv(root / TEMPLATE_PATH, dtype={"load_id": "string"})
    december_inputs = pd.read_csv(root / DECEMBER_PATH, dtype={"date": "string"})

    full_rates, full_report = _fit_and_predict(full, training, validation, "full-schema strategy")
    december_rates, december_report = _fit_and_predict(december, training, december_inputs, "December strategy")
    validation_output = populate_validation(validation.load_id, template, full_rates)
    december_output = populate_december(december_inputs, december_rates)
    after = {path: _checksum(root / path) for path in PROTECTED_INPUTS}
    if before != after:
        raise RuntimeError("A protected input changed during prediction generation.")

    strategies = {}
    for name, report in [("full", full_report), ("december", december_report)]:
        recorded = selection["strategies"][name]
        strategies[name] = {
            "policy": recorded["policy"], "configurations": recorded["components"],
            "required_columns_by_component": recorded["required_columns_by_component"],
            **report,
        }
    summary_path = "results/prediction_summary.json"
    summary = {
        "model_selection": SELECTION_PATH,
        "training": {
            "n": len(training),
            "first_date": training_dates.min().date().isoformat(),
            "last_date": training_dates.max().date().isoformat(),
            "recency_weight_reference_date": training_dates.max().date().isoformat(),
        },
        "strategies": strategies,
        "validation": validation_statistics(validation, validation_output, full.known_cities_),
        "december": december_statistics(december_output),
        "outputs": {},
        "protected_input_sha256": {"before": before, "after": after},
        "versions": versions(),
    }
    # Stage the full set before replacing a previous run's files.
    with TemporaryDirectory(dir=root, prefix=".predictions-") as staging:
        stage = Path(staging)
        for name, output in [("validation_predictions.csv", validation_output),
                             ("december_predictions.csv", december_output)]:
            path = stage / name
            output.to_csv(path, index=False, float_format="%.2f", lineterminator="\n")
            summary["outputs"][name] = {"rows": len(output), "bytes": path.stat().st_size, "sha256": _checksum(path)}
        report_path = stage / "prediction_summary.json"
        report_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        for name in summary["outputs"]:
            (stage / name).replace(root / name)
        report_path.replace(root / summary_path)
    return summary


def main():
    root = Path(__file__).resolve().parents[1]
    summary = generate_predictions(root)
    for name, output in summary["outputs"].items():
        print(f"Wrote {name} with {output['rows']:,} predictions and SHA-256 {output['sha256']}")
    print("Wrote results/prediction_summary.json")


if __name__ == "__main__":
    main()
