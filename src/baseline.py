"""Run the two chronological freight baselines with python -m src.baseline."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .evaluation import evaluate_validation
from .features import build_features
from .preprocessing import FreightPreprocessor
from .splitting import split_development


CORE_INPUTS = ["pickup", "delivery", "distance", "equipment", "weight", "date"]
CATEGORICAL = ["pickup", "delivery", "equipment", "route"]
POSITIVE_FLOOR_USD = 0.01


def _positive_values(series: pd.Series) -> pd.Series:
    values = series.astype("float64")
    if not (np.isfinite(values) & values.gt(0)).all():
        raise ValueError(f"{series.name} must contain finite, positive values.")
    return values


def fit_rate_per_mile(training: pd.DataFrame) -> float:
    """Estimate the median of individual load rates per mile from training alone."""
    rates = _positive_values(training["posted_rate"]) / _positive_values(training["distance"])
    if rates.empty:
        raise ValueError("Cannot fit a rate per mile without training loads.")
    return float(_positive_values(rates.rename("rate_per_mile")).median())


def predict_rate_per_mile(loads: pd.DataFrame, median_rate_per_mile: float) -> pd.Series:
    """Price each load using only its distance and the fitted rate per mile."""
    if not np.isfinite(median_rate_per_mile) or median_rate_per_mile <= 0:
        raise ValueError("The fitted rate per mile must be finite and positive.")
    predictions = _positive_values(loads["distance"]) * median_rate_per_mile
    return _positive_values(predictions.rename("predicted_rate"))


def _floor_nonpositive(raw: pd.Series) -> pd.Series:
    """Replace zero or negative finite prices with one cent. Reject nonfinite output."""
    nonfinite = int((~np.isfinite(raw)).sum())
    if nonfinite:
        raise ValueError(f"Linear regression produced {nonfinite} nonfinite predictions.")
    return raw.mask(raw.le(0), POSITIVE_FLOOR_USD)


class LinearBaseline:
    """Ordinary least squares on core features with training-fitted one-hot categories."""

    def fit(self, training: pd.DataFrame) -> "LinearBaseline":
        inputs = training[CORE_INPUTS]
        cleaner = FreightPreprocessor().fit(inputs)
        features = build_features(cleaner.transform(inputs), "core")
        encoder = ColumnTransformer(
            [("categories", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)],
            remainder="passthrough",
        )
        pipeline = Pipeline([("encode", encoder), ("regression", LinearRegression())])
        pipeline.fit(features, _positive_values(training["posted_rate"]))
        self.preprocessor_, self.pipeline_ = cleaner, pipeline
        return self

    def predict_raw(self, loads: pd.DataFrame) -> pd.Series:
        """Return the unfloored regression estimates, aligned to the input rows."""
        if not hasattr(self, "pipeline_"):
            raise RuntimeError("Call fit before predicting.")
        features = build_features(self.preprocessor_.transform(loads[CORE_INPUTS]), "core")
        return pd.Series(self.pipeline_.predict(features), index=loads.index, name="predicted_rate")

    def predict(self, loads: pd.DataFrame) -> pd.Series:
        return _floor_nonpositive(self.predict_raw(loads))


def run_experiment(data_path: Path) -> dict:
    """Read labeled data and evaluate both models on July–August only."""
    start = perf_counter()
    loads = pd.read_csv(data_path, usecols=[*CORE_INPUTS, "posted_rate"])
    training, validation, reserved = split_development(loads)
    splits = {}
    for name, subset in [("training", training), ("development_validation", validation),
                         ("reserved_internal_test", reserved)]:
        dates = pd.to_datetime(subset["date"], format="%Y-%m-%d")
        splits[name] = {
            "n": len(subset),
            "first_date": dates.min().date().isoformat() if len(subset) else None,
            "last_date": dates.max().date().isoformat() if len(subset) else None,
        }
    median_rate = fit_rate_per_mile(training)
    distance_predictions = predict_rate_per_mile(validation, median_rate)
    linear = LinearBaseline().fit(training)
    raw_linear = linear.predict_raw(validation)
    linear_predictions = _floor_nonpositive(raw_linear)

    models = {
        "median_rate_per_mile": {"features": ["distance"], "training_median_usd_per_mile": median_rate},
        "linear_regression": {
            "features": linear.pipeline_.feature_names_in_.tolist(),
            "one_hot_columns": CATEGORICAL.copy(),
            "training_weight_median_lb": linear.preprocessor_.weight_median_,
            "nonpositive_replacement_usd": POSITIVE_FLOOR_USD,
        },
    }
    for name, raw, predictions in [
        ("median_rate_per_mile", distance_predictions, distance_predictions),
        ("linear_regression", raw_linear, linear_predictions),
    ]:
        models[name]["raw_nonfinite_count"] = int((~np.isfinite(raw)).sum())
        models[name]["raw_nonpositive_count"] = int(raw.le(0).sum())
        models[name]["development_validation"] = evaluate_validation(training, validation, predictions)
    return {
        "primary_metric": "mae",
        "versions": {"numpy": np.__version__, "pandas": pd.__version__, "scikit_learn": sklearn.__version__},
        "splits": splits,
        "models": models,
        "execution_seconds": round(perf_counter() - start, 4),
    }


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    summary = run_experiment(root / "data" / "train-test.csv")
    output = root / "results" / "baseline_metrics.json"
    output.parent.mkdir(exist_ok=True)
    report = json.dumps(summary, indent=2, allow_nan=False)
    output.write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
