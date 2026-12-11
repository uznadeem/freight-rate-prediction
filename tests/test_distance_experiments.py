from dataclasses import asdict, replace
import json

import numpy as np
import pandas as pd
import pytest

from src.distance_experiments import (
    CORE, FULL, _calibrations, _stress_folds, chronological_support, combination_configurations,
    holdout_support, initial_configurations, recommend, run_candidate,
)
from src.distance_models import DistanceConfig


def synthetic(n=120):
    i = np.arange(n)
    distance = 100 + (i * 73) % 2300
    cities = np.array(list("ABCDEFGHIJKL"))
    return pd.DataFrame({
        "date": pd.date_range("2025-01-01", periods=n), "distance": distance,
        "pickup": cities[i % 12], "delivery": cities[(i + 5 + i // 24) % 12],
        "equipment": np.where(i % 2, "Dry Van", "Reefer"), "weight": 24_000 + i * 130 % 10_000,
        "posted_rate": 220 + distance * (1.80 + .09 * (i % 3)) + (i * 15 % 80),
    }, index=i[::-1])


def test_report_keeps_every_eval_row_and_consistent_signed_error():
    data = synthetic()
    training, validation = data.iloc[:90], data.iloc[90:]
    result, cache = run_candidate("test_core", CORE, [("fold", training, validation)])
    stats = result["pooled"]["overall"]
    prediction = cache["fold"][1]
    error = prediction - validation.posted_rate
    assert prediction.index.equals(validation.index)
    assert stats["n"] == len(validation)
    assert stats["mean_signed"] == pytest.approx(error.mean())
    assert stats["median_signed"] == pytest.approx(error.median())
    assert stats["mae"] == pytest.approx(error.abs().mean())
    assert sum(group["n"] for group in result["pooled"]["distance_and_per_mile_tail"].values()) == len(validation)
    assert sum(group["n"] for group in result["pooled"]["groups"]["equipment"].values()) == len(validation)
    json.dumps(result, allow_nan=False)


def test_holdouts_are_isolated_and_use_the_established_seeds():
    data = synthetic(243)
    training = data[data.date.lt("2025-07-01")]
    validation = data[~data.index.isin(training.index)]
    folds, info = _stress_folds(("july_august", training, validation))
    assert tuple(info) == ("42", "1729")
    for seed, reduced, later in folds:
        held = set(info[seed]["cities"])
        assert held.isdisjoint(set(reduced.pickup) | set(reduced.delivery))
        assert (later.pickup.isin(held) | later.delivery.isin(held)).all()
        assert reduced.date.max() < later.date.min()


def test_chronological_calibration_never_includes_the_evaluation_window(monkeypatch):
    rows = synthetic(243)
    splits = [
        ("may_june", rows[rows.date.lt("2025-05-01")], rows[rows.date.between("2025-05-01", "2025-06-30")]),
        ("july_august", rows[rows.date.lt("2025-07-01")], rows[rows.date.ge("2025-07-01")]),
    ]
    cached = {key: (t.index, pd.Series(100., index=v.index), True) for key, t, v in splits}
    fits = []

    class Estimator:
        converged_ = True

        def __init__(self, spec):
            pass

        def fit(self, train):
            fits.append(train.date.max())
            return self

        def predict_raw(self, val):
            return pd.Series(100., index=val.index)

    monkeypatch.setattr("src.distance_experiments.DistancePricing", Estimator)
    values = _calibrations(CORE, splits, cached)
    assert fits == [pd.Timestamp("2025-02-28")]
    assert [len(values[key][0]) for key, _, _ in splits] == [61, 122]
    for key, training, validation in splits:
        residual, metadata, _ = values[key]
        assert residual.index.isin(training.index).all()
        assert not residual.index.isin(validation.index).any()
        assert all(w["last_residual_date"] < str(validation.date.min().date()) for w in metadata)


def report(spec, mae, long=200, short=30, converged=True):
    return {"configuration": asdict(spec), "folds": {
        "fold": {"converged": converged, "raw_nonfinite": 0, "raw_nonpositive": 0, "overall": {"mae": mae}},
    }, "pooled": {"overall": {"mae": mae}, "groups": {"distance": {
        "over 1500": {"mae": long}, "up to 300": {"mae": short}, "300–700": {"mae": short},
    }}, "december_relevant": {"dry_van_300_to_700_inclusive": {"mae": short}}}}


def test_selection_requires_pooled_short_distance_convergence_and_geography_gates():
    base = report(FULL, 110)
    weighted = report(replace(FULL, power=.5), 106, long=190)
    short_loss = report(replace(FULL, power=1), 99, long=180, short=34)
    stalled = report(replace(FULL, target="log_rate_per_mile"), 90, long=170, converged=False)
    assert chronological_support(weighted, base)
    assert not chronological_support(short_loss, base)
    assert not chronological_support(stalled, base)
    assert not holdout_support(report(FULL, 113), report(FULL, 100))
    rolling = {"extended_reference": base, "weighted": weighted, "short_loss": short_loss}
    stress = {"extended_reference": base, "weighted": report(FULL, 122), "short_loss": report(FULL, 95)}
    assert recommend(rolling, stress, "extended")["selected"] == "extended_reference"
    stress["weighted"] = report(FULL, 105)
    assert recommend(rolling, stress, "extended")["selected"] == "weighted"


def test_combinations_require_support_from_both_components():
    specs = initial_configurations()
    assert len(specs) == 11
    rolling = {key: report(cfg, 110) for key, cfg in specs.items()}
    rolling["log_price"] = report(specs["log_price"], 106, long=195)
    rolling["direct_weight_half"] = report(specs["direct_weight_half"], 105, long=195)
    combos = combination_configurations(rolling, specs, "log_price", "direct_weight_half")
    assert list(combos) == ["target_and_weight"]
    assert combos["target_and_weight"] == DistanceConfig(target="log_price", power=.5)
