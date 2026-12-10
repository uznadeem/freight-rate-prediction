from dataclasses import asdict
import json

import numpy as np
import pandas as pd

from src.final_model_selection import (
    REFERENCES, _december_groups, choose_component, evaluate_policy, geographic_candidates,
    initial_candidates, run_candidate, stable_gain,
)
from src.final_models import PricingConfig


def mock_report(mae, folds, config, converged=True):
    return {
        "configuration": asdict(config), "pooled": {"overall": {"mae": mae}},
        "folds": {key: {"overall": {"mae": score}, "converged": converged,
                       "raw_nonfinite": 0, "raw_nonpositive": 0}
                  for key, score in folds.items()},
    }


def test_tuning_scope_and_rolling_hinge_transfer():
    proposed = initial_candidates()
    assert len(proposed) == 8
    reports = {
        name: mock_report(90, {"a": 90, "b": 90}, config) for name, config in REFERENCES.items()
    }
    reports.update({name: mock_report(86, {"a": 85, "b": 87}, config) for name, config in proposed.items()})
    reports["core_30_interactions"] = mock_report(80, {"a": 81, "b": 79}, proposed["core_30_interactions"])
    geographic, transferred = geographic_candidates(reports)
    assert transferred == "core_30_interactions"
    assert len(proposed) + len(geographic) == 10
    assert geographic["geo_regions_piecewise"].geography == "regions_only"
    assert geographic["geo_regions_piecewise"].piecewise == "interactions"
    assert "market_index" not in geographic["geo_regions_piecewise"].required_columns


def test_selection_considers_stability_convergence_city_regression_and_simplicity():
    core = PricingConfig("core")
    config = PricingConfig("core", 30, "hinges")
    reports = {
        "base": mock_report(130, {"a": 170, "b": 100}, core),
        "large_fold_loss": mock_report(120, {"a": 120, "b": 115}, config),
        "city_loss": mock_report(115, {"a": 135, "b": 96}, config),
        "nonconverged": mock_report(75, {"a": 80, "b": 80}, config, converged=False),
        "hinges": mock_report(118.9, {"a": 133, "b": 98}, config),
        "interactions": mock_report(118.0, {"a": 132, "b": 98}, PricingConfig("core", 30, "interactions")),
    }
    city = {
        name: mock_report(100, {"42": 100, "1729": 100}, core) for name in reports
    }
    city["city_loss"] = mock_report(121, {"42": 120, "1729": 123}, config)
    assert not stable_gain(reports["large_fold_loss"], reports["base"])
    assert choose_component("base", list(reports), reports, city) == "hinges"


def synthetic_loads():
    i = np.arange(60)
    distance = 100 + i * 23
    return pd.DataFrame({
        "date": pd.date_range("2025-01-01", periods=60), "pickup": np.where(i % 2, "A", "B"),
        "delivery": np.where(i % 3, "B", "C"), "distance": distance,
        "pickup_lat": 35., "pickup_lon": -83., "delivery_lat": 41., "delivery_lon": -86.,
        "equipment": np.where(i % 2, "Dry Van", "Reefer"), "weight": 25_000 + i,
        "market_index": 1 + i / 1000, "posted_rate": distance * 2.1 + i % 2 * 70 + 150,
    }, index=i[::-1])


def test_routing_only_uses_inference_columns_and_cached_aligned_predictions():
    rows = synthetic_loads()
    train = rows.head(40)
    val = rows.iloc[40:44].assign(market_index=[1.0, None, 1.2, 1.1],
                                  pickup=["A", "A", "Unknown", "B"], pickup_lat=[35, 36, 37, np.nan])
    reports = {}
    predictions = {}
    components = {"primary": "ext", "geographic": "geo", "core": "simple"}
    for key, price in [("ext", 1100), ("geo", 1150), ("simple", 900)]:
        reports[key] = mock_report(100, {"fold": 100}, PricingConfig("core"))
        reports[key]["folds"]["fold"].update(fit_seconds=1)
        predictions[key] = {"fold": pd.Series(price, index=val.index, dtype=float)}
    output = evaluate_policy("missing_market_or_unseen", components, reports, predictions, [("fold", train, val)])
    branches = output["pooled"]["branches"]
    assert {key: item["n"] for key, item in branches.items()} == {"primary": 1, "geographic": 2, "core": 1}
    assert branches["primary"]["mae"] == abs(val.posted_rate.iloc[0] - 1100)
    reassessed = evaluate_policy("missing_market_or_unseen", components, reports, predictions,
                                 [("fold", train, val.assign(posted_rate=5000))])
    assert {key: item["n"] for key, item in reassessed["pooled"]["branches"].items()} == {
        key: item["n"] for key, item in branches.items()
    }


def test_experiment_reports_all_rows_and_december_intersections():
    rows = synthetic_loads()
    train = rows.head(42)
    val = rows.tail(18)
    result, predicted = run_candidate("core", PricingConfig("core"), [("fold", train, val)])
    assert predicted["fold"].index.equals(val.index)
    assert result["pooled"]["overall"]["n"] == len(val)
    assert result["pooled"]["december_relevant"]["familiar_cities"]["n"] == len(val)
    assert sum(x["n"] for x in result["pooled"]["groups"]["distance"].values()) == len(val)
    assert sum(x["n"] for x in result["pooled"]["groups"]["month"].values()) == len(val)
    json.dumps(result, allow_nan=False)
    generic = pd.DataFrame({"actual": [100, 200, 300], "predicted": [120, 200, 320],
                            "equipment": ["Dry Van", "Reefer", "Dry Van"],
                            "december_distance": [True, True, False], "city": ["seen", "seen", "unseen"]})
    groups = _december_groups(generic)
    assert groups["dry_van_300_to_700_inclusive"]["n"] == 1
    assert groups["dry_van_300_to_700_inclusive"]["mae"] == 20
