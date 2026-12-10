import json

import numpy as np
import pandas as pd
import pytest

from src.baseline import run_experiment
from src.model_comparison import city_stress_split, run_comparison
from src.models import CONFIGS, FreightRegressor


def historical_loads():
    i = np.arange(240)
    cities = np.array(list("ABCDEFGH"))
    dates = np.concatenate([pd.date_range("2025-01-01", periods=160),
                            pd.date_range("2025-07-01", periods=60),
                            pd.date_range("2025-09-01", periods=20)])
    distance = 100 + 3 * i
    return pd.DataFrame({
        "date": dates, "pickup": cities[i % 8], "delivery": cities[(i // 8 + 1) % 8],
        "distance": distance, "weight": 1000 + i, "equipment": np.where(i % 2, "Van", "Reefer"),
        "pickup_lat": 32 + i % 8, "delivery_lat": 36.0, "pickup_lon": -90.0,
        "delivery_lon": -88 + i % 4, "market_index": 1 + i / 2000,
        "posted_rate": distance * (2 + (i % 7) / 10),
    })


def test_city_selection_is_target_blind_and_excludes_both_endpoints():
    loads = historical_loads()
    train, val = loads.iloc[:160], loads.iloc[160:220]
    held, reduced, later = city_stress_split(train, val)
    held_again, _, _ = city_stress_split(train.iloc[::-1].drop(columns="posted_rate"),
                                         val.drop(columns="posted_rate"))
    assert held == held_again and len(held) == 4
    assert set(held).isdisjoint(set(reduced.pickup) | set(reduced.delivery))
    expected = val.pickup.isin(held) | val.delivery.isin(held)
    pd.testing.assert_frame_equal(later, val[expected])
    assert reduced.date.max() < later.date.min()


def test_end_to_end_report_on_synthetic_loads(tmp_path, monkeypatch):
    loads = historical_loads()
    # A reserved record would fail a candidate fit or evaluation.
    loads.loc[220:, ["posted_rate", "distance"]] = np.nan
    data = tmp_path / "labeled.csv"
    baseline = tmp_path / "baseline.json"
    loads.to_csv(data, index=False)
    baseline.write_text(json.dumps(run_experiment(data)))
    fit_indices = []
    original_fit = FreightRegressor.fit

    def record_fit(self, records):
        fit_indices.append(records.index.tolist())
        return original_fit(self, records)

    monkeypatch.setattr(FreightRegressor, "fit", record_fit)
    report = run_comparison(data, baseline)
    json.dumps(report, allow_nan=False)
    primary = report["primary_ranked_by_mae"]
    assert {(r["model"], r["feature_set"]) for r in primary} == {
        (name, group) for name in CONFIGS for group in ["core", "extended"]
    }
    scores = [r["metrics"]["overall"]["mae"] for r in primary]
    assert scores == sorted(scores)
    for run in report["rate_per_mile_target_runs"]:
        winner = next(r for r in primary if r["feature_set"] == run["feature_set"])
        assert run["model"] == winner["model"] and run["target"] == "rate_per_mile"
    stress = report["city_stress"]
    _, reduced, later = city_stress_split(loads.iloc[:160], loads.iloc[160:220])
    assert fit_indices == [list(range(160))] * 8 + [reduced.index.tolist()] * 2
    assert stress["n_train"] == len(reduced) and stress["n_validation"] == len(later)
    for run in primary + report["rate_per_mile_target_runs"] + stress["runs"]:
        metrics = run["metrics"]
        assert set(metrics) == {"overall", "seen_route", "unseen_route", "unseen_city"}
        assert set(metrics["overall"]) == {"n", "mae", "rmse", "mape_pct", "r2"}
        assert metrics["seen_route"]["n"] + metrics["unseen_route"]["n"] == metrics["overall"]["n"]
        assert run["fit_seconds"] >= 0 and run["predict_seconds"] >= 0
        assert run["raw_nonfinite_count"] == 0
    for run in stress["runs"]:
        assert run["metrics"]["unseen_city"]["n"] == len(later)
        assert run["metrics"]["seen_route"]["n"] == 0
    benchmark = report["baselines"]["median_rate_per_mile"]["overall"]["mae"]
    assert primary[0]["mae_improvement"]["median_rate_per_mile"]["usd"] == pytest.approx(benchmark - scores[0])
