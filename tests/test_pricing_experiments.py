import numpy as np
import pandas as pd
import pytest

from src.pricing_experiments import (
    choose_extended, error_distribution, group_diagnostics, market_diagnostics, price_extremes,
)


def test_error_sign_percentiles_and_ceiling_tail_shares():
    y = pd.Series([105.] * 101)
    pred = y.copy()
    pred.iloc[:3] += [-40, 20, 10]
    stats = error_distribution(y, pred)
    assert stats["mean_signed"] == pytest.approx(-10/101)
    assert stats["median_absolute"] == 0 and stats["percentiles"]["100"] == 40
    assert stats["worst_shares"]["1"] == pytest.approx({"n": 2, "absolute_error_share_pct": 6000/70})
    assert stats["worst_shares"]["5"] == {"n": 6, "absolute_error_share_pct": 100}
    assert stats["worst_shares"]["10"]["n"] == 11
    assert error_distribution(y, y)["worst_shares"]["1"]["absolute_error_share_pct"] == 0


def test_groups_include_invalid_or_missing_fields_and_distance_boundaries():
    data = pd.DataFrame({"distance": [300, 700, 1500, 1501], "weight": [None, -3, 20000, 40000],
                         "date": ["2025-07-01"]*4, "market_index": [None, .9, 1.0, 1.2],
                         "pickup": list("AABC"), "delivery": list("BCDE"),
                         "equipment": ["Van"]*4, "posted_rate": [100, 200, 300, 400]})
    groups = group_diagnostics(data.iloc[:2], data, data.posted_rate + [-2, 4, 6, 8])
    for table in groups.values():
        assert sum(x["n"] for x in table.values()) == 4
        assert sum(x["error_share_pct"] for x in table.values()) == pytest.approx(100)
    assert groups["distance_miles"]["≤300"]["mean_signed"] == -2
    assert groups["distance_miles"]["300–700"]["mae"] == 4
    assert groups["weight_lb"]["Missing/invalid"]["n"] == 2
    assert groups["route"]["Unseen"]["n"] == 2
    extremes = price_extremes(data.iloc[:2], data, {"test": data.posted_rate + 2})
    assert extremes["total_dollars"]["training_p99"] == 199
    assert extremes["total_dollars"]["groups"]["high"]["n"] == 3


def test_market_uses_observations_and_separates_daily_spread():
    frame = pd.DataFrame({"date": ["2025-01-01"]*2+["2025-01-02"]*2, "market_index": [1,3,2,4],
                          "distance": [100]*4, "posted_rate": [100,300,200,400]})
    result = market_diagnostics(frame)
    assert result["daily_mean_min"] == 2 and result["daily_mean_max"] == 3
    assert result["mean_within_day_sd"] == pytest.approx(np.sqrt(2))
    assert result["monthly"]["2025-01"]["rpm_spearman"] == pytest.approx(1)


def test_selection_excludes_nonconvergence_and_negligible_hybrid_gain():
    names = ["huber_original", "huber_scaled", "huber_expanded", "cat_coordinates",
             "cat_market", "cat_normalized", "hybrid_oof"]
    scores = [80, 105, 104.5, 140, 130, 120, 104.2]
    results = {k: {"configuration": {"converged": k != "huber_original"}, "metrics": {"overall": {"mae": score}}}
               for k, score in zip(names, scores)}
    assert choose_extended(results) == "huber_scaled"
