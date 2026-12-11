import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_series_equal

from src import predict
from src.calibration import PROPORTIONAL_CALIBRATION
from src.final_models import load_strategy


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def expected_ids(monkeypatch):
    ids = {"TE-000001", "TE-000002", "TE-000003"}
    monkeypatch.setattr(predict, "VALIDATION_IDS", ids)
    return sorted(ids)


def test_recorded_configs_have_the_expected_primary_models():
    path = ROOT / predict.SELECTION_PATH
    full = load_strategy(path, "full")
    december = load_strategy(path, "december")
    assert full.policy == december.policy == "single"
    assert full.calibration == PROPORTIONAL_CALIBRATION
    assert december.calibration is None
    assert december.components["primary"].required_columns == predict.DECEMBER_COLUMNS[:-1]
    for strategy, schema, half_life in [(full, "extended", 30), (december, "core", 60)]:
        component = strategy.components["primary"]
        assert (component.geography, component.half_life, component.piecewise, component.max_iter) == (
            schema, half_life, "none", 6000,
        )
        assert {"load_id", "quote_signal", "posted_rate"}.isdisjoint(component.required_columns)


def test_validation_aligns_rates_by_id_and_preserves_template_order(expected_ids):
    ids = pd.Series(expected_ids, index=[8, 3, 12])
    template = pd.DataFrame({"load_id": [expected_ids[2], expected_ids[0], expected_ids[1]],
                             "predicted_rate": [None] * 3}, index=[2, 10, 4])
    rates = pd.Series([310.01, 930.58, 120.02], index=ids.index)
    original_ids, original_template, original_rates = ids.copy(), template.copy(), rates.copy()
    result = predict.populate_validation(ids, template, rates)
    assert_frame_equal(result, template.assign(predicted_rate=[120.02, 310.01, 930.58]))
    assert_series_equal(ids, original_ids)
    assert_frame_equal(template, original_template)
    assert_series_equal(rates, original_rates)
    with pytest.raises(ValueError, match="row index"):
        predict.populate_validation(ids, template, rates.iloc[::-1])


@pytest.mark.parametrize(("bad", "message"), [
    ([None, "TE-000002", "TE-000003"], "missing load_id"),
    ([" ", "TE-000002", "TE-000003"], "missing load_id"),
    (["TE-000001", "TE-000001", "TE-000003"], "duplicate load_id"),
    (["TE-000001", "TE-000002"], "1 missing and 0 unexpected"),
    (["TE-000001", "TE-000002", "TE-999999"], "1 missing and 1 unexpected"),
])
def test_detects_missing_duplicate_and_unexpected_ids(expected_ids, bad, message):
    template = pd.DataFrame({"load_id": expected_ids, "predicted_rate": np.nan})
    rates = pd.Series([70.0, 80.0, 90.0])
    with pytest.raises(ValueError, match=message):
        predict.populate_validation(pd.Series(bad), template, rates)
    with pytest.raises(ValueError, match=message):
        predict.populate_validation(template.load_id, pd.DataFrame({"load_id": bad, "predicted_rate": np.nan}), rates)


def december_inputs():
    return pd.DataFrame({
        "pickup": "Lexington", "delivery": "Fort Wayne", "distance": 360, "equipment": "Dry Van",
        "weight": 32_000, "date": predict.DECEMBER_DATES, "predicted_rate": np.nan,
    }).iloc[::-1]


def test_preserves_december_fields_and_requires_exact_columns(expected_ids):
    inputs = december_inputs()
    original = inputs.copy(deep=True)
    rates = pd.Series(np.arange(31) + 500.20, index=inputs.index)
    output = predict.populate_december(inputs, rates)
    assert_frame_equal(output, original.assign(predicted_rate=rates))
    assert_frame_equal(inputs, original)
    with pytest.raises(ValueError, match="columns in order"):
        predict.populate_december(inputs.iloc[:, ::-1], rates)
    with pytest.raises(ValueError, match="exactly one row"):
        predict.populate_december(inputs.assign(date="2025-12-01"), rates)
    with pytest.raises(ValueError, match="columns in order"):
        predict.populate_validation(pd.Series(expected_ids),
                                    pd.DataFrame({"predicted_rate": np.nan, "load_id": expected_ids}),
                                    pd.Series([1.0] * 3))


def test_rounding_cents_and_floor_adjustments():
    index = pd.Index([2, 7, 4, 8, 1, 0], name="load_row")
    raw = pd.Series([0.004, 0.005, -12, 0, 8.126, 999.991], index=index, name="predicted_rate")
    rounded, info = predict.round_predictions(raw)
    assert_series_equal(rounded, pd.Series([.01, .01, .01, .01, 8.13, 999.99],
                                          index=index, name="predicted_rate"))
    assert info == {
        "raw_nonfinite_count": 0, "raw_nonpositive_count": 2,
        "nonpositive_floor_adjustments": 2, "rounding_floor_adjustments": 2,
        "total_floor_adjustments": 4, "floor_usd": .01,
    }
    for invalid in [np.nan, np.inf, -np.inf]:
        with pytest.raises(ValueError, match="nonfinite"):
            predict.round_predictions(pd.Series([5.0, invalid]))


def test_summary_aligns_groups_by_id_and_keeps_tied_december_dates(expected_ids):
    inputs = pd.DataFrame({
        "load_id": expected_ids, "date": ["2025-11-10", "2025-12-01", "2025-12-02"],
        "equipment": ["Dry Van", "Reefer", "Dry Van"], "pickup": ["A", "New", "B"],
        "delivery": ["B", "A", "A"],
    })
    predictions = pd.DataFrame({"load_id": expected_ids[::-1], "predicted_rate": [300.55, 200.20, 100.10]})
    report = predict.validation_statistics(inputs, predictions, {"A", "B"})
    assert report["overall"]["mean"] == pytest.approx(200.2833333333)
    assert report["by_month"]["2025-11"]["median"] == 100.10
    assert report["by_equipment"]["Dry Van"]["maximum"] == 300.55
    assert report["by_city_familiarity"]["unfamiliar"]["n"] == 1
    assert report["by_city_familiarity"]["unfamiliar"]["mean"] == 200.20
    days = december_inputs()
    days = days.assign(predicted_rate=np.where(days.index % 2, 510.2, 500.1))
    december = predict.december_statistics(days)
    assert len(december["minimum_dates"]) == 16 and len(december["maximum_dates"]) == 15


def _write_synthetic_inputs(root, ids):
    (root / "data").mkdir()
    (root / "results").mkdir()
    selection = ROOT / predict.SELECTION_PATH
    (root / predict.SELECTION_PATH).write_bytes(selection.read_bytes())
    (root / "score.py").write_text("# Protected synthetic scorer fixture\n")
    rng = np.random.default_rng(42)
    i = np.arange(90)
    distance = rng.uniform(120, 2200, len(i))
    equipment = rng.choice(["Dry Van", "Reefer", "Flatbed"], len(i))
    train = pd.DataFrame({
        "date": pd.date_range("2025-01-03", periods=len(i)), "pickup": "A", "delivery": "B",
        "distance": distance, "equipment": equipment, "weight": rng.uniform(19_000, 40_000, len(i)),
        "pickup_lat": 35.0, "pickup_lon": -85.0, "delivery_lat": 39.0, "delivery_lon": -90.0,
        "market_index": 1.0,
        "posted_rate": (2 + (equipment == "Reefer") * .15) * distance + 220 + rng.normal(0, 60, len(i)),
    })
    train.to_csv(root / predict.TRAINING_PATH, index=False)
    validation = train.iloc[70:73].drop(columns="posted_rate").assign(load_id=ids)
    validation = validation.assign(pickup=["Unseen city", "A", "A"], market_index=[np.nan, 1.2, np.nan],
                                   quote_signal=99_999.0)
    validation.to_csv(root / predict.VALIDATION_PATH, index=False)
    pd.DataFrame({"load_id": ids[::-1], "predicted_rate": np.nan}).to_csv(root / predict.TEMPLATE_PATH, index=False)
    december_inputs().to_csv(root / predict.DECEMBER_PATH, index=False)
    return len(train)


def test_reproducible_csv_outputs_and_report(tmp_path, monkeypatch, expected_ids):
    row_count = _write_synthetic_inputs(tmp_path, expected_ids)
    monkeypatch.setattr(predict, "TRAINING_ROWS", row_count)
    first = predict.generate_predictions(tmp_path)
    second = predict.generate_predictions(tmp_path)
    assert first["outputs"] == second["outputs"]
    assert first["validation"] == second["validation"]
    assert first["december"] == second["december"]
    assert second["training"]["n"] == 90
    assert second["training"]["recency_weight_reference_date"] == "2025-04-02"
    assert second["strategies"]["full"]["calibration"]["n_oof_residuals"] == 33
    assert second["strategies"]["december"]["calibration"] is None
    assert second["strategies"]["full"]["components"]["primary"]["market_index_median"] == 1.0
    assert second["protected_input_sha256"]["before"] == second["protected_input_sha256"]["after"]
    assert json.loads((tmp_path / "results/prediction_summary.json").read_text()) == second
    for name, expected_columns in [("validation_predictions.csv", predict.VALIDATION_COLUMNS),
                                   ("december_predictions.csv", predict.DECEMBER_COLUMNS)]:
        path = tmp_path / name
        with path.open(newline="") as handle:
            reader = csv.DictReader(handle)
            assert reader.fieldnames == expected_columns
            rows = list(reader)
        assert len(rows) == second["outputs"][name]["rows"]
        assert all(len(r["predicted_rate"].rsplit(".", 1)[1]) == 2 for r in rows)
        assert all(float(r["predicted_rate"]) > 0 for r in rows)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == second["outputs"][name]["sha256"]
    assert pd.read_csv(tmp_path / "validation_predictions.csv").load_id.tolist() == expected_ids[::-1]
    for name in ["full", "december"]:
        component = second["strategies"][name]["components"]["primary"]
        assert component["converged"] and component["huber_parameters"]["max_iter"] == 6000
        assert component["scaling"]["with_mean"] is False
        assert second["strategies"][name]["raw_nonpositive_count"] == 0
        assert second["strategies"][name]["raw_nonfinite_count"] == 0
