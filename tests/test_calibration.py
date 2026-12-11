import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from src.calibration import PROPORTIONAL_CALIBRATION, ResidualCorrection, forward_windows
from src.final_models import PredictionStrategy, PricingConfig


def test_final_windows_include_september_october_without_future_rows():
    training = pd.DataFrame({"date": pd.date_range("2025-01-01", "2025-11-03")})
    production = list(forward_windows(training, include_final_period=True))
    assert [key for key, _, _ in production] == [
        "2025-03-01", "2025-05-01", "2025-07-01", "2025-09-01",
    ]
    assert [(len(earlier), len(later)) for _, earlier, later in production] == [
        (59, 61), (120, 61), (181, 62), (243, 61),
    ]
    assert [len(later) for _, _, later in forward_windows(training)] == [61, 61, 62]
    for _, earlier, later in production:
        assert earlier.date.max() < later.date.min()
        assert later.date.max() <= pd.Timestamp("2025-10-31")
    assert production[-1][2].date.max() == pd.Timestamp("2025-10-31")


def test_proportional_band_boundaries_support_and_global_fallback():
    distances = np.repeat([300, 700, 1500, 1501], [30, 29, 30, 1])
    rates = np.repeat([.1, .2, -.3, 2.0], [30, 29, 30, 1])
    residuals = pd.DataFrame({"distance": distances, "residual": distances * rates})
    correction = ResidualCorrection("per_mile").fit(residuals)
    assert correction.band_counts_ == {"up to 300": 30, "300–700": 29, "700–1500": 30, "over 1500": 1}
    assert correction.bands_ == {"up to 300": .1, "700–1500": -.3}
    assert correction.global_ == pytest.approx(.1)
    loads = pd.DataFrame({"distance": [300, 301, 700, 701, 1500, 1501]}, index=[9, 2, 9, 4, 5, 6])
    predicted = correction.predict(loads)
    assert predicted.index.equals(loads.index)
    np.testing.assert_allclose(predicted / loads.distance, [.1, .1, .1, -.3, -.3, .1])


def test_production_fit_uses_only_earlier_calibration_training_and_applies_adjustment(monkeypatch):
    config = PricingConfig("extended", 30, max_iter=6000)
    dates = pd.date_range("2025-01-01", "2025-10-31")
    training = pd.DataFrame({column: 1.0 for column in config.required_columns}, index=np.arange(len(dates))[::-1])
    training = training.assign(date=dates, distance=600.0, posted_rate=np.where(dates.month >= 9, 1240.0, 1060.0),
                               pickup="A", delivery="B", equipment="Dry Van", load_id="train-id", quote_signal=3000.0)
    original = training.copy(deep=True)
    fits, predictions = [], []

    class RecordingPricing:
        converged_ = True
        iterations_ = 2

        def __init__(self, config):
            self.inputs = config.required_columns

        def fit(self, rows):
            self.last_date = rows.date.max()
            fits.append((len(rows), self.last_date))
            return self

        def predict_raw(self, loads):
            assert list(loads.columns) == self.inputs
            assert loads.date.min() > self.last_date
            predictions.append((loads.date.min(), loads.date.max()))
            return pd.Series(1000.0, index=loads.index)

    monkeypatch.setattr("src.final_models.CandidatePricing", RecordingPricing)
    model = PredictionStrategy("single", {"primary": config}, calibration=PROPORTIONAL_CALIBRATION).fit(training)
    assert [n for n, _ in fits] == [304, 59, 120, 181, 243]
    assert predictions[-1] == (pd.Timestamp("2025-09-01"), pd.Timestamp("2025-10-31"))
    assert model.calibration_report_["n_oof_residuals"] == 245
    assert model.calibration_report_["windows"][-1]["n_residuals"] == 61
    assert model.calibration_report_["fallback_bands"] == ["up to 300", "700–1500", "over 1500"]
    query = training.iloc[:3][config.required_columns].assign(date=pd.Timestamp("2025-11-01"), distance=[200, 650, 2200])
    query = query.set_axis([5, 3, 5])
    snapshot = query.copy(deep=True)
    raw = model.predict_raw(query)
    np.testing.assert_allclose(raw, [1020, 1065, 1220])
    assert raw.index.equals(query.index)
    assert_frame_equal(training, original)
    assert_frame_equal(query, snapshot)
