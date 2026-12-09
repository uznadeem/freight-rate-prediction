"""Training-fitted cleaning for Spotter freight load DataFrames."""

import numpy as np
import pandas as pd


def _observed_numbers(column: pd.Series) -> pd.Series:
    values = pd.to_numeric(column, errors="raise")
    valid = np.isfinite(values)
    if column.name == "weight":
        valid &= values.gt(0)
    return values.where(valid)


def _training_median(column: pd.Series) -> float:
    observed = _observed_numbers(column).dropna()
    if observed.empty:
        raise ValueError(f"Cannot fit {column.name}: no valid training values.")
    return float(observed.median())


class FreightPreprocessor:
    """Fit on a training fold, then reuse its medians for any load schema."""

    def __init__(self) -> None:
        self.weight_median_: float | None = None
        self.market_index_median_: float | None = None

    def fit(self, training: pd.DataFrame) -> "FreightPreprocessor":
        """Learn the positive weight median and the optional finite market index median."""
        weight_median = _training_median(training["weight"])
        market_median = (
            _training_median(training["market_index"]) if "market_index" in training else None
        )
        self.weight_median_, self.market_index_median_ = weight_median, market_median
        return self

    def transform(self, loads: pd.DataFrame) -> pd.DataFrame:
        """Return a cleaned copy with parsed dates, retaining the input columns and order.

        Dates must be present and use the supplied YYYY-MM-DD format. Missing
        or nonfinite measurements and nonpositive weights use training medians.
        """
        if self.weight_median_ is None:
            raise RuntimeError("Call fit on training loads before calling transform.")

        result = loads.copy()
        dates = pd.to_datetime(result["date"].astype("string"), format="%Y-%m-%d", errors="coerce")
        invalid_dates = result.loc[dates.isna(), "date"]
        if not invalid_dates.empty:
            raise ValueError(
                f"Invalid or missing date at index {invalid_dates.index[0]!r}: "
                f"{invalid_dates.iloc[0]!r}. Expected YYYY-MM-DD."
            )
        result["date"] = dates

        medians = {"weight": self.weight_median_, "market_index": self.market_index_median_}
        for column, median in medians.items():
            if column == "market_index" and column not in loads:
                continue
            values = _observed_numbers(loads[column])
            if values.isna().any():
                if median is None:
                    raise ValueError("Cannot fill market_index: fit received no market_index column.")
                # A median can be fractional even when every recorded value is an integer.
                values = values.astype("float64").fillna(median)
            result[column] = values
        return result
