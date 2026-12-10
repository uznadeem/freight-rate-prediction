"""Fixed chronological subsets for the labeled 2025 development loads."""

import pandas as pd


def split_development(loads: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return training, development validation and reserved test rows in input order."""
    dates = pd.to_datetime(loads["date"], format="%Y-%m-%d", errors="coerce")
    covered = dates.between("2025-01-01", "2025-11-01", inclusive="left")
    if not covered.all():
        raise ValueError(
            f"Rows with missing, invalid or out-of-range dates: {int((~covered).sum())}. "
            "Expected January 1 through October 31, 2025."
        )
    train = dates.lt("2025-07-01")
    validation = dates.between("2025-07-01", "2025-09-01", inclusive="left")
    test = dates.ge("2025-09-01")
    return loads.loc[train].copy(), loads.loc[validation].copy(), loads.loc[test].copy()
