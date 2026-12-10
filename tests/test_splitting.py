import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from src.splitting import split_development


def test_all_boundaries_keep_original_rows_indices_and_order():
    loads = pd.DataFrame({
        "date": ["2025-09-01", "2025-06-30", "2025-08-31", "2025-01-01", "2025-10-31", "2025-07-01"],
        "load_id": list("abcdef"),
        "posted_rate": [600, 200, 400, 100, 500, 300],
    }, index=pd.Index([3, 1, 1, 4, 0, 0], name="row"))
    original = loads.copy(deep=True)
    train, validation, reserved = split_development(loads)
    assert_frame_equal(train, original.iloc[[1, 3]])
    assert_frame_equal(validation, original.iloc[[2, 5]])
    assert_frame_equal(reserved, original.iloc[[0, 4]])
    ids = pd.concat([train, validation, reserved]).load_id
    assert ids.is_unique and set(ids) == set(loads.load_id)
    train.iloc[0, 0] = "changed"
    assert_frame_equal(loads, original)


@pytest.mark.parametrize("date", ["2024-12-31", "2025-11-01", None, "2025-02-30"])
def test_rejects_rows_that_cannot_be_assigned(date):
    with pytest.raises(ValueError, match="out-of-range dates: 1"):
        split_development(pd.DataFrame({"date": ["2025-06-01", date]}))
