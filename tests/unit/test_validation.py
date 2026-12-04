import pandas as pd
import pytest

from src.data.clean import clean_station_data
from src.data.validate import DataValidationError, validate_schema
from tests.helpers import make_clean_frame, to_raw


def test_missing_columns_raise():
    with pytest.raises(DataValidationError):
        validate_schema(pd.DataFrame({"PM2.5": [1.0]}), ["PM2.5", "PM10"])


def test_clean_removes_duplicates_and_invalid_readings(tiny_cfg):
    raw = to_raw(make_clean_frame(days=30)).head(500)
    raw = pd.concat([raw, raw.iloc[[10]]], ignore_index=True)   # duplicate timestamp
    col = raw.columns.get_loc("PM2.5")
    raw.iloc[20, col] = -5.0                                    # physically invalid reading

    cleaned, report = clean_station_data(raw, tiny_cfg)

    assert report["duplicate_timestamps_removed"] == 1
    assert report["invalid_readings_set_to_missing"]["PM2.5"] >= 1
    assert (cleaned["PM2.5"] >= 0).all()
    assert cleaned["timestamp"].is_unique
    assert cleaned["PM2.5"].notna().all()
