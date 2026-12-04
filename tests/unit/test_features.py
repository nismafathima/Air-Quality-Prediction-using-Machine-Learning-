import numpy as np
import pandas as pd

from src.features.engineering import FEATURE_COLUMNS, build_features


def test_feature_matrix_has_expected_columns_and_no_nans(clean_frame):
    X = build_features(clean_frame)
    assert list(X.columns) == FEATURE_COLUMNS
    assert not X.isna().any().any()


def test_cyclic_and_weekend_features_are_correct():
    row = {c: 1.0 for c in ["PM10", "SO2", "NO2", "CO", "O3", "TEMP", "PRES", "DEWP", "RAIN", "WSPM"]}
    df = pd.DataFrame([{**row, "hour": 6, "month": 3, "day_of_week": 5}])
    X = build_features(df)
    assert np.isclose(X.loc[0, "hour_sin"], 1.0)
    assert np.isclose(X.loc[0, "hour_cos"], 0.0, atol=1e-9)
    assert X.loc[0, "is_weekend"] == 1
