import pandas as pd

from src.data.split import time_split


def test_time_split_is_chronological_and_disjoint(clean_frame):
    train_end, val_end = "2013-12-31 23:00:00", "2014-02-28 23:00:00"
    tr, va, te = time_split(clean_frame, train_end, val_end)
    assert tr["timestamp"].max() <= pd.Timestamp(train_end)
    assert va["timestamp"].min() > pd.Timestamp(train_end)
    assert va["timestamp"].max() <= pd.Timestamp(val_end)
    assert te["timestamp"].min() > pd.Timestamp(val_end)
    assert len(tr) + len(va) + len(te) == len(clean_frame)
