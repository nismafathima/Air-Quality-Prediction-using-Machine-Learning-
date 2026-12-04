import pytest

pytest.importorskip("xgboost")

from src.features.engineering import make_xy  # noqa: E402
from src.models.train import build_model  # noqa: E402


def test_xgboost_candidate_trains_and_predicts(tiny_cfg, clean_frame):
    X, y = make_xy(clean_frame.head(2000))
    model = build_model("xgboost", tiny_cfg)
    assert model is not None
    model.fit(X, y)
    predictions = model.predict(X)
    assert len(predictions) == len(X)
    assert all(v == v for v in predictions)  # no NaN
