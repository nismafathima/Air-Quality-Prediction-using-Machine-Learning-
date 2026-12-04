import pytest

from src.inference.predictor import ModelNotLoadedError, Predictor
from tests.helpers import SAMPLE_PAYLOAD


def test_predictor_loads_and_predicts(trained_summary, tiny_cfg):
    predictor = Predictor(tiny_cfg["paths"]["model_dir"])
    assert predictor.load() is True
    result = predictor.predict(SAMPLE_PAYLOAD)
    assert result["prediction"] >= 0
    assert result["category"]
    assert "µg/m³" in result["explanation"]
    assert isinstance(result["alerts"], list)


def test_predictor_without_model_raises(tmp_path):
    predictor = Predictor(tmp_path / "empty")
    assert predictor.load() is False
    with pytest.raises(ModelNotLoadedError):
        predictor.predict(SAMPLE_PAYLOAD)
