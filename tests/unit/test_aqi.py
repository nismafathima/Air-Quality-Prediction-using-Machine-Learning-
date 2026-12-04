import pytest

from src.inference.aqi import PM25_BREAKPOINTS, pm25_category, pm25_to_aqi


def test_epa_2024_breakpoint_values():
    # Values from the EPA 2024 PM2.5 AQI table (see src/inference/aqi.py for the source)
    assert pm25_to_aqi(0.0) == 0
    assert pm25_to_aqi(9.0) == 50
    assert pm25_to_aqi(9.1) == 51
    assert pm25_to_aqi(35.4) == 100
    assert pm25_to_aqi(35.5) == 101
    assert pm25_to_aqi(55.4) == 150
    assert pm25_to_aqi(55.5) == 151
    assert pm25_to_aqi(125.4) == 200
    assert pm25_to_aqi(125.5) == 201
    assert pm25_to_aqi(225.4) == 300
    assert pm25_to_aqi(225.5) == 301
    assert pm25_to_aqi(325.4) == 500


def test_aqi_is_capped_at_500():
    assert pm25_to_aqi(400.0) == 500


def test_truncation_to_one_decimal_place():
    # 35.49 truncates to 35.4 -> AQI 100, not 101
    assert pm25_to_aqi(35.49) == 100


@pytest.mark.parametrize("value, label", [
    (5, "Good"), (12, "Moderate"), (40, "Unhealthy for Sensitive Groups"),
    (100, "Unhealthy"), (200, "Very Unhealthy"), (300, "Hazardous"),
])
def test_categories(value, label):
    assert pm25_category(value) == label


def test_breakpoint_table_is_contiguous():
    for (lo1, hi1, *_), (lo2, *_rest) in zip(PM25_BREAKPOINTS, PM25_BREAKPOINTS[1:]):
        assert hi1 < lo2 and round(lo2 - hi1, 1) == 0.1


@pytest.mark.parametrize("bad", [None, -1.0, float("nan"), "abc"])
def test_invalid_concentration_returns_none(bad):
    assert pm25_to_aqi(bad) is None
