import numpy as np
import pandas as pd

from src.monitoring.drift import (drift_report, population_stability_index,
                                  reference_profile, unusual_input_alerts)


def test_psi_is_near_zero_for_same_distribution():
    rng = np.random.default_rng(0)
    ref = pd.DataFrame({"x": rng.normal(0, 1, 20000)})
    profile = reference_profile(ref, ["x"], bins=10)
    psi = population_stability_index(profile["x"]["proportions"], rng.normal(0, 1, 20000),
                                     profile["x"]["edges"])
    assert psi < 0.01


def test_psi_detects_shift():
    rng = np.random.default_rng(0)
    ref = pd.DataFrame({"x": rng.normal(0, 1, 20000)})
    profile = reference_profile(ref, ["x"], bins=10)
    psi = population_stability_index(profile["x"]["proportions"], rng.normal(2, 1, 20000),
                                     profile["x"]["edges"])
    assert psi > 0.2


def test_drift_report_status_labels():
    rng = np.random.default_rng(1)
    ref = pd.DataFrame({"x": rng.normal(0, 1, 5000)})
    profile = reference_profile(ref, ["x"])
    report = drift_report(profile, pd.DataFrame({"x": rng.normal(5, 1, 5000)}), ["x"])
    assert report.loc[0, "status"] == "drift"


def test_unusual_input_alert_is_raised():
    profile = {"PM10": {"mean": 10.0, "std": 2.0}}
    alerts = unusual_input_alerts({"PM10": 30.0}, profile, z_threshold=4.0)
    assert len(alerts) == 1 and "PM10" in alerts[0]
    assert unusual_input_alerts({"PM10": 11.0}, profile, z_threshold=4.0) == []
