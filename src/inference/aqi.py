"""PM2.5 concentration to US EPA Air Quality Index (AQI).

Standard and source
    US EPA, "Final Updates to the Air Quality Index (AQI) for Particulate Matter" (fact sheet, Feb 2024),
    based on the 2024 PM2.5 NAAQS final rule, 89 FR 16202 (6 March 2024),
    effective 6 May 2024. Breakpoints (µg/m³, 24-hour PM2.5):
        Good 0.0-9.0 (AQI 0-50); Moderate 9.1-35.4 (51-100);
        Unhealthy for Sensitive Groups 35.5-55.4 (101-150); Unhealthy 55.5-125.4 (151-200);
        Very Unhealthy 125.5-225.4 (201-300); Hazardous 225.5-325.4 (301-500).
    Concentrations are truncated to one decimal place before lookup, and the index is
    linearly interpolated: I = (I_hi - I_lo) / (C_hi - C_lo) * (C - C_lo) + I_lo, then rounded.

Limitation
    EPA defines AQI on 24-hour averages. This project applies it to hourly values, so the
    result is an approximate label for display only. PM2.5 remains the ML target.
"""

from __future__ import annotations

import math

# (conc_low, conc_high, aqi_low, aqi_high, category)
PM25_BREAKPOINTS = [
    (0.0, 9.0, 0, 50, "Good"),
    (9.1, 35.4, 51, 100, "Moderate"),
    (35.5, 55.4, 101, 150, "Unhealthy for Sensitive Groups"),
    (55.5, 125.4, 151, 200, "Unhealthy"),
    (125.5, 225.4, 201, 300, "Very Unhealthy"),
    (225.5, 325.4, 301, 500, "Hazardous"),
]
PM25_USG_THRESHOLD = 35.5  # lower bound of "Unhealthy for Sensitive Groups"


def _truncate(conc: float) -> float:
    return math.floor(conc * 10 + 1e-9) / 10


def pm25_to_aqi(conc: float | None) -> int | None:
    """Return the AQI for a PM2.5 concentration in µg/m³, or None if the input is invalid."""
    if conc is None:
        return None
    try:
        value = float(conc)
    except (TypeError, ValueError):
        return None
    if math.isnan(value) or value < 0:
        return None
    c = _truncate(value)
    for bp_lo, bp_hi, i_lo, i_hi, _ in PM25_BREAKPOINTS:
        if bp_lo <= c <= bp_hi:
            return round((i_hi - i_lo) / (bp_hi - bp_lo) * (c - bp_lo) + i_lo)
    return 500  # above 325.4 µg/m³ the AQI is capped at 500


def pm25_category(conc: float) -> str:
    """Return the EPA category name for a PM2.5 concentration in µg/m³."""
    c = _truncate(max(float(conc), 0.0))
    for _, bp_hi, _, _, label in PM25_BREAKPOINTS:
        if c <= bp_hi:
            return label
    return "Hazardous"
