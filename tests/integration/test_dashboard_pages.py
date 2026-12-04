"""Smoke tests: every Streamlit page runs headlessly without raising an exception.

They pass with or without processed data and with or without a running API; in those cases
the pages show a friendly message instead of crashing.
"""

from pathlib import Path

import pytest

testing = pytest.importorskip("streamlit.testing.v1")
from streamlit.testing.v1 import AppTest  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
PAGES = [
    "dashboard/pages/overview.py",
    "dashboard/pages/data_analysis.py",
    "dashboard/pages/prediction.py",
    "dashboard/pages/model_performance.py",
    "dashboard/pages/monitoring.py",
]


@pytest.mark.parametrize("page", PAGES)
def test_page_runs_without_exception(page, monkeypatch):
    monkeypatch.setenv("API_BASE_URL", "http://127.0.0.1:9")  # closed port: API is "down"
    at = AppTest.from_file(str(ROOT / page), default_timeout=180).run()
    assert not at.exception, [e.value for e in at.exception]


def test_entrypoint_with_navigation_runs(monkeypatch):
    monkeypatch.setenv("API_BASE_URL", "http://127.0.0.1:9")
    at = AppTest.from_file(str(ROOT / "dashboard/app.py"), default_timeout=180).run()
    assert not at.exception, [e.value for e in at.exception]
