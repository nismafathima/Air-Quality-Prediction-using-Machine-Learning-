"""Downloader and loader tests. No network access: requests.get is replaced by a fake."""

import io
import zipfile

import pytest
import requests

from src.data import download as dl
from src.data.download import DatasetDownloadError, ZIP_NAME, download_dataset, station_files
from src.data.loader import DatasetFileError, load_station_csv
from tests.helpers import make_clean_frame, to_raw

URL = "https://archive.ics.uci.edu/static/public/501/beijing+multi+site+air+quality+data.zip"


def _station_csv_bytes() -> bytes:
    df = to_raw(make_clean_frame(days=10))
    df.insert(0, "No", range(1, len(df) + 1))
    df["wd"] = "N"
    df["station"] = "Aotizhongxin"
    return df.to_csv(index=False).encode("utf-8")


def _nested_archive_bytes() -> bytes:
    """Outer ZIP -> inner ZIP -> station CSV, mirroring the UCI file layout."""
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w") as z:
        z.writestr("PRSA_Data_Aotizhongxin_20130301-20170228.csv", _station_csv_bytes())
    outer = io.BytesIO()
    with zipfile.ZipFile(outer, "w") as z:
        z.writestr("PRSA2017_Data_20130301-20170228.zip", inner.getvalue())
    return outer.getvalue()


class FakeResponse:
    def __init__(self, content: bytes, status: int = 200, headers: dict | None = None):
        self._content, self.status_code, self.headers = content, status, headers or {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def iter_content(self, chunk_size=1):
        for i in range(0, len(self._content), chunk_size):
            yield self._content[i:i + chunk_size]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@pytest.fixture
def no_sleep(monkeypatch):
    monkeypatch.setattr(dl.time, "sleep", lambda seconds: None)


def _serve(monkeypatch, response_factory, calls=None):
    def fake_get(url, stream=True, timeout=None):
        if calls is not None:
            calls.append(url)
        return response_factory()
    monkeypatch.setattr(dl.requests, "get", fake_get)


def test_successful_download_extracts_nested_station_file(tmp_path, monkeypatch, no_sleep):
    data = _nested_archive_bytes()
    _serve(monkeypatch, lambda: FakeResponse(data, headers={"Content-Length": str(len(data))}))
    raw = download_dataset(URL, tmp_path / "raw", station="Aotizhongxin")
    assert len(station_files(raw, "Aotizhongxin")) == 1
    assert not (raw / (ZIP_NAME + ".part")).exists()
    df = load_station_csv(raw, "Aotizhongxin")
    assert "PM2.5" in df.columns and len(df) > 0


def test_existing_station_file_skips_download(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "PRSA_Data_Aotizhongxin_20130301-20170228.csv").write_text("year\n2013\n")
    calls = []
    _serve(monkeypatch, lambda: pytest.fail("should not download"), calls)
    download_dataset(URL, raw, station="Aotizhongxin")
    assert calls == []


def test_non_zip_download_is_rejected_and_nothing_is_left_behind(tmp_path, monkeypatch, no_sleep):
    _serve(monkeypatch, lambda: FakeResponse(b"<html>maintenance page</html>"))
    raw = tmp_path / "raw"
    with pytest.raises(DatasetDownloadError, match="not a valid ZIP"):
        download_dataset(URL, raw, station="Aotizhongxin")
    assert not (raw / ZIP_NAME).exists()
    assert not (raw / (ZIP_NAME + ".part")).exists()


def test_truncated_download_is_detected(tmp_path, monkeypatch, no_sleep):
    data = _nested_archive_bytes()
    _serve(monkeypatch, lambda: FakeResponse(data[:100], headers={"Content-Length": str(len(data))}))
    with pytest.raises(DatasetDownloadError, match="after 3 attempts"):
        download_dataset(URL, tmp_path / "raw", station="Aotizhongxin")


def test_http_error_is_reported(tmp_path, monkeypatch, no_sleep):
    _serve(monkeypatch, lambda: FakeResponse(b"", status=404))
    with pytest.raises(DatasetDownloadError):
        download_dataset(URL, tmp_path / "raw", station="Aotizhongxin")


def test_network_failure_retries_then_fails(tmp_path, monkeypatch, no_sleep):
    calls = []

    def failing_get(url, stream=True, timeout=None):
        calls.append(url)
        raise requests.ConnectionError("no route to host")

    monkeypatch.setattr(dl.requests, "get", failing_get)
    with pytest.raises(DatasetDownloadError):
        download_dataset(URL, tmp_path / "raw", station="Aotizhongxin", attempts=3)
    assert len(calls) == 3


def test_archive_without_station_file_is_rejected(tmp_path, monkeypatch, no_sleep):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("readme.txt", "no data here")
    data = buf.getvalue()
    _serve(monkeypatch, lambda: FakeResponse(data))
    with pytest.raises(DatasetDownloadError, match="no CSV files"):
        download_dataset(URL, tmp_path / "raw", station="Aotizhongxin")


def test_corrupted_csv_is_reported_by_loader(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "PRSA_Data_Aotizhongxin_20130301-20170228.csv").write_bytes(b"\x00\xff\xfe garbage")
    with pytest.raises(DatasetFileError):
        load_station_csv(raw, "Aotizhongxin")


def test_loader_reports_missing_columns(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "PRSA_Data_Aotizhongxin_20130301-20170228.csv").write_text("a,b\n1,2\n")
    with pytest.raises(DatasetFileError, match="missing expected columns"):
        load_station_csv(raw, "Aotizhongxin")
