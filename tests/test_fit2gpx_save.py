"""
Pinned contract for hyle.apps.fit2gpx_converter's POST /save.

The GPX is written next to the FIT, under the name the page sends in
?filename=. Only a bare file name is accepted: a name that would resolve
anywhere else is refused with 400 before anything is written.
"""

import threading
import urllib.error
import urllib.parse
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from hyle.apps.fit2gpx_converter import make_handler

_GPX = '<?xml version="1.0"?><gpx version="1.1"></gpx>'


@pytest.fixture
def server(tmp_path: Path):
    fit_dir = tmp_path / "rides"
    fit_dir.mkdir()
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(fit_dir / "ride.fit", b"{}"))
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield fit_dir, f"http://127.0.0.1:{httpd.server_address[1]}"
    finally:
        httpd.shutdown()
        httpd.server_close()


def _save(base_url: str, filename: str) -> int:
    url = f"{base_url}/save?filename={urllib.parse.quote(filename, safe='')}"
    request = urllib.request.Request(url, data=_GPX.encode("utf-8"), method="POST")
    try:
        with urllib.request.urlopen(request) as response:
            return response.status
    except urllib.error.HTTPError as e:
        return e.code


def test_plain_name_is_written_next_to_the_fit(server):
    fit_dir, base_url = server
    assert _save(base_url, "ride.gpx") == 200
    assert (fit_dir / "ride.gpx").read_text(encoding="utf-8") == _GPX


@pytest.mark.parametrize("filename", ["../escaped.gpx", "sub/escaped.gpx", "..", "."])
def test_name_with_a_path_is_refused(server, filename):
    fit_dir, base_url = server
    assert _save(base_url, filename) == 400
    assert not (fit_dir.parent / "escaped.gpx").exists()
    assert list(fit_dir.iterdir()) == []


def test_absolute_name_is_refused(server, tmp_path):
    fit_dir, base_url = server
    target = tmp_path / "absolute.gpx"
    assert _save(base_url, str(target)) == 400
    assert not target.exists()
    assert list(fit_dir.iterdir()) == []
