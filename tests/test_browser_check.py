"""Tests for the browser camera check helper page."""

from __future__ import annotations

import importlib.util
import socket
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "check_browser_camera.py"


@pytest.fixture(scope="module")
def browser_check():
    spec = importlib.util.spec_from_file_location("check_browser_camera", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _bindable_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.fixture
def live_server(browser_check):
    port = _bindable_port()
    server = ThreadingHTTPServer(("127.0.0.1", port), browser_check._Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


def _get(url: str) -> tuple[int, bytes]:
    with urllib.request.urlopen(url, timeout=5) as response:
        return int(response.status), response.read()


def test_page_mentions_the_important_bits(browser_check):
    page = browser_check.PAGE
    assert "OBS Virtual Camera" in page
    assert "enumerateDevices" in page
    assert "getUserMedia" in page
    assert "WhatsApp Web" in page
    # The virtual-camera detector must catch OBS's device label but must not
    # treat phone webcams such as "Pixel 9 (Windows Virtual Camera)" as virtual.
    assert "function isVirtual" in page
    assert "obs|virtual|unity|snap" not in page
    assert "obs\\s*virtual" in page


def test_free_port_returns_a_bindable_port(browser_check):
    port = browser_check._free_port(8790)
    assert 8790 <= port < 8790 + 12
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", port))


def test_free_port_skips_busy_ports(browser_check):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as busy:
        busy.bind(("127.0.0.1", 0))
        taken = int(busy.getsockname()[1])
        busy.listen(1)
        port = browser_check._free_port(taken)
        assert port != taken


def test_serves_the_page_and_health(live_server):
    status, body = _get(live_server + "/")
    assert status == 200
    assert b"browser camera check" in body

    status, body = _get(live_server + "/health")
    assert status == 200 and body == b"ok"


def test_unknown_path_is_404(live_server):
    with pytest.raises(urllib.error.HTTPError) as info:
        _get(live_server + "/nope")
    assert info.value.code == 404
