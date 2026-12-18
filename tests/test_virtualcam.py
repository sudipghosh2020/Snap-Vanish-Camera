"""Tests for the pyvirtualcam wrapper using fake backends."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from snapvanish.virtualcam import VirtualCamera


class FakeCamera:
    instances: list["FakeCamera"] = []
    error: str | None = None

    def __init__(self, *, width, height, fps, fmt, backend, print_fps):
        if FakeCamera.error is not None:
            raise RuntimeError(FakeCamera.error)
        self.width = width
        self.height = height
        self.fps = fps
        self.fmt = fmt
        self.backend = backend
        self.print_fps = print_fps
        self.device = "OBS Virtual Camera"
        self.frames_sent = 0
        self.sent: list[np.ndarray] = []
        self.closed = False
        FakeCamera.instances.append(self)

    def send(self, frame):
        if self.fail_send:
            raise RuntimeError("device disconnected")
        self.sent.append(frame)
        self.frames_sent += 1

    def close(self):
        self.closed = True

    fail_send = False


@pytest.fixture
def fake_pyvirtualcam(monkeypatch):
    FakeCamera.instances = []
    FakeCamera.error = None
    FakeCamera.fail_send = False
    module = SimpleNamespace(
        PixelFormat=SimpleNamespace(BGR="BGR"),
        Camera=FakeCamera,
    )
    monkeypatch.setitem(sys.modules, "pyvirtualcam", module)
    return module


def test_disabled_camera_does_nothing():
    vc = VirtualCamera(640, 360, 30, enabled=False)
    assert vc.open() is False
    assert vc.active is False
    assert vc.send(np.zeros((360, 640, 3), dtype=np.uint8)) is False
    vc.close()


def test_open_send_and_close(fake_pyvirtualcam):
    vc = VirtualCamera(64, 48, 30, backend="obs")
    assert vc.open() is True
    assert vc.active is True
    assert vc.device == "OBS Virtual Camera"
    assert vc.error is None
    assert FakeCamera.instances[-1].backend == "obs"
    assert FakeCamera.instances[-1].fmt == "BGR"

    frame = np.zeros((48, 64, 3), dtype=np.uint8)
    assert vc.send(frame) is True
    assert vc.frames_sent == 1

    vc.close()
    assert vc.active is False
    assert FakeCamera.instances[-1].closed is True
    assert vc.send(frame) is False


def test_send_resizes_and_makes_contiguous(fake_pyvirtualcam):
    vc = VirtualCamera(64, 48, 30)
    assert vc.open()
    odd = np.zeros((96, 128, 3), dtype=np.uint8)
    assert vc.send(odd) is True
    assert FakeCamera.instances[-1].sent[-1].shape == (48, 64, 3)

    non_contiguous = np.zeros((48, 128, 3), dtype=np.uint8)[:, ::2]
    assert not non_contiguous.flags["C_CONTIGUOUS"]
    assert vc.send(non_contiguous) is True
    assert FakeCamera.instances[-1].sent[-1].flags["C_CONTIGUOUS"]


def test_missing_obs_gives_friendly_message(fake_pyvirtualcam):
    FakeCamera.error = "'obs' backend: OBS Virtual Camera device not found! Did you install OBS?"
    vc = VirtualCamera(640, 360, 30)
    assert vc.open() is False
    assert vc.active is False
    assert vc.error is not None and "OBS" in vc.error
    assert "install OBS Studio" in (vc.user_message or "")
    # Tried the explicit backend, then the auto-detect fallback.
    assert FakeCamera.instances == []


def test_generic_failure_has_generic_message(fake_pyvirtualcam):
    FakeCamera.error = "some backend exploded"
    vc = VirtualCamera(640, 360, 30)
    assert vc.open() is False
    assert "README" in (vc.user_message or "")


def test_send_failure_deactivates_camera(fake_pyvirtualcam):
    vc = VirtualCamera(64, 48, 30)
    assert vc.open()
    cam = FakeCamera.instances[-1]
    FakeCamera.fail_send = True
    assert vc.send(np.zeros((48, 64, 3), dtype=np.uint8)) is False
    assert vc.active is False
    assert cam.closed is True
    assert "stopped" in (vc.user_message or "").lower()


def test_import_failure_is_handled(monkeypatch):
    monkeypatch.setitem(sys.modules, "pyvirtualcam", None)
    vc = VirtualCamera(640, 360, 30)
    # Importing a module set to None raises ImportError on some Pythons.
    assert vc.open() is False
    assert vc.user_message is not None
    assert "pyvirtualcam" in (vc.user_message or "")
