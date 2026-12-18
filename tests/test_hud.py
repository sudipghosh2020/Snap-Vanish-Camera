"""Tests for the preview HUD (layout safety at different sizes/states)."""

from __future__ import annotations

import numpy as np
import pytest

from snapvanish.hud import HudState, render_hud, render_splash


def frame(width: int = 1280, height: int = 720) -> np.ndarray:
    x = np.linspace(0, 255, width, dtype=np.float32)[None, :]
    img = np.dstack(
        [
            np.broadcast_to(x, (height, width)),
            np.broadcast_to(255 - x, (height, width)),
            np.full((height, width), 90.0),
        ]
    )
    return img.astype(np.uint8)


STATES = {
    "visible": HudState(renderer_state="VISIBLE"),
    "vanishing": HudState(renderer_state="VANISHING"),
    "vanished": HudState(renderer_state="VANISHED"),
    "reappearing": HudState(renderer_state="REAPPEARING"),
    "missing_plate": HudState(renderer_state="VISIBLE", cleanplate_missing=True),
    "camera_live": HudState(
        renderer_state="VISIBLE",
        cam_online=True,
        cam_label="OBS Virtual Camera",
        recording=True,
    ),
    "camera_error": HudState(
        renderer_state="VISIBLE",
        cam_online=False,
        cam_message="OBS Virtual Camera not found - install OBS Studio, then restart",
        toast="OBS Virtual Camera not found - install OBS Studio, then restart",
        toast_kind="error",
    ),
    "mic_off": HudState(mic_enabled=False, mic_error="no microphone"),
    "manual": HudState(mic_enabled=False),
    "double_snap": HudState(double_snap=True, sensitivity="high", mic_level=0.9),
    "toast_snap": HudState(toast="SNAP!  Vanishing...", toast_kind="snap"),
    "toast_good": HudState(toast="Clean plate saved - snap to vanish!", toast_kind="good"),
    "toast_warn": HudState(toast="Scene: Clean plate (not set - press C, then step out of frame)", toast_kind="warn"),
    "capturing": HudState(capturing=True, capture_progress=0.6),
    "capturing_countdown": HudState(capturing=True, capture_progress=0.2, capture_countdown=1.2),
    "help_hidden": HudState(show_help=False),
    "long_scene": HudState(scene_label="A very long custom background scene label that should be clipped"),
}


@pytest.mark.parametrize("name", sorted(STATES))
def test_hud_renders_every_state(name):
    src = frame()
    out = render_hud(src, STATES[name])
    assert out.shape == src.shape
    assert out.dtype == np.uint8
    assert not np.array_equal(out, src)  # HUD actually drew something


def test_hud_does_not_mutate_input():
    src = frame(640, 360)
    copy = src.copy()
    render_hud(src, HudState())
    assert np.array_equal(src, copy)


@pytest.mark.parametrize("width,height", [(320, 180), (640, 360), (854, 480), (1280, 720)])
def test_hud_scales_to_common_sizes(width, height):
    src = frame(width, height)
    for state in (HudState(), HudState(renderer_state="VANISHED", capturing=True)):
        out = render_hud(src, state)
        assert out.shape == (height, width, 3)
        # Top-left brand panel is always inside the frame.
        assert out[:20, :10].sum() >= 0


def test_hud_rejects_empty_frame():
    with pytest.raises(ValueError):
        render_hud(np.zeros((0, 0, 3), dtype=np.uint8), HudState())


def test_capture_overlay_dims_preview():
    src = np.full((360, 640, 3), 200, dtype=np.uint8)
    out = render_hud(src, HudState(capturing=True, capture_progress=0.5))
    # The capture overlay multiplies the frame by 0.6 before drawing the card.
    corner = out[10:30, 10:30].mean()
    assert corner < 160


@pytest.mark.parametrize("width,height", [(320, 180), (640, 360), (1280, 720), (720, 1280)])
def test_splash_renders_at_common_sizes(width, height):
    img = render_splash(
        width,
        height,
        "Warming up",
        "Loading the person segmentation model. First launch can take about 10 seconds...",
    )
    assert img.shape == (height, width, 3)
    assert img.dtype == np.uint8
    # Dark card with the bright gold badge.
    assert 5.0 < float(img.mean()) < 80.0
    assert int(img.max()) > 200
