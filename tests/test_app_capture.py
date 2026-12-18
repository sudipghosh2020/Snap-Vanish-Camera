"""Tests for the clean-plate capture countdown and sampling."""

from __future__ import annotations

import numpy as np

from snapvanish.app import SnapVanishApp
from snapvanish.config import AppConfig
from snapvanish.renderer import VanishRenderer
from snapvanish.scenes import SceneManager


def make_app(temp_data_dir) -> SnapVanishApp:
    app = SnapVanishApp(
        AppConfig(
            data_dir=temp_data_dir,
            scene="midnight",
            no_mic=True,
            virtual_cam=False,
            preview=False,
            width=320,
            height=240,
        )
    )
    app.scenes = SceneManager(
        temp_data_dir, mode="midnight", width=320, height=240
    )
    app.renderer = VanishRenderer(320, 240)
    return app


def test_capture_waits_for_the_countdown_then_samples_frames(temp_data_dir):
    app = make_app(temp_data_dir)
    frame = np.full((240, 320, 3), 90, dtype=np.uint8)

    app._start_cleanplate_capture(now=10.0)
    assert app._capture_left == app._capture_total
    assert app._capture_start_at > 10.0

    # No frames are taken while the user is still walking out of the frame.
    app._handle_capture(frame, now=10.5)
    app._handle_capture(frame, now=11.0)
    assert app._capture_left == app._capture_total
    assert not app.scenes.has_clean_plate

    # Sampling begins once the countdown expires; 14 frames make a plate.
    start = app._capture_start_at
    for i in range(app._capture_total):
        app._handle_capture(frame, now=start + i * 0.033)

    assert app._capture_left == 0
    assert app.scenes.has_clean_plate
    assert app.scenes.cleanplate_path.is_file()


def test_second_capture_press_is_ignored_while_capturing(temp_data_dir):
    app = make_app(temp_data_dir)
    app._start_cleanplate_capture(now=10.0)
    first_start = app._capture_start_at

    app._start_cleanplate_capture(now=10.5)

    assert app._capture_start_at == first_start
    assert app._capture_left == app._capture_total


def test_hud_progress_covers_countdown_and_sampling(temp_data_dir):
    app = make_app(temp_data_dir)
    app._start_cleanplate_capture(now=10.0)

    during_countdown = app._hud_state(now=10.8)
    assert during_countdown.capturing
    assert 0.0 < during_countdown.capture_countdown < 1.0
    assert 0.0 < during_countdown.capture_progress < 1.0

    frame = np.full((240, 320, 3), 90, dtype=np.uint8)
    start = app._capture_start_at
    for i in range(app._capture_total // 2):
        app._handle_capture(frame, now=start + i * 0.033)
    while_sampling = app._hud_state(now=start + 0.2)
    assert while_sampling.capture_countdown == 0.0
    assert while_sampling.capture_progress > during_countdown.capture_progress
    assert while_sampling.capture_progress < 1.0
