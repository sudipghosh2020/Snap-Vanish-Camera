"""Tests for the CLI parser, configuration validation and exit codes."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from snapvanish.cli import _coerce_mic, build_parser, main
from snapvanish.config import DEFAULT_DATA_DIR, DEFAULT_MODEL_PATH, AppConfig


class TestParser:
    def test_defaults(self):
        args = build_parser().parse_args([])
        assert args.camera == 0
        assert args.mic is None
        assert (args.width, args.height) == (1280, 720)
        assert args.fps == 30.0
        assert args.scene == "cleanplate"
        assert args.sensitivity == "medium"
        assert args.transition == 0.42
        assert args.virtual_cam is True
        assert args.preview is True
        assert args.mirror_preview is True
        assert args.double_snap is False
        assert args.no_mic is False
        assert args.start_vanished is False
        assert args.duration == 0.0
        assert args.segment_threads == 2
        assert Path(args.model) == DEFAULT_MODEL_PATH
        assert Path(args.data_dir) == DEFAULT_DATA_DIR

    def test_flags(self):
        args = build_parser().parse_args(
            [
                "--camera", "2",
                "--mic", "3",
                "--width", "640",
                "--height", "480",
                "--fps", "24",
                "--scene", "sunset",
                "--sensitivity", "high",
                "--transition", "0.8",
                "--double-snap",
                "--no-mic",
                "--no-virtual-cam",
                "--no-preview",
                "--no-mirror-preview",
                "--start-vanished",
                "--no-help",
                "--fullscreen",
                "--record", "out.mp4",
                "--duration", "5",
                "--data-dir", "somewhere",
                "--model", "m.tflite",
                "--segment-threads", "4",
                "--debug-audio",
                "--verbose",
            ]
        )
        assert args.camera == 2
        assert args.mic == "3"
        assert args.scene == "sunset"
        assert args.sensitivity == "high"
        assert args.transition == 0.8
        assert args.double_snap and args.no_mic and args.debug_audio
        assert args.virtual_cam is False
        assert args.preview is False
        assert args.mirror_preview is False
        assert args.start_vanished and args.fullscreen
        assert args.show_help is False
        assert args.duration == 5.0
        assert args.segment_threads == 4
        assert args.verbose

    def test_version_exits_zero(self, capsys):
        with pytest.raises(SystemExit) as exc:
            main(["--version"])
        assert exc.value.code == 0
        out = capsys.readouterr().out
        assert "SnapVanish" in out and "1.0.0" in out

    def test_help_mentions_obs_and_keys(self, capsys):
        with pytest.raises(SystemExit) as exc:
            main(["--help"])
        assert exc.value.code == 0
        text = capsys.readouterr().out
        assert "OBS Virtual Camera" in text
        assert "SPACE" in text and "clean plate" in text.lower()

    def test_unknown_option_exits_nonzero(self):
        with pytest.raises(SystemExit) as exc:
            main(["--nope"])
        assert exc.value.code != 0


class TestCoerceMic:
    def test_none_and_blank(self):
        assert _coerce_mic(None) is None
        assert _coerce_mic("  ") is None

    def test_index_and_name(self):
        assert _coerce_mic("2") == 2
        assert _coerce_mic("Microphone (USB)") == "Microphone (USB)"


class TestConfigValidation:
    def test_defaults_are_valid(self):
        AppConfig().validate()

    def test_image_scene_needs_background(self):
        with pytest.raises(ValueError, match="requires --background"):
            AppConfig(scene="image").validate()

    def test_missing_background_file(self):
        with pytest.raises(ValueError, match="not found"):
            AppConfig(scene="image", background="does-not-exist.png").validate()

    def test_existing_background_file(self, tmp_path):
        path = tmp_path / "room.png"
        assert cv2.imwrite(str(path), np.zeros((10, 10, 3), dtype=np.uint8))
        AppConfig(scene="image", background=str(path)).validate()

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"width": 100},
            {"height": 100},
            {"fps": 2},
            {"fps": 200},
            {"transition": -1},
            {"transition": 5},
            {"duration": -1},
            {"segment_threads": 99},
            {"scene": "space"},
        ],
    )
    def test_invalid_values(self, kwargs):
        with pytest.raises(ValueError):
            AppConfig(**kwargs).validate()


class TestMainValidation:
    def test_invalid_width_returns_2(self, capsys):
        assert main(["--width", "100"]) == 2
        err = capsys.readouterr().err
        assert "SnapVanish" in err

    def test_image_scene_without_background_returns_2(self, capsys):
        assert main(["--scene", "image"]) == 2
        assert "--background" in capsys.readouterr().err

    def test_bad_background_returns_2(self, capsys):
        assert main(["--scene", "image", "--background", "missing.png"]) == 2
        assert "missing.png" in capsys.readouterr().err
