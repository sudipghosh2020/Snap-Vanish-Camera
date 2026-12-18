"""Application configuration and shared paths."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

APP_NAME = "SnapVanish"
VERSION = "1.0.0"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "selfie_segmenter.tflite"
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"

SUPPORTED_SCENES = ("cleanplate", "aurora", "midnight", "sunset", "blur", "black", "image")


@dataclass
class AppConfig:
    """Runtime settings. Values come from CLI arguments (see cli.py)."""

    camera: int = 0
    mic: int | None = None
    width: int = 1280
    height: int = 720
    fps: float = 30.0

    scene: str = "cleanplate"
    background: str | None = None

    sensitivity: str = "medium"
    transition: float = 0.42
    double_snap: bool = False
    no_mic: bool = False
    debug_audio: bool = False

    virtual_cam: bool = True
    preview: bool = True
    mirror_preview: bool = True
    start_vanished: bool = False
    show_help: bool = True
    fullscreen: bool = False

    model_path: Path = DEFAULT_MODEL_PATH
    data_dir: Path = DEFAULT_DATA_DIR

    record: str | None = None
    duration: float = 0.0
    segment_threads: int = 2

    def validate(self) -> None:
        if self.width < 320 or self.height < 240:
            raise ValueError("Resolution must be at least 320x240.")
        if not (5 <= self.fps <= 120):
            raise ValueError("FPS must be between 5 and 120.")
        if self.scene not in SUPPORTED_SCENES:
            raise ValueError(
                f"Unknown scene '{self.scene}'. Choose from: {', '.join(SUPPORTED_SCENES)}."
            )
        if self.scene == "image" and not self.background:
            raise ValueError("--scene image requires --background PATH.")
        if self.background and not Path(self.background).expanduser().is_file():
            raise ValueError(f"Background image not found: {self.background}")
        if self.transition < 0 or self.transition > 3:
            raise ValueError("Transition duration must be between 0 and 3 seconds.")
        if self.duration < 0:
            raise ValueError("--duration cannot be negative.")
        if self.segment_threads < 0 or self.segment_threads > 16:
            raise ValueError("--segment-threads must be between 0 and 16.")
