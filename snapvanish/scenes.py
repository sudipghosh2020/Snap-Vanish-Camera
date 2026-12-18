"""Background "scenes" used when the person vanishes.

The headline scene is ``cleanplate``: an empty-room photo captured with C.  When
you vanish, the matted person is replaced by that clean plate (with gentle
colour matching), so it looks like you were never there.  Until a clean plate is
captured, clean-plate mode falls back to a generated Midnight backdrop.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from .backdrops import BACKDROP_LABELS, BACKDROP_NAMES, make_backdrop
from .config import DEFAULT_DATA_DIR, SUPPORTED_SCENES

log = logging.getLogger(__name__)

SCENE_LABELS = {
    "cleanplate": "Clean plate",
    "aurora": "Aurora",
    "midnight": "Midnight",
    "sunset": "Sunset",
    "blur": "Blur",
    "black": "Black",
    "image": "Custom image",
}

CLEANPLATE_FALLBACK = "midnight"
BURN_IN_SCENES = tuple(BACKDROP_NAMES) + ("blur", "black", "image")


def imread_unicode(path: str | Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray | None:
    """Read an image from a path that may contain non-ASCII characters."""

    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, flags)


def imwrite_unicode(path: str | Path, image: np.ndarray) -> bool:
    """Write an image to a path that may contain non-ASCII characters."""

    p = Path(path)
    ext = p.suffix if p.suffix else ".png"
    ok, encoded = cv2.imencode(ext, image)
    if not ok:
        return False
    try:
        encoded.tofile(str(p))
        return True
    except OSError:
        return False


class SceneManager:
    """Loads, captures and serves backgrounds for the renderer."""

    def __init__(
        self,
        data_dir: str | Path = DEFAULT_DATA_DIR,
        *,
        mode: str = "cleanplate",
        custom_background: str | Path | None = None,
        width: int | None = None,
        height: int | None = None,
    ) -> None:
        self.data_dir = Path(data_dir).expanduser()
        self.cleanplate_path = self.data_dir / "cleanplate.png"
        self.width = int(width) if width else None
        self.height = int(height) if height else None

        self.cleanplate_error: str | None = None
        self._clean_plate: np.ndarray | None = self._load_clean_plate()

        self._custom: np.ndarray | None = None
        self.custom_background_path: Path | None = None
        if custom_background is not None:
            p = Path(custom_background).expanduser()
            img = imread_unicode(p)
            if img is None:
                raise ValueError(f"Could not read background image: {p}")
            self._custom = img
            self.custom_background_path = p

        self._offset = np.zeros(3, dtype=np.float32)
        self._offset_ready = False

        self.mode = self._validate_mode(mode)
        if self.mode == "image" and self._custom is None:
            raise ValueError("Scene 'image' needs a custom background image.")

    # -- modes ----------------------------------------------------------------

    @property
    def modes(self) -> list[str]:
        modes = list(SUPPORTED_SCENES)
        if self._custom is None:
            modes.remove("image")
        return modes

    def _validate_mode(self, mode: str) -> str:
        key = str(mode).strip().lower()
        if key not in SUPPORTED_SCENES:
            raise ValueError(
                f"Unknown scene '{mode}'. Choose from: {', '.join(SUPPORTED_SCENES)}."
            )
        if key == "image" and self._custom is None:
            raise ValueError("Scene 'image' needs --background PATH.")
        return key

    def set_mode(self, mode: str) -> str:
        self.mode = self._validate_mode(mode)
        return self.mode

    @property
    def full_frame(self) -> bool:
        """Whether the active scene replaces the whole picture when vanished.

        Backdrop scenes (Aurora, Midnight, Sunset, custom images, blur, black)
        and the clean-plate fallback cover the entire frame.  A captured clean
        plate only patches the person's matte, keeping the live room around it.
        """

        return not (self.mode == "cleanplate" and self.has_clean_plate)

    def cycle(self, step: int = 1) -> str:
        modes = self.modes
        try:
            idx = modes.index(self.mode)
        except ValueError:
            idx = 0
        self.mode = modes[(idx + int(step)) % len(modes)]
        return self.mode

    def scene_label(self, mode: str | None = None) -> str:
        key = mode or self.mode
        if key == "cleanplate":
            if not self.has_clean_plate:
                return f"{BACKDROP_LABELS[CLEANPLATE_FALLBACK]} (fallback)"
            return SCENE_LABELS["cleanplate"]
        if key in BACKDROP_LABELS:
            return BACKDROP_LABELS[key]
        return SCENE_LABELS.get(key, key.title())

    # -- clean plate ----------------------------------------------------------

    @property
    def has_clean_plate(self) -> bool:
        return self._clean_plate is not None

    @property
    def clean_plate(self) -> np.ndarray | None:
        return self._clean_plate

    def _load_clean_plate(self) -> np.ndarray | None:
        if not self.cleanplate_path.is_file():
            return None
        img = imread_unicode(self.cleanplate_path)
        if img is None or img.size == 0:
            self.cleanplate_error = f"Saved clean plate could not be read: {self.cleanplate_path}"
            log.warning(self.cleanplate_error)
            return None
        return img

    def reload_clean_plate(self) -> bool:
        self._clean_plate = self._load_clean_plate()
        self._reset_color_match()
        return self._clean_plate is not None

    def save_clean_plate(self, image: np.ndarray) -> Path:
        """Save ``image`` as the clean plate and make it active."""

        arr = np.asarray(image)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError("Clean plate must be a BGR image.")
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        if not imwrite_unicode(self.cleanplate_path, arr):
            raise OSError(f"Could not save clean plate to {self.cleanplate_path}")
        self._clean_plate = arr.copy()
        self.cleanplate_error = None
        self._reset_color_match()
        return self.cleanplate_path

    @staticmethod
    def median_frame(frames: Sequence[np.ndarray]) -> np.ndarray:
        """Noise-reducing temporal median of calibration frames."""

        if not frames:
            raise ValueError("No frames supplied for clean plate capture.")
        first = np.asarray(frames[0])
        if first.ndim != 3 or first.shape[2] != 3:
            raise ValueError("Clean plate frames must be BGR images.")
        for f in frames[1:]:
            if np.asarray(f).shape != first.shape:
                raise ValueError("All clean plate frames must have the same shape.")
        stack = np.stack([np.asarray(f) for f in frames], axis=0)
        return np.median(stack, axis=0).astype(np.uint8)

    def capture_clean_plate(self, frames: Sequence[np.ndarray]) -> Path:
        """Median-stack frames, save them as cleanplate.png and activate it."""

        plate = self.median_frame(frames)
        path = self.save_clean_plate(plate)
        self.mode = "cleanplate"
        return path

    def clear_clean_plate(self) -> None:
        self._clean_plate = None
        self._reset_color_match()
        try:
            self.cleanplate_path.unlink()
        except FileNotFoundError:
            pass
        except OSError as exc:
            log.warning("Could not delete clean plate: %s", exc)

    def _reset_color_match(self) -> None:
        self._offset = np.zeros(3, dtype=np.float32)
        self._offset_ready = False

    # -- backgrounds ----------------------------------------------------------

    def background_for(
        self, frame: np.ndarray, person_alpha: np.ndarray | None = None
    ) -> tuple[np.ndarray, str | None]:
        """Return ``(background_bgr, note)`` for the active scene.

        ``note`` is ``"cleanplate_missing"`` when clean-plate mode has no clean
        plate yet and is falling back to the Midnight backdrop.  The returned
        background must be treated as read-only.
        """

        h, w = frame.shape[:2]
        mode = self.mode
        note: str | None = None

        if mode == "cleanplate":
            if self._clean_plate is None:
                note = "cleanplate_missing"
                return self._backdrop(CLEANPLATE_FALLBACK, w, h), note
            plate = self._fit(self._clean_plate, w, h)
            return self._match_color(plate, frame, person_alpha), None

        if mode in BACKDROP_NAMES:
            return self._backdrop(mode, w, h), None

        if mode == "image":
            assert self._custom is not None
            return self._fit(self._custom, w, h), None

        if mode == "black":
            return np.zeros((h, w, 3), dtype=np.uint8), None

        if mode == "blur":
            return self._frosted(frame), None

        raise ValueError(f"Unsupported scene: {mode}")

    # -- helpers --------------------------------------------------------------

    @staticmethod
    def _fit(image: np.ndarray, width: int, height: int) -> np.ndarray:
        if image.shape[1] == width and image.shape[0] == height:
            return image
        return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)

    @staticmethod
    def _backdrop(name: str, width: int, height: int) -> np.ndarray:
        return make_backdrop(name, width, height)

    @staticmethod
    def _frosted(frame: np.ndarray) -> np.ndarray:
        """Heavy privacy blur: tiny image -> smooth -> upsample."""

        h, w = frame.shape[:2]
        sw, sh = max(8, w // 16), max(8, h // 16)
        small = cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (0, 0), 2.2)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)

    def _match_color(
        self, plate: np.ndarray, frame: np.ndarray, person_alpha: np.ndarray | None
    ) -> np.ndarray:
        """Gently nudge clean-plate brightness toward the current background.

        Only pixels outside the person are compared.  The offset is smoothed
        over time, so lights turning on/off or auto-exposure drift do not make
        the clean plate flash.
        """

        if (
            person_alpha is None
            or person_alpha.shape[:2] != frame.shape[:2]
            or plate.shape != frame.shape
        ):
            return plate

        a = person_alpha[::4, ::4]
        bg_mask = a < 0.08
        if int(bg_mask.sum()) < 48:
            return plate

        f_small = frame[::4, ::4].astype(np.float32)
        p_small = plate[::4, ::4].astype(np.float32)
        target = f_small[bg_mask].mean(axis=0)
        source = p_small[bg_mask].mean(axis=0)
        delta = target - source
        if not np.all(np.isfinite(delta)):
            return plate

        if not self._offset_ready:
            self._offset = delta.astype(np.float32)
            self._offset_ready = True
        else:
            self._offset = self._offset + 0.10 * (delta - self._offset)

        off = np.clip(self._offset, -55.0, 55.0)
        if float(np.max(np.abs(off))) < 1.2:
            return plate

        # cv2.add saturates per channel, and accepts a BGR scalar tuple.
        return cv2.add(plate, (float(off[0]), float(off[1]), float(off[2])))
