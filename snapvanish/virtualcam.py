"""Virtual camera output (OBS Virtual Camera via pyvirtualcam)."""

from __future__ import annotations

import logging

import cv2
import numpy as np

log = logging.getLogger(__name__)


class VirtualCamera:
    """Thin wrapper around :class:`pyvirtualcam.Camera`.

    Opening is best-effort: when OBS Virtual Camera is not installed the app
    keeps working as a preview/recorder and exposes a friendly error message.
    """

    def __init__(
        self,
        width: int,
        height: int,
        fps: float,
        *,
        enabled: bool = True,
        backend: str | None = "obs",
    ) -> None:
        self.width = int(width)
        self.height = int(height)
        self.fps = float(fps)
        self.enabled = bool(enabled)
        self.backend = backend

        self._cam = None
        self.active = False
        self.device: str | None = None
        self.error: str | None = None  # verbose error for logs
        self.user_message: str | None = None  # short, friendly text for the HUD

    def open(self) -> bool:
        if not self.enabled:
            return False
        try:
            import pyvirtualcam
            from pyvirtualcam import PixelFormat
        except Exception as exc:  # pragma: no cover - depends on environment
            self.error = f"pyvirtualcam import failed: {exc}"
            self.user_message = "pyvirtualcam missing - run: pip install -r requirements.txt"
            return False

        candidates: list[str | None] = []
        if self.backend:
            candidates.append(self.backend)
        candidates.append(None)  # let pyvirtualcam try every available backend

        errors: list[str] = []
        for backend in candidates:
            try:
                cam = pyvirtualcam.Camera(
                    width=self.width,
                    height=self.height,
                    fps=self.fps,
                    fmt=PixelFormat.BGR,
                    backend=backend,
                    print_fps=False,
                )
            except Exception as exc:
                errors.append(str(exc))
                continue
            self._cam = cam
            self.active = True
            self.device = str(getattr(cam, "device", "virtual camera"))
            self.error = None
            self.user_message = None
            return True

        self.error = " | ".join(errors) if errors else "No virtual camera backend available."
        lowered = self.error.lower()
        if "obs virtual camera device not found" in lowered or "did you install obs" in lowered:
            self.user_message = "OBS Virtual Camera not found - install OBS Studio, then restart"
        elif "unitycapture" in lowered and "obs" in lowered:
            self.user_message = "No virtual camera found - install OBS Studio, then restart"
        else:
            self.user_message = "Virtual camera unavailable - see README (OBS setup)"
        return False

    def send(self, frame_bgr: np.ndarray) -> bool:
        """Send one BGR frame. Returns False if sending failed."""

        if not self.active or self._cam is None:
            return False
        frame = frame_bgr
        if frame.shape[1] != self.width or frame.shape[0] != self.height:
            frame = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_AREA)
        if frame.dtype != np.uint8:
            frame = np.clip(frame, 0, 255).astype(np.uint8)
        if not frame.flags["C_CONTIGUOUS"]:
            frame = np.ascontiguousarray(frame)
        try:
            self._cam.send(frame)
            return True
        except Exception as exc:  # pragma: no cover - hardware dependent
            self.error = f"Virtual camera send failed: {exc}"
            self.user_message = "Virtual camera stopped - see terminal for details"
            self.active = False
            try:
                self._cam.close()
            except Exception:
                pass
            self._cam = None
            return False

    def close(self) -> None:
        cam = self._cam
        self._cam = None
        self.active = False
        if cam is not None:
            try:
                cam.close()
            except Exception:
                pass

    @property
    def frames_sent(self) -> int:
        if self._cam is not None:
            try:
                return int(getattr(self._cam, "frames_sent", 0))
            except Exception:
                pass
        return 0
