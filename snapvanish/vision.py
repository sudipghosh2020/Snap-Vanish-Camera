"""Real-time person segmentation with MediaPipe's selfie segmenter."""

from __future__ import annotations

import inspect
import os
import time
from pathlib import Path

import cv2
import numpy as np

from .config import DEFAULT_MODEL_PATH

# MediaPipe/LiteRT can be chatty on some builds. Keep it quiet before importing.
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


class ModelMissingError(FileNotFoundError):
    """Raised when the selfie segmentation model is not on disk."""


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


class PersonSegmenter:
    """Produces a soft person matte (0 = background, 1 = person) per frame."""

    def __init__(
        self,
        model_path: str | os.PathLike = DEFAULT_MODEL_PATH,
        *,
        input_size: tuple[int, int] = (640, 360),
        threads: int = 2,
        edge_low: float = 0.18,
        edge_high: float = 0.58,
        dilate_px: int = 4,
        feather_sigma: float = 3.5,
        temporal_smoothing: float = 0.28,
    ) -> None:
        self.model_path = Path(model_path).expanduser()
        if not self.model_path.is_file():
            raise ModelMissingError(
                "Selfie segmentation model not found at "
                f"{self.model_path}.\nRun `python scripts/download_model.py` "
                "(or `setup.bat`) to download it."
            )

        # Imported lazily so `--help` and unit tests for other modules stay fast.
        import mediapipe as mp
        from mediapipe.tasks.python import vision as mp_vision
        from mediapipe.tasks.python.core.base_options import BaseOptions

        self._mp = mp
        self._mp_vision = mp_vision
        self.input_size = (int(input_size[0]), int(input_size[1]))
        self.edge_low = float(edge_low)
        self.edge_high = float(edge_high)
        self.dilate_px = max(0, int(dilate_px))
        self.feather_sigma = float(feather_sigma)
        self.temporal_smoothing = float(np.clip(temporal_smoothing, 0.0, 0.95))

        self._dilate_kernel: np.ndarray | None = None
        if self.dilate_px > 0:
            radius = max(1, round(self.dilate_px * (self.input_size[1] / 720.0)))
            ksize = 2 * radius + 1
            self._dilate_kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (ksize, ksize)
            )

        kwargs: dict = {"model_asset_path": str(self.model_path)}
        # cpu_num_threads exists in newer MediaPipe builds; pass it only if supported.
        try:
            if "cpu_num_threads" in inspect.signature(BaseOptions).parameters:
                kwargs["cpu_num_threads"] = int(threads)
        except (TypeError, ValueError):
            pass

        base_options = BaseOptions(**kwargs)
        options = mp_vision.ImageSegmenterOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.VIDEO,
            output_confidence_masks=True,
            output_category_mask=False,
        )
        self._segmenter = mp_vision.ImageSegmenter.create_from_options(options)
        self._last_timestamp_ms = 0
        self._prev_alpha: np.ndarray | None = None
        self._closed = False
        self.last_inference_ms: float = 0.0

    # -- public API -----------------------------------------------------------

    def person_alpha(
        self,
        frame_bgr: np.ndarray,
        *,
        timestamp_ms: int | None = None,
        out_size: tuple[int, int] | None = None,
        use_temporal: bool = True,
    ) -> np.ndarray:
        """Return float32 matte ``(H, W)`` in [0, 1] for ``frame_bgr``.

        ``out_size`` is ``(width, height)`` and defaults to the frame size.
        """

        if self._closed:
            raise RuntimeError("PersonSegmenter is closed.")
        if frame_bgr is None or frame_bgr.size == 0 or frame_bgr.ndim != 3:
            raise ValueError("frame_bgr must be a non-empty HxWx3 BGR image.")

        h, w = frame_bgr.shape[:2]
        if out_size is None:
            out_w, out_h = w, h
        else:
            out_w, out_h = int(out_size[0]), int(out_size[1])

        in_w, in_h = self.input_size
        if (w, h) == (in_w, in_h):
            small = frame_bgr
        else:
            small = cv2.resize(frame_bgr, (in_w, in_h), interpolation=cv2.INTER_AREA)

        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        rgb = np.ascontiguousarray(rgb)
        mp_image = self._mp.Image(
            image_format=self._mp.ImageFormat.SRGB, data=rgb
        )

        ts = self._next_timestamp(timestamp_ms)
        t0 = time.perf_counter()
        result = self._segmenter.segment_for_video(mp_image, ts)
        self.last_inference_ms = (time.perf_counter() - t0) * 1000.0

        # Everything below runs on the model's working grid (640x360 by
        # default): feathering and smoothing a mask there is ~4x cheaper than
        # at 1280x720, and the finished matte is upsampled only once.
        alpha: np.ndarray | None = None
        masks = getattr(result, "confidence_masks", None) or []
        if masks:
            raw = masks[0]
            conf = raw.numpy_view() if hasattr(raw, "numpy_view") else np.asarray(raw)
            conf = np.asarray(conf, dtype=np.float32)
            if conf.ndim == 3:
                conf = conf[..., 0] if conf.shape[-1] == 1 else conf.mean(axis=-1)
            if conf.shape[:2] != (in_h, in_w):
                conf = cv2.resize(conf, (in_w, in_h), interpolation=cv2.INTER_LINEAR)
            alpha = _smoothstep(self.edge_low, self.edge_high, conf).astype(np.float32)

        if alpha is None:
            alpha = np.zeros((in_h, in_w), dtype=np.float32)

        if self._dilate_kernel is not None:
            alpha = cv2.dilate(alpha, self._dilate_kernel)

        if self.feather_sigma > 0:
            sigma = max(0.3, self.feather_sigma * (in_h / 720.0))
            alpha = cv2.GaussianBlur(alpha, (0, 0), sigma)

        # Light temporal smoothing hides frame-to-frame mask shimmer.
        if use_temporal and self.temporal_smoothing > 0:
            prev = self._prev_alpha
            if prev is not None and prev.shape == alpha.shape:
                keep = self.temporal_smoothing
                alpha = alpha * (1.0 - keep) + prev * keep
            self._prev_alpha = alpha
        else:
            self._prev_alpha = alpha

        alpha = np.clip(alpha, 0.0, 1.0)
        if alpha.shape[:2] != (out_h, out_w):
            alpha = cv2.resize(alpha, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
            alpha = np.clip(alpha, 0.0, 1.0)
        return alpha.astype(np.float32, copy=False)

    def reset(self) -> None:
        self._prev_alpha = None

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            try:
                self._segmenter.close()
            except Exception:
                pass

    def __enter__(self) -> "PersonSegmenter":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # -- internals ------------------------------------------------------------

    def _next_timestamp(self, timestamp_ms: int | None) -> int:
        # VIDEO mode requires strictly increasing timestamps.
        if timestamp_ms is None:
            ts = int(time.monotonic() * 1000.0)
        else:
            ts = int(timestamp_ms)
        if ts <= self._last_timestamp_ms:
            ts = self._last_timestamp_ms + 1
        self._last_timestamp_ms = ts
        return ts
