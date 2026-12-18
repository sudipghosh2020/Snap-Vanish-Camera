"""Tests for the MediaPipe person segmenter."""

from __future__ import annotations

import numpy as np
import pytest

from snapvanish.config import DEFAULT_MODEL_PATH
from snapvanish.vision import ModelMissingError, PersonSegmenter


@pytest.fixture(scope="module")
def segmenter():
    if not DEFAULT_MODEL_PATH.is_file():
        pytest.skip("selfie_segmenter.tflite is not present")
    seg = PersonSegmenter(DEFAULT_MODEL_PATH, threads=2)
    try:
        yield seg
    finally:
        seg.close()


def gradient_frame(width: int = 320, height: int = 240) -> np.ndarray:
    x = np.linspace(0, 255, width, dtype=np.float32)[None, :]
    y = np.linspace(0, 255, height, dtype=np.float32)[:, None]
    b = np.broadcast_to(x, (height, width))
    g = np.broadcast_to(y, (height, width))
    r = np.full((height, width), 128.0, dtype=np.float32)
    return np.stack([b, g, r], axis=-1).astype(np.uint8)


class TestSegmenter:
    def test_missing_model_raises_friendly_error(self, tmp_path):
        with pytest.raises(ModelMissingError, match="download_model"):
            PersonSegmenter(tmp_path / "nope.tflite")

    def test_matte_matches_frame_size_and_range(self, segmenter):
        frame = gradient_frame()
        alpha = segmenter.person_alpha(frame, timestamp_ms=1000)
        assert alpha.shape == frame.shape[:2]
        assert alpha.dtype == np.float32
        assert float(alpha.min()) >= 0.0
        assert float(alpha.max()) <= 1.0
        assert segmenter.last_inference_ms > 0.0

    def test_out_size_parameter(self, segmenter):
        alpha = segmenter.person_alpha(gradient_frame(), timestamp_ms=1100, out_size=(160, 120))
        assert alpha.shape == (120, 160)
        assert alpha.dtype == np.float32

    def test_timestamps_are_forced_to_increase(self, segmenter):
        frame = gradient_frame()
        base = segmenter._last_timestamp_ms + 1000
        segmenter.person_alpha(frame, timestamp_ms=base)
        first = segmenter._last_timestamp_ms
        segmenter.person_alpha(frame, timestamp_ms=base)
        second = segmenter._last_timestamp_ms
        segmenter.person_alpha(frame, timestamp_ms=10)
        third = segmenter._last_timestamp_ms
        assert first == base
        assert second == first + 1
        assert third == second + 1

    def test_temporal_smoothing_can_be_disabled(self, segmenter):
        frame = gradient_frame()
        a = segmenter.person_alpha(frame, use_temporal=False)
        b = segmenter.person_alpha(frame, use_temporal=False)
        assert a.shape == b.shape
        assert np.isfinite(a).all()

    def test_reset_clears_temporal_state(self, segmenter):
        frame = gradient_frame()
        segmenter.person_alpha(frame, use_temporal=True)
        assert segmenter._prev_alpha is not None
        segmenter.reset()
        assert segmenter._prev_alpha is None

    def test_rejects_bad_frames(self, segmenter):
        with pytest.raises(ValueError):
            segmenter.person_alpha(np.zeros((10, 10), dtype=np.uint8))
        with pytest.raises(ValueError):
            segmenter.person_alpha(np.zeros((0, 10, 3), dtype=np.uint8))

    def test_closed_segmenter_rejects_work(self, tmp_path):
        seg = PersonSegmenter(DEFAULT_MODEL_PATH, threads=1)
        seg.close()
        seg.close()  # idempotent
        with pytest.raises(RuntimeError, match="closed"):
            seg.person_alpha(gradient_frame())

    def test_context_manager(self):
        with PersonSegmenter(DEFAULT_MODEL_PATH, threads=1) as seg:
            assert seg.person_alpha(gradient_frame(), timestamp_ms=1).shape == (240, 320)
        assert seg._closed
