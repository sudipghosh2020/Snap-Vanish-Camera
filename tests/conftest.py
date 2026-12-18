"""Shared pytest fixtures and synthetic audio helpers."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# ---------------------------------------------------------------------------
# Synthetic audio (no external recordings needed for the test suite)
# ---------------------------------------------------------------------------


def band_limited_noise(
    sr: int,
    duration_ms: float,
    lo_hz: float,
    hi_hz: float,
    tau_ms: float,
    amplitude: float,
    *,
    seed: int = 5,
    attack_ms: float = 1.0,
) -> np.ndarray:
    """Noise burst with a band-pass spectrum and exponential decay."""

    rng = np.random.default_rng(seed)
    n = max(16, int(sr * duration_ms / 1000.0))
    t = np.arange(n) / sr
    noise = rng.normal(0.0, 1.0, n)
    spec = np.fft.rfft(noise)
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    mask = (freqs >= lo_hz) & (freqs <= min(hi_hz, 0.95 * sr / 2.0))
    signal = np.fft.irfft(spec * mask, n)
    env = np.exp(-t / (tau_ms / 1000.0)) * (1.0 - np.exp(-t / (attack_ms / 1000.0)))
    signal = signal * env
    signal = signal / (np.max(np.abs(signal)) + 1e-9) * amplitude
    return signal.astype(np.float32)


def make_snap(
    sr: int = 48000,
    amplitude: float = 0.65,
    *,
    seed: int = 3,
    click_ms: float = 5.0,
    tau_ms: float = 1.8,
) -> np.ndarray:
    """A short, bright transient that resembles a finger snap."""

    return band_limited_noise(
        sr, click_ms, 2200.0, 9000.0, tau_ms, amplitude, seed=seed
    )


def make_clap(sr: int = 48000, amplitude: float = 0.6) -> np.ndarray:
    """A longer, duller burst than a snap (broadband hand clap)."""

    return band_limited_noise(sr, 80.0, 500.0, 4000.0, 30.0, amplitude, seed=5)


def make_speech_like(sr: int = 48000, amplitude: float = 0.25) -> np.ndarray:
    """A voiced, harmonic stretch of 'speech' (no sharp HF transient)."""

    rng = np.random.default_rng(0)
    n = int(sr * 0.26)
    t = np.arange(n) / sr
    sig = np.zeros_like(t)
    for k in range(1, 28):
        fk = 165.0 * k * (1.0 + rng.normal(0.0, 0.015))
        if fk > 6500.0:
            break
        amp = (1.0 / (k**1.1)) * np.exp(-(((fk - 700.0) / 650.0) ** 2)) + 0.25 / k * np.exp(
            -(((fk - 2400.0) / 500.0) ** 2)
        )
        sig += amp * np.sin(2.0 * np.pi * fk * t + rng.uniform(0.0, 6.28))
    env = np.minimum(1.0, t / 0.02) * np.minimum(1.0, (t[-1] - t) / 0.05 + 0.05)
    sig = sig / (np.max(np.abs(sig)) + 1e-9) * amplitude
    return (sig * env).astype(np.float32)


def make_scene(
    events: list[tuple[float, np.ndarray]],
    sr: int = 48000,
    total_seconds: float = 1.5,
    floor: float = 0.0007,
    seed: int = 1,
) -> np.ndarray:
    """Mix events [(start_seconds, samples), ...] into a quiet noise floor."""

    rng = np.random.default_rng(seed)
    total = int(sr * total_seconds)
    out = rng.normal(0.0, floor, total).astype(np.float32)
    for start, samples in events:
        i = int(round(start * sr))
        j = min(total, i + len(samples))
        if i < 0 or i >= total:
            continue
        out[i:j] += samples[: j - i]
    return out


def feed(detector, samples: np.ndarray, sr: int, chunk_seconds: float = 0.005) -> list:
    """Feed samples to a SnapDetector in small, irregular-ish chunks."""

    events = []
    step = max(1, int(round(sr * chunk_seconds)))
    for i in range(0, len(samples), step):
        events.extend(detector.process(samples[i : i + step]))
    return events


@pytest.fixture
def temp_data_dir(tmp_path: Path) -> Path:
    return tmp_path / "data"
