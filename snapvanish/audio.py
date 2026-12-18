"""Finger-snap detection from microphone audio.

A finger snap is a very short, bright (high-frequency) transient.  The detector
tracks an adaptive noise floor, looks for a sudden spike above it, then inspects
the 85 ms around the spike.  Claps, speech, coughs and other sustained sounds are
rejected because they are too long, too low-frequency, or do not decay fast
enough.  Everything is plain NumPy, so it runs in real time on a CPU.
"""

from __future__ import annotations

import logging
import math
import queue
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass
from typing import Iterable

import numpy as np

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Tuning constants (all times in seconds unless stated otherwise)
# ---------------------------------------------------------------------------

HOP_SECONDS = 0.005          # analysis step: 5 ms
CALIBRATION_SECONDS = 0.35   # ignore triggers while the noise floor settles
FLOOR_WINDOW_SECONDS = 1.0   # rolling window used for the noise floor
FLOOR_PERCENTILE = 30
FLOOR_MIN = 0.0005
MIN_FLOOR_SAMPLES = 12
REFRACTORY_SECONDS = 0.32    # minimum gap between two candidate onsets
PRE_ROLL_SECONDS = 0.008     # audio kept before the trigger sample
POST_SECONDS = 0.086         # audio collected after the trigger sample
HISTORY_SECONDS = 0.25

SNAP_EMOJI = "\u2728"  # kept out of terminal output on purpose; handy for docs


@dataclass(frozen=True)
class SnapProfile:
    """Thresholds that decide what counts as a finger snap."""

    name: str
    rise_db: float
    min_peak: float
    min_hf_ratio: float
    min_centroid_hz: float
    max_pre_ratio: float
    max_active_ms: float
    max_above_ms: float
    max_tail_db: float
    description: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


SENSITIVITY_PROFILES: dict[str, SnapProfile] = {
    "low": SnapProfile(
        name="low",
        rise_db=22.0,
        min_peak=0.045,
        min_hf_ratio=0.62,
        min_centroid_hz=3000.0,
        max_pre_ratio=0.18,
        max_active_ms=35.0,
        max_above_ms=42.0,
        max_tail_db=-5.0,
        description="Only loud, clean snaps. Best in noisy rooms or for avoiding false triggers.",
    ),
    "medium": SnapProfile(
        name="medium",
        rise_db=18.0,
        min_peak=0.018,
        min_hf_ratio=0.55,
        min_centroid_hz=2800.0,
        max_pre_ratio=0.20,
        max_active_ms=35.0,
        max_above_ms=44.0,
        max_tail_db=-5.5,
        description="Balanced default for a normal room and a laptop microphone.",
    ),
    "high": SnapProfile(
        name="high",
        rise_db=14.0,
        min_peak=0.010,
        min_hf_ratio=0.46,
        min_centroid_hz=2300.0,
        max_pre_ratio=0.26,
        max_active_ms=42.0,
        max_above_ms=55.0,
        max_tail_db=-3.5,
        description="Catches soft snaps, but may also react to claps, keys or desk bumps.",
    ),
}

SENSITIVITY_ORDER = ("low", "medium", "high")


def get_profile(name: str) -> SnapProfile:
    """Return a profile by name (case-insensitive)."""

    key = str(name).strip().lower()
    if key not in SENSITIVITY_PROFILES:
        raise ValueError(
            f"Unknown sensitivity '{name}'. Choose from: {', '.join(SENSITIVITY_ORDER)}."
        )
    return SENSITIVITY_PROFILES[key]


# ---------------------------------------------------------------------------
# Feature extraction / classification
# ---------------------------------------------------------------------------


@dataclass
class SnapFeatures:
    """Acoustic features measured around a candidate transient."""

    time_s: float
    peak: float
    rise_db: float
    pre_ratio: float
    hf_ratio: float
    centroid_hz: float
    active_ms: float
    above_ms: float
    tail_db: float
    decay_ms: float
    noise_floor: float
    threshold: float

    def to_dict(self) -> dict:
        return asdict(self)


def _rms(x: np.ndarray) -> float:
    if x.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64), dtype=np.float64) + 1e-12))


def _ms(sample_rate: float, milliseconds: float, minimum: int = 1) -> int:
    return max(minimum, int(round(sample_rate * milliseconds / 1000.0)))


def extract_features(
    segment: np.ndarray,
    peak_index: int,
    sample_rate: float,
    noise_floor: float = FLOOR_MIN,
    threshold: float = 0.0,
    time_s: float = 0.0,
) -> SnapFeatures:
    """Measure shape and spectral features around ``peak_index``.

    ``segment`` starts ``PRE_ROLL_SECONDS`` before the trigger sample and ends
    at least 60 ms after the peak.  All features are invariant to the absolute
    sample rate (as long as it is at least 16 kHz).
    """

    seg = np.asarray(segment, dtype=np.float32).reshape(-1)
    n = int(seg.size)
    if n == 0:
        raise ValueError("Cannot extract features from an empty segment.")
    p = int(np.clip(peak_index, 0, n - 1))
    sr = float(sample_rate)

    # --- peak / pre-onset loudness ------------------------------------------------
    lo = max(0, p - _ms(sr, 2))
    hi = min(n, p + _ms(sr, 8))
    peak = float(np.max(np.abs(seg[lo:hi]))) if hi > lo else float(abs(seg[p]))
    pre = _rms(seg[max(0, p - _ms(sr, 40)) : max(0, p - _ms(sr, 6))])
    pre_ratio = float(pre / (peak + 1e-9))
    rise_db = float(20.0 * math.log10((peak + 1e-9) / max(noise_floor, 1e-6)))

    # --- bright, broadband spectrum around the click ------------------------------
    a = max(0, p - _ms(sr, 4))
    b = min(n, p + _ms(sr, 22))
    hf_ratio = 0.0
    centroid_hz = 0.0
    if b - a >= 16:
        w = seg[a:b].astype(np.float64)
        w -= float(w.mean())
        spec = np.abs(np.fft.rfft(w * np.hanning(w.size))) ** 2
        freqs = np.fft.rfftfreq(w.size, 1.0 / sr)
        f_hi = min(8000.0, 0.94 * (sr / 2.0))
        band = (freqs >= 120.0) & (freqs < f_hi)
        total = float(spec[band].sum())
        if total > 0.0:
            hf = float(spec[band & (freqs >= 2200.0)].sum())
            hf_ratio = float(np.clip(hf / total, 0.0, 1.0))
            centroid_hz = float((spec[band] * freqs[band]).sum() / total)

    # --- 1 ms RMS envelope: how long is the burst? --------------------------------
    win = _ms(sr, 2)
    env_hop = _ms(sr, 1)
    if n >= win:
        frames = np.lib.stride_tricks.sliding_window_view(seg, win)[::env_hop]
        env = np.sqrt(np.mean(frames.astype(np.float32) ** 2, axis=1) + 1e-12)
    else:
        env = np.asarray([_rms(seg)], dtype=np.float32)

    env_ms = 1000.0 * env_hop / sr
    search_end = min(int(env.size), int(round(0.026 * sr / env_hop)) + 1)
    ep = int(np.argmax(env[:search_end])) if search_end > 0 else 0
    e_max = float(env[ep]) if env.size else 0.0
    env_thr = 0.22 * e_max
    left = ep
    while left > 0 and env[left - 1] > env_thr:
        left -= 1
    right = ep
    while right < env.size - 1 and env[right + 1] > env_thr:
        right += 1
    active_ms = float((right - left + 1) * env_ms)
    above_ms = float(np.count_nonzero(env > env_thr) * env_ms)

    decay_limit = min(int(env.size), ep + int(round(70.0 / env_ms)) + 1)
    hot = np.nonzero(env[:decay_limit] > 0.25 * e_max)[0]
    decay_ms = float((int(hot[-1]) - ep) * env_ms) if hot.size else 0.0

    # --- how fast does the burst die away? ----------------------------------------
    head = _rms(seg[p : min(n, p + _ms(sr, 14))])
    tail = _rms(seg[min(n, p + _ms(sr, 20)) : min(n, p + _ms(sr, 60))])
    tail_db = float(20.0 * math.log10((tail + 1e-9) / (head + 1e-9)))

    return SnapFeatures(
        time_s=float(time_s),
        peak=peak,
        rise_db=rise_db,
        pre_ratio=pre_ratio,
        hf_ratio=hf_ratio,
        centroid_hz=centroid_hz,
        active_ms=active_ms,
        above_ms=above_ms,
        tail_db=tail_db,
        decay_ms=decay_ms,
        noise_floor=float(noise_floor),
        threshold=float(threshold),
    )


def passes_profile(features: SnapFeatures, profile: SnapProfile) -> bool:
    """True when the measured features look like a finger snap."""

    return (
        features.rise_db >= profile.rise_db - 0.75
        and features.peak >= profile.min_peak * 0.98
        and features.pre_ratio <= profile.max_pre_ratio
        and features.hf_ratio >= profile.min_hf_ratio
        and features.centroid_hz >= profile.min_centroid_hz
        and features.active_ms <= profile.max_active_ms
        and features.above_ms <= profile.max_above_ms
        and features.tail_db <= profile.max_tail_db
    )


@dataclass
class SnapEvent:
    """A confirmed single finger snap."""

    time_s: float
    peak: float
    features: SnapFeatures


# ---------------------------------------------------------------------------
# Streaming snap detector
# ---------------------------------------------------------------------------


class SnapDetector:
    """Stateful, streaming finger-snap detector.

    Feed it mono float32 audio in arbitrary block sizes with :meth:`process`.
    Confirmed snaps are returned as :class:`SnapEvent` objects.
    """

    def __init__(
        self,
        sample_rate: int = 48000,
        sensitivity: str = "medium",
        *,
        calibration_seconds: float = CALIBRATION_SECONDS,
        refractory_seconds: float = REFRACTORY_SECONDS,
    ) -> None:
        if sample_rate < 16000:
            raise ValueError("SnapDetector needs a sample rate of at least 16000 Hz.")
        self.sample_rate = int(sample_rate)
        self.profile = get_profile(sensitivity)

        self._hop = max(1, int(round(self.sample_rate * HOP_SECONDS)))
        self._pre = max(1, int(round(self.sample_rate * PRE_ROLL_SECONDS)))
        self._post = max(1, int(round(self.sample_rate * POST_SECONDS)))
        self._verify = self._post
        self._calibration = int(round(self.sample_rate * calibration_seconds))
        self._refractory = int(round(self.sample_rate * refractory_seconds))
        self._max_hist = int(round(self.sample_rate * HISTORY_SECONDS))
        self._floor_window = max(20, int(round(FLOOR_WINDOW_SECONDS / HOP_SECONDS)))

        self._partial = np.empty(0, dtype=np.float32)
        self._hist = np.empty(0, dtype=np.float32)
        self._hist_start = 0
        self._stream_pos = 0
        self._peaks: deque[float] = deque(maxlen=self._floor_window)
        self._floor = FLOOR_MIN
        self._candidate: dict | None = None
        self._last_candidate_abs = -(10**18)

        # Peak-hold level for the UI meter.
        self.level = 0.0
        self.level_db = 0.0
        self.threshold_norm = self._threshold_norm()
        self.last_features: SnapFeatures | None = None
        self.accepted_count = 0
        self.rejected_count = 0

    # -- public API -----------------------------------------------------------

    @property
    def noise_floor(self) -> float:
        return self._floor

    @property
    def pending(self) -> bool:
        return self._candidate is not None

    def set_sensitivity(self, sensitivity: str) -> SnapProfile:
        self.profile = get_profile(sensitivity)
        self.threshold_norm = self._threshold_norm()
        return self.profile

    def process(self, samples: Iterable[float] | np.ndarray) -> list[SnapEvent]:
        """Consume audio samples and return zero or more confirmed snaps."""

        x = np.asarray(samples, dtype=np.float32).reshape(-1)
        if x.size == 0:
            return []
        if self._partial.size:
            x = np.concatenate((self._partial, x))
        n_hops = int(x.size // self._hop)
        self._partial = x[n_hops * self._hop :].copy()
        events: list[SnapEvent] = []
        for i in range(n_hops):
            block = x[i * self._hop : (i + 1) * self._hop]
            event = self._process_hop(block)
            if event is not None:
                events.append(event)
        return events

    def reset(self) -> None:
        self._partial = np.empty(0, dtype=np.float32)
        self._hist = np.empty(0, dtype=np.float32)
        self._hist_start = 0
        self._stream_pos = 0
        self._peaks.clear()
        self._floor = FLOOR_MIN
        self._candidate = None
        self._last_candidate_abs = -(10**18)
        self.level = 0.0
        self.level_db = 0.0
        self.last_features = None
        self.accepted_count = 0
        self.rejected_count = 0

    # -- internals ------------------------------------------------------------

    def _threshold_norm(self) -> float:
        return float(np.clip(self.profile.rise_db / max(self.profile.rise_db + 8.0, 12.0), 0.0, 1.0))

    def _process_hop(self, block: np.ndarray) -> SnapEvent | None:
        hop_start = self._stream_pos
        self._stream_pos += self._hop

        # Keep a rolling history that always covers the verification window.
        self._hist = np.concatenate((self._hist, block))
        block_peak = float(np.max(np.abs(block))) if block.size else 0.0

        event: SnapEvent | None = None

        if self._candidate is not None:
            if self._stream_pos >= self._candidate["trig_abs"] + self._verify:
                event = self._finish_candidate()
        else:
            profile = self.profile
            threshold = max(
                self._floor * (10.0 ** (profile.rise_db / 20.0)), profile.min_peak
            )
            calibrated = self._stream_pos >= self._calibration
            has_floor = len(self._peaks) >= MIN_FLOOR_SAMPLES
            cooled = (hop_start - self._last_candidate_abs) >= self._refractory
            if calibrated and has_floor and cooled and block_peak >= threshold:
                trig_abs = hop_start + int(np.argmax(np.abs(block)))
                self._candidate = {
                    "trig_abs": trig_abs,
                    "floor": self._floor,
                    "threshold": threshold,
                }
                self._last_candidate_abs = trig_abs

        # Adaptive noise floor: 30th percentile of 5 ms block peaks over 1 second.
        self._peaks.append(block_peak)
        if self._peaks:
            floor = float(np.percentile(self._peaks, FLOOR_PERCENTILE))
            self._floor = max(floor, FLOOR_MIN)

        # Meter: instantaneous loudness above the floor, with smooth peak-hold.
        denom = max(self._floor, FLOOR_MIN)
        instant_db = float(20.0 * math.log10(max(block_peak, 1e-7) / denom))
        self.level_db = instant_db
        span = max(self.profile.rise_db + 8.0, 12.0)
        instant_level = float(np.clip(instant_db / span, 0.0, 1.0))
        self.level = max(instant_level, self.level * 0.90)
        self.threshold_norm = self._threshold_norm()

        # Trim old samples.
        if self._hist.size > self._max_hist:
            drop = self._hist.size - self._max_hist
            self._hist = self._hist[drop:]
            self._hist_start += drop

        return event

    def _finish_candidate(self) -> SnapEvent | None:
        cand = self._candidate
        self._candidate = None
        if cand is None:
            return None

        sr = self.sample_rate
        trig_abs = int(cand["trig_abs"])
        seg_start = trig_abs - self._pre
        seg_end = trig_abs + self._post
        i0 = seg_start - self._hist_start
        i1 = seg_end - self._hist_start
        if i0 < 0 or i1 > self._hist.size:
            # Should not happen with normal streaming, but never crash on audio.
            log.debug("Snap verification window outside history (i0=%s, i1=%s)", i0, i1)
            return None

        segment = np.ascontiguousarray(self._hist[i0:i1])
        base = self._pre
        search0 = max(0, base - _ms(sr, 2))
        search1 = min(segment.size, base + _ms(sr, 8))
        if search1 <= search0:
            return None
        p = search0 + int(np.argmax(np.abs(segment[search0:search1])))

        features = extract_features(
            segment,
            p,
            sr,
            noise_floor=float(cand["floor"]),
            threshold=float(cand["threshold"]),
            time_s=trig_abs / float(sr),
        )
        self.last_features = features

        if passes_profile(features, self.profile):
            self.accepted_count += 1
            return SnapEvent(time_s=features.time_s, peak=features.peak, features=features)

        self.rejected_count += 1
        return None


# ---------------------------------------------------------------------------
# Single vs. double snap handling
# ---------------------------------------------------------------------------


class SnapGate:
    """Turns raw confirmed snaps into toggle decisions.

    In single-snap mode every snap toggles.  In double-snap mode the user has
    to snap twice within ``max_gap`` seconds, which dramatically reduces
    accidental toggles from claps or keyboard noise.
    """

    def __init__(
        self,
        double_snap: bool = False,
        min_gap: float = 0.12,
        max_gap: float = 1.25,
    ) -> None:
        self.double_snap = bool(double_snap)
        self.min_gap = float(min_gap)
        self.max_gap = float(max_gap)
        self._pending_time: float | None = None

    @property
    def pending(self) -> bool:
        return self._pending_time is not None

    @property
    def pending_for(self) -> float | None:
        if self._pending_time is None:
            return None
        return self._pending_time

    def reset(self) -> None:
        self._pending_time = None

    def expire(self, now: float) -> bool:
        """Forget a stale first snap. Returns True when something expired."""

        if self._pending_time is not None and (now - self._pending_time) > self.max_gap:
            self._pending_time = None
            return True
        return False

    def on_snap(self, now: float) -> tuple[bool, str]:
        """Register a snap at ``now``.

        Returns ``(should_toggle, status)`` where status is one of:
        ``"toggle"`` (single mode), ``"first"`` (first of a double), or
        ``"double"`` (second snap -> toggle).
        """

        if not self.double_snap:
            return True, "toggle"

        if self._pending_time is None:
            self._pending_time = float(now)
            return False, "first"

        elapsed = float(now) - self._pending_time
        if elapsed < self.min_gap:
            # Too quick to be a deliberate second snap; treat it as the new first.
            self._pending_time = float(now)
            return False, "first"
        if elapsed <= self.max_gap:
            self._pending_time = None
            return True, "double"

        # First snap expired without a partner; this one becomes the new first.
        self._pending_time = float(now)
        return False, "first"


# ---------------------------------------------------------------------------
# Microphone listener thread
# ---------------------------------------------------------------------------


def _device_name(device) -> str:
    try:
        import sounddevice as sd

        if device is None:
            info = sd.query_devices(kind="input")
        elif isinstance(device, int):
            info = sd.query_devices(device)
        else:
            info = sd.query_devices(device)
        return str(info.get("name", device))
    except Exception:  # pragma: no cover - cosmetic only
        return str(device) if device is not None else "default microphone"


class AudioListener:
    """Background thread that reads the microphone and emits snap events."""

    def __init__(
        self,
        device: int | str | None = None,
        sensitivity: str = "medium",
        sample_rate: int | None = None,
        queue_size: int = 64,
        block_seconds: float = HOP_SECONDS,
    ) -> None:
        self._device = device
        self._sensitivity = get_profile(sensitivity).name
        self._requested_rate = sample_rate
        self._block_seconds = float(block_seconds)
        self._queue_size = int(queue_size)

        self.events: "queue.Queue[SnapEvent]" = queue.Queue(maxsize=self._queue_size)
        self.detector: SnapDetector | None = None
        self.sample_rate: int | None = None
        self.device_name: str = "microphone"
        self.error: str | None = None
        self.overflow_count = 0

        self._stop = threading.Event()
        self._ready = threading.Event()
        self._thread: threading.Thread | None = None
        self._stream = None

    # -- lifecycle ------------------------------------------------------------

    def start(self, timeout: float = 5.0) -> bool:
        """Open the microphone and start listening. Returns True on success."""

        if self._thread is not None and self._thread.is_alive():
            return self.error is None
        self._stop.clear()
        self._ready.clear()
        self.error = None
        self._thread = threading.Thread(
            target=self._run, name="snapvanish-audio", daemon=True
        )
        self._thread.start()
        if not self._ready.wait(timeout):
            self.error = "Timed out while opening the microphone."
            self.stop()
            return False
        return self.error is None

    def stop(self, timeout: float = 1.5) -> None:
        self._stop.set()
        stream = self._stream
        if stream is not None:
            try:
                stream.abort()
            except Exception:
                pass
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)
        self._thread = None
        self._stream = None

    # -- controls / telemetry -------------------------------------------------

    def set_sensitivity(self, sensitivity: str) -> SnapProfile:
        profile = get_profile(sensitivity)
        self._sensitivity = profile.name
        if self.detector is not None:
            self.detector.set_sensitivity(profile.name)
        return profile

    @property
    def level(self) -> float:
        return self.detector.level if self.detector is not None else 0.0

    @property
    def threshold_norm(self) -> float:
        if self.detector is not None:
            return self.detector.threshold_norm
        return float(
            np.clip(
                get_profile(self._sensitivity).rise_db
                / max(get_profile(self._sensitivity).rise_db + 8.0, 12.0),
                0.0,
                1.0,
            )
        )

    @property
    def alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def drain_events(self, limit: int = 16) -> list[SnapEvent]:
        out: list[SnapEvent] = []
        for _ in range(limit):
            try:
                out.append(self.events.get_nowait())
            except queue.Empty:
                break
        return out

    # -- thread body ----------------------------------------------------------

    def _open_stream(self):
        import sounddevice as sd

        rates = (
            [int(self._requested_rate)]
            if self._requested_rate
            else [48000, 44100, 32000, 22050, 16000]
        )
        last_error: Exception | None = None
        for rate in rates:
            stream = None
            try:
                stream = sd.InputStream(
                    samplerate=rate,
                    blocksize=max(1, int(round(rate * self._block_seconds))),
                    device=self._device,
                    channels=1,
                    dtype="float32",
                )
                stream.start()
                self.sample_rate = int(rate)
                return stream
            except Exception as exc:  # PortAudioError and friends
                last_error = exc
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass
        raise RuntimeError(str(last_error) if last_error else "No usable sample rate.")

    def _run(self) -> None:  # pragma: no cover - needs real audio hardware
        try:
            stream = self._open_stream()
        except Exception as exc:
            self.error = f"Could not open the microphone: {exc}"
            self._ready.set()
            return

        self._stream = stream
        self.device_name = _device_name(self._device)
        self.detector = SnapDetector(self.sample_rate or 48000, self._sensitivity)
        block = max(1, int(round((self.sample_rate or 48000) * self._block_seconds)))
        self._ready.set()

        try:
            while not self._stop.is_set():
                data, overflowed = stream.read(block)
                if overflowed:
                    self.overflow_count += 1
                events = self.detector.process(data[:, 0])
                for event in events:
                    try:
                        self.events.put_nowait(event)
                    except queue.Full:
                        pass
        except Exception as exc:
            if not self._stop.is_set():
                self.error = f"Microphone stopped: {exc}"
        finally:
            try:
                stream.stop()
            except Exception:
                pass
            try:
                stream.close()
            except Exception:
                pass
            self._stream = None


def list_audio_devices() -> list[tuple[int, str, int, float]]:
    """Return ``(index, name, max_input_channels, default_samplerate)`` rows."""

    import sounddevice as sd

    rows: list[tuple[int, str, int, float]] = []
    for idx, dev in enumerate(sd.query_devices()):
        if int(dev.get("max_input_channels", 0)) > 0:
            rows.append(
                (
                    idx,
                    str(dev.get("name", "")),
                    int(dev.get("max_input_channels", 0)),
                    float(dev.get("default_samplerate", 0.0)),
                )
            )
    return rows
