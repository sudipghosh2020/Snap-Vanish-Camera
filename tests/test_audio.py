"""Tests for finger-snap detection and the double-snap gate."""

from __future__ import annotations

import numpy as np
import pytest
from conftest import feed, make_clap, make_scene, make_snap, make_speech_like

from snapvanish.audio import (
    SENSITIVITY_ORDER,
    SENSITIVITY_PROFILES,
    SnapDetector,
    SnapFeatures,
    SnapGate,
    extract_features,
    get_profile,
    passes_profile,
)


class TestProfiles:
    def test_three_profiles_exist(self):
        assert SENSITIVITY_ORDER == ("low", "medium", "high")
        assert set(SENSITIVITY_PROFILES) == set(SENSITIVITY_ORDER)

    def test_low_is_strict_and_high_is_permissive(self):
        low, med, high = (SENSITIVITY_PROFILES[k] for k in SENSITIVITY_ORDER)
        assert low.min_peak > med.min_peak > high.min_peak
        assert low.rise_db > med.rise_db > high.rise_db
        assert low.min_hf_ratio > med.min_hf_ratio > high.min_hf_ratio
        assert low.min_centroid_hz > med.min_centroid_hz > high.min_centroid_hz

    def test_get_profile_is_case_insensitive(self):
        assert get_profile(" HIGH ").name == "high"

    def test_get_profile_rejects_unknown(self):
        with pytest.raises(ValueError, match="Unknown sensitivity"):
            get_profile("turbo")

    def test_detector_rejects_low_sample_rate(self):
        with pytest.raises(ValueError, match="16000"):
            SnapDetector(8000, "medium")

    def test_detector_can_change_sensitivity_live(self):
        det = SnapDetector(48000, "medium")
        profile = det.set_sensitivity("low")
        assert profile.name == "low"
        assert det.profile.name == "low"


class TestFeatureExtraction:
    def test_feature_vector_for_known_signal(self):
        sr = 48000
        snap = make_snap(sr, amplitude=0.5)
        seg = np.concatenate(
            [
                np.zeros(int(sr * 0.008), dtype=np.float32),
                snap,
                np.zeros(int(sr * 0.060), dtype=np.float32),
            ]
        )
        base = int(sr * 0.008)
        # Search around the trigger like the detector does.
        feats = extract_features(seg, base, sr, noise_floor=0.0005, threshold=0.018, time_s=1.25)
        assert isinstance(feats, SnapFeatures)
        assert feats.time_s == 1.25
        assert feats.peak == pytest.approx(0.5, abs=0.02)
        assert feats.rise_db > 50.0
        assert feats.hf_ratio > 0.85
        assert 4000.0 < feats.centroid_hz < 7000.0
        assert 3.0 <= feats.active_ms <= 15.0
        assert feats.above_ms <= 20.0
        assert feats.tail_db < -20.0
        assert feats.pre_ratio < 0.05
        assert passes_profile(feats, get_profile("medium"))

    def test_empty_segment_rejected(self):
        with pytest.raises(ValueError):
            extract_features(np.zeros(0, dtype=np.float32), 0, 48000)


class TestSnapDetector:
    def test_detects_single_clean_snap(self):
        sr = 48000
        audio = make_scene([(0.60, make_snap(sr))], sr=sr)
        det = SnapDetector(sr, "medium")
        events = feed(det, audio, sr)
        assert len(events) == 1
        assert det.accepted_count == 1
        assert det.rejected_count == 0
        event = events[0]
        assert event.time_s == pytest.approx(0.60, abs=0.02)
        assert 0.5 < event.peak <= 0.75
        assert event.features.centroid_hz > 3000.0

    @pytest.mark.parametrize("sr", [16000, 44100, 48000])
    def test_detects_at_different_sample_rates(self, sr):
        audio = make_scene([(0.60, make_snap(sr))], sr=sr)
        det = SnapDetector(sr, "medium")
        events = feed(det, audio, sr)
        assert len(events) == 1
        assert events[0].time_s == pytest.approx(0.60, abs=0.03)
        assert 0.4 < events[0].features.hf_ratio <= 1.0
        assert 3.0 <= events[0].features.active_ms <= 12.0

    def test_features_are_consistent_across_sample_rates(self):
        results = {}
        for sr in (16000, 48000):
            det = SnapDetector(sr, "medium")
            feed(det, make_scene([(0.60, make_snap(sr))], sr=sr), sr)
            results[sr] = det.last_features
        f16, f48 = results[16000], results[48000]
        assert f16 is not None and f48 is not None
        assert abs(f16.centroid_hz - f48.centroid_hz) / f48.centroid_hz < 0.12
        assert abs(f16.active_ms - f48.active_ms) <= 2.0
        assert abs(f16.hf_ratio - f48.hf_ratio) < 0.08

    def test_handles_arbitrary_block_sizes(self):
        sr = 44100
        audio = make_scene([(0.60, make_snap(sr))], sr=sr)
        det = SnapDetector(sr, "medium")
        events = []
        rng = np.random.default_rng(4)
        pos = 0
        while pos < len(audio):
            size = int(rng.integers(1, 900))
            events.extend(det.process(audio[pos : pos + size]))
            pos += size
        assert len(events) == 1
        assert events[0].time_s == pytest.approx(0.60, abs=0.02)

    def test_quiet_room_produces_no_events(self):
        sr = 48000
        det = SnapDetector(sr, "high")
        events = feed(det, make_scene([], sr=sr), sr)
        assert events == []
        assert det.accepted_count == 0
        assert det.rejected_count == 0

    def test_snap_during_calibration_is_ignored(self):
        sr = 48000
        audio = make_scene([(0.10, make_snap(sr))], sr=sr, total_seconds=1.0)
        det = SnapDetector(sr, "medium")
        events = feed(det, audio, sr)
        assert events == []

    def test_multiple_snaps_are_all_reported(self):
        sr = 48000
        audio = make_scene(
            [(0.55, make_snap(sr)), (1.05, make_snap(sr)), (1.75, make_snap(sr))],
            sr=sr,
            total_seconds=2.4,
        )
        det = SnapDetector(sr, "medium")
        events = feed(det, audio, sr)
        assert len(events) == 3
        times = [e.time_s for e in events]
        assert times == pytest.approx([0.55, 1.05, 1.75], abs=0.02)

    def test_refractory_blocks_immediate_retrigger(self):
        sr = 48000
        # Two identical clicks 90 ms apart: the second falls inside the
        # refractory window and must not produce a second event.
        audio = make_scene(
            [(0.60, make_snap(sr)), (0.69, make_snap(sr))], sr=sr, total_seconds=1.2
        )
        det = SnapDetector(sr, "medium", refractory_seconds=0.32)
        events = feed(det, audio, sr)
        assert len(events) == 1
        assert events[0].time_s == pytest.approx(0.60, abs=0.02)

    def test_two_snaps_after_refractory_are_reported(self):
        sr = 48000
        audio = make_scene([(0.60, make_snap(sr)), (1.05, make_snap(sr))], sr=sr, total_seconds=1.6)
        det = SnapDetector(sr, "medium")
        events = feed(det, audio, sr)
        assert len(events) == 2

    @pytest.mark.parametrize("sensitivity", SENSITIVITY_ORDER)
    def test_clap_is_rejected(self, sensitivity):
        sr = 48000
        audio = make_scene([(0.60, make_clap(sr))], sr=sr)
        det = SnapDetector(sr, sensitivity)
        events = feed(det, audio, sr)
        assert events == []
        assert det.accepted_count == 0

    @pytest.mark.parametrize("sensitivity", SENSITIVITY_ORDER)
    def test_speech_is_rejected(self, sensitivity):
        sr = 48000
        audio = make_scene([(0.60, make_speech_like(sr))], sr=sr)
        det = SnapDetector(sr, sensitivity)
        events = feed(det, audio, sr)
        assert events == []

    def test_snap_between_speech_is_still_found(self):
        sr = 48000
        audio = make_scene(
            [(0.45, make_speech_like(sr, 0.2)), (0.95, make_snap(sr)), (1.30, make_speech_like(sr, 0.2))],
            sr=sr,
            total_seconds=2.0,
        )
        det = SnapDetector(sr, "medium")
        events = feed(det, audio, sr)
        assert len(events) == 1
        assert events[0].time_s == pytest.approx(0.95, abs=0.03)

    def test_soft_snap_needs_higher_sensitivity(self):
        sr = 48000
        audio = make_scene([(0.60, make_snap(sr, amplitude=0.03))], sr=sr)
        low = SnapDetector(sr, "low")
        medium = SnapDetector(sr, "medium")
        high = SnapDetector(sr, "high")
        assert feed(low, audio, sr) == []
        assert len(feed(medium, audio, sr)) == 1
        assert len(feed(high, audio, sr)) == 1

    def test_noisy_room_raises_floor(self):
        sr = 48000
        rng = np.random.default_rng(2)
        noisy = rng.normal(0.0, 0.02, sr).astype(np.float32)
        det = SnapDetector(sr, "medium")
        feed(det, noisy, sr)
        assert det.noise_floor > 0.01
        # A quiet snap at 0.03 peak does not stand out far enough above that floor.
        audio = make_scene([(0.60, make_snap(sr, amplitude=0.03))], sr=sr, floor=0.02)
        assert feed(SnapDetector(sr, "medium"), audio, sr) == []
        # A loud snap still cuts through 20x amplitude noise.
        loud = make_scene([(0.60, make_snap(sr, amplitude=0.7))], sr=sr, floor=0.02)
        assert len(feed(SnapDetector(sr, "medium"), loud, sr)) == 1

    def test_process_empty_input_is_harmless(self):
        det = SnapDetector(48000, "medium")
        assert det.process([]) == []
        assert det.process(np.zeros(0, dtype=np.float32)) == []

    def test_reset_clears_state(self):
        sr = 48000
        det = SnapDetector(sr, "medium")
        feed(det, make_scene([(0.60, make_snap(sr))], sr=sr), sr)
        assert det.accepted_count == 1
        det.reset()
        assert det.accepted_count == 0
        assert det.last_features is None
        assert not det.pending
        det.process(np.zeros(int(sr * 0.02), dtype=np.float32))
        assert det.noise_floor >= 0.0005

    def test_level_meter_reacts_to_snap(self):
        sr = 48000
        det = SnapDetector(sr, "medium")
        silent = np.zeros(int(sr * 0.6), dtype=np.float32)
        feed(det, silent, sr)
        quiet_level = det.level
        feed(det, make_scene([(0.0, make_snap(sr))], sr=sr, total_seconds=0.016), sr)
        assert det.level > quiet_level
        assert 0.0 < det.threshold_norm < 1.0


class TestSnapGate:
    def test_single_mode_toggles_every_snap(self):
        gate = SnapGate(double_snap=False)
        assert gate.on_snap(1.0) == (True, "toggle")
        assert gate.on_snap(1.3) == (True, "toggle")

    def test_double_mode_requires_two_snaps(self):
        gate = SnapGate(double_snap=True, min_gap=0.12, max_gap=1.25)
        assert gate.on_snap(1.00) == (False, "first")
        assert gate.pending
        assert gate.on_snap(1.40) == (True, "double")
        assert not gate.pending

    def test_double_mode_then_toggles_back_after_next_pair(self):
        gate = SnapGate(double_snap=True)
        gate.on_snap(1.0)
        assert gate.on_snap(1.3)[0] is True
        assert gate.on_snap(2.0) == (False, "first")
        assert gate.on_snap(2.3) == (True, "double")

    def test_double_mode_expires_stale_first_snap(self):
        gate = SnapGate(double_snap=True, max_gap=1.0)
        gate.on_snap(1.0)
        assert gate.expire(1.5) is False
        assert gate.expire(2.1) is True
        assert not gate.pending
        assert gate.expire(2.2) is False
        # A late second snap simply becomes the new first snap.
        assert gate.on_snap(3.0) == (False, "first")

    def test_too_fast_second_snap_replaces_first(self):
        gate = SnapGate(double_snap=True, min_gap=0.12, max_gap=1.0)
        gate.on_snap(1.00)
        assert gate.on_snap(1.05) == (False, "first")
        # The window restarts from the newer snap.
        assert gate.on_snap(1.20) == (True, "double")

    def test_explicit_reset(self):
        gate = SnapGate(double_snap=True)
        gate.on_snap(1.0)
        gate.reset()
        assert not gate.pending
