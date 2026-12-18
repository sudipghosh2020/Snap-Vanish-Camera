"""Tests for the vanish renderer (compositing, dissolve, particles)."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from snapvanish.renderer import VanishRenderer, make_dissolve_noise

W, H = 320, 180


def make_frame(h: int = H, w: int = W) -> np.ndarray:
    """Mid-gray 'room' frame (BGR)."""

    return np.full((h, w, 3), 60, dtype=np.uint8)


def make_background(h: int = H, w: int = W) -> np.ndarray:
    """Lighter gray 'empty room' background (BGR)."""

    return np.full((h, w, 3), 150, dtype=np.uint8)


def make_alpha(h: int = H, w: int = W, y0: int = 30, y1: int = 150, x0: int = 90, x1: int = 230) -> np.ndarray:
    alpha = np.zeros((h, w), dtype=np.float32)
    alpha[y0:y1, x0:x1] = 1.0
    return alpha


class TestSmoothstepAndNoise:
    def test_noise_shape_range_and_caching(self):
        n1 = make_dissolve_noise(160, 90, seed=7)
        n2 = make_dissolve_noise(160, 90, seed=7)
        n3 = make_dissolve_noise(160, 90, seed=8)
        assert n1.shape == (90, 160)
        assert n1.dtype == np.float32
        assert 0.0 <= float(n1.min()) and float(n1.max()) <= 1.0
        assert np.array_equal(n1, n2)
        assert not np.array_equal(n1, n3)
        # Spread across the full range so the dissolve has no dead zones.
        assert float(np.percentile(n1, 5)) < 0.25
        assert float(np.percentile(n1, 95)) > 0.75
        assert not n1.flags.writeable


class TestRendererStates:
    def test_visible_frame_passes_through_untouched(self):
        r = VanishRenderer(W, H)
        frame, alpha, bg = make_frame(), make_alpha(), make_background()
        out = r.render(frame, alpha, bg, now=0.0)
        assert np.array_equal(out, frame)
        assert r.state == "VISIBLE"
        assert not r.is_transitioning
        assert not r.is_vanished

    def test_full_dissolve_progress_is_reported(self):
        r = VanishRenderer(W, H, transition=0.42)
        r.advance(0.0)
        r.toggle()
        r.advance(0.1)  # +0.238
        assert r.state == "VANISHING"
        assert r.is_transitioning
        r.advance(0.2)
        assert 0.45 < r.progress < 0.55
        r.advance(0.3)
        r.advance(0.4)
        r.advance(0.5)
        assert r.progress == 1.0
        assert r.state == "VANISHED"
        assert r.is_vanished

    def test_toggle_back_reappears(self):
        r = VanishRenderer(W, H, transition=0.2)
        r.advance(0.0)
        r.toggle()
        for i in range(1, 4):
            r.advance(i * 0.08)
        assert r.progress == 1.0
        assert r.toggle() is False
        r.advance(0.32)
        assert r.state == "REAPPEARING"
        r.advance(0.40)
        r.advance(0.48)
        r.advance(0.56)
        assert r.progress == 0.0
        assert r.state == "VISIBLE"

    def test_zero_transition_switches_immediately(self):
        r = VanishRenderer(W, H, transition=0.0)
        assert r.toggle() is True
        assert r.progress == 1.0 and r.target == 1.0
        assert r.state == "VANISHED"
        assert r.toggle() is False
        assert r.progress == 0.0

    def test_start_vanished(self):
        r = VanishRenderer(W, H, start_vanished=True)
        assert r.progress == 1.0
        assert r.state == "VANISHED"

    def test_advance_clamps_huge_time_jumps(self):
        r = VanishRenderer(W, H, transition=0.4)
        r.advance(10.0)
        r.toggle()
        r.advance(10.0 + 5.0)  # simulate a stall: at most 0.1 s is consumed
        assert r.progress == pytest.approx(0.25, abs=1e-3)

    def test_reset(self):
        r = VanishRenderer(W, H)
        r.advance(0.0)
        r.toggle()
        r.advance(0.1)
        r.set_vanished(True, immediate=True)
        r.reset(visible=True)
        assert r.progress == 0.0 and r.target == 0.0
        assert r.particle_count == 0
        assert r.state == "VISIBLE"

    def test_set_vanished_immediate_clears_particles(self):
        r = VanishRenderer(W, H)
        r.advance(0.0)
        r.toggle()
        r.render(make_frame(), make_alpha(), make_background(), now=0.1)
        assert r.particle_count > 0
        r.set_vanished(False, immediate=True)
        assert r.particle_count == 0
        assert r.progress == 0.0


class TestCompositing:
    def test_vanished_person_is_replaced_by_background(self):
        r = VanishRenderer(W, H, start_vanished=True)
        frame, alpha, bg = make_frame(), make_alpha(), make_background()
        out = r.render(frame, alpha, bg)
        assert out.shape == frame.shape and out.dtype == np.uint8
        # Inside the person matte -> background.
        assert np.all(out[30:150, 90:230] == 150)
        # Outside the matte -> original camera pixels.
        assert np.all(out[:25, :] == 60)
        assert np.all(out[:, :80] == 60)
        assert np.all(out[:, 240:] == 60)

    def test_soft_matte_blends_proportionally(self):
        r = VanishRenderer(W, H, start_vanished=True)
        frame, bg = make_frame(), make_background()
        alpha = np.full((H, W), 0.5, dtype=np.float32)
        out = r.render(frame, alpha, bg)
        expected = int(round(60 * 0.5 + 150 * 0.5))
        assert np.all(np.abs(out.astype(int) - expected) <= 1)

    def test_empty_room_matte_leaves_frame_untouched(self):
        r = VanishRenderer(W, H, start_vanished=True)
        frame, bg = make_frame(), make_background()
        out = r.render(frame, np.zeros((H, W), dtype=np.float32), bg)
        assert np.array_equal(out, frame)
        assert r.particle_count == 0

    def test_render_does_not_mutate_inputs(self):
        r = VanishRenderer(W, H, start_vanished=True)
        frame, alpha, bg = make_frame(), make_alpha(), make_background()
        frame_copy, alpha_copy, bg_copy = frame.copy(), alpha.copy(), bg.copy()
        out = r.render(frame, alpha, bg)
        assert out is not frame
        assert np.array_equal(frame, frame_copy)
        assert np.array_equal(alpha, alpha_copy)
        assert np.array_equal(bg, bg_copy)

    def test_mismatched_mask_and_background_sizes(self):
        r = VanishRenderer(W, H, start_vanished=True)
        frame = make_frame()
        small_alpha = np.ones((H // 2, W // 2), dtype=np.float32)
        small_bg = np.full((H // 2, W // 2, 3), 150, dtype=np.uint8)
        out = r.render(frame, small_alpha, small_bg)
        assert out.shape == frame.shape
        assert np.all(out == 150)


class TestDissolve:
    def _mid_dissolve(self):
        r = VanishRenderer(W, H, transition=0.4)
        frame, alpha, bg = make_frame(), make_alpha(), make_background()
        r.render(frame, alpha, bg, now=0.0)
        r.toggle()
        out = r.render(frame, alpha, bg, now=0.1)
        return r, frame, alpha, bg, out

    def test_mid_transition_mixes_person_background_and_glow(self):
        r, frame, alpha, bg, out = self._mid_dissolve()
        assert r.progress == pytest.approx(0.25, abs=1e-3)
        region = out[40:140, 100:220].astype(np.int16)
        # Some person pixels are still visible (near original gray 60)...
        assert np.count_nonzero(np.abs(region - 60).max(axis=-1) < 12) > 200
        # ...some have already dissolved into background gray 150...
        near_bg = np.abs(region - 150).max(axis=-1) < 12
        # ...and the dissolving edge glows warm gold (R noticeably above B).
        warm = (region[..., 2] - region[..., 0]) > 18
        assert np.count_nonzero(near_bg) > 200
        assert np.count_nonzero(warm) > 30
        # Corners far outside the person stay untouched.
        assert np.all(out[:10, :10] == 60)

    def test_particles_are_emitted_during_transition(self):
        r, frame, alpha, bg, out = self._mid_dissolve()
        assert r.particle_count > 0
        # Dust survives after the person is fully gone, then fades away.
        for i in range(2, 5):
            out = r.render(frame, alpha, bg, now=0.1 * i)
        assert r.state == "VANISHED"
        steps = 0
        while r.particle_count > 0 and steps < 40:
            steps += 1
            out = r.render(frame, alpha, bg, now=0.4 + 0.1 * steps)
        assert r.particle_count == 0
        assert steps < 40
        # Once the dust is gone the frame is a clean background composite.
        assert np.array_equal(out, VanishRenderer(W, H, start_vanished=True).render(frame, alpha, bg))

    def test_particles_are_drawn_as_warm_dust(self):
        r, frame, alpha, bg, out = self._mid_dissolve()
        for i in range(2, 5):
            out = r.render(frame, alpha, bg, now=0.1 * i)
        warm = (out[..., 2].astype(np.int16) - out[..., 0].astype(np.int16)) > 20
        assert np.count_nonzero(warm) > 10

    def test_no_particles_when_no_person(self):
        r = VanishRenderer(W, H, transition=0.4)
        frame, bg = make_frame(), make_background()
        alpha = np.zeros((H, W), dtype=np.float32)
        r.render(frame, alpha, bg, now=0.0)
        r.toggle()
        r.render(frame, alpha, bg, now=0.1)
        r.render(frame, alpha, bg, now=0.2)
        assert r.particle_count == 0

    def test_complete_dissolve_covers_whole_person(self):
        r = VanishRenderer(W, H, transition=0.4)
        frame, alpha, bg = make_frame(), make_alpha(), make_background()
        r.render(frame, alpha, bg, now=0.0)
        r.toggle()
        for i in range(1, 15):
            out = r.render(frame, alpha, bg, now=0.1 * i)
            if r.progress >= 1.0 and r.particle_count == 0:
                break
        assert r.state == "VANISHED"
        assert np.all(out[30:150, 90:230] == 150)

    def test_render_without_time_does_not_advance(self):
        r = VanishRenderer(W, H, transition=0.4)
        r.toggle()
        out = r.render(make_frame(), make_alpha(), make_background())
        assert r.progress == 0.0
        assert r.state == "VANISHING"
        assert out.shape == (H, W, 3)
        assert out.dtype == np.uint8


class TestFullFrameBackdrops:
    """Backdrop scenes replace the whole picture, including the live room."""

    def test_vanished_backdrop_covers_the_whole_frame(self):
        r = VanishRenderer(W, H, start_vanished=True)
        frame, alpha, bg = make_frame(), make_alpha(), make_background()
        out = r.render(frame, alpha, bg, full_frame=True)
        # No camera pixels survive anywhere, even far outside the matte.
        assert np.all(out == 150)

    def test_visible_backdrop_frame_is_untouched(self):
        r = VanishRenderer(W, H, transition=0.4)
        frame, alpha, bg = make_frame(), make_alpha(), make_background()
        out = r.render(frame, alpha, bg, now=0.0, full_frame=True)
        assert np.array_equal(out, frame)

    def test_room_dissolves_into_backdrop_during_transition(self):
        r = VanishRenderer(W, H, transition=0.4)
        frame, alpha, bg = make_frame(), make_alpha(), make_background()
        r.render(frame, alpha, bg, now=0.0, full_frame=True)
        r.toggle()
        out_mid = r.render(frame, alpha, bg, now=0.2, full_frame=True)  # p = 0.5
        # The room away from the person is already partly backdrop...
        room = out_mid[:25, :].astype(int)
        assert 62.0 < float(room.mean()) < 148.0
        assert np.any(room > 100, axis=-1).any()
        assert np.any(room < 75, axis=-1).any()
        # ...while a partial matte only patched the person's pixels.
        patched = r.render(
            make_frame(), make_alpha(), make_background(), now=0.2, full_frame=False
        )
        assert np.all(patched[:20, :20] == 60)
        out_end = out_mid
        for i in range(3, 40):
            out_end = r.render(frame, alpha, bg, now=0.1 * i, full_frame=True)
            if r.state == "VANISHED" and r.particle_count == 0:
                break
        assert r.state == "VANISHED"
        assert r.particle_count == 0
        assert np.all(out_end == 150)

    def test_person_dissolves_before_the_room(self):
        r = VanishRenderer(W, H, transition=0.4)
        frame, alpha, bg = make_frame(), make_alpha(), make_background()
        r.render(frame, alpha, bg, now=0.0, full_frame=True)
        r.toggle()
        out = r.render(frame, alpha, bg, now=0.2, full_frame=True)  # p = 0.5
        # More of the person's area has turned into backdrop than the room's.
        person_px = out[30:150, 90:230].astype(np.int16)
        room_px = out[0:25, :].astype(np.int16)
        person_removed = np.abs(person_px - 150).max(axis=-1) < 25
        room_removed = np.abs(room_px - 150).max(axis=-1) < 25
        assert person_removed.mean() > room_removed.mean() + 0.1
        # The person is not yet completely gone at the halfway point.
        assert person_removed.mean() < 0.95

    def test_backdrop_dissolve_still_emits_dust_from_the_person(self):
        r = VanishRenderer(W, H, transition=0.4)
        frame, alpha, bg = make_frame(), make_alpha(), make_background()
        r.render(frame, alpha, bg, now=0.0, full_frame=True)
        r.toggle()
        r.render(frame, alpha, bg, now=0.1, full_frame=True)
        assert r.particle_count > 0

    def test_backdrop_with_empty_room_matte_has_no_dust(self):
        r = VanishRenderer(W, H, transition=0.4)
        frame, bg = make_frame(), make_background()
        alpha = np.zeros((H, W), dtype=np.float32)
        r.render(frame, alpha, bg, now=0.0, full_frame=True)
        r.toggle()
        r.render(frame, alpha, bg, now=0.1, full_frame=True)
        r.render(frame, alpha, bg, now=0.2, full_frame=True)
        assert r.particle_count == 0
