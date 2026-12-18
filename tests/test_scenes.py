"""Tests for scenes (clean plate, colour matching, built-in backdrops)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from snapvanish.backdrops import BACKDROP_NAMES, make_backdrop, save_backdrops
from snapvanish.config import SUPPORTED_SCENES
from snapvanish.scenes import CLEANPLATE_FALLBACK, SceneManager

W, H = 320, 180


def solid_frame(bgr: tuple[int, int, int] = (90, 100, 110)) -> np.ndarray:
    return np.full((H, W, 3), bgr, dtype=np.uint8)


def person_alpha() -> np.ndarray:
    a = np.zeros((H, W), dtype=np.float32)
    a[30:150, 110:220] = 1.0
    return a


class TestBackdrops:
    @pytest.mark.parametrize("name", BACKDROP_NAMES)
    def test_backdrop_is_bgr_uint8_of_requested_size(self, name):
        img = make_backdrop(name, W, H)
        assert img.shape == (H, W, 3)
        assert img.dtype == np.uint8
        assert not img.flags.writeable
        # Not a flat fill: a real picture with tonal range.
        assert int(img.max()) - int(img.min()) > 80
        assert float(img.std()) > 8.0

    def test_backdrop_is_cached_and_deterministic(self):
        a = make_backdrop("sunset", W, H)
        b = make_backdrop("sunset", W, H)
        assert a is b
        make_backdrop.cache_clear()
        c = make_backdrop("sunset", W, H)
        assert c is not a
        assert np.array_equal(a, c)
        # Non-standard sizes work too.
        assert make_backdrop("sunset", 161, 91).shape == (91, 161, 3)

    def test_unknown_backdrop_raises(self):
        with pytest.raises(ValueError, match="Unknown backdrop"):
            make_backdrop("vaporwave", W, H)

    def test_save_backdrops_writes_images(self, tmp_path):
        paths = save_backdrops(tmp_path / "assets", W, H)
        assert len(paths) == len(BACKDROP_NAMES)
        for path in paths:
            assert Path(path).is_file()
            img = cv2.imread(str(path))
            assert img is not None and img.shape == (H, W, 3)


class TestCleanPlate:
    def test_missing_clean_plate_falls_back_to_midnight(self, temp_data_dir):
        scenes = SceneManager(temp_data_dir, mode="cleanplate")
        assert not scenes.has_clean_plate
        frame = solid_frame()
        bg, note = scenes.background_for(frame, person_alpha())
        assert note == "cleanplate_missing"
        assert scenes.scene_label() == "Midnight (fallback)"
        fallback = make_backdrop(CLEANPLATE_FALLBACK, W, H)
        assert np.array_equal(bg, fallback)

    def test_save_clean_plate_persists_and_reloads(self, temp_data_dir):
        scenes = SceneManager(temp_data_dir, mode="cleanplate")
        plate = solid_frame((12, 34, 56))
        path = scenes.save_clean_plate(plate)
        assert Path(path).is_file()
        assert scenes.has_clean_plate
        assert scenes.cleanplate_path.name == "cleanplate.png"

        reloaded = SceneManager(temp_data_dir, mode="cleanplate")
        assert reloaded.has_clean_plate
        assert np.array_equal(reloaded.clean_plate, plate)
        assert reloaded.scene_label() == "Clean plate"

    def test_capture_uses_temporal_median_to_reject_transient_noise(self, temp_data_dir):
        scenes = SceneManager(temp_data_dir, mode="aurora")
        rng = np.random.default_rng(11)
        frames = []
        for i in range(13):
            base = np.full((H, W, 3), 100, dtype=np.uint8)
            noisy = base.astype(np.int16) + rng.integers(-12, 13, size=(H, W, 3))
            frames.append(np.clip(noisy, 0, 255).astype(np.uint8))
        # One frame has a bright blip in a corner; the median ignores it.
        frames[4][0:8, 0:8] = 255
        # A moving object that only covers a region in a minority of frames.
        frames[2][60:120, 100:200] = 250

        path = scenes.capture_clean_plate(frames)
        assert Path(path).is_file()
        assert scenes.mode == "cleanplate"
        plate = scenes.clean_plate
        assert plate is not None
        assert plate[0, 0].max() < 140
        assert plate[90, 150].max() < 140
        assert abs(float(plate[150:].mean()) - 100.0) < 4.0

    def test_median_frame_validates_input(self):
        with pytest.raises(ValueError):
            SceneManager.median_frame([])
        frame = solid_frame()
        with pytest.raises(ValueError):
            SceneManager.median_frame([frame, frame[:50]])
        gray = np.zeros((H, W), dtype=np.uint8)
        with pytest.raises(ValueError):
            SceneManager.median_frame([gray])
        two = SceneManager.median_frame([frame, np.full_like(frame, 200)])
        assert np.all(two == [145, 150, 155])

    def test_clear_clean_plate_removes_file(self, temp_data_dir):
        scenes = SceneManager(temp_data_dir)
        scenes.save_clean_plate(solid_frame())
        assert scenes.has_clean_plate
        scenes.clear_clean_plate()
        assert not scenes.has_clean_plate
        assert not scenes.cleanplate_path.exists()
        scenes.clear_clean_plate()  # idempotent

    def test_clean_plate_is_resized_to_frame_size(self, temp_data_dir):
        scenes = SceneManager(temp_data_dir)
        scenes.save_clean_plate(np.full((90, 160, 3), 100, dtype=np.uint8))
        frame = solid_frame()
        bg, note = scenes.background_for(frame, np.zeros((H, W), dtype=np.float32))
        assert note is None
        assert bg.shape == frame.shape

    def test_unreadable_clean_plate_is_reported(self, temp_data_dir, caplog):
        temp_data_dir.mkdir(parents=True, exist_ok=True)
        (temp_data_dir / "cleanplate.png").write_text("not an image", encoding="utf-8")
        scenes = SceneManager(temp_data_dir)
        assert not scenes.has_clean_plate
        assert scenes.cleanplate_error is not None


class TestColorMatching:
    def test_clean_plate_is_matched_to_live_room_brightness(self, temp_data_dir):
        scenes = SceneManager(temp_data_dir)
        scenes.save_clean_plate(solid_frame((100, 100, 100)))
        alpha = person_alpha()

        frame = solid_frame((120, 110, 105))
        bg, note = scenes.background_for(frame, alpha)
        assert note is None
        assert bg.shape == frame.shape
        assert bg[80, 160].tolist() == pytest.approx([120, 110, 105], abs=1)

        # Lights change: the offset eases toward the new background, it does
        # not jump instantly and it is clamped to a sane range.
        frame2 = solid_frame((220, 220, 220))
        bg2, _ = scenes.background_for(frame2, alpha)
        corner = bg2[0, 0].astype(float)
        assert corner[0] > 120.0  # moved brighter...
        assert corner[0] < 150.0  # ...but only by the EMA step, not to 220

    def test_color_matching_is_clamped(self, temp_data_dir):
        scenes = SceneManager(temp_data_dir)
        scenes.save_clean_plate(solid_frame((10, 10, 10)))
        frame = solid_frame((250, 250, 250))
        bg, _ = scenes.background_for(frame, person_alpha())
        # Delta would be +240; clamped to +55 => 65.
        assert np.all(bg == 65)

    def test_color_matching_skipped_without_matte(self, temp_data_dir):
        scenes = SceneManager(temp_data_dir)
        plate = solid_frame((100, 100, 100))
        scenes.save_clean_plate(plate)
        bg, _ = scenes.background_for(solid_frame((200, 200, 200)), None)
        assert np.all(bg == 100)

    def test_color_matching_skipped_when_person_fills_frame(self, temp_data_dir):
        scenes = SceneManager(temp_data_dir)
        plate = solid_frame((100, 100, 100))
        scenes.save_clean_plate(plate)
        alpha = np.ones((H, W), dtype=np.float32)
        bg, _ = scenes.background_for(solid_frame((200, 200, 200)), alpha)
        assert np.all(bg == 100)


class TestSceneCycle:
    def test_modes_without_custom_background(self, temp_data_dir):
        scenes = SceneManager(temp_data_dir)
        assert scenes.modes == [s for s in SUPPORTED_SCENES if s != "image"]

    def test_cycle_wraps_around(self, temp_data_dir):
        scenes = SceneManager(temp_data_dir, mode="cleanplate")
        seen = [scenes.mode]
        for _ in range(len(scenes.modes) - 1):
            seen.append(scenes.cycle())
        assert seen == scenes.modes
        assert scenes.cycle() == "cleanplate"
        assert scenes.cycle(step=-1) == scenes.modes[-1]

    def test_custom_image_scene(self, temp_data_dir, tmp_path):
        bg_path = tmp_path / "custom room.png"  # non-ASCII/space path on purpose
        custom = np.full((90, 160, 3), (40, 180, 220), dtype=np.uint8)
        assert cv2.imwrite(str(bg_path), custom)
        scenes = SceneManager(
            temp_data_dir, mode="image", custom_background=bg_path
        )
        assert "image" in scenes.modes
        assert scenes.scene_label() == "Custom image"
        bg, note = scenes.background_for(solid_frame(), person_alpha())
        assert note is None
        assert bg.shape == (H, W, 3)
        assert np.all(bg == (40, 180, 220))

    def test_missing_custom_image_raises(self, temp_data_dir, tmp_path):
        (tmp_path / "broken.png").write_bytes(b"not a png")
        with pytest.raises(ValueError, match="Could not read background"):
            SceneManager(temp_data_dir, mode="image", custom_background=tmp_path / "broken.png")

    def test_image_scene_without_background_raises(self, temp_data_dir):
        with pytest.raises(ValueError, match="needs --background"):
            SceneManager(temp_data_dir, mode="image")

    def test_unknown_scene_raises(self, temp_data_dir):
        with pytest.raises(ValueError, match="Unknown scene"):
            SceneManager(temp_data_dir, mode="space")

    @pytest.mark.parametrize("mode", ["cleanplate", "aurora", "midnight", "sunset", "blur", "black"])
    def test_every_builtin_scene_produces_a_valid_background(self, temp_data_dir, mode):
        scenes = SceneManager(temp_data_dir, mode=mode)
        scenes.save_clean_plate(solid_frame((100, 100, 100)))  # so cleanplate is real
        frame = solid_frame()
        bg, note = scenes.background_for(frame, person_alpha())
        assert note is None
        assert bg.shape == frame.shape
        assert bg.dtype == np.uint8

    def test_black_scene_is_black(self, temp_data_dir):
        scenes = SceneManager(temp_data_dir, mode="black")
        bg, _ = scenes.background_for(solid_frame(), person_alpha())
        assert np.all(bg == 0)

    def test_full_frame_depends_on_scene_and_clean_plate(self, temp_data_dir):
        scenes = SceneManager(temp_data_dir, mode="cleanplate")
        # Without a clean plate the scene is really the Midnight backdrop.
        assert scenes.full_frame is True
        scenes.save_clean_plate(solid_frame((100, 100, 100)))
        assert scenes.full_frame is False
        for mode in ("aurora", "midnight", "sunset", "blur", "black"):
            scenes.set_mode(mode)
            assert scenes.full_frame is True
        # Cycling with M while vanished keeps the rule consistent.
        scenes.cycle(+1)
        assert scenes.full_frame is False

    def test_full_frame_custom_image(self, temp_data_dir, tmp_path):
        img_path = tmp_path / "bg.png"
        img = np.full((H, W, 3), (10, 200, 30), dtype=np.uint8)
        assert cv2.imwrite(str(img_path), img)
        scenes = SceneManager(temp_data_dir, mode="image", custom_background=img_path)
        assert scenes.full_frame is True

    def test_blur_scene_hides_detail(self, temp_data_dir):
        scenes = SceneManager(temp_data_dir, mode="blur")
        frame = np.zeros((H, W, 3), dtype=np.uint8)
        frame[:, W // 2 :] = 255
        bg, _ = scenes.background_for(frame, person_alpha())
        # A hard edge becomes a smooth ramp after the privacy blur.
        row = bg[H // 2, :, 0].astype(int)
        assert row[10] < 30 and row[-10] > 225
        assert np.count_nonzero((row > 60) & (row < 200)) > 6
