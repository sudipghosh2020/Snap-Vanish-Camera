"""Main SnapVanish application loop."""

from __future__ import annotations

import ctypes
import logging
import os
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from .audio import AudioListener, SnapGate, SENSITIVITY_ORDER
from .backdrops import BACKDROP_NAMES, make_backdrop
from .config import AppConfig
from .hud import HudState, render_hud, render_splash
from .renderer import VanishRenderer
from .scenes import CLEANPLATE_FALLBACK, SceneManager
from .virtualcam import VirtualCamera
from .vision import PersonSegmenter

log = logging.getLogger(__name__)

WINDOW_TITLE = "SnapVanish"
_CAPTURE_FRAMES = 14
# Short countdown before sampling starts, so pressing C and then stepping out
# of the frame still produces an empty-room plate.
_CAPTURE_DELAY = 1.6
_CAPTURE_COUNTDOWN_SHARE = 0.35
_HELP_SECONDS = 10.0


class CameraOpenError(RuntimeError):
    pass


def _screen_size() -> tuple[int, int]:
    """Primary monitor size in pixels (falls back to 1920x1080)."""

    try:
        if os.name == "nt":
            user32 = ctypes.windll.user32
            w, h = int(user32.GetSystemMetrics(0)), int(user32.GetSystemMetrics(1))
            if w > 0 and h > 0:
                return w, h
    except Exception:
        pass
    return 1920, 1080


class _CameraReader:
    """Background camera reader that always keeps only the newest frame.

    Reading the webcam on its own thread means a slow or hiccuping camera can
    never freeze the preview, key handling or the virtual camera: the main
    loop simply picks up the latest frame and stale ones are dropped.
    """

    def __init__(
        self, cap: cv2.VideoCapture, initial_frame: np.ndarray | None = None
    ) -> None:
        self._cap = cap
        self._cond = threading.Condition()
        self._frame = initial_frame
        self._seq = 1 if initial_frame is not None else 0
        self._error: str | None = None
        self._failures = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._run, name="snapvanish-camera", daemon=True
        )

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        if self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout=1.0)

    def wait_frame(
        self, after_seq: int, timeout: float = 0.05
    ) -> tuple[int, np.ndarray | None, str | None]:
        """Return ``(seq, frame, error)`` once a frame newer than ``after_seq`` is in."""

        with self._cond:
            if (
                self._seq == after_seq
                and self._error is None
                and not self._stop.is_set()
            ):
                self._cond.wait(timeout)
            return self._seq, self._frame, self._error

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                ok, frame = self._cap.read()
            except Exception:
                ok, frame = False, None
            if self._stop.is_set():
                break
            if ok and frame is not None:
                self._failures = 0
                with self._cond:
                    self._frame = frame
                    self._seq += 1
                    self._cond.notify_all()
                continue
            self._failures += 1
            if self._failures >= 30:
                with self._cond:
                    self._error = (
                        "Camera stopped delivering frames. Check the USB connection "
                        "or close other apps using the camera."
                    )
                    self._cond.notify_all()
                break
            time.sleep(0.02)


class SnapVanishApp:
    """Wires camera, microphone, segmentation, rendering, HUD and virtual cam."""

    def __init__(self, config: AppConfig) -> None:
        config.validate()
        self.cfg = config
        self.log = log

        self.width = int(config.width)
        self.height = int(config.height)
        self.display_width = self.width
        self.display_height = self.height
        self.camera_name = f"Camera {config.camera}"

        self.cap: cv2.VideoCapture | None = None
        self._camera_reader: _CameraReader | None = None
        self.scenes: SceneManager | None = None
        self.renderer: VanishRenderer | None = None
        self.segmenter: PersonSegmenter | None = None
        self.vcam: VirtualCamera | None = None
        self.audio: AudioListener | None = None
        self.writer: cv2.VideoWriter | None = None

        self.gate = SnapGate(double_snap=config.double_snap)
        self.sensitivity = config.sensitivity

        self._running = False
        self._opened = False
        self._window_created = False
        self._fullscreen = bool(config.fullscreen)
        self._preview_scale = 1.0
        self._last_written_frame: np.ndarray | None = None

        # HUD state
        self._toast_text: str | None = None
        self._toast_kind: str = "info"
        self._toast_until: float = 0.0
        self._help_visible: bool = bool(config.show_help)
        self._help_pinned: bool = False
        self._help_deadline: float = 0.0

        # Clean plate capture state
        self._capture_total = _CAPTURE_FRAMES
        self._capture_left = 0
        self._capture_start_at = 0.0
        self._capture_frames: list[np.ndarray] = []

        # Diagnostics
        self._read_failures = 0
        self._audio_error_shown = False
        self._frames_processed = 0
        self._start_time = 0.0
        self._status_lines: list[str] = []

    # ------------------------------------------------------------------
    # Startup / shutdown
    # ------------------------------------------------------------------

    def open(self) -> None:
        """Open all devices. Raises on fatal errors (camera, model, scene)."""

        if self._opened:
            return
        try:
            # Create the preview window first so the user gets immediate
            # feedback while the camera and AI model load (a few seconds).
            self._open_scenes()
            self._open_preview()
            self._show_splash("Starting SnapVanish", "Opening the camera...")
            self._open_camera()
            self._refresh_preview_size()
            self._show_splash(
                "Warming up",
                "Loading the person segmentation model. First launch can take about 10 seconds...",
            )
            self._warm_backdrops()
            self._open_model()
            self.renderer = VanishRenderer(
                self.width,
                self.height,
                transition=self.cfg.transition,
                start_vanished=self.cfg.start_vanished,
            )
            self._open_virtual_camera()
            self._open_audio()
            self._open_writer()
            self._opened = True
            self._running = True
            self._build_summary()
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        self._running = False
        reader = self._camera_reader
        self._camera_reader = None
        if reader is not None:
            try:
                reader.stop()
            except Exception:
                pass
        if self.audio is not None:
            try:
                self.audio.stop()
            except Exception:
                pass
            self.audio = None
        if self.vcam is not None:
            try:
                self.vcam.close()
            except Exception:
                pass
            self.vcam = None
        if self.writer is not None:
            try:
                self.writer.release()
            except Exception:
                pass
            self.writer = None
        if self.segmenter is not None:
            try:
                self.segmenter.close()
            except Exception:
                pass
            self.segmenter = None
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None
        if self._window_created:
            try:
                cv2.destroyWindow(WINDOW_TITLE)
                cv2.waitKey(1)
            except Exception:
                pass
            self._window_created = False
        self._opened = False

    # -- individual resources --------------------------------------------

    def _warm_backdrops(self) -> None:
        """Pre-paint the built-in backdrops so the first vanish never hitches.

        The clean-plate fallback is generated right away because it can be
        needed on the very first vanish; the other backdrops are painted in a
        background thread while the segmentation model loads, so cycling
        scenes with M later is instant.
        """

        assert self.scenes is not None
        width, height = self.width, self.height
        names = list(BACKDROP_NAMES)
        if self.scenes.mode == "cleanplate" and not self.scenes.has_clean_plate:
            make_backdrop(CLEANPLATE_FALLBACK, width, height)
            names.remove(CLEANPLATE_FALLBACK)

        def paint() -> None:
            for name in names:
                try:
                    make_backdrop(name, width, height)
                except Exception:  # pragma: no cover - cosmetic pre-warm only
                    break

        if names:
            threading.Thread(
                target=paint, name="snapvanish-backdrops", daemon=True
            ).start()

    def _open_model(self) -> None:
        self.segmenter = PersonSegmenter(
            self.cfg.model_path,
            threads=self.cfg.segment_threads,
        )

    def _open_camera(self) -> None:
        index = int(self.cfg.camera)
        cap: cv2.VideoCapture | None = None
        first_frame: np.ndarray | None = None
        errors: list[str] = []

        backends: list[int] = []
        if os.name == "nt":
            # Media Foundation opens and reconfigures far faster on most
            # webcams; DirectShow is the fallback for cameras MSMF can't drive.
            for attr in ("CAP_MSMF", "CAP_DSHOW", "CAP_ANY"):
                value = getattr(cv2, attr, None)
                if value is not None and int(value) not in backends:
                    backends.append(int(value))
        else:
            backends = [cv2.CAP_ANY]

        for backend in backends:
            candidate: cv2.VideoCapture | None = None
            try:
                candidate = cv2.VideoCapture(index, backend)
                if not candidate.isOpened():
                    errors.append(f"backend {backend}: could not open")
                    candidate.release()
                    continue
                # Ask for MJPG + requested size; many webcams only offer 720p
                # in MJPG.  Backends may ignore options they do not support.
                try:
                    candidate.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                    candidate.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.cfg.width))
                    candidate.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.cfg.height))
                    candidate.set(cv2.CAP_PROP_FPS, float(self.cfg.fps))
                    candidate.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                except Exception:
                    pass
                ok, frame = candidate.read()
                if not ok or frame is None:
                    errors.append(f"backend {backend}: opened but returned no frame")
                    candidate.release()
                    continue
            except Exception as exc:
                errors.append(str(exc))
                if candidate is not None:
                    try:
                        candidate.release()
                    except Exception:
                        pass
                continue
            cap = candidate
            first_frame = frame
            break

        if cap is None or first_frame is None:
            hint = f" ({errors[-1]})" if errors else ""
            raise CameraOpenError(
                f"Could not open camera {index}{hint}. Close apps using the camera, check "
                "Windows camera privacy settings, or try another --camera index "
                "(see --list-devices)."
            )

        self.cap = cap
        self.height, self.width = int(first_frame.shape[0]), int(first_frame.shape[1])
        if (self.width, self.height) != (int(self.cfg.width), int(self.cfg.height)):
            self.log.warning(
                "Camera delivered %dx%d instead of requested %dx%d; using actual size.",
                self.width,
                self.height,
                self.cfg.width,
                self.cfg.height,
            )
        # Keep the first frame for the first loop iteration.
        self._pending_frame = first_frame
        self.camera_name = f"Camera {index} ({self.width}x{self.height})"

    def _open_scenes(self) -> None:
        self.scenes = SceneManager(
            self.cfg.data_dir,
            mode=self.cfg.scene,
            custom_background=self.cfg.background,
            width=self.width,
            height=self.height,
        )

    def _open_virtual_camera(self) -> None:
        self.vcam = VirtualCamera(
            self.width,
            self.height,
            self.cfg.fps,
            enabled=self.cfg.virtual_cam,
        )
        if self.cfg.virtual_cam:
            if not self.vcam.open():
                self.log.warning("Virtual camera unavailable: %s", self.vcam.error)

    def _open_audio(self) -> None:
        if self.cfg.no_mic:
            self.audio = None
            return
        listener = AudioListener(device=self.cfg.mic, sensitivity=self.cfg.sensitivity)
        if listener.start(timeout=5.0):
            self.audio = listener
            try:
                self.sensitivity = listener.detector.profile.name  # type: ignore[union-attr]
            except Exception:
                pass
        else:
            self.audio = None
            self.log.warning("Microphone unavailable: %s", listener.error)
            listener.stop()
            self._audio_startup_error = listener.error or "Microphone unavailable"

    def _open_writer(self) -> None:
        if not self.cfg.record:
            return
        path = Path(self.cfg.record).expanduser()
        if path.parent and not path.parent.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
        suffix = path.suffix.lower()
        if suffix in (".avi",):
            fourcc = cv2.VideoWriter_fourcc(*"MJPG")
        else:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(
            str(path), fourcc, float(self.cfg.fps), (self.width, self.height)
        )
        if not writer.isOpened():
            try:
                writer.release()
            except Exception:
                pass
            raise RuntimeError(f"Could not open video file for recording: {path}")
        self.writer = writer
        self.record_path = path

    def _compute_display_size(self) -> None:
        """Fit the preview window inside the primary monitor."""

        screen_w, screen_h = _screen_size()
        max_w = screen_w * 0.92
        max_h = screen_h * 0.88
        self._preview_scale = min(1.0, max_w / self.width, max_h / self.height)
        self.display_width = max(1, int(round(self.width * self._preview_scale)))
        self.display_height = max(1, int(round(self.height * self._preview_scale)))

    def _open_preview(self) -> None:
        if not self.cfg.preview:
            return
        self._compute_display_size()
        screen_w, screen_h = _screen_size()
        try:
            cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(WINDOW_TITLE, self.display_width, self.display_height)
            cv2.setWindowTitle(
                WINDOW_TITLE,
                "SnapVanish  -  space: vanish  |  C: clean plate  |  H: help",
            )
            try:
                cv2.moveWindow(
                    WINDOW_TITLE,
                    max(0, (screen_w - self.display_width) // 2),
                    max(0, (screen_h - self.display_height) // 2 - 24),
                )
            except Exception:
                pass
            self._window_created = True
            if self._fullscreen:
                cv2.setWindowProperty(
                    WINDOW_TITLE, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN
                )
        except Exception as exc:
            raise RuntimeError(
                "Could not create the preview window. Run with --no-preview or use a "
                f"desktop session. ({exc})"
            ) from exc

    def _refresh_preview_size(self) -> None:
        """Re-fit the preview window after the camera reports its real size."""

        if not self._window_created:
            return
        old_size = (self.display_width, self.display_height)
        self._compute_display_size()
        if (self.display_width, self.display_height) == old_size or self._fullscreen:
            return
        try:
            cv2.resizeWindow(WINDOW_TITLE, self.display_width, self.display_height)
            screen_w, screen_h = _screen_size()
            cv2.moveWindow(
                WINDOW_TITLE,
                max(0, (screen_w - self.display_width) // 2),
                max(0, (screen_h - self.display_height) // 2 - 24),
            )
        except Exception:
            pass

    def _show_splash(self, heading: str, subtitle: str) -> None:
        """Draw a startup card in the preview window while devices load."""

        if not self._window_created:
            return
        try:
            img = render_splash(self.width, self.height, heading, subtitle)
            if (
                (img.shape[1], img.shape[0]) != (self.display_width, self.display_height)
                and not self._fullscreen
            ):
                img = cv2.resize(
                    img,
                    (self.display_width, self.display_height),
                    interpolation=cv2.INTER_AREA,
                )
            cv2.imshow(WINDOW_TITLE, img)
            cv2.waitKey(1)
        except cv2.error:
            pass

    def _build_summary(self) -> None:
        assert self.scenes is not None
        assert self.renderer is not None
        lines: list[str] = []
        lines.append(
            f"Camera : {self.camera_name}  |  output {self.width}x{self.height} @ {self.cfg.fps:g} fps"
        )
        if self.scenes.has_clean_plate:
            plate_state = "clean plate ready"
        else:
            plate_state = "no clean plate yet (press C and step out of frame; using Midnight fallback)"
        lines.append(f"Scene  : {self.scenes.scene_label()}  |  {plate_state}")
        if self.audio is not None and self.audio.detector is not None:
            mode = "double-snap" if self.cfg.double_snap else "single-snap"
            lines.append(
                f"Mic    : {self.audio.device_name} @ {self.audio.sample_rate} Hz  |  "
                f"sensitivity {self.sensitivity.upper()}  |  {mode}"
            )
        else:
            err = getattr(self, "_audio_startup_error", None)
            extra = f" ({err})" if err else ""
            lines.append(f"Mic    : OFF - SPACE toggles manually{extra}")
        if self.vcam is not None and self.vcam.active:
            lines.append(f"V-Cam  : LIVE -> {self.vcam.device}  (pick it in your video-call app)")
        elif self.cfg.virtual_cam:
            msg = self.vcam.user_message if self.vcam is not None else "unavailable"
            lines.append(f"V-Cam  : PREVIEW ONLY - {msg}")
        else:
            lines.append("V-Cam  : disabled (preview only)")
        if self.writer is not None:
            lines.append(f"Record : {getattr(self, 'record_path', self.cfg.record)}")
        lines.append("Keys   : SPACE vanish | C clean plate | M scene | [ ] sensitivity | F fullscreen | H help | Q quit")
        if self.cfg.double_snap:
            lines.append("Tip    : double-snap mode is ON - snap twice quickly to toggle.")
        self._status_lines = lines

    @property
    def status_lines(self) -> list[str]:
        return list(self._status_lines)

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def run(self) -> int:
        if not self._opened:
            raise RuntimeError("Call open() before run().")
        assert self.cap is not None and self.segmenter is not None
        assert self.scenes is not None and self.renderer is not None

        self._start_time = time.perf_counter()
        self._help_deadline = self._start_time + _HELP_SECONDS
        self._running = True
        self._read_failures = 0

        # Startup toasts, least important first so the most important wins.
        startup_error = getattr(self, "_audio_startup_error", None)
        if startup_error and self.audio is None and not self.cfg.no_mic:
            self._toast("Microphone unavailable - SPACE toggles manually", "warn", 5.0)
        if self.cfg.virtual_cam and self.vcam is not None and not self.vcam.active:
            self._toast(
                self.vcam.user_message or "Virtual camera unavailable - see README",
                "error",
                8.0,
            )

        pending_first = self._pending_frame
        self._pending_frame = None
        frame_period = 1.0 / max(float(self.cfg.fps), 5.0)
        reader = _CameraReader(self.cap, pending_first)
        self._camera_reader = reader
        reader.start()
        last_seq = -1

        try:
            while self._running:
                loop_started = time.perf_counter()
                if (
                    self.cfg.duration > 0
                    and (loop_started - self._start_time) >= self.cfg.duration
                ):
                    break

                # The reader thread keeps only the newest frame, so a slow
                # webcam never freezes the preview and stale frames are dropped.
                seq, frame, cam_error = reader.wait_frame(
                    last_seq, timeout=frame_period
                )
                if cam_error is not None:
                    raise CameraOpenError(cam_error)
                if seq == last_seq or frame is None:
                    last_seq = seq
                    # No new frame yet: keep keys and the window responsive.
                    if not self._poll_window(loop_started):
                        break
                    continue
                last_seq = seq
                now = loop_started

                if frame.shape[1] != self.width or frame.shape[0] != self.height:
                    frame = cv2.resize(
                        frame, (self.width, self.height), interpolation=cv2.INTER_AREA
                    )

                self._expire(now)
                self._poll_audio(now)
                self._handle_capture(frame, now)

                alpha = self.segmenter.person_alpha(frame)
                background, _note = self.scenes.background_for(frame, alpha)
                output = self.renderer.render(
                    frame, alpha, background, now, full_frame=self.scenes.full_frame
                )

                if self.vcam is not None and self.vcam.active:
                    if not self.vcam.send(output) and self.vcam.error:
                        self._toast(
                            self.vcam.user_message or "Virtual camera stopped",
                            "error",
                            5.0,
                        )
                        self.log.warning("Virtual camera error: %s", self.vcam.error)

                if self.writer is not None:
                    self.writer.write(output)

                self._frames_processed += 1

                if self._window_created and not self._show_preview(output, now):
                    break

                # Pace the output to the requested frame rate; frames the camera
                # delivers faster than this are skipped in favour of fresh ones.
                remaining = frame_period - (time.perf_counter() - loop_started)
                if remaining > 0.002:
                    time.sleep(remaining)
        except KeyboardInterrupt:
            self.log.info("Interrupted by user.")
        finally:
            reader.stop()
            self._camera_reader = None
            if self.writer is not None:
                try:
                    self.writer.release()
                except Exception:
                    pass
                self.writer = None
            self._running = False
            self.close()
        return 0

    def _show_preview(self, output: np.ndarray, now: float) -> bool:
        """Draw the mirrored HUD preview and handle one key press.

        Returns False when the window was closed or the user asked to quit.
        """

        preview = cv2.flip(output, 1) if self.cfg.mirror_preview else output.copy()
        preview = self._decorate_preview(preview, now)
        if (preview.shape[1], preview.shape[0]) != (
            self.display_width,
            self.display_height,
        ) and not self._fullscreen:
            preview = cv2.resize(
                preview,
                (self.display_width, self.display_height),
                interpolation=cv2.INTER_AREA,
            )
        try:
            cv2.imshow(WINDOW_TITLE, preview)
            key = cv2.waitKey(1) & 0xFF
        except cv2.error:
            return False
        if key != 255:
            self._handle_key(key, now)
        if not self._running:
            return False
        try:
            return bool(cv2.getWindowProperty(WINDOW_TITLE, cv2.WND_PROP_VISIBLE) >= 1)
        except cv2.error:
            return False

    def _poll_window(self, now: float) -> bool:
        """Handle keys and the close button while waiting for a camera frame."""

        if not self._window_created:
            time.sleep(0.005)
            return True
        try:
            key = cv2.waitKey(1) & 0xFF
        except cv2.error:
            return False
        if key != 255:
            self._handle_key(key, now)
        if not self._running:
            return False
        try:
            return bool(cv2.getWindowProperty(WINDOW_TITLE, cv2.WND_PROP_VISIBLE) >= 1)
        except cv2.error:
            return False

    # ------------------------------------------------------------------
    # Events & state changes
    # ------------------------------------------------------------------

    def _toast(self, text: str, kind: str = "info", seconds: float = 2.4) -> None:
        self._toast_text = text
        self._toast_kind = kind
        self._toast_until = time.perf_counter() + max(0.2, float(seconds))

    def _expire(self, now: float) -> None:
        if self._toast_text is not None and now >= self._toast_until:
            self._toast_text = None
        if self._help_visible and not self._help_pinned and now >= self._help_deadline:
            self._help_visible = False
        if self.gate.expire(now):
            self.log.debug("Double-snap window expired.")

    def _poll_audio(self, now: float) -> None:
        if self.audio is None:
            return
        if self.audio.error:
            # Runtime failure after a successful start.
            if not self._audio_error_shown:
                self._audio_error_shown = True
                self._toast("Microphone stopped - SPACE toggles manually", "warn", 5.0)
                self.log.warning("Microphone error: %s", self.audio.error)
            try:
                self.audio.drain_events()
            except Exception:
                pass
            return

        events = self.audio.drain_events()
        if not events:
            return
        if self._capture_left > 0:
            # Ignore snaps while capturing the clean plate.
            self.gate.reset()
            return
        for event in events:
            should_toggle, status = self.gate.on_snap(now)
            if self.cfg.debug_audio:
                f = event.features
                self.log.info(
                    "snap candidate accepted: t=%.3f peak=%.3f rise=%.1fdB hf=%.2f "
                    "centroid=%.0fHz active=%.0fms above=%.0fms tail=%.1fdB -> %s",
                    event.time_s,
                    f.peak,
                    f.rise_db,
                    f.hf_ratio,
                    f.centroid_hz,
                    f.active_ms,
                    f.above_ms,
                    f.tail_db,
                    status,
                )
            if should_toggle:
                self._toggle_renderer(now, source="snap_double" if status == "double" else "snap")
                if not self.cfg.double_snap:
                    # Single mode: one toggle per batch even if two snaps arrived.
                    self.audio.drain_events()
                    break
            else:
                self._toast(
                    "Snap 1 of 2 - snap again to vanish",
                    "info",
                    max(0.6, self.gate.max_gap - 0.05),
                )

    def _toggle_renderer(self, now: float, source: str = "manual") -> None:
        assert self.renderer is not None
        if self._capture_left > 0:
            return
        now_vanishing = self.renderer.toggle()
        if source == "snap":
            text = "SNAP!  Vanishing..." if now_vanishing else "SNAP!  Reappearing..."
            kind = "snap"
        elif source == "snap_double":
            text = "DOUBLE SNAP!  Vanishing..." if now_vanishing else "DOUBLE SNAP!  Reappearing..."
            kind = "snap"
        else:
            text = "Vanishing..." if now_vanishing else "Reappearing..."
            kind = "info"
        self._toast(text, kind, max(1.2, self.cfg.transition + 0.7))

    def _start_cleanplate_capture(self, now: float) -> None:
        if self._capture_left > 0:
            return
        self._capture_left = self._capture_total
        self._capture_start_at = now + _CAPTURE_DELAY
        self._capture_frames = []
        self._toast_text = None
        self.gate.reset()
        self._help_visible = False
        self._help_pinned = False
        self.log.info(
            "Capturing clean plate in %.1f s from %d frames...",
            _CAPTURE_DELAY,
            self._capture_total,
        )

    def _handle_capture(self, frame: np.ndarray, now: float) -> None:
        if self._capture_left <= 0 or self.scenes is None:
            return
        if now < self._capture_start_at:
            return  # countdown: give the user time to leave the frame
        self._capture_frames.append(frame.copy())
        self._capture_left -= 1
        if self._capture_left > 0:
            return

        frames = self._capture_frames
        self._capture_frames = []
        try:
            path = self.scenes.capture_clean_plate(frames)
            self._toast("Clean plate saved - snap to vanish!", "good", 3.2)
            self.log.info("Clean plate saved to %s", path)
        except Exception as exc:
            self.log.warning("Clean plate capture failed: %s", exc)
            self._toast("Could not save clean plate - check the data folder", "error", 4.0)

    def _cycle_sensitivity(self, step: int, now: float) -> None:
        try:
            idx = SENSITIVITY_ORDER.index(self.sensitivity)
        except ValueError:
            idx = SENSITIVITY_ORDER.index("medium")
        new_name = SENSITIVITY_ORDER[(idx + step) % len(SENSITIVITY_ORDER)]
        self.sensitivity = new_name
        if self.audio is not None:
            self.audio.set_sensitivity(new_name)
        self._toast(f"Snap sensitivity: {new_name.upper()}", "info", 1.8)

    def _handle_key(self, key: int, now: float) -> None:
        if key in (ord("q"), ord("Q"), 27):  # q / Esc
            self._running = False
            return
        if key == 32:  # SPACE
            self._toggle_renderer(now, source="manual")
            return
        if key in (ord("c"), ord("C")):
            self._start_cleanplate_capture(now)
            return
        if key in (ord("m"), ord("M")):
            if self.scenes is None:
                return
            mode = self.scenes.cycle()
            if mode == "cleanplate" and not self.scenes.has_clean_plate:
                self._toast("Scene: Clean plate (not set - press C, then step out of frame)", "warn", 3.2)
            else:
                self._toast(f"Scene: {self.scenes.scene_label()}", "info", 1.8)
            return
        if key == ord("[") or key == ord("{"):
            self._cycle_sensitivity(-1, now)
            return
        if key == ord("]") or key == ord("}"):
            self._cycle_sensitivity(+1, now)
            return
        if key in (ord("f"), ord("F")):
            self._toggle_fullscreen()
            return
        if key in (ord("h"), ord("H")):
            if self._capture_left > 0:
                return
            if self._help_visible:
                self._help_visible = False
                self._help_pinned = False
            else:
                self._help_visible = True
                self._help_pinned = True
            return
        # Ignore all other keys (including 255 = no key).

    def _toggle_fullscreen(self) -> None:
        if not self._window_created:
            return
        self._fullscreen = not self._fullscreen
        try:
            prop = cv2.WINDOW_FULLSCREEN if self._fullscreen else cv2.WINDOW_NORMAL
            cv2.setWindowProperty(WINDOW_TITLE, cv2.WND_PROP_FULLSCREEN, prop)
            if not self._fullscreen:
                cv2.resizeWindow(WINDOW_TITLE, self.display_width, self.display_height)
        except Exception as exc:
            self.log.warning("Could not toggle fullscreen: %s", exc)

    # ------------------------------------------------------------------
    # HUD
    # ------------------------------------------------------------------

    def _hud_state(self, now: float) -> HudState:
        assert self.scenes is not None and self.renderer is not None
        mic_ok = self.audio is not None and self.audio.error is None
        mic_error = self.audio.error if self.audio is not None else None
        capturing = self._capture_left > 0
        progress = 0.0
        countdown = 0.0
        if capturing:
            if now < self._capture_start_at:
                countdown = self._capture_start_at - now
                fraction = 1.0 - countdown / _CAPTURE_DELAY
                progress = _CAPTURE_COUNTDOWN_SHARE * min(max(fraction, 0.0), 1.0)
            else:
                done = (self._capture_total - self._capture_left) / float(self._capture_total)
                progress = _CAPTURE_COUNTDOWN_SHARE + (1.0 - _CAPTURE_COUNTDOWN_SHARE) * done
        toast = self._toast_text if (self._toast_text and now < self._toast_until) else None
        return HudState(
            renderer_state=self.renderer.state,
            scene_label=self.scenes.scene_label(),
            cleanplate_missing=(self.scenes.mode == "cleanplate" and not self.scenes.has_clean_plate),
            cam_enabled=bool(self.cfg.virtual_cam),
            cam_online=bool(self.vcam is not None and self.vcam.active),
            cam_label=(self.vcam.device if self.vcam and self.vcam.device else "OBS Virtual Camera"),
            cam_message=(self.vcam.user_message if self.vcam else None),
            mic_enabled=mic_ok,
            mic_error=mic_error,
            mic_level=(self.audio.level if mic_ok and self.audio is not None else 0.0),
            mic_threshold=(self.audio.threshold_norm if mic_ok and self.audio is not None else 0.66),
            sensitivity=self.sensitivity,
            double_snap=bool(self.cfg.double_snap),
            recording=bool(self.writer is not None),
            show_help=self._help_visible,
            capturing=capturing,
            capture_progress=progress,
            capture_countdown=countdown,
            toast=toast,
            toast_kind=self._toast_kind,
        )

    def _decorate_preview(self, preview_bgr: np.ndarray, now: float) -> np.ndarray:
        state = self._hud_state(now)
        return render_hud(preview_bgr, state)

    # ------------------------------------------------------------------
    # Introspection helpers
    # ------------------------------------------------------------------

    @property
    def processed_frames(self) -> int:
        return self._frames_processed


def list_video_devices(max_devices: int = 6) -> list[tuple[int, str, int, int]]:
    """Probe camera indexes and return ``(index, name, width, height)`` rows."""

    rows: list[tuple[int, str, int, int]] = []
    backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
    for index in range(max_devices):
        cap = None
        try:
            cap = cv2.VideoCapture(index, backend)
            if not cap.isOpened():
                continue
            name = "camera"
            if os.name == "nt":
                try:
                    from pygrabber.dshow_graph import FilterGraph  # type: ignore

                    names = FilterGraph().get_input_devices()
                    if index < len(names):
                        name = names[index]
                except Exception:
                    name = f"Camera {index}"
            ok, frame = cap.read()
            if ok and frame is not None:
                rows.append((index, name, int(frame.shape[1]), int(frame.shape[0])))
            else:
                rows.append((index, name, 0, 0))
        except Exception:
            continue
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
    return rows
