"""Command-line interface for SnapVanish."""

from __future__ import annotations

import argparse
import logging
import sys
import traceback
from pathlib import Path

from . import __version__
from .app import SnapVanishApp, list_video_devices
from .audio import SENSITIVITY_ORDER, list_audio_devices
from .config import (
    APP_NAME,
    DEFAULT_DATA_DIR,
    DEFAULT_MODEL_PATH,
    SUPPORTED_SCENES,
    AppConfig,
)

EPILOG = """\
keys in the preview window:
  SPACE          vanish / reappear (works even without a microphone)
  C              capture the empty room as your clean plate
  M              cycle scene (clean plate, backdrops, blur, black, custom image)
  [ / ]          snap sensitivity: low / medium / high
  F              toggle fullscreen
  H              show / hide the help card
  Q or Esc       quit

quick start:
  1. python -m snapvanish
  2. Press C, then step out of frame - a short countdown gives you time.
  3. Wait for "Clean plate saved", then step back in.
  4. Snap your fingers to vanish; snap again to reappear.
  5. In WhatsApp / Zoom / Meet / Teams pick "OBS Virtual Camera" as the camera.
     (Install OBS Studio once so the virtual camera driver exists.  Without it
     SnapVanish still runs as a preview + recorder, shown as PREVIEW ONLY.)
"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="snapvanish",
        description=(
            "SnapVanish - snap your fingers and vanish from your webcam. "
            "A real-time camera filter that hides you behind a clean plate of "
            "your empty room and streams the result to any video-call app "
            "through OBS Virtual Camera."
        ),
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"{APP_NAME} {__version__}")

    dev = parser.add_argument_group("devices")
    dev.add_argument("--camera", type=int, default=0, metavar="INDEX", help="camera index (default: 0)")
    dev.add_argument(
        "--mic",
        default=None,
        metavar="INDEX_OR_NAME",
        help="microphone index or name (default: system default input)",
    )
    dev.add_argument("--width", type=int, default=1280, help="capture width (default: 1280)")
    dev.add_argument("--height", type=int, default=720, help="capture height (default: 720)")
    dev.add_argument("--fps", type=float, default=30.0, help="target frame rate (default: 30)")
    dev.add_argument("--list-devices", action="store_true", help="list cameras and microphones, then exit")

    look = parser.add_argument_group("look & feel")
    look.add_argument(
        "--scene",
        choices=SUPPORTED_SCENES,
        default="cleanplate",
        help="what appears when you vanish (default: cleanplate with Midnight fallback)",
    )
    look.add_argument(
        "--background",
        metavar="PATH",
        help="custom background image for --scene image",
    )
    look.add_argument(
        "--transition",
        type=float,
        default=0.42,
        metavar="SECONDS",
        help="golden-dust dissolve duration (default: 0.42)",
    )
    look.add_argument(
        "--start-vanished",
        action="store_true",
        help="start in the vanished state (handy for testing the virtual camera)",
    )
    look.add_argument(
        "--no-mirror-preview",
        dest="mirror_preview",
        action="store_false",
        default=True,
        help="do not mirror the on-screen preview (the virtual camera is never mirrored)",
    )
    look.add_argument("--fullscreen", action="store_true", help="start preview in fullscreen")
    look.add_argument(
        "--no-help",
        dest="show_help",
        action="store_false",
        default=True,
        help="do not show the help card at startup",
    )

    snap = parser.add_argument_group("snap detection")
    snap.add_argument(
        "--sensitivity",
        choices=SENSITIVITY_ORDER,
        default="medium",
        help="snap sensor sensitivity (default: medium)",
    )
    snap.add_argument(
        "--double-snap",
        action="store_true",
        help="require two snaps within 1.25 s (fewer false triggers in noisy rooms)",
    )
    snap.add_argument("--no-mic", action="store_true", help="disable the microphone; toggle with SPACE")
    snap.add_argument(
        "--debug-audio",
        action="store_true",
        help="log accepted snap candidates with their acoustic features (use with --verbose)",
    )

    out = parser.add_argument_group("output")
    out.add_argument(
        "--no-virtual-cam",
        dest="virtual_cam",
        action="store_false",
        default=True,
        help="do not try to feed OBS Virtual Camera",
    )
    out.add_argument(
        "--no-preview",
        dest="preview",
        action="store_false",
        default=True,
        help="run without the on-screen preview window",
    )
    out.add_argument("--record", metavar="FILE.mp4", help="also record the processed video (unmirrored)")
    out.add_argument(
        "--duration",
        type=float,
        default=0.0,
        metavar="SECONDS",
        help="stop automatically after N seconds (0 = run until Q)",
    )
    out.add_argument(
        "--data-dir",
        default=str(DEFAULT_DATA_DIR),
        metavar="DIR",
        help=f"where cleanplate.png is stored (default: {DEFAULT_DATA_DIR})",
    )
    out.add_argument(
        "--model",
        default=str(DEFAULT_MODEL_PATH),
        metavar="PATH",
        help="path to selfie_segmenter.tflite",
    )
    out.add_argument(
        "--segment-threads",
        type=int,
        default=2,
        metavar="N",
        help="CPU threads for MediaPipe segmentation (default: 2; 0 = auto)",
    )

    misc = parser.add_argument_group("diagnostics")
    misc.add_argument("--verbose", action="store_true", help="enable INFO/DEBUG logging")
    return parser


def _coerce_mic(value: str | None) -> int | str | None:
    if value is None:
        return None
    text = str(value).strip()
    if text == "":
        return None
    try:
        return int(text)
    except ValueError:
        return text


def _print_devices() -> int:
    print("Cameras (probing indexes 0-5):")
    try:
        cameras = list_video_devices(6)
    except Exception as exc:
        cameras = []
        print(f"  camera probe failed: {exc}")
    if cameras:
        for index, name, width, height in cameras:
            print(f"  [{index}] {name}  ({width}x{height})")
    else:
        print("  none found (check Windows camera privacy settings or close other camera apps)")

    print("\nMicrophones:")
    try:
        mics = list_audio_devices()
    except Exception as exc:
        mics = []
        print(f"  audio probe failed: {exc}")
    if mics:
        for index, name, channels, rate in mics:
            print(f"  [{index}] {name}  ({channels} in, {rate:g} Hz)")
    else:
        print("  none found")

    print("\nVirtual camera:")
    print("  SnapVanish feeds 'OBS Virtual Camera'. Install OBS Studio once (see README).")
    print("  Use --camera INDEX and --mic INDEX (or name) to choose devices from the lists above.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_devices:
        return _print_devices()

    level = logging.INFO if args.verbose else logging.WARNING
    if args.debug_audio:
        level = logging.INFO
    logging.basicConfig(level=level, format="%(levelname)s %(name)s: %(message)s")

    try:
        config = AppConfig(
            camera=args.camera,
            mic=_coerce_mic(args.mic),
            width=args.width,
            height=args.height,
            fps=args.fps,
            scene=args.scene,
            background=args.background,
            sensitivity=args.sensitivity,
            transition=args.transition,
            double_snap=args.double_snap,
            no_mic=args.no_mic,
            debug_audio=args.debug_audio,
            virtual_cam=args.virtual_cam,
            preview=args.preview,
            mirror_preview=args.mirror_preview,
            start_vanished=args.start_vanished,
            show_help=args.show_help,
            fullscreen=args.fullscreen,
            model_path=Path(args.model).expanduser(),
            data_dir=Path(args.data_dir).expanduser(),
            record=args.record,
            duration=args.duration,
            segment_threads=args.segment_threads,
        )
        config.validate()
    except Exception as exc:
        print(f"{APP_NAME}: {exc}", file=sys.stderr)
        return 2

    app = SnapVanishApp(config)
    try:
        app.open()
    except Exception as exc:
        print(f"{APP_NAME} could not start: {exc}", file=sys.stderr)
        if args.verbose:
            traceback.print_exc()
        try:
            app.close()
        except Exception:
            pass
        return 1

    print(f"{APP_NAME} {__version__}")
    for line in app.status_lines:
        print(f"  {line}")
    print("  Press Q in the preview window to quit.")
    sys.stdout.flush()

    try:
        return app.run()
    except Exception as exc:
        print(f"{APP_NAME} stopped with an error: {exc}", file=sys.stderr)
        if args.verbose:
            traceback.print_exc()
        try:
            app.close()
        except Exception:
            pass
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
