"""Open the virtual camera and feed it a moving test pattern.

Use this to confirm that OBS Virtual Camera is installed and working, or to
verify that a video-call app shows the SnapVanish feed.

    python scripts/check_virtual_camera.py
    python scripts/check_virtual_camera.py --duration 20
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from snapvanish.virtualcam import VirtualCamera  # noqa: E402


def make_pattern(width: int, height: int, phase: float, frame_no: int) -> np.ndarray:
    x = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
    y = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    base = np.dstack(
        [
            np.broadcast_to(20 + 30 * y, (height, width)),
            np.broadcast_to(16 + 24 * y, (height, width)),
            np.broadcast_to(28 + 38 * y, (height, width)),
        ]
    ).astype(np.float32)
    # Soft moving gold glow.
    cx = 0.5 + 0.28 * math.cos(phase)
    cy = 0.5 + 0.20 * math.sin(phase * 1.3)
    d = ((x - cx) ** 2 + (y - cy) ** 2) / 0.055
    glow = np.exp(-d)[..., None] * np.asarray([36.0, 170.0, 255.0], dtype=np.float32)
    img = np.clip(base + glow, 0, 255).astype(np.uint8)

    k = height / 720.0
    title_scale = 0.9 * max(k, 0.6)
    sub_scale = 0.48 * max(k, 0.6)
    cv2.putText(
        img,
        "SNAPVANISH",
        (int(40 * max(k, 0.6)), int(90 * max(k, 0.6))),
        cv2.FONT_HERSHEY_DUPLEX,
        title_scale,
        (245, 245, 245),
        max(1, int(2 * max(k, 0.6))),
        cv2.LINE_AA,
    )
    cv2.putText(
        img,
        "VIRTUAL CAMERA TEST",
        (int(42 * max(k, 0.6)), int(125 * max(k, 0.6))),
        cv2.FONT_HERSHEY_SIMPLEX,
        sub_scale,
        (64, 198, 255),
        max(1, int(1.5 * max(k, 0.6))),
        cv2.LINE_AA,
    )
    cv2.putText(
        img,
        "Pick 'OBS Virtual Camera' in WhatsApp / Zoom / Meet / Teams",
        (int(42 * max(k, 0.6)), height - int(72 * max(k, 0.6))),
        cv2.FONT_HERSHEY_SIMPLEX,
        sub_scale,
        (230, 230, 230),
        max(1, int(1.2 * max(k, 0.6))),
        cv2.LINE_AA,
    )
    cv2.putText(
        img,
        f"frame {frame_no}",
        (int(42 * max(k, 0.6)), height - int(40 * max(k, 0.6))),
        cv2.FONT_HERSHEY_SIMPLEX,
        sub_scale * 0.8,
        (160, 160, 160),
        max(1, int(1.2 * max(k, 0.6))),
        cv2.LINE_AA,
    )
    return img


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Test the OBS Virtual Camera output used by SnapVanish.")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--duration", type=float, default=10.0, help="seconds to keep feeding frames (default: 10)")
    args = parser.parse_args(argv)

    cam = VirtualCamera(args.width, args.height, args.fps, backend="obs")
    print("Opening virtual camera...")
    if not cam.open():
        print("\nVirtual camera unavailable.", file=sys.stderr)
        print(f"  {cam.user_message}", file=sys.stderr)
        if cam.error:
            print(f"  details: {cam.error}", file=sys.stderr)
        print(
            "\nOBS Virtual Camera is required on Windows. Install OBS Studio once\n"
            "(31.1.2 is the tested version; newer 33.x builds failed to open in testing):\n"
            "  winget install --id OBSProject.OBSStudio -e --version 31.1.2\n"
            "or run: powershell -ExecutionPolicy Bypass -File scripts\\setup_virtual_camera.ps1\n"
            "OBS itself does not need to be running; only its virtual-camera driver is used.\n"
            "Then close and reopen SnapVanish (and your video-call app).",
            file=sys.stderr,
        )
        return 1

    print(f"Virtual camera open: {cam.device}")
    print(f"Feeding {args.duration:g} seconds of test video at {args.width}x{args.height} @ {args.fps:g} fps.")
    print("In WhatsApp / Zoom / Meet / Teams, choose 'OBS Virtual Camera' now.\n")

    frame_interval = 1.0 / max(args.fps, 1.0)
    start = time.perf_counter()
    sent = 0
    try:
        while True:
            elapsed = time.perf_counter() - start
            if elapsed >= args.duration:
                break
            frame = make_pattern(args.width, args.height, elapsed * 2.0, sent + 1)
            if not cam.send(frame):
                print(f"\nSending failed: {cam.error}", file=sys.stderr)
                return 1
            sent += 1
            target = start + sent * frame_interval
            delay = target - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
    except KeyboardInterrupt:
        print("\nStopped by user.")
    finally:
        cam.close()

    print(f"Sent {sent} frames. If your call app showed the gold test card, you are ready to go.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
