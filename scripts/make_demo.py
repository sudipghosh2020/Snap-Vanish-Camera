"""Render a still photo through the real vanish pipeline (no webcam needed).

Useful for checking the dissolve effect, segmentation quality, or for making a
preview image with your own photo:

    python scripts/make_demo.py --image me.jpg --out demo.jpg
    python scripts/make_demo.py --image me.jpg --scene sunset --steps 5
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from snapvanish.backdrops import BACKDROP_NAMES, make_backdrop  # noqa: E402
from snapvanish.config import DEFAULT_MODEL_PATH  # noqa: E402
from snapvanish.renderer import VanishRenderer  # noqa: E402
from snapvanish.scenes import imread_unicode, imwrite_unicode  # noqa: E402
from snapvanish.vision import PersonSegmenter  # noqa: E402


def render_progress(
    frame: np.ndarray,
    alpha: np.ndarray,
    background: np.ndarray,
    progress: float,
) -> np.ndarray:
    renderer = VanishRenderer(frame.shape[1], frame.shape[0], transition=1.0)
    renderer.advance(0.0)
    # Backdrop scenes replace the whole picture, not just the person's matte.
    out = renderer.render(frame, alpha, background, now=0.0, full_frame=True)
    if progress <= 0.0:
        return out
    renderer.target = 1.0
    now = 0.0
    while renderer.progress < progress - 1e-6:
        now += 0.02
        out = renderer.render(frame, alpha, background, now=now, full_frame=True)
        if now > 30.0:  # safety valve
            break
    renderer.progress = float(min(max(progress, 0.0), 1.0))
    out = renderer.render(frame, alpha, background, full_frame=True)
    return out


def label(tile: np.ndarray, text: str, font_scale: float) -> np.ndarray:
    bar = 34
    canvas = cv2.copyMakeBorder(tile, bar, 6, 0, 0, cv2.BORDER_CONSTANT, value=(16, 14, 12))
    cv2.putText(
        canvas,
        text,
        (10, bar - 11),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (220, 220, 220),
        max(1, int(round(font_scale * 1.8))),
        cv2.LINE_AA,
    )
    return canvas


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render a photo through the SnapVanish dissolve pipeline.")
    parser.add_argument("--image", required=True, help="input photo (any format OpenCV can read)")
    parser.add_argument("--out", default="demo_dissolve.jpg", help="output contact sheet (default: demo_dissolve.jpg)")
    parser.add_argument("--scene", choices=BACKDROP_NAMES, default="aurora", help="background used when vanishing")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--steps", type=int, default=5, help="number of dissolve stages (default: 5)")
    parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH))
    args = parser.parse_args(argv)

    src = imread_unicode(Path(args.image).expanduser())
    if src is None:
        print(f"Could not read image: {args.image}", file=sys.stderr)
        return 1
    frame = cv2.resize(src, (args.width, args.height), interpolation=cv2.INTER_AREA)

    print("Running person segmentation (this is the same model the app uses)...")
    segmenter = PersonSegmenter(args.model, threads=2)
    try:
        alpha = None
        for i in range(4):  # repeat a few frames to settle temporal smoothing
            alpha = segmenter.person_alpha(frame, timestamp_ms=1000 + i * 33)
        assert alpha is not None
    finally:
        segmenter.close()

    person = float(alpha.max())
    print(f"Person matte max confidence: {person:.2f}")
    if person < 0.2:
        print(
            "Warning: almost no person was detected. Use a photo with one clearly visible "
            "person, ideally with a reasonably plain background.",
            file=sys.stderr,
        )

    background = make_backdrop(args.scene, args.width, args.height)
    steps = max(2, int(args.steps))
    progresses = [i / (steps - 1) for i in range(steps)]

    tile_w = 480
    tile_h = int(round(tile_w * args.height / args.width))
    font_scale = 0.52
    tiles = []
    for p in progresses:
        out = render_progress(frame, alpha, background, p)
        tile = cv2.resize(out, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        if p <= 0.0:
            text = "visible"
        elif p >= 1.0:
            text = "vanished"
        else:
            text = f"dissolve {int(round(p * 100))}%"
        tiles.append(label(tile, text, font_scale))

    cols = 3
    rows = (len(tiles) + cols - 1) // cols
    blank = np.full_like(tiles[0], (16, 14, 12))
    while len(tiles) < rows * cols:
        tiles.append(blank.copy())
    sheet = np.vstack([np.hstack(tiles[r * cols : (r + 1) * cols]) for r in range(rows)])

    out_path = Path(args.out).expanduser()
    if not imwrite_unicode(out_path, sheet):
        print(f"Could not write {out_path}", file=sys.stderr)
        return 1
    print(f"Wrote {out_path} ({sheet.shape[1]}x{sheet.shape[0]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
