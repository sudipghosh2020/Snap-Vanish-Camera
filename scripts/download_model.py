"""Download the MediaPipe selfie-segmentation model used by SnapVanish.

The model is small (~250 KB) and Apache-2.0 licensed.  Run this once:

    python scripts/download_model.py
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import urllib.request
from pathlib import Path

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/image_segmenter/"
    "selfie_segmenter/float16/latest/selfie_segmenter.tflite"
)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DEST = PROJECT_ROOT / "models" / "selfie_segmenter.tflite"
USER_AGENT = "SnapVanish/1.0 (model downloader)"


def _looks_like_tflite(path: Path) -> bool:
    try:
        with path.open("rb") as fh:
            header = fh.read(8)
    except OSError:
        return False
    # TFLite files are FlatBuffers with the 'TFL3' identifier at bytes 4..7.
    return len(header) >= 8 and header[4:8] == b"TFL3" and path.stat().st_size > 100_000


def download(dest: Path, *, force: bool = False, quiet: bool = False) -> Path:
    dest = Path(dest).expanduser()
    if dest.is_file() and _looks_like_tflite(dest) and not force:
        if not quiet:
            print(f"Model already present: {dest}")
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    if not quiet:
        print(f"Downloading selfie segmentation model\n  from {MODEL_URL}\n  to   {dest}")

    request = urllib.request.Request(MODEL_URL, headers={"User-Agent": USER_AGENT})
    fd, temp_name = tempfile.mkstemp(prefix="snapvanish-model-", suffix=".tflite", dir=str(dest.parent))
    os.close(fd)
    temp_path = Path(temp_name)
    try:
        with urllib.request.urlopen(request, timeout=60) as response, temp_path.open("wb") as out:
            total = int(response.headers.get("Content-Length") or 0)
            copied = 0
            while True:
                chunk = response.read(64 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                copied += len(chunk)
                if not quiet and total:
                    pct = 100.0 * copied / total
                    print(f"\r  {copied / 1024:6.1f} / {total / 1024:6.1f} KB  ({pct:5.1f}%)", end="")
        if not quiet and total:
            print()
        if not _looks_like_tflite(temp_path):
            raise RuntimeError(
                "The downloaded file does not look like a TFLite model. "
                "Check your internet connection or proxy and try again."
            )
        os.replace(temp_path, dest)
    except Exception:
        try:
            temp_path.unlink()
        except OSError:
            pass
        raise

    if not quiet:
        print(f"Saved {dest.stat().st_size:,} bytes.")
    return dest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download the SnapVanish segmentation model.")
    parser.add_argument("--dest", default=str(DEFAULT_DEST), help=f"destination path (default: {DEFAULT_DEST})")
    parser.add_argument("--force", action="store_true", help="download even if a valid model exists")
    parser.add_argument("--quiet", action="store_true", help="only print errors")
    args = parser.parse_args(argv)
    try:
        path = download(Path(args.dest), force=args.force, quiet=args.quiet)
    except Exception as exc:
        print(f"Could not download the model: {exc}", file=sys.stderr)
        print(
            "You can also download it manually and save it as models/selfie_segmenter.tflite:\n"
            f"  {MODEL_URL}",
            file=sys.stderr,
        )
        return 1
    if not args.quiet:
        print("Ready. Start SnapVanish with: python -m snapvanish")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
