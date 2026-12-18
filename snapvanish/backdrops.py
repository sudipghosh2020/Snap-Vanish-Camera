"""Procedurally generated virtual backdrops.

No binary assets are needed: each backdrop is painted from gradients, glows,
bokeh and film grain with NumPy/OpenCV, then cached.  They are used as stylish
fallbacks before a clean plate has been captured (or whenever the user cycles
to them with M).
"""

from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np

BACKDROP_NAMES = ("aurora", "midnight", "sunset")

BACKDROP_LABELS = {
    "aurora": "Aurora",
    "midnight": "Midnight",
    "sunset": "Sunset",
}


def _rgb(r: int, g: int, b: int) -> np.ndarray:
    """Return an RGB float triple in 0..1 for easy blending."""

    return np.asarray([r, g, b], dtype=np.float32) / 255.0


def _vertical_gradient(h: int, w: int, stops: list[tuple[float, tuple[int, int, int]]]) -> np.ndarray:
    """Interpolate vertical color stops; returns float RGB (h, w, 3)."""

    y = np.linspace(0.0, 1.0, h, dtype=np.float32)
    pos = np.asarray([p for p, _ in stops], dtype=np.float32)
    cols = np.stack([_rgb(*c) for _, c in stops], axis=0)
    out = np.empty((h, 3), dtype=np.float32)
    for ch in range(3):
        out[:, ch] = np.interp(y, pos, cols[:, ch])
    return np.repeat(out[:, None, :], w, axis=1)


def _add_glow(
    canvas: np.ndarray,
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    color: tuple[int, int, int],
    strength: float,
) -> None:
    """Add a soft elliptical radial glow (coordinates in 0..1)."""

    h, w = canvas.shape[:2]
    x = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    y = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    d = ((x - cx) / max(rx, 1e-4)) ** 2 + ((y - cy) / max(ry, 1e-4)) ** 2
    g = np.exp(-d * 1.8).astype(np.float32)
    canvas += g[..., None] * _rgb(*color) * float(strength)


def _add_bokeh(
    canvas: np.ndarray,
    rng: np.random.Generator,
    *,
    count: int,
    colors: list[tuple[int, int, int]],
    radius_range: tuple[float, float],
    alpha_range: tuple[float, float],
    blur: float = 6.0,
    y_range: tuple[float, float] = (0.0, 1.0),
    x_range: tuple[float, float] = (0.0, 1.0),
) -> None:
    """Blend soft out-of-focus light discs into the canvas."""

    h, w = canvas.shape[:2]
    layer = np.zeros((h, w, 3), dtype=np.float32)
    for _ in range(count):
        cx = rng.uniform(*x_range) * w
        cy = rng.uniform(*y_range) * h
        r = rng.uniform(*radius_range) * h
        color = _rgb(*colors[int(rng.integers(0, len(colors)))])
        alpha = rng.uniform(*alpha_range)
        cv2.circle(layer, (int(cx), int(cy)), max(1, int(r)), color.tolist(), -1, cv2.LINE_AA)
        # Slightly brighter rim gives that photographic bokeh look.
        cv2.circle(layer, (int(cx), int(cy)), max(1, int(r)), color.tolist(), max(1, int(r * 0.06)), cv2.LINE_AA)
    if blur > 0:
        layer = cv2.GaussianBlur(layer, (0, 0), blur * h / 720.0)
    # Soft-light-ish additive blend keeps the background from blowing out.
    canvas += layer * 0.55


def _finish(canvas: np.ndarray, width: int, height: int, seed: int, vignette: float = 0.38) -> np.ndarray:
    """Resize, tone, vignette, grain and convert to BGR uint8."""

    h, w = canvas.shape[:2]
    if (w, h) != (width, height):
        canvas = cv2.resize(canvas, (width, height), interpolation=cv2.INTER_CUBIC)

    # Vignette.
    y = np.linspace(-1.0, 1.0, height, dtype=np.float32)[:, None]
    x = np.linspace(-1.0, 1.0, width, dtype=np.float32)[None, :]
    r2 = x * x + y * y
    vig = 1.0 - vignette * np.clip((r2 - 0.35) / 1.65, 0.0, 1.0) ** 1.4
    canvas = canvas * vig[..., None]

    # Gentle grain breaks up banding on smooth gradients.
    canvas = np.clip(canvas, 0.0, 1.0)
    grain = np.random.default_rng(seed + 17).normal(0.0, 0.010, (height, width, 1)).astype(np.float32)
    canvas = np.clip(canvas + grain, 0.0, 1.0)
    rgb8 = (canvas * 255.0 + 0.5).astype(np.uint8)
    return cv2.cvtColor(rgb8, cv2.COLOR_RGB2BGR)


def _paint_midnight(w: int, h: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    c = _vertical_gradient(
        h,
        w,
        [(0.0, (6, 9, 26)), (0.45, (14, 17, 52)), (0.78, (30, 20, 68)), (1.0, (8, 10, 24))],
    )
    _add_glow(c, 0.74, 0.30, 0.46, 0.52, (88, 60, 205), 0.58)
    _add_glow(c, 0.16, 0.72, 0.50, 0.44, (24, 112, 150), 0.50)
    _add_glow(c, 0.88, 0.86, 0.30, 0.30, (255, 170, 88), 0.16)
    _add_bokeh(
        c,
        rng,
        count=22,
        colors=[(110, 90, 255), (50, 170, 230), (255, 190, 110), (150, 120, 255)],
        radius_range=(0.010, 0.070),
        alpha_range=(0.025, 0.11),
        blur=14.0,
    )
    # Tiny star-like specks.
    for _ in range(90):
        x = int(rng.uniform(0.02, 0.98) * w)
        y = int(rng.uniform(0.02, 0.78) * h)
        b = rng.uniform(0.20, 0.65)
        cv2.circle(c, (x, y), int(rng.integers(1, 3)), (b, b, b * 1.08), -1, cv2.LINE_AA)
    return _finish(c, w, h, seed)


def _paint_aurora(w: int, h: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    c = _vertical_gradient(
        h,
        w,
        [(0.0, (3, 8, 20)), (0.46, (5, 18, 38)), (0.82, (8, 28, 42)), (1.0, (3, 8, 18))],
    )
    x = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    y = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]

    def curtain(
        offset: float,
        amp: float,
        freq: float,
        phase: float,
        width: float,
        color: tuple[int, int, int],
        strength: float,
    ) -> None:
        center = offset + amp * np.sin(freq * x * 6.283 + phase)
        center = center + 0.045 * np.sin((freq * 2.7) * x * 6.283 + phase * 1.9)
        dist = y - center
        band = np.exp(-((dist / width) ** 2))
        rays = 0.62 + 0.38 * np.sin(x * 41.0 + phase * 4.0 + y * 9.0)
        # Curtains fade downward like real aurora.
        falloff = np.clip(1.0 - (y - center) * 1.15, 0.25, 1.0)
        c_local = band * rays * falloff * strength
        c[:] += c_local[..., None] * _rgb(*color)

    curtain(0.34, 0.085, 1.00, 0.4, 0.085, (36, 255, 170), 0.72)
    curtain(0.44, 0.100, 0.80, 2.1, 0.105, (36, 190, 245), 0.52)
    curtain(0.55, 0.090, 1.25, 4.0, 0.100, (150, 78, 255), 0.55)
    curtain(0.63, 0.075, 0.65, 1.2, 0.070, (40, 240, 190), 0.35)

    _add_glow(c, 0.20, 0.18, 0.40, 0.35, (20, 70, 120), 0.22)
    _add_glow(c, 0.86, 0.50, 0.34, 0.44, (92, 40, 170), 0.28)

    # A calm dark ridge at the bottom adds depth.
    ridge = 0.875 + 0.035 * np.sin(x * 6.2 + 0.8) + 0.018 * np.sin(x * 15.0)
    below = (y > ridge).astype(np.float32)
    ridge_soft = np.clip((y - ridge) / 0.015, 0.0, 1.0)
    c[:] = c * (1.0 - 0.82 * ridge_soft[..., None]) + _rgb(4, 12, 22) * (0.82 * ridge_soft[..., None])

    _add_bokeh(
        c,
        rng,
        count=14,
        colors=[(70, 240, 210), (120, 150, 255), (180, 110, 255)],
        radius_range=(0.006, 0.035),
        alpha_range=(0.025, 0.09),
        blur=10.0,
        y_range=(0.1, 0.8),
    )
    for _ in range(90):
        px = int(rng.uniform(0.02, 0.98) * w)
        py = int(rng.uniform(0.02, 0.70) * h)
        b = rng.uniform(0.22, 0.72)
        cv2.circle(c, (px, py), int(rng.integers(1, 3)), (b * 0.92, b, b), -1, cv2.LINE_AA)
    return _finish(c, w, h, seed, vignette=0.42)


def _paint_sunset(w: int, h: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    c = _vertical_gradient(
        h,
        w,
        [
            (0.0, (22, 14, 52)),
            (0.30, (64, 28, 84)),
            (0.55, (156, 54, 96)),
            (0.72, (242, 132, 82)),
            (0.84, (255, 178, 96)),
            (1.0, (34, 16, 36)),
        ],
    )
    _add_glow(c, 0.68, 0.70, 0.28, 0.34, (255, 205, 120), 0.62)
    _add_glow(c, 0.68, 0.70, 0.09, 0.11, (255, 245, 205), 0.85)
    _add_glow(c, 0.12, 0.22, 0.40, 0.32, (60, 70, 200), 0.28)

    _add_bokeh(
        c,
        rng,
        count=24,
        colors=[(255, 190, 130), (255, 140, 150), (255, 220, 170)],
        radius_range=(0.010, 0.065),
        alpha_range=(0.04, 0.15),
        blur=8.0,
        y_range=(0.05, 0.62),
    )

    x = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    y = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]

    # Layered dusk hills in the lower third.
    for ridge_y, amp, freq, phase, color, softness in (
        (0.800, 0.030, 1.20, 0.4, (104, 42, 88), 0.020),
        (0.845, 0.045, 0.95, 2.2, (62, 24, 66), 0.014),
        (0.905, 0.035, 1.55, 4.1, (30, 13, 40), 0.010),
    ):
        ridge = ridge_y + amp * np.sin(freq * x * 6.283 + phase) + amp * 0.4 * np.sin(freq * 2.3 * x * 6.283 + phase * 2.0)
        blend = np.clip((y - ridge) / softness, 0.0, 1.0)
        blend = blend * blend * (3.0 - 2.0 * blend)
        c[:] = c * (1.0 - blend[..., None]) + _rgb(*color) * blend[..., None]

    # Warm reflection streaks on the "water" at the bottom.
    water_y = 0.86
    stripe = np.exp(-(((y - water_y) / 0.035) ** 2)) * (0.5 + 0.5 * np.sin(x * 120.0 + y * 140.0))
    c[:] += stripe[..., None] * _rgb(255, 170, 105) * 0.10

    return _finish(c, w, h, seed, vignette=0.34)


_PAINTERS = {
    "aurora": lambda w, h, seed: _paint_aurora(w, h, seed),
    "midnight": lambda w, h, seed: _paint_midnight(w, h, seed),
    "sunset": lambda w, h, seed: _paint_sunset(w, h, seed),
}

_SEEDS = {"aurora": 11, "midnight": 23, "sunset": 37}


@lru_cache(maxsize=12)
def make_backdrop(name: str, width: int = 1280, height: int = 720) -> np.ndarray:
    """Return a cached BGR uint8 backdrop of ``name`` at ``width`` x ``height``.

    The returned array is read-only from the caller's point of view; copy it
    before drawing on it.
    """

    key = str(name).strip().lower()
    if key not in _PAINTERS:
        raise ValueError(f"Unknown backdrop '{name}'. Choose from: {', '.join(BACKDROP_NAMES)}.")
    width = max(64, int(width))
    height = max(64, int(height))
    # Paint at full resolution so fine details (stars, grain) stay crisp.
    img = _PAINTERS[key](width, height, _SEEDS[key])
    img.setflags(write=False)
    return img


def save_backdrops(directory, width: int = 1280, height: int = 720) -> list:
    """Write the three built-in backdrops to ``directory``; returns file paths."""

    from pathlib import Path

    out_dir = Path(directory)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in BACKDROP_NAMES:
        path = out_dir / f"{name}.jpg"
        ok = cv2.imwrite(str(path), make_backdrop(name, width, height), [cv2.IMWRITE_JPEG_QUALITY, 92])
        if not ok:
            raise OSError(f"Could not write {path}")
        paths.append(path)
    return paths
