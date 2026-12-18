"""Vanish renderer: matte compositing, golden dust dissolve and particles."""

from __future__ import annotations

import math

import cv2
import numpy as np

# BGR particle / glow palette (gold, amber, pale gold, warm white).
PARTICLE_COLORS_BGR = (
    (46, 196, 255),
    (28, 150, 255),
    (128, 224, 255),
    (218, 240, 255),
)
GLOW_BGR = np.asarray([40, 198, 255], dtype=np.float32)

# Dissolve sweep: threshold moves from just below 0 to above 1 as progress goes 0 -> 1.
_DISSOLVE_GAIN = 1.18
_DISSOLVE_START = -0.09
_DISSOLVE_FEATHER = 0.045
# Half-width of the warm glow that hugs the dissolving edge (compact bump).
_GLOW_SPAN = 0.096
# In full-frame (backdrop) scenes the person's pixels dissolve this much
# earlier than the room around them, so they turn to dust first.
_PERSON_BIAS = 0.15
_MAX_PARTICLES = 360
_EMIT_RATE = 800.0  # particles per second at the peak of a transition


def make_dissolve_noise(width: int, height: int, seed: int = 7) -> np.ndarray:
    """Blotchy, slightly grainy noise in [0, 1] used for the dust dissolve."""

    rng = np.random.default_rng(seed)
    gw = max(12, width // 22)
    gh = max(8, height // 22)
    coarse = rng.random((gh, gw), dtype=np.float32)
    coarse = cv2.resize(coarse, (width, height), interpolation=cv2.INTER_CUBIC)
    fine = rng.random((height, width), dtype=np.float32)
    noise = 0.70 * coarse + 0.30 * fine
    sigma = max(0.8, 1.4 * width / 1280.0)
    noise = cv2.GaussianBlur(noise, (0, 0), sigma)
    lo, hi = np.percentile(noise, [1.0, 99.0])
    noise = np.clip((noise - lo) / max(float(hi - lo), 1e-6), 0.0, 1.0).astype(np.float32)
    noise.setflags(write=False)
    return noise


class VanishRenderer:
    """Renders the visible / vanished state of a frame.

    ``progress`` is 0.0 when fully visible and 1.0 when fully vanished; it
    eases toward ``target`` over ``transition`` seconds.  ``person_alpha`` is a
    float matte (1 = person, 0 = background).  ``background`` is the scene that
    appears wherever the person is removed.
    """

    def __init__(
        self,
        width: int,
        height: int,
        *,
        transition: float = 0.42,
        start_vanished: bool = False,
        seed: int = 7,
    ) -> None:
        self.width = int(width)
        self.height = int(height)
        self.transition = max(0.0, float(transition))
        self.seed = int(seed)
        self._noise = make_dissolve_noise(self.width, self.height, self.seed)

        self.progress = 1.0 if start_vanished else 0.0
        self.target = self.progress
        self._last_update: float | None = None
        self._last_dt = 0.0
        self._emit_budget = 0.0
        self._particles: list[list[float]] = []
        self._rng = np.random.default_rng(self.seed + 101)

    # -- state ----------------------------------------------------------------

    @property
    def is_vanished(self) -> bool:
        return self.target >= 0.5

    @property
    def is_transitioning(self) -> bool:
        return abs(self.progress - self.target) > 1e-4

    @property
    def state(self) -> str:
        if abs(self.progress - self.target) <= 1e-4:
            return "VANISHED" if self.target >= 0.5 else "VISIBLE"
        return "VANISHING" if self.target > self.progress else "REAPPEARING"

    @property
    def particle_count(self) -> int:
        return len(self._particles)

    def toggle(self) -> bool:
        """Toggle between visible and vanished. Returns True if now vanishing."""

        self.target = 0.0 if self.target >= 0.5 else 1.0
        if self.transition <= 0.0:
            self.progress = self.target
        return self.target >= 0.5

    def set_vanished(self, vanished: bool, *, immediate: bool = False) -> None:
        self.target = 1.0 if vanished else 0.0
        if immediate:
            self.progress = self.target
            self._particles.clear()
            self._emit_budget = 0.0

    def reset(self, *, visible: bool = True) -> None:
        self.progress = 0.0 if visible else 1.0
        self.target = self.progress
        self._last_update = None
        self._last_dt = 0.0
        self._emit_budget = 0.0
        self._particles.clear()

    # -- time -----------------------------------------------------------------

    def advance(self, now: float) -> float:
        """Advance dissolve progress and particles to monotonic time ``now``."""

        if self._last_update is None:
            dt = 0.0
        else:
            dt = float(np.clip(now - self._last_update, 0.0, 0.1))
        self._last_update = float(now)
        self._last_dt = dt

        if self.progress != self.target and dt > 0.0:
            if self.transition <= 0.0:
                self.progress = self.target
            else:
                direction = 1.0 if self.target > self.progress else -1.0
                value = self.progress + direction * dt / self.transition
                if (direction > 0.0 and value >= self.target) or (
                    direction < 0.0 and value <= self.target
                ):
                    value = self.target
                self.progress = float(np.clip(value, 0.0, 1.0))

        self._advance_particles(dt)
        return dt

    def _advance_particles(self, dt: float) -> None:
        if not self._particles:
            return
        if dt <= 0.0:
            return
        scale = self.height / 720.0
        drag = math.exp(-1.7 * dt)
        buoyancy = 28.0 * scale
        alive: list[list[float]] = []
        w, h = self.width, self.height
        for pt in self._particles:
            age = pt[4] + dt
            if age >= pt[5]:
                continue
            vx = pt[2] * drag
            vy = pt[3] * drag - buoyancy * dt
            x = pt[0] + vx * dt
            y = pt[1] + vy * dt
            if x < -12 or x > w + 12 or y < -12 or y > h + 12:
                continue
            pt[0], pt[1], pt[2], pt[3], pt[4] = x, y, vx, vy, age
            alive.append(pt)
        self._particles = alive

    # -- rendering ------------------------------------------------------------

    def render(
        self,
        frame_bgr: np.ndarray,
        person_alpha: np.ndarray,
        background_bgr: np.ndarray,
        now: float | None = None,
        *,
        full_frame: bool = False,
    ) -> np.ndarray:
        """Return the processed BGR frame.

        Pass a monotonic ``now`` (seconds) to advance the animation; callers
        that only want to render a fixed state can omit it.

        ``full_frame`` selects how ``background_bgr`` is used:

        * ``False`` (clean-plate scenes): only the person's matte is replaced
          by the background; the live room around them is kept.
        * ``True`` (backdrop scenes): once vanished the background replaces
          the whole picture, and the room dissolves into it as well.
        """

        if now is not None:
            self.advance(now)

        frame = frame_bgr
        h, w = frame.shape[:2]
        if person_alpha.shape[:2] != (h, w):
            person_alpha = cv2.resize(
                person_alpha.astype(np.float32, copy=False),
                (w, h),
                interpolation=cv2.INTER_LINEAR,
            )
        background = background_bgr
        if background.shape[:2] != (h, w):
            background = cv2.resize(background, (w, h), interpolation=cv2.INTER_AREA)

        p = float(self.progress)
        if p <= 1e-4:
            if not self._particles:
                return frame
            # Let leftover dust finish fading over the visible image.
            out = frame.copy()
            return self._draw_particles(out)

        if p >= 1.0 - 1e-4:
            if full_frame:
                out = background.copy()
            else:
                out = self._composite(frame, background, person_alpha)
            return self._draw_particles(out) if self._particles else out

        # --- mid-dissolve ----------------------------------------------------
        noise = self._noise_for(h, w)
        th = p * _DISSOLVE_GAIN + _DISSOLVE_START
        if full_frame:
            # Bias the dissolve field so the person turns to dust first and
            # the room itself melts into the backdrop right behind them.
            field = noise - _PERSON_BIAS * person_alpha
            removed = self._dissolve_removed(field, th)
            out = self._composite(frame, background, removed)
        else:
            # Clean plate: only the person's matte dissolves, the live room
            # around them stays.
            field = noise
            removed = self._dissolve_removed(field, th)
            out = self._composite(frame, background, person_alpha * removed)

        bump = 4.0 * p * (1.0 - p)
        edge = self._glow_edge(field, th, person_alpha)
        self._emit_particles(edge, person_alpha, bump)

        glow_strength = 0.62 * bump
        if glow_strength > 0.01:
            glow_u8 = (edge[..., None] * (GLOW_BGR * glow_strength)).astype(np.uint8)
            cv2.add(out, glow_u8, dst=out)

        self._draw_particles(out)
        return out

    @staticmethod
    def _dissolve_removed(field: np.ndarray, th: float) -> np.ndarray:
        """Per-pixel "already dissolved" weight (0 = kept, 1 = gone).

        Pixels dissolve once the sweep threshold ``th`` passes their field
        value; the feather band gives the wipe a soft edge.  Written with
        in-place ops and only two temporaries because it touches every pixel
        of every transition frame.
        """

        t = np.subtract(field, th - _DISSOLVE_FEATHER, dtype=np.float32)
        t *= 1.0 / (2.0 * _DISSOLVE_FEATHER)
        np.clip(t, 0.0, 1.0, out=t)
        square = t * t
        t *= -2.0
        t += 3.0
        t *= square  # t = smoothstep(0, 1, t)
        np.subtract(1.0, t, out=t)
        return t

    @staticmethod
    def _glow_edge(field: np.ndarray, th: float, person_alpha: np.ndarray) -> np.ndarray:
        """Warm glow hugging the dissolve front, limited to the person's matte.

        A compact bell ``(1 - (d/span)^2)^2`` stands in for a Gaussian: almost
        the same look, a fraction of the cost on full-HD frames.
        """

        u = cv2.absdiff(field, float(th))
        cv2.multiply(u, 1.0 / _GLOW_SPAN, dst=u)
        cv2.multiply(u, u, dst=u)
        cv2.subtract(1.0, u, dst=u)
        cv2.max(u, 0.0, dst=u)
        cv2.multiply(u, u, dst=u)
        return cv2.multiply(u, person_alpha, dst=u)

    @staticmethod
    def _composite(frame: np.ndarray, background: np.ndarray, alpha: np.ndarray) -> np.ndarray:
        """Blend ``frame`` over ``background`` using a per-pixel matte."""

        h, w = frame.shape[:2]
        mask = alpha > 0.004
        coverage = float(mask.mean())
        if coverage <= 0.0:
            return frame.copy()
        if coverage >= 0.55:
            # Most of the matte is active (whole-frame dissolve): blending the
            # full frame is cheaper than hunting for a bounding box.
            a = np.ascontiguousarray(alpha, dtype=np.float32)
            return cv2.blendLinear(frame, background, 1.0 - a, a)

        ys, xs = np.nonzero(mask)
        y0 = max(0, int(ys.min()) - 2)
        y1 = min(h, int(ys.max()) + 3)
        x0 = max(0, int(xs.min()) - 2)
        x1 = min(w, int(xs.max()) + 3)
        out = frame.copy()
        a = np.ascontiguousarray(alpha[y0:y1, x0:x1], dtype=np.float32)
        out[y0:y1, x0:x1] = cv2.blendLinear(
            frame[y0:y1, x0:x1], background[y0:y1, x0:x1], 1.0 - a, a
        )
        return out

    # -- dust particles -------------------------------------------------------

    def _emit_particles(self, edge: np.ndarray, person_alpha: np.ndarray, bump: float) -> None:
        dt = self._last_dt
        if dt <= 0.0 or bump <= 0.04 or len(self._particles) >= _MAX_PARTICLES:
            return
        if float(person_alpha.max(initial=0.0)) < 0.15:
            return

        self._emit_budget += _EMIT_RATE * bump * dt
        n = int(self._emit_budget)
        if n <= 0:
            return
        self._emit_budget -= n
        n = min(n, _MAX_PARTICLES - len(self._particles), 24)

        h, w = edge.shape[:2]
        scale = h / 720.0
        rng = self._rng

        # Person centroid so dust drifts outward as well as upward.
        sample = person_alpha[::8, ::8] > 0.2
        if np.any(sample):
            ys, xs = np.nonzero(sample)
            cx = float(xs.mean()) * 8.0
            cy = float(ys.mean()) * 8.0
        else:
            cx, cy = w * 0.5, h * 0.5

        made = 0
        for _ in range(n * 36):
            if made >= n:
                break
            x = int(rng.integers(0, w))
            y = int(rng.integers(0, h))
            prob = float(edge[y, x])
            if prob <= 0.04 or rng.random() > min(1.0, prob * 1.7):
                continue
            dx = (x - cx) / max(w, 1)
            dy = (y - cy) / max(h, 1)
            vx = dx * 190.0 * scale + float(rng.normal(0.0, 36.0 * scale))
            vy = dy * 120.0 * scale + float(rng.normal(-22.0 * scale, 32.0 * scale))
            life = float(rng.uniform(0.45, 1.00))
            size = float(rng.uniform(0.9, 2.6)) * scale
            color_idx = int(rng.integers(0, len(PARTICLE_COLORS_BGR)))
            self._particles.append(
                [float(x) + float(rng.uniform(-1.0, 1.0)), float(y), vx, vy, 0.0, life, size, color_idx]
            )
            made += 1

    def _draw_particles(self, out: np.ndarray) -> np.ndarray:
        if not self._particles:
            return out
        overlay = np.zeros_like(out)
        for x, y, vx, vy, age, life, size, color_idx in self._particles:
            fade = max(0.0, 1.0 - age / max(life, 1e-3))
            fade = fade * fade
            base = PARTICLE_COLORS_BGR[int(color_idx)]
            color = (int(base[0] * fade), int(base[1] * fade), int(base[2] * fade))
            ix, iy = int(round(x)), int(round(y))
            tail_x = int(round(x - vx * 0.030))
            tail_y = int(round(y - vy * 0.030))
            thickness = 1 if size < 2.2 else 2
            if (ix, iy) != (tail_x, tail_y):
                cv2.line(overlay, (tail_x, tail_y), (ix, iy), color, thickness, cv2.LINE_AA)
            cv2.circle(
                overlay,
                (ix, iy),
                max(1, int(round(size))),
                color,
                -1,
                cv2.LINE_AA,
            )
        cv2.add(out, overlay, dst=out)
        return out

    def _noise_for(self, h: int, w: int) -> np.ndarray:
        if self._noise.shape[:2] != (h, w):
            self._noise = make_dissolve_noise(w, h, self.seed)
        return self._noise
