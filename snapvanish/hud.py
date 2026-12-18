"""Preview HUD drawn over the mirrored camera image.

Everything here is pure OpenCV drawing, so it works in any window without a
GUI toolkit.  Use :func:`render_hud` on an already-mirrored preview frame.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_BRAND = cv2.FONT_HERSHEY_DUPLEX

# BGR palette
WHITE = (245, 244, 240)
SOFT_WHITE = (220, 222, 224)
MUTED = (170, 174, 180)
DIM = (120, 124, 130)
PANEL = (24, 21, 18)        # deep warm charcoal
PANEL_2 = (54, 48, 42)
BLACK = (8, 7, 6)
GOLD = (64, 198, 255)
GOLD_SOFT = (36, 132, 190)
GOLD_TINT = (28, 46, 62)
GREEN = (118, 226, 138)
RED = (92, 92, 242)
RED_TINT = (38, 28, 46)
AMBER = (72, 178, 255)
TRACK = (70, 64, 58)


@dataclass
class HudState:
    """Everything the HUD needs to know for one frame."""

    renderer_state: str = "VISIBLE"   # VISIBLE | VANISHING | VANISHED | REAPPEARING
    scene_label: str = "Clean plate"
    cleanplate_missing: bool = False

    cam_enabled: bool = True
    cam_online: bool = False
    cam_label: str = "OBS Virtual Camera"
    cam_message: str | None = None

    mic_enabled: bool = True
    mic_error: str | None = None
    mic_level: float = 0.0
    mic_threshold: float = 0.66
    sensitivity: str = "medium"
    double_snap: bool = False

    recording: bool = False
    show_help: bool = True
    capturing: bool = False
    capture_progress: float = 0.0
    capture_countdown: float = 0.0
    toast: str | None = None
    toast_kind: str = "info"          # info | snap | good | warn | error


# ---------------------------------------------------------------------------
# Drawing primitives
# ---------------------------------------------------------------------------


def _font_scale(base: float, k: float) -> float:
    return float(base * k)


def _thickness(k: float, base: int = 1) -> int:
    return max(1, int(round(base * min(max(k, 0.75), 1.6))))


def _text_width(text: str, scale: float, thickness: int = 1, font: int = FONT) -> int:
    return int(cv2.getTextSize(text, font, scale, thickness)[0][0])


def _text_height(text: str, scale: float, thickness: int = 1, font: int = FONT) -> int:
    return int(cv2.getTextSize(text, font, scale, thickness)[0][1])


def _put_text(
    img: np.ndarray,
    text: str,
    org: tuple[int, int],
    scale: float,
    color: tuple[int, int, int],
    thickness: int = 1,
    *,
    font: int = FONT,
    center: bool = False,
    shadow: bool = False,
) -> tuple[int, int, int, int]:
    """Draw text; returns (x, y_top, width, height)."""

    x, y = int(round(org[0])), int(round(org[1]))
    tw, th = cv2.getTextSize(text, font, scale, thickness)[0]
    if center:
        x -= tw // 2
    if shadow:
        cv2.putText(
            img, text, (x + 1, y + 1), font, scale, (10, 10, 10), thickness, cv2.LINE_AA
        )
    cv2.putText(img, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)
    return x, y - th, int(tw), int(th)


def _draw_round_rect(
    target: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    r: int,
    color: tuple[int, int, int],
    thickness: int = -1,
) -> None:
    """Draw a rounded rectangle on ``target``. Caller handles alpha blending."""

    x, y, w, h = int(x), int(y), int(w), int(h)
    if w <= 0 or h <= 0:
        return
    r = int(max(0, min(r, w // 2, h // 2)))
    if thickness < 0:
        if r == 0:
            cv2.rectangle(target, (x, y), (x + w - 1, y + h - 1), color, -1)
            return
        if w - 2 * r > 0:
            cv2.rectangle(target, (x + r, y), (x + w - r - 1, y + h - 1), color, -1)
        if h - 2 * r > 0:
            cv2.rectangle(target, (x, y + r), (x + w - 1, y + h - r - 1), color, -1)
        cv2.circle(target, (x + r, y + r), r, color, -1, cv2.LINE_AA)
        cv2.circle(target, (x + w - r - 1, y + r), r, color, -1, cv2.LINE_AA)
        cv2.circle(target, (x + r, y + h - r - 1), r, color, -1, cv2.LINE_AA)
        cv2.circle(target, (x + w - r - 1, y + h - r - 1), r, color, -1, cv2.LINE_AA)
        return

    # Outline
    if r == 0:
        cv2.rectangle(target, (x, y), (x + w - 1, y + h - 1), color, thickness, cv2.LINE_AA)
        return
    cv2.line(target, (x + r, y), (x + w - r - 1, y), color, thickness, cv2.LINE_AA)
    cv2.line(target, (x + r, y + h - 1), (x + w - r - 1, y + h - 1), color, thickness, cv2.LINE_AA)
    cv2.line(target, (x, y + r), (x, y + h - r - 1), color, thickness, cv2.LINE_AA)
    cv2.line(target, (x + w - 1, y + r), (x + w - 1, y + h - r - 1), color, thickness, cv2.LINE_AA)
    cv2.ellipse(target, (x + r, y + r), (r, r), 0, 180, 270, color, thickness, cv2.LINE_AA)
    cv2.ellipse(target, (x + w - r - 1, y + r), (r, r), 0, 270, 360, color, thickness, cv2.LINE_AA)
    cv2.ellipse(
        target, (x + w - r - 1, y + h - r - 1), (r, r), 0, 0, 90, color, thickness, cv2.LINE_AA
    )
    cv2.ellipse(target, (x + r, y + h - r - 1), (r, r), 0, 90, 180, color, thickness, cv2.LINE_AA)


def _panel(
    img: np.ndarray,
    x: float,
    y: float,
    w: float,
    h: float,
    r: float,
    color: tuple[int, int, int],
    alpha: float = 0.80,
    *,
    outline: tuple[int, int, int] | None = None,
    outline_thickness: int = 1,
) -> None:
    """Blend a rounded rectangle panel onto ``img`` inside its own ROI."""

    x, y, w, h, r = int(round(x)), int(round(y)), int(round(w)), int(round(h)), int(round(r))
    ih, iw = img.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(iw, x + w), min(ih, y + h)
    if x1 <= x0 or y1 <= y0:
        return
    roi = img[y0:y1, x0:x1]
    lx, ly = x - x0, y - y0
    alpha = float(np.clip(alpha, 0.0, 1.0))
    if alpha >= 0.999:
        _draw_round_rect(roi, lx, ly, w, h, r, color, -1)
        if outline is not None:
            _draw_round_rect(roi, lx, ly, w, h, r, outline, outline_thickness)
        return
    overlay = roi.copy()
    _draw_round_rect(overlay, lx, ly, w, h, r, color, -1)
    if outline is not None:
        _draw_round_rect(overlay, lx, ly, w, h, r, outline, outline_thickness)
    img[y0:y1, x0:x1] = cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0)


def _bar(
    img: np.ndarray,
    x: float,
    y: float,
    w: float,
    h: float,
    fraction: float,
    color: tuple[int, int, int],
) -> None:
    """Opaque rounded progress bar inside an already drawn panel."""

    x_i, y_i, w_i, h_i = int(round(x)), int(round(y)), int(round(w)), int(round(h))
    fraction = float(np.clip(fraction, 0.0, 1.0))
    r = max(1, h_i // 2)
    _draw_round_rect(img, x_i, y_i, w_i, h_i, r, TRACK, -1)
    fw = int(round(w_i * fraction))
    if fw >= 2:
        fw = max(fw, min(w_i, h_i))
        _draw_round_rect(img, x_i, y_i, fw, h_i, r, color, -1)


def _wrap_text(text: str, scale: float, thickness: int, max_width: int) -> list[str]:
    lines: list[str] = []
    current = ""
    for word in text.split():
        trial = f"{current} {word}".strip()
        if not current or _text_width(trial, scale, thickness) <= max_width:
            current = trial
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


# ---------------------------------------------------------------------------
# HUD sections
# ---------------------------------------------------------------------------


def _draw_brand(img: np.ndarray, state: HudState, k: float) -> tuple[int, int, int, int]:
    pad_x = 24.0 * k
    top = 20.0 * k
    panel_h = 66.0 * k
    panel_w = 306.0 * k
    _panel(img, pad_x, top, panel_w, panel_h, 17 * k, PANEL, 0.80, outline=PANEL_2, outline_thickness=1)

    # Gold sparkle badge
    badge = 36.0 * k
    bx = int(round(pad_x + 15 * k))
    by = int(round(top + (panel_h - badge) / 2))
    _draw_round_rect(img, bx, by, int(round(badge)), int(round(badge)), int(12 * k), GOLD, -1)
    cx, cy = bx + badge / 2.0, by + badge / 2.0
    R, r = 10.5 * k, 2.7 * k
    pts = np.array(
        [
            [cx, cy - R],
            [cx + r, cy - r],
            [cx + R, cy],
            [cx + r, cy + r],
            [cx, cy + R],
            [cx - r, cy + r],
            [cx - R, cy],
            [cx - r, cy - r],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(img, [pts], PANEL, cv2.LINE_AA)

    tx = int(round(pad_x + 62 * k))
    ty = int(round(top + 32 * k))
    brand_scale = _font_scale(0.62, k)
    brand_th = _thickness(k, 1)
    _put_text(img, "SNAP", (tx, ty), brand_scale, WHITE, brand_th, font=FONT_BRAND)
    snap_w = _text_width("SNAP", brand_scale, brand_th, FONT_BRAND)
    _put_text(
        img, "VANISH", (tx + snap_w + 2 * k, ty), brand_scale, GOLD, brand_th, font=FONT_BRAND
    )

    rstate = state.renderer_state
    if rstate == "VISIBLE":
        dot, label, sub = GREEN, "VISIBLE", "snap to vanish"
    elif rstate == "VANISHED":
        dot, label, sub = GOLD, "VANISHED", "snap to return"
    elif rstate == "VANISHING":
        dot, label, sub = GOLD, "VANISHING", "into golden dust..."
    else:
        dot, label, sub = GREEN, "REAPPEARING", "back in a flash"

    sy = int(round(top + 53 * k))
    scale_s = _font_scale(0.41, k)
    dot_r = max(2, int(round(3.5 * k)))
    dot_x = int(round(tx + dot_r + 1 * k))
    dot_y = int(round(sy - 4.5 * k))
    cv2.circle(img, (dot_x, dot_y), dot_r, dot, -1, cv2.LINE_AA)
    lx = dot_x + dot_r + 7 * k
    _, _, lw, _ = _put_text(img, label, (lx, sy), scale_s, dot, _thickness(k, 1))
    _put_text(img, f"  /  {sub}", (lx + lw, sy), scale_s, MUTED, _thickness(k, 1))
    return int(pad_x), int(top), int(panel_w), int(panel_h)


def _draw_chip(
    img: np.ndarray,
    right_x: float,
    y: float,
    label: str,
    value: str,
    k: float,
    *,
    dot_color: tuple[int, int, int] | None = GOLD,
    value_color: tuple[int, int, int] = WHITE,
    height: float = 34.0,
) -> float:
    """Right-aligned pill with a tiny label, optional dot and a value."""

    h = height * k
    pad = 13.0 * k
    scale_l = _font_scale(0.36, k)
    scale_v = _font_scale(0.46, k)
    th = _thickness(k, 1)
    lw = _text_width(label, scale_l, th)
    vw = _text_width(value, scale_v, th)
    dot_space = 13.0 * k if dot_color is not None else 0.0
    gap = 7.0 * k
    w = pad * 2 + dot_space + lw + gap + vw
    x = right_x - w
    _panel(img, x, y, w, h, h / 2.0, PANEL, 0.78, outline=PANEL_2, outline_thickness=1)
    cy = y + h / 2.0
    text_y = int(round(cy + _text_height("Ag", scale_v, th) / 2.0))
    if dot_color is not None:
        cv2.circle(
            img,
            (int(round(x + pad + 3.5 * k)), int(round(cy))),
            max(2, int(round(3.5 * k))),
            dot_color,
            -1,
            cv2.LINE_AA,
        )
    lx = int(round(x + pad + dot_space))
    _put_text(img, label, (lx, text_y), scale_l, MUTED, th)
    _put_text(img, value, (lx + lw + gap, text_y), scale_v, value_color, th)
    return x


def _draw_center_pill(
    img: np.ndarray,
    cx: float,
    y: float,
    text: str,
    k: float,
    *,
    color: tuple[int, int, int],
    fill: tuple[int, int, int] = PANEL,
    fill_alpha: float = 0.86,
    outline: tuple[int, int, int] | None = None,
    height: float = 38.0,
    scale: float = 0.50,
    dot_color: tuple[int, int, int] | None = None,
) -> float:
    h = height * k
    th = _thickness(k, 1)
    fs = _font_scale(scale, k)
    tw = _text_width(text, fs, th)
    pad = 20.0 * k
    dot_space = 14.0 * k if dot_color is not None else 0.0
    w = pad * 2 + tw + dot_space
    x = cx - w / 2.0
    _panel(img, x, y, w, h, h / 2.0, fill, fill_alpha, outline=outline, outline_thickness=1)
    cy = y + h / 2.0
    ty = int(round(cy + _text_height("Ag", fs, th) / 2.0))
    if dot_color is not None:
        cv2.circle(
            img,
            (int(round(x + pad + 3.5 * k)), int(round(cy))),
            max(2, int(round(3.5 * k))),
            dot_color,
            -1,
            cv2.LINE_AA,
        )
    _put_text(img, text, (int(round(x + pad + dot_space)), ty), fs, color, th)
    return h


def _draw_top_center(img: np.ndarray, state: HudState, k: float) -> None:
    w = img.shape[1]
    cx = w / 2.0
    y = 22.0 * k

    if state.cleanplate_missing:
        h = _draw_center_pill(
            img,
            cx,
            y,
            "Press C, then step out of frame to capture your empty room",
            k,
            color=SOFT_WHITE,
            fill=GOLD_TINT,
            fill_alpha=0.88,
            outline=GOLD_SOFT,
            dot_color=GOLD,
            scale=0.48,
        )
        y += h + 10.0 * k

    if state.toast:
        kind = state.toast_kind
        if kind == "snap":
            _draw_center_pill(
                img, cx, y, state.toast, k, color=PANEL, fill=GOLD, fill_alpha=0.96, scale=0.52
            )
        elif kind == "good":
            _draw_center_pill(
                img, cx, y, state.toast, k, color=SOFT_WHITE, fill=PANEL, fill_alpha=0.88,
                outline=GREEN, dot_color=GREEN, scale=0.48,
            )
        elif kind == "warn":
            _draw_center_pill(
                img, cx, y, state.toast, k, color=SOFT_WHITE, fill=PANEL, fill_alpha=0.88,
                outline=GOLD_SOFT, dot_color=GOLD, scale=0.48,
            )
        elif kind == "error":
            _draw_center_pill(
                img, cx, y, state.toast, k, color=SOFT_WHITE, fill=RED_TINT, fill_alpha=0.90,
                outline=RED, dot_color=RED, scale=0.46,
            )
        else:
            _draw_center_pill(
                img, cx, y, state.toast, k, color=SOFT_WHITE, fill=PANEL, fill_alpha=0.86,
                outline=PANEL_2, dot_color=GOLD, scale=0.48,
            )


def _draw_audio_panel(img: np.ndarray, state: HudState, k: float, bottom_y: float) -> None:
    x = 22.0 * k
    h = 46.0 * k
    w = 326.0 * k
    y = bottom_y - h
    _panel(img, x, y, w, h, 13 * k, PANEL, 0.78, outline=PANEL_2, outline_thickness=1)

    th = _thickness(k, 1)
    active = state.mic_enabled and not state.mic_error
    if active:
        label = "SNAP SENSOR"
        right = state.sensitivity.upper()
        if state.double_snap:
            right = "DOUBLE  /  " + right
        scale_top = _font_scale(0.35, k)
        top_y = int(round(y + 18.5 * k))
        _put_text(img, label, (int(x + 14 * k), top_y), scale_top, MUTED, th)
        rw = _text_width(right, scale_top, th)
        _put_text(
            img,
            right,
            (int(x + w - 14 * k - rw), top_y),
            scale_top,
            GOLD if state.mic_level >= state.mic_threshold else DIM,
            th,
        )

        bar_x = x + 14 * k
        bar_w = w - 28 * k
        bar_y = y + 27 * k
        bar_h = 9.0 * k
        _draw_round_rect(img, int(bar_x), int(bar_y), int(bar_w), max(2, int(bar_h)), max(1, int(bar_h // 2)), TRACK, -1)
        frac = float(np.clip(state.mic_level, 0.0, 1.0))
        fill_w = int(round(bar_w * frac))
        if fill_w >= 2:
            fill_w = max(fill_w, max(2, int(bar_h)))
            hot = state.mic_level >= state.mic_threshold
            _draw_round_rect(
                img, int(bar_x), int(bar_y), fill_w, max(2, int(bar_h)), max(1, int(bar_h // 2)),
                GOLD if hot else (86, 140, 186), -1,
            )
        # Threshold tick
        tick_x = int(round(bar_x + bar_w * float(np.clip(state.mic_threshold, 0.0, 1.0))))
        tick_y0 = int(round(bar_y - 3 * k))
        tick_y1 = int(round(bar_y + bar_h + 3 * k))
        cv2.line(img, (tick_x, tick_y0), (tick_x, tick_y1), WHITE, max(1, int(round(1.5 * k))), cv2.LINE_AA)
    else:
        label = "MIC OFF"
        top_y = int(round(y + 19.5 * k))
        _put_text(img, label, (int(x + 14 * k), top_y), _font_scale(0.37, k), AMBER, th)
        note = "Manual mode: SPACE to vanish / return"
        if state.mic_error:
            note = "Mic unavailable  /  SPACE toggles manually"
        _put_text(
            img,
            note,
            (int(x + 14 * k), int(round(y + 36 * k))),
            _font_scale(0.35, k),
            MUTED,
            th,
        )


def _draw_controls_bar(img: np.ndarray, k: float, h: int, w: int) -> None:
    bar_h = 36.0 * k
    y0 = int(round(h - bar_h))
    overlay = img[y0:h].copy()
    overlay[:] = BLACK
    img[y0:h] = cv2.addWeighted(overlay, 0.58, img[y0:h], 0.42, 0)
    cv2.line(img, (0, y0), (w, y0), (54, 50, 46), 1)

    hints = [
        ("SPACE", "Vanish"),
        ("C", "Clean plate"),
        ("M", "Scene"),
        ("[  ]", "Sensitivity"),
        ("F", "Fullscreen"),
        ("H", "Help"),
        ("Q", "Quit"),
    ]
    scale = _font_scale(0.42, k)
    th = _thickness(k, 1)
    key_gap = 6.0 * k
    item_gap = 20.0 * k
    widths: list[tuple[int, int]] = []
    total = 0.0
    for key, _ in hints:
        kw = _text_width(key, scale, th)
        widths.append((kw, 0))
        total += kw + key_gap
    for i, (key, label) in enumerate(hints):
        total += _text_width(label, scale, th)
        if i < len(hints) - 1:
            total += item_gap
        else:
            pass
    x = (w - total) / 2.0
    baseline = int(round(y0 + bar_h / 2.0 + _text_height("Ag", scale, th) / 2.0))
    for i, (key, label) in enumerate(hints):
        _put_text(img, key, (int(round(x)), baseline), scale, GOLD, th)
        x += widths[i][0] + key_gap
        _put_text(img, label, (int(round(x)), baseline), scale, SOFT_WHITE, th)
        x += _text_width(label, scale, th) + item_gap
        if i < len(hints) - 1:
            sep_x = int(round(x - item_gap / 2.0))
            cv2.circle(img, (sep_x, int(round(y0 + bar_h / 2.0))), max(1, int(round(1.5 * k))), DIM, -1, cv2.LINE_AA)


def _draw_help(img: np.ndarray, state: HudState, k: float) -> None:
    h, w = img.shape[:2]
    right = w - 22.0 * k
    top = 110.0 * k
    card_w = 440.0 * k
    pad = 20.0 * k

    title_scale = _font_scale(0.52, k)
    title_th = _thickness(k, 1)
    step_title_scale = _font_scale(0.44, k)
    desc_scale = _font_scale(0.39, k)
    th = _thickness(k, 1)

    steps = [
        (
            "Make yourself disappear",
            "Press C, then step out of frame to save your empty room. Step back in and snap.",
        ),
        (
            "Snap to vanish, snap to return",
            "Use [ and ] to tune the sensor. Avoid false triggers with --double-snap.",
        ),
        (
            "Use it in any video call",
            "Pick 'OBS Virtual Camera' as the camera in WhatsApp, Zoom, Meet or Teams.",
        ),
    ]
    number_col = 30.0 * k
    inner_w = int(card_w - pad * 2 - number_col)
    wrapped: list[tuple[str, list[str]]] = [
        (title, _wrap_text(desc, desc_scale, th, inner_w)) for title, desc in steps
    ]

    title_h = _text_height("HOW TO VANISH", title_scale, title_th)
    step_title_h = _text_height("Ag", step_title_scale, th)
    line_h = _text_height("Ag", desc_scale, th)
    line_gap = 4.0 * k
    step_gap = 13.0 * k

    content_h = title_h + 13.0 * k
    for _, lines in wrapped:
        content_h += step_title_h + 5.0 * k + len(lines) * (line_h + line_gap) + step_gap
    footer_h = line_h + 10.0 * k
    card_h = pad + content_h + footer_h + pad * 0.75

    x = right - card_w
    y = top
    _panel(img, x, y, card_w, card_h, 17 * k, PANEL, 0.88, outline=PANEL_2, outline_thickness=1)

    # Accent bar next to the title
    tx = x + pad
    ty = y + pad + title_h
    _draw_round_rect(img, int(tx), int(y + pad + 2 * k), max(3, int(round(4 * k))), int(round(title_h - 1 * k)), max(1, int(round(2 * k))), GOLD, -1)
    _put_text(img, "HOW TO VANISH", (int(tx + 13 * k), int(ty)), title_scale, GOLD, title_th, font=FONT_BRAND)
    right_note = "H to hide"
    nw = _text_width(right_note, desc_scale, th)
    _put_text(img, right_note, (int(x + card_w - pad - nw), int(ty)), desc_scale, DIM, th)

    cy = y + pad + title_h + 13.0 * k
    for idx, (title, lines) in enumerate(wrapped):
        r = 10.0 * k
        ccx = x + pad + r
        ccy = cy + r + 1.0 * k
        cv2.circle(img, (int(round(ccx)), int(round(ccy))), int(round(r)), GOLD, -1, cv2.LINE_AA)
        num = str(idx + 1)
        ns = _font_scale(0.40, k)
        nw_, nh_ = cv2.getTextSize(num, FONT, ns, th)[0]
        _put_text(img, num, (int(round(ccx - nw_ / 2.0)), int(round(ccy + nh_ / 2.0))), ns, PANEL, th)

        text_x = x + pad + number_col
        _put_text(img, title, (int(text_x), int(round(cy + step_title_h))), step_title_scale, WHITE, th)
        ly = cy + step_title_h + 5.0 * k + line_h
        for line in lines:
            _put_text(img, line, (int(text_x), int(round(ly))), desc_scale, MUTED, th)
            ly += line_h + line_gap
        cy += step_title_h + 5.0 * k + len(lines) * (line_h + line_gap) + step_gap

    footer = "Press H to show or hide this guide"
    _put_text(
        img,
        footer,
        (int(x + pad), int(round(y + card_h - pad * 0.65))),
        _font_scale(0.35, k),
        DIM,
        th,
    )


def _draw_capture_overlay(img: np.ndarray, state: HudState, k: float) -> None:
    h, w = img.shape[:2]
    dimmed = cv2.convertScaleAbs(img, alpha=0.60, beta=0.0)
    img[:] = dimmed

    card_w = min(w - 40.0 * k, 520.0 * k)
    card_h = 126.0 * k
    x = (w - card_w) / 2.0
    y = h / 2.0 - card_h * 0.9
    _panel(img, x, y, card_w, card_h, 18 * k, PANEL, 0.95, outline=GOLD_SOFT, outline_thickness=1)

    cx = w / 2.0
    fs_title = _font_scale(0.56, k)
    th = _thickness(k, 1)
    title = "CAPTURING EMPTY ROOM"
    ty = int(round(y + 40 * k))
    _put_text(img, title, (int(round(cx)), ty), fs_title, GOLD, th, center=True, font=FONT_BRAND)

    sub = "Stay out of frame for a moment..."
    if state.capture_countdown > 0.0:
        seconds = max(1, int(math.ceil(state.capture_countdown)))
        sub = f"Step out of frame - capturing in {seconds}..."
    sub_scale = _font_scale(0.43, k)
    _put_text(img, sub, (int(round(cx)), int(round(y + 66 * k))), sub_scale, SOFT_WHITE, th, center=True)

    bar_x = x + 34 * k
    bar_w = card_w - 68 * k
    _bar(img, bar_x, y + 84 * k, bar_w, 9 * k, state.capture_progress, GOLD)


# ---------------------------------------------------------------------------
# Startup splash
# ---------------------------------------------------------------------------


def render_splash(
    width: int,
    height: int,
    heading: str = "Starting SnapVanish",
    subtitle: str = "",
) -> np.ndarray:
    """Dark startup card shown while the camera and AI model load."""

    width = max(160, int(width))
    height = max(90, int(height))
    k = max(height / 720.0, 0.45)

    # Vertical charcoal gradient with a soft warm glow behind the logo.
    y = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    top = np.asarray([34, 24, 18], dtype=np.float32)
    bottom = np.asarray([9, 8, 8], dtype=np.float32)
    base = np.empty((height, width, 3), dtype=np.float32)
    for channel in range(3):
        base[..., channel] = top[channel] * (1.0 - y) + bottom[channel] * y
    img = np.clip(base, 0.0, 255.0).astype(np.uint8)

    cx, cy = width / 2.0, height * 0.36
    # Soft radial glow behind the logo, computed on a small grid and upscaled
    # (far faster than blurring a full-resolution layer).
    gw, gh = max(8, width // 8), max(8, height // 8)
    gx = np.linspace(0.0, float(width), gw, dtype=np.float32)[None, :]
    gy = np.linspace(0.0, float(height), gh, dtype=np.float32)[:, None]
    d2 = ((gx - cx) / max(130.0 * k, 1.0)) ** 2 + ((gy - cy) / max(120.0 * k, 1.0)) ** 2
    falloff = np.clip(1.0 - d2, 0.0, 1.0) ** 2
    glow_small = (
        falloff[..., None] * np.asarray([26.0, 56.0, 96.0], dtype=np.float32) * 1.35
    ).astype(np.float32)
    glow = cv2.resize(glow_small, (width, height), interpolation=cv2.INTER_LINEAR)
    img = cv2.add(img, np.clip(glow, 0.0, 255.0).astype(np.uint8))

    # Gold badge with the brand star.
    badge = 68.0 * k
    bx, by = int(round(cx - badge / 2.0)), int(round(cy - badge / 2.0))
    _draw_round_rect(
        img, bx, by, int(round(badge)), int(round(badge)), int(round(18 * k)), GOLD, -1
    )
    big_r, small_r = 20.0 * k, 5.2 * k
    star = np.array(
        [
            [cx, cy - big_r],
            [cx + small_r, cy - small_r],
            [cx + big_r, cy],
            [cx + small_r, cy + small_r],
            [cx, cy + big_r],
            [cx - small_r, cy + small_r],
            [cx - big_r, cy],
            [cx - small_r, cy - small_r],
        ],
        dtype=np.float32,
    )
    cv2.fillPoly(img, [np.round(star).astype(np.int32)], PANEL, cv2.LINE_AA)

    # Brand wordmark.
    brand_scale = _font_scale(1.0, k)
    brand_th = _thickness(k, 2)
    w_snap = _text_width("SNAP", brand_scale, brand_th, FONT_BRAND)
    w_vanish = _text_width("VANISH", brand_scale, brand_th, FONT_BRAND)
    gap = 5.0 * k
    x0 = cx - (w_snap + w_vanish + gap) / 2.0
    baseline = cy + badge / 2.0 + 62.0 * k
    _put_text(img, "SNAP", (x0, baseline), brand_scale, WHITE, brand_th, font=FONT_BRAND)
    _put_text(
        img,
        "VANISH",
        (x0 + w_snap + gap, baseline),
        brand_scale,
        GOLD,
        brand_th,
        font=FONT_BRAND,
    )

    # Heading and wrapped subtitle.
    head_scale = _font_scale(0.62, k)
    head_th = _thickness(k, 1)
    head_y = baseline + 66.0 * k
    _put_text(img, heading, (cx, head_y), head_scale, SOFT_WHITE, head_th, center=True)

    if subtitle:
        sub_scale = _font_scale(0.40, k)
        sub_th = _thickness(k, 1)
        lines = _wrap_text(subtitle, sub_scale, sub_th, max(80, int(width * 0.74)))
        line_h = _text_height("Ag", sub_scale, sub_th)
        sy = head_y + 40.0 * k
        for line in lines:
            _put_text(img, line, (cx, sy), sub_scale, MUTED, sub_th, center=True)
            sy += line_h + 7.0 * k

    _put_text(
        img,
        "Press Q or Esc to quit",
        (cx, height - 26.0 * k),
        _font_scale(0.35, k),
        DIM,
        _thickness(k, 1),
        center=True,
    )
    return img


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def render_hud(frame_bgr: np.ndarray, state: HudState) -> np.ndarray:
    """Return a copy of ``frame_bgr`` with the SnapVanish HUD drawn on top.

    ``frame_bgr`` should already be mirrored if the preview is mirrored; the
    HUD itself is always drawn in normal, readable orientation.
    """

    if frame_bgr is None or frame_bgr.size == 0:
        raise ValueError("render_hud needs a non-empty BGR frame.")
    img = frame_bgr.copy()
    h, w = img.shape[:2]
    k = h / 720.0
    k = max(k, 0.55)

    if state.capturing:
        _draw_capture_overlay(img, state, k)

    # Top-left brand + state.
    _, _, _, _ = _draw_brand(img, state, k)

    # Top-right chips.
    right = w - 22.0 * k
    scene_label = state.scene_label
    if len(scene_label) > 26:
        scene_label = scene_label[:25] + "..."
    _draw_chip(
        img, right, 20.0 * k, "SCENE", scene_label, k, dot_color=GOLD, height=34.0
    )

    if not state.cam_enabled:
        cam_dot, cam_text, cam_col = DIM, "Preview only", MUTED
    elif state.cam_online:
        cam_dot, cam_text, cam_col = GREEN, state.cam_label, WHITE
    else:
        cam_dot, cam_text, cam_col = RED, "Preview only", AMBER
    if len(cam_text) > 24:
        cam_text = cam_text[:23] + "..."
    cam_x = _draw_chip(
        img, right, 62.0 * k, "CAM", cam_text, k, dot_color=cam_dot, value_color=cam_col, height=34.0
    )
    if state.recording:
        rec_w = 13.0 * k * 2 + _text_width("REC", _font_scale(0.38, k), _thickness(k, 1))
        rec_h = 34.0 * k
        rx = cam_x - 10.0 * k - rec_w
        _panel(img, rx, 62.0 * k, rec_w, rec_h, rec_h / 2.0, RED_TINT, 0.86, outline=RED)
        cv2.circle(
            img,
            (int(round(rx + 15.0 * k)), int(round(62.0 * k + rec_h / 2.0))),
            max(2, int(round(3.5 * k))),
            RED,
            -1,
            cv2.LINE_AA,
        )
        rec_scale = _font_scale(0.38, k)
        rth = _thickness(k, 1)
        _put_text(
            img,
            "REC",
            (int(round(rx + 24.0 * k)), int(round(62.0 * k + rec_h / 2.0 + _text_height("Ag", rec_scale, rth) / 2.0))),
            rec_scale,
            SOFT_WHITE,
            rth,
        )

    # Top-center banners and toast.
    _draw_top_center(img, state, k)

    # Help card.
    if state.show_help and not state.capturing:
        _draw_help(img, state, k)

    # Bottom: audio meter and key hints.
    bar_h = 36.0 * k
    _draw_audio_panel(img, state, k, bottom_y=h - bar_h - 10.0 * k)
    _draw_controls_bar(img, k, h, w)

    return img
