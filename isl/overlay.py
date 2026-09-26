"""Drawing helpers for the OpenCV windows.

Kept separate from the app logic so the live view can be restyled without
touching anything that affects recognition.
"""

from __future__ import annotations

import numpy as np

from .landmarks import FrameObservation, HAND_CONNECTIONS, HandObservation

FONT = 0  # cv2.FONT_HERSHEY_SIMPLEX, inlined so this module imports without cv2

INK = (245, 245, 245)
MUTED = (165, 165, 165)
ACCENT = (255, 186, 74)      # amber
GOOD = (120, 220, 130)
WARN = (90, 170, 250)
BAD = (90, 90, 235)
RIGHT_HAND = (255, 186, 74)
LEFT_HAND = (150, 220, 255)
PANEL = (28, 28, 30)


def _cv2():
    import cv2

    return cv2


def panel(frame: np.ndarray, x: int, y: int, w: int, h: int, alpha: float = 0.72,
          colour=PANEL) -> None:
    """Translucent rounded-ish backdrop so text stays readable over video."""
    cv2 = _cv2()
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(frame.shape[1], x + w), min(frame.shape[0], y + h)
    if x1 <= x0 or y1 <= y0:
        return
    roi = frame[y0:y1, x0:x1]
    block = np.full_like(roi, colour, dtype=np.uint8)
    cv2.addWeighted(block, alpha, roi, 1 - alpha, 0, dst=roi)


def text(frame: np.ndarray, message: str, x: int, y: int, scale: float = 0.6,
         colour=INK, thickness: int = 1, shadow: bool = True) -> None:
    cv2 = _cv2()
    if shadow:
        cv2.putText(frame, message, (x + 1, y + 1), FONT, scale, (0, 0, 0),
                    thickness + 1, cv2.LINE_AA)
    cv2.putText(frame, message, (x, y), FONT, scale, colour, thickness, cv2.LINE_AA)


def text_width(message: str, scale: float = 0.6, thickness: int = 1) -> int:
    cv2 = _cv2()
    (w, _), _ = cv2.getTextSize(message, FONT, scale, thickness)
    return w


def draw_hand(frame: np.ndarray, hand: HandObservation, aspect: float,
              colour=RIGHT_HAND) -> None:
    cv2 = _cv2()
    h, w = frame.shape[:2]
    pts = hand.points
    px = [(int(pts[i, 0] / aspect * w), int(pts[i, 1] * h)) for i in range(pts.shape[0])]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, px[a], px[b], colour, 2, cv2.LINE_AA)
    for i, point in enumerate(px):
        radius = 5 if i in (0, 4, 8, 12, 16, 20) else 3
        cv2.circle(frame, point, radius, colour, -1, cv2.LINE_AA)
        cv2.circle(frame, point, radius, (20, 20, 20), 1, cv2.LINE_AA)


def draw_observation(frame: np.ndarray, observation: FrameObservation) -> None:
    aspect = observation.aspect or 1.0
    if observation.right is not None:
        draw_hand(frame, observation.right, aspect, RIGHT_HAND)
    if observation.left is not None:
        draw_hand(frame, observation.left, aspect, LEFT_HAND)


def progress_bar(frame: np.ndarray, x: int, y: int, w: int, h: int, fraction: float,
                 colour=ACCENT) -> None:
    cv2 = _cv2()
    fraction = float(np.clip(fraction, 0.0, 1.0))
    cv2.rectangle(frame, (x, y), (x + w, y + h), (70, 70, 74), -1)
    if fraction > 0:
        cv2.rectangle(frame, (x, y), (x + int(w * fraction), y + h), colour, -1)


def confidence_colour(value: float, threshold: float) -> tuple[int, int, int]:
    if value >= threshold:
        return GOOD
    if value >= threshold * 0.7:
        return WARN
    return BAD


def caption_box(frame: np.ndarray, lines: list[str], *, title: str = "",
                scale: float = 0.85) -> None:
    """The sentence readout along the bottom of the window."""
    h, w = frame.shape[:2]
    line_h = int(34 * scale / 0.85)
    box_h = line_h * max(1, len(lines)) + (26 if title else 14)
    top = h - box_h - 12
    panel(frame, 12, top, w - 24, box_h, alpha=0.78)
    y = top + 22
    if title:
        text(frame, title, 24, y, 0.48, MUTED)
        y += 22
    for line in lines:
        text(frame, line, 24, y + 6, scale, INK, 2)
        y += line_h


def top_bar(frame: np.ndarray, left: str, right: str = "", colour=INK) -> None:
    w = frame.shape[1]
    panel(frame, 0, 0, w, 40, alpha=0.7)
    text(frame, left, 16, 26, 0.62, colour, 1)
    if right:
        text(frame, right, w - text_width(right, 0.52) - 16, 26, 0.52, MUTED)


def help_panel(frame: np.ndarray, rows: list[tuple[str, str]], title: str) -> None:
    h, w = frame.shape[:2]
    box_w = min(560, w - 60)
    box_h = 46 + 26 * len(rows)
    x = (w - box_w) // 2
    y = (h - box_h) // 2
    panel(frame, x, y, box_w, box_h, alpha=0.9)
    text(frame, title, x + 20, y + 30, 0.68, ACCENT, 2)
    for i, (key, description) in enumerate(rows):
        row_y = y + 58 + 26 * i
        text(frame, key, x + 24, row_y, 0.54, ACCENT, 1)
        text(frame, description, x + 130, row_y, 0.52, INK, 1)


def toast(frame: np.ndarray, message: str, colour=GOOD) -> None:
    w = frame.shape[1]
    width = text_width(message, 0.62, 2) + 40
    x = (w - width) // 2
    panel(frame, x, 50, width, 40, alpha=0.85)
    text(frame, message, x + 20, 77, 0.62, colour, 2)


def countdown(frame: np.ndarray, value: str) -> None:
    h, w = frame.shape[:2]
    width = text_width(value, 3.0, 6)
    text(frame, value, (w - width) // 2, h // 2 + 30, 3.0, ACCENT, 6)
