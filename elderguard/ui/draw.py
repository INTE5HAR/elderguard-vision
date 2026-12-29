"""Fonts, colours, simple shapes, and the camera picture with its zones and captions."""

from __future__ import annotations

import os
import time
from collections.abc import Sequence
from functools import cache
from typing import TYPE_CHECKING

import cv2
import numpy as np

from ..pipeline import BACKGROUND
from ..zones import ZoneKind

if TYPE_CHECKING:
    from .window import Window


Color = tuple[int, int, int]  # blue, green, red


def rgb(code: str) -> Color:
    red, green, blue = bytes.fromhex(code)
    return blue, green, red


BLACK, WHITE = rgb("000000"), rgb("ffffff")
WORD_SECONDS = 0.36  # caption speed, close to the Mac's speaking voice
ZONE_COLORS = {
    ZoneKind.BED: (255, 180, 127),
    ZoneKind.SOFA: (255, 161, 196),
    ZoneKind.FLOOR: (122, 178, 255),
    ZoneKind.BATHROOM_DOOR: (210, 224, 127),
}

_MAC, _LINUX = "/System/Library/Fonts", "/usr/share/fonts/truetype/dejavu"
_FONTS = {  # weight, then the first file that exists
    "sans": (400, f"{_MAC}/SFNS.ttf", f"{_LINUX}/DejaVuSans.ttf"),
    "bold": (600, f"{_MAC}/SFNS.ttf", f"{_LINUX}/DejaVuSans-Bold.ttf"),
    "mono": (400, f"{_MAC}/SFNSMono.ttf", f"{_MAC}/Menlo.ttc", f"{_LINUX}/DejaVuSansMono.ttf"),
    "menlo": (0, f"{_MAC}/Menlo.ttc", f"{_LINUX}/DejaVuSansMono.ttf"),
    "caption": (700,),
}


@cache
def _font(name: str) -> tuple[cv2.FontFace, int]:
    """One object for each weight, because OpenCV mixes up weights within one."""
    weight, *files = _FONTS[name]
    return cv2.FontFace(next((f for f in files if os.path.exists(f)), "sans")), weight


def put_text(
    image: np.ndarray,
    words: str,
    x: float,
    y: float,
    size: int,
    color: Color,
    font: str = "sans",
    right: bool = False,
) -> None:
    """`y` is the line the letters stand on. With `right`, the text ends at `x`."""
    if words:
        face, weight = _font(font)
        flags = cv2.PUT_TEXT_ALIGN_RIGHT if right else cv2.PUT_TEXT_ALIGN_LEFT
        cv2.putText(image, words, (round(x), round(y)), color, face, size, weight, flags)


def text_width(words: str, size: int, font: str = "sans") -> int:
    face, weight = _font(font)
    return cv2.getTextSize((0, 0), words, (0, 0), face, size, weight)[2]


def clock_text(seconds: float) -> str:
    s = max(0, round(seconds))
    hours, minutes = s // 3600, s // 60 % 60
    return f"{hours}:{minutes:02d}:{s % 60:02d}" if hours else f"{minutes}:{s % 60:02d}"


class Sheet:
    """Pixels to draw on in points, so it is sharp on screens with more pixels per point."""

    def __init__(self, pixels: np.ndarray, scale: int) -> None:
        self.pixels, self.scale = pixels, scale
        self.height, self.width = (n / scale for n in pixels.shape[:2])

    def box(self, x: float, y: float, w: float, h: float, color: Color) -> None:
        x1, y1, x2, y2 = (round(v * self.scale) for v in (x, y, x + w, y + h))
        if x2 > x1 and y2 > y1:  # much faster than filling with numpy
            cv2.rectangle(self.pixels, (x1, y1), (x2 - 1, y2 - 1), color, cv2.FILLED)

    def text(
        self,
        words: str,
        x: float,
        y: float,
        color: Color,
        size: float = 12,
        font: str = "sans",
        right: bool = False,
    ) -> None:
        s = self.scale
        put_text(self.pixels, words, x * s, y * s, round(size * s), color, font, right)

    def room(self, words: str, size: float = 12, font: str = "sans") -> float:
        """How wide these words are."""
        return text_width(words, round(size * self.scale), font) / self.scale

    def shorten(self, words: str, room: float, size: float = 12, font: str = "sans") -> str:
        if self.room(words, size, font) <= room:
            return words
        while words and self.room(words + "…", size, font) > room:
            words = words[:-1]
        return words.rstrip() + "…"

    def line(self, points: Sequence[tuple[float, float]], color: Color, width: float = 1) -> None:
        shape = np.round(np.array(points) * self.scale).astype(np.int32)
        thick = max(1, round(width * self.scale))
        cv2.polylines(self.pixels, [shape], False, color, thick, cv2.LINE_AA)

    def dashes(self, x1: float, x2: float, y: float, color: Color) -> None:
        x = x1
        while x < x2:
            self.box(x, y, min(6, x2 - x), 1, color)
            x += 10

    def dot(self, x: float, y: float, radius: float, color: Color) -> None:
        s = self.scale
        at = round(x * s), round(y * s)
        cv2.circle(self.pixels, at, round(radius * s), color, -1, cv2.LINE_AA)


def draw_picture(area: np.ndarray, window: Window) -> None:
    size = (area.shape[1], area.shape[0])
    if window.image is not None and window.show_picture:
        shrinks = size[0] < window.image.shape[1]
        how = cv2.INTER_AREA if shrinks else cv2.INTER_LINEAR
        cv2.resize(window.image, size, dst=area, interpolation=how)
    else:
        cv2.rectangle(area, (0, 0), size, BACKGROUND, cv2.FILLED)
    if window.stale:
        area //= 4  # an old picture must not look live


def draw_zones(area: np.ndarray, window: Window, scale: int = 1) -> None:
    for zone in window.zones.all:
        _draw_zone(area, zone.kind, zone.points, True, scale)
    if window.drawing is not None:
        _draw_zone(area, window.drawing, window.corners, False, scale)


def _draw_zone(area: np.ndarray, kind: ZoneKind, points, closed: bool, scale: int) -> None:
    if not points:
        return
    size = (area.shape[1], area.shape[0])
    shape = np.round(np.array(points) * size).astype(np.int32)
    cv2.polylines(area, [shape], closed, ZONE_COLORS[kind], 2 * scale, cv2.LINE_AA)
    for x, y in shape if not closed else ():
        cv2.circle(area, (int(x), int(y)), 4 * scale, ZONE_COLORS[kind], -1, cv2.LINE_AA)
    x, y = shape.min(axis=0)
    name = kind.value.replace("_", " ").upper()
    put_text(area, name, x + 7 * scale, y + 18 * scale, 13 * scale, WHITE, "menlo")


def draw_caption(area: np.ndarray, window: Window, scale: int = 1) -> None:
    """What the computer is saying, a few words at a time."""
    said, chunks = window.caption
    i = int((time.monotonic() - said) / (3 * WORD_SECONDS))
    if i >= len(chunks):
        return
    size = 30 * scale
    x = (area.shape[1] - text_width(chunks[i], size, "caption")) / 2
    y = area.shape[0] * 0.62
    for dx, dy, color in ((2, 2, BLACK), (-1, -1, BLACK), (0, 0, WHITE)):
        put_text(area, chunks[i], x + dx * scale, y + dy * scale, size, color, "caption")
