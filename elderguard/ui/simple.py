"""The simple look: the picture on top, ranked labels that slide into place below."""

from __future__ import annotations

import math
import time
from typing import TYPE_CHECKING

import numpy as np

from ..pipeline import COLORS
from ..pose import draw_skeleton
from .draw import BLACK, WHITE, clock_text, draw_caption, draw_picture, draw_zones, put_text
from .labels import Label

if TYPE_CHECKING:
    from .window import Window


WIDTH, PANEL = 680, 456
MARGIN = 28
ROW, ROW_GAP = 30, 5
ROW_SECONDS = 0.12  # how quickly rows slide to their new place

SOFT, DARK_ROW, RED = (150, 150, 150), (23, 23, 23), (40, 40, 220)
KEYS = "K okay  O on it  F false alarm  B bed  S sofa  C clear  T skeleton  V hide  R tech  Q quit"


class Simple:
    def __init__(self, window: Window) -> None:
        self._w = window
        self.skeleton = False
        self._row_y: dict[Label, float] = {}
        self._rows_t = 0.0
        self._toast, self._toast_checked = "", 0.0

    @property
    def picture(self) -> tuple[float, float, float, float]:
        """Where the camera picture is, in pixels: left, top, width and height."""
        image = self._w.image
        ratio = 9 / 16 if image is None else image.shape[0] / image.shape[1]
        return 0, 0, WIDTH, round(WIDTH * ratio)

    @property
    def size(self) -> tuple[int, int]:
        return WIDTH, int(self.picture[3]) + PANEL

    def rows(self) -> list[tuple[Label, str]]:
        """Labels from most to least likely. An open incident is always first and stays there."""
        scores = self._w.labels.scores
        order = sorted(scores, key=scores.__getitem__, reverse=True)
        out = [(label, f"{scores[label]:.1%}") for label in order]
        if inc := self._w.monitor.incident:
            open_for = clock_text(self._w.monitor.clock.now() - inc.opened_at)
            rest = [row for row in out if row[0] is not Label.FALL]
            return [(Label.FALL, open_for), *rest]
        return out

    def render(self) -> np.ndarray:
        w = self._w
        width, total = self.size
        height = total - PANEL
        canvas = np.zeros((total, width, 3), np.uint8)
        self._draw_picture(canvas[:height])

        y = height + 26
        for line in _wrap(w.narrative().upper(), 72)[:3]:
            self._text(canvas, line, MARGIN, y)
            y += 19
        facts = [
            ("TIME", f"{time.monotonic() - w.started:03.0f} S"),
            ("FRAMES", f"{w.frames:04d}"),
            ("COST / USD", "$0 LOCAL"),
            ("SPEED", "STOPPED" if w.stale else f"{w.fps:.0f} FPS"),
        ]
        for i, (name, value) in enumerate(facts):
            x = MARGIN + i * 160
            self._text(canvas, name, x, height + 92)
            self._text(canvas, value, x, height + 113)

        self._draw_rows(canvas, height + 130)
        y = height + 130 + len(Label) * (ROW + ROW_GAP) + 18
        moving = w.reading is not None and w.reading.moving > 0.5
        what = "MOVEMENT / POSTURE CHANGE" if moving else "NO CLEAR CHANGE"
        self._text(canvas, f"{what} / {w.latency_ms:.0f} MS / RULE SCORES", MARGIN, y)
        self._text(canvas, self._last_alert(), MARGIN, y + 24, 11, SOFT)
        self._text(canvas, KEYS, MARGIN, y + 46, 11, SOFT)
        return canvas

    def _draw_rows(self, canvas: np.ndarray, top: int) -> None:
        now = time.monotonic()
        ease = 1 - math.exp(-(now - self._rows_t) / ROW_SECONDS)
        self._rows_t = now
        rows = self.rows()
        for rank, (label, _) in enumerate(rows):
            target = top + rank * (ROW + ROW_GAP)
            y = self._row_y.get(label, target)
            self._row_y[label] = y + ease * (target - y)
        for rank, (label, value) in reversed(list(enumerate(rows))):  # the first is drawn last
            y = round(self._row_y[label])
            back, ink = DARK_ROW, WHITE
            if rank == 0:
                back, ink = (RED, WHITE) if label is Label.FALL else (WHITE, BLACK)
            canvas[y : y + ROW + 1, MARGIN : WIDTH - MARGIN + 1] = back
            self._text(canvas, value, MARGIN + 16, y + 20, color=ink)
            self._text(canvas, label.value.upper(), MARGIN + 96, y + 20, color=ink)

    def _draw_picture(self, area: np.ndarray) -> None:
        w = self._w
        draw_picture(area, w)
        shown = self.skeleton or not w.show_picture
        if shown and not w.stale and w.image is not None and w.person and w.reading:
            person = w.person.scaled(WIDTH / w.image.shape[1])
            draw_skeleton(area, person, COLORS.get(w.reading.obs.posture, WHITE), thickness=3)
        draw_zones(area, w)
        draw_caption(area, w)

    def _last_alert(self) -> str:
        now, note = time.monotonic(), self._w.note
        if now - self._toast_checked > 0.5:
            self._toast_checked = now
            for m in self._w.monitor.store.messages(1):
                at = time.strftime("%H:%M:%S", time.localtime(m.created_at))
                line = m.text.split("\n")[0].lstrip("⚠️🚨✅📷 ")
                state = f"not delivered yet: {m.last_error}" if m.last_error else note
                self._toast = f"{at} To {m.contact}: {line}" + (f" ({state})" if state else "")
        text = self._toast or (f"Phone alerts: {note}" if note else "")
        return text if len(text) <= 92 else text[:91] + "…"

    @staticmethod
    def _text(canvas, words, x, y, size=13, color=WHITE) -> None:
        put_text(canvas, words, x, y, size, color, "menlo")


def _wrap(text: str, width: int) -> list[str]:
    lines = [""]
    for word in text.split():
        if len(lines[-1]) + len(word) + 1 > width:
            lines.append("")
        lines[-1] = f"{lines[-1]} {word}".strip()
    return lines
