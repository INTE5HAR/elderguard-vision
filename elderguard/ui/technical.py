"""The technical look: the picture, the measurements against their limits, and every number."""

from __future__ import annotations

import sys
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ..detector import FACE, DetectorSettings, Reading
from ..incident import Event, Posture, Status
from ..pose import (
    L_HIP,
    L_SHOULDER,
    MIN_SCORE,
    R_HIP,
    R_SHOULDER,
    Person,
    draw_skeleton,
)
from . import facts
from .draw import (
    BLACK,
    WHITE,
    Color,
    Sheet,
    clock_text,
    draw_caption,
    draw_picture,
    draw_zones,
    rgb,
)
from .facts import CRITICAL, GOOD, INK, POSTURES, SERIOUS, SOFT, WARNING, Row

if TYPE_CHECKING:
    from .window import Window


SCALE = 2 if sys.platform == "darwin" else 1  # Mac screens have two pixels per point
WIDTH, HEIGHT = 1440, 820
HEAD, GAP, PAD, ROW, LINE = 46, 12, 12, 19, 18
TOP, BOTTOM = HEAD + GAP, HEIGHT - 32
PICTURE_W, PICTURE_H = 704, 396
SIDE_W = (WIDTH - PICTURE_W - 4 * GAP) // 2
NUMBERS_SECONDS = 0.2  # how long a number stays, so that it can be read
HISTORY_SECONDS = 20

PAGE, CARD, GRID = map(rgb, ("0b0b0b", "191919", "303030"))
KEYS = (
    "K  I'm okay      O  on it      F  false alarm      |      B  bed      S  sofa      G  floor"
    "      C  clear zones      |      T  skeleton      V  picture      P  settings"
    "      R  simple view      Q  quit"
)


@dataclass(frozen=True, slots=True)
class Strip:
    """One measurement over time, with the limits that the rules compare it to."""

    name: str
    read: Callable[[Reading], float | None]
    show: str
    top: float  # of the scale, which starts at 0
    height: int  # on the screen
    limits: Callable[[DetectorSettings], Sequence[tuple[float, str]]]  # highest first


STRIPS = (
    Strip(
        "Shoulder height",
        lambda r: r.shoulder_height,
        "{:.2f}",
        1.2,
        88,
        lambda s: (
            (s.upright_height, "≥ {} standing"),
            (s.after_fall_height, "< {} down, after a fall"),
            (s.tilted_height, "< {} down, if tilted"),
            (s.lying_height, "< {} down"),
        ),
    ),
    Strip(
        "Torso tilt",
        lambda r: r.angle,
        "{:.0f}°",
        120,
        48,
        lambda s: ((s.tilted_angle, "> {} tilted"), (s.upright_angle, "< {} straight")),
    ),
    Strip(
        "Head tilt",
        lambda r: r.head_tilt,
        "{:.0f}°",
        120,
        48,
        lambda s: ((s.head_angle, "> {} down, if close up"),),
    ),
    Strip(
        "Drop",
        lambda r: r.drop,
        "{:.2f}",
        0.8,
        48,
        lambda s: ((s.fall_drop, f"≥ {{}} fall, within {s.fall_seconds:g} s"),),
    ),
)


class Technical:
    size = (WIDTH, HEIGHT)

    def __init__(self, window: Window) -> None:
        self._w = window
        self.skeleton = True
        pixels = np.full((HEIGHT * SCALE, WIDTH * SCALE, 3), PAGE, np.uint8)
        self._sheet = Sheet(pixels, SCALE)
        self._numbers_until = 0.0
        self._events: list[Event] = []
        self._cpu = (time.process_time(), time.monotonic())
        self._cores = 0.0

    @property
    def picture(self) -> tuple[int, int, int, int]:
        """Where the camera picture is, in pixels: left, top, width and height."""
        image = self._w.image
        ratio = 16 / 9 if image is None else image.shape[1] / image.shape[0]
        w = min(PICTURE_W, PICTURE_H * ratio)
        h = w / ratio
        x, y = GAP + (PICTURE_W - w) / 2, TOP + (PICTURE_H - h) / 2
        return round(x * SCALE), round(y * SCALE), round(w * SCALE), round(h * SCALE)

    def render(self) -> np.ndarray:
        now = time.monotonic()
        if now >= self._numbers_until:
            self._numbers_until = now + NUMBERS_SECONDS
            self._measure_cpu(now)
            self._draw_numbers()
        self._draw_header()
        self._draw_picture()
        self._draw_strips(GAP, TOP + PICTURE_H + GAP, PICTURE_W)
        return self._sheet.pixels

    def _measure_cpu(self, now: float) -> None:
        cpu, (cpu_before, before) = time.process_time(), self._cpu
        if now - before >= 1:
            self._cores = (cpu - cpu_before) / (now - before)
            self._cpu = (cpu, now)

    def _draw_header(self) -> None:
        w, s, inc = self._w, self._sheet, self._w.monitor.incident
        back, ink, soft = CARD, INK, SOFT
        if inc and inc.status is Status.PAUSED:
            state, color = "Incident paused", WARNING
        elif inc:
            state = f"Incident open for {clock_text(w.monitor.clock.now() - inc.opened_at)}"
            back, ink, soft, color = CRITICAL, WHITE, WHITE, WHITE
        elif w.stale:
            state, color = "No picture", SERIOUS
        elif w.monitor.progress().since_fall is not None:
            state, color = "Fall seen, checking", WARNING
        else:
            state, color = "No incident", GOOD
        s.box(0, 0, WIDTH, HEAD, back)
        s.dot(GAP + 6, HEAD / 2, 6, color)
        s.text(state, GAP + 22, 29, ink, 17, "bold")
        x = GAP + 22 + s.room(state, 17, "bold") + 20
        right = " · ".join(filter(None, (w.note, time.strftime("%H:%M:%S"))))
        s.text(right, WIDTH - GAP, 29, soft, 13, right=True)
        room = WIDTH - GAP - s.room(right, 13) - 20 - x
        s.text(s.shorten(w.narrative(), room, 13), x, 29, ink, 13)

    # The picture

    def _draw_picture(self) -> None:
        w = self._w
        self._sheet.box(GAP, TOP, PICTURE_W, PICTURE_H, CARD)
        x, y, width, height = self.picture
        area = self._sheet.pixels[y : y + height, x : x + width]
        draw_picture(area, w)
        if self.skeleton and w.image is not None and w.reading is not None and not w.stale:
            s = Sheet(area, SCALE)  # so that nothing is drawn beside the picture
            zoom = s.width / w.image.shape[1]
            for p in w.people:
                if w.person is None or p.box is not w.person.box:
                    _draw_frame(s, p.box * zoom, "not followed", SOFT)
            if p := w.person:
                name, color = POSTURES[w.reading.obs.posture]
                draw_skeleton(area, p.scaled(zoom * SCALE), color, 2 * SCALE)
                shown = p.scaled(zoom)
                _draw_frame(s, shown.box, f"{w.reading.obs.track}  {name}", color)
                self._draw_measures(s, shown, w.reading, zoom)
        draw_zones(area, w, SCALE)
        draw_caption(area, w, SCALE)

    def _draw_measures(self, s: Sheet, person: Person, r: Reading, zoom: float) -> None:
        """What the rules measure: the tilt, and the height of the shoulders. Grey: a guess."""
        points, limits = person.keypoints, self._w.about.limits
        for x, y in points[person.scores < MIN_SCORE]:
            s.dot(x, y, 2, SOFT)
        shoulders = points[[L_SHOULDER, R_SHOULDER]].mean(axis=0)
        tilted = None  # from here to there, beside a line that goes straight up
        if r.angle is not None:
            tilted = points[[L_HIP, R_HIP]].mean(axis=0), shoulders
        elif r.head_tilt is not None:
            tilted = shoulders, points[FACE].mean(axis=0)
        if tilted is not None:
            start, end = tilted
            up = start - (0, float(np.hypot(*(end - start))))
            for color, width in ((BLACK, 3), (WHITE, 1.5)):
                s.line([start, end], color, width)
                s.line([start, up], color, width / 2)
        if r.shoulder_height is not None and r.size is not None:
            size = r.size * zoom
            at = float(shoulders[1])
            feet = at + r.shoulder_height * size
            labels = [
                (feet - limits.upright_height * size, f"{limits.upright_height:.2f} standing"),
                (feet - limits.lying_height * size, f"{limits.lying_height:.2f} down"),
            ]
            rooms = [s.room(words, 10) + 8 for _, words in labels]
            x = float(person.box[2]) + 14
            on_right = x + 8 + max(rooms) <= s.width
            if not on_right:
                x = float(person.box[0]) - 14
            for color, width in ((BLACK, 3), (WHITE, 1)):
                s.line([(x, feet), (x, feet - size)], color, width)
                for y in (feet, feet - size, *(y for y, _ in labels)):
                    s.line([(x - 4, y), (x + 4, y)], color, width)
            for (y, words), room in zip(labels, rooms, strict=True):
                start = x + 8 if on_right else x - 8 - room
                s.box(start, y - 8, room, 16, CARD)
                s.text(words, start + 4, y + 4, INK, 10)
            s.dot(x, at, 5, BLACK)
            s.dot(x, at, 4, WHITE)

    # The strips

    def _draw_strips(self, x: float, y: float, w: float) -> None:
        s, window = self._sheet, self._w
        s.box(x, y, w, BOTTOM - y, CARD)
        self._draw_title(
            x, y, f"Last {HISTORY_SECONDS} seconds", "Heights and drop in standing sizes"
        )
        key = x + w - PAD
        for posture in reversed(list(POSTURES)[:4]):
            name, color = POSTURES[posture]
            key -= s.room(name, 11)
            s.text(name, key, y + 20, SOFT, 11)
            s.box(key - 13, y + 12, 8, 8, color)
            key -= 25

        left, right = x + 114, x + w - 142
        now = window.monitor.clock.now()

        def at(t: float) -> float:
            return left + (right - left) * min(1.0, max(0.0, 1 - (now - t) / HISTORY_SECONDS))

        band = y + 32
        s.text("Posture", x + PAD, band + 11, SOFT, 11)
        for posture, start, end in _spans(window.history):
            s.box(at(start), band, max(1, at(end) - at(start) - 1), 14, POSTURES[posture][1])
        plot = band + 20
        for strip in STRIPS:
            self._draw_strip(strip, plot, x, left, right, at)
            plot += strip.height + 6

        axis = [(left, f"{HISTORY_SECONDS} s ago", SOFT), (right - s.room("now", 10), "now", SOFT)]
        for e in reversed(self._events):
            word = {"fall_flag": "fall flag", "opened": "opened", "closed": "closed"}.get(e.kind)
            if word and now - e.t < HISTORY_SECONDS:
                s.box(at(e.t), band, 1, BOTTOM - 18 - band, CRITICAL)
                room = s.room(word, 10)
                start = min(at(e.t), right - room)
                # A newer word replaces those it would cover.
                axis = [
                    a
                    for a in axis
                    if a[0] + s.room(a[1], 10) + 4 < start or a[0] > start + room + 4
                ]
                axis.append((start, word, INK))
        for start, word, color in axis:
            s.text(word, start, BOTTOM - 7, color, 10)

    def _draw_strip(self, strip: Strip, y, x, left, right, at) -> None:
        s, h, history = self._sheet, strip.height, self._w.history

        def level(value: float) -> float:
            return y + h * (1 - min(1.0, max(0.0, value / strip.top)))

        s.box(left, y + h, right - left, 1, GRID)
        limits = strip.limits(self._w.about.limits)
        for value, _ in limits:
            s.dashes(left, right, level(value), SOFT)
        places = _apart([level(value) for value, _ in limits], 12)
        for (value, meaning), place in zip(limits, places, strict=True):
            words = meaning.format(strip.show.format(value))
            s.text(words, right + 9, place + 4, SOFT, 10)

        for piece in _pieces((r.obs.t, strip.read(r)) for r in history):
            s.line([(at(t), level(value)) for t, value in piece], INK, 1.5)
        value = strip.read(history[-1]) if history and not self._w.stale else None
        s.text(strip.name, x + PAD, y + 11, SOFT, 11)
        if value is None:
            s.text("not visible", x + PAD, y + 28, SOFT, 11)
        else:
            s.text(strip.show.format(value), x + PAD, y + 29, INK, 15, "mono")
            s.dot(at(history[-1].obs.t), level(value), 4, CARD)
            s.dot(at(history[-1].obs.t), level(value), 3, INK)

    # The numbers

    def _draw_numbers(self) -> None:
        w, s = self._w, self._sheet
        x2 = GAP + PICTURE_W + GAP
        x3 = x2 + SIDE_W + GAP
        s.box(x2, TOP, WIDTH - x2, BOTTOM - TOP, PAGE)

        y = self._draw_card(x2, TOP, "Decision", facts.decision(w))
        y = self._draw_card(x2, y, "More measurements", facts.measurements(w))
        y = self._draw_card(x2, y, "Timers", facts.timers(w))
        y = self._draw_card(x2, y, "Alerts", facts.alerts(w))
        self._draw_log(x2, y)

        if w.show_settings:
            limits = w.about.limits
            y = self._draw_card(x3, TOP, "Settings: [timers]", facts.settings(w.monitor.timers))
            self._draw_card(x3, y, "Settings: [detector]", facts.settings(limits), last=True)
        else:
            y = self._draw_card(x3, TOP, "Label scores, for display only", facts.scores(w))
            y = self._draw_joints(x3, y)
            y = self._draw_card(x3, y, "Speed", facts.speed(w, self._cores))
            self._draw_card(x3, y, "Camera", facts.camera(w), last=True)
        s.box(0, BOTTOM, WIDTH, HEIGHT - BOTTOM, PAGE)
        s.text(KEYS, GAP, HEIGHT - 12, SOFT, 12)

    def _draw_title(self, x: float, y: float, title: str, note: str = "") -> None:
        s = self._sheet
        s.text(title, x + PAD, y + 20, INK, 12, "bold")
        s.text(note, x + PAD + s.room(title, 12, "bold") + 12, y + 20, SOFT, 11)

    def _draw_card(
        self, x: float, y: float, title: str, rows: Sequence[Row], last: bool = False
    ) -> float:
        """Returns where the next card starts."""
        s, right = self._sheet, x + SIDE_W - PAD
        height = BOTTOM - y if last else 32 + len(rows) * ROW + 4
        s.box(x, y, SIDE_W, height, CARD)
        self._draw_title(x, y, title)
        for i, row in enumerate(rows):
            line = y + 32 + i * ROW + 11
            s.text(row.name, x + PAD, line, SOFT)
            if row.share is not None:
                bar, full = x + 142, 76
                s.box(bar, line - 6, full, 4, GRID)
                s.box(bar, line - 6, full * min(1.0, max(0.0, row.share)), 4, row.color)
                if row.limit is not None:
                    s.box(bar + full * row.limit, line - 9, 1, 10, INK)
            font = "sans" if row.words else "mono"
            room = SIDE_W - 2 * PAD - s.room(row.name) - (24 if row.mark else 10)
            value = s.shorten(row.value, room, 12, font) if row.words else row.value
            s.text(value, right, line, INK, 12, font, right=True)
            if row.mark:
                s.box(right - s.room(value) - 14, line - 8, 8, 8, row.mark)
        return y + height + GAP

    def _draw_joints(self, x: float, y: float) -> float:
        s, joints = self._sheet, facts.joints(self._w)
        height = 32 + len(joints) * ROW + 4
        s.box(x, y, SIDE_W, height, CARD)
        self._draw_title(x, y, "Joint confidence", f"grey < {MIN_SCORE:g}")
        ends = x + 212, x + SIDE_W - PAD
        for end, side in zip(ends, ("left", "right"), strict=True):
            s.text(side, end, y + 20, SOFT, 11, right=True)
        for i, (name, *pair) in enumerate(joints):
            line = y + 32 + i * ROW + 11
            s.text(name, x + PAD, line, SOFT)
            for end, score in zip(ends, pair, strict=True):
                if score is not None:
                    color = INK if score >= MIN_SCORE else SOFT
                    s.box(end - 100, line - 6, 60, 4, GRID)
                    s.box(end - 100, line - 6, 60 * score, 4, color)
                    s.text(f"{score:.2f}", end, line, color, 12, "mono", right=True)
        return y + height + GAP

    def _draw_log(self, x: float, y: float) -> None:
        s = self._sheet
        s.box(x, y, SIDE_W, BOTTOM - y, CARD)
        self._draw_title(x, y, "Log")
        self._events = facts.log(self._w, 12)
        lines = int((BOTTOM - y - 30) // LINE)
        for i, e in enumerate(self._events[:lines]):
            line = y + 32 + i * LINE + 11
            s.text(facts.when(e.t), x + PAD, line, SOFT, 11, "mono")
            words = s.shorten(facts.describe(e), SIDE_W - 2 * PAD - 66)
            s.text(words, x + PAD + 66, line, INK)


def _draw_frame(s: Sheet, box: np.ndarray, words: str, color: Color) -> None:
    x1, y1, x2, y2 = map(float, box)
    s.line([(x1, y1), (x2, y1), (x2, y2), (x1, y2), (x1, y1)], color)
    room = s.room(words, 11) + 12
    x, y = max(0.0, min(x1, s.width - room)), max(0.0, y1 - 18)
    s.box(x, y, room, 18, CARD)
    s.text(words, x + 6, y + 13, INK, 11)


def _pieces(points: Iterable[tuple[float, float | None]]) -> list[list[tuple[float, float]]]:
    """Lines without the gaps, where a value or the picture was missing."""
    pieces: list[list[tuple[float, float]]] = [[]]
    for t, value in points:
        if pieces[-1] and (value is None or t - pieces[-1][-1][0] > 1):
            pieces.append([])
        if value is not None:
            pieces[-1].append((t, value))
    return [piece for piece in pieces if piece]


def _spans(history: Iterable[Reading]) -> list[tuple[Posture, float, float]]:
    """The postures in a row, each with its start and end."""
    spans: list[tuple[Posture, float, float]] = []
    for r in history:
        t, posture = r.obs.t, r.obs.posture
        if spans and t - spans[-1][2] < 1:  # else the picture was missing in between
            spans[-1] = (*spans[-1][:2], t)
            if spans[-1][0] is posture:
                continue
        spans.append((posture, t, t))
    return spans


def _apart(places: list[float], gap: float) -> list[float]:
    """Labels of nearby lines, moved just enough not to overlap. From top to bottom."""
    places = list(places)
    for _ in range(20):
        for i in range(len(places) - 1):
            overlap = gap - (places[i + 1] - places[i])
            if overlap > 0:
                places[i] -= overlap / 2
                places[i + 1] += overlap / 2
    return places
