"""The live camera window. No browser needed.

It has two looks: a technical one that shows every measurement, and a simple one. The R key
switches between them. Must be used from the main thread, because macOS only draws there.
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field

import cv2
import numpy as np

from ..detector import DetectorSettings, Reading
from ..incident import Action, Event, Posture, Status
from ..monitor import Monitor
from ..pose import Person, PoseEstimator
from ..zones import Zone, ZoneKind, Zones
from .draw import clock_text
from .labels import Labels
from .simple import Simple
from .technical import HISTORY_SECONDS, Technical

NAME = "ElderGuard Vision"
STALE_SECONDS = 1.5
SETTLED_SECONDS = 0.7  # a posture must last this long to be worth a line in the log
ESC, ENTER = 27, 13
SEEN_UP = (Posture.UPRIGHT, Posture.SITTING)
ZONE_KEYS = {"b": ZoneKind.BED, "s": ZoneKind.SOFA, "g": ZoneKind.FLOOR}


@dataclass(frozen=True, slots=True)
class About:
    """Facts about this run, for the technical look."""

    camera: str = ""
    fps: float = 0  # pictures per second asked for
    limits: DetectorSettings = field(default_factory=DetectorSettings)
    pose: PoseEstimator | None = None


class Window:
    def __init__(
        self, monitor: Monitor, zones: Zones, note: str = "", about: About | None = None
    ) -> None:
        self.monitor, self.zones, self.note = monitor, zones, note
        self.about = about or About()

        self.image: np.ndarray | None = None
        self.people: Sequence[Person] = ()
        self.person: Person | None = None  # the one being followed
        self.reading: Reading | None = None
        self.labels = Labels()
        self.history: deque[Reading] = deque()
        self.changes: deque[Event] = deque(maxlen=30)
        self._posture: tuple[Posture | None, float] = (None, 0.0)
        self._settled: Posture | None = None

        self.started = time.monotonic()
        self.frames = 0
        self.interruptions = 0  # how often the picture was lost
        self.latency_ms = self.rules_ms = self.draw_ms = 0.0
        self._times: deque[float] = deque(maxlen=30)

        self.show_picture = True
        self.show_settings = False
        self.drawing: ZoneKind | None = None
        self.corners: list[tuple[float, float]] = []
        self.caption: tuple[float, list[str]] = (0.0, [])
        self._opened = False
        self.closed = False
        self.technical, self.simple = Technical(self), Simple(self)
        self.look: Technical | Simple = self.technical

    # Called by the pipeline

    def update(
        self,
        image: np.ndarray,
        person: Person | None,
        reading: Reading,
        people: Sequence[Person] = (),
        latency_ms: float = 0,
        rules_ms: float = 0,
    ) -> None:
        self.interruptions += bool(self._times) and self.stale
        self.image, self.people, self.person, self.reading = image, people, person, reading
        self.frames += 1
        self.latency_ms += 0.1 * (latency_ms - self.latency_ms)
        self.rules_ms += 0.1 * (rules_ms - self.rules_ms)
        self._times.append(time.monotonic())
        self.labels.update(reading.obs.t, reading, self._alarm(reading))
        self._remember(reading)
        self._refresh(1)

    def idle(self) -> None:
        """No new picture. Keep the window alive and let it say so."""
        self._refresh(30)

    def say(self, text: str) -> None:
        """Show what the computer is saying, a few words at a time. Safe from any thread."""
        words = text.split()
        self.caption = (
            time.monotonic(),
            [" ".join(words[i : i + 3]) for i in range(0, len(words), 3)],
        )

    def _alarm(self, reading: Reading) -> float:
        """How much being low counts as a fall rather than a rest, from 0 to 1."""
        m, progress = self.monitor, self.monitor.progress()
        if m.incident:
            return 0.97
        if progress.since_fall is not None:
            return 0.85
        if reading.obs.on_floor:
            return 0.15 + 0.6 * min(1.0, progress.on_floor / m.timers.lying_without_fall)
        return 0.03

    def _remember(self, reading: Reading) -> None:
        """The last seconds of measurements, and what changed in them."""
        obs, before = reading.obs, self.history[-1].obs if self.history else None
        self.history.append(reading)
        while obs.t - self.history[0].obs.t > HISTORY_SECONDS:
            self.history.popleft()

        if before is not None and obs.track != before.track:
            self.changes.append(Event(obs.t, "track", obs.track or ""))
        if obs.fall:
            self.changes.append(Event(obs.t, "fall_flag", reading.why))
        posture, since = self._posture
        if obs.posture is not posture:
            self._posture = (obs.posture, obs.t)
        elif posture is not self._settled and obs.t - since >= SETTLED_SECONDS:
            self._settled = posture
            self.changes.append(Event(since, "posture", posture.value))

    def _refresh(self, wait_ms: int) -> None:
        if self.closed:
            return
        if not self._opened:
            cv2.namedWindow(NAME, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
            cv2.resizeWindow(NAME, *self.look.size)
            cv2.setMouseCallback(NAME, self._on_mouse)
            self._opened = True
        elif cv2.getWindowProperty(NAME, cv2.WND_PROP_VISIBLE) < 1:
            self.closed = True  # the red button
            return
        began = time.perf_counter()
        cv2.imshow(NAME, self.look.render())
        key = cv2.waitKey(wait_ms)
        if wait_ms == 1:
            self.draw_ms += 0.1 * ((time.perf_counter() - began) * 1000 - self.draw_ms)
        if key != -1:
            self.on_key(key & 0xFF)
        if self.closed:
            cv2.destroyAllWindows()
            cv2.waitKey(1)

    # Input

    def on_key(self, key: int) -> None:
        if self.drawing is not None:
            if key in (ENTER, 10):
                if len(self.corners) >= 3:
                    zone = Zone(self.drawing, tuple(self.corners))
                    self.zones.replace([*self.zones.all, zone])
                    self.drawing, self.corners = None, []
            elif key == ESC:
                self.drawing, self.corners = None, []
            return
        pressed = chr(key).lower()
        if pressed == "q" or key == ESC:
            self.closed = True
        elif pressed == "r":
            self.look = self.simple if self.look is self.technical else self.technical
            if self._opened:
                cv2.resizeWindow(NAME, *self.look.size)
        elif pressed == "v":
            self.show_picture = not self.show_picture
        elif pressed == "p":
            self.show_settings = not self.show_settings
        elif pressed == "t":
            self.look.skeleton = not self.look.skeleton
        elif pressed in ZONE_KEYS:
            self.drawing = ZONE_KEYS[pressed]
        elif pressed == "c":
            self.zones.replace([])
        elif inc := self.monitor.incident:
            action = {"k": Action.IM_OKAY, "o": Action.ON_IT, "f": Action.FALSE_ALARM}.get(pressed)
            if action:
                who = "The person at home" if action is Action.IM_OKAY else "Someone at home"
                self.monitor.respond(inc.id, action, who)

    def _on_mouse(self, event: int, x: int, y: int, *_: object) -> None:
        if event != cv2.EVENT_LBUTTONDOWN or self.drawing is None:
            return
        left, top, width, height = self.look.picture
        px, py = (x - left) / width, (y - top) / height
        if 0 <= px <= 1 and 0 <= py <= 1:
            self.corners.append((round(px, 4), round(py, 4)))

    # What to say

    @property
    def fps(self) -> float:
        t = self._times
        return (len(t) - 1) / (t[-1] - t[0]) if len(t) > 1 and t[-1] > t[0] else 0.0

    @property
    def silent_seconds(self) -> float:
        """How old the picture is."""
        return time.monotonic() - (self._times[-1] if self._times else self.started)

    @property
    def stale(self) -> bool:
        return not self._times or self.silent_seconds > STALE_SECONDS

    def narrative(self) -> str:
        """Two or three plain sentences about what is going on."""
        if self.drawing is not None:
            return (
                f"Click the corners of the {self.drawing.value} in the picture, "
                "then press Enter. Esc cancels."
            )
        m, now = self.monitor, self.monitor.clock.now()
        reading = self.reading
        if inc := m.incident:
            until = inc.paused_until  # read once: another thread may start the alerts again
            if inc.status is Status.PAUSED and until is not None:
                left = clock_text(until - now)
                return (
                    f"{inc.acked_by} is on it. Alerts start again in {left} unless this is closed."
                )
            tier, seconds = m.next_alert(inc, now)
            what = {
                1: "the primary contact is alerted",
                2: "everyone is alerted",
                3: "an urgent alert goes to everyone",
            }[tier]
            where = {
                Posture.UPRIGHT: "Back up after being down.",
                Posture.SITTING: "Sitting up after being down.",
                Posture.LOW: "Still down.",
            }.get(reading.obs.posture if reading else Posture.ABSENT, "Not clearly visible.")
            if self.stale:  # the last picture says nothing about now
                where = "No picture."
            elif reading and reading.obs.track != inc.track and reading.obs.posture in SEEN_UP:
                where = "Someone is there, but whoever fell has not been seen getting up."
            return f"{where} In {clock_text(seconds)}, {what}. Press K if you are okay."
        if self.stale:
            until = "it is back" if self.frames else "there is one"
            return f"No picture. Falls cannot be detected until {until}."
        progress = m.progress()
        if progress.since_fall is not None:
            return "Fall seen. Checking whether you get up."
        if reading is None or reading.obs.posture is Posture.ABSENT:
            return "Nobody in the picture."
        text = self.labels.story()
        if reading.obs.on_floor and progress.on_floor >= 1:
            limit = m.timers.lying_without_fall
            text += f" On the floor for {progress.on_floor:.0f} of {limit:.0f} s before an alert."
        elif not reading.whole_body:
            text += " Only part of you is visible. Step back for the best fall detection."
        else:
            text += " No fall seen."
        return text
