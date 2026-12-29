"""One frame in, one observation out. Also keeps the pictures the dashboard may show."""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import Executor, ThreadPoolExecutor
from typing import Protocol

import cv2
import numpy as np

from .camera import Frame
from .detector import FallDetector, Reading
from .incident import Posture
from .monitor import Monitor
from .pose import Person, draw_skeleton
from .tracker import Tracker

log = logging.getLogger(__name__)

VIEW_WIDTH = 960
BACKGROUND = (38, 32, 28)  # BGR
COLORS = {
    Posture.UPRIGHT: (170, 205, 120),
    Posture.SITTING: (200, 190, 150),
    Posture.LOW: (80, 120, 255),
    Posture.UNCLEAR: (150, 150, 150),
}


class View:
    """The latest pictures, in memory only. Nothing here is ever written to disk."""

    def __init__(self, show_video: bool = False) -> None:
        self.show_video = show_video
        self._lock = threading.Lock()
        self._raw: np.ndarray | None = None
        self._drawn: np.ndarray | None = None
        self.reading: Reading | None = None
        self.closed = False
        self._times: deque[float] = deque(maxlen=30)

    def update(
        self,
        image: np.ndarray,
        person: Person | None,
        reading: Reading,
        people: Sequence[Person] = (),
        latency_ms: float = 0,
        rules_ms: float = 0,
    ) -> None:
        scale = VIEW_WIDTH / image.shape[1]
        size = (VIEW_WIDTH, round(image.shape[0] * scale))
        if self.show_video:
            canvas = cv2.resize(image, size)
        else:
            canvas = np.full((size[1], size[0], 3), BACKGROUND, np.uint8)
        if person is not None:
            draw_skeleton(canvas, person.scaled(scale), COLORS[reading.obs.posture], thickness=4)
        with self._lock:
            self._raw, self._drawn, self.reading = image, canvas, reading
            self._times.append(time.monotonic())

    def idle(self) -> None:
        """Nothing to do: the dashboard asks for its own pictures."""

    @property
    def fps(self) -> float:
        with self._lock:
            t = list(self._times)
        if len(t) < 2 or time.monotonic() - t[-1] > 2:
            return 0.0
        return (len(t) - 1) / (t[-1] - t[0])

    def jpeg(self, raw: bool = False) -> bytes | None:
        with self._lock:
            image = self._raw if raw else self._drawn
        if image is None:
            return None
        return cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()


class Display(Protocol):
    closed: bool  # the user closed it, so stop

    def update(
        self,
        image: np.ndarray,
        person: Person | None,  # the one being followed
        reading: Reading,
        people: Sequence[Person] = (),  # everyone in view
        latency_ms: float = 0,  # from the picture to the decision
        rules_ms: float = 0,  # of that, following and measuring the person
    ) -> None: ...

    def idle(self) -> None: ...


class Source(Protocol):
    live: bool

    def frames(self): ...


class Pipeline:
    def __init__(
        self,
        estimate: Callable[[np.ndarray], list[Person]] | None,
        detector: FallDetector,
        monitor: Monitor,
        view: Display | None = None,
    ) -> None:
        self._estimate = estimate
        self._detector = detector
        self._monitor = monitor
        self._view = view
        self._tracker = Tracker()
        self._new: tuple | None = None  # decided, but not on the screen yet

    def process(self, frame: Frame) -> Reading:
        """One step after the other, for checking a clip as fast as possible."""
        reading = self._decide(frame, self._find(frame))
        self._show()
        self._monitor.frame_arrived()
        return reading

    def _find(self, frame: Frame) -> Sequence[Person]:
        if frame.people is not None:
            return frame.people
        assert self._estimate is not None
        return self._estimate(frame.image)

    def _decide(self, frame: Frame, people: Sequence[Person]) -> Reading:
        began = time.perf_counter()
        person = self._tracker.update(frame.t, people, self._monitor.down)
        height, width = frame.image.shape[:2]
        reading = self._detector.update(frame.t, person, self._tracker.track, width, height)
        self._monitor.observe(reading.obs)
        rules_ms = (time.perf_counter() - began) * 1000
        latency_ms = (self._monitor.clock.now() - frame.t) * 1000
        self._new = frame.image, person, reading, people, latency_ms, rules_ms
        return reading

    def _show(self) -> None:
        """The newest decision. Without one, only keep the window alive."""
        new, self._new = self._new, None
        if self._view is None:
            return
        if new is None:
            self._view.idle()
        else:
            self._view.update(*new)

    def run(self, source: Source) -> None:
        """Returns when a clip ends or the window is closed. A live camera is never given up.

        The pose model has its own thread. While it looks at a picture, this thread draws the
        one before, because a window can only be drawn from the main thread.
        """
        with ThreadPoolExecutor(1, "pose") as model:
            while True:
                try:
                    for frame in source.frames():
                        if self._view is not None and self._view.closed:
                            return
                        self._handle(frame, source.live, model)
                    self._handle(None, source.live, model)  # shows the last picture
                    return
                except Exception:
                    if not source.live:
                        raise
                    log.exception("The camera failed and will be tried again")
                    time.sleep(1)

    def _handle(self, frame: Frame | None, live: bool, model: Executor) -> None:
        try:
            if frame is None:
                self._show()
                return
            people = model.submit(self._find, frame)
            try:
                self._show()
            finally:  # a broken window must not stop the monitoring
                self._decide(frame, people.result())
            # Last on purpose: if anything above fails, the camera counts as lost and says so.
            self._monitor.frame_arrived()
        except Exception:
            if not live:
                raise
            log.exception("A picture could not be processed")
            time.sleep(0.5)
