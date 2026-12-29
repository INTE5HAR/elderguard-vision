"""Where pictures come from: a webcam, a video file or an RTSP camera."""

from __future__ import annotations

import logging
import re
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .clock import Clock
from .pose import Person

log = logging.getLogger(__name__)

RECONNECT_SECONDS = 3
PERMISSION_SECONDS = 45  # how long to wait for someone to answer the camera question
HICCUP_SECONDS = 2  # a webcam may give nothing for a moment while it starts
FROZEN_SECONDS = 5
# Compressed video of a still, dark room can repeat exactly until the next full picture.
NETWORK_FROZEN_SECONDS = 30
NETWORK_TIMEOUT_MS = 8000  # give up on a silent camera and connect again


class SourceError(Exception):
    """The video could not be opened. The message says what to try."""


@dataclass(frozen=True, slots=True)
class Frame:
    t: float
    image: np.ndarray
    people: list[Person] | None = None  # already known in the synthetic demo


def hide_password(address: str) -> str:
    """Only the kind of address and the host. Cameras keep passwords in the path as well."""
    kind, _, rest = address.partition("://")
    host = re.split(r"[/?]", rest.rpartition("@")[2])[0]
    return f"{kind}://{host}"


class FileSource:
    """Plays a clip at normal speed, or as fast as possible with `realtime=False`."""

    live = False

    def __init__(self, path: str | Path, clock: Clock, fps: float = 12, realtime: bool = True):
        if not Path(path).exists():
            raise SourceError(f"Video file not found: {path}")
        self._cap = cv2.VideoCapture(str(path))
        if not self._cap.isOpened():
            raise SourceError(f"This file could not be opened as a video: {path}")
        self._clock, self._realtime = clock, realtime
        self._native = self._cap.get(cv2.CAP_PROP_FPS) or 30
        self._gap = 1 / fps

    def frames(self) -> Iterator[Frame]:
        start, due, i = self._clock.now(), 0.0, 0
        try:
            while self._cap.grab():
                at = i / self._native
                i += 1
                if at + 1e-6 < due:
                    continue
                due = max(due + self._gap, at)
                if self._realtime:
                    wait = start + at - self._clock.now()
                    if wait < -self._gap:
                        continue  # this computer is too slow: skip pictures, as a camera would
                    time.sleep(max(0.0, wait))
                ok, image = self._cap.retrieve()
                if ok:
                    yield Frame(start + at, image)
        finally:
            self._cap.release()


class Webcam:
    """A camera plugged into this computer. Reconnects for ever, and never invents frames."""

    live = True

    def __init__(self, number: str, clock: Clock, fps: float = 12) -> None:
        self._number = int(number)
        self._clock = clock
        self._gap = 1 / fps
        self._cap = self._open() or self._wait_for_permission()
        if self._cap is None:
            raise SourceError(
                f"Camera {number} could not be opened. On a Mac, allow the app you are "
                "running this from (VS Code or Terminal) in System Settings > Privacy & Security "
                "> Camera, then quit and reopen that app. Another app may also be using it."
            )

    def _wait_for_permission(self) -> cv2.VideoCapture | None:
        """On a Mac the first attempt always fails: it only makes the question appear."""
        print("\nWaiting for the camera. If your Mac asks for permission, click Allow.")
        give_up = self._clock.now() + PERMISSION_SECONDS
        while self._clock.now() < give_up:
            time.sleep(1)
            if cap := self._open():
                return cap
        return None

    def _open(self) -> cv2.VideoCapture | None:
        cap = cv2.VideoCapture(self._number)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            return cap
        cap.release()
        return None

    def frames(self) -> Iterator[Frame | None]:
        """Yields None while there is no new picture, so a window can stay responsive."""
        due = 0.0
        failing_since, retry_at = None, 0.0
        frozen = _FrozenCheck(FROZEN_SECONDS)
        while True:
            now = self._clock.now()
            if self._cap is None:
                if now >= retry_at:
                    self._cap = self._open()
                    retry_at = now + RECONNECT_SECONDS
                if self._cap is None:
                    time.sleep(0.05)
                    yield None
                continue
            if not self._cap.grab():
                failing_since = failing_since or now
                if now - failing_since >= HICCUP_SECONDS:
                    log.warning("Lost the picture from the camera, reconnecting")
                    self._cap.release()
                    self._cap, failing_since = None, None
                    retry_at = now + RECONNECT_SECONDS
                time.sleep(0.05)
                yield None
                continue
            failing_since = None
            now = self._clock.now()
            if now < due:
                continue
            due = now + self._gap * 0.9
            ok, image = self._cap.retrieve()
            if not ok or image is None:
                continue
            yield None if frozen(now, image) else Frame(now, image)


class NetworkCamera:
    """An RTSP or other network camera, read in its own thread.

    A camera sends at its own pace and does not wait. Reading it in the video loop would fall
    further behind whenever this computer is the slower one, and would freeze the window while
    the network stalls. So the thread keeps only the newest picture.

    It never gives up, not even at the start: after a power cut this computer may be ready
    before the camera is, and an incident that was open must go on alerting meanwhile.
    """

    live = True

    def __init__(self, address: str, clock: Clock, fps: float = 12) -> None:
        login = address.partition("://")[2].rpartition("@")[0]
        if re.search("[@/?#]", login):
            # FFmpeg would take part of the password for the host, and print it.
            raise SourceError(
                "The camera's user name or password contains @, /, ? or #. In ELDERGUARD_CAMERA, "
                "write them as %40, %2F, %3F and %23."
            )
        self._address, self._name = address, hide_password(address)
        self._clock = clock
        self._gap = 1 / fps
        self._ready = threading.Condition()
        self._newest: Frame | None = None
        self._working: bool | None = None
        threading.Thread(target=self._read_for_ever, daemon=True, name="camera").start()

    def frames(self) -> Iterator[Frame | None]:
        """Yields None while there is no new picture, so a window can stay responsive."""
        frozen = _FrozenCheck(NETWORK_FROZEN_SECONDS)
        while True:
            with self._ready:
                self._ready.wait_for(lambda: self._newest is not None, timeout=0.1)
                frame, self._newest = self._newest, None
            yield None if frame is None or frozen(frame.t, frame.image) else frame

    def _read_for_ever(self) -> None:
        while True:
            try:
                self._read()
            except Exception as e:  # not its text, which may contain the address and password
                log.warning("Reading %s failed (%s)", self._name, type(e).__name__)
            time.sleep(RECONNECT_SECONDS)

    def _read(self) -> None:
        # Naming FFmpeg matters: left to choose, OpenCV prints the whole address on a failure,
        # password included.
        timeouts = [
            cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
            NETWORK_TIMEOUT_MS,
            cv2.CAP_PROP_READ_TIMEOUT_MSEC,
            NETWORK_TIMEOUT_MS,
        ]
        cap = cv2.VideoCapture(self._address, cv2.CAP_FFMPEG, timeouts)
        try:
            due = 0.0
            while cap.isOpened() and cap.grab():
                self._say(True)
                now = self._clock.now()
                if now < due:
                    continue
                due = now + self._gap * 0.9
                ok, image = cap.retrieve()
                if ok and image is not None:
                    with self._ready:
                        self._newest = Frame(now, image)
                        self._ready.notify()
        finally:
            cap.release()
        self._say(False)

    def _say(self, working: bool) -> None:
        """Only changes are worth a line in the log."""
        if working is self._working:
            return
        self._working = working
        if working:
            log.info("Receiving pictures from %s", self._name)
        else:
            log.warning(
                "No picture from %s. Check the address, the network and the password. "
                "Trying again until it works.",
                self._name,
            )


class _FrozenCheck:
    """A camera sensor always has some noise, so exactly repeating pictures mean it is stuck."""

    def __init__(self, seconds: float) -> None:
        self._seconds = seconds
        self._since: float | None = None
        self._last: np.ndarray | None = None

    def __call__(self, now: float, image: np.ndarray) -> bool:
        small = image[::16, ::16].copy()
        same = self._last is not None and np.array_equal(small, self._last)
        self._last = small
        self._since = (self._since or now) if same else None
        return self._since is not None and now - self._since >= self._seconds


def open_source(source: str, clock: Clock, fps: float = 12) -> FileSource | Webcam | NetworkCamera:
    if source.isdigit():
        return Webcam(source, clock, fps)
    if "://" in source:
        return NetworkCamera(source, clock, fps)
    return FileSource(source, clock, fps)
