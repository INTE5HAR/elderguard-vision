"""Clips, webcams, and a network camera played by a small local server that can stall and vanish."""

import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import ClassVar

import cv2
import numpy as np
import pytest

from elderguard import camera as camera_module
from elderguard.camera import (
    FileSource,
    NetworkCamera,
    SourceError,
    Webcam,
    hide_password,
    open_source,
)
from elderguard.clock import FakeClock, SystemClock

# Clips


def test_file_source_samples_at_the_requested_rate(tmp_path):
    path = str(tmp_path / "clip.avi")
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 30, (64, 48))
    for i in range(60):
        out.write(np.full((48, 64, 3), i * 4, np.uint8))
    out.release()
    frames = list(FileSource(path, FakeClock(0), fps=10, realtime=False).frames())
    assert len(frames) == 20
    assert frames[-1].t == pytest.approx(1.9)


def test_a_clip_does_not_fall_behind_on_a_slow_computer(tmp_path, monkeypatch):
    path = str(tmp_path / "clip.avi")
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 30, (64, 48))
    for i in range(90):
        out.write(np.full((48, 64, 3), i, np.uint8))
    out.release()
    clock, late = FakeClock(0), []
    monkeypatch.setattr(camera_module.time, "sleep", clock.advance)
    for frame in FileSource(path, clock, fps=30).frames():
        late.append(clock.now() - frame.t)
        clock.advance(0.1)  # as long as three pictures of the clip
    assert max(late) < 0.04 and clock.now() == pytest.approx(3, abs=0.2)


def test_missing_file_gives_a_clear_error():
    with pytest.raises(SourceError, match="not found"):
        FileSource("nope.mp4", FakeClock())


# Webcams


class FakeCapture:
    """A camera that works, drops out, then comes back."""

    plans: ClassVar[list] = []

    def __init__(self, source):
        self.plan = FakeCapture.plans.pop(0) if FakeCapture.plans else None
        self.n = 0

    def isOpened(self):
        return self.plan is not None

    def set(self, *_):
        return True

    def release(self):
        self.plan = None

    def grab(self):
        self.n += 1
        return self.n <= self.plan

    def retrieve(self):
        raise NotImplementedError  # each test says what the camera sees


def test_a_lost_camera_yields_nothing_then_reconnects(monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(camera_module.cv2, "VideoCapture", FakeCapture)
    monkeypatch.setattr(camera_module.time, "sleep", clock.advance)
    monkeypatch.setattr(FakeCapture, "plans", [3, None, 1000])
    monkeypatch.setattr(
        FakeCapture,
        "retrieve",
        lambda self: (clock.advance(0.03), np.full((48, 64, 3), self.n % 255, np.uint8)),
    )
    frames = Webcam("0", clock, fps=1e9).frames()
    got = [next(frames) for _ in range(250)]
    pictures = [g is not None for g in got]
    assert pictures[:3] == [True] * 3 and pictures[3] is False and pictures[-1] is True
    gap = got[-1].t - got[2].t
    assert gap > camera_module.HICCUP_SECONDS


def test_it_waits_for_camera_permission_but_not_for_ever(monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(camera_module.cv2, "VideoCapture", FakeCapture)
    monkeypatch.setattr(camera_module.time, "sleep", clock.advance)
    monkeypatch.setattr(FakeCapture, "plans", [None, None, None, 5])
    Webcam("0", clock)
    with pytest.raises(SourceError, match="Privacy"):
        Webcam("0", clock)


def test_a_frozen_camera_stops_counting_as_a_picture(monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(camera_module.cv2, "VideoCapture", FakeCapture)
    monkeypatch.setattr(FakeCapture, "plans", [10_000])
    monkeypatch.setattr(
        FakeCapture, "retrieve", lambda self: (clock.advance(0.1), np.ones((48, 64, 3), np.uint8))
    )
    frames = Webcam("0", clock, fps=1e9).frames()
    got = [next(frames) for _ in range(100)]
    assert got[0] is not None and got[-1] is None


# Network cameras


class FakeCamera:
    """Sends numbered pictures over HTTP at a fixed pace, like a camera that never waits."""

    def __init__(self, port=0, fps=50):
        self.sent, self.stalled = {}, False
        camera = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    while not camera.closed:
                        time.sleep(1 / fps)
                        if camera.stalled:
                            continue
                        n = len(camera.sent)
                        camera.sent[n] = time.monotonic()
                        jpeg = cv2.imencode(".jpg", _picture(n))[1].tobytes()
                        head = f"Content-Type: image/jpeg\r\nContent-Length: {len(jpeg)}\r\n\r\n"
                        self.wfile.write(b"--frame\r\n" + head.encode() + jpeg + b"\r\n")
                except OSError:
                    pass  # the reader hung up

            def log_message(self, *_):
                pass

        self.closed = False
        self._server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self._server.daemon_threads = True
        self.port = self._server.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}/video"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def close(self):
        self.closed = True
        self._server.shutdown()
        self._server.server_close()


def _picture(n):
    """The number as 16 black or white blocks, so it survives JPEG."""
    bits = np.array([(n >> i) & 1 for i in range(16)], np.uint8).reshape(4, 4) * 255
    return cv2.cvtColor(np.kron(bits, np.ones((40, 40), np.uint8)), cv2.COLOR_GRAY2BGR)


def _number(image):
    bits = image[20::40, 20::40, 0].reshape(-1) > 127
    return sum(1 << i for i, bit in enumerate(bits) if bit)


@pytest.fixture
def quick(monkeypatch):
    monkeypatch.setattr(camera_module, "RECONNECT_SECONDS", 0.1)
    monkeypatch.setattr(camera_module, "NETWORK_TIMEOUT_MS", 700)


def pictures(frames, seconds):
    end = time.monotonic() + seconds
    for frame in frames:
        if frame is not None:
            yield frame
        if time.monotonic() > end:
            return


def test_a_slow_computer_sees_the_newest_picture_not_a_growing_queue(quick):
    camera = FakeCamera(fps=50)
    try:
        frames = NetworkCamera(camera.url, SystemClock(), fps=1000).frames()
        next(pictures(frames, 15))
        delays = []
        for frame in pictures(frames, 2.5):
            delays.append(time.monotonic() - camera.sent[_number(frame.image)])
            time.sleep(0.1)  # five times slower than the camera
        assert len(delays) > 10
        assert max(delays[-5:]) < 0.5
    finally:
        camera.close()


def test_a_stalled_camera_keeps_the_window_alive_then_comes_back(quick):
    camera = FakeCamera()
    try:
        frames = NetworkCamera(camera.url, SystemClock(), fps=100).frames()
        next(pictures(frames, 15))
        camera.stalled = True
        time.sleep(0.2)
        next(frames)
        began = time.monotonic()
        assert [next(frames) for _ in range(5)] == [None] * 5
        assert time.monotonic() - began < 2  # the window can be redrawn meanwhile
        time.sleep(1)
        camera.stalled = False
        assert next(pictures(frames, 15), None) is not None
    finally:
        camera.close()


def test_a_camera_that_is_off_at_the_start_does_not_end_the_program(quick, capfd):
    """After a power cut the computer may be ready before the camera is."""
    secret = "rtsp://admin:SECRET@127.0.0.1:9/live"
    frames = open_source(secret, SystemClock()).frames()
    assert [next(frames) for _ in range(5)] == [None] * 5
    time.sleep(0.5)
    out, err = capfd.readouterr()
    assert "SECRET" not in out + err


@pytest.mark.parametrize("password", ["SECRET@more", "SECRET/more", "SECRET#more", "SECRET?more"])
def test_a_password_that_breaks_the_address_is_explained_not_printed(password):
    """FFmpeg would take part of it for the name of the camera, and print that."""
    with pytest.raises(SourceError, match="%40") as e:
        open_source(f"rtsp://admin:{password}@192.168.1.5/live", SystemClock())
    assert "SECRET" not in str(e.value) and "more" not in str(e.value)


@pytest.mark.parametrize(
    "address",
    [
        "rtsp://admin:SECRET@192.168.1.5/live",
        "rtsp://admin:SECRET@more@192.168.1.5:554/live",
        "rtsp://admin:SECRET/more@192.168.1.5/live",
        "rtsp://192.168.1.5:554/user=admin&password=SECRET&channel=1",
        "http://192.168.1.5/video?user=admin&pwd=SECRET",
    ],
)
def test_only_the_host_of_a_camera_address_is_shown(address):
    shown = hide_password(address)
    assert "SECRET" not in shown and "more" not in shown
    assert "192.168.1.5" in shown
