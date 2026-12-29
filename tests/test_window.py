"""The live window, in both of its looks. No real window is ever opened here."""

import math
from dataclasses import fields, replace
from itertools import pairwise

import cv2
import numpy as np
import pytest

from elderguard.cli import _camera_name
from elderguard.clock import FakeClock
from elderguard.config import Contact
from elderguard.detector import DetectorSettings, FallDetector
from elderguard.incident import Posture, Timers
from elderguard.monitor import Monitor
from elderguard.pose import Person
from elderguard.store import Store
from elderguard.synthetic import Actor, Step
from elderguard.tracker import Tracker
from elderguard.ui import facts, simple, technical
from elderguard.ui.draw import text_width
from elderguard.ui.labels import Label
from elderguard.ui.window import Window
from elderguard.zones import ZoneKind, Zones

FPS = 12
STAND = Step("stand", 0.6, 0.9, move=0, hold=5)
FALL = Step("lie", 0.6, 0.93, move=0.7, hold=1)
LIE = Step("lie", 0.6, 0.93, move=0, hold=4)


@pytest.fixture
def window():
    clock = FakeClock()
    rina = Contact("Rina", 1, primary=True)
    monitor = Monitor(Store(":memory:"), contacts=[rina], clock=clock, watch_feed=False)
    w = Window(monitor, Zones())
    w._refresh = lambda wait: None
    w.clock = clock
    detector, tracker = FallDetector(), Tracker()

    def play(*steps, width=960, height=540, others=()):
        actor = Actor(steps, width, height)
        for i in range(round(actor.duration * FPS)):
            t = clock.advance(1 / FPS)
            people = [*actor.at(i / FPS), *others]
            p = tracker.update(t, people, monitor.down)
            reading = detector.update(t, p, tracker.track, width, height)
            monitor.observe(reading.obs)
            w.update(np.zeros((height, width, 3), np.uint8), p, reading, people)

    w.play = play
    return w


def press(window, *keys):
    for key in keys:
        window.on_key(key if isinstance(key, int) else ord(key))


def lose_the_picture(window, seconds=10):
    window._times.append(window._times[-1] - seconds)


def values(rows):
    return {row.name.strip(): row.value for row in rows}


def test_window_reports_a_fall_and_im_okay_closes_it(window):
    window.play(STAND)
    assert window.labels.top is Label.STANDING and "No fall seen" in window.narrative()
    window.play(Step("stand", 0.6, 0.9, 0, 0), FALL)
    assert window.narrative().startswith("Fall seen")
    window.play(LIE)
    assert window.monitor.incident and window.simple.rows()[0][0] is Label.FALL
    assert "alerted" in window.narrative()
    press(window, "k")
    assert window.monitor.incident is None


def test_an_open_incident_stays_on_top_when_the_label_changes(window):
    """In the reference clip the red label gave way to "unclear" with the person still down."""
    window.play(STAND, FALL, LIE)
    window.play(Step("lie", 0.6, 0.93, move=0, hold=20, seen="no"))
    assert window.labels.top in (Label.NOBODY, Label.FALL)
    assert window.simple.rows()[0][0] is Label.FALL


def test_a_helper_is_not_shown_as_the_person_getting_up(window):
    window.play(STAND, FALL, LIE)
    window.play(Step("stand", 0.65, 0.9, move=0, hold=9))
    assert window.monitor.incident and window.reading.obs.posture is Posture.UPRIGHT
    assert "not been seen getting up" in window.narrative()


def test_an_old_picture_does_not_look_live(window):
    window.play(STAND)
    lose_the_picture(window)
    assert window.narrative().startswith("No picture")
    assert values(facts.decision(window))["Posture"] == "no picture"
    assert set(values(facts.scores(window)).values()) == {"-"}


def test_a_lost_picture_says_nothing_about_the_person_on_the_floor(window):
    window.play(STAND, FALL, LIE)
    assert window.narrative().startswith("Still down.")
    lose_the_picture(window)
    assert window.narrative().startswith("No picture. In 0:")  # the alerts go on
    known = values(facts.decision(window))
    assert known["Rule"] == "-" and known["Incident"].endswith("fall, tier 0")


@pytest.mark.parametrize("size", [(960, 540), (640, 480), (540, 960)])
@pytest.mark.parametrize("look", ["technical", "simple"])
def test_zones_are_drawn_with_the_mouse(window, look, size):
    window.play(STAND, width=size[0], height=size[1])
    press(window, *("r" if look == "simple" else ""), "b")
    left, top, width, height = window.look.picture
    corners = [(0.25, 0.25), (0.75, 0.25), (0.75, 0.5)]
    for x, y in [*corners, (0.5, 1.2)]:  # the last is below the picture
        window._on_mouse(cv2.EVENT_LBUTTONDOWN, left + x * width, top + y * height)
    press(window, 13)
    [zone] = window.zones.all
    assert zone.kind is ZoneKind.BED
    assert np.allclose(zone.points, corners, atol=0.01)


STATES = {
    "before the first picture": lambda w: None,
    "nobody": lambda w: w.play(Step("stand", 0.5, 0.9, 0, 1, seen="no")),
    "unclear": lambda w: w.play(Step("stand", 0.5, 0.9, 0, 1, seen="unclear")),
    "close up": lambda w: w.play(Step("chair", 0.5, 1.6, 0, 2, size=2)),
    "standing": lambda w: w.play(STAND),
    "at the edge": lambda w: w.play(Step("stand", 0.97, 0.9, 0, 2)),
    "several people": lambda w: w.play(STAND, others=Actor([STAND]).at(0)),
    "fall seen": lambda w: w.play(STAND, FALL),
    "incident": lambda w: (w.play(STAND, FALL, LIE), w.say("Are you okay?")),
    "paused": lambda w: (w.play(STAND, FALL, LIE), press(w, "o")),
    "closed": lambda w: (w.play(STAND, FALL, LIE), press(w, "k")),
    "no picture": lambda w: (w.play(STAND), lose_the_picture(w)),
    "drawing a zone": lambda w: (w.play(STAND), press(w, "s"), w.corners.append((0.1, 0.1))),
    "settings": lambda w: (w.play(STAND), press(w, "p")),
    "nothing but numbers": lambda w: (w.play(STAND), press(w, "v", "t")),
    "4:3": lambda w: w.play(STAND, FALL, width=640, height=480),
    "portrait": lambda w: w.play(STAND, FALL, width=540, height=960),
}


@pytest.mark.parametrize("state", STATES)
def test_both_looks_can_draw_every_state(window, state):
    STATES[state](window)
    window.drawing, drawing = None, window.drawing  # or R would be ignored
    for look, scale in ((window.technical, technical.SCALE), (window.simple, 1)):
        assert window.look is look
        press(window, "r")
        window.drawing = drawing
        image = look.render()
        window.drawing = None
        assert image.shape == (look.size[1] * scale, look.size[0] * scale, 3)
        assert image.std() > 5
    assert window.look is window.technical


def test_nothing_is_drawn_beside_the_picture(window):
    """The model guesses joints outside the picture, and the ruler can be taller than it."""
    window.play(STAND)
    look, (left, top, width, height) = window.technical, window.technical.picture
    look._numbers_until = math.inf  # the numbers stay as they are

    def around():
        image = look.render().copy()
        image[top : top + height, left : left + width] = 0
        return image[technical.HEAD * technical.SCALE :]  # the clock in the header may move on

    before = around()
    outside = np.resize([(-8, 270), (968, 270), (480, -8), (480, 548)], (17, 2)).astype(float)
    scores = np.resize([0.9, 0.9, 0.1], 17)
    window.person = Person(outside, scores, np.array([-10.0, -10, 970, 550]))
    window.reading = replace(window.reading, shoulder_height=0.5, size=2000.0)
    assert np.array_equal(before, around())


def test_the_line_of_keys_stays_the_same(window):
    """Text that is drawn over itself gets bolder."""

    def keys():
        window.technical._numbers_until = 0
        return window.technical.render()[technical.BOTTOM * technical.SCALE :].copy()

    first = keys()
    assert first.std() > 5 and np.array_equal(first, keys())


def test_the_keys_fit_into_the_window():
    assert text_width(technical.KEYS, 12) <= technical.WIDTH - 2 * technical.GAP
    assert text_width(simple.KEYS, 11, "menlo") <= simple.WIDTH - simple.MARGIN


def test_labels_of_nearby_limits_do_not_overlap():
    places = technical._apart([33, 40, 48, 62], 12)
    assert all(b - a > 11.9 for a, b in pairwise(places))
    assert technical._apart([10, 60], 12) == [10, 60]


def test_the_technical_look_explains_the_decision(window):
    window.play(STAND)
    known = values(facts.decision(window))
    assert known["Posture"] == "standing" and "standing height" in known["Rule"]
    assert known["Fall flag"] == "no" and known["Incident"] == "none"
    assert values(facts.timers(window))["On the floor"] == "0.0 / 60 s"

    window.play(Step("stand", 0.6, 0.9, 0, 0), FALL)
    known = values(facts.decision(window))
    assert known["On the floor"] == "yes" and known["Fall flag"].startswith("yes, ")
    assert known["May be down"] == window.reading.obs.track
    limits = values(facts.timers(window))
    assert limits["On the floor"].endswith("/ 3 s") and limits["Next alert"] == "-"

    window.play(LIE)
    known = values(facts.decision(window))
    assert known["Fall flag"] == "led to the open incident"
    assert known["Incident"].startswith(window.monitor.incident.id)
    assert values(facts.timers(window))["Next alert"].startswith("primary 0:2")
    log = [facts.describe(e) for e in facts.log(window, 20)]
    assert log[0] == "Incident opened: fall, then still on the floor"
    assert "Posture: low" in log and any(line.startswith("Fall flag: ") for line in log)


def test_a_message_that_does_not_get_through_is_visible(window):
    window.play(STAND, FALL, LIE)
    window.clock.advance(31)
    window.monitor.tick()
    store = window.monitor.store
    assert values(facts.alerts(window))["Delivery"] == "1 waiting"
    store.mark_retry(store.messages(1)[0].id, window.clock.now() + 60, "no connection")
    assert values(facts.alerts(window))["Delivery"] == "1 waiting: no connection"
    store.mark_sent(store.messages(1)[0].id)
    assert values(facts.alerts(window))["Delivery"] == "sent"
    window.note = "practice, not sent"
    assert values(facts.alerts(window))["Delivery"] == "practice, not sent"


def test_every_setting_is_shown_with_its_name_in_the_settings_file():
    for section in (Timers(), DetectorSettings()):
        shown = facts.settings(section)
        assert [row.name for row in shown] == [f.name for f in fields(section)]
        assert not any("default" in row.value for row in shown)
    assert values(facts.settings(Timers(recovery=6)))["recovery"] == "(default 15) 6"


def test_the_skeleton_can_be_switched_off_in_each_look(window):
    assert window.technical.skeleton and not window.simple.skeleton
    press(window, "t", "r", "t")
    assert not window.technical.skeleton and window.simple.skeleton


@pytest.mark.parametrize(
    ("address", "shown"),
    [
        ("0", "webcam 0"),
        ("/Users/someone/Private/clip.mp4", "clip.mp4"),
        ("rtsp://user:secret@192.168.1.20:554/secret?key=secret", "rtsp://192.168.1.20:554"),
    ],
)
def test_the_camera_is_shown_without_password_or_folders(address, shown):
    assert _camera_name(address) == shown
