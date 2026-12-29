"""Milestones 3 and 4: tracking, posture rules, zones and the whole path from pose to incident."""

import cv2
import numpy as np
import pytest

from elderguard.camera import Frame
from elderguard.clock import FakeClock
from elderguard.config import Contact
from elderguard.detector import FallDetector
from elderguard.incident import Posture
from elderguard.monitor import Monitor
from elderguard.pipeline import Pipeline, View
from elderguard.store import Store
from elderguard.synthetic import BED_ZONE, DEMO_STEPS, Actor, Step
from elderguard.tracker import Tracker
from elderguard.ui.labels import Label, Labels
from elderguard.zones import Zone, ZoneKind, Zones, parse

FPS = 12
BED = Zone(ZoneKind.BED, BED_ZONE)


def act(steps, zones=(), seconds=None, helper=(), arrives=0.0):
    """Play a script through tracker, detector and engine. Returns monitor and readings.

    `helper` is a second person's script, starting after `arrives` seconds.
    """
    clock, z = FakeClock(), Zones()
    z.replace(zones)
    monitor = Monitor(Store(":memory:"), contacts=[Contact("Rina", 1, True)], clock=clock)
    actor, second = Actor(steps), Actor(helper)
    pipeline = Pipeline(None, FallDetector(z), monitor)
    blank = np.zeros((actor.height, actor.width, 3), np.uint8)
    readings = []
    for i in range(round((seconds or actor.duration) * FPS)):
        people = actor.at(i / FPS)
        if helper and i / FPS >= arrives:
            people += second.at(i / FPS - arrives)
        readings.append(pipeline.process(Frame(clock.now(), blank, people)))
        monitor.tick()
        clock.advance(1 / FPS)
    return monitor, readings


def kinds(monitor):
    return [e.kind for e in reversed(monitor.store.events(100))]


STAND = Step("stand", 0.6, 0.9, move=0, hold=3)


def test_a_fall_opens_an_incident_within_five_seconds():
    monitor, readings = act([STAND, Step("lie", 0.6, 0.93, move=0.7, hold=6)])
    assert monitor.incident.cause == "fall"
    assert sum(r.obs.fall for r in readings) == 1
    [opened] = [e for e in monitor.store.events() if e.kind == "opened"]
    assert opened.t - FakeClock().now() - 3 <= 5


@pytest.mark.parametrize(
    "steps",
    [
        [Step("chair", 0.6, 0.9, move=0.8, hold=70)],
        [Step("sit_floor", 0.6, 0.9, move=1.8, hold=70)],
        [Step("bend", 0.6, 0.9, move=0.7, hold=5), Step("stand", 0.6, 0.9, move=0.7, hold=5)],
        [Step("stand", 0.1, 0.9, move=3), Step("stand", 0.9, 0.9, move=3)],
    ],
    ids=["sit on a chair", "sit on the floor", "pick something up", "walk about"],
)
def test_everyday_movement_is_not_an_incident(steps):
    monitor, readings = act([STAND, *steps])
    assert monitor.incident is None
    assert not any(r.obs.fall for r in readings)


def test_lying_down_slowly_on_the_floor_opens_after_a_minute():
    steps = [STAND, Step("sit_floor", 0.6, 0.9, move=2, hold=1), Step("lie", 0.6, 0.93, 2, 63)]
    monitor, _ = act(steps)
    assert monitor.incident.cause == "long_lie"


@pytest.mark.parametrize("move", [0.6, 2.0], ids=["dropping onto it", "lying down gently"])
def test_lying_on_the_bed_does_not_alert_but_the_same_without_the_zone_does(move):
    steps = [Step("stand", 0.24, 0.72, 0, 3), Step("lie", 0.24, 0.7, move, 70)]
    in_bed, readings = act(steps, [BED])
    assert in_bed.incident is None
    assert any(r.obs.fall for r in readings) == (move < 1)
    assert act(steps)[0].incident is not None


def test_floor_wins_where_it_overlaps_a_bed():
    steps = [Step("stand", 0.24, 0.72, 0, 3), Step("lie", 0.24, 0.7, 0.6, 10)]
    floor = Zone(ZoneKind.FLOOR, BED_ZONE)
    assert act(steps, [BED, floor])[0].incident is not None


def test_getting_up_again_closes_it_before_anyone_is_alerted():
    steps = [
        STAND,
        Step("lie", 0.6, 0.93, move=0.7, hold=5),
        Step("sit_floor", 0.6, 0.9, move=1.5, hold=1),
        Step("stand", 0.6, 0.9, move=1.5, hold=17),
    ]
    monitor, _ = act(steps)
    assert monitor.incident is None
    assert monitor.store.incidents()[0].close_reason == "recovered"
    assert monitor.store.messages() == []


def test_the_demo_story():
    """Bed rest is quiet; the fall opens one incident that survives flicker and occlusion."""
    monitor, readings = act(DEMO_STEPS, [BED], seconds=80)
    opened = [e for e in monitor.store.events(100) if e.kind == "opened"]
    assert len(opened) == 1 and monitor.incident
    assert {Posture.ABSENT, Posture.UNCLEAR} <= {r.obs.posture for r in readings}
    assert "tier1" in kinds(monitor)


def test_restarting_while_the_person_is_already_down_still_notices():
    monitor, _ = act([Step("lie", 0.6, 0.93, move=0, hold=63)])
    assert monitor.incident is not None


# Close to the camera, where only head and shoulders are visible

DESK = Step("chair", 0.5, 2.0, move=0, hold=4, size=2.0)


def test_sitting_at_a_laptop_is_sitting_not_unclear():
    monitor, readings = act([DESK], seconds=30)
    assert {r.obs.posture for r in readings} == {Posture.SITTING}
    assert not any(r.whole_body for r in readings)
    assert monitor.incident is None


def test_sitting_back_down_at_a_laptop_is_not_a_fall():
    """From the first real recording: it said "fall seen" and never decided."""
    up = Step("stand", 0.5, 2.2, move=1, hold=0.5, size=2.0)
    monitor, readings = act([DESK, up, Step("chair", 0.5, 2.0, move=0.8, hold=30, size=2.0)])
    assert not any(r.obs.fall for r in readings)
    assert monitor.incident is None and monitor.progress().since_fall is None


def test_lying_close_to_the_camera_is_seen_without_hips_or_feet():
    lie = Step("lie", 0.1, 1.05, move=1.5, hold=63, size=1.6)
    monitor, readings = act([Step("chair", 0.4, 1.6, 0, 3, size=1.6), lie])
    assert readings[-1].obs.posture is Posture.LOW and not readings[-1].whole_body
    assert monitor.incident is not None


def test_dropping_out_of_the_picture_opens_an_incident():
    monitor, readings = act([DESK, Step("chair", 0.5, 3.6, move=0.8, hold=12, size=2.0)])
    assert sum(r.obs.fall for r in readings) == 1
    assert monitor.incident.cause == "fall_hidden"


def test_walking_out_of_the_picture_does_not():
    steps = [
        DESK,
        Step("stand", 0.5, 2.2, 1, 0, size=2.0),
        Step("stand", 1.9, 2.2, 1, 20, size=2.0),
    ]
    monitor, readings = act(steps)
    assert readings[-1].obs.posture is Posture.ABSENT
    assert monitor.incident is None and monitor.progress().since_fall is None


def test_ducking_down_and_coming_back_does_not():
    duck = Step("chair", 0.5, 3.6, move=0.8, hold=4, size=2.0)
    monitor, _ = act([DESK, duck, Step("chair", 0.5, 2.0, move=1, hold=20, size=2.0)])
    assert monitor.incident is None and monitor.progress().since_fall is None


def test_walking_away_from_the_camera_is_not_a_fall():
    steps = [Step("stand", 0.5, 0.95, 0, 2, size=0.7), Step("stand", 0.5, 0.6, 3, 3, size=0.3)]
    monitor, readings = act(steps)
    assert not any(r.obs.fall or r.obs.posture is Posture.LOW for r in readings)
    assert monitor.incident is None


def test_a_second_drop_out_of_the_picture_is_noticed_too():
    """After ducking once, the detector used to stay "fallen" and ignore the next fall."""
    down = Step("chair", 0.5, 3.6, move=0.8, hold=3, size=2.0)
    back = Step("chair", 0.5, 2.0, move=1, hold=10, size=2.0)
    monitor, readings = act([DESK, down, back, down, Step("chair", 0.5, 3.6, 0, 12, size=2.0)])
    assert sum(r.obs.fall for r in readings) == 2
    assert monitor.incident.cause == "fall_hidden"


def test_a_fall_that_ends_half_hidden_opens_an_incident():
    """Too little shows to judge the pose. That is not the same as being fine."""
    drop = Step("chair", 0.5, 2.6, move=0.4, size=2.0)
    unclear = Step("chair", 0.5, 2.6, move=0, hold=12, seen="unclear", size=2.0)
    monitor, readings = act([DESK, drop, unclear])
    assert readings[-1].obs.posture is Posture.UNCLEAR
    assert monitor.incident is not None


# Somebody else in the room. The person who fell is at 0.6, the helper right beside them.

FALL = [STAND, Step("lie", 0.6, 0.93, move=0.7, hold=3.5)]
OUT_OF_SIGHT = Step("lie", 0.6, 0.93, move=0, hold=60, seen="no")
HELPER = [Step("stand", 0.65, 0.9, move=0, hold=90)]


def test_a_helper_beside_a_hidden_person_does_not_close_the_incident():
    monitor, _ = act([*FALL, OUT_OF_SIGHT], helper=HELPER, arrives=8)
    assert monitor.incident
    assert "tier1" in kinds(monitor) and "upright" not in kinds(monitor)


def test_a_helper_does_not_take_over_when_the_pose_flickers():
    lying = Step("lie", 0.6, 0.93, move=0, hold=60, seen="flicker")
    monitor, _ = act([*FALL, lying], helper=HELPER, arrives=8)
    assert monitor.incident
    assert "tier1" in kinds(monitor) and "upright" not in kinds(monitor)


def test_a_helper_who_comes_at_once_does_not_cancel_the_fall():
    steps = [STAND, Step("lie", 0.6, 0.93, move=0.7, hold=0.3), OUT_OF_SIGHT]
    monitor, _ = act(steps, seconds=30, helper=HELPER, arrives=4.5)
    assert monitor.incident


def test_a_helper_who_kneels_and_stands_again_is_not_the_person_getting_up():
    helper = [
        Step("stand", 0.65, 0.9, move=0, hold=10),
        Step("lie", 0.62, 0.93, move=1.5, hold=6),
        Step("stand", 0.65, 0.9, move=1.5, hold=40),
    ]
    monitor, _ = act([*FALL, OUT_OF_SIGHT], helper=helper, arrives=8)
    assert monitor.incident and "upright" not in kinds(monitor)


def test_getting_up_beside_a_helper_still_counts():
    up = [Step("sit_floor", 0.6, 0.9, 1.5, 1), Step("stand", 0.6, 0.9, 1.5, 17)]
    monitor, _ = act([*FALL, *up], helper=[Step("stand", 0.75, 0.9, 0, 40)], arrives=6)
    assert monitor.incident is None
    assert monitor.store.incidents()[0].close_reason == "recovered"


# Labels


@pytest.mark.parametrize(
    ("steps", "label"),
    [
        ([DESK], Label.SITTING),
        ([STAND], Label.STANDING),
        ([Step("stand", 0.1, 0.9, 0, 0), Step("stand", 0.9, 0.9, move=4)], Label.WALKING),
        ([STAND, Step("chair", 0.6, 0.9, 1, 3)], Label.SITTING),
        ([Step("lie", 0.6, 0.93, 0, 2)], Label.LYING),
        ([Step("stand", 0.6, 0.9, 0, 2, seen="no")], Label.NOBODY),
    ],
    ids=lambda v: v.name if isinstance(v, Label) else "",
)
def test_labels_name_what_is_happening(steps, label):
    _, readings = act(steps)
    labels, seen = Labels(), []
    for r in readings:
        labels.update(r.obs.t, r, alarm=0.1)
        assert sum(labels.scores.values()) == pytest.approx(1)
        seen.append(labels.top)
    assert seen[len(seen) * 3 // 4] is label
    assert label.value in labels.story().lower()


# Tracker


def person(x, y=0.9, pose="stand"):
    return Actor([Step(pose, x, y, move=0)]).at(0)[0]


def test_a_visitor_does_not_inherit_the_fallen_persons_id():
    tr = Tracker()
    tr.update(0, [person(0.2, pose="lie")])
    first = tr.track
    assert tr.update(1, [person(0.8)]) is None  # still waiting for the person we lost
    assert tr.update(7, [person(0.8)]) is not None
    assert tr.track != first


def test_reappearing_in_the_same_place_keeps_the_id():
    tr = Tracker()
    tr.update(0, [person(0.5, pose="lie")])
    first = tr.track
    tr.update(20, [person(0.5, pose="lie")], down=first)
    assert tr.track == first


def test_standing_where_someone_was_just_lying_is_somebody_else():
    tr = Tracker()
    lying, standing = person(0.5, pose="lie"), person(0.5)
    tr.update(0, [lying])
    first = tr.track
    assert tr.update(0.1, [standing], down=first) is None
    assert tr.update(6, [standing], down=first) is not None and tr.track != first
    # and the person on the floor is followed again as soon as they show
    assert tr.update(6.1, [standing, lying], down=first) is lying and tr.track == first


def test_a_bigger_visitor_does_not_steal_the_track():
    tr = Tracker()
    tr.update(0, [person(0.2, pose="lie")])
    first = tr.track
    got = tr.update(0.1, [person(0.8), person(0.2, pose="lie")])
    assert tr.track == first and got.box[2] < 500


def test_ids_do_not_repeat_after_a_restart():
    a, b = Tracker(), Tracker()
    a.update(0, [person(0.5)])
    b.update(0, [person(0.5)])
    assert a.track != b.track


# Zones and privacy


def test_zones_survive_a_restart(tmp_path):
    path = tmp_path / "zones.json"
    Zones(path).replace([BED])
    assert Zones(path).all == (BED,)


@pytest.mark.parametrize(
    "raw",
    [
        {},
        [{"kind": "bed"}],
        [{"kind": "pool", "points": [[0, 0], [1, 0], [1, 1]]}],
        [{"kind": "bed", "points": [[0, 0], [1, 1]]}],
        [{"kind": "bed", "points": [[0, 0], [2, 0], [1, 1]]}],
    ],
)
def test_bad_zones_are_refused(raw):
    with pytest.raises(ValueError):
        parse(raw)


def test_the_default_view_never_contains_the_picture():
    picture = np.random.default_rng(0).integers(0, 255, (270, 480, 3), np.uint8)
    reading = FallDetector().update(0, None, None, 480, 270)
    private, open_view = View(), View(show_video=True)
    private.update(picture, None, reading)
    open_view.update(picture, None, reading)

    def spread(jpeg):
        return cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR).std(axis=(0, 1)).max()

    assert spread(private.jpeg()) < 2 < 20 < spread(open_view.jpeg())


# The video loop


def test_a_broken_window_does_not_stop_the_monitoring(monkeypatch):
    """Whatever goes wrong with one picture, a live camera carries on with the next."""

    class Source:
        live = True

        def frames(self):
            blank = np.zeros((540, 960, 3), np.uint8)
            yield from [None, Frame(0, blank, []), Frame(1, blank, [])]

    class BrokenView:
        closed, updates = False, 0

        def update(self, *_):
            BrokenView.updates += 1
            raise RuntimeError

        def idle(self):
            raise RuntimeError

    monkeypatch.setattr("elderguard.pipeline.time.sleep", lambda s: None)
    monitor, decided = Monitor(Store(":memory:")), []
    monkeypatch.setattr(monitor, "observe", lambda obs: decided.append(obs.t))
    Pipeline(None, FallDetector(), monitor, BrokenView()).run(Source())
    assert decided == [0, 1]
    assert BrokenView.updates == 2


class Recorder:
    """A display that only remembers what it was given."""

    closed = False

    def __init__(self):
        self.shown = []

    def update(self, image, person, reading, people=(), latency_ms=0, rules_ms=0):
        self.shown.append(reading)

    def idle(self):
        pass


def test_the_model_beside_the_window_gives_the_same_result():
    """The pose model works on the next picture while the one before is drawn."""
    actor = Actor([Step("stand", 0.6, 0.9, 0, 2), Step("lie", 0.6, 0.93, 0.7, 6)])
    frames = [
        Frame(1000 + i / FPS, np.full((540, 960, 3), i, np.uint8))
        for i in range(round(actor.duration * FPS))
    ]
    people = [actor.at(i / FPS) for i in range(len(frames))]

    class Clip:
        live = False

        def frames(self):
            yield from frames

    def readings(play):
        clock, view = FakeClock(1000), Recorder()
        monitor = Monitor(Store(":memory:"), clock=clock)
        play(Pipeline(lambda image: people[image[0, 0, 0]], FallDetector(), monitor, view))
        assert monitor.incident
        return [(r.obs.t, r.obs.posture, r.obs.fall, r.why, r.drop) for r in view.shown]

    in_turn = readings(lambda p: [p.process(frame) for frame in frames])
    side_by_side = readings(lambda p: p.run(Clip()))
    assert in_turn == side_by_side and len(in_turn) == len(frames)


def test_an_error_in_the_model_costs_one_picture(monkeypatch):
    class Source:
        live = True

        def frames(self):
            yield from [Frame(t, np.full((54, 96, 3), t, np.uint8)) for t in range(4)]

    def model(image):
        if image[0, 0, 0] == 1:
            raise RuntimeError("out of memory")
        return []

    monkeypatch.setattr("elderguard.pipeline.time.sleep", lambda s: None)
    view = Recorder()
    Pipeline(model, FallDetector(), Monitor(Store(":memory:")), view).run(Source())
    assert [r.obs.t for r in view.shown] == [0, 2, 3]


def test_an_error_in_the_camera_does_not_end_the_monitoring(monkeypatch):
    class Source:
        live, starts = True, 0

        def frames(self):
            self.starts += 1
            yield Frame(self.starts, np.zeros((54, 96, 3), np.uint8), [])
            if self.starts < 3:
                raise RuntimeError("the driver crashed")

    monkeypatch.setattr("elderguard.pipeline.time.sleep", lambda s: None)
    source, seen = Source(), []
    monitor = Monitor(Store(":memory:"))
    monkeypatch.setattr(monitor, "observe", lambda obs: seen.append(obs.t))
    pipeline = Pipeline(None, FallDetector(), monitor)
    pipeline.run(source)
    assert seen == [1, 2, 3]
    source.live, source.starts = False, 0
    with pytest.raises(RuntimeError):  # a broken clip should say so instead
        pipeline.run(source)
