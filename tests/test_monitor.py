"""Persistence, the outbox, the clock and the camera watchdog."""

import sqlite3

import pytest

from elderguard import clock as clock_module
from elderguard.clock import FakeClock, SystemClock
from elderguard.config import Contact
from elderguard.incident import Action, Observation, Posture
from elderguard.monitor import Monitor
from elderguard.store import Store

CONTACTS = (Contact("Rina", 1, primary=True), Contact("Tomas", 2))


@pytest.fixture
def clock():
    return FakeClock()


@pytest.fixture
def path(tmp_path):
    return tmp_path / "guard.sqlite3"


def make(path, clock, **kw):
    return Monitor(Store(path), contacts=CONTACTS, clock=clock, **kw)


def fall(m, clock):
    m.observe(Observation(clock.now(), Posture.LOW, on_floor=True, fall=True, track="a"))
    for _ in range(35):
        m.observe(Observation(clock.advance(0.1), Posture.LOW, on_floor=True, track="a"))
    assert m.incident


def run(m, clock, seconds, frames=True):
    for _ in range(seconds):
        clock.advance(1)
        if frames:
            m.frame_arrived()
        m.tick()


def outbox(m):
    return [(x.kind, x.contact, x.status) for x in reversed(m.store.messages(100))]


def test_restart_keeps_the_incident_and_its_timers(path, clock):
    first = make(path, clock)
    fall(first, clock)
    run(first, clock, 20)
    incident_id, opened = first.incident.id, first.incident.opened_at
    first.store.close()  # power cut

    clock.advance(5)
    second = make(path, clock)
    assert second.incident.id == incident_id
    run(second, clock, 10)
    assert [(k, c) for k, c, _ in outbox(second)] == [("tier1", "Rina")]
    assert second.incident.opened_at == opened


def test_restart_keeps_an_on_it_pause(path, clock):
    first = make(path, clock)
    fall(first, clock)
    run(first, clock, 31)
    first.respond(first.incident.id, Action.ON_IT, "Rina")
    first.store.close()

    second = make(path, clock)
    run(second, clock, 500)
    assert "tier2" not in [k for k, _, _ in outbox(second)]
    run(second, clock, 200)
    assert "tier2" in [k for k, _, _ in outbox(second)]


def test_closed_incident_stays_closed_after_restart(path, clock):
    first = make(path, clock)
    fall(first, clock)
    assert first.respond(first.incident.id, Action.FALSE_ALARM, "Rina")
    first.store.close()
    second = make(path, clock)
    assert second.incident is None
    assert second.store.incidents()[0].close_reason == "false_alarm"


def test_tiers_reach_the_right_people_and_replace_unsent_ones(path, clock):
    m = make(path, clock)
    fall(m, clock)
    run(m, clock, 125)
    assert outbox(m) == [
        ("tier1", "Rina", "dropped"),  # never delivered, and tier 2 says more
        ("tier2", "Rina", "pending"),
        ("tier2", "Tomas", "pending"),
    ]


def test_closing_drops_unsent_alerts(path, clock):
    m = make(path, clock)
    fall(m, clock)
    run(m, clock, 31)
    m.respond(m.incident.id, Action.IM_OKAY, "Person at home")
    assert outbox(m) == [("tier1", "Rina", "dropped"), ("closed", "Rina", "pending")]


def test_second_press_reports_already_closed(path, clock):
    m = make(path, clock)
    fall(m, clock)
    incident_id = m.incident.id
    assert m.respond(incident_id, Action.FALSE_ALARM, "Rina")
    assert not m.respond(incident_id, Action.ON_IT, "Tomas")


def test_lost_camera_warns_everyone_once_then_reports_back(path, clock):
    m = make(path, clock)
    run(m, clock, 60, frames=False)
    assert not m.feed_ok
    assert [(k, c) for k, c, _ in outbox(m)] == [("feed_lost", "Rina"), ("feed_lost", "Tomas")]
    m.frame_arrived()
    assert m.feed_ok
    assert [k for k, _, _ in outbox(m)][2:] == ["feed_back", "feed_back"]


def test_flapping_camera_does_not_flood_but_a_real_loss_is_still_reported(path, clock):
    m = make(path, clock)
    for _ in range(5):
        run(m, clock, 15, frames=False)
        m.frame_arrived()
    assert [k for k, _, _ in outbox(m)].count("feed_lost") == 2  # one per contact
    run(m, clock, 700, frames=False)
    assert [k for k, _, _ in outbox(m)].count("feed_lost") == 4


def test_lost_camera_does_not_stop_escalation(path, clock):
    m = make(path, clock)
    fall(m, clock)
    run(m, clock, 310, frames=False)
    assert m.incident.tier == 3


def test_a_failed_save_loses_no_alert(path, clock, monkeypatch):
    """A full disk or a locked database, just when the alert is due."""
    spoken = []
    m = make(path, clock, speak=spoken.append)
    fall(m, clock)
    works = m.store.transaction

    def broken():
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(m.store, "transaction", broken)
    clock.advance(31)
    for _ in range(3):
        with pytest.raises(sqlite3.OperationalError):
            m.tick()
    assert len(spoken) == 2  # asked out loud anyway, and only once each
    monkeypatch.setattr(m.store, "transaction", works)
    m.tick()
    assert [(k, c) for k, c, _ in outbox(m) if k == "tier1"] == [("tier1", "Rina")]
    assert m.store.load_open_incident().tier == 1


def test_the_clock_never_runs_backwards(monkeypatch):
    """A corrected computer clock must not postpone an alert or stop the pictures."""
    wall, steady = 1000.0, 50.0
    monkeypatch.setattr(clock_module.time, "time", lambda: wall)
    monkeypatch.setattr(clock_module.time, "monotonic", lambda: steady)
    clock = SystemClock()
    assert clock.now() == 1000
    wall, steady = 1010 - 3600, 60.0  # ten seconds later somebody sets it back an hour
    assert clock.now() == 1010
    wall, steady = 9000.0, 61.0  # after sleeping, the wall clock is right
    assert clock.now() == 9000


def test_failed_write_leaves_nothing_half_saved(path, clock):
    store = Store(path)
    with pytest.raises(RuntimeError), store.transaction():
        store.enqueue(0, "tier1", "Rina", "hello")
        raise RuntimeError
    assert store.messages() == []
