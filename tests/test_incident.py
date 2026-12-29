"""Milestone 1: the scenarios an incident must survive. No model, no sleeping."""

import pytest

from elderguard import messages
from elderguard.incident import (
    Action,
    Event,
    IncidentEngine,
    Notify,
    Observation,
    Posture,
    Speak,
    Status,
    Timers,
)

FPS = 10


class Scene:
    """Feeds an engine a scripted sequence and records everything it asks for."""

    def __init__(self, engine: IncidentEngine | None = None, t: float = 0.0) -> None:
        self.engine = engine or IncidentEngine()
        self.t = t
        self.effects = []

    def play(self, seconds, *postures, on_floor=True, track="a"):
        """Cycle through the postures at 10 fps for this long."""
        for i in range(round(seconds * FPS)):
            self.t += 1 / FPS
            p = postures[i % len(postures)]
            obs = Observation(self.t, p, on_floor and p is Posture.LOW, track=track)
            self.effects += self.engine.observe(obs)
        return self

    def fall(self, track="a"):
        self.t += 1 / FPS
        self.effects += self.engine.observe(
            Observation(self.t, Posture.LOW, on_floor=True, fall=True, track=track)
        )
        return self

    def wait(self, seconds):
        """No frames at all: only the timers run."""
        for _ in range(round(seconds)):
            self.t += 1
            self.effects += self.engine.tick(self.t)
        return self

    def press(self, action, who="Rina", incident_id=None):
        incident_id = incident_id or self.engine.incident.id
        out = self.engine.respond(self.t, incident_id, action, who)
        self.effects += out
        return out

    @property
    def open(self):
        return self.engine.incident is not None

    def sent(self, kind=None):
        return [
            e for e in self.effects if isinstance(e, Notify) and (kind is None or e.kind == kind)
        ]

    def events(self, kind):
        return [e for e in self.effects if isinstance(e, Event) and e.kind == kind]


def fallen():
    s = Scene().play(5, Posture.UPRIGHT).fall().play(3.2, Posture.LOW)
    assert s.open
    return s


# Opening


def test_fall_then_three_seconds_on_floor_opens():
    s = Scene().play(5, Posture.UPRIGHT).fall().play(2.5, Posture.LOW)
    assert not s.open
    s.play(0.7, Posture.LOW)
    assert s.open
    assert s.engine.incident.cause == "fall"
    assert any(isinstance(e, Speak) for e in s.effects)


def test_fall_then_getting_straight_up_does_not_open():
    s = Scene().play(5, Posture.UPRIGHT).fall().play(1, Posture.LOW).play(30, Posture.UPRIGHT)
    assert not s.open


def test_old_fall_does_not_combine_with_later_floor_time():
    s = Scene().fall().play(1, Posture.LOW).play(5, Posture.UPRIGHT).play(10, Posture.LOW)
    assert not s.open


def test_slow_slide_opens_after_sixty_seconds():
    s = Scene().play(5, Posture.UPRIGHT).play(59, Posture.LOW)
    assert not s.open
    s.play(2, Posture.LOW)
    assert s.open
    assert s.engine.incident.cause == "long_lie"


def test_lying_in_bed_never_opens():
    s = Scene().play(5, Posture.UPRIGHT).play(600, Posture.LOW, on_floor=False)
    assert not s.open


def test_flopping_onto_the_bed_does_not_open():
    s = Scene().play(5, Posture.UPRIGHT)
    s.effects += s.engine.observe(Observation(s.t + 0.1, Posture.LOW, fall=True, track="a"))
    s.play(120, Posture.LOW, on_floor=False)
    assert not s.open


def test_flicker_while_down_does_not_delay_opening():
    s = Scene().play(5, Posture.UPRIGHT).fall()
    s.play(3.5, Posture.LOW, Posture.UNCLEAR, Posture.ABSENT, Posture.UPRIGHT)
    assert s.open


def test_two_distant_glimpses_of_someone_up_do_not_cancel_a_fall():
    s = Scene().play(5, Posture.UPRIGHT).fall().play(2, Posture.LOW)
    s.play(0.1, Posture.SITTING).play(3, Posture.UNCLEAR).play(0.1, Posture.SITTING)
    s.play(2, Posture.LOW)
    assert s.open


@pytest.mark.parametrize("posture", [Posture.ABSENT, Posture.UNCLEAR])
def test_a_fall_then_out_of_sight_opens_after_ten_seconds(posture):
    s = Scene().play(5, Posture.UPRIGHT).fall().play(9.5, posture)
    assert not s.open
    s.play(1, posture)
    assert s.open and s.engine.incident.cause == "fall_hidden"


def test_a_fall_then_seen_up_again_before_leaving_does_not_open():
    s = Scene().play(5, Posture.UPRIGHT).fall().play(3, Posture.SITTING).play(60, Posture.ABSENT)
    assert not s.open


@pytest.mark.parametrize("posture", [Posture.UPRIGHT, Posture.SITTING])
def test_somebody_else_being_up_does_not_cancel_a_fall(posture):
    s = Scene().play(5, Posture.UPRIGHT).fall().play(1, Posture.LOW)
    s.play(12, posture, track="helper")
    assert s.open and s.engine.incident.track == "a"
    s.play(20, Posture.UPRIGHT, track="helper")
    assert s.open


def test_somebody_else_being_up_does_not_reset_a_long_lie():
    s = Scene().play(5, Posture.UPRIGHT).play(40, Posture.LOW)
    s.play(4, Posture.UPRIGHT, track="helper").play(21, Posture.LOW)
    assert s.open


def test_leaving_the_room_never_opens():
    assert not Scene().play(5, Posture.UPRIGHT).play(600, Posture.ABSENT).open


def test_the_voice_asks_again_without_claiming_to_listen():
    """There is no microphone, so "I have not heard a response" was misleading."""
    s = Scene().play(5, Posture.UPRIGHT).fall().play(40, Posture.LOW)
    spoken = [e.text for e in s.effects if isinstance(e, Speak)]
    assert spoken == [messages.ARE_YOU_OKAY, messages.STILL_UNSURE]
    assert not any(word in text for text in spoken for word in ("hear", "listen", "response"))


# Staying open


def test_label_flicker_while_down_never_closes_it():
    """The reference demo's failure: the label changed while the person was still down."""
    s = fallen()
    s.play(400, Posture.LOW, Posture.UNCLEAR, Posture.SITTING, Posture.UPRIGHT, Posture.ABSENT)
    assert s.open
    assert [e.kind for e in s.sent()] == ["tier1", "tier2", "tier3"]


@pytest.mark.parametrize("posture", [Posture.UNCLEAR, Posture.ABSENT])
def test_occlusion_keeps_it_open_and_timers_running(posture):
    s = fallen().play(310, posture)
    assert s.open
    assert [e.kind for e in s.sent()] == ["tier1", "tier2", "tier3"]


def test_no_frames_at_all_still_escalates():
    s = fallen().wait(310)
    assert [e.kind for e in s.sent()] == ["tier1", "tier2", "tier3"]


# Recovery


def test_fifteen_seconds_upright_closes_before_any_alert():
    s = fallen().play(14, Posture.UPRIGHT)
    assert s.open
    s.play(1.5, Posture.UPRIGHT)
    assert not s.open
    assert s.sent() == []


def test_recovery_must_be_continuous():
    s = fallen().play(10, Posture.UPRIGHT).play(0.2, Posture.LOW).play(10, Posture.UPRIGHT)
    assert s.open


def test_upright_then_vanishing_is_not_recovery():
    s = fallen().play(10, Posture.UPRIGHT).play(10, Posture.ABSENT)
    assert s.open


def test_sitting_up_is_not_recovery():
    assert fallen().play(25, Posture.SITTING).open


def test_a_different_person_standing_is_not_recovery():
    s = fallen().play(25, Posture.UPRIGHT, track="visitor")
    assert s.open


def test_a_helper_who_bends_down_does_not_become_the_person_who_fell():
    s = fallen().play(31, Posture.LOW).play(5, Posture.UPRIGHT, track="helper")
    s.play(5, Posture.LOW, track="helper").play(30, Posture.UPRIGHT, track="helper")
    assert s.open and not s.sent("upright")


def test_recovery_after_an_alert_tells_contacts_but_stays_open():
    s = fallen().play(31, Posture.LOW).play(20, Posture.UPRIGHT)
    assert s.open
    assert len(s.sent("upright")) == 1
    s.play(80, Posture.UPRIGHT)
    assert len(s.sent("upright")) == 1
    tier2 = s.sent("tier2")
    assert len(tier2) == 1 and "upright" in tier2[0].text


def test_going_down_again_after_recovery_warns_contacts():
    s = fallen().play(31, Posture.LOW).play(20, Posture.UPRIGHT).play(4, Posture.LOW)
    assert len(s.sent("down_again")) == 1


# Tiers and responses


def test_tier_timing_and_audience():
    s = fallen()
    opened = s.engine.incident.opened_at
    s.wait(905)
    log = [
        (e.kind, round(e.t - opened))
        for e in s.effects
        if isinstance(e, Event) and "tier" in e.kind
    ]
    assert log == [("tier1", 30), ("tier2", 120), ("tier3", 300), ("tier3", 600), ("tier3", 900)]
    assert [n.audience for n in s.sent()] == ["primary", "all", "all", "all", "all"]
    assert "emergency services" in s.sent("tier3")[0].text


def test_on_it_pauses_ten_minutes_then_resumes():
    s = fallen().wait(31)
    s.press(Action.ON_IT)
    assert s.engine.incident.status is Status.PAUSED
    assert "paused for 10 minutes" in s.sent("on_it")[0].text
    s.wait(598)
    assert not s.sent("tier2") and not s.sent("resumed")
    s.wait(3)
    assert len(s.sent("resumed")) == 1
    s.wait(95)
    assert len(s.sent("tier2")) == 1


@pytest.mark.parametrize("action", [Action.FALSE_ALARM, Action.IM_OKAY, Action.RESOLVED])
def test_a_person_can_close_it_and_alerted_contacts_hear(action):
    s = fallen().wait(31)
    s.press(action)
    assert not s.open
    assert len(s.sent("closed")) == 1
    s.wait(600)
    assert not s.sent("tier2")


def test_im_okay_before_any_alert_messages_nobody():
    s = fallen()
    s.press(Action.IM_OKAY, "Person at home")
    assert not s.open and s.sent() == []


def test_button_on_an_old_incident_does_nothing():
    s = fallen()
    assert s.press(Action.FALSE_ALARM, incident_id="someone-elses") == []
    assert s.open


def test_after_a_human_closes_it_lying_still_does_not_nag_but_a_new_fall_does():
    s = fallen()
    s.press(Action.FALSE_ALARM)
    s.play(300, Posture.LOW)
    assert not s.open
    s.play(3, Posture.UPRIGHT).fall().play(3.2, Posture.LOW)
    assert s.open


def test_a_mistaken_false_alarm_is_not_silent_forever():
    s = fallen()
    s.press(Action.FALSE_ALARM)
    s.play(610, Posture.LOW)
    assert s.open


# Restart


def test_long_outage_sends_only_the_most_urgent_tier():
    s = fallen()
    later = Scene(IncidentEngine(Timers(), s.engine.incident), s.t).wait(0)
    later.t += 400
    later.effects += later.engine.tick(later.t)
    assert [e.kind for e in later.sent()] == ["tier3"]


def test_after_restart_the_person_on_the_floor_is_picked_up_again():
    s = fallen()
    later = Scene(IncidentEngine(Timers(), s.engine.incident), s.t)
    later.play(4, Posture.LOW, track="new-id").play(16, Posture.UPRIGHT, track="new-id")
    assert not later.open


def test_the_progress_on_the_screen_matches_the_rules():
    s = Scene().play(5, Posture.UPRIGHT)
    before = s.engine.progress(s.t)
    assert (before.on_floor, before.since_fall, before.standing, before.quiet) == (0, None, 0, 0)

    s.fall().play(2, Posture.LOW)
    checking = s.engine.progress(s.t)
    assert checking.on_floor == pytest.approx(2) and checking.since_fall == pytest.approx(2)

    s.play(2, Posture.LOW).play(6, Posture.UPRIGHT)
    assert s.open and s.engine.progress(s.t).standing == pytest.approx(6, abs=0.11)
    assert s.engine.progress(s.t).since_fall is None

    s.press(Action.IM_OKAY)
    assert s.engine.progress(s.t).quiet == Timers().rearm_after_close
