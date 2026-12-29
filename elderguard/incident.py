"""The incident state machine.

The detector supplies evidence; only this module decides whether an emergency is open.
It has no clock, no threads and no I/O: callers pass the time in and carry out the
returned effects. That is what makes every timing rule testable.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from enum import StrEnum

from . import messages


class Posture(StrEnum):
    UPRIGHT = "upright"  # standing or walking
    SITTING = "sitting"  # sitting, crouching or bending: neither down nor recovered
    LOW = "low"  # lying, or slumped at floor height
    UNCLEAR = "unclear"  # someone is there, but the pose is not good enough to judge
    ABSENT = "absent"  # nobody found


@dataclass(frozen=True, slots=True)
class Observation:
    """What the detector believes about one frame. Evidence only, never a decision."""

    t: float
    posture: Posture
    on_floor: bool = False  # LOW and outside every rest zone (bed, sofa)
    fall: bool = False  # a fast drop ended in this frame
    track: str | None = None  # who this is; a new person gets a new id


class Status(StrEnum):
    OPEN = "open"
    PAUSED = "paused"  # a contact said "On it"
    CLOSED = "closed"


class Action(StrEnum):
    """Things a human can do to an incident."""

    ON_IT = "on_it"
    FALSE_ALARM = "false_alarm"
    IM_OKAY = "im_okay"
    RESOLVED = "resolved"


@dataclass(slots=True)
class Incident:
    id: str
    cause: str  # one of messages.CAUSES
    opened_at: float
    status: Status = Status.OPEN
    tier: int = 0  # highest alert tier sent
    tier3_count: int = 0  # how many urgent messages have gone out
    paused_at: float | None = None
    paused_until: float | None = None
    paused_total: float = 0.0  # finished pauses, subtracted from the escalation timer
    acked_by: str | None = None
    upright_notified: bool = False
    track: str | None = None
    closed_at: float | None = None
    closed_by: str | None = None
    close_reason: str | None = None

    @property
    def is_open(self) -> bool:
        return self.status is not Status.CLOSED

    def escalation_elapsed(self, now: float) -> float:
        """Seconds on the escalation timer, which stands still while someone is on it."""
        paused_at = self.paused_at  # read once: the window asks while another thread resumes
        current_pause = now - paused_at if paused_at is not None else 0.0
        return now - self.opened_at - self.paused_total - current_pause


# What the engine asks the outside world to do.


@dataclass(frozen=True, slots=True)
class Speak:
    text: str


@dataclass(frozen=True, slots=True)
class Notify:
    kind: str
    audience: str  # "primary" or "all"
    text: str
    buttons: tuple[Action, ...] = ()
    incident_id: str | None = None


@dataclass(frozen=True, slots=True)
class Event:
    t: float
    kind: str
    detail: str = ""
    incident_id: str | None = None


Effect = Speak | Notify | Event


ALERT_BUTTONS = (Action.ON_IT, Action.FALSE_ALARM)
FOLLOW_UP_BUTTONS = (Action.RESOLVED, Action.FALSE_ALARM)
_CLOSING = {Action.FALSE_ALARM, Action.IM_OKAY, Action.RESOLVED}


@dataclass(frozen=True, slots=True)
class Timers:
    """Seconds. Starting values to tune, not clinical guidance."""

    floor_after_fall: float = 3
    # After a fall, not seen getting up for this long opens an incident even if the person
    # is hidden or out of the picture.
    hidden_after_fall: float = 10
    lying_without_fall: float = 60
    recovery: float = 15
    tier1: float = 30
    tier2: float = 120
    tier3: float = 300
    tier3_repeat: float = 300
    on_it_pause: float = 600
    feed_lost: float = 10
    # Bridges between two floor sightings when the pose drops out in between.
    floor_gap: float = 5
    # Longest break in upright sightings that still counts as "continuously upright".
    upright_gap: float = 1
    # How long someone must be seen off the floor before floor time starts again from zero.
    seen_up: float = 2
    # After a human closes an incident, lying still does not reopen one for this long.
    rearm_after_close: float = 600

    def __post_init__(self) -> None:
        if not self.tier1 <= self.tier2 <= self.tier3:
            raise ValueError("tier1, tier2 and tier3 must be in rising order")
        if self.tier3_repeat <= 0:
            raise ValueError("tier3_repeat must be more than zero")


@dataclass(frozen=True, slots=True)
class Progress:
    """How far each rule has got, in seconds. For display only."""

    on_floor: float  # towards `floor_after_fall` or `lying_without_fall`
    since_fall: float | None  # towards `hidden_after_fall`; None if no fall is being checked
    standing: float  # whoever fell, towards `recovery`
    quiet: float  # left, after a person closed an incident


class IncidentEngine:
    def __init__(self, timers: Timers | None = None, incident: Incident | None = None) -> None:
        self.timers = timers or Timers()
        self.incident = incident if incident and incident.is_open else None
        self.last_closed: Incident | None = None
        # A fall that has not opened an incident yet, and who fell.
        self._fall_pending = False
        self._fall_t = 0.0
        self._fall_track: str | None = None
        # Time on the floor, and who is there.
        self._floor_time = 0.0
        self._last_floor: float | None = None
        self._floor_track: str | None = None
        # Who has been off the floor, and since when.
        self._up_since: float | None = None
        self._last_up: float | None = None
        self._up_track: str | None = None
        # People seen standing while the person in the incident was down.
        self._bystanders: set[str | None] = set()
        self._upright_since: float | None = None
        self._last_upright: float | None = None
        self._quiet_until: float | None = None

    def progress(self, now: float) -> Progress:
        standing = 0.0
        if self._upright_since is not None and self._last_upright is not None:
            standing = self._last_upright - self._upright_since
        return Progress(
            on_floor=self._floor_time,
            since_fall=now - self._fall_t if self._fall_pending else None,
            standing=standing,
            quiet=max(0.0, (self._quiet_until or now) - now),
        )

    def next_alert(self, inc: Incident, now: float) -> tuple[int, float]:
        """The next tier for this incident, and the seconds until it is sent."""
        t = self.timers
        tier = min(inc.tier, 2) + 1
        due = {1: t.tier1, 2: t.tier2, 3: t.tier3 + inc.tier3_count * t.tier3_repeat}[tier]
        return tier, max(0.0, due - inc.escalation_elapsed(now))

    @property
    def down(self) -> str | None:
        """Who may be on the floor now. The tracker must not hand this id to a helper."""
        inc = self.incident  # read once: another thread may close it
        if inc is not None:
            return inc.track
        if self._fall_pending:
            return self._fall_track
        return self._floor_track if self._floor_time > 0 else None

    # Evidence

    def observe(self, obs: Observation) -> list[Effect]:
        self._update_evidence(obs)
        out: list[Effect] = []
        if self.incident is None:
            self._maybe_open(obs, out)
        else:
            self._check_floor_again(obs, out)
            self._check_recovery(obs, out)
        return out + self.tick(obs.t)

    def _update_evidence(self, obs: Observation) -> None:
        if obs.fall and not self._fall_pending:
            self._fall_pending = True
            self._fall_t, self._fall_track = obs.t, obs.track

        if obs.posture is Posture.LOW and obs.on_floor:
            if self.incident is not None and obs.track != self._floor_track:
                self._forget_floor()  # floor time belongs to one person while an incident is open
            if self._last_floor is not None:
                gap = obs.t - self._last_floor
                if 0 < gap <= self.timers.floor_gap:
                    self._floor_time += gap
            self._last_floor = obs.t
            self._floor_track = obs.track
            self._up_since = self._last_up = None
        elif obs.posture in (Posture.UPRIGHT, Posture.SITTING, Posture.LOW):
            # Off the floor, or lying somewhere restful. One odd frame proves nothing.
            # Two sightings far apart prove nothing either, so the streak must be unbroken.
            if (
                self._up_since is None
                or self._last_up is None
                or obs.track != self._up_track
                or obs.t - self._last_up > self.timers.upright_gap
            ):
                self._up_since, self._up_track = obs.t, obs.track
            self._last_up = obs.t
            if obs.t - self._up_since >= self.timers.seen_up:
                self._seen_up(obs)
        # UNCLEAR and ABSENT are not evidence of anything, so they change nothing.

    def _seen_up(self, obs: Observation) -> None:
        """That clears this person's own fall and floor time, never somebody else's."""
        if obs.track == self._fall_track:
            self._fall_pending = False
        long_ago = (
            self._last_floor is None or obs.t - self._last_floor > self.timers.lying_without_fall
        )
        if obs.track == self._floor_track or long_ago:
            self._forget_floor()
        self._quiet_until = None

    def _forget_floor(self) -> None:
        self._floor_time = 0.0
        self._last_floor = None

    def _maybe_open(self, obs: Observation, out: list[Effect]) -> None:
        on_floor = obs.posture is Posture.LOW and obs.on_floor
        if self._fall_pending:
            # Seeing somebody else does not make the person who fell any less hidden.
            hidden = (
                obs.posture in (Posture.UNCLEAR, Posture.ABSENT) or obs.track != self._fall_track
            )
            overdue = obs.t - self._fall_t >= self.timers.hidden_after_fall
            if on_floor and (overdue or self._floor_time >= self.timers.floor_after_fall):
                self._open(obs.t, self._fall_track, "fall", out)
            elif hidden and overdue:
                self._open(obs.t, self._fall_track, "fall_hidden", out)
        elif on_floor and self._floor_time >= self.timers.lying_without_fall:
            quiet = self._quiet_until is not None and obs.t < self._quiet_until
            if not quiet:
                self._open(obs.t, obs.track, "long_lie", out)

    def _open(self, t: float, track: str | None, cause: str, out: list[Effect]) -> None:
        self.incident = Incident(id=uuid.uuid4().hex[:12], cause=cause, opened_at=t, track=track)
        self._fall_pending = False
        self._forget_floor()
        self._bystanders.clear()
        self._upright_since = self._last_upright = None
        self._quiet_until = None
        out.append(Event(t, "opened", messages.CAUSES[cause], self.incident.id))
        out.append(Speak(messages.ARE_YOU_OKAY))

    def _check_floor_again(self, obs: Observation, out: list[Effect]) -> None:
        inc = self.incident
        assert inc is not None
        if self._floor_time < self.timers.floor_after_fall:
            return
        if obs.posture is Posture.LOW and obs.track not in self._bystanders:
            # The original track may have been lost (occlusion, restart). Whoever has now been
            # on the floor this long is the person this incident is about, unless they were
            # seen standing: then they are a helper bending down.
            inc.track = obs.track
        if inc.upright_notified:
            inc.upright_notified = False
            out.append(Event(obs.t, "down_again", "", inc.id))
            out.append(
                Notify("down_again", self._alerted(), messages.down_again(), ALERT_BUTTONS, inc.id)
            )

    def _check_recovery(self, obs: Observation, out: list[Effect]) -> None:
        inc = self.incident
        assert inc is not None
        if obs.posture is Posture.UPRIGHT and obs.track == inc.track:
            broken = (
                self._last_upright is None or obs.t - self._last_upright > self.timers.upright_gap
            )
            if broken or self._upright_since is None:
                self._upright_since = obs.t
            self._last_upright = obs.t
        elif obs.posture is Posture.UPRIGHT:
            self._bystanders.add(obs.track)
        elif obs.posture in (Posture.LOW, Posture.SITTING):
            self._upright_since = self._last_upright = None
        if self._upright_since is None or self._last_upright != obs.t:
            return
        if obs.t - self._upright_since < self.timers.recovery:
            return

        if inc.tier == 0:
            self._close(obs.t, "recovered", "camera", out)
            out.append(Speak(messages.BACK_UP))
        elif not inc.upright_notified:
            # Contacts were already alerted, so only a human may close this now.
            inc.upright_notified = True
            out.append(Event(obs.t, "upright", "still needs a person to close it", inc.id))
            out.append(Speak(messages.BACK_UP_BUT_OPEN))
            out.append(
                Notify("upright", self._alerted(), messages.upright(), FOLLOW_UP_BUTTONS, inc.id)
            )

    # Time

    def tick(self, now: float) -> list[Effect]:
        """Run the timers. Must be called even when no frames arrive."""
        inc = self.incident
        out: list[Effect] = []
        if inc is None:
            return out

        if inc.status is Status.PAUSED:
            assert inc.paused_at is not None and inc.paused_until is not None
            if now < inc.paused_until:
                return out
            inc.paused_total += inc.paused_until - inc.paused_at
            inc.paused_at = inc.paused_until = None
            inc.status = Status.OPEN
            out.append(Event(now, "resumed", "nobody closed the incident", inc.id))
            out.append(
                Notify(
                    "resumed",
                    self._alerted(),
                    messages.resumed(inc.acked_by),
                    (Action.ON_IT, *FOLLOW_UP_BUTTONS),
                    inc.id,
                )
            )

        elapsed = inc.escalation_elapsed(now)
        t = self.timers
        # Highest tier first: after a long outage, send the one that matters now.
        if elapsed >= t.tier3:
            due = 1 + int((elapsed - t.tier3) // t.tier3_repeat)
            if due > inc.tier3_count:
                inc.tier3_count = due
                self._send_tier(3, now, out)
        elif elapsed >= t.tier2 and inc.tier < 2:
            self._send_tier(2, now, out)
        elif elapsed >= t.tier1 and inc.tier < 1:
            self._send_tier(1, now, out)
        return out

    def _send_tier(self, tier: int, now: float, out: list[Effect]) -> None:
        inc = self.incident
        assert inc is not None
        inc.tier = max(inc.tier, tier)
        text = messages.tier(tier, inc.cause, now - inc.opened_at, inc.upright_notified)
        audience = "primary" if tier == 1 else "all"
        out.append(Event(now, f"tier{tier}", f"alert to {audience}", inc.id))
        out.append(Notify(f"tier{tier}", audience, text, ALERT_BUTTONS, inc.id))
        if not inc.upright_notified:
            out.append(Speak(messages.STILL_UNSURE))

    # People

    def respond(self, now: float, incident_id: str, action: Action, who: str) -> list[Effect]:
        """A button press. Returns no effects if that incident is already closed."""
        inc = self.incident
        out: list[Effect] = []
        if inc is None or inc.id != incident_id:
            return out
        if action is Action.ON_IT:
            if inc.paused_at is None:
                inc.paused_at = now
            inc.paused_until = now + self.timers.on_it_pause
            inc.status = Status.PAUSED
            inc.acked_by = who
            out.append(Event(now, "on_it", who, inc.id))
            if inc.tier:
                text = messages.on_it(who, self.timers.on_it_pause)
                out.append(Notify("on_it", self._alerted(), text, FOLLOW_UP_BUTTONS, inc.id))
        elif action in _CLOSING:
            self._close(now, action.value, who, out)
            self._quiet_until = now + self.timers.rearm_after_close
        return out

    def _close(self, now: float, reason: str, who: str, out: list[Effect]) -> None:
        inc = self.incident
        assert inc is not None
        audience = self._alerted()
        inc.status = Status.CLOSED
        inc.closed_at, inc.closed_by, inc.close_reason = now, who, reason
        out.append(Event(now, "closed", f"{reason} ({who})", inc.id))
        if inc.tier:
            out.append(Notify("closed", audience, messages.closed(reason, who), (), inc.id))
        self.last_closed, self.incident = inc, None
        self._fall_pending = False
        self._forget_floor()

    def _alerted(self) -> str:
        """Follow-ups go only to people who have already been told something."""
        return "all" if self.incident and self.incident.tier >= 2 else "primary"
