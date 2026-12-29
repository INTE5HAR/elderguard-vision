"""What the technical look says, as rows of words and numbers.

The numbers are the ones the rules use. Nothing here is ever read back by the rules.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING

from ..detector import Reading
from ..incident import Event, Incident, Posture, Status
from ..pose import L_SHOULDER, R_SHOULDER
from .draw import Color, clock_text, rgb
from .labels import Label

if TYPE_CHECKING:
    from .window import Window


INK, SOFT = rgb("efefef"), rgb("9c9c9c")
GOOD, WARNING, SERIOUS, CRITICAL = map(rgb, ("0aac23", "fbb315", "f18a59", "dc3c3d"))
# These stay apart for colour-blind people too. The colours above mean a state, never a posture.
POSTURES = {
    Posture.UPRIGHT: ("standing", rgb("00a888")),
    Posture.SITTING: ("sitting or bending", rgb("338ced")),
    Posture.LOW: ("low", rgb("e76624")),
    Posture.UNCLEAR: ("unclear", rgb("7a7a7a")),
    Posture.ABSENT: ("nobody", rgb("3d3d3d")),
}
EVENTS = {
    "opened": "Incident opened",
    "closed": "Incident closed",
    "tier1": "Primary contact alerted",
    "tier2": "All contacts alerted",
    "tier3": "Urgent alert sent to all",
    "upright": "Seen upright",
    "down_again": "On the floor again",
    "on_it": "On it",
    "resumed": "Alerts started again",
    "restarted": "Restarted",
    "feed_lost": "Camera lost",
    "feed_back": "Camera back",
    "no_contacts": "No contacts to alert",
    # Only in the log on the screen, never saved
    "posture": "Posture",
    "fall_flag": "Fall flag",
    "track": "Now following",
}
JOINTS = ("Nose", "Eyes", "Ears", "Shoulders", "Elbows", "Wrists", "Hips", "Knees", "Ankles")


@dataclass(frozen=True, slots=True)
class Row:
    name: str
    value: str = "-"
    words: bool = False  # else a number, in letters of equal width
    share: float | None = None  # 0 to 1: draws a bar
    limit: float | None = None  # 0 to 1: draws a mark on the bar
    color: Color = SOFT  # of the bar
    mark: Color | None = None  # draws a square before the value


def decision(w: Window) -> list[Row]:
    inc, fall = w.monitor.incident, w.monitor.progress().since_fall
    if fall is not None:
        flag = f"yes, {fall:.1f} s ago"
    else:
        flag = "led to the open incident" if inc and inc.cause != "long_lie" else "no"
    incident = f"{inc.id}, {inc.cause}, tier {inc.tier}" if inc else "none"
    posture, color, why, floor, following, body = "no picture", None, "-", "-", "-", "-"
    if (r := w.reading) is not None and not w.stale:
        posture, color = POSTURES[r.obs.posture]
        why, floor = r.why, _floor(w, r)
        following = f"{r.obs.track or 'nobody'}, {len(w.people)} in view"
        if w.person is not None:
            body = "whole" if r.whole_body else "cut off below" if r.cut_off else "not all clear"
    return [
        Row("Posture", posture, words=True, mark=color),
        Row("Rule", why, words=True),
        Row("On the floor", floor, words=True),
        Row("Fall flag", flag, words=True),
        Row("Following", following, words=True),
        Row("Body in view", body, words=True),
        Row("May be down", w.monitor.down or "nobody", words=True),
        Row("Incident", incident, words=True),
    ]


def _floor(w: Window, r: Reading) -> str:
    if r.obs.on_floor:
        return "yes"
    if w.person is None or w.image is None:
        return "no"
    height, width = w.image.shape[:2]
    zones = sorted(z.value.replace("_", " ") for z in w.zones.around(w.person, width, height))
    return f"no, in zone: {', '.join(zones)}" if zones else "no"


def measurements(w: Window) -> list[Row]:
    """Those without a strip of their own."""
    r, p, s = w.reading, w.person, w.about.limits
    if r is None or p is None or w.stale:
        r = shoulders = None
    else:
        shoulders = float(p.scores[[L_SHOULDER, R_SHOULDER]].mean())
    size = r.size if r else None
    how = "measured" if r and r.size_seen else "estimated"
    return [
        _meter("Shoulder confidence", shoulders, s.min_score, 1),
        _meter("Hip height", r.hip_height if r else None, s.tilted_hips, 0.8),
        _meter("Speed, per second", r.speed if r else None, s.walking_speed, 1),
        Row("Standing size", f"{size:.0f} px, {how}" if size else "-", words=True),
    ]


def _meter(name: str, value: float | None, limit: float, top: float) -> Row:
    shown = "-" if value is None else f"{value:.2f}"
    return Row(name, f"{shown} / {limit:.2f}", share=(value or 0) / top, limit=limit / top)


def timers(w: Window) -> list[Row]:
    t, inc, p = w.monitor.timers, w.monitor.incident, w.monitor.progress()
    falling = p.since_fall is not None or inc is not None
    floor = t.floor_after_fall if falling else t.lying_without_fall
    rows = [
        _timer("On the floor", p.on_floor, floor),
        _timer("Since the fall", p.since_fall, t.hidden_after_fall),
        _timer("Standing again", p.standing if inc else None, t.recovery, GOOD),
        _next_alert(w, inc),
        _timer("Camera silent", w.silent_seconds, t.feed_lost, SERIOUS),
    ]
    if p.quiet:
        rows.append(Row("No new long lie for", clock_text(p.quiet)))
    return rows


def _timer(name: str, seconds: float | None, limit: float, color: Color = SOFT) -> Row:
    shown = "-" if seconds is None else f"{seconds:.1f}"
    share = (seconds or 0) / limit if limit else 1.0
    return Row(name, f"{shown} / {limit:g} s", share=share, color=color)


def _next_alert(w: Window, inc: Incident | None) -> Row:
    m, now = w.monitor, w.monitor.clock.now()
    if inc is None:
        return Row("Next alert")
    until = inc.paused_until  # read once: another thread may start the alerts again
    if inc.status is Status.PAUSED and until is not None:
        left = until - now
        share = left / m.timers.on_it_pause if m.timers.on_it_pause else 0.0
        return Row("Alerts paused", clock_text(left), share=share, color=WARNING)
    tier, left = m.next_alert(inc, now)
    elapsed = inc.escalation_elapsed(now)
    who = {1: "primary", 2: "all", 3: "urgent"}[tier]
    share = elapsed / (elapsed + left or 1)
    return Row("Next alert", f"{who} {clock_text(left)}", share=share, color=CRITICAL)


def alerts(w: Window) -> list[Row]:
    contacts = ", ".join(c.name for c in w.monitor.contacts) or "none"
    messages = w.monitor.store.messages(50)
    latest, delivery = "none yet", w.note or "ready"
    if messages:
        m = messages[0]
        latest = f"{m.kind} to {m.contact}, {when(m.created_at)}"
        waiting = [x for x in messages if x.status == "pending"]
        if waiting:
            error = next((f": {x.last_error}" for x in waiting if x.last_error), "")
            delivery = f"{len(waiting)} waiting{error}"
        elif not w.note:
            delivery = {"dropped": "replaced by a newer one"}.get(m.status, m.status)
    return [
        Row("Contacts", contacts, words=True),
        Row("Latest message", latest, words=True),
        Row("Delivery", delivery, words=True),
    ]


def scores(w: Window) -> list[Row]:
    s, top = w.labels.scores, w.labels.top
    if w.stale:
        return [Row(x.value.capitalize(), share=0) for x in Label]
    return [
        Row(x.value.capitalize(), f"{s[x]:.1%}", share=s[x], color=INK if x is top else SOFT)
        for x in Label
    ]


def joints(w: Window) -> list[tuple[str, float | None, float | None]]:
    """The confidence of the left and the right one."""
    if w.person is None or w.stale:
        return [(name, None, None) for name in JOINTS]
    nose, *rest = map(float, w.person.scores)
    pairs = zip(JOINTS[1:], rest[::2], rest[1::2], strict=True)
    return [(JOINTS[0], nose, None), *pairs]


def speed(w: Window, cores: float) -> list[Row]:
    pose, asked = w.about.pose, w.about.fps
    fps = 0.0 if w.stale else w.fps
    rows = [
        Row("Pictures per second", f"{fps:.1f} of {asked:g}" if asked else f"{fps:.1f}"),
        Row("Picture to decision", f"{w.latency_ms:.0f} ms"),
    ]
    if pose is not None:
        rows += [
            Row(f"  Find people, {pose.find_model}", f"{pose.find_ms:.0f} ms"),
            Row(f"  Find joints, {pose.joints_model}", f"{pose.joints_ms:.0f} ms"),
        ]
    return [
        *rows,
        Row("  Follow and measure", f"{w.rules_ms:.1f} ms"),
        Row("Draw this window", f"{w.draw_ms:.0f} ms"),
        Row("Processor", f"{cores:.1f} cores"),
    ]


def camera(w: Window) -> list[Row]:
    size = f"{w.image.shape[1]} x {w.image.shape[0]}" if w.image is not None else "-"
    return [
        Row("Source", w.about.camera or "-", words=True),
        Row("Picture size", size),
        Row("Pictures checked", f"{w.frames:,}"),
        Row("Times lost", str(w.interruptions + (w.stale and w.frames > 0))),
        Row("Running for", clock_text(time.monotonic() - w.started)),
    ]


def settings(now: object) -> list[Row]:
    """Every setting of one section, by the name it has in the settings file."""
    usual = type(now)()
    rows = []
    for f in fields(now):  # type: ignore[arg-type]
        value, default = getattr(now, f.name), getattr(usual, f.name)
        changed = "" if value == default else f"(default {default:g}) "
        rows.append(Row(f.name, f"{changed}{value:g}"))
    return rows


def log(w: Window, lines: int) -> list[Event]:
    """The newest first: saved events, and changes that are only shown here."""
    events = [*w.monitor.store.events(lines), *w.changes]
    return sorted(events, key=lambda e: e.t, reverse=True)[:lines]


def describe(e: Event) -> str:
    detail = POSTURES[Posture(e.detail)][0] if e.kind == "posture" else e.detail
    name = EVENTS.get(e.kind, e.kind)
    return f"{name}: {detail}" if detail else name


def when(t: float) -> str:
    """The time, or the day if that was not today."""
    at, today = time.localtime(t), time.localtime()
    return time.strftime("%H:%M:%S" if at[:3] == today[:3] else "%d %b", at)
