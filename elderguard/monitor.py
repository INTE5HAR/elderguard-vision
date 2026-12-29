"""Joins the incident engine to storage, alerts and the camera watchdog.

Several threads call this (video, timers, Telegram, dashboard), so every entry point
takes the same lock.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Sequence

from . import messages
from .clock import Clock, SystemClock
from .config import Contact
from .incident import (
    Action,
    Effect,
    Event,
    Incident,
    IncidentEngine,
    Notify,
    Observation,
    Progress,
    Speak,
    Timers,
)
from .store import Store

log = logging.getLogger(__name__)

# A flapping camera must not flood a phone.
FEED_WARNING_INTERVAL = 600


class Monitor:
    def __init__(
        self,
        store: Store,
        timers: Timers | None = None,
        contacts: Sequence[Contact] = (),
        clock: Clock | None = None,
        speak: Callable[[str], None] = lambda text: None,
        watch_feed: bool = True,
    ) -> None:
        self.store = store
        self.timers = timers or Timers()
        self.contacts = tuple(contacts)
        self.clock = clock or SystemClock()
        self._speak = speak
        self._lock = threading.RLock()
        self._unsaved: list[Effect] = []

        now = self.clock.now()
        self._last_frame = now
        self._feed_warned = False
        self._feed_warned_at: float | None = None
        self._watch_feed = watch_feed  # off for clips, which are supposed to end
        self.feed_ok = True

        store.drop_old_camera_messages()
        self._engine = IncidentEngine(self.timers, store.load_open_incident())
        if inc := self._engine.incident:
            self._apply([Event(now, "restarted", "open incident reloaded", inc.id)])

    @property
    def incident(self) -> Incident | None:
        return self._engine.incident

    @property
    def down(self) -> str | None:
        return self._engine.down

    def progress(self) -> Progress:
        with self._lock:
            return self._engine.progress(self.clock.now())

    def next_alert(self, inc: Incident, now: float) -> tuple[int, float]:
        # Takes the incident, because another thread may close it at any moment.
        return self._engine.next_alert(inc, now)

    def observe(self, obs: Observation) -> None:
        with self._lock:
            self._apply(self._engine.observe(obs))

    def tick(self) -> None:
        """Call about once a second, whether or not frames arrive."""
        with self._lock:
            now = self.clock.now()
            self._apply(self._engine.tick(now) + self._check_feed(now))

    def respond(self, incident_id: str, action: Action, who: str) -> bool:
        """True if the press changed something; False if that incident is already closed."""
        with self._lock:
            effects = self._engine.respond(self.clock.now(), incident_id, action, who)
            self._apply(effects)
            return bool(effects)

    # Camera watchdog: a silent camera looks the same as a safe room.

    def frame_arrived(self) -> None:
        with self._lock:
            self._last_frame = self.clock.now()
            if self.feed_ok:
                return
            self.feed_ok = True
            effects: list[Effect] = [Event(self._last_frame, "feed_back")]
            if self._feed_warned:
                self._feed_warned = False
                effects.append(Notify("feed_back", "all", messages.feed_back()))
            self._apply(effects)

    def _check_feed(self, now: float) -> list[Effect]:
        silent = now - self._last_frame
        if not self._watch_feed or silent < self.timers.feed_lost:
            return []
        effects: list[Effect] = []
        if self.feed_ok:
            self.feed_ok = False
            effects.append(Event(now, "feed_lost", f"no picture for {round(silent)} s"))
        recently = (
            self._feed_warned_at is not None and now - self._feed_warned_at < FEED_WARNING_INTERVAL
        )
        if not self._feed_warned and not recently:
            self._feed_warned = True
            self._feed_warned_at = now
            effects.append(Notify("feed_lost", "all", messages.feed_lost(silent)))
        return effects

    # Effects

    def _apply(self, effects: Sequence[Effect]) -> None:
        for e in effects:
            if isinstance(e, Speak):  # first, because it works even with a full disk
                self._speak(e.text)
        # Kept until they are saved. The engine will not ask for the same alert twice.
        self._unsaved += [e for e in effects if not isinstance(e, Speak)]
        effects = self._unsaved
        if not effects:
            return
        now = self.clock.now()
        with self.store.transaction():
            for e in effects:
                if isinstance(e, Event):
                    self.store.add_event(e)
                    log.info("%s %s", e.kind, e.detail)
                    if e.kind == "closed" and e.incident_id:
                        self.store.drop_pending(e.incident_id)
                elif isinstance(e, Notify):
                    self._enqueue(now, e)
            if inc := self._engine.incident:
                self.store.save_incident(inc)
            for closed in self._closed_in(effects):
                self.store.save_incident(closed)
        self._unsaved = []

    def _closed_in(self, effects: Sequence[Effect]) -> list[Incident]:
        closed = self._engine.last_closed
        ids = {e.incident_id for e in effects if isinstance(e, Event) and e.kind == "closed"}
        return [closed] if closed is not None and closed.id in ids else []

    def _enqueue(self, now: float, n: Notify) -> None:
        if n.kind.startswith("tier") and n.incident_id:
            self.store.drop_pending(n.incident_id)
        people = [c for c in self.contacts if c.primary or n.audience == "all"]
        if not people:
            self.store.add_event(Event(now, "no_contacts", n.kind, n.incident_id))
            log.warning("No contacts are set up, so this alert reaches nobody: %s", n.kind)
        for c in people:
            buttons = tuple(b.value for b in n.buttons)
            self.store.enqueue(now, n.kind, c.name, n.text, buttons, n.incident_id)
