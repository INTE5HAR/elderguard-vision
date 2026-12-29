"""Getting an alert out: Telegram and its buttons, retries, speech and the local alarm.

Only chats listed in ELDERGUARD_CONTACTS may change an incident; anyone else who finds the
bot is ignored. The bot token is part of every request URL, so errors are never shown raw.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Protocol

import httpx

from .clock import Clock
from .config import Contact
from .incident import Action
from .store import Store

log = logging.getLogger(__name__)
# httpx logs full URLs at INFO, and the URL contains the token.
logging.getLogger("httpx").setLevel(logging.WARNING)

MAX_BACKOFF = 60  # seconds between two attempts
LONG_POLL = 25  # seconds to wait for a button press before asking again
ALARM_SOUND = "/System/Library/Sounds/Sosumi.aiff"
BUTTON_LABELS = {
    Action.ON_IT: "On it",
    Action.FALSE_ALARM: "False alarm",
    Action.RESOLVED: "Close incident",
    Action.IM_OKAY: "I'm okay",
}

Respond = Callable[[str, Action, str], bool]  # incident, action, who; False if already closed


class NotifyError(Exception):
    """The message was not delivered. Safe to show: never contains the token."""


class Notifier(Protocol):
    def send(
        self, contact: Contact, text: str, buttons: tuple[Action, ...], incident_id: str | None
    ) -> None:
        """Deliver one message or raise NotifyError."""


@dataclass
class FakeNotifier:
    """Records messages instead of sending them. Set `error` to simulate an outage."""

    echo: bool = False
    error: str | None = None
    sent: list[tuple[str, str, tuple[Action, ...]]] = field(default_factory=list)

    def send(
        self, contact: Contact, text: str, buttons: tuple[Action, ...], incident_id: str | None
    ) -> None:
        if self.error:
            raise NotifyError(self.error)
        self.sent.append((contact.name, text, buttons))
        if self.echo:
            labels = "  ".join(f"[{BUTTON_LABELS[b]}]" for b in buttons)
            print(f"\n--- message to {contact.name} (not really sent) ---\n{text}\n{labels}\n")


class Dispatcher:
    """Empties the outbox. A failed message stays queued, sounds a local alarm and is retried."""

    def __init__(
        self,
        store: Store,
        notifier: Notifier,
        contacts: Sequence[Contact],
        clock: Clock,
        alarm: Callable[[], None] = lambda: None,
    ) -> None:
        self._store = store
        self._notifier = notifier
        self._contacts = {c.name: c for c in contacts}
        self._clock = clock
        self._alarm = alarm

    def run_once(self) -> int:
        """Try every message that is due. Returns how many were delivered."""
        delivered = 0
        failed = False
        for m in self._store.due_messages(self._clock.now()):
            if not self._store.is_pending(m.id):
                continue  # the incident moved on while we were sending
            contact = self._contacts.get(m.contact)
            try:
                if contact is None:
                    raise NotifyError(f"{m.contact} is no longer in the contact list")
                buttons = tuple(Action(b) for b in m.buttons)
                self._notifier.send(contact, m.text, buttons, m.incident_id)
            except Exception as e:  # whatever it is, the other messages must still go out
                reason = str(e) if isinstance(e, NotifyError) else type(e).__name__
                delay = min(MAX_BACKOFF, 5 * 2 ** min(m.attempts, 10))
                self._store.mark_retry(m.id, self._clock.now() + delay, reason)
                log.warning("Could not reach %s (%s). Retrying in %d s", m.contact, reason, delay)
                failed = True
            else:
                self._store.mark_sent(m.id)
                delivered += 1
        if failed:
            self._alarm()
        return delivered


class Telegram:
    def __init__(self, token: str, transport: httpx.BaseTransport | None = None) -> None:
        self._http = httpx.Client(
            base_url=f"https://api.telegram.org/bot{token}/", timeout=10, transport=transport
        )
        self._offset = 0

    def call(self, method: str, params: dict[str, object], http_timeout: float = 10) -> object:
        try:
            r = self._http.post(method, json=params, timeout=http_timeout)
            body = r.json()
        except httpx.HTTPError as e:
            raise NotifyError(f"Telegram is unreachable ({type(e).__name__})") from None
        except ValueError:
            raise NotifyError(f"Telegram sent an unreadable reply (HTTP {r.status_code})") from None
        if not body.get("ok"):
            reason = body.get("description", f"HTTP {r.status_code}")
            if r.status_code in (401, 404):
                reason += ". Check ELDERGUARD_TELEGRAM_TOKEN in .env"
            raise NotifyError(f"Telegram refused: {reason}")
        return body["result"]

    def send(
        self, contact: Contact, text: str, buttons: tuple[Action, ...], incident_id: str | None
    ) -> None:
        params: dict[str, object] = {"chat_id": contact.chat_id, "text": text}
        if buttons and incident_id:
            row = [
                {"text": BUTTON_LABELS[b], "callback_data": f"{b.value}:{incident_id}"}
                for b in buttons
            ]
            params["reply_markup"] = {"inline_keyboard": [row]}
        self.call("sendMessage", params)

    def poll_once(
        self, contacts: Sequence[Contact], respond: Respond, wait: int = LONG_POLL
    ) -> None:
        """Wait for button presses and pass them on."""
        updates = self.call(
            "getUpdates",
            {
                "offset": self._offset,
                "timeout": wait,
                "allowed_updates": ["callback_query", "message"],
            },
            http_timeout=wait + 10,
        )
        assert isinstance(updates, list)
        for u in updates:
            self._offset = max(self._offset, u["update_id"] + 1)
            if press := u.get("callback_query"):
                self._handle_press(press, contacts, respond)

    def _handle_press(self, press: dict, contacts: Sequence[Contact], respond: Respond) -> None:
        chat_id = press.get("message", {}).get("chat", {}).get("id")
        contact = next((c for c in contacts if c.chat_id == chat_id), None)
        if contact is None:
            log.warning("Ignored a button press from a chat that is not a contact")
            return
        name, _, incident_id = str(press.get("data", "")).partition(":")
        try:
            action = Action(name)
        except ValueError:
            return
        changed = respond(incident_id, action, contact.name)
        reply = "Thank you. Recorded." if changed else "This incident is already closed."
        try:
            self.call("answerCallbackQuery", {"callback_query_id": press["id"], "text": reply})
        except NotifyError as e:
            log.info("The press was recorded, but its receipt was not shown: %s", e)

    def recent_chats(self) -> dict[int, str]:
        """Who has written to the bot lately, to help fill in ELDERGUARD_CONTACTS."""
        updates = self.call("getUpdates", {"allowed_updates": ["callback_query", "message"]})
        assert isinstance(updates, list)
        chats = {}
        for u in updates:
            if chat := u.get("message", {}).get("chat"):
                name = chat.get("first_name") or chat.get("title") or "?"
                chats[chat["id"]] = name.replace(",", " ")  # commas separate contacts
        return chats


class LocalSpeaker:
    """Speech and the local alarm. Never blocks, and never fails the caller."""

    def __init__(self, enabled: bool = True) -> None:
        self._enabled = enabled
        self._say = shutil.which("say") or shutil.which("espeak")
        self._play = shutil.which("afplay")
        if enabled and self._say is None:
            log.warning("No speech program found, so “Are you okay?” will only be shown on screen")

    def speak(self, text: str) -> None:
        log.info("Speaking: %s", text)
        if self._enabled and self._say:
            self._start([self._say, text])

    def alarm(self) -> None:
        if not self._enabled:
            return
        if self._play:
            self._start([self._play, ALARM_SOUND])
        else:
            print("\a", end="", flush=True)

    @staticmethod
    def _start(command: list[str]) -> None:
        try:
            subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError as e:
            log.warning("Could not play sound: %s", e)
