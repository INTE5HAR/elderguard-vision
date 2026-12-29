"""Milestone 2: delivery, retries and button presses, against a fake Telegram server."""

import json
from pathlib import Path

import httpx
import pytest

from elderguard import cli
from elderguard.alerts import Dispatcher, FakeNotifier, NotifyError, Telegram
from elderguard.clock import FakeClock
from elderguard.config import ConfigError, Contact, load, parse_contacts
from elderguard.incident import Action, Observation, Posture, Status, Timers
from elderguard.monitor import Monitor
from elderguard.store import Store

RINA, TOMAS = Contact("Rina", 1, primary=True), Contact("Tomas", 2)
TOKEN = "123:TEST-ONLY"


class FakeTelegram:
    """Just enough of the Bot API, including the parts that go wrong."""

    def __init__(self):
        self.sent, self.answers, self.updates, self.online = [], [], [], True

    def __call__(self, request):
        if not self.online:
            raise httpx.ConnectError("no route", request=request)
        method = request.url.path.rsplit("/", 1)[-1]
        body = json.loads(request.content)
        if method == "sendMessage":
            self.sent.append(body)
        elif method == "answerCallbackQuery":
            self.answers.append(body["text"])
        elif method == "getUpdates":
            fresh = [u for u in self.updates if u["update_id"] >= body.get("offset", 0)]
            return httpx.Response(200, json={"ok": True, "result": fresh})
        return httpx.Response(200, json={"ok": True, "result": {}})

    def press(self, chat_id, data):
        n = len(self.updates) + 1
        query = {"id": str(n), "data": data, "message": {"chat": {"id": chat_id}}}
        self.updates.append({"update_id": n, "callback_query": query})


@pytest.fixture
def world(tmp_path):
    class World:
        clock = FakeClock()
        store = Store(tmp_path / "g.sqlite3")
        server = FakeTelegram()
        alarms = 0

        def alarm(self):
            self.alarms += 1

        def run(self, seconds):
            for _ in range(seconds):
                self.clock.advance(1)
                self.monitor.frame_arrived()
                self.monitor.tick()
                self.dispatcher.run_once()

        def poll(self):
            self.telegram.poll_once([RINA, TOMAS], self.monitor.respond)

    w = World()
    w.telegram = Telegram(TOKEN, transport=httpx.MockTransport(w.server))
    w.monitor = Monitor(w.store, contacts=[RINA, TOMAS], clock=w.clock)
    w.dispatcher = Dispatcher(w.store, w.telegram, [RINA, TOMAS], w.clock, w.alarm)
    w.monitor.observe(Observation(w.clock.now(), Posture.LOW, True, fall=True))
    for _ in range(35):
        w.monitor.observe(Observation(w.clock.advance(0.1), Posture.LOW, True))
    assert w.monitor.incident
    return w


def buttons(message):
    return [b["callback_data"] for b in message["reply_markup"]["inline_keyboard"][0]]


def test_fall_reaches_the_primary_and_on_it_pauses_escalation(world):
    world.run(31)
    [message] = world.server.sent
    assert message["chat_id"] == RINA.chat_id
    world.server.press(RINA.chat_id, buttons(message)[0])
    world.poll()
    assert world.monitor.incident.status is Status.PAUSED
    assert world.server.answers == ["Thank you. Recorded."]
    world.run(300)
    assert not any("Nobody has responded" in m["text"] for m in world.server.sent)


class Phone(FakeTelegram):
    """Someone who presses a button as soon as a message arrives."""

    def __init__(self, button):
        super().__init__()
        self.button = button

    def __call__(self, request):
        before = len(self.sent)
        reply = super().__call__(request)
        if len(self.sent) == 1 > before:
            self.press(self.sent[0]["chat_id"], buttons(self.sent[0])[self.button])
        return reply


@pytest.fixture
def setup(tmp_path, monkeypatch):
    """Runs a command as someone setting up Telegram would, against a fake server."""
    monkeypatch.chdir(tmp_path)
    for name in ("ELDERGUARD_TELEGRAM_TOKEN", "ELDERGUARD_CONTACTS"):
        monkeypatch.delenv(name, raising=False)
    (tmp_path / ".env").write_text(
        f"ELDERGUARD_TELEGRAM_TOKEN={TOKEN}\nELDERGUARD_CONTACTS=Rina:1, Tomas:2\n"
    )

    def run(command, server):
        transport = httpx.MockTransport(server)
        monkeypatch.setattr(cli, "Telegram", lambda token: Telegram(token, transport))
        return cli.main([command])

    return run


@pytest.mark.parametrize(("button", "says"), [(0, "paused the alerts"), (1, "closed the test")])
def test_the_test_alert_command_reaches_one_phone_and_sees_the_reply(setup, capsys, button, says):
    phone = Phone(button)
    assert setup("test-alert", phone) == 0
    assert says in capsys.readouterr().out
    assert {m["chat_id"] for m in phone.sent} == {RINA.chat_id}
    assert all(m["text"].startswith("🧪 TEST ONLY") for m in phone.sent)


def test_the_contacts_command_prints_a_line_that_works_in_env(setup, capsys):
    server = FakeTelegram()
    for n, (chat, name) in enumerate([(11, "Rina, home"), (12, "Tomas")], 1):
        message = {"chat": {"id": chat, "first_name": name}}
        server.updates.append({"update_id": n, "message": message})
    assert setup("contacts", server) == 0
    [line] = [x for x in capsys.readouterr().out.splitlines() if x.startswith("ELDERGUARD_")]
    contacts = parse_contacts(line.partition("=")[2])
    assert [c.chat_id for c in contacts] == [11, 12] and contacts[0].primary


def test_strangers_cannot_touch_an_incident(world):
    world.server.press(999, f"false_alarm:{world.monitor.incident.id}")
    world.poll()
    assert world.monitor.incident
    assert world.server.answers == []


def test_a_press_is_handled_once(world):
    world.run(31)
    world.server.press(RINA.chat_id, f"false_alarm:{world.monitor.incident.id}")
    world.poll()
    world.poll()
    assert world.server.answers == ["Thank you. Recorded."]


def test_pressing_an_old_button_says_it_is_closed(world):
    world.server.press(TOMAS.chat_id, "on_it:an-old-incident")
    world.poll()
    assert world.server.answers == ["This incident is already closed."]


def test_malformed_button_data_is_ignored(world):
    world.server.press(RINA.chat_id, "rm -rf:x")
    world.poll()
    assert world.monitor.incident


def test_outage_sounds_the_alarm_queues_and_delivers_later(world):
    world.server.online = False
    world.run(60)
    assert world.server.sent == [] and world.alarms >= 2
    [queued] = world.store.messages()
    assert queued.status == "pending" and "unreachable" in queued.last_error
    world.server.online = True
    world.run(60)
    assert [m["chat_id"] for m in world.server.sent][:1] == [RINA.chat_id]


def test_the_token_never_appears_in_an_error():
    def explode(request):
        raise httpx.ConnectError(f"failed: {request.url}", request=request)

    t = Telegram(TOKEN, transport=httpx.MockTransport(explode))
    with pytest.raises(NotifyError) as e:
        t.send(RINA, "hi", (Action.ON_IT,), "x")
    assert TOKEN not in str(e.value)


def test_a_non_json_reply_is_a_delivery_failure():
    t = Telegram(TOKEN, transport=httpx.MockTransport(lambda r: httpx.Response(502, text="oops")))
    with pytest.raises(NotifyError):
        t.send(RINA, "hi", (), None)


def test_one_unreachable_contact_does_not_block_the_other(tmp_path):
    class OnlyTomas(FakeNotifier):
        def send(self, contact, *args):
            if contact.name == "Rina":
                raise NotifyError("blocked")
            super().send(contact, *args)

    store, clock, notifier = Store(tmp_path / "g"), FakeClock(), OnlyTomas()
    for c in (RINA, TOMAS):
        store.enqueue(clock.now(), "tier2", c.name, "help")
    assert Dispatcher(store, notifier, [RINA, TOMAS], clock).run_once() == 1
    assert [name for name, *_ in notifier.sent] == ["Tomas"]


def test_an_unexpected_error_does_not_hold_up_the_other_messages(tmp_path):
    class Broken(FakeNotifier):
        def send(self, contact, *args):
            if contact.name == "Rina":
                raise KeyError(TOKEN)
            super().send(contact, *args)

    store, clock, notifier = Store(tmp_path / "g"), FakeClock(), Broken()
    for c in (RINA, TOMAS):
        store.enqueue(clock.now(), "tier2", c.name, "help")
    assert Dispatcher(store, notifier, [RINA, TOMAS], clock).run_once() == 1
    assert [name for name, *_ in notifier.sent] == ["Tomas"]
    [failed] = [m for m in store.messages() if m.contact == "Rina"]
    assert failed.status == "pending" and TOKEN not in failed.last_error


def test_a_wrong_token_says_what_to_check():
    refuse = httpx.Response(401, json={"ok": False, "description": "Unauthorized"})
    t = Telegram(TOKEN, transport=httpx.MockTransport(lambda r: refuse))
    with pytest.raises(NotifyError, match="ELDERGUARD_TELEGRAM_TOKEN"):
        t.recent_chats()


def test_contacts_parse_and_first_is_primary():
    assert parse_contacts("Rina:1, Tomas:-200") == (RINA, Contact("Tomas", -200))
    assert parse_contacts("") == ()


@pytest.mark.parametrize("bad", ["Rina", "Rina:abc", ":5", "Rina:1,Rina:2"])
def test_bad_contacts_are_refused(bad):
    with pytest.raises(ConfigError):
        parse_contacts(bad)


@pytest.mark.parametrize(
    ("text", "says"),
    [
        ("[timers]\nteir1 = 5", "teir1"),
        ("[timer]\ntier1 = 5", "timer"),
        ("[timers]\ntier3_repeat = 0", "tier3_repeat"),
        ("[timers]\ntier1 = 500", "tier1"),
        ("[timers]\ntier1 = inf", "tier1"),
        ("[timers]\ntier1 = nan", "tier1"),
        ('voice = "no"', "voice"),
    ],
)
def test_settings_that_could_silence_an_alert_are_refused(tmp_path, text, says):
    f = tmp_path / "c.toml"
    f.write_text(text)
    with pytest.raises(ConfigError, match=says):
        load(f, env=None)


def test_the_settings_file_shows_the_real_defaults():
    settings = load(Path(__file__).parents[1] / "config.toml", env=None)
    assert settings.timers == Timers() and settings.voice


def test_the_camera_address_can_live_in_env_and_is_never_printed(tmp_path):
    f = tmp_path / ".env"
    f.write_text("ELDERGUARD_CAMERA=rtsp://admin:SECRET@192.168.1.5/live\n")
    settings = load(None, env=f)
    assert settings.camera.endswith("/live") and "SECRET" not in repr(settings)


def test_token_is_hidden_when_settings_are_printed(monkeypatch):
    monkeypatch.setenv("ELDERGUARD_TELEGRAM_TOKEN", TOKEN)
    assert TOKEN not in repr(load(None, env=None))
