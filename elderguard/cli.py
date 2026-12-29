"""Commands: demo, run, camera, replay, contacts and test-alert."""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path

from .alerts import Dispatcher, FakeNotifier, LocalSpeaker, Notifier, NotifyError, Telegram
from .camera import FileSource, SourceError, hide_password, open_source
from .clock import Clock, FakeClock, SystemClock
from .config import ConfigError, Contact, Settings, load
from .detector import FallDetector
from .incident import Action, Observation, Posture, Status, Timers
from .monitor import Monitor
from .pipeline import Display, Pipeline, View
from .store import Store
from .zones import Zone, ZoneKind, Zones

log = logging.getLogger("elderguard")

DATA = Path("data")
# For trying it out: every alert step comes within about a minute, and nobody is real.
PRACTICE = Settings(
    timers=Timers(
        floor_after_fall=3,
        hidden_after_fall=5,
        lying_without_fall=20,
        recovery=6,
        tier1=10,
        tier2=25,
        tier3=45,
        tier3_repeat=45,
        on_it_pause=20,
    ),
    contacts=(Contact("Primary contact", 1, primary=True), Contact("Second contact", 2)),
)
NOT_A_DEVICE = "Research prototype. Not a medical or emergency device."
SOURCE_HELP = (
    "webcam number, video file or rtsp:// address. Default: ELDERGUARD_CAMERA in .env, "
    "else webcam 0. Keep an address with a password in .env, not on the command line"
)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
    try:
        return args.func(args)
    except (ConfigError, SourceError, NotifyError) as e:
        print(f"\n{e}\n", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nStopped. Nobody is being monitored now.")
        return 0


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="elderguard", description=NOT_A_DEVICE)
    commands = p.add_subparsers(required=True, metavar="command")

    def command(name: str, func: Callable, help: str) -> argparse.ArgumentParser:
        c = commands.add_parser(name, help=help)
        c.set_defaults(func=func)
        return c

    demo = command("demo", cmd_demo, "a stick figure falls; no camera or setup needed")
    run = command("run", cmd_run, "watch a webcam, RTSP camera or video file")
    camera = command("camera", cmd_camera, "live camera in a window on this computer, no browser")
    replay = command("replay", cmd_replay, "check a clip as fast as possible and print a timeline")
    command("contacts", cmd_contacts, "show the chat ids of people who wrote to your bot")
    command("test-alert", cmd_test_alert, "send a clearly marked test alert to the primary contact")

    replay.add_argument("clip", type=Path)
    replay.add_argument("--zones", type=Path, help="zones file, such as data/zones.json")
    run.add_argument(
        "--show-video", action="store_true", help="show the picture, not only the skeleton"
    )
    camera.add_argument(
        "--practice",
        action="store_true",
        help="for trying it out: short timers, no incidents saved, no phone alerts",
    )
    for c in (demo, run):
        c.add_argument("--port", type=int, default=8000)
    for c in (demo, camera):
        c.add_argument("--quiet", action="store_true", help="no speech or alarm sound")
    for c in (run, camera):
        c.add_argument("--source", help=SOURCE_HELP)
    for c, fps in ((run, 12), (camera, 30), (replay, 12)):
        c.add_argument("--config", type=Path, default=Path("config.toml"))
        c.add_argument("--fps", type=_rate, default=fps, help="frames checked per second")
        c.add_argument("--model", choices=["lightweight", "balanced"], default="lightweight")
    return p


def _rate(text: str) -> float:
    value = float(text)
    if not 1 <= value <= 120:
        raise argparse.ArgumentTypeError("must be between 1 and 120")
    return value


# Commands


def cmd_demo(args: argparse.Namespace) -> int:
    from .synthetic import BED_ZONE, DEMO_STEPS, Actor, SyntheticSource

    clock, zones = SystemClock(), Zones()
    zones.replace([Zone(ZoneKind.BED, BED_ZONE)])
    app = _App(
        replace(PRACTICE, voice=not args.quiet),
        store=Store(":memory:"),
        zones=zones,
        view=View(),
        notifier=FakeNotifier(echo=True),
        port=args.port,
        watch_feed=False,
        clock=clock,
        practice=True,
    )
    print("\nDemo with a stick figure. Alerts are printed here and never sent.")
    app.start()
    app.watch(SyntheticSource(Actor(DEMO_STEPS), clock), estimate=None)
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    _claim_data()
    settings, notifier = _real_alerts(args.config)
    address = args.source or settings.camera or "0"
    clock = SystemClock()
    source = open_source(address, clock, args.fps)
    estimate = _load_model(args.model)
    app = _App(
        settings,
        store=Store(DATA / "elderguard.sqlite3"),
        zones=_load_zones(DATA / "zones.json"),
        view=View(show_video=args.show_video),
        notifier=notifier,
        port=args.port,
        watch_feed=source.live,
        clock=clock,
    )
    _keep_awake()
    print(f"\n{NOT_A_DEVICE}\nWatching {_camera_name(address)}")
    app.start()
    app.watch(source, estimate)
    return 0


def cmd_camera(args: argparse.Namespace) -> int:
    from .ui.window import About, Window

    if args.practice:
        settings, notifier = PRACTICE, FakeNotifier()
        store = Store(":memory:")
        note = "practice, not sent"
    else:
        _claim_data()
        settings, notifier = _real_alerts(args.config)
        store = Store(DATA / "elderguard.sqlite3")
        fake = isinstance(notifier, FakeNotifier)
        note = "Telegram is not set up, not sent" if fake else ""
    if args.quiet:
        settings = replace(settings, voice=False)

    estimate = _load_model(args.model)
    clock = SystemClock()
    address = args.source or load(None).camera or "0"
    source = open_source(address, clock, args.fps)
    zones = _load_zones(DATA / "zones.json")
    app = _App(
        settings,
        store=store,
        zones=zones,
        view=None,
        notifier=notifier,
        port=None,
        watch_feed=source.live,
        clock=clock,
        practice=args.practice,
    )
    about = About(_camera_name(address), args.fps, settings.detector, estimate)
    app.view = window = Window(app.monitor, zones, note, about)
    app.on_speech = window.say
    _keep_awake()
    print(f"\n{NOT_A_DEVICE}\nThe camera window is open. Press Q in it to stop.")
    app.start()
    app.watch(source, estimate)
    print("\nStopped. Nobody is being monitored now.")
    return 0


def _camera_name(address: str) -> str:
    """Fit for a screen or a log: no password and no folder names."""
    if address.isdigit():
        return f"webcam {address}"
    return hide_password(address) if "://" in address else Path(address).name


def _real_alerts(config: Path) -> tuple[Settings, Notifier]:
    settings = load(config)
    if settings.telegram_token and not settings.contacts:
        raise ConfigError(
            "Telegram is set up, but ELDERGUARD_CONTACTS in .env is empty.\n"
            "Run `uv run elderguard contacts` to find the chat ids."
        )
    if settings.telegram_token:
        return settings, Telegram(settings.telegram_token)
    log.warning("Telegram is not set up. Alerts will be printed here and reach nobody.")
    contacts = settings.contacts or (Contact("Primary contact", 0, primary=True),)
    return replace(settings, contacts=contacts), FakeNotifier(echo=True)


def cmd_replay(args: argparse.Namespace) -> int:
    settings = load(args.config, env=None)
    clock = FakeClock(0)
    source = FileSource(args.clip, clock, args.fps, realtime=False)
    zones = _load_zones(args.zones) if args.zones else Zones()
    store = Store(":memory:")
    monitor = Monitor(store, settings.timers, PRACTICE.contacts, clock, watch_feed=False)
    pipeline = Pipeline(_load_model(args.model), FallDetector(zones, settings.detector), monitor)

    count, missing, began = 0, 0, time.perf_counter()
    for frame in source.frames():
        clock.t = frame.t
        reading = pipeline.process(frame)
        monitor.tick()
        count += 1
        missing += reading.obs.posture is Posture.ABSENT
    took = time.perf_counter() - began

    if count == 0:
        raise SourceError(f"No frames could be read from {args.clip}")
    print(f"\n{args.clip.name}: {clock.t:.0f} s of video, {count} frames checked")
    print(f"Speed: {count / took:.0f} frames per second. Nobody found in {missing} frames.\n")
    for e in reversed(store.events(1000)):
        print(f"  {e.t:7.1f} s  {e.kind:<10} {e.detail}")
    if not store.incidents():
        print("  No incident.")
    elif monitor.incident:
        print("\nThe incident is still open at the end of the clip.")
    return 0


def cmd_contacts(args: argparse.Namespace) -> int:
    chats = _telegram(load(None)).recent_chats()
    if not chats:
        print("Nobody has written to the bot in the last day. Send it a message, then try again.")
        return 1
    print("\nPut the people you want in .env, primary contact first. For example:\n")
    print("ELDERGUARD_CONTACTS=" + ", ".join(f"{name}:{chat}" for chat, name in chats.items()))
    return 0


def cmd_test_alert(args: argparse.Namespace) -> int:
    """The real store, engine and Telegram, with a made-up fall and the primary contact only."""
    settings = load(None)
    telegram = _telegram(settings)
    primary = [c for c in settings.contacts if c.primary]
    if not primary:
        raise ConfigError("ELDERGUARD_CONTACTS in .env is empty")

    class Marked:
        def send(self, contact, text, buttons, incident_id):
            telegram.send(
                contact, f"🧪 TEST ONLY, nobody has fallen.\n\n{text}", buttons, incident_id
            )

    clock, store = FakeClock(time.time()), Store(":memory:")
    monitor = Monitor(store, settings.timers, primary, clock, watch_feed=False)
    dispatcher = Dispatcher(store, Marked(), primary, clock)
    monitor.observe(Observation(clock.now(), Posture.LOW, on_floor=True, fall=True))
    while monitor.incident is None or monitor.incident.tier < 1:
        t = clock.advance(0.5)
        monitor.observe(Observation(t, Posture.LOW, on_floor=True))
    if not dispatcher.run_once():
        raise NotifyError(f"Not delivered: {store.messages(1)[0].last_error}")
    print(f"Sent to {primary[0].name}. Press a button in Telegram within 2 minutes...")
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        telegram.poll_once(primary, monitor.respond, wait=10)
        dispatcher.run_once()
        inc = monitor.incident
        if inc is None:
            print("It works: the button closed the test incident.")
            return 0
        if inc.status is Status.PAUSED:
            print("It works: “On it” paused the alerts.")
            monitor.respond(inc.id, Action.RESOLVED, "The test")
            dispatcher.run_once()
            return 0
    print("The message was delivered, but no button press arrived.")
    return 1


# Parts


class _App:
    """Runs the monitor's threads and the dashboard around a video loop.

    Video stays on the main thread because macOS only asks for camera permission there.
    Timers have their own thread, so a stuck camera or network cannot stop an escalation.
    """

    def __init__(
        self,
        settings: Settings,
        store: Store,
        zones: Zones,
        view: Display | None,
        notifier: Notifier,
        port: int | None,  # None: no dashboard
        watch_feed: bool,
        clock: Clock,
        practice: bool = False,
    ) -> None:
        self._socket = _listen(port) if port is not None else None
        self.port = port
        self.settings, self.zones, self.view, self.notifier = settings, zones, view, notifier
        self.practice = practice
        speaker = LocalSpeaker(settings.voice)
        self.on_speech: Callable[[str], None] = lambda text: None

        def speak(text: str) -> None:
            speaker.speak(text)
            self.on_speech(text)

        self.monitor = Monitor(store, settings.timers, settings.contacts, clock, speak, watch_feed)
        self.dispatcher = Dispatcher(store, notifier, settings.contacts, clock, speaker.alarm)
        if inc := self.monitor.incident:
            started = time.strftime("%d %b %H:%M", time.localtime(inc.opened_at))
            log.warning(
                "An incident from %s is still open. Alerts continue until it is closed.", started
            )

    def start(self) -> None:
        _repeat("timers", 0.25, self.monitor.tick)
        _repeat("alerts", 0.5, self.dispatcher.run_once)
        if isinstance(self.notifier, Telegram):
            telegram = self.notifier
            _repeat(
                "buttons",
                0.1,
                lambda: telegram.poll_once(self.settings.contacts, self.monitor.respond),
            )
        if self._socket is not None:
            self._serve()

    def _serve(self) -> None:
        import uvicorn

        from .ui.dashboard import Mode, create_app

        real = not isinstance(self.notifier, FakeNotifier)
        app = create_app(self.monitor, self.view, self.zones, Mode(self.practice, real))
        config = uvicorn.Config(app, log_level="warning", timeout_graceful_shutdown=1)
        server = uvicorn.Server(config)
        threading.Thread(
            target=server.run, kwargs={"sockets": [self._socket]}, daemon=True, name="dashboard"
        ).start()
        print(f"Dashboard: http://localhost:{self.port}    Stop with Ctrl+C\n")

    def watch(self, source, estimate) -> None:
        detector = FallDetector(self.zones, self.settings.detector)
        try:
            Pipeline(estimate, detector, self.monitor, self.view).run(source)
            if not self.view.closed:
                log.info("The clip has ended. The timers keep running until you stop this.")
            while not self.view.closed:
                self.view.idle()
                time.sleep(0.05)
        finally:
            if self.monitor.incident and not self.practice:
                print(
                    "\nAn incident is still open. Its alerts stop now, and go on when you start "
                    "this again."
                )


def _repeat(name: str, seconds: float, work: Callable[[], object]) -> None:
    """Run for ever. One failure must not silently end the timers or the alerts."""

    def loop() -> None:
        while True:
            try:
                work()
            except NotifyError as e:
                log.warning("%s: %s", name, e)
                time.sleep(5)
            except Exception:
                log.exception("%s failed and will be tried again", name)
                time.sleep(1)
            time.sleep(seconds)

    threading.Thread(target=loop, daemon=True, name=name).start()


def _listen(port: int) -> socket.socket:
    s = socket.socket()
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        s.bind(("127.0.0.1", port))
    except OSError:
        s.close()
        raise ConfigError(
            f"Port {port} is in use, perhaps by another ElderGuard. "
            "Stop that one, or add --port 8001."
        ) from None
    return s


_lock_file = None  # kept open for as long as the program runs


def _claim_data() -> None:
    """Two monitors sharing one database would send every alert twice."""
    global _lock_file
    try:
        import fcntl
    except ImportError:  # Windows
        return
    DATA.mkdir(exist_ok=True)
    _lock_file = open(DATA / "lock", "w")  # noqa: SIM115
    try:
        fcntl.flock(_lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise ConfigError(
            "ElderGuard is already watching from this folder. Stop that one first."
        ) from None


def _telegram(settings: Settings) -> Telegram:
    if not settings.telegram_token:
        raise ConfigError(
            "ELDERGUARD_TELEGRAM_TOKEN is missing. Copy .env.example to .env and fill it in."
        )
    return Telegram(settings.telegram_token)


def _load_model(mode: str):
    from .pose import PoseEstimator

    log.info("Loading the pose model. The first run downloads it (about 40 MB).")
    return PoseEstimator(mode)


def _load_zones(path: Path) -> Zones:
    try:
        return Zones(path)
    except ValueError as e:
        raise ConfigError(f"{path} could not be read: {e}") from None


def _keep_awake() -> None:
    """A sleeping Mac watches nobody."""
    if shutil.which("caffeinate"):
        subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
