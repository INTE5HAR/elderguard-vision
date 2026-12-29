# ElderGuard Vision

Fall detection for one person, one camera and one computer. When someone falls, it opens an incident
that **stays open until they recover or a person closes it**, and alerts family in timed steps.
Video never leaves the computer.

> **This is a research prototype, not a medical or emergency device.** Do not rely on it to keep
> anyone safe.

![Video stays on the local computer; only alerts leave](docs/overview.png)

## Try it without a camera

You need [uv](https://docs.astral.sh/uv/getting-started/installation/). The demo needs no camera or
account.

```bash
uv run elderguard demo
```

Open <http://localhost:8000>. A stick figure rests on a bed, which is fine, then falls. The incident
opens and stays open while the pose flickers and disappears. The demo uses short timers, so every
alert step happens within about a minute.

## Use your own camera

```bash
uv run elderguard camera --practice    # try it: short timers, no phone alerts
uv run elderguard camera               # normal timers and phone alerts
```

This opens a window with the live picture and everything the program measures. Everything runs on
your computer. The first run downloads the pose models (about 40 MB). On a Mac, allow camera access
for the app you start it from.

![The technical view with a stick figure on the floor](docs/technical-view.png)

It shows the skeleton with the confidence of each joint, the measurements over the last 20 seconds
against the limits they are compared to, the rule that decided, the timers, the alerts, the log and
the speed. The dashed lines are the limits. Drag an edge of the window to resize it.

| Key | What it does |
| --- | --- |
| **R** | Switches to a simple view and back: the picture and ranked labels such as “Sitting” |
| **P** | Shows every timer and detector setting in force |
| **T**, **V** | Skeleton on or off, camera picture on or off |
| **B**, **S**, **G** | Draw a bed, a sofa or an area of floor: click its corners, then Enter |
| **C** | Removes all drawn areas |
| **K**, **O**, **F** | Answer an open incident: “I'm okay”, “On it”, “False alarm” |
| **Q** | Stops the program |

To get reliable results:

1. Put the camera where it sees your whole body, feet included. It also works from your head and
   shoulders at a desk, but less reliably.
2. On newer Macs, turn off **Center Stage** in the menu bar's video menu. It moves and zooms the
   picture, and this needs a fixed view.
3. Draw your bed and sofa with **B** and **S**, so that resting there raises no alarm.
4. Lie down on a mat or mattress to test it. Do not throw yourself on the floor.

## Use a CCTV camera

Copy `.env.example` to `.env` and put the camera's address in it. Git ignores `.env`, because the
address contains a password.

```text
ELDERGUARD_CAMERA=rtsp://user:password@192.168.1.10:554/stream2
```

```bash
uv run elderguard run       # dashboard in a browser, http://localhost:8000
uv run elderguard camera    # or the same window as above
```

The dashboard shows only a skeleton unless you add `--show-video`, and it listens on this computer
only. No video is saved. Read [where to hang the camera](docs/handover.md#where-to-hang-the-camera)
first: one that looks down too steeply misses falls.

## Try a video file

```bash
uv run elderguard camera --practice --source clip.mp4    # in the window
uv run elderguard replay clip.mp4                        # as fast as possible, prints a timeline
```

## Get alerts on a phone

1. In Telegram, write to @BotFather, send `/newbot`, and copy the token.
2. Copy `.env.example` to `.env` and paste the token in.
3. Ask each contact to send your new bot any message, then run `uv run elderguard contacts`.
4. Put the line it prints in `.env`, with the primary contact first.
5. Run `uv run elderguard test-alert`. It sends a message marked as a test.

## What happens after a fall

| Time | Action | What stops it |
| --- | --- | --- |
| 0 s | Asks “Are you okay?” out loud | “I'm okay”, or 15 s continuously upright |
| 30 s | Messages the primary contact | “On it” or “False alarm” |
| 2 min | Messages every contact | Any contact responds |
| 5 min | Urgent message: call emergency services. Repeats every 5 min | Any contact responds |

- “On it” pauses alerts for 10 minutes. They start again if nobody closes the incident.
- Once anyone has been alerted, getting up is reported but only a person can close the incident.
- Open incidents and their timers survive a restart.
- A camera that goes silent or freezes sends its own warning.
- Undelivered messages are retried, sound a local alarm and show on the dashboard.

Timers are in [`config.toml`](config.toml). They are starting values, not clinical guidance.

## Results so far

| Check | Result |
| --- | --- |
| Speed, light model, Apple M5 CPU | 26 pictures per second in the technical view, 30 in the simple one (3 to 4 cores) |
| The same with `--fps 12` | 1 to 1.5 cores |
| From picture to decision | About 60 ms in the technical view, 30 ms in the simple one |
| One staged clip (not included) | Incident opened 3 s after the fall and stayed open |
| One webcam recording at a desk (not included) | “Sitting” throughout, no false fall |
| Telegram and CCTV | Tested against simulated ones, **not yet with a real phone or camera** |
| Fall recall and false alarms | **Not measured yet** |

The rules were adjusted while looking at those same two recordings, so they show that the system
runs, not how accurate it is. The percentages on screen are rule scores, not probabilities. Accuracy
needs the dataset evaluation in [milestone 5](docs/plan.md).

## Known limits

- It follows one person. With two people in view, a fall by the other one goes unnoticed. A helper
  standing next to someone on the floor does not cancel the alarm.
- Lying with the feet pointing at the camera can look like sitting. A side view works better.
- Someone who falls out of view is noticed only if the camera saw them start to drop.
- Sitting upright on the floor without a detected fall never opens an incident.
- It cannot see in the dark, and a dark picture does not trigger the camera warning.
- If the computer is off or has no power, nobody is warned.

The [handover notes](docs/handover.md) list the smaller gaps.

## Develop

```bash
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

In VS Code, install the recommended extensions. Then **Run and Debug** starts the program, and
**Testing** runs the tests.

Read [CONTRIBUTING.md](CONTRIBUTING.md) before changing anything: it has the safety and privacy
rules. [docs/handover.md](docs/handover.md) explains how to connect Telegram and a CCTV camera.

The code is Apache 2.0. The pose model weights are downloaded from OpenMMLab; check the terms of
their training data before any commercial use.
