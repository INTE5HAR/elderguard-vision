# Handover: Telegram and CCTV

Two jobs are left: sending alerts to a real phone, and watching through a real CCTV camera. The code
for both is written and tested against stand-ins, but no real account or camera has been connected.

## Where things stand

| Part | State |
| --- | --- |
| Incident rules, timers, restart | Built, and tested with simulated events |
| Fall detection | Built. Hand-written rules, no trained model. Tried on two recordings. **Accuracy not measured** |
| Live window | Built. The simple view has run live on a Mac webcam, the technical view on a recorded clip |
| Telegram | Built, and tested against a fake server. **Never sent to a real phone** |
| CCTV over RTSP | Built, and tested against a simulated H.264 camera with a password. **Never tried on a real camera** |
| Checks on GitHub | Set up. They run for the first time on the first push |

Milestones 0 to 4 of the [plan](plan.md) are built. Job 1 finishes milestones 2 and 4, which both
end with an alert on a phone. After that come 5 (evaluation) and 7 (showcase); 6 is optional.

The code adds one rule to the plan: a fall also opens an incident when the person is not seen
getting up for 10 s. Someone close to the camera often falls out of the picture.

## Start here

```bash
uv sync
uv run pytest
uv run elderguard demo
```

Then read the safety and privacy rules in [CONTRIBUTING.md](../CONTRIBUTING.md).

## How a picture becomes an alert

| Step | File in `elderguard/` |
| --- | --- |
| 1. Get the newest picture | `camera.py` |
| 2. Find people and their joints | `pose.py` |
| 3. Decide who is who | `tracker.py` |
| 4. Judge standing, sitting, on the floor, falling | `detector.py` |
| 5. Open, escalate, pause or close the incident | `incident.py` |
| 6. Save the change and its alerts together | `monitor.py`, `store.py` |
| 7. Send, retry, and read button presses | `alerts.py` |

`pipeline.py` runs steps 1 to 6 for each picture. The timers, the sending and the buttons each have
their own thread (`cli.py`), so a stuck camera cannot hold up an alert. The pose model has one too,
so that it works on the next picture while the window draws the last one.

What you see comes from `ui/`: the window, and the dashboard in the browser. It shows things and
passes on button presses, but decides nothing.

### Finding out why something happened

`uv run elderguard camera` opens a technical view. It works with a webcam, a CCTV address or a clip
(`--source clip.mp4`), and answers most questions:

| Question | Where to look |
| --- | --- |
| Why does it say “low” or “standing”? | “Rule” names the rule. The strips show each measurement against its limits |
| Why did no incident open? | “On the floor” names a bed or sofa zone if that is the reason. “Timers” shows what it waits for |
| Why did no alert arrive? | “Delivery” shows the last error, for example no connection to Telegram |
| Is the camera good enough? | “Times lost”, “Pictures per second” and “Joint confidence” |
| Which settings are in force? | Press P. A changed setting also shows its default |

## Job 1: Telegram

1. In Telegram, write to @BotFather, send `/newbot`, and copy the token.
2. Copy `.env.example` to `.env` and paste the token in.
3. Ask each contact to send the bot any message. Run `uv run elderguard contacts` and put the line
   it prints in `.env`, with the primary contact first.
4. Run `uv run elderguard test-alert` and press a button on the phone. The message is marked as a
   test.
5. Run `uv run elderguard camera` and lie down on a mat. Going down fast opens an incident within
   seconds, going down slowly after a minute. The alert follows 30 seconds later.

**Done when** lying down in front of the camera sends an alert to the phone, and “On it” pauses the
alerts for 10 minutes.

Good to know:

- Only one program at a time can read a bot's button presses. Stop `run` or `camera` before
  `contacts` or `test-alert`, or Telegram answers “Conflict”. A webhook set on the bot causes the
  same.
- Nothing has to be reachable from the internet. The program asks Telegram for button presses.
- Alerts wait in `data/elderguard.sqlite3` until Telegram accepts them. After a failure they are
  tried again, so a message can arrive twice but is not dropped.
- A press counts only if it comes from a chat in `ELDERGUARD_CONTACTS`. If that is a group, any
  member can press.
- For another channel, write a class with the `send` method of `Notifier` in `alerts.py`, return it
  from `_real_alerts` in `cli.py`, and pass replies to `Monitor.respond`.

## Job 2: CCTV

1. Put the address in `.env` as `ELDERGUARD_CAMERA`, not on the command line, because it contains
   the camera's password. In the password, write `@` as `%40`, `/` as `%2F`, `?` as `%3F`, `#` as
   `%23` and `%` as `%25`.
2. Use the camera's smaller second stream (sub-stream), in H.264, with at least 10 pictures per
   second. Every picture is shrunk to 416 pixels to find people, so 4K only costs computing time.
   Set a key frame every 1 to 2 seconds and switch off “smart” modes such as H.264+: after a lost
   connection there is no picture until the next key frame.
3. Run `uv run elderguard run --show-video` and open <http://localhost:8000>. Draw the bed and sofa.
4. Unplug the camera for a minute, then plug it back in.
5. Lie down on a mat in every corner the camera covers, also pointing straight away from it.

**Done when** it has run for a day without stopping, step 4 sends the camera warning and recovers by
itself, a staged fall onto a mattress opens an incident, and lying on the bed does not.

### Where to hang the camera

**It should look down at the person by 30 degrees or less.** Steeper than that, someone who falls
straight away from the camera looks nearly as tall as when standing, and the fall is missed.

| Camera height | Closest place it can judge |
| --- | --- |
| 1.5 m | 1.5 m away |
| 2.0 m | 2.5 m away |
| 2.4 m | 3 m away |
| 2.8 m | 4 m away |

This comes from a simulated person falling in 8 directions, with a 90 degree lens and a perfect pose
model (`tests/test_camera_angles.py`). Real pictures will do worse, so treat it as the least you
need and test the real place. An open incident never closed itself while the simulated person lay
there, not even at 46 degrees.

Good to know:

- The view must stay fixed. Turn off patrol, auto-tracking and digital zoom.
- Only the newest picture is used, so a slow computer skips pictures instead of falling behind.
- It reconnects every 3 s for ever, also when the camera is off at the start. After 10 s without a
  picture, contacts get a warning, at most one every 10 minutes.
- A picture that repeats exactly for 30 s counts as a stuck camera (`NETWORK_FROZEN_SECONDS`). Check
  this at night: some cameras send exact repeats of a still room.
- Infrared night pictures and fisheye lenses have not been tried. A dark picture gives no warning.
- On a Mac, VS Code may ask to find devices on the local network. Without that permission it cannot
  reach the camera.
- Nothing starts the program after a reboot or a crash. For a permanent installation, add a service
  (launchd or systemd) and check that it comes back with an incident still open.
- The dashboard has no login, so do not open it to the network. From another computer, use
  `ssh -L 8000:localhost:8000 user@computer`.
- On Linux, speech needs `espeak`, and keeping the computer awake is up to you. Windows has not been
  tried.

## Known gaps

- **One person, one camera.** With two people in view it follows one of them, and a fall by the
  other goes unnoticed.
- A helper beside someone on the floor does not cancel the incident. The price is that someone who
  gets up unseen, for example behind furniture, has to press “I'm okay”.
- Sitting down on the floor quickly usually counts as a fall. Sitting upright on the floor without
  one never opens an incident.
- The floor right in front of a bed or sofa can count as part of it. Draw those zones tightly and
  add a floor zone in front.
- Bathroom door zones can be drawn in the dashboard, but no rule uses them yet.
- A muted or broken speaker is not noticed.
- The percentages on screen are rule scores, not probabilities.
