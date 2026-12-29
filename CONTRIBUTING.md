# Contributing

ElderGuard Vision is a fall detection research prototype. The [plan](docs/plan.md) describes the
whole project. The [handover notes](docs/handover.md) say what works, what is next and what to watch
out for.

## Commands

| Command | What it does |
| --- | --- |
| `uv run pytest` | All tests, in about 15 seconds. Needs no camera, model or account |
| `uv run ruff check .` and `uv run ruff format .` | Checks and formats the code |
| `uv run elderguard demo --quiet` | The whole system with a stick figure, in a browser |
| `uv run elderguard camera --practice` | Live camera with every measurement: short timers, nothing sent |
| `uv run elderguard replay clip.mp4` | Prints a timeline for a clip |

CI runs the tests, the style checks and a scan for secrets on every pull request and every push to
`main`.

## Safety rules

- Only `incident.py` decides whether an incident is open. Detectors supply evidence.
- `ui/` is for display only. The engine must never read anything from it.
- An incident closes only on sustained recovery before any alert, or on a human action. UNCLEAR and
  ABSENT are never evidence of recovery.
- Only the person who fell can recover. A helper must never be given their id (`tracker.py`).
- A fall opens an incident after 3 s on the floor, or 10 s without being seen getting up.
- When unsure, prefer a false alarm to a missed fall.
- The engine takes the time as an argument and has no I/O. Test timing with `FakeClock`, never
  `sleep`.
- An incident change and its alerts are saved in one transaction (`Monitor._apply`).
- Any new way to open, close or pause an incident needs a scenario test.

## Privacy rules

- Never commit video, `.env`, chat ids or anything in `data/`.
- The dashboard shows only the skeleton by default and listens on 127.0.0.1 only.
- Never log the Telegram token or a full camera address. The token is part of every request URL, and
  camera addresses contain passwords.

## Evaluation rules (milestone 5)

- Score incidents, not frames. Split by person before cutting clips into windows.
- Choose thresholds on validation people only. Clips where pose detection fails count as misses.
- Use past frames only.
- Train on CAUCAFall and own clips only. GMDCSA-24 and OmniFall in-the-wild are for testing.
