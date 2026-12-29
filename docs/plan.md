# ElderGuard Vision build plan

Dec 29, 2026 · @Inteshar

ElderGuard Vision detects falls on a local computer, keeps each incident open until someone resolves it, and alerts family in timed tiers. No video leaves the home by default.

## Scope

**Problem:** an older person who falls alone may be unable to call for help. A useful monitor must notice the fall, keep treating it as unresolved, and reach someone who responds.

**Version 1 is one person, one fixed indoor camera and one computer.** It ships when a recorded clip or live camera can trigger an incident that ends in a real phone alert and an acknowledgement.

| In version 1 | Left for later |
| --- | --- |
| Webcam, video file or RTSP camera input | Several cameras or person re-identification |
| Pose skeleton and fall classifier, run locally | Any cloud vision model |
| Zones drawn on the image: bed, sofa, floor, bathroom door | Automatic room understanding |
| Persistent incidents with an event log | Medical diagnosis or fall risk scores |
| Telegram alerts in timed tiers | Phone calls and emergency services |
| Local dashboard with a skeleton-only privacy view | Mobile app and user accounts |

The README must say this is a research prototype, not a medical or emergency device.

## How it works

![Diagram: Video stays on the local computer; only alerts leave (system overview · camera to family alert)](overview.png)

+ Inside the home
  + Camera or clip · Webcam, file or RTSP · Reports a lost feed
  + Pose and tracking · RTMPose on ONNX Runtime · 17 body keypoints per person
  + Fall classifier · Reads a short pose window · Scores fall and fallen
  + Zone rules · Lying in bed is normal · Lying on the floor is not
  + Incident engine (highlighted) · Stays open until recovery or a human closes it · Ignores label flicker
  + Event log and dashboard · SQLite, survives a restart · Skeleton-only view
+ Tiered alerts · Text only by default
+ Family phones · Reply: on it, or false alarm
+ Camera or clip → Pose and tracking
+ Pose and tracking → Fall classifier
+ Fall classifier → Incident engine
+ Zone rules → Incident engine
+ Incident engine → Event log and dashboard
+ Incident engine → Tiered alerts
+ Tiered alerts → Family phones

The classifier only supplies evidence. The incident engine alone decides whether an emergency is open, so a flickering label or an expired video buffer cannot cancel an alert.

## Incident rules

An incident closes only on sustained recovery or a human action. In the reference demo clip, the alert dropped while the person was still down. This design makes that failure a required test case.

| Time after the incident opens | Action | What stops it |
| --- | --- | --- |
| 0 s | Speak “Are you okay?” on the computer and log the incident | “I’m okay” button, or 15 s continuously upright |
| 30 s | Tier 1: message the primary contact | The contact taps “On it” or “False alarm” |
| 2 min | Tier 2: message every contact and repeat to the primary | Any contact responds |
| 5 min | Tier 3: urgent message telling contacts to call local emergency services | Any contact responds; repeats every 5 min until then |

These timings are starting values to tune, not clinical guidance.

- **Opening:** a fall followed by 3 s on the floor opens an incident. So does 60 s lying in a floor zone without a detected fall, which covers slow slides.
- **Unclear or missing person:** the incident stays open and the timers keep running.
- **Recovery after an alert:** contacts get a follow-up saying the person is upright. The incident still needs a human to close it.
- **“On it”:** escalation pauses for 10 min, then resumes if nobody closes the incident.
- **Restart:** open incidents and their timers reload from SQLite.
- **Camera failure:** a lost feed sends its own warning, because a silent camera looks the same as a safe room.
- **Delivery:** a sent message is not proof that anyone saw it. Only a button press counts.

## Models and data

**Use RTMPose through rtmlib.** It runs on ONNX Runtime without the heavier MMPose stack, and its code is Apache 2.0. The paper reports 71.2 AP for RTMPose-s at about 4.5 ms per person crop on one desktop CPU thread. Person detection adds to that, so measure the full pipeline on the Mac.

| Pose option | Licence | Decision |
| --- | --- | --- |
| [RTMPose via rtmlib](https://github.com/Tau-J/rtmlib) | Apache 2.0 code; check the training data behind each weight file | Use |
| [MediaPipe Pose Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker/python) | Check the package and model card | Fallback if rtmlib is slow or hard to install |
| [Ultralytics YOLO pose](https://www.ultralytics.com/license) | AGPL-3.0 or paid; the vendor says the whole project must be open-sourced | Avoid, to keep licence choices open |

Build the fall classifier in two steps, and keep the second only if it wins on held-out people:

1. **Rules:** torso angle, hip speed and time spent low, all scaled by body size.
2. **Gradient boosting:** scikit-learn on features from 2 s pose windows.

| Dataset | Role | Licence |
| --- | --- | --- |
| [CAUCAFall](https://data.mendeley.com/datasets/7w7fccy7ky/4) | Training and validation: 10 people in a home setting, with occlusion and night light | CC BY 4.0 |
| [GMDCSA-24](https://zenodo.org/records/12921216) | Test on a dataset never used in training | CC BY 4.0 |
| [OmniFall in-the-wild](https://huggingface.co/datasets/simplexsigil2/omnifall) | Hardest test: 818 videos of genuine accidents | Annotations CC BY-NC-SA 4.0; videos belong to their owners |
| Your own recordings | Ordinary home activity for false alarms, plus staged demo clips | Yours, with written consent from anyone filmed |

OmniFall also bundles CAUCAFall and GMDCSA-24. Use only its in-the-wild part, or the same clips could land in both training and test.

Train any model you publish on the two CC BY datasets and your own clips only. Never commit dataset video to the repository.

## Evaluation

**Score incidents, not frames.** Most frames show no fall, so frame accuracy would look high even for a system that misses every fall.

| Metric | Target for version 1 | Measured on |
| --- | --- | --- |
| Fall recall: incident opened within 10 s of the fall | At least 90% | CAUCAFall people held out from training |
| Same recall, new dataset | Report the drop, no target | GMDCSA-24 and OmniFall in-the-wild |
| False incidents per camera per day | At most 1 | At least 72 h of ordinary home footage |
| Median time from fall to incident | At most 5 s | Held-out clips |
| Incidents that stay open while the person is down | 100% | Scripted scenarios in the test suite |
| Processing speed | At least 10 frames per second | The Mac, with the chip named |

**Expect a large drop on real falls.** In the [OmniFall paper](https://arxiv.org/html/2505.19889v3), a video model trained on one staged dataset fell from 93.0 to 52.3 fall F1 on genuine accidents. Reporting your own gap openly is stronger than a single high score.

Seventy-two hours with zero false incidents only supports a claim of about one per day or fewer, at 95% confidence. Shorter footage cannot support the target.

Leakage checks that must run as tests:

- Split by person before cutting clips into windows. Overlapping windows from one clip must never cross the split.
- Choose thresholds on validation people only. Open each test set once per release.
- Use only past frames for smoothing and gap filling, because the live system cannot see the future.
- Count clips where pose detection fails as misses. Dropping them silently inflates recall.

## Build order

Build the incident engine first, with simulated events. It fixes the most dangerous failure and needs no model. Take one milestone at a time, and start the next only when its check passes.

| Milestone | Build | Done when |
| --- | --- | --- |
| 0. Setup | Python project with uv, ruff, pytest and GitHub Actions | An empty test suite passes in CI |
| 1. Incident engine | States, timers and SQLite log, using a fake clock | Flicker, occlusion, restart and recovery scenarios pass |
| 2. Alerts | Telegram tiers with response buttons, plus a fake notifier | A simulated fall reaches your phone, and “On it” pauses escalation |
| 3. Vision | Video input, pose, tracking and skeleton overlay | A clip plays with a stable skeleton at 10 frames per second |
| 4. First full demo | Rule-based detector and zone editor | A staged fall alerts your phone; lying on the bed does not |
| 5. Evaluation | Dataset loaders, person-based splits and metric report | One command rebuilds the results table |
| 6. Learned model | Gradient boosting compared with the rules | The better model is chosen on validation people |
| 7. Showcase | Dashboard, README, demo video and model card | A stranger can run the sample clip from the README |

Milestone 4 is the point where the project is worth showing. If time runs short, finish 5 and 7 and skip 6.

```text
elderguard-vision/
  README.md
  CONTRIBUTING.md      rules for changing the code
  pyproject.toml
  config.toml          timers and other settings
  .env.example         camera address, Telegram token, contacts
  elderguard/
    cli.py             the commands
    camera.py          webcam, file, RTSP, reconnecting
    pose.py            rtmlib wrapper, skeleton
    tracker.py         who is who
    zones.py           polygons and zone rules
    detector.py        measurements and fall rules
    incident.py        state machine and timers
    messages.py        every sentence a person hears or reads
    store.py           SQLite: incidents, event log, unsent alerts
    monitor.py         joins incident, store and alerts; feed health
    alerts.py          Telegram, fake notifier, speech
    pipeline.py        runs all of this for each picture
    config.py          reads config.toml and .env
    clock.py           real and fake time
    synthetic.py       stick figure for the tests and the demo
    ui/                camera window and dashboard
  eval/                loaders, splits, metrics, report
  tests/
  docs/                plan, handover, results, model card
```

## Showcase

**Lead with the incident that refuses to close.** Many portfolio projects stop at a “fall detected” label. This one should show what happens in the next five minutes.

- **GitHub:** a 20 s demo at the top of the README, then the diagram, results table, known failures and quick start.
- **Website:** a 60 to 90 s video with the skeleton view on one side and the phone alert on the other. Below it, put the results and one paragraph on the staged-to-real gap.
- **Public demo:** ship a sample clip that visitors run locally. Do not host a live camera feed.

## Risks

| Risk | Response |
| --- | --- |
| No elderly people in your own test footage | State it as a limitation. Never ask an older person to stage a fall |
| Privacy of anyone filmed | Skeleton-only view by default, no saved video unless switched on, written consent |
| Contact details or the Telegram token leak on GitHub | Keep both in an ignored `.env` file and scan for secrets in CI |
| Internet outage blocks alerts | Sound a local alarm, queue the message and show the failure on the dashboard |

## Open questions

- [ ] Who made the reference demo clip? Unless it is our own work, do not show it in public.
- [x] Which chip does the Mac have? Apple M5. The README gives the speed measured on it.
- [ ] Can the test contacts use Telegram? If not, choose another channel.
