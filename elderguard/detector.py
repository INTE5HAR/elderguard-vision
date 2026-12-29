"""Step 1 fall detector: hand-written rules on body proportions.

It uses whatever part of the body is in the picture:

- Whole body: heights, divided by the person's own standing size (shoulders to ankles).
- Head and shoulders only, for example at a desk: the tilt from the head to the shoulders.
  Sitting measured 10 to 22 degrees and lying 60 to 149 on the first two recordings.
- Only a head, or nothing: whether the person sank out of sight just before.

Only past frames are used. This module supplies evidence; it never decides that an
incident is open.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .incident import Observation, Posture
from .pose import (
    L_ANKLE,
    L_HIP,
    L_SHOULDER,
    MIN_SCORE,
    R_ANKLE,
    R_HIP,
    R_SHOULDER,
    Person,
)
from .zones import Zones

FACE = [0, 1, 2, 3, 4]
# Standing size from body parts that are visible up close.
SIZE_PER_SHOULDER_WIDTH = 3.4
SIZE_PER_TORSO = 2.4
PEOPLE_REMEMBERED = 4


@dataclass(frozen=True, slots=True)
class DetectorSettings:
    """Starting values, checked by eye on two recordings. Not yet tuned on a dataset."""

    min_score: float = 0.25  # shoulders below this are too unsure to judge
    fall_drop: float = 0.40  # the trunk drops by this much of the standing size...
    fall_seconds: float = 0.9  # ...within this time
    lying_height: float = 0.35  # shoulders this close to the feet: down, at any angle
    tilted_height: float = 0.55  # shoulders this low and the torso tilted: down
    tilted_angle: float = 45  # degrees from vertical
    tilted_hips: float = 0.40  # ...and the hips low too, or it is only bending over
    head_angle: float = 55  # head this far to the side of the shoulders: lying
    after_fall_height: float = 0.65  # after a fall, still down until the shoulders pass this
    upright_height: float = 0.75  # shoulders at least this high to count as standing
    upright_angle: float = 30
    walking_speed: float = 0.25  # standing sizes per second; only for the label on screen
    sink_drop: float = 0.15  # close to the camera: head drops this much, then vanishes
    relearn_seconds: float = 3  # looks standing this long at a new size: learn the new size
    seen_up: float = 2  # sitting up this long after a fall: the next drop is a new fall


@dataclass(frozen=True, slots=True)
class Reading:
    """One frame's result. The engine reads only `obs`; the rest explains it on screen."""

    obs: Observation
    why: str  # the rule that decided the posture
    # Measurements. Heights, drop and speed are in standing sizes, tilts in degrees.
    angle: float | None = None  # torso, from vertical
    head_tilt: float | None = None
    shoulder_height: float | None = None  # above the feet
    hip_height: float | None = None
    drop: float | None = None  # of the trunk, within `fall_seconds`
    speed: float | None = None  # per second
    size: float | None = None  # the standing size in pixels...
    size_seen: bool = False  # ...from seeing them stand, or else guessed from the upper body
    whole_body: bool = False
    cut_off: bool = False  # part of the body is below the picture
    # Rule scores from 0 to 1, not probabilities
    clear: float = 0.0  # how well the person can be seen
    low: float = 0.0  # lying, or at floor height
    up: float = 0.0  # standing
    moving: float = 0.0  # walking pace


@dataclass(frozen=True, slots=True)
class _Moment:
    t: float
    x: float
    feet: float | None
    trunk: float | None
    shoulders: float


@dataclass(slots=True)
class _Body:
    """What is remembered about one person."""

    size: float | None = None  # standing shoulder-to-ankle length in pixels
    size_t: float = 0.0
    odd_size_since: float | None = None
    estimate: float = 0.0  # the same length, guessed from shoulders and torso
    history: deque[_Moment] = field(default_factory=deque)
    heads: deque[tuple[float, float]] = field(default_factory=deque)  # time and height
    cut_off: bool = False  # part of the body is below the picture
    fallen: bool = False  # fell, and not seen up since
    up_since: float | None = None
    up_t: float = 0.0


def _ramp(value: float, at: float, width: float) -> float:
    """0 well below `at`, 0.5 on it, 1 well above it."""
    return 1 / (1 + math.exp(-max(-30.0, min(30.0, (value - at) / width))))


def _tilt(top: np.ndarray, bottom: np.ndarray) -> float:
    """Degrees from vertical. 0 is upright, 90 is flat, 180 is upside down."""
    dx, dy = bottom - top
    return math.degrees(math.atan2(abs(dx), dy))


class FallDetector:
    def __init__(self, zones: Zones | None = None, settings: DetectorSettings | None = None):
        self._zones = zones or Zones()
        self._s = settings or DetectorSettings()
        # More than one, so that a helper walking past does not wipe what is known about the
        # person on the floor.
        self._bodies: dict[str | None, _Body] = {}

    def _body(self, track: str | None) -> _Body:
        body = self._bodies.pop(track, None) or _Body()
        self._bodies[track] = body  # last in the dictionary is the most recent
        if len(self._bodies) > PEOPLE_REMEMBERED:
            del self._bodies[next(iter(self._bodies))]
        return body

    def update(
        self, t: float, person: Person | None, track: str | None, width: int, height: int
    ) -> Reading:
        b = self._body(track)
        if person is None:
            fall = self._sank(b, t)
            why = "sank out of the picture" if fall else "nobody found in the picture"
            return Reading(Observation(t, Posture.ABSENT, fall=fall, track=track), why)

        k, scores, s = person.keypoints, person.scores, self._s
        shoulder_score = float(scores[[L_SHOULDER, R_SHOULDER]].mean())
        clear = _ramp(shoulder_score, s.min_score, 0.03)
        b.cut_off = bool(person.box[3] > 0.96 * height)
        head = k[FACE].mean(axis=0) if scores[FACE].mean() >= MIN_SCORE else None
        if head is not None:  # often still visible when the shoulders are not
            b.heads.append((t, float(head[1])))
            while t - b.heads[0][0] > s.fall_seconds:
                b.heads.popleft()
        if shoulder_score < s.min_score:
            fall = self._sank(b, t)
            why = "sank, shoulders out of sight" if fall else "shoulders not clear enough"
            obs = Observation(t, Posture.UNCLEAR, fall=fall, track=track)
            return Reading(obs, why, cut_off=b.cut_off, clear=clear)

        # What can be seen? The pose model also guesses at parts outside the picture.
        shoulders = k[[L_SHOULDER, R_SHOULDER]].mean(axis=0)
        hips = k[[L_HIP, R_HIP]].mean(axis=0)
        ankles_y = float(k[[L_ANKLE, R_ANKLE], 1].mean())
        ankle_score = float(scores[[L_ANKLE, R_ANKLE]].mean())
        hips_seen = scores[[L_HIP, R_HIP]].mean() >= s.min_score and hips[1] <= 0.97 * height
        in_picture = ankles_y <= 0.985 * height
        feet_known = not b.cut_off or (ankle_score >= 0.5 and in_picture)
        feet_y = ankles_y if ankle_score >= MIN_SCORE and in_picture else float(person.box[3])
        whole = bool(hips_seen and feet_known)

        shoulder_width = float(np.hypot(*(k[L_SHOULDER] - k[R_SHOULDER])))
        torso = float(np.hypot(*(hips - shoulders))) if hips_seen else 0.0
        angle = _tilt(shoulders, hips) if hips_seen else None

        looks_standing = bool(
            whole
            and ankle_score >= 0.5
            and angle < s.upright_angle
            and feet_y - hips[1] >= torso > 0
            # Lying with the feet towards the camera shortens the torso but not the shoulders.
            and torso >= 0.95 * shoulder_width
        )
        reach = float(feet_y - shoulders[1])  # shoulders above feet, in pixels
        if looks_standing:
            self._learn_size(b, t, reach)
        else:
            b.odd_size_since = None
        scale = self._scale(b, t, shoulder_width, torso)

        head_tilt = None
        if head is not None and np.hypot(*(shoulders - head)) >= 0.06 * scale:
            head_tilt = _tilt(head, shoulders)

        now = _Moment(
            t,
            float(shoulders[0]),
            feet_y if whole else None,
            float(shoulders[1] + hips[1]) / 2 if hips_seen else None,
            float(shoulders[1]),
        )
        drop = self._drop(b, now, scale)
        speed = self._speed(b, now, scale)

        if whole:
            rel = reach / scale
            hips_rel = float(feet_y - hips[1]) / scale
            fall = not b.fallen and drop >= s.fall_drop and rel < s.after_fall_height
            low = max(
                _ramp(-rel, -s.lying_height, 0.04),
                _ramp(-rel, -s.tilted_height, 0.04)
                * _ramp(angle, s.tilted_angle, 6)
                * _ramp(-hips_rel, -s.tilted_hips, 0.04),
            )
            down = ""  # the first rule that says so
            if rel < s.lying_height:
                down = "shoulders at lying height"
            elif rel < s.tilted_height and angle > s.tilted_angle and hips_rel < s.tilted_hips:
                down = "torso tilted, shoulders and hips low"
            elif (b.fallen or fall) and rel < s.after_fall_height:
                down = "fell, shoulders not back up yet"
            elif b.size is None and self._lying_shape(person, angle, head_tilt, torso, hips):
                down = "lying shape, never seen standing"
            between = "between standing and lying"
            up = _ramp(rel, s.upright_height, 0.05) * _ramp(-angle, -s.upright_angle, 4)
            is_up = looks_standing and rel >= s.upright_height
        else:
            rel = hips_rel = None
            tilt = max(head_tilt or 0.0, angle if angle is not None and not head_tilt else 0.0)
            low = _ramp(tilt, s.head_angle, 5)
            down = "head tilted to the side" if tilt > s.head_angle else ""
            between = "only the upper body is visible"
            fall = not b.fallen and drop >= s.fall_drop and bool(down)
            # Standing cannot be ruled out this close, but it cannot be confirmed either.
            up, is_up = 0.2, False

        if fall:
            b.fallen = True
        if is_up:
            posture, b.fallen = Posture.UPRIGHT, False
            why = "straight, shoulders at standing height"
            up, low = max(up, 0.7), min(low, 0.2)
        elif down:
            posture, why = Posture.LOW, down
            up, low = min(up, 0.2), max(low, 0.75)
        else:
            posture, why = Posture.SITTING, between
            up, low = min(up, 0.35), min(low, 0.35)
        self._note_up(b, t, posture)
        resting = self._zones.is_resting(person, width, height)
        on_floor = posture is Posture.LOW and not resting
        return Reading(
            Observation(t, posture, on_floor, fall, track),
            why,
            angle=angle,
            head_tilt=head_tilt,
            shoulder_height=rel,
            hip_height=hips_rel,
            drop=drop,
            speed=speed,
            size=scale,
            size_seen=b.size is not None and scale == b.size,
            whole_body=whole,
            cut_off=b.cut_off,
            clear=clear,
            low=low,
            up=up,
            moving=_ramp(speed, s.walking_speed, 0.05),
        )

    @staticmethod
    def _lying_shape(person, angle, head_tilt, torso, hips) -> bool:
        """Never seen standing, for example after a restart, so heights mean little."""
        x1, y1, x2, y2 = person.box
        if y2 - hips[1] > 1.5 * torso:  # bending over, not lying
            return False
        wide = x2 - x1 > 1.2 * (y2 - y1)
        return (wide and angle > 60) or (angle > 45 and (head_tilt or 0) > 60)

    def _scale(self, b: _Body, t: float, shoulder_width: float, torso: float) -> float:
        """The best guess at this person's standing size, at their present distance."""
        guess = max(SIZE_PER_SHOULDER_WIDTH * shoulder_width, SIZE_PER_TORSO * torso, 1.0)
        last_t = b.history[-1].t if b.history else t
        # Turning sideways or lying down shrinks the guess, so let it fade only slowly.
        b.estimate = max(guess, b.estimate * math.exp(-max(0.0, t - last_t) / 10))
        if b.size is not None and guess <= 1.5 * b.size:
            return b.size
        return b.estimate

    def _learn_size(self, b: _Body, t: float, reach: float) -> None:
        if b.size is None:
            b.size, b.size_t = reach, t
            return
        if reach >= self._s.upright_height * b.size:
            b.odd_size_since = None
            # Follow slowly, so walking nearer or further away is not mistaken for a change
            # of posture.
            a = 1 - math.exp(-max(0.0, min(t - b.size_t, 1.0)) / 2)
            b.size += a * (reach - b.size)
            b.size_t = t
        elif not b.fallen:
            # Either standing much further away, or lying with the feet towards the camera.
            # After a fall it is never safe to assume the first.
            if b.odd_size_since is None:
                b.odd_size_since = t
            elif t - b.odd_size_since >= self._s.relearn_seconds:
                b.size, b.size_t, b.odd_size_since = reach, t, None

    def _drop(self, b: _Body, now: _Moment, scale: float) -> float:
        """How far the trunk fell within the time window, in standing sizes."""
        history = b.history
        while history and now.t - history[0].t > self._s.fall_seconds:
            history.popleft()
        history.append(now)
        if now.trunk is not None:
            return (now.trunk - min(m.trunk for m in history if m.trunk is not None)) / scale
        return (now.shoulders - min(m.shoulders for m in history)) / scale

    def _speed(self, b: _Body, now: _Moment, scale: float) -> float:
        """Standing sizes per second, across the picture or towards and away from the camera."""
        past = b.history[0]
        elapsed = now.t - past.t
        if elapsed < 0.4:
            return 0.0
        depth = now.feet - past.feet if now.feet is not None and past.feet is not None else 0.0
        return math.hypot(now.x - past.x, depth) / scale / elapsed

    def _note_up(self, b: _Body, t: float, posture: Posture) -> None:
        """Standing cannot be confirmed at a desk, so sitting up for a while ends a fall too."""
        if posture is Posture.LOW:
            b.up_since = None
            return
        if b.up_since is None or t - b.up_t > 1:
            b.up_since = t
        b.up_t = t
        if t - b.up_since >= self._s.seen_up:
            b.fallen = False

    def _sank(self, b: _Body, t: float) -> bool:
        """True once, if someone dropped out of sight rather than walking out of it."""
        if b.fallen:
            return False
        # Close to the camera, a head leaves the picture long before it reaches the floor.
        # Further away, sitting down behind furniture looks similar, so ask for a full fall.
        enough = self._s.sink_drop if b.cut_off else self._s.fall_drop
        for heights in (b.heads, [(m.t, m.shoulders) for m in b.history]):
            if not heights or t - heights[-1][0] > self._s.fall_seconds:
                continue
            last_t, last_y = heights[-1]
            highest = min(y for at, y in heights if last_t - at <= self._s.fall_seconds)
            if last_y - highest >= enough * max(b.estimate, 1.0):
                b.fallen = True
        return b.fallen
