"""A stick person who acts out a script. Used by the tests and by `elderguard demo`,
so both run without a camera, a model download or footage of anyone.
"""

from __future__ import annotations

import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np

from .camera import Frame
from .clock import Clock
from .pose import Person


def _pose(nose, shoulders, elbows, wrists, hips, knees, ankles) -> np.ndarray:
    """Each argument but the nose is (left, right). Feet at 0, standing shoulders at 1, y up."""
    x, y = nose
    face = [(x, y), (x - 0.03, y + 0.04), (x + 0.03, y + 0.04), (x - 0.06, y), (x + 0.06, y)]
    pairs = [p for pair in (shoulders, elbows, wrists, hips, knees, ankles) for p in pair]
    return np.array(face + pairs, dtype=float)


def _front(nose, shoulder, elbow, wrist, hip, knee, ankle) -> np.ndarray:
    """Facing the camera: give the right side, mirror the left."""
    sides = [((-x, y), (x, y)) for x, y in (shoulder, elbow, wrist, hip, knee, ankle)]
    return _pose((0, nose), *sides)


def _side(nose, *joints) -> np.ndarray:
    """Seen from the side: both sides of the body nearly overlap."""
    return _pose(nose, *[((x, y), (x + 0.02, y + 0.03)) for x, y in joints])


POSES = {
    "stand": _front(1.22, (0.14, 1), (0.2, 0.76), (0.21, 0.55), (0.09, 0.58), (0.09, 0.3), (0.09, 0)),
    "chair": _front(0.93, (0.14, 0.72), (0.2, 0.5), (0.14, 0.34), (0.1, 0.31), (0.13, 0.28), (0.12, 0)),
    "sit_floor": _front(0.68, (0.14, 0.47), (0.2, 0.28), (0.12, 0.14), (0.1, 0.08), (0.25, 0.12), (0.1, 0)),
    "bend": _side((0.6, 0.42), (0.42, 0.5), (0.45, 0.3), (0.45, 0.1), (0, 0.62), (0.02, 0.3), (0, 0)),
    "lie": _side((0.68, 0.1), (0.45, 0.1), (0.3, 0.06), (0.12, 0.05), (0, 0.09), (-0.28, 0.08), (-0.55, 0.05)),
}  # fmt: skip


@dataclass(frozen=True, slots=True)
class Step:
    """Move into a pose at a place (0 to 1 of the picture), then hold it."""

    pose: str
    x: float
    y: float  # where the feet are
    move: float = 1.0  # seconds to get there
    hold: float = 0.0
    # "no": hidden; "unclear": found, but too poorly to judge; "flicker": all of these in turn
    seen: str = "yes"
    size: float = 0.5  # standing shoulder height as a share of the picture; 2 is desk distance


class Actor:
    def __init__(self, steps: Sequence[Step], width: int = 960, height: int = 540) -> None:
        self.width, self.height = width, height
        self._steps = steps
        self.duration = sum(s.move + s.hold for s in steps)
        self._rng = np.random.default_rng(7)

    def _points(self, step: Step) -> np.ndarray:
        size = step.size * self.height
        feet = np.array([step.x * self.width, step.y * self.height])
        return feet + POSES[step.pose] * size * (1, -1)

    def at(self, t: float) -> list[Person]:
        """The people visible at time t. After the script ends, the last pose is held."""
        before = self._steps[0]
        for step in self._steps:
            if t < step.move + step.hold:
                break
            t -= step.move + step.hold
            before = step
        a = 1.0 if t >= step.move else t / step.move
        a = a * a * (3 - 2 * a)
        points = (1 - a) * self._points(before) + a * self._points(step)
        points += self._rng.normal(0, 0.6, points.shape)

        score = 0.85
        if step.seen == "no":
            return []
        if step.seen == "unclear":
            score = 0.12
        if step.seen == "flicker":
            roll = self._rng.random()
            if roll < 0.25:
                return []
            score = 0.12 if roll < 0.5 else 0.4
        # Like the real models: parts outside the picture are guesses with a low score, the
        # box stops at the edge, and nobody is found once little more than hair is left.
        edge = np.array([self.width, self.height])
        inside = ((points >= 0) & (points <= edge)).all(axis=1)
        if not inside[:7].any():
            return []
        box = np.concatenate([points[inside].min(axis=0) - 8, points[inside].max(axis=0) + 8])
        if not inside.all():
            box[3] = min(points[:, 1].max(), self.height)
            if box[3] - box[1] < 0.15 * self.height:
                return []
        return [Person(points, np.where(inside, score, 0.15), box)]


BED_ZONE = ((0.04, 0.45), (0.42, 0.45), (0.42, 0.8), (0.04, 0.8))

DEMO_STEPS = (
    Step("stand", 0.75, 0.9, move=0, hold=2),
    Step("stand", 0.3, 0.9, move=4, hold=0.5),
    Step("chair", 0.25, 0.85, move=1.5, hold=1),
    Step("lie", 0.24, 0.68, move=1.5, hold=8),  # resting on the bed: nothing should happen
    Step("chair", 0.25, 0.85, move=1.5, hold=1),
    Step("stand", 0.3, 0.9, move=1.2, hold=0.5),
    Step("stand", 0.68, 0.92, move=4, hold=1),
    Step("lie", 0.72, 0.93, move=0.7, hold=6),  # the fall
    Step("lie", 0.72, 0.93, move=0, hold=8, seen="flicker"),  # the label comes and goes
    Step("lie", 0.72, 0.93, move=0, hold=5, seen="no"),  # hidden: the incident must stay open
    Step("lie", 0.72, 0.93, move=0, hold=1),
)


class SyntheticSource:
    live = False

    def __init__(self, actor: Actor, clock: Clock) -> None:
        self._actor, self._clock = actor, clock

    def frames(self) -> Iterator[Frame]:
        start = self._clock.now()
        blank = np.zeros((self._actor.height, self._actor.width, 3), np.uint8)
        while True:
            now = self._clock.now()
            yield Frame(now, blank, self._actor.at(now - start))
            time.sleep(1 / 12)
