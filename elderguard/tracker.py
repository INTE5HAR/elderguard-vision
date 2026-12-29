"""Follows one person and gives them an id.

The id matters for safety, because only the person who fell can recover. If they are hidden
and a helper stands beside them, the helper must not inherit their id. So:

- Someone who appears somewhere else gets a new id.
- Someone who may be on the floor keeps their id only while they can be seen getting up. A
  figure that is suddenly standing or kneeling there is somebody else.
- The person on the floor comes first. As soon as they can be seen again they are followed
  again, under their old id.
"""

from __future__ import annotations

import math
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, replace

from .pose import Person

SMOOTHING_SECONDS = 0.08
FOLLOW_SECONDS = 5  # wait this long for a lost person before following somebody else
REMEMBER_SECONDS = 60  # reappearing in the same place after this long is a new id
FADE_SECONDS = 3
# How different two sightings of one person can be, in body lengths.
MAX_MOVE = 0.8
# Stricter, and counting growth in height too, for someone who may be on the floor. Getting up
# was at most 0.3 between two frames of the first recordings. A helper kneeling or standing
# beside someone on the floor differs from them by 0.6 or more.
MAX_CHANGE_WHILE_DOWN = 0.5


@dataclass(frozen=True, slots=True)
class _Sighting:
    track: str
    person: Person
    t: float
    length: float  # pixels; remembered, because less of a person shows when they are down


class Tracker:
    def __init__(self) -> None:
        # Ids must not repeat after a restart, or an old incident could match a new person.
        self._prefix = uuid.uuid4().hex[:6]
        self._count = 0
        self._last: _Sighting | None = None  # the followed person
        self._down: _Sighting | None = None  # the person who may be on the floor

    @property
    def track(self) -> str | None:
        return self._last.track if self._last else None

    def update(self, t: float, people: Sequence[Person], down: str | None = None) -> Person | None:
        """The followed person in this frame, lightly smoothed using past frames only.

        `down` is the id of whoever may be on the floor, as far as the incident engine knows.
        """
        last = self._last
        if last is not None and last.track == down:
            self._down = last
        elif self._down is not None and self._down.track != down:
            self._down = None
        if not people:
            return None

        if self._down is not None and self._down is not last:
            back = _find(t, people, self._down, may_be_down=True)
            if back is not None and _change(back, self._down) < _change(back, last):
                length = max(_size(back), self._down.length)
                self._last = _Sighting(self._down.track, back, t, length)
                return back

        is_down = last is not None and last.track == down
        found = _find(t, people, last, may_be_down=is_down) if last else None
        if found is not None:
            gap = t - last.t
            # Walking away makes someone smaller within seconds. Falling does not.
            faded = last.length if is_down else last.length * math.exp(-gap / FADE_SECONDS)
            length = max(_size(found), faded)
            if gap < 0.5:
                found = _smooth(last.person, found, gap)
            self._last = _Sighting(last.track, found, t, length)
            return found
        if last is not None and t - last.t < FOLLOW_SECONDS:
            return None
        self._count += 1
        found = max(people, key=_size)
        self._last = _Sighting(f"{self._prefix}-{self._count}", found, t, _size(found))
        return found


def _find(t: float, people: Sequence[Person], last: _Sighting, may_be_down: bool) -> Person | None:
    """The person in this frame who can be the one seen before."""
    if t - last.t > REMEMBER_SECONDS:
        return None
    if may_be_down:
        same = [
            p for p in people if _move(p, last) + max(0.0, _growth(p, last)) < MAX_CHANGE_WHILE_DOWN
        ]
    else:
        same = [p for p in people if _move(p, last) < MAX_MOVE]
    return min(same, key=lambda p: _change(p, last), default=None)


def _size(p: Person) -> float:
    """The diagonal of the box: about a body length, standing or lying."""
    return max(1.0, math.hypot(p.box[2] - p.box[0], p.box[3] - p.box[1]))


def _move(p: Person, last: _Sighting) -> float:
    """Between the box centres, in body lengths."""
    a, b = p.box, last.person.box
    dx, dy = (a[:2] + a[2:] - b[:2] - b[2:]) / 2
    return math.hypot(dx, dy) / max(_size(p), last.length)


def _growth(p: Person, last: _Sighting) -> float:
    """How much taller the person looks than before, in body lengths."""
    a, b = p.box, last.person.box
    return ((a[3] - a[1]) - (b[3] - b[1])) / max(_size(p), last.length)


def _change(p: Person, last: _Sighting) -> float:
    return _move(p, last) + abs(_growth(p, last))


def _smooth(last: Person, new: Person, gap: float) -> Person:
    a = 1 - math.exp(-max(gap, 1e-3) / SMOOTHING_SECONDS)
    return replace(new, keypoints=last.keypoints + a * (new.keypoints - last.keypoints))
