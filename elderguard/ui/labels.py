"""Ranked labels for the screen, like "82% sitting".

They are a readable form of the rule scores, not calibrated probabilities, and they are for
display only. The incident engine never reads them, so a label that changes cannot close
an incident.
"""

from __future__ import annotations

import math
from collections import deque
from enum import StrEnum

from ..detector import Reading
from ..incident import Posture

SMOOTHING_SECONDS = 0.35
STORY_SECONDS = 20


class Label(StrEnum):
    FALL = "possible fall · review"
    LYING = "lying / resting"
    SITTING = "sitting"
    STANDING = "standing"
    WALKING = "walking"
    UNCLEAR = "unclear / other"
    NOBODY = "no person visible"


def score(reading: Reading, alarm: float) -> dict[Label, float]:
    """Scores that add up to 1. `alarm` (0 to 1) is how much being low counts as a fall."""
    out = dict.fromkeys(Label, 0.0)
    if reading.obs.posture is Posture.ABSENT:
        # Someone who has just fallen out of sight is not simply "nobody there".
        out[Label.FALL] = 0.6 * alarm
        out[Label.NOBODY] = 1 - out[Label.FALL]
        return out
    seen, low = reading.clear, reading.low
    if reading.obs.posture is Posture.UNCLEAR:
        out[Label.FALL] = 0.6 * alarm
        out[Label.UNCLEAR] = 1 - out[Label.FALL]
        return out
    standing = (1 - low) * reading.up
    out[Label.FALL] = seen * low * alarm
    out[Label.LYING] = seen * low * (1 - alarm)
    out[Label.WALKING] = seen * standing * reading.moving
    out[Label.STANDING] = seen * standing * (1 - reading.moving)
    out[Label.SITTING] = seen * (1 - low) * (1 - reading.up)
    out[Label.UNCLEAR] = 1 - seen + (0 if reading.whole_body else 0.08)
    total = sum(out.values())
    return {k: v / total for k, v in out.items()}


class Labels:
    """Smooths the scores and remembers the last 20 seconds in words."""

    def __init__(self) -> None:
        self.scores: dict[Label, float] = dict.fromkeys(Label, 0.0)
        self.scores[Label.NOBODY] = 1.0
        self._t: float | None = None
        self._story: deque[tuple[float, Label]] = deque()

    @property
    def top(self) -> Label:
        return max(self.scores, key=self.scores.__getitem__)

    def update(self, t: float, reading: Reading, alarm: float) -> None:
        new = score(reading, alarm)
        a = 1.0 if self._t is None else 1 - math.exp(-max(0.0, t - self._t) / SMOOTHING_SECONDS)
        self._t = t
        self.scores = {k: v + a * (new[k] - v) for k, v in self.scores.items()}
        if not self._story or self._story[-1][1] is not self.top:
            self._story.append((t, self.top))
        while len(self._story) > 1 and t - self._story[1][0] > STORY_SECONDS:
            self._story.popleft()

    def story(self) -> str:
        """For example: "Sitting for 14 s. Before that: walking, standing." """
        if self._t is None:
            return ""
        spans = []  # leave out labels that only flashed by
        ends = [start for start, _ in list(self._story)[1:]] + [self._t]
        for (start, label), end in zip(self._story, ends, strict=True):
            if end - start >= 0.7 or label is self._story[-1][1]:
                if spans and spans[-1][1] is label:
                    continue
                spans.append((start, label))
        start, label = spans[-1]
        text = f"{label.value.capitalize()} for {max(1, round(self._t - start))} s."
        earlier = list(dict.fromkeys(name.value for _, name in reversed(spans[:-1])))
        earlier = [name for name in earlier if name != label.value]
        return text + (f" Before that: {', '.join(earlier)}." if earlier else "")
