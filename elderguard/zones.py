"""Areas drawn on the picture. Coordinates run from 0 to 1, so any resolution works."""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import cv2
import numpy as np

from .pose import L_HIP, L_KNEE, L_SHOULDER, R_HIP, R_KNEE, R_SHOULDER, Person

_BODY = [L_SHOULDER, R_SHOULDER, L_HIP, R_HIP, L_KNEE, R_KNEE]


class ZoneKind(StrEnum):
    BED = "bed"
    SOFA = "sofa"
    FLOOR = "floor"
    BATHROOM_DOOR = "bathroom_door"


REST_KINDS = {ZoneKind.BED, ZoneKind.SOFA}


@dataclass(frozen=True, slots=True)
class Zone:
    kind: ZoneKind
    points: tuple[tuple[float, float], ...]

    def __post_init__(self) -> None:
        if len(self.points) < 3:
            raise ValueError("A zone needs at least 3 points")
        if not all(0 <= v <= 1 for p in self.points for v in p):
            raise ValueError("Zone points must be between 0 and 1")

    def holds(self, points: np.ndarray) -> bool:
        """True if most of these points (0 to 1) are inside."""
        shape = np.asarray(self.points, dtype=np.float32)
        inside = [cv2.pointPolygonTest(shape, (float(x), float(y)), False) >= 0 for x, y in points]
        return sum(inside) * 2 > len(inside)


class Zones:
    """The current zones, saved to a small JSON file. Safe to replace while running."""

    def __init__(self, path: Path | None = None) -> None:
        self._path = path
        self._lock = threading.Lock()
        self._zones: tuple[Zone, ...] = ()
        if path is not None and path.exists():
            self._zones = parse(json.loads(path.read_text()))

    @property
    def all(self) -> tuple[Zone, ...]:
        return self._zones

    def replace(self, zones: Sequence[Zone]) -> None:
        with self._lock:
            if self._path is not None:
                self._path.parent.mkdir(parents=True, exist_ok=True)
                tmp = self._path.with_suffix(".tmp")
                tmp.write_text(json.dumps(to_json(zones), indent=2))
                os.replace(tmp, self._path)
            self._zones = tuple(zones)

    def around(self, person: Person, width: int, height: int) -> set[ZoneKind]:
        """The zones that hold most of this person's body."""
        points = person.keypoints[_BODY][person.scores[_BODY] >= 0.25] / (width, height)
        return {z.kind for z in self._zones if len(points) and z.holds(points)}

    def is_resting(self, person: Person, width: int, height: int) -> bool:
        """In a bed or sofa zone. Everywhere else is treated as floor, drawn or not."""
        kinds = self.around(person, width, height)
        # Where a floor zone overlaps a bed, floor wins: a false alarm beats a missed fall.
        return bool(kinds & REST_KINDS) and ZoneKind.FLOOR not in kinds


def parse(raw: object) -> tuple[Zone, ...]:
    if not isinstance(raw, list):
        raise ValueError("Zones must be a list")
    try:
        return tuple(
            Zone(ZoneKind(z["kind"]), tuple((float(x), float(y)) for x, y in z["points"]))
            for z in raw
        )
    except (KeyError, TypeError) as e:
        raise ValueError(f"Bad zone: {e}") from None


def to_json(zones: Sequence[Zone]) -> list[dict]:
    return [{"kind": z.kind.value, "points": [list(p) for p in z.points]} for z in zones]
