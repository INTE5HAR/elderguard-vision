"""Where may a camera hang? A 3D stick figure falls in every direction in front of one.

This assumes a perfect pose model, so it checks the rules, not real accuracy. To try a place you
have in mind, call `missed(height, distance)` with its measurements in metres.
"""

import math

import numpy as np
import pytest

from elderguard.camera import Frame
from elderguard.clock import FakeClock
from elderguard.detector import FallDetector
from elderguard.monitor import Monitor
from elderguard.pipeline import Pipeline
from elderguard.pose import Person
from elderguard.store import Store

W, H, FPS = 1280, 720, 12
LENS = W / 2 / math.tan(math.radians(90 / 2))  # a 90 degree lens, in pixels

# Someone 1.65 m tall: metres to the side, forward and up.
_HEAD = [(0, 0.1, 1.52), (-0.03, 0.12, 1.56), (0.03, 0.12, 1.56), (-0.07, 0, 1.54), (0.07, 0, 1.54)]
_ARM = [(0.19, 0, 1.36), (0.24, 0, 1.08), (0.25, 0.05, 0.84)]
_LEG = [(0.12, 0, 0.92), (0.11, 0.02, 0.5), (0.1, 0, 0.08)]
STANDING = np.array(_HEAD + [(s * x, y, z) for x, y, z in _ARM + _LEG for s in (-1, 1)])


def tipped(facing, towards, angle):
    """The figure tipped over its feet. All angles in degrees; 90 is flat on the floor."""
    facing, towards, angle = np.radians([facing, towards, angle])
    turn = [[math.cos(facing), math.sin(facing)], [-math.sin(facing), math.cos(facing)]]
    ground, up = STANDING[:, :2] @ turn, STANDING[:, 2]
    way = np.array([math.cos(towards), math.sin(towards)])
    along = ground @ way
    ground = ground + np.outer(along * (math.cos(angle) - 1) + up * math.sin(angle), way)
    up = up * math.cos(angle) - along * math.sin(angle)
    return np.column_stack([ground, np.maximum(up, 0.07)])


def seen(points, height, distance):
    """What a camera sees that is aimed at the middle of the standing person."""
    down = math.atan((height - 0.7) / distance)
    x, y, z = (points - [0, -distance, height]).T
    depth = y * math.cos(down) - z * math.sin(down)
    up = y * math.sin(down) + z * math.cos(down)
    k = np.column_stack([W / 2 + LENS * x / depth, H / 2 - LENS * up / depth])
    inside = ((k >= 0) & (k <= (W, H))).all(axis=1)
    if inside.sum() < 5:
        return []
    margin = 0.08 * LENS / depth.mean()
    corners = [k[inside].min(axis=0) - margin, k[inside].max(axis=0) + margin]
    box = np.clip(corners, 0, (W, H)).reshape(-1)
    return [Person(k, np.where(inside, 0.85, 0.15), box)]


def events(height, distance, figure, seconds):
    clock, store = FakeClock(0), Store(":memory:")
    pipeline = Pipeline(None, FallDetector(), Monitor(store, clock=clock))
    blank = np.zeros((H, W, 3), np.uint8)
    for i in range(seconds * FPS):
        clock.t = i / FPS
        pipeline.process(Frame(clock.t, blank, seen(figure(clock.t), height, distance)))
    return [e.kind for e in store.events(100)]


def fall(t, facing, towards):
    return tipped(facing, towards, 90 * min(1, max(0, (t - 2) / 0.7)) ** 2)


def missed(height, distance):
    """Falls that never open an incident, as (facing, falling towards). 90 is away from us."""
    return [
        (facing, towards)
        for facing in (0, 90)
        for towards in range(0, 360, 45)
        if "opened"
        not in events(height, distance, lambda t, f=facing, to=towards: fall(t, f, to), 14)
    ]


@pytest.mark.parametrize(("height", "distance"), [(1.5, 1.5), (2, 2.5), (2.4, 3), (2.8, 4)])
def test_no_fall_is_missed_when_looking_down_30_degrees_or_less(height, distance):
    assert missed(height, distance) == []


@pytest.mark.xfail(strict=True, reason="known gap, see docs/handover.md")
def test_a_steep_camera_sees_falls_straight_away_from_it():
    """From above, a body lying that way looks nearly as tall as a standing one."""
    assert missed(2.8, 2) == []


@pytest.mark.parametrize("turned", range(0, 360, 45))
def test_lying_in_any_direction_never_closes_an_incident(turned):
    """Even under a steep camera. They fall sideways, then turn on the floor."""

    def figure(t):
        if t < 7:
            return fall(t, 0, 0)
        return tipped(0, ((turned + 180) % 360 - 180) * min(1, (t - 7) / 3), 90)

    kinds = events(2.8, 2, figure, 29)
    assert "opened" in kinds and "closed" not in kinds
