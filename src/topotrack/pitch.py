"""Football pitch model in metric pitch coordinates.

The origin is the center spot. The x axis runs along the touchlines (pitch length),
the y axis along the halfway line (pitch width) and z points up. All values are in
meters. Line markings follow the IFAB Laws of the Game; only the overall length and
width vary between pitches.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

# Fixed marking dimensions (IFAB Laws of the Game, Law 1).
PENALTY_AREA_DEPTH = 16.5
PENALTY_AREA_HALF_WIDTH = 20.16  # 40.32 m wide
GOAL_AREA_DEPTH = 5.5
GOAL_AREA_HALF_WIDTH = 9.16  # 18.32 m wide
PENALTY_SPOT_DISTANCE = 11.0
CIRCLE_RADIUS = 9.15
GOAL_HALF_WIDTH = 3.66  # 7.32 m between posts


@dataclass(frozen=True)
class Segment:
    name: str
    p0: tuple[float, float]
    p1: tuple[float, float]

    def sample(self, step: float) -> np.ndarray:
        p0, p1 = np.asarray(self.p0), np.asarray(self.p1)
        n = max(2, int(np.ceil(np.linalg.norm(p1 - p0) / step)) + 1)
        t = np.linspace(0.0, 1.0, n)[:, None]
        return p0 + t * (p1 - p0)

    def tangent(self, pts: np.ndarray) -> np.ndarray:
        d = np.asarray(self.p1, float) - np.asarray(self.p0, float)
        return np.broadcast_to(d / np.linalg.norm(d), (len(pts), 2)).copy()

    def closest(self, pts: np.ndarray) -> np.ndarray:
        p0, p1 = np.asarray(self.p0), np.asarray(self.p1)
        d = p1 - p0
        t = np.clip(((pts - p0) @ d) / (d @ d), 0.0, 1.0)
        return p0 + t[:, None] * d


@dataclass(frozen=True)
class Arc:
    """Circle arc, angles in radians measured from the +x axis, counter-clockwise."""

    name: str
    center: tuple[float, float]
    radius: float
    start: float
    end: float

    def sample(self, step: float) -> np.ndarray:
        n = max(3, int(np.ceil(self.radius * abs(self.end - self.start) / step)) + 1)
        a = np.linspace(self.start, self.end, n)
        c = np.asarray(self.center)
        return c + self.radius * np.stack([np.cos(a), np.sin(a)], axis=1)

    def tangent(self, pts: np.ndarray) -> np.ndarray:
        v = pts - np.asarray(self.center, float)
        t = np.column_stack([-v[:, 1], v[:, 0]])
        n = np.linalg.norm(t, axis=1, keepdims=True)
        return t / np.where(n > 0, n, 1.0)

    def closest(self, pts: np.ndarray) -> np.ndarray:
        c = np.asarray(self.center)
        v = pts - c
        ang = np.arctan2(v[:, 1], v[:, 0])
        # Angle relative to arc start, wrapped to [0, 2pi).
        span = self.end - self.start
        rel = np.mod(ang - self.start, 2 * np.pi)
        inside = rel <= span + 1e-12
        a = np.where(inside, ang, 0.0)
        on_arc = c + self.radius * np.stack([np.cos(a), np.sin(a)], axis=1)
        ends = np.stack(
            [
                c + self.radius * np.array([np.cos(self.start), np.sin(self.start)]),
                c + self.radius * np.array([np.cos(self.end), np.sin(self.end)]),
            ]
        )
        d0 = np.linalg.norm(pts - ends[0], axis=1)
        d1 = np.linalg.norm(pts - ends[1], axis=1)
        nearest_end = np.where((d0 <= d1)[:, None], ends[0], ends[1])
        return np.where(inside[:, None], on_arc, nearest_end)


Element = Segment | Arc


@dataclass(frozen=True)
class Pitch:
    """A football pitch of a given length and width in meters."""

    length: float = 105.0
    width: float = 68.0
    _cache: dict = field(default_factory=dict, compare=False, repr=False)

    def __post_init__(self) -> None:
        if not (90.0 <= self.length <= 120.0 and 45.0 <= self.width <= 90.0):
            raise ValueError(
                f"Pitch {self.length} x {self.width} m is outside the Laws of the Game range"
            )
        if self.width <= 2 * PENALTY_AREA_HALF_WIDTH:
            raise ValueError("Pitch is too narrow for the penalty areas")

    @property
    def half_length(self) -> float:
        return self.length / 2.0

    @property
    def half_width(self) -> float:
        return self.width / 2.0

    @cached_property
    def keypoints(self) -> dict[str, tuple[float, float]]:
        """Named ground points that can be marked in an image."""
        hl, hw = self.half_length, self.half_width
        pts: dict[str, tuple[float, float]] = {
            "center": (0.0, 0.0),
            "halfway_near": (0.0, -hw),
            "halfway_far": (0.0, hw),
            "circle_near": (0.0, -CIRCLE_RADIUS),
            "circle_far": (0.0, CIRCLE_RADIUS),
            "circle_left": (-CIRCLE_RADIUS, 0.0),
            "circle_right": (CIRCLE_RADIUS, 0.0),
        }
        arc_y = float(np.sqrt(CIRCLE_RADIUS**2 - (PENALTY_AREA_DEPTH - PENALTY_SPOT_DISTANCE) ** 2))
        for side, sx in (("left", -1.0), ("right", 1.0)):
            gx = sx * hl
            pa = sx * (hl - PENALTY_AREA_DEPTH)
            ga = sx * (hl - GOAL_AREA_DEPTH)
            pts[f"{side}_corner_near"] = (gx, -hw)
            pts[f"{side}_corner_far"] = (gx, hw)
            pts[f"{side}_penalty_spot"] = (sx * (hl - PENALTY_SPOT_DISTANCE), 0.0)
            pts[f"{side}_post_near"] = (gx, -GOAL_HALF_WIDTH)
            pts[f"{side}_post_far"] = (gx, GOAL_HALF_WIDTH)
            pts[f"{side}_penalty_goalline_near"] = (gx, -PENALTY_AREA_HALF_WIDTH)
            pts[f"{side}_penalty_goalline_far"] = (gx, PENALTY_AREA_HALF_WIDTH)
            pts[f"{side}_penalty_corner_near"] = (pa, -PENALTY_AREA_HALF_WIDTH)
            pts[f"{side}_penalty_corner_far"] = (pa, PENALTY_AREA_HALF_WIDTH)
            pts[f"{side}_goalarea_goalline_near"] = (gx, -GOAL_AREA_HALF_WIDTH)
            pts[f"{side}_goalarea_goalline_far"] = (gx, GOAL_AREA_HALF_WIDTH)
            pts[f"{side}_goalarea_corner_near"] = (ga, -GOAL_AREA_HALF_WIDTH)
            pts[f"{side}_goalarea_corner_far"] = (ga, GOAL_AREA_HALF_WIDTH)
            pts[f"{side}_arc_near"] = (pa, -arc_y)
            pts[f"{side}_arc_far"] = (pa, arc_y)
        return pts

    @cached_property
    def elements(self) -> dict[str, Element]:
        """Line markings as named segments and arcs."""
        hl, hw = self.half_length, self.half_width
        els: list[Element] = [
            Segment("touchline_near", (-hl, -hw), (hl, -hw)),
            Segment("touchline_far", (-hl, hw), (hl, hw)),
            Segment("halfway", (0.0, -hw), (0.0, hw)),
            Arc("center_circle", (0.0, 0.0), CIRCLE_RADIUS, 0.0, 2 * np.pi),
        ]
        half_angle = float(np.arccos((PENALTY_AREA_DEPTH - PENALTY_SPOT_DISTANCE) / CIRCLE_RADIUS))
        for side, sx in (("left", -1.0), ("right", 1.0)):
            gx = sx * hl
            pa = sx * (hl - PENALTY_AREA_DEPTH)
            ga = sx * (hl - GOAL_AREA_DEPTH)
            spot = (sx * (hl - PENALTY_SPOT_DISTANCE), 0.0)
            els += [
                Segment(f"{side}_goalline", (gx, -hw), (gx, hw)),
                Segment(
                    f"{side}_penalty_near",
                    (gx, -PENALTY_AREA_HALF_WIDTH),
                    (pa, -PENALTY_AREA_HALF_WIDTH),
                ),
                Segment(
                    f"{side}_penalty_far",
                    (gx, PENALTY_AREA_HALF_WIDTH),
                    (pa, PENALTY_AREA_HALF_WIDTH),
                ),
                Segment(
                    f"{side}_penalty_front",
                    (pa, -PENALTY_AREA_HALF_WIDTH),
                    (pa, PENALTY_AREA_HALF_WIDTH),
                ),
                Segment(
                    f"{side}_goalarea_near",
                    (gx, -GOAL_AREA_HALF_WIDTH),
                    (ga, -GOAL_AREA_HALF_WIDTH),
                ),
                Segment(
                    f"{side}_goalarea_far", (gx, GOAL_AREA_HALF_WIDTH), (ga, GOAL_AREA_HALF_WIDTH)
                ),
                Segment(
                    f"{side}_goalarea_front",
                    (ga, -GOAL_AREA_HALF_WIDTH),
                    (ga, GOAL_AREA_HALF_WIDTH),
                ),
            ]
            # Penalty arc: the part of the circle around the spot outside the area.
            center_angle = 0.0 if sx < 0 else np.pi
            els.append(
                Arc(
                    f"{side}_penalty_arc",
                    spot,
                    CIRCLE_RADIUS,
                    center_angle - half_angle,
                    center_angle + half_angle,
                )
            )
        return {e.name: e for e in els}

    def sample(self, step: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
        """Sample every line marking.

        Returns ``(points, element_index)`` where ``points`` is ``(N, 2)`` and
        ``element_index`` gives the index into ``list(self.elements)`` of each point.
        """
        key = ("sample", step)
        if key not in self._cache:
            pts, idx = [], []
            for i, el in enumerate(self.elements.values()):
                s = el.sample(step)
                pts.append(s)
                idx.append(np.full(len(s), i))
            self._cache[key] = (np.concatenate(pts), np.concatenate(idx))
        return self._cache[key]

    def contains(self, xy: np.ndarray, margin: float = 0.0) -> np.ndarray:
        xy = np.atleast_2d(xy)
        return (np.abs(xy[:, 0]) <= self.half_length + margin) & (
            np.abs(xy[:, 1]) <= self.half_width + margin
        )

    def to_dict(self) -> dict[str, float]:
        return {"length": self.length, "width": self.width}

    @classmethod
    def from_dict(cls, d: dict) -> Pitch:
        return cls(length=float(d["length"]), width=float(d["width"]))
