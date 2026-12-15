"""Drawing helpers: pitch overlays on camera images and top-view pitch diagrams."""

from __future__ import annotations

import cv2
import numpy as np

from topotrack.camera import Camera
from topotrack.pitch import Pitch

GRASS = (58, 125, 64)
LINE = (235, 235, 235)


def draw_pitch_overlay(
    image: np.ndarray,
    camera: Camera,
    pitch: Pitch,
    color: tuple[int, int, int] = (0, 0, 255),
    thickness: int = 2,
    keypoints: bool = True,
) -> np.ndarray:
    """Draw the projected pitch markings (and keypoints) on a copy of ``image``."""
    out = image.copy()
    h, w = out.shape[:2]
    pts, elem = pitch.sample(0.1)
    uv, valid = camera.project(pts)
    valid &= np.all(np.abs(uv) < 4 * max(w, h), axis=1)
    for e in np.unique(elem):
        idx = np.nonzero(valid & (elem == e))[0]
        if len(idx) < 2:
            continue
        for run in np.split(idx, np.nonzero(np.diff(idx) > 1)[0] + 1):
            if len(run) >= 2:
                poly = np.round(uv[run] * 16).astype(np.int32).reshape(-1, 1, 2)
                cv2.polylines(out, [poly], False, color, thickness, cv2.LINE_AA, shift=4)
    if keypoints:
        names = list(pitch.keypoints)
        kp = np.array([pitch.keypoints[n] for n in names])
        uv, valid = camera.project(kp)
        for (u, v), ok in zip(uv, valid):
            if ok and 0 <= u < w and 0 <= v < h:
                cv2.circle(out, (int(u), int(v)), 4, (0, 255, 255), -1, cv2.LINE_AA)
    return out


class PitchCanvas:
    """Top view of the pitch with a fixed pixel scale.

    ``to_px`` maps pitch meters to canvas pixels. +x is to the right and +y is up,
    so the near touchline (negative y) is at the bottom, as seen from a side camera.
    """

    def __init__(self, pitch: Pitch, px_per_m: float = 8.0, margin_m: float = 4.0) -> None:
        self.pitch = pitch
        self.s = float(px_per_m)
        self.margin = float(margin_m)
        self.width = int(round((pitch.length + 2 * margin_m) * self.s))
        self.height = int(round((pitch.width + 2 * margin_m) * self.s))

    def to_px(self, xy: np.ndarray) -> np.ndarray:
        xy = np.atleast_2d(np.asarray(xy, dtype=np.float64))
        u = (xy[:, 0] + self.pitch.half_length + self.margin) * self.s
        v = (self.pitch.half_width + self.margin - xy[:, 1]) * self.s
        return np.column_stack([u, v])

    def blank(self) -> np.ndarray:
        img = np.zeros((self.height, self.width, 3), np.uint8)
        img[:] = GRASS
        pts, elem = self.pitch.sample(0.1)
        uv = self.to_px(pts)
        for e in np.unique(elem):
            poly = np.round(uv[elem == e] * 16).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(
                img, [poly], False, LINE, max(1, int(self.s * 0.15)), cv2.LINE_AA, shift=4
            )
        for key in ("center", "left_penalty_spot", "right_penalty_spot"):
            c = self.to_px(self.pitch.keypoints[key])[0]
            cv2.circle(
                img, (int(c[0]), int(c[1])), max(2, int(self.s * 0.25)), LINE, -1, cv2.LINE_AA
            )
        return img


def draw_keypoint_diagram(pitch: Pitch, px_per_m: float = 12.0) -> np.ndarray:
    """Top-view diagram with every keypoint numbered, and a legend list returned as text."""
    canvas = PitchCanvas(pitch, px_per_m, margin_m=6.0)
    img = canvas.blank()
    for i, xy in enumerate(pitch.keypoints.values()):
        u, v = canvas.to_px(xy)[0]
        cv2.circle(img, (int(u), int(v)), 5, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.putText(
            img,
            str(i),
            (int(u) + 6, int(v) - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return img
