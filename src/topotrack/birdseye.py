"""Bird's-eye map video and heatmap images drawn from tracks."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from .draw import PitchCanvas
from .metrics import heatmap
from .pitch import Pitch
from .team import ROLE_GOALKEEPER, ROLE_REFEREE, TeamModel
from .tracking import KIND_BALL, KIND_PERSON, TrackingResult

FALLBACK_TEAM_BGR = ((60, 60, 220), (230, 160, 60))
GOALKEEPER_BGR = ((0, 215, 255), (200, 80, 200))
REFEREE_BGR = (20, 20, 20)
UNKNOWN_BGR = (150, 150, 150)


def team_colors_bgr(model: TeamModel | None) -> list[tuple[int, int, int]]:
    """Display colors of the two teams: their measured shirt colors when known."""
    if model is None:
        return list(FALLBACK_TEAM_BGR)
    lab = np.clip(np.round(model.centers), 0, 255).astype(np.uint8).reshape(1, 2, 3)
    bgr = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR).reshape(2, 3)
    return [tuple(int(c) for c in b) for b in bgr]


def person_color(team: int, role: str, teams_bgr) -> tuple[int, int, int]:
    if role == ROLE_REFEREE:
        return REFEREE_BGR
    if role == ROLE_GOALKEEPER and team in (0, 1):
        return GOALKEEPER_BGR[team]
    if team in (0, 1):
        return teams_bgr[team]
    return UNKNOWN_BGR


def _outline(bgr) -> tuple[int, int, int]:
    return (0, 0, 0) if sum(bgr) > 380 else (255, 255, 255)


class BirdseyeRenderer:
    """Draws one top-view frame from the rows of a tracks table."""

    def __init__(
        self,
        result: TrackingResult,
        pitch: Pitch,
        px_per_m: float = 8.0,
        trail_s: float = 2.0,
        labels: bool = True,
    ) -> None:
        self.result = result
        self.canvas = PitchCanvas(pitch, px_per_m, margin_m=3.0)
        self.background = self.canvas.blank()
        self.teams_bgr = team_colors_bgr(result.team_model)
        self.trail_frames = int(round(trail_s * result.fps))
        self.labels = labels
        frames = result.column("frame")
        order = np.argsort(frames, kind="stable")
        self._order = order
        self._frames_sorted = frames[order]

    def rows_between(self, f0: int, f1: int) -> np.ndarray:
        a = np.searchsorted(self._frames_sorted, f0, side="left")
        b = np.searchsorted(self._frames_sorted, f1, side="right")
        return self._order[a:b]

    def draw(self, frame: int) -> np.ndarray:
        r = self.result
        img = self.background.copy()
        s = self.canvas.s
        kind, tid = r.column("kind"), r.column("track_id")
        x, y = r.column("x"), r.column("y")
        team, role = r.column("team"), r.column("role")
        # Trails
        if self.trail_frames > 0:
            past = self.rows_between(frame - self.trail_frames, frame)
            past = past[kind[past] == KIND_PERSON]
            for t in np.unique(tid[past]):
                m = past[tid[past] == t]
                pts = self.canvas.to_px(np.column_stack([x[m], y[m]]))
                pts = pts[np.isfinite(pts).all(axis=1)]
                if len(pts) > 1:
                    col = person_color(int(team[m[0]]), str(role[m[0]]), self.teams_bgr)
                    poly = np.round(pts * 16).astype(np.int32).reshape(-1, 1, 2)
                    cv2.polylines(img, [poly], False, col, 1, cv2.LINE_AA, shift=4)
        now = self.rows_between(frame, frame)
        radius = max(3, int(round(0.9 * s)))
        for i in now[kind[now] == KIND_PERSON]:
            if not (np.isfinite(x[i]) and np.isfinite(y[i])):
                continue
            u, v = self.canvas.to_px([[x[i], y[i]]])[0]
            col = person_color(int(team[i]), str(role[i]), self.teams_bgr)
            c = (int(round(u)), int(round(v)))
            cv2.circle(img, c, radius, col, -1, cv2.LINE_AA)
            cv2.circle(img, c, radius, _outline(col), 1, cv2.LINE_AA)
            if self.labels:
                txt = str(int(tid[i]))
                scale = max(0.3, 0.045 * s)
                (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
                org = (c[0] - tw // 2, c[1] + th // 2)
                cv2.putText(
                    img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, scale, _outline(col), 1, cv2.LINE_AA
                )
        for i in now[kind[now] == KIND_BALL]:
            if not (np.isfinite(x[i]) and np.isfinite(y[i])):
                continue
            u, v = self.canvas.to_px([[x[i], y[i]]])[0]
            c = (int(round(u)), int(round(v)))
            rb = max(2, int(round(0.45 * s)))
            cv2.circle(img, c, rb, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(img, c, rb, (0, 0, 0), 1, cv2.LINE_AA)
        return img


def write_birdseye_video(
    result: TrackingResult,
    pitch: Pitch,
    path: str | Path,
    frames: np.ndarray | None = None,
    px_per_m: float = 8.0,
    progress: Callable[[int], None] | None = None,
    fps: float | None = None,
) -> int:
    """Write the bird's-eye video; returns the number of frames written.

    ``fps`` is the frame rate of the written video (the tracks' rate by default).
    """
    renderer = BirdseyeRenderer(result, pitch, px_per_m)
    if frames is None:
        f = result.column("frame")
        if len(f) == 0:
            return 0
        frames = np.arange(int(f.min()), int(f.max()) + 1)
    size = (renderer.canvas.width, renderer.canvas.height)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps or result.fps, size)
    if not writer.isOpened():
        raise OSError(f"Cannot write video {path}")
    try:
        for f in frames:
            writer.write(renderer.draw(int(f)))
            if progress:
                progress(int(f))
    finally:
        writer.release()
    return len(frames)


def heatmap_image(
    xy: np.ndarray, pitch: Pitch, px_per_m: float = 8.0, cell_m: float = 1.0, blur_m: float = 2.0
) -> np.ndarray:
    """Top view with a heatmap of the positions ``xy`` (N, 2) laid over the pitch."""
    canvas = PitchCanvas(pitch, px_per_m, margin_m=3.0)
    img = canvas.blank()
    counts, xe, ye = heatmap(xy, pitch, cell_m)
    if counts.sum() == 0:
        return img
    # Rows of the image go from +y (top) to -y, columns from -x to +x.
    grid = counts.T[::-1].astype(np.float32)
    k = max(1, int(round(blur_m / cell_m)))
    grid = cv2.GaussianBlur(grid, (0, 0), k)
    grid /= grid.max()
    x0, y0 = canvas.to_px([[xe[0], ye[-1]]])[0]
    x1, y1 = canvas.to_px([[xe[-1], ye[0]]])[0]
    w, h = int(round(x1 - x0)), int(round(y1 - y0))
    heat = cv2.resize(grid, (w, h), interpolation=cv2.INTER_CUBIC)
    heat = np.clip(heat, 0, 1)
    colored = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    alpha = (0.75 * np.sqrt(heat))[..., None]
    xi, yi = int(round(x0)), int(round(y0))
    roi = img[yi : yi + h, xi : xi + w].astype(np.float32)
    img[yi : yi + h, xi : xi + w] = (roi * (1 - alpha) + colored * alpha).astype(np.uint8)
    # Draw the lines again on top of the heat.
    lines = canvas.blank()
    mask = (lines == (235, 235, 235)).all(axis=2)
    img[mask] = lines[mask]
    return img
