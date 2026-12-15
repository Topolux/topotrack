"""Run detection and tracking over a video and collect the results in one table.

Tracking runs forward through the video. When it has finished, every person track is
smoothed backwards as well (Rauch-Tung-Striebel), so each position uses the frames
before and after it. Short gaps in a track are bridged by the smoothed path and marked
``detected = False``. Frames after a track's last detection are dropped, since they
would be guesses.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .camera import Camera
from .detect import PERSON, Detections, FileDetector, _read_table, _write_table
from .pitch import Pitch
from .team import ROLE_UNKNOWN, TeamModel, assign_roles, fit_teams, torso_color
from .track import (
    BallConfig,
    BallTracker,
    GroundTracker,
    TrackerConfig,
    interpolate_gaps,
    rts_smooth,
)

KIND_PERSON = "person"
KIND_BALL = "ball"
BALL_TRACK_ID = 0

COLUMNS = (
    "frame", "time", "track_id", "kind", "team", "role", "x", "y", "vx", "vy", "speed",
    "x0", "y0", "x1", "y1", "score", "detected", "interpolated",
)  # fmt: skip
_TYPES = {
    "frame": "int64", "track_id": "int64", "team": "int64", "kind": "string",
    "role": "string", "detected": "bool_", "interpolated": "bool_",
}  # fmt: skip


@dataclass
class TrackingResult:
    """All tracks of a video: one row per track and frame, sorted by frame."""

    fps: float
    columns: dict[str, np.ndarray] = field(default_factory=dict)
    team_model: TeamModel | None = None

    def __len__(self) -> int:
        return len(self.columns.get("frame", []))

    def column(self, name: str) -> np.ndarray:
        return self.columns[name]

    def table(self):
        import pyarrow as pa

        arrays = {}
        for c in COLUMNS:
            typ = getattr(pa, _TYPES.get(c, "float64"))()
            arrays[c] = pa.array(np.asarray(self.columns.get(c, [])).tolist(), type=typ)
        meta = {"fps": repr(float(self.fps))}
        if self.team_model is not None:
            import json

            meta["team_model"] = json.dumps(self.team_model.to_dict())
        return pa.table(arrays).replace_schema_metadata(meta)

    def save(self, path: str | Path) -> None:
        _write_table(self.table(), path)

    @staticmethod
    def load(path: str | Path, fps: float | None = None) -> TrackingResult:
        """Read a tracks table; CSV files keep no frame rate, so pass ``fps`` for them."""
        table = _read_table(path)
        meta = table.schema.metadata or {}
        if fps is None:
            fps = float(meta[b"fps"]) if b"fps" in meta else 25.0
        cols = {c: np.asarray(table.column(c).to_numpy(zero_copy_only=False)) for c in COLUMNS}
        model = None
        if b"team_model" in meta:
            import json

            d = json.loads(meta[b"team_model"])
            model = TeamModel(np.array(d["centers_lab"], float), float(d["spread"]))
        return TrackingResult(fps, cols, model)


Detector = Callable[[np.ndarray], Detections] | FileDetector


def _detect(detector: Detector, index: int, frame: np.ndarray) -> Detections:
    if isinstance(detector, FileDetector):
        return detector.for_frame(index)
    return detector(frame)


def track_frames(
    frames: Iterable[tuple[int, np.ndarray]],
    camera: Camera,
    detector: Detector,
    fps: float,
    pitch: Pitch | None = None,
    tracker_config: TrackerConfig | None = None,
    ball_config: BallConfig | None = None,
    progress: Callable[[int], None] | None = None,
) -> TrackingResult:
    """Detect and track people and the ball over ``(frame_index, image)`` pairs.

    ``fps`` is the frame rate of the video; frame indices may skip frames.
    """
    pitch = pitch or Pitch()
    tcfg = tracker_config or TrackerConfig()
    tracker = GroundTracker(camera, fps, tcfg, pitch)
    ball = BallTracker(ball_config)
    ball_frames, ball_uv, ball_scores = [], [], []

    for index, frame in frames:
        dets = _detect(detector, index, frame)
        persons = dets.of_class(PERSON) if len(dets) else dets
        colors = np.full((len(persons), 3), np.nan)
        for i, b in enumerate(persons.boxes):
            if persons.scores[i] >= tcfg.low_score:
                c = torso_color(frame, b)
                if c is not None:
                    colors[i] = c
        tracker.update(persons, index, features=colors)
        uv, score = ball.update(dets)
        if uv is not None:
            ball_frames.append(index)
            ball_uv.append(uv)
            ball_scores.append(score)
        if progress:
            progress(index)

    rows: dict[str, list] = {c: [] for c in COLUMNS}
    color_rows: list[int] = []
    colors: list[np.ndarray] = []
    for t in tracker.confirmed_tracks():
        last = max(k for k, h in enumerate(t.history) if h.detected)
        hist = t.history[: last + 1]
        xs, _ = rts_smooth(hist, fps, tcfg.accel_sigma)
        for h, x in zip(hist, xs):
            if h.detected and h.feature is not None and np.isfinite(h.feature).all():
                color_rows.append(len(rows["frame"]))
                colors.append(h.feature)
            box = h.box if h.detected else np.full(4, np.nan)
            _append(
                rows, frame=h.frame, time=h.frame / fps, track_id=t.track_id,
                kind=KIND_PERSON, team=-1, role=ROLE_UNKNOWN, x=x[0], y=x[1], vx=x[2],
                vy=x[3], speed=float(np.hypot(x[2], x[3])), x0=box[0], y0=box[1],
                x1=box[2], y1=box[3], score=h.score, detected=h.detected,
                interpolated=not h.detected,
            )  # fmt: skip

    _add_ball_rows(rows, camera, fps, ball_frames, ball_uv, ball_scores, ball.cfg.max_gap)
    columns = {c: np.asarray(v) for c, v in rows.items()}
    columns["team"] = columns["team"].astype(int)
    columns["role"] = columns["role"].astype(object)
    result = TrackingResult(fps, columns)
    _assign_teams(result, colors, color_rows, pitch)
    _sort(result)
    return result


def _append(rows: dict[str, list], **row) -> None:
    for c in COLUMNS:
        rows[c].append(row[c])


def _add_ball_rows(rows, camera, fps, frames, uv, scores, max_gap) -> None:
    if not frames:
        return
    f, v, interp = interpolate_gaps(np.array(frames), np.array(uv), max_gap)
    score_by_frame = dict(zip(frames, scores))
    xy, valid = camera.pixel_to_pitch(v)
    for k in range(len(f)):
        u = v[k]
        _append(
            rows, frame=int(f[k]), time=f[k] / fps, track_id=BALL_TRACK_ID, kind=KIND_BALL,
            team=-1, role=KIND_BALL, x=xy[k, 0] if valid[k] else np.nan,
            y=xy[k, 1] if valid[k] else np.nan, vx=np.nan, vy=np.nan, speed=np.nan,
            x0=u[0], y0=u[1], x1=u[0], y1=u[1], score=score_by_frame.get(int(f[k]), 0.0),
            detected=not interp[k], interpolated=bool(interp[k]),
        )  # fmt: skip


def _assign_teams(result: TrackingResult, colors, color_rows, pitch) -> None:
    if len(colors) < 4:
        return
    colors = np.array(colors)
    model = fit_teams(colors)
    result.team_model = model
    votes = model.classify(colors)
    tids = result.column("track_id")[color_rows]
    xy = np.column_stack([result.column("x")[color_rows], result.column("y")[color_rows]])
    roles = assign_roles(tids, votes, xy.astype(float), pitch)
    team, role = result.column("team"), result.column("role")
    kinds, all_tids = result.column("kind"), result.column("track_id")
    for tid, r in roles.items():
        sel = (all_tids == tid) & (kinds == KIND_PERSON)
        team[sel] = r.team
        role[sel] = r.role


def _sort(result: TrackingResult) -> None:
    if not len(result):
        return
    order = np.lexsort((result.column("track_id"), result.column("frame")))
    for c in COLUMNS:
        result.columns[c] = result.columns[c][order]


def load_tracks(path: str | Path, fps: float | None = None) -> TrackingResult:
    """Read a tracks table written by :meth:`TrackingResult.save`."""
    return TrackingResult.load(path, fps)
