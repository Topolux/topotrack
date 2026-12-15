"""Physical metrics from tracks: distance, speed, sprints, team shape and heatmaps.

All values come from the smoothed pitch positions in metres. A "track" is one
continuous track of one person. When a person is lost for longer than the tracker
keeps a track alive, they come back with a new track id, so one person can have more
than one track; joining them needs identities that v1 does not have.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .pitch import Pitch
from .tracking import KIND_BALL, KIND_PERSON, TrackingResult

MAX_HUMAN_SPEED = 12.0  # m/s; faster values are tracking errors and are clipped


@dataclass
class SpeedZones:
    """Speed thresholds in m/s (common values in football tracking reports)."""

    high_intensity: float = 5.5  # about 19.8 km/h
    sprint: float = 7.0  # about 25.2 km/h
    min_sprint_s: float = 1.0


@dataclass
class TrackStats:
    track_id: int
    team: int
    role: str
    first_frame: int
    last_frame: int
    duration_s: float
    detected_share: float
    distance_m: float
    high_intensity_m: float
    sprint_m: float
    sprints: int
    mean_speed_ms: float
    max_speed_ms: float


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Start and end (exclusive) of each run of True values."""
    m = np.concatenate([[False], mask, [False]]).astype(int)
    d = np.diff(m)
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def track_stats(result: TrackingResult, zones: SpeedZones | None = None) -> list[TrackStats]:
    zones = zones or SpeedZones()
    fps = result.fps
    out = []
    kind = result.column("kind")
    tids = result.column("track_id")
    for tid in np.unique(tids[kind == KIND_PERSON]):
        sel = np.flatnonzero((tids == tid) & (kind == KIND_PERSON))
        frames = result.column("frame")[sel]
        xy = np.column_stack([result.column("x")[sel], result.column("y")[sel]])
        speed = np.clip(result.column("speed")[sel], 0, MAX_HUMAN_SPEED)
        steps = np.diff(frames)
        seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        # Step lengths, clipped to what a person can run in that time.
        seg = np.minimum(seg, MAX_HUMAN_SPEED * steps / fps)
        seg_speed = 0.5 * (speed[1:] + speed[:-1]) if len(speed) > 1 else np.zeros(0)
        hi = seg_speed >= zones.high_intensity
        sp = seg_speed >= zones.sprint
        sprints = 0
        for a, b in _runs(speed >= zones.sprint):
            if (frames[b - 1] - frames[a]) / fps >= zones.min_sprint_s:
                sprints += 1
        duration = (frames[-1] - frames[0]) / fps if len(frames) > 1 else 0.0
        distance = float(seg.sum())
        out.append(
            TrackStats(
                track_id=int(tid),
                team=int(result.column("team")[sel][0]),
                role=str(result.column("role")[sel][0]),
                first_frame=int(frames[0]),
                last_frame=int(frames[-1]),
                duration_s=float(duration),
                detected_share=float(np.mean(result.column("detected")[sel])),
                distance_m=distance,
                high_intensity_m=float(seg[hi].sum()),
                sprint_m=float(seg[sp].sum()),
                sprints=sprints,
                mean_speed_ms=distance / duration if duration > 0 else 0.0,
                max_speed_ms=float(speed.max()) if len(speed) else 0.0,
            )
        )
    return out


def team_stats(result: TrackingResult, stats: list[TrackStats]) -> list[dict]:
    """Totals and average shape of each team's outfield players."""
    out = []
    kind, team, role = result.column("kind"), result.column("team"), result.column("role")
    frames = result.column("frame")
    for t in (0, 1):
        members = [s for s in stats if s.team == t]
        sel = (kind == KIND_PERSON) & (team == t) & (role == "player")
        lengths, widths, centroid_x = [], [], []
        for f in np.unique(frames[sel]):
            m = sel & (frames == f)
            if m.sum() < 3:
                continue
            x, y = result.column("x")[m], result.column("y")[m]
            lengths.append(np.ptp(x))
            widths.append(np.ptp(y))
            centroid_x.append(np.mean(x))
        out.append(
            {
                "team": t,
                "tracks": len(members),
                "distance_m": float(sum(s.distance_m for s in members)),
                "high_intensity_m": float(sum(s.high_intensity_m for s in members)),
                "sprints": int(sum(s.sprints for s in members)),
                "mean_length_m": float(np.mean(lengths)) if lengths else None,
                "mean_width_m": float(np.mean(widths)) if widths else None,
                "mean_centroid_x_m": float(np.mean(centroid_x)) if centroid_x else None,
            }
        )
    return out


def ball_stats(result: TrackingResult, n_frames: int) -> dict:
    kind = result.column("kind")
    sel = kind == KIND_BALL
    detected = int(np.sum(result.column("detected")[sel]))
    filled = int(np.sum(result.column("interpolated")[sel]))
    return {
        "frames_with_ball": detected + filled,
        "frames_detected": detected,
        "frames_interpolated": filled,
        "share_of_frames": (detected + filled) / n_frames if n_frames else 0.0,
    }


def heatmap(xy: np.ndarray, pitch: Pitch, cell_m: float = 1.0, margin_m: float = 0.0):
    """2-D histogram of positions over the pitch; returns ``(counts, x_edges, y_edges)``.

    ``counts[i, j]`` counts positions in the x bin ``i`` and the y bin ``j``.
    """
    xy = np.asarray(xy, float).reshape(-1, 2)
    xy = xy[np.isfinite(xy).all(axis=1)]
    hx, hy = pitch.length / 2 + margin_m, pitch.width / 2 + margin_m
    xe = np.arange(-hx, hx + cell_m / 2, cell_m)
    ye = np.arange(-hy, hy + cell_m / 2, cell_m)
    counts, xe, ye = np.histogram2d(xy[:, 0], xy[:, 1], bins=[xe, ye])
    return counts, xe, ye


def stats_to_dicts(stats: list[TrackStats]) -> list[dict]:
    return [asdict(s) for s in stats]
