"""Multi-object tracking on the pitch plane, and ball tracking in the image.

People are tracked on the ground plane in metres. Each detection's foot point (bottom
center of its box) is projected to the pitch with the camera model, and its pixel
uncertainty is carried to the pitch through the Jacobian of that projection. Far from
the camera one pixel covers more ground, so those detections get a larger covariance,
and the association gate grows with it.

Association follows the ByteTrack idea: confident detections are matched first,
weaker ones are then used only to keep existing tracks alive. Matching uses the
Hungarian algorithm on the Mahalanobis distance between the predicted track position
and the detection.

The ball is tracked in image coordinates, because it is often in the air and its
ground projection would then be wrong. Short gaps are filled by interpolation.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from .camera import Camera
from .detect import BALL, PERSON, Detections
from .pitch import Pitch

CHI2_2DOF_99 = 9.21


# --------------------------------------------------------------------------- geometry
def foot_points(boxes: np.ndarray) -> np.ndarray:
    """Bottom-center pixel of each box (N, 4) -> (N, 2)."""
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    return np.column_stack([(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]])


def foot_pixel_sigma(boxes: np.ndarray) -> np.ndarray:
    """Pixel standard deviation (N, 2) of the foot point, from the box size.

    The horizontal error is a fraction of the box width (the feet are not always at
    the center), the vertical error a fraction of the box height (feet hidden by
    grass or other players, box edges that are not tight).
    """
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    w = np.clip(boxes[:, 2] - boxes[:, 0], 1, None)
    h = np.clip(boxes[:, 3] - boxes[:, 1], 1, None)
    return np.column_stack([0.15 * w + 0.5, 0.04 * h + 0.5])


def pixel_to_pitch_cov(
    camera: Camera, uv: np.ndarray, sigma_px: np.ndarray, step: float = 0.5
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project pixels to the ground and propagate their pixel covariance.

    Returns ``(xy, cov, valid)`` with ``cov`` of shape (N, 2, 2) in square metres.
    """
    uv = np.atleast_2d(np.asarray(uv, float))
    n = len(uv)
    if n == 0:
        return np.zeros((0, 2)), np.zeros((0, 2, 2)), np.zeros(0, bool)
    xy, valid = camera.pixel_to_pitch(uv)
    du = np.array([step, 0.0])
    dv = np.array([0.0, step])
    pu, vu = camera.pixel_to_pitch(uv + du)
    mu, wu = camera.pixel_to_pitch(uv - du)
    pv, vv = camera.pixel_to_pitch(uv + dv)
    mv, wv = camera.pixel_to_pitch(uv - dv)
    J = np.stack([(pu - mu) / (2 * step), (pv - mv) / (2 * step)], axis=2)  # (N, 2, 2)
    S = np.zeros((n, 2, 2))
    S[:, 0, 0] = sigma_px[:, 0] ** 2
    S[:, 1, 1] = sigma_px[:, 1] ** 2
    cov = J @ S @ np.transpose(J, (0, 2, 1))
    ok = valid & vu & wu & vv & wv & np.isfinite(cov).all(axis=(1, 2))
    return xy, cov, ok


# --------------------------------------------------------------------------- kalman
def cv_transition(dt: float, accel_sigma: float) -> tuple[np.ndarray, np.ndarray]:
    """State transition and process noise of the constant-velocity model."""
    F = np.eye(4)
    F[0, 2] = F[1, 3] = dt
    G = np.array([[dt * dt / 2, 0], [0, dt * dt / 2], [dt, 0], [0, dt]])
    return F, accel_sigma**2 * (G @ G.T)


@dataclass
class KalmanCV:
    """Constant-velocity Kalman filter for a 2D position."""

    x: np.ndarray  # (4,) x, y, vx, vy
    P: np.ndarray  # (4, 4)
    accel_sigma: float = 4.0  # m/s^2, white-noise acceleration

    @staticmethod
    def start(xy: np.ndarray, cov: np.ndarray, vel_sigma: float = 4.0, **kw) -> KalmanCV:
        P = np.zeros((4, 4))
        P[:2, :2] = cov
        P[2, 2] = P[3, 3] = vel_sigma**2
        return KalmanCV(np.array([xy[0], xy[1], 0.0, 0.0]), P, **kw)

    def predict(self, dt: float) -> None:
        F, Q = cv_transition(dt, self.accel_sigma)
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

    def innovation(self, z: np.ndarray, R: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return z - self.x[:2], self.P[:2, :2] + R

    def update(self, z: np.ndarray, R: np.ndarray) -> None:
        y, S = self.innovation(z, R)
        K = self.P[:, :2] @ np.linalg.inv(S)
        self.x = self.x + K @ y
        I_KH = np.eye(4)
        I_KH[:, :2] -= K
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T  # Joseph form

    @property
    def position(self) -> np.ndarray:
        return self.x[:2].copy()

    @property
    def velocity(self) -> np.ndarray:
        return self.x[2:].copy()


# --------------------------------------------------------------------------- tracks
@dataclass
class Track:
    track_id: int
    kf: KalmanCV
    box: np.ndarray
    score: float
    hits: int = 1
    misses: int = 0
    age: int = 1
    confirmed: bool = False
    features: list[np.ndarray] = field(default_factory=list)
    history: list[HistoryStep] = field(default_factory=list)


@dataclass
class HistoryStep:
    """Filter state of a track in one frame, kept for smoothing afterwards."""

    frame: int
    x_pred: np.ndarray
    P_pred: np.ndarray
    x_filt: np.ndarray
    P_filt: np.ndarray
    detected: bool
    box: np.ndarray
    score: float
    feature: np.ndarray | None = None


@dataclass
class TrackState:
    """One track in one frame."""

    track_id: int
    box: np.ndarray
    score: float
    xy: np.ndarray  # filtered pitch position
    cov: np.ndarray  # 2x2 position covariance
    detected: bool  # false when only predicted


@dataclass
class TrackerConfig:
    high_score: float = 0.5
    low_score: float = 0.1
    gate_chi2: float = CHI2_2DOF_99
    max_distance: float = 4.0  # metres, hard limit on top of the gate
    min_hits: int = 3
    max_age: int = 30  # frames a lost track is kept
    accel_sigma: float = 8.0
    min_measurement_sigma: float = 0.1  # metres
    feature_weight: float = 0.0  # weight of appearance distance in the cost
    # Detections whose feet are more than this far outside the pitch lines are people
    # in the stands or around the pitch, and are not tracked. None keeps them all.
    pitch_margin: float | None = 6.0
    # Detections whose ground position is this uncertain (standard deviation in metres,
    # along the worst direction) are too far away to place and are not tracked.
    max_measurement_sigma: float = 3.0


class GroundTracker:
    """Track people on the pitch plane."""

    def __init__(
        self,
        camera: Camera,
        fps: float,
        config: TrackerConfig | None = None,
        pitch: Pitch | None = None,
    ) -> None:
        self.camera = camera
        self.fps = float(fps)
        self.cfg = config or TrackerConfig()
        self.pitch = pitch or Pitch()
        self.tracks: list[Track] = []
        self.finished: list[Track] = []
        self._next_id = 1
        self._frame = -1

    def _measure(self, dets: Detections) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        uv = foot_points(dets.boxes)
        xy, cov, ok = pixel_to_pitch_cov(self.camera, uv, foot_pixel_sigma(dets.boxes))
        m = self.cfg.min_measurement_sigma**2
        cov = cov + m * np.eye(2)
        if len(xy):
            worst = np.sqrt(np.max(np.linalg.eigvalsh(np.nan_to_num(cov, nan=1e12)), axis=1))
            ok &= worst <= self.cfg.max_measurement_sigma
            if self.cfg.pitch_margin is not None:
                lim = np.array([self.pitch.length / 2, self.pitch.width / 2])
                ok &= (np.abs(np.nan_to_num(xy, nan=1e9)) <= lim + self.cfg.pitch_margin).all(
                    axis=1
                )
        return xy, cov, ok

    def _cost(self, tracks: list[Track], xy, cov, feats) -> np.ndarray:
        cost = np.full((len(tracks), len(xy)), np.inf)
        for i, t in enumerate(tracks):
            for j in range(len(xy)):
                y, S = t.kf.innovation(xy[j], cov[j])
                if np.hypot(*y) > self.cfg.max_distance:
                    continue
                d2 = float(y @ np.linalg.solve(S, y))
                if d2 > self.cfg.gate_chi2:
                    continue
                c = d2
                if self.cfg.feature_weight and feats is not None and t.features:
                    ref = np.mean(t.features[-10:], axis=0)
                    c += self.cfg.feature_weight * float(np.linalg.norm(ref - feats[j]))
                cost[i, j] = c
        return cost

    @staticmethod
    def _match(cost: np.ndarray) -> list[tuple[int, int]]:
        if cost.size == 0:
            return []
        big = 1e6
        c = np.where(np.isfinite(cost), cost, big)
        rows, cols = linear_sum_assignment(c)
        return [(r, k) for r, k in zip(rows, cols) if c[r, k] < big]

    def update(
        self, dets: Detections, frame: int | None = None, features: np.ndarray | None = None
    ) -> list[TrackState]:
        """Advance one frame with the person detections of that frame.

        ``features`` (N, D), one row per detection, are kept with the tracks (for
        example shirt colors) and may be used in the matching cost.
        """
        frame = self._frame + 1 if frame is None else int(frame)
        steps = frame - self._frame if self._frame >= 0 else 1
        if steps <= 0:
            raise ValueError("Frames must be given in increasing order")
        self._frame = frame
        dt = steps / self.fps
        if features is not None and len(dets):
            features = np.asarray(features)[dets.classes == PERSON]
        dets = dets.of_class(PERSON) if len(dets) else dets
        xy, cov, ok = self._measure(dets)
        dets = dets.select(ok)
        xy, cov = xy[ok], cov[ok]
        if features is not None:
            features = np.asarray(features)[ok]

        pred = {}
        for t in self.tracks:
            t.kf.predict(dt)
            t.age += 1
            pred[id(t)] = (t.kf.x.copy(), t.kf.P.copy())

        high = np.flatnonzero(dets.scores >= self.cfg.high_score)
        low = np.flatnonzero(
            (dets.scores < self.cfg.high_score) & (dets.scores >= self.cfg.low_score)
        )
        detected: dict[int, int] = {}

        # Confirmed tracks get the first pick of confident detections.
        pool = sorted(self.tracks, key=lambda t: (not t.confirmed, t.misses))
        f_high = features[high] if features is not None else None
        for ti, dj in self._match(self._cost(pool, xy[high], cov[high], f_high)):
            detected[id(pool[ti])] = high[dj]
        used = set(detected.values())
        remaining_high = np.array([j for j in high if j not in used], dtype=int)

        # Weak detections only extend confirmed tracks that are still unmatched.
        rest = [t for t in pool if id(t) not in detected and t.confirmed]
        f_low = features[low] if features is not None else None
        for ti, dj in self._match(self._cost(rest, xy[low], cov[low], f_low)):
            detected[id(rest[ti])] = low[dj]

        for t in self.tracks:
            j = detected.get(id(t))
            feat = None
            if j is None:
                t.misses += 1
            else:
                t.kf.update(xy[j], cov[j])
                t.box = dets.boxes[j].copy()
                t.score = float(dets.scores[j])
                t.hits += 1
                t.misses = 0
                if features is not None:
                    feat = features[j]
                    t.features.append(feat)
                    del t.features[:-30]
                if t.hits >= self.cfg.min_hits:
                    t.confirmed = True
            xp, Pp = pred[id(t)]
            t.history.append(
                HistoryStep(
                    self._frame, xp, Pp, t.kf.x.copy(), t.kf.P.copy(), j is not None,
                    t.box.copy(), t.score if j is not None else 0.0, feat,
                )
            )  # fmt: skip

        for j in remaining_high:
            kf = KalmanCV.start(xy[j], cov[j], accel_sigma=self.cfg.accel_sigma)
            t = Track(self._next_id, kf, dets.boxes[j].copy(), float(dets.scores[j]))
            feat = features[j] if features is not None else None
            if feat is not None:
                t.features.append(feat)
            if self.cfg.min_hits <= 1:
                t.confirmed = True
            t.history.append(
                HistoryStep(
                    self._frame, kf.x.copy(), kf.P.copy(), kf.x.copy(), kf.P.copy(), True,
                    t.box.copy(), t.score, feat,
                )
            )  # fmt: skip
            self._next_id += 1
            self.tracks.append(t)
            detected[id(t)] = j

        keep = []
        for t in self.tracks:
            if t.misses <= (self.cfg.max_age if t.confirmed else 1):
                keep.append(t)
            elif t.confirmed:
                self.finished.append(t)
        self.tracks = keep
        return [
            TrackState(
                t.track_id, t.box.copy(), t.score, t.kf.position, t.kf.P[:2, :2].copy(),
                t.misses == 0,
            )
            for t in self.tracks
            if t.confirmed
        ]  # fmt: skip

    def confirmed_tracks(self) -> list[Track]:
        """Every confirmed track so far, finished ones and those still running."""
        return sorted(
            self.finished + [t for t in self.tracks if t.confirmed], key=lambda t: t.track_id
        )


def rts_smooth(
    history: list[HistoryStep], fps: float, accel_sigma: float
) -> tuple[np.ndarray, np.ndarray]:
    """Rauch-Tung-Striebel smoother over a track's filter history.

    Returns smoothed states (N, 4) and covariances (N, 4, 4). Uses every later
    measurement for every frame, so positions and speeds are steadier than the
    forward filter and gaps are bridged by a smooth path.
    """
    n = len(history)
    xs = np.array([h.x_filt for h in history])
    Ps = np.array([h.P_filt for h in history])
    for k in range(n - 2, -1, -1):
        step = history[k + 1].frame - history[k].frame
        F, _ = cv_transition(step / fps, accel_sigma)
        P_pred = history[k + 1].P_pred
        C = history[k].P_filt @ F.T @ np.linalg.inv(P_pred)
        xs[k] = history[k].x_filt + C @ (xs[k + 1] - history[k + 1].x_pred)
        Ps[k] = history[k].P_filt + C @ (Ps[k + 1] - P_pred) @ C.T
    return xs, Ps


# --------------------------------------------------------------------------- ball
@dataclass
class BallConfig:
    min_score: float = 0.15
    gate_px: float = 60.0  # base search radius around the prediction
    gate_growth_px: float = 25.0  # extra radius per missed frame
    max_misses: int = 15  # frames before the ball is considered lost
    max_gap: int = 12  # longest gap filled by interpolation


class BallTracker:
    """Single-ball tracker in image coordinates.

    Each frame keeps at most one ball candidate: the best-scoring detection inside a
    gate around the predicted position, or the best detection overall when the ball
    has been lost.
    """

    def __init__(self, config: BallConfig | None = None) -> None:
        self.cfg = config or BallConfig()
        self.pos: np.ndarray | None = None
        self.vel = np.zeros(2)
        self.misses = 0

    def update(self, dets: Detections) -> tuple[np.ndarray | None, float]:
        """Returns the chosen ball center (2,) and its score, or ``(None, 0)``."""
        balls = dets.of_class(BALL) if len(dets) else dets
        balls = balls.select(balls.scores >= self.cfg.min_score) if len(balls) else balls
        centers = (balls.boxes[:, :2] + balls.boxes[:, 2:]) / 2 if len(balls) else np.zeros((0, 2))
        choice = None
        if len(balls):
            if self.pos is not None and self.misses <= self.cfg.max_misses:
                pred = self.pos + self.vel * (self.misses + 1)
                radius = self.cfg.gate_px + self.cfg.gate_growth_px * self.misses
                d = np.linalg.norm(centers - pred, axis=1)
                inside = np.flatnonzero(d <= radius)
                if len(inside):
                    # Prefer high score, then closeness.
                    choice = inside[np.argmax(balls.scores[inside] - 0.2 * d[inside] / radius)]
            else:
                choice = int(np.argmax(balls.scores))
        if choice is None:
            self.misses += 1
            if self.misses > self.cfg.max_misses:
                self.pos, self.vel = None, np.zeros(2)
            return None, 0.0
        c = centers[choice]
        if self.pos is not None:
            v = (c - self.pos) / (self.misses + 1)
            self.vel = 0.5 * self.vel + 0.5 * v
        self.pos = c
        self.misses = 0
        return c.copy(), float(balls.scores[choice])


def interpolate_gaps(
    frames: np.ndarray, values: np.ndarray, max_gap: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fill short gaps in a 1-D sequence of frame indices with linear interpolation.

    ``frames`` (N,) increasing, ``values`` (N, D). Returns ``(all_frames, filled_values,
    interpolated_mask)`` covering every frame from the first to the last in which
    the gap to the next known value is at most ``max_gap`` missing frames.
    """
    frames = np.asarray(frames, int)
    values = np.asarray(values, float).reshape(len(frames), -1)
    if len(frames) == 0:
        return frames, values, np.zeros(0, bool)
    out_f, out_v, out_i = [frames[0]], [values[0]], [False]
    for k in range(1, len(frames)):
        gap = frames[k] - frames[k - 1] - 1
        if 0 < gap <= max_gap:
            for g in range(1, gap + 1):
                a = g / (gap + 1)
                out_f.append(frames[k - 1] + g)
                out_v.append((1 - a) * values[k - 1] + a * values[k])
                out_i.append(True)
        out_f.append(frames[k])
        out_v.append(values[k])
        out_i.append(False)
    return np.array(out_f), np.array(out_v), np.array(out_i)
