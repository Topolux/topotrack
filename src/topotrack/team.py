"""Team assignment from jersey colors, and roles (player, goalkeeper, referee).

For every person box a shirt color is measured on the torso, with grass pixels left
out, in the CIELAB color space. The two teams are the two main clusters of these
colors. Goalkeepers and referees wear other colors, so their colors lie far from both
cluster centers. Among those outliers, a track that spends most of its time inside a
penalty area is a goalkeeper; it belongs to the team that defends that goal, which is
the team whose players are on average closer to that goal. The other outliers are
referees.

Votes are collected per track over many frames, so a few bad crops do not decide.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .pitch import PENALTY_AREA_DEPTH, PENALTY_AREA_HALF_WIDTH, Pitch

ROLE_PLAYER = "player"
ROLE_GOALKEEPER = "goalkeeper"
ROLE_REFEREE = "referee"
ROLE_UNKNOWN = "unknown"


def torso_color(frame: np.ndarray, box: np.ndarray, min_pixels: int = 12) -> np.ndarray | None:
    """Median Lab color of the shirt area of a person box, or None if too small.

    The shirt area is the band from 15 % to 45 % of the box height and the middle half
    of its width. Green (grass) pixels are left out.
    """
    h_img, w_img = frame.shape[:2]
    x0, y0, x1, y1 = np.asarray(box, float)
    bw, bh = x1 - x0, y1 - y0
    if bw < 2 or bh < 4:
        return None
    cx0 = int(np.clip(x0 + 0.25 * bw, 0, w_img - 1))
    cx1 = int(np.clip(np.ceil(x1 - 0.25 * bw), cx0 + 1, w_img))
    cy0 = int(np.clip(y0 + 0.15 * bh, 0, h_img - 1))
    cy1 = int(np.clip(np.ceil(y0 + 0.45 * bh), cy0 + 1, h_img))
    crop = frame[cy0:cy1, cx0:cx1]
    if crop.size == 0:
        return None
    # Hue 36-85 is grass; yellow shirts (hue about 30) must stay in.
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    grass = (hsv[:, 0] >= 36) & (hsv[:, 0] <= 85) & (hsv[:, 1] >= 60) & (hsv[:, 2] >= 40)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    keep = lab[~grass]
    if len(keep) < min_pixels:
        return None
    return np.median(keep, axis=0)


def torso_colors(frame: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Torso colors for many boxes (N, 3); NaN rows where no color was measured."""
    out = np.full((len(boxes), 3), np.nan)
    for i, b in enumerate(boxes):
        c = torso_color(frame, b)
        if c is not None:
            out[i] = c
    return out


@dataclass
class TeamModel:
    centers: np.ndarray  # (2, 3) Lab
    spread: float  # typical distance of a team member to its center
    outlier_factor: float = 3.0

    def classify(self, colors: np.ndarray) -> np.ndarray:
        """Team 0 or 1 per color, -1 for outliers (other colors) and NaN rows."""
        colors = np.atleast_2d(colors)
        d = np.linalg.norm(colors[:, None, :] - self.centers[None], axis=2)
        team = np.argmin(np.nan_to_num(d, nan=np.inf), axis=1)
        dmin = np.min(np.nan_to_num(d, nan=np.inf), axis=1)
        team[(dmin > self.outlier_factor * self.spread) | ~np.isfinite(dmin)] = -1
        return team

    def to_dict(self) -> dict:
        return {"centers_lab": self.centers.tolist(), "spread": self.spread}


def fit_teams(colors: np.ndarray, seed: int = 0) -> TeamModel:
    """Fit the two team colors from many torso colors (N, 3).

    Uses k-means with k=3 first, so that the smallest cluster can absorb goalkeepers
    and referees; the two largest clusters are the teams. Falls back to k=2 with few
    samples.
    """
    colors = np.asarray(colors, float)
    colors = colors[np.isfinite(colors).all(axis=1)]
    if len(colors) < 4:
        raise ValueError("Need at least 4 torso colors to find the two teams")
    data = colors.astype(np.float32)
    k = 3 if len(colors) >= 30 else 2
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.1)
    cv2.setRNGSeed(seed)
    _, labels, centers = cv2.kmeans(data, k, None, criteria, 8, cv2.KMEANS_PP_CENTERS)
    labels = labels.ravel()
    counts = np.bincount(labels, minlength=k)
    teams = np.argsort(-counts)[:2]
    teams = teams[np.argsort(centers[teams, 0])]  # stable order: darker team first
    spreads = [np.median(np.linalg.norm(colors[labels == t] - centers[t], axis=1)) for t in teams]
    spread = max(float(np.mean(spreads)), 3.0)
    return TeamModel(centers[teams].astype(float), spread)


@dataclass
class TrackRole:
    track_id: int
    team: int  # 0, 1, or -1 when not part of a team (referee, unknown)
    role: str
    team_fraction: float  # share of the votes for the chosen label


def in_penalty_area(xy: np.ndarray, pitch: Pitch) -> np.ndarray:
    """Which penalty area each point is in: -1 left, +1 right, 0 none."""
    xy = np.atleast_2d(xy)
    hx = pitch.length / 2
    inside_y = np.abs(xy[:, 1]) <= PENALTY_AREA_HALF_WIDTH + 1.0
    left = inside_y & (xy[:, 0] <= -hx + PENALTY_AREA_DEPTH + 1.0) & (xy[:, 0] >= -hx - 3.0)
    right = inside_y & (xy[:, 0] >= hx - PENALTY_AREA_DEPTH - 1.0) & (xy[:, 0] <= hx + 3.0)
    return np.where(left, -1, np.where(right, 1, 0))


def assign_roles(
    track_ids: np.ndarray,
    teams: np.ndarray,
    positions: np.ndarray,
    pitch: Pitch,
    min_votes: int = 3,
) -> dict[int, TrackRole]:
    """Decide team and role per track from per-detection team votes and positions.

    ``track_ids`` (N,), ``teams`` (N,) with 0/1/-1 votes (-2 for no measurement), and
    ``positions`` (N, 2) pitch positions of the same detections.
    """
    track_ids = np.asarray(track_ids)
    teams = np.asarray(teams)
    positions = np.atleast_2d(np.asarray(positions, float))
    result: dict[int, TrackRole] = {}
    mean_x = {}
    for team in (0, 1):
        sel = teams == team
        mean_x[team] = float(np.nanmean(positions[sel, 0])) if sel.any() else np.nan
    outliers = []
    for tid in np.unique(track_ids):
        sel = track_ids == tid
        votes = teams[sel]
        votes = votes[votes >= -1]
        if len(votes) < min_votes:
            result[int(tid)] = TrackRole(int(tid), -1, ROLE_UNKNOWN, 0.0)
            continue
        counts = {v: int(np.sum(votes == v)) for v in (-1, 0, 1)}
        best = max(counts, key=counts.get)
        frac = counts[best] / len(votes)
        if best == -1:
            outliers.append(int(tid))
            result[int(tid)] = TrackRole(int(tid), -1, ROLE_REFEREE, frac)
        else:
            result[int(tid)] = TrackRole(int(tid), int(best), ROLE_PLAYER, frac)

    for tid in outliers:
        sel = track_ids == tid
        areas = in_penalty_area(positions[sel], pitch)
        valid = np.isfinite(positions[sel]).all(axis=1)
        if not valid.any():
            continue
        for side in (-1, 1):
            share = float(np.mean(areas[valid] == side))
            if share >= 0.6:
                team = _defending_team(side, mean_x)
                result[tid] = TrackRole(tid, team, ROLE_GOALKEEPER, result[tid].team_fraction)
    return result


def _defending_team(side: int, mean_x: dict[int, float]) -> int:
    """The team whose players stand closer, on average, to the goal on ``side``."""
    a, b = mean_x.get(0, np.nan), mean_x.get(1, np.nan)
    if not (np.isfinite(a) and np.isfinite(b)):
        return -1
    if side < 0:
        return 0 if a < b else 1
    return 0 if a > b else 1
