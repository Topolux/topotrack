"""Synthetic pitch images and scenes for tests and demonstrations."""

from __future__ import annotations

import cv2
import numpy as np

from topotrack.camera import Camera
from topotrack.pitch import Pitch


def render_pitch(
    camera: Camera,
    pitch: Pitch | None = None,
    line_width_px: int = 3,
    noise: float = 6.0,
    stripes: bool = True,
    seed: int = 0,
) -> np.ndarray:
    """Render the pitch markings seen by ``camera`` on a striped grass background."""
    pitch = pitch or Pitch()
    rng = np.random.default_rng(seed)
    w, h = camera.image_size
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = (70, 70, 80)  # stands and sky, grey

    # Grass: everything on the ground within 6 m of the pitch.
    margin = 6.0
    grid = np.mgrid[0:h:2, 0:w:2].reshape(2, -1).T[:, ::-1].astype(np.float64)
    xy, ok = camera.pixel_to_pitch(grid)
    on_grass = ok & pitch.contains(np.nan_to_num(xy), margin=margin)
    grass = np.zeros((h // 2 + h % 2, w // 2 + w % 2), np.uint8)
    gi = (grid[on_grass] / 2).astype(int)
    grass[gi[:, 1], gi[:, 0]] = 1
    shade = np.zeros_like(grass, np.float32)
    if stripes:
        band = (np.floor((np.nan_to_num(xy[on_grass, 0]) + 60) / 5.25) % 2).astype(np.float32)
        shade[gi[:, 1], gi[:, 0]] = band
    grass = cv2.resize(grass, (w, h), interpolation=cv2.INTER_NEAREST)
    shade = cv2.resize(shade, (w, h), interpolation=cv2.INTER_NEAREST)
    base = np.array([40, 120, 50], np.float32)
    green = base + shade[..., None] * np.array([6, 18, 6], np.float32)
    img = np.where(grass[..., None] > 0, green, img).astype(np.float32)

    # Markings.
    pts, elem = pitch.sample(0.1)
    uv, valid = camera.project(pts)
    layer = np.zeros((h, w), np.uint8)
    for e in np.unique(elem):
        sel = valid & (elem == e)
        if sel.sum() >= 2:
            # Split into runs of consecutive valid samples.
            idx = np.nonzero(sel)[0]
            breaks = np.nonzero(np.diff(idx) > 1)[0] + 1
            for run in np.split(idx, breaks):
                if len(run) >= 2:
                    poly = np.round(uv[run] * 16).astype(np.int32).reshape(-1, 1, 2)
                    cv2.polylines(layer, [poly], False, 255, line_width_px, cv2.LINE_AA, shift=4)
    alpha = layer.astype(np.float32)[..., None] / 255.0
    img = img * (1 - alpha) + np.array([230, 235, 235], np.float32) * alpha
    img += rng.normal(0, noise, img.shape).astype(np.float32)
    return np.clip(img, 0, 255).astype(np.uint8)


def draw_players(
    image: np.ndarray,
    camera: Camera,
    positions: np.ndarray,
    colors: list[tuple[int, int, int]],
    height: float = 1.8,
    width: float = 0.6,
) -> list[tuple[float, float, float, float]]:
    """Draw simple player figures at pitch ``positions`` (N, 2); returns their boxes.

    Each figure has a shirt color from ``colors`` on the upper half and dark shorts and
    legs below, so color-based team assignment can be tested.
    """
    boxes = []
    order = np.argsort(-camera.to_camera(positions)[:, 2])  # far players first
    for i in order:
        x, y = positions[i]
        foot, ok1 = camera.project([[x, y, 0.0]])
        head, ok2 = camera.project([[x, y, height]])
        if not (ok1[0] and ok2[0]):
            boxes.append((np.nan,) * 4)
            continue
        side, _ = camera.project([[x + width / 2, y, height / 2]])
        center, _ = camera.project([[x, y, height / 2]])
        half_w = max(1.0, abs(side[0, 0] - center[0, 0]))
        x0, x1 = foot[0, 0] - half_w, foot[0, 0] + half_w
        y0, y1 = head[0, 1], foot[0, 1]
        mid = y0 + 0.5 * (y1 - y0)
        cv2.rectangle(image, (int(x0), int(y0)), (int(x1), int(mid)), colors[i], -1)
        cv2.rectangle(image, (int(x0), int(mid)), (int(x1), int(y1)), (30, 30, 30), -1)
        boxes.append((x0, y0, x1, y1))
    out = [None] * len(positions)
    for k, i in enumerate(order):
        out[i] = boxes[k]
    return out
