"""Automatic pitch calibration from the line markings of a fixed camera.

The steps are:

1. A background image is built as the per-pixel median of many frames, which
   removes moving players and the ball.
2. White line pixels on the grass are found with a morphological top-hat filter.
3. A global search (differential evolution) over the camera position, the viewing
   direction, roll and focal length minimizes a two-way truncated chamfer distance
   between the projected pitch lines and the detected line pixels.
4. Line pixels are assigned to the nearest projected marking and the camera,
   including lens distortion, is refined by least squares with a robust loss.

The search assumes the camera stands beside the pitch on the near touchline side
(``placement="side"``, the usual setup) or behind the left goal
(``placement="end"``). This fixes the 180 degree symmetry of the pitch: with a side
camera, +x points to the right of the image.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import differential_evolution
from scipy.spatial import cKDTree

from topotrack.calibration import CalibrationResult, LineObs, PointObs, calibrate
from topotrack.camera import Camera, look_at, make_camera
from topotrack.pitch import Pitch


class AutoCalibrationError(RuntimeError):
    """Raised when the automatic calibration cannot be trusted."""


# --------------------------------------------------------------------------- images
def median_background(frames: Iterable[np.ndarray]) -> np.ndarray:
    """Per-pixel median of a sequence of frames (uint8 BGR)."""
    frames = list(frames)
    if not frames:
        raise ValueError("No frames given")
    stack = np.stack(frames)
    out = np.empty(stack.shape[1:], np.uint8)
    rows = max(1, 2_000_000 // max(1, stack[0, 0].size * len(stack)))
    for r0 in range(0, stack.shape[1], rows):  # row blocks keep the float copy small
        out[r0 : r0 + rows] = np.median(stack[:, r0 : r0 + rows], axis=0)
    return out


def grass_mask(image: np.ndarray) -> np.ndarray:
    """Binary mask of the playing surface (largest green region, holes filled)."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, (25, 35, 30), (95, 255, 255))
    k = max(5, (image.shape[1] // 120) | 1)
    closed = cv2.morphologyEx(
        green, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    )
    n, labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    if n <= 1:
        return np.zeros(image.shape[:2], np.uint8)
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    mask = (labels == largest).astype(np.uint8) * 255
    # Fill holes (players, line markings) by drawing the outer contour filled.
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
    return filled


def line_mask(image: np.ndarray, grass: np.ndarray | None = None) -> np.ndarray:
    """Binary mask of bright, thin, low-saturation markings on the grass."""
    if grass is None:
        grass = grass_mask(image)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    light = lab[:, :, 0]
    k = max(7, (image.shape[1] // 100) | 1)
    tophat = cv2.morphologyEx(
        light, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    )
    sat = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 1]
    inside = tophat[grass > 0]
    if inside.size == 0:
        return np.zeros(image.shape[:2], np.uint8)
    thr = max(18.0, float(np.percentile(inside, 97)))
    mask = ((tophat >= thr) & (sat < 110)).astype(np.uint8) * 255
    grow = cv2.dilate(grass, np.ones((k, k), np.uint8))
    mask &= grow
    # Remove tiny specks.
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    min_area = max(4, (image.shape[1] // 400) ** 2)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    return (keep[labels]).astype(np.uint8) * 255


def centerline_pixels(mask: np.ndarray) -> np.ndarray:
    """Pixels on the ridge of the distance transform of a line mask, as (N, 2) u, v."""
    dt = cv2.distanceTransform((mask > 0).astype(np.uint8), cv2.DIST_L2, 5)
    pad = np.pad(dt, 1)
    c = pad[1:-1, 1:-1]
    h, w = dt.shape

    def ridge(a, b):
        # Local maximum across this direction, but not along a plateau.
        return (c >= a) & (c >= b) & ((c > a) | (c > b))

    ridge_any = (
        ridge(pad[1:-1, :-2], pad[1:-1, 2:])
        | ridge(pad[:-2, 1:-1], pad[2:, 1:-1])
        | ridge(pad[:-2, :-2], pad[2:, 2:])
        | ridge(pad[:-2, 2:], pad[2:, :-2])
    )
    ys, xs = np.nonzero((c > 0) & ridge_any)
    return np.column_stack([xs, ys]).astype(np.float64)


# --------------------------------------------------------------------------- search
@dataclass
class _SearchSpace:
    names: tuple[str, ...]
    bounds: list[tuple[float, float]]


def _search_space(model: str, image_size: tuple[int, int], pitch: Pitch, placement: str):
    hl, hw = pitch.half_length, pitch.half_width
    w = image_size[0]
    if model == "pinhole":
        f_lo, f_hi = w / (2 * np.tan(np.deg2rad(130) / 2)), w / (2 * np.tan(np.deg2rad(15) / 2))
    else:
        f_lo, f_hi = w / np.deg2rad(230), w / np.deg2rad(40)
    if placement == "side":
        pos = [(-hl, hl), (-hw - 90.0, -hw - 0.5), (1.5, 60.0)]
        target = [(-hl * 0.9, hl * 0.9), (-hw * 0.9, hw * 0.9)]
    elif placement == "end":
        pos = [(-hl - 90.0, -hl - 0.5), (-hw, hw), (1.5, 60.0)]
        target = [(-hl * 0.9, hl * 0.9), (-hw * 0.9, hw * 0.9)]
    else:
        raise ValueError("placement must be 'side' or 'end'")
    names = ["X", "Y", "Z", "TX", "TY", "roll", "logf"]
    bounds = [*pos, *target, (-0.15, 0.15), (np.log(f_lo), np.log(f_hi))]
    # The first radial term is part of the search: strong barrel distortion would
    # otherwise pull the search to a distant camera with a long focal length.
    if model == "pinhole":
        names.append("k1")
        bounds.append((-0.4, 0.15))
    elif model == "fisheye":
        names.append("k1")
        bounds.append((-0.12, 0.12))
    return _SearchSpace(tuple(names), bounds)


def _camera_from_vector(
    model: str, image_size, v: np.ndarray, base: Camera | None = None
) -> Camera:
    cam = base.copy() if base is not None else make_camera(model, image_size)
    cam["f"] = float(np.exp(v[6]))
    if len(v) > 7:
        cam["k1"] = float(v[7])
    return look_at(cam, v[:3], [v[3], v[4], 0.0], roll=float(v[5]))


class _ChamferCost:
    """Two-way truncated chamfer distance at a reduced resolution."""

    def __init__(self, mask: np.ndarray, pitch: Pitch, model: str, image_size, trunc: float = 12.0):
        h, w = mask.shape
        self.scale = min(1.0, 640.0 / w)
        sw, sh = max(1, round(w * self.scale)), max(1, round(h * self.scale))
        small = cv2.resize(mask, (sw, sh), interpolation=cv2.INTER_AREA) > 0
        self.small_size = (sw, sh)
        self.dt = cv2.distanceTransform((~small).astype(np.uint8), cv2.DIST_L2, 3)
        ys, xs = np.nonzero(small)
        idx = np.random.default_rng(0).permutation(len(xs))[:3000]
        self.line_px = np.column_stack([xs[idx], ys[idx]]).astype(np.int32)
        self.pts, self.elem = pitch.sample(0.5)
        self.model = model
        self.image_size = image_size
        self.trunc = trunc
        self.n_elems = len(pitch.elements)

    def project_small(self, cam: Camera):
        uv, valid = cam.project(self.pts)
        uv = uv * self.scale
        sw, sh = self.small_size
        inside = (
            valid & (uv[:, 0] >= 0) & (uv[:, 0] < sw - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < sh - 1)
        )
        return uv, valid, inside

    def __call__(self, cam: Camera) -> float:
        uv, valid, inside = self.project_small(cam)
        frac = inside.mean()
        if frac < 0.15 or len(self.line_px) == 0:
            return 3.0 * self.trunc
        q = uv[inside].astype(np.int32)
        fwd = np.minimum(self.dt[q[:, 1], q[:, 0]], self.trunc).mean()
        # Reverse: distance from detected pixels to the rendered model.
        sw, sh = self.small_size
        canvas = np.full((sh, sw), 255, np.uint8)
        ok = valid & (np.abs(uv[:, 0]) < 4 * sw) & (np.abs(uv[:, 1]) < 4 * sh)
        for e in range(self.n_elems):
            sel = ok & (self.elem == e)
            if sel.sum() >= 2:
                pts = np.round(uv[sel]).astype(np.int32)
                # Break the polyline where consecutive samples were invalid.
                cv2.polylines(canvas, [pts.reshape(-1, 1, 2)], False, 0, 1)
        dtm = cv2.distanceTransform(canvas, cv2.DIST_L2, 3)
        rev = np.minimum(dtm[self.line_px[:, 1], self.line_px[:, 0]], self.trunc).mean()
        return float(fwd + rev)


def search_camera(
    mask: np.ndarray,
    model: str,
    pitch: Pitch,
    placement: str = "side",
    maxiter: int = 150,
    popsize: int = 18,
    seed: int = 0,
    base: Camera | None = None,
) -> tuple[Camera, float]:
    """Global search for a coarse camera from a line mask."""
    image_size = (mask.shape[1], mask.shape[0])
    space = _search_space(model, image_size, pitch, placement)
    cost = _ChamferCost(mask, pitch, model, image_size)

    def objective(v):
        return cost(_camera_from_vector(model, image_size, v, base))

    res = differential_evolution(
        objective,
        space.bounds,
        maxiter=maxiter,
        popsize=popsize,
        seed=seed,
        tol=1e-6,
        mutation=(0.5, 1.0),
        recombination=0.8,
        polish=False,
        init="sobol",
    )
    return _camera_from_vector(model, image_size, res.x, base), float(res.fun)


# --------------------------------------------------------------------------- refinement
def associate_lines(
    cam: Camera, line_pixels: np.ndarray, pitch: Pitch, max_dist: float, min_pixels: int = 12
) -> list[LineObs]:
    """Assign line pixels to the nearest projected pitch marking."""
    pts, elem = pitch.sample(0.2)
    uv, valid = cam.project(pts)
    w, h = cam.image_size
    inside = valid & (uv[:, 0] > -50) & (uv[:, 0] < w + 50) & (uv[:, 1] > -50) & (uv[:, 1] < h + 50)
    if inside.sum() < 10 or len(line_pixels) == 0:
        return []
    tree = cKDTree(uv[inside])
    d, i = tree.query(line_pixels, distance_upper_bound=max_dist)
    hit = np.isfinite(d)
    owner = elem[inside][i[hit]]
    px = line_pixels[hit]
    names = list(pitch.elements)
    out = []
    for e in np.unique(owner):
        sel = px[owner == e]
        if len(sel) >= min_pixels:
            out.append(LineObs(names[e], sel.astype(np.float64)))
    return out


def line_support(cam: Camera, mask: np.ndarray, pitch: Pitch, tol_px: float = 4.0) -> float:
    """Fraction of the visible projected markings that lie on detected line pixels."""
    h, w = mask.shape
    dt = cv2.distanceTransform((mask == 0).astype(np.uint8), cv2.DIST_L2, 3)
    pts, _ = pitch.sample(0.5)
    uv, valid = cam.project(pts)
    inside = valid & (uv[:, 0] >= 0) & (uv[:, 0] < w - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < h - 1)
    if not inside.any():
        return 0.0
    q = uv[inside].astype(int)
    return float(np.mean(dt[q[:, 1], q[:, 0]] <= tol_px))


def refine_with_lines(
    cam: Camera,
    mask: np.ndarray,
    pitch: Pitch,
    points: list[PointObs] | None = None,
    check_points: list[PointObs] | None = None,
    distortion: str = "auto",
    free_principal_point: bool = False,
    max_pixels: int = 8000,
    method: str = "auto",
) -> CalibrationResult:
    """Refine a camera against detected line pixels, with shrinking association gates."""
    px = centerline_pixels(mask)
    if len(px) > max_pixels:
        px = px[np.random.default_rng(1).permutation(len(px))[:max_pixels]]
    gate0 = max(8.0, mask.shape[1] / 120.0)
    result = None
    for gate in (gate0 * 2.0, gate0, gate0 / 2.0, max(3.0, gate0 / 3.0)):
        lines = associate_lines(cam, px, pitch, gate)
        if not lines:
            break
        result = calibrate(
            cam.model,
            cam.image_size,
            points or [],
            lines,
            pitch=pitch,
            distortion=distortion,
            free_principal_point=free_principal_point,
            check_points=check_points,
            initial=cam,
            robust=True,
            method=method,
        )
        cam = result.camera
    if result is None:
        raise AutoCalibrationError("No line pixels could be matched to the pitch model")
    return result


def auto_calibrate(
    background: np.ndarray,
    model: str,
    pitch: Pitch | None = None,
    placement: str = "side",
    points: list[PointObs] | None = None,
    check_points: list[PointObs] | None = None,
    distortion: str = "auto",
    free_principal_point: bool = False,
    min_support: float = 0.4,
    max_line_rms_px: float | None = None,
    search_iterations: int = 150,
    seed: int = 0,
) -> CalibrationResult:
    """Calibrate from a background image; ``points`` (optional) replace the global search."""
    pitch = pitch or Pitch()
    grass = grass_mask(background)
    mask = line_mask(background, grass)
    if mask.sum() == 0:
        raise AutoCalibrationError("No pitch line markings were found in the image")
    h, w = mask.shape
    if points and len(points) >= 4:
        start = calibrate(model, (w, h), points, pitch=pitch, distortion="none").camera
        method = "points+lines"
    else:
        start, _ = search_camera(
            mask, model, pitch, placement, maxiter=search_iterations, seed=seed
        )
        method = "auto"
    result = refine_with_lines(
        start,
        mask,
        pitch,
        points=points,
        check_points=check_points,
        distortion=distortion,
        free_principal_point=free_principal_point,
        method=method,
    )
    support = line_support(result.camera, mask, pitch)
    result.notes.append(f"line_support={support:.3f}")
    limit = max_line_rms_px if max_line_rms_px is not None else max(2.5, w / 600.0)
    if support < min_support or (result.line_rms_px or np.inf) > limit:
        raise AutoCalibrationError(
            f"Automatic calibration is not reliable (line support {support:.2f}, line RMS "
            f"{result.line_rms_px or float('nan'):.2f} px). Mark at least 4 pitch points "
            "by hand and run again with --points."
        )
    return result
