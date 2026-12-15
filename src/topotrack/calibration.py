"""Least-squares pitch calibration for a fixed camera.

The camera is solved from two kinds of observations:

* point observations: a pixel and the pitch keypoint it shows,
* line observations: pixels that lie on a known line marking (segment or arc).

Intrinsics, lens distortion and pose are adjusted together with a
Levenberg-Marquardt style solver. The parameter covariance is taken from the
Jacobian at the solution and scaled by the a posteriori variance factor.

The initial pose comes from a search over the focal length: for each candidate the
pixels are turned into rays, a planar pose is solved from the rays, and the best
candidate after a short refinement is kept. This works the same way for every camera
model.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

from topotrack import __version__
from topotrack.camera import Camera, make_camera
from topotrack.pitch import Pitch

# Distortion presets: which intrinsics are free for each model.
DISTORTION_LEVELS = ("none", "radial1", "radial2", "full")
_FREE_DISTORTION = {
    "pinhole": {
        "none": (),
        "radial1": ("k1",),
        "radial2": ("k1", "k2"),
        "full": ("k1", "k2", "p1", "p2", "k3"),
    },
    "fisheye": {
        "none": (),
        "radial1": ("k1",),
        "radial2": ("k1", "k2"),
        "full": ("k1", "k2", "k3", "k4"),
    },
    # A cylindrical panorama has no lens distortion terms; the aspect ratio absorbs
    # the vertical scaling of the stitching.
    "panorama": {
        "none": (),
        "radial1": ("aspect",),
        "radial2": ("aspect",),
        "full": ("aspect",),
    },
}


@dataclass
class PointObs:
    """A pixel that shows a known pitch point (meters, on the ground unless z given)."""

    uv: tuple[float, float]
    xyz: tuple[float, float, float]
    name: str = ""


@dataclass
class LineObs:
    """Pixels that lie on one pitch line marking."""

    element: str
    uv: np.ndarray  # (N, 2)


@dataclass
class CalibrationResult:
    camera: Camera
    pitch: Pitch
    method: str
    rms_px: float
    point_rms_px: float | None
    line_rms_px: float | None
    n_points: int
    n_line_pixels: int
    free_params: list[str]
    covariance: np.ndarray
    sigma0: float
    check_rmse_m: float | None = None
    check_rmse_px: float | None = None
    check_errors_m: dict[str, float] = field(default_factory=dict)
    point_residuals_px: dict[str, float] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def param_std(self) -> dict[str, float]:
        d = np.sqrt(np.clip(np.diag(self.covariance), 0, None))
        return dict(zip(self.free_params, d.tolist()))

    def to_dict(self) -> dict:
        return {
            "topotrack_version": __version__,
            "camera": self.camera.to_dict(),
            "pitch": self.pitch.to_dict(),
            "method": self.method,
            "quality": {
                "rms_px": self.rms_px,
                "point_rms_px": self.point_rms_px,
                "line_rms_px": self.line_rms_px,
                "n_points": self.n_points,
                "n_line_pixels": self.n_line_pixels,
                "check_rmse_m": self.check_rmse_m,
                "check_rmse_px": self.check_rmse_px,
                "check_errors_m": self.check_errors_m,
                "point_residuals_px": self.point_residuals_px,
            },
            "adjustment": {
                "free_params": self.free_params,
                "sigma0": self.sigma0,
                "covariance": self.covariance.tolist(),
            },
            "notes": self.notes,
        }

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")


def load_calibration(path: str | Path) -> tuple[Camera, Pitch, dict]:
    """Read ``calibration.json``; returns the camera, the pitch and the raw dict."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    return Camera.from_dict(d["camera"]), Pitch.from_dict(d["pitch"]), d


# --------------------------------------------------------------------------- helpers
def _free_names(camera: Camera, distortion: str, free_principal_point: bool) -> list[str]:
    if distortion not in DISTORTION_LEVELS:
        raise ValueError(f"distortion must be one of {DISTORTION_LEVELS}")
    names = ["f"]
    names += list(_FREE_DISTORTION[camera.model][distortion])
    if free_principal_point:
        # In a cylindrical panorama cx is the same as a rotation about the vertical
        # axis, so only cy can be freed.
        names += ["cy"] if camera.model == "panorama" else ["cx", "cy"]
    names += ["rx", "ry", "rz", "tx", "ty", "tz"]
    return names


class _Problem:
    def __init__(
        self,
        camera: Camera,
        pitch: Pitch,
        points: list[PointObs],
        lines: list[LineObs],
        free: list[str],
        sigma_point_px: float = 1.0,
        sigma_line_px: float = 1.0,
    ) -> None:
        self.camera = camera.copy()
        self.pitch = pitch
        self.free = free
        all_names = camera.param_names
        self.idx = np.array([all_names.index(n) for n in free])
        self.base = camera.get_params()
        self.p_uv = np.array([p.uv for p in points], dtype=np.float64).reshape(-1, 2)
        self.p_xyz = np.array([p.xyz for p in points], dtype=np.float64).reshape(-1, 3)
        self.lines = [(pitch.elements[ln.element], np.asarray(ln.uv, float)) for ln in lines]
        self.l_uv = np.concatenate([u for _, u in self.lines]) if self.lines else np.zeros((0, 2))
        self.sp = sigma_point_px
        self.sl = sigma_line_px

    def x0(self) -> np.ndarray:
        return self.base[self.idx].copy()

    def camera_at(self, x: np.ndarray) -> Camera:
        p = self.base.copy()
        p[self.idx] = x
        cam = self.camera.copy()
        cam.set_params(p)
        return cam

    def residuals(self, x: np.ndarray, split: bool = False):
        cam = self.camera_at(x)
        big = 1e3
        rp = np.zeros((0, 2))
        if len(self.p_uv):
            uv, valid = cam.project(self.p_xyz)
            rp = np.where(valid[:, None], (uv - self.p_uv) / self.sp, big)
        rl = np.zeros(0)
        if self.lines:
            out = []
            for element, uv_obs in self.lines:
                xy, ok = cam.pixel_to_pitch(uv_obs)
                xy = np.where(ok[:, None], xy, 0.0)
                foot = element.closest(xy)
                tan = element.tangent(foot)
                ends = np.concatenate([foot, foot - 0.05 * tan, foot + 0.05 * tan])
                uv, valid = cam.project(ends)
                n = len(foot)
                uv0, uva, uvb = uv[:n], uv[n : 2 * n], uv[2 * n :]
                good = ok & valid[:n] & valid[n : 2 * n] & valid[2 * n :]
                # Signed distance from the observed pixel to the projected marking,
                # measured across the marking's image direction.
                t_img = uvb - uva
                t_img /= np.maximum(np.linalg.norm(t_img, axis=1, keepdims=True), 1e-12)
                d = uv_obs - uv0
                normal = d[:, 0] * t_img[:, 1] - d[:, 1] * t_img[:, 0]
                out.append(np.where(good, normal / self.sl, big))
            rl = np.concatenate(out)
        if split:
            return rp, rl
        return np.concatenate([rp.ravel(), rl.ravel()])


def _solve(problem: _Problem, x0: np.ndarray, loss: str = "linear", max_nfev: int = 400):
    return least_squares(
        problem.residuals,
        x0,
        method="trf",
        loss=loss,
        f_scale=3.0,
        x_scale="jac",
        max_nfev=max_nfev,
    )


def _covariance(res, n_obs: int) -> tuple[np.ndarray, float]:
    J = res.jac
    dof = max(1, n_obs - J.shape[1])
    sigma0 = float(np.sqrt(np.sum(res.fun**2) / dof))
    try:
        cov = np.linalg.pinv(J.T @ J) * sigma0**2
    except np.linalg.LinAlgError:
        cov = np.full((J.shape[1], J.shape[1]), np.nan)
    return cov, sigma0


def planar_pose_from_rays(rays: np.ndarray, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Pose of a camera from viewing rays to known ground points (at least 4)."""
    if len(rays) < 4 or np.any(rays[:, 2] <= 1e-3):
        return None
    norm = rays[:, :2] / rays[:, 2:3]
    obj = np.column_stack([xy, np.zeros(len(xy))]).astype(np.float64)
    norm = norm.astype(np.float64)
    for flag in (cv2.SOLVEPNP_IPPE, cv2.SOLVEPNP_SQPNP, cv2.SOLVEPNP_ITERATIVE):
        try:
            ok, rvec, tvec = cv2.solvePnP(obj, norm, np.eye(3), None, flags=flag)
        except cv2.error:
            continue
        if ok and np.all(np.isfinite(rvec)) and np.all(np.isfinite(tvec)):
            return rvec.ravel(), tvec.ravel()
    return None


def focal_candidates(model: str, image_size: tuple[int, int], n: int = 24) -> np.ndarray:
    """Focal lengths (pixels) spanning the plausible horizontal fields of view."""
    w = image_size[0]
    if model == "pinhole":
        fov = np.deg2rad(np.linspace(15, 130, n))
        return w / (2 * np.tan(fov / 2))
    # Fisheye (equidistant) and panorama: pixels per radian.
    fov = np.deg2rad(np.linspace(40, 230, n))
    return w / fov


def initial_camera(
    model: str,
    image_size: tuple[int, int],
    pitch: Pitch,
    points: list[PointObs],
    intrinsics: dict | None = None,
) -> Camera:
    """Initial camera from four or more ground point observations."""
    ground = [p for p in points if abs(p.xyz[2]) < 1e-9]
    if len(ground) < 4:
        raise ValueError("At least 4 ground points are needed to start the calibration")
    spread = np.array([p.xyz[:2] for p in ground])
    if np.linalg.svd(spread - spread.mean(axis=0), compute_uv=False)[-1] < 1.0:
        raise ValueError("The marked ground points lie on one line; mark points off that line too")
    best, best_cost = None, np.inf
    fixed_f = intrinsics.get("f") if intrinsics else None
    candidates = [fixed_f] if fixed_f else focal_candidates(model, image_size)
    uv = np.array([p.uv for p in ground])
    xy = np.array([p.xyz[:2] for p in ground])
    for f in candidates:
        cam = make_camera(model, image_size, **(intrinsics or {}))
        cam["f"] = f
        pose = planar_pose_from_rays(cam._unproject(uv), xy)
        if pose is None:
            continue
        cam.rvec, cam.tvec = pose
        problem = _Problem(cam, pitch, ground, [], ["f", "rx", "ry", "rz", "tx", "ty", "tz"])
        try:
            res = _solve(problem, problem.x0(), max_nfev=60)
        except ValueError:
            continue
        cost = float(np.sum(res.fun**2))
        cand = problem.camera_at(res.x)
        if cost < best_cost and cand["f"] > 0 and cand.center[2] > 0:
            best, best_cost = cand, cost
    if best is None:
        raise RuntimeError("Could not find an initial camera pose from the given points")
    return best


def calibrate(
    model: str,
    image_size: tuple[int, int],
    points: list[PointObs],
    lines: list[LineObs] | None = None,
    pitch: Pitch | None = None,
    distortion: str = "auto",
    free_principal_point: bool = False,
    check_points: list[PointObs] | None = None,
    initial: Camera | None = None,
    intrinsics: dict | None = None,
    robust: bool = False,
    method: str = "manual",
) -> CalibrationResult:
    """Calibrate a fixed camera from point and line observations.

    ``distortion="auto"`` frees more lens terms when more observations are available.
    ``check_points`` are not used in the adjustment; their errors are reported in
    meters on the pitch and in pixels.
    """
    pitch = pitch or Pitch()
    lines = lines or []
    n_line = int(sum(len(ln.uv) for ln in lines))
    cam = (
        initial.copy()
        if initial is not None
        else initial_camera(model, image_size, pitch, points, intrinsics)
    )
    if distortion == "auto":
        if n_line >= 200 or len(points) >= 20:
            distortion = "radial2"
        elif len(points) >= 8 or n_line >= 50:
            distortion = "radial1"
        else:
            distortion = "none"
    notes = [f"distortion={distortion}"]

    # Stage 1: pose and focal length; stage 2: everything that is free.
    stage1 = _free_names(cam, "none", False)
    final = _free_names(cam, distortion, free_principal_point)
    loss = "soft_l1" if robust else "linear"
    for names in (stage1, final):
        problem = _Problem(cam, pitch, points, lines, names)
        res = _solve(problem, problem.x0(), loss=loss)
        cam = problem.camera_at(res.x)

    # Final pass without the robust loss for an unbiased covariance (drop gross outliers).
    if robust and lines:
        problem = _Problem(cam, pitch, points, lines, final)
        _, rl = problem.residuals(problem.x0(), split=True)
        keep_lines = []
        start = 0
        for ln in lines:
            r = np.abs(rl[start : start + len(ln.uv)]) * problem.sl  # pixels
            start += len(ln.uv)
            sel = r < 3.0 * max(1.0, float(np.median(r)) * 1.4826)
            if sel.sum() >= 5:
                keep_lines.append(LineObs(ln.element, ln.uv[sel]))
        lines = keep_lines
        n_line = int(sum(len(ln.uv) for ln in lines))
    problem = _Problem(cam, pitch, points, lines, final)
    res = _solve(problem, problem.x0())
    cam = problem.camera_at(res.x)
    n_obs = 2 * len(points) + n_line
    cov, sigma0 = _covariance(res, n_obs)

    rp, rl = problem.residuals(res.x, split=True)
    rp_px = np.linalg.norm(rp * problem.sp, axis=1) if len(rp) else np.zeros(0)
    rl_px = np.abs(rl * problem.sl) if len(rl) else np.zeros(0)
    all_px = np.concatenate([rp_px, rl_px])
    result = CalibrationResult(
        camera=cam,
        pitch=pitch,
        method=method,
        rms_px=float(np.sqrt(np.mean(all_px**2))) if len(all_px) else float("nan"),
        point_rms_px=float(np.sqrt(np.mean(rp_px**2))) if len(rp_px) else None,
        line_rms_px=float(np.sqrt(np.mean(rl_px**2))) if len(rl_px) else None,
        n_points=len(points),
        n_line_pixels=n_line,
        free_params=final,
        covariance=cov,
        sigma0=sigma0,
        point_residuals_px={
            (p.name or f"p{i}"): float(r) for i, (p, r) in enumerate(zip(points, rp_px))
        },
        notes=notes,
    )
    if check_points:
        evaluate_check_points(result, check_points)
    if n_obs <= len(final):
        result.notes.append("Too few observations for a redundant solution; add more points.")
    return result


def evaluate_check_points(result: CalibrationResult, check_points: list[PointObs]) -> None:
    """Fill the check point errors of ``result`` (meters on the pitch and pixels)."""
    cam = result.camera
    uv = np.array([p.uv for p in check_points], dtype=np.float64)
    xyz = np.array([p.xyz for p in check_points], dtype=np.float64)
    errs_m, errs_px = [], []
    for i, p in enumerate(check_points):
        proj, ok = cam.project(xyz[i : i + 1])
        if ok[0]:
            errs_px.append(float(np.linalg.norm(proj[0] - uv[i])))
        xy, valid = cam.pixel_to_pitch(uv[i : i + 1], height=xyz[i, 2])
        if valid[0]:
            e = float(np.linalg.norm(xy[0] - xyz[i, :2]))
            errs_m.append(e)
            result.check_errors_m[p.name or f"c{i}"] = e
    if errs_m:
        result.check_rmse_m = float(np.sqrt(np.mean(np.square(errs_m))))
    if errs_px:
        result.check_rmse_px = float(np.sqrt(np.mean(np.square(errs_px))))


def points_from_mapping(pixels: dict[str, list[float]], pitch: Pitch) -> list[PointObs]:
    """Turn ``{"keypoint_name": [u, v]}`` or ``{"x,y": [u, v]}`` into observations."""
    out = []
    for name, uv in pixels.items():
        if uv is None or len(uv) != 2 or uv[0] is None or uv[1] is None:
            continue  # unfilled entry from a template
        if name in pitch.keypoints:
            x, y = pitch.keypoints[name]
            xyz = (x, y, 0.0)
        else:
            try:
                parts = [float(t) for t in name.split(",")]
            except ValueError:
                raise ValueError(
                    f"Unknown keypoint {name!r}. Use a name from `topotrack keypoints` "
                    "or pitch coordinates as 'x,y' or 'x,y,z' in meters."
                ) from None
            if len(parts) == 2:
                parts.append(0.0)
            if len(parts) != 3:
                raise ValueError(f"Bad pitch coordinate {name!r}")
            xyz = tuple(parts)
        out.append(PointObs((float(uv[0]), float(uv[1])), xyz, name))
    return out
