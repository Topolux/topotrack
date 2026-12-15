"""Camera models for a fixed camera looking at a football pitch.

Three projection models are supported:

* ``pinhole``: perspective projection with Brown-Conrady lens distortion
  (radial k1, k2, k3 and tangential p1, p2).
* ``fisheye``: Kannala-Brandt equidistant model with four radial terms
  (Kannala and Brandt, IEEE TPAMI 28(8), 2006).
* ``panorama``: cylindrical projection, as produced by stitching several cameras that
  rotate about a vertical axis. The horizontal pixel coordinate is proportional to the
  azimuth and the vertical one to the tangent of the elevation.

All models use the OpenCV camera frame (x right, y down, z forward). The pose maps
pitch coordinates to the camera frame: ``X_cam = R @ X_pitch + t`` where ``R`` is
given as a Rodrigues rotation vector.
"""

from __future__ import annotations

from typing import ClassVar

import cv2
import numpy as np


def rodrigues(rvec: np.ndarray) -> np.ndarray:
    return cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3, 1))[0]


class Camera:
    """Base class. Subclasses define the intrinsic parameters and the projection."""

    model: ClassVar[str] = ""
    intrinsic_names: ClassVar[tuple[str, ...]] = ()

    def __init__(
        self,
        image_size: tuple[int, int],
        intrinsics: np.ndarray | dict | None = None,
        rvec: np.ndarray | None = None,
        tvec: np.ndarray | None = None,
    ) -> None:
        self.image_size = (int(image_size[0]), int(image_size[1]))
        values = self.default_intrinsics()
        if isinstance(intrinsics, dict):
            for k, v in intrinsics.items():
                values[self.intrinsic_names.index(k)] = float(v)
        elif intrinsics is not None:
            values = np.asarray(intrinsics, dtype=np.float64).copy()
        self.intrinsics = np.asarray(values, dtype=np.float64)
        self.rvec = np.zeros(3) if rvec is None else np.asarray(rvec, dtype=np.float64).ravel()
        self.tvec = np.zeros(3) if tvec is None else np.asarray(tvec, dtype=np.float64).ravel()

    # ------------------------------------------------------------------ parameters
    def default_intrinsics(self) -> np.ndarray:
        raise NotImplementedError

    @property
    def param_names(self) -> tuple[str, ...]:
        return (*self.intrinsic_names, "rx", "ry", "rz", "tx", "ty", "tz")

    def get_params(self) -> np.ndarray:
        return np.concatenate([self.intrinsics, self.rvec, self.tvec])

    def set_params(self, p: np.ndarray) -> None:
        n = len(self.intrinsic_names)
        p = np.asarray(p, dtype=np.float64)
        self.intrinsics = p[:n].copy()
        self.rvec = p[n : n + 3].copy()
        self.tvec = p[n + 3 : n + 6].copy()

    def copy(self) -> Camera:
        return type(self)(
            self.image_size, self.intrinsics.copy(), self.rvec.copy(), self.tvec.copy()
        )

    def __getitem__(self, name: str) -> float:
        return float(self.intrinsics[self.intrinsic_names.index(name)])

    def __setitem__(self, name: str, value: float) -> None:
        self.intrinsics[self.intrinsic_names.index(name)] = float(value)

    @property
    def rotation(self) -> np.ndarray:
        return rodrigues(self.rvec)

    @property
    def center(self) -> np.ndarray:
        """Camera center in pitch coordinates."""
        return -self.rotation.T @ self.tvec

    # ------------------------------------------------------------------ projection
    def _project_cam(self, xc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Camera-frame points (N, 3) to pixels (N, 2) and a validity mask."""
        raise NotImplementedError

    def _unproject(self, uv: np.ndarray) -> np.ndarray:
        """Pixels (N, 2) to unit rays (N, 3) in the camera frame."""
        raise NotImplementedError

    def to_camera(self, xyz: np.ndarray) -> np.ndarray:
        xyz = np.atleast_2d(np.asarray(xyz, dtype=np.float64))
        if xyz.shape[1] == 2:
            xyz = np.column_stack([xyz, np.zeros(len(xyz))])
        return xyz @ self.rotation.T + self.tvec

    def project(self, xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Project pitch points (N, 2) on the ground or (N, 3) to pixels.

        Returns ``(uv, valid)``. Points behind the camera or outside the valid range of
        the lens model are marked invalid; their pixel values are not meaningful.
        """
        return self._project_cam(self.to_camera(xyz))

    def rays(self, uv: np.ndarray) -> np.ndarray:
        """Unit viewing rays in pitch coordinates for pixels (N, 2)."""
        uv = np.atleast_2d(np.asarray(uv, dtype=np.float64))
        return self._unproject(uv) @ self.rotation

    def pixel_to_pitch(self, uv: np.ndarray, height: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """Intersect pixel rays with the horizontal plane ``z = height``.

        Returns ``(xy, valid)``; ``valid`` is false where the ray does not reach the
        plane in front of the camera.
        """
        d = self.rays(uv)
        c = self.center
        with np.errstate(divide="ignore", invalid="ignore"):
            s = (height - c[2]) / d[:, 2]
        valid = np.isfinite(s) & (s > 0)
        s = np.where(valid, s, np.nan)
        xy = c[:2] + s[:, None] * d[:, :2]
        return xy, valid

    # ------------------------------------------------------------------ serialization
    def to_dict(self) -> dict:
        return {
            "model": self.model,
            "image_size": list(self.image_size),
            "intrinsics": {k: float(v) for k, v in zip(self.intrinsic_names, self.intrinsics)},
            "rvec": self.rvec.tolist(),
            "tvec": self.tvec.tolist(),
        }

    @staticmethod
    def from_dict(d: dict) -> Camera:
        cls = CAMERA_MODELS[d["model"]]
        return cls(
            tuple(d["image_size"]), d["intrinsics"], np.array(d["rvec"]), np.array(d["tvec"])
        )

    def __repr__(self) -> str:
        intr = ", ".join(f"{k}={v:.4g}" for k, v in zip(self.intrinsic_names, self.intrinsics))
        return f"{type(self).__name__}({self.image_size[0]}x{self.image_size[1]}, {intr})"


class PinholeCamera(Camera):
    model = "pinhole"
    intrinsic_names = ("f", "cx", "cy", "k1", "k2", "p1", "p2", "k3")

    def default_intrinsics(self) -> np.ndarray:
        w, h = self.image_size
        return np.array([float(w), w / 2.0, h / 2.0, 0, 0, 0, 0, 0], dtype=np.float64)

    @property
    def K(self) -> np.ndarray:
        f, cx, cy = self.intrinsics[:3]
        return np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])

    @property
    def dist(self) -> np.ndarray:
        k1, k2, p1, p2, k3 = self.intrinsics[3:]
        return np.array([k1, k2, p1, p2, k3])

    def _max_radius2(self) -> float:
        """Largest squared normalized radius where the distortion stays monotonic."""
        k1, k2, _, _, k3 = self.dist
        w, h = self.image_size
        f = self.intrinsics[0]
        r_img = 1.5 * np.hypot(w, h) / (2.0 * f)
        r2 = np.linspace(0, r_img**2, 400)[1:]
        # d/dr [r (1 + k1 r^2 + k2 r^4 + k3 r^6)] > 0
        deriv = 1 + 3 * k1 * r2 + 5 * k2 * r2**2 + 7 * k3 * r2**3
        bad = np.nonzero(deriv <= 0.05)[0]
        return float(r2[bad[0] - 1]) if len(bad) and bad[0] > 0 else float(r2[-1])

    def _project_cam(self, xc):
        f, cx, cy = self.intrinsics[:3]
        z = xc[:, 2]
        valid = z > 1e-6
        zs = np.where(valid, z, 1.0)
        x, y = xc[:, 0] / zs, xc[:, 1] / zs
        valid &= x * x + y * y <= self._max_radius2()
        xd, yd = self._distort_normalized(x, y)
        return np.column_stack([f * xd + cx, f * yd + cy]), valid

    def _distort_normalized(self, x, y):
        _, _, _, k1, k2, p1, p2, k3 = self.intrinsics
        r2 = x * x + y * y
        radial = 1 + k1 * r2 + k2 * r2**2 + k3 * r2**3
        xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
        return xd, yd

    def _unproject(self, uv):
        f, cx, cy, k1, k2, p1, p2, k3 = self.intrinsics
        xd, yd = (uv[:, 0] - cx) / f, (uv[:, 1] - cy) / f
        x, y = xd.copy(), yd.copy()
        for _ in range(50):  # Gauss-Newton on the distortion function
            r2 = x * x + y * y
            radial = 1 + k1 * r2 + k2 * r2**2 + k3 * r2**3
            dradial = k1 + 2 * k2 * r2 + 3 * k3 * r2**2  # d radial / d r2
            fx, fy = self._distort_normalized(x, y)
            ex, ey = fx - xd, fy - yd
            j11 = radial + 2 * x * x * dradial + 2 * p1 * y + 6 * p2 * x
            j12 = 2 * x * y * dradial + 2 * p1 * x + 2 * p2 * y
            j21 = 2 * x * y * dradial + 2 * p1 * x + 2 * p2 * y
            j22 = radial + 2 * y * y * dradial + 6 * p1 * y + 2 * p2 * x
            det = j11 * j22 - j12 * j21
            det = np.where(np.abs(det) > 1e-12, det, 1e-12)
            dx = (j22 * ex - j12 * ey) / det
            dy = (-j21 * ex + j11 * ey) / det
            x, y = x - dx, y - dy
            if max(np.max(np.abs(dx), initial=0.0), np.max(np.abs(dy), initial=0.0)) < 1e-13:
                break
        rays = np.column_stack([x, y, np.ones(len(x))])
        return rays / np.linalg.norm(rays, axis=1, keepdims=True)


class FisheyeCamera(Camera):
    model = "fisheye"
    intrinsic_names = ("f", "cx", "cy", "k1", "k2", "k3", "k4")
    max_theta = np.deg2rad(115.0)

    def default_intrinsics(self) -> np.ndarray:
        w, h = self.image_size
        # Equidistant lens covering about 180 degrees across the image width.
        return np.array([w / np.pi, w / 2.0, h / 2.0, 0, 0, 0, 0], dtype=np.float64)

    def _distort(self, theta):
        k1, k2, k3, k4 = self.intrinsics[3:]
        t2 = theta * theta
        return theta * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))

    def _project_cam(self, xc):
        f, cx, cy = self.intrinsics[:3]
        rho = np.hypot(xc[:, 0], xc[:, 1])
        theta = np.arctan2(rho, xc[:, 2])
        valid = theta <= self.max_theta
        theta_d = self._distort(theta)
        rs = np.where(rho > 1e-12, rho, 1.0)
        cphi = np.where(rho > 1e-12, xc[:, 0] / rs, 0.0)
        sphi = np.where(rho > 1e-12, xc[:, 1] / rs, 0.0)
        return np.column_stack([cx + f * theta_d * cphi, cy + f * theta_d * sphi]), valid

    def _unproject(self, uv):
        f, cx, cy = self.intrinsics[:3]
        dx, dy = (uv[:, 0] - cx) / f, (uv[:, 1] - cy) / f
        theta_d = np.hypot(dx, dy)
        theta = theta_d.copy()
        k1, k2, k3, k4 = self.intrinsics[3:]
        for _ in range(30):  # Newton iterations for theta_d = distort(theta)
            t2 = theta * theta
            g = self._distort(theta) - theta_d
            dg = 1 + t2 * (3 * k1 + t2 * (5 * k2 + t2 * (7 * k3 + t2 * 9 * k4)))
            step = g / np.where(np.abs(dg) > 1e-9, dg, 1e-9)
            theta = theta - step
            if np.max(np.abs(step), initial=0.0) < 1e-12:
                break
        td = np.where(theta_d > 1e-12, theta_d, 1.0)
        cphi = np.where(theta_d > 1e-12, dx / td, 0.0)
        sphi = np.where(theta_d > 1e-12, dy / td, 0.0)
        s = np.sin(theta)
        return np.column_stack([s * cphi, s * sphi, np.cos(theta)])


class PanoramaCamera(Camera):
    model = "panorama"
    intrinsic_names = ("f", "aspect", "cx", "cy")

    def default_intrinsics(self) -> np.ndarray:
        w, h = self.image_size
        # A stitched side-line panorama covers roughly 180 degrees.
        return np.array([w / np.pi, 1.0, w / 2.0, h / 2.0], dtype=np.float64)

    def _project_cam(self, xc):
        f, aspect, cx, cy = self.intrinsics
        rho = np.hypot(xc[:, 0], xc[:, 2])
        theta = np.arctan2(xc[:, 0], xc[:, 2])
        valid = (rho > 1e-9) & (np.abs(theta) < np.deg2rad(175.0))
        h = xc[:, 1] / np.where(rho > 1e-9, rho, 1.0)
        return np.column_stack([cx + f * theta, cy + f * aspect * h]), valid

    def _unproject(self, uv):
        f, aspect, cx, cy = self.intrinsics
        theta = (uv[:, 0] - cx) / f
        h = (uv[:, 1] - cy) / (f * aspect)
        rays = np.column_stack([np.sin(theta), h, np.cos(theta)])
        return rays / np.linalg.norm(rays, axis=1, keepdims=True)


CAMERA_MODELS: dict[str, type[Camera]] = {
    c.model: c for c in (PinholeCamera, FisheyeCamera, PanoramaCamera)
}


def make_camera(model: str, image_size: tuple[int, int], **intrinsics: float) -> Camera:
    try:
        cls = CAMERA_MODELS[model]
    except KeyError:
        raise ValueError(
            f"Unknown camera model {model!r}; choose from {sorted(CAMERA_MODELS)}"
        ) from None
    return cls(image_size, intrinsics or None)


def look_at(camera: Camera, position: np.ndarray, target: np.ndarray, roll: float = 0.0) -> Camera:
    """Set the pose so that the camera at ``position`` looks at ``target`` (pitch frame)."""
    position = np.asarray(position, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    z = target - position
    z /= np.linalg.norm(z)
    up = np.array([0.0, 0.0, 1.0])
    x = np.cross(z, up)
    if np.linalg.norm(x) < 1e-9:
        x = np.array([1.0, 0.0, 0.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])  # rows: camera axes in pitch frame
    if roll:
        c, s = np.cos(roll), np.sin(roll)
        R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]) @ R
    camera.rvec = cv2.Rodrigues(R)[0].ravel()
    camera.tvec = -R @ position
    return camera
