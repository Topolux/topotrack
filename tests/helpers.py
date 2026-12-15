import numpy as np

from topotrack.calibration import PointObs
from topotrack.camera import look_at, make_camera
from topotrack.pitch import Pitch

CASES = {
    "pinhole": ((1920, 1080), {"f": 1300, "k1": -0.12, "k2": 0.02}, (5, -55, 16)),
    "fisheye": ((1920, 1080), {"f": 560, "k1": 0.03, "k2": -0.01}, (0, -40, 12)),
    "panorama": ((3840, 1080), {"f": 1150, "aspect": 1.05}, (0, -42, 10)),
}


def true_camera(model):
    size, intr, pos = CASES[model]
    return look_at(make_camera(model, size, **intr), pos, (3, 2, 0), roll=0.02)


def visible_keypoints(cam, pitch=None, noise=0.0, seed=0):
    pitch = pitch or Pitch()
    rng = np.random.default_rng(seed)
    w, h = cam.image_size
    out = []
    for name, (x, y) in pitch.keypoints.items():
        uv, ok = cam.project([[x, y]])
        if ok[0] and 0 <= uv[0, 0] < w and 0 <= uv[0, 1] < h:
            out.append(PointObs(tuple(uv[0] + rng.normal(0, noise, 2)), (x, y, 0.0), name))
    return out


def ground_error(cam_a, cam_b, pitch=None, step=40):
    """Max distance on the pitch between the two cameras' back-projections of a grid."""
    pitch = pitch or Pitch()
    w, h = cam_a.image_size
    grid = np.mgrid[0:w:step, 0:h:step].reshape(2, -1).T.astype(float)
    a, oka = cam_a.pixel_to_pitch(grid)
    b, okb = cam_b.pixel_to_pitch(grid)
    keep = oka & okb & pitch.contains(np.nan_to_num(a, nan=1e9))
    return float(np.max(np.linalg.norm(a[keep] - b[keep], axis=1)))
